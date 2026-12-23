"""Siberian taimen (Hucho taimen), the largest of the salmon family, a hunter of cold rivers: model, texture and animations.

    python tools/species/siberian_taimen.py            writes the three asset files
    python tools/species/siberian_taimen.py --layout   writes a texture that shows the layout instead

An adult of 100 cm total length at real size: 16 units to the block, so 16 units from the snout to the tips
of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the entity's
origin, with the belly at 0.3, because the anal fin and the tail reach further down. Outline and fins are
measured on photographs of fish from the side: head 24 % of the total length, greatest depth 14.7 %
(13 to 17 %), tail stalk 6.5 %, eye at 6.8 %, corner of the mouth at 12 %, dorsal fin from 45 to 56 %, pelvic
fins at 53 %, anal fin from 72 to 78 %, adipose fin from 73 to 78 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "siberian_taimen"
WIDTH, HEIGHT = 512, 256
DENSITY = 29        # texels per unit: a texel is about 2 mm of fish
EYE_DENSITY = 60
FAR_STEP = 4        # the picture seen from afar holds one texel for so many of these, each way
LENGTH = 16.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. An even, nearly
# round tube that keeps its depth from the shoulder to the dorsal fin.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.80, 2.370, 0.440, 0.860),
    (3.76, 2.510, 0.365, 0.930),
    (5.00, 2.620, 0.315, 0.965),
    (6.40, 2.650, 0.300, 0.975),
    (7.60, 2.635, 0.310, 0.950),
    (8.80, 2.555, 0.370, 0.885),
    (9.50, 2.480, 0.430, 0.830),
    (11.00, 2.270, 0.640, 0.660),
    (12.60, 2.045, 0.900, 0.455),
    (13.40, 1.995, 0.955, 0.360),
    (14.00, 2.010, 0.940, 0.250),
    (14.60, 2.010, 0.940, 0.150),
])
JOINTS = (9.50, 12.60, 14.00)     # body | rear | tail | caudal fin
AXIS = 1.475                      # height of the middle of the tail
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
    # tip of the snout
    [(0.000, 0.000, 1.560), (0.010, 0.140, 1.553), (0.030, 0.250, 1.524), (0.062, 0.316, 1.462), (0.092, 0.340, 1.390), (0.100, 0.326, 1.300),
     (0.085, 0.220, 1.298), (0.060, 0.105, 1.298), (0.050, 0.000, 1.298)],
    [(0.300, 0.000, 1.762), (0.302, 0.196, 1.755), (0.308, 0.340, 1.722), (0.316, 0.426, 1.640), (0.330, 0.472, 1.430), (0.330, 0.458, 1.258),
     (0.330, 0.368, 1.272), (0.330, 0.200, 1.360), (0.330, 0.000, 1.392)],
    # front and rear edge of the eye
    [(0.800, 0.000, 1.934), (0.800, 0.246, 1.927), (0.800, 0.424, 1.894), (0.802, 0.527, 1.818), (0.820, 0.628, 1.345), (0.820, 0.614, 1.150),
     (0.820, 0.514, 1.176), (0.820, 0.288, 1.310), (0.820, 0.000, 1.360)],
    [(1.380, 0.000, 2.078), (1.380, 0.282, 2.071), (1.380, 0.492, 2.034), (1.382, 0.612, 1.948), (1.400, 0.738, 1.330), (1.400, 0.720, 1.024),
     (1.400, 0.616, 1.050), (1.400, 0.346, 1.190), (1.400, 0.000, 1.240)],
    # corner of the mouth, well behind the eye; the last points are the lower jaw
    [(1.860, 0.000, 2.178), (1.860, 0.310, 2.170), (1.860, 0.540, 2.128), (1.862, 0.680, 2.028), (1.880, 0.814, 1.330), (1.900, 0.790, 0.880),
     (1.900, 0.670, 0.640), (1.900, 0.376, 0.525), (1.900, 0.000, 0.500)],
    # edge of the preopercle, sweeping forward to the throat
    [(2.660, 0.000, 2.334), (2.660, 0.344, 2.326), (2.690, 0.610, 2.266), (2.760, 0.778, 2.124), (2.880, 0.900, 1.510), (2.840, 0.882, 1.000),
     (2.640, 0.756, 0.652), (2.420, 0.414, 0.468), (2.340, 0.000, 0.442)],
    # rear edge of the gill cover
    [(3.420, 0.000, 2.464), (3.430, 0.360, 2.453), (3.520, 0.655, 2.376), (3.690, 0.845, 2.196), (3.930, 0.970, 1.520), (3.830, 0.946, 0.990),
     (3.480, 0.800, 0.606), (3.080, 0.420, 0.410), (2.960, 0.000, 0.384)],
]
STEP = (0.0, 0.0, 0.024, 0.056, 0.076, 0.070, 0.044, 0.012, 0.0)  # how far the gill cover stands out from the shoulder
JAW_LINE = [0.100, 0.330, 0.820, 1.400, 1.900]     # d of the points that shape both jaws


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, JAW_LINE, [1.300, 1.258, 1.150, 1.024, 0.880])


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
EYE = dict(d=1.095, y=1.640, radius=0.190)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.20    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (430, 2), "dorsal": (2, 132), "anal": (2, 184), "pectoral": (90, 132), "pelvic": (90, 196),
          "adipose": (164, 132), "jaw": (164, 160), "maxilla": (164, 204), "teeth": (164, 236), "eye": (232, 132), "mouth": (268, 132), "gills": (268, 142),
          "far_skin": (290, 132), "far_caudal": (420, 132), "far_dorsal": (420, 164), "far_anal": (450, 164), "far_pectoral": (420, 186), "far_pelvic": (450, 186)}
# Fins with a coarse picture of their own: from afar their rays would flicker.
COARSE_FINS = {"caudal": ["caudal_fin"], "dorsal": ["dorsal_fin_1"], "anal": ["anal_fin"],
               "pectoral": ["pectoral_right", "pectoral_left"], "pelvic": ["pelvic_right", "pelvic_left"]}
PATCH = 6           # side of the plain patch for the gill slit
MOUTH_DEPTH = 16    # texels from the lips to the throat

DORSAL_START, DORSAL_END = 7.20, 8.98
ANAL_START, ANAL_END = 11.45, 12.52
ADIPOSE_START, ADIPOSE_END = 11.72, 12.45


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
    dorsal = lean(bases, [0.50, 1.02, 1.42, 1.52, 1.50, 1.43, 1.34, 1.24, 1.13, 1.02, 0.91, 0.80, 0.66],
                  np.interp(np.arange(13), [0, 2, 12], [38, 40, 55]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.09], np.linspace(ANAL_START + 0.18, ANAL_END, 9)])
    anal = lean(bases, [0.50, 0.90, 1.24, 1.34, 1.30, 1.21, 1.10, 0.98, 0.86, 0.73, 0.58],
                np.interp(np.arange(11), [0, 2, 10], [46, 51, 60]), down=True)
    # The adipose fin: a large fleshy lobe.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (11.94, 2.38)), (foot(11.88), (12.20, 2.56)), (foot(12.02), (12.50, 2.62)),
               (foot(12.17), (12.77, 2.55)), (foot(12.31), (12.87, 2.37)), (foot(ADIPOSE_END), (12.75, 2.19))]

    # Tail fin: forked, with rounded lobes.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    stops = [0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0]
    far = np.interp(share, stops, [15.20, 15.32, 15.56, 15.83, 15.95, LENGTH, 15.91, 15.62])
    wide = np.interp(share, stops, [0, 0.27, 0.57, 0.87, 1.02, 1.17, 1.31, 1.385])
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
        "dorsal": Fin(dorsal, [0, 2, 4, 8, 12], pad=0.05, embed=0.14),
        "anal": Fin(anal, [0, 2, 5, 10], pad=0.05, embed=0.14),
        "adipose": Fin(adipose, [0, 2, 3, 5], pad=0.05, embed=0.12),
        "caudal": Fin(caudal, [0, 2, 6, 10, 14, 18, 20], pad=0.05, embed=0.26),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], pad=0.05, embed=0.26),
        "pelvic": Fin(pelvic, [0, 3, 9], pad=0.05, embed=0.17),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.700, 0.770, z(3.780)])
PECTORAL_ALONG = unit([0.44, -0.17, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.400, 0.480, z(8.480)])
PELVIC_ALONG = unit([0.35, -0.17, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.76, -0.62, 0]), PELVIC_ALONG))

# The lower jaw: a trough as long as the upper jaw. At each place of JAW_LINE the middle of the floor, the lip, the
# side, the chin beside the middle and its middle: half width, height.
JAW = [
    [(0.000, 1.303), (0.296, 1.303), (0.276, 1.180), (0.160, 1.082), (0.000, 1.055)],
    [(0.000, 1.130), (0.442, 1.254), (0.412, 1.080), (0.232, 0.958), (0.000, 0.928)],
    [(0.000, 0.980), (0.600, 1.146), (0.560, 0.925), (0.318, 0.780), (0.000, 0.750)],
    [(0.000, 0.820), (0.706, 1.020), (0.652, 0.780), (0.368, 0.632), (0.000, 0.604)],
    [(0.000, 0.700), (0.792, 0.862), (0.700, 0.630), (0.390, 0.512), (0.000, 0.488)],
]
JAW_PIVOT = np.array([0.0, 0.860, z(1.860)])
GAPE = 34   # degrees of a wide strike

# The maxilla, the plate over the edge of the mouth, broadest at its rounded end behind the eye: upper edge, lower
# edge, how far it stands out.
MAXILLA = [((0.440, 1.350), (0.420, 1.246), 0.006), ((1.000, 1.262), (0.940, 1.128), 0.030), ((1.560, 1.120), (1.480, 1.016), 0.046), ((2.040, 0.940), (1.930, 0.800), 0.034)]
TEETH = (1.70, 0.11)        # length along the jaw and height of the row of teeth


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
    model.bone("root", None, (0, 1.475, 0))
    body = model.bone("body", "root", (0, 1.475, z(5.60)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("adipose_fin", "rear", (0, float(top(ADIPOSE_START)), z(ADIPOSE_START)))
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
        """The lining of the mouth: pale at the lips, dark in the throat."""
        x, y = LAYOUT["mouth"]
        return [(x + 1 + np.clip((p[2] + LENGTH / 2 - 0.1) / 1.75, 0, 1) * (MOUTH_DEPTH - 2), y + 1.5 + 3 * (i in (1, 2))) for i, p in enumerate(points)]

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
    at = [0.132, 0.350, 0.825, 1.400, 1.960]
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
    lip = np.array([0.655, float(mouth(1.30)) + 0.02, z(1.300)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.560, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        points = [p * (side, 1, 1) for p in (np.array([0.735, 0.850, z(1.880)]), lip, folded)]
        jaw.add(points, inside_mouth(points), outward=(side, 0, 0), island="mouth")

    # Teeth: a row inside each lip, hidden while the mouth is shut.
    teeth_corner = np.array(LAYOUT["teeth"], float) + 1
    rows = ((body, [(0.150, 0.000, 1.335), (0.350, 0.375, 1.285), (0.830, 0.530, 1.180), (1.380, 0.640, 1.055)], (0.0, -0.90, 0.25)),
            (jaw, [(0.200, 0.000, 1.200), (0.390, 0.345, 1.190), (0.860, 0.510, 1.105), (1.380, 0.620, 0.985)], (0.0, 0.95, 0.18)))
    for mesh, foot, stand in rows:
        foot = np.array([(x, y, z(d)) for d, x, y in foot])
        way = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(foot, axis=0), axis=1))])
        for i in range(len(foot) - 1):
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
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "adipose_fin"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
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
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, without=("jaw",), tolerance=0.0085)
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
    return model, parts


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
FRONT = [(94, 92, 68), (104, 101, 75), (128, 124, 95), (166, 159, 128), (196, 190, 160), (216, 210, 185), (232, 227, 208), (242, 238, 224), (248, 244, 232)]
HIND = [(112, 82, 62), (124, 88, 66), (152, 104, 80), (182, 122, 96), (208, 140, 112), (222, 156, 128), (232, 178, 152), (240, 206, 184), (246, 220, 200)]   # the reddish tinge towards the tail
DARK = (44, 40, 34)
LATERAL_LINE = ([3.90, 6.00, 9.50, 12.60, 14.30], [1.700, 1.640, 1.560, 1.480, 1.475])
# Shapes of the spots: crosses, half moons and clusters of a few texels, never round dots. 2 is full dark, 1 its softer edge.
STAMPS = [["2.2", "121", "2.2"], ["2.1", "122", "1.2"], [".21", "222", ".2."], ["22.", "122", "2.1"], ["22", "21"], ["21", "22"], ["12", "22", "21"], ["2.1", "122", "21."], ["12", "21"], ["2", "2"]]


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
        if not 1.90 < at < 13.85:
            continue
        head = at < np.interp(girth, [0.0, 0.3, 0.5, 0.8], [3.55, 3.80, 4.05, 3.60])
        line = float(np.interp(at, *LATERAL_LINE))
        # Dense above the lateral line, a few below it in front, hardly any there behind.
        below = line - y[py, px]
        if below > (0.10 if head else np.interp(at, [4, 8, 11], [0.52, 0.36, 0.16])) or below > 0 and chance(i, 47) > 0.45:
            continue
        gap = (10.0 if head else np.interp(at, [4.0, 7.0, 11.0, 13.8], [4.7, 4.9, 5.4, 6.0])) + 2.6 * chance(i, 44) + 3.0 * (below > 0)
        if all(np.hypot(px - column, py - row) > gap for column, row, _, _ in placed):
            size = int(chance(i, 43) * len(STAMPS))
            placed.append((px, py, 4 + size if at > 11 and size < 4 else size, np.interp(at, [4, 10, 13.8], [1.0, 0.92, 0.72]) * (0.80 if head else 1.0) * (0.75 if below > 0.1 else 1.0)))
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
    red = step(6.6, 13.6, d + 1.2 * (noise(d * 0.7, t * 4, 22) - 0.5)) * 0.92
    colour = mix(ramp(wavy, GIRTH, FRONT), ramp(wavy, GIRTH, HIND), red)
    # The scales are small: a fine grain in staggered rows, no more.
    line = ys // 2
    grain = paintkit.cell_random((xs + line % 2) // 2, line, 23) - 0.5
    colour *= (1 + 0.075 * grain * step(0.05, 0.20, t) * step(1.0, 0.7, t) + 0.06 * (noise(d * 2.1, t * 9, 1) - 0.5))[..., None]
    colour *= (1 - 0.09 * (np.abs(y - np.interp(d, *LATERAL_LINE)) < 0.018) * (d > 4.0) * (k > 2.5))[..., None]

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 1.0], [0.90, 0.95, 1.0, 1.03, 1.03, 1.0, 0.99])[..., None]
    # The flesh runs out into the red of the fin.
    colour = mix(colour, ramp(t, [0.0, 0.2, 0.5, 1.0], [(148, 76, 56), (176, 90, 66), (208, 104, 76), (222, 128, 100)]), 0.95 * step(11.9, 14.2, d) ** 1.6)
    colour *= (1 - 0.05 * (ring > FIRST_CAUDAL))[..., None]     # it turns towards the light where it ends
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)
    colour = paint_spots(colour, spots, coarse)
    # shadow behind the gill cover
    return colour * (1 - 0.38 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 1.8) * (k < 7.0))[..., None]


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Darker than the body: an olive crown, a greenish gold cheek, a grey gill cover, a white throat."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 3.5, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), [0.0, 1.0, 2.0, 2.8, 3.3, 3.8, 4.4, 5.0, 5.6, 6.3, 8.0],
                [(78, 78, 54), (84, 84, 58), (96, 95, 66), (112, 110, 76), (136, 131, 92), (160, 153, 110), (184, 177, 136), (206, 199, 164), (228, 222, 198), (243, 238, 222), (248, 243, 230)])
    head = mix(head, (112, 108, 72), 0.50 * step(0.70, 0.10, d) * step(0.3, 2.0, k))                             # the dusky snout
    head = mix(head, (206, 192, 126), 0.50 * np.exp(-((d - 2.30) / 0.36) ** 2 - ((y - 1.42) / 0.34) ** 2))       # the gold of the cheek
    head = mix(head, (134, 130, 108), 0.52 * (ring > PREOPERCLE) * np.exp(-((d - 3.35) / 0.40) ** 2 - ((y - 1.45) / 0.45) ** 2))   # the greyer gill cover
    head *= (1 + 0.10 * (fleck - 0.5))[..., None]

    # Relief: the edge of the preopercle with its crease, light on the plate behind it.
    behind = ring > PREOPERCLE
    width = np.where(behind, ring - PREOPERCLE, (PREOPERCLE - ring) * 0.95)      # about units from that edge
    sides = (k > 2.4) * (k < 7.2)
    head *= (1 - 0.16 * sides * ~behind * step(0.20, 0.0, width))[..., None]
    head = mix(head, (232, 224, 190), 0.36 * sides * behind * step(0.035, 0.075, width) * step(0.24, 0.10, width))
    head = mix(head, (70, 64, 42), 0.58 * sides * behind * (width < 0.036))
    # the seam between the plates of the gill cover
    seam, _ = paintkit.polyline_distance(d, y, [(2.95, 0.98), (3.35, 0.80), (3.80, 0.92)])
    head = mix(head, (110, 100, 72), 0.45 * (seam < 0.022) * sides)
    # pale skin along the free edge of the gill cover
    head = mix(head, (226, 212, 186), 0.45 * (ring > GILL_RING - 0.065) * (k > 2.4) * (k < 7.2))
    head = mix(head, (74, 66, 46), 0.42 * (np.abs(ring - GILL_RING + 0.090) < 0.022) * (k > 2.6) * (k < 6.8))
    # a dark lip, and the shade under the jaw plate
    head = mix(head, (64, 54, 40), 0.72 * (d < 1.86) * (np.abs(y - mouth(d)) < 0.028))
    # and the crease above the jaw plate
    head = mix(head, (92, 84, 56), 0.50 * (np.abs(y - np.interp(d, [edge[0][0] for edge in MAXILLA], [edge[0][1] + 0.028 for edge in MAXILLA])) < 0.026) * (d > 0.75) * (d < 2.06) * (k > 3))
    # two nostrils in front of the eye
    for at in (0.60, 0.70):
        head = mix(head, (34, 32, 24), 0.80 * (np.abs(d - at) < 0.026) * (np.abs(y - 1.670) < 0.034))
    return head


def paint_maxilla(attrs):
    """Olive bronze, lit along its upper edge and dark where it ends."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper, lower = (np.interp(d, [edge[i][0] for edge in MAXILLA], [edge[i][1] for edge in MAXILLA]) for i in (0, 1))
    down = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(down, [0.0, 0.10, 0.22, 0.45, 0.75, 1.0], [(140, 132, 93), (166, 156, 111), (194, 183, 131), (184, 173, 122), (168, 157, 110), (142, 130, 91)])
    colour *= (1 + 0.10 * (noise(d * 9, down * 3, 8) - 0.5))[..., None]
    return mix(colour, (96, 86, 58), 0.30 * step(1.92, 2.02, d) + 0.35 * step(0.62, 0.44, d))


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
    """Olive grey with a reddish edge, dark flecks between the rays near the base."""
    colour = ramp(m.along, [0.0, 0.4, 0.8, 1.0], [(148, 134, 104), (168, 152, 122), (190, 160, 130), (206, 150, 120)])
    colour *= (1 + 0.10 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.14 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, (108, 95, 74), 0.40 * (m.ray < THIN) * (m.cell >= 1))
    flecks = (paintkit.cell_random(m.cell, np.floor(m.along * 9), 9) > 0.78) & (np.abs(m.across - 0.5) < 0.24) & (m.along > 0.12) & (m.along < 0.72)
    return mix(colour, DARK, (0.30 if coarse else 0.55) * flecks), cut(m)


def paint_adipose(m, coarse):
    """Fleshy, without rays, dusky at its foot and red towards the edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [(140, 100, 76), (178, 104, 74), (216, 104, 66), (232, 112, 68)])
    return colour * (1 + 0.08 * (noise(m.position * 9, m.along * 4, 17) - 0.5))[..., None], m.inside & (m.along <= 1.0)


def paint_anal(m, coarse):
    """Strikingly red, paler at its foot."""
    colour = ramp(m.along, [0.0, 0.18, 0.5, 1.0], [(232, 158, 126), (250, 118, 80), (255, 86, 50), (246, 72, 44)])
    colour *= (1 + 0.10 * (noise(m.position * 26, m.along * 5, 11) - 0.5))[..., None]
    return mix(colour, (164, 40, 28), 0.45 * (m.ray < THIN) * step(0.06, 0.2, m.along)), cut(m)


def paint_paired(seed, red, light=1.0):
    """Pectoral and pelvic fins: grey, darker towards the tips, the pelvic ones with a breath of red."""
    def painter(m, coarse):
        colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(180, 162, 136), (154, 141, 121), (128, 119, 106), (114, 107, 98)])
        colour = mix(colour, (222, 104, 70), red * step(0.25, 0.75, m.position) * step(0.05, 0.4, m.along))
        colour *= (1 + 0.09 * (noise(m.position * 26, m.along * 5, seed) - 0.5))[..., None]
        colour = mix(colour, (92, 84, 74), 0.28 * (m.ray < THIN) * step(0.06, 0.2, m.along))
        return mix(colour, (176, 164, 144), 0.45 * step(0.07, 0.03, m.position)) * light, cut(m)
    return painter


def paint_caudal(m, coarse):
    """Red, most brightly in the lower lobe; the upper one is dusky, as is the edge of the fork."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(212, 114, 82), (240, 102, 66), (250, 84, 48), (234, 70, 44)])
    place = m.position * 2 - 1      # -1 at the lower edge, 1 at the upper one
    colour = mix(colour, (172, 90, 68), 0.50 * step(-0.05, 0.75, place) * step(0.10, 0.45, m.along))
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    colour = mix(colour, (142, 38, 28), 0.40 * (m.ray < THIN) * step(0.12, 0.35, m.along))
    colour = mix(colour, (110, 44, 36), 0.42 * step(0.90, 0.97, m.along) * step(0.85, 0.65, np.abs(place)))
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
    colour[y:y + PATCH, x:x + MOUTH_DEPTH] = ramp(np.linspace(0, 1, MOUTH_DEPTH), [0.0, 0.45, 0.8, 1.0], [(236, 206, 190), (222, 172, 158), (160, 98, 90), (96, 52, 50)])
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
    painters = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "pelvic": paint_paired(12, 0.55, 0.86), "caudal": paint_caudal,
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
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink, 0))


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
    idle.track("root", "position", lambda phase: (0, 0.07 * animkit.sine(phase, 1, 30), 0))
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
    dart.hold("anal_fin", "position", (0, 0.14, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.3, 30)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.48 + 0.85 * max(0.0, -curl(phase)), 0))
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
