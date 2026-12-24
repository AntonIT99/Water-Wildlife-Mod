"""Barramundi (Lates calcarifer): model, textures and animations.

    python tools/species/barramundi.py            writes the asset files, with a second texture for the young
    python tools/species/barramundi.py --layout   writes a texture that shows the layout instead

An adult of 90 cm total length at real size: 16 units to the block, so 14.4 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
with the belly at 0.2, and LIFT raises the finished fish so that its fins stay above the origin.
Proportions are measured on four photographs taken from the side, a living adult among them: greatest
depth 26 % of the total length, head 28 %, tail stalk 11 %, eye at 8 %, first dorsal fin from 34 to
50 %, second from 54 to 69 %, anal fin from 62 to 72 %. The raised fins follow a photograph of a
younger one. The living adult also gives the look of the scales: large, each with a pale rear rim.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "barramundi"
WIDTH, HEIGHT = 512, 512
DENSITY = 40        # texels per unit: a texel is about 1.6 mm of fish
EYE_DENSITY = 72
LENGTH = 14.4
LIFT = 0.56


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (3.744, 3.576, 0.387, 0.895),
    (4.320, 3.781, 0.272, 0.950),
    (4.900, 3.897, 0.218, 0.992),
    (5.550, 3.934, 0.200, 1.008),
    (6.350, 3.893, 0.200, 0.995),
    (7.050, 3.790, 0.204, 0.945),
    (7.750, 3.646, 0.218, 0.865),
    (8.550, 3.423, 0.282, 0.750),
    (9.400, 3.074, 0.445, 0.610),
    (10.200, 2.721, 0.665, 0.480),
    (11.000, 2.465, 0.855, 0.345),
    (11.750, 2.405, 0.890, 0.215),
    (12.900, 2.405, 0.890, 0.215),
])
JOINTS = (7.75, 10.20, 11.75)       # body | rear | tail | caudal fin
AXIS = 1.67                         # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. A heavy oval, widest just above
# half height, with a full round belly.
BODY_SHAPE = [(0.37, 0.030), (0.71, 0.120), (0.93, 0.270), (1.00, 0.46), (0.95, 0.65), (0.76, 0.820), (0.42, 0.950)]
TAIL_SHAPE = [(0.42, 0.040), (0.77, 0.145), (0.96, 0.300), (1.00, 0.48), (0.95, 0.66), (0.77, 0.820), (0.44, 0.945)]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored; on the upper jaw this point is the lip
LIP = 4

# The head, ring by ring: d, half width x and height y of every point. On rings 0 to 2, the upper jaw,
# the points after the lip are the palate. Between points 3 and 4 lies the flat that carries the eye.
# The upper profile rises from the snout, runs nearly level over and behind the eye, at rings 1 to 3, and
# then climbs steeply to the hump: the hollow forehead by which this species is known.
HEAD = [
    [(0.270, 0.000, 1.900), (0.285, 0.110, 1.888), (0.330, 0.200, 1.845), (0.400, 0.262, 1.765), (0.435, 0.300, 1.655),
     (0.435, 0.210, 1.660), (0.380, 0.130, 1.665), (0.330, 0.065, 1.665), (0.310, 0.000, 1.665)],
    [(0.800, 0.000, 2.160), (0.800, 0.180, 2.148), (0.800, 0.320, 2.100), (0.800, 0.400, 2.010), (0.800, 0.500, 1.545),
     (0.800, 0.350, 1.570), (0.800, 0.225, 1.600), (0.800, 0.112, 1.615), (0.800, 0.000, 1.620)],
    [(1.500, 0.000, 2.435), (1.500, 0.225, 2.423), (1.500, 0.400, 2.378), (1.500, 0.490, 2.290), (1.500, 0.710, 1.300),
     (1.500, 0.490, 1.335), (1.500, 0.310, 1.385), (1.500, 0.155, 1.415), (1.500, 0.000, 1.425)],
    # corner of the mouth: the last points are the lower jaw
    [(1.900, 0.000, 2.548), (1.900, 0.250, 2.536), (1.900, 0.450, 2.492), (1.900, 0.550, 2.400), (1.900, 0.800, 1.155),
     (1.900, 0.782, 0.995), (1.900, 0.640, 0.860), (1.900, 0.360, 0.795), (1.900, 0.000, 0.775)],
    # the end of the hollow, and the cheek
    [(2.400, 0.000, 2.730), (2.400, 0.285, 2.716), (2.400, 0.520, 2.656), (2.400, 0.650, 2.525), (2.400, 0.870, 1.550),
     (2.380, 0.848, 1.060), (2.320, 0.690, 0.780), (2.240, 0.390, 0.675), (2.200, 0.000, 0.655)],
    [(2.800, 0.000, 3.046), (2.810, 0.315, 3.026), (2.830, 0.580, 2.942), (2.850, 0.750, 2.753), (2.870, 0.925, 1.790),
     (2.820, 0.895, 1.120), (2.700, 0.720, 0.720), (2.560, 0.410, 0.585), (2.480, 0.000, 0.560)],
    # edge of the preopercle, sweeping forward to the throat, then the crease behind it
    [(3.140, 0.000, 3.279), (3.170, 0.345, 3.255), (3.225, 0.635, 3.149), (3.285, 0.835, 2.874), (3.360, 0.965, 2.005),
     (3.280, 0.930, 1.210), (3.030, 0.740, 0.695), (2.810, 0.420, 0.525), (2.720, 0.000, 0.500)],
    [(3.340, 0.000, 3.395), (3.375, 0.362, 3.372), (3.430, 0.652, 3.260), (3.500, 0.822, 2.962), (3.580, 0.905, 2.070),
     (3.490, 0.872, 1.240), (3.220, 0.708, 0.680), (2.980, 0.405, 0.495), (2.870, 0.000, 0.472)],
    # the gill cover's edge with its point
    [(3.800, 0.000, 3.597), (3.820, 0.385, 3.570), (3.870, 0.705, 3.441), (3.950, 0.905, 3.102), (4.060, 0.988, 2.358),
     (3.960, 0.965, 1.500), (3.640, 0.795, 0.790), (3.320, 0.465, 0.445), (3.200, 0.000, 0.418)],
]
STEP = (0.0, 0.0, 0.030, 0.075, 0.095, 0.095, 0.070, 0.028, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, and of the painted end of the cleft behind its corner."""
    return np.interp(d, [0.435, 0.80, 1.50, 1.90, 2.20], [1.655, 1.545, 1.300, 1.155, 1.050])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.012)], axis=1)
    # The flesh of the tail runs out as a flat wedge into the sheet of the fin and spreads with its rays.
    # The texture cuts its end off along the rays, see TAIL_CUT, so that no edge shows.
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.16
    end[:, 2] += 0.76
    return [
        *head,
        shoulder,
        section([4.55, 4.56, 4.60, 4.68, 4.86, 4.80, 4.54, 4.24, 4.10], BODY_SHAPE),
        section(5.55, BODY_SHAPE),
        section(6.35, BODY_SHAPE),
        section(7.05, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(8.55, BODY_SHAPE),
        section(9.40, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(11.00, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 8, 14, 17, 19
EYE = dict(d=1.120, y=2.030, radius=0.215)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 330), "dorsal_1": (130, 224), "dorsal_2": (270, 224), "anal": (120, 340), "pelvic": (320, 340),
          "pectoral": (230, 340), "jaw": (2, 236), "eye": (2, 2), "maxilla": (48, 2), "palate": (410, 340), "tongue": (446, 340), "gills": (482, 340), "fold": (494, 340)}
INSIDE = (32, 14)  # texels of the palate and of the floor of the mouth, along and across
PATCH = 6          # side of the plain patches for the gill slit and the fold at the corner of the mouth


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Eight strong spines: two short ones in front, the third by far the strongest and highest, leaning back.
    bases = np.array([4.92, 5.12, 5.38, 5.76, 6.14, 6.52, 6.88, 7.22])
    lengths = [0.22, 0.60, 1.72, 1.52, 1.22, 0.92, 0.62, 0.38]
    angles = np.radians([22, 28, 38, 43, 48, 52, 57, 62])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    # The second dorsal fin: a spine and soft rays, rounded, leaning backwards.
    bases = np.linspace(7.82, 9.98, 13)
    tips = along_contour([(8.44, 4.10), (8.98, 4.40), (9.62, 4.45), (10.22, 4.20), (10.66, 3.74), (10.84, 3.26), (10.76, 2.92), (10.48, 2.70)], 13)
    dorsal_2 = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, tips)]
    bases = np.linspace(8.93, 10.37, 11)
    tips = [(9.16, 0.090), (9.44, -0.140), *along_contour([(9.74, -0.330), (10.20, -0.470), (10.72, -0.410), (11.08, -0.130), (11.20, 0.260), (10.96, 0.660)], 9)]
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: a paddle whose edges run straight out from the stalk to rounded corners.
    half = along_contour([(LENGTH, 0.0), (14.385, 0.45), (14.31, 0.88), (14.17, 1.24), (13.93, 1.52), (13.62, 1.67), (13.30, 1.60)], 9)
    tips = [(d, AXIS - h) for d, h in half[:0:-1]] + [(d, AXIS + h) for d, h in half]
    caudal = [((11.80, AXIS + 0.71 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(1.34, 0.420), (1.62, 0.330), (1.76, 0.120), (1.74, -0.130), (1.58, -0.350), (1.28, -0.480), (0.94, -0.500), (0.62, -0.400)], 14)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.155, -0.155, 14), tips)]
    tips = along_contour([(1.62, 0.250), (1.82, 0.090), (1.78, -0.150), (1.58, -0.380), (1.24, -0.520), (0.88, -0.520)], 8)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.120, -0.120, 8), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 2, 4, 7], pad=0.05, embed=0.24),
        "dorsal_2": Fin(dorsal_2, [0, 2, 4, 6, 8, 10, 12], pad=0.05, embed=0.24),
        "anal": Fin(anal[::-1], [0, 2, 4, 6, 8, 10], pad=0.05, embed=0.24),
        "caudal": Fin(caudal, [0, 2, 4, 6, 8, 10, 12, 14, 16], pad=0.05, embed=0.36),
        "pectoral": Fin(pectoral, [0, 2, 4, 7, 10, 13], pad=0.05, embed=0.16),
        "pelvic": Fin(pelvic, [0, 2, 4, 7], pad=0.05, embed=0.14),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.855, 1.660, z(4.17)])
PECTORAL_ALONG = unit([0.44, -0.06, 0.89])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.360, 0.365, z(4.42)])
PELVIC_ALONG = unit([0.24, -0.20, 0.94])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. It juts out beyond the upper one.
JAW = [(0.000, 0.190, 1.690, 1.500), (0.190, 0.345, 1.700, 1.330), (0.620, 0.436, 1.600, 1.160), (1.150, 0.600, 1.412, 0.975), (1.950, 0.820, 1.125, 0.740)]
JAW_PIVOT = np.array([0.0, 1.110, z(1.99)])
GAPE = 33  # degrees of a wide strike

# The maxilla, the plate that widens to its end just behind the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.72, 1.685), (0.72, 1.560), 0.030), ((1.15, 1.610), (1.13, 1.370), 0.044), ((1.55, 1.510), (1.49, 1.105), 0.050), ((1.82, 1.390), (1.72, 0.965), 0.050), ((1.96, 1.210), (1.86, 0.985), 0.034)]


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 5), range(0, 7), sides=(1,)):
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            tri = np.array([points[a], points[b], points[c]])
            matrix = np.array([tri[:, 2], tri[:, 1], np.ones(3)])
            if abs(np.linalg.det(matrix)) > 1e-9:
                weights = np.linalg.solve(matrix, [z(d), y, 1])
                if weights.min() > -1e-6:
                    best = max(best, float(weights @ tri[:, 0]))
    return best


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 2.10, 0))
    body = model.bone("body", "root", (0, 2.10, z(5.1)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(4.92), z(4.92)))
    model.bone("dorsal_fin_2", "rear", (0, top(7.82), z(7.82)))
    model.bone("anal_fin", "rear", (0, bot(8.93), z(8.93)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def inside_mouth(name, points):
        """Texture of the palate or the floor of the mouth: seen from below, the tip at the left, the middle at the top."""
        x, y = LAYOUT[name]
        return [(x + 1 + (INSIDE[0] - 2) * np.clip((p[2] - z(0)) / 1.95, 0, 1), y + 1 + (INSIDE[1] - 2) * np.clip(abs(p[0]) / 0.83, 0, 1)) for p in points]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring: the snout lies lower than the rest, so one height for all would turn faces inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < 3 and k >= LIP:          # palate and back of the mouth
            mesh.add(points, inside_mouth("palate", points), outward=(0, -1, -0.3), island="palate")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 7, 8), (1, 2, 6, 7), (2, 3, 5, 6), (3, 4, 5)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is. It is nearly as wide as the
    # skin over it, or it would catch the light at another angle and shine out of the gap.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = (0.20 if index == FIRST_CAUDAL else 0.10) + 0.25 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.91 if index == FIRST_CAUDAL else 0.94, 0.96, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sectors = range(1, POINTS - 2) if index == FIRST_CAUDAL else None  # at the slender end back and belly hardly open
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=sectors):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 0.12 if d < 0.4 else 0.0
        floor = -depth * np.interp(d, [0.0, 0.2, 0.62, 1.25], [0.10, 0.03, 0.12, 0.30])  # high in front, where it closes against the snout
        return [(0, lip + floor, z(d)), (w, lip, z(d + sweep)), (0.95 * w, chin + 0.56 * depth, z(d + 1.2 * sweep)), (0.72 * w, chin + 0.20 * depth, z(d + 1.3 * sweep)),
                (0.36 * w, chin + 0.03 * depth, z(d + 1.3 * sweep)), (0, chin, z(d + 1.2 * sweep))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, inside_mouth("tongue", points), outward=(0, 1, 0), island="tongue")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [(chin.flat[0].min(axis=0)[0] + 8, chin.flat[0][max(j, 1)][1]) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.690, 1.232, z(1.64)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.655, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        fold = [p * (side, 1, 1) for p in (np.array([0.735, 1.135, z(1.89)]), lip, folded)]
        jaw.add(fold, patch("fold", 3), outward=(side, 0, 0), island="tongue")

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        on_skin = max(y, float(mouth(d)) + 0.008) if d < 1.90 else y
        return np.array([wall(loft, d, on_skin) + out, y, z(d)]), plate_corner + np.array([d - MAXILLA[0][0][0], MAXILLA[0][0][1] - y]) * DENSITY, (d, y, 0.0)
    upper = [plate_point(a, out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    sunk = lambda p: (p[0] - (0.10, 0, 0), p[1], p[2])
    spans, last = range(len(MAXILLA) - 1), len(MAXILLA) - 1
    plates = [[upper[i], upper[i + 1], lower[i + 1], lower[i]] for i in spans]
    edges = [([lower[i], lower[i + 1], sunk(lower[i + 1]), sunk(lower[i])], (0.2, -1, 0)) for i in spans] + [([upper[last], lower[last], sunk(lower[last]), sunk(upper[last])], (0.2, 0, 1))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for quad in plates:
            body.add([p * flip for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0, 0), island="maxilla", attrs=[a for _, _, a in quad], mirrored=side < 0)
        for quad, outward in edges:
            body.add([p * flip for p, _, _ in quad], [uv for _, uv, _ in quad], outward=np.array(outward) * flip, island="maxilla", mirrored=True)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((1, 3), (2, 3), (2, 4), (1, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.020) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.070) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=3, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.04)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",))
    lift(model)
    return model, parts


def lift(model):
    """Raises the finished fish, so that the outline above can keep the belly at 0.2 while the fins below it stay above the ground."""
    for bone in model.bones.values():
        bone.pivot = (bone.pivot[0], bone.pivot[1] + LIFT, bone.pivot[2])
    for mesh in [bone.mesh for bone in model.bones.values()] + list(model.far.values()):
        for face in mesh.faces:
            # a far mesh shares the faces it keeps with the full one, which must not rise twice
            if not getattr(face, "lifted", False):
                face.points = [(x, y + LIFT, z_) for x, y, z_ in face.points]
                face.lifted = True


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.07, 0.15, 0.23, 0.31, 0.40, 0.50, 0.62, 0.78, 1.00],
                 [(66, 65, 54), (80, 78, 64), (104, 100, 82), (139, 134, 111), (190, 183, 155), (221, 215, 190), (225, 223, 208), (228, 223, 218), (236, 233, 226), (250, 248, 240)])
DARK = (48, 43, 34)
WHITE = (252, 250, 242)
TAIL_CUT = (12.02, 12.42)  # the skin ends on the fin in a round line, at the first length on its edges and at the second in the middle
# The scales are large, some 45 in a row, and grow smaller towards the tail: length of a scale and distance
# between two rows, in units, along the body.
SCALE_SIZE = Profile(("length", "row"), [(2.0, 0.150, 0.110), (3.6, 0.205, 0.150), (4.8, 0.262, 0.186), (7.5, 0.255, 0.178), (10.0, 0.200, 0.138), (12.5, 0.150, 0.110)])
SCALE_SPREAD = 1.25  # how far a scale reaches to its sides, in rows
# The game shades each facet as a whole; this takes the edge off the steps between them.
FACET_EASE = ([0.0, 1.0, 1.96, 2.04, 2.96, 3.04, 3.96, 4.04, 4.96, 5.04, 5.45, 5.96, 6.04, 7.0, 8.0], [0.94, 0.97, 0.92, 1.07, 0.88, 1.12, 0.98, 1.03, 0.93, 1.05, 0.97, 0.84, 1.04, 1.03, 1.0])


def lateral_line(d):
    """Height of the lateral line: it follows the arch of the back and comes down to the middle of the tail."""
    return np.interp(d, [3.2, 3.9, 4.9, 5.9, 6.9, 7.9, 8.9, 9.9, 11.0, 12.5], [2.79, 2.90, 2.98, 2.90, 2.65, 2.32, 2.02, 1.81, 1.68, 1.67])


def scale_rows(mask, d, y, ys):
    """How many rows of scales a texel lies below the lateral line. The rows run along that line instead of
    along the texture, and draw together towards the tail as on the fish; that keeps them from looking like a grid."""
    off = np.where(mask & (d > 2.0), np.abs(y - lateral_line(d)), np.inf)
    line_v = ys[np.argmin(off, axis=0), np.arange(WIDTH)].astype(float)
    known = np.isfinite(off.min(axis=0))
    line_v = np.interp(np.arange(WIDTH), np.flatnonzero(known), line_v[known])
    line_v = np.convolve(np.pad(line_v, 10, mode="edge"), np.full(21, 1 / 21), mode="valid")  # evens out steps of whole texels
    return (ys - line_v[None, :]) / DENSITY / SCALE_SIZE("row", d) + 0.5


STATIONS = np.linspace(0, LENGTH, 600)
SCALES_TO = np.concatenate([[0.0], np.cumsum(np.diff(STATIONS) / SCALE_SIZE("length", (STATIONS[1:] + STATIONS[:-1]) / 2))])  # scales in a row before each length


def scales(d, rows):
    """The net of scales. They lie over one another like roof tiles, and each texel belongs to the foremost that covers
    it. Returns the pale rear rim (0..1), the shade at the root where the scale before it ends (0..1) and a random
    number for each scale."""
    u, nearest = np.interp(d, STATIONS, SCALES_TO), np.floor(rows).astype(int)
    front, behind, chance = np.full(d.shape, np.inf), np.zeros(d.shape), np.zeros(d.shape)
    for row in (nearest + step_ for step_ in range(-2, 3)):
        across = (rows - row - 0.5) / SCALE_SPREAD
        reach = 1 - across ** 2
        shift = (row % 2) * 0.5
        # the foremost scale of this row whose rear edge lies behind the texel
        column = np.floor(u - shift - reach) + 1
        start = column + shift
        better = (np.abs(across) < 1) & (start < front)
        front, behind = np.where(better, start, front), np.where(better, start + reach - u, behind)
        chance = np.where(better, paintkit.cell_random(column, row, 5), chance)
    inside = behind * SCALE_SIZE("length", d) * DENSITY  # texels before the rear edge
    return step(1.9, 0.9, inside), step(0.42, 0.95, behind), chance


def paint_skin(mask, attrs, tail_rays):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    colour = ramp(np.clip(t + 0.05 * (noise(d * 1.3, t * 4, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    # The silver is never plain: gold along the upper flank, then in long clouds a green and a blue gleam, and lilac
    # low on the flank, as on the living fish.
    cloud, other = noise(d * 0.50, t * 5, 2), noise(d * 0.65 + 7, t * 6, 8)
    gold = step(0.14, 0.26, t) * step(0.46, 0.32, t)
    colour *= 1 + (gold * (0.45 + 0.55 * step(0.25, 0.75, cloud)))[..., None] * np.array([0.025, 0.000, -0.100])
    middle = step(0.34, 0.44, t) * step(0.66, 0.54, t)
    colour *= 1 + (middle * step(0.45, 0.80, other))[..., None] * np.array([-0.080, 0.000, -0.030]) + (middle * step(0.50, 0.15, other))[..., None] * np.array([-0.060, -0.020, 0.035])
    low = step(0.52, 0.62, t) * step(0.86, 0.74, t)
    colour *= 1 + (low * (0.35 + 0.65 * step(0.35, 0.75, cloud)))[..., None] * np.array([-0.010, -0.060, 0.000])
    # The light lies on the silver in bands: a bright one above the middle, a duller one below it.
    bend = t + 0.05 * (noise(d * 0.5, 3.5, 4) - 0.5)
    colour = mix(colour, (255, 248, 222), 0.34 * step(0.070, 0.015, np.abs(bend - 0.36)) * step(11.4, 9.6, d))
    colour *= 1 - step(0.11, 0.02, np.abs(bend - 0.55))[..., None] * np.array([0.080, 0.070, 0.055])
    colour *= np.interp(t, [0.0, 0.05, 0.14], [0.86, 0.95, 1.0])[..., None]
    colour *= np.interp(k, *FACET_EASE)[..., None]

    # Scales: a pale rim on a darker scale, strongest on the flank, fading towards the belly.
    rows = scale_rows(mask, d, y, ys)
    rim, root, chance = scales(d, rows)
    colour *= (1 - np.interp(t, [0.0, 0.10, 0.45, 0.70, 0.96], [0.12, 0.18, 0.22, 0.16, 0.0]) * root + 0.10 * step(0.94, 0.7, t) * (chance - 0.5) - 0.04 * step(0.9, 0.6, t))[..., None]
    pale = ramp(t, [0.0, 0.2, 0.45, 0.8], [(172, 160, 126), (230, 216, 176), (252, 247, 230), (255, 254, 251)])
    colour = mix(colour, pale, np.interp(t, [0.0, 0.06, 0.18, 0.55, 0.78, 0.95], [0.18, 0.34, 0.62, 0.80, 0.55, 0.0]) * rim * (0.65 + 0.35 * chance) * step(12.7, 12.1, d))

    # The lateral line: a pale tube on every scale of its row, with a dark lower edge.
    off = y - lateral_line(d)
    colour *= (1 - 0.22 * (np.abs(off + 0.022) < 0.0135) * (d < 12.2))[..., None]
    colour = mix(colour, (240, 230, 198), 0.30 * (np.abs(off - 0.006) < 0.0135) * (d < 12.2))

    # Where fins stand on the body.
    on_back = ((d > 4.88) & (d < 7.32)) | ((d > 7.78) & (d < 10.05))
    colour *= (1 - 0.24 * (t < 0.0085) * on_back)[..., None]
    colour = mix(colour, (118, 108, 88), 0.32 * step(0.955, 0.995, t) * step(8.86, 9.05, d) * step(10.52, 10.35, d))
    # The end of the tail stalk darkens towards the fin.
    colour = mix(colour, (112, 101, 78), 0.46 * step(10.60, 11.90, d + 0.25 * np.abs(y - AXIS)))
    # On the wedge at the end of the tail the skin takes on the paint of the fin under it, ray by ray.
    fan = fin_map(d, y, tail_rays)
    colour = mix(colour, paint_caudal(fan)[0], step(11.70, 12.25, d + 0.34 * (paintkit.cell_random(fan.cell, 0, 41) - 0.5)))
    # The wedge stands steeper than the stalk before it: darker than its back, lighter than its belly; this evens the step out where
    # they meet and fades towards the fin. Only its narrow upper edge stays darker, as it faces the light.
    colour *= (1 + (d > JOINTS[2]) * step(12.45, 12.04, d) * (np.interp(k, [1.0, 1.05, 2.4, 3.2, 5.0, 6.0, 6.95, 7.0], [1.0, 1.26, 1.15, 1.0, 1.0, 0.90, 0.88, 1.0]) - 1))[..., None]
    colour *= (1 - 0.46 * step(11.75, 11.95, d) * (k < 1.0))[..., None]
    # shadow under the edge of the gill cover, the bright shoulder girdle behind it, a dark axil under the pectoral fin
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, WHITE, 0.30 * step(0.62, 0.40, behind) * step(3.6, 4.4, k) * step(7.6, 6.6, k))
    colour *= (1 - 0.50 * step(0.26, 0.02, behind) * step(0.8, 1.8, k) * step(7.8, 6.6, k))[..., None]
    colour = mix(colour, (112, 94, 74), 0.50 * step(1.0, 0.2, np.hypot((d - 4.30) / 0.18, (y - 1.64) / 0.29)))

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys, (rim, root, chance))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.028):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


HEAD_TO_THROAT = ([0.00, 0.10, 0.18, 0.27, 0.36, 0.47, 0.60, 0.78, 1.00],
                  [(70, 65, 48), (84, 78, 57), (114, 106, 78), (152, 142, 107), (186, 177, 145), (210, 203, 184), (218, 212, 206), (234, 230, 224), (246, 243, 234)])
# rear edge of the preopercle, from the upper cheek round to the throat
PREOPERCLE_EDGE = [(3.250, 3.018), (3.285, 2.874), (3.340, 2.405), (3.360, 2.005), (3.310, 1.560), (3.280, 1.210), (3.155, 0.930), (3.030, 0.695), (2.880, 0.560)]


def paint_head(mask, x, y, d, k, ring, t, xs, ys, net):
    """Bronze crown, golden cheek and gill cover with scales, naked lilac silver below them, white throat. Mottling comes
    in clusters of 2 x 2 texels, which keeps it crisp."""
    rim, root, chance = net
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bt, by = block(d), block(t), block(y)
    head = ramp(t, *HEAD_TO_THROAT)
    # The upper jaw has no throat below it, so its own girth would paint its side white: colour it by height.
    roof = np.interp(d, [0.27, 0.80, 1.50, 1.90, 2.40], [1.900, 2.160, 2.435, 2.548, 2.730])
    snout = ramp((y - mouth(d)) / (roof - mouth(d)), [0.0, 0.16, 0.36, 0.56, 0.78, 1.0], [(204, 194, 170), (190, 176, 140), (156, 143, 107), (122, 111, 79), (90, 82, 58), (72, 66, 48)])
    head = np.where((ring < 3)[..., None], snout, mix(head, snout, step(4.0, 3.0, ring) * (y > mouth(d) - 0.04)))
    fleck = noise(bd * 4.5, bt * 15, 12)
    head *= (1 + 0.12 * (fleck - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    head *= np.interp(k, *FACET_EASE)[..., None]

    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    cover = ring > PREOPERCLE
    side = step(0.14, 0.24, t)
    # Below the scales cheek and gill cover are naked, bright and faintly lilac.
    naked = step(1.72, 1.40, y + 0.10 * (fleck - 0.5)) * (d > 1.7) * step(0.93, 0.80, t)
    head = mix(head, (226, 212, 218), 0.42 * naked)
    sheen = step(0.40, 0.64, noise(bd * 3, by * 3.5, 14))
    head = mix(head, (244, 220, 156), 0.34 * sheen * side * step(1.0, 0.2, np.hypot((d - 2.45) / 0.70, (y - 2.05) / 0.60)))
    head = mix(head, (240, 222, 176), 0.36 * sheen * cover * step(1.0, 0.4, np.hypot((d - 3.72) / 0.36, (y - 2.40) / 0.60)))
    # Scales on nape, cheek and gill cover, smaller than on the trunk.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    scaled = step(1.75, 2.15, d + 0.25 * (fleck - 0.5)) * step(1.36, 1.62, y) * (socket > 1.5)
    head *= (1 - scaled * (0.13 * root - 0.08 * (chance - 0.5)))[..., None]
    head = mix(head, ramp(t, [0.0, 0.2, 0.45], [(150, 134, 92), (226, 204, 148), (244, 234, 206)]), scaled * rim * np.interp(t, [0.0, 0.10, 0.25, 0.6], [0.16, 0.26, 0.40, 0.40]) * (0.55 + 0.45 * chance))
    # Relief: a pale rim on the preopercle, toothed below, with the spine at its corner, and the dark crease behind it.
    head = mix(head, WHITE, 0.36 * step(2.95, 2.45, y) * side * (~cover) * step(0.095, 0.030, edge))
    crease = step(PREOPERCLE + 1.60, PREOPERCLE + 0.95, ring) * cover
    head = mix(head, (112, 100, 76), 0.30 * crease * side * step(0.92, 0.62, t))
    head = mix(head, WHITE, 0.80 * line(d, y, [(3.26, 1.18), (3.54, 1.07)], 0.018, 0.014) + 0.50 * cover * np.maximum(line(d, y, [(3.12, 0.90), (3.26, 0.83)], 0.012, 0.014), line(d, y, [(3.20, 1.03), (3.36, 0.95)], 0.012, 0.014)))
    # The gill cover ends in its flat point.
    head = mix(head, WHITE, 0.40 * line(d, y, [(3.72, 2.46), (4.02, 2.41)], 0.012))
    head = mix(head, DARK, 0.30 * line(d, y, [(3.68, 2.41), (3.98, 2.355)], 0.010))
    rear = GILL_RING - ring
    head = mix(head, DARK, 0.42 * step(0.46, 0.14, rear + 0.16 * (noise(bd * 4.5, by * 4.5, 15) - 0.5)) * step(1.9, 2.7, k) * step(4.3, 3.5, k) * cover)
    head = mix(head, (232, 226, 214), 0.50 * step(0.14, 0.06, rear) * step(3.9, 4.3, k) * step(7.8, 7.2, k))  # pale skin along the edge
    # folds of the gill membrane under the cover
    head *= (1 - 0.12 * step(0.10, 0.04, np.abs(rear - 0.42)) * step(6.0, 6.5, k) * step(7.9, 7.5, k))[..., None]

    # Behind the corner of the mouth the colours of the lower jaw run on.
    below = step(2.45, 1.95, d) * step(0.0, -0.04, y - mouth(d)) * (ring >= 3)
    head = mix(head, (232, 226, 214), 0.7 * below)
    # Upper jaw: a pale lip and the dark cleft.
    cleft = mouth(d)
    head = mix(head, (206, 184, 140), 0.60 * (d < 1.90) * (y < cleft + 0.130) * (y > cleft) * (k > 2.9))
    head = mix(head, (92, 78, 54), 0.45 * (d < 0.95) * step(0.044, 0.014, np.abs(y - cleft - 0.155)) * (k > 2.6))
    head = mix(head, (96, 82, 66), 0.50 * (d < 1.90) * step(0.050, 0.020, y - cleft) * (k > 3))

    # The eye sits in a dark ring under the brow. Two nostrils close together before it.
    head = mix(head, (84, 72, 46), 0.55 * step(1.45, 1.16, socket) * (k > 2.3))
    for at, size in (((0.795, 2.005), 0.036), ((0.700, 1.945), 0.026)):
        head = mix(head, (34, 31, 26), 0.80 * (np.hypot(d - at[0], y - at[1]) < size) * (k > 1.5))
    return head


def paint_jaw(attrs):
    """Whitish, the thick lip and the tip greyish pink."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.35, 2.0, 3.0, 5.0], [(214, 201, 174), (228, 218, 194), (237, 228, 206), (245, 237, 219), (252, 245, 229)])
    colour = mix(colour, (164, 156, 142), 0.60 * step(0.75, 0.20, d) * step(4.0, 1.6, k))
    colour = mix(colour, (150, 143, 130), 0.50 * step(0.30, 0.10, d))
    colour = mix(colour, (158, 156, 146), 0.48 * step(0.16, 0.05, np.abs(k - 1.62)) * step(0.20, 0.44, d))  # fold under the lip
    colour *= (1 + 0.06 * (noise(d * 5, k * 4, 7) - 0.5) - 0.09 * step(1.1, 2.0, d) * step(1.2, 1.7, k) * step(2.1, 1.9, k))[..., None]  # meets the cheek without a step
    return mix(colour, (140, 130, 122), 0.50 * step(1.22, 1.05, k))


def paint_maxilla(attrs):
    """A pale silver plate, darker along its upper edge and end."""
    d, y = attrs[..., 0], attrs[..., 1]
    high = np.interp(d, *zip(*[a for a, _, _ in MAXILLA]))
    low = np.interp(d, *zip(*[b for _, b, _ in MAXILLA], MAXILLA[-1][0]))
    across = np.clip((y - low) / np.maximum(high - low, 1e-3), 0, 1)
    colour = ramp(across, [0.0, 0.2, 0.55, 0.82, 1.0], [(196, 185, 160), (232, 223, 201), (218, 208, 184), (180, 168, 141), (117, 106, 80)])
    colour *= (1 + 0.08 * (noise(d * 5, y * 6, 9) - 0.5))[..., None]
    return mix(colour, (120, 110, 86), 0.50 * step(2.14, 2.25, d))


def paint_inside(name):
    """The mouth from within: a pale rim with a band of fine teeth, flesh, dark towards the gullet."""
    v, u = np.mgrid[0:INSIDE[1], 0:INSIDE[0]]
    along, across = (u - 0.5) / (INSIDE[0] - 2), (v - 0.5) / (INSIDE[1] - 2)
    colour = ramp(along, [0.0, 0.35, 0.68, 0.95], [(232, 200, 188), (218, 166, 156), (158, 92, 90), (70, 32, 36)])
    # half width of the jaw there, as the texture is laid out
    rim = np.interp(along, [0.0, 0.17, 0.29, 0.58, 0.95], [0.20, 0.35, 0.54, 0.77, 0.97]) if name == "palate" else np.interp(along, [0.0, 0.09, 0.29, 0.58, 0.98], [0.22, 0.40, 0.56, 0.78, 0.99])
    # the floor shows from above in front of the snout, so the lip of the lower jaw is broad there
    broad = 0.15 * step(0.60, 0.35, along) if name == "tongue" else 0.0
    colour = mix(colour, (240, 228, 216), 0.75 * step(0.20, 0.08, rim - across - broad))
    if name == "tongue":
        colour = mix(colour, (236, 212, 202), 0.6 * step(0.30, 0.18, across) * step(0.25, 0.35, along) * step(0.85, 0.65, along))
    # The lips: whatever shows through the cleft of the closed mouth has their colour.
    front = 0.20 if name == "palate" else 0.30
    lip = np.maximum(step(front, front - 0.06, along), step(0.19, 0.13, rim - across - broad) * step(0.98, 0.88, along))
    return mix(colour, ramp(along, [0.0, 0.2, 0.45, 0.66], [(142, 132, 112), (130, 120, 102), (108, 98, 86), (78, 68, 60)]), lip)


def paint_eye(attrs):
    """Golden brown iris, darker above and at its edge, round a wide pupil, and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.5, 0.9], [(186, 146, 80), (158, 118, 60), (120, 90, 48), (82, 66, 40)])
    colour = mix(colour, (104, 76, 38), 0.60 * step(0.74, 0.92, radius))
    colour = np.where((radius < 0.62)[..., None], (214, 172, 96), colour)
    colour = np.where((radius < 0.53)[..., None], (20, 17, 18), colour)
    colour = np.where((radius > 0.93)[..., None], (50, 46, 36), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.095)[..., None], (250, 250, 246), colour)
    return colour, radius <= 1.0


def fin_map(p, q, rays):
    """The map of a fin that also knows the place of each point itself."""
    result = paintkit.FinMap(p, q, rays)
    result.p, result.q = p, q
    return result


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.0155):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def paint_caudal(m):
    """The tones of the flank run out into the fin, on some rays further than on others. The fin is brown at
    its base, with a warm glow between the middle rays, and nearly black along its edges."""
    share = np.clip(np.where(m.inside, 1 - m.position, (top(JOINTS[2]) - m.q) / (top(JOINTS[2]) - bot(JOINTS[2]))), 0, 1)
    flank = mix(ramp(share, *BACK_TO_BELLY), (112, 101, 78), 0.52)
    # The fin stands upright: it gets less light than the back before it and more than the belly.
    flank *= np.interp(share, [0.0, 0.12, 0.30, 0.62, 0.80, 1.0], [1.22, 1.08, 0.92, 0.86, 0.82, 0.78])[..., None]
    membrane = ramp(m.along, [0.0, 0.30, 0.62, 0.85, 1.0], [(112, 99, 73), (90, 78, 58), (69, 60, 48), (48, 44, 40), (35, 34, 33)])
    middle = 1 - np.abs(2 * np.clip(m.position, 0, 1) - 1)
    membrane = mix(membrane, (122, 84, 50), 0.40 * step(0.15, 0.55, middle) * step(0.15, 0.35, m.along) * step(0.86, 0.60, m.along) * step(0.25, 0.65, noise(m.position * 9, m.along * 2, 36)))
    membrane = mix(membrane, (44, 41, 39), 0.62 * step(0.24, 0.06, middle))
    membrane *= (1 + 0.16 * (noise(m.position * 14, m.along * 5, 33) - 0.5))[..., None]
    round_ = 1 - (2 * np.clip(m.position, 0, 1) - 1) ** 2  # the scales reach furthest out in the middle: a round end, dark before the skin is cut off
    end = -0.02 + 0.115 * round_ + 0.07 * (paintkit.cell_random(m.cell, 0, 42) - 0.5) + 0.03 * np.abs(m.across - 0.5)
    colour = mix(flank, membrane, step(end - 0.08, end + 0.08, m.along))
    colour = rays_of(m, colour, (48, 43, 38), 0.50 * step(0.02, 0.30, m.along) * step(1.05, 0.70, m.along))
    # the lateral line runs on to the edge of the fin
    colour = mix(colour, (126, 112, 84), 0.26 * (np.abs(m.q - AXIS) < 0.019) * (m.along < 0.85))
    return colour, m.inside & (m.along <= 1 - 0.016 * np.sin(np.pi * m.across))


def tail_cut(mask, attrs, tail_rays):
    """Where the skin on the wedge of the tail is cut away: a round line, as the scales end on the rays of the living fish."""
    d, y = attrs[..., 2] + LENGTH / 2, attrs[..., 1]
    fan = fin_map(d, y, tail_rays)
    middle = 1 - np.clip(np.abs(y - AXIS) / 0.90, 0, 1) ** 2
    limit = TAIL_CUT[0] + (TAIL_CUT[1] - TAIL_CUT[0]) * middle + 0.05 * (paintkit.cell_random(fan.cell, np.floor(fan.across * 2), 43) - 0.5)
    return mask & (d > limit)


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_spines(m):
    """First dorsal fin: smoky membrane, deeply notched behind each of the strong pale spines."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(104, 98, 86), (128, 124, 114), (66, 63, 60)])
    colour *= (1 + 0.10 * (noise(m.position * 14, m.along * 4, 21) - 0.5) - 0.24 * step(0.14, 0.0, m.along))[..., None]
    colour *= (1 - 0.18 * step(0.35, 0.0, m.across) * (m.along > 0.1))[..., None]  # the membrane lies in the shade of the spine before it
    spines = (m.ray < np.interp(m.along, [0.0, 1.0], [0.042, 0.020])) & (m.along <= 1.0) & (m.along > -0.1)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(200, 197, 180), (210, 208, 194), (174, 172, 158)]), colour)
    limit = np.interp(m.across, [0.0, 0.2, 0.6, 1.0], [0.95, 0.80, 0.66, 0.70])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, base, tip, ray, seed, edge=None, spines=0, depth=0.02, branch=0.5):
    """A soft-rayed fin, optionally with a darker edge and, in front, pale spines."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [base, mix(np.array(base, float), tip, 0.5), tip])
    colour *= (1 + 0.12 * (noise(m.position * 12, m.along * 5, seed) - 0.5) - 0.18 * step(0.13, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray, 0.50, branch)
    if edge:
        colour = mix(colour, edge, 0.75 * step(0.78, 0.98, m.along))
    if spines:
        front = (m.ray < 0.030) & (m.position < (spines - 0.5) / (m.count - 1)) if spines > 0 else (m.ray < 0.030) & (m.position > 1 + (spines + 0.5) / (m.count - 1))
        colour = np.where(front[..., None], (182, 186, 178), colour)
    return colour, m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m: paint_soft(m, (112, 97, 72), (66, 59, 50), (46, 42, 38), 31, edge=(40, 38, 36), spines=1),
    "anal": lambda m: paint_soft(m, (130, 114, 88), (62, 55, 48), (46, 42, 39), 32, edge=(38, 36, 35), spines=-3),
    "caudal": paint_caudal,
    "pectoral": lambda m: paint_soft(m, (188, 166, 120), (150, 136, 106), (108, 96, 74), 34, edge=(112, 102, 84), branch=0.6),
    "pelvic": lambda m: paint_soft(m, (196, 187, 164), (152, 143, 122), (118, 110, 92), 35, edge=(100, 92, 78), spines=1, branch=0.4),
}


# ---------------------------------------------------------------------------------------------
# The young, 3 to 10 cm: dark brown, mottled with pale blotches, and a cream stripe along the middle line from the
# snout to the first dorsal fin. The blotches are drawn on the side view, (d, y), so that they run on over joints and fins.

YOUNG_BACK_TO_BELLY = ([0.00, 0.20, 0.45, 0.70, 0.88, 1.00], [(76, 60, 46), (88, 69, 52), (100, 79, 59), (126, 104, 80), (174, 154, 126), (204, 188, 160)])
YOUNG_DARK = (38, 30, 27)
CREAM = (255, 246, 214)
BLOTCH = (246, 234, 206)
# Half width of the stripe along the skin: a point on the snout, widest on the nape, ending at the first spine.
STRIPE = ([0.27, 0.60, 1.50, 3.00, 4.20, 4.92, 5.10], [0.16, 0.22, 0.31, 0.39, 0.37, 0.24, 0.0])


def blotches(d, y):
    """Strength 0..1 of the pale blotches: ragged clouds, some faint and some strong, more of them low on the
    flank and behind."""
    bend = 0.35 * (noise(d * 1.1, y * 1.3, 81) - 0.5)
    cloud = 0.50 * noise(d * 1.05 + bend + 3.0, y * 1.55 - bend, 82) + 0.32 * noise(d * 2.7, y * 2.9, 83) + 0.18 * noise(d * 6.5, y * 6.0, 87)
    share = np.clip((top(np.minimum(d, 11.7)) - y) / (top(np.minimum(d, 11.7)) - bot(np.minimum(d, 11.7))), 0, 1)
    needed = np.interp(share, [0.0, 0.15, 0.35, 0.60, 0.85, 1.0], [0.78, 0.68, 0.57, 0.52, 0.53, 0.56]) - np.interp(d, [3.5, 6.0, 9.0], [-0.03, 0.0, 0.04])
    return step(needed - 0.03, needed + 0.07, cloud) * (0.55 + 0.45 * step(0.35, 0.65, noise(d * 1.6, y * 1.8, 88)))


def young_coat(d, y):
    """Colour of the tail at a place of the side view, for the skin of the stalk and for the fin that goes on from it."""
    share = np.clip((top(np.minimum(d, 11.7)) - y) / (top(np.minimum(d, 11.7)) - bot(np.minimum(d, 11.7))), 0, 1)
    colour = mix(ramp(share, *YOUNG_BACK_TO_BELLY), (80, 63, 49), step(10.4, 11.9, d))
    return mix(colour, BLOTCH, 0.92 * blotches(d, y))


def from_middle(mask, x, y, d, k):
    """Distance along the skin from the middle line of the back, whose height is read off the skin itself."""
    ridge = mask & (k < 0.12)
    order = np.argsort(d[ridge])
    return np.hypot(x, np.interp(d, d[ridge][order], y[ridge][order]) - y)


def paint_young_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(np.clip(t + 0.06 * (noise(d * 1.3, t * 4, 1) - 0.5), 0, 1), *YOUNG_BACK_TO_BELLY)
    colour = mix(colour, young_coat(d, y), step(10.2, 11.2, d))
    pale = blotches(d, y) * step(0.10, 0.20, t) * step(3.3, 4.2, d)
    colour = mix(colour, BLOTCH, 0.92 * pale)
    colour *= np.interp(k, *FACET_EASE)[..., None]
    # Scales only as a faint net, dark at the root, so that the blotches stay clear.
    rim, root, chance = scales(d, scale_rows(mask, d, y, ys))
    colour *= (1 + (ring > GILL_RING) * step(12.4, 11.9, d) * (0.07 * rim - 0.13 * root + 0.05 * (chance - 0.5)))[..., None]
    on_back = ((d > 4.88) & (d < 7.32)) | ((d > 7.78) & (d < 10.05))
    colour *= (1 - 0.24 * (t < 0.0085) * on_back)[..., None]
    # shadow under the edge of the gill cover, a dark axil under the pectoral fin
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.42 * step(0.26, 0.02, behind) * step(0.8, 1.8, k) * step(7.8, 6.6, k))[..., None]
    colour = mix(colour, YOUNG_DARK, 0.45 * step(1.0, 0.2, np.hypot((d - 4.30) / 0.18, (y - 1.64) / 0.29)))

    head = paint_young_head(x, y, d, k, ring, t)
    colour = np.where((ring <= GILL_RING)[..., None], head, colour)
    # The stripe, over head and nape alike, set off by a darker seam.
    away = from_middle(mask, x, y, d, k) + 0.05 * (noise(d * 2.2, 0.5 + 0 * d, 84) - 0.5)
    half = np.interp(d, *STRIPE)
    colour = mix(colour, YOUNG_DARK, 0.55 * step(half + 0.26, half + 0.06, away) * step(5.3, 4.8, d) * (k < 3))
    return mix(colour, CREAM, 0.96 * step(half + 0.025, half - 0.015, away) * (k < 3) * (d < 5.1))


def paint_young_head(x, y, d, k, ring, t):
    """Dark brown like the trunk, with pale flecks on cheek and gill cover, and the relief of the adult's head."""
    colour = ramp(t, *YOUNG_BACK_TO_BELLY)
    # the upper jaw has no throat below it: colour it by height
    colour = mix(colour, (88, 69, 52), step(4.0, 3.0, ring) * (y > mouth(d) - 0.04))
    colour *= (1 + 0.14 * (noise(d * 3.5, y * 4, 85) - 0.5))[..., None]
    colour *= np.interp(k, *FACET_EASE)[..., None]
    side = step(0.14, 0.24, t)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = mix(colour, BLOTCH, 0.50 * step(0.54, 0.68, 0.6 * noise(d * 1.7 + 1.0, y * 2.2, 86) + 0.4 * noise(d * 4.5, y * 4.5, 89)) * side * step(1.6, 2.2, d) * step(2.6, 2.3, y))
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    cover = ring > PREOPERCLE
    colour = mix(colour, (164, 142, 112), 0.45 * step(2.95, 2.45, y) * side * (~cover) * step(0.095, 0.030, edge))
    colour = mix(colour, YOUNG_DARK, 0.45 * step(PREOPERCLE + 1.60, PREOPERCLE + 0.95, ring) * cover * side * step(0.92, 0.62, t))
    colour = mix(colour, YOUNG_DARK, 0.55 * step(0.40, 0.12, GILL_RING - ring) * step(1.9, 2.7, k) * step(7.8, 7.0, k))
    cleft = mouth(d)
    colour = mix(colour, (170, 146, 112), 0.65 * (d < 1.90) * (y < cleft + 0.130) * (y > cleft) * (k > 2.9))
    colour = mix(colour, YOUNG_DARK, 0.60 * (d < 1.90) * step(0.050, 0.020, y - cleft) * (k > 3))
    colour = mix(colour, YOUNG_DARK, 0.60 * step(1.50, 1.16, socket) * (k > 2.3))
    for at, size in (((0.795, 2.005), 0.036), ((0.700, 1.945), 0.026)):
        colour = mix(colour, YOUNG_DARK, 0.85 * (np.hypot(d - at[0], y - at[1]) < size) * (k > 1.5))
    return colour


def paint_young_jaw(attrs):
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.35, 2.0, 3.0, 5.0], [(128, 106, 82), (150, 126, 98), (128, 105, 80), (146, 122, 94), (170, 148, 120)])
    return colour * (1 + 0.14 * (noise(d * 5, k * 3, 7) - 0.5))[..., None]


def paint_young_maxilla(attrs):
    return paint_maxilla(attrs) * (0.66, 0.57, 0.48)


def paint_young_eye(attrs):
    """As the adult's, the iris a little brighter: on so dark a head it would be lost."""
    colour, shown = paint_eye(attrs)
    radius = np.hypot(attrs[..., 0], attrs[..., 1]) / EYE["radius"]
    return np.where(((radius >= 0.53) & (radius <= 0.93))[..., None], np.minimum(colour * 1.18 + 10, 255), colour), shown


def young_fin(m, alpha, seed, pale=0.0):
    """Dark brown fins with pale patches and rays; `pale` lightens the paired ones."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(86, 68, 52), (76, 60, 48), (52, 42, 37)])
    patch = step(0.52, 0.66, 0.65 * noise(m.position * 4 + 0.4, m.along * 2.6, seed) + 0.35 * noise(m.position * 11, m.along * 6, seed + 10)) * step(1.0, 0.86, m.along)
    colour = mix(colour, (214, 194, 160), pale + (0.56 - pale) * patch)
    return rays_of(m, colour, (134, 112, 86), 0.38), alpha


def paint_young_caudal(m):
    """Goes on from the stalk without a step, blotches and all, and darkens towards its edge."""
    colour = mix(young_coat(m.p, m.q), (50, 40, 36), 0.85 * step(0.74, 0.96, m.along))
    return rays_of(m, colour, (42, 34, 30), 0.34 * step(0.05, 0.30, m.along)), paint_caudal(m)[1]


YOUNG_FIN_PAINTERS = {
    "dorsal_1": lambda m: young_fin(m, paint_spines(m)[1], 91),
    "dorsal_2": lambda m: young_fin(m, FIN_PAINTERS["dorsal_2"](m)[1], 92),
    "anal": lambda m: young_fin(m, FIN_PAINTERS["anal"](m)[1], 93),
    "caudal": paint_young_caudal,
    "pectoral": lambda m: young_fin(m, FIN_PAINTERS["pectoral"](m)[1], 94, pale=0.25),
    "pelvic": lambda m: young_fin(m, FIN_PAINTERS["pelvic"](m)[1], 95),
}


def paint(model, parts, young=False):
    """The texture of the adult, or of the young: the same parts at the same places in other colours."""
    faces = model.faces()
    tail_rays = parts["caudal"].rays
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_young_skin(mask, attrs) if young else paint_skin(mask, attrs, tail_rays)),
                          ("jaw", lambda mask, attrs: (paint_young_jaw if young else paint_jaw)(attrs)),
                          ("maxilla", lambda mask, attrs: (paint_young_maxilla if young else paint_maxilla)(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
        if name == "skin":
            cut = tail_cut(mask, attrs, tail_rays)
            skin = mask
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # with the cut skin goes the bleeding round it
    alpha &= ~cut & (skin | ~paintkit.bleed(colour, cut, 3)[1])
    for name in ("palate", "tongue"):
        px, py = LAYOUT[name]
        colour[py:py + INSIDE[1], px:px + INSIDE[0]], alpha[py:py + INSIDE[1], px:px + INSIDE[0]] = paint_inside(name), True
    for name, plain in (("gills", (46, 38, 36) if young else (66, 62, 60)), ("fold", (84, 66, 56) if young else (124, 106, 100))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = (paint_young_eye if young else paint_eye)(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in (YOUNG_FIN_PAINTERS if young else FIN_PAINTERS).items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(fin_map(p, q, parts[name].rays))
        inside = True if name == "dorsal_1" else within(p, q, parts[name])
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the heavy tail hardly sways, the fish breathes.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 1.2, 50), ("tail", 2.2, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 2, l + 80), s * (-8 + 14 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.08 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at half a length a second: 1.2 slow beats. The heavy front stays calm, the broad tail sweeps far.
    swim = animkit.Clip(0.833, 18)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 5.0, 50), ("tail", 9.5, 105), ("caudal_fin", 14.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (13 + 2 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (6, sign * 6, 0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.72, 1))  # half folded
    clips["swim"] = swim

    # Fleeing: 3.5 powerful beats a second, the spines laid down, the paired fins pressed on.
    dart = animkit.Clip(0.286, 10)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 10.0, 50), ("tail", 15.5, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 17, 0))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 12, sign * -52))  # flat under the belly
    dart.hold("dorsal_fin_1", "scale", (1, 0.20, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.85, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(2.0, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -1.06 - LIFT + 0.50 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -15), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (10 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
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
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 2, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(fish, fin_parts, young=True))
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
