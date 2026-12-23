"""Nile perch (Lates niloticus): model, texture and animations.

    python tools/species/nile_perch.py            writes the three asset files
    python tools/species/nile_perch.py --layout   writes a texture that shows the layout instead

An adult of 100 cm total length at real size: 16 units to the block, so 16 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
with the belly at 0.2, and LIFT raises the finished fish so that its fins stay above the origin.
Proportions are measured on two photographs taken from the side, one of them with a ruler, and the
means are used where they differ: head 30 % of the total length, greatest depth 28 %, tail stalk 11 %,
first dorsal fin from 38 to 54 %, second from 55 to 71 %, anal fin from 63 to 73 %. The raised fins
follow photographs of fish just caught.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "nile_perch"
WIDTH, HEIGHT = 512, 512
DENSITY = 37        # texels per unit: a texel is about 1.7 mm of fish
EYE_DENSITY = 62
LENGTH = 16.0
LIFT = 0.40


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (4.20, 3.945, 0.262, 1.110),
    (5.00, 4.360, 0.225, 1.185),
    (5.80, 4.580, 0.205, 1.235),
    (6.60, 4.665, 0.200, 1.250),
    (7.60, 4.620, 0.200, 1.215),
    (8.70, 4.410, 0.215, 1.100),
    (9.60, 4.090, 0.275, 0.965),
    (10.30, 3.735, 0.405, 0.835),
    (11.00, 3.330, 0.680, 0.690),
    (11.60, 3.040, 0.920, 0.560),
    (12.30, 2.885, 1.070, 0.410),
    (13.00, 2.880, 1.060, 0.235),
    (14.20, 2.880, 1.060, 0.235),
])
JOINTS = (8.70, 11.60, 13.00)       # body | rear | tail | caudal fin
AXIS = 1.97                         # height of the middle of the tail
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
# The upper profile is hollow behind the eye, at rings 3 and 4, and rises steeply to the hump after it.
HEAD = [
    [(0.160, 0.000, 1.860), (0.180, 0.120, 1.850), (0.240, 0.215, 1.815), (0.320, 0.280, 1.755), (0.360, 0.315, 1.640),
     (0.360, 0.220, 1.645), (0.300, 0.140, 1.650), (0.250, 0.070, 1.650), (0.230, 0.000, 1.650)],
    [(0.620, 0.000, 2.080), (0.620, 0.185, 2.065), (0.620, 0.325, 2.010), (0.620, 0.395, 1.900), (0.620, 0.485, 1.555),
     (0.620, 0.340, 1.580), (0.620, 0.220, 1.610), (0.620, 0.110, 1.625), (0.620, 0.000, 1.630)],
    [(1.250, 0.000, 2.375), (1.250, 0.215, 2.362), (1.250, 0.375, 2.318), (1.250, 0.462, 2.225), (1.250, 0.690, 1.385),
     (1.250, 0.470, 1.420), (1.250, 0.300, 1.470), (1.250, 0.150, 1.500), (1.250, 0.000, 1.510)],
    # corner of the mouth: the last points are the lower jaw
    [(2.050, 0.000, 2.660), (2.050, 0.260, 2.650), (2.050, 0.465, 2.612), (2.050, 0.560, 2.530), (2.050, 0.870, 1.180),
     (2.050, 0.850, 0.940), (2.050, 0.680, 0.690), (2.050, 0.380, 0.520), (2.050, 0.000, 0.475)],
    # the hollow of the nape, and the cheek
    [(2.620, 0.000, 2.875), (2.620, 0.305, 2.860), (2.620, 0.560, 2.795), (2.620, 0.715, 2.655), (2.620, 0.985, 1.600),
     (2.600, 0.960, 1.050), (2.540, 0.775, 0.665), (2.450, 0.430, 0.435), (2.400, 0.000, 0.392)],
    [(3.060, 0.000, 3.140), (3.070, 0.345, 3.120), (3.100, 0.640, 3.035), (3.120, 0.835, 2.830), (3.140, 1.075, 1.850),
     (3.090, 1.035, 1.165), (2.940, 0.825, 0.660), (2.780, 0.465, 0.385), (2.700, 0.000, 0.345)],
    # edge of the preopercle, sweeping forward to the throat, then the crease behind it
    [(3.440, 0.000, 3.425), (3.470, 0.385, 3.400), (3.530, 0.715, 3.290), (3.600, 0.945, 3.000), (3.680, 1.150, 2.080),
     (3.590, 1.100, 1.270), (3.310, 0.865, 0.680), (3.070, 0.490, 0.355), (2.980, 0.000, 0.315)],
    [(3.660, 0.000, 3.595), (3.700, 0.405, 3.570), (3.760, 0.735, 3.445), (3.840, 0.935, 3.110), (3.930, 1.080, 2.150),
     (3.830, 1.035, 1.300), (3.530, 0.830, 0.690), (3.260, 0.475, 0.345), (3.150, 0.000, 0.300)],
    # the gill cover's edge with its point
    [(4.200, 0.000, 3.945), (4.220, 0.435, 3.918), (4.280, 0.805, 3.775), (4.440, 1.065, 3.400), (4.880, 1.205, 2.490),
     (4.740, 1.180, 1.540), (4.330, 0.965, 0.830), (3.880, 0.555, 0.375), (3.660, 0.000, 0.278)],
]
STEP = (0.0, 0.0, 0.035, 0.090, 0.120, 0.120, 0.085, 0.030, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, and of the painted end of the cleft behind its corner."""
    return np.interp(d, [0.36, 0.62, 1.25, 2.05, 2.40], [1.640, 1.555, 1.385, 1.180, 1.060])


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
    end[:, 2] += 0.84
    return [
        *head,
        shoulder,
        section([5.30, 5.31, 5.36, 5.46, 5.72, 5.66, 5.36, 5.00, 4.84], BODY_SHAPE),
        section(6.55, BODY_SHAPE),
        section(7.65, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(9.60, BODY_SHAPE),
        section(10.60, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(12.30, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 8, 13, 16, 18
EYE = dict(d=1.640, y=2.075, radius=0.280)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 330), "dorsal_1": (130, 214), "dorsal_2": (250, 214), "anal": (396, 214), "pelvic": (250, 330),
          "pectoral": (130, 330), "jaw": (2, 222), "eye": (2, 2), "maxilla": (48, 2), "palate": (340, 330), "tongue": (376, 330), "gills": (412, 330), "fold": (424, 330)}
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
    # Eight strong spines: the first a stub, the third by far the strongest and highest.
    bases = np.array([6.10, 6.36, 6.68, 7.04, 7.42, 7.80, 8.18, 8.54])
    lengths = [0.34, 0.82, 1.78, 1.66, 1.40, 1.10, 0.80, 0.52]
    angles = np.radians([22, 26, 30, 36, 42, 48, 53, 58])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    # The second dorsal fin: a rounded lobe that leans backwards.
    bases = np.linspace(8.84, 11.36, 14)
    tips = along_contour([(9.34, 4.98), (9.76, 5.34), (10.28, 5.52), (10.86, 5.42), (11.40, 5.08), (11.86, 4.58), (12.18, 4.02), (12.24, 3.58), (12.10, 3.30)], 14)
    dorsal_2 = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, tips)]
    bases = np.linspace(10.06, 11.62, 11)
    tips = [(10.34, 0.110), (10.62, -0.080), *along_contour([(10.92, -0.200), (11.34, -0.260), (11.78, -0.180), (12.14, 0.050), (12.38, 0.380), (12.42, 0.740)], 9)]
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: broad and rounded.
    half = along_contour([(LENGTH, 0.0), (15.97, 0.36), (15.87, 0.78), (15.68, 1.18), (15.38, 1.54), (14.98, 1.80), (14.56, 1.90)], 9)
    tips = [(d, AXIS - h) for d, h in half[:0:-1]] + [(d, AXIS + h) for d, h in half]
    caudal = [((13.06, AXIS + 0.80 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(1.80, 0.560), (2.04, 0.400), (2.16, 0.140), (2.12, -0.160), (1.92, -0.460), (1.58, -0.680), (1.18, -0.760), (0.82, -0.680)], 14)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.240, -0.240, 14), tips)]
    tips = along_contour([(1.56, 0.300), (1.80, 0.160), (1.86, -0.060), (1.72, -0.340), (1.40, -0.540), (0.98, -0.560)], 8)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.150, -0.150, 8), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 4, 7], pad=0.05, embed=0.24),
        "dorsal_2": Fin(dorsal_2, [0, 2, 5, 8, 11, 13], pad=0.05, embed=0.24),
        "anal": Fin(anal[::-1], [0, 3, 6, 8, 10], pad=0.05, embed=0.24),
        "caudal": Fin(caudal, [0, 2, 4, 6, 8, 10, 12, 14, 16], pad=0.05, embed=0.36),
        "pectoral": Fin(pectoral, [0, 2, 5, 8, 11, 13], pad=0.05, embed=0.16),
        "pelvic": Fin(pelvic, [0, 2, 4, 7], pad=0.05, embed=0.14),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([1.050, 1.500, z(4.94)])
PECTORAL_ALONG = unit([0.44, -0.06, 0.89])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.430, 0.360, z(5.30)])
PELVIC_ALONG = unit([0.24, -0.20, 0.94])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. It juts out beyond the upper one.
JAW = [(0.000, 0.205, 1.690, 1.490), (0.200, 0.372, 1.685, 1.260), (0.620, 0.520, 1.575, 1.020), (1.250, 0.700, 1.385, 0.735), (2.100, 0.890, 1.150, 0.450)]
JAW_PIVOT = np.array([0.0, 1.130, z(2.14)])
GAPE = 30  # degrees of a wide strike

# The maxilla, the plate that widens to its end just behind the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.70, 1.690), (0.70, 1.550), 0.015), ((1.30, 1.590), (1.28, 1.350), 0.040), ((1.84, 1.490), (1.78, 1.120), 0.052), ((2.16, 1.390), (2.04, 1.000), 0.050), ((2.30, 1.240), (2.20, 1.020), 0.036)]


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
    model.bone("root", None, (0, 2.40, 0))
    body = model.bone("body", "root", (0, 2.40, z(5.8)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(6.10), z(6.10)))
    model.bone("dorsal_fin_2", "rear", (0, top(8.84), z(8.84)))
    model.bone("anal_fin", "rear", (0, bot(10.06), z(10.06)))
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
        return [(x + 1 + (INSIDE[0] - 2) * np.clip((p[2] - z(0)) / 2.15, 0, 1), y + 1 + (INSIDE[1] - 2) * np.clip(abs(p[0]) / 0.90, 0, 1)) for p in points]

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
    lip = np.array([0.750, 1.262, z(1.78)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.715, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        fold = [p * (side, 1, 1) for p in (np.array([0.800, 1.150, z(2.04)]), lip, folded)]
        jaw.add(fold, patch("fold", 3), outward=(side, 0, 0), island="tongue")

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        on_skin = max(y, float(mouth(d)) + 0.008) if d < 2.05 else y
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
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 3), (3, 3), (3, 4), (2, 4))])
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

BACK_TO_BELLY = ([0.00, 0.08, 0.16, 0.23, 0.30, 0.375, 0.48, 0.62, 0.80, 1.00],
                 [(57, 51, 34), (70, 63, 42), (98, 88, 59), (139, 127, 90), (192, 180, 142), (230, 220, 190), (244, 233, 202), (246, 234, 202), (250, 239, 212), (253, 244, 224)])
DARK = (48, 43, 32)
WHITE = (253, 250, 240)
TAIL_CUT = (13.30, 13.72)  # the skin ends on the fin in a round line, at the first length on its edges and at the second in the middle
# The scales overlap like roof tiles: texels between two scales of a row, between two rows, and how far a scale spreads to its sides.
SCALE_LENGTH, SCALE_ROW, SCALE_SPREAD = 6, 4, 5.2


def scale_tile():
    """The piece of the net of scales that repeats, two rows high. Every texel belongs to the foremost scale that
    covers it, as each lies on those behind; it knows its light or shade -1..1, and which scale that is."""
    shade, owner = np.zeros((2 * SCALE_ROW, SCALE_LENGTH)), np.zeros((2 * SCALE_ROW, SCALE_LENGTH, 2), int)
    for v in range(2 * SCALE_ROW):
        for u in range(SCALE_LENGTH):
            best = None
            for row in range(-1, 4):
                across = (v + 0.5 - (row + 0.5) * SCALE_ROW) / SCALE_SPREAD
                if abs(across) >= 1:
                    continue
                for column in range(-3, 3):
                    front = column * SCALE_LENGTH + row % 2 * SCALE_LENGTH / 2
                    behind = front + SCALE_LENGTH * (1 - across ** 2) - (u + 0.5)  # how far the rear edge lies behind this texel
                    if behind > 0 and (best is None or front < best[0]):
                        best = front, behind, row, column
            _, behind, row, column = best
            shade[v, u] = np.interp(behind, [0.6, 1.2, 2.2, 3.2, 4.6, 6.0], [-1.0, -0.65, 0.25, 0.75, 0.60, 0.15])
            owner[v, u] = row, column
    return shade, owner


SCALE, SCALE_OWNER = scale_tile()
# The game shades each facet as a whole; this takes the edge off the steps between them.
FACET_EASE = ([0.0, 1.0, 1.96, 2.04, 2.96, 3.04, 3.96, 4.04, 4.96, 5.04, 5.45, 5.96, 6.04, 7.0, 8.0], [0.94, 0.97, 0.93, 1.06, 0.94, 1.06, 0.97, 1.03, 0.93, 1.04, 0.97, 0.80, 1.04, 1.03, 1.0])


def lateral_line(d):
    """Height of the lateral line: it follows the arch of the back and comes down to the middle of the tail."""
    return np.interp(d, [4.4, 5.4, 6.6, 7.8, 9.0, 10.2, 11.4, 12.4, 13.4], [3.42, 3.44, 3.36, 3.12, 2.78, 2.42, 2.14, 2.00, 1.97])


def scales(xs, ys):
    """Light and shade -1..1 of the net of scales, and a random number for each scale."""
    rows, columns = SCALE.shape
    u, v = xs % columns, ys % rows
    row, column = ys // rows * 2 + SCALE_OWNER[v, u, 0], xs // columns + SCALE_OWNER[v, u, 1]
    return SCALE[v, u], paintkit.cell_random(column, row, 5)


def paint_skin(mask, attrs, tail_rays):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    colour = ramp(np.clip(t + 0.06 * (noise(d * 1.2, t * 4, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    # The silver of a living fish is never plain: a gleam of gold above, a breath of lilac and gold lower down, in long clouds,
    # and the light lies on it in bands, bright along the upper flank and a hint of steel under it.
    cloud = noise(d * 0.42, t * 5, 2)
    upper, lower = step(0.10, 0.24, t) * step(0.52, 0.36, t), step(0.30, 0.44, t) * step(0.86, 0.66, t)
    colour *= 1 + (upper * step(0.30, 0.75, cloud))[..., None] * np.array([0.012, -0.012, -0.080])
    colour *= 1 + (lower * step(0.60, 0.20, cloud))[..., None] * np.array([0.0, -0.034, 0.018]) + (lower * step(0.55, 0.90, cloud))[..., None] * np.array([0.0, -0.022, -0.085])
    bend = t + 0.05 * (noise(d * 0.5, 3.5, 4) - 0.5)
    colour = mix(colour, (255, 248, 226), 0.55 * step(0.055, 0.015, np.abs(bend - 0.375)) * step(12.8, 11.0, d))
    colour *= 1 - step(0.10, 0.02, np.abs(bend - 0.53))[..., None] * np.array([0.070, 0.070, 0.065])
    colour = mix(colour, (70, 84, 66), 0.22 * step(0.17, 0.05, t) * step(0.35, 0.75, noise(d * 0.9, t * 6, 3)))  # blue-green gloss of the back
    colour *= np.interp(t, [0.0, 0.05, 0.14], [0.86, 0.95, 1.0])[..., None]
    colour *= np.interp(k, *FACET_EASE)[..., None]

    # Scales: a net of dark rims, strong down to the middle of the flank, fading to the belly, and glints on some of them.
    net, chance = scales(xs, ys)
    strength = np.interp(t, [0.0, 0.10, 0.30, 0.50, 0.76, 0.98], [0.20, 0.27, 0.25, 0.18, 0.12, 0.0])
    colour *= (1 + strength * net + 0.13 * step(0.94, 0.6, t) * (chance - 0.5))[..., None]
    shine = step(0.04, 0.13, t) * step(0.42, 0.28, t) * (net > 0.5) * (0.2 + 0.8 * chance)
    colour = mix(colour, (246, 224, 162), 0.38 * shine)

    # The lateral line: dark, with a pale tube beside it.
    off = y - lateral_line(d)
    colour = mix(colour, (244, 234, 206), 0.22 * (np.abs(off + 0.028) < 0.016) * (d < 13.3))
    colour *= (1 - 0.36 * (np.abs(off) < 0.019) * (d < 13.3))[..., None]

    # Where fins stand on the body.
    on_back = ((d > 6.05) & (d < 8.66)) | ((d > 8.80) & (d < 11.50))
    colour *= (1 - 0.24 * (t < 0.0085) * on_back)[..., None]
    colour = mix(colour, (124, 116, 96), 0.30 * step(0.955, 0.995, t) * step(10.0, 10.2, d) * step(11.8, 11.6, d))
    # The end of the tail stalk darkens towards the fin.
    colour = mix(colour, (112, 104, 82), 0.34 * step(12.35, 13.15, d + 0.25 * np.abs(y - AXIS)))
    # On the wedge at the end of the tail the skin takes on the paint of the fin under it, ray by ray.
    fan = fin_map(d, y, tail_rays)
    colour = mix(colour, paint_caudal(fan)[0], step(12.86, 13.30, d + 0.24 * (paintkit.cell_random(fan.cell, 0, 41) - 0.5)))
    # The wedge stands steeper than the stalk before it: darker than its back, lighter than its belly; this evens the step out where
    # they meet and fades towards the fin. Only its narrow upper edge stays darker, as it faces the light.
    colour *= (1 + (d > JOINTS[2]) * step(13.76, 13.32, d) * (np.interp(k, [1.0, 1.05, 2.4, 3.2, 5.0, 6.0, 6.95, 7.0], [1.0, 1.26, 1.15, 1.0, 1.0, 0.90, 0.88, 1.0]) - 1))[..., None]
    colour *= (1 - 0.46 * step(13.00, 13.20, d) * (k < 1.0))[..., None]
    # shadow under the edge of the gill cover, the bright shoulder girdle behind it, a dark axil under the pectoral fin
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, WHITE, 0.40 * step(0.62, 0.40, behind) * step(3.6, 4.4, k) * step(7.6, 6.6, k))
    colour *= (1 - 0.50 * step(0.24, 0.02, behind) * step(0.8, 1.8, k) * step(7.8, 6.6, k))[..., None]
    colour = mix(colour, (126, 104, 84), 0.50 * step(1.0, 0.2, np.hypot((d - 5.06) / 0.20, (y - 1.48) / 0.34)))

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.028):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


HEAD_TO_THROAT = ([0.00, 0.10, 0.18, 0.26, 0.35, 0.46, 0.60, 0.78, 1.00],
                  [(58, 51, 33), (70, 62, 39), (98, 87, 56), (144, 131, 92), (190, 178, 140), (218, 208, 178), (234, 224, 199), (244, 236, 216), (252, 245, 229)])
# rear edge of the preopercle, from the upper cheek round to the throat
PREOPERCLE_EDGE = [(3.56, 3.12), (3.640, 2.60), (3.680, 2.08), (3.635, 1.65), (3.590, 1.27), (3.44, 0.94), (3.310, 0.68), (3.12, 0.44)]


def paint_head(mask, x, y, d, k, ring, t, xs, ys):
    """Dark olive crown, silver cheek and gill cover full of scales, white throat. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bt, by = block(d), block(t), block(y)
    head = ramp(t, *HEAD_TO_THROAT)
    # The upper jaw has no throat below it, so its own girth would paint its side white: colour it by height.
    roof = np.interp(d, [0.16, 0.62, 1.25, 2.05, 2.62], [1.860, 2.080, 2.375, 2.660, 2.875])
    snout = ramp((y - mouth(d)) / (roof - mouth(d)), [0.0, 0.16, 0.36, 0.56, 0.78, 1.0], [(216, 208, 186), (202, 192, 164), (162, 149, 114), (120, 108, 76), (80, 71, 46), (61, 54, 35)])
    head = np.where((ring < 3)[..., None], snout, mix(head, snout, step(3.95, 3.0, ring) * (y > mouth(d) - 0.04)))
    fleck = noise(bd * 4, bt * 15, 12)
    head *= (1 + 0.14 * (fleck - 0.5) + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    head *= np.interp(k, *FACET_EASE)[..., None]

    # the scales of the back run on over the nape
    net, chance = scales(xs, ys)
    head *= (1 + 0.24 * net * step(2.60, 3.30, d + 0.4 * (noise(bd * 3.5, bt * 14, 16) - 0.5)) * step(0.27, 0.20, t))[..., None]

    # A darker stroke behind the eye over the upper cheek and gill cover; below it warm silver.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    cover = ring > PREOPERCLE
    side = step(0.14, 0.24, t)
    sheen = step(0.40, 0.64, noise(bd * 3, by * 3.5, 14))
    head = mix(head, (112, 99, 66), 0.45 * step(0.42, 0.18, np.abs(y - np.interp(d, [2.0, 3.6, 4.6], [2.30, 2.78, 3.02])) + 0.16 * (fleck - 0.5)) * (d > 2.0) * side)
    head = mix(head, (246, 228, 172), 0.36 * sheen * side * step(1.0, 0.2, np.hypot((d - 2.75) / 0.85, (y - 1.75) / 0.75)))
    head = mix(head, (246, 234, 196), 0.45 * sheen * cover * step(1.0, 0.4, np.hypot((d - 4.25) / 0.46, (y - 1.90) / 0.75)))
    # Cheek and gill cover are scaled as well, more finely marked than the trunk.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    scaled = step(2.05, 2.60, d) * side * step(0.90, 0.70, t) * (socket > 1.3)
    head *= (1 + scaled * (0.13 * net + 0.06 * (chance - 0.5)))[..., None]
    # Relief: a pale rim on the preopercle, toothed below, with the spine at its corner, and the dark crease behind it.
    head = mix(head, WHITE, 0.42 * step(3.05, 2.45, y) * side * (~cover) * step(0.110, 0.035, edge))
    crease = step(PREOPERCLE + 1.60, PREOPERCLE + 0.95, ring) * cover
    head = mix(head, (116, 106, 82), 0.44 * crease * side * step(0.92, 0.62, t))
    head = mix(head, WHITE, 0.80 * line(d, y, [(3.58, 1.22), (3.86, 1.10)], 0.018, 0.014) + 0.45 * line(d, y, [(3.42, 0.92), (3.58, 0.84)], 0.012, 0.014) * cover)
    # The strong spine of the gill cover ends in its point.
    head = mix(head, WHITE, 0.45 * line(d, y, [(4.46, 2.58), (4.84, 2.50)], 0.012))
    head = mix(head, DARK, 0.34 * line(d, y, [(4.40, 2.525), (4.78, 2.435)], 0.010))
    rear = GILL_RING - ring
    head = mix(head, DARK, 0.52 * step(0.50, 0.16, rear + 0.16 * (noise(bd * 4.5, by * 4.5, 15) - 0.5)) * step(1.9, 2.7, k) * step(4.3, 3.5, k) * cover)
    head = mix(head, (222, 222, 212), 0.55 * step(0.12, 0.06, rear) * step(3.9, 4.3, k) * step(7.8, 7.2, k))  # pale skin along the edge
    # folds of the gill membrane under the cover
    head *= (1 - 0.13 * step(0.10, 0.04, np.abs(rear - 0.42)) * step(6.0, 6.5, k) * step(7.9, 7.5, k))[..., None]

    # Behind the corner of the mouth the colours of the lower jaw run on.
    below = step(2.70, 2.10, d) * step(0.0, -0.04, y - mouth(d)) * (ring >= 3)
    head = mix(head, (238, 237, 229), 0.7 * below)
    # Upper jaw: a pale lip and the dark cleft.
    cleft = mouth(d)
    head = mix(head, (222, 214, 200), 0.60 * (d < 2.05) * (y < cleft + 0.140) * (y > cleft) * (k > 2.9))
    head = mix(head, (92, 90, 80), 0.40 * (d < 0.80) * step(0.044, 0.014, np.abs(y - cleft - 0.165)) * (k > 2.6))
    head = mix(head, (110, 104, 98), 0.45 * (d < 2.05) * step(0.050, 0.020, y - cleft) * (k > 3))

    # The eye sits in a dark ring under the brow. Nostrils.
    head = mix(head, (72, 63, 42), 0.62 * step(1.42, 1.18, socket) * (k > 2.3))
    for at, size in (((1.130, 2.060), 0.044), ((0.960, 1.990), 0.030)):
        head = mix(head, (30, 32, 30), 0.85 * (np.hypot(d - at[0], y - at[1]) < size) * (k > 1.5))
    return head


def paint_jaw(attrs):
    """Whitish, the thick lip and the tip greyish pink."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.35, 2.0, 3.0, 5.0], [(214, 201, 174), (228, 218, 194), (237, 228, 206), (245, 237, 219), (252, 245, 229)])
    colour = mix(colour, (164, 156, 142), 0.60 * step(0.75, 0.20, d) * step(4.0, 1.6, k))
    colour = mix(colour, (150, 143, 130), 0.55 * step(0.30, 0.10, d))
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
    """Dark golden iris with a glowing orange ring round the wide pupil, and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.5, 0.9], [(190, 164, 104), (164, 136, 80), (124, 102, 62), (80, 70, 48)])
    colour = mix(colour, (96, 78, 44), 0.60 * step(0.72, 0.90, radius))
    colour = np.where((radius < 0.66)[..., None], (236, 172, 70), colour)
    colour = np.where((radius < 0.55)[..., None], (22, 14, 12), colour)
    colour = np.where((radius > 0.93)[..., None], (50, 50, 42), colour)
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
    """The tones of the flank run out into the black of the fin, on some rays further than on others."""
    share = np.clip(np.where(m.inside, 1 - m.position, (top(13.0) - m.q) / (top(13.0) - bot(13.0))), 0, 1)
    flank = mix(ramp(share, *BACK_TO_BELLY), (128, 118, 92), 0.30)
    # The fin stands upright: it gets less light than the back before it and more than the belly.
    flank *= np.interp(share, [0.0, 0.12, 0.30, 0.62, 0.80, 1.0], [1.40, 1.25, 1.06, 1.0, 0.94, 0.88])[..., None]
    net, _ = scales(np.floor(m.p * DENSITY).astype(int), np.floor(m.q * DENSITY).astype(int))
    flank *= (1 + 0.16 * net * step(0.28, 0.05, m.along))[..., None]
    grey = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(94, 90, 74), (78, 76, 66), (62, 62, 57), (47, 48, 46)])
    grey *= (1 + 0.14 * (noise(m.position * 12, m.along * 5, 33) - 0.5))[..., None]
    round_ = 1 - (2 * np.clip(m.position, 0, 1) - 1) ** 2  # the scales reach furthest out in the middle: a round end, dark before the skin is cut off
    end = -0.02 + 0.115 * round_ + 0.03 * (paintkit.cell_random(m.cell, 0, 42) - 0.5) + 0.03 * np.abs(m.across - 0.5)
    colour = mix(flank, grey, step(end - 0.11, end + 0.11, m.along))
    colour = rays_of(m, colour, (122, 124, 114), 0.42 * step(0.02, 0.30, m.along) * step(1.05, 0.70, m.along))
    # the lateral line runs on to the edge of the fin
    colour = mix(colour, (40, 43, 43), 0.45 * (np.abs(m.q - AXIS) < 0.019) * (m.along < 0.9))
    return colour, m.inside & (m.along <= 1 - 0.016 * np.sin(np.pi * m.across))


def tail_cut(mask, attrs, tail_rays):
    """Where the skin on the wedge of the tail is cut away: a round line, as the scales end on the rays of the living fish."""
    d, y = attrs[..., 2] + LENGTH / 2, attrs[..., 1]
    fan = fin_map(d, y, tail_rays)
    middle = 1 - np.clip(np.abs(y - AXIS) / 1.02, 0, 1) ** 2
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
    """First dorsal fin: bluish grey membrane, deeply notched behind each of the strong pale spines."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(112, 114, 106), (144, 149, 144), (80, 83, 80)])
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
    "dorsal_2": lambda m: paint_soft(m, (92, 87, 68), (70, 69, 60), (126, 121, 98), 31, edge=(47, 48, 45), spines=1),
    "anal": lambda m: paint_soft(m, (136, 128, 104), (78, 76, 66), (146, 140, 116), 32, edge=(52, 53, 49), spines=-3),
    "caudal": paint_caudal,
    "pectoral": lambda m: paint_soft(m, (206, 184, 132), (188, 180, 146), (140, 131, 100), 34, edge=(142, 138, 120), branch=0.6),
    "pelvic": lambda m: paint_soft(m, (176, 167, 140), (144, 137, 114), (118, 112, 92), 35, edge=(104, 100, 84), spines=1, branch=0.4),
}


def paint(model, parts):
    faces = model.faces()
    tail_rays = parts["caudal"].rays
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs, tail_rays)), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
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
    for name, plain in (("gills", (66, 62, 60)), ("fold", (124, 106, 100))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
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

    # Cruising: 1.2 slow beats a second. The heavy front stays calm, the broad tail sweeps far.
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
    flop.track("root", "position", lambda phase: (0, -1.10 - LIFT + 0.55 * max(0.0, -curl(phase)), 0))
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
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
