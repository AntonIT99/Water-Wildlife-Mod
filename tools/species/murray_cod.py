"""Murray cod (Maccullochella peelii): model, texture and animations.

    python tools/species/murray_cod.py            writes the three asset files
    python tools/species/murray_cod.py --layout   writes a texture that shows the layout instead

An adult of 80 cm total length at real size: 16 units to the block, so 12.8 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
with the belly at 0.2, and LIFT raises the finished fish so that its fins stay above the origin.
Heights are measured on a photograph of a living fish taken from the side. Its head came out too long
there, as it was nearer to the camera, so the lengths follow photographs of fish lying flat as well:
head 33 % of the total length, greatest depth 27 %, tail stalk 9.5 %, spines from 34 to 58 %, soft
dorsal fin from 59 to 73 %, anal fin from 62 to 73 %. The scooped forehead follows living fish.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "murray_cod"
WIDTH, HEIGHT = 512, 256
DENSITY = 36        # texels per unit: a texel is about 1.7 mm of fish
EYE_DENSITY = 62
LENGTH = 12.8
LIFT = 0.84


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (3.60, 3.610, 0.260, 1.100),
    (4.30, 3.700, 0.225, 1.205),
    (4.90, 3.715, 0.205, 1.240),
    (5.60, 3.640, 0.200, 1.230),
    (6.50, 3.460, 0.200, 1.165),
    (7.50, 3.180, 0.230, 1.010),
    (8.20, 2.850, 0.400, 0.870),
    (8.85, 2.480, 0.680, 0.690),
    (9.50, 2.210, 0.870, 0.520),
    (10.10, 2.120, 0.915, 0.390),
    (10.75, 2.130, 0.900, 0.225),
    (11.80, 2.130, 0.900, 0.225),
])
JOINTS = (7.50, 9.50, 10.75)        # body | rear | tail | caudal fin
AXIS = 1.515                        # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. Nearly round, with a broad back.
BODY_SHAPE = [(0.36, 0.030), (0.67, 0.120), (0.905, 0.270), (1.00, 0.46), (0.95, 0.65), (0.76, 0.820), (0.42, 0.950)]
TAIL_SHAPE = [(0.42, 0.040), (0.77, 0.145), (0.96, 0.300), (1.00, 0.48), (0.95, 0.66), (0.77, 0.820), (0.44, 0.945)]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored; on the upper jaw this point is the lip
LIP = 4

# The head, ring by ring: d, half width x and height y of every point. On rings 0 to 2, the upper jaw,
# the points after the lip are the palate. Between points 3 and 4 lies the flat that carries the eye.
# The snout is broad and flat; the profile is hollow above the eye, at rings 2 and 3, and then climbs to the nape.
HEAD = [
    [(0.080, 0.000, 1.985), (0.095, 0.170, 1.975), (0.150, 0.310, 1.940), (0.240, 0.420, 1.860), (0.310, 0.475, 1.660),
     (0.310, 0.330, 1.665), (0.240, 0.210, 1.680), (0.180, 0.100, 1.690), (0.140, 0.000, 1.690)],
    [(0.550, 0.000, 2.245), (0.550, 0.250, 2.235), (0.550, 0.430, 2.175), (0.550, 0.535, 2.050), (0.550, 0.650, 1.540),
     (0.550, 0.450, 1.570), (0.550, 0.300, 1.600), (0.550, 0.150, 1.620), (0.550, 0.000, 1.630)],
    [(1.080, 0.000, 2.350), (1.080, 0.280, 2.340), (1.080, 0.490, 2.290), (1.080, 0.610, 2.185), (1.080, 0.800, 1.320),
     (1.080, 0.550, 1.360), (1.080, 0.360, 1.410), (1.080, 0.180, 1.445), (1.080, 0.000, 1.460)],
    # corner of the mouth: the last points are the lower jaw
    [(1.720, 0.000, 2.540), (1.720, 0.320, 2.528), (1.720, 0.575, 2.468), (1.720, 0.720, 2.340), (1.720, 0.945, 1.070),
     (1.720, 0.920, 0.945), (1.720, 0.750, 0.830), (1.720, 0.420, 0.745), (1.720, 0.000, 0.720)],
    # the forehead climbs, the cheek swells
    [(2.250, 0.000, 2.900), (2.250, 0.350, 2.880), (2.250, 0.625, 2.790), (2.250, 0.820, 2.600), (2.250, 1.040, 1.580),
     (2.240, 1.005, 1.060), (2.190, 0.815, 0.745), (2.120, 0.460, 0.575), (2.080, 0.000, 0.545)],
    [(2.780, 0.000, 3.255), (2.790, 0.385, 3.230), (2.800, 0.695, 3.115), (2.810, 0.920, 2.860), (2.800, 1.115, 1.830),
     (2.740, 1.065, 1.150), (2.580, 0.855, 0.690), (2.460, 0.485, 0.445), (2.400, 0.000, 0.410)],
    # edge of the preopercle, sweeping forward to the throat, then the crease behind it
    [(3.140, 0.000, 3.435), (3.160, 0.405, 3.408), (3.200, 0.735, 3.280), (3.240, 0.980, 2.990), (3.290, 1.165, 1.980),
     (3.200, 1.110, 1.215), (2.960, 0.880, 0.680), (2.800, 0.500, 0.380), (2.740, 0.000, 0.345)],
    [(3.340, 0.000, 3.515), (3.365, 0.415, 3.488), (3.410, 0.750, 3.360), (3.455, 0.975, 3.060), (3.510, 1.110, 2.030),
     (3.410, 1.055, 1.225), (3.150, 0.845, 0.675), (2.970, 0.485, 0.365), (2.900, 0.000, 0.325)],
    # the gill cover's edge with its point
    [(3.800, 0.000, 3.645), (3.820, 0.430, 3.618), (3.860, 0.785, 3.485), (3.950, 1.050, 3.150), (4.280, 1.240, 2.180),
     (4.200, 1.205, 1.360), (3.840, 0.960, 0.730), (3.460, 0.555, 0.355), (3.240, 0.000, 0.285)],
]
STEP = (0.0, 0.0, 0.025, 0.070, 0.105, 0.105, 0.075, 0.030, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, and of the painted end of the cleft behind its corner."""
    return np.interp(d, [0.31, 0.55, 1.08, 1.72, 1.95], [1.660, 1.540, 1.320, 1.070, 0.990])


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
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.14
    end[:, 2] += 0.72
    return [
        *head,
        shoulder,
        section([4.62, 4.63, 4.66, 4.74, 4.98, 4.92, 4.68, 4.40, 4.26], BODY_SHAPE),
        section(5.60, BODY_SHAPE),
        section(6.50, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(8.20, BODY_SHAPE),
        section(8.85, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(10.10, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]

PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 8, 13, 16, 18
EYE = dict(d=1.390, y=2.050, radius=0.205)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (416, 2), "pectoral": (416, 104), "anal": (416, 168), "dorsal_1": (2, 184), "dorsal_2": (140, 184),
          "jaw": (252, 172), "pelvic": (334, 184), "eye": (344, 214), "maxilla": (324, 2), "palate": (383, 2), "tongue": (383, 20), "gills": (383, 38), "fold": (396, 38)}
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
    # Eleven low spines, the middle ones longest.
    bases = np.linspace(4.42, 7.42, 11)
    lengths = [0.36, 0.56, 0.72, 0.80, 0.83, 0.82, 0.78, 0.72, 0.66, 0.60, 0.56]
    angles = np.radians(np.linspace(40, 50, 11))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    # The soft part: a clearly higher, rounded lobe.
    bases = np.linspace(7.62, 9.42, 14)
    tips = along_contour([(7.98, 3.60), (8.26, 3.84), (8.66, 3.92), (9.10, 3.84), (9.54, 3.60), (9.92, 3.24), (10.16, 2.84), (10.20, 2.56), (10.06, 2.36)], 14)
    dorsal_2 = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, tips)]
    # three spines, then a round lobe
    bases = np.linspace(7.98, 9.36, 12)
    tips = [(8.22, 0.090), (8.46, -0.090), (8.70, -0.260), *along_contour([(8.94, -0.390), (9.28, -0.440), (9.66, -0.340), (9.96, -0.080), (10.10, 0.240), (10.08, 0.520), (9.94, 0.700)], 9)]
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: large and round.
    half = along_contour([(LENGTH, 0.0), (12.750, 0.34), (12.600, 0.70), (12.340, 1.00), (12.020, 1.20), (11.680, 1.27), (11.400, 1.18)], 9)
    tips = [(d, AXIS - h) for d, h in half[:0:-1]] + [(d, AXIS + h) for d, h in half]
    caudal = [((10.80, AXIS + 0.55 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(1.34, 0.700), (1.60, 0.600), (1.80, 0.380), (1.88, 0.080), (1.82, -0.240), (1.64, -0.520), (1.34, -0.710), (0.98, -0.750), (0.70, -0.640)], 15)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.260, -0.260, 15), tips)]
    # The first two rays end in long filaments, the rest is a small fan.
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.130, -0.130, 8), [(1.70, 0.130), (1.48, -0.040), (1.17, -0.090), (1.10, -0.160), (1.00, -0.240), (0.88, -0.300), (0.75, -0.335), (0.61, -0.345)])]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 4, 7, 10], pad=0.05, embed=0.20),
        "dorsal_2": Fin(dorsal_2, [0, 1, 3, 5, 7, 9, 11, 13], pad=0.05, embed=0.24),
        "anal": Fin(anal[::-1], [0, 2, 4, 6, 8, 11], pad=0.05, embed=0.24),
        "caudal": Fin(caudal, [0, 1, 2, 4, 6, 8, 10, 12, 14, 15, 16], pad=0.05, embed=0.30),
        "pectoral": Fin(pectoral, [0, 2, 4, 6, 8, 10, 12, 14], pad=0.05, embed=0.16),
        "pelvic": Fin(pelvic, [0, 1, 3, 7], pad=0.04, embed=0.12),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)

# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([1.050, 1.200, z(4.42)])
PECTORAL_ALONG = unit([0.50, -0.10, 0.86])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.400, 0.340, z(3.92)])
PELVIC_ALONG = unit([0.20, -0.62, 0.76])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.35, -0.60, -0.60]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. It juts out a little beyond the upper one,
# and its end lies over the front of the throat, or the hollow behind it would show between the two.
JAW = [(0.000, 0.310, 1.740, 1.500), (0.160, 0.455, 1.715, 1.360), (0.550, 0.640, 1.560, 1.190), (1.080, 0.790, 1.330, 0.965), (1.800, 0.975, 1.060, 0.660)]
JAW_PIVOT = np.array([0.0, 1.030, z(1.80)])
GAPE = 30  # degrees of a wide strike

# The maxilla and the thick lip, a band that widens to its end behind the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.42, 1.735), (0.42, 1.600), 0.012), ((0.92, 1.560), (0.90, 1.375), 0.040), ((1.40, 1.440), (1.34, 1.155), 0.055), ((1.80, 1.360), (1.70, 0.960), 0.052), ((1.95, 1.200), (1.84, 0.980), 0.036)]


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
    model.bone("root", None, (0, 1.95, 0))
    body = model.bone("body", "root", (0, 1.95, z(5.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(4.42), z(4.42)))
    model.bone("dorsal_fin_2", "rear", (0, top(7.62), z(7.62)))
    model.bone("anal_fin", "rear", (0, bot(7.98), z(7.98)))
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
        return [(x + 1 + (INSIDE[0] - 2) * np.clip((p[2] - z(0)) / 1.80, 0, 1), y + 1 + (INSIDE[1] - 2) * np.clip(abs(p[0]) / 0.96, 0, 1)) for p in points]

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

    # A wall across the end of the stalk: from behind one would look through the cut end of the skin into the hollow fish.
    ring = loft.rings[FIRST_CAUDAL] * (0.92, 1, 1)
    for k in range(POINTS - 1):
        caudal.add([ring[k], ring[k + 1], ring[k + 1] * (-1, 1, 1), ring[k] * (-1, 1, 1)], patch("gills"), outward=(0, 0, 1), island="gills")

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 0.12 if d < 0.4 else 0.0
        floor = -depth * np.interp(d, [0.0, 0.16, 0.55, 1.08], [0.10, 0.03, 0.12, 0.30])  # high in front, where it closes against the snout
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
    lip = np.array([0.815, 1.185, z(1.46)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.780, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        fold = [p * (side, 1, 1) for p in (np.array([0.870, 1.060, z(1.70)]), lip, folded)]
        jaw.add(fold, patch("fold", 3), outward=(side, 0, 0), island="tongue")

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        on_skin = max(y, float(mouth(d)) + 0.008) if d < 1.72 else y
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
                  mouth=3, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.04)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0145)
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


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The ground between the marks, and the marks themselves.
BACK_TO_BELLY = ([0.00, 0.10, 0.25, 0.42, 0.56, 0.68, 0.80, 0.90, 1.00],
                 [(118, 118, 52), (134, 133, 56), (156, 152, 62), (174, 167, 72), (196, 184, 86), (216, 203, 112), (232, 221, 150), (242, 233, 184), (245, 238, 204)])
MARKS = ([0.00, 0.12, 0.35, 0.60, 0.80], [(56, 60, 34), (62, 64, 34), (78, 74, 38), (98, 90, 48), (128, 116, 68)])
DARK = (44, 42, 28)
BLACK = (36, 36, 32)
TAIL_CUT = (11.24, 11.42)  # the skin ends on the fin in a round line, at the first length on its edges and at the second in the middle
# The game shades each facet as a whole; this takes the edge off the steps between them.
FACET_EASE = ([0.0, 1.0, 1.96, 2.04, 2.96, 3.04, 3.96, 4.04, 4.96, 5.04, 5.96, 6.04, 7.0, 8.0], [0.84, 0.86, 0.86, 0.96, 0.92, 1.10, 1.04, 1.12, 1.06, 1.10, 1.02, 1.08, 1.05, 1.0])


def marbling(bias, wave, upright, seed):
    """A maze of connected marks -1..1, as skin grows them: each mark strengthens itself nearby and holds
    others down a little further away. `wave` is the distance between marks in texels, `upright` how much longer they
    grow across the fish than along it; `bias` thins them out to single spots and then to nothing."""
    fy, fx = np.fft.fftfreq(HEIGHT)[:, None] / upright ** -0.5, np.fft.fftfreq(WIDTH)[None, :] * upright ** -0.5
    square = (fx ** 2 + fy ** 2) * wave ** 2
    kernel = np.exp(-0.46 * square) - np.exp(-1.85 * square)  # lets through what repeats about once per wave
    dice = np.random.default_rng(seed)
    field = dice.normal(size=(HEIGHT, WIDTH))
    # Few rounds, and some unrest in each: the marks shall join up, but not settle into even stripes.
    for _ in range(4):
        spread = np.fft.ifft2(np.fft.fft2(field) * kernel).real
        field = np.tanh(4.0 * spread + bias + 0.45 * dice.normal(size=field.shape))
    return np.tanh(6.0 * np.fft.ifft2(np.fft.fft2(field) * kernel).real + bias)


def paint_skin(mask, attrs, tail_rays):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    head = ring <= GILL_RING
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    colour = ramp(np.clip(t + 0.05 * (noise(d * 1.3, t * 4, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    colour *= (1 + 0.10 * (noise(d * 1.1, t * 5, 2) - 0.5))[..., None]
    marks = ramp(t, *MARKS)

    # The marbling: dense from the back to two thirds down the flank, there breaking up into spots, none on the belly.
    # Loose clouds of denser marks keep the fish marbled when it is seen from further away.
    cloud = noise(d * 1.5 + 0.5 * t, t * 5.5, 3) - 0.5
    fade = np.interp(d, [4.0, 6.0, 9.0, 11.0], [0.60, 0.63, 0.70, 0.78])
    bias = 0.10 + 1.0 * cloud - 1.5 * step(fade - 0.10, fade + 0.14, t) + 0.20 * step(0.16, 0.0, t) - 1.5 * step(0.80, 0.90, t)
    # Head: crown and snout dark, cheek and gill cover spotted, throat and jaws clear.
    low = np.interp(d, [1.6, 2.2, 3.0, 4.2], [1.50, 1.32, 1.02, 0.92])  # height under which the head is plain
    bias = np.where(head, 0.02 + 0.6 * cloud + 0.35 * step(0.22, 0.08, t) * step(3.6, 2.6, d) - 2.8 * step(low + 0.40, low - 0.10, y), bias)
    maze = marbling(np.where(mask, bias, 0.0), 6.6, 1.5, 11)
    strength = np.where(maze > 0.25, 1.0, np.where(maze > -0.35, 0.45, 0.0))  # one step in between rounds the edges
    calm = step(1.15, 1.9, d + 0.3 * step(0.30, 0.0, t))                      # the snout is nearly plain

    # Head ground: by height, as the lower jaw is not part of these rings.
    roof = np.interp(d, [0.08, 0.55, 1.08, 1.72, 2.25, 2.78, 3.80], [1.98, 2.24, 2.35, 2.54, 2.90, 3.25, 3.64])
    share = np.clip((y - low) / (roof - low), -0.6, 1)
    ground = ramp(share, [-0.6, -0.15, 0.05, 0.22, 0.45, 0.75, 1.0], [(243, 238, 216), (238, 231, 200), (216, 206, 142), (184, 172, 86), (160, 150, 66), (128, 124, 56), (106, 104, 50)])
    up = np.clip((y - mouth(d)) / (roof - mouth(d)), 0, 1)
    snout = ramp(up, [0.0, 0.20, 0.40, 0.70, 1.0], [(184, 170, 92), (146, 136, 72), (112, 107, 56), (92, 90, 48), (84, 83, 45)])
    snout *= (1 + 0.16 * (noise(d * 5, y * 6, 5) - 0.5))[..., None]
    ground = mix(ground, snout, step(2.05, 1.35, d) * (y > mouth(d) - 0.03))
    # over the nape head and trunk are one
    nape = step(2.9, 3.6, d) * step(0.24, 0.12, t)
    colour = np.where(head[..., None], mix(ground, colour, nape), colour)
    strength = np.where(head, strength * (0.22 + 0.78 * calm), strength)
    colour = mix(colour, marks, 0.80 * strength)
    colour *= np.interp(k, *FACET_EASE)[..., None]

    # Fine scales: hardly more than a grain.
    colour *= (1 + 0.05 * (paintkit.cell_random(xs // 2, ys // 2 + 7, 6) - 0.5))[..., None]
    # the lateral line, arched like the back
    line_at = np.interp(d, [4.3, 5.2, 6.5, 7.6, 8.8, 9.8, 11.0], [2.74, 2.78, 2.64, 2.38, 1.92, 1.62, AXIS])
    colour *= (1 - 0.17 * (np.abs(y - line_at) < 0.017) * (~head))[..., None]

    # Where fins stand on the body.
    on_back = ((d > 4.38) & (d < 7.46)) | ((d > 7.58) & (d < 9.48))
    colour *= (1 - 0.24 * (t < 0.0085) * on_back)[..., None]
    colour *= (1 - 0.16 * step(0.965, 0.995, t) * (d > 7.95) * (d < 9.4))[..., None]
    # The stalk darkens and runs out into the fin, ray by ray.
    colour = mix(colour, (70, 66, 40), 0.40 * step(9.9, 10.8, d) * step(0.9, 0.6, t))
    fan = fin_map(d, y, tail_rays)
    colour = mix(colour, paint_caudal(fan)[0], step(10.62, 11.04, d + 0.26 * (paintkit.cell_random(fan.cell, 0, 41) - 0.5)))
    # shadow under the edge of the gill cover, and the axil of the pectoral fin
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.42 * step(0.28, 0.02, behind) * (~head) * step(1.2, 2.2, k) * step(7.8, 6.6, k))[..., None]
    colour = mix(colour, (112, 92, 54), 0.50 * step(1.0, 0.2, np.hypot((d - 4.52) / 0.20, (y - 1.20) / 0.34)))
    return np.where(head[..., None], paint_head(colour, d, y, k, ring, t), colour)


def line(d, y, points, half, soft=0.028):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(head, d, y, k, ring, t):
    """The relief of the head, over its ground and marks."""
    cover = ring > PREOPERCLE
    side = step(0.12, 0.24, t)
    # preopercle: a pale rim and the dark crease behind it
    head *= (1 + 0.10 * step(PREOPERCLE - 0.45, PREOPERCLE - 0.05, ring) * (~cover) * side)[..., None]
    head = mix(head, (84, 76, 44), 0.42 * step(PREOPERCLE + 0.95, PREOPERCLE + 0.25, ring) * cover * side * step(0.90, 0.62, t))
    # gill cover: dark towards its edge, which ends in pale skin; the folds of the membrane run on under the throat
    rear = GILL_RING - ring
    head = mix(head, DARK, 0.34 * step(0.42, 0.14, rear) * step(1.6, 2.6, k) * step(5.4, 4.4, k) * cover)
    head = mix(head, (226, 216, 170), 0.55 * step(0.14, 0.07, rear) * step(3.0, 3.8, k))
    for at in (0.45, 1.05, 1.55):
        head *= (1 - 0.13 * step(0.11, 0.05, np.abs(rear - at)) * step(5.7, 6.2, k) * step(7.9, 7.4, k))[..., None]
    # The upper lip shows its yellow in front of the plate of the maxilla too.
    cleft = mouth(d)
    head = mix(head, (196, 178, 100), 0.80 * (d < 0.60) * (k > 2.9) * step(0.20, 0.13, y - cleft))
    # the blunt front of the snout looks down and forward, into the shade
    head = mix(head, (188, 172, 98), 0.75 * step(0.45, 0.25, ring) * step(1.7, 2.6, k))
    head = mix(head, (92, 78, 46), 0.45 * (d < 1.72) * step(0.045, 0.015, y - cleft) * (k > 3))
    head = mix(head, (72, 66, 38), 0.35 * line(d, y, [(0.42, 1.79), (0.92, 1.61), (1.40, 1.49), (1.80, 1.42), (2.03, 1.22), (1.96, 1.02)], 0.016))  # fold round the maxilla
    # The eye sits in a dark hollow. Nostrils.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (62, 58, 34), 0.62 * step(1.75, 1.20, socket) * (k > 2.0))
    for at, size in (((0.98, 2.120), 0.036), ((0.76, 2.040), 0.030)):
        head = mix(head, (36, 34, 22), 0.80 * (np.hypot(d - at[0], y - at[1]) < size) * (k > 1.5))
    return head


def paint_jaw(attrs):
    """A yellowish lip over a white chin, greyer at the tip."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.45, 1.75, 2.3, 5.0], [(192, 176, 106), (212, 200, 140), (230, 219, 176), (240, 231, 196), (246, 239, 212)])
    colour = mix(colour, (178, 164, 108), 0.55 * step(0.45, 0.08, d) * step(4.0, 1.4, k))
    colour *= (1 - 0.17 * step(0.17, 0.06, np.abs(k - 1.70)) * step(0.15, 0.40, d))[..., None]  # fold under the lip
    colour *= (1 + 0.07 * (noise(d * 5, k * 4, 7) - 0.5))[..., None]
    return mix(colour, (112, 96, 60), 0.45 * step(1.20, 1.04, k))


def paint_maxilla(attrs):
    """The thick yellow lip and the plate behind it, dark along the upper edge."""
    d, y = attrs[..., 0], attrs[..., 1]
    high = np.interp(d, *zip(*[a for a, _, _ in MAXILLA]))
    low = np.interp(d, *zip(*[b for _, b, _ in MAXILLA], MAXILLA[-1][0]))
    across = np.clip((y - low) / np.maximum(high - low, 1e-3), 0, 1)
    colour = ramp(across, [0.0, 0.2, 0.55, 0.80, 1.0], [(178, 160, 90), (212, 196, 116), (200, 184, 102), (166, 152, 82), (118, 110, 58)])
    colour *= (1 + 0.10 * (noise(d * 5, y * 6, 9) - 0.5))[..., None]
    return mix(colour, (104, 94, 50), 0.45 * step(1.76, 1.92, d))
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
    return mix(colour, ramp(along, [0.0, 0.2, 0.45, 0.66], [(196, 180, 116), (170, 154, 104), (108, 98, 86), (78, 68, 60)]), lip)


def paint_eye(attrs):
    """A dark eye: brown iris, a thin pale ring round the pupil, and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(98, 82, 48), (76, 64, 40), (56, 50, 32)])
    colour = np.where((radius < 0.66)[..., None], (214, 178, 128), colour)
    colour = np.where((radius < 0.52)[..., None], (18, 16, 18), colour)
    colour = np.where((radius > 0.93)[..., None], (46, 42, 28), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.12)[..., None], (244, 246, 242), colour)
    return colour, radius <= 1.0


def fin_map(p, q, rays):
    """The map of a fin that also knows the place of each point itself, and how far it is from the edge of the fin."""
    result = paintkit.FinMap(p, q, rays)
    result.p, result.q, result.rays = p, q, np.asarray(rays, float)
    lengths = np.hypot(*(np.asarray(rays)[:, 1] - np.asarray(rays)[:, 0]).T)
    result.left = (1 - result.along) * np.interp(result.position, np.linspace(0, 1, len(lengths)), lengths)
    return result


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.0165):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def hem(m, colour, strength=1.0, width=0.040):
    """The thin white edge of the soft fins, set off by a black band before it."""
    colour = mix(colour, BLACK, 0.65 * step(0.30, 0.10, m.left))
    return mix(colour, (232, 232, 220), strength * (m.left < width))


def paint_caudal(m):
    """Marbled at the base like the flank, then nearly black with the white edge."""
    flank = ramp(m.along, [0.0, 0.3], [(104, 98, 52), (72, 70, 44)])
    grey = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(70, 68, 44), (56, 55, 42), (46, 46, 39), (38, 38, 35)])
    colour = mix(flank, grey, step(0.05, 0.30, m.along + 0.08 * (paintkit.cell_random(m.cell, 0, 42) - 0.5)))
    spots = noise(m.p * 9, m.q * 9, 37)
    colour = mix(colour, (138, 130, 66), 0.55 * step(0.58, 0.68, spots) * step(0.42, 0.10, m.along))
    colour = rays_of(m, colour, (98, 96, 76), 0.50 * step(0.02, 0.30, m.along) * step(1.05, 0.70, m.along))
    return hem(m, colour), m.inside & (m.along <= 1 - 0.012 * np.sin(np.pi * m.across))
def tail_cut(mask, attrs, tail_rays):
    """Where the skin on the wedge of the tail is cut away: a round line, as the scales end on the rays of the living fish."""
    d, y = attrs[..., 2] + LENGTH / 2, attrs[..., 1]
    fan = fin_map(d, y, tail_rays)
    middle = 1 - np.clip(np.abs(y - AXIS) / 0.70, 0, 1) ** 2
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
    """The low spiny part: olive membrane between pale spines, cut in deeply behind each."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(84, 82, 44), (112, 106, 58), (92, 86, 54)])
    colour = mix(colour, (62, 58, 36), 0.45 * step(0.52, 0.62, noise(m.p * 8, m.q * 8, 21)))
    colour *= (1 - 0.18 * step(0.35, 0.0, m.across) * (m.along > 0.1))[..., None]  # the membrane lies in the shade of the spine before it
    spines = (m.ray < np.interp(m.along, [0.0, 1.0], [0.030, 0.018])) & (m.along <= 1.0) & (m.along > -0.1)
    limit = np.interp(m.across, [0.0, 0.2, 0.6, 1.0], [0.92, 0.76, 0.62, 0.68])
    colour = mix(colour, (206, 198, 160), 0.55 * (m.along > limit - 0.09))
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(156, 146, 88), (190, 180, 130), (214, 206, 172)]), colour)
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, base, tip, ray, seed, spots=None, white=1.0, spines=0, branch=0.5):
    """A soft-rayed fin: marks of the flank run out on its base, the edge is dark with a white hem."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [base, mix(np.array(base, float), tip, 0.5), tip])
    colour *= (1 + 0.12 * (noise(m.position * 12, m.along * 5, seed) - 0.5) - 0.18 * step(0.13, 0.0, m.along))[..., None]
    if spots:
        colour = mix(colour, spots, 0.60 * step(0.54, 0.64, noise(m.p * 8, m.q * 8, seed + 20)) * step(0.80, 0.45, m.along))
    colour = rays_of(m, colour, ray, 0.50, branch)
    colour = hem(m, colour, white)
    if spines:
        front = (m.ray < 0.026) & (m.position > 1 - (spines - 0.5) / (m.count - 1))
        colour = np.where(front[..., None], (166, 156, 108), colour)
    return colour, m.inside & (m.along <= 1 - 0.018 * np.sin(np.pi * m.across))


def paint_pectoral(m):
    """A big paddle coloured like the flank, with rows of dark flecks between its rays."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(160, 148, 76), (134, 124, 66), (104, 98, 58), (84, 80, 52)])
    colour = mix(colour, (66, 62, 38), 0.55 * step(0.54, 0.64, noise(m.position * 20, m.along * 9, 34)) * step(0.95, 0.6, m.along))
    colour = rays_of(m, colour, (168, 158, 104), 0.50, 0.6)
    colour = mix(colour, (196, 188, 150), 0.60 * (m.left < 0.036))
    return colour, m.inside & (m.along <= 1 - 0.018 * np.sin(np.pi * m.across))


def paint_pelvic(m):
    """White; the first two rays run out into free filaments."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(222, 212, 176), (232, 228, 206), (244, 243, 234)])
    colour = rays_of(m, colour, (206, 200, 178), 0.45, 2.0)
    filament = np.zeros(m.p.shape, bool)
    for base, tip in m.rays[:2]:
        away, at = paintkit.segment_distance(m.p, m.q, base, tip)
        filament |= away < np.interp(at, [0.0, 0.6, 1.0], [0.044, 0.040, 0.028])
    colour = np.where(filament[..., None], (250, 249, 242), colour)
    limit = np.where(m.cell == 0, 0.66, np.where(m.cell == 1, np.interp(m.across, [0, 1], [0.76, 1.0]), 1.0))
    return colour, (m.inside & (m.along <= limit)) | filament


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m: paint_soft(m, (130, 122, 58), (72, 69, 45), (146, 137, 78), 31, spots=(58, 56, 34)),
    "anal": lambda m: paint_soft(m, (152, 140, 80), (68, 65, 46), (150, 141, 92), 32, spots=(74, 68, 42), spines=3),
    "caudal": paint_caudal,
    "pectoral": paint_pectoral,
    "pelvic": paint_pelvic,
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
    for name, plain in (("gills", (74, 62, 46)), ("fold", (124, 106, 100))):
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

    # Hovering, as it lies in wait: the big pectoral fins scull in turn, the heavy tail hardly sways, the fish breathes.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 1.2, 50), ("tail", 2.2, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 2, l + 80), s * (-8 + 14 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.06 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at 0.4 lengths a second: one slow beat a second. The heavy front stays calm, the round tail sweeps.
    swim = animkit.Clip(1.0, 20)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 4.6, 50), ("tail", 8.5, 105), ("caudal_fin", 13.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 3 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (8, sign * 4, 0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.75, 1))  # half folded, and tilted to stay on the falling line of the back
    swim.hold("dorsal_fin_1", "rotation", (-2.6, 0, 0))
    clips["swim"] = swim

    # Fleeing: four powerful beats a second, the spines laid down, the paired fins pressed on.
    dart = animkit.Clip(0.25, 10)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 10.0, 50), ("tail", 15.5, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 19, 0))
        dart.hold(f"pelvic_{side}", "rotation", (24, sign * 8, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.25, 1))
    dart.hold("dorsal_fin_1", "rotation", (-8.0, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.85, 1))
    dart.hold("dorsal_fin_2", "rotation", (-4.5, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(2.0, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.68 - LIFT + 0.50 * max(0.0, -curl(phase)), 0))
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
