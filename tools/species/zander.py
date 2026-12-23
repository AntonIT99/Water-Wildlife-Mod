"""Zander (Sander lucioperca): model, texture and animations.

    python tools/species/zander.py            writes the three asset files
    python tools/species/zander.py --layout   writes a texture that shows the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the tip of the
lower jaw to the tips of the tail. Lengths below are `d`, units behind that tip; heights are `y` above
the entity's origin, with the belly at 0.2. Outline and fins are measured on a living fish photographed
exactly from the side, and on adults just caught, which are a little deeper: head 26 % of the total
length, greatest depth 18.5 %, tail stalk 7 %, first dorsal fin from 29 to 53 %, second from 56 to 74 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "zander"
WIDTH, HEIGHT = 512, 256
DENSITY = 56        # texels per unit: a texel is about 1.1 mm of fish
EYE_DENSITY = 90
LENGTH = 9.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.30, 1.850, 0.300, 0.490),
    (2.90, 1.950, 0.225, 0.540),
    (3.60, 1.985, 0.200, 0.562),
    (4.30, 1.965, 0.200, 0.556),
    (4.90, 1.910, 0.215, 0.526),
    (5.50, 1.835, 0.270, 0.470),
    (6.10, 1.700, 0.385, 0.390),
    (6.70, 1.545, 0.535, 0.302),
    (7.30, 1.405, 0.640, 0.226),
    (7.90, 1.340, 0.688, 0.162),
    (8.25, 1.348, 0.680, 0.095),
    (8.70, 1.348, 0.680, 0.095),
])
JOINTS = (5.20, 7.20, 8.25)         # body | rear | tail | caudal fin
AXIS = 1.015                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. A thick, nearly round spindle.
BODY_SHAPE = [(0.42, 0.034), (0.77, 0.145), (0.965, 0.310), (1.00, 0.50), (0.88, 0.72), (0.52, 0.930)]
TAIL_SHAPE = [(0.46, 0.045), (0.80, 0.160), (0.97, 0.320), (1.00, 0.50), (0.92, 0.70), (0.58, 0.900)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored; on the upper jaw this point is the lip
LIP = 4

# The head, ring by ring: d, half width x and height y of every point. On rings 0 to 2, the upper jaw,
# the points after the lip are the palate. Between points 3 and 4 lies the flat that carries the eye. The
# crown is broad and level and the forehead runs up in one straight line, which makes the head a wedge.
HEAD = [
    [(0.020, 0.000, 1.082), (0.030, 0.056, 1.077), (0.050, 0.100, 1.058), (0.080, 0.126, 1.018), (0.100, 0.136, 0.955),
     (0.100, 0.090, 0.957), (0.070, 0.045, 0.958), (0.060, 0.000, 0.958)],
    [(0.280, 0.000, 1.222), (0.280, 0.094, 1.215), (0.280, 0.162, 1.182), (0.280, 0.196, 1.100), (0.280, 0.216, 0.900),
     (0.280, 0.145, 0.915), (0.280, 0.072, 0.932), (0.280, 0.000, 0.936)],
    [(0.580, 0.000, 1.328), (0.580, 0.120, 1.320), (0.580, 0.204, 1.290), (0.580, 0.246, 1.220), (0.580, 0.312, 0.810),
     (0.580, 0.205, 0.846), (0.580, 0.102, 0.874), (0.580, 0.000, 0.880)],
    # corner of the mouth, just behind the eye: the last points are the lower jaw
    [(1.020, 0.000, 1.446), (1.020, 0.152, 1.437), (1.020, 0.262, 1.400), (1.020, 0.318, 1.320), (1.020, 0.392, 0.690),
     (1.020, 0.360, 0.585), (1.020, 0.225, 0.492), (1.020, 0.000, 0.470)],
    [(1.420, 0.000, 1.572), (1.420, 0.180, 1.562), (1.420, 0.316, 1.516), (1.420, 0.388, 1.424), (1.420, 0.452, 0.900),
     (1.400, 0.430, 0.630), (1.330, 0.270, 0.444), (1.270, 0.000, 0.418)],
    # edge of the preopercle, sweeping forward to the throat, then the crease behind it
    [(1.740, 0.000, 1.684), (1.760, 0.198, 1.673), (1.800, 0.354, 1.616), (1.840, 0.442, 1.490), (1.860, 0.506, 1.020),
     (1.790, 0.480, 0.650), (1.580, 0.306, 0.414), (1.450, 0.000, 0.384)],
    [(1.850, 0.000, 1.720), (1.870, 0.204, 1.708), (1.910, 0.360, 1.646), (1.950, 0.434, 1.512), (1.970, 0.478, 1.030),
     (1.895, 0.456, 0.645), (1.680, 0.304, 0.400), (1.540, 0.000, 0.370)],
    # the gill cover's edge: its point lies high, from there it runs down and forward
    [(2.140, 0.000, 1.810), (2.150, 0.218, 1.796), (2.190, 0.394, 1.724), (2.330, 0.490, 1.560), (2.510, 0.548, 1.190),
     (2.320, 0.530, 0.700), (1.980, 0.350, 0.378), (1.720, 0.000, 0.338)],
]
STEP = (0.0, 0.0, 0.016, 0.044, 0.058, 0.052, 0.024, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


CORNER = 1.02  # of the mouth


def mouth(d):
    """Height of the lower edge of the upper jaw, and of the painted end of the cleft behind its corner."""
    return np.interp(d, [0.11, 0.28, 0.58, CORNER, 1.18], [0.955, 0.900, 0.810, 0.690, 0.645])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.006)], axis=1)
    # The flesh of the tail runs out as a flat wedge into the sheet of the fin and spreads with its rays.
    # The texture cuts its end off along the rays, see TAIL_CUT, so that no edge shows.
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.12
    end[:, 2] += 0.42
    return [
        *head,
        shoulder,
        section([2.92, 2.92, 2.94, 2.98, 3.04, 2.96, 2.80, 2.66], BODY_SHAPE),
        section(3.68, BODY_SHAPE),
        section(4.45, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(5.85, BODY_SHAPE),
        section(6.52, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(7.75, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 5, 7, 12, 15, 17
EYE = dict(d=0.805, y=1.100, radius=0.192)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (421, 149), "dorsal_1": (2, 134), "dorsal_2": (156, 134), "anal": (292, 134), "pectoral": (2, 201), "pelvic": (92, 212),
          "jaw": (292, 194), "teeth": (180, 214), "eye": (2, 2), "maxilla": (358, 196), "palate": (385, 134), "tongue": (385, 148), "gills": (385, 162), "fold": (393, 162)}
INSIDE = (32, 12)  # texels of the palate and of the floor of the mouth, along and across
PATCH = 6          # side of the plain patches for the gill slit and the fold at the corner of the mouth
TEETH = 6          # texels a row of teeth is high


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Fourteen spines under one even arch.
    bases = np.linspace(2.78, 5.08, 14)
    lengths = [0.58, 0.80, 0.93, 0.98, 0.99, 0.98, 0.96, 0.93, 0.89, 0.83, 0.74, 0.62, 0.46, 0.28]
    angles = np.radians(np.linspace(16, 60, 14))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    # The second dorsal fin: high in front, sloping back.
    bases = np.linspace(5.36, 7.14, 18)
    tips = [(5.68, 2.200), *along_contour([(5.93, 2.440), (6.10, 2.490), (6.32, 2.430), (6.65, 2.240), (6.98, 2.020), (7.28, 1.800), (7.56, 1.590)], 17)]
    dorsal_2 = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, tips)]
    bases = np.linspace(5.76, 6.94, 13)
    tips = [(6.02, 0.060), (6.22, -0.090), *along_contour([(6.40, -0.190), (6.56, -0.215), (6.76, -0.090), (6.96, 0.140), (7.18, 0.430)], 11)]
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: moderately forked, with pointed lobes.
    half = along_contour([(9.13, 0.0), (9.17, 0.16), (9.30, 0.38), (9.47, 0.62), (9.58, 0.790), (LENGTH, 0.880), (9.48, 0.905), (9.14, 0.800), (8.80, 0.610)], 10)
    tips = [(d, AXIS - h) for d, h in half[:0:-1]] + [(d, AXIS + h) for d, h in half]
    caudal = [((8.29, AXIS + 0.322 * s), t) for s, t in zip(np.linspace(-1, 1, 19), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(1.12, 0.185), (1.27, 0.165), (1.29, 0.110), (1.19, -0.020), (0.99, -0.140), (0.75, -0.225), (0.50, -0.250)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.125, -0.125, 13), tips)]
    tips = along_contour([(1.06, 0.170), (1.22, 0.120), (1.24, 0.040), (1.12, -0.130), (0.88, -0.255), (0.60, -0.290)], 8)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.085, -0.085, 8), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 5, 9, 13], embed=0.12),
        "dorsal_2": Fin(dorsal_2, [0, 2, 9, 17], embed=0.12),
        "anal": Fin(anal[::-1], [0, 5, 10, 12], embed=0.12),
        "caudal": Fin(caudal, [0, 2, 4, 9, 14, 16, 18], embed=0.18),
        "pectoral": Fin(pectoral, [0, 3, 8, 12], embed=0.10),
        "pelvic": Fin(pelvic, [0, 3, 7], embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.462, 0.800, z(2.56)])
PECTORAL_ALONG = unit([0.44, -0.10, 0.89])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.210, 0.262, z(2.96)])
PELVIC_ALONG = unit([0.26, -0.34, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.42, -0.86, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.030, 0.094, 0.962, 0.868), (0.110, 0.166, 0.955, 0.790), (0.300, 0.230, 0.893, 0.690), (0.580, 0.318, 0.808, 0.585), (1.050, 0.402, 0.678, 0.452)]
JAW_PIVOT = np.array([0.0, 0.668, z(1.09)])
GAPE = 28  # degrees of a wide strike

# The maxilla, the plate that ends below the rear edge of the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.36, 0.968), (0.36, 0.885), 0.006), ((0.76, 0.890), (0.74, 0.768), 0.020), ((1.16, 0.795), (1.09, 0.590), 0.024)]


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 5), range(0, 6), sides=(1,)):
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
    model.bone("root", None, (0, 1.05, 0))
    body = model.bone("body", "root", (0, 1.05, z(3.4)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(2.78), z(2.78)))
    model.bone("dorsal_fin_2", "rear", (0, top(5.36), z(5.36)))
    model.bone("anal_fin", "rear", (0, bot(5.76), z(5.76)))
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
        return [(x + 1 + (INSIDE[0] - 2) * np.clip((p[2] - z(0)) / 1.12, 0, 1), y + 1 + (INSIDE[1] - 2) * np.clip(abs(p[0]) / 0.41, 0, 1)) for p in points]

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
        for corners in ((0, 1, 6, 7), (1, 2, 5, 6), (2, 3, 4, 5)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is. It is nearly as wide as the
    # skin over it, or it would catch the light at another angle and shine out of the gap.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = (0.10 if index == FIRST_CAUDAL else 0.05) + 0.25 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.91, 0.955, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sectors = range(1, POINTS - 2) if index == FIRST_CAUDAL else None  # at the slender end back and belly hardly open
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=sectors):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # A bulkhead in the last joint: the wedge behind it is cut open by the texture and would let the eye look up the hollow body.
    ring = loft.rings[FIRST_CAUDAL]
    uv = [loft.flat[FIRST_CAUDAL][1] + corner - (n, -1) for n in (4, 5, 5, 4)]  # dark, as it faces the light
    for a, b in ((0, 1), (1, 3), (3, 5), (5, 7)):
        caudal.add([ring[a] * (0.95, 0.99, 1), ring[b] * (0.95, 1, 1), ring[b] * (-0.95, 1, 1), ring[a] * (-0.95, 0.99, 1)], uv, outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 0.06 if d < 0.2 else 0.0
        floor = -0.30 * depth if d > 0.05 else -0.02
        return [(0, lip + floor, z(d)), (w, lip, z(d + sweep)), (0.92 * w, chin + 0.50 * depth, z(d + 1.2 * sweep)), (0.60 * w, chin + 0.11 * depth, z(d + 1.3 * sweep)), (0, chin, z(d + 1.2 * sweep))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, inside_mouth("tongue", points), outward=(0, 1, 0), island="tongue")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [(chin.flat[0].min(axis=0)[0] + 7, chin.flat[0][max(j, 1)][1]) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.337, 0.744, z(0.80)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.318, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        fold = [p * (side, 1, 1) for p in (np.array([0.372, 0.670, z(1.03)]), lip, folded)]
        jaw.add(fold, patch("fold", 3), outward=(side, 0, 0), island="tongue")

    # Teeth: a sheet along each jaw, cut out by the texture. The canines of the upper jaw stand just outside
    # the lower lip, so that their points show with the mouth shut; the lower row then hides in the upper jaw.
    tx, ty = LAYOUT["teeth"]
    reach = TEETH / DENSITY
    lips = [(float(np.interp(d, [0.11, 0.28, 0.58, CORNER], [ring[LIP][0] for ring in loft.rings[:4]])) + out, float(mouth(d)) + 0.012, z(d)) for d, out in ((0.115, 0.028), (0.26, 0.012), (0.80, -0.030))]
    lower = [(float(np.interp(d, *np.array(JAW).T[[0, 1]])) - 0.028, float(np.interp(d, *np.array(JAW).T[[0, 2]])) - 0.012, z(d)) for d in (0.13, 0.36, 0.82)]
    for mesh, row, sign in ((body, lips, -1), (jaw, lower, 1)):
        for a, b in zip(row, row[1:]):
            us = [tx + (p[2] - row[0][2]) * DENSITY for p in (a, b)]
            quad = [a, b, (b[0], b[1] + sign * reach, b[2]), (a[0], a[1] + sign * reach, a[2])]
            for side in (1, -1):
                mesh.add([np.array(p) * (side, 1, 1) for p in quad], [(us[0], ty), (us[1], ty), (us[1], ty + TEETH), (us[0], ty + TEETH)], outward=(side, 0, 0), island="teeth", mirrored=True)

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        return np.array([wall(loft, d, max(y, float(mouth(d)) + 0.004 if d < CORNER else y)) + out, y, z(d)]), plate_corner + np.array([d - MAXILLA[0][0][0], MAXILLA[0][0][1] - y]) * DENSITY, (d, y, 0.0)
    upper = [plate_point(a, out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    sunk = lambda p: (p[0] - (0.05, 0, 0), p[1], p[2])
    plates = [[upper[i], upper[i + 1], lower[i + 1], lower[i]] for i in range(2)]
    edges = [([lower[i], lower[i + 1], sunk(lower[i + 1]), sunk(lower[i])], (0.2, -1, 0)) for i in range(2)] + [([upper[2], lower[2], sunk(lower[2]), sunk(upper[2])], (0.2, 0, 1))]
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.016) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.036) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    # They look to the right, which is up when the fish flops on its left side: there they are lit like the flank.
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=3, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0075)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.07, 0.15, 0.24, 0.33, 0.43, 0.55, 0.70, 0.84, 1.00],
                 [(62, 64, 42), (76, 78, 50), (104, 104, 66), (142, 138, 90), (178, 172, 122), (206, 200, 154), (222, 217, 182), (233, 230, 207), (240, 239, 226), (244, 243, 236)])
BAR = (44, 44, 30)
WHITE = (248, 249, 242)
TAIL_CUT = (8.46, 8.61)  # between these lengths the skin ends on the fin, at another place on every ray
# One scale, in texels: a zander's are small, 80 to 97 along the lateral line. Its rear edge is a shade,
# its middle shines; rows shifted by half a scale make the net.
SCALE = np.array([[0.3, 0.2, -0.3, -0.7], [0.7, 0.6, 0.0, -1.0], [0.3, 0.2, -0.3, -0.7]])
# The game shades each facet as a whole; this takes the edge off the steps between them.
FACET_EASE = ([0.0, 1.0, 1.96, 2.04, 2.96, 3.04, 3.96, 4.04, 4.96, 5.04, 6.0, 7.0], [0.94, 0.97, 0.93, 1.06, 0.94, 1.07, 0.97, 1.08, 1.04, 1.08, 1.03, 1.0])
# Dark bars: where they cross the back, half width there, how far down the girth they reach, lean towards the tail on the way down, strength.
BARS = [(2.62, 0.13, 0.32, 0.10, 0.60), (3.12, 0.15, 0.52, 0.10, 0.95), (3.62, 0.13, 0.46, -0.05, 0.90), (4.02, 0.14, 0.55, 0.05, 0.95), (4.52, 0.12, 0.46, 0.15, 0.80),
        (4.98, 0.15, 0.56, 0.00, 0.95), (5.52, 0.13, 0.48, 0.12, 0.85), (5.98, 0.16, 0.58, 0.04, 1.00), (6.55, 0.14, 0.52, -0.04, 0.90), (7.04, 0.14, 0.58, 0.05, 0.95), (7.62, 0.13, 0.56, 0.00, 0.80)]


def lateral_line(d):
    """Height of the lateral line: high on the flank, sinking with the back to the middle of the tail."""
    return np.interp(d, [2.4, 3.0, 3.7, 4.6, 5.4, 6.2, 7.0, 7.8, 8.6], [1.50, 1.535, 1.555, 1.520, 1.430, 1.300, 1.150, 1.050, 1.020])


def scales(xs, ys):
    """Light and shade -1..1 of the net of scales, a random number for each scale, and the texel in its middle."""
    rows, columns = SCALE.shape
    row = ys // rows
    along = xs + row % 2 * 2
    column = along // columns
    middle = np.clip(row * rows + 1, 0, HEIGHT - 1), np.clip(column * columns + 1 - row % 2 * 2, 0, WIDTH - 1)
    return SCALE[ys % rows, along % columns], paintkit.cell_random(column, row, 5), middle


def bars(d, t):
    """Strength 0..1 of the dark bars: whole across the back, further down frayed and broken into blotches, without a hard edge anywhere."""
    result = np.zeros(np.shape(d))
    wander = 0.14 * (noise(d * 2.6, t * 9, 3) - 0.5)
    for number, (at, half, reach, lean, strength) in enumerate(BARS):
        width = half * np.interp(t / reach, [0.0, 0.25, 0.60, 1.0], [1.15, 0.90, 1.0, 0.55])
        across = step(1.45, 0.45, np.abs(d + wander - at - lean * t) / width)
        broken = mix(np.ones(np.shape(d)), 0.30 + 0.70 * step(0.30, 0.62, noise(d * 2.2 + 3 * number, t * 11, 23)), step(0.12, 0.34, t))
        result = np.maximum(result, across * step(reach + 0.05, reach - 0.12, t) * broken * strength)
    return result


def paint_skin(mask, attrs, tail_rays):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    colour = ramp(np.clip(t + 0.05 * (noise(d * 1.8, t * 4, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    # brass and green in the silver, in broad clouds
    cloud = noise(d * 1.1, t * 4, 2)
    flank = step(0.14, 0.32, t) * step(0.86, 0.62, t)
    colour *= 1 + (flank * step(0.45, 0.90, cloud))[..., None] * np.array([0.02, 0.0, -0.13]) + (flank * step(0.55, 0.10, cloud))[..., None] * np.array([-0.09, -0.02, -0.02])
    colour *= np.interp(t, [0.0, 0.05, 0.16], [0.86, 0.95, 1.0])[..., None]
    colour *= np.interp(k, *FACET_EASE)[..., None]

    # Bars and specks follow the scales, each of which is dark or light as a whole: that frays their edges.
    net, chance, middle = scales(xs, ys)
    whole = mask[middle]
    sd, st = np.where(whole, d[middle], d), np.where(whole, t[middle], t)
    dark = np.clip(0.35 * bars(d, t) + 0.65 * bars(sd, st) * (0.72 + 0.56 * chance), 0, 1)
    colour = mix(colour, BAR, 0.74 * dark)
    speck = (paintkit.cell_random((xs + ys // 3 % 2 * 2) // 4, ys // 3, 8) > np.interp(st, [0.05, 0.30, 0.55, 0.72], [0.62, 0.70, 0.86, 1.0])) * step(0.02, 0.10, t)
    colour = mix(colour, (92, 88, 58), 0.17 * speck)
    strength = np.interp(t, [0.0, 0.10, 0.30, 0.50, 0.72, 0.92], [0.12, 0.16, 0.15, 0.11, 0.06, 0.0])
    colour *= (1 + strength * net + 0.06 * step(0.94, 0.7, t) * (chance - 0.5))[..., None]
    shine = step(0.10, 0.24, t) * step(0.60, 0.40, t) * (net > 0.5) * (0.2 + 0.8 * chance) * (1 - dark)
    colour = mix(colour, (240, 234, 190), 0.30 * shine)

    # The lateral line: thin and dark.
    colour *= (1 - 0.26 * (np.abs(y - lateral_line(d)) < 0.011) * (d < JOINTS[2]) * (d > 2.6))[..., None]

    # Where fins stand on the body.
    on_back = ((d > 2.74) & (d < 5.14)) | ((d > 5.32) & (d < 7.22))
    colour *= (1 - 0.24 * (t < 0.0095) * on_back)[..., None]
    colour *= (1 - 0.10 * (t > 0.988) * (d > 5.72) * (d < 7.00))[..., None]
    # On the wedge at the end of the tail the skin takes on the paint of the fin under it, ray by ray.
    joint = d - JOINTS[2]
    fan = fin_map(d, y, tail_rays)
    colour = mix(colour, paint_caudal(fan)[0], step(-0.06, 0.16, joint + 0.10 * (paintkit.cell_random(fan.cell, 0, 41) - 0.5)) * np.where(k < 5.95, 1.0, 0.55))
    # the wedge stands steeper than the stalk before it: darker than its back, lighter than its belly; this evens the step out where they meet
    colour *= (1 + (joint > 0) * step(0.26, 0.04, joint) * (np.interp(k, [1.0, 1.05, 2.4, 3.2, 4.6, 5.0, 5.95, 6.0], [1.0, 1.30, 1.18, 1.0, 1.0, 0.86, 0.86, 1.0]) - 1))[..., None]
    colour *= (1 - 0.34 * step(-0.02, 0.10, joint) * (k < 1.0))[..., None]
    # shadow under the edge of the gill cover, the pale shoulder girdle behind it, a dark axil under the pectoral fin
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, WHITE, 0.34 * step(0.60, 0.35, behind) * step(3.4, 4.2, k) * step(6.6, 5.6, k))
    colour *= (1 - 0.44 * step(0.24, 0.02, behind) * step(0.8, 1.8, k) * step(6.8, 5.6, k))[..., None]
    colour = mix(colour, (120, 104, 78), 0.46 * step(1.0, 0.2, np.hypot((d - 2.63) / 0.10, (y - 0.79) / 0.16)))

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.016):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


HEAD_TO_THROAT = ([0.00, 0.10, 0.19, 0.28, 0.38, 0.50, 0.64, 0.80, 1.00],
                  [(64, 64, 44), (74, 74, 50), (90, 90, 60), (122, 122, 80), (182, 184, 138), (222, 222, 190), (234, 233, 212), (240, 239, 226), (244, 242, 232)])
# rear edge of the preopercle, from the upper cheek round to the throat
PREOPERCLE_EDGE = [(1.838, 1.48), (1.862, 1.02), (1.795, 0.65), (1.66, 0.48), (1.50, 0.41)]


def paint_head(mask, x, y, d, k, ring, t, xs, ys):
    """Dark crown, dusky silver cheek, silvery-green gill cover, pale throat. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bt, by = block(d), block(t), block(y)
    head = ramp(t, *HEAD_TO_THROAT)
    # The upper jaw has no throat below it, so its own girth would paint its side white: colour it by height.
    roof = np.interp(d, [0.03, 0.28, 0.58, 1.02, 1.42], [1.066, 1.212, 1.328, 1.446, 1.572])
    snout = ramp((y - mouth(d)) / (roof - mouth(d)), [0.0, 0.14, 0.34, 0.56, 0.78, 1.0], [(222, 219, 200), (208, 205, 184), (172, 168, 138), (132, 128, 94), (88, 86, 58), (66, 66, 44)])
    head = np.where((ring < 2.5)[..., None], snout, mix(head, snout, step(3.7, 2.5, ring) * (y > mouth(d) - 0.02)))
    fleck = noise(bd * 7, bt * 15, 12)
    head *= (1 + 0.13 * (fleck - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    head = mix(head, (52, 50, 34), 0.30 * (fleck > 0.62) * step(0.32, 0.16, t))
    head *= np.interp(k, *FACET_EASE)[..., None]
    # the edge of the crown lies in full light above the shaded cheek: more easing, and the olive of the crown runs over it
    head *= np.interp(k, [2.0, 2.96, 3.04, 3.5], [1.0, 0.90, 1.10, 1.0])[..., None]
    # the scales of the back run on over the nape, with the first shadow of a bar
    net, chance, _ = scales(xs, ys)
    head *= (1 + 0.17 * net * step(1.45, 2.05, d + 0.25 * (noise(bd * 7, bt * 14, 16) - 0.5)) * step(0.30, 0.22, t) * step(3.2, 2.6, k))[..., None]

    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    cover = ring > PREOPERCLE
    side = step(0.16, 0.24, t)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    # The cheek is silver with a dusky, freckled field; the gill cover shines green and gold above.
    head = mix(head, (232, 232, 206), 0.45 * (~cover) * side * step(1.0, 0.3, np.hypot((d - 1.36) / 0.40, (y - 1.20) / 0.16)))
    dusk = (~cover) * step(1.0, 0.35, np.hypot((d - 1.50) / 0.36, (y - 0.90) / 0.30))
    head = mix(head, (168, 164, 134), 0.36 * dusk)
    head *= (1 - 0.10 * dusk * (paintkit.cell_random(xs // 2, ys // 2, 19) > 0.62))[..., None]
    sheen = step(0.40, 0.62, noise(bd * 5, by * 6, 14))
    head = mix(head, (172, 192, 128), 0.42 * cover * side * step(1.0, 0.4, np.hypot((d - 2.14) / 0.30, (y - 1.36) / 0.26)))
    head = mix(head, (232, 226, 160), 0.40 * sheen * cover * step(1.0, 0.4, np.hypot((d - 2.16) / 0.30, (y - 1.12) / 0.34)))
    head = mix(head, (196, 212, 208), 0.36 * step(0.55, 0.35, noise(bd * 5, by * 6, 24)) * (~cover) * step(1.0, 0.3, np.hypot((d - 1.24) / 0.22, (y - 0.80) / 0.16)))
    # relief: a pale rim on the preopercle and the dark crease behind it
    head = mix(head, WHITE, 0.42 * side * (~cover) * step(0.060, 0.030, edge))
    crease = step(PREOPERCLE + 1.55, PREOPERCLE + 0.95, ring) * cover
    head = mix(head, (92, 88, 66), 0.54 * crease * side * step(0.92, 0.62, t))
    # The dark patch high on the gill cover, its spine, and the soft pale flap along its edge.
    rear = GILL_RING - ring
    head = mix(head, (66, 64, 44), 0.62 * step(1.0, 0.45, np.hypot((d - 2.16) / 0.19, (y - 1.44) / 0.10) + 0.5 * (noise(bd * 8, by * 9, 15) - 0.5)) * cover)
    head = mix(head, (66, 64, 46), 0.42 * step(0.34, 0.12, rear) * step(2.0, 2.4, k) * step(6.0, 5.2, k) * cover)
    head = mix(head, (218, 214, 188), 0.65 * step(0.11, 0.05, rear) * step(1.9, 2.5, k) * step(6.8, 6.2, k))
    # folds of the gill membrane under the cover
    head *= (1 - 0.13 * step(0.10, 0.04, np.abs(rear - 0.42)) * step(5.2, 5.6, k) * step(6.9, 6.5, k))[..., None]

    # behind the corner of the mouth the colours of the lower jaw run on
    below = step(1.40, 1.06, d) * step(0.0, -0.02, y - mouth(d)) * (ring >= 3)
    head = mix(head, (236, 234, 218), 0.7 * below)
    # Upper jaw: a pale lip and the dark cleft.
    cleft = mouth(d)
    head = mix(head, (228, 226, 208), 0.55 * (d < CORNER) * (y < cleft + 0.070) * (y > cleft) * (k > 2.9))
    head = mix(head, (92, 86, 62), 0.40 * (d < 0.44) * step(0.028, 0.008, np.abs(y - cleft - 0.090)) * (k > 2.9))
    head = mix(head, (84, 72, 62), 0.75 * (d > CORNER) * (d < 1.08) * (np.abs(y - cleft) < 0.012) * (k > 3))
    head = mix(head, (120, 112, 96), 0.45 * (d < CORNER) * step(0.034, 0.012, y - cleft) * (k > 3))
    # the dark tip of the snout, and a dusky stroke from it through the eye
    head = mix(head, (88, 82, 58), 0.30 * step(0.22, 0.05, d) * step(0.02, 0.07, y - cleft))
    head = mix(head, (74, 68, 46), 0.36 * line(d, y, [(0.20, 1.03), (0.62, 1.09)], 0.022, 0.05) * (k > 2.5))

    # The eye sits in a dark ring under a low brow. Nostrils.
    head = mix(head, (84, 78, 52), 0.55 * step(1.36, 1.14, socket) * (k > 2.3))
    for at, size in (((0.500, 1.165), 0.022), ((0.405, 1.125), 0.016)):
        head = mix(head, (30, 28, 20), 0.85 * (np.hypot(d - at[0], y - at[1]) < size) * (k > 1.5))
    return head


def paint_jaw(attrs):
    """Whitish, dusky along the lip and at the tip."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.35, 2.0, 3.0, 4.0], [(206, 202, 180), (226, 223, 204), (234, 232, 216), (240, 238, 226), (244, 242, 232)])
    colour = mix(colour, (122, 114, 88), 0.62 * step(0.36, 0.08, d) * step(4.0, 1.6, k))
    colour = mix(colour, (172, 166, 142), 0.42 * step(0.16, 0.05, np.abs(k - 1.62)) * step(0.10, 0.22, d))  # fold under the lip
    colour *= (1 + 0.06 * (noise(d * 9, k * 4, 7) - 0.5))[..., None]
    return mix(colour, (138, 128, 112), 0.50 * step(1.22, 1.05, k))


def paint_maxilla(attrs):
    """A pale silver plate, darker along its edges."""
    d, y = attrs[..., 0], attrs[..., 1]
    high = np.interp(d, [0.36, 0.76, 1.16], [0.968, 0.890, 0.795])
    low = np.interp(d, [0.36, 0.74, 1.09, 1.16], [0.885, 0.768, 0.590, 0.795])
    across = np.clip((y - low) / np.maximum(high - low, 1e-3), 0, 1)
    colour = ramp(across, [0.0, 0.2, 0.6, 0.85, 1.0], [(200, 197, 176), (230, 228, 210), (216, 214, 196), (184, 180, 154), (128, 122, 94)])
    return mix(colour, (124, 118, 92), 0.50 * step(1.09, 1.14, d))


def paint_inside(name):
    """The mouth from within: a pale rim, flesh, dark towards the gullet."""
    v, u = np.mgrid[0:INSIDE[1], 0:INSIDE[0]]
    along, across = (u - 0.5) / (INSIDE[0] - 2), (v - 0.5) / (INSIDE[1] - 2)
    colour = ramp(along, [0.0, 0.35, 0.68, 0.95], [(230, 200, 186), (220, 164, 152), (164, 94, 90), (72, 34, 36)])
    rim = np.interp(along, [0.0, 0.10, 0.26, 0.53, 0.92], [0.24, 0.40, 0.56, 0.77, 0.96])
    colour = mix(colour, (240, 228, 214), 0.75 * step(0.20, 0.08, rim - across))
    if name == "tongue":
        colour = mix(colour, (234, 208, 198), 0.6 * step(0.30, 0.18, across) * step(0.25, 0.35, along) * step(0.85, 0.65, along))
    # The lips: whatever shows through the cleft of the closed mouth has their colour.
    front = 0.14
    lip = np.maximum(step(front, front - 0.06, along), step(0.14, 0.08, rim - across) * step(0.98, 0.88, along))
    return mix(colour, ramp(along, [0.0, 0.2, 0.45, 0.66], [(124, 116, 94), (138, 128, 108), (122, 108, 94), (88, 74, 66)]), lip)


def paint_teeth(colour, alpha):
    """A row of pointed teeth, the gum at the top: a canine and a smaller one behind it, then short even teeth."""
    x0, y0 = LAYOUT["teeth"]
    for at, long_ in ((0, 5), (4, 4), (8, 2), (11, 2), (14, 3), (17, 2), (20, 2), (23, 2), (26, 2), (29, 1), (32, 1), (35, 1)):
        for row in range(long_):
            for column in range(2 if row < long_ - 2 or (long_ < 4 and row == 0) else 1):
                colour[y0 + row, x0 + at + column], alpha[y0 + row, x0 + at + column] = (252, 250, 238), True


def paint_eye(attrs):
    """The glassy eye: a bronze iris with a bright silver-gold ring round a wide pupil, in which a milky shine lies, as from the mirror behind a zander's retina."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.3, 0.3, 0.9], [(244, 242, 220), (232, 226, 188), (206, 192, 140), (146, 130, 84)])
    colour = mix(colour, (138, 122, 78), 0.45 * step(0.74, 0.92, radius))
    pupil = np.hypot(a + 0.02, b)
    colour = np.where((pupil < 0.66)[..., None], (255, 252, 226), colour)
    glass = ramp(np.hypot(a - 0.16, b + 0.20), [0.0, 0.22, 0.44, 0.60], [(176, 192, 190), (128, 146, 148), (48, 58, 64), (18, 22, 28)])
    colour = np.where((pupil < 0.56)[..., None], glass, colour)
    colour = np.where((radius > 0.93)[..., None], (56, 50, 34), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.23)) < 0.092)[..., None], (255, 255, 252), colour)
    return colour, radius <= 1.0


def fin_map(p, q, rays):
    """The map of a fin that also knows the place of each point itself."""
    result = paintkit.FinMap(p, q, rays)
    result.p, result.q = p, q
    return result


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.0095):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def rows_of_spots(m, distance, spacing, half, seed):
    """Strength 0..1 of rows of small dark spots, one in most of the cells between two rays: broken rows, never a band. The rows lie `spacing` apart, counted from where `distance` is 0."""
    at = distance / spacing + 0.45 * (paintkit.cell_random(m.cell, 0, seed) - 0.5)
    row = np.round(at)
    size = half * (0.8 + 0.4 * paintkit.cell_random(m.cell, row, seed + 1))
    here = (row >= 0) & (paintkit.cell_random(m.cell, row, seed + 2) > 0.34)
    return m.inside * here * step(0.02, 0.14, m.across) * step(0.98, 0.86, m.across) * step(1.15, 0.75, np.abs(at - row) * spacing / size)


def paint_caudal(m):
    """The tones of the flank run out into the pale fin, on some rays further than on others; rows of dark spots cross it."""
    share = np.clip(np.where(m.inside, 1 - m.position, (top(8.25) - m.q) / (top(8.25) - bot(8.25))), 0, 1)
    flank = mix(ramp(share, *BACK_TO_BELLY), (170, 164, 126), 0.35)
    # The fin stands upright: it gets less light than the back before it and more than the belly.
    flank *= np.interp(share, [0.0, 0.12, 0.30, 0.62, 0.80, 1.0], [1.45, 1.28, 1.06, 1.0, 0.94, 0.90])[..., None]
    net = scales(np.floor(m.p * DENSITY).astype(int), np.floor(m.q * DENSITY).astype(int))[0]
    flank *= (1 + 0.13 * net * step(0.28, 0.05, m.along))[..., None]
    pale = ramp(m.along, [0.0, 0.5, 1.0], [(196, 190, 148), (218, 214, 180), (212, 210, 184)])
    pale *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, 33) - 0.5))[..., None]
    end = 0.10 + 0.20 * paintkit.cell_random(m.cell, 0, 42) + 0.05 * np.abs(m.across - 0.5)
    colour = mix(flank, pale, step(end - 0.14, end + 0.16, m.along))
    colour = rays_of(m, colour, (168, 161, 122), 0.50 * step(0.02, 0.30, m.along))
    colour = mix(colour, (84, 80, 56), 0.60 * rows_of_spots(m, m.p - 0.22 * np.abs(m.q - AXIS) - 8.62, 0.155, 0.030, 61) * step(0.97, 0.90, m.along))
    return colour, m.inside & (m.along <= 1 - 0.012 * np.sin(np.pi * m.across))


def tail_cut(mask, attrs, tail_rays):
    """Where the skin on the wedge of the tail is cut away, in a ragged line along the rays."""
    d, y = attrs[..., 2] + LENGTH / 2, attrs[..., 1]
    fan = fin_map(d, y, tail_rays)
    limit = TAIL_CUT[0] + (TAIL_CUT[1] - TAIL_CUT[0]) * paintkit.cell_random(fan.cell, np.floor(fan.across * 2), 43)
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
    """First dorsal fin: a pale membrane with rows of dark dashes, notched behind each of the strong whitish spines."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(186, 180, 140), (212, 208, 172), (198, 194, 162)])
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 4, 21) - 0.5) - 0.22 * step(0.14, 0.0, m.along))[..., None]
    # The rows run level with the back: count them in height, not in shares of the ray, so that the short spines at the end carry fewer.
    height = m.q - np.interp(m.p, OUTLINE.at, OUTLINE.columns["top"])
    at = (height - 0.14) / 0.175 + 0.50 * (paintkit.cell_random(m.cell, 0, 25) - 0.5)
    size = 0.036 * (0.75 + 0.6 * paintkit.cell_random(m.cell, np.round(at), 22))
    dash = step(1.2, 0.7, np.abs(at - np.round(at)) * 0.175 / size) * (at > -0.5) * m.inside * step(0.04, 0.16, m.across) * step(0.99, 0.88, m.across)
    colour = mix(colour, (78, 74, 54), 0.68 * dash)
    colour = mix(colour, (92, 88, 66), 0.45 * step(0.80, 0.92, m.along))
    spines = (m.ray < np.interp(m.along, [0.0, 1.0], [0.022, 0.011])) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(236, 232, 204), (232, 228, 200), (196, 192, 164)]), colour)
    limit = np.interp(m.across, [0.0, 0.2, 0.6, 1.0], [0.95, 0.88, 0.80, 0.84])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, base, tip, ray, seed, edge=None, spines=0, depth=0.02, branch=0.5, spots=False):
    """A soft-rayed fin, optionally with rows of spots, a darker edge and, in front, pale spines."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [base, mix(np.array(base, float), tip, 0.5), tip])
    colour *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, seed) - 0.5) - 0.18 * step(0.13, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray, 0.50, branch)
    if spots:
        colour = mix(colour, (84, 80, 56), 0.62 * rows_of_spots(m, m.q - np.interp(m.p, OUTLINE.at, OUTLINE.columns["top"]) - 0.12, 0.145, 0.032, seed) * step(0.96, 0.88, m.along))
    if edge:
        colour = mix(colour, edge, 0.55 * step(0.86, 0.99, m.along))
    if spines:
        front = (m.ray < 0.014) & (m.position < (spines - 0.5) / (m.count - 1)) if spines > 0 else (m.ray < 0.014) & (m.position > 1 + (spines + 0.5) / (m.count - 1))
        colour = np.where(front[..., None], (236, 233, 212), colour)
    return colour, m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m: paint_soft(m, (190, 184, 140), (216, 211, 176), (236, 232, 206), 31, edge=(160, 155, 124), spines=1, spots=True, branch=2),
    "anal": lambda m: paint_soft(m, (226, 220, 192), (214, 211, 188), (182, 177, 148), 32, spines=-2),
    "caudal": paint_caudal,
    "pectoral": lambda m: paint_soft(m, (240, 226, 172), (246, 238, 202), (208, 196, 150), 34, branch=2),
    "pelvic": lambda m: paint_soft(m, (206, 198, 160), (204, 198, 168), (180, 173, 140), 35, branch=2, spines=1),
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
    for name, plain in (("gills", (70, 58, 52)), ("fold", (122, 100, 92))):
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
    paint_teeth(colour, alpha)
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.4, 50), ("tail", 2.6, 100), ("caudal_fin", 4.2, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 3, l + 80), s * (-6 + 14 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.2 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising along the bottom: 1.4 easy beats a second. The head stays calm, the wave grows in the rear half.
    swim = animkit.Clip(0.72, 16)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.0, 55), ("tail", 9.0, 110), ("caudal_fin", 12.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (17 + 2 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (8, sign * 6, 0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.80, 1))  # half folded
    clips["swim"] = swim

    # Fleeing: five powerful beats a second, the spines laid down, the paired fins pressed on.
    dart = animkit.Clip(0.2, 10)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 10.5, 55), ("tail", 15.5, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 26, 0))
        dart.hold(f"pelvic_{side}", "rotation", (18.3, sign * 13.7, sign * -72.9))  # flat under the belly
    dart.hold("dorsal_fin_1", "scale", (1, 0.22, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.85, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.6, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.49 + 0.30 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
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
