"""Corvina drum (Cilus gilberti): model, texture and animations.

    python tools/species/corvina_drum.py            writes the three asset files
    python tools/species/corvina_drum.py --layout   writes a texture that shows the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the tips of the
jaws to the tips of the tail. Lengths below are `d`, units behind the jaws; heights are `y` above the
entity's origin, with the belly at 0.2. The outline is averaged from three photographs of fresh fish seen from
the side: greatest depth 24 % of the total length, just behind the start of the spiny dorsal fin at 29 %,
gill cover 24 %, tail stalk 9 %. The back is slightly arched, the belly nearly straight.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "corvina_drum"
WIDTH, HEIGHT = 512, 256
DENSITY = 55        # texels per unit: a texel is a little over a millimetre of fish
EYE_DENSITY = 100
LENGTH = 9.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.40, 2.180, 0.325, 0.500),
    (1.92, 2.360, 0.258, 0.565),
    (2.40, 2.456, 0.226, 0.610),
    (2.88, 2.514, 0.208, 0.628),
    (3.36, 2.533, 0.200, 0.628),
    (3.84, 2.506, 0.200, 0.612),
    (4.25, 2.446, 0.200, 0.585),
    (4.80, 2.325, 0.212, 0.525),
    (5.28, 2.187, 0.250, 0.468),
    (5.76, 1.986, 0.348, 0.392),
    (6.24, 1.752, 0.480, 0.305),
    (6.75, 1.556, 0.578, 0.222),
    (7.20, 1.480, 0.614, 0.155),
    (7.75, 1.490, 0.595, 0.095),
    (8.30, 1.490, 0.595, 0.095),
])
JOINTS = (4.25, 6.75, 7.75)         # body | rear | tail | caudal fin
AXIS = 1.043                        # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. The back is a blunt ridge, the belly broader.
BODY_SHAPE = [(0.37, 0.030), (0.72, 0.125), (0.93, 0.275), (1.00, 0.45), (0.985, 0.61), (0.86, 0.78), (0.53, 0.935)]
TAIL_SHAPE = [(0.44, 0.045), (0.79, 0.160), (0.96, 0.310), (1.00, 0.47), (0.97, 0.61), (0.85, 0.77), (0.54, 0.915)]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored; on the upper jaw this point is the lip
LIP = 4

# The head, ring by ring: d, half width x and height y of every point. On rings 0 to 2, the upper jaw,
# the points after the lip are the palate. Between points 3 and 4 lies the flat that carries the eye.
HEAD = [
    [(0.020, 0.000, 1.352), (0.028, 0.084, 1.344), (0.045, 0.150, 1.310), (0.065, 0.186, 1.246), (0.080, 0.198, 1.150),
     (0.075, 0.160, 1.151), (0.060, 0.110, 1.152), (0.020, 0.055, 1.154), (0.000, 0.000, 1.154)],
    [(0.225, 0.000, 1.548), (0.225, 0.118, 1.536), (0.230, 0.208, 1.490), (0.235, 0.250, 1.402), (0.240, 0.288, 1.075),
     (0.240, 0.240, 1.083), (0.240, 0.165, 1.097), (0.240, 0.080, 1.117), (0.240, 0.000, 1.120)],
    [(0.440, 0.000, 1.672), (0.440, 0.136, 1.660), (0.440, 0.240, 1.620), (0.440, 0.294, 1.552), (0.440, 0.372, 0.965),
     (0.440, 0.310, 0.985), (0.440, 0.210, 1.017), (0.440, 0.105, 1.042), (0.440, 0.000, 1.045)],
    # corner of the mouth, under the hind edge of the eye: the last points are the lower jaw
    [(0.820, 0.000, 1.888), (0.820, 0.166, 1.876), (0.820, 0.298, 1.822), (0.820, 0.366, 1.725), (0.820, 0.458, 0.775),
     (0.820, 0.452, 0.700), (0.820, 0.408, 0.610), (0.820, 0.250, 0.522), (0.820, 0.000, 0.502)],
    # the cheek
    [(1.220, 0.000, 2.086), (1.220, 0.194, 2.072), (1.220, 0.346, 2.006), (1.220, 0.430, 1.880), (1.220, 0.548, 1.120),
     (1.220, 0.552, 0.880), (1.215, 0.490, 0.635), (1.170, 0.310, 0.423), (1.120, 0.000, 0.388)],
    # edge of the preopercle, sweeping forward to the throat, then the crease behind it
    [(1.520, 0.000, 2.222), (1.540, 0.216, 2.207), (1.580, 0.396, 2.118), (1.615, 0.498, 1.900), (1.655, 0.602, 1.280),
     (1.625, 0.606, 0.980), (1.545, 0.538, 0.680), (1.390, 0.342, 0.390), (1.270, 0.000, 0.350)],
    [(1.640, 0.000, 2.264), (1.660, 0.224, 2.249), (1.700, 0.402, 2.155), (1.730, 0.488, 1.930), (1.778, 0.568, 1.290),
     (1.745, 0.570, 0.980), (1.655, 0.512, 0.670), (1.490, 0.340, 0.373), (1.370, 0.000, 0.332)],
    # the gill cover's edge with its blunt point
    [(1.960, 0.000, 2.370), (1.970, 0.240, 2.354), (1.990, 0.448, 2.248), (2.080, 0.572, 1.975), (2.330, 0.646, 1.440),
     (2.280, 0.654, 1.080), (2.110, 0.590, 0.710), (1.830, 0.398, 0.361), (1.570, 0.000, 0.302)],
]
STEP = (0.0, 0.0, 0.018, 0.050, 0.062, 0.060, 0.050, 0.024, 0.0)  # how far the gill cover stands out from the shoulder
MOUTH_CORNER = 0.82


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, and of the painted end of the cleft behind its corner."""
    return np.interp(d, [0.08, 0.24, 0.44, 0.82, 0.98], [1.150, 1.075, 0.965, 0.775, 0.705])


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
    end[:, 2] += 0.46
    return [
        *head,
        shoulder,
        section([2.52, 2.52, 2.54, 2.60, 2.78, 2.74, 2.60, 2.40, 2.28], BODY_SHAPE),
        section(3.15, BODY_SHAPE),
        section(3.70, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(4.80, BODY_SHAPE),
        section(5.30, BODY_SHAPE),
        section(5.78, BODY_SHAPE),
        section(6.26, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(7.20, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 5, 7, 12, 17, 19
EYE = dict(d=0.645, y=1.438, radius=0.160)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (376, 136), "dorsal_1": (177, 166), "dorsal_2": (2, 175), "anal": (268, 166), "pelvic": (268, 230),
          "pectoral": (177, 227), "jaw": (430, 12), "eye": (2, 2), "maxilla": (350, 18), "palate": (350, 2), "tongue": (380, 2), "gills": (410, 2), "fold": (420, 2)}
INSIDE = (28, 12)  # texels of the palate and of the floor of the mouth, along and across
PATCH = 6          # side of the plain patches for the gill slit and the fold at the corner of the mouth


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Ten spines, the third and fourth the longest; the last ones are so short that a deep notch lies before the second fin.
    bases = np.linspace(2.80, 4.12, 10)
    lengths = [0.34, 0.62, 0.80, 0.82, 0.75, 0.64, 0.50, 0.36, 0.24, 0.15]
    angles = np.radians(np.linspace(24, 62, 10))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    # The second dorsal fin, very long and low: one spine and about twenty rays, a little shorter towards the tail.
    count = np.arange(21)
    bases = np.linspace(4.32, 6.98, 21)
    heights = np.interp(count, [0, 1, 2, 4, 9, 15, 19, 20], [0.30, 0.42, 0.47, 0.47, 0.40, 0.34, 0.31, 0.27])
    lean = np.interp(count, [0, 2, 20], [0.17, 0.27, 0.33])
    dorsal_2 = [((b, float(top(b))), (b + l, float(top(b + l)) + h)) for b, h, l in zip(bases, heights, lean)]
    # The anal fin is short: two spines, the second strong, and eight rays.
    bases = np.linspace(5.38, 6.06, 10)
    tips = [(5.58, 0.140), (5.86, -0.130), (6.12, -0.270), (6.24, -0.265), (6.30, -0.170), (6.34, -0.060), (6.37, 0.050), (6.40, 0.160), (6.43, 0.265), (6.45, 0.360)]
    anal = [((b, float(bot(b))), t) for b, t in zip(bases, tips)]

    # Tail fin, from the lower to the upper edge: the hind edge is an S, full in the middle and lower rays, hollow above them.
    tips = [(8.25, -0.505), (8.70, -0.690), (9.15, -0.850), (9.48, -0.945), (9.590, -0.900), (LENGTH, -0.760), (9.585, -0.600), (9.575, -0.440), (9.555, -0.280), (9.530, -0.120),
            (9.495, 0.040), (9.450, 0.190), (9.405, 0.350), (9.380, 0.510), (9.390, 0.670), (9.445, 0.830), (9.510, 0.955), (9.15, 0.885), (8.70, 0.715), (8.25, 0.520)]
    caudal = [((7.80, AXIS + 0.42 * s), (d, AXIS + h)) for s, (d, h) in zip(np.linspace(-1, 1, 20), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(1.18, 0.185), (1.34, 0.165), (1.37, 0.115), (1.24, -0.020), (1.02, -0.130), (0.76, -0.200), (0.50, -0.220)], 12)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.130, -0.130, 12), tips)]
    tips = along_contour([(0.92, 0.150), (1.08, 0.110), (1.10, 0.050), (0.96, -0.100), (0.76, -0.210), (0.52, -0.240)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.085, -0.085, 7), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 5, 9], embed=0.12),
        "dorsal_2": Fin(dorsal_2, [0, 2, 7, 13, 20], embed=0.12),
        "anal": Fin(anal[::-1], [0, 6, 7, 9], embed=0.12),
        "caudal": Fin(caudal, [0, 3, 4, 9, 13, 16, 19], embed=0.18),
        "pectoral": Fin(pectoral, [0, 3, 7, 11], embed=0.10),
        "pelvic": Fin(pelvic, [0, 3, 6], embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.565, 1.020, z(2.36)])
PECTORAL_ALONG = unit([0.44, -0.12, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.225, 0.285, z(2.60)])
PELVIC_ALONG = unit([0.24, -0.33, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.42, -0.86, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.015, 0.130, 1.152, 1.020), (0.095, 0.230, 1.144, 0.905), (0.250, 0.300, 1.066, 0.772), (0.450, 0.380, 0.955, 0.645), (0.890, 0.486, 0.736, 0.452)]
JAW_PIVOT = np.array([0.0, 0.750, z(0.89)])
GAPE = 30  # degrees of a wide strike

# The maxilla, the plate that ends below the hind edge of the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.30, 1.112), (0.30, 1.048), 0.008), ((0.60, 1.030), (0.58, 0.878), 0.022), ((0.90, 0.905), (0.84, 0.690), 0.024)]


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 5), range(0, POINTS - 1), sides=(1,)):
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
    model.bone("root", None, (0, 1.25, 0))
    body = model.bone("body", "root", (0, 1.25, z(3.1)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(2.80), z(2.80)))
    model.bone("dorsal_fin_2", "rear", (0, top(4.32), z(4.32)))
    model.bone("anal_fin", "rear", (0, bot(5.38), z(5.38)))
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
        return [(x + 1 + (INSIDE[0] - 2) * np.clip((p[2] - z(0)) / 0.94, 0, 1), y + 1 + (INSIDE[1] - 2) * np.clip(abs(p[0]) / 0.47, 0, 1)) for p in points]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring: the snout lies lower than the rest, so one height for all would turn faces inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < 3 and k >= LIP:          # palate and back of the mouth
            mesh.add(points, inside_mouth("palate", points), outward=(0, -1, -0.3), island="palate")
        elif i == GILL_RING and k >= 2:  # the edge of the gill cover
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
        reach = (0.10 if index == FIRST_CAUDAL else 0.05) + 0.25 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.91, 0.955, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sectors = range(1, POINTS - 2) if index == FIRST_CAUDAL else None  # at the slender end back and belly hardly open
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=sectors):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Seen from behind, the open end of the wedge would show the hollow body: a wall inside closes it, with the skin over it.
    ring, flat = loft.rings[FIRST_CAUDAL] * (0.80, 0.97, 1) + (0, 0.03 * AXIS, 0.06), loft.flat[FIRST_CAUDAL] + corner
    for k in range(1, POINTS - 1):
        caudal.add([ring[k] * (-1, 1, 1), ring[k], ring[k + 1], ring[k + 1] * (-1, 1, 1)], [flat[k], flat[k] + (3, 0), flat[k + 1] + (3, 0), flat[k + 1]],
                   outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 0.04 if d < 0.2 else 0.0
        floor = -0.30 * depth if d > 0.05 else -0.02
        return [(0, lip + floor, z(d)), (w, lip, z(d + sweep)), (0.95 * w, chin + 0.50 * depth, z(d + 1.2 * sweep)), (0.60 * w, chin + 0.11 * depth, z(d + 1.3 * sweep)), (0, chin, z(d + 1.2 * sweep))]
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
    lip = np.array([0.395, 0.838, z(0.68)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.372, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        fold = [p * (side, 1, 1) for p in (np.array([0.430, 0.752, z(0.83)]), lip, folded)]
        jaw.add(fold, patch("fold", 3), outward=(side, 0, 0), island="tongue")

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        return np.array([wall(loft, d, max(y, float(mouth(min(d, MOUTH_CORNER))) + 0.004 if d < MOUTH_CORNER else y)) + out, y, z(d)]), plate_corner + np.array([d - MAXILLA[0][0][0], MAXILLA[0][0][1] - y]) * DENSITY, (d, y, 0.0)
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
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=3, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",))
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.08, 0.16, 0.25, 0.34, 0.44, 0.56, 0.70, 0.85, 1.00],
                 [(54, 64, 78), (66, 78, 94), (90, 104, 120), (134, 151, 165), (178, 193, 203), (210, 222, 228), (227, 236, 239), (239, 245, 245), (244, 247, 245), (250, 250, 247)])
BRONZE = (152, 132, 100)
VIOLET = (126, 114, 160)
DARK = (44, 50, 58)
WHITE = (250, 252, 250)
YELLOW = (240, 188, 50)
ORANGE = (232, 158, 40)
DUSK = (92, 98, 104)     # the grey of the dorsal and upper tail fin
TAIL_CUT = (7.97, 8.13)  # between these lengths the skin ends on the fin, at another place on every ray
# One scale, in texels: about 60 of them stand along the lateral line. Its rear edge is an arc of shade, its middle
# shines. Every row is shifted the same way, so that the scales stand in slanting rows, as on the fish.
SCALE = np.array([[0.1, 0.1, 0.0, -0.75, -0.35], [0.3, 0.6, 0.5, 0.0, -1.0], [0.3, 0.6, 0.5, 0.0, -1.0], [0.1, 0.1, 0.0, -0.75, -0.35]])
SLANT = 3   # texels by which each row of scales lies further forward than the one above it
# The game shades each facet as a whole; this takes the edge off the steps between them.
FACET_EASE = ([0.0, 1.0, 1.96, 2.04, 2.96, 3.04, 3.96, 4.04, 4.96, 5.04, 5.96, 6.04, 7.0, 8.0], [0.95, 0.98, 0.95, 1.05, 0.96, 1.05, 0.99, 1.02, 1.00, 1.05, 1.02, 1.07, 1.03, 1.0])


def lateral_line(d):
    """Height of the lateral line: it follows the arch of the back over the pectoral fin and then sinks to the middle of the tail."""
    return np.interp(d, [2.05, 2.40, 2.90, 3.80, 4.80, 5.50, 6.25, 7.20, 8.6], [1.93, 1.945, 1.905, 1.750, 1.500, 1.300, 1.140, 1.060, 1.040])


def scales(xs, ys):
    """Light and shade -1..1 of the net of scales, a random number for each scale and the slanting row it stands in."""
    rows, columns = SCALE.shape
    row = ys // rows
    along = xs + row * SLANT
    return SCALE[ys % rows, along % columns], paintkit.cell_random(along // columns, row, 5), along // columns


def paint_skin(mask, attrs, tail_rays):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    colour = ramp(np.clip(t + 0.05 * (noise(d * 2.0, t * 4, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    # the gleam of bronze and violet on back and upper flank, in broad clouds
    cloud = noise(d * 1.1, t * 4, 2)
    gleam = step(0.02, 0.12, t) * step(0.62, 0.34, t)
    colour = mix(colour, colour * 0.45 + np.array(BRONZE) * 0.62, 0.42 * gleam * step(0.48, 0.80, cloud))
    colour = mix(colour, colour * 0.50 + np.array(VIOLET) * 0.58, 0.40 * gleam * step(0.52, 0.22, cloud))
    colour *= np.interp(t, [0.0, 0.05, 0.16], [0.88, 0.95, 1.0])[..., None]
    colour *= np.interp(k, *FACET_EASE)[..., None]

    # Scales: darker rims, strongest on the back, faint towards the belly, with glints in the upper half.
    net, chance, slanting = scales(xs, ys)
    strength = np.interp(t, [0.0, 0.10, 0.30, 0.50, 0.72, 0.92], [0.13, 0.17, 0.16, 0.11, 0.06, 0.0])
    colour *= (1 + strength * net + 0.05 * step(0.94, 0.7, t) * (chance - 0.5))[..., None]
    # the faint dark rows that slant upwards and back along the scales: every second one, now stronger, now weaker
    rows = (slanting % 2 == 0) * step(0.10, 0.20, t) * step(0.74, 0.52, t) * step(2.3, 2.9, d) * step(7.6, 6.6, d)
    colour *= (1 - 0.115 * rows * (0.55 + 0.45 * noise(d * 1.6, t * 5, 6)))[..., None]
    shine = step(0.04, 0.14, t) * step(0.48, 0.32, t) * (net > 0.45) * (0.25 + 0.75 * chance)
    colour = mix(colour, (224, 234, 240), 0.26 * shine)

    # The lateral line: thin and dark, over it a breath of light.
    offset = y - lateral_line(d)
    colour *= (1 - 0.30 * (np.abs(offset) < 0.0115) * (d < 7.8) + 0.06 * (np.abs(offset - 0.024) < 0.0115))[..., None]

    # Where fins stand on the body.
    on_back = ((d > 2.78) & (d < 4.18)) | ((d > 4.28) & (d < 7.0))
    colour *= (1 - 0.22 * (t < 0.0085) * on_back)[..., None]
    colour = mix(colour, (226, 196, 128), 0.45 * step(0.955, 0.985, t) * step(5.30, 5.42, d) * step(6.16, 6.04, d))
    # On the wedge at the end of the tail the skin takes on the paint of the fin under it, ray by ray.
    fan = fin_map(d, y, tail_rays)
    colour = mix(colour, paint_caudal(fan)[0], step(7.68, 7.92, d + 0.12 * (paintkit.cell_random(fan.cell, 0, 41) - 0.5)) * np.where(k < 6.95, 1.0, 0.55))  # less so on the lower edge, which lies in the dark anyway
    # the wedge stands steeper than the stalk before it: darker than its back, lighter than its belly; this evens the step out where
    # they meet and fades towards the fin, which stands upright like the wedge. Only its narrow upper edge stays darker, as it faces the light.
    colour *= (1 + (d > JOINTS[2]) * step(8.03, 7.79, d) * (np.interp(k, [1.0, 1.05, 2.4, 3.2, 5.0, 6.0, 6.95, 7.0], [1.0, 1.18, 1.09, 1.0, 1.0, 0.95, 0.95, 1.0]) - 1))[..., None]
    colour *= (1 - 0.32 * step(7.73, 7.86, d) * (k < 1.0))[..., None]
    # shadow under the edge of the gill cover, the bright shoulder girdle behind it, a dusky axil under the pectoral fin
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, WHITE, 0.34 * step(0.60, 0.40, behind) * step(3.0, 3.8, k) * step(7.6, 6.6, k))
    colour *= (1 - 0.44 * step(0.24, 0.02, behind) * step(0.8, 1.8, k) * step(7.8, 6.6, k))[..., None]
    colour = mix(colour, (112, 116, 118), 0.55 * step(1.0, 0.2, np.hypot((d - 2.44) / 0.12, (y - 1.03) / 0.20)))
    # the dark mark at the upper end of the gill slit
    colour = mix(colour, DARK, 0.45 * step(1.0, 0.3, np.hypot((d - 2.20) / 0.20, (y - 1.96) / 0.10)))

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.018):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


HEAD_TO_THROAT = ([0.00, 0.10, 0.19, 0.28, 0.38, 0.50, 0.64, 0.80, 1.00],
                  [(54, 63, 76), (64, 74, 88), (90, 102, 116), (138, 152, 163), (182, 194, 201), (212, 222, 225), (229, 237, 237), (241, 246, 245), (249, 250, 247)])
# rear edge of the preopercle, from the upper cheek round to the throat
PREOPERCLE_EDGE = [(1.615, 1.88), (1.655, 1.28), (1.625, 0.98), (1.545, 0.68), (1.40, 0.42)]


def paint_head(mask, x, y, d, k, ring, t, xs, ys):
    """Dark crown, silver cheek and gill cover, white throat. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bt, by = block(d), block(t), block(y)
    head = ramp(t, *HEAD_TO_THROAT)
    # The upper jaw has no throat below it, so its own girth would paint its side white: colour it by height.
    roof = np.interp(d, [0.020, 0.225, 0.44, 0.82, 1.22], [1.352, 1.548, 1.672, 1.888, 2.086])
    snout = ramp((y - mouth(d)) / (roof - mouth(d)), [0.0, 0.16, 0.36, 0.56, 0.78, 1.0], [(208, 214, 213), (192, 201, 204), (160, 172, 179), (122, 135, 146), (80, 91, 105), (58, 67, 80)])
    head = np.where((ring < 3)[..., None], snout, mix(head, snout, step(3.9, 3.0, ring) * (y > mouth(d) - 0.02)))
    fleck = noise(bd * 6, bt * 13, 12)
    head *= (1 + 0.12 * (fleck - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    # the gleam of the back on crown, cheek and gill cover
    gleam = step(0.10, 0.22, t) * step(0.70, 0.40, t)
    head = mix(head, head * 0.5 + np.array(BRONZE) * 0.60, 0.36 * gleam * step(0.50, 0.72, noise(bd * 2.2, by * 2.6, 14)))
    head = mix(head, head * 0.5 + np.array(VIOLET) * 0.62, 0.22 * gleam * step(0.48, 0.26, noise(bd * 2.2, by * 2.6, 14)))

    head *= np.interp(k, *FACET_EASE)[..., None]
    # the scales of the back run on over the nape, smaller ones over cheek and gill cover
    net, chance, _ = scales(xs, ys)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    nape = step(1.00, 1.70, d + 0.25 * (noise(bd * 6, bt * 14, 16) - 0.5)) * step(0.30, 0.22, t)
    cheek = step(0.98, 1.16, d) * step(0.18, 0.26, t) * step(0.80, 0.66, t)
    head *= (1 + (0.17 * nape + 0.075 * cheek * (1 - nape)) * net * (socket > 1.3))[..., None]

    # relief: a pale rim on the preopercle and the dark crease behind it
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    cover = ring > PREOPERCLE
    side = step(0.16, 0.24, t)
    head = mix(head, (150, 164, 174), 0.26 * (~cover) * step(1.0, 0.45, np.hypot((d - 1.28) / 0.34, (y - 1.10) / 0.26)))
    head = mix(head, WHITE, 0.42 * side * (~cover) * step(0.070, 0.035, edge))
    crease = step(PREOPERCLE + 1.55, PREOPERCLE + 0.95, ring) * cover
    head = mix(head, (92, 102, 110), 0.48 * crease * side * step(0.94, 0.64, t))
    # Two flat weak points on the gill cover, and a dusky cloud along its upper edge.
    head = mix(head, WHITE, 0.28 * line(d, y, [(1.92, 1.72), (2.12, 1.64)], 0.008) + 0.36 * line(d, y, [(1.96, 1.46), (2.25, 1.42)], 0.008))
    rear = GILL_RING - ring
    head = mix(head, DARK, 0.62 * step(0.50, 0.14, rear + 0.16 * (noise(bd * 7, by * 7, 15) - 0.5)) * step(1.9, 2.7, k) * step(4.2, 3.5, k) * cover)
    head = mix(head, (204, 212, 212), 0.55 * step(0.075, 0.04, rear) * step(3.4, 4.0, k) * step(7.8, 7.2, k))
    # folds of the gill membrane under the cover
    head *= (1 - 0.13 * step(0.10, 0.04, np.abs(rear - 0.42)) * step(6.2, 6.6, k) * step(7.9, 7.5, k))[..., None]

    # behind the corner of the mouth the colours of the lower jaw run on
    below = step(1.12, 0.86, d) * step(0.0, -0.02, y - mouth(d)) * (ring >= 3)
    head = mix(head, (240, 244, 241), 0.7 * below)
    # Upper jaw: a pale lip and the dark cleft.
    cleft = mouth(d)
    upper = d < MOUTH_CORNER
    head = mix(head, (222, 226, 222), 0.55 * upper * (y < cleft + 0.080) * (y > cleft) * (k > 2.9))
    head = mix(head, (92, 102, 110), 0.34 * (d < 0.40) * step(0.026, 0.008, np.abs(y - cleft - 0.098)) * (k > 2.9))
    head = mix(head, (120, 122, 126), 0.45 * step(1.02, 0.90, d) * (d > 0.81) * step(0.034, 0.014, np.abs(y - cleft)) * (k > 3))
    head = mix(head, (116, 116, 120), 0.50 * upper * step(0.034, 0.012, y - cleft) * (k > 3))

    # The eye sits in a dusky ring. Nostrils, the hind one larger, close before the eye.
    head = mix(head, (84, 94, 104), 0.50 * step(1.42, 1.20, socket) * (k > 2.3))
    for at, size in (((0.395, 1.432), 0.022), ((0.310, 1.375), 0.014)):
        head = mix(head, (34, 38, 46), 0.85 * (np.hypot(d - at[0], y - at[1]) < size) * (k > 1.5))
    return head


def paint_jaw(attrs):
    """White with a greyish lip and tip."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.35, 2.0, 3.0, 4.0], [(200, 206, 205), (222, 230, 229), (234, 241, 240), (243, 248, 247), (249, 251, 248)])
    colour = mix(colour, (164, 171, 177), 0.50 * step(0.32, 0.10, d) * step(4.0, 1.8, k))
    colour = mix(colour, (172, 178, 183), 0.50 * step(0.18, 0.06, d))
    colour = mix(colour, (172, 180, 183), 0.40 * step(0.16, 0.05, np.abs(k - 1.62)) * step(0.10, 0.22, d))  # fold under the lip
    colour *= (1 + 0.05 * (noise(d * 10, k * 4, 7) - 0.5))[..., None]
    return mix(colour, (140, 136, 138), 0.50 * step(1.22, 1.05, k))


def paint_maxilla(attrs):
    """A pale silver plate, darker along its edges."""
    d, y = attrs[..., 0], attrs[..., 1]
    high = np.interp(d, [0.30, 0.60, 0.90], [1.112, 1.030, 0.905])
    low = np.interp(d, [0.30, 0.58, 0.84, 0.90], [1.048, 0.878, 0.690, 0.905])
    across = np.clip((y - low) / np.maximum(high - low, 1e-3), 0, 1)
    colour = ramp(across, [0.0, 0.2, 0.6, 0.85, 1.0], [(190, 196, 196), (216, 222, 220), (200, 208, 209), (170, 180, 185), (118, 128, 138)])
    return mix(colour, (118, 128, 136), 0.55 * step(0.845, 0.885, d))


def paint_inside(name):
    """The mouth from within: a pale rim with a band of fine teeth, flesh, dark towards the gullet."""
    v, u = np.mgrid[0:INSIDE[1], 0:INSIDE[0]]
    along, across = (u - 0.5) / (INSIDE[0] - 2), (v - 0.5) / (INSIDE[1] - 2)
    colour = ramp(along, [0.0, 0.35, 0.68, 0.95], [(226, 188, 182), (212, 152, 148), (156, 86, 88), (70, 32, 38)])
    rim = np.interp(along, [0.0, 0.17, 0.36, 0.62, 0.9], [0.24, 0.42, 0.62, 0.80, 0.96])
    colour = mix(colour, (240, 226, 218), 0.75 * step(0.20, 0.08, rim - across))
    if name == "tongue":
        colour = mix(colour, (232, 206, 200), 0.6 * step(0.30, 0.18, across) * step(0.25, 0.35, along) * step(0.85, 0.65, along))
    # The lips: whatever shows through the cleft of the closed mouth has their colour.
    front = 0.66 if name == "palate" else 0.56
    lip = np.maximum(step(front, front - 0.06, along), step(0.19, 0.13, rim - across) * step(0.98, 0.88, along))
    colour = mix(colour, ramp(along, [0.0, 0.2, 0.45, 0.66], [(118, 130, 136), (122, 126, 132), (112, 108, 112), (78, 72, 76)]), lip)
    return colour


def paint_eye(attrs):
    """Pale silvery iris, dusky above, with a golden ring round the pupil and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.5, 0.9], [(224, 230, 220), (200, 206, 190), (158, 164, 152), (104, 112, 112)])
    colour = mix(colour, (116, 118, 104), 0.55 * step(0.70, 0.90, radius))
    pupil = np.hypot(a + 0.02, b)
    colour = np.where((pupil < 0.60)[..., None], (232, 216, 142), colour)
    colour = np.where((pupil < 0.53)[..., None], (12, 14, 20), colour)
    colour = np.where((radius > 0.93)[..., None], (58, 66, 72), colour)
    colour = np.where((np.maximum(np.abs(a + 0.19), np.abs(b - 0.21)) < 0.085)[..., None], (248, 250, 250), colour)
    return colour, radius <= 1.0


def fin_map(p, q, rays):
    """The map of a fin that also knows the place of each point itself."""
    result = paintkit.FinMap(p, q, rays)
    result.p, result.q = p, q
    return result


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.0085):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def paint_caudal(m):
    """The tones of the flank run out into the fin, on some rays further than on others: dusky above, yellow in the lower third."""
    share = np.clip(np.where(m.inside, 1 - m.position, (top(7.75) - m.q) / (top(7.75) - bot(7.75))), 0, 1)
    flank = mix(ramp(share, *BACK_TO_BELLY), DUSK, 0.22)
    # The fin stands upright: it gets less light than the back before it and more than the belly.
    flank *= np.interp(share, [0.0, 0.12, 0.30, 0.62, 0.80, 1.0], [1.40, 1.24, 1.06, 1.0, 0.94, 0.90])[..., None]
    net, _, _ = scales(np.floor(m.p * DENSITY).astype(int), np.floor(m.q * DENSITY).astype(int))
    flank *= (1 + 0.12 * net * step(0.34, 0.08, m.along))[..., None]
    grey = ramp(m.along, [0.0, 0.5, 1.0], [(130, 137, 144), (120, 126, 132), (106, 112, 118)])
    gold = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(216, 190, 122), YELLOW, ORANGE, (196, 124, 36)])
    # from one ray to the next the yellow gains on the grey
    ray = np.clip(1 - m.position + 0.10 * (paintkit.cell_random(m.cell, 0, 44) - 0.5), 0, 1)
    fin = mix(grey, gold, np.interp(ray, [0.42, 0.56, 0.70], [0.06, 0.45, 1.0]))
    fin *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, 33) - 0.5))[..., None]
    end = 0.10 + 0.22 * paintkit.cell_random(m.cell, 0, 42) + 0.05 * np.abs(m.across - 0.5)
    colour = mix(flank, fin, step(end - 0.14, end + 0.16, m.along))
    colour = rays_of(m, colour, colour * 0.76, 0.65 * step(0.02, 0.30, m.along), thickness=0.0100)
    # the lateral line runs on over the middle rays
    colour = mix(colour, (74, 80, 86), 0.42 * (np.abs(m.q - AXIS) < 0.0115) * (m.along < 0.62))
    colour = mix(colour, colour * 0.72, 0.8 * step(0.84, 0.98, m.along))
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
    """First dorsal fin: dusky membrane, notched behind each of the strong pale spines."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(122, 129, 136), (138, 144, 150), (96, 102, 109)])
    colour *= (1 + 0.10 * (noise(m.position * 26, m.along * 4, 21) - 0.5) - 0.24 * step(0.16, 0.0, m.along))[..., None]
    colour *= (1 - 0.16 * step(0.35, 0.0, m.across) * (m.along > 0.1))[..., None]  # the membrane lies in the shade of the spine before it
    spines = (m.ray < np.interp(m.along, [0.0, 1.0], [0.018, 0.010])) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(206, 215, 216), (196, 206, 208), (150, 161, 168)]), colour)
    limit = np.interp(m.across, [0.0, 0.2, 0.6, 1.0], [0.93, 0.84, 0.74, 0.80])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, base, tip, ray, seed, edge=None, spines=0, depth=0.02, branch=0.5):
    """A soft-rayed fin, optionally with a darker edge and, in front, pale spines."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [base, mix(np.array(base, float), tip, 0.5), tip])
    colour *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, seed) - 0.5) - 0.18 * step(0.13, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray, 0.50, branch)
    if edge:
        colour = mix(colour, edge, 0.75 * step(0.80, 0.98, m.along))
    if spines:
        front = (m.ray < 0.013) & (m.position < (spines - 0.5) / (m.count - 1)) if spines > 0 else (m.ray < 0.013) & (m.position > 1 + (spines + 0.5) / (m.count - 1))
        colour = np.where(front[..., None], (226, 224, 208), colour)
    return colour, m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_pectoral(m):
    """Yellow, with a dusky leading edge."""
    colour, alpha = paint_soft(m, (232, 188, 84), (236, 190, 88), (186, 128, 40), 34, branch=2)
    return mix(colour, (118, 108, 88), 0.62 * step(0.34, 0.04, m.position) * step(0.05, 0.25, m.along)), alpha


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m: paint_soft(m, (126, 133, 140), (138, 144, 150), (92, 98, 105), 31, edge=(88, 94, 101), spines=1),
    "anal": lambda m: paint_soft(m, (242, 206, 104), (238, 178, 46), (196, 136, 34), 32),
    "caudal": paint_caudal,
    "pectoral": paint_pectoral,
    "pelvic": lambda m: paint_soft(m, (245, 218, 138), (240, 188, 70), (206, 150, 52), 35, branch=2),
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
    for name, plain in (("gills", (66, 65, 71)), ("fold", (112, 98, 102))):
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

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.4, 50), ("tail", 2.6, 100), ("caudal_fin", 4.2, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 3, l + 80), s * (-6 + 14 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: 1.7 beats a second. The head stays calm, the wave grows in the rear half.
    swim = animkit.Clip(0.6, 15)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 5.5, 55), ("tail", 9.5, 110), ("caudal_fin", 13.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (17 + 2 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (8, sign * 6, 0))
    # half folded; it turns down a little with it, so that its rear end stays on the back
    swim.hold("dorsal_fin_1", "scale", (1, 0.78, 1))
    clips["swim"] = swim

    # Fleeing: 5.5 powerful beats a second, the spines laid down, the paired fins pressed on.
    dart = animkit.Clip(0.18, 8)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 10.5, 55), ("tail", 15.5, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 26, 0))
        dart.hold(f"pelvic_{side}", "rotation", (18.3, sign * 13.7, sign * -72.9))  # flat under the belly
    dart.hold("dorsal_fin_1", "scale", (1, 0.22, 1))
    dart.hold("dorsal_fin_1", "position", (0, -0.03, 0))
    # the long second fin stays up: its base follows the sinking back, and folding would lift its hind end off
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.5, 30)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.64 + 0.36 * max(0.0, -curl(phase)), 0))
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
