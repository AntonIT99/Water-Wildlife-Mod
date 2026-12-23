"""Golden dorado (Salminus brasiliensis): model, texture and animations.

    python tools/species/golden_dorado.py            writes the three asset files
    python tools/species/golden_dorado.py --layout   writes a texture that shows the layout instead

An adult of 65 cm total length at real size: 16 units to the block, so 10.4 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin. The belly lies at 0.55, because the anal fin and the tail reach far below it. The
outline is measured on a living fish photographed exactly from the side: head 22 % of the total length,
greatest depth 22 %, tail stalk 8.5 %, dorsal fin from 43 to 58 %, pelvic fins at 41 %, anal fin from
59 to 78 %, adipose fin at 75 %, fork of the tail at 95 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "golden_dorado"
WIDTH, HEIGHT = 512, 256
DENSITY = 44        # texels per unit: a texel is about 1.4 mm of fish
EYE_DENSITY = 100
TOOTH_DENSITY = 90
FAR_STEP = 5        # the picture seen from afar holds one texel for so many of these, each way
LENGTH = 10.4


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.76, 2.655, 0.552, 0.530),
    (2.23, 2.745, 0.550, 0.580),
    (2.70, 2.792, 0.550, 0.608),
    (3.35, 2.827, 0.550, 0.626),
    (4.30, 2.812, 0.550, 0.618),
    (5.10, 2.694, 0.552, 0.580),
    (5.75, 2.530, 0.565, 0.522),
    (6.50, 2.350, 0.652, 0.430),
    (7.20, 2.215, 0.850, 0.338),
    (7.95, 2.040, 1.080, 0.238),
    (8.25, 2.000, 1.105, 0.206),
    (8.60, 2.015, 1.060, 0.174),
    (9.00, 2.050, 1.020, 0.120),
])
# Height of the widest points. A smooth line, because the rows of dots run along it.
FLANK = ([1.80, 3.35, 5.75, 7.20, 7.95, 8.60, 9.00], [1.400, 1.420, 1.455, 1.480, 1.490, 1.490, 1.490])
JOINTS = (5.75, 7.95, 8.60)         # body | rear | tail | caudal fin
AXIS = 1.490                        # height of the middle of the tail
# Cross-sections of the trunk: for the eight points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. A strong fish, only slightly
# compressed, with a broad back.
BODY_SHAPE = [(0.33, 0.022), (0.625, 0.108), (0.835, 0.255), (0.958, 0.425), (1.00, 0.590), (0.950, 0.735), (0.805, 0.865), (0.500, 0.962)]
TAIL_SHAPE = [(0.37, 0.036), (0.680, 0.135), (0.870, 0.285), (0.975, 0.445), (1.00, 0.590), (0.945, 0.730), (0.795, 0.860), (0.490, 0.955)]
POINTS = 10     # of a half ring
WIDEST = 5      # index of the widest point: the texture is anchored there, and the rows of dots run along it
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Between points 3 and 4 lies the
# flat that carries the eye.
HEAD = [
    [(0.030, 0.000, 1.738), (0.034, 0.075, 1.730), (0.048, 0.135, 1.706), (0.070, 0.176, 1.668), (0.084, 0.196, 1.625), (0.090, 0.194, 1.572),
     (0.090, 0.150, 1.590), (0.080, 0.100, 1.600), (0.070, 0.050, 1.607), (0.060, 0.000, 1.610)],
    [(0.270, 0.000, 1.922), (0.270, 0.112, 1.911), (0.274, 0.206, 1.872), (0.280, 0.268, 1.802), (0.286, 0.322, 1.610), (0.290, 0.334, 1.455),
     (0.290, 0.255, 1.490), (0.290, 0.170, 1.515), (0.290, 0.085, 1.532), (0.290, 0.000, 1.540)],
    # corner of the mouth: the last points are the lower jaw
    [(0.700, 0.000, 2.140), (0.700, 0.145, 2.127), (0.700, 0.262, 2.080), (0.700, 0.336, 1.994), (0.700, 0.436, 1.560), (0.700, 0.468, 1.150),
     (0.700, 0.458, 1.030), (0.700, 0.392, 0.922), (0.700, 0.240, 0.836), (0.700, 0.000, 0.812)],
    # behind the eye
    [(1.150, 0.000, 2.376), (1.150, 0.190, 2.360), (1.150, 0.338, 2.300), (1.150, 0.430, 2.190), (1.150, 0.534, 1.570), (1.150, 0.563, 1.180),
     (1.150, 0.550, 0.955), (1.140, 0.470, 0.784), (1.110, 0.282, 0.668), (1.080, 0.000, 0.644)],
    # edge of the preopercle, sweeping forward to the throat, then the crease behind it
    [(1.440, 0.000, 2.520), (1.445, 0.216, 2.502), (1.465, 0.384, 2.432), (1.510, 0.488, 2.296), (1.622, 0.588, 1.680), (1.628, 0.612, 1.240),
     (1.585, 0.596, 0.960), (1.505, 0.512, 0.752), (1.405, 0.306, 0.621), (1.350, 0.000, 0.592)],
    [(1.530, 0.000, 2.560), (1.535, 0.222, 2.541), (1.555, 0.392, 2.466), (1.600, 0.492, 2.318), (1.720, 0.570, 1.680), (1.730, 0.590, 1.240),
     (1.685, 0.575, 0.952), (1.600, 0.496, 0.740), (1.488, 0.298, 0.603), (1.430, 0.000, 0.576)],
    # rear edge of the gill cover
    [(1.800, 0.000, 2.662), (1.805, 0.248, 2.636), (1.835, 0.446, 2.530), (2.010, 0.566, 2.200), (2.295, 0.632, 1.690), (2.340, 0.644, 1.290),
     (2.295, 0.620, 0.985), (2.155, 0.536, 0.748), (1.965, 0.318, 0.586), (1.800, 0.000, 0.556)],
]
STEP = (0.0, 0.0, 0.012, 0.044, 0.056, 0.056, 0.052, 0.034, 0.012, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, which behind the corner of the mouth is the maxilla."""
    return np.interp(d, [0.09, 0.29, 0.70, 0.84, 1.04], [1.572, 1.455, 1.150, 0.960, 0.800])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    shape = [(0.0, 0.0), *shape, (0.0, 1.0)]
    widest = shape[WIDEST][1]
    return np.array([(fx * half_width(d), np.interp(fy, [0, widest, 1], [top(d), np.interp(d, *FLANK), bot(d)]), z(d)) for d, (fx, fy) in zip(ds, shape)])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.006, 0)], axis=1)
    # the scaly flesh of the tail stalk ends in a rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.02
    end[:, 2] += (0.22, 0.24, 0.28, 0.32, 0.34, 0.34, 0.32, 0.27, 0.21, 0.18)
    return [
        *head,
        shoulder,
        section([2.36, 2.36, 2.38, 2.52, 2.72, 2.72, 2.64, 2.50, 2.40, 2.36], BODY_SHAPE),
        *(section(d, BODY_SHAPE) for d in (3.35, 4.30, 5.10, JOINTS[0], 6.50)),
        *(section(d, TAIL_SHAPE) for d in (7.20, JOINTS[1], JOINTS[2])),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 6, 12, 15, 16
EYE = dict(d=0.560, y=1.712, radius=0.110)
EYE_RIM = 1.18  # the dome reaches this far beyond the eye itself: the lid that covers its edge
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (404, 2), "dorsal": (2, 146), "anal": (100, 146), "pectoral": (212, 146), "pelvic": (212, 194), "adipose": (272, 194),
          "jaw": (290, 146), "eye": (340, 146), "upper_teeth": (376, 146), "lower_teeth": (376, 160), "palate": (376, 174), "tongue": (404, 174),
          "gills": (376, 194), "far_skin": (100, 226)}
INSIDE = (26, 14)  # texels of the palate and of the floor of the mouth, along and across
PATCH = 6          # side of the plain patch for the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL_START, DORSAL_END = 4.50, 6.02
ANAL_START, ANAL_END = 6.14, 8.06
ADIPOSE_START, ADIPOSE_END = 7.62, 7.94


class DrawnFin(Fin):
    """A fin whose sheet has a given outer edge, one point for each column. The long lobes of the tail run
    almost along their own outline, where the sheet that Fin works out would reach far beyond them."""

    def __init__(self, rays, columns, edge, embed):
        super().__init__(rays, columns, embed=embed)
        self.outer[self.columns] = edge
        every = np.concatenate([self.inner[self.columns], self.outer[self.columns]])
        self.low, self.high = every.min(axis=0), every.max(axis=0)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # A long front edge rising to a point above the end of the base, with a steep, slightly hollow rear edge.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.07], np.linspace(DORSAL_START + 0.16, DORSAL_END, 10)])
    tips = [(4.98, 3.070), (5.52, 3.370), *along_contour([(6.00, 3.590), (6.10, 3.560), (6.10, 3.330), (6.10, 3.080), (6.16, 2.850), (6.33, 2.600)], 10)]
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, tips)]
    # A long base with a pointed lobe in front and short rays behind it.
    bases = np.linspace(ANAL_START, ANAL_END, 24)
    tips = [(6.52, 0.330), (6.86, 0.130), *along_contour([(7.12, 0.010), (7.22, 0.020), (7.20, 0.190), (7.26, 0.380), (7.42, 0.540), (7.70, 0.690), (8.02, 0.830), (8.30, 0.960)], 22)]
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]
    # The adipose fin: a fleshy lobe, narrow at its foot and rounded behind.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (7.710, 2.235)), (foot(7.68), (7.830, 2.335)), (foot(7.74), (7.980, 2.385)), (foot(7.80), (8.115, 2.355)),
               (foot(7.87), (8.165, 2.230)), (foot(ADIPOSE_END), (8.110, 2.110))]

    # Tail fin: broad and forked, the lower lobe a little shorter and blunter; the black rays in the middle
    # are drawn out into a point of their own. Rays 5 and 23 end in the tips.
    upper = [*along_contour([(9.885, 0.150), (9.890, 0.260), (9.930, 0.440), (10.00, 0.640), (10.12, 0.900), (10.25, 1.140), (LENGTH, 1.390)], 8), (10.18, 1.375), (9.70, 1.185), (9.32, 0.960), (9.03, 0.740), (8.84, 0.570)]
    lower = [*along_contour([(9.885, 0.150), (9.890, 0.260), (9.930, 0.440), (9.99, 0.660), (10.08, 0.930), (10.15, 1.170), (10.10, 1.370)], 8), (9.88, 1.370), (9.48, 1.180), (9.14, 0.940), (8.92, 0.720), (8.74, 0.550)]
    tips = [(d, AXIS - h) for d, h in lower[::-1]] + [(9.92, AXIS - 0.075), (10.05, AXIS), (9.92, AXIS + 0.075)] + [(d, AXIS + h) for d, h in upper]
    caudal = [((8.62, AXIS + 0.330 * s), t) for s, t in zip(np.linspace(-1, 1, len(tips)), tips)]
    sheet = [(8.680, AXIS - 0.610), (9.440, AXIS - 1.225), (10.180, AXIS - 1.450), (10.080, AXIS), (10.450, AXIS + 1.470), (9.660, AXIS + 1.235), (8.780, AXIS + 0.620)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(1.30, 0.130), (1.45, 0.105), (1.41, 0.030), (1.18, -0.100), (0.92, -0.190), (0.66, -0.245), (0.46, -0.250)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.115, -0.115, 13), tips)]
    tips = along_contour([(0.90, 0.230), (1.04, 0.220), (1.03, 0.140), (0.88, -0.060), (0.72, -0.200), (0.50, -0.270)], 9)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.120, -0.120, 9), tips)]
    return {
        "dorsal": Fin(dorsal, [0, 1, 3, 11], embed=0.14),
        "anal": Fin(anal[::-1], [0, 11, 18, 22, 23], embed=0.12),
        "adipose": Fin(adipose, [0, 2, 5], embed=0.07),
        "caudal": DrawnFin(caudal, [0, 3, 5, 14, 23, 25, 28], sheet, embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], embed=0.10),
        "pelvic": Fin(pelvic, [0, 3, 8], embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.440, 0.760, z(2.330)])
PECTORAL_ALONG = unit([0.40, -0.20, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.50, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.235, 0.625, z(4.340)])
PELVIC_ALONG = unit([0.26, -0.34, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, -0.80, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. The mouth never quite
# closes: a dark slit with the points of the teeth stays open in front.
JAW = [(0.020, 0.176, 1.492, 1.310), (0.280, 0.322, 1.392, 1.080), (0.722, 0.468, 1.120, 0.800)]
JAW_PIVOT = np.array([0.0, 1.100, z(0.800)])

# Short conical teeth in the slit. Each row is a band along the edge of its jaw, from the middle to the
# corner of the mouth, out of which the alpha of the texture cuts the teeth: d, x and y of the root and
# the height of a tooth there.
UPPER_TEETH = [(0.070, 0.000, 1.594, 0.054), (0.105, 0.180, 1.586, 0.054), (0.300, 0.318, 1.468, 0.054), (0.640, 0.448, 1.212, 0.045)]
LOWER_TEETH = [(0.060, 0.000, 1.480, 0.050), (0.100, 0.165, 1.475, 0.050), (0.295, 0.308, 1.377, 0.052), (0.640, 0.430, 1.155, 0.040)]
FLARE = (0.02, 0.05, 0.10, 0.10)    # how far a tooth leans outwards for its height, at the same four places
PITCH = 0.066       # from one tooth to the next
TOOTH_ROOM = 9      # texels a row of teeth is high


def unrolled(density):
    """The skin with its place on the texture. The line of the widest points of the
    trunk, drawn out over the head, runs along a row of texels, and so do all lines parallel to it: the dots of the
    fish need no steps. The
    rows of scales close up a little towards the tail."""
    loft = Loft(rings(), density, anchor=WIDEST)
    for ring, flat in zip(loft.rings, loft.flat):
        lift = np.interp(ring[WIDEST, 2] + LENGTH / 2, *FLANK) - ring[WIDEST, 1]
        flat[:, 1] = (flat[:, 1] - flat[WIDEST, 1] + lift * density) * np.interp(ring[WIDEST, 2] + LENGTH / 2, [4.0, 8.4], [1.0, 1.22])
    return loft


def shades(points):
    """How bright the game draws a face, averaged over the fish facing all ways."""
    a, b, c = (np.asarray(points[i], float) for i in (0, 1, 2))
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal)
    normal *= np.sign(normal[0]) or 1.0
    result = []
    for turn in np.radians([0, 90, 180, 270]):
        lights = [np.array([l[0] * np.cos(turn) + l[2] * np.sin(turn), l[1], l[2] * np.cos(turn) - l[0] * np.sin(turn)]) / 1.2369 for l in ((0.2, 1.0, -0.7), (-0.2, 1.0, 0.7))]
        result.append(min(1.0, 0.4 + 0.6 * sum(max(0.0, float(normal @ l)) for l in lights)))
    return float(np.mean(result))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.60, 0))
    body = model.bone("body", "root", (0, 1.60, z(3.4)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    # The single dorsal fin stands on the front part of the body, before the joint to the rear.
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("dorsal_fin_2", "rear", (0, float(top(ADIPOSE_START)), z(ADIPOSE_START)))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = unrolled(DENSITY)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def inside_mouth(name, points):
        """Texture of the palate or the floor of the mouth: seen from below, the tip at the left, the middle at the top."""
        x, y = LAYOUT[name]
        return [(x + 1 + (INSIDE[0] - 2) * np.clip((p[2] - z(0)) / 0.76, 0, 1), y + 1 + (INSIDE[1] - 2) * np.clip(abs(p[0]) / 0.48, 0, 1)) for p in points]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body between these rings: one height for all would turn faces of the low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    gx, gy = LAYOUT["gills"]
    slit = [(gx + 1.5, gy + 1.5), (gx + PATCH - 1.5, gy + 1.5), (gx + PATCH - 1.5, gy + PATCH - 1.5), (gx + 1.5, gy + PATCH - 1.5)]
    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= LIP:     # palate and back of the mouth
            # two triangles where it is bent: along the other diagonal it would stick out through the lower jaw
            for part in ((0, 1, 3), (1, 2, 3)) if i == CORNER_RING - 1 and k == LIP else ((0, 1, 2, 3),):
                corners = [points[j] for j in part]
                mesh.add(corners, inside_mouth("palate", corners), outward=(0, -1, -0.3), island="palate")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            if k > 0:                        # on the back it has no height
                mesh.add(points, slit, outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 8, 9), (1, 2, 7, 8), (2, 5, 6, 7), (2, 3, 4, 5)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # The uneven edge of the scales on the tail leaves a slit through which one would look into the fish from behind.
    stalk, end = loft.rings[FIRST_CAUDAL], loft.rings[-1]
    for side in (1, -1):
        plug = [(0.30 * stalk[j] + 0.70 * end[j]) * (side * (0 < n < 3), 1, 1) for n, j in enumerate((0, 3, 7, 9))]
        caudal.add(plug, [0.45 * loft.flat[FIRST_CAUDAL][j] + 0.55 * loft.flat[-1][j] + corner for j in (0, 3, 7, 9)], outward=(0, 0, 1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint
    # bends. It is nearly as wide as the skin over it, or it would catch the light at another angle.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 + 0.27 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.90, 0.955, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] - (reach * DENSITY, 0), loft.flat[index]]
        sectors = range(1, POINTS - 2) if index == FIRST_CAUDAL else None  # at the slender end back and belly hardly open
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=sectors):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 0.05 if d < 0.1 else 0.0
        floor = 0.105     # the tongue: it closes the view through the open slit
        return [(0, lip + floor, z(d)), (w, lip, z(d + sweep)), (0.975 * w, chin + 0.62 * depth, z(d + 1.1 * sweep)), (0.84 * w, chin + 0.30 * depth, z(d + 1.1 * sweep)), (0.51 * w, chin + 0.07 * depth, z(d + sweep)), (0, chin, z(d + 0.6 * sweep))]
    # its rear end lies on the skin of the throat, so that no step shows there
    share = (JAW[-1][0] - HEAD[CORNER_RING][0][0]) / (HEAD[CORNER_RING + 1][0][0] - HEAD[CORNER_RING][0][0])
    throat = [(ring + (0.012 * np.sign(ring[0]), -0.010, 0)) for ring in (1 - share) * loft.rings[CORNER_RING][LIP:] + share * loft.rings[CORNER_RING + 1][LIP:]]
    hind = [(0, JAW[-1][2] - 0.08, z(JAW[-1][0])), *throat]
    chin = Loft([*(jaw_ring(*ring) for ring in JAW[:-1]), hind], DENSITY, anchor=1)
    for flat in chin.flat:
        flat[:, 1] -= flat[1, 1]
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, inside_mouth("tongue", points), outward=(0, 1, 0), island="tongue")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3], [0, 3, 4, 5]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [(chin.flat[0].min(axis=0)[0] + 5, chin.flat[0][max(j, 1)][1]) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    add_teeth(body, jaw)
    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    # From afar the rows of dots are thinner than a screen pixel and would flicker. The simple skin therefore
    # shows a coarse picture of its own, in which they are averaged out.
    small = unrolled(DENSITY / FAR_STEP)
    model.add_far(small, np.array(LAYOUT["far_skin"]) - small.bounds()[0],
                  {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(small.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0090)
    for mesh in model.far.values():
        for face in mesh.faces:
            face.island = "far_skin" if face.island == "skin" else face.island
    return model, parts


def add_teeth(body, jaw):
    for name, mesh, roots, way in (("upper_teeth", body, UPPER_TEETH, -1), ("lower_teeth", jaw, LOWER_TEETH, 1)):
        plan = np.array([(x, d) for d, x, _, _ in roots])
        run = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(plan, axis=0).T))])
        ways = np.diff(plan, axis=0)
        normals = np.array([unit((w[1], -w[0])) for w in ways])
        normals = np.array([(0.0, -1.0), *(unit(a + b) for a, b in zip(normals, normals[1:])), normals[-1]])
        x0, y0 = LAYOUT[name]
        for i in range(len(roots) - 1):
            points, uvs, attrs = [], [], []
            for j, end in ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1)):
                d, x, y, high = roots[j]
                out = normals[j] * FLARE[j] * high * end
                points.append(np.array([x + out[0], y + way * high * end, z(max(0.0, d + out[1]))]))
                uvs.append((x0 + 1 + run[j] * TOOTH_DENSITY, y0 + 1 + (TOOTH_ROOM - 2) * end))
                attrs.append((run[j], end))
            for side in (1, -1):
                # the leaning sheets are lit from above, whichever side one looks at
                mesh.add([p * (side, 1, 1) for p in points], uvs, outward=(0, 1, 0), island=name, attrs=attrs, mirrored=side < 0)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CORNER_RING + 1, 3), (CORNER_RING + 1, 4), (CORNER_RING, 4))])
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

    outer, inner = circle(EYE_RIM, -0.012), circle(0.70, 0.030)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
    faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.025)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the back (0) round to the belly (1): greenish olive, then gold, deepest low on the flank, then a paler yellow.
BACK_TO_BELLY = ([0.00, 0.07, 0.15, 0.24, 0.34, 0.46, 0.60, 0.74, 0.86, 1.00],
                 [(88, 90, 42), (110, 108, 46), (152, 142, 52), (202, 180, 62), (242, 202, 70), (255, 211, 76), (255, 207, 68), (255, 205, 66), (255, 213, 90), (255, 228, 138)])
INK = (52, 43, 28)
BLACK = (26, 24, 30)
PALE = (255, 242, 156)
ROW, SCALE = 5, 4           # texels between two rows of scales, and between two scales of a row


def rows_of(xs, ys, anchor):
    """Row of scales a texel lies in, 0 along the line of the widest points and negative above, and its place
    -0.5..0.5 across it. As on the living fish the rows are not ruled: here and there one steps up or down."""
    wander = np.floor(2.6 * noise(xs / 46.0, (ys - anchor) / 19.0, 3))
    at = (ys + wander - 1 - anchor) / ROW
    row = np.floor(at + 0.5)
    return row, at - row


def dots(xs, d, t, row, across):
    """How dark the marks on the scales make each texel. Every scale carries one in its middle; they are small
    and stand apart on the back, and nearly touch along the flank, where they add up to fine lines."""
    shift = xs + row.astype(int) % 2 * 2
    column, chance = shift % SCALE, paintkit.cell_random(shift // SCALE, row, 62)
    core = np.array([0.16, 0.94, 1.0, 0.74])[column]
    high = np.where(np.abs(across) < 0.05, 1.0, np.where((across < 0) & (across > -0.25), 0.78, 0.0))
    bold = np.interp(t, [0.0, 0.08, 0.20, 0.36, 0.72, 0.82, 0.90], [0.34, 0.46, 0.62, 0.86, 0.90, 0.60, 0.0])
    bold = bold * np.interp(d, [1.9, 2.4, 3.2, 8.0, 8.7], [0.60, 0.80, 1.0, 1.0, 0.86])
    return core * high * bold * (0.74 + 0.26 * chance)


def facet_ease(loft, k, ring, amount):
    """The game shades each facet as a whole. This leads the paint towards the mean of both at every edge
    between two of them, which makes the cross-section look round. One factor for every texel; `amount` None
    leaves them alone, for the skin seen from afar, whose facets are others."""
    if amount is None:
        return np.ones_like(k)
    count = len(loft.rings) - 1
    table = np.ones((count, POINTS - 1))
    for i, n, _, points, _, _ in loft.quads(sides=(1,)):
        if i == GILL_RING:      # the step of the gill cover has a paint of its own, and no height on the back
            continue
        table[i, n] = shades(points) if np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0])) > 1e-6 else shades([points[0], points[2], points[3]])
    segment, sector = np.clip(ring.astype(int), 0, count - 1), np.clip(k.astype(int), 0, POINTS - 2)
    own = table[segment, sector]
    share = k - sector
    before, after = table[segment, np.maximum(sector - 1, 0)], table[segment, np.minimum(sector + 1, POINTS - 2)]
    want = np.where(share < 0.5, own + (before - own) * (0.5 - share), own + (after - own) * (share - 0.5))
    return (want / own) ** (2 * amount)


def gleaming(colour):
    """Brings colours brighter than the texture can hold back into it without turning gold into lime."""
    return colour * np.minimum(1.0, 255.0 / np.maximum(colour.max(axis=-1, keepdims=True), 1.0))


def paint_skin(mask, attrs, loft, anchor, afar=False):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row, across = rows_of(xs, ys, anchor)

    colour = ramp(np.clip(t + 0.05 * (noise(d * 2.0, t * 5, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    # Gold is not one yellow: broad clouds of pale lemon and of amber drift through it.
    cloud, flank = noise(d * 1.3, t * 4, 2), step(0.14, 0.30, t)
    colour = mix(colour, (255, 236, 128), 0.34 * flank * step(0.52, 0.86, cloud))
    colour = mix(colour, (236, 170, 40), 0.30 * flank * step(0.46, 0.14, cloud))
    colour = mix(colour, (248, 184, 44), 0.34 * step(5.2, 8.2, d) * flank)      # warmer towards the tail

    # Every scale shines on its own: a bright hind edge between two dots, brightest on the shoulder of the flank.
    shift = xs + row.astype(int) % 2 * 2
    column, chance = shift % SCALE, paintkit.cell_random(shift // SCALE, row, 5)
    sheen = step(0.10, 0.22, t) * np.interp(t, [0.25, 0.42, 0.70, 0.92], [1.0, 0.85, 0.45, 0.10]) * step(8.7, 8.2, d)
    colour *= (1 - 0.13 * step(0.98, 0.80, t) * chance)[..., None]
    colour = mix(colour, PALE, sheen * (np.abs(across) > 0.30) * (0.22 + 0.58 * step(0.60, 1.0, chance) * (column < 3)))

    colour = gleaming(colour * facet_ease(loft, k, ring, None if afar else np.where(k < 5, 0.45, 0.58))[..., None])
    colour = mix(colour, INK, 0.78 * dots(xs, d, t, row, across))
    colour *= np.interp(t, [0.0, 0.03, 0.10], [0.88, 0.95, 1.0])[..., None]

    # The root of the tail glows orange above and below; through its middle the black wedge begins among the last dots.
    colour = mix(colour, (244, 180, 52), 0.80 * step(8.25, 8.85, d) * step(0.05, 0.40, t))
    grain = 0.34 * (paintkit.cell_random(0, row, 41) - 0.5) + 0.10 * (paintkit.cell_random(xs // 2, row, 42) - 0.5) - 0.12 * (np.abs(across) > 0.30)
    wedge = step(0.040, 0.0, np.abs(y - AXIS + 0.01) - np.interp(d + grain, [8.12, 8.36, 8.66], [-0.03, 0.140, 0.205]))
    colour = mix(colour, BLACK, 0.95 * wedge)
    # Where fins stand on the body.
    colour *= (1 - 0.20 * (t < 0.012) * (d > DORSAL_START) * (d < DORSAL_END))[..., None]
    colour = mix(colour, (250, 168, 44), 0.45 * step(0.90, 0.97, t) * step(ANAL_START - 0.2, ANAL_START + 0.3, d) * (d < ANAL_END))
    # The dusky skin that shows in a crescent behind the gill cover, which shades it as well.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (88, 66, 40), 0.76 * step(0.52, 0.22, behind) * step(2.2, 3.3, k) * step(7.9, 6.8, k))

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys, loft, None if afar else np.where(k < 4, 0.20, 0.55))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.022):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def above(d, y, points):
    """How far a place lies above a line drawn from front to back on the side of the head."""
    points = np.asarray(points, float)
    return y - np.interp(d, points[:, 0], points[:, 1])


# Lines of the head, (d, y), as a side view shows them.
CROWN = [(0.10, 1.70), (0.36, 1.840), (0.56, 1.890), (0.80, 1.970), (1.06, 2.100), (1.38, 2.250), (1.76, 2.310), (2.10, 2.140)]
GROOVE = [(0.29, 1.500), (0.47, 1.360), (0.66, 1.200), (0.82, 1.010), (1.04, 0.810)]
CHEEK_FRONT = [(0.70, 1.520), (0.86, 1.360), (0.96, 1.110), (1.14, 0.810)]
FOLDS = [[(0.76, 1.700), (1.10, 1.745), (1.53, 1.815)], [(0.80, 1.610), (1.10, 1.640), (1.56, 1.675)]]


def paint_head(mask, x, y, d, k, ring, t, xs, ys, loft, ease):
    """Bare bone under thin skin: an olive crown and snout, cheek and gill cover in large plates of burnished gold."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, by = block(d), block(y)
    side = step(2.3, 3.0, k) * step(8.7, 7.8, k)
    gold = ramp(y, [0.60, 0.90, 1.30, 1.70, 2.10, 2.30], [(255, 214, 92), (255, 206, 62), (255, 206, 62), (246, 206, 78), (226, 194, 82), (206, 180, 78)])
    olive = ramp(t, [0.0, 0.12, 0.30], [(88, 90, 46), (106, 105, 52), (134, 126, 60)])
    head = mix(gold, olive, step(-0.06, 0.06, above(d, y, CROWN) + 0.05 * (noise(d * 7, y * 9, 8) - 0.5)) * (k < 4.2))
    head = mix(head, (255, 236, 170), 0.65 * step(7.6, 8.7, k))      # the throat is paler
    # The snout in front of the eye is dusky down to the lip.
    snout = step(0.60, 0.26, d) * (y > mouth(d) - 0.01)
    head = mix(head, ramp(y - mouth(d), [0.0, 0.10, 0.30], [(196, 172, 92), (152, 138, 72), (106, 100, 54)]), 0.80 * snout)
    head *= (1 + 0.12 * (noise(bd * 7, by * 8, 12) - 0.5))[..., None]
    head = gleaming(head * facet_ease(loft, k, ring, ease)[..., None])

    # The cheek: the maxilla below its groove, then two broad plates behind the eye, burnished in their middle
    # and finely striped like a fan towards their hind edge.
    cheek = side * (ring < PREOPERCLE) * (above(d, y, CROWN) < 0)
    plate = cheek * step(0.0, 0.03, d - np.interp(y, [p[1] for p in CHEEK_FRONT[::-1]], [p[0] for p in CHEEK_FRONT[::-1]]))
    head = mix(head, PALE, 0.52 * plate * step(1.0, 0.1, np.hypot((d - 1.20) / 0.34, (y - 1.26) / 0.36)))
    head = mix(head, (244, 166, 40), 0.40 * plate * step(1.0, 0.2, np.hypot((d - 1.36) / 0.30, (y - 0.92) / 0.20)))
    head = mix(head, (196, 178, 84), 0.42 * plate * step(1.70, 1.84, y))
    angle = np.arctan2(y - 1.55, d - 0.62)
    fan = np.abs(angle * 11 - np.round(angle * 11)) < 0.24
    head *= (1 - 0.085 * plate * fan * step(0.42, 0.62, np.hypot(d - 0.62, y - 1.55)))[..., None]
    for fold in FOLDS:
        head = mix(head, (172, 140, 54), 0.34 * cheek * line(d, y, fold, 0.006))
    head = mix(head, PALE, 0.42 * cheek * line(d, y, [(0.82, 1.655), (1.10, 1.692), (1.50, 1.745)], 0.012))
    head = mix(head, (184, 136, 44), 0.42 * side * line(d, y, CHEEK_FRONT, 0.008, 0.034) * (ring < PREOPERCLE))
    head = mix(head, PALE, 0.40 * side * line(d, y, [(0.52, 1.430), (0.72, 1.260), (0.90, 1.030), (1.06, 0.850)], 0.020) * (ring < PREOPERCLE))

    # Relief: a bright rim on the preopercle and the shaded crease behind it.
    head = mix(head, (255, 230, 112), 0.60 * side * step(PREOPERCLE - 0.30, PREOPERCLE - 0.12, ring) * (ring < PREOPERCLE))
    head = mix(head, (142, 106, 42), 0.66 * side * (ring > PREOPERCLE) * step(PREOPERCLE + 1.12, PREOPERCLE + 0.30, ring))
    # The gill cover: an amber patch in its middle, the seam above the lowest plate, a soft dusky hem.
    cover = side * (ring > PREOPERCLE + 1)
    head = mix(head, PALE, 0.42 * cover * step(1.0, 0.1, np.hypot((d - 2.02) / 0.20, (y - 1.74) / 0.34)))
    head = mix(head, (250, 150, 36), 0.52 * cover * step(1.0, 0.2, np.hypot((d - 1.96) / 0.22, (y - 1.22) / 0.30)))
    head = mix(head, (134, 98, 40), 0.44 * cover * line(d, y, [(1.85, 0.830), (2.02, 1.060), (2.24, 1.400)], 0.008, 0.030))
    head = mix(head, (170, 128, 46), 0.22 * cover * line(d, y, [(1.80, 1.640), (1.98, 1.560), (2.12, 1.460)], 0.004))
    rear = GILL_RING - ring
    head = mix(head, (255, 232, 140), 0.50 * cover * step(0.34, 0.20, rear))
    head = mix(head, (128, 98, 46), 0.62 * cover * step(0.10, 0.03, rear))

    # The pale lip, and behind the corner of the mouth the groove below the maxilla.
    head = mix(head, (240, 226, 170), 0.70 * (d < 0.72) * step(0.075, 0.045, y - mouth(d)) * (k > 3))
    head = mix(head, (150, 106, 44), 0.46 * (d > 0.66) * line(d, y, [(0.66, 1.170), (0.84, 0.960), (1.04, 0.800)], 0.008, 0.036) * (k > 3))
    head = mix(head, (166, 136, 66), 0.40 * line(d, y, GROOVE, 0.004) * (d < 0.70) * (k > 3))

    # The eye sits in a dusky ring; two nostrils in front of it.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (146, 124, 56), 0.60 * step(1.62, 1.30, socket) * (k > 2.2))
    for at, size in (((0.392, 1.905), 0.021), ((0.305, 1.862), 0.019)):
        head = mix(head, (42, 38, 28), 0.85 * (np.hypot(d - at[0], y - at[1]) < size) * (k > 1.5))
    return head


def paint_jaw(attrs):
    """A white lip, gold below it, paler on the chin."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.3, 1.9, 3.0, 4.0, 5.0], [(246, 238, 204), (244, 226, 160), (248, 208, 88), (252, 206, 74), (255, 216, 106), (255, 234, 166)])
    colour = mix(colour, (204, 170, 92), 0.75 * step(0.30, 0.10, d))
    colour *= (1 + 0.10 * (noise(d * 9, k * 3, 7) - 0.5))[..., None]
    return mix(colour, (176, 142, 68), 0.40 * step(0.12, 0.03, np.abs(k - 2.75)) * (d > 0.12))


def paint_inside(name):
    """The mouth from within: dark wherever the slit of the closed mouth shows it, flesh in the middle."""
    v, u = np.mgrid[0:INSIDE[1], 0:INSIDE[0]]
    along, across = (u - 0.5) / (INSIDE[0] - 2), (v - 0.5) / (INSIDE[1] - 2)
    colour = ramp(along, [0.0, 0.35, 0.68, 0.95], [(74, 38, 36), (84, 44, 42), (66, 32, 34), (40, 20, 24)])
    if name == "tongue":
        colour = mix(colour, (172, 108, 98), 0.6 * step(0.20, 0.08, across) * step(0.20, 0.35, along) * step(0.85, 0.65, along))
    return colour


def paint_teeth(attrs, shift):
    """Short conical teeth, one beside the other; the lower ones stand in the gaps of the upper."""
    run, rise = attrs[..., 0], attrs[..., 1]
    place = run / PITCH + shift
    across = np.abs(place - np.floor(place) - 0.5) * PITCH
    colour = ramp(rise, [0.0, 0.3, 1.0], [(226, 206, 170), (250, 244, 222), (255, 254, 242)])
    return colour, across < 0.029 * (1 - 0.85 * np.clip(rise, 0, 1))


def paint_eye(attrs):
    """Golden iris, olive above, round a large pupil."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.3, 0.3, 0.95], [(255, 226, 132), (248, 208, 98), (214, 172, 74), (150, 122, 56)])
    colour = np.where((radius < 0.62)[..., None], (255, 230, 140), colour)
    colour = np.where((radius < 0.54)[..., None], (14, 14, 20), colour)
    colour = np.where((radius > 0.93)[..., None], (116, 92, 44), colour)
    colour = np.where((radius > 1.05)[..., None], ramp(b, [-1.1, 0.0, 1.1], [(214, 178, 84), (178, 150, 70), (122, 108, 54)]), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.10)[..., None], (252, 252, 248), colour)


def fin_map(p, q, rays):
    """The map of a fin that also knows the place of each point itself."""
    result = paintkit.FinMap(p, q, rays)
    result.p, result.q = p, q
    return result


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a pointed fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.0095):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def edge_of(m, fin):
    """Distance of each point from the hollow rear edge of a fin."""
    return paintkit.polyline_distance(m.p, m.q, fin)[0]


def paint_dorsal(m, fin):
    """Yellow with olive rays, dusky along its front edge and its hem."""
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(196, 172, 70), (244, 200, 70), (252, 188, 52), (244, 152, 42)])
    colour *= (1 + 0.10 * (noise(m.position * 20, m.along * 5, 21) - 0.5) - 0.16 * step(0.13, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (146, 112, 40), 0.38, 0.55)
    colour = mix(colour, (112, 92, 40), 0.55 * step(0.060, 0.035, paintkit.polyline_distance(m.p, m.q, [fin.rays[0, 0], *fin.rays[:3, 1]])[0]))
    return mix(colour, (122, 82, 34), 0.45 * step(0.090, 0.045, edge_of(m, fin.rays[2:, 1])))


def paint_adipose(m, fin):
    """Golden orange with a darker rim."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(206, 170, 58), (252, 184, 48), (252, 152, 38)])
    colour *= (1 + 0.10 * (noise(m.position * 5, m.along * 4, 25) - 0.5))[..., None]
    return mix(colour, (176, 104, 34), 0.55 * step(0.80, 0.94, m.along))


def paint_anal(m, fin):
    """Yellow at its scaly base, orange outside, reddest in the tip of the front lobe."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [(252, 202, 74), (255, 196, 56), (255, 162, 42), (252, 124, 36)])
    colour = mix(colour, (246, 92, 34), 0.55 * step(0.42, 0.06, m.q))
    colour *= (1 + 0.10 * (noise(m.position * 22, m.along * 5, 22) - 0.5) - 0.10 * step(0.12, 0.0, m.along))[..., None]
    return rays_of(m, colour, (202, 112, 34), 0.42, 0.55)


def paint_paired(seed):
    def painter(m, fin):
        """Yellow at the root, orange towards the tip. The sheet faces upwards and gets full light, unlike the flank beside it."""
        colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [(206, 160, 58), (222, 160, 50), (222, 138, 42), (214, 104, 36)])
        colour *= (1 + 0.10 * (noise(m.position * 20, m.along * 5, seed) - 0.5) - 0.12 * step(0.10, 0.0, m.along))[..., None]
        return rays_of(m, colour, (168, 96, 34), 0.36, 0.6)
    return painter


def paint_caudal(m, fin):
    """Golden orange at the root, orange-red in the lobes, with the black band of the middle rays between them."""
    out = np.clip(np.hypot(m.p - 8.6, m.q - AXIS) / 2.1, 0, 1)
    colour = ramp(out, [0.0, 0.22, 0.45, 0.75, 1.0], [(255, 190, 54), (255, 188, 54), (255, 166, 46), (255, 134, 40), (250, 98, 36)])
    colour *= (1 + 0.10 * (noise(m.position * 34, m.along * 5, 23) - 0.5))[..., None]
    colour = rays_of(m, colour, (190, 92, 30), 0.40 * step(0.04, 0.25, m.along), 0.45)
    # dusky on the outer rays of the upper lobe, red on those of the lower one
    front = np.where(m.q > AXIS, step(0.80, 0.90, m.position), step(0.18, 0.08, m.position))
    colour = mix(colour, np.where((m.q > AXIS)[..., None], (150, 84, 34), (226, 88, 32)), 0.50 * front * step(0.15, 0.4, m.along))
    colour = mix(colour, (206, 62, 32), 0.60 * step(0.085, 0.040, edge_of(m, fin.rays[4:-4, 1])))
    band = step(0.030, 0.0, np.abs(m.q - AXIS + 0.01) - np.interp(m.p, [8.6, 9.2, 9.9], [0.205, 0.200, 0.175]))
    ink = np.where(((m.ray < 0.012) & (m.p > 8.95))[..., None], (58, 50, 52), BLACK)
    return mix(colour, ink, 0.96 * band)


FIN_PAINTERS = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_paired(34), "pelvic": paint_paired(35)}


def coarse(colour, mask, size):
    """The skin reduced by FAR_STEP, painted texels only."""
    x0, y0 = LAYOUT["skin"]
    w, h = (int(np.ceil(s / FAR_STEP)) for s in size)
    total, weight = np.zeros((h, w, 3)), np.zeros((h, w))
    for row in range(h):
        for column in range(w):
            box = np.s_[y0 + row * FAR_STEP:y0 + (row + 1) * FAR_STEP, x0 + column * FAR_STEP:x0 + (column + 1) * FAR_STEP]
            weight[row, column] = mask[box].sum()
            total[row, column] = colour[box][mask[box]].sum(axis=0)
    return total / np.maximum(weight, 1)[..., None], weight > 0


def paint(model, parts):
    faces = model.faces()
    loft = unrolled(DENSITY)
    anchor = LAYOUT["skin"][1] - loft.bounds()[0][1]
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs, loft, anchor)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask

    ys, xs = np.nonzero(skin)
    x, y = LAYOUT["skin"]
    small, there = coarse(paint_skin(skin, skin_attrs, loft, anchor, afar=True), skin, (xs.max() + 1 - x, ys.max() + 1 - y))
    x, y = LAYOUT["far_skin"]
    h, w = there.shape
    far = np.zeros_like(alpha)
    far[y:y + h, x:x + w] = there
    colour[far] = small[there]
    alpha |= far

    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in an uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 4, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal"][1] - 2, int(np.nonzero(skin)[1].max()) - 14:LAYOUT["caudal"][0] - 1] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (skin_attrs[..., 4] > FIRST_CAUDAL + 0.80 + 0.18 * tongues))
    for name in ("palate", "tongue"):
        px, py = LAYOUT[name]
        colour[py:py + INSIDE[1], px:px + INSIDE[0]], alpha[py:py + INSIDE[1], px:px + INSIDE[0]] = paint_inside(name), True
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (74, 54, 34), True
    for name, shift in (("upper_teeth", 0.0), ("lower_teeth", 0.5)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        teeth, there = paint_teeth(attrs, shift)
        colour[mask], alpha[mask] = teeth[mask], there[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = fin_map(attrs[..., 0], attrs[..., 1], parts[name].rays)
        there = place.inside & (place.along <= 1 - (0 if name == "adipose" else 0.02) * np.sin(np.pi * place.across)) & within(place.p, place.q, parts[name])
        # a texel that hangs on by no more than a corner would float beside the tip of the fin
        around = sum(np.roll(there & mask, (dy, dx), (0, 1)).astype(int) for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)))
        there &= around > 0
        colour[mask], alpha[mask] = painter(place, parts[name])[mask], there[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Holding its place in the current: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.6, 40)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.8, 50), ("tail", 3.4, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-6 + 13 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * 4 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (2.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising, one length a second: two strong beats a second that take in the whole hind half of the body.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.4, 50), ("tail", 9.5, 100), ("caudal_fin", 12.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 2 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (7, sign * 5, 0))
    swim.hold("dorsal_fin_1", "rotation", (-4, 0, 0))
    clips["swim"] = swim

    # Fleeing: six hard beats a second, the dorsal fin laid back, the paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.5, 50), ("tail", 14.5, 100), ("caudal_fin", 17.5, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (3, sign * 20, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 12, sign * 8))
    dart.hold("dorsal_fin_1", "rotation", (-17, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.4, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.96 + 0.42 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 11 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (10 + 9 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (20, 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in all_faces(fish)}):
            every = np.concatenate([face.uvs for face in all_faces(fish) if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
