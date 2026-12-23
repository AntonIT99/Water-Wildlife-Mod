"""African tigerfish (Hydrocynus vittatus): model, texture and animations.

    python tools/species/african_tigerfish.py            writes the three asset files
    python tools/species/african_tigerfish.py --layout   writes a texture that shows the layout instead

An adult of 50 cm total length at real size: 16 units to the block, so 8 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin. The belly lies at 0.42, because the lower lobe of the tail reaches far below it. The
outline is the mean of four fish photographed exactly from the side: head 22 % of the total length,
greatest depth 21 % at the front of the dorsal fin, tail stalk 7.5 %, dorsal and pelvic fins from
43 %, adipose fin at 71 %, anal fin from 64 to 73 %, fork of the tail at 88 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "african_tigerfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 58        # texels per unit: a texel is about one millimetre of fish
EYE_DENSITY = 110
TOOTH_DENSITY = 110
FAR_STEP = 5        # the picture seen from afar holds one texel for so many of these, each way
LENGTH = 8.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.40, 1.802, 0.570, 0.440),
    (1.60, 1.850, 0.538, 0.478),
    (2.00, 1.938, 0.490, 0.520),
    (2.40, 2.002, 0.458, 0.542),
    (2.75, 2.045, 0.436, 0.550),
    (3.36, 2.090, 0.420, 0.546),
    (4.00, 2.030, 0.432, 0.514),
    (4.56, 1.925, 0.486, 0.452),
    (5.12, 1.806, 0.578, 0.368),
    (5.60, 1.680, 0.712, 0.288),
    (5.98, 1.566, 0.836, 0.222),
    (6.30, 1.504, 0.892, 0.170),
    (6.50, 1.496, 0.900, 0.136),
    (7.00, 1.496, 0.900, 0.100),
])
# Height of the widest points. A smooth line, because the stripes run along it.
FLANK = ([1.70, 2.75, 3.42, 4.25, 5.12, 5.98, 6.50, 7.00], [1.010, 1.000, 1.004, 1.022, 1.056, 1.098, 1.124, 1.124])
JOINTS = (4.25, 5.98, 6.50)         # body | rear | tail | caudal fin
AXIS = 1.198                        # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. Nearly round, and widest a little
# below half height, so that the silver of the upper flank leans towards the light.
BODY_SHAPE = [(0.31, 0.028), (0.595, 0.122), (0.800, 0.270), (0.945, 0.455), (1.00, 0.640), (0.88, 0.825), (0.53, 0.957)]
TAIL_SHAPE = [(0.36, 0.040), (0.670, 0.140), (0.865, 0.290), (0.975, 0.470), (1.00, 0.640), (0.87, 0.810), (0.54, 0.940)]
POINTS = 9      # of a half ring
WIDEST = 5      # index of the widest point: the texture is anchored there, and the stripes run along it
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Between points 3 and 4 lies the
# flat that carries the eye.
HEAD = [
    [(0.040, 0.000, 1.222), (0.044, 0.052, 1.218), (0.056, 0.094, 1.200), (0.070, 0.120, 1.168), (0.082, 0.134, 1.125), (0.090, 0.134, 1.082),
     (0.090, 0.090, 1.086), (0.070, 0.045, 1.090), (0.060, 0.000, 1.090)],
    [(0.200, 0.000, 1.330), (0.200, 0.078, 1.323), (0.204, 0.142, 1.296), (0.210, 0.184, 1.248), (0.216, 0.212, 1.160), (0.220, 0.216, 1.076),
     (0.220, 0.140, 1.090), (0.220, 0.070, 1.104), (0.220, 0.000, 1.108)],
    # corner of the mouth: the last points are the lower jaw
    [(0.460, 0.000, 1.432), (0.460, 0.094, 1.426), (0.460, 0.168, 1.404), (0.460, 0.220, 1.362), (0.465, 0.282, 1.165), (0.470, 0.296, 1.028),
     (0.470, 0.274, 0.900), (0.470, 0.170, 0.800), (0.470, 0.000, 0.776)],
    # behind the eye
    [(0.980, 0.000, 1.660), (0.980, 0.126, 1.651), (0.980, 0.228, 1.618), (0.980, 0.298, 1.556), (0.980, 0.392, 1.130), (0.980, 0.410, 0.968),
     (0.980, 0.374, 0.802), (0.950, 0.222, 0.674), (0.930, 0.000, 0.644)],
    # edge of the preopercle, sweeping forward to the throat, then the crease behind it
    [(1.200, 0.000, 1.736), (1.205, 0.152, 1.725), (1.225, 0.276, 1.684), (1.260, 0.362, 1.592), (1.300, 0.452, 1.210), (1.290, 0.472, 0.990),
     (1.210, 0.436, 0.792), (1.070, 0.270, 0.648), (1.000, 0.000, 0.626)],
    [(1.280, 0.000, 1.762), (1.285, 0.158, 1.750), (1.305, 0.284, 1.706), (1.345, 0.366, 1.608), (1.385, 0.436, 1.220), (1.375, 0.452, 0.990),
     (1.290, 0.420, 0.782), (1.140, 0.270, 0.634), (1.060, 0.000, 0.614)],
    # rear edge of the gill cover
    [(1.450, 0.000, 1.816), (1.460, 0.168, 1.802), (1.490, 0.308, 1.750), (1.570, 0.408, 1.632), (1.715, 0.502, 1.300), (1.725, 0.516, 1.030),
     (1.620, 0.476, 0.780), (1.390, 0.298, 0.600), (1.230, 0.000, 0.584)],
]
STEP = (0.0, 0.0, 0.014, 0.038, 0.048, 0.048, 0.040, 0.016, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, and of the painted end of the cleft behind its corner."""
    return np.interp(d, [0.09, 0.22, 0.47, 0.56], [1.082, 1.076, 1.028, 1.000])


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
    end[:, 2] += (0.16, 0.20, 0.27, 0.32, 0.34, 0.34, 0.29, 0.21, 0.16)
    return [
        *head,
        shoulder,
        section([1.90, 1.90, 1.93, 2.02, 2.14, 2.14, 2.02, 1.84, 1.74], BODY_SHAPE),
        section(2.75, BODY_SHAPE),
        section(3.42, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(5.12, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 6, 11, 13, 14
EYE = dict(d=0.700, y=1.302, radius=0.168)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself: the clear lid that covers its edge
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (406, 2), "dorsal": (2, 142), "anal": (100, 142), "pectoral": (170, 142), "pelvic": (170, 178), "adipose": (100, 206),
          "jaw": (248, 142), "eye": (300, 142), "upper_teeth": (346, 142), "lower_teeth": (346, 162), "palate": (346, 182), "tongue": (374, 182),
          "gills": (346, 200), "far_skin": (248, 200)}
INSIDE = (26, 14)  # texels of the palate and of the floor of the mouth, along and across
PATCH = 6          # side of the plain patch for the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL_START, DORSAL_END = 3.42, 4.08
ANAL_START, ANAL_END = 5.10, 5.84
ADIPOSE_START, ADIPOSE_END = 5.66, 5.88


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
    # Short, high and pointed, with a deeply hollow rear edge.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.04], np.linspace(DORSAL_START + 0.09, DORSAL_END, 10)])
    tips = [(3.76, 2.41), (4.10, 2.73), *along_contour([(4.38, 2.900), (4.57, 2.965), (4.49, 2.790), (4.43, 2.560), (4.42, 2.330), (4.45, 2.150)], 10)]
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, tips)]
    bases = np.linspace(ANAL_START, ANAL_END, 13)
    tips = [(5.30, 0.270), (5.48, 0.125), *along_contour([(5.66, 0.020), (5.76, 0.010), (5.76, 0.160), (5.80, 0.340), (5.90, 0.500), (6.10, 0.660)], 11)]
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]
    # The adipose fin: a fleshy lobe, narrow at its foot and rounded behind.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (5.730, 1.745)), (foot(5.70), (5.810, 1.822)), (foot(5.74), (5.930, 1.862)), (foot(5.78), (6.055, 1.836)),
               (foot(5.83), (6.110, 1.745)), (foot(ADIPOSE_END), (6.050, 1.650))]

    # Tail fin: large and stiff, deeply forked into two pointed lobes, the lower one a little longer.
    # Ray 9 of each half ends in the tip; those after it are the short stiff ones of the front edge.
    half = [*along_contour([(7.03, 0.0), (7.08, 0.20), (7.24, 0.46), (7.46, 0.73), (7.72, 0.97), (LENGTH, 1.195)], 10), (7.83, 1.190), (7.61, 1.130), (7.39, 1.025), (7.18, 0.875), (6.97, 0.680)]
    tips = [(d, AXIS - h) for d, h in half[:0:-1]] + [(d, AXIS + h) for d, h in half]
    caudal = [((6.60, AXIS + 0.300 * s), t) for s, t in zip(np.linspace(-1, 1, 29), tips)]

    lobe = [(8.040, 1.232), (7.490, 1.180), (6.910, 0.755)]
    sheet = [(d, AXIS - h) for d, h in lobe[::-1]] + [(7.060, AXIS)] + [(d, AXIS + h) for d, h in lobe]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(0.86, 0.150), (1.02, 0.150), (1.03, 0.110), (0.86, -0.010), (0.64, -0.110), (0.42, -0.170), (0.28, -0.180)], 12)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.090, -0.090, 12), tips)]
    tips = along_contour([(0.74, 0.150), (0.90, 0.160), (0.89, 0.105), (0.72, -0.050), (0.54, -0.155), (0.36, -0.200)], 9)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.080, -0.080, 9), tips)]
    return {
        "dorsal": Fin(dorsal, [0, 1, 3, 11], embed=0.12),
        "anal": Fin(anal[::-1], [0, 9, 11, 12], embed=0.12),
        "adipose": Fin(adipose, [0, 2, 5], embed=0.07),
        "caudal": DrawnFin(caudal, [0, 2, 5, 14, 23, 26, 28], sheet, embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 7, 11], embed=0.10),
        "pelvic": Fin(pelvic, [0, 3, 8], embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.398, 0.735, z(1.750)])
PECTORAL_ALONG = unit([0.42, -0.24, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.50, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.190, 0.478, z(3.430)])
PELVIC_ALONG = unit([0.26, -0.34, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, -0.80, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.030, 0.118, 1.078, 1.000), (0.210, 0.212, 1.072, 0.876), (0.510, 0.300, 1.020, 0.762)]
JAW_PIVOT = np.array([0.0, 1.000, z(0.540)])
GAPE = 32  # degrees of a full bite

# The teeth stand outside the lips and pass each other even while the mouth is shut. Each row is a band
# along the edge of its jaw, from the middle to the corner of the mouth, out of which the alpha of the
# texture cuts the teeth: d, x and y of the root and the height of a tooth there.
UPPER_TEETH = [(0.028, 0.000, 1.104, 0.158), (0.076, 0.130, 1.102, 0.162), (0.215, 0.222, 1.098, 0.152), (0.450, 0.300, 1.052, 0.108)]
LOWER_TEETH = [(0.042, 0.000, 1.060, 0.118), (0.078, 0.132, 1.058, 0.124), (0.215, 0.230, 1.050, 0.120), (0.430, 0.302, 1.012, 0.085)]
# How far a tooth leans outwards for its height, at the same four places: on the side of the jaw the sheet then
# catches light from above. In front it faces the light anyway.
FLARE = (0.03, 0.14, 0.40, 0.40)
PITCH = 0.138       # from one tooth to the next
TOOTH_ROOM = 16     # texels a row of teeth is high


def unrolled(density):
    """The skin with its place on the texture. The line of the widest points, on the upper jaw the lip, runs
    along a row of texels, and so do all lines parallel to it: the stripes of the fish need no steps. The
    rows of scales close up a little towards the tail."""
    loft = Loft(rings(), density, anchor=WIDEST)
    for ring, flat in zip(loft.rings, loft.flat):
        flat[:, 1] = (flat[:, 1] - flat[WIDEST, 1]) * np.interp(ring[WIDEST, 2] + LENGTH / 2, [3.4, 6.5], [1.0, 1.20])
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
    model.bone("root", None, (0, 1.22, 0))
    body = model.bone("body", "root", (0, 1.22, z(2.8)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    # The single dorsal fin stands on the front part of the body, before the joint to the rear.
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("adipose_fin", "rear", (0, float(top(ADIPOSE_START)), z(ADIPOSE_START)))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = unrolled(DENSITY)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def inside_mouth(name, points):
        """Texture of the palate or the floor of the mouth: seen from below, the tip at the left, the middle at the top."""
        x, y = LAYOUT[name]
        return [(x + 1 + (INSIDE[0] - 2) * np.clip((p[2] - z(0)) / 0.52, 0, 1), y + 1 + (INSIDE[1] - 2) * np.clip(abs(p[0]) / 0.31, 0, 1)) for p in points]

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
        for corners in ((0, 1, 7, 8), (1, 2, 6, 7), (2, 3, 4, 5)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)
        body.add([tip[j] * (side, 1, 1) for j in (2, 5, 6)], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in (2, 5, 6)], outward=(0, 0, -1), island="skin", mirrored=True)

    # The uneven edge of the scales on the tail leaves a slit through which one would look into the fish from behind.
    stalk, end = loft.rings[FIRST_CAUDAL], loft.rings[-1]
    for side in (1, -1):
        plug = [(0.30 * stalk[j] + 0.70 * end[j]) * (side * (0 < n < 3), 1, 1) for n, j in enumerate((0, 3, 6, 8))]
        caudal.add(plug, [0.45 * loft.flat[FIRST_CAUDAL][j] + 0.55 * loft.flat[-1][j] + corner for j in (0, 3, 6, 8)], outward=(0, 0, 1), island="skin", mirrored=True)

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
        floor = -0.32 * depth if d > 0.05 else -0.02
        return [(0, lip + floor, z(d)), (w, lip, z(d + sweep)), (0.94 * w, chin + 0.50 * depth, z(d + 1.1 * sweep)), (0.60 * w, chin + 0.11 * depth, z(d + sweep)), (0, chin, z(d + 0.6 * sweep))]
    # its rear end lies on the skin of the throat, so that no step shows there
    share = (JAW[-1][0] - 0.47) / 0.51
    throat = [(ring + (0.004 * np.sign(ring[0]), -0.004, 0)) for ring in (1 - share) * loft.rings[CORNER_RING][LIP:] + share * loft.rings[CORNER_RING + 1][LIP:]]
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
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [(chin.flat[0].min(axis=0)[0] + 5, chin.flat[0][max(j, 1)][1]) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    add_teeth(body, jaw)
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

    # From afar the stripes are thinner than a screen pixel and would flicker. The simple skin therefore
    # shows a coarse picture of its own, in which they are averaged out.
    small = unrolled(DENSITY / FAR_STEP)
    model.add_far(small, np.array(LAYOUT["far_skin"]) - small.bounds()[0],
                  {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(small.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.010)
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

    outer, inner = circle(EYE_RIM, -0.014), circle(0.70, 0.038)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
    faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.03)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the back (0) round to the belly (1): olive-steel, then bright silver, then white.
BACK_TO_BELLY = ([0.00, 0.08, 0.17, 0.25, 0.33, 0.42, 0.55, 0.70, 0.84, 1.00],
                 [(44, 56, 56), (54, 68, 66), (78, 94, 90), (134, 152, 148), (204, 219, 218), (236, 246, 248), (246, 252, 254), (246, 252, 253), (250, 253, 252), (254, 254, 250)])
INK = (24, 28, 34)
WHITE = (252, 254, 252)
ROW, SCALE = 10, 7          # texels between two rows of scales, and between two scales of a row


def rows_of(ys, anchor):
    """Row of scales a texel lies in, 0 along the line of the widest points and negative above, and its place -0.5..0.5 across it."""
    at = (ys - anchor) / ROW
    row = np.floor(at + 0.5)
    return row, at - row


def stripes(xs, ys, d, t, anchor, afar):
    """How black the length stripes make each texel. Every scale of a row carries a dark mark; on the front
    half they stand apart, behind the dorsal fin they join into lines. From afar such thin lines would flicker:
    there every second one is drawn, soft and as wide as a whole row, which holds nearly as much black as two of them."""
    row, across = rows_of(ys, anchor)
    # The third and fourth row above the middle and the ones next to them are the boldest, as in most fish.
    bold = np.interp(row, [-9, -7, -6, -5, -4, -1, 0, 1, 2, 3, 4], [0.10, 0.22, 0.50, 0.85, 1.0, 1.0, 0.95, 0.78, 0.55, 0.26, 0.0])
    behind = step(2.2, 4.6, d + 0.5 * (paintkit.cell_random(row, 0, 61) - 0.5))
    strength = bold * np.interp(d, [1.70, 2.0, 3.0, 4.4, 6.45, 6.66], [0.42, 0.56, 0.74, 0.96, 0.96, 0.10])
    half = np.interp(d, [1.7, 3.0, 5.0, 6.5], [0.10, 0.11, 0.13, 0.13]) * np.interp(row, [-1, 3], [1.0, 0.72])
    if afar:
        return 1.6 * (2 * half + 0.10) * strength * (row % 2 == 0)
    line = step(half + 0.10, half, np.abs(across + 0.05))
    column = (xs + row.astype(int) % 2 * 3) % SCALE
    gap = np.array([0.95, 0.30, 0.0, 0.0, 0.0, 0.10, 0.80])[column] * (1 - 0.92 * behind)
    chance = paintkit.cell_random((xs + row.astype(int) % 2 * 3) // SCALE, row, 62)
    return line * strength * (1 - gap) * (0.84 + 0.16 * chance)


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


def paint_skin(mask, attrs, loft, anchor, afar=False):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row, across = rows_of(ys, anchor)

    colour = ramp(np.clip(t + 0.03 * (noise(d * 2.4, t * 4, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    # a breath of blue and of brass in the silver, in broad clouds
    cloud, flank = noise(d * 1.5, t * 4, 2), step(0.20, 0.34, t) * step(0.92, 0.70, t)
    colour *= 1 + (flank * step(0.45, 0.85, cloud))[..., None] * np.array([-0.075, -0.02, 0.0]) + (flank * step(0.55, 0.15, cloud))[..., None] * np.array([0.0, -0.02, -0.085])

    # Large scales: each one bright in its middle, with a fine arc of shade along its rear edge.
    shift = xs + row.astype(int) % 2 * 3
    column, chance = shift % SCALE, paintkit.cell_random(shift // SCALE, row, 5)
    rim = np.maximum(1.0 * (column == np.where(np.abs(across) < 0.28, SCALE - 1, SCALE - 2)), 0.35 * (np.abs(across) > 0.42))    # an arc
    glint = (column >= 1) & (column <= 3) & (np.abs(across) < 0.42)
    strength = np.interp(t, [0.0, 0.10, 0.30, 0.60, 0.80, 0.94], [0.14, 0.20, 0.17, 0.14, 0.09, 0.0]) * step(6.85, 6.4, d)
    colour *= (1 - strength * rim + 0.15 * step(0.95, 0.75, t) * (chance - 0.5))[..., None]
    colour = mix(colour, (222, 236, 232), 0.24 * glint * step(0.02, 0.10, t) * step(0.36, 0.22, t) * (0.3 + 0.7 * chance))

    colour *= facet_ease(loft, k, ring, None if afar else 0.45)[..., None]
    if afar:    # the large facet of the back catches much light; its lower edge would be a white line along the fish
        colour *= (1 - 0.17 * step(1.8, 2.9, k) * step(3.7, 3.1, k))[..., None]
    colour = mix(colour, INK, 0.93 * stripes(xs, ys, d, t, anchor, afar))
    colour *= np.interp(t, [0.0, 0.03, 0.10], [0.86, 0.95, 1.0])[..., None]

    # The pale base of the tail with its small scales, tinged by the fin behind it.
    colour = mix(colour, (206, 190, 132), 0.60 * step(6.46, 6.80, d))
    # Where fins stand on the body.
    colour *= (1 - 0.22 * (t < 0.012) * (d > DORSAL_START) * (d < DORSAL_END))[..., None]
    colour *= (1 - 0.10 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # The dark bar of the shoulder just behind the gill cover, which shades it as well.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (52, 58, 62), 0.74 * step(0.30, 0.04, behind) * step(1.4, 2.6, k) * step(6.6, 5.2, k))

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys, loft, None if afar else np.where(k < 4, 0.30, 0.50))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.016):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(mask, x, y, d, k, ring, t, xs, ys, loft, ease):
    """Bare bone under thin skin: a dark olive crown and snout, cheek and gill cover in large plates of polished silver."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, by = block(d), block(y)
    head = ramp(k, [0.0, 1.0, 2.0, 2.8, 3.25, 3.7, 4.3, 5.2, 6.4, 8.0],
                [(60, 68, 62), (70, 78, 70), (90, 98, 86), (122, 130, 114), (176, 184, 170), (218, 226, 218), (236, 243, 240), (243, 248, 246), (249, 251, 247), (254, 253, 246)])
    fleck = noise(bd * 9, by * 12, 12)
    head *= (1 + 0.10 * (fleck - 0.5))[..., None]

    # The snout in front of the eye is dark down to the lip.
    snout = step(0.62, 0.34, d + 0.9 * np.clip(1.20 - y, -0.1, 0.2)) * (y > mouth(d) - 0.01)
    head = mix(head, ramp((y - mouth(d)) / 0.26, [0.0, 0.25, 1.0], [(124, 118, 104), (94, 96, 84), (66, 72, 64)]), 0.86 * snout)
    head *= facet_ease(loft, k, ring, ease)[..., None]

    # The plates of the cheek: one behind the corner of the mouth, a large round one below the eye, one behind it.
    side = step(2.9, 3.3, k) * step(7.0, 6.0, k)
    cheek = side * (ring < PREOPERCLE) * (d > 0.50)
    head = mix(head, WHITE, 0.55 * cheek * step(1.0, 0.2, np.hypot((d - 0.98) / 0.24, (y - 1.02) / 0.20)))
    head = mix(head, WHITE, 0.45 * cheek * step(1.0, 0.2, np.hypot((d - 0.62) / 0.12, (y - 1.00) / 0.13)))
    seams = [[(0.585, 1.135), (0.72, 1.03), (0.755, 0.90), (0.72, 0.80)], [(0.94, 1.22), (1.10, 1.17), (1.26, 1.18)], [(0.93, 1.36), (1.10, 1.38), (1.24, 1.36)],
             [(0.72, 0.80), (0.90, 0.765), (1.10, 0.80)]]
    for seam in seams:
        head = mix(head, (126, 138, 136), 0.40 * cheek * line(d, y, seam, 0.004))
    # relief: a pale rim on the preopercle and the dark crease behind it
    plates = step(2.2, 3.0, k) * step(7.6, 6.8, k)
    head = mix(head, WHITE, 0.42 * plates * step(2.9, 3.6, k) * step(PREOPERCLE - 0.34, PREOPERCLE - 0.14, ring) * (ring < PREOPERCLE))
    head = mix(head, (92, 104, 106), 0.62 * plates * (ring > PREOPERCLE) * step(PREOPERCLE + 1.10, PREOPERCLE + 0.25, ring))
    # The gill cover shines in its middle, with a seam that runs down and back, and ends in a soft dusky hem.
    cover = plates * (ring > PREOPERCLE + 1)
    head = mix(head, WHITE, 0.50 * cover * step(1.0, 0.2, np.hypot((d - 1.52) / 0.13, (y - 1.16) / 0.26)))
    head = mix(head, (128, 138, 134), 0.36 * cover * line(d, y, [(1.38, 0.86), (1.52, 0.92), (1.66, 1.02)], 0.005))
    rear = GILL_RING - ring
    head = mix(head, (214, 208, 172), 0.50 * cover * step(0.40, 0.22, rear))
    head = mix(head, (84, 90, 88), 0.60 * cover * step(0.13, 0.05, rear))

    # The lips and the gum of the upper jaw, dark in the cleft and pinkish at its corner.
    cleft = mouth(d)
    head = mix(head, (150, 112, 102), 0.62 * (d < 0.50) * step(0.052, 0.030, y - cleft) * (k > 3))
    head = mix(head, (62, 50, 50), 0.80 * (d < 0.50) * step(0.026, 0.014, y - cleft) * (k > 3))
    below = step(0.62, 0.48, d) * step(0.0, -0.02, y - cleft) * (ring >= CORNER_RING)
    head = mix(head, (236, 226, 216), 0.6 * below)
    head = mix(head, (112, 88, 84), 0.70 * line(d, y, [(0.46, 1.030), (0.56, 1.000)], 0.008))

    # The eye sits in clear lids that reach forward and back; nostrils.
    socket = np.hypot((d - EYE["d"]) / 1.10, y - EYE["y"]) / EYE["radius"]
    head = mix(head, (112, 118, 104), 0.46 * step(1.40, 1.22, socket) * (k > 2.2))
    for at, size in (((0.395, 1.285), 0.021), ((0.330, 1.262), 0.016)):
        head = mix(head, (22, 24, 24), 0.85 * (np.hypot(d - at[0], y - at[1]) < size) * (k > 1.5))
    return head


def paint_jaw(attrs):
    """Pale flesh over bone: rosy grey at the lip and the tip, white below."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(206, 184, 172), (228, 214, 204), (242, 236, 228), (250, 248, 242), (254, 253, 248)])
    colour = mix(colour, (176, 156, 146), 0.55 * step(0.24, 0.08, d) * step(4.0, 1.8, k))
    colour *= (1 + 0.06 * (noise(d * 11, k * 4, 7) - 0.5))[..., None]
    return mix(colour, (96, 74, 70), 0.62 * step(1.20, 1.06, k))


def paint_inside(name):
    """The mouth from within: a pale rim, flesh, dark towards the gullet."""
    v, u = np.mgrid[0:INSIDE[1], 0:INSIDE[0]]
    along, across = (u - 0.5) / (INSIDE[0] - 2), (v - 0.5) / (INSIDE[1] - 2)
    colour = ramp(along, [0.0, 0.35, 0.68, 0.95], [(196, 140, 132), (186, 118, 114), (132, 70, 72), (62, 28, 34)])
    rim = np.interp(along, [0.0, 0.17, 0.43, 0.9], [0.30, 0.45, 0.70, 0.94])
    colour = mix(colour, (88, 62, 60), 0.80 * step(0.16, 0.06, rim - across))    # shows through the cleft of the closed mouth
    if name == "tongue":
        colour = mix(colour, (222, 170, 162), 0.6 * step(0.34, 0.20, across) * step(0.25, 0.38, along) * step(0.85, 0.65, along))
    return colour


def paint_teeth(attrs, shift):
    """Large pointed teeth with room between them, slightly curved; the lower ones stand in the gaps of the upper."""
    run, rise = attrs[..., 0], attrs[..., 1]
    place = run / PITCH + shift
    tooth = np.floor(place)
    across = np.abs(place - tooth - 0.5) * PITCH
    tall = np.where(tooth % 3 == 2, 0.80, 1.0)
    width = 0.029 * (1 - np.clip(rise / tall, 0, 1)) ** 0.85
    colour = ramp(rise, [0.0, 0.22, 0.5, 1.0], [(232, 216, 194), (248, 241, 222), (255, 251, 236), (255, 255, 250)])
    return colour, (across < np.maximum(width, 0.0048)) & (rise < tall) & (place > 0.05)


def paint_eye(attrs):
    """Golden iris, brassy above, with a fine bright ring round the large pupil."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.3, 0.3, 0.95], [(252, 234, 160), (244, 216, 122), (222, 184, 86), (164, 128, 60)])
    colour = mix(colour, (120, 92, 46), 0.42 * step(0.76, 0.94, radius))
    colour = np.where((radius < 0.60)[..., None], (255, 242, 178), colour)
    colour = np.where((radius < 0.53)[..., None], (12, 13, 17), colour)
    colour = np.where((radius > 0.94)[..., None], (74, 72, 58), colour)
    colour = np.where((radius > 1.03)[..., None], ramp(b, [-1.1, 0.0, 1.1], [(214, 220, 206), (178, 184, 166), (112, 118, 102)]), colour)
    return np.where((np.maximum(np.abs(a + 0.19), np.abs(b - 0.21)) < 0.085)[..., None], (252, 252, 248), colour)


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
    """Olive-yellow at the base, orange beyond, with dusky rays and a dark hem and tip."""
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(206, 190, 118), (250, 204, 104), (255, 172, 74), (255, 138, 58)])
    colour *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, 21) - 0.5) - 0.18 * step(0.13, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (170, 116, 52), 0.40, 0.55)
    colour = np.where(((m.ray < 0.012) & (m.cell + m.across < 1.4))[..., None], (176, 142, 78), colour)
    return mix(colour, (40, 34, 34), 0.86 * step(0.060, 0.030, edge_of(m, fin.rays[4:, 1])))


def paint_adipose(m, fin):
    """Black, on a yellowish foot."""
    colour = np.broadcast_to(np.array((34, 36, 46), float), (*m.along.shape, 3)).copy()
    colour *= (1 + 0.35 * step(0.7, 0.2, m.along) * m.position)[..., None]
    return mix(colour, (226, 176, 76), 0.85 * step(0.24, 0.10, m.along))


def paint_anal(m, fin):
    """Yellow, turning orange at the tip and the hem."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(236, 220, 150), (255, 216, 96), (255, 178, 58), (255, 128, 44)])
    colour *= (1 + 0.08 * (noise(m.position * 22, m.along * 5, 22) - 0.5) - 0.12 * step(0.12, 0.0, m.along))[..., None]
    return rays_of(m, colour, (208, 132, 48), 0.44, 0.55)


def paint_paired(seed):
    def painter(m, fin):
        """Yellow at the root, orange-red towards the tip. The sheet faces upwards and gets full light, unlike the flank beside it."""
        colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [(196, 176, 120), (224, 166, 78), (232, 134, 54), (226, 98, 44)])
        colour *= (1 + 0.08 * (noise(m.position * 20, m.along * 5, seed) - 0.5) - 0.12 * step(0.10, 0.0, m.along))[..., None]
        return rays_of(m, colour, (170, 96, 42), 0.22, 0.6)
    return painter


def paint_caudal(m, fin):
    """Yellow-olive in the middle, orange-red in the lobes, the lower one like fire, with dusky streaks along the rays and a black hem."""
    lower = step(AXIS + 0.05, AXIS - 0.35, m.q)
    out = np.clip(np.hypot(m.p - 6.6, (m.q - AXIS)) / 1.75, 0, 1)
    upper = ramp(out, [0.0, 0.20, 0.45, 0.8, 1.0], [(222, 208, 136), (250, 214, 110), (255, 180, 76), (255, 146, 62), (255, 126, 60)])
    red = ramp(out, [0.0, 0.18, 0.40, 0.7, 1.0], [(222, 208, 136), (255, 196, 88), (255, 140, 56), (255, 100, 48), (255, 90, 48)])
    colour = mix(upper, red, lower)
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 6, 23) - 0.5))[..., None]
    # dusky streaks between the middle rays
    streak = paintkit.cell_random(m.cell, 0, 24)
    dusky = (np.abs(m.across - 0.5) < 0.30) * step(0.42, 0.85, streak) * step(0.10, 0.25, m.along) * step(0.95, 0.65, m.along) * step(0.92, 0.70, np.abs(m.position * 2 - 1))
    colour = mix(colour, (92, 72, 46), 0.42 * dusky)
    colour = rays_of(m, colour, (176, 90, 40), 0.24 * step(0.04, 0.30, m.along), 0.45)
    colour = np.where(((m.ray < 0.013) & ((m.position < 0.17) | (m.position > 0.83)))[..., None], mix(colour, (190, 130, 70), 0.35), colour)
    rear = fin.rays[5:-5, 1]
    colour = mix(colour, (28, 24, 28), 0.92 * step(0.062, 0.036, edge_of(m, rear)))
    return mix(colour, (60, 48, 44), 0.70 * step(7.70, 7.98, m.p) * (m.q > AXIS))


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
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (54, 50, 52), True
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

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.8, 42)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.5, 50), ("tail", 3.0, 100), ("caudal_fin", 4.4, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 13 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * 4 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising in open water: two short, strong beats a second, nearly all of them in the narrow tail.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.1, 0), ("rear", 4.4, 55), ("tail", 10.5, 105), ("caudal_fin", 12.5, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 2 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (8, sign * 5, 0))
    swim.hold("dorsal_fin_1", "rotation", (-7, 0, 0))
    clips["swim"] = swim

    # Fleeing: six hard beats a second, the dorsal fin laid back, the paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 55), ("tail", 16.0, 105), ("caudal_fin", 18.5, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (3, sign * 21, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 12, sign * 8))
    dart.hold("dorsal_fin_1", "rotation", (-33, 0, 0)).hold("dorsal_fin_1", "position", (0, -0.05, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.4, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.67 + 0.32 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 10 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (10 + 9 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a bite.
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in all_faces(fish)}):
            every = np.concatenate([face.uvs for face in all_faces(fish) if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
