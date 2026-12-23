"""Goliath tigerfish (Hydrocynus goliath): model, texture and animations.

    python tools/species/goliath_tigerfish.py            writes the three asset files
    python tools/species/goliath_tigerfish.py --layout   writes a texture that shows the layout instead

An adult of 100 cm total length at real size: 16 units to the block, so 16 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin. The belly lies at 0.80, because the lower lobe of the tail reaches far below it. The
outline follows four fish photographed from the side, one of them beside a measuring tape: head 24.5 %
of the total length, greatest depth 23.5 %, tail stalk 7 %, middle of the eye at 10.5 %, corner of the
mouth at 8.5 %, dorsal and pelvic fins from 46 %, adipose fin at 74 %, anal fin from 66 to 75 %, fork of
the tail at 90 %. The jaws meet above half the height of the body, and the teeth of each stand outside the other
while the mouth is shut.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "goliath_tigerfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 32        # texels per unit: a texel is about two millimetres of fish
EYE_DENSITY = 70
FAR_STEP = 5        # the picture seen from afar holds one texel for so many of these, each way
LENGTH = 16.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.70, 4.030, 1.400, 1.000),
    (3.20, 4.150, 1.240, 1.075),
    (4.00, 4.310, 1.040, 1.125),
    (4.80, 4.430, 0.900, 1.150),
    (5.60, 4.510, 0.825, 1.155),
    (6.60, 4.550, 0.800, 1.130),
    (7.40, 4.525, 0.800, 1.080),
    (8.40, 4.390, 0.840, 0.985),
    (9.40, 4.200, 0.940, 0.850),
    (10.40, 3.955, 1.140, 0.690),
    (11.20, 3.730, 1.420, 0.545),
    (12.00, 3.480, 1.800, 0.405),
    (12.60, 3.305, 2.050, 0.318),
    (13.10, 3.230, 2.120, 0.262),
    (14.00, 3.230, 2.120, 0.200),
])
# Height of the widest points. A smooth line, because the rows of scales run along it.
FLANK = ([3.50, 5.50, 6.80, 8.40, 10.40, 12.00, 13.10, 14.00], [2.340, 2.270, 2.270, 2.330, 2.480, 2.610, 2.650, 2.650])
JOINTS = (9.10, 12.20, 13.10)       # body | rear | tail | caudal fin
AXIS = 2.675                        # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. The back is broad, the flank a high
# wall that leans a little towards the light, the belly round.
BODY_SHAPE = [(0.34, 0.026), (0.640, 0.115), (0.840, 0.262), (0.958, 0.440), (1.00, 0.620), (0.90, 0.800), (0.60, 0.945)]
TAIL_SHAPE = [(0.38, 0.040), (0.690, 0.140), (0.880, 0.290), (0.980, 0.460), (1.00, 0.620), (0.87, 0.805), (0.54, 0.940)]
POINTS = 9      # of a half ring
WIDEST = 5      # index of the widest point: the texture is anchored there, and the rows of scales run along it
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Between points 3 and 4 lies the
# flat that carries the eye.
HEAD = [
    [(0.060, 0.000, 3.380), (0.066, 0.140, 3.366), (0.086, 0.240, 3.318), (0.112, 0.302, 3.230), (0.124, 0.334, 3.070), (0.130, 0.340, 2.905),
     (0.130, 0.220, 2.920), (0.110, 0.110, 2.930), (0.100, 0.000, 2.930)],
    [(0.360, 0.000, 3.500), (0.364, 0.180, 3.482), (0.374, 0.330, 3.415), (0.388, 0.430, 3.290), (0.396, 0.484, 3.060), (0.400, 0.498, 2.835),
     (0.400, 0.330, 2.870), (0.400, 0.160, 2.900), (0.400, 0.000, 2.910)],
    [(0.820, 0.000, 3.622), (0.820, 0.215, 3.604), (0.820, 0.405, 3.530), (0.820, 0.528, 3.372), (0.820, 0.598, 3.050), (0.820, 0.628, 2.700),
     (0.820, 0.420, 2.760), (0.820, 0.210, 2.800), (0.820, 0.000, 2.810)],
    # corner of the mouth: the last points are the lower jaw
    [(1.360, 0.000, 3.745), (1.360, 0.250, 3.728), (1.360, 0.472, 3.655), (1.360, 0.612, 3.500), (1.370, 0.722, 2.960), (1.380, 0.764, 2.545),
     (1.380, 0.715, 2.230), (1.380, 0.450, 1.985), (1.380, 0.000, 1.925)],
    # behind the eye
    [(2.300, 0.000, 3.945), (2.300, 0.310, 3.922), (2.300, 0.585, 3.822), (2.300, 0.772, 3.600), (2.300, 0.935, 2.880), (2.300, 0.992, 2.400),
     (2.280, 0.905, 1.965), (2.200, 0.540, 1.635), (2.140, 0.000, 1.590)],
    # edge of the preopercle, sweeping forward to the throat, then the crease behind it
    [(2.700, 0.000, 4.030), (2.715, 0.345, 4.004), (2.760, 0.668, 3.885), (2.850, 0.886, 3.630), (2.980, 1.050, 2.930), (2.960, 1.108, 2.360),
     (2.780, 1.015, 1.850), (2.430, 0.610, 1.525), (2.260, 0.000, 1.540)],
    [(2.850, 0.000, 4.066), (2.865, 0.355, 4.038), (2.915, 0.680, 3.914), (3.010, 0.890, 3.650), (3.145, 1.020, 2.945), (3.130, 1.066, 2.360),
     (2.940, 0.985, 1.825), (2.560, 0.610, 1.482), (2.390, 0.000, 1.492)],
    # rear edge of the gill cover
    [(3.250, 0.000, 4.160), (3.270, 0.382, 4.130), (3.350, 0.715, 4.004), (3.540, 0.962, 3.710), (3.880, 1.140, 3.060), (3.920, 1.176, 2.370),
     (3.680, 1.070, 1.760), (3.130, 0.660, 1.325), (2.760, 0.000, 1.375)],
]
STEP = (0.0, 0.0, 0.028, 0.076, 0.096, 0.096, 0.080, 0.032, 0.0)  # how far the gill cover stands out from the shoulder
CORNER_RING, PREOPERCLE, GILL_RING = 3, 5, 7
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 13, 15, 16


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, and of the painted end of the cleft behind its corner."""
    return np.interp(d, [0.13, 0.40, 0.82, 1.38, 1.62], [2.905, 2.835, 2.700, 2.545, 2.440])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    shape = [(0.0, 0.0), *shape, (0.0, 1.0)]
    widest = shape[WIDEST][1]
    return np.array([(fx * half_width(d), np.interp(fy, [0, widest, 1], [top(d), np.interp(d, *FLANK), bot(d)]), z(d)) for d, (fx, fy) in zip(ds, shape)])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.012, 0)], axis=1)
    # the scaly flesh of the tail stalk ends in a rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 1.02
    end[:, 2] += (0.24, 0.32, 0.44, 0.54, 0.60, 0.60, 0.50, 0.36, 0.26)
    return [
        *head,
        shoulder,
        section([4.25, 4.25, 4.30, 4.45, 4.70, 4.72, 4.50, 4.15, 3.95], BODY_SHAPE),
        section(5.80, BODY_SHAPE),
        section(7.40, BODY_SHAPE),
        section(JOINTS[0] - 0.75, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(10.70, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


EYE = dict(d=1.720, y=3.300, radius=0.225)
EYE_RIM = 1.18  # the dome reaches this far beyond the eye itself: the clear lid that covers its edge
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 1), "anal": (441, 2), "caudal": (2, 159), "pectoral": (157, 160), "pelvic": (157, 187), "far_skin": (157, 215), "adipose": (242, 160),
          "jaw": (250, 164), "eye": (298, 160), "teeth": (340, 160), "palate": (362, 160), "tongue": (362, 180), "gills": (398, 160), "dorsal": (430, 162)}
INSIDE = (30, 16)  # texels of the palate and of the floor of the mouth, along and across
PATCH = 6          # side of the plain patch for the gill slit
TOOTH = (12, 34)   # texels of the one tooth that all teeth show, across and from root to tip


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL_START, DORSAL_END = 7.30, 8.85
ANAL_START, ANAL_END = 10.55, 12.02
ADIPOSE_START, ADIPOSE_END = 11.72, 12.06


class DrawnFin(Fin):
    """A fin whose sheet has a given outer edge, one point for each column. The long lobes of the tail run
    almost along their own outline, where the sheet that Fin works out would reach far beyond them."""

    def __init__(self, rays, columns, edge, embed):
        super().__init__(rays, columns, embed=embed)
        self.outer[self.columns] = edge
        every = np.concatenate([self.inner[self.columns], self.outer[self.columns]])
        self.low, self.high = every.min(axis=0), every.max(axis=0)


class LyingFin(DrawnFin):
    """A fin that lies on its side on the texture, where the tall tail would find no room."""

    def pixel(self, pq, density, corner):
        pq = np.asarray(pq, float)
        return np.stack([corner[0] + (self.high[1] - pq[..., 1]) * density, corner[1] + (pq[..., 0] - self.low[0]) * density], axis=-1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Rather low for the fish, pointed, with a hollow rear edge.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.07], np.linspace(DORSAL_START + 0.18, DORSAL_END, 10)])
    tips = [(7.86, 5.080), (8.52, 5.640), *along_contour([(9.10, 5.900), (9.52, 5.980), (9.36, 5.600), (9.24, 5.200), (9.22, 4.880), (9.30, 4.600)], 10)]
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, tips)]
    bases = np.linspace(ANAL_START, ANAL_END, 13)
    tips = [(11.06, 0.560), (11.44, 0.230), *along_contour([(11.82, 0.050), (12.06, 0.030), (11.98, 0.420), (12.02, 0.820), (12.16, 1.140), (12.44, 1.440)], 11)]
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]
    # The adipose fin: a small fleshy lobe, narrow at its foot and rounded behind.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (11.860, 3.690)), (foot(11.79), (12.000, 3.800)), (foot(11.86), (12.190, 3.850)), (foot(11.93), (12.370, 3.790)),
               (foot(12.00), (12.440, 3.640)), (foot(ADIPOSE_END), (12.360, 3.500))]

    # Tail fin: large and stiff, deeply forked. The upper lobe is slender and pointed, the lower one broad.
    # Ray 9 of each half ends in the tip; those after it are the short stiff ones of the front edge.
    upper = [*along_contour([(14.42, 0.0), (14.50, 0.36), (14.76, 0.86), (15.12, 1.36), (15.54, 1.83), (LENGTH, 2.300)], 10), (15.62, 2.270), (15.16, 2.110), (14.72, 1.870), (14.30, 1.560), (13.90, 1.190)]
    lower = [*along_contour([(14.42, 0.0), (14.54, 0.36), (14.88, 0.82), (15.34, 1.28), (15.74, 1.72), (15.88, 2.200)], 10), (15.54, 2.260), (15.10, 2.120), (14.68, 1.870), (14.28, 1.560), (13.90, 1.190)]
    tips = [(d, AXIS - h) for d, h in lower[:0:-1]] + [(d, AXIS + h) for d, h in upper]
    caudal = [((13.24, AXIS + 0.560 * s), t) for s, t in zip(np.linspace(-1, 1, 29), tips)]
    # one point of the sheet for each of the columns 0, 2, 5, 9, 14, 20, 23, 26, 28
    sheet = [(13.80, AXIS - 1.27), (14.90, AXIS - 2.11), (15.98, AXIS - 2.34), (15.68, AXIS - 1.50), (14.50, AXIS),
             (15.36, AXIS + 1.52), (16.07, AXIS + 2.36), (14.90, AXIS + 2.09), (13.80, AXIS + 1.27)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(1.72, 0.310), (2.04, 0.300), (2.02, 0.200), (1.66, -0.070), (1.24, -0.260), (0.84, -0.360), (0.58, -0.370)], 12)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.190, -0.190, 12), tips)]
    tips = along_contour([(1.40, 0.300), (1.70, 0.310), (1.66, 0.190), (1.32, -0.120), (1.00, -0.300), (0.68, -0.380)], 9)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.160, -0.160, 9), tips)]
    return {
        "dorsal": Fin(dorsal, [0, 1, 3, 11], pad=0.045, embed=0.24),
        "anal": Fin(anal[::-1], [0, 9, 11, 12], pad=0.045, embed=0.24),
        "adipose": Fin(adipose, [0, 2, 5], pad=0.045, embed=0.14),
        "caudal": LyingFin(caudal, [0, 2, 5, 9, 14, 20, 23, 26, 28], sheet, embed=0.20),
        "pectoral": Fin(pectoral, [0, 3, 7, 11], pad=0.045, embed=0.20),
        "pelvic": Fin(pelvic, [0, 3, 8], pad=0.045, embed=0.16),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.900, 1.560, z(3.980)])
PECTORAL_ALONG = unit([0.42, -0.22, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.50, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.420, 0.930, z(7.420)])
PELVIC_ALONG = unit([0.26, -0.30, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, -0.80, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.040, 0.310, 2.885, 2.530), (0.400, 0.494, 2.822, 2.260), (0.860, 0.632, 2.682, 2.090), (1.520, 0.790, 2.500, 1.870)]
JAW_PIVOT = np.array([0.0, 2.500, z(1.600)])
GAPE = 34  # degrees of a full bite

# The teeth: daggers with a ridge on their outer side, standing wide apart outside the lips. Those of one jaw
# pass through the gaps of the other. Each is given by its place along the lip, measured in plan from the
# middle of the jaw, by its height and its width at the root.
UPPER_TEETH = [(0.170, 0.45, 0.140), (0.500, 0.55, 0.160), (0.840, 0.49, 0.150), (1.160, 0.38, 0.130), (1.440, 0.25, 0.105)]
LOWER_TEETH = [(0.330, 0.50, 0.155), (0.670, 0.45, 0.145), (1.000, 0.36, 0.130), (1.300, 0.25, 0.105)]


def unrolled(density):
    """The skin with its place on the texture. The line of the widest points, on the upper jaw the lip, runs
    along a row of texels, and so do all lines parallel to it: the stripes of the fish need no steps. The
    rows of scales close up a little towards the tail."""
    loft = Loft(rings(), density, anchor=WIDEST)
    for ring, flat in zip(loft.rings, loft.flat):
        flat[:, 1] = (flat[:, 1] - flat[WIDEST, 1]) * np.interp(ring[WIDEST, 2] + LENGTH / 2, [7.4, 13.1], [1.0, 1.20])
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
    model.bone("root", None, (0, 2.68, 0))
    body = model.bone("body", "root", (0, 2.68, z(5.8)))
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
        return [(x + 1 + (INSIDE[0] - 2) * np.clip((p[2] - z(0)) / 1.55, 0, 1), y + 1 + (INSIDE[1] - 2) * np.clip(abs(p[0]) / 0.80, 0, 1)) for p in points]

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
        reach = 0.10 + 0.27 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.94, 0.965, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] - (reach * DENSITY, 0), loft.flat[index]]
        sectors = range(1, POINTS - 2) if index == FIRST_CAUDAL else None  # at the slender end back and belly hardly open
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=sectors):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 0.09 if d < 0.1 else 0.0
        floor = -0.32 * depth if d > 0.05 else -0.03
        return [(0, lip + floor, z(d)), (w, lip, z(d + sweep)), (0.94 * w, chin + 0.50 * depth, z(d + 1.1 * sweep)), (0.60 * w, chin + 0.11 * depth, z(d + sweep)), (0, chin, z(d + 0.6 * sweep))]
    # its rear end lies on the skin of the throat, so that no step shows there
    share = (JAW[-1][0] - 1.38) / 0.92
    throat = [(ring + (0.008 * np.sign(ring[0]), -0.008, 0)) for ring in (1 - share) * loft.rings[CORNER_RING][LIP:] + share * loft.rings[CORNER_RING + 1][LIP:]]
    hind = [(0, JAW[-1][2] - 0.16, z(JAW[-1][0])), *throat]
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
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    # From afar the scales are smaller than a screen pixel and would flicker. The simple skin therefore
    # shows a coarse picture of its own, in which they are averaged out.
    small = unrolled(DENSITY / FAR_STEP)
    model.add_far(small, np.array(LAYOUT["far_skin"]) - small.bounds()[0],
                  {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(small.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0125)
    for mesh in model.far.values():
        for face in mesh.faces:
            face.island = "far_skin" if face.island == "skin" else face.island
    return model, parts


def add_teeth(body, jaw):
    upper = [(HEAD[0][LIP][0], 0.0, HEAD[0][LIP][2]), *(HEAD[i][LIP] for i in range(CORNER_RING + 1))]
    lower = [(JAW[0][0], 0.0, JAW[0][2]), *((d + 0.09 * (d < 0.1), w, lip) for d, w, lip, _ in JAW)]
    x0, y0 = LAYOUT["teeth"]
    middle, wide, high = x0 + TOOTH[0] / 2, TOOTH[0] / 2 - 1, TOOTH[1] - 2
    for mesh, edge, teeth, way in ((body, upper, UPPER_TEETH, -1), (jaw, lower, LOWER_TEETH, 1)):
        edge = np.array([(x, y, z(d)) for d, x, y in edge])
        run = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(edge[:, 0]), np.diff(edge[:, 2])))])
        at = lambda s: np.array([np.interp(s, run, edge[:, i]) for i in range(3)])
        for place, height, width in teeth:
            along = unit((at(place + 0.12) - at(max(0.0, place - 0.12))) * (1, 0, 1))     # a softer turn than the lip itself takes
            out = unit((along[2], 0, -along[0]))
            root = at(place) + 0.012 * out + (0, -way * 0.075, 0)
            # its back lies in the flesh of the jaw, out of which it grows without an edge
            before, behind, ridge = root - along * width / 2 - out * 0.040, root + along * width / 2 - out * 0.040, root + out * 0.28 * width
            # the point leans outwards and a little back
            point = root + out * 0.19 * height + along * 0.07 * height * (place > 0.3) + (0, way * (height + 0.075), 0)
            point[2] = max(point[2], z(0.0))
            for corners, us in (((before, ridge, point), (-1, 0, 0)), ((ridge, behind, point), (0, 1, 0)), ((behind, before, point), (1, -1, 0))):
                facing = np.mean(corners, axis=0) - (root + (0, way * height * 0.3, 0)) - out * 0.012 if us[2] == 0 and us != (1, -1, 0) else -out
                for side in (1, -1):
                    mesh.add([p * (side, 1, 1) for p in corners], [(middle + u * wide, y0 + 1 + high * (n == 2)) for n, u in enumerate(us)],
                             outward=facing * (side, 1, 1), island="teeth", mirrored=True)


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

    outer, inner = circle(EYE_RIM, -0.020), circle(0.68, 0.060)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
    faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.05)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the back (0) round to the belly (1): olive-grey, then bright silver, then white.
BACK_TO_BELLY = ([0.00, 0.08, 0.17, 0.25, 0.33, 0.42, 0.55, 0.70, 0.84, 1.00],
                 [(66, 72, 66), (80, 88, 80), (112, 121, 112), (160, 169, 162), (208, 215, 210), (232, 238, 234), (242, 246, 241), (246, 249, 244), (251, 252, 247), (254, 254, 249)])
INK = (46, 52, 50)
WHITE = (253, 254, 250)
ROW, SCALE = 8, 7          # texels between two rows of scales, and between two scales of a row


def scales(xs, ys, anchor):
    """The large scales, which overlap like tiles: how deep each texel lies in the dark seam round the free rear
    edge of a scale, how far back it lies on the part of the scale one sees (0..1), and a random number for each
    scale. The pattern repeats after one scale and two rows, so that every scale has the same crisp shape."""
    ys = ys - int(round(anchor))
    column, line = np.mgrid[0:SCALE, 0:2 * ROW]
    owner, seam, place = np.full(column.shape, -1), np.zeros(column.shape), np.zeros(column.shape)
    names = []
    for row in range(-1, 4):
        for n in range(-2, 3):
            names.append(((n + 0.5 * (row % 2)) * SCALE, row, n))
    names.sort()        # a scale lies on top of the one behind it
    for index, (start, row, n) in enumerate(names):
        far = np.hypot((column + 0.5 - start) / (1.55 * SCALE), (line + 0.5 - ROW * row) / (1.28 * ROW))
        mine = (owner < 0) & (far < 1) & (column + 0.5 > start)
        owner[mine], place[mine] = index, far[mine]
        seam[mine] = step(0.80, 0.93, far)[mine]
    x, y = xs % SCALE, ys % (2 * ROW)
    who = owner[x, y]
    rows, numbers = np.array([n[1] for n in names]), np.array([n[2] for n in names])
    row = rows[who] + ys // (2 * ROW) * 2
    return seam[x, y], place[x, y], paintkit.cell_random(numbers[who] + xs // SCALE, row, 5), row


def rows_of(ys, anchor):
    """Row of scales a texel lies in, 0 along the line of the widest points and negative above, and its place -0.5..0.5 across it."""
    at = (ys - anchor) / ROW
    row = np.floor(at + 0.5)
    return row, at - row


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

    colour = ramp(np.clip(t + 0.03 * (noise(d * 1.2, t * 4, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    # a breath of blue and of brass in the silver, in broad clouds
    cloud, flank = noise(d * 0.75, t * 4, 2), step(0.20, 0.34, t) * step(0.92, 0.70, t)
    colour *= 1 + (flank * step(0.45, 0.85, cloud))[..., None] * np.array([-0.06, -0.015, 0.0]) + (flank * step(0.55, 0.15, cloud))[..., None] * np.array([0.0, -0.02, -0.07])

    seam, place, chance, _ = scales(xs, ys, anchor)
    end = np.interp(d, [12.9, 13.7], [1.0, 0.6])
    if afar:        # what is left of the seams when they run together
        colour *= (1 - 0.16 * np.interp(t, [0.0, 0.3, 0.75, 0.95], [1.0, 0.9, 0.4, 0.0]) * end)[..., None]
    else:
        # bright in the middle, the seam darkest on the back and gone on the belly
        strength = np.interp(t, [0.0, 0.10, 0.25, 0.45, 0.65, 0.82, 0.95], [0.46, 0.50, 0.42, 0.29, 0.21, 0.11, 0.0]) * end
        colour = mix(colour, INK, strength * seam)
        sheen = np.interp(t, [0.0, 0.06, 0.20, 0.36], [0.08, 0.26, 0.26, 0.0]) * end
        colour = mix(colour, (214, 222, 212), sheen * step(0.72, 0.35, place) * (0.5 + 0.5 * chance))
        colour *= (1 + 0.09 * step(0.95, 0.75, t) * end * (chance - 0.5))[..., None]

    # Faint dusky stripes, one along each row of scales, clearest behind the middle and never as black as in the smaller tigerfish.
    row, across = rows_of(ys, anchor)
    bold = np.interp(row, [-9, -7, -6, -3, 0, 2, 4, 5], [0.0, 0.3, 0.7, 1.0, 1.0, 0.7, 0.25, 0.0]) * np.interp(d, [3.9, 5.5, 8.0, 12.5, 13.4], [0.25, 0.55, 1.0, 1.0, 0.0])
    colour = mix(colour, (92, 100, 96), bold * (0.075 if afar else 0.40 * step(0.32, 0.16, np.abs(across))))

    colour *= facet_ease(loft, k, ring, None if afar else np.interp(k, [3.5, 4.5, 5.0, 6.0], [0.45, 0.65, 0.80, 1.0]))[..., None]
    if afar:    # the large facet of the back catches much light; its lower edge would be a white line along the fish
        colour *= (1 - 0.17 * step(1.8, 2.9, k) * step(3.7, 3.1, k))[..., None]
    colour *= np.interp(t, [0.0, 0.03, 0.10], [0.84, 0.94, 1.0])[..., None]

    # The base of the tail with its small scales, tinged by the fin behind it.
    colour = mix(colour, (132, 130, 110), 0.72 * step(12.75, 13.5, d))
    # Where fins stand on the body.
    colour *= (1 - 0.20 * (t < 0.012) * (d > DORSAL_START) * (d < DORSAL_END))[..., None]
    colour *= (1 - 0.10 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # The shadow just behind the gill cover.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (70, 74, 70), 0.60 * step(0.34, 0.02, behind) * step(1.0, 2.6, k) * step(7.4, 5.6, k))

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys, loft, None if afar else np.where(k < 4, 0.30, 0.50))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.032):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


FAN = (1.86, 2.96)      # where the grooves of the cheek plate spring from, below the eye


def paint_head(mask, x, y, d, k, ring, t, xs, ys, loft, ease):
    """Bare bone under thin skin: a dark olive crown and snout, and plates of silver with a wash of old gold."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, by = block(d), block(y)
    head = ramp(k, [0.0, 1.0, 2.0, 2.8, 3.25, 3.7, 4.3, 5.2, 6.4, 8.0],
                [(62, 64, 54), (70, 73, 62), (86, 90, 74), (106, 109, 88), (150, 150, 122), (204, 203, 174), (234, 233, 212), (242, 241, 228), (249, 248, 240), (254, 253, 247)])
    fleck = noise(bd * 4.5, by * 6, 12)
    head *= (1 + 0.12 * (fleck - 0.5))[..., None]

    # Sutures of the skull: one along the middle, and grooves that spread from it over the crown.
    across = np.abs(x)
    crown = step(3.0, 2.6, k)
    head = mix(head, (40, 42, 35), 0.42 * crown * step(0.045, 0.020, across) * step(1.5, 1.9, d))
    for groove in ([(0.10, 2.20), (0.34, 2.02), (0.60, 2.06)], [(0.06, 2.62), (0.36, 2.50), (0.66, 2.62)], [(0.24, 2.60), (0.30, 2.90), (0.42, 3.16)]):
        head = mix(head, (48, 50, 42), 0.38 * crown * line(across, d, groove, 0.012))
    head = mix(head, (112, 114, 96), 0.30 * crown * step(1.0, 0.3, np.hypot((across - 0.36) / 0.20, (d - 2.28) / 0.20)))

    # The snout in front of the eye is dark, paling to the flesh of the lip.
    snout = step(1.52, 0.95, d + 0.7 * np.clip(3.05 - y, -0.2, 0.5)) * (y > mouth(d) - 0.02)
    head = mix(head, ramp((y - mouth(d)) / 0.60, [0.0, 0.22, 0.50, 1.0], [(150, 132, 116), (118, 113, 96), (96, 97, 82), (68, 71, 60)]), 0.90 * snout)
    head *= facet_ease(loft, k, ring, ease)[..., None]

    side = step(2.9, 3.4, k) * step(7.0, 6.0, k)
    cheek = side * (ring < PREOPERCLE) * step(1.30, 1.50, d)
    # The large plate below and behind the eye: silver, with fine grooves that spread from under the eye.
    a, b = d - FAN[0], y - FAN[1]
    reach, turn = np.hypot(a, b), np.degrees(np.arctan2(-b, a))
    plate = cheek * step(1.00, 0.92, reach / np.interp(turn, [-20, 10, 40, 75, 100, 130], [0.86, 1.02, 1.12, 0.98, 0.78, 0.55])) * step(-26, -14, turn) * step(128, 112, turn)
    head = mix(head, WHITE, 0.55 * plate)
    groove = np.abs((turn / 9.0) % 1 - 0.5) * 2
    head = mix(head, (168, 164, 138), 0.34 * plate * step(0.55, 0.95, groove) * step(0.22, 0.40, reach))
    head = mix(head, (132, 126, 96), 0.45 * cheek * step(0.05, 0.02, np.abs(reach - np.interp(turn, [-20, 10, 40, 75, 100, 130], [0.86, 1.02, 1.12, 0.98, 0.78, 0.55]))) * step(-26, -14, turn) * step(128, 112, turn))
    # gold round it: under the eye, towards the corner of the mouth, and on the rim behind
    head = mix(head, (208, 178, 96), 0.42 * cheek * (1 - plate) * step(1.7, 2.4, y) * noise(bd * 2.2, by * 2.2, 14) ** 0.6)
    # The upper jaw bone behind the corner of the mouth.
    head = mix(head, (232, 222, 206), 0.60 * line(d, y, [(1.44, 2.84), (1.66, 2.62), (1.76, 2.34)], 0.070, 0.05) * (ring > CORNER_RING - 0.4))
    head = mix(head, (118, 104, 82), 0.50 * line(d, y, [(1.58, 2.92), (1.82, 2.66), (1.90, 2.30)], 0.010) * (ring > CORNER_RING))

    # relief: a pale rim on the preopercle and the dark crease behind it
    plates = step(2.2, 3.0, k) * step(7.6, 6.8, k)
    head = mix(head, (250, 246, 226), 0.50 * plates * step(2.9, 3.6, k) * step(PREOPERCLE - 0.26, PREOPERCLE - 0.10, ring) * (ring < PREOPERCLE))
    head = mix(head, (112, 108, 84), 0.60 * plates * (ring > PREOPERCLE) * step(PREOPERCLE + 1.10, PREOPERCLE + 0.25, ring))
    # The gill cover: gold above, silver below, a seam that runs down and forward, a dusky hem along the rear edge.
    cover = plates * (ring > PREOPERCLE + 1)
    head = mix(head, (214, 190, 108), 0.52 * cover * step(1.9, 2.9, y) * step(4.0, 3.5, y) * (0.55 + 0.45 * noise(bd * 2.4, by * 2.4, 15)))
    head = mix(head, WHITE, 0.55 * cover * step(1.0, 0.2, np.hypot((d - 3.46) / 0.26, (y - 2.75) / 0.55)))
    head = mix(head, (134, 126, 92), 0.55 * cover * line(d, y, [(3.10, 1.86), (3.38, 2.06), (3.74, 2.42)], 0.012))
    rear = GILL_RING - ring
    head = mix(head, (236, 230, 206), 0.45 * cover * step(0.42, 0.26, rear))
    head = mix(head, (96, 96, 80), 0.62 * cover * step(0.17, 0.05, rear))

    # The flesh that carries the teeth of the upper jaw: pale, swollen round each root, dark only at the cleft.
    cleft = mouth(d)
    gum = (d < 1.40) * (k > 3)
    head = mix(head, (186, 156, 142), 0.62 * gum * step(0.150, 0.085, y - cleft))
    head = mix(head, (96, 66, 60), 0.75 * gum * step(0.040, 0.016, y - cleft))
    below = step(1.95, 1.45, d) * step(0.0, -0.05, y - cleft) * (ring >= CORNER_RING)
    head = mix(head, (238, 224, 212), 0.55 * below)
    head = mix(head, (110, 84, 76), 0.72 * line(d, y, [(1.36, 2.545), (1.62, 2.440)], 0.016))

    # The eye sits in thick clear lids that reach far forward and back; nostrils.
    lids = np.hypot((d - EYE["d"]) / np.where(d > EYE["d"], 1.75, 1.45), y - EYE["y"]) / EYE["radius"]
    head = mix(head, (164, 166, 142), 0.75 * step(1.36, 1.18, lids) * (k > 2.4))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (62, 62, 50), 0.62 * step(1.50, 1.20, socket) * (k > 2.2))
    for at, size in (((1.040, 3.400), 0.050), ((0.900, 3.360), 0.034)):
        head = mix(head, (24, 25, 22), 0.85 * (np.hypot(d - at[0], y - at[1]) < size) * (k > 1.5))
    return head


def paint_jaw(attrs):
    """Heavy, pale flesh over bone: rosy grey at the lip and dusky at the tip, white below."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(212, 188, 174), (226, 212, 196), (238, 232, 218), (249, 247, 238), (254, 253, 247)])
    colour = mix(colour, (146, 128, 112), 0.60 * step(0.62, 0.16, d) * step(4.0, 1.6, k))
    colour = mix(colour, (204, 188, 142), 0.35 * step(0.7, 1.1, d) * step(2.9, 1.8, k))
    colour = mix(colour, ramp(k, [1.0, 2.0, 3.0], [(232, 222, 206), (240, 231, 217), (250, 247, 240)]), step(0.95, 1.42, d))
    colour *= (1 + 0.07 * (noise(d * 5.5, k * 4, 7) - 0.5))[..., None]
    # dusky skin behind the teeth, against which they stand out
    colour = mix(colour, (138, 116, 102), 0.72 * step(2.35, 1.75, k) * step(1.40, 0.85, d))
    return mix(colour, (96, 66, 60), 0.66 * step(1.17, 1.05, k))


def paint_inside(name):
    """The mouth from within: a pale rim, flesh, dark towards the gullet."""
    v, u = np.mgrid[0:INSIDE[1], 0:INSIDE[0]]
    along, across = (u - 0.5) / (INSIDE[0] - 2), (v - 0.5) / (INSIDE[1] - 2)
    colour = ramp(along, [0.0, 0.35, 0.68, 0.95], [(206, 158, 146), (190, 128, 120), (132, 72, 72), (58, 27, 32)])
    rim = np.interp(along, [0.0, 0.17, 0.43, 0.9], [0.42, 0.58, 0.76, 0.94])
    colour = mix(colour, (84, 56, 54), 0.80 * step(0.16, 0.06, rim - across))    # shows through the cleft of the closed mouth
    if name == "tongue":
        colour = mix(colour, (224, 178, 166), 0.6 * step(0.34, 0.20, across) * step(0.25, 0.38, along) * step(0.85, 0.65, along))
    return colour


def paint_tooth():
    """Ivory, stained at the root, with a bright ridge and a glassy point."""
    v, u = np.mgrid[0:TOOTH[1], 0:TOOTH[0]]
    rise, across = (v - 0.5) / (TOOTH[1] - 2), np.abs(u + 0.5 - TOOTH[0] / 2) / (TOOTH[0] / 2 - 1)
    colour = ramp(rise, [0.0, 0.10, 0.20, 0.42, 0.7, 1.0], [(186, 156, 138), (206, 178, 150), (240, 222, 180), (252, 241, 208), (255, 250, 230), (255, 254, 244)])
    return mix(colour, (206, 180, 130), 0.40 * step(0.35, 1.0, across) * step(0.7, 0.1, rise))


def paint_eye(attrs):
    """A pale iris, silver with gold, round a large pupil."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.3, 0.3, 0.95], [(250, 243, 206), (240, 228, 176), (216, 198, 138), (150, 136, 92)])
    colour = mix(colour, (112, 98, 62), 0.50 * step(0.72, 0.92, radius))
    colour = np.where((radius < 0.62)[..., None], (255, 248, 210), colour)
    colour = np.where((radius < 0.54)[..., None], (12, 14, 17), colour)
    colour = np.where((radius > 0.92)[..., None], (52, 52, 42), colour)
    colour = np.where((radius > 1.05)[..., None], ramp(b, [-1.1, 0.0, 1.1], [(150, 148, 118), (118, 118, 94), (84, 86, 70)]), colour)
    return np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.10)[..., None], (252, 252, 248), colour)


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


def edge_of(m, fin):
    """Distance of each point from the hollow rear edge of a fin."""
    return paintkit.polyline_distance(m.p, m.q, fin)[0]


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.019):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def paint_dorsal(m, fin):
    """Smoky olive-grey, paler at the base, with a dusky front edge and hem."""
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(158, 160, 142), (176, 174, 148), (160, 156, 134), (126, 124, 112)])
    colour *= (1 + 0.10 * (noise(m.position * 24, m.along * 5, 21) - 0.5) - 0.15 * step(0.13, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (98, 98, 88), 0.42, 0.55)
    colour = np.where(((m.ray < 0.026) & (m.cell + m.across < 1.4))[..., None], (112, 112, 100), colour)
    return mix(colour, (66, 66, 64), 0.60 * step(0.120, 0.050, edge_of(m, fin.rays[4:, 1])))


def paint_adipose(m, fin):
    """Blue-black, with a rusty foot."""
    colour = np.broadcast_to(np.array((44, 46, 58), float), (*m.along.shape, 3)).copy()
    colour *= (1 + 0.35 * step(0.7, 0.2, m.along) * m.position)[..., None]
    return mix(colour, (142, 76, 60), 0.75 * step(0.34, 0.12, m.along))


def paint_anal(m, fin):
    """Pale grey with a yellow tinge, turning to a dull red at the tip."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(226, 222, 204), (226, 216, 180), (208, 190, 152), (192, 140, 112)])
    colour = mix(colour, (214, 92, 62), 0.62 * step(0.75, 0.15, m.q))
    colour *= (1 + 0.08 * (noise(m.position * 22, m.along * 5, 22) - 0.5) - 0.12 * step(0.12, 0.0, m.along))[..., None]
    return rays_of(m, colour, (142, 126, 106), 0.38, 0.55)


def paint_paired(seed):
    def painter(m, fin):
        """Olive-yellow and grey with white rays. The sheet faces upwards and gets full light, unlike the flank beside it."""
        colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [(132, 131, 114), (142, 137, 108), (138, 129, 102), (150, 112, 90)])
        colour *= (1 + 0.10 * (noise(m.position * 20, m.along * 5, seed) - 0.5) - 0.12 * step(0.10, 0.0, m.along))[..., None]
        colour = mix(colour, (96, 94, 80), 0.40 * (m.position > 0.45) * step(0.3, 0.9, m.along))
        return rays_of(m, colour, (176, 172, 150), 0.42, 0.6, 0.026)
    return painter


def paint_caudal(m, fin):
    """The upper lobe smoky olive, the lower one red towards its hollow edge, both dusky along the rays and the hem."""
    out = np.clip(np.hypot(m.p - 13.2, m.q - AXIS) / 3.5, 0, 1)
    colour = ramp(out, [0.0, 0.20, 0.45, 0.8, 1.0], [(186, 180, 150), (182, 172, 128), (158, 150, 114), (126, 122, 102), (104, 102, 92)])
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 6, 23) - 0.5))[..., None]
    # dusky streaks between the rays
    streak = paintkit.cell_random(m.cell, 0, 24)
    dusky = (np.abs(m.across - 0.5) < 0.30) * step(0.30, 0.80, streak) * step(0.08, 0.30, m.along)
    colour = mix(colour, (88, 84, 68), 0.42 * dusky)
    rear = edge_of(m, fin.rays[5:-5, 1])
    # the red lies along the hollow edge of the lower lobe and breaks off in steps along the rays
    low, ragged = step(AXIS - 0.20, AXIS - 0.75, m.q), 0.34 * (paintkit.cell_random(m.cell, 1, 25) - 0.5)
    warm = low * step(1.25, 0.75, rear + ragged) * step(0.03, 0.10, m.position)
    colour = mix(colour, (206, 128, 72), 0.62 * warm * step(0.25, 0.55, out))
    red = low * step(0.86, 0.66, rear + ragged) * step(0.07, 0.12, m.position)
    colour = mix(colour, ramp(rear, [0.0, 0.4, 0.8], [(255, 84, 46), (252, 64, 42), (232, 78, 48)]), 0.94 * red)
    colour = rays_of(m, colour, (112, 74, 54), 0.26 * step(0.04, 0.30, m.along), 0.45)
    colour = np.where(((m.ray < 0.026) & ((m.position < 0.17) | (m.position > 0.83)))[..., None], mix(colour, (120, 112, 88), 0.40), colour)
    return mix(colour, (58, 52, 50), 0.80 * step(0.100, 0.050, rear) * (1 - 0.65 * red))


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
    beyond[:LAYOUT["caudal"][1] - 2, int(np.nonzero(skin)[1].max()) - 14:LAYOUT["anal"][0] - 1] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (skin_attrs[..., 4] > FIRST_CAUDAL + 0.80 + 0.18 * tongues))
    for name in ("palate", "tongue"):
        px, py = LAYOUT[name]
        colour[py:py + INSIDE[1], px:px + INSIDE[0]], alpha[py:py + INSIDE[1], px:px + INSIDE[0]] = paint_inside(name), True
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (54, 50, 52), True
    px, py = LAYOUT["teeth"]
    colour[py:py + TOOTH[1], px:px + TOOTH[0]], alpha[py:py + TOOTH[1], px:px + TOOTH[0]] = paint_tooth(), True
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
    idle.track("root", "position", lambda phase: (0, 0.07 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising in open water: two strong beats a second, nearly all of them in the narrow tail.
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
    dart.hold("dorsal_fin_1", "rotation", (-33, 0, 0)).hold("dorsal_fin_1", "position", (0, -0.10, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.4, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -1.49 + 0.55 * max(0.0, -curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 2, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in all_faces(fish)}):
            every = np.concatenate([face.uvs for face in all_faces(fish) if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
