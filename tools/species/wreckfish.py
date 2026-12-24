"""Wreckfish (Polyprion americanus): model, texture and animations.

    python tools/species/wreckfish.py            writes the three asset files
    python tools/species/wreckfish.py --layout   writes a texture that shows the layout instead

An adult of 90 cm total length at real size: 16 units to the block, so 14.4 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured on four photographs of whole
adults from the side and one of a head with the mouth shut: head 34 % of the total length, greatest depth
33 %, tail stalk 9.5 %, dorsal fin from 34 to 75 %, anal fin from 66 to 76 %, eye 4.6 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "wreckfish"
WIDTH, HEIGHT = 256, 256
DENSITY = 18        # texels per unit: a texel is about 3.5 mm of fish
EYE_DENSITY = 26
TEXEL = 1 / DENSITY
LENGTH = 14.4


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (3.40, 4.500, 0.700, 1.100),
    (4.90, 4.830, 0.400, 1.235),
    (6.20, 4.960, 0.200, 1.280),
    (7.30, 4.890, 0.225, 1.190),
    (8.20, 4.740, 0.440, 1.040),
    (8.90, 4.550, 0.780, 0.880),
    (9.80, 4.210, 1.310, 0.660),
    (10.95, 3.760, 2.080, 0.420),
    (11.60, 3.630, 2.260, 0.320),
    (12.15, 3.640, 2.260, 0.240),
    (13.00, 3.700, 2.200, 0.150),
])
JOINTS = (8.90, 10.95, 12.15)       # body | rear | tail | caudal fin
AXIS = 2.95                         # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.36, 0.026), (0.71, 0.110), (0.93, 0.290), (1.00, 0.48), (0.95, 0.67), (0.75, 0.845), (0.41, 0.965)]
TAIL_SHAPE = [(0.40, 0.040), (0.72, 0.140), (0.92, 0.310), (1.00, 0.49), (0.95, 0.67), (0.76, 0.835), (0.44, 0.955)]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but
# the profile of the snout on the plane of symmetry: from there the snout and its lip sweep round to
# the sides. On rings 0 to 4 the upper jaw has a crease (4), a rolled lip (5) and the lip's lower edge
# (6); the palate behind it is vaulted. Between points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.620, 0.000, 3.240), (0.550, 0.000, 3.190), (0.500, 0.000, 3.120), (0.470, 0.000, 3.040), (0.470, 0.000, 2.960),
     (0.350, 0.000, 2.860), (0.400, 0.000, 2.730), (0.500, 0.000, 2.780), (0.600, 0.000, 2.800)],
    [(0.780, 0.000, 3.350), (0.770, 0.210, 3.320), (0.740, 0.360, 3.220), (0.710, 0.440, 3.070), (0.710, 0.490, 2.900),
     (0.600, 0.560, 2.780), (0.640, 0.520, 2.640), (0.700, 0.260, 2.730), (0.760, 0.000, 2.780)],
    [(1.150, 0.000, 3.560), (1.150, 0.270, 3.530), (1.130, 0.490, 3.410), (1.090, 0.640, 3.080), (1.060, 0.720, 2.720),
     (1.000, 0.790, 2.570), (1.030, 0.740, 2.430), (1.050, 0.370, 2.570), (1.100, 0.000, 2.650)],
    [(1.620, 0.000, 3.770), (1.620, 0.330, 3.750), (1.600, 0.640, 3.660), (1.580, 0.840, 3.000), (1.580, 0.900, 2.420),
     (1.560, 0.940, 2.270), (1.560, 0.890, 2.140), (1.600, 0.450, 2.330), (1.620, 0.000, 2.400)],
    [(2.400, 0.000, 4.060), (2.400, 0.370, 4.045), (2.400, 0.770, 3.950), (2.380, 1.000, 3.000), (2.200, 1.030, 2.200),
     (2.140, 1.020, 1.970), (2.100, 0.960, 1.820), (2.100, 0.500, 1.980), (2.100, 0.000, 2.040)],
    # behind the corner of the mouth: the last points are the throat
    [(2.820, 0.000, 4.310), (2.820, 0.400, 4.285), (2.800, 0.840, 4.095), (2.780, 1.080, 3.050), (2.740, 1.130, 2.200),
     (2.640, 1.090, 1.780), (2.460, 0.930, 1.500), (2.320, 0.550, 1.410), (2.220, 0.000, 1.400)],
    # edge of the preopercle, then the crease behind it
    [(3.300, 0.000, 4.580), (3.300, 0.430, 4.540), (3.260, 0.900, 4.250), (3.260, 1.140, 3.250), (3.620, 1.225, 2.450),
     (3.660, 1.190, 1.780), (3.320, 1.000, 1.240), (2.980, 0.590, 1.090), (2.820, 0.000, 1.070)],
    [(3.390, 0.000, 4.605), (3.390, 0.435, 4.565), (3.350, 0.905, 4.270), (3.360, 1.110, 3.250), (3.720, 1.165, 2.450),
     (3.750, 1.130, 1.770), (3.400, 0.950, 1.215), (3.050, 0.580, 1.060), (2.880, 0.000, 1.045)],
    # the gill cover: its bulge, then its edge, drawn out into the point where the ridge ends
    [(3.980, 0.000, 4.700), (3.980, 0.455, 4.655), (3.900, 0.940, 4.340), (4.080, 1.190, 3.380), (4.320, 1.270, 2.600),
     (4.200, 1.240, 1.800), (3.800, 1.040, 1.110), (3.380, 0.620, 0.880), (3.180, 0.000, 0.865)],
    [(4.480, 0.000, 4.770), (4.480, 0.475, 4.725), (4.340, 0.970, 4.380), (4.960, 1.215, 3.360), (4.700, 1.285, 2.580),
     (4.420, 1.260, 1.780), (4.020, 1.070, 1.030), (3.600, 0.640, 0.710), (3.400, 0.000, 0.695)],
]
STEP = (0.0, 0.0, 0.020, 0.110, 0.130, 0.130, 0.095, 0.035, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.010)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.97
    end[:, 2] += (0.25, 0.38, 0.54, 0.66, 0.70, 0.66, 0.54, 0.38, 0.25)
    return [
        *head,
        shoulder,
        section([5.00, 5.00, 5.05, 5.45, 5.50, 5.20, 4.85, 4.55, 4.45], BODY_SHAPE),
        section(6.20, BODY_SHAPE),
        section(7.30, BODY_SHAPE),
        section(8.20, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(9.80, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(11.60, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 9, 15, 17, 19
EYE = dict(d=2.000, y=3.480, radius=0.310)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "caudal": (2, 122), "dorsal_1": (52, 122), "dorsal_2": (52, 162), "anal": (106, 162), "pectoral": (152, 122),
          "pelvic": (206, 122), "jaw": (154, 172), "maxilla": (4, 190), "eye": (40, 200), "ridge": (4, 214), "mouth": (70, 210), "gills": (78, 210)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 11


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One long dorsal fin in two parts, which share the last spine: low stout spines, then the high round soft lobe.
    bases = np.linspace(4.95, 8.86, SPINES)
    lengths = [0.45, 0.78, 0.98, 1.02, 0.98, 0.92, 0.85, 0.79, 0.75, 0.74, 0.80]
    angles = np.radians(np.linspace(44, 52, SPINES))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(9.72, 5.44), (10.10, 5.66), (10.52, 5.70), (10.92, 5.56), (11.24, 5.24), (11.40, 4.84), (11.38, 4.44), (11.22, 4.10), (11.05, 3.94)], 12)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(9.05, 10.80, 12), soft))]
    # three spines, nine soft rays
    bases = np.concatenate([[9.42, 9.52, 9.64], np.linspace(9.78, 10.92, 9)])
    tips = np.concatenate([[(9.78, 0.86), (10.10, 0.74), (10.42, 0.64)], along_contour([(10.74, 0.56), (11.12, 0.60), (11.42, 0.82), (11.56, 1.16), (11.54, 1.56), (11.40, 1.88), (11.20, 2.06)], 9)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: broad, its edge nearly straight, the corners hardly rounded.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.01, 0.50), (LENGTH - 0.04, 0.95), (LENGTH - 0.10, 1.32), (LENGTH - 0.20, 1.55), (LENGTH - 0.36, 1.64), (LENGTH - 0.56, 1.60)], 8)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((12.22, AXIS + 0.67 * s), t) for s, t in zip(np.linspace(-1, 1, 15), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(1.78, 0.62), (2.12, 0.58), (2.32, 0.36), (2.36, 0.06), (2.26, -0.26), (2.02, -0.52), (1.66, -0.68), (1.26, -0.70), (0.94, -0.58)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.27, -0.27, 13), tips)]
    tips = along_contour([(1.72, 0.44), (1.96, 0.36), (2.02, 0.12), (1.92, -0.16), (1.66, -0.40), (1.30, -0.50), (1.00, -0.44)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.16, -0.16, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 4, 7, 10], pad=0.05, embed=0.18),
        "dorsal_2": Fin(dorsal_2, [0, 2, 5, 7, 9, 12], pad=0.05, embed=0.18),
        "anal": Fin(anal[::-1], [0, 2, 4, 6, 8, 11], pad=0.05, embed=0.18),
        "caudal": Fin(caudal, [0, 2, 7, 12, 14], pad=0.05, embed=0.24),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12], pad=0.05, embed=0.18),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], pad=0.05, embed=0.16),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([1.030, 2.150, z(5.05)])
PECTORAL_ALONG = unit([0.52, -0.16, 0.84])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.26, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.480, 0.440, z(5.15)])
PELVIC_ALONG = unit([0.32, -0.36, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, 0.66, 0]), PELVIC_ALONG))

# The lower jaw: a trough, reaching well ahead of the snout. Ring 0 is again the profile on the plane of
# symmetry. Points: middle of the floor, upper edge of the lip, its roll, the crease under it, side of the
# chin, middle of the chin.
JAW = [
    [(0.500, 0.000, 2.420), (0.200, 0.000, 2.740), (0.000, 0.000, 2.540), (0.040, 0.000, 2.360), (0.140, 0.000, 2.210), (0.320, 0.000, 2.090)],
    [(0.560, 0.000, 2.340), (0.370, 0.370, 2.730), (0.160, 0.490, 2.510), (0.230, 0.440, 2.290), (0.350, 0.320, 2.090), (0.500, 0.000, 1.990)],
    [(1.000, 0.000, 2.120), (0.960, 0.700, 2.500), (0.880, 0.810, 2.270), (0.940, 0.740, 2.050), (1.020, 0.500, 1.840), (1.060, 0.000, 1.770)],
    [(2.500, 0.000, 1.720), (2.280, 0.890, 1.830), (2.240, 0.960, 1.690), (2.240, 0.900, 1.550), (2.300, 0.560, 1.390), (2.320, 0.000, 1.350)],
]
JAW_PIVOT = np.array([0.0, 1.88, z(2.16)])
GAPE = 30  # degrees of a wide strike

# The maxilla, the very broad plate over the corner of the mouth, cut off square under the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.86, 2.960), (0.88, 2.690), 0.015), ((1.50, 2.830), (1.44, 2.280), 0.065), ((2.16, 2.580), (2.04, 1.900), 0.085)]
# The bony ridge across the upper gill cover: along its crest d, y, how far it stands out, half its height.
RIDGE = [(3.50, 3.500, 0.040, 0.070), (4.06, 3.440, 0.085, 0.115), (4.62, 3.390, 0.085, 0.105), (5.08, 3.340, 0.030, 0.030)]


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 9), range(0, 6), sides=(1,)):
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            tri = np.array([points[a], points[b], points[c]])
            matrix = np.array([tri[:, 2], tri[:, 1], np.ones(3)])
            if abs(np.linalg.det(matrix)) > 1e-9:
                weights = np.linalg.solve(matrix, [z(d), y, 1])
                if weights.min() > -1e-6:
                    best = max(best, float(weights @ tri[:, 0]))
    return best


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 2.6, 0))
    body = model.bone("body", "root", (0, 2.6, z(5.2)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(4.95), z(4.95)))
    model.bone("dorsal_fin_2", "rear", (0, top(8.90), z(8.90)))
    model.bone("anal_fin", "rear", (0, bot(9.42), z(9.42)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.ceil(np.array(LAYOUT["skin"]) - loft.bounds()[0])

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.4 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if k >= LIP and (i < 4 or i == 4 and k > LIP):  # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover; on back and belly there is none
            if STEP[k] + STEP[k + 1] > 0.05:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
            else:
                skin(mesh, points, flat, attrs, side, axis(i, points))
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.08 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.ceil(np.array(LAYOUT["jaw"]) - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0))
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[1][2] + ring[5][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.3 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.780, 2.080, z(1.56)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.72, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.84, 1.780, z(2.10)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    def plate(rows, name, crest=None):
        """A piece of bone standing on the skin of the head: rows of points (d, y, how far out) along it, from its upper to its lower edge."""
        low = np.min([[p[0], -p[1]] for row in rows for p in row], axis=0)
        place = lambda p: (np.array([wall(loft, min(p[0], 4.86), p[1]) + p[2], p[1], z(p[0])]), np.array(LAYOUT[name]) + 1 + (np.array([p[0], -p[1]]) - low) * DENSITY, (p[0], p[1], 0.0))
        grid = [[place(p) for p in row] for row in rows]
        faces = [([a[k], b[k], b[k + 1], a[k + 1]], (1, 0, 0)) for a, b in zip(grid, grid[1:]) for k in range(len(a) - 1)]
        if name == "maxilla":
            sunk = lambda p: (p[0] - (0.14, 0, 0), p[1], p[2])
            for a, b in zip(grid, grid[1:]):
                faces += [([a[0], b[0], sunk(b[0]), sunk(a[0])], (0.2, 1, 0)), ([a[-1], b[-1], sunk(b[-1]), sunk(a[-1])], (0.2, -1, 0))]
            faces.append(([grid[-1][0], grid[-1][-1], sunk(grid[-1][-1]), sunk(grid[-1][0])], (0.2, -0.2, 1)))
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            for corners, outward in faces:
                body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=np.array(outward) * flip, island=name, attrs=[a for _, _, a in corners], mirrored=side < 0)

    plate([[(*upper, out), (*lower, out)] for upper, lower, out in MAXILLA], "maxilla")
    plate([[(d, y + h, 0.005), (d, y, out), (d, y - h, 0.005)] for d, y, out, h in RIDGE], "ridge")

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 2), (4, 2), (4, 3), (3, 3))])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.030) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.095) for a in angles]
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
                  mouth=5, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "ridge"), without=("jaw",), tolerance=0.020)
    # what tells the fish from a grouper has to show from afar too: the real lower jaw, ahead of the snout
    model.far["body"].faces += [face for face in jaw.faces if face.island == "jaw"]
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The flanks get the least light in the game, so the colours are painted lighter than they shall look.

BACK_TO_BELLY = ([0.00, 0.10, 0.24, 0.40, 0.55, 0.68, 0.80, 0.90, 1.00],
                 [(66, 69, 79), (76, 78, 88), (100, 100, 107), (128, 124, 126), (156, 151, 149), (182, 177, 173), (200, 196, 192), (208, 204, 200), (210, 206, 202)])
CROWN_TO_THROAT = ([0.00, 0.14, 0.32, 0.50, 0.66, 0.82, 1.00],
                   [(66, 67, 76), (76, 75, 82), (100, 95, 97), (122, 115, 114), (146, 137, 134), (176, 167, 162), (204, 198, 193)])
DARK = (38, 34, 38)
FIN_DARK = (58, 53, 58)
FIN_RAY = (98, 90, 92)
PALE = (206, 204, 202)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def line(d, y, points, half, soft=0.03):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    # Ground: steel to brown grey, silvery below, the border broken up by broad soft clouds.
    wave = 0.10 * (noise(d * 1.1, t * 4, 1) - 0.5) + 0.05 * (noise(d * 3, t * 9, 2) - 0.5)
    colour = ramp(np.clip(t + wave, 0, 1), *BACK_TO_BELLY)
    cloud = noise(d * 1.0 + 0.8 * t, t * 4.0, 3)
    colour *= (1 + 0.20 * (cloud - 0.5) * step(1.0, 0.7, t))[..., None]
    colour = mix(colour, (128, 106, 92), 0.30 * step(0.50, 0.80, noise(d * 0.8, t * 3, 4)) * step(0.15, 0.35, t) * step(0.80, 0.55, t))
    # silvery clouds where the light catches the scales, dusky ones between them
    sheen = noise(d * 1.3 - 1.2 * t, t * 6.0, 9)
    colour = mix(colour, (208, 206, 206), 0.30 * step(0.55, 0.82, sheen) * step(0.18, 0.36, t))
    colour = mix(colour, (74, 72, 80), 0.26 * step(0.42, 0.18, sheen) * step(0.95, 0.70, t))
    # the hind part is darker all round
    colour = mix(colour, (92, 88, 92), 0.55 * step(8.6, 11.6, d) * step(0.35, 0.65, t))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.7, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 6.03, 7.0, 8.0],
                        [0.88, 0.94, 0.99, 1.02, 0.98, 1.06, 1.05, 1.08, 1.05, 1.11, 1.08, 1.08, 1.04, 1.0])[..., None]
    # Weight: the belly swells behind the pectoral fin, a soft hollow runs above it to the tail.
    colour *= (1 + 0.09 * step(1.0, 0.1, np.hypot((d - 6.7) / 2.3, (t - 0.62) / 0.24)))[..., None]
    colour *= (1 - 0.08 * step(0.10, 0.02, np.abs(t - 0.50)) * step(8.0, 9.6, d))[..., None]

    # Small rough scales: staggered pairs of texels, on the flank many with a silvery glint.
    row = np.floor(ys / 2)
    column = np.floor((xs + 1.5 * (row % 2)) / 3)
    front = (xs + 1.5 * (row % 2)) % 3 < 1.5
    chance = paintkit.cell_random(column, row, 5)
    flank = step(0.10, 0.30, t) * step(1.0, 0.85, t)
    colour *= (1 + (0.026 * np.where(front, 1, -1) + 0.06 * (chance - 0.5)) * (0.5 + 0.5 * flank))[..., None]
    glint = (chance > 0.80) * front * flank * (0.35 + 0.65 * step(0.35, 0.65, noise(d * 1.2, t * 5, 7)))
    colour = mix(colour, (222, 222, 224), 0.17 * glint)

    # lateral line, high and arched like the back, down to the middle of the tail
    line_at = np.interp(d, [4.8, 5.6, 7.0, 8.6, 10.0, 11.4, 12.6], [0.215, 0.190, 0.200, 0.250, 0.340, 0.450, 0.490])
    colour *= (1 - 0.17 * (np.abs(t - line_at) * girth < 0.55 * TEXEL) * (d > 4.8))[..., None]
    # a dark line where fins stand on the body
    colour *= (1 - 0.25 * (arc < 1.2 * TEXEL) * (d > 4.9) * (d < 10.9))[..., None]
    colour *= (1 - 0.25 * ((girth - arc) < 1.2 * TEXEL) * (d > 9.4) * (d < 11.0))[..., None]
    # the tail darkens into the fin
    colour = mix(colour, FIN_DARK, 0.90 * step(11.7, 12.75, d + 0.35 * (noise(d * 5, t * 12, 8) - 0.5)))
    # shadow under the gill cover and round the root of the pectoral fin
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.42 * step(0.42, 0.04, behind) * step(1.9, 2.8, k) * step(7.6, 6.8, k) * (behind > 0))[..., None]
    colour *= (1 - 0.22 * step(0.55, 0.25, np.hypot(d - 5.25, (y - 2.05) * 1.0)) * (behind > 0))[..., None]
    head = mix(paint_head(d, y, k, ring, t, chance, front), colour, step(6.5, 9.0, ring) * step(2.6, 1.6, k))  # no seam across the nape
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(d, y, k, ring, t, chance, front):
    """Dark crown, scaly grey cheeks, bones that stand out: preopercle, gill cover, the rims of the skull."""
    low = np.interp(d, [0.3, 1.0, 2.0, 3.0, 4.4], [2.45, 1.95, 1.45, 1.00, 0.60])
    high = np.interp(d, [0.35, 0.8, 1.6, 2.4, 3.3, 4.5], [3.10, 3.36, 3.77, 4.08, 4.50, 4.78])
    fall = np.clip(1 - (y - low) / (high - low), 0, 1)
    fall = np.where(ring < 5, fall, 0.5 * fall + 0.5 * t) + 0.10 * (noise(d * 1.6, y * 1.8, 11) - 0.5)
    head = ramp(np.clip(fall, 0, 1), *CROWN_TO_THROAT)
    head *= (1 + 0.16 * (noise(d * 2.4, y * 2.4, 12) - 0.5) + (0.03 * np.where(front, 1, -1) + 0.07 * (chance - 0.5)) * step(1.0, 2.4, d))[..., None]
    head = mix(head, (124, 104, 94), 0.25 * step(0.45, 0.75, noise(d * 1.1, y * 1.1, 14)) * step(0.2, 0.4, fall) * step(0.9, 0.7, fall))

    # scales run up the cheek and over the gill cover, worn silvery in clouds
    worn = step(0.45, 0.75, noise(d * 1.7, y * 1.7, 16)) * step(1.9, 2.6, k) * step(2.2, 2.8, d)
    head = mix(head, (196, 192, 192), worn * (0.10 + 0.16 * (chance > 0.62) * front))

    behind_edge = ring - PREOPERCLE
    side = step(1.9, 2.5, k)
    # the cheek bulges and falls to the preopercle: a worn pale rim, then the dark crease
    cheek = (ring < PREOPERCLE) * side
    head *= (1 + 0.14 * cheek * step(0.95, 0.10, np.hypot(d - 2.80, (y - 2.55) * 0.75)))[..., None]
    head *= (1 - 0.12 * cheek * line(d, y, [(2.92, 3.30), (3.05, 2.60), (3.00, 2.05), (2.75, 1.70)], 0.04, 0.10))[..., None]
    head = mix(head, (178, 170, 166), 0.42 * step(2.3, 2.9, k) * step(-0.24, -0.10, behind_edge) * (behind_edge < 0) * step(7.4, 6.6, k))
    head *= (1 - 0.40 * step(2.2, 2.9, k) * (0.75 + 0.5 * noise(d * 3, y * 3, 15)) * (behind_edge >= 0) * (behind_edge < 1.12) * step(7.6, 6.8, k))[..., None]
    # gill cover: two planes that meet in the ridge, dark above it, bulging below; its hind edge is pale skin
    plate = (ring > PREOPERCLE + 1) * side
    head *= (1 + 0.12 * plate * step(0.85, 0.10, np.hypot(d - 4.15, (y - 2.45) * 0.75)))[..., None]
    head *= (1 - 0.34 * plate * line(d, y, [(3.55, 3.36), (4.25, 3.26), (4.90, 3.22)], 0.035, 0.07))[..., None]
    head *= (1 - 0.20 * plate * line(d, y, [(3.45, 4.02), (3.95, 4.04), (4.45, 3.90)], 0.03, 0.05))[..., None]
    head = mix(head, (184, 168, 164), 0.55 * step(GILL_RING - 0.24, GILL_RING - 0.12, ring) * step(3.0, 3.6, k) * step(7.6, 6.8, k))
    # folds of the gill membrane at the throat
    head *= (1 - 0.14 * step(5.4, 6.0, k) * (ring > PREOPERCLE + 1) * step(0.18, 0.06, np.abs(ring - (GILL_RING - 0.60))))[..., None]

    # The eye sits in a dark socket under the bony edge of the skull; two nostrils before it.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (56, 52, 58), 0.55 * step(1.48, 1.14, socket) * (k > 1.6))
    head = mix(head, (150, 146, 146), 0.35 * line(d, y, [(1.62, 3.10), (2.00, 2.98), (2.40, 3.12)], 0.03, 0.05) * (k > 2))
    for at in ((1.42, 3.42), (1.24, 3.32)):
        head = mix(head, (26, 22, 26), 0.85 * (np.hypot(d - at[0], y - at[1]) < 0.62 * TEXEL) * (k > 1.2))

    # The upper jaw: a dark crease, then the thick lip. Shadow under and behind the maxilla.
    jaw = (ring < 5) * step(4.45, 4.0, ring)
    lip = jaw * (k > 4) * (k <= LIP + 0.01)
    head = mix(head, ramp(k, [4.0, 4.4, 5.0, 5.5, 6.0], [(74, 68, 72), (116, 108, 110), (146, 138, 138), (126, 116, 116), (84, 72, 74)]), 0.90 * lip)
    head = mix(head, DARK, 0.55 * jaw * step(0.42, 0.14, np.abs(k - 4.0)))
    head = mix(head, DARK, 0.58 * line(d, y, [(0.86, 3.04), (1.50, 2.91), (2.20, 2.66), (2.26, 2.20), (2.12, 1.84)], 0.045, 0.06) * (k > 2.4))
    return head


def paint_jaw(attrs):
    """Grey lip with a sheen on its roll, a dark crease under it, the chin paler."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.4, 2.0, 2.5, 2.9, 3.1, 3.6, 4.3, 5.0],
                  [(94, 84, 86), (124, 116, 117), (150, 143, 143), (134, 126, 126), (90, 82, 85), (112, 104, 105), (142, 134, 132), (166, 158, 153), (176, 168, 163)])
    colour = mix(colour, (84, 80, 88), 0.45 * step(0.9, 0.1, d))  # the tip is the darkest part
    return colour * (1 + 0.14 * (noise(d * 4, k * 2.5 + x * 4, 6) - 0.5))[..., None]


def paint_maxilla(attrs):
    """The plate: lighter along its middle, a dark edge above, worn and pale along its lower and hind rim."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.0, 0.18, 0.45, 0.78, 0.92, 1.0], [(78, 73, 77), (106, 100, 102), (134, 126, 126), (128, 119, 119), (158, 149, 147), (140, 130, 130)])
    colour *= (1 + 0.16 * (noise(d * 4, y * 4, 51) - 0.5))[..., None]
    return mix(colour, (164, 155, 152), 0.45 * step(1.92, 2.08, d + 0.18 * v))


def paint_ridge(attrs):
    """Bare rough bone: a pale broken crest between a grey upper and a dark lower slope."""
    d, y = attrs[..., 0], attrs[..., 1]
    crest = np.interp(d, [p[0] for p in RIDGE], [p[1] for p in RIDGE])
    colour = ramp(y - crest, [-0.10, -0.045, -0.02, 0.03, 0.10], [(66, 60, 65), (88, 81, 84), (146, 138, 137), (130, 123, 123), (100, 95, 99)])
    return colour * (1 + 0.34 * (paintkit.cell_random(np.floor(d / 0.11), np.zeros(d.shape), 55) - 0.5) - 0.20 * step(3.95, 3.62, d))[..., None]


def paint_eye(attrs):
    """Grey brown iris with a thin silvery ring round the big blue-black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(140, 129, 120), (118, 107, 101), (84, 76, 77)])
    colour = np.where((radius < 0.70)[..., None], (198, 190, 172), colour)
    colour = np.where((radius < 0.56)[..., None], (15, 16, 27), colour)
    colour = mix(colour, (44, 54, 84), 0.6 * (radius < 0.54) * step(0.0, -0.4, b))
    colour = np.where((radius > 0.88)[..., None], (44, 39, 43), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.125)[..., None], (236, 240, 242), colour)
    return colour, radius <= EYE_RIM


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def edge_of(p, q, fin):
    """Distance from the free edge of a fin, in model units."""
    return paintkit.polyline_distance(p, q, fin.rays[:, 1])[0]


def paint_spines(m, p, q, fin):
    """Eleven low, stout spines; the dark membrane between them is deeply cut."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(72, 68, 74), (66, 61, 66), (52, 47, 52)])
    colour *= (1 + 0.16 * (noise(m.position * 30, m.along * 4, 61) - 0.5) - 0.20 * step(0.2, 0.0, m.along))[..., None]
    spines = (m.ray < np.interp(m.along, [0.0, 1.0], [0.050, 0.030])) & (m.along <= 1.02) & (m.along > -0.3)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.6, 1.0], [(98, 92, 96), (124, 117, 118), (168, 161, 158)]), colour)
    limit = np.interp(m.across, [0.0, 0.16, 0.55, 1.0], [0.96, 0.88, 0.62, 0.66])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, p, q, fin, seed, base, rim=0.0, root=0.0, front=False, flesh=0.0):
    """A soft-rayed fin, blackish brown with somewhat lighter rays. `rim` is the strength of a thin pale edge,
    `root` how far the scaly skin of the body reaches onto it."""
    colour = ramp(m.along, [0.0, 0.30, 0.70, 1.0], [base, mix(np.array(base, float), FIN_DARK, 0.7), FIN_DARK, (46, 41, 45)])
    colour *= (1 + 0.14 * (noise(m.position * 22, m.along * 5, seed) - 0.5))[..., None]
    if not root:
        colour *= (1 - 0.20 * step(0.16, 0.0, m.along))[..., None]
    rays = (m.ray < 0.55 * TEXEL) & (m.gap > 1.8 * TEXEL)
    colour = mix(colour, FIN_RAY, 0.55 * rays * step(root, root + 0.15, m.along) * step(1.05, 0.75, m.along))
    if flesh:  # the scaly root of the pectoral fin, a rounded pad in the colour of the flank
        pad = step(flesh, flesh - 0.12, m.along + 0.35 * (m.position - 0.5) ** 2 + 0.06 * (noise(p * 6, q * 6, seed + 1) - 0.5))
        colour = mix(colour, (166, 160, 157), 0.85 * pad)
    if front:  # the first soft ray stands beside the last spine and looks like it
        colour = mix(colour, (120, 113, 115), 0.6 * (m.position < 0.03))
    colour = mix(colour, PALE, rim * (edge_of(p, q, fin) < 0.95 * TEXEL))
    return colour, m.inside & (m.along <= 1.0)


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin: paint_soft(m, p, q, fin, 81, (84, 80, 86), rim=0.22, front=True),
    "anal": lambda m, p, q, fin: paint_soft(m, p, q, fin, 84, (108, 102, 104), rim=0.22),
    "caudal": lambda m, p, q, fin: paint_soft(m, p, q, fin, 87, FIN_DARK, rim=0.85, root=0.15),
    "pectoral": lambda m, p, q, fin: paint_soft(m, p, q, fin, 90, (134, 127, 127), rim=0.22, root=0.12, flesh=0.34),
    "pelvic": lambda m, p, q, fin: paint_soft(m, p, q, fin, 93, (112, 105, 106), rim=0.45),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs)), ("ridge", lambda mask, attrs: paint_ridge(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (116, 80, 78)), ("gills", (62, 50, 53))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        inside = True if name == "dorsal_1" else within(p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hanging before its wreck: the pectorals scull slowly in turn, the hind fins ripple, it breathes.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 1.0, 50), ("tail", 1.8, 100), ("caudal_fin", 3.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 2, l + 80), s * (-6 + 14 * animkit.sine(phase, 2, l)), s * 9 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 1, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.06 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at half a length a second: a heavy fish needs hardly more than one slow beat for it.
    # The front stays stiff, the wave grows behind the anal fin's origin.
    swim = animkit.Clip(1.2, 20)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.5, 55), ("tail", 9.0, 110), ("caudal_fin", 11.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 3 * animkit.sine(phase, 1, 90 * s)), s * 5))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (6, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.hold("dorsal_fin_1", "scale", (1, 0.90, 1))
    swim.hold("dorsal_fin_1", "rotation", (-1.0, 0, 0))
    clips["swim"] = swim

    # Fleeing: three hard beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.34, 12)
    animkit.yaw_wave(dart, [("body", -3.8, 0), ("rear", 11.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (6, sign * 12, 0))
        dart.hold(f"pelvic_{side}", "rotation", (18, sign * 16, 0))
    # the fin follows the slope of the back: scaled alone it would lift off behind, so it also turns down
    dart.hold("dorsal_fin_1", "scale", (1, 0.55, 1))
    dart.hold("dorsal_fin_1", "rotation", (-3.5, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.90, 1))
    dart.hold("dorsal_fin_2", "rotation", (-2, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.8, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -1.30 + 0.50 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -14), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 10 * max(0.0, curl(phase))), 0))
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
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 2, 0.15)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
