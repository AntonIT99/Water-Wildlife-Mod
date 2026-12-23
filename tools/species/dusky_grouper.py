"""Dusky grouper (Epinephelus marginatus): model, texture and animations.

    python tools/species/dusky_grouper.py            writes the three asset files
    python tools/species/dusky_grouper.py --layout   writes a texture that shows the layout instead

An adult of 80 cm total length at real size: 16 units to the block, so 12.8 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured on two photographs of living
fish taken from the side: head 33 % of the total length, greatest depth 30 %, tail stalk 10 %, dorsal
fin from 31 to 77 %, anal fin from 61 to 73 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "dusky_grouper"
WIDTH, HEIGHT = 1024, 512
DENSITY = 72        # texels per unit: a texel is about 0.9 mm of fish
EYE_DENSITY = 100
LENGTH = 12.8


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (3.30, 3.820, 0.290, 0.980),
    (4.00, 3.950, 0.215, 1.010),
    (4.70, 4.000, 0.200, 1.000),
    (5.40, 3.975, 0.215, 0.965),
    (6.20, 3.865, 0.300, 0.895),
    (7.05, 3.645, 0.455, 0.775),
    (7.85, 3.335, 0.630, 0.635),
    (8.60, 3.015, 0.850, 0.485),
    (9.25, 2.720, 1.020, 0.365),
    (9.80, 2.490, 1.110, 0.275),
    (10.30, 2.420, 1.120, 0.200),
    (10.80, 2.470, 1.060, 0.125),
    (11.30, 2.470, 1.060, 0.125),
])
JOINTS = (7.85, 9.80, 10.80)        # body | rear | tail | caudal fin
AXIS = 1.765                        # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.36, 0.028), (0.68, 0.112), (0.90, 0.250), (1.00, 0.45), (0.97, 0.64), (0.79, 0.825), (0.44, 0.960)]
TAIL_SHAPE = [(0.40, 0.040), (0.72, 0.140), (0.91, 0.290), (1.00, 0.48), (0.96, 0.66), (0.78, 0.825), (0.45, 0.950)]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but
# the profile of the snout on the plane of symmetry: from there the snout and its lip sweep round to
# the sides. On rings 0 to 4 the upper jaw has a crease (4), a rolled lip (5) and the lip's lower edge
# (6); the palate behind it is vaulted. Between points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.450, 0.000, 2.050), (0.410, 0.000, 2.010), (0.380, 0.000, 1.960), (0.365, 0.000, 1.905), (0.380, 0.000, 1.850),
     (0.270, 0.000, 1.760), (0.310, 0.000, 1.620), (0.420, 0.000, 1.640), (0.500, 0.000, 1.660)],
    [(0.560, 0.000, 2.130), (0.550, 0.170, 2.105), (0.530, 0.280, 2.035), (0.510, 0.345, 1.930), (0.520, 0.375, 1.800),
     (0.420, 0.440, 1.690), (0.460, 0.415, 1.530), (0.540, 0.210, 1.600), (0.580, 0.000, 1.640)],
    [(0.850, 0.000, 2.365), (0.850, 0.200, 2.340), (0.845, 0.345, 2.245), (0.820, 0.470, 2.000), (0.790, 0.555, 1.610),
     (0.730, 0.640, 1.460), (0.760, 0.600, 1.285), (0.800, 0.310, 1.450), (0.850, 0.000, 1.520)],
    [(1.060, 0.000, 2.540), (1.060, 0.220, 2.510), (1.040, 0.395, 2.410), (1.020, 0.570, 1.900), (1.060, 0.670, 1.400),
     (1.050, 0.740, 1.235), (1.060, 0.695, 1.065), (1.060, 0.360, 1.300), (1.060, 0.000, 1.390)],
    [(1.640, 0.000, 3.010), (1.640, 0.260, 2.975), (1.640, 0.500, 2.800), (1.640, 0.755, 1.950), (1.620, 0.850, 1.200),
     (1.600, 0.870, 0.930), (1.560, 0.820, 0.745), (1.600, 0.420, 0.960), (1.600, 0.000, 1.040)],
    # behind the corner of the mouth: the last points are the throat
    [(2.000, 0.000, 3.265), (2.000, 0.295, 3.225), (1.990, 0.600, 3.000), (1.980, 0.850, 2.080), (2.020, 0.925, 1.380),
     (1.990, 0.905, 0.930), (1.860, 0.750, 0.640), (1.760, 0.440, 0.560), (1.700, 0.000, 0.550)],
    # edge of the preopercle, then the crease behind it
    [(2.500, 0.000, 3.535), (2.500, 0.340, 3.490), (2.450, 0.700, 3.220), (2.420, 0.930, 2.330), (2.640, 1.020, 1.690),
     (2.760, 1.005, 1.110), (2.600, 0.835, 0.625), (2.400, 0.470, 0.430), (2.300, 0.000, 0.415)],
    [(2.570, 0.000, 3.567), (2.570, 0.345, 3.522), (2.520, 0.710, 3.250), (2.485, 0.928, 2.340), (2.705, 0.972, 1.695),
     (2.825, 0.954, 1.112), (2.660, 0.797, 0.628), (2.450, 0.463, 0.427), (2.340, 0.000, 0.410)],
    # the gill cover: its bulge, then its edge with the blunt point
    [(3.000, 0.000, 3.735), (3.000, 0.360, 3.690), (2.960, 0.755, 3.390), (3.020, 0.985, 2.500), (3.350, 1.065, 1.830),
     (3.330, 1.045, 1.170), (3.050, 0.870, 0.645), (2.680, 0.490, 0.400), (2.480, 0.000, 0.390)],
    [(3.360, 0.000, 3.835), (3.360, 0.370, 3.785), (3.380, 0.790, 3.450), (3.540, 1.010, 2.520), (4.200, 1.070, 1.860),
     (3.900, 1.060, 1.200), (3.420, 0.885, 0.665), (2.930, 0.500, 0.385), (2.660, 0.000, 0.370)],
]
STEP = (0.0, 0.0, 0.012, 0.085, 0.120, 0.115, 0.085, 0.035, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [0.31, 0.46, 0.76, 1.06, 1.56, 1.92], [1.62, 1.53, 1.285, 1.065, 0.745, 0.60])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.008)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.30, 0.46, 0.66, 0.80, 0.84, 0.80, 0.66, 0.46, 0.30)
    return [
        *head,
        shoulder,
        section([4.05, 4.05, 4.08, 4.32, 4.80, 4.62, 4.25, 3.90, 3.80], BODY_SHAPE),
        section([5.25, 5.25, 5.25, 5.30, 5.45, 5.40, 5.25, 5.10, 5.05], BODY_SHAPE),
        section(6.20, BODY_SHAPE),
        section(7.05, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(8.60, BODY_SHAPE),
        section(9.25, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(10.30, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 9, 15, 18, 20
EYE = dict(d=1.330, y=2.265, radius=0.225)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (812, 2), "pectoral": (812, 208), "pelvic": (668, 288), "jaw": (812, 350), "dorsal_1": (2, 350), "dorsal_2": (342, 350),
          "anal": (568, 350), "maxilla": (6, 254), "eye": (4, 4), "mouth": (1012, 370), "gills": (1012, 380)}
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
    # One long dorsal fin in two parts, which share the last spine: eleven stout spines, then the soft lobe.
    bases = np.linspace(4.02, 7.80, SPINES)
    lengths = [0.52, 0.90, 1.12, 1.15, 1.10, 1.05, 1.00, 0.96, 0.93, 0.90, 0.88]
    angles = np.radians(np.linspace(40, 54, SPINES))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(8.68, 3.93), (9.02, 3.97), (9.40, 3.93), (9.82, 3.77), (10.20, 3.48), (10.46, 3.14), (10.55, 2.86), (10.46, 2.66), (10.24, 2.55)], 15)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(7.98, 9.90, 15), soft))]
    # three spines, eight soft rays
    bases = np.concatenate([[7.92, 8.02, 8.14], np.linspace(8.30, 9.42, 8)])
    tips = np.concatenate([[(8.24, 0.44), (8.62, 0.24), (8.98, 0.06)], along_contour([(9.28, -0.09), (9.62, -0.16), (9.94, -0.06), (10.14, 0.18), (10.20, 0.48), (10.12, 0.78), (9.94, 0.97)], 8)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: broad, its edge nearly straight with rounded corners, as in a fish of this size.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.005, 0.35), (LENGTH - 0.025, 0.70), (LENGTH - 0.075, 0.95), (LENGTH - 0.17, 1.14), (LENGTH - 0.31, 1.26), (LENGTH - 0.48, 1.31), (LENGTH - 0.70, 1.27)], 10)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((10.90, AXIS + 0.67 * s), t) for s, t in zip(np.linspace(-1, 1, 19), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is a big round fan.
    tips = along_contour([(1.30, 0.90), (1.62, 0.94), (1.88, 0.80), (2.06, 0.52), (2.12, 0.16), (2.06, -0.22), (1.90, -0.56), (1.64, -0.84), (1.30, -1.00), (0.94, -1.00), (0.68, -0.86)], 17)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.27, -0.27, 17), tips)]
    tips = along_contour([(1.34, 0.36), (1.56, 0.32), (1.66, 0.14), (1.62, -0.08), (1.46, -0.30), (1.18, -0.42), (0.90, -0.40)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.13, -0.13, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 4, 6, 8, 10], embed=0.16),
        "dorsal_2": Fin(dorsal_2, [0, 2, 5, 8, 11, 13, 15], embed=0.16),
        "anal": Fin(anal[::-1], [0, 2, 4, 6, 8, 10], embed=0.16),
        "caudal": Fin(caudal, [0, 2, 4, 9, 14, 16, 18], embed=0.22),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12, 14, 16], embed=0.14),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], embed=0.12),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.930, 0.980, z(4.12)])
PECTORAL_ALONG = unit([0.60, -0.42, 0.72])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.30, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.400, 0.290, z(4.36)])
PELVIC_ALONG = unit([0.34, -0.34, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, 0.66, 0]), PELVIC_ALONG))

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.420, 0.000, 1.560), (0.230, 0.000, 1.680), (0.000, 0.000, 1.510), (0.050, 0.000, 1.330), (0.130, 0.000, 1.200), (0.270, 0.000, 1.090)],
    [(0.480, 0.000, 1.500), (0.340, 0.275, 1.650), (0.150, 0.400, 1.480), (0.220, 0.350, 1.260), (0.330, 0.245, 1.100), (0.440, 0.000, 1.010)],
    [(0.680, 0.000, 1.270), (0.640, 0.470, 1.440), (0.550, 0.610, 1.270), (0.600, 0.545, 1.055), (0.660, 0.365, 0.915), (0.700, 0.000, 0.860)],
    [(1.100, 0.000, 0.980), (1.090, 0.610, 1.085), (1.050, 0.740, 0.940), (1.080, 0.670, 0.790), (1.120, 0.450, 0.700), (1.150, 0.000, 0.670)],
    [(1.600, 0.000, 0.810), (1.570, 0.740, 0.755), (1.560, 0.815, 0.685), (1.560, 0.750, 0.615), (1.580, 0.480, 0.545), (1.600, 0.000, 0.535)],
    [(2.160, 0.000, 0.800), (1.980, 0.740, 0.700), (1.940, 0.755, 0.655), (1.940, 0.710, 0.620), (1.940, 0.420, 0.570), (1.900, 0.000, 0.545)],
]
JAW_PIVOT = np.array([0.0, 0.76, z(1.84)])
GAPE = 30  # degrees of a wide strike

# The maxilla, the broad plate over the corner of the mouth: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.70, 1.690), (0.74, 1.560), 0.015), ((1.16, 1.440), (1.14, 1.180), 0.055), ((1.62, 1.160), (1.50, 0.830), 0.070), ((1.90, 0.880), (1.76, 0.590), 0.060)]


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 7), range(0, 6), sides=(1,)):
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
    model.bone("root", None, (0, 2.0, 0))
    body = model.bone("body", "root", (0, 2.0, z(4.6)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(4.02), z(4.02)))
    model.bone("dorsal_fin_2", "rear", (0, top(7.80), z(7.80)))
    model.bone("anal_fin", "rear", (0, bot(7.92), z(7.92)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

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
        if i < 5 and k >= LIP:          # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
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
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([p[1] for p in JAW_CENTRES[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.3 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.700, 0.860, z(1.32)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.62, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.74, 0.660, z(1.74)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        return np.array([wall(loft, d, y) + out, y, z(d)]), plate_corner + np.array([(d - MAXILLA[0][0][0]), MAXILLA[0][0][1] - y]) * DENSITY, (d, y, 0.0)
    upper = [plate_point(a, out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    sunk = lambda p: (p[0] - (0.12, 0, 0), p[1], p[2])
    plates = [[upper[i], upper[i + 1], lower[i + 1], lower[i]] for i in range(3)]
    edges = [([upper[i], upper[i + 1], sunk(upper[i + 1]), sunk(upper[i])], (0.2, 1, 0)) for i in range(3)]
    edges += [([lower[i], lower[i + 1], sunk(lower[i + 1]), sunk(lower[i])], (0.2, -1, 0)) for i in range(3)]
    edges += [([upper[3], lower[3], sunk(lower[3]), sunk(upper[3])], (0.2, -0.2, 1))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for corners, outward in [(plate, (1, 0, 0)) for plate in plates] + edges:
            body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=np.array(outward) * flip, island="maxilla", attrs=[a for _, _, a in corners], mirrored=side < 0)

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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.020) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.070) for a in angles]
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
                  mouth=5, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",))
    return model, parts


JAW_CENTRES = [(0.0, (ring[1][2] + ring[5][2]) / 2) for ring in JAW]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.08, 0.22, 0.40, 0.56, 0.70, 0.81, 0.90, 1.00],
                 [(70, 50, 44), (82, 58, 50), (102, 70, 57), (114, 78, 63), (126, 85, 67), (142, 94, 68), (180, 118, 76), (216, 148, 86), (230, 168, 102)])
HEAD_TO_THROAT = ([0.00, 0.10, 0.26, 0.42, 0.56, 0.68, 0.80, 1.00],
                  [(70, 50, 44), (82, 58, 50), (106, 72, 60), (130, 86, 66), (152, 96, 66), (186, 112, 72), (222, 144, 78), (236, 166, 88)])
BLOTCH = (212, 208, 160)
BLOTCH_DIM = (168, 156, 114)
DARK = (44, 30, 28)
FIN_DARK = (54, 40, 40)
WHITE = (246, 250, 246)
SCALE = (4.0, 4.0)  # texels: about 110 scales along the flank


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def clouds(d, s, seed, cell, reach, gather):
    """Strength 0..1 of the pale marks: ragged little clouds with flecks around them. `s` is the distance
    from the back along the skin. Every cell of a coarse net may hold a cloud, `reach` in size;
    `gather(d, s)` tells how likely one is. Finer noise frays it and tears holes into it."""
    warp = lambda i: 0.20 * (noise(d * 4.2, s * 4.2, seed + 10 + i) - 0.5)
    px, py = d + warp(0), s + warp(1)
    depth = np.zeros(px.shape)
    ix, iy = np.floor(px / cell), np.floor(py / cell)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            a, b, big, tall, chance = (paintkit.cell_random(cx, cy, seed + i) for i in range(5))
            mx, my = (cx + 0.1 + 0.8 * a) * cell, (cy + 0.1 + 0.8 * b) * cell
            size = reach * (0.45 + 0.75 * big)
            away = np.hypot((px - mx) * (0.9 + 0.7 * tall), (py - my) * 0.85) / size  # drawn out, more often upright than along the fish
            depth = np.maximum(depth, (chance < gather(mx, my)) * np.clip(1 - away, 0, 1))
    fray = 0.60 * noise(d * 7.5, s * 6.5, seed + 20) + 0.40 * noise(d * 15, s * 14, seed + 21)
    return step(0.46, 0.52, 0.62 * np.sqrt(depth) + 1.05 * (fray - 0.42))


def cloud_chance(d, s):
    """How likely a cloud is at a place: in loose upright rows on the trunk, none low on the belly, fewer on the
    forehead, none on jaws and cheek."""
    row = np.cos(2 * np.pi * (d + 0.16 * s + 0.35 * noise(d * 0.8, s * 0.9, 21) - 4.75) / 1.08)
    trunk = np.clip(0.58 + 0.42 * row, 0, 1) * step(3.30, 2.60, s + 0.27 * np.maximum(d - 6.0, 0))
    head = 0.72 * step(0.8, 2.4, d) * step(2.75, 2.0, s + 0.5 * step(2.6, 1.2, d))
    return np.where(d < 3.7, head, trunk) * step(0.02, 0.22, np.where(d < 3.7, s - 0.18, s))


def flecks(at, s, d):
    """Small single flecks, thickest on crown and nape."""
    cell, best = 0.19, np.zeros(at.shape)
    ix, iy = np.floor(at / cell), np.floor(s / cell)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            a, b, big, tall, chance = (paintkit.cell_random(cx, cy, 160 + i) for i in range(5))
            mx, my = (cx + 0.15 + 0.7 * a) * cell, (cy + 0.15 + 0.7 * b) * cell
            likely = np.interp(mx, [0.3, 1.0, 2.8, 4.6, 6.5, 11.0], [0.25, 0.42, 0.50, 0.34, 0.16, 0.10]) * step(2.5, 1.5, my) * step(0.02, 0.12, my) * (0.35 + 1.3 * noise(mx * 1.6, my * 1.6, 170))
            size = 0.030 + 0.050 * big ** 2
            best = np.maximum(best, (chance < likely) * step(1.15, 0.85, np.hypot((at - mx) * (0.8 + 0.6 * tall), (s - my) * (1.3 - 0.6 * tall)) / size))
    return best * step(0.6, 0.9, d)


def blocks(mask, size):
    """A function that gives all texels of a small block the value at its middle, which keeps marks crisp."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    by, bx = np.clip(ys // size * size + size // 2, 0, HEIGHT - 1), np.clip(xs // size * size + size // 2, 0, WIDTH - 1)
    return lambda values: np.where(mask[by, bx], values[by, bx], values)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    block = blocks(mask, 2)
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    bd, bs = block(d), block(arc)
    # on the steep forehead the way along the skin is longer than `d` tells
    marks = np.zeros(mask.shape)
    marks[mask] = clouds((bd + 0.35 * np.minimum(bd - 3.0, 0))[mask], bs[mask], 100, 0.44, np.interp(bd[mask], [1.0, 2.4, 4.0], [0.16, 0.26, 0.33]), cloud_chance)
    marks[mask] = np.maximum(marks[mask], flecks((bd + 0.35 * np.minimum(bd - 3.0, 0))[mask], bs[mask], bd[mask]))
    marks *= bs + 0.12 * (noise(bd * 6, bs * 6, 32) - 0.5) > 0.11 * (d > 3.7)
    marks *= block(t) < 0.84 + 0.10 * (noise(bd * 4, bs * 4, 33) - 0.5)  # throat and belly stay clear

    # Ground, with broad darker clouds between the pale marks and a wavy edge towards the warm belly.
    wave = 0.07 * (noise(d * 1.6, t * 4, 1) - 0.5) + 0.03 * (noise(d * 5, t * 9, 2) - 0.5)
    colour = ramp(np.clip(t + wave * step(0.4, 0.6, t), 0, 1), *BACK_TO_BELLY)
    # the warm colour is strongest at the throat and fades along the belly
    colour = mix(colour, (128, 92, 72), 0.55 * step(5.5, 8.5, d) * step(0.55, 0.75, t))
    cloud = noise(d * 1.5 + 0.4 * t, t * 4.5, 3)
    colour = mix(colour, (62, 42, 38), 0.42 * step(0.48, 0.78, cloud) * step(0.88, 0.70, t))
    colour = mix(colour, (148, 98, 70), 0.24 * step(0.48, 0.22, cloud) * step(0.10, 0.25, t))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.7, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 6.03, 7.0, 8.0],
                        [0.84, 0.92, 0.98, 1.02, 0.97, 1.07, 1.05, 1.11, 1.06, 1.15, 1.10, 1.13, 1.05, 1.0])[..., None]

    # The marks. A darker ring sets them off.
    pale = marks
    chance = paintkit.cell_random(xs // 2, ys // 2, 30)
    near = paintkit.grow(pale > 0.3, 2) & (pale <= 0.3)
    colour *= (1 - 0.10 * near)[..., None]
    colour = mix(colour, np.where((noise(bd * 2.1, bs * 2.1, 31) > 0.46)[..., None], BLOTCH, BLOTCH_DIM), pale * (0.72 + 0.20 * chance))

    # Small rough scales: a darker rim behind each.
    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, ys / SCALE[1] - row
    rim = step(0.40, 0.76, np.hypot(cx - 0.28, (cy - 0.5) * 0.95))
    colour *= (1 + step(0.95, 0.80, t) * (0.035 - 0.095 * rim + 0.07 * (paintkit.cell_random(column, row, 5) - 0.5)))[..., None]
    # lateral line, arched like the back
    line_at = np.interp(d, [3.6, 5.0, 6.5, 8.0, 9.6, 10.9], [0.250, 0.235, 0.260, 0.300, 0.400, 0.480])
    colour *= (1 - 0.13 * (np.abs(t - line_at) * girth < 0.016) * (cx < 0.7) * (d > 3.6))[..., None]

    # A dark line where fins stand on the body.
    colour *= (1 - 0.28 * (arc < 0.045) * (d > 4.0) * (d < 9.95))[..., None]
    colour *= (1 - 0.20 * ((girth - arc) < 0.05) * (d > 7.9) * (d < 9.45))[..., None]
    # the tail darkens into the fin
    colour = mix(colour, FIN_DARK, 0.85 * step(10.6, 11.45, d + 0.25 * (noise(d * 5, t * 12, 8) - 0.5)) * (1 - 0.7 * pale))
    # Shadow under the gill cover, orange skin where the pectoral fin grows, warm shoulder below it.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (222, 144, 56), 0.75 * step(1.0, 0.45, np.hypot((d - 4.16) / 0.42, (y - 0.95) / 0.44)))
    colour = mix(colour, (222, 160, 78), 0.45 * step(1.1, 0.3, behind) * step(5.3, 6.2, k))
    colour *= (1 - 0.52 * step(0.26, 0.02, behind) * step(1.9, 2.8, k) * step(7.8, 7.0, k))[..., None]

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys, block, marks)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.016):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(mask, x, y, d, k, ring, t, xs, ys, block, marks):
    """Chocolate brown that turns warm orange towards jaw and throat, with small pale flecks that run
    together on the nape and the gill cover."""
    bd, by, bx = block(d), block(y), block(x)
    # colour by height above the line of the lower edge of the head, so that the snout is not painted by its own short girth
    low = np.interp(d, [0.3, 1.0, 2.0, 3.0, 4.2], [1.30, 0.85, 0.50, 0.40, 0.25])
    high = np.interp(d, [0.3, 0.85, 1.64, 2.5, 3.4, 4.2], [2.02, 2.36, 3.00, 3.53, 3.84, 3.96])
    fall = np.clip(1 - (y - low) / (high - low), 0, 1)
    fall = np.where(ring < 5, np.maximum(fall - 0.06, 0), 0.5 * fall + 0.5 * t)
    fall = fall + 0.08 * (noise(d * 2.2, y * 2.6, 11) - 0.5)
    head = ramp(np.clip(fall, 0, 1), *HEAD_TO_THROAT)
    head *= (1 + 0.12 * (noise(bd * 7, by * 7 + bx * 5, 12) - 0.5) + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    cloud = noise(d * 1.9, y * 1.9 + x, 14)
    head = mix(head, (64, 42, 40), 0.36 * step(0.50, 0.78, cloud) * step(0.72, 0.50, fall))

    # Relief: the cheek bulges and falls to the preopercle, which has a pale rim and a dark crease behind it.
    behind_edge = ring - PREOPERCLE
    side = step(1.9, 2.5, k)
    cheek = (ring < PREOPERCLE) * side
    head *= (1 + 0.13 * cheek * step(0.85, 0.10, np.hypot(d - 1.95, (y - 1.45) * 0.8)))[..., None]
    head = mix(head, (198, 142, 92), 0.34 * step(2.7, 3.3, k) * step(-0.12, -0.05, behind_edge) * (behind_edge < 0.0) * step(7.6, 6.8, k))
    head *= (1 - 0.50 * step(2.7, 3.3, k) * (behind_edge >= 0) * (behind_edge < 1.10) * step(7.9, 7.2, k))[..., None]
    plate = (ring > PREOPERCLE + 1) * side
    head *= (1 + 0.10 * plate * step(0.62, 0.10, np.hypot(d - 3.35, (y - 1.55) * 0.8)))[..., None]
    # upper edge of the gill cover, its flat spine, and the pale skin along the rear edge
    head *= (1 - 0.34 * plate * line(d, y, [(2.95, 2.54), (3.25, 2.56), (3.52, 2.46), (3.80, 2.20)], 0.022, 0.03))[..., None]
    head = mix(head, (176, 128, 88), 0.40 * plate * line(d, y, [(3.42, 2.00), (3.72, 1.90), (4.05, 1.86)], 0.030, 0.03))
    head *= (1 - 0.28 * plate * line(d, y, [(3.50, 1.84), (3.78, 1.76), (4.02, 1.77)], 0.014, 0.02))[..., None]
    head = mix(head, (206, 140, 78), 0.55 * step(GILL_RING - 0.11, GILL_RING - 0.06, ring) * step(2.7, 3.2, k) * step(7.7, 7.0, k))
    # folds of the gill membrane at the throat
    head *= (1 - 0.16 * step(5.6, 6.2, k) * (ring > PREOPERCLE + 1) * step(0.10, 0.04, np.abs(ring - (GILL_RING - 0.55))))[..., None]

    # Pale flecks: fine on the snout, larger on the nape and the upper gill cover, none on jaws and throat.
    pale = marks
    # the row of flecks that runs from the eye down behind the maxilla
    streak = step(0.052, 0.034, paintkit.polyline_distance(bd, by, [(1.60, 1.98), (1.84, 1.62), (2.02, 1.24), (2.20, 0.82)])[0]) * (noise(bd * 9, by * 9, 45) > 0.50)
    pale = np.maximum(pale, 0.85 * streak)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    pale = pale * (socket > 1.35) * ~((ring < 5) & (k > 3.3))
    head *= (1 - 0.10 * (paintkit.grow(pale > 0.3, 1) & (pale <= 0.3)))[..., None]
    head = mix(head, np.where((noise(bd * 3, by * 3, 46) > 0.45)[..., None], BLOTCH, BLOTCH_DIM), 0.84 * pale)

    # The eye sits in a dark socket under the edge of the skull. Two nostrils with a fleshy rim before it.
    head = mix(head, (56, 36, 34), 0.60 * step(1.42, 1.16, socket) * (k > 1.6))
    for at, size in (((0.965, 2.190), 0.040), ((0.850, 2.110), 0.026)):
        away = np.hypot(d - at[0], y - at[1])
        head = mix(head, (196, 124, 74), 0.70 * (away < size + 0.028) * (k > 1.2))
        head = mix(head, (26, 14, 14), 0.95 * (away < size) * (k > 1.2))

    # The upper jaw: a dark crease, then the thick rolled lip. The dark streak runs above the maxilla.
    jaw = ring < 5
    lip = jaw * (k > 4) * (k <= LIP + 0.01)
    head = mix(head, ramp(k, [4.0, 4.3, 4.8, 5.3, 6.0], [(92, 62, 53), (124, 84, 68), (146, 101, 80), (134, 88, 69), (98, 54, 46)]), 0.88 * lip * step(5.0, 4.4, ring))
    head = mix(head, DARK, 0.62 * jaw * step(0.30, 0.10, np.abs(k - 4.0)) * step(4.6, 3.6, ring))
    away, share = paintkit.polyline_distance(d, y, [(0.68, 1.78), (1.18, 1.52), (1.66, 1.24), (1.94, 0.95)])
    head = mix(head, DARK, 0.66 * step(0.075, 0.018, away / np.interp(share, [0.0, 0.35, 0.8, 1.0], [0.45, 1.0, 1.0, 0.5])) * (k > 2.5))
    head *= (1 - 0.26 * line(d, y, [(1.94, 0.95), (1.93, 0.80), (1.82, 0.58)], 0.016, 0.06) * (k > 2.5))[..., None]
    return head


def paint_jaw(attrs):
    """Reddish brown lip with a sheen on its roll, a dark crease under it, warm orange chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.35, 1.9, 2.4, 2.85, 3.05, 3.5, 4.2, 5.0],
                  [(92, 50, 44), (116, 76, 61), (142, 97, 77), (140, 94, 72), (98, 64, 50), (128, 80, 56), (186, 128, 78), (212, 156, 88), (222, 172, 100)])
    colour *= (1 + 0.12 * (noise(d * 6, k * 2.5 + x * 4, 6) - 0.5))[..., None]
    colour = mix(colour, (128, 82, 62), 0.45 * step(0.8, 0.1, d) * step(2.6, 3.0, k))
    return mix(colour, (142, 92, 62), 0.35 * step(1.2, 1.7, d) * step(4.0, 2.0, k))


def paint_maxilla(attrs):
    """The plate: lighter along its middle, a dark edge above, worn and pale at its blunt end."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.0, 0.14, 0.40, 0.75, 1.0], [(92, 60, 50), (124, 84, 66), (146, 100, 76), (136, 90, 66), (96, 60, 48)])
    colour *= (1 + 0.12 * (noise(d * 6, y * 6, 51) - 0.5))[..., None]
    return mix(colour, (188, 128, 84), 0.35 * step(1.45, 1.80, d))


def paint_eye(attrs):
    """Brown iris, a thin golden ring round the big dark pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(138, 98, 64), (114, 80, 56), (84, 58, 46)])
    colour = np.where((radius < 0.62)[..., None], (222, 172, 84), colour)
    colour = np.where((radius < 0.53)[..., None], (14, 14, 24), colour)
    colour = mix(colour, (36, 40, 66), 0.6 * (radius < 0.52) * step(0.0, -0.45, b))
    colour = np.where((radius > 0.90)[..., None], (48, 30, 28), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.085)[..., None], (240, 242, 238), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.45, thickness=0.0095):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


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


def rounded(m, depth=0.018):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_spines(m, p, q, fin):
    """Eleven stout spines; the membrane between them is deeply cut and tipped with golden orange."""
    colour = ramp(m.along, [0.0, 0.30, 0.52, 0.72, 1.0], [(82, 58, 48), (104, 74, 54), (142, 94, 48), (214, 134, 38), (236, 158, 48)])
    colour *= (1 + 0.16 * (noise(m.position * 30, m.along * 4, 61) - 0.5))[..., None]
    pale = noise(p * 5, q * 5, 62) * step(0.60, 0.35, m.along)
    colour = mix(colour, (176, 160, 112), 0.55 * step(0.60, 0.66, pale))
    thick = np.interp(m.along, [0.0, 1.0], [0.040, 0.014])
    spines = (m.ray < thick) & (m.along <= 1.0)
    spine = ramp(m.along, [0.0, 0.55, 0.85, 1.0], [(120, 86, 64), (166, 116, 70), (232, 164, 74), (246, 206, 130)])
    colour = np.where(spines[..., None], spine, colour)
    colour *= (1 - 0.30 * step(0.14, 0.0, m.along))[..., None]
    # behind each spine a flag of membrane rises almost to its tip and falls away to the next one
    limit = np.interp(m.across, [0.0, 0.16, 0.55, 1.0], [0.97, 0.90, 0.60, 0.64])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, p, q, fin, seed, base, dark, spots=0.0, rim=0.040, front=False):
    """A soft-rayed fin: nearly black towards the edge, which is a narrow white line."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [base, mix(np.array(base, float), dark, 0.6), dark, tuple(0.82 * c for c in dark)])
    colour *= (1 + 0.14 * (noise(m.position * 26, m.along * 5, seed) - 0.5) - 0.24 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (100, 74, 66), 0.36)
    if spots:
        mark = clouds(p, q, seed + 60, 0.36, 0.24, lambda a, b: 0.8 + 0 * a)
        colour = mix(colour, BLOTCH_DIM, 0.75 * mark * step(spots, spots * 0.5, m.along))
    if front:  # the dorsal fin's first soft rays take over the colours of the spiny part
        colour = mix(colour, ramp(m.along, [0.0, 0.5, 0.85, 1.0], [(90, 64, 52), (104, 74, 54), (140, 92, 50), (196, 124, 44)]), 0.85 * step(0.22, 0.05, m.position))
    edge = edge_of(p, q, fin) + (0.2 * step(0.16, 0.06, m.position) if front else 0)
    colour = mix(colour, WHITE, 0.92 * (edge < rim))
    return colour, rounded(m, 0.012)


def paint_pectoral(m, p, q, fin):
    """Dark fan with orange-yellow base; the rays stand out orange near it, and the edge is whitish."""
    colour = ramp(m.along, [0.0, 0.22, 0.48, 0.74, 1.0], [(230, 142, 50), (222, 134, 50), (152, 90, 48), (72, 50, 46), (56, 42, 44)])
    colour *= (1 + 0.12 * (noise(m.position * 22, m.along * 5, 71) - 0.5) - 0.18 * step(0.10, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ramp(m.along, [0.0, 0.4, 0.75, 1.0], [(236, 164, 74), (196, 124, 62), (108, 78, 68), (116, 100, 96)]), 0.52, branch=0.40)
    colour = mix(colour, WHITE, 0.80 * (edge_of(p, q, fin) < 0.036))
    return colour, rounded(m, 0.022)


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin: paint_soft(m, p, q, fin, 81, (92, 64, 52), (58, 43, 42), spots=0.45, front=True),
    "anal": lambda m, p, q, fin: paint_soft(m, p, q, fin, 84, (120, 84, 64), (58, 43, 42), spots=0.30),
    "caudal": lambda m, p, q, fin: paint_soft(m, p, q, fin, 87, (72, 52, 46), (54, 40, 41), spots=0.50, rim=0.046),
    "pectoral": paint_pectoral,
    "pelvic": lambda m, p, q, fin: paint_soft(m, p, q, fin, 90, (170, 112, 62), (56, 42, 42), rim=0.034),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs)), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (112, 44, 40)), ("gills", (62, 28, 26))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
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

    # Hanging in the water before its hole: the big pectorals fan slowly in turn, the hind fins ripple, it breathes.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 1.0, 50), ("tail", 1.8, 100), ("caudal_fin", 3.2, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 2, l + 80), s * (-6 + 15 * animkit.sine(phase, 2, l)), s * 10 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 1, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.06 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: 0.8 stately beats a second. The heavy front stays stiff, the wave grows behind the anal fin's origin.
    swim = animkit.Clip(1.25, 20)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 6.0, 55), ("tail", 9.0, 110), ("caudal_fin", 11.5, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (18 + 3 * animkit.sine(phase, 1, 90 * s)), s * 5))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (6, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.hold("dorsal_fin_1", "scale", (1, 0.90, 1))
    swim.hold("dorsal_fin_1", "rotation", (-1.5, 0, 0))
    clips["swim"] = swim

    # Fleeing: three hard beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.34, 12)
    animkit.yaw_wave(dart, [("body", -3.8, 0), ("rear", 11.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (20, sign * 34, 0))
        dart.hold(f"pelvic_{side}", "rotation", (18, sign * 18, 0))
    # the fin follows the slope of the back: scaled alone it would lift off behind, so it also turns down
    dart.hold("dorsal_fin_1", "scale", (1, 0.50, 1))
    dart.hold("dorsal_fin_1", "rotation", (-9, 0, 0))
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
    flop.track("root", "position", lambda phase: (0, -1.00 + 0.45 * max(0.0, -curl(phase)), 0))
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
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 2, 0.15)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
