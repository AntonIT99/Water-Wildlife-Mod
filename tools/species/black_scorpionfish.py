"""Black scorpionfish (Scorpaena porcus): model, texture and animations.

    python tools/species/black_scorpionfish.py            writes the three asset files
    python tools/species/black_scorpionfish.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the ground the fish lies on, which its belly and its paired fins touch. Proportions are measured
on two museum specimens photographed from the side and an engraving of the head from the side and from
above: depth 30 % of the total length, head 36 %, tail stalk 9 %, dorsal fin from 23 to 74 %, anal fin
from 58 to 70 %, eye a quarter of the head. Living fish show how the fins stand and the colours.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "black_scorpionfish"
WIDTH, HEIGHT = 256, 192
DENSITY = 70        # texels per unit: a texel is about 0.9 mm of fish
EYE_DENSITY = 100
LENGTH = 3.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.62, 0.825, 0.000, 0.370),
    (0.96, 0.980, 0.000, 0.370),
    (1.14, 1.000, 0.000, 0.360),
    (1.32, 0.980, 0.012, 0.335),
    (1.62, 0.905, 0.075, 0.265),
    (1.90, 0.825, 0.180, 0.190),
    (2.14, 0.745, 0.270, 0.135),
    (2.38, 0.665, 0.335, 0.092),
    (2.54, 0.640, 0.355, 0.068),
    (2.70, 0.645, 0.350, 0.050),
])
JOINTS = (1.90, 2.38, 2.54)         # body | rear | tail | caudal fin
AXIS = 0.498                        # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.32, 0.022), (0.62, 0.105), (0.87, 0.270), (1.00, 0.48), (0.97, 0.70), (0.76, 0.89), (0.41, 0.985)]
TAIL_SHAPE = [(0.40, 0.040), (0.72, 0.140), (0.92, 0.290), (1.00, 0.48), (0.95, 0.67), (0.76, 0.835), (0.44, 0.955)]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. Point 2 is the bony brow, higher than the hollow between the
# eyes; point 3 is the ridge under the eye. On rings 0 to 2 the upper jaw has a crease (4), a rolled lip (5)
# and the lip's lower edge (6).
HEAD = [
    [(0.160, 0.000, 0.650), (0.110, 0.000, 0.632), (0.078, 0.000, 0.605), (0.062, 0.000, 0.575), (0.070, 0.000, 0.548),
     (0.034, 0.000, 0.522), (0.050, 0.000, 0.475), (0.100, 0.000, 0.480), (0.140, 0.000, 0.490)],
    [(0.200, 0.000, 0.678), (0.195, 0.080, 0.676), (0.175, 0.140, 0.640), (0.150, 0.175, 0.578), (0.150, 0.186, 0.516),
     (0.108, 0.210, 0.486), (0.125, 0.198, 0.430), (0.160, 0.100, 0.455), (0.180, 0.000, 0.470)],
    [(0.300, 0.000, 0.722), (0.300, 0.085, 0.738), (0.292, 0.165, 0.782), (0.282, 0.275, 0.540), (0.272, 0.302, 0.415),
     (0.238, 0.325, 0.362), (0.255, 0.305, 0.300), (0.270, 0.150, 0.360), (0.280, 0.000, 0.385)],
    # behind the corner of the mouth and the eye: the last points are the throat
    [(0.510, 0.000, 0.762), (0.510, 0.092, 0.792), (0.505, 0.182, 0.812), (0.500, 0.326, 0.540), (0.490, 0.350, 0.400),
     (0.465, 0.352, 0.230), (0.430, 0.305, 0.115), (0.415, 0.170, 0.060), (0.400, 0.000, 0.048)],
    # edge of the preopercle
    [(0.740, 0.000, 0.888), (0.740, 0.105, 0.890), (0.735, 0.208, 0.855), (0.750, 0.368, 0.575), (0.780, 0.398, 0.450),
     (0.745, 0.396, 0.260), (0.650, 0.340, 0.085), (0.570, 0.200, 0.015), (0.530, 0.000, 0.010)],
    # the crease behind it
    [(0.760, 0.000, 0.898), (0.760, 0.106, 0.898), (0.752, 0.210, 0.860), (0.768, 0.342, 0.580), (0.800, 0.366, 0.452),
     (0.765, 0.364, 0.262), (0.668, 0.316, 0.088), (0.588, 0.195, 0.014), (0.548, 0.000, 0.009)],
    # the gill cover, whose edge ends in a blunt point
    [(0.960, 0.000, 0.980), (0.960, 0.118, 0.962), (0.960, 0.226, 0.880), (1.020, 0.335, 0.705), (1.150, 0.368, 0.545),
     (1.060, 0.386, 0.300), (0.870, 0.335, 0.090), (0.720, 0.200, 0.003), (0.660, 0.000, 0.000)],
]
STEP = (0.0, 0.0, 0.0, 0.030, 0.042, 0.042, 0.030, 0.010, 0.0)  # how far the gill cover stands out from the shoulder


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
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.003 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.05, 0.08, 0.12, 0.15, 0.16, 0.15, 0.12, 0.08, 0.05)
    return [
        *head,
        shoulder,
        section([1.30, 1.30, 1.30, 1.34, 1.42, 1.36, 1.26, 1.16, 1.12], BODY_SHAPE),
        section([1.60, 1.60, 1.60, 1.63, 1.67, 1.64, 1.58, 1.54, 1.52], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RINGS, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 6, 10, 11, 12
EYE = dict(d=0.395, y=0.668, radius=0.112)
EYE_RIM = 1.18  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 1), "maxilla": (2, 2), "dorsal_1": (1, 104), "dorsal_2": (1, 153), "anal": (100, 158), "caudal": (100, 105),
          "pectoral": (201, 102), "pelvic": (152, 158), "jaw": (206, 38), "eye": (60, 164), "mouth": (88, 166), "gills": (88, 174),
          "tentacle": (200, 1), "thorns": (53, 152), "flap": (226, 1)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 12
PECTORAL_RAYS = 17


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One dorsal fin in two parts, which share the last spine: twelve strong spines, then the soft lobe.
    bases = np.linspace(0.76, 1.90, SPINES)
    lengths = [0.20, 0.34, 0.42, 0.43, 0.41, 0.38, 0.34, 0.30, 0.26, 0.22, 0.19, 0.27]
    angles = np.radians([8, 14, 20, 25, 29, 33, 36, 39, 42, 44, 45, 36])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(2.17, 1.090), (2.30, 1.110), (2.43, 1.075), (2.52, 0.990), (2.56, 0.885), (2.55, 0.790), (2.50, 0.720)], 9)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(1.95, 2.35, 9), soft))]
    # Three spines, five soft rays.
    bases = np.concatenate([[1.86, 1.90, 1.94], np.linspace(1.99, 2.20, 5)])
    tips = np.concatenate([[(1.97, 0.060), (2.09, 0.030), (2.17, 0.030)], along_contour([(2.29, 0.024), (2.39, 0.040), (2.46, 0.090), (2.48, 0.150), (2.46, 0.215)], 5)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: rounded.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.006, 0.09), (LENGTH - 0.028, 0.17), (LENGTH - 0.070, 0.235), (LENGTH - 0.130, 0.275), (LENGTH - 0.210, 0.285), (LENGTH - 0.300, 0.265)], 7)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((2.56, AXIS + 0.135 * s), t) for s, t in zip(np.linspace(-1, 1, 13), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is spread out flat here; `add_pectoral` tells how it stands on the fish.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0, 1], [64, -74]))
    reach = np.interp(share, [0.0, 0.12, 0.28, 0.45, 0.62, 0.80, 1.0], [0.47, 0.58, 0.66, 0.69, 0.66, 0.55, 0.38])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.17, -0.17, PECTORAL_RAYS), turn, reach)]
    tips = along_contour([(0.40, 0.14), (0.47, 0.11), (0.50, 0.03), (0.48, -0.05), (0.42, -0.12), (0.32, -0.16), (0.25, -0.15)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.045, -0.045, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 4, 7, 11], embed=0.05, pad=0.02),
        "dorsal_2": Fin(dorsal_2, [0, 2, 5, 9], embed=0.05, pad=0.02),
        "anal": Fin(anal[::-1], [0, 3, 7], embed=0.05, pad=0.012),
        "caudal": Fin(caudal, [0, 2, 6, 10, 12], embed=0.06, pad=0.02),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12, 16], embed=0.04, pad=0.02),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.04, pad=0.02),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The right pectoral: its base runs down behind the gill cover, its middle ray points `ALONG`, and the
# upper rays lie towards `ACROSS`. Rays that would reach below the ground are laid flat on it.
PECTORAL_ORIGIN = np.array([0.315, 0.245, z(1.190)])
PECTORAL_BASE = unit([0.04, 1.0, 0.16])
PECTORAL_ALONG = unit([0.80, -0.10, 0.58])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 0.66, 0.66]), PECTORAL_ALONG))
GROUND = 0.010
PELVIC_ORIGIN = np.array([0.170, 0.055, z(1.130)])
PELVIC_ALONG = unit([0.42, -0.03, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.95, 0.20, 0]), PELVIC_ALONG))

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its roll, side of the chin, middle of the chin.
JAW = [
    [(0.130, 0.000, 0.420), (0.058, 0.000, 0.486), (0.000, 0.000, 0.432), (0.035, 0.000, 0.355), (0.080, 0.000, 0.300)],
    [(0.150, 0.000, 0.385), (0.105, 0.135, 0.462), (0.048, 0.178, 0.382), (0.090, 0.138, 0.275), (0.120, 0.000, 0.232)],
    [(0.270, 0.000, 0.270), (0.238, 0.268, 0.345), (0.200, 0.306, 0.252), (0.250, 0.220, 0.138), (0.265, 0.000, 0.112)],
    [(0.520, 0.000, 0.130), (0.455, 0.292, 0.165), (0.450, 0.318, 0.105), (0.500, 0.225, 0.028), (0.500, 0.000, 0.012)],
]
JAW_PIVOT = np.array([0.0, 0.190, z(0.450)])
GAPE = 34  # degrees of a wide strike

# The maxilla, the club-shaped plate over the corner of the mouth: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.190, 0.500), (0.170, 0.430), 0.004), ((0.340, 0.350), (0.280, 0.265), 0.020), ((0.460, 0.235), (0.385, 0.155), 0.026)]


def wall(loft, d, y):
    """How far the skin of the head and the flank lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 10), range(0, 7), sides=(1,)):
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


# Small sheets that stand off the skin: feathery tentacles, rows of thorns, flaps of skin. Each is a strip of
# texture, `span` along its foot and `height` out to its tips, both in units.
SHEETS = {"tentacle": (0.30, 0.42), "flap": (0.16, 0.16), "thorns": (0.62, 0.11)}


def add_sheet(mesh, island, foot, tips, start, length, first):
    """Hangs a stretch of a strip along the points `foot`, reaching to `tips`, on both sides of the fish."""
    height = SHEETS[island][1]
    corner = np.array(LAYOUT[island], float) + 1
    foot, tips = np.asarray(foot, float), np.asarray(tips, float)
    way = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(foot, axis=0), axis=1))])
    at = start + length * way / way[-1]
    for i in range(len(foot) - 1):
        corners = [(foot[i], at[i], 0.0), (foot[i + 1], at[i + 1], 0.0), (tips[i + 1], at[i + 1], height), (tips[i], at[i], height)]
        for side in (1, -1):
            points = [p * (side, 1, 1) for p, _, _ in corners]
            normal = np.cross(points[1] - points[0], points[3] - points[0])
            outward = normal if normal[1] > 0 else -normal  # lit from above, as the skin around it
            mesh.add(points, [corner + DENSITY * np.array([a, height - b]) for _, a, b in corners], outward=outward, island=island,
                     attrs=[(a, b) for _, a, b in corners], mirrored=side < 0 or not first)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.48, 0))
    body = model.bone("body", "root", (0, 0.48, z(1.15)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(0.76), z(0.76)))
    model.bone("dorsal_fin_2", "rear", (0, top(1.90), z(1.90)))
    model.bone("anal_fin", "rear", (0, bot(1.88), z(1.88)))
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
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.14 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:  # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if k > 1:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.02 + 0.42 * ring[:, 0].max()
        few = [0, 2, 4, 6, 8]
        sleeve = Loft([((ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach))[few], ring[few]], DENSITY, anchor=1)
        ahead = reach * DENSITY
        for _, k, side, points, _, attrs in sleeve.quads():
            own = [loft.flat[index][few[k + j]] - (ahead * (1 - i), 0) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))]
            skin(mesh, points, own, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - np.min([f[1:].min(axis=0) for f in chin.flat], axis=0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[1][2] + ring[4][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.12 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.285, 0.300, z(0.270)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.240, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.290, 0.170, z(0.430)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        return np.array([wall(loft, d, y) + out, y, z(d)]), plate_corner + np.array([(d - MAXILLA[0][1][0]), MAXILLA[0][0][1] - y]) * DENSITY, (d, y, 0.0)
    upper = [plate_point(a, out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    sunk = lambda p: (p[0] - (0.05, 0, 0), p[1], p[2])
    plates = [([upper[i], upper[i + 1], lower[i + 1], lower[i]], (1, 0, 0)) for i in range(2)]
    plates += [([upper[2], lower[2], sunk(lower[2]), sunk(upper[2])], (0.2, -0.4, 1))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for corners, outward in plates:
            body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=np.array(outward) * flip, island="maxilla", attrs=[a for _, _, a in corners], mirrored=side < 0)

    # Eyes: an eight-sided dome under the brow, looking sideways and a little up.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 2), (3, 2), (3, 3), (2, 3))])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.052) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Tentacles, thorns and flaps of skin. `at` is a place on the side of the fish, sunk a little into the skin.
    at = lambda d, y, sink=0.010: np.array([wall(loft, d, y) - sink, y, z(d)])
    p = lambda d, x, y: np.array([x, y, z(d)])
    span, tall = SHEETS["tentacle"]
    # the tall feather over the eye: two crossed blades, so that it shows from the front as well
    blades = [([p(0.275, 0.172, 0.765), p(0.545, 0.188, 0.785)], [(0.05, 0.37, 0.00), (0.05, 0.37, 0.05)]),
              ([p(0.410, 0.060, 0.775), p(0.410, 0.290, 0.775)], [(0.05, 0.37, 0.03), (0.05, 0.37, 0.03)])]
    for index, (foot, away) in enumerate(blades):
        add_sheet(body, "tentacle", foot, [q + a for q, a in zip(foot, away)], 0.0, span, index == 0)
    # a lower one on the nape
    foot = [p(0.800, 0.150, 0.890), p(0.920, 0.160, 0.930)]
    add_sheet(body, "tentacle", foot, [q + (0.05, 0.17, 0.05) for q in foot], 0.0, span, False)
    ridge = [at(0.340, 0.525), at(0.500, 0.538), at(0.760, 0.572)]
    add_sheet(body, "thorns", ridge, [q + (0.060, 0.030, 0.05) for q in ridge], 0.0, 0.40, True)
    preopercle = [at(0.770, 0.450), at(0.700, 0.180)]
    add_sheet(body, "thorns", preopercle, [q + (0.065, 0.005, 0.085) for q in preopercle], 0.30, 0.30, True)
    opercle = [at(0.90, 0.700), at(1.06, 0.620)]
    add_sheet(body, "thorns", opercle, [q + (0.055, 0.03, 0.075) for q in opercle], 0.0, 0.20, False)
    crown = [p(0.560, 0.135, 0.800), p(0.735, 0.165, 0.865)]
    add_sheet(body, "thorns", crown, [q + (0.02, 0.10, 0.045) for q in crown], 0.20, 0.20, False)
    nostril = [p(0.130, 0.080, 0.630), p(0.215, 0.105, 0.660)]
    add_sheet(body, "flap", nostril, [q + (0.03, 0.10, -0.02) for q in nostril], 0.0, 0.16, True)
    lip_flap = [at(0.200, 0.545), at(0.330, 0.480)]
    add_sheet(body, "flap", lip_flap, [q + (0.055, -0.075, -0.05) for q in lip_flap], 0.0, 0.16, False)
    for d, y in ((1.36, 0.640), (1.68, 0.600)):
        foot = [at(d, y), at(d + 0.11, y - 0.01)]
        add_sheet(body, "flap", foot, [q + (0.055, -0.085, 0.045) for q in foot], 0.0, 0.16, False)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for side in ("right", "left"):
        parts["pelvic"].add_to(model.mesh(f"pelvic_{side}"), PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS, DENSITY, LAYOUT["pelvic"], "pelvic", outward=(0.1, 1, 0),
                               mirror=side == "left", mirrored=side == "left")
        add_pectoral(model.mesh(f"pectoral_{side}"), parts["pectoral"], side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.05, a, 0.070)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal", "tentacle"), without=("jaw",), tolerance=0.026)
    # The heavy lower jaw makes the profile, so it stays, as a wedge of a few faces.
    far = model.far["jaw"]
    for i, j in ((0, 1), (1, 3)):
        for k, m in ((1, 2), (2, 4)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                far.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                        outward=(side * 0.6, -0.6, -0.5), island="jaw", mirrored=True)
    split_well(model.faces())
    for mesh in model.far.values():
        split_well(mesh.faces)
    return model, parts


def split_well(faces):
    """A quad is drawn as two triangles along the diagonal from its first corner. Where that diagonal leaves the
    quad on the texture, foreign texels show, so such a quad starts at its next corner instead."""
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    for face in faces:
        if len(face.uvs) == 4:
            a, b, c, d = face.uvs
            if turn(a, b, c) * turn(a, c, d) < 0 < turn(b, c, d) * turn(b, d, a):
                face.points = face.points[1:] + face.points[:1]
                face.uvs = face.uvs[1:] + face.uvs[:1]
                if face.attrs is not None:
                    face.attrs = list(face.attrs[1:]) + list(face.attrs[:1])


def add_pectoral(mesh, fin, left):
    """The big pectoral stands out from the body like a fan, and where it meets the ground its thick lower rays bend outwards along it."""
    flip = np.array([-1.0 if left else 1.0, 1, 1])

    def place(ray, pq):
        base = fin.rays[ray, 0]
        root = PECTORAL_ORIGIN + base[1] * PECTORAL_BASE
        way = np.asarray(pq) - base
        reach = np.linalg.norm(way)
        inward = np.dot(way, fin.rays[ray, 1] - base) < 0
        angle = np.arctan2(*(fin.rays[ray, 1] - base)[::-1])
        direction = np.cos(angle) * PECTORAL_ALONG + np.sin(angle) * PECTORAL_ACROSS
        lowest = (GROUND - root[1]) / np.linalg.norm(fin.outer[ray] - base)
        if direction[1] < lowest:
            flat = unit(direction * (1, 0, 1))
            direction = flat * np.sqrt(1 - lowest ** 2) + np.array([0, lowest, 0])
        return root + direction * reach * (-1 if inward else 1)

    for a, b in zip(fin.columns, fin.columns[1:]):
        corners = [(a, fin.inner[a]), (b, fin.inner[b]), (b, fin.outer[b]), (a, fin.outer[a])]
        mesh.add([place(ray, pq) * flip for ray, pq in corners], [fin.pixel(pq, DENSITY, LAYOUT["pectoral"]) for _, pq in corners],
                 outward=np.array([0.6, 0.8, -0.2]) * flip, island="pectoral", attrs=[tuple(pq) for _, pq in corners], mirrored=left)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.12, 0.30, 0.48, 0.62, 0.74, 0.84, 0.92, 1.00],
                 [(118, 84, 52), (128, 92, 56), (146, 104, 62), (164, 118, 72), (178, 130, 82), (192, 146, 98), (210, 172, 128), (224, 194, 156), (228, 204, 172)])
OLIVE = (148, 126, 66)
RUST = (168, 96, 56)
DARK = (74, 48, 32)
DARKER = (48, 31, 24)
PALE = (228, 202, 158)
PALE_DIM = (202, 168, 118)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def clouds(a, b, seed, cell, reach, chance, fray=0.6):
    """Strength 0..1 of ragged patches: every cell of a coarse net may hold one, `reach` in size, frayed by finer noise."""
    warp = lambda i: 0.5 * cell * (noise(a / cell * 1.7, b / cell * 1.7, seed + 10 + i) - 0.5)
    px, py = a + warp(0), b + warp(1)
    depth = np.zeros(px.shape)
    ix, iy = np.floor(px / cell), np.floor(py / cell)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            r1, r2, big, tall, luck = (cell_random(cx, cy, seed + i) for i in range(5))
            mx, my = (cx + 0.1 + 0.8 * r1) * cell, (cy + 0.1 + 0.8 * r2) * cell
            away = np.hypot((px - mx) * (0.8 + 0.6 * tall), py - my) / (reach * (0.5 + 0.7 * big))
            likely = chance(mx, my) if callable(chance) else chance
            depth = np.maximum(depth, (luck < likely) * np.clip(1 - away, 0, 1))
    rough = 0.6 * noise(a / reach * 2.6, b / reach * 2.6, seed + 20) + 0.4 * noise(a / reach * 5.5, b / reach * 5.5, seed + 21)
    return step(0.44, 0.52, 0.62 * np.sqrt(depth) + (0.4 + fray) * (rough - 0.40))


def marble(a, b, seed, scale=1.0):
    """Ragged marbling 0..1 around 0.5: noise of three sizes, each turned another way so that no net shows."""
    total = 0.0
    for i, (turn, fine, weight) in enumerate(((0.5, 5.0, 0.50), (1.2, 10.5, 0.32), (2.1, 21.0, 0.18))):
        u, v = a * np.cos(turn) - b * np.sin(turn), a * np.sin(turn) + b * np.cos(turn)
        total = total + weight * noise(u * fine * scale + 40, v * fine * scale + 40, seed + i)
    return 0.5 + 1.35 * (total - 0.5)


def blocks(mask, size):
    """A function that gives all texels of a small block the value at its middle, which keeps marks crisp."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    by, bx = np.clip(ys // size * size + size // 2, 0, HEIGHT - 1), np.clip(xs // size * size + size // 2, 0, WIDTH - 1)
    return lambda values: np.where(mask[by, bx], values[by, bx], values)


def line(d, y, points, half, soft=0.010):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    block = blocks(mask, 2)
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin
    bd, bs, bt = block(d), block(arc), block(t)

    # Ground: brown, olive and rusty in broad drifts, beige on the belly.
    colour = ramp(np.clip(t + 0.10 * (noise(d * 4, t * 4, 1) - 0.5) * step(0.3, 0.6, t), 0, 1), *BACK_TO_BELLY)
    colour = mix(colour, OLIVE, 0.45 * step(0.52, 0.76, noise(bd * 2.6 + 3, bt * 3.4, 2)) * step(0.95, 0.75, t))
    colour = mix(colour, RUST, 0.45 * step(0.54, 0.78, noise(bd * 2.8 + 9, bt * 3.4 + 5, 3)) * step(0.95, 0.75, t))

    # Marbling: broad ragged saddles of dark brown that run down the flank and break up into clouds.
    lean = bd + 0.20 * bs + 0.16 * (noise(bd * 3.0, bs * 3.4, 22) - 0.5)
    saddle = np.max([step(half, half * 0.25, np.abs(lean - at)) for at, half in ((1.05, 0.17), (1.48, 0.20), (1.92, 0.18), (2.32, 0.13))], axis=0)
    behind_head = step(0.86, 1.02, d + 0.25 * (t - 0.2))
    veins = marble(bd, bs, 23)
    broad = step(0.52, 0.57, veins + 0.30 * (saddle - 0.42)) * step(0.94, 0.72, bt) * behind_head
    colour = mix(colour, DARK, 0.70 * broad)
    colour = mix(colour, DARKER, 0.55 * step(0.76, 0.81, veins + 0.30 * (saddle - 0.42)) * broad)

    # Pale blotches between the saddles; tiny flecks of skin upon them.
    blotch, flecks = step(0.57, 0.61, marble(bd + 3, bs, 60, 1.15) - 0.26 * (saddle - 0.35)), np.zeros(mask.shape)
    flecks[mask] = clouds(bd[mask], bs[mask], 84, 0.13, 0.045, 0.45, 0.2)
    colour = mix(colour, np.where((marble(bd, bs, 53, 1.4) > 0.50)[..., None], PALE, PALE_DIM), 0.66 * blotch * (1 - 0.8 * broad) * step(0.94, 0.82, bt))
    colour = mix(colour, PALE_DIM, 0.60 * flecks * broad)

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.7, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 6.03, 7.0, 8.0],
                        [0.92, 0.97, 1.00, 1.05, 1.00, 1.09, 1.07, 1.14, 1.10, 1.17, 1.13, 1.14, 1.05, 1.0])[..., None]

    # Small scales, more felt than seen: only a slightly darker rim.
    row = np.floor(ys / 3)
    rim = (np.floor(xs + 2 * (row % 2)) % 4 == 3) | (ys % 3 == 2)
    colour *= (1 - 0.060 * rim * step(0.95, 0.80, t))[..., None]
    line_at = np.interp(d, [1.05, 1.4, 1.8, 2.2, 2.6], [0.250, 0.265, 0.30, 0.37, 0.48])
    colour = mix(colour, PALE_DIM, 0.40 * (np.abs(t - line_at) * girth < 0.012) * (xs % 5 < 3) * (d > 1.08) * (d < 2.55))

    # A dark line where the dorsal fin stands on the body; the stalk is pale before the first bar of the tail fin.
    colour *= (1 - 0.25 * (arc < 0.022) * (d > 0.74) * (d < 2.38))[..., None]
    stalk = step(2.34, 2.42, bd + 0.22 * (marble(bd, bs, 31, 1.4) - 0.5)) * step(2.60, 2.54, bd)
    colour = mix(colour, (206, 172, 126), 0.70 * stalk * (1 - 0.6 * (marble(bd + 1, bs, 32, 1.9) > 0.56)))
    colour = mix(colour, DARK, 0.88 * step(2.54, 2.58, bd + 0.10 * (marble(bd, y, 33, 1.5) - 0.5)))
    # Shadow under the gill cover, and the fleshy base of the pectoral.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (204, 158, 112), 0.60 * step(1.0, 0.5, np.hypot((d - 1.24) / 0.13, (y - 0.25) / 0.23)))
    colour *= (1 - 0.50 * step(0.30, 0.02, behind) * step(1.9, 2.8, k) * step(7.6, 6.8, k))[..., None]

    head = paint_head(mask, x, y, d, k, ring, t, xs, block)
    on_head = (ring <= GILL_RING) * (1 - step(0.74, 0.94, d) * step(2.9, 2.3, k))  # the nape wears the pattern of the back
    return mix(colour, head, on_head)


def paint_head(mask, x, y, d, k, ring, t, xs, block):
    """Dark mask from the snout through the eye to the cheek, a pale patch over the gill cover, whitish throat."""
    bd, by, bx = block(d), block(y), block(x)
    fall = np.clip(1 - y / np.interp(d, [0.06, 0.4, 0.7, 1.1], [0.66, 0.80, 0.86, 0.96]), 0, 1)
    head = ramp(fall + 0.12 * (noise(d * 6, y * 6, 11) - 0.5), [0.0, 0.16, 0.38, 0.58, 0.74, 0.90, 1.0],
                [(128, 88, 54), (142, 98, 58), (160, 112, 68), (178, 128, 80), (196, 150, 102), (216, 182, 140), (228, 204, 172)])
    head = mix(head, OLIVE, 0.50 * step(0.50, 0.72, noise(bd * 4.4 + 5, by * 4.4, 12)) * step(0.95, 0.75, fall))
    at = bd + 0.6 * bx
    pale = step(0.58, 0.62, marble(at, by + 0.5 * bx, 160, 1.9) + 0.06 * (k < 2.2))
    dark = step(0.51, 0.55, marble(at, by + 0.5 * bx, 141, 1.6) + 0.10 * step(0.7, 0.3, np.abs(bd - 0.36) / 0.10) * (k < 2.2))
    # the pale patch over the gill cover and the nape
    patch = step(1.0, 0.80, np.hypot((bd - 0.88) / 0.21, (by - 0.73) / 0.17) + 1.1 * (marble(at, by, 13) - 0.5)) * (k > 1.2)
    # dark: a ragged stripe from the eye down across the cheek
    stripe = step(0.105, 0.060, np.abs(bd - 0.44 - 0.42 * (0.60 - by)) + 0.09 * (marble(bd, by, 14, 1.4) - 0.5) * 1.6) * step(0.60, 0.54, by) * step(0.16, 0.24, by) * (k > 2.8)
    head = mix(head, DARK, 0.60 * dark * step(0.94, 0.80, fall) * (1 - patch))
    head = mix(head, DARK, 0.58 * stripe)
    head = mix(head, PALE, 0.62 * patch)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, np.where((noise(bd * 7, by * 7, 163) > 0.45)[..., None], PALE, PALE_DIM), 0.66 * pale * (block(socket) > 1.5) * (1 - 0.5 * stripe))

    # Relief: the ridge under the eye with its shadow, the pits between and behind the eyes.
    side = step(1.9, 2.4, k)
    ridge = [(0.30, 0.538), (0.50, 0.545), (0.75, 0.580)]
    head = mix(head, (204, 162, 112), 0.55 * line(d, y, ridge, 0.010, 0.012) * side)
    head *= (1 - 0.32 * line(d, y + 0.040, ridge, 0.012, 0.035) * side * (k > 3))[..., None]
    head *= (1 - 0.34 * step(1.0, 0.3, np.hypot((d - 0.60) / 0.10, x / 0.12)) * (k < 1.7))[..., None]
    head *= (1 - 0.18 * step(1.0, 0.3, np.hypot((d - 0.38) / 0.14, x / 0.10)) * (k < 1.5))[..., None]
    # the free edge of the preopercle: a pale rim, then a deep crease
    edge, low = ring - PREOPERCLE, step(2.8, 3.3, k) * step(7.7, 6.9, k)
    head = mix(head, (208, 166, 118), 0.55 * low * step(-0.17, -0.08, edge) * (edge < 0.0))
    head *= (1 - 0.50 * low * (edge >= 0) * step(1.12, 1.02, edge))[..., None]
    plate = (edge > 1) * side
    # the two spiny ridges of the gill cover
    for path in ([(0.80, 0.745), (0.93, 0.725), (1.04, 0.680)], [(0.80, 0.660), (0.95, 0.600), (1.11, 0.545)]):
        head = mix(head, (224, 188, 140), 0.45 * plate * line(d, y, path, 0.008, 0.010))
        head *= (1 - 0.28 * plate * line(d, y + 0.028, path, 0.008, 0.010))[..., None]
    head = mix(head, (212, 172, 124), 0.55 * step(GILL_RING - 0.13, GILL_RING - 0.06, ring) * step(2.7, 3.2, k) * step(7.7, 7.0, k))

    # The eye sits in a dark socket under the brow, with spokes of brown running from it.
    around = np.arctan2(y - EYE["y"], d - EYE["d"]) / np.pi
    reach = 1.22 + 0.42 * step(0.50, 0.70, noise(around * 7 + 9, 0 * d, 17))
    head = mix(head, DARK, 0.62 * step(reach, reach - 0.12, block(socket)) * (k > 1.9))
    head = mix(head, DARKER, 0.90 * step(0.026, 0.014, np.hypot(d - 0.215, y - 0.625)) * (k > 1.2))  # nostril

    # The upper lip: a dark crease above a thick roll, barred in pale and brown.
    jaw = ring < MOUTH_RINGS
    lip = jaw * (k > 4) * (k <= LIP + 0.01) * step(MOUTH_RINGS, MOUTH_RINGS - 0.5, ring)
    roll = ramp(k, [4.0, 4.35, 4.8, 5.3, 6.0], [(76, 50, 34), (140, 98, 62), (180, 136, 90), (160, 114, 72), (84, 56, 40)])
    roll = mix(roll, lip_bars(xs, k), 0.45 * step(4.2, 4.5, k) * step(5.9, 5.6, k))
    return mix(head, roll, 0.92 * lip)


def lip_bars(xs, k):
    """Short pale and dark bars across the lips."""
    bar = cell_random(np.floor(xs / 3 + 0.4 * k), 0 * xs, 35)
    return np.where((bar > 0.66)[..., None], PALE, np.where((bar < 0.36)[..., None], DARK, (164, 120, 78)))


def paint_jaw(attrs):
    """Barred lip with a sheen on its roll, a dark crease under it, beige chin with brown mottling."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    xs = np.mgrid[0:HEIGHT, 0:WIDTH][1]
    colour = ramp(k, [1.0, 1.3, 1.8, 2.15, 2.35, 2.55, 3.0, 4.0],
                  [(84, 56, 40), (140, 98, 62), (184, 140, 94), (160, 114, 72), (86, 58, 40), (176, 130, 86), (206, 168, 124), (228, 202, 168)])
    colour = mix(colour, lip_bars(xs, k), 0.45 * step(1.2, 1.5, k) * step(2.2, 2.0, k))
    under = step(2.45, 2.6, k)
    colour = mix(colour, DARK, 0.50 * step(0.54, 0.62, noise(d * 10, y * 10 + x * 8, 6)) * under * step(3.9, 3.2, k))
    return mix(colour, PALE, 0.60 * step(0.62, 0.68, noise(d * 13 + 7, y * 13 + x * 13, 7)) * under)


def paint_maxilla(attrs):
    """The plate: lighter along its middle, a dark edge above, paler at its broad end."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    v = np.clip((upper - y) / 0.13, 0, 1)
    colour = ramp(v, [0.0, 0.16, 0.45, 0.8, 1.0], [(84, 56, 38), (150, 104, 64), (186, 138, 90), (164, 116, 74), (100, 68, 46)])
    colour = mix(colour, DARK, 0.62 * step(0.055, 0.035, np.abs(d - 0.345)))
    return mix(colour, PALE, 0.55 * step(0.030, 0.015, np.abs(d - 0.415)) * step(0.1, 0.3, v) * step(1.0, 0.8, v))


def paint_eye(attrs):
    """Golden iris with a bright ring round the pupil, darkened by brown spokes, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(196, 142, 78), (168, 112, 60), (116, 74, 44)])
    colour = mix(colour, (88, 48, 28), 0.70 * (noise((angle / np.pi + 1) * 5, 0 * a, 71) > 0.55) * (radius > 0.72))
    colour = np.where((radius < 0.70)[..., None], (240, 200, 112), colour)
    colour = np.where((radius < 0.56)[..., None], (16, 13, 18), colour)
    colour = mix(colour, (44, 40, 60), 0.6 * (radius < 0.52) * step(0.0, -0.45, b))
    colour = np.where((radius > 0.97)[..., None], (66, 42, 30), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.10)[..., None], (246, 244, 240), colour)
    return colour, radius <= 1.12


def paint_thorns(a, b, span, height):
    """A row of stout thorns leaning backwards on a low ridge."""
    cell = 0.10
    at = (a - 0.45 * b) / cell
    share = at - np.floor(at)
    size = 0.66 + 0.34 * cell_random(np.floor(at), 0 * at, 91)
    up = b / height
    colour = ramp(up, [0.0, 0.35, 0.8, 1.0], [(140, 98, 62), (178, 134, 88), (224, 194, 148), (236, 212, 172)])
    return colour, up <= np.maximum(0.16, size * np.clip(1 - np.abs(share - 0.5) / 0.44, 0, 1))


def paint_tentacle(a, b, span, height):
    """The feather over the eye: a stem with side branches that point upwards and are longest at half height."""
    side = np.where(a > span / 2, 1, 0)
    u, v = np.abs(a - span / 2), b / height
    stem = u < np.interp(v, [0.0, 0.25, 0.8, 1.0], [0.044, 0.030, 0.018, 0.010])
    at = (b - 0.9 * u + 0.030 * side) / 0.066  # the branches of the two sides stand out of step
    row = np.floor(at)
    reach = np.interp(v, [0.0, 0.18, 0.45, 0.70, 1.0], [0.050, 0.070, 0.105, 0.090, 0.020]) * (0.62 + 0.55 * cell_random(row, side, 77))
    branch = (u < reach) & (at - row < 0.62) & (b - 0.9 * u > 0.02)
    colour = ramp(v, [0.0, 0.3, 0.7, 1.0], [(92, 60, 40), (124, 84, 52), (166, 122, 78), (214, 180, 132)])
    colour = mix(colour, PALE, 0.55 * step(0.6, 1.0, u / reach) * step(0.2, 0.5, v))
    colour = mix(colour, DARK, 0.55 * step(0.55, 0.62, noise(v * 7, 0 * v, 93)))
    return colour, (stem | branch) & (v < 0.98)


def paint_flap(a, b, span, height):
    """A single ragged leaf of skin."""
    u, v = a / span - 0.5, b / height
    half = np.interp(v, [0.0, 0.25, 0.65, 1.0], [0.24, 0.18, 0.40, 0.24])
    alpha = (np.abs(u) < half) & ~((np.abs(u - 0.06) < 0.08) & (v > 0.62)) & (v < 1.0 - 0.3 * (u < -0.12))
    return ramp(v, [0.0, 0.4, 1.0], [(128, 90, 58), (166, 126, 84), (204, 168, 122)]), alpha


SHEET_PAINTERS = {"thorns": paint_thorns, "tentacle": paint_tentacle, "flap": paint_flap}


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def spotted(m, rows, seed, chance):
    """Strength 0..1 of dark spots on the rays, in cross rows that are broken and a little out of step."""
    ray = np.floor(m.position * (m.count - 1) + 0.5)
    at = m.along * rows + 0.55 * noise(ray * 0.45, 0 * ray, seed + 1) + 0.35 * (cell_random(ray, 0 * ray, seed + 2) - 0.5)
    row = np.floor(at)
    luck = cell_random(ray, row, seed)
    long = 0.40 + 0.35 * cell_random(ray, row, seed + 3)
    return ((luck < chance) & (at - row < long)) * (0.65 + 0.35 * cell_random(ray, row, seed + 4))


MEMBRANE = (186, 152, 108)
RAY = (218, 186, 140)


def paint_spines(m, p, q, fin):
    """Twelve strong barred spines; the membrane between them is deeply cut, mottled brown with a pale band,
    and carries the dark spot between the eighth and the ninth."""
    number = m.position * (SPINES - 1) + 1  # of the spine, from 1
    colour = ramp(m.along, [0.0, 0.25, 0.45, 0.70, 1.0], [(116, 80, 50), (146, 104, 66), (190, 152, 104), (150, 108, 70), (206, 166, 122)])
    colour = mix(colour, DARK, 0.62 * clouds(p, q, 221, 0.17, 0.10, 0.60, 0.5))
    colour = mix(colour, PALE, 0.55 * clouds(p + 5, q, 210, 0.17, 0.08, 0.50, 0.3))
    thick = np.interp(m.along, [0.0, 0.6, 1.0], [0.017, 0.013, 0.006])
    spines = (m.ray < thick) & (m.along <= 1.0)
    bar = np.sin(2 * np.pi * (m.along * 2.4 + 0.37 * np.round(number)))
    spine = np.where((bar > 0.1)[..., None], (228, 200, 156), np.where((bar < -0.55)[..., None], (92, 60, 40), (176, 134, 90)))
    colour = np.where(spines[..., None], spine, colour)
    spot = np.maximum(np.abs(number - 8.5) / np.interp(m.along, [0.1, 0.4, 0.7], [0.62, 0.90, 0.66]), np.abs(m.along - 0.40) / 0.30)
    colour = mix(colour, (34, 23, 21), 0.92 * step(1.05, 0.95, spot))
    colour *= (1 - 0.25 * step(0.12, 0.0, m.along))[..., None]
    # behind each spine a flag of membrane rises nearly to its tip and falls away steeply towards the next one
    limit = np.interp(m.across, [0.0, 0.18, 0.50, 0.85, 1.0], [0.96, 0.88, 0.56, 0.44, 0.48])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, rows, seed, chance=0.62, membrane=MEMBRANE, notch=0.05):
    """A soft-rayed fin: pale clearish membrane with lighter rays, crossed by broken rows of brown spots."""
    colour = np.broadcast_to(np.array(membrane, float), (*m.along.shape, 3)).copy()
    colour *= (1 - 0.20 * step(0.12, 0.0, m.along) + 0.20 * (noise(m.position * 14, m.along * 5, seed) - 0.5))[..., None]
    # cloudy brown patches, denser towards the root
    colour = mix(colour, (120, 84, 54), 0.55 * step(0.42, 0.56, noise(m.position * 5, m.along * 3.2, seed + 7) + 0.12 * (0.5 - m.along)))
    ray = (m.ray < 0.0075) & m.inside
    colour = mix(colour, RAY, 0.42 * ray)
    colour = mix(colour, DARK, 0.74 * spotted(m, rows, seed + 1, chance))
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across))


def paint_caudal(m, p, q, fin):
    """THE mark of the species: three dark upright bars on a pale fin, the first at its root."""
    colour = np.broadcast_to(np.array((212, 180, 134), float), (*p.shape, 3)).copy()
    ray = (m.ray < 0.0075) & m.inside
    colour = mix(colour, (232, 206, 164), 0.60 * ray)
    colour *= (1 - 0.10 * (~ray))[..., None]
    colour = mix(colour, (150, 108, 70), 0.55 * step(0.56, 0.62, marble(p, q, 95, 1.3)))
    out = p + 0.10 * ((q - AXIS) / 0.28) ** 2 + 0.055 * (marble(p * 0.6, q, 9, 1.3) - 0.5)
    for middle, half in ((2.63, 0.055), (2.865, 0.060), (3.085, 0.052)):
        colour = mix(colour, (70, 44, 30), (0.92 - 0.22 * (marble(p, q, 97, 1.5) > 0.60)) * step(half, half - 0.014, np.abs(out - middle)))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across))


def paint_pectoral(m, p, q, fin):
    """A pale fan of thick rays, crossed by four broken brown bands, the lower rays nearly free at their tips."""
    colour = ramp(m.along, [0.0, 0.2, 0.7, 1.0], [(170, 124, 80), (190, 150, 104), (178, 138, 94), (202, 162, 118)])
    thick = np.interp(m.position, [0.0, 0.5, 0.75, 1.0], [0.0085, 0.009, 0.013, 0.015])
    ray = (m.ray < thick) & m.inside
    colour = mix(colour, (140, 100, 66), 0.45 * ~ray)
    colour = mix(colour, (228, 196, 150), 0.62 * ray)
    colour = mix(colour, (82, 54, 36), 0.76 * spotted(m, 5.2, 330, 0.66) * step(0.08, 0.16, m.along))
    notch = np.interp(m.position, [0.0, 0.55, 0.75, 1.0], [0.05, 0.06, 0.16, 0.24])
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across) ** 0.8)


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin: paint_soft(m, 4.0, 281),
    "anal": lambda m, p, q, fin: paint_soft(m, 3.2, 284),
    "caudal": paint_caudal,
    "pectoral": paint_pectoral,
    "pelvic": lambda m, p, q, fin: paint_soft(m, 4.0, 290, 0.55, (206, 170, 126)),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (168, 112, 96)), ("gills", (58, 36, 28))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in SHEET_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        sheet, solid = painter(attrs[..., 0], attrs[..., 1], *SHEETS[name])
        colour[mask], alpha[mask] = sheet[mask], solid[mask]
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

    # Lying on the bottom, on its belly and its spread fins: only the breath moves the jaw, and one fin twitches.
    idle = animkit.Clip(3.2, 32)
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 1, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 60)))
    clips["idle"] = idle

    # A clumsy hop: the hind body beats not quite twice a second while the big pectorals row.
    swim = animkit.Clip(1.111, 24)
    animkit.yaw_wave(swim, [("body", -3.0, 0), ("rear", 9.0, 55), ("tail", 11.0, 110), ("caudal_fin", 13.0, 170)], 2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (22 + 18 * animkit.sine(phase, 2)), s * (-4 + 14 * animkit.sine(phase, 2, 90))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (-8 + 5 * animkit.sine(phase, 2, 60), s * 12, 0))
    swim.hold("anal_fin", "rotation", (-8, 0, 0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.85, 1))
    swim.hold("dorsal_fin_1", "rotation", (-2, 0, 0))
    swim.track("root", "position", lambda phase: (0, 0.10 + 0.05 * animkit.sine(phase, 2, 40), 0))
    clips["swim"] = swim

    # A sudden burst: six hard beats a second, the spines half laid down, the pectorals pressed to the body.
    dart = animkit.Clip(0.167, 12)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("rear", 14.0, 55), ("tail", 17.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        # the fan stands so far out that turning it back is not enough: it is also folded flat
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 22, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.34, 0.8, 1))
        dart.hold(f"pelvic_{side}", "rotation", (4, sign * 20, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.55, 1))
    dart.hold("dorsal_fin_1", "rotation", (-4, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.85, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.4, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.06 + 0.17 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -16), ("tail", -20), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 12 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))
    flop.hold("pelvic_left", "scale", (0.30, 1, 1))
    flop.hold("pectoral_right", "scale", (0.36, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 22 - 20 * max(0.0, curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
