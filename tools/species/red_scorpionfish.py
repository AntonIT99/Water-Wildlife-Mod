"""Red scorpionfish (Scorpaena scrofa): model, texture and animations.

    python tools/species/red_scorpionfish.py            writes the three asset files
    python tools/species/red_scorpionfish.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the tip of the
lower jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the ground the fish lies on, which its belly and its paired fins touch. Proportions are measured
on one photograph of a living fish and two of mounted ones taken from the side: head 36 % of the total
length, greatest depth 28 %, tail stalk 9 %, dorsal fin from 31 to 75 %, anal fin from 61 to 69 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "red_scorpionfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 82        # texels per unit: a texel is about 0.75 mm of fish
EYE_DENSITY = 125
LENGTH = 4.8


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.00, 1.110, 0.000, 0.560),
    (1.50, 1.275, 0.000, 0.555),
    (1.72, 1.325, 0.000, 0.535),
    (2.10, 1.270, 0.000, 0.475),
    (2.50, 1.150, 0.015, 0.390),
    (2.90, 1.010, 0.100, 0.295),
    (3.28, 0.890, 0.235, 0.210),
    (3.65, 0.795, 0.375, 0.140),
    (3.88, 0.775, 0.415, 0.100),
    (4.10, 0.785, 0.405, 0.075),
])
JOINTS = (2.90, 3.65, 3.88)         # body | rear | tail | caudal fin
AXIS = 0.595                        # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. Widest low down, flat below:
# the fish lies on its belly.
BODY_SHAPE = [(0.33, 0.022), (0.63, 0.105), (0.86, 0.260), (0.985, 0.48), (0.99, 0.71), (0.82, 0.90), (0.46, 0.990)]
TAIL_SHAPE = [(0.40, 0.040), (0.72, 0.140), (0.91, 0.290), (1.00, 0.48), (0.96, 0.66), (0.78, 0.825), (0.45, 0.950)]
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but
# the profile of the snout on the plane of symmetry. On rings 0 to 3 the upper jaw has a crease (4), a
# rolled lip (5) and the lip's lower edge (6); the palate behind it is vaulted. Point 2 is the bony brow, higher
# than the hollow between the eyes; point 3 is the ridge under the eye, from which the cheek slopes outwards.
HEAD = [
    [(0.275, 0.000, 0.965), (0.215, 0.000, 0.950), (0.170, 0.000, 0.925), (0.150, 0.000, 0.895), (0.160, 0.000, 0.865),
     (0.095, 0.000, 0.830), (0.120, 0.000, 0.760), (0.190, 0.000, 0.770), (0.240, 0.000, 0.785)],
    [(0.330, 0.000, 1.005), (0.320, 0.110, 0.995), (0.290, 0.195, 0.940), (0.260, 0.240, 0.870), (0.265, 0.255, 0.790),
     (0.205, 0.290, 0.745), (0.225, 0.275, 0.670), (0.270, 0.140, 0.710), (0.300, 0.000, 0.735)],
    [(0.450, 0.000, 1.030), (0.450, 0.110, 1.020), (0.440, 0.215, 0.945), (0.415, 0.300, 0.810), (0.405, 0.350, 0.660),
     (0.360, 0.390, 0.600), (0.385, 0.368, 0.515), (0.410, 0.190, 0.600), (0.430, 0.000, 0.640)],
    [(0.610, 0.000, 0.985), (0.605, 0.125, 1.005), (0.600, 0.235, 1.045), (0.580, 0.385, 0.775), (0.570, 0.430, 0.530),
     (0.545, 0.455, 0.430), (0.555, 0.430, 0.340), (0.570, 0.220, 0.440), (0.580, 0.000, 0.480)],
    # behind the corner of the mouth, through the middle of the eye: the last points are the throat
    [(0.800, 0.000, 1.020), (0.800, 0.140, 1.070), (0.790, 0.265, 1.225), (0.775, 0.460, 0.790), (0.760, 0.480, 0.560),
     (0.720, 0.485, 0.330), (0.660, 0.420, 0.180), (0.630, 0.240, 0.095), (0.600, 0.000, 0.085)],
    [(1.000, 0.000, 1.075), (1.000, 0.145, 1.110), (0.990, 0.270, 1.190), (0.975, 0.510, 0.790), (0.960, 0.540, 0.570),
     (0.920, 0.540, 0.320), (0.820, 0.460, 0.130), (0.740, 0.270, 0.040), (0.700, 0.000, 0.030)],
    # edge of the preopercle, then the crease behind it
    [(1.200, 0.000, 1.170), (1.200, 0.155, 1.185), (1.190, 0.290, 1.140), (1.190, 0.560, 0.790), (1.200, 0.595, 0.620),
     (1.150, 0.590, 0.360), (1.010, 0.500, 0.125), (0.880, 0.300, 0.018), (0.820, 0.000, 0.012)],
    [(1.225, 0.000, 1.180), (1.225, 0.158, 1.193), (1.215, 0.293, 1.143), (1.220, 0.515, 0.795), (1.230, 0.555, 0.620),
     (1.180, 0.548, 0.362), (1.035, 0.470, 0.130), (0.905, 0.292, 0.018), (0.845, 0.000, 0.010)],
    # the gill cover: its bulge, then its edge with the blunt point
    [(1.400, 0.000, 1.245), (1.400, 0.170, 1.235), (1.390, 0.320, 1.150), (1.390, 0.505, 0.870), (1.430, 0.578, 0.660),
     (1.370, 0.585, 0.380), (1.170, 0.500, 0.125), (0.990, 0.300, 0.008), (0.920, 0.000, 0.004)],
    [(1.560, 0.000, 1.290), (1.560, 0.175, 1.270), (1.545, 0.335, 1.165), (1.560, 0.490, 0.910), (1.735, 0.545, 0.700),
     (1.590, 0.572, 0.390), (1.330, 0.500, 0.120), (1.100, 0.300, 0.003), (1.020, 0.000, 0.000)],
]
STEP = (0.0, 0.0, 0.0, 0.040, 0.055, 0.055, 0.040, 0.012, 0.0)  # how far the gill cover stands out from the shoulder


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
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.004 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.10, 0.15, 0.22, 0.27, 0.28, 0.27, 0.22, 0.15, 0.10)
    return [
        *head,
        shoulder,
        section([1.84, 1.84, 1.85, 1.93, 2.10, 1.98, 1.78, 1.62, 1.56], BODY_SHAPE),
        section([2.32, 2.32, 2.32, 2.36, 2.44, 2.38, 2.28, 2.20, 2.18], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.28, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RINGS, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 6, 9, 13, 15, 16
EYE = dict(d=0.790, y=1.015, radius=0.142)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "pectoral": (415, 2), "caudal": (425, 150), "dorsal_1": (270, 162), "dorsal_2": (2, 174),
          "anal": (176, 174), "pelvic": (104, 174), "jaw": (331, 2), "eye": (372, 106), "maxilla": (2, 2), "mouth": (330, 128), "gills": (340, 128),
          "tentacle": (300, 128), "fringe": (104, 230), "flap": (352, 128), "thorns": (184, 230)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 12
PECTORAL_RAYS = 19


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One dorsal fin in two parts, which share the last spine: twelve strong spines, then the soft lobe.
    bases = np.linspace(1.50, 2.90, SPINES)
    lengths = [0.36, 0.56, 0.68, 0.72, 0.69, 0.63, 0.56, 0.49, 0.42, 0.36, 0.31, 0.42]
    angles = np.radians([10, 16, 21, 26, 30, 34, 37, 40, 43, 45, 46, 34])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(3.24, 1.455), (3.40, 1.490), (3.58, 1.460), (3.74, 1.360), (3.84, 1.215), (3.86, 1.070), (3.81, 0.945), (3.71, 0.860)], 9)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(2.97, 3.58, 9), soft))]
    # Three spines, five soft rays, laid back along the ground.
    bases = np.concatenate([[2.93, 2.98, 3.03], np.linspace(3.09, 3.34, 5)])
    tips = np.concatenate([[(3.10, 0.030), (3.30, 0.020), (3.42, 0.020)], along_contour([(3.60, 0.022), (3.74, 0.030), (3.83, 0.080), (3.87, 0.165), (3.84, 0.250)], 5)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: its edge nearly straight, with rounded corners.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.004, 0.14), (LENGTH - 0.022, 0.27), (LENGTH - 0.070, 0.39), (LENGTH - 0.150, 0.470), (LENGTH - 0.260, 0.500), (LENGTH - 0.400, 0.475)], 8)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((3.90, AXIS + 0.205 * s), t) for s, t in zip(np.linspace(-1, 1, 15), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is spread out flat here; `pectoral_ray` tells how it stands on the fish.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0, 1], [62, -72]))
    reach = np.interp(share, [0.0, 0.12, 0.28, 0.45, 0.62, 0.80, 1.0], [0.72, 0.90, 1.02, 1.05, 0.98, 0.80, 0.52])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.25, -0.25, PECTORAL_RAYS), turn, reach)]
    tips = along_contour([(0.62, 0.20), (0.72, 0.17), (0.77, 0.06), (0.74, -0.06), (0.66, -0.18), (0.50, -0.24), (0.38, -0.23)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.07, -0.07, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 4, 7, 11], embed=0.07),
        "dorsal_2": Fin(dorsal_2, [0, 1, 4, 7, 9], embed=0.07),
        "anal": Fin(anal[::-1], [0, 2, 4, 7], embed=0.07, pad=0.018),
        "caudal": Fin(caudal, [0, 3, 6, 8, 11, 14], embed=0.09),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12, 15, 18], embed=0.05),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The right pectoral: its base runs down behind the gill cover, its middle ray points `ALONG`, and the
# upper rays lie towards `ACROSS`. Rays that would reach below the ground are laid flat on it.
PECTORAL_ORIGIN = np.array([0.470, 0.350, z(1.780)])
PECTORAL_BASE = unit([0.04, 1.0, 0.16])
PECTORAL_ALONG = unit([0.84, -0.12, 0.50])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.10, 0.62, 0.72]), PECTORAL_ALONG))
GROUND = 0.012
PELVIC_ORIGIN = np.array([0.270, 0.080, z(1.760)])
PELVIC_ALONG = unit([0.50, -0.02, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.95, 0.22, 0]), PELVIC_ALONG))

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.220, 0.000, 0.700), (0.115, 0.000, 0.790), (0.000, 0.000, 0.725), (0.030, 0.000, 0.635), (0.075, 0.000, 0.560), (0.140, 0.000, 0.490)],
    [(0.250, 0.000, 0.660), (0.180, 0.180, 0.750), (0.075, 0.255, 0.670), (0.110, 0.232, 0.560), (0.170, 0.170, 0.470), (0.225, 0.000, 0.410)],
    [(0.360, 0.000, 0.520), (0.330, 0.310, 0.600), (0.260, 0.385, 0.525), (0.295, 0.355, 0.405), (0.340, 0.250, 0.315), (0.370, 0.000, 0.275)],
    [(0.540, 0.000, 0.350), (0.500, 0.385, 0.410), (0.450, 0.445, 0.335), (0.480, 0.412, 0.235), (0.515, 0.290, 0.145), (0.540, 0.000, 0.108)],
    [(0.800, 0.000, 0.270), (0.700, 0.400, 0.250), (0.670, 0.422, 0.195), (0.700, 0.390, 0.140), (0.750, 0.260, 0.050), (0.780, 0.000, 0.030)],
]
JAW_PIVOT = np.array([0.0, 0.290, z(0.700)])
GAPE = 36  # degrees of a wide strike

# The maxilla, the club-shaped plate over the corner of the mouth: upper edge, lower edge, how far it stands out.
MAXILLA = [((0.300, 0.790), (0.290, 0.700), 0.006), ((0.500, 0.620), (0.420, 0.500), 0.030), ((0.690, 0.430), (0.570, 0.310), 0.038)]


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 12), range(0, 7), sides=(1,)):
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


# Small sheets that stand off the skin: rows of thorns and fringes of skin. Each is a strip of texture, `span` along its
# foot and `height` out to its tips, both in units.
SHEETS = {"tentacle": (0.30, 0.34), "fringe": (0.90, 0.17), "flap": (0.20, 0.20), "thorns": (0.92, 0.12)}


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
    model.bone("root", None, (0, 0.62, 0))
    body = model.bone("body", "root", (0, 0.62, z(1.75)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.50), z(1.50)))
    model.bone("dorsal_fin_2", "rear", (0, top(2.90), z(2.90)))
    model.bone("anal_fin", "rear", (0, bot(2.93), z(2.93)))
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
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.2 if i == 0 else 0.0)

    # Unrolled, the tip of the snout folds over itself; pull its corners apart.
    loft.flat[0][0] += (-2.2, -15.3)
    loft.flat[0][1] += (0.6, -7.6)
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
        reach = 0.03 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    # Unrolled, the narrow tip folds over itself; pull its corners apart.
    chin.flat[0][4] += (-1.6, 6.9)
    chin.flat[0][5] += (-2.1, 21.2)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[1][2] + ring[5][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.15 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.355, 0.520, z(0.400)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.310, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.395, 0.260, z(0.660)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        return np.array([wall(loft, d, y) + out, y, z(d)]), plate_corner + np.array([(d - MAXILLA[0][1][0]), MAXILLA[0][0][1] - y]) * DENSITY, (d, y, 0.0)
    upper = [plate_point(a, out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    sunk = lambda p: (p[0] - (0.06, 0, 0), p[1], p[2])
    plates = [([upper[i], upper[i + 1], lower[i + 1], lower[i]], (1, 0, 0)) for i in range(2)]
    plates += [([upper[2], lower[2], sunk(lower[2]), sunk(upper[2])], (0.2, -0.4, 1)), ([upper[1], upper[2], sunk(upper[2]), sunk(upper[1])], (0.2, 1, 0))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for corners, outward in plates:
            body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=np.array(outward) * flip, island="maxilla", attrs=[a for _, _, a in corners], mirrored=side < 0)

    # Eyes: an eight-sided dome under the brow, looking sideways and a little up.
    corners = [loft.rings[a][b] for a, b in ((3, 2), (5, 2), (5, 3), (3, 3))]
    centre, normal, _, _ = frame_of(corners)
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.010) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.062) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Thorns and flaps of skin. `at` is a place on the side of the fish, sunk a little into the skin.
    at = lambda d, y, sink=0.012: np.array([wall(loft, d, y) - sink, y, z(d)])
    p = lambda d, x, y: np.array([x, y, z(d)])
    over_eye = [p(0.64, 0.240, 1.070), p(1.00, 0.262, 1.175)]
    add_sheet(body, "thorns", over_eye, [over_eye[0] + (0.03, 0.13, 0.05), over_eye[1] + (0.03, 0.14, 0.05)], 0.0, 0.40, True)
    nape = [p(1.04, 0.180, 1.120), p(1.42, 0.200, 1.215)]
    add_sheet(body, "thorns", nape, [q + (0.04, 0.14, 0.05) for q in nape], 0.0, 0.40, False)
    ridge = [at(0.68, 0.782), at(1.00, 0.790), at(1.20, 0.790)]
    add_sheet(body, "thorns", ridge, [q + (0.085, 0.060, 0.06) for q in ridge], 0.40, 0.52, True)
    preopercle = [at(1.190, 0.610), at(1.110, 0.280)]
    add_sheet(body, "thorns", preopercle, [q + (0.08, 0.02, 0.10) for q in preopercle], 0.52, 0.40, False)
    opercle = [at(1.36, 0.900), at(1.62, 0.850)]
    add_sheet(body, "thorns", opercle, [q + (0.08, 0.06, 0.08) for q in opercle], 0.60, 0.32, False)
    stalk = [p(0.74, 0.305, 1.120), p(0.93, 0.165, 1.110)]  # turned, so that it shows from the front as well
    add_sheet(body, "tentacle", stalk, [stalk[0] + (0.09, 0.32, 0.02), stalk[1] + (0.05, 0.36, 0.07)], 0.0, 0.30, True)
    # the beard: along the lower jaw from its tip to the corner of the mouth, and along the lower edge of the cheek
    beard = [chin.rings[i][3] * 0.55 + chin.rings[i][4] * 0.45 for i in range(4)]
    away = [(0.0, -0.09, -0.13), (0.07, -0.10, -0.09), (0.11, -0.12, -0.03), (0.13, -0.10, 0.00)]
    add_sheet(jaw, "fringe", beard, [q + a for q, a in zip(beard, away)], 0.0, 0.62, True)
    cheek = [at(0.80, 0.170), at(1.08, 0.170)]
    add_sheet(body, "fringe", cheek, [cheek[0] + (0.13, -0.10, 0.02), cheek[1] + (0.13, -0.10, 0.05)], 0.62, 0.28, True)
    cheek = [at(0.74, 0.530), at(1.08, 0.480)]
    add_sheet(body, "fringe", cheek, [q + (0.08, -0.13, 0.05) for q in cheek], 0.30, 0.34, False)
    snout = [at(0.33, 0.800), at(0.60, 0.640)]
    add_sheet(body, "fringe", snout, [q + (0.09, 0.02, -0.12) for q in snout], 0.0, 0.33, False)
    # single flaps: at the nostril, on the lip, on the flank
    nostril = [p(0.33, 0.150, 0.965), p(0.43, 0.170, 0.985)]
    add_sheet(body, "flap", nostril, [q + (0.04, 0.15, 0.00) for q in nostril], 0.0, 0.20, True)
    tuft = [p(1.27, 0.200, 1.180), p(1.41, 0.210, 1.215)]
    add_sheet(body, "flap", tuft, [q + (0.06, 0.18, 0.06) for q in tuft], 0.0, 0.20, False)
    for d, y in ((1.98, 0.800), (2.42, 0.700), (2.74, 0.840)):
        foot = [at(d, y), at(d + 0.17, y - 0.01)]
        add_sheet(body, "flap", foot, [q + (0.08, -0.15, 0.06) for q in foot], 0.0, 0.20, False)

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
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.05, a, 0.085)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal", "tentacle"), without=("jaw",), tolerance=0.024)
    # The heavy lower jaw makes the profile, so it stays, as a wedge of a few faces.
    far = model.far["jaw"]
    for i, j in ((0, 2), (2, 4)):
        for k, m in ((1, 3), (3, 5)):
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

BACK_TO_BELLY = ([0.00, 0.10, 0.28, 0.46, 0.60, 0.72, 0.82, 0.91, 1.00],
                 [(180, 56, 36), (196, 64, 40), (224, 80, 46), (240, 96, 52), (252, 110, 58), (255, 112, 60), (255, 122, 70), (252, 160, 114), (248, 200, 168)])
ORANGE = (252, 134, 56)
DARK = (112, 36, 30)
DARKER = (78, 26, 26)
PALE = (255, 196, 148)
PALE_DIM = (255, 158, 106)
SCALE = (5.5, 5.0)  # texels: about 40 scales along the flank, as in this species


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def clouds(a, b, seed, cell, reach, chance, fray=0.6, upright=1.0):
    """Strength 0..1 of ragged patches: every cell of a coarse net may hold one, `reach` in size, frayed by finer noise."""
    warp = lambda i: 0.5 * cell * (noise(a / cell * 1.7, b / cell * 1.7, seed + 10 + i) - 0.5)
    px, py = a + warp(0), b + warp(1)
    depth = np.zeros(px.shape)
    ix, iy = np.floor(px / cell), np.floor(py / cell)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            r1, r2, big, tall, luck = (paintkit.cell_random(cx, cy, seed + i) for i in range(5))
            mx, my = (cx + 0.1 + 0.8 * r1) * cell, (cy + 0.1 + 0.8 * r2) * cell
            size = reach * (0.5 + 0.7 * big)
            away = np.hypot((px - mx) * upright * (0.8 + 0.6 * tall), (py - my) / upright) / size
            likely = chance(mx, my) if callable(chance) else chance
            depth = np.maximum(depth, (luck < likely) * np.clip(1 - away, 0, 1))
    rough = 0.6 * noise(a / reach * 2.6, b / reach * 2.6, seed + 20) + 0.4 * noise(a / reach * 5.5, b / reach * 5.5, seed + 21)
    return step(0.44, 0.52, 0.62 * np.sqrt(depth) + (0.4 + fray) * (rough - 0.40))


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
    on_head = ring <= GILL_RING

    # Ground: brick red above, orange on the flank, pink on the belly.
    wave = 0.10 * (noise(d * 2.6, t * 4, 1) - 0.5)
    colour = ramp(np.clip(t + wave * step(0.3, 0.6, t), 0, 1), *BACK_TO_BELLY)
    colour = mix(colour, ORANGE, 0.55 * step(0.50, 0.78, noise(d * 1.9 + 3, t * 3.6, 2)) * step(0.02, 0.2, t) * step(0.95, 0.75, t))

    # Marbling: four broad ragged saddles of dark red-brown, joined and broken by smaller clouds.
    saddle = np.cos(2 * np.pi * (bd + 0.22 * bs + 0.30 * (noise(bd * 2.0, bs * 2.4, 22) - 0.5) - 1.98) / 0.62)
    broad = step(0.10, 0.62, saddle + 1.5 * (noise(bd * 3.4, bs * 3.4, 23) - 0.52)) * step(0.92, 0.70, bt) * step(1.15, 1.40, d)
    small = np.zeros(mask.shape)
    small[mask] = clouds(bd[mask], bs[mask], 40, 0.30, 0.20, 0.62)
    cloud = np.clip(0.85 * broad + 0.55 * small * step(0.88, 0.70, bt), 0, 1)
    colour = mix(colour, DARK, 0.62 * cloud)
    colour = mix(colour, DARKER, 0.40 * broad * step(0.55, 0.75, noise(bd * 6, bs * 6, 24)))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.7, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 6.03, 7.0, 8.0],
                        [0.90, 0.95, 0.98, 1.03, 0.98, 1.07, 1.05, 1.12, 1.08, 1.16, 1.12, 1.14, 1.05, 1.0])[..., None]

    # Pale flecks in loose groups, and small dark dots between them.
    flecks, dots = np.zeros(mask.shape), np.zeros(mask.shape)
    gather = lambda a, b: 0.20 + 0.85 * step(0.40, 0.60, noise(a * 1.7, b * 1.9, 52)) * step(0.05, 0.25, b)
    flecks[mask] = clouds(bd[mask], bs[mask], 60, 0.170, 0.115, gather, 0.25)
    dots[mask] = clouds(bd[mask], bs[mask], 80, 0.130, 0.055, 0.50, 0.2)
    body_flecks = flecks * step(0.95, 0.88, bt)
    colour = mix(colour, DARKER, 0.52 * dots * (1 - body_flecks) * step(0.86, 0.74, bt))
    colour = mix(colour, np.where((noise(bd * 4, bs * 4, 53) > 0.45 + 0.25 * step(0.25, 0.45, bt))[..., None], PALE, PALE_DIM), 0.76 * body_flecks)

    # Large scales, a darker rim behind each.
    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx, cy = along - column, ys / SCALE[1] - row
    rim = step(0.42, 0.74, np.hypot(cx - 0.24, (cy - 0.5) * 0.95))
    colour *= (1 + step(0.96, 0.84, t) * (0.045 - 0.135 * rim + 0.07 * (paintkit.cell_random(column, row, 5) - 0.5)))[..., None]
    line_at = np.interp(d, [1.6, 2.1, 2.6, 3.2, 3.9], [0.255, 0.265, 0.30, 0.37, 0.48])
    colour = mix(colour, PALE_DIM, 0.45 * (np.abs(t - line_at) * girth < 0.014) * (cx < 0.55) * (d > 1.62) * (d < 3.9))

    # A dark line where fins stand on the body; the tail takes over the colours of its fin.
    colour *= (1 - 0.25 * (arc < 0.030) * (d > 1.45) * (d < 3.62))[..., None]
    colour = mix(colour, (190, 74, 46), 0.75 * step(3.86, 4.12, d + 0.10 * (noise(d * 9, t * 12, 8) - 0.5)))
    # Shadow under the gill cover, and the fleshy base of the pectoral.
    behind = ring - (GILL_RING + 1)
    base = step(1.0, 0.5, np.hypot((d - 1.86) / 0.20, (y - 0.36) / 0.34))
    colour = mix(colour, (240, 156, 108), 0.60 * base)
    colour *= (1 - 0.50 * step(0.30, 0.02, behind) * step(1.9, 2.8, k) * step(7.6, 6.8, k))[..., None]

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys, block)
    # the nape already wears the pattern of the back
    return mix(colour, head, on_head * (1 - step(1.18, 1.46, d) * step(2.95, 2.4, k)))


def paint_head(mask, x, y, d, k, ring, t, xs, ys, block):
    """Red with orange cheeks, dark round the eye and in the hollows, and a filigree of pale skin over cheek and jaws."""
    bd, by, bx = block(d), block(y), block(x)
    fall = np.clip(1 - y / np.interp(d, [0.1, 0.6, 1.0, 1.7], [1.00, 1.10, 1.15, 1.30]), 0, 1)
    head = ramp(fall + 0.10 * (noise(d * 4, y * 4, 11) - 0.5), [0.0, 0.14, 0.34, 0.55, 0.74, 0.90, 1.0],
                [(188, 60, 38), (208, 72, 42), (238, 94, 48), (252, 112, 56), (255, 118, 56), (255, 134, 72), (250, 180, 134)])
    head = mix(head, ORANGE, 0.60 * step(0.48, 0.74, noise(bd * 3.2 + 5, by * 3.2, 12)))
    dark = np.zeros(mask.shape)
    dark[mask] = clouds((bd + 0.5 * bx)[mask], by[mask], 140, 0.27, 0.19, 0.62)
    head = mix(head, (134, 40, 30), 0.50 * dark * step(0.94, 0.80, fall))

    # Relief. The ridge under the eye throws a shadow on the cheek; the pit behind the eyes is dark.
    side = step(1.9, 2.4, k)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (244, 142, 86), 0.50 * line(d, y, [(0.60, 0.785), (0.80, 0.802), (1.00, 0.802), (1.19, 0.802)], 0.012, 0.02) * side * step(0.35, 0.6, noise(d * 8, 0 * d, 16)))
    head *= (1 - 0.30 * line(d, y, [(0.58, 0.720), (0.80, 0.755), (1.00, 0.750), (1.17, 0.745)], 0.012, 0.07) * side * (0.5 + 0.8 * noise(d * 9, 0 * d, 15)) * (k > 3))[..., None]
    head *= (1 - 0.34 * step(1.0, 0.3, np.hypot((d - 1.12) / 0.13, x / 0.17)) * (k < 1.6))[..., None]
    head *= (1 - 0.20 * step(1.0, 0.3, np.hypot((d - 0.78) / 0.20, x / 0.14)) * (k < 1.4))[..., None]
    behind_edge = ring - PREOPERCLE
    low = step(2.8, 3.4, k)
    head = mix(head, (246, 160, 108), 0.45 * low * step(-0.20, -0.08, behind_edge) * (behind_edge < 0.0) * step(7.6, 6.8, k))
    head *= (1 - 0.50 * low * (behind_edge >= 0) * (behind_edge < 1.10) * step(7.8, 7.0, k))[..., None]
    plate = (ring > PREOPERCLE + 1) * side
    # the two spiny ridges of the gill cover
    for path in ([(1.27, 0.930), (1.45, 0.905), (1.62, 0.850)], [(1.27, 0.850), (1.45, 0.770), (1.64, 0.690)]):
        head = mix(head, (246, 156, 104), 0.45 * plate * line(d, y, path, 0.012, 0.014))
        head *= (1 - 0.30 * plate * line(d, y + 0.035, path, 0.010, 0.014))[..., None]
    head = mix(head, (244, 168, 122), 0.55 * step(GILL_RING - 0.16, GILL_RING - 0.08, ring) * step(2.7, 3.2, k) * step(7.7, 7.0, k))
    head *= (1 - 0.16 * step(5.6, 6.2, k) * (ring > PREOPERCLE + 1) * step(0.14, 0.05, np.abs(ring - (GILL_RING - 0.55))))[..., None]

    # Pale skin in crinkled clusters: over the cheek and round the mouth, some on the crown.
    pale = np.zeros(mask.shape)
    gather = lambda a, b: 0.12 + 0.34 * step(0.40, 0.62, noise(a * 2.6, b * 2.6, 164))
    # crinkled threads, and a few solid flecks between them
    at = bd + 0.4 * bx
    thread = step(0.075, 0.050, np.abs(0.5 * (noise(at * 6.0 + by * 3.6, by * 6.0 - at * 3.6, 161) + noise(at * 5.4 - by * 4.4, by * 5.4 + at * 4.4, 165)) - 0.5)) * step(0.46, 0.54, noise(at * 3.0 + 4, by * 3.0, 162)) * step(1.12, 0.95, by) * step(0.35, 0.55, d)
    pale[mask] = np.maximum(thread, clouds(at, by, 160, 0.17, 0.09, gather, 0.25))[mask]
    pale *= socket > 1.5
    # warmer low on the cheek: the light on a flank is dim and turns a pale colour grey
    skin_tone = mix(np.where((noise(bd * 5, by * 5, 163) > 0.45)[..., None], PALE, PALE_DIM), (255, 164, 100), 0.75 * step(0.95, 0.70, y))
    head = mix(head, skin_tone, 0.74 * pale * (1 - 0.6 * (behind_edge >= 0) * (behind_edge < 1.1) * low))

    # The eye sits in a dark socket under the brow, with spokes of red running from it.
    around = np.arctan2(y - EYE["y"], d - EYE["d"]) / np.pi
    reach = 1.20 + 0.42 * step(0.50, 0.70, noise(around * 7 + 9, 0 * d, 17))
    head = mix(head, (132, 38, 30), 0.52 * step(reach, reach - 0.12, block(socket)) * (k > 1.9))
    # nostril
    head = mix(head, (52, 16, 16), 0.90 * step(0.034, 0.022, np.hypot(d - 0.470, y - 0.905)) * (k > 1.2))

    # The upper lip: a dark crease above a thick roll, barred in pale and brown.
    jaw = ring < MOUTH_RINGS
    lip = jaw * (k > 4) * (k <= LIP + 0.01) * step(MOUTH_RINGS, MOUTH_RINGS - 0.6, ring)
    roll = ramp(k, [4.0, 4.3, 4.8, 5.3, 6.0], [(112, 36, 30), (168, 62, 42), (200, 90, 60), (182, 72, 48), (104, 34, 30)])
    roll = mix(roll, lip_bars(xs, k), 0.42 * step(4.2, 4.5, k) * step(5.9, 5.6, k))
    head = mix(head, roll, 0.92 * lip)
    return mix(head, DARKER, 0.60 * jaw * step(0.30, 0.10, np.abs(k - 4.0)) * step(MOUTH_RINGS, MOUTH_RINGS - 0.8, ring))


def lip_bars(xs, k):
    """Short pale and dark bars across the lips."""
    bar = paintkit.cell_random(np.floor(xs / 3 + 0.4 * k), 0 * xs, 33)
    return np.where((bar > 0.68)[..., None], (244, 168, 128), np.where((bar < 0.34)[..., None], DARK, (190, 80, 52)))


def paint_jaw(attrs):
    """Barred lip with a sheen on its roll, a dark crease under it, orange chin with pale skin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(k, [1.0, 1.35, 1.9, 2.4, 2.85, 3.05, 3.5, 4.2, 5.0],
                  [(108, 36, 30), (160, 58, 40), (190, 84, 56), (178, 70, 46), (112, 36, 30), (176, 64, 42), (220, 110, 70), (234, 148, 106), (242, 180, 146)])
    colour = mix(colour, lip_bars(xs, k), 0.42 * step(1.3, 1.6, k) * step(2.8, 2.5, k))
    under = step(3.0, 3.2, k) * step(0.9, 1.4, ring)  # plain right at the tip, where the texture is drawn together
    colour = mix(colour, DARK, 0.42 * step(0.50, 0.60, noise(d * 7, y * 7 + x * 6, 6)) * under)
    return mix(colour, PALE, 0.70 * step(0.58, 0.64, noise(d * 10 + 7, y * 10 + x * 10, 7)) * under)


def paint_maxilla(attrs):
    """The plate: lighter along its middle, a dark edge above, paler at its broad end."""
    d, y = attrs[..., 0], attrs[..., 1]
    along = np.clip((d - y + 0.49) / 0.75, 0, 1)
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    v = np.clip((upper - y) / 0.17, 0, 1)
    colour = ramp(v, [0.0, 0.16, 0.45, 0.8, 1.0], [(138, 46, 34), (206, 84, 50), (232, 122, 74), (214, 96, 58), (150, 52, 38)])
    colour = mix(colour, DARK, 0.50 * step(0.54, 0.64, noise(d * 9, y * 9, 51)))
    return mix(colour, PALE, 0.65 * step(0.58, 0.66, noise(d * 14, y * 14, 52)) * step(0.1, 0.4, along))


def paint_eye(attrs):
    """Red-orange iris with a pale ring round the pupil and dark spokes, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(232, 124, 70), (216, 88, 48), (178, 58, 38)])
    spokes = noise((angle / np.pi + 1) * 5, 0 * a, 71)
    colour = mix(colour, (112, 34, 28), 0.70 * (spokes > 0.58) * (radius > 0.70))
    colour = np.where((radius < 0.66)[..., None], (255, 190, 128), colour)
    colour = np.where((radius < 0.55)[..., None], (16, 12, 18), colour)
    colour = mix(colour, (52, 36, 56), 0.6 * (radius < 0.52) * step(0.0, -0.45, b))
    colour = np.where((radius > 0.95)[..., None], (92, 28, 26), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.10)[..., None], (246, 244, 240), colour)
    return colour, radius <= 1.10


def paint_thorns(a, b, span, height):
    """A row of stout thorns leaning backwards on a low ridge."""
    cell = 0.115
    at = (a - 0.45 * b) / cell
    share = at - np.floor(at)
    size = 0.62 + 0.38 * paintkit.cell_random(np.floor(at), 0 * at, 91)
    up = b / height
    limit = size * np.clip(1 - np.abs(share - 0.5) / 0.42, 0, 1)
    colour = ramp(up, [0.0, 0.35, 0.8, 1.0], [(196, 72, 44), (226, 112, 70), (248, 186, 146), (252, 214, 184)])
    return colour, (up <= np.maximum(0.16, limit))


def paint_tentacle(a, b, span, height):
    """The palette over the eye: a stalk that widens into a fringed, branched blade."""
    u, v = a / span - 0.5, b / height
    half = np.interp(v, [0.0, 0.30, 0.55, 0.85, 1.0], [0.24, 0.17, 0.30, 0.46, 0.48])
    branch = 0.5 + 0.5 * np.cos(2 * np.pi * (u * 4.5 + 0.25))
    alpha = (np.abs(u) < half) & (v < 1.0 - 0.42 * branch ** 1.5 - 0.35 * np.abs(u)) & ~((v > 0.42) & (np.abs(np.abs(u) - 0.22) < 0.030) & (v > 0.55))
    colour = ramp(v, [0.0, 0.35, 0.75, 1.0], [(178, 54, 38), (202, 66, 42), (226, 100, 70), (246, 176, 146)])
    return mix(colour, DARK, 0.55 * step(0.56, 0.66, noise(u * 7 + 3, v * 5, 93))), alpha


def paint_fringe(a, b, span, height):
    """Small leaves of skin hanging side by side, of different length, some forked."""
    cell = 0.125
    column = np.floor(a / cell)
    share = a / cell - column - 0.5
    r1, r2, r3 = (paintkit.cell_random(column, 0 * column, 95 + i) for i in range(3))
    out = b / height  # 0 where it hangs from the skin
    size = 0.52 + 0.48 * r1
    half = np.interp(out / size, [0.0, 0.35, 0.75, 1.0], [0.20, 0.17, 0.36, 0.16])
    fork = (r2 > 0.45) & (np.abs(share) < 0.09) & (out > 0.62 * size)
    colour = np.where((r3 > 0.40)[..., None], ramp(out / size, [0.0, 0.5, 1.0], [(204, 86, 54), (240, 158, 118), PALE]), ramp(out / size, [0.0, 0.5, 1.0], [(182, 60, 40), (208, 82, 52), (232, 128, 88)]))
    return colour, ((np.abs(share) < half) & (out <= size) & ~fork) | (out < 0.10)


def paint_flap(a, b, span, height):
    """A single ragged leaf of skin."""
    u, v = a / span - 0.5, b / height
    half = np.interp(v, [0.0, 0.25, 0.65, 1.0], [0.24, 0.18, 0.42, 0.24])
    alpha = (np.abs(u) < half) & ~((np.abs(u - 0.06) < 0.07) & (v > 0.62)) & (v < 1.0 - 0.3 * (u < -0.12))
    return ramp(v, [0.0, 0.4, 1.0], [(214, 98, 64), (244, 176, 140), PALE]), alpha


SHEET_PAINTERS = {"thorns": paint_thorns, "tentacle": paint_tentacle, "fringe": paint_fringe, "flap": paint_flap}


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.45, thickness=0.0085):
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


def rounded(m, depth=0.03):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def spots_of(m, rows, seed, chance, size=(0.50, 0.44), shift=0.5):
    """Spots in cross rows on the rays: strength 0..1, and a random number for each spot. Neighbouring rays are out of step."""
    ray = np.floor(m.position * (m.count - 1) + 0.5)
    off = np.abs(m.position * (m.count - 1) - ray) * 2
    at = m.along * rows + shift * (ray % 2) * 0.5 + 0.5 * (paintkit.cell_random(ray, 0 * ray, seed + 1) - 0.5)
    row = np.floor(at)
    luck = paintkit.cell_random(ray, row, seed)
    return ((luck < chance) & (off < size[0]) & (np.abs(at - row - 0.5) < size[1] / 2)) * 1.0, luck


def paint_spines(m, p, q, fin):
    """Twelve strong barred spines; the membrane between them is deeply cut, red with pale patches, and
    carries the dark spot between the sixth and the eleventh."""
    number = m.position * (SPINES - 1) + 1  # of the spine, from 1
    colour = ramp(m.along, [0.0, 0.35, 0.7, 1.0], [(206, 70, 44), (228, 96, 54), (244, 126, 66), (252, 164, 102)])
    pale = clouds(p, q, 210, 0.24, 0.13, 0.55, 0.3)
    colour = mix(colour, PALE, 0.72 * pale)
    colour = mix(colour, DARK, 0.45 * clouds(p + 5, q, 220, 0.22, 0.13, 0.50, 0.6))
    spot = np.hypot((number - 8.5) / 2.35, (m.along - 0.46) / 0.40) + 0.35 * (noise(p * 11, q * 11, 63) - 0.5)
    colour = mix(colour, (44, 18, 22), 0.88 * step(1.0, 0.82, spot))
    thick = np.interp(m.along, [0.0, 0.6, 1.0], [0.022, 0.017, 0.007])
    spines = (m.ray < thick) & (m.along <= 1.0)
    bar = np.sin(2 * np.pi * (m.along * 3.0 + 0.37 * np.round(number)))
    spine = np.where((bar > 0.25)[..., None], (255, 190, 140), np.where((bar < -0.55)[..., None], (150, 48, 34), (240, 112, 62)))
    colour = np.where(spines[..., None], spine, colour)
    colour *= (1 - 0.28 * step(0.12, 0.0, m.along))[..., None]
    # behind each spine a flag of membrane rises nearly to its tip and falls away steeply towards the next one
    limit = np.interp(m.across, [0.0, 0.14, 0.50, 0.85, 1.0], [0.94, 0.84, 0.50, 0.42, 0.46])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, p, q, fin, seed, base, edge, pale=0.32, dark=0.26, rows=8):
    """A soft-rayed fin: red-brown membrane, lighter rays, and rows of pale and dark spots across them."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [base, base, mix(np.array(base, float), edge, 0.6), edge])
    colour *= (1 - 0.20 * step(0.12, 0.0, m.along) + 0.10 * (noise(m.position * 20, m.along * 5, seed) - 0.5))[..., None]
    colour *= (1 - 0.16 * (np.sin(2 * np.pi * m.along * rows / 2.6 + 1.5 * noise(m.position * 6, 0 * p, seed + 1)) > 0.2))[..., None]
    colour = rays_of(m, colour, (250, 134, 80), 0.50)
    mark, luck = spots_of(m, rows, seed + 3, pale + dark)
    colour = np.where((mark * (luck < dark) > 0)[..., None], mix(colour, (110, 32, 26), 0.80), colour)
    colour = np.where((mark * (luck >= dark) > 0)[..., None], mix(colour, PALE, 0.80), colour)
    return colour, rounded(m)


def paint_pectoral(m, p, q, fin):
    """Pale orange fan on a fleshy base, its thick rays banded by rows of red-brown spots, the lower ones nearly free at the tips."""
    colour = ramp(m.along, [0.0, 0.16, 0.45, 0.8, 1.0], [(206, 84, 52), (212, 104, 66), (206, 94, 58), (194, 80, 50), (220, 132, 96)])
    colour *= (1 - 0.16 * step(0.10, 0.0, m.along))[..., None]
    thick = np.interp(m.position, [0.0, 0.5, 0.75, 1.0], [0.010, 0.011, 0.017, 0.020])
    ray = (m.ray < thick) & m.inside
    colour = mix(colour, (178, 60, 40), 0.40 * ~ray)
    colour = mix(colour, (234, 158, 118), 0.62 * ray)
    mark, luck = spots_of(m, 6.0, 330, 0.56, (0.78, 0.50), 1.0)
    colour = mix(colour, np.where((luck < 0.30)[..., None], (96, 30, 28), (142, 44, 34)), 0.74 * mark * step(0.10, 0.16, m.along))
    notch = np.interp(m.position, [0.0, 0.55, 0.75, 1.0], [0.05, 0.05, 0.20, 0.28])
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across) ** 0.8)


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m, p, q, fin: paint_soft(m, p, q, fin, 281, (224, 88, 52), (200, 74, 48)),
    "anal": lambda m, p, q, fin: paint_soft(m, p, q, fin, 284, (216, 98, 62), (184, 66, 44), rows=5),
    "caudal": lambda m, p, q, fin: paint_soft(m, p, q, fin, 287, (226, 90, 54), (196, 70, 46), rows=9),
    "pectoral": paint_pectoral,
    "pelvic": lambda m, p, q, fin: paint_soft(m, p, q, fin, 290, (236, 142, 100), (214, 96, 62), pale=0.25, dark=0.45, rows=5),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 58, 52)), ("gills", (84, 28, 28))):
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

    # Lying on the bottom, on its belly and its spread fins: only the breath moves gill and jaw, and one fin twitches.
    idle = animkit.Clip(3.6, 36)
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 1, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 60)))
    clips["idle"] = idle

    # A clumsy hop: the hind body beats one and a half times a second while the big pectorals row.
    swim = animkit.Clip(1.333, 24)
    animkit.yaw_wave(swim, [("body", -3.0, 0), ("rear", 9.0, 55), ("tail", 11.0, 110), ("caudal_fin", 13.0, 170)], 2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (24 + 20 * animkit.sine(phase, 2)), s * (-4 + 14 * animkit.sine(phase, 2, 90))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (-8 + 5 * animkit.sine(phase, 2, 60), s * 14, 0))
    swim.hold("anal_fin", "rotation", (-10, 0, 0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.85, 1))
    swim.hold("dorsal_fin_1", "rotation", (-2, 0, 0))
    swim.track("root", "position", lambda phase: (0, 0.15 + 0.07 * animkit.sine(phase, 2, 40), 0))
    clips["swim"] = swim

    # A sudden burst: six hard beats a second, the spines half laid down, the pectorals pressed to the body.
    dart = animkit.Clip(0.167, 12)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("rear", 14.0, 55), ("tail", 17.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        # the fan stands so far out that turning it back is not enough: it is also folded flat
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 24, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.32, 0.8, 1))
        dart.hold(f"pelvic_{side}", "rotation", (4, sign * 24, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.55, 1))
    dart.hold("dorsal_fin_1", "rotation", (-5, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.85, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.02 + 0.25 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -16), ("tail", -20), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 12 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))
    flop.hold("pelvic_left", "scale", (0.30, 1, 1))
    flop.hold("pectoral_right", "scale", (0.36, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 24 - 22 * max(0.0, curl(phase)), 0))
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
