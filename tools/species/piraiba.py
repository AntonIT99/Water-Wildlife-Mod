"""Piraiba, the largest catfish of the Amazon (Brachyplatystoma filamentosum): model, texture and animations.

    python tools/species/piraiba.py            writes the three asset files
    python tools/species/piraiba.py --layout   writes a texture that shows the layout instead

A fish of 150 cm total length at real size: 16 units to the block, so 24 units from the upper lip to the
tips of the tail fin; the whiskers do not count. Lengths below are `d`, units behind the lip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured on photographs of fish swimming in
an aquarium, lying on their side and held by anglers: eye at 12 % of the total length, edge of the gill cover
at 25 %, dorsal fin from 35 to 48 %, pelvic fins at 43 %, adipose fin from 64 to 75 %, anal fin from 64 to
73 %, tail stalk 6 % deep; body 17 % deep below the dorsal fin and nearly as wide.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "piraiba"
WIDTH, HEIGHT = 512, 512
DENSITY = 23        # texels per unit: a texel is about 2.7 mm of fish
EYE_DENSITY = 50
LENGTH = 24.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. The back climbs in one
# straight line from the snout to the dorsal fin, like that of a shark.
OUTLINE = Profile(("top", "bot", "w"), [
    (5.80, 3.580, 0.325, 1.830),
    (7.00, 3.930, 0.240, 1.880),
    (8.40, 4.250, 0.200, 1.850),
    (10.00, 4.230, 0.200, 1.730),
    (11.60, 4.060, 0.240, 1.520),
    (13.50, 3.760, 0.420, 1.220),
    (15.50, 3.420, 0.780, 0.900),
    (17.30, 3.120, 1.190, 0.630),
    (18.60, 2.940, 1.450, 0.420),
    (19.60, 2.920, 1.540, 0.240),
    (20.60, 2.920, 1.540, 0.240),
])
JOINTS = (12.60, 18.20, 19.60)      # body | rear | tail | caudal fin
AXIS = 2.23                         # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. The front is a full barrel with a
# narrower back and a flat belly, the tail an upright oval.
FRONT_SHAPE = np.array([(0.37, 0.040), (0.71, 0.175), (0.925, 0.375), (1.00, 0.600), (0.930, 0.800), (0.720, 0.935), (0.38, 0.993)])
TAIL_SHAPE = np.array([(0.40, 0.050), (0.74, 0.180), (0.95, 0.370), (1.00, 0.560), (0.90, 0.760), (0.67, 0.915), (0.35, 0.982)])
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry: from there the snout sweeps round to the sides, broad and
# blunt. On rings 0 to 4 the upper jaw has a crease (4), a rolled lip (5) and the lip's
# lower edge (6), then the palate. The skull is flat between the points 1; the slope between 2 and 3 carries the eye.
HEAD = [
    [(0.620, 0.000, 2.200), (0.420, 0.000, 2.130), (0.240, 0.000, 2.020), (0.110, 0.000, 1.880), (0.035, 0.000, 1.720),
     (0.000, 0.000, 1.580), (0.080, 0.000, 1.420), (0.450, 0.000, 1.480), (0.750, 0.000, 1.500)],
    [(0.680, 0.000, 2.220), (0.600, 0.310, 2.185), (0.410, 0.470, 2.055), (0.260, 0.570, 1.880), (0.170, 0.615, 1.700),
     (0.130, 0.630, 1.555), (0.200, 0.590, 1.405), (0.540, 0.310, 1.470), (0.800, 0.000, 1.500)],
    [(0.980, 0.000, 2.310), (0.910, 0.460, 2.265), (0.750, 0.720, 2.115), (0.580, 0.890, 1.870), (0.470, 0.955, 1.645),
     (0.420, 0.970, 1.500), (0.460, 0.915, 1.360), (0.690, 0.450, 1.440), (0.870, 0.000, 1.485)],
    [(1.400, 0.000, 2.430), (1.330, 0.580, 2.380), (1.180, 0.930, 2.200), (1.000, 1.120, 1.900), (0.880, 1.180, 1.600),
     (0.810, 1.185, 1.440), (0.830, 1.120, 1.300), (0.930, 0.540, 1.400), (1.020, 0.000, 1.440)],
    [(2.150, 0.000, 2.650), (2.110, 0.680, 2.590), (2.020, 1.070, 2.380), (1.900, 1.270, 1.950), (1.760, 1.330, 1.540),
     (1.640, 1.310, 1.330), (1.600, 1.220, 1.200), (1.600, 0.580, 1.300), (1.600, 0.000, 1.340)],
    # behind the corner of the mouth: the last points are the throat
    [(3.550, 0.000, 3.010), (3.510, 0.720, 2.945), (3.430, 1.180, 2.690), (3.330, 1.440, 2.160), (3.120, 1.520, 1.600),
     (2.700, 1.430, 1.140), (2.260, 1.230, 0.880), (1.960, 0.660, 0.770), (1.820, 0.000, 0.750)],
    # the cheek, then the bulge of the gill cover, then its edge, which runs forward below
    [(4.600, 0.000, 3.280), (4.560, 0.780, 3.200), (4.480, 1.310, 2.900), (4.380, 1.620, 2.280), (4.180, 1.700, 1.580),
     (3.800, 1.620, 1.020), (3.350, 1.360, 0.680), (3.000, 0.740, 0.530), (2.850, 0.000, 0.510)],
    [(5.450, 0.000, 3.490), (5.410, 0.760, 3.400), (5.350, 1.340, 3.080), (5.420, 1.730, 2.380), (5.390, 1.850, 1.600),
     (5.030, 1.780, 0.950), (4.550, 1.490, 0.540), (4.130, 0.820, 0.380), (3.900, 0.000, 0.360)],
    [(5.850, 0.000, 3.595), (5.820, 0.730, 3.500), (5.760, 1.330, 3.160), (5.980, 1.735, 2.420), (6.120, 1.830, 1.600),
     (5.820, 1.760, 0.900), (5.300, 1.500, 0.490), (4.800, 0.840, 0.345), (4.550, 0.000, 0.325)],
]
STEP = (0.0, 0.0, 0.014, 0.090, 0.120, 0.110, 0.085, 0.035, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    points = []
    for i, d in enumerate(ds):
        shape = FRONT_SHAPE + (TAIL_SHAPE - FRONT_SHAPE) * np.clip((d - 10.0) / 7.0, 0, 1)
        fx, fy = [(0.0, 0.0), *shape, (0.0, 1.0)][i]
        points.append((fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)))
    return np.array(points)


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.018 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.20, 0.40, 0.68, 0.88, 0.95, 0.88, 0.68, 0.40, 0.20)
    return [
        *head,
        shoulder,
        section([6.75, 6.75, 6.78, 6.88, 6.94, 6.84, 6.64, 6.40, 6.30]),
        section(8.30),
        section(10.20),
        section(JOINTS[0]),
        section(14.20),
        section(15.80),
        section(17.10),
        section(JOINTS[1]),
        section(18.95),
        section(JOINTS[2]),
        end,
    ]


MOUTH, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 5, 8, 13, 17, 19
EYE = dict(d=2.900, y=2.400, radius=0.155)
EYE_RIM = 1.18  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (5, 5), "caudal": (1, 180), "dorsal": (130, 180), "pectoral": (240, 180), "pelvic": (340, 180), "anal": (410, 180), "adipose": (130, 270),
          "jaw": (240, 270), "eye": (340, 270), "long": (240, 380), "short": (240, 392), "mouth": (370, 270), "gills": (380, 270), "fold": (390, 270)}
FOLD = 20  # length of the strip from the throat's edge into the mouth
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # The dorsal fin: tall and swept back like a shark's, a spine and six soft rays with a hollow edge behind.
    tips = [(11.75, 6.45), (11.52, 6.02), (11.38, 5.58), (11.38, 5.18), (11.50, 4.84), (11.72, 4.56), (12.02, 4.30)]
    dorsal = [((b, float(top(b))), t) for b, t in zip(np.linspace(8.30, 11.50, 7), tips)]
    # The adipose fin: long-based, thick, rising slowly to a blunt corner that hangs free behind.
    tips = along_contour([(15.80, 3.60), (16.40, 3.90), (17.00, 4.18), (17.50, 4.36), (17.88, 4.34), (18.06, 4.02), (18.18, 3.48)], 9)
    adipose = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(15.20, 17.95, 9), tips)]
    tips = along_contour([(16.30, 0.46), (17.00, 0.20), (17.75, 0.00), (18.38, -0.04), (18.42, 0.26), (18.20, 0.70), (18.02, 1.16)], 9)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(15.40, 17.50, 9), tips)]

    # Tail fin: deeply forked; the front edge of each lobe bends back to a pointed tip.
    half = [(21.55, 0.0), (21.80, 0.26), (22.22, 0.62), (22.68, 1.02), (23.08, 1.46), (23.42, 1.94), (23.72, 2.44), (LENGTH, 3.02), (23.05, 2.72), (21.95, 2.12), (20.80, 1.24)]
    tips = [(r, AXIS - h * 0.82) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((19.72, AXIS + 0.62 * s), t) for s, t in zip(np.linspace(-1, 1, 21), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(3.55, 0.12), (3.42, -0.14), (3.02, -0.46), (2.50, -0.74), (1.95, -0.94), (1.45, -1.04), (1.02, -0.98)], 11)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.44, -0.44, 11), tips)]
    tips = along_contour([(2.16, 0.42), (2.30, 0.22), (2.20, -0.14), (1.95, -0.50), (1.60, -0.74), (1.20, -0.78), (0.86, -0.64)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.26, -0.26, 7), tips)]
    return {
        "dorsal": Fin(dorsal, [0, 1, 2, 4, 6], embed=0.24),
        "adipose": Fin(adipose, [0, 2, 4, 6, 8], embed=0.14),
        "anal": Fin(anal[::-1], [0, 2, 4, 6, 8], embed=0.22),
        "caudal": Fin(caudal, [0, 1, 3, 5, 7, 10, 13, 15, 17, 19, 20], embed=0.24),
        "pectoral": Fin(pectoral, [0, 2, 4, 6, 8, 10], embed=0.24),
        "pelvic": Fin(pelvic, [0, 2, 4, 6], embed=0.26),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([1.520, 0.780, z(6.40)])
PECTORAL_ALONG = unit([0.62, -0.10, 0.76])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.42, 0.42, -0.66]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.860, 0.440, z(10.45)])
PELVIC_ALONG = unit([0.50, -0.20, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.70, 0.44, -0.50]), PELVIC_ALONG))

# The lower jaw: a shallow trough, a little shorter than the upper one. Ring 0 is again the profile on the
# plane of symmetry. Points: middle of the floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.800, 0.000, 1.180), (0.420, 0.000, 1.400), (0.260, 0.000, 1.280), (0.320, 0.000, 1.120), (0.500, 0.000, 1.000), (0.850, 0.000, 0.900)],
    [(0.860, 0.000, 1.170), (0.530, 0.540, 1.380), (0.400, 0.585, 1.265), (0.440, 0.550, 1.100), (0.580, 0.480, 0.970), (0.920, 0.000, 0.875)],
    [(1.020, 0.000, 1.120), (0.740, 0.850, 1.345), (0.650, 0.910, 1.215), (0.690, 0.870, 1.050), (0.800, 0.660, 0.900), (1.080, 0.000, 0.830)],
    [(1.300, 0.000, 1.060), (1.060, 1.030, 1.300), (1.020, 1.115, 1.150), (1.060, 1.065, 0.970), (1.200, 0.740, 0.830), (1.380, 0.000, 0.780)],
    [(1.750, 0.000, 1.000), (1.620, 1.120, 1.205), (1.600, 1.215, 1.050), (1.630, 1.160, 0.880), (1.700, 0.760, 0.775), (1.800, 0.000, 0.740)],
    [(2.600, 0.000, 0.980), (2.500, 1.060, 1.060), (2.500, 1.090, 1.000), (2.500, 1.040, 0.930), (2.460, 0.700, 0.830), (2.350, 0.000, 0.780)],
]
JAW_CENTRES = [(ring[1][2] + ring[5][2]) / 2 for ring in JAW]
JAW_PIVOT = np.array([0.0, 1.120, z(2.05)])
GAPE = 32  # degrees of a wide strike

# The whiskers of the right side: points d, x, y along each and how thick it is there. The first pair grows above
# the upper lip, flat like a strap at first, and trails along the flank to behind the dorsal fin.
LONG = [(1.30, 1.08, 1.665, 0.060), (2.20, 1.56, 1.610, 0.115), (4.30, 2.12, 1.400, 0.095), (6.60, 2.42, 1.210, 0.078),
        (8.90, 2.46, 1.130, 0.062), (11.20, 2.30, 1.020, 0.046), (13.40, 2.05, 0.760, 0.024)]
LONG_JOINT = 3  # the point at which the hind half bends
STRAP = 1.55    # how much higher than wide the long whiskers are
CHIN = [[(1.70, 0.98, 0.850, 0.085), (1.82, 1.36, 0.600, 0.072), (2.36, 1.74, 0.380, 0.058), (3.20, 1.98, 0.210, 0.044), (4.20, 2.05, 0.110, 0.024)],
        [(1.25, 0.52, 0.850, 0.080), (1.36, 0.76, 0.560, 0.066), (1.80, 0.98, 0.300, 0.050), (2.60, 1.10, 0.100, 0.024)]]
LONG_AT = np.array([LONG[0][1], LONG[0][2], z(LONG[0][0])])
LONG_BEND = np.array([LONG[LONG_JOINT][1], LONG[LONG_JOINT][2], z(LONG[LONG_JOINT][0])])
CHIN_AT = np.array([0.75, 0.86, z(1.48)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density
    # The first point has no way to the side. Left where it is, it would fold the corner of the picture.
    loft.flat[0][0][0] = min(loft.flat[0][0][0], loft.flat[0][1][0] + 0.08 * loft.density)


BARBEL_SIZE = (92, 6)


def tube(mesh, line, island, side, picks=None, high=1.0):
    """A whisker: a three-sided tube that thins out to a point, `high` times as high as wide. Its texture runs from the root (left) to the tip."""
    line = np.array(line, float)
    share = np.linspace(0, 1, len(line))
    centres = np.stack([line[:, 1] * side, line[:, 2], z(line[:, 0])], axis=1)
    around = []
    for i, centre in enumerate(centres):
        way = unit(centres[min(i + 1, len(centres) - 1)] - centres[max(i - 1, 0)])
        right = unit(np.cross(way, (0, 1, 0)))
        up = np.cross(right, way)
        radius = line[i, 3] * 0.62  # a triangle looks thinner than the circle around it
        around.append([centre + radius * (high * np.cos(a) * up + np.sin(a) * right) for a in np.radians([0, 120, 240])])
    if picks is not None:  # after the directions are known, so that two parts of one whisker meet
        picks = list(picks)
        centres, share, around = centres[picks], share[picks], [around[i] for i in picks]
    x, y = LAYOUT[island]
    for i in range(len(centres) - 1):
        middle = (centres[i] + centres[i + 1]) / 2
        u, v = x + 1 + share[i] * BARBEL_SIZE[0], x + 1 + share[i + 1] * BARBEL_SIZE[0]
        for k in range(3):
            m = (k + 1) % 3
            row = y + 1 + 2 * k
            mesh.add([around[i][k], around[i + 1][k], around[i + 1][m], around[i][m]], [(u, row + 0.2), (v, row + 0.2), (v, row + 1.8), (u, row + 1.8)],
                     inside=middle, island=island, mirrored=True)


FAR_TOLERANCE = 0.012


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 2.10, 0))
    body = model.bone("body", "root", (0, 2.10, z(8.0)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(8.30), z(8.30)))
    model.bone("dorsal_fin_2", "rear", (0, top(15.20), z(15.20)))
    model.bone("anal_fin", "rear", (0, bot(15.40), z(15.40)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "body", PELVIC_ORIGIN), ("barbel", "body", LONG_AT), ("chin_barbels", "jaw", CHIN_AT)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"barbel_tip_{side}", f"barbel_{side}", LONG_BEND * (sign, 1, 1))

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - np.floor(loft.bounds()[0])

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.8 if i == 0 else 0.33 if i < 3 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            uvs, name = patch("mouth"), "mouth"
            if i == MOUTH - 1:          # its edge at the throat is skin: it shows as a line behind the closed jaw
                (left, high), name = LAYOUT["fold"], "fold"
                uvs = [(left + 1.5, high + FOLD - 1.5), (left + 1.5, high + 0.5), (left + PATCH - 1.5, high + 0.5), (left + PATCH - 1.5, high + FOLD - 1.5)]
            mesh.add(points, uvs, outward=(0, -1, -0.3), island=name)
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.12 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.88, 0.93, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - np.floor(chin.bounds()[0])
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.6 if i == 0 else 0.25 if i < 3 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([1.040, 1.250, z(1.36)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.98, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([1.130, 1.040, z(2.00)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # Eyes: a low eight-sided dome on the slope under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((4, 2), (5, 2), (5, 3), (4, 3))])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.036) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.070) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Whiskers.
    for side, name in ((1, "right"), (-1, "left")):
        tube(model.mesh(f"barbel_{name}"), LONG, "long", side, picks=range(LONG_JOINT + 1), high=STRAP)
        tube(model.mesh(f"barbel_tip_{name}"), LONG, "long", side, picks=range(LONG_JOINT, len(LONG)), high=STRAP)
        for line in CHIN:
            tube(model.mesh(f"chin_barbels_{name}"), line, "short", side)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    # The adipose fin is a fleshy wedge: two sheets, apart at the base and joined along the edge.
    fatty, thick_fin = parts["adipose"], model.mesh("dorsal_fin_2")
    for side in (1, -1):
        for quad in fatty.quads():
            points = [(side * thick * float(step(15.2, 16.6, p)), q, z(p)) for (p, q), thick in zip(quad, (0.15, 0.15, 0.0, 0.0))]
            thick_fin.add(points, [fatty.pixel(pq, DENSITY, LAYOUT["adipose"]) for pq in quad], outward=(side, 0, 0), island="adipose", attrs=[tuple(pq) for pq in quad], mirrored=side < 0)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.06)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",),
                  without=("jaw", "chin_barbels_left", "chin_barbels_right"), tolerance=FAR_TOLERANCE)
    # The chin is deeper than `add_far` makes one from the throat: a simple one from the jaw itself.
    simple = model.far["jaw"] = Mesh()
    for i, j in ((0, 2), (2, 5)):
        for k, m in ((1, 4), (4, 5)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                simple.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                           inside=(0, 1.05, z(1.9)), island="jaw", mirrored=True)
    for side, name in ((1, "right"), (-1, "left")):
        for bone, picks in ((f"barbel_{name}", [0, LONG_JOINT]), (f"barbel_tip_{name}", [LONG_JOINT, 6])):
            mesh = model.far[bone] = Mesh()
            tube(mesh, LONG, "long", side, picks=picks, high=STRAP)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the middle of the back (0) to the edge of the grey (1): steel grey with a breath of olive, then the white of the belly.
GROUND = ([0.00, 0.12, 0.30, 0.52, 0.72, 0.88, 0.97, 1.05, 1.18, 1.70],
          [(92, 102, 108), (99, 110, 115), (115, 127, 131), (135, 148, 152), (152, 165, 168), (172, 182, 183), (214, 221, 222), (244, 249, 249), (252, 255, 255), (250, 250, 247)])
SPOT = (52, 56, 62)
FIN_BASE = (152, 163, 167)
SHEEN = (192, 206, 211)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def border(d):
    """Share of the girth at which the grey of the flank ends. It lies low on the shoulder and climbs a little towards the tail."""
    edge = np.interp(d, [4.5, 6.5, 9.0, 12.0, 15.0, 18.0, 19.6], [0.600, 0.585, 0.565, 0.555, 0.560, 0.590, 0.640])
    return edge + 0.050 * (noise(d * 0.75, 0.5, 61) - 0.5) + 0.028 * (noise(d * 2.6, 3.5, 62) - 0.5)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    depth = t / border(d) + 0.05 * (noise(d * 1.8, arc * 2.2, 1) - 0.5)
    colour = ramp(np.clip(depth, 0, 1.7), *GROUND)
    grey = step(1.0, 0.8, depth)
    colour = mix(colour, (112, 110, 92), 0.16 * step(0.40, 0.85, noise(d * 0.45, arc * 0.7, 3)) * step(0.95, 0.4, depth))  # olive brown clouds
    colour *= (1 + 0.06 * (noise(d * 3.6, arc * 3.6, 4) - 0.5))[..., None]
    # Wet skin shines in a broad soft band above the lateral line.
    colour = mix(colour, SHEEN, 0.24 * step(0.17, 0.02, np.abs(depth - 0.60)) * step(5.8, 7.5, d) * (0.6 + 0.8 * noise(d * 0.8, 1.5, 6)))
    # The muscles show through as faint slanting folds that point forward at the lateral line.
    chevron = d + 0.9 * np.abs(t - 0.44) * 3.0
    colour *= (1 - 0.038 * step(0.35, 0.95, np.sin(chevron * 2 * np.pi / 0.52)) * grey * step(6.4, 8.0, d) * step(0.10, 0.22, t))[..., None]
    # The lateral line: a pale seam with a darker one under it.
    seam = 0.440 + 0.10 * step(8.5, 6.2, d) * -0.6
    on = step(6.3, 7.8, d) * step(19.9, 19.0, d)
    colour = mix(colour, (204, 214, 216), 0.55 * step(0.050, 0.020, np.abs(t - seam) * girth) * on)
    colour *= (1 - 0.12 * step(0.060, 0.020, np.abs((t - seam) * girth - 0.075)) * on)[..., None]
    # The belly is pinkish where the skin is thin: before the pelvic fins, and along the base of the anal fin.
    colour = mix(colour, (236, 206, 196), 0.34 * step(1.15, 1.45, depth) * step(0.35, 0.8, noise(d * 0.7, arc * 0.8, 9)))
    # The stalk is grey nearly all round.
    colour = mix(colour, (150, 156, 156), 0.35 * step(17.8, 19.6, d) * step(0.45, 0.6, t))
    colour = mix(colour, FIN_BASE, step(19.2, 20.2, d))  # and runs over into the tail fin

    # In the shadow of the gill cover, and where fins stand on the body.
    past = d - np.interp(y, [0.33, 0.49, 0.90, 1.60, 2.42, 3.16], [4.55, 5.30, 5.82, 6.12, 5.98, 5.76])
    colour *= (1 - 0.30 * (ring >= GILL_RING + 1) * step(0.34, 0.0, past) * step(3.3, 2.7, y) * step(0.28, 0.60, y))[..., None]
    colour *= (1 - 0.16 * (arc < 0.09) * (((d > 8.2) & (d < 11.6)) | ((d > 15.2) & (d < 18.0))))[..., None]
    colour = mix(colour, (150, 138, 134), 0.45 * step(1.0, 0.6, np.hypot((d - 6.45) / 0.55, (y - 0.78) / 0.30)))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 0.7, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0, 8.0],
                        [0.95, 0.97, 1.00, 1.02, 1.01, 1.04, 1.03, 1.05, 1.03, 1.05, 1.04, 1.02, 1.0])[..., None]
    # The colour of the skull runs over into that of the back without a seam; on the side the gill cover parts them.
    nape = step(2.6, 1.8, k)
    head = mix(paint_head(x, y, d, k, ring, t, arc), colour, nape * step(6.0, 7.8, ring))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.03):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(x, y, d, k, ring, t, arc):
    """Steel grey down to the level of the mouth, white below; naked skin with the bones showing through."""
    crown = np.interp(d, [0.0, 0.62, 1.4, 2.15, 3.55, 6.1], [2.02, 2.20, 2.43, 2.65, 3.01, 3.65])
    # the edge between the dark side and the white throat, by height
    edge = np.interp(d, [0.0, 1.0, 1.9, 2.9, 4.0, 5.2, 6.1], [1.50, 1.44, 1.40, 1.30, 1.22, 1.14, 1.10]) + 0.14 * (noise(d * 1.5, y * 1.2, 31) - 0.5)
    depth = np.clip((crown - y) / np.maximum(crown - edge, 0.1), 0, 1.6)
    head = ramp(depth, [0.0, 0.16, 0.40, 0.66, 0.86, 1.00, 1.14, 1.4],
                [(92, 102, 107), (98, 109, 113), (112, 123, 127), (130, 141, 144), (154, 163, 164), (208, 214, 214), (246, 249, 248), (251, 251, 248)])
    head = mix(head, (112, 109, 90), 0.20 * step(0.40, 0.80, noise(d * 0.8, y * 1.3, 33)) * step(1.0, 0.7, depth))
    head *= (1 + 0.06 * (noise(d * 3.6, arc * 3.6, 34) - 0.5))[..., None]

    # The snout is a shade browner; a long seam runs down the middle of the skull.
    head = mix(head, (110, 101, 94), 0.30 * step(2.0, 0.3, d) * step(1.0, 0.7, depth))
    head *= (1 - 0.18 * step(0.085, 0.040, arc) * step(1.4, 2.2, d) * step(5.4, 4.4, d))[..., None]
    head *= (1 + 0.06 * step(0.26, 0.10, np.abs(arc - 0.40)) * step(1.1, 1.9, d) * step(5.6, 4.6, d))[..., None]

    # Relief: cheek muscle and gill cover bulge, a fold behind the cheek, faint rays on the gill cover.
    side = (k > 1.9)
    head *= (1 + 0.10 * side * step(1.0, 0.1, np.hypot((d - 3.95) * 0.8, y - 1.85)))[..., None]
    head *= (1 + 0.12 * side * step(0.95, 0.1, np.hypot((d - 5.40) * 0.95, y - 1.75)))[..., None]
    for path, power, soft in (([(3.70, 2.45), (3.98, 2.00), (4.10, 1.55), (3.95, 1.15)], 0.06, 0.18), ([(4.62, 2.75), (4.80, 2.25), (4.74, 1.65), (4.42, 1.08)], 0.15, 0.15)):
        head *= (1 - power * side * line(d, y, path, 0.028, soft))[..., None]
        head *= (1 + 0.10 * side * line(d - 0.14, y, path, 0.028, 0.07))[..., None]
    fan = np.degrees(np.arctan2(y - 2.55, d - 4.75))
    ribs = (d > 4.95) & (d < 5.78) & (fan < 5) & (fan > -75)
    head *= (1 - 0.05 * ribs * (np.sin(np.radians(fan) * 24) > 0.35) * side)[..., None]
    # The gill cover ends in a pale hem of skin with a dark line before it.
    last = ring - (GILL_RING - 1)
    head *= (1 - 0.22 * side * step(0.18, 0.05, np.abs(last - 0.66)) * (y < 3.1))[..., None]
    head = mix(head, (208, 210, 204), 0.72 * side * step(0.76, 0.86, last) * step(3.1, 2.7, y))
    # folds of the gill membrane on the throat
    for shift in (0.95, 0.52):
        fold = np.interp(y, [0.33, 0.49, 0.90, 1.4], [4.55, 5.22, 5.74, 6.0]) - shift
        head *= (1 - 0.08 * step(0.075, 0.025, np.abs(d - fold)) * step(1.1, 0.85, y))[..., None]

    # The upper lip: a fleshy pinkish roll under a dark crease.
    jaw = (ring < MOUTH) & (k <= LIP + 0.01)
    roll = ramp(k, [4.2, 4.5, 5.0, 5.5, 6.0], [(148, 134, 130), (188, 168, 162), (222, 196, 188), (218, 182, 174), (176, 124, 118)])
    head = mix(head, roll, jaw * (k > 4.42) * step(4.45, 4.15, ring))
    head = mix(head, (60, 60, 62), 0.50 * jaw * step(0.34, 0.10, np.abs(k - 4.36)) * step(4.5, 4.0, ring))
    # the corner of the mouth: the crease runs on a little way into the cheek
    head = mix(head, (92, 88, 88), 0.50 * line(d, y, [(1.55, 1.45), (1.98, 1.27), (2.36, 1.10)], 0.026, 0.05) * (ring > 3.8))
    # a soft shadow where the long whisker grows
    head *= (1 - 0.22 * (x > 0.8) * step(0.30, 0.12, np.hypot(d - LONG[0][0], y - LONG[0][2])))[..., None]

    # Nostrils: the front one on the edge of the snout, the hind one halfway to the eye.
    head = mix(head, (150, 154, 150), 0.55 * (k > 1) * step(0.125, 0.080, np.hypot(d - 0.52, y - 1.985)) * (ring > 1))
    head = mix(head, (30, 30, 34), 0.90 * (k > 1) * (np.hypot(d - 0.52, y - 1.985) < 0.055) * (ring > 1))
    head = mix(head, (30, 30, 34), 0.80 * (k > 1.5) * (np.hypot((d - 1.38) * 0.7, y - 2.215) < 0.058))
    # The eye lies in a ring of darker skin with a pale brow above.
    socket = np.hypot(d - EYE["d"], (y - EYE["y"]) * 1.2) / EYE["radius"]
    head = mix(head, (70, 76, 79), 0.55 * (x > 0.7) * step(1.85, 1.35, socket))
    head *= (1 + 0.16 * (x > 0.7) * step(0.40, 0.1, np.abs(socket - 2.1)) * (y > EYE["y"]))[..., None]
    return head


def paint_jaw(attrs):
    """White like the throat; the lip a pale pinkish roll with a soft crease under it."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.3, 1.9, 2.5, 2.95, 3.3, 4.0, 5.0],
                  [(192, 140, 132), (222, 184, 174), (236, 212, 202), (238, 224, 214), (212, 204, 196), (236, 232, 225), (245, 242, 234), (243, 238, 230)])
    colour *= (1 + 0.05 * (noise(d * 2.6, k * 2 + x * 2, 6) - 0.5))[..., None]
    for whisker in CHIN:  # a soft shadow where the whiskers grow
        root = whisker[0]
        colour *= (1 - 0.16 * step(0.20, 0.07, np.hypot(d - root[0], x - root[1])) * (k > 3))[..., None]
    return colour


def paint_eye(attrs):
    """A dark pupil in a pale silvery iris, a dark rim, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.where((radius < 0.95)[..., None], ramp(b, [-0.8, 0.8], [(190, 194, 188), (150, 156, 156)]), np.array((58, 62, 64), float))
    colour = np.where((radius < 0.54)[..., None], (16, 16, 22), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.15)[..., None], (236, 240, 240), colour)
    return colour, np.ones(radius.shape, bool)


def paint_barbel(island):
    """A strip from root to tip: the long whiskers are grey at the root and bleach out, those of the chin are white."""
    wide, high = BARBEL_SIZE
    s = np.broadcast_to((np.arange(wide + 2) - 0.5) / wide, (high + 2, wide + 2))
    side = np.array([1.0, 1.0, 1.0, 0.94, 0.94, 0.90, 0.90, 0.90])[:, None, None]
    if island == "long":
        colour = ramp(s, [0.0, 0.10, 0.30, 0.60, 1.0], [(116, 116, 114), (150, 148, 143), (190, 186, 176), (216, 211, 200), (232, 226, 214)])
    else:
        colour = ramp(s, [0.0, 0.15, 1.0], [(228, 221, 210), (240, 235, 224), (243, 238, 228)])
    return colour * side


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def rounded(m, depth=0.02):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_fin(m, seed, colours, ray=(222, 216, 210), tone=1.0, rays=0.30):
    """A fin with paler rays; `colours` run from the base to the edge."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], colours)
    colour = mix(colour, ray, rays * (m.ray < 0.030) * step(0.02, 0.2, m.along))
    # each ray branches: finer lines between, only near the edge
    colour = mix(colour, ray, 0.5 * rays * (m.gap > 0.20) * (np.abs(m.across - 0.5) * m.gap < 0.025) * step(0.40, 0.60, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 9, m.along * 4, seed) - 0.5) - 0.10 * step(0.12, 0.0, m.along))[..., None]
    return colour * tone, rounded(m, 0.03)


def paint_dorsal(m, p, q, fin):
    colour, alpha = paint_fin(m, 71, [(134, 146, 151), (168, 176, 180), (188, 185, 187), (150, 150, 157)])
    return mix(colour, ramp(m.along, [0.0, 0.5, 1.0], [(130, 142, 147), (166, 173, 176), (186, 180, 181)]), step(0.12, 0.07, m.position)), alpha


def paint_adipose(m, p, q, fin):
    colour = ramp(m.along, [0.0, 0.4, 0.8, 1.0], [(124, 137, 143), (142, 154, 159), (162, 168, 172), (138, 143, 149)])
    colour *= (1 + 0.08 * (noise(p * 2.5, q * 2.5, 81) - 0.5))[..., None]
    return colour, m.inside & (m.along <= 1)


def paint_pectoral(m, p, q, fin):
    """Grey above, with the stout pale spine along its leading edge; it lies flat and catches the light from above."""
    colour, alpha = paint_fin(m, 74, [(146, 148, 146), (136, 138, 138), (132, 129, 130), (118, 114, 118)], tone=0.92, rays=0.15)
    return mix(colour, ramp(m.along, [0.0, 0.2, 0.8, 1.0], [(160, 160, 156), (194, 188, 182), (196, 180, 174), (164, 150, 146)]), step(0.115, 0.085, m.position)), alpha


def paint_caudal(m, p, q, fin):
    """Grey, paler and pinkish in the middle of the lobes, with a dusky edge behind."""
    colour, _ = paint_fin(m, 87, [FIN_BASE, (178, 187, 191), (196, 192, 194), (136, 138, 146)])
    colour = mix(colour, (152, 159, 164), 0.60 * step(0.09, 0.03, np.minimum(m.position, 1 - m.position)))
    return colour, rounded(m, 0.03)


FIN_PAINTERS = {
    "dorsal": paint_dorsal,
    "anal": lambda m, p, q, fin: paint_fin(m, 84, [(236, 234, 232), (224, 213, 211), (198, 187, 188), (146, 144, 150)]),
    "caudal": paint_caudal,
    "pectoral": paint_pectoral,
    "pelvic": lambda m, p, q, fin: paint_fin(m, 90, [(220, 212, 205), (202, 188, 182), (174, 162, 160), (130, 125, 128)], tone=0.94, rays=0.18),
    "adipose": paint_adipose,
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs)), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (178, 104, 98)), ("gills", (70, 42, 42))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["fold"]
    colour[py:py + FOLD, px:px + PATCH] = ramp(np.arange(FOLD), [0, 3, 7, FOLD - 1], [(222, 206, 190), (200, 160, 146), (150, 82, 78), (96, 44, 44)])[:, None]
    alpha[py:py + FOLD, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 4)
    for name in ("long", "short"):
        px, py = LAYOUT[name]
        strip = paint_barbel(name)
        box = slice(py, py + strip.shape[0]), slice(px, px + strip.shape[1])
        colour[box], alpha[box] = strip, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & within(p, q, fin))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Holding its place just above the bottom: breathing, sculling with the broad pectorals, whiskers adrift.
    idle = animkit.Clip(4.0, 40)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 1.4, 50), ("tail", 2.4, 100), ("caudal_fin", 3.4, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 140)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l + 80), s * 4 * animkit.sine(phase, 1, l), s * (2 + 5 * animkit.sine(phase, 1, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (1.5 + 2 * animkit.sine(phase, 1, l + 30))))
        idle.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (1.5 * animkit.sine(phase, 1, l), s * (-4 + 3 * animkit.sine(phase, 1, l)), 0))
        idle.rotate(f"barbel_tip_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 1, l + 80), s * (-3 + 7 * animkit.sine(phase, 1, l + 80)), 0))
        idle.rotate(f"chin_barbels_{side}", lambda phase, s=sign, l=lag: (0, s * 6 * animkit.sine(phase, 2, l + 90), s * (2 + 2 * animkit.sine(phase, 1, l + 40))))
    idle.rotate("jaw", lambda phase: (2.4 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising near the bottom at half a length a second: one powerful beat a second. The heavy front hardly
    # swings, the wave runs down the slim hind part, the long whiskers trail along the flanks.
    swim = animkit.Clip(1.0, 20)
    animkit.yaw_wave(swim, [("body", -2.0, 0), ("rear", 6.5, 55), ("tail", 9.0, 115), ("caudal_fin", 12.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (5 + 1.5 * animkit.sine(phase, 1, 90 * s)), s * (3 + 1.5 * animkit.sine(phase, 1, 40))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (3, 0, s * (4 + 2 * animkit.sine(phase, 1, 60))))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign: (0, -s * 3 + 2 * animkit.sine(phase, 1, 60), 0))
        swim.rotate(f"barbel_tip_{side}", lambda phase, s=sign: (0, -s * 2 + 5 * animkit.sine(phase, 1, 130), 0))
        swim.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (0, s * 8 + 3 * animkit.sine(phase, 1, 150), s * 4))
    swim.hold("dorsal_fin_1", "rotation", (-2, 0, 0))
    swim.rotate("anal_fin", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 1, 120)))
    clips["swim"] = swim

    # Fleeing: three hard beats a second, dorsal fin laid down, paired fins pressed to the body.
    dart = animkit.Clip(0.3333, 14)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 11.0, 55), ("tail", 14.0, 110), ("caudal_fin", 17.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 26, sign * 2))
        dart.hold(f"pelvic_{side}", "rotation", (3, sign * 20, sign * 3))
        dart.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 1 + 2 * animkit.sine(phase, 1, 60), 0))
        dart.rotate(f"barbel_tip_{side}", lambda phase, s=sign: (0, -s * 4 + 6 * animkit.sine(phase, 1, 130), 0))
        dart.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (0, s * 20 + 3 * animkit.sine(phase, 1, 90), s * 4))
    dart.hold("dorsal_fin_1", "scale", (1, 0.60, 1))
    dart.hold("dorsal_fin_1", "rotation", (-8, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: head and tail lift and slap down three times, then it lies and gasps.
    flop = animkit.Clip(2.4, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.45 + 0.60 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 5), ("rear", -12), ("tail", -14), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (28 - 6 * max(0.0, curl(phase))), 0))
        flop.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 2 + 2 * curl(phase), 0))
        flop.rotate(f"barbel_tip_{side}", lambda phase, s=sign: (0, -5 * curl(phase), 0))
        flop.rotate(f"chin_barbels_{side}", lambda phase, s=sign: (0, s * 24 + 3 * curl(phase), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    for side in ("left", "right"):  # the chin whiskers keep hanging instead of piercing the throat
        gape.hold(f"chin_barbels_{side}", "rotation", (-20, 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(4, 3, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
