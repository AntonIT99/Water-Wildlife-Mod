"""Reef stonefish (Synanceia verrucosa): model, texture and animations.

    python tools/species/reef_stonefish.py            writes the three asset files
    python tools/species/reef_stonefish.py --layout   writes a texture that shows the layout instead

An adult of 27 cm total length at real size: 16 units to the block, so 4.32 units from the chin to the
edge of the tail fin. Lengths below are `d`, units behind the chin; heights are `y` above the ground the
fish lies on. Proportions are measured on photographs of living fish: three from the side, two from above
and two from the front. Greatest width 40 % of the total length, just before the edge of the gill cover;
greatest depth 33 %; tail fin 15 %; the pectorals spread to about 75 %; the mouth is half as wide as the
head and stands almost upright, its corners low, so that the lower jaw is the front of the animal.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, write_json
from paintkit import mix, noise, ramp, step

NAME = "reef_stonefish"
WIDTH, HEIGHT = 512, 256
DENSITY = 72        # texels per unit: a texel is about 0.9 mm of fish
EYE_DENSITY = 100
LENGTH = 4.32


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.20, 1.180, 0.000, 0.800),
    (1.62, 1.380, 0.000, 0.790),
    (1.95, 1.420, 0.000, 0.690),
    (2.30, 1.330, 0.000, 0.560),
    (2.65, 1.180, 0.030, 0.430),
    (3.05, 1.000, 0.110, 0.310),
    (3.42, 0.850, 0.230, 0.200),
    (3.68, 0.775, 0.305, 0.130),
    (4.00, 0.770, 0.310, 0.090),
])
JOINTS = (2.65, 3.42, 3.68)         # body | rear | tail | caudal fin
AXIS = 0.540                        # height of the middle of the tail
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the edge of the upper lip on the rings of the upper jaw; the points after it are the palate
# Cross-sections of the trunk: for the points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A heap that is widest low down.
BODY_SHAPE = [(0.26, 0.060), (0.60, 0.190), (0.88, 0.400), (1.00, 0.630), (0.92, 0.840), (0.62, 0.985)]
TAIL_SHAPE = [(0.40, 0.050), (0.76, 0.180), (0.97, 0.390), (1.00, 0.600), (0.82, 0.820), (0.46, 0.965)]

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the profile
# of the snout on the plane of symmetry. Point 2 carries the knobs of the eyes; between and behind
# them lies the deep saddle, under them the pit of the cheek (3).
HEAD = [
    [(0.400, 0.000, 1.170), (0.320, 0.000, 1.200), (0.250, 0.000, 1.195), (0.205, 0.000, 1.165), (0.175, 0.000, 1.120),
     (0.195, 0.000, 1.060), (0.300, 0.000, 1.010), (0.420, 0.000, 0.990)],
    [(0.450, 0.000, 1.140), (0.420, 0.110, 1.180), (0.360, 0.195, 1.170), (0.300, 0.245, 1.120), (0.250, 0.270, 1.050),
     (0.255, 0.262, 0.990), (0.350, 0.170, 0.950), (0.440, 0.000, 0.940)],
    [(0.530, 0.000, 1.060), (0.520, 0.130, 1.110), (0.490, 0.260, 1.130), (0.430, 0.365, 1.010), (0.350, 0.415, 0.880),
     (0.345, 0.395, 0.810), (0.430, 0.250, 0.830), (0.510, 0.000, 0.840)],
    [(0.630, 0.000, 1.030), (0.630, 0.150, 1.080), (0.610, 0.330, 1.130), (0.560, 0.470, 0.880), (0.480, 0.520, 0.720),
     (0.460, 0.480, 0.630), (0.520, 0.300, 0.650), (0.580, 0.000, 0.660)],
    # behind the corner of the mouth, through the middle of the eyes: the last points are the throat
    [(0.800, 0.000, 1.030), (0.800, 0.170, 1.090), (0.790, 0.370, 1.170), (0.760, 0.590, 0.850), (0.680, 0.665, 0.590),
     (0.620, 0.630, 0.310), (0.560, 0.390, 0.110), (0.520, 0.000, 0.060)],
    # the pit behind the eyes
    [(1.030, 0.000, 1.010), (1.030, 0.190, 1.030), (1.020, 0.400, 1.120), (0.990, 0.690, 0.930), (0.930, 0.795, 0.560),
     (0.870, 0.755, 0.270), (0.760, 0.470, 0.050), (0.700, 0.000, 0.020)],
    # the nape, and the knob over the cheek
    [(1.310, 0.000, 1.200), (1.310, 0.200, 1.160), (1.300, 0.440, 1.200), (1.290, 0.730, 0.930), (1.270, 0.865, 0.580),
     (1.210, 0.830, 0.260), (1.040, 0.520, 0.025), (0.960, 0.000, 0.000)],
    # the edge of the gill cover
    [(1.600, 0.000, 1.370), (1.600, 0.200, 1.290), (1.590, 0.450, 1.170), (1.630, 0.720, 1.000), (1.720, 0.850, 0.620),
     (1.600, 0.825, 0.280), (1.330, 0.530, 0.015), (1.200, 0.000, 0.000)],
]
STEP = (0.0, 0.0, 0.0, 0.045, 0.080, 0.080, 0.045, 0.0)  # how far the gill cover stands out from the shoulder

# Lumps: how far points of the trunk lie off the smooth outline, sideways and upwards. By ring behind the shoulder, then by point.
LUMPS = {
    9: {1: (0.05, 0.04), 2: (-0.05, -0.04), 3: (0.07, 0.05), 4: (-0.03, 0.00), 5: (0.04, 0.00)},
    10: {1: (-0.03, -0.04), 2: (0.07, 0.05), 3: (-0.05, -0.03), 4: (0.05, 0.03)},
    11: {1: (0.03, 0.03), 2: (-0.04, -0.03), 3: (0.05, 0.03), 4: (-0.03, 0.00)},
    12: {1: (-0.02, -0.02), 2: (0.04, 0.03), 3: (-0.03, 0.00)},
}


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
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.07, 0.11, 0.16, 0.19, 0.19, 0.16, 0.11, 0.07)
    result = [
        *head,
        shoulder,
        section([1.97, 1.97, 1.98, 2.04, 2.12, 2.02, 1.84, 1.74], BODY_SHAPE),
        section([2.31, 2.31, 2.32, 2.36, 2.40, 2.36, 2.26, 2.20], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.05, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]
    for ring, moves in LUMPS.items():
        for k, move in moves.items():
            result[ring][k, :2] += move
    return result


MOUTH_RINGS, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 7, 11, 13, 14

# The knob of the right eye: where it stands and where it looks, its foot and its flat top.
EYE = dict(at=(0.385, 1.095, 0.760), towards=(0.70, 0.66, -0.26), foot=0.250, top=0.110, height=0.105, radius=0.047)
EYE_SIZE = int(np.ceil(EYE["foot"] * 1.35 * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "pectoral": (312, 2), "jaw": (402, 2), "eye": (438, 180), "caudal": (328, 186), "dorsal_1": (2, 200), "dorsal_2": (126, 200),
          "anal": (212, 200), "pelvic": (386, 206), "fringe": (214, 236), "mouth": (504, 2), "gills": (504, 12)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit
FRINGE = (1.12, 0.17)  # length and width of the strip of fringed skin


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 13
PECTORAL_RAYS = 19


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One fleshy dorsal fin in two parts, which share the last spine: thirteen spines sunk in skin, the first
    # three the longest, then a low soft lobe.
    bases = np.linspace(1.34, JOINTS[0], SPINES)
    lengths = [0.30, 0.34, 0.33, 0.27, 0.25, 0.24, 0.23, 0.23, 0.22, 0.22, 0.22, 0.23, 0.25]
    angles = np.radians([6, 14, 20, 26, 30, 33, 36, 38, 40, 42, 43, 43, 42])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(3.02, 1.325), (3.20, 1.310), (3.40, 1.240), (3.55, 1.130), (3.61, 1.010), (3.58, 0.910)], 7)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(2.76, 3.42, 7), soft))]
    # Three short spines and six soft rays, laid back along the ground.
    bases = np.linspace(2.72, 3.36, 8)
    tips = along_contour([(2.86, 0.015), (3.10, 0.012), (3.36, 0.020), (3.54, 0.060), (3.63, 0.150), (3.62, 0.250)], 8)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]
    # Small rounded tail fin.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.012, 0.13), (LENGTH - 0.055, 0.25), (LENGTH - 0.135, 0.34), (LENGTH - 0.260, 0.385), (LENGTH - 0.390, 0.365)], 7)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((3.71, AXIS + 0.215 * s), t) for s, t in zip(np.linspace(-1, 1, 13), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the hind edge at +q.
    # The pectoral is spread out flat here; `add_pectoral` lays it round the fish like a skirt.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0, 1], [52, -58]))
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.40, -0.40, PECTORAL_RAYS), turn, pectoral_reach(share))]
    tips = along_contour([(0.42, 0.20), (0.52, 0.16), (0.56, 0.04), (0.50, -0.10), (0.36, -0.18)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.12, -0.12, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 2, 5, 8, 12], embed=0.17),
        "dorsal_2": Fin(dorsal_2, [0, 2, 5, 7], embed=0.14),
        "anal": Fin(anal[::-1], [0, 2, 4, 7], embed=0.07, pad=0.010),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12], embed=0.07),
        "pectoral": Fin(pectoral, [0, 3, 6, 9, 12, 15, 18], embed=0.06),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.05),
    }


def pectoral_reach(share):
    return np.interp(share, [0.0, 0.12, 0.30, 0.50, 0.70, 0.88, 1.0], [0.94, 1.06, 1.12, 1.06, 1.00, 0.92, 0.78])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The right pectoral, from its hindmost ray (0) to the foremost (1): foot on the body as x, y, d, and the way the ray takes over
# the ground in degrees, 0 straight outwards, positive towards the tail.
PECTORAL_FOOT = ([0.0, 0.5, 1.0], [(0.640, 0.640, 2.050), (0.690, 0.360, 1.760), (0.640, 0.110, 1.240)])
PECTORAL_WAY = ([0.0, 0.5, 1.0], [70, 14, -52])
PECTORAL_ORIGIN = np.array([0.660, 0.360, z(1.740)])
GROUND = 0.014
PELVIC_ORIGIN = np.array([0.400, 0.020, z(1.560)])
PELVIC_ALONG = unit([0.62, 0.02, 0.78])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [-0.95, 0.10, 0.6]), PELVIC_ALONG))

# The lower jaw, a high shield that is the front of the animal. Ring 0 is again the profile on the plane of symmetry.
# Points: middle of the floor, edge of the lip, its roll, the bulge of the chin, its lower edge, middle of the underside.
JAW = [
    [(0.330, 0.000, 0.960), (0.185, 0.000, 1.075), (0.055, 0.000, 0.985), (0.000, 0.000, 0.640), (0.160, 0.000, 0.200), (0.260, 0.000, 0.120)],
    [(0.360, 0.000, 0.920), (0.248, 0.240, 1.005), (0.115, 0.255, 0.915), (0.060, 0.285, 0.570), (0.190, 0.215, 0.170), (0.320, 0.000, 0.100)],
    [(0.460, 0.000, 0.800), (0.338, 0.376, 0.835), (0.215, 0.410, 0.735), (0.185, 0.450, 0.450), (0.250, 0.340, 0.130), (0.390, 0.000, 0.050)],
    [(0.560, 0.000, 0.640), (0.452, 0.462, 0.655), (0.355, 0.505, 0.560), (0.345, 0.540, 0.350), (0.370, 0.400, 0.080), (0.480, 0.000, 0.035)],
    [(0.700, 0.000, 0.500), (0.640, 0.450, 0.480), (0.620, 0.500, 0.430), (0.600, 0.520, 0.280), (0.580, 0.390, 0.080), (0.600, 0.000, 0.045)],
]
JAW_PIVOT = np.array([0.0, 0.580, z(0.620)])
GAPE = 34  # degrees of a wide strike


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


def unroll_front(loft):
    """In front the rings lie beside rather than behind each other. There the texture advances by the true distance between
    them, and round the ring by the true distance between its points."""
    for i in range(MOUTH_RINGS):
        ring = loft.rings[i]
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))])
        loft.flat[i][:, 1] = (arc - arc[WIDEST] - ring[WIDEST, 1]) * loft.density
    for i in range(MOUTH_RINGS - 1, -1, -1):
        for k in range(POINTS):
            dx, _, dz = loft.rings[i + 1][k] - loft.rings[i][k]
            loft.flat[i][k][0] = loft.flat[i + 1][k][0] - np.hypot(dx, dz) * loft.density


def unroll_shield(chin):
    """The lower jaw is unrolled as a net: sideways along its bulge, downwards along its middle."""
    across = [0.0]
    for a, b in zip(chin.rings, chin.rings[1:]):
        across.append(across[-1] + np.linalg.norm(b[3] - a[3]))
    for i, ring in enumerate(chin.rings):
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))])
        chin.flat[i] = np.stack([np.full(len(ring), across[i]), arc - arc[1] - 0.5 * ring[1, 1]], axis=1) * chin.density


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.62, 0))
    body = model.bone("body", "root", (0, 0.62, z(1.75)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.34), z(1.34)))
    model.bone("dorsal_fin_2", "rear", (0, top(JOINTS[0]), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, bot(2.72), z(2.72)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    unroll_front(loft)
    corner = np.array(LAYOUT["skin"]) - np.concatenate([flat[:LIP + 1] if i < MOUTH_RINGS else flat for i, flat in enumerate(loft.flat)]).min(axis=0)

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height - (0.1 if i < MOUTH_RINGS else 0), float(np.mean([p[2] for p in points])) + (0.2 if i < MOUTH_RINGS else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:  # palate and back of the mouth
            hidden = "gills" if i == MOUTH_RINGS - 1 and k == LIP else "mouth"  # beside the corner of the mouth it shows in the fold
            mesh.add(points, patch(hidden), outward=(0, -1, -0.3), island=hidden)
        elif i == GILL_RING:              # the edge of the gill cover
            if k > 1:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.985, 0.985, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 3)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    unroll_shield(chin)
    chin_corner = np.array(LAYOUT["jaw"]) + 1 - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, -0.2), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.45, z(0.60)), island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.380, 0.800, z(0.385)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.330, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.430, 0.560, z(0.560)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # Eyes: small, on top of six-sided knobs that look outwards and up.
    normal = unit(EYE["towards"])
    x, y, d = EYE["at"]
    spot = np.array([x, y, z(d)])
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height, spread=1.0):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        flat = radius * spread * np.array([np.cos(angle), np.sin(angle)])
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * flat * (1, -1), tuple(flat)

    angles = np.radians(np.arange(6) * 60 + 30)
    outer = [eye_point(EYE["foot"], a, -0.050, 1.3) for a in angles]
    inner = [eye_point(EYE["top"], a, EYE["height"]) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [([outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]], True) for j in range(6)]
        faces += [([inner[j] for j in quad], False) for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face, rim in faces:
            centre = np.mean([p for p, _, _ in face], axis=0)
            outward = centre - (spot - 0.05 * normal) if rim else normal
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=outward * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    # Warts that stand off the skin: low three-sided pyramids, not in the same places on both sides.
    for i, k, size, side in ((5.55, 2.6, 0.20, 1), (6.45, 3.2, 0.17, 1), (9.45, 2.5, 0.24, 1),
                             (9.5, 2.5, 0.24, -1)):
        add_wart(body, loft, corner, i, k, size, side)

    # Ragged skin along the lower edge of the cheek and round the chin.
    at = lambda d, y: np.array([wall(loft, d, y) - 0.015, y, z(d)])
    cheek = [at(0.72, 0.300), at(1.10, 0.260), at(1.48, 0.300)]
    add_fringe(body, cheek, [cheek[0] + (0.10, -0.11, -0.03), cheek[1] + (0.12, -0.12, 0.02), cheek[2] + (0.12, -0.10, 0.06)], 0.0, 0.80, True)
    beard = [chin.rings[i][3] * 0.32 + chin.rings[i][4] * 0.68 for i in range(4)]
    beard = [p * (0.97, 1, 1) + (0, 0, 0.01) for p in beard]
    away = [(0.0, -0.10, -0.12), (0.05, -0.10, -0.10), (0.09, -0.10, -0.07), (0.12, -0.08, -0.02)]
    add_fringe(jaw, beard, [q + a for q, a in zip(beard, away)], 0.30, 0.80, True)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2")):
        add_thick(model.mesh(bone), parts[name], name)
        model.far[bone] = Mesh()
        parts[name].add_to(model.far[bone], corner=LAYOUT[name], island=name, mirrored=True, **midline)
    for name, bone in (("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for side in ("right", "left"):
        parts["pelvic"].add_to(model.mesh(f"pelvic_{side}"), PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS, DENSITY, LAYOUT["pelvic"], "pelvic", outward=(0.1, 1, 0),
                               mirror=side == "left", mirrored=side == "left")
        add_pectoral(model.mesh(f"pectoral_{side}"), parts["pectoral"], side == "left")
        far = model.far[f"pectoral_{side}"] = Mesh()
        add_pectoral(far, parts["pectoral"], side == "left", rows=(0.0, 1.0), columns=(0, 6, 12, 18))

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["top"] * 0.8, a, EYE["height"] * 0.35)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw", "pelvic_left", "pelvic_right"), tolerance=0.034)
    # The lower jaw is the face of this fish, so it stays, as a shield of a few faces.
    far = model.far["jaw"]
    for i, j in ((0, 2), (2, 4)):
        for k, m in ((1, 3), (3, 4)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                far.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                        inside=(0, 0.45, z(0.60)), island="jaw", mirrored=True)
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


def add_wart(mesh, loft, corner, ring, k, size, side):
    """A pyramid on the skin at a place between the rings and points of the loft, wearing the texels it stands on."""
    def place(r, s):
        i, j = int(r), int(s)
        a, b = r - i, s - j
        blend = lambda grid: (np.asarray(grid[i][j]) * (1 - a) + np.asarray(grid[i + 1][j]) * a) * (1 - b) + (np.asarray(grid[i][j + 1]) * (1 - a) + np.asarray(grid[i + 1][j + 1]) * a) * b
        return blend(loft.rings), blend(loft.flat) + corner
    centre, uv = place(ring, k)
    along = place(ring + 0.1, k)[0] - centre
    down = place(ring, k + 0.1)[0] - centre
    normal = unit(np.cross(along, down))
    if normal @ (centre - (0, 0.5, centre[2])) < 0:
        normal = -normal
    foot = []
    for angle in np.radians([90, 210, 330]):
        r, s = ring + 0.1 * size * np.cos(angle) / np.linalg.norm(along), k + 0.1 * size * np.sin(angle) / np.linalg.norm(down)
        p, at = place(r, s)
        foot.append((p - 0.03 * normal, at))
    flip = np.array([side, 1, 1])
    peak = centre + normal * size * 0.24
    for (a, uva), (b, uvb) in zip(foot, foot[1:] + foot[:1]):
        mesh.add([a * flip, b * flip, peak * flip], [uva, uvb, uv], inside=(centre - normal * 0.1) * flip, island="skin", mirrored=True)


def add_fringe(mesh, foot, tips, start, length, first):
    """Hangs a stretch of the fringed strip along the points `foot`, reaching to `tips`, on both sides of the fish."""
    height = FRINGE[1]
    corner = np.array(LAYOUT["fringe"], float) + 1
    foot, tips = np.asarray(foot, float), np.asarray(tips, float)
    way = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(foot, axis=0), axis=1))])
    at = start + length * way / way[-1]
    for i in range(len(foot) - 1):
        corners = [(foot[i], at[i], 0.0), (foot[i + 1], at[i + 1], 0.0), (tips[i + 1], at[i + 1], height), (tips[i], at[i], height)]
        for side in (1, -1):
            points = [p * (side, 1, 1) for p, _, _ in corners]
            normal = np.cross(points[1] - points[0], points[3] - points[0])
            outward = normal if normal[1] > 0 else -normal  # lit from above, as the skin around it
            mesh.add(points, [corner + DENSITY * np.array([a, b]) for _, a, b in corners], outward=outward, island="fringe",
                     attrs=[(a, b) for _, a, b in corners], mirrored=side < 0 or not first)


def add_thick(mesh, fin, name):
    """The dorsal fin is no thin sheet but a fleshy crest: two sheets that lean against each other and cross below the tips of the spines."""
    for a, b in zip(fin.columns, fin.columns[1:]):
        for side in (1, -1):
            foot = lambda ray: 0.120 * np.interp(fin.rays[ray, 0, 0], [1.34, 1.56, 2.6, 3.5], [0.05, 1.0, 0.9, 0.35])
            corners = [(fin.inner[a], foot(a)), (fin.inner[b], foot(b)), (fin.outer[b], -0.030), (fin.outer[a], -0.030)]
            mesh.add([(side * x, y, z(d)) for (d, y), x in corners], [fin.pixel(pq, DENSITY, LAYOUT[name]) for pq, _ in corners],
                     outward=(side, 0.2, 0), island=name, attrs=[tuple(pq) for pq, _ in corners], mirrored=side < 0)


def add_pectoral(mesh, fin, left, rows=(0.0, 0.48, 1.0), columns=None):
    """The huge pectoral falls from the shoulder to the ground and lies there round the fish like a skirt."""
    flip = np.array([-1.0 if left else 1.0, 1, 1])
    columns = fin.columns if columns is None else columns

    def place(ray, share):
        s = ray / (PECTORAL_RAYS - 1)
        x, y, d = (np.interp(s, PECTORAL_FOOT[0], [p[i] for p in PECTORAL_FOOT[1]]) for i in range(3))
        way = np.radians(np.interp(s, *PECTORAL_WAY))
        length = np.linalg.norm(fin.outer[ray] - fin.inner[ray])
        height = lambda t: GROUND + (y - GROUND) * (1 - t) ** 2.0 + 0.012 * t * s  # rays do not lie in one plane
        run, last = -0.05, 0.0
        for t in np.linspace(0, share, 25)[1:]:
            run += np.sqrt(max((length * (t - last)) ** 2 - (height(t) - height(last)) ** 2, 0))
            last = t
        pq = fin.inner[ray] + (fin.outer[ray] - fin.inner[ray]) * share
        return np.array([x + run * np.cos(way), height(share), z(d) + run * np.sin(way)]), pq

    for a, b in zip(columns, columns[1:]):
        for near, far in zip(rows, rows[1:]):
            corners = [place(a, near), place(b, near), place(b, far), place(a, far)]
            mesh.add([p * flip for p, _ in corners], [fin.pixel(pq, DENSITY, LAYOUT["pectoral"]) for _, pq in corners],
                     outward=np.array([0.5, 0.9, 0.0]) * flip, island="pectoral", attrs=[tuple(pq) for _, pq in corners], mirrored=left or len(rows) < 3)


# ---------------------------------------------------------------------------------------------
# Texture. The skin is a crust: one painter lays it over every part, in texels, so that the patches have the same size everywhere.

BROWN = (128, 98, 74)
GREY = (166, 150, 130)
MAROON = (134, 66, 62)
UMBER = (84, 62, 52)
PINK = (208, 122, 136)
ORANGE = (236, 134, 52)
YELLOW = (222, 186, 96)
CREAM = (222, 208, 172)


def clouds(a, b, seed, cell, reach, chance, fray=0.5):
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
            size = reach * (0.55 + 0.7 * big)
            away = np.hypot((px - mx) * (0.8 + 0.5 * tall), py - my) / size
            depth = np.maximum(depth, (luck < chance) * np.clip(1 - away, 0, 1))
    rough = noise(a / reach * 2.6, b / reach * 2.6, seed + 20)
    return step(0.42, 0.56, 0.62 * np.sqrt(depth) + (0.4 + fray) * (rough - 0.40))


def warts(a, b, cell, seed):
    """Rounded knobs side by side: 1 in the middle of each, 0 in the furrows between them; and a random number for each."""
    ix, iy = np.floor(a / cell), np.floor(b / cell)
    first, second, own = np.full(a.shape, 9.0), np.full(a.shape, 9.0), np.zeros(a.shape)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            mx, my = cx + 0.15 + 0.7 * paintkit.cell_random(cx, cy, seed), cy + 0.15 + 0.7 * paintkit.cell_random(cx, cy, seed + 1)
            away = np.hypot(a / cell - mx, b / cell - my)
            nearer = away < first
            second = np.where(nearer, first, np.minimum(second, away))
            own = np.where(nearer, paintkit.cell_random(cx, cy, seed + 2), own)
            first = np.where(nearer, away, first)
    return np.clip((second - first) / 0.55, 0, 1), own


def crust(a, b, seed=0, colourful=1.0):
    """The skin with all that grows on it: broad drifts of brown, grey and dark red, patches of pink, orange and
    yellow like coralline algae and sponges, and the warts. `a` and `b` are texels; colours change with whole knobs."""
    knob, own = warts(a, b, 6.5, seed + 300)
    drift = noise(a / 46, b / 46, seed + 1) + 0.35 * (noise(a / 15, b / 15, seed + 2) - 0.5) + 0.14 * (own - 0.5)
    red = noise(a / 40 + 7, b / 40, seed + 3) + 0.30 * (noise(a / 13, b / 13, seed + 4) - 0.5) + 0.14 * (own - 0.5)
    colour = ramp(drift, [0.22, 0.40, 0.56, 0.74], [UMBER, BROWN, (150, 126, 102), GREY])
    colour = mix(colour, MAROON, 0.66 * step(0.50, 0.70, red))
    colour = mix(colour, PINK, 0.82 * colourful * clouds(a, b, seed + 20, 44, 23, 0.55))
    colour = mix(colour, CREAM, 0.62 * clouds(a + 11, b, seed + 40, 46, 22, 0.50))
    colour = mix(colour, YELLOW, 0.66 * colourful * clouds(a, b + 9, seed + 60, 50, 17, 0.42))
    colour = mix(colour, ORANGE, 0.88 * colourful * clouds(a + 5, b + 3, seed + 80, 42, 14, 0.50, 0.3))
    colour = colour * (0.92 + 0.12 * knob + 0.10 * (own - 0.5))[..., None]
    return colour, knob


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour, _ = crust(xs, ys, 0)
    # both sides show the same texels: a patch on the middle of the back would become a figure
    colour = mix(colour, crust(xs, ys, 0, 0.0)[0], step(0.17, 0.08, t))
    # Form, painted softly and the same on both sides: the back lies in the light and wears the pale silt, the
    # lower flank glows a little, because the game lights it least; the belly on the ground is plain and pale.
    colour = mix(colour, (186, 172, 148), 0.24 * step(0.30, 0.05, t) * step(0.35, 0.6, noise(xs / 17, ys / 17, 31)))
    colour *= np.interp(k, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], [0.96, 1.00, 1.06, 1.05, 1.18, 1.38, 1.15, 1.0])[..., None]
    belly = step(5.7, 6.2, k) * (ring > MOUTH_RINGS)
    colour = mix(colour, mix(np.broadcast_to(np.array((196, 156, 122), float), colour.shape), (170, 116, 96), noise(xs / 14, ys / 14, 33)), 0.80 * belly)

    # Relief of the head. The saddle between the eyes and the pit behind it, the pit under each eye, the folds behind the mouth.
    hollow = lambda da, ya, ra, rb: step(1.0, 0.35, np.hypot((d - da) / ra, (y - ya) / rb))
    colour = mix(colour, UMBER, 0.55 * step(1.0, 0.35, np.hypot((d - 1.03) / 0.20, x / 0.27)) * (k < 2.2) * (d < 1.4))
    colour = mix(colour, (60, 42, 40), 0.74 * hollow(0.80, 0.86, 0.125, 0.125) * (k > 2.2) * (ring < 6))
    colour = mix(colour, CREAM, 0.25 * step(0.05, 0.02, np.abs(np.hypot((d - 0.80) / 0.155, (y - 0.85) / 0.17) - 1.0) * 0.16) * (k > 2.2) * (ring < 6) * step(0.40, 0.55, noise(xs / 7, ys / 7, 34)))
    fold = paintkit.polyline_distance(d, y, [(0.60, 0.92), (0.66, 0.66), (0.74, 0.40), (0.80, 0.20)])[0]
    colour = mix(colour, UMBER, 0.60 * step(0.050, 0.018, fold) * (k > 2.6) * (ring < 6))
    fold = paintkit.polyline_distance(d, y, [(1.12, 0.96), (1.20, 0.70), (1.12, 0.40), (1.00, 0.16)])[0]
    colour = mix(colour, UMBER, 0.42 * step(0.050, 0.018, fold) * (k > 2.6) * (ring < GILL_RING))
    # the upper lip: a ragged pale line above the slit of the mouth
    front = ring < MOUTH_RINGS
    colour = mix(colour, (70, 48, 44), 0.40 * front * step(3.35, 3.6, k) * step(4.35, 4.1, k))
    colour = mix(colour, (206, 188, 148), 0.55 * front * step(3.7, 2.8, ring) * step(4.2, 4.5, k) * step(0.26, 0.42, noise(xs / 4, ys / 4, 35)))
    # the edge of the gill cover, and its shadow on the shoulder, where the pectoral stands on a fleshy base
    colour *= (1 + 0.14 * step(GILL_RING - 0.20, GILL_RING - 0.06, ring) * (ring <= GILL_RING) * step(2.4, 3.0, k))[..., None]
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.48 * (behind > -0.5) * step(0.45, 0.02, behind) * step(2.0, 2.9, k) * step(6.6, 5.8, k))[..., None]
    # dark along the foot of the dorsal fin; the tail stalk darkens towards its fin
    colour *= (1 - 0.16 * step(0.05, 0.0, t) * (d > 1.35))[..., None]
    return mix(colour, UMBER, 0.40 * step(3.45, 3.75, d))


def paint_jaw(mask, attrs):
    """Pale ragged lip, a dark crease under it, and the encrusted shield of the chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    # the plane of symmetry lies on the left edge: patches that lean on it join to one across the chin
    colour, _ = crust(xs + 137, ys + 9, 540)
    colour *= np.interp(k, [1.0, 2.0, 3.0, 4.0, 5.0], [1.04, 1.12, 1.08, 1.06, 1.0])[..., None]
    colour = mix(colour, (70, 48, 44), 0.55 * step(1.75, 2.0, k) * step(2.35, 2.10, k) * step(0.25, 0.45, noise(xs / 6, ys / 6, 36)))
    colour = mix(colour, (226, 210, 164), 0.74 * step(1.75, 1.45, k) * step(0.10, 0.60, noise(xs / 5, ys / 5, 37)))
    colour = mix(colour, (176, 134, 108), 0.7 * step(4.0, 4.3, k))
    return colour * (1 - 0.35 * step(3.0, 3.8, ring))[..., None]


def paint_eye(mask, attrs):
    """A small dark eye with a gold rim in a ring of pale warts, on an encrusted knob."""
    a, b = attrs[..., 0], attrs[..., 1]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour, _ = crust(xs * 0.8, ys * 0.8, 700, 0.6)
    colour *= np.interp(radius, [0.08, 0.13, 0.28], [1.10, 1.04, 0.86])[..., None]
    ragged = 0.076 + 0.040 * (noise((angle / np.pi + 1) * 4, 0 * a, 71) - 0.5)
    colour = mix(colour, CREAM, 0.40 * (radius < ragged))
    colour *= np.interp(b, [-0.25, -0.05, 0.05], [1.30, 1.12, 1.0])[..., None]  # the game lights the foot of the knob least
    eye = EYE["radius"]
    colour = np.where((radius < eye)[..., None], (128, 98, 58), colour)
    colour = np.where((radius < eye * 0.80)[..., None], (16, 13, 16), colour)
    glint = np.maximum(np.abs(a + 0.015), np.abs(b - 0.015)) < 0.0055
    return np.where(glint[..., None], (196, 198, 192), colour)


def paint_fringe(a, b):
    """Small leaves of skin side by side, of different length and colour."""
    span, height = FRINGE
    cell = 0.150
    column = np.floor(a / cell)
    share = a / cell - column - 0.5
    r1, r2 = (paintkit.cell_random(column, 0 * column, 95 + i) for i in range(2))
    out = b / height  # 0 where it hangs from the skin
    size = 0.50 + 0.50 * r1
    half = np.interp(out / size, [0.0, 0.4, 0.8, 1.0], [0.50, 0.46, 0.36, 0.16])
    tip = np.where((r2 < 0.25)[..., None], (196, 118, 66), np.where((r2 < 0.50)[..., None], (166, 144, 116), (150, 92, 84)))
    colour = mix(np.broadcast_to(np.array((122, 88, 72), float), (*a.shape, 3)), tip, np.clip(out / size, 0, 1))
    return colour, ((np.abs(share) < half) & (out <= size)) | (out < 0.14)


def paint_crest(m, p, q, xs, ys, seed, spiny):
    """The dorsal fin: the same crust as the body, drawn into a knob over every spine; the soft hind part has a dark band and a pale edge."""
    colour, _ = crust(xs + 60, ys + 30, seed, 0.9)
    colour *= (0.86 + 0.22 * m.along)[..., None]
    if spiny:
        number = np.round(m.position * (SPINES - 1))
        knob = (m.ray < np.interp(m.along, [0.0, 0.6, 1.0], [0.024, 0.040, 0.044]))
        colour = mix(colour, np.where((number % 4 == 1)[..., None], (214, 128, 66), (206, 190, 152)), 0.62 * knob * step(0.62, 0.82, m.along))
        colour = mix(colour, UMBER, 0.34 * step(0.6, 0.9, 1 - np.abs(2 * m.across - 1)) * step(0.3, 0.6, m.along))
        limit = np.interp(np.abs(m.across - 0.5), [0.0, 0.25, 0.5], [0.70, 0.80, 1.0])
        return colour, m.inside & (m.along <= limit) | knob & (m.along <= 1.0)
    colour = mix(colour, UMBER, 0.60 * step(0.55, 0.72, m.along) * step(0.95, 0.86, m.along))
    colour = mix(colour, (212, 198, 166), 0.74 * step(0.84, 0.92, m.along))
    colour = mix(colour, (178, 146, 112), 0.30 * (m.ray < 0.012))
    return colour, m.inside & (m.along <= 1 - 0.09 * np.sin(np.pi * m.across))


def paint_pectoral(m, p, q, xs, ys):
    """Fleshy fan: crust near the body, wavy pale bands across dark rays, and a tan rim whose thick rays end in blunt lobes."""
    colour, _ = crust(xs + 90, ys + 70, 800, 0.8)
    outer = step(0.30, 0.55, m.along + 0.16 * (noise(m.position * 7, 0 * p, 41) - 0.5))
    band = np.cos(2 * np.pi * (m.along * 4.2 + 0.55 * noise(m.position * 9, m.along * 2, 42)))
    web = mix(np.broadcast_to(np.array((104, 76, 60), float), (*p.shape, 3)), (190, 164, 122), 0.70 * step(0.0, 0.7, band) * step(0.28, 0.50, noise(p * 7, q * 7, 43)))
    colour = mix(colour, web, 0.80 * outer)
    rim = step(0.80, 0.86, m.along)
    colour = mix(colour, ramp(m.along, [0.80, 0.90, 1.0], [(156, 98, 60), (190, 128, 78), (216, 164, 110)]), 0.92 * rim)
    # the furrows between the rays
    furrow = step(0.30, 0.46, np.abs(np.abs(m.across - 0.5) - 0.5) * 1.0)
    colour *= (1 - 0.26 * furrow * step(0.25, 0.6, m.along))[..., None]
    colour *= (1 - 0.30 * step(0.10, 0.0, m.along))[..., None]
    return colour, m.inside & (m.along <= 1 - 0.10 * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 6)


def paint_soft(m, p, q, xs, ys, seed):
    """Tail, anal and pelvic fins: crust at the foot, a pale band, a dark one and a pale edge."""
    colour, _ = crust(xs + 20, ys + 50, seed, 0.7)
    at = m.along + 0.10 * (noise(m.position * 8, 0 * p, seed + 5) - 0.5)
    bands = ramp(at, [0.18, 0.30, 0.44, 0.52, 0.84, 0.90, 1.0], [(120, 90, 70), (204, 178, 136), (204, 176, 130), (96, 68, 58), (108, 74, 60), (214, 196, 160), (220, 204, 170)])
    colour = mix(colour, bands, 0.84 * step(0.10, 0.28, at))
    colour = mix(colour, (190, 146, 104), 0.34 * (m.ray < 0.013))
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {
    "dorsal_1": lambda *a: paint_crest(*a, 900, True),
    "dorsal_2": lambda *a: paint_crest(*a, 900, False),
    "anal": lambda *a: paint_soft(*a, 1000),
    "caudal": lambda *a: paint_soft(*a, 1100),
    "pectoral": paint_pectoral,
    "pelvic": lambda *a: paint_soft(*a, 1200),
}


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (206, 160, 130)), ("gills", (72, 46, 42))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "fringe", WIDTH, HEIGHT)
    sheet, solid = paint_fringe(attrs[..., 0], attrs[..., 1])
    colour[mask], alpha[mask] = sheet[mask], solid[mask]
    grid_y, grid_x = np.mgrid[0:HEIGHT, 0:WIDTH]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, grid_x[box], grid_y[box])
        inside = True if name == "dorsal_1" else within(p, q, fin)
        if name.startswith("dorsal"):  # the foot of the crest is solid, as the simpler skin seen from afar lies lower than the back
            fin_alpha = fin_alpha | (q < top(p) + 0.02)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Lying still as a stone: only the breath moves the jaw and, barely, the gill covers.
    idle = animkit.Clip(4.0, 40)
    breath = lambda phase: max(0.0, animkit.sine(phase)) ** 1.5
    idle.rotate("jaw", lambda phase: (2.6 * breath(phase), 0, 0))
    idle.track("body", "scale", lambda phase: (1 + 0.018 * max(0.0, animkit.sine(phase, 1, 100)) ** 1.5, 1, 1))
    clips["idle"] = idle

    # Clumsy, just above the ground: short beats of the hind body, while the broad fans row.
    swim = animkit.Clip(1.25, 24)
    animkit.yaw_wave(swim, [("body", -3.0, 0), ("rear", 9.0, 55), ("tail", 12.0, 110), ("caudal_fin", 14.0, 165)], 2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 10 * animkit.sine(phase, 2)), s * (6 + 12 * animkit.sine(phase, 2, 90))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (-5 + 4 * animkit.sine(phase, 2, 60), s * 12, 0))
    swim.track("root", "position", lambda phase: (0, 0.26 + 0.06 * animkit.sine(phase, 2, 40), 0))
    clips["swim"] = swim

    # A sudden burst: five hard beats a second, the crest laid down, the fans folded back against the body.
    dart = animkit.Clip(0.2, 12)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("rear", 14.0, 55), ("tail", 17.0, 110), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 22, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.35, 0.9, 1))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 24, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.6, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.85, 1))
    dart.hold("root", "position", (0, 0.24, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.25 + 0.22 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -16), ("tail", -20), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 12 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.12, 1, 1))
    flop.hold("pelvic_left", "scale", (0.30, 1, 1))
    flop.hold("pectoral_right", "scale", (0.45, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 20 - 20 * max(0.0, curl(phase)), 0))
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
