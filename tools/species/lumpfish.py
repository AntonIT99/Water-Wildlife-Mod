"""Lumpfish (Cyclopterus lumpus): model, three textures and animations.

    python tools/species/lumpfish.py            writes the five asset files
    python tools/species/lumpfish.py --layout   writes textures that show the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the lips to the edge
of the tail fin. Lengths below are `d`, units behind the lips; heights are `y` above the ground the fish
holds on to with its sucker, the lowest point of the body. The outline and the fins are measured on a
photograph of a whole female taken exactly from the side: depth with the crest 48 % of the total length,
eye at 6 %, crest highest at 34 %, second dorsal and anal fin from 64 to 77 %, tail stalk 10 %. Breadth,
face and sucker follow photographs of living fish from the front and from below.

One model carries three textures: females are blue-green with a pale belly, males in breeding colours
orange-red below and on all fins, with a brick-brown back; the young, up to about 10 cm, are golden yellow with
brown dots and knobs and a silvery streak through the eye.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "lumpfish"
TEXTURES = {"female": NAME, "male": f"{NAME}_male", "young": f"{NAME}_young"}
WIDTH, HEIGHT = 512, 256
DENSITY = 56        # texels per unit: a texel is about 1.1 mm of fish
EYE_DENSITY = 92
LENGTH = 6.4


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Half cross-sections of the trunk, nine points from the middle of the crest to the middle of the belly:
# the crest and its rounded edge (0, 1), its foot (2), the ridge of the shoulder (3), a hollow (4), the ridge of
# the flank (5), the side of the belly (6), the ridge along its edge (7), its middle (8).
TRUNK = Profile(("top", "x1", "x2", "y2", "x3", "y3", "x4", "y4", "x5", "y5", "x6", "y6", "x7", "y7", "bot"), [
    (0.92, 2.40, 0.13, 0.36, 2.20, 0.82, 2.04, 0.88, 1.64, 0.98, 1.26, 0.97, 0.66, 0.58, 0.36, 0.32),
    (1.28, 2.70, 0.13, 0.36, 2.40, 0.82, 2.06, 0.88, 1.64, 0.98, 1.26, 1.03, 0.60, 0.64, 0.23, 0.18),
    (1.65, 2.90, 0.14, 0.37, 2.50, 0.85, 2.10, 0.91, 1.66, 1.01, 1.26, 1.09, 0.56, 0.74, 0.15, 0.10),
    (2.20, 3.07, 0.14, 0.37, 2.56, 0.85, 2.10, 0.92, 1.66, 1.02, 1.25, 1.11, 0.54, 0.79, 0.12, 0.06),
    (2.90, 2.96, 0.13, 0.35, 2.46, 0.79, 2.03, 0.86, 1.62, 0.96, 1.24, 1.05, 0.55, 0.76, 0.12, 0.05),
    (3.28, 2.90, 0.12, 0.32, 2.36, 0.71, 1.97, 0.77, 1.60, 0.87, 1.23, 0.95, 0.56, 0.67, 0.15, 0.07),
    (3.42, 2.62, 0.11, 0.28, 2.28, 0.66, 1.94, 0.72, 1.58, 0.83, 1.23, 0.90, 0.57, 0.62, 0.17, 0.09),
    (3.76, 2.64, 0.10, 0.25, 2.20, 0.56, 1.87, 0.62, 1.54, 0.70, 1.23, 0.75, 0.63, 0.50, 0.26, 0.17),
    (4.12, 2.40, 0.07, 0.20, 2.10, 0.42, 1.78, 0.48, 1.49, 0.54, 1.21, 0.55, 0.79, 0.35, 0.44, 0.36),
    (4.50, 2.02, 0.05, 0.16, 1.83, 0.31, 1.59, 0.35, 1.39, 0.39, 1.20, 0.36, 0.88, 0.23, 0.63, 0.57),
    (4.92, 1.61, 0.00, 0.12, 1.54, 0.20, 1.42, 0.235, 1.31, 0.25, 1.19, 0.225, 1.01, 0.13, 0.88, 0.84),
    (5.20, 1.56, 0.00, 0.10, 1.51, 0.155, 1.40, 0.175, 1.30, 0.185, 1.19, 0.165, 1.01, 0.10, 0.89, 0.86),
    (5.47, 1.63, 0.00, 0.08, 1.57, 0.12, 1.44, 0.135, 1.32, 0.14, 1.19, 0.125, 0.97, 0.07, 0.82, 0.77),
])
JOINTS = (4.12, 5.47)       # body | tail | caudal fin
AXIS = 1.20                 # height of the middle of the tail
# Rings of the trunk and how far the bony knobs lift crest, shoulder, flank and edge of the belly there:
# every other ring runs through knobs, those between through the dips.
RINGS = [
    (1.62, 0.05, 0.04, 0.025, 0.01),
    (1.95, -0.05, -0.02, -0.01, 0.00),
    (2.28, 0.07, 0.04, 0.025, 0.04),
    (2.62, -0.05, -0.02, -0.01, -0.02),
    (2.96, 0.06, 0.04, 0.025, 0.04),
    (3.28, 0.02, -0.02, -0.01, -0.02),
    (3.42, -0.02, 0.00, 0.01, 0.01),
    (3.76, 0.05, 0.04, 0.025, 0.04),
    (4.12, 0.00, -0.01, -0.01, -0.01),
    (4.50, 0.00, 0.02, 0.02, 0.00),
    (4.92, 0.00, 0.00, 0.00, 0.00),
    (5.20, 0.00, 0.00, 0.00, 0.00),
    (5.47, 0.00, 0.00, 0.00, 0.00),
]
POINTS = 9      # of a half ring
WIDEST = 5      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. On rings 0 to 2 the upper jaw has a crease (4), a thick lip
# (5) and the lip's lower edge (6). Point 3 is the brow, from which the ridge of the shoulder runs back.
HEAD = [
    [(0.340, 0.000, 1.930), (0.240, 0.000, 1.840), (0.170, 0.000, 1.740), (0.125, 0.000, 1.640), (0.120, 0.000, 1.590),
     (0.010, 0.000, 1.470), (0.055, 0.000, 1.320), (0.150, 0.000, 1.320), (0.220, 0.000, 1.330)],
    [(0.430, 0.000, 2.010), (0.370, 0.150, 1.980), (0.280, 0.270, 1.890), (0.210, 0.335, 1.730), (0.185, 0.360, 1.555),
     (0.075, 0.400, 1.425), (0.115, 0.370, 1.270), (0.200, 0.180, 1.290), (0.250, 0.000, 1.310)],
    [(0.560, 0.000, 2.110), (0.520, 0.200, 2.090), (0.430, 0.390, 2.020), (0.320, 0.530, 1.880), (0.290, 0.610, 1.470),
     (0.235, 0.650, 1.300), (0.280, 0.610, 1.140), (0.330, 0.300, 1.200), (0.360, 0.000, 1.230)],
    # behind the corner of the mouth: the last points are the throat
    [(0.720, 0.000, 2.215), (0.710, 0.210, 2.190), (0.690, 0.460, 2.110), (0.660, 0.740, 1.960), (0.640, 0.800, 1.480),
     (0.570, 0.810, 1.150), (0.500, 0.700, 0.800), (0.450, 0.400, 0.650), (0.430, 0.000, 0.610)],
    [(0.980, 0.000, 2.430), (0.980, 0.180, 2.385), (0.970, 0.420, 2.245), (0.960, 0.815, 2.010), (0.960, 0.880, 1.560),
     (0.930, 0.930, 1.180), (0.840, 0.910, 0.720), (0.760, 0.580, 0.500), (0.720, 0.000, 0.460)],
]
GILL = (1.300, 1.300, 1.280, 1.240, 1.270, 1.300, 1.180, 0.980, 0.920)      # `d` of the points of the edge of the gill cover
STEP = (0.0, 0.0, 0.0, 0.0, 0.012, 0.050, 0.045, 0.012, 0.0)                # how far it stands out from the shoulder


def top(d):
    return TRUNK("top", d)


def bot(d):
    return TRUNK("bot", d)


def section(ds, crest=0.0, shoulder=0.0, flank=0.0, belly=0.0):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    points = [(0.0, top(ds[0])), (TRUNK("x1", ds[1]), top(ds[1]) - 0.055 * (TRUNK("x1", ds[1]) > 0)), *((TRUNK(f"x{k}", ds[k]), TRUNK(f"y{k}", ds[k])) for k in range(2, 8)), (0.0, bot(ds[8]))]
    ring = np.array([(x, y, z(d)) for (x, y), d in zip(points, ds)])
    ring[0, 1] += crest
    ring[1, 1] += crest
    ring[3] += (shoulder, 0.4 * shoulder, 0)
    ring[5] += (flank, 0, 0)
    ring[7] += (belly, -0.3 * belly, 0)
    return ring


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = section(GILL)
    cover = shoulder + np.stack([STEP, np.zeros(POINTS), np.zeros(POINTS)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[1]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.06, 0.06, 0.13, 0.19, 0.21, 0.22, 0.19, 0.11, 0.06)
    return [*head, cover, shoulder, *(section(*ring) for ring in RINGS), end]


MOUTH_RINGS, GILL_RING, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 15, 19
EYE = dict(d=0.430, y=1.700, radius=0.165)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2
# The bony knobs of the three rows: where along the ridges they are painted, and their size.
KNOBS = {3: [(d, 0.055) for d in (0.98, 1.30, 1.62, 1.95, 2.28, 2.62, 2.96, 3.36, 3.76, 4.08)],
         5: [(d, 0.068) for d in (1.62, 1.95, 2.28, 2.62, 2.96, 3.36, 3.76, 4.12, 4.50, 4.82)],
         7: [(d, 0.075) for d in (2.28, 2.62, 2.96, 3.36, 3.76)]}

# The sucker: a flat round disc under the breast.
DISC = dict(d=1.720, radius=0.540)
DISC_SIDES = 10

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "pectoral": (334, 20), "caudal": (336, 146), "dorsal": (396, 2), "anal": (396, 153), "jaw": (455, -23), "disc": (440, 81),
          "eye": (396, 56), "mouth": (504, 246), "gills": (496, 246)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


PECTORAL_RAYS = 20


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    tips = along_contour([(4.42, 2.500), (4.72, 2.480), (4.96, 2.300), (5.09, 2.020), (5.09, 1.780), (5.01, 1.640)], 10)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(4.16, 4.90, 10), tips)]
    tips = along_contour([(4.36, 0.170), (4.64, 0.105), (4.90, 0.190), (5.04, 0.420), (5.06, 0.640), (4.98, 0.800)], 10)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(np.linspace(4.14, 4.90, 10), tips)]
    # Tail fin: a fan with a nearly straight end.
    half = along_contour([(LENGTH, 0.0), (LENGTH - 0.005, 0.28), (LENGTH - 0.040, 0.53), (LENGTH - 0.120, 0.76), (LENGTH - 0.280, 0.900)], 6)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((5.50, AXIS + 0.390 * s), t) for s, t in zip(np.linspace(-1, 1, 11), tips)]
    # The pectoral is spread out flat here; `add_pectoral` tells how it stands on the fish. First ray on top.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0, 1], [40, -50]))
    reach = np.interp(share, [0.0, 0.10, 0.25, 0.45, 0.62, 0.80, 1.0], [0.78, 0.92, 1.00, 0.95, 0.80, 0.58, 0.36])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.50, -0.50, PECTORAL_RAYS), turn, reach)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 4, 6, 9], embed=0.08),
        "anal": Fin(anal[::-1], [0, 3, 5, 7, 9], embed=0.08),
        "caudal": Fin(caudal, [0, 2, 5, 8, 10], embed=0.10),
        "pectoral": Fin(pectoral, PECTORAL_COLUMNS, embed=0.06),
    }


# How the pectoral stands on the right side: for the ray at each column its base (x, y, d) and its direction.
# The base runs from the middle of the flank down behind the gill opening and on under the throat, where the
# short, thick rays point outwards and down beside the sucker.
PECTORAL_COLUMNS = [0, 4, 8, 12, 16, 19]
PECTORAL_BASE = [(0.950, 1.020, 1.360), (0.965, 0.780, 1.330), (0.920, 0.540, 1.270), (0.820, 0.350, 1.190), (0.660, 0.215, 1.090), (0.500, 0.180, 0.990)]
PECTORAL_WAY = [(0.62, 0.34, 0.70), (0.80, 0.10, 0.60), (0.88, -0.16, 0.44), (0.90, -0.32, 0.22), (0.86, -0.34, -0.06), (0.70, -0.40, -0.40)]
GROUND = 0.015
PECTORAL_PIVOT = np.array([0.900, 0.560, z(1.270)])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its roll, the crease under it, side of the chin, middle of the chin.
JAW = [
    [(0.200, 0.000, 1.130), (0.110, 0.000, 1.305), (0.000, 0.000, 1.190), (0.085, 0.000, 1.060), (0.120, 0.000, 0.880), (0.230, 0.000, 0.720)],
    [(0.240, 0.000, 1.110), (0.170, 0.340, 1.260), (0.065, 0.395, 1.140), (0.145, 0.365, 1.015), (0.185, 0.310, 0.830), (0.270, 0.000, 0.670)],
    [(0.380, 0.000, 1.020), (0.330, 0.560, 1.130), (0.255, 0.640, 1.020), (0.310, 0.635, 0.900), (0.360, 0.580, 0.730), (0.420, 0.000, 0.570)],
    [(0.640, 0.000, 0.960), (0.600, 0.700, 1.060), (0.590, 0.765, 0.970), (0.610, 0.775, 0.830), (0.640, 0.740, 0.680), (0.680, 0.000, 0.500)],
]
JAW_PIVOT = np.array([0.0, 1.000, z(0.620)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.20, 0))
    body = model.bone("body", "root", (0, 1.20, z(2.20)))
    tail = model.bone("tail", "body", middle(JOINTS[0]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[1]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("second_dorsal_fin", "tail", (0, top(4.16), z(4.16)))
    model.bone("anal_fin", "tail", (0, bot(4.14), z(4.14)))
    model.bone("pectoral_left", "body", PECTORAL_PIVOT * (-1, 1, 1))
    model.bone("pectoral_right", "body", PECTORAL_PIVOT)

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
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.3 if i == 0 else 0.1 if i < 3 else 0.0)

    # Unrolled, the front of the snout folds over itself; pull its corners apart.
    loft.flat[0][0] += (-7.0, -14.0)
    loft.flat[0][1] += (-3.0, -8.0)
    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:  # palate and back of the mouth
            lining = "mouth" if i < 2 else "gills"  # the last of it is seen as a crease between chin and throat
            mesh.add(points, patch(lining), outward=(0, -1, -0.3), island=lining)
        elif i == GILL_RING:            # the edge of the gill cover
            if 2 < k < 7:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.92, 0.96, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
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
            inside = (0, float(np.mean([(ring[1][2] + ring[5][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.25 if i == 0 else 0.1))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Eyes: an eight-sided dome under the brow, bulging sideways and a little forward.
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.020) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.100) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # The sucker: its rim, and the flat face that holds on to the ground. Nobody sees its left and right half at once with
    # the rest of the fish, but it is not symmetrical front to back, so it has a texture of its own.
    size = DISC["radius"]
    disc_corner = np.array(LAYOUT["disc"]) + 1 + size * 1.12 * DENSITY

    def disc_point(j, radius, y):
        angle = 2 * np.pi * (j + 0.5) / DISC_SIDES
        a, b = np.cos(angle), np.sin(angle)
        return np.array([radius * a, y, z(DISC["d"]) + radius * b]), a, b
    for j in range(DISC_SIDES):
        corners = [(*disc_point(j, size * 0.94, 0.0), 1.0), (*disc_point(j + 1, size * 0.94, 0.0), 1.0), (*disc_point(j + 1, size, 0.230), 1.12), (*disc_point(j, size, 0.230), 1.12)]
        body.add([p for p, *_ in corners], [disc_corner + size * DENSITY * r * np.array([a, b]) for _, a, b, r in corners],
                 inside=(0, 0.1, z(DISC["d"])), island="disc", attrs=[(a * r, b * r) for _, a, b, r in corners])
    for quad in ((0, 1, 2, 3), (0, 3, 4, 9), (4, 5, 8, 9), (5, 6, 7, 8)):
        corners = [disc_point(j, size * 0.94, 0.0) for j in quad]
        body.add([p for p, _, _ in corners], [disc_corner + size * DENSITY * np.array([a, b]) for _, a, b in corners], outward=(0, -1, 0), island="disc",
                 attrs=[(a, b) for _, a, b in corners])

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "second_dorsal_fin"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for side in ("right", "left"):
        add_pectoral(model.mesh(f"pectoral_{side}"), parts["pectoral"], side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.05, a, 0.100)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=0.026)
    # The lips are the brightest part of a male: from afar they stay as a wedge of a few faces.
    far = model.far["jaw"]
    for i in (0, 1):
        for k, m in ((1, 2), (2, 5)):
            corners = [(i, k), (i + 1, k), (i + 1, m), (i, m)]
            for side in (1, -1):
                far.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                        outward=(side * 0.5, 0.5 if k == 1 else -0.5, -0.8), island="jaw", mirrored=True)
    split_well(model.faces())
    for mesh in model.far.values():
        split_well(mesh.faces)
    return model, parts


def split_well(faces):
    """A quad is drawn as two triangles along the diagonal from its first corner. Of the two ways to split it, take the
    one that bulges outwards, the same on both sides of the fish, unless foreign texels would show because that
    diagonal leaves the quad on the texture."""
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def bulge(a, b):
        return round(float(np.hypot(a[0] + b[0], a[1] + b[1] - 2 * AXIS)), 6)
    for face in faces:
        if len(face.uvs) == 4:
            a, b, c, d = face.uvs
            here, there = turn(a, b, c) * turn(a, c, d) > 0, turn(b, c, d) * turn(b, d, a) > 0
            p = face.points
            if there and (not here or bulge(p[1], p[3]) > bulge(p[0], p[2])):
                face.points = face.points[1:] + face.points[:1]
                face.uvs = face.uvs[1:] + face.uvs[:1]
                if face.attrs is not None:
                    face.attrs = list(face.attrs[1:]) + list(face.attrs[:1])


def add_pectoral(mesh, fin, left):
    """The broad pectoral is no plane: its base winds round the breast, and its lower rays stop short of the ground."""
    flip = np.array([-1.0 if left else 1.0, 1, 1])

    def place(column, pq):
        ray = fin.columns[column]
        x, y, d = PECTORAL_BASE[column]
        root, way = np.array([x, y, z(d)]), np.asarray(pq) - fin.rays[ray, 0]
        reach = np.linalg.norm(way) * (-1 if np.dot(way, fin.rays[ray, 1] - fin.rays[ray, 0]) < 0 else 1)
        direction = unit(PECTORAL_WAY[column])
        lowest = (GROUND - root[1]) / np.linalg.norm(fin.outer[ray] - fin.rays[ray, 0])
        if direction[1] < lowest:
            direction = unit(direction * (1, 0, 1)) * np.sqrt(1 - lowest ** 2) + np.array([0, lowest, 0])
        return root + direction * reach

    for i, (a, b) in enumerate(zip(fin.columns, fin.columns[1:])):
        corners = [(i, fin.inner[a]), (i + 1, fin.inner[b]), (i + 1, fin.outer[b]), (i, fin.outer[a])]
        mesh.add([place(column, pq) * flip for column, pq in corners], [fin.pixel(pq, DENSITY, LAYOUT["pectoral"]) for _, pq in corners],
                 outward=np.array([0.5, 0.6, -0.6]) * flip, island="pectoral", attrs=[tuple(pq) for _, pq in corners], mirrored=left)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. The flanks get
# the least light in the game, so colours are painted lighter and more saturated than they are to appear.

LOOK = {
    # The skin by the points of the half ring, 0 the crest, 8 the middle of the belly.
    "female": dict(
        skin=[(114, 154, 160), (118, 160, 164), (124, 168, 170), (146, 194, 190), (114, 162, 166), (160, 208, 202), (206, 246, 230), (222, 252, 232), (232, 250, 232)],
        head=[(114, 154, 160), (120, 162, 166), (130, 176, 176), (144, 192, 188), (146, 194, 188), (176, 220, 208), (206, 246, 228), (222, 252, 230), (232, 250, 232)],
        cloud=(186, 226, 212), dark=(74, 112, 120), dot=(38, 62, 72), knob=(216, 244, 228), lip=(176, 216, 202), lip_dark=(100, 142, 142),
        jaw=[(162, 206, 192), (196, 236, 216), (222, 248, 228)], disc=((222, 200, 184), (170, 130, 124), (226, 186, 176)), fin=[(186, 222, 206), (208, 238, 218), (224, 246, 224)], ray=(74, 104, 104), ray_top=(116, 144, 134),
        frill=(228, 246, 218), iris=(146, 168, 162), ring=(206, 196, 140), skin_dark=(62, 94, 102), mouth=(150, 92, 92)),
    "male": dict(
        skin=[(154, 104, 84), (160, 104, 78), (172, 102, 70), (204, 110, 62), (182, 90, 56), (238, 112, 48), (255, 120, 40), (255, 112, 36), (255, 108, 40)],
        head=[(162, 100, 74), (174, 100, 66), (198, 104, 58), (224, 112, 54), (240, 112, 46), (255, 120, 42), (255, 118, 38), (255, 110, 36), (255, 108, 40)],
        cloud=(214, 126, 80), dark=(104, 62, 54), dot=(64, 34, 34), knob=(255, 172, 100), lip=(255, 150, 58), lip_dark=(200, 74, 32),
        jaw=[(252, 116, 42), (255, 130, 46), (255, 118, 40)], disc=((230, 180, 164), (184, 108, 108), (244, 150, 150)), fin=[(250, 96, 36), (252, 110, 42), (255, 140, 62)], ray=(176, 52, 28), ray_top=(208, 78, 36),
        frill=(255, 170, 70), iris=(206, 84, 76), ring=(255, 160, 80), skin_dark=(92, 48, 42), mouth=(170, 66, 58)),
    # `bump` colours the large knobs apart from the light edges, `streak` is the silvery line before and behind the eye, and
    # `speckle` strengthens the dots, which would be lost on a fish of a few centimetres.
    "young": dict(
        skin=[(184, 186, 52), (190, 194, 56), (206, 206, 60), (244, 212, 62), (250, 204, 54), (255, 214, 64), (255, 202, 52), (255, 206, 64), (255, 222, 104)],
        head=[(184, 188, 54), (192, 196, 58), (214, 210, 62), (240, 216, 62), (255, 208, 56), (255, 208, 58), (255, 206, 60), (255, 210, 76), (255, 222, 104)],
        cloud=(248, 232, 104), dark=(166, 146, 40), dot=(116, 70, 26), knob=(255, 240, 136), lip=(250, 222, 96), lip_dark=(190, 150, 46),
        jaw=[(250, 210, 62), (255, 222, 76), (255, 230, 104)], disc=((246, 224, 150), (196, 150, 76), (250, 214, 110)), fin=[(255, 202, 54), (255, 212, 76), (255, 228, 116)], ray=(190, 134, 36), ray_top=(214, 170, 64),
        frill=(255, 238, 136), iris=(226, 132, 44), ring=(255, 214, 110), skin_dark=(150, 104, 34), mouth=(186, 112, 78),
        bump=(134, 78, 44), streak=(224, 244, 255), speckle=1.7),
}


def girths():
    """Length of the skin from the middle of the back to every point of every half ring."""
    return np.array([np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1])))]) for ring in rings()])


def between(a, b, t):
    """Colours between two plain ones, for every texel of t."""
    return np.asarray(a, float) * (1 - t[..., None]) + np.asarray(b, float) * t[..., None]


def line(d, y, points, half, soft):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def dots(a, b, cell, seed, size):
    """One round dot in most cells of a net, out of line and of different size: strength 0..1."""
    ix, iy = np.floor(a / cell), np.floor(b / cell)
    result = np.zeros(np.shape(a))
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + ox, iy + oy
            r = [paintkit.cell_random(cx, cy, seed + i) for i in range(4)]
            away = np.hypot(a - (cx + 0.05 + 0.9 * r[0]) * cell, b - (cy + 0.05 + 0.9 * r[1]) * cell)
            result = np.maximum(result, (0.55 + 0.45 * r[3]) * step(1.25, 0.75, away / (size * (0.7 + 0.6 * r[2]))) * (r[3] > 0.2))
    return result


def paint_skin(look, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    lengths = girths()
    at_ring = np.arange(len(lengths))
    arc = t * np.interp(ring, at_ring, lengths[:, -1])  # distance from the middle of the back along the skin
    ridge = {i: np.interp(ring, at_ring, lengths[:, i]) for i in (3, 5, 7)}
    on_head = ring <= GILL_RING

    wave = 0.55 * (noise(d * 2.2, arc * 2.2, 1) - 0.5) + 0.25 * (noise(d * 5, arc * 5, 2) - 0.5)
    at = np.clip(k + wave * step(0.0, 1.0, k), 0, 8)
    trunk = ramp(at, np.arange(9), look["skin"])
    head = ramp(at, np.arange(9), look["head"])
    colour = mix(head, trunk, step(0.75, 1.35, d))

    # Clouds of darker and lighter skin, strong on the back and gone on the belly.
    above = step(6.3, 4.6, k)
    cloud = noise(d * 2.4 + 7, arc * 2.4, 11) * 0.65 + noise(d * 5.5, arc * 5.5, 12) * 0.35
    colour = mix(colour, look["dark"], 0.36 * step(0.52, 0.66, cloud) * above)
    colour = mix(colour, look["cloud"], 0.42 * step(0.46, 0.34, cloud) * above)

    # Form: a light upper edge on every ridge, and shadow in the hollow under it.
    for i, strength in ((3, 0.15), (5, 0.18), (7, 0.10)):
        off = arc - ridge[i]
        fade = step(0.45, 0.95, d) * step(5.2, 4.4, d)
        colour = mix(colour, look["knob"], strength * 1.8 * fade * step(0.17, 0.03, np.abs(off + 0.045)))
        colour *= (1 - strength * fade * step(0.0, 0.07, off) * step(0.42, 0.12, off))[..., None]
    colour *= (1 - 0.10 * step(0.9, 1.7, k) * step(2.6, 2.0, k) * step(1.0, 1.4, d) * step(3.6, 3.3, d))[..., None]  # foot of the crest

    # The small knobs of the skin: dark dots all over, faint on the belly.
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] / DENSITY  # laid out on the texture, they stay round on the front of the snout too
    fine = dots(xs, ys, 0.092, 30, 0.017)
    coarse = dots(xs, ys, 0.21, 40, 0.024)
    where = np.interp(k, [0, 5.0, 5.8, 6.6, 8], [1, 1, 0.55, 0.22, 0.12])
    colour = mix(colour, look["dot"], (0.42 * fine + 0.16 * coarse * (1 - fine)) * where * look.get("speckle", 1))

    # The large knobs of the three rows, and those along the crest: a light top with a dark foot.
    bump = look.get("bump", look["knob"])
    for i, knobs in KNOBS.items():
        for at_d, size in knobs:
            off_d, off_y = d - at_d, arc - ridge[i]
            away = np.hypot(off_d, off_y * 1.15) / size
            colour = mix(colour, look["dark"], 0.62 * step(1.9, 1.15, np.hypot(off_d, (off_y - 0.35 * size) * 1.1) / size))
            colour = np.where((away < 1.0)[..., None], between(bump, look["dark"], 0.45 * step(-0.2, 0.9, off_y / size)), colour)
    for at_d in (1.62, 2.28, 2.96, 3.24, 3.76):
        away = np.hypot(d - at_d, arc - 0.03)
        colour = mix(colour, bump, (0.9 if "bump" in look else 0.55) * step(0.09, 0.05, away))

    # Breast: a fringed fold of skin at the foot of the pectoral, and soft shade behind the gill cover.
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.34 * (behind >= 0) * step(0.55, 0.05, behind) * step(4.4, 5.0, k) * step(7.4, 6.6, k))[..., None]
    colour = mix(colour, look["fin"][0], 0.45 * step(1.62, 1.42, d) * (behind >= 0) * step(4.9, 5.5, k) * step(7.6, 7.0, k))

    # Gill cover: a soft light edge.
    colour = mix(colour, look["knob"], 0.40 * on_head * step(GILL_RING - 0.22, GILL_RING - 0.06, ring) * step(4.4, 5.0, k) * step(7.2, 6.4, k))

    # Fins stand in a darker line; the end of the tail takes over the colour of its fin.
    colour *= (1 - 0.20 * step(0.07, 0.02, arc) * (d > 4.15))[..., None]
    colour = mix(colour, look["fin"][0], 0.8 * step(5.42, 5.62, d))
    return mix(colour, paint_head(look, colour, x, y, d, k, ring), on_head)


def paint_head(look, colour, x, y, d, k, ring):
    """Lips, folds and nostrils over the colours of the skin."""
    around = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    side = (k > 2.4) & (ring > 1)
    colour = mix(colour, look["skin_dark"], 0.40 * step(1.75, 1.15, around) * side)
    colour = mix(colour, look["knob"], 0.40 * side * line(d, y, [(0.27, 1.90), (0.42, 1.965), (0.62, 1.945)], 0.020, 0.03))
    # a fold from the corner of the mouth back over the cheek
    fold = [(0.36, 1.10), (0.55, 1.02), (0.78, 0.98), (1.00, 1.02)]
    colour *= (1 - 0.26 * (ring > 2) * line(d, y, fold, 0.012, 0.05))[..., None]
    colour = mix(colour, look["knob"], 0.24 * (ring > 2) * line(d, y - 0.075, fold, 0.012, 0.035))
    if "streak" in look:
        for points in ([(0.66, 1.735), (0.90, 1.760), (1.16, 1.745)], [(0.10, 1.50), (0.17, 1.60), (0.24, 1.665)]):
            flank = (k > 1.0) * step(0.17, 0.21, np.abs(x))      # not across the front of the snout
            colour = mix(colour, look["skin_dark"], 0.35 * flank * line(d, y + 0.045, points, 0.018, 0.03))
            colour = mix(colour, look["streak"], 0.95 * flank * line(d, y, points, 0.026, 0.012))
    # nostrils: a short pale tube on each side of the snout
    tube = np.hypot(np.abs(x) - 0.245, y - 1.790)
    front = (ring < 1.9) & (k < 3.4)
    colour = mix(colour, look["skin_dark"], 0.60 * step(0.075, 0.050, np.hypot(np.abs(x) - 0.245, y - 1.775)) * front)
    colour = mix(colour, look["knob"], 0.95 * step(0.048, 0.036, tube) * front)
    # the thick upper lip
    jaw = ring < MOUTH_RINGS
    fade = step(MOUTH_RINGS - 0.35, MOUTH_RINGS - 0.95, ring)
    roll = ramp(k, [4.0, 4.35, 4.9, 5.5, 6.0], [look["lip_dark"], look["lip"], look["lip"], look["lip"], look["lip_dark"]])
    colour = mix(colour, roll, 0.90 * jaw * fade * step(3.95, 4.12, k))
    return colour


def paint_jaw(look, attrs):
    """A thick lip with a crease under it, and a plump chin with faint dots."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    lip = ramp(k, [1.0, 1.35, 2.0, 2.6, 3.0], [look["lip_dark"], look["lip"], look["lip"], look["lip"], look["lip_dark"]])
    chin = ramp(k, [3.0, 3.35, 4.0, 5.0], [look["lip_dark"], look["jaw"][0], look["jaw"][1], look["jaw"][2]])
    colour = np.where((k < 3.0)[..., None], lip, chin)
    colour = mix(colour, look["head"][5], step(1.75, 2.35, ring) * step(3.6, 2.9, k))  # runs out into the cheek
    return mix(colour, look["dot"], 0.22 * dots(d + 0.7 * x, y, 0.105, 50, 0.017) * step(3.2, 3.5, k))


def paint_eye(look, attrs):
    """A dark pupil with a thin light rim, a broad iris and a ring of skin round it."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    iris = np.array(look["iris"], float)
    colour = ramp(b, [-0.9, 0.0, 0.9], [iris * 1.12, iris, iris * 0.76])
    colour = mix(colour, look["skin_dark"], 0.35 * (noise((angle / np.pi + 1) * 6, 0 * a, 71) > 0.55) * (radius > 0.62))
    colour = np.where((radius < 0.58)[..., None], look["ring"], colour)
    colour = np.where((radius < 0.48)[..., None], (14, 18, 30), colour)
    colour = mix(colour, (44, 62, 92), 0.6 * (radius < 0.44) * step(0.05, -0.40, b))
    colour = np.where((radius > 0.86)[..., None], look["ring"], colour)
    colour = np.where((radius > 0.99)[..., None], look["skin_dark"], colour)
    colour = np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.21)) < 0.085)[..., None], (240, 246, 246), colour)
    return colour, radius <= 1.12


def paint_disc(look, a, b):
    """The sucker: pads round its edge, larger pads inside, wrinkled skin in the middle, and a rosy rim."""
    radius, angle = np.hypot(a, b), np.arctan2(b, a) / (2 * np.pi) + 0.5
    pad, seam, rim = look["disc"]
    colour = np.broadcast_to(np.array(pad, float), a.shape + (3,)).copy()
    for inner, outer, count, shift in ((0.80, 0.98, 26, 0.0), (0.46, 0.80, 12, 0.3)):
        band = (radius >= inner) & (radius < outer)
        at = angle * count + shift
        tone = paintkit.cell_random(np.floor(at) % count, 0 * at, 60 + count)
        edge = np.minimum(np.abs(at - np.round(at)) / count * 2 * np.pi * radius, np.minimum(np.abs(radius - inner), np.abs(radius - outer)))
        part = between(pad, 0.35 * np.array(seam) + 0.65 * np.array(pad), tone)
        colour = np.where(band[..., None], mix(part, seam, 0.75 * (edge < 0.018)), colour)
    centre = radius < 0.46
    colour = np.where(centre[..., None], between(pad, seam, 0.40 * step(0.52, 0.62, noise(a * 14, b * 14, 61))), colour)
    colour = np.where((radius >= 0.98)[..., None], rim, colour)
    return mix(colour, look["skin"][8], step(1.00, 1.05, radius))


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_fin(look, m, p, q, fin, name):
    """A fleshy fin: thick dark rays with lighter skin between them, which is notched at the edge."""
    pectoral = name == "pectoral"
    colour = ramp(m.along, [0.0, 0.5, 1.0], look["fin"])
    colour *= (1 + 0.10 * (noise(m.position * 14, m.along * 4, 80) - 0.5))[..., None]
    thick = 0.014 if pectoral else np.interp(m.along, [0.0, 0.7, 1.0], [0.026, 0.024, 0.017])
    ray = (m.ray < thick) & m.inside
    colour = mix(colour, ramp(m.along, [0.0, 0.6, 1.0], [look["ray"], look["ray"], look["ray_top"]]), 0.80 * ray)
    colour = mix(colour, look["skin"][4 if name == "dorsal" else 6 if name == "anal" else 5], 0.65 * step(0.26, 0.04, m.along))
    colour = mix(colour, look["dot"], 0.30 * dots(p, q, 0.095, 85, 0.017) * step(0.45, 0.20, m.along))
    notch = 0.05 * np.ones(p.shape)
    if pectoral:  # below, the ends of the rays stand free as a fringe
        notch = np.interp(m.position, [0.0, 0.5, 0.75, 1.0], [0.05, 0.08, 0.34, 0.46])
        colour = mix(colour, look["frill"], 0.70 * step(0.50, 0.75, m.position) * step(0.30, 0.75, m.along))
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across) ** 0.8) & within(p, q, fin)


def paint(form, model, parts):
    look, faces = LOOK[form], model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, a: paint_skin(look, mask, a)), ("jaw", lambda mask, a: paint_jaw(look, a)),
                          ("disc", lambda mask, a: paint_disc(look, a[..., 0], a[..., 1]))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", look["mouth"]), ("gills", look["skin_dark"])):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The large faces seen from afar cut the corners of the snout on the texture, so there the skin reaches further out.
    snout = slice(0, HEIGHT), slice(0, 60)
    colour[snout], alpha[snout] = paintkit.bleed(colour[snout], alpha[snout], 10)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(look, attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, fin in parts.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q = mask[box], attrs[box][..., 0], attrs[box][..., 1]
        fin_colour, fin_alpha = paint_fin(look, paintkit.FinMap(p, q, fin.rays), p, q, fin, name)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Sitting on the bottom, held by the sucker: the mouth breathes, the pectorals fan slowly one after the other.
    idle = animkit.Clip(3.6, 36)
    idle.rotate("jaw", lambda phase: (2.0 + 4.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (6 + 13 * animkit.sine(phase, 1, l)), s * (3 + 4 * animkit.sine(phase, 1, l + 90))))
    animkit.yaw_wave(idle, [("tail", 2.0, 0), ("caudal_fin", 4.0, 60)])
    clips["idle"] = idle

    # Clumsy: the lump of a body wobbles while only the tail and the rear fins beat, twice a second, and the pectorals paddle.
    swim = animkit.Clip(1.0, 24)
    swim.rotate("body", lambda phase: (1.2 * animkit.sine(phase, 1, 30), -1.8 * animkit.sine(phase, 2), 2.6 * animkit.sine(phase, 1)))
    animkit.yaw_wave(swim, [("tail", 9.0, 50), ("caudal_fin", 14.0, 120)], 2)
    for bone in ("second_dorsal_fin", "anal_fin"):
        swim.rotate(bone, lambda phase, s=1 if bone == "anal_fin" else -1: (0, 5 * animkit.sine(phase, 2, 100), s * 9 * animkit.sine(phase, 2, 90)))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (16 + 17 * animkit.sine(phase, 2)), s * (4 + 9 * animkit.sine(phase, 2, 90))))
    swim.track("root", "position", lambda phase: (0, 0.10 + 0.05 * animkit.sine(phase, 1, 40), 0))
    clips["swim"] = swim

    # As fast as it can, which is not much: four and a half beats a second, the pectorals laid back.
    dart = animkit.Clip(0.222, 12)
    dart.rotate("body", lambda phase: (0, -4.0 * animkit.sine(phase), 1.5 * animkit.sine(phase, 1, 60)))
    animkit.yaw_wave(dart, [("tail", 16.0, 50), ("caudal_fin", 19.0, 120)])
    for bone in ("second_dorsal_fin", "anal_fin"):
        dart.rotate(bone, lambda phase, s=1 if bone == "anal_fin" else -1: (0, 5 * animkit.sine(phase, 1, 100), s * 8 * animkit.sine(phase, 1, 90)))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 34, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.62, 0.9, 1))
    dart.hold("root", "position", (0, 0.10, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: slow and heavy, the tail lifts and slaps, the body only rocks, then it lies gasping.
    flop = animkit.Clip(2.0, 40)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.45) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.11 + 0.16 * max(0.0, -curl(phase)) + 0.05 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 4), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.12, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 18 - 16 * max(0.0, curl(phase)), 0))
    clips["flop"] = flop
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for colour_form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(colour_form, fish, fin_parts)))
