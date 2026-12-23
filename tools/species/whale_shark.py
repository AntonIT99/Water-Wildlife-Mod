"""Whale shark (Rhincodon typus): model, texture and animations.

    python tools/species/whale_shark.py            writes the three asset files
    python tools/species/whale_shark.py --layout   writes a texture that shows the layout instead

An animal of 1000 cm total length at real size: 16 units to the block, so 160 units from the snout to the
tip of the upper lobe of the tail. Proportions are shares of that length, `d` behind the snout and `y` above
the ground, measured on a photograph of a whole animal exactly from the side; the breadth comes from
pictures taken from above, the dome of the head from one taken from ahead.

The mouth lies at the front end. Upper and lower jaw are pieces of the skin that hang on the bones `snout`
and `jaw` and turn about a hinge far behind the visible corner of the mouth, so that the short slit opens
into a wide round hole. The skin of the corner, on the bone `cheeks`, lies folded up inside the head and is
stretched out by its scale when the mouth opens.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "whale_shark"
WIDTH, HEIGHT = 512, 512
DENSITY = 5.0  # texels per unit
CAUDAL_DENSITY = 4.1  # the large, nearly plain tail fin needs fewer
MOUTH_DENSITY = 3.6
LENGTH = 160.0


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0870, 0.0665, 0.0500),
    (0.006, 0.0905, 0.0625, 0.0640),
    (0.018, 0.0955, 0.0570, 0.0735),
    (0.036, 0.1015, 0.0495, 0.0795),
    (0.065, 0.1110, 0.0354, 0.0840),
    (0.100, 0.1215, 0.0245, 0.0860),
    (0.145, 0.1335, 0.0115, 0.0855),
    (0.195, 0.1430, 0.0035, 0.0820),
    (0.245, 0.1483, 0.0012, 0.0775),
    (0.295, 0.1500, 0.0030, 0.0740),
    (0.345, 0.1494, 0.0075, 0.0712),
    (0.390, 0.1478, 0.0115, 0.0685),
    (0.430, 0.1455, 0.0142, 0.0655),
    (0.485, 0.1398, 0.0172, 0.0605),
    (0.540, 0.1308, 0.0225, 0.0535),
    (0.595, 0.1205, 0.0305, 0.0450),
    (0.645, 0.1112, 0.0385, 0.0368),
    (0.690, 0.1032, 0.0455, 0.0300),
    (0.735, 0.0962, 0.0508, 0.0240),
    (0.770, 0.0915, 0.0540, 0.0205),
    (0.805, 0.0905, 0.0553, 0.0180),
    (0.835, 0.0985, 0.0600, 0.0115),
    (0.865, 0.1140, 0.0800, 0.0060),
    (0.900, 0.1390, 0.1310, 0.0008),
])
JOINTS = (0.430, 0.735, 0.805)  # body | rear | tail | tail fin
# Cross-sections: for the eight points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Points 2, 4 and 6 are the three ridges of the
# flank; the point between two of them lies a little hollow. The head is a dome, widest low at the mouth.
FRONT_SHAPE = [(0.44, 0.030), (0.74, 0.130), (0.87, 0.250), (0.94, 0.380), (0.98, 0.520), (1.00, 0.660), (0.90, 0.830), (0.52, 0.960)]
HEAD_SHAPE = [(0.36, 0.045), (0.645, 0.160), (0.785, 0.280), (0.890, 0.415), (0.965, 0.560), (1.00, 0.700), (0.875, 0.845), (0.50, 0.958)]
CHEST_SHAPE = [(0.37, 0.040), (0.690, 0.150), (0.830, 0.265), (0.950, 0.395), (0.985, 0.530), (0.985, 0.670), (0.830, 0.825), (0.48, 0.948)]
BODY_SHAPE = [(0.40, 0.046), (0.770, 0.150), (0.865, 0.255), (0.990, 0.375), (0.972, 0.500), (1.000, 0.640), (0.810, 0.805), (0.48, 0.940)]
REAR_SHAPE = [(0.38, 0.050), (0.720, 0.165), (0.830, 0.270), (0.965, 0.390), (0.940, 0.500), (1.000, 0.605), (0.760, 0.775), (0.45, 0.930)]
KEEL_SHAPE = [(0.32, 0.060), (0.570, 0.190), (0.650, 0.290), (0.730, 0.390), (0.790, 0.470), (1.000, 0.545), (0.660, 0.700), (0.36, 0.920)]
FIN_SHAPE = [(0.24, 0.100), (0.480, 0.220), (0.680, 0.320), (0.880, 0.410), (0.980, 0.480), (1.000, 0.545), (0.660, 0.720), (0.28, 0.910)]
POINTS = 10
RIDGE = 6  # the lowest ridge: mouth line on the head, keel on the stalk of the tail


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, chest, trunk, stalk and tail fin."""
    stops = [0.006, 0.065, 0.195, 0.295, 0.390, 0.540, 0.645, 0.770, 0.805, 0.865]
    shapes = np.array([FRONT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, CHEST_SHAPE, BODY_SHAPE, BODY_SHAPE, REAR_SHAPE, KEEL_SHAPE, KEEL_SHAPE, FIN_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


STATIONS = np.array(OUTLINE.at)
FRONT, REAR, TAIL = (int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS)
HINGE = 5  # the ring at which the jaws turn
MOUTH_END = 0.034  # the visible corner of the mouth
MOUTH_LINE = {0: 0.0745, 1: 0.0735, 2: 0.0716, 3: 0.0682, 4: 0.0640, 5: 0.0590}  # height at which the jaws meet


def section(i):
    """Half ring across the body at a station, in units."""
    d = STATIONS[i]
    height = float(top(d) - bot(d))
    points = [[0.0, 0.0], *[list(p) for p in shape_at(d)], [0.0, 1.0]]
    if i in MOUTH_LINE:
        before, line = points[RIDGE][1], (float(top(d)) - MOUTH_LINE[i]) / height
        for k in range(1, RIDGE + 1):
            points[k][1] *= line / before
        for k in (RIDGE + 1, RIDGE + 2):
            points[k][1] = 1 - (1 - points[k][1]) * (1 - line) / (1 - before)
    # a low ridge along the middle of the back, from the nape to the tail
    crest = np.interp(d, [0.16, 0.26, 0.70, 0.80], [0, 0.0022, 0.0018, 0])
    ring = [(fx * OUTLINE("w", d) * LENGTH, (top(d) - fy * height - (crest if 0 < k < 2 else 0)) * LENGTH, z(d)) for k, (fx, fy) in enumerate(points)]
    return np.array(ring, float)


# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along the
# flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH
RINGS = [section(i) for i in range(len(STATIONS))]
SHARES = np.array([Loft.share(ring) for ring in RINGS])
GIRTHS = np.array([np.hypot(*np.diff(ring[:, :2], axis=0).T).sum() for ring in RINGS])


def place(d, k):
    """Way along the flank and round from the middle of the back, in units, of the ring coordinate k at d."""
    i = min(int(np.searchsorted(STATIONS, d, side="right")) - 1, len(STATIONS) - 2)
    f = (d - STATIONS[i]) / (STATIONS[i + 1] - STATIONS[i])
    near, far = (np.interp(k, range(POINTS), SHARES[j]) for j in (i, i + 1))
    return float(np.interp(d, STATIONS, WAY)), (near + f * (far - near)) * float(np.interp(d, STATIONS, GIRTHS))


EYE = dict(d=0.0505, y=0.0706, long=0.0031, high=0.0026)  # half axes
EYE_RIM = 1.35
EYE_DENSITY = 9

LAYOUT = {"skin": (3, 3), "skin_back": (3, 199), "pectoral": (3, 369), "pectoral_under": (115, 369), "caudal": (227, 369), "pelvic": (437, 369),
          "pelvic_under": (437, 437), "dorsal_2": (3, 483), "roof": (392, 3), "floor": (392, 72), "throat": (446, 3), "front": (446, 40), "eye": (446, 62),
          "dorsal_1": (392, 142), "anal": (392, 254)}


class Wedge:
    """A stiff shark's fin: a sheet with an outline of its own geometry, thick in the middle of its base and
    running out sharp. Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, outline, density=DENSITY, upright=False):
        self.points = {name: np.array(point, float) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline = [self.points[name][:2] for name in outline.split()]
        self.density, self.upright = density, upright  # `upright` turns the picture of a long fin by a right angle
        every = np.array(list(self.points.values()))[:, :2]
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def uv(self, name, corner):
        p, q = self.points[name][:2]
        if self.upright:
            return corner[0] + (self.high[1] - q) * self.density, corner[1] + (p - self.low[0]) * self.density
        return corner[0] + (p - self.low[0]) * self.density, corner[1] + (self.high[1] - q) * self.density

    def place(self, name, frame, side):
        origin, p_axis, q_axis, normal = frame
        p, q, h = self.points[name]
        return origin + p * p_axis + q * q_axis + side * h * normal

    def add_to(self, mesh, frame, corner, island, sides=(1, -1), mirror=False, borrowed=False, far=False):
        flip = np.array([-1.0 if mirror else 1.0, 1, 1])
        for index, side in enumerate(sides):
            for names in self.far_faces if far else self.faces:
                mesh.add([self.place(n, frame, 0 if far else side) * flip for n in names], [self.uv(n, corner) for n in names], outward=frame[3] * side * flip,
                         island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names], mirrored=mirror or borrowed or index > 0)


def edge_points(points):
    return {f"E{i}": (*point, 0.0) for i, point in enumerate(points, 1)}


def edges(count):
    return " ".join(f"E{i}" for i in range(1, count + 1))


def fins():
    # On the middle line p is the place along the length and q the height.
    dorsal_1 = {"F": (0.432, 0.134, 0), "M": (0.490, 0.128, 0.0085), "R": (0.546, 0.118, 0.0030), "C": (0.505, 0.160, 0.0052),
                **edge_points([(0.4595, 0.1625), (0.4890, 0.1875), (0.5110, 0.1985), (0.5270, 0.2015), (0.5405, 0.1970), (0.5465, 0.1850), (0.5445, 0.1600), (0.5650, 0.1295)])}
    dorsal_2 = {"F": (0.645, 0.101, 0), "M": (0.670, 0.097, 0.0045), "R": (0.693, 0.093, 0.0020),
                **edge_points([(0.6690, 0.1210), (0.6825, 0.1285), (0.6930, 0.1270), (0.6985, 0.1190), (0.6975, 0.1080), (0.7130, 0.1015)])}
    anal = {"F": (0.664, 0.052, 0), "M": (0.690, 0.056, 0.0040), "R": (0.714, 0.059, 0.0018),
            **edge_points([(0.6870, 0.0290), (0.7005, 0.0190), (0.7110, 0.0200), (0.7170, 0.0310), (0.7175, 0.0415), (0.7320, 0.0465)])}
    caudal = {"A0": (0.795, 0.0725, 0.0070), "A1": (0.845, 0.0890, 0.0060), "A2": (0.900, 0.1400, 0.0040), "A3": (0.950, 0.2020, 0.0020), "L1": (0.856, 0.0300, 0.0042), "L2": (0.868, -0.0200, 0.0020),
              **edge_points([(0.785, 0.0890), (0.824, 0.1180), (0.878, 0.1645), (0.923, 0.2030), (0.9775, 0.2475), (0.9935, 0.2515), (1.000, 0.2460), (0.9865, 0.2230), (0.946, 0.1620), (0.9055, 0.1060),
                             (0.884, 0.0675), (0.8745, 0.0340), (0.8765, -0.0160), (0.8805, -0.0520), (0.875, -0.0630), (0.866, -0.0620), (0.856, -0.0470), (0.833, -0.0070), (0.814, 0.0290), (0.790, 0.0560)])}
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.018, 0.004, 0.0030), "B1": (-0.018, -0.040, 0.0100), "B2": (-0.018, -0.089, 0.0025), "M": (0.040, -0.056, 0.0068), "N": (0.086, -0.099, 0.0030),
                **edge_points([(0.031, -0.021), (0.069, -0.053), (0.099, -0.087), (0.114, -0.111), (0.118, -0.127), (0.110, -0.1345), (0.098, -0.128), (0.072, -0.1060), (0.045, -0.0930), (0.018, -0.0900), (0.000, -0.1020)])}
    pelvic = {"B0": (-0.012, 0.002, 0.0015), "B1": (-0.012, -0.033, 0.0040), "B2": (-0.012, -0.070, 0.0010),
              **edge_points([(0.018, -0.020), (0.036, -0.044), (0.041, -0.060), (0.034, -0.068), (0.014, -0.066), (0.001, -0.080)])}
    small = ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 R", "R E5 E6"]
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 C M", "E1 E2 C", "C E2 E3", "C E3 E4 E5", "C E5 E6 E7", "M C E7 R", "R E7 E8"], ["F E2 E4 R", "R E4 E6 E7", "R E7 E8"], "F " + edges(8), upright=True),
        "dorsal_2": Wedge(dorsal_2, small, ["F E2 E3 R", "R E3 E5"], "F " + edges(6)),
        "anal": Wedge(anal, small, ["F E2 E3 R", "R E3 E5"], "F " + edges(6)),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3 A2", "A2 E3 E4 A3", "A3 E4 E5", "A3 E5 E6 E7", "A3 E7 E8", "A3 E8 E9", "A2 A3 E9", "A2 E9 E10", "A1 A2 E10 E11", "A1 E11 E12 L1", "A0 A1 L1 E19",
                                 "L1 E12 E13 L2", "L2 E13 E14", "L2 E14 E15 E16", "L2 E16 E17", "L1 L2 E17 E18", "L1 E18 E19", "A0 E19 E20"],
                        ["A0 E1 E3 E10", "E10 E3 E5 E9", "E9 E5 E7", "A0 E10 E12 E19", "E19 E12 E13 E18", "E18 E13 E14 E16"], edges(20), CAUDAL_DENSITY, upright=True),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "E1 E2 N M", "E2 E3 N", "N E3 E4 E5", "N E5 E6", "N E6 E7", "N E7 E8", "M N E8", "M E8 E9", "M E9 E10", "B1 M E10 B2", "B2 E10 E11"],
                          ["B0 E1 E9 B2", "E1 E3 E8 E9", "E3 E5 E6 E8"], "B0 " + edges(11)),
        "pelvic": Wedge(pelvic, ["B0 E1 B1", "B1 E1 E2 E3", "B1 E3 E4", "B1 E4 E5 B2", "B2 E5 E6"], ["B0 E2 E4 B2", "B2 E4 E6"], "B0 " + edges(6)),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def paired(d, x, y, droop, trail):
    """Frame of a right paired fin held out from the flank: where it starts, outwards, forwards, up."""
    out = unit([np.cos(np.radians(droop)), -np.sin(np.radians(droop)), 0])
    ahead = unit([0, np.sin(np.radians(trail)), -np.cos(np.radians(trail))])
    ahead = unit(ahead - out * np.dot(out, ahead))
    return np.array([x * LENGTH, y * LENGTH, z(d)]), out, ahead, np.cross(ahead, out) * np.sign(np.cross(ahead, out)[1])


PECTORAL = paired(0.212, 0.0680, 0.0430, 33.0, 4.0)
PELVIC = paired(0.486, 0.0360, 0.0290, 38.0, -3.0)

# ---- the mouth

SNOUT_UP, JAW_DOWN = 13.0, 36.0  # degrees when wide open
FOLD, SPREAD, SINK = 15.0, 1.10, 1.1  # how far the scale of `cheeks` stretches them in height and breadth, and how far they come down
PIVOT = RINGS[HINGE][RIDGE]  # height and place of the hinge, and half the breadth there


def turned(point, degrees):
    """A point of the right side after its jaw has turned about the hinge; positive lowers what lies ahead."""
    a = np.radians(degrees)
    y, ahead = point[1] - PIVOT[1], PIVOT[2] - point[2]
    return np.array([point[0], PIVOT[1] + y * np.cos(a) - ahead * np.sin(a), PIVOT[2] - ahead * np.cos(a) - y * np.sin(a)])


def add_mouth(model):
    body, snout, jaw, cheeks = (model.mesh(name) for name in ("body", "snout", "jaw", "cheeks"))
    lips = [RINGS[i][RIDGE] for i in range(HINGE + 1)]

    # The front of the head: a low wall of lip, divided by the slit.
    ring = RINGS[0]
    corners = {**{k: ring[k] for k in range(POINTS)}, "M": np.array([0.0, lips[0][1] + 0.12, ring[0, 2]])}
    fx, fy = LAYOUT["front"]
    low = ring[:, 1].min()

    def front_uv(p):
        return fx + p[0] * DENSITY, fy + (ring[0, 1] - p[1]) * DENSITY
    for side in (1, -1):
        for mesh, names in ((snout, ("M", 0, 1, 2)), (snout, ("M", 2, 3, 4)), (snout, ("M", 4, 5, 6)), (jaw, ("M", 6, 7, 8)), (jaw, ("M", 8, 9))):
            mesh.add([corners[n] * (side, 1, 1) for n in names], [front_uv(corners[n]) for n in names], outward=(0, 0, -1), island="front",
                     attrs=[tuple(corners[n][:2] / LENGTH) for n in names], mirrored=side < 0)
        # the barbel beside the nostril, a small flap over the upper lip
        x, y = ring[RIDGE, 0] * 0.70, lips[0][1]
        flap = [np.array(p) for p in ((x - 0.38, y + 0.95, ring[0, 2] - 0.02), (x + 0.38, y + 0.88, ring[0, 2] - 0.02), (x + 0.18, y + 0.10, ring[0, 2] - 0.60), (x - 0.06, y + 0.08, ring[0, 2] - 0.60))]
        snout.add([p * (side, 1, 1) for p in flap], [front_uv(ring[k] * (0.6, 1, 1) + (0, dy, 0)) for k, dy in ((6, 1.35), (6, 1.25), (6, 0.95), (6, 1.0))], outward=(0, 0, -1), island="front", mirrored=True)

    # Palate and floor: from the lips a shallow vault, white, back to the hinge.
    def vault(mesh, island, sign, depths):
        rows = []
        for lip, depth in zip(lips, depths):
            rows.append([lip, lip * (0.62, 1, 1) + (0, sign * depth * 0.80, 0), np.array([0.0, lip[1] + sign * depth, lip[2]])])
        rows[0][2] = corners["M"]
        rx, ry = LAYOUT[island]
        way = np.concatenate([[0], np.cumsum([np.hypot(b[0] - a[0], b[2] - a[2]) for a, b in zip(lips, lips[1:])])])
        uv = lambda i, j: (rx + rows[i][j][0] * MOUTH_DENSITY + 0.5, ry + way[i] * MOUTH_DENSITY)
        for side in (1, -1):
            for i in range(HINGE):
                for j in range(2):
                    at = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                    mesh.add([rows[a][b] * (side, 1, 1) for a, b in at], [uv(a, b) for a, b in at], outward=(0, -sign, 0), island=island,
                             attrs=[(rows[a][b][0], way[a]) for a, b in at], mirrored=side < 0)
    vault(snout, "roof", 1, (0, 0.5, 1.1, 1.8, 2.4, 2.6))
    vault(jaw, "floor", -1, (0, 0.4, 0.9, 1.5, 2.0, 2.3))

    # The throat with its filter pads, a niche behind the hinge.
    tx, ty = LAYOUT["throat"]
    w, y, near, far = PIVOT[0], PIVOT[1], z(0.100), z(0.146)
    rim = [(0, 2.65), (0.62 * w, 2.1), (0.965 * w, 0.0), (0.62 * w, -2.2), (0, -2.7)]
    wall = [(x * 0.84, h * 1.05) for x, h in rim]

    def throat(points, uvs, facing):
        for side in (1, -1):
            body.add([np.array(p) * (side, 1, 1) for p in points], [(tx + u, ty + v) for u, v in uvs], outward=np.array(facing) * (side, 1, 1), island="throat", attrs=uvs, mirrored=side < 0)
    row = lambda h: 14 - h * 5
    for (a, b), (c, d), facing in zip(zip(rim, wall), zip(rim[1:], wall[1:]), ((0, -1, 0), (-1, -1, 0), (-1, 1, 0), (0, 1, 0))):
        v0, v1 = (0, 1.5) if a[1] + c[1] > 0 else (30, 28.5)
        throat([(a[0], y + a[1], near), (c[0], y + c[1], near), (d[0], y + d[1], far), (b[0], y + b[1], far)], [(a[0] * 3.6, v0), (c[0] * 3.6, v0), (c[0] * 3.6, v1), (a[0] * 3.6, v1)], facing)
    for names in ((0, 1, 2), (0, 2, 4), (2, 3, 4)):
        throat([(*(wall[n] + np.array([0, y])), far) for n in names], [(rim[n][0] * 3.6, row(wall[n][1])) for n in names], (0, 0, -1))

    # The corner of the mouth. Where its skin must be with the mouth open is known; folded up it is that, divided by the scale.
    def fold(point):
        return np.array([point[0] * 0.985 / SPREAD, PIVOT[1] + SINK + (point[1] - PIVOT[1]) / FOLD, point[2]])
    upper, lower = [turned(p, -SNOUT_UP) for p in lips], [turned(p, JAW_DOWN) for p in lips]
    middle = (upper[3] + lower[3]) / 2 + (0.0, 0, 1.5)
    rx, ry = LAYOUT["roof"]
    apex = PIVOT * (1, 1, 1)
    for side in (1, -1):
        for points, spots in (((apex, upper[4], upper[3], middle), ((40, 48), (40, 34), (44, 22), (36, 32))), ((apex, middle, lower[3], lower[4]), ((40, 48), (36, 32), (44, 22), (40, 34)))):
            cheeks.add([fold(p) * (side, 1, 1) for p in points], [(rx + u, ry + v) for u, v in spots], outward=(side, 0, 0), island="roof", mirrored=True)


def eye_frame():
    """Centre of the right eye on its face of the head, that face's normal, and the directions along and up in it."""
    a, b = RINGS[3], RINGS[4]
    centre, normal, _, _ = frame_of([a[RIDGE - 1], b[RIDGE - 1], b[RIDGE], a[RIDGE]])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    along = unit(np.array([0, 0.0, 1.0]) - normal * normal[2])
    up = np.cross(along, normal)
    return spot, normal, along, up if up[1] > 0 else -up


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.35)[1], 0))
    meshes = [model.bone("body", "root", middle_of(0.25))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    hinge = (0, PIVOT[1], PIVOT[2])
    snout, jaw, _ = (model.bone(name, "body", hinge) for name in ("snout", "jaw", "cheeks"))
    parts = fins()
    for name, parent, part in (("dorsal_fin_1", "rear", "dorsal_1"), ("dorsal_fin_2", "rear", "dorsal_2"), ("anal_fin", "rear", "anal")):
        d, y = parts[part].points["F"][:2] / LENGTH
        model.bone(name, parent, (0, y * LENGTH, z(d)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "rear", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])

    # The skin is two pieces on the texture, so the ring between them is there twice.
    split = FRONT + 1
    source = [*range(split), *range(FRONT, len(RINGS))]
    loft = Loft([RINGS[i] for i in source], DENSITY, anchor=RIDGE)
    for flat, i in zip(loft.flat, source):
        flat[:, 0] = WAY[i] * DENSITY
        flat[:, 1] += RINGS[i][RIDGE, 1] * DENSITY  # the lowest ridge is a straight line on the picture
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat[:split]).min(axis=0)
    shift = np.array(LAYOUT["skin_back"]) - np.concatenate(loft.flat[split:]).min(axis=0) - corner
    loft.flat = [flat + shift if n >= split else flat for n, flat in enumerate(loft.flat)]
    joints = (0, split, REAR + 1, TAIL + 1)

    def skin(mesh, points, flat, attrs, side, inside, island="skin_back", borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island=island, attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        if i == split - 1:
            continue
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        mesh = (jaw if k >= RIDGE else snout) if i < HINGE else meshes[sum(i >= first for first in joints[1:])]
        skin(mesh, points, flat, attrs, side, inside, "skin" if i < split else "skin_back")
    add_mouth(model)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in zip(joints[1:], meshes[1:]):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * ring[RIDGE, 0]
        sleeve = Loft([(ring - centre) * (0.88, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=RIDGE)
        sleeve.flat = [loft.flat[index] + (0.4, 0), loft.flat[index] + (1.2, 0)]  # draws out the skin at the joint, where no spot lies
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Eyes: tiny low domes.
    spot, normal, along, up = eye_frame()
    reach = np.array([EYE["long"], EYE["high"]]) * LENGTH * EYE_RIM
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a / LENGTH, b / LENGTH)
    angles = np.radians(np.arange(6) * 60)
    outer, inner = [eye_point(1.0, a, -0.03) for a in angles], [eye_point(0.70, a, 0.17) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            snout.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, split - 1), "rear": (split, joints[2]), "tail": (joints[2], joints[3]), "caudal_fin": (joints[3], len(loft.rings) - 1)},
                  mouth=0, lip=RIDGE, eye=[eye_point(1.0, a, 0.10)[:2] for a in np.radians([45, 135, 225, 315])], without=("snout", "jaw", "cheeks"), tolerance=0.0052)
    for side in (1, -1):  # the wall of the lips closes the front from afar too
        for names in ((0, 2, 4, 6), (0, 6, 8, 9)):
            points = [RINGS[0][k] for k in names]
            model.far["body"].add([p * (side, 1, 1) for p in points], [(LAYOUT["front"][0] + p[0] * DENSITY, LAYOUT["front"][1] + (RINGS[0][0, 1] - p[1]) * DENSITY) for p in points],
                                  outward=(0, 0, -1), island="front", mirrored=True)

    upright_frame = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), upright_frame, LAYOUT[name], name)
        parts[name].add_to(model.far.setdefault(bone, Mesh()), upright_frame, LAYOUT[name], name, sides=(1,), borrowed=True, far=True)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        for side in ("right", "left"):
            bone, mirror = f"{name}_{side}", side == "left"
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[name], name, sides=(1,), mirror=mirror)
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[f"{name}_under"], f"{name}_under", sides=(-1,), mirror=mirror)
            parts[name].add_to(model.far.setdefault(bone, Mesh()), frame, LAYOUT[name], name, sides=(1,), mirror=mirror, borrowed=True, far=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

BACK, FLANK, LOW = (79, 90, 103), (94, 106, 119), (128, 139, 148)
WHITE = (238, 240, 237)
SPOT = (240, 238, 220)
BAR = (178, 186, 187)
GILLS = (0.1520, 0.1720, 0.1915, 0.2105, 0.2290)
# Where the dark upper side ends: height above the ground.
BORDER = ([0.000, 0.045, 0.100, 0.150, 0.210, 0.300, 0.450, 0.560, 0.650, 0.700, 0.805, 0.900],
          [0.0745, 0.0665, 0.0560, 0.0460, 0.0390, 0.0360, 0.0370, 0.0440, 0.0560, 0.0620, 0.0665, 0.0500])


def head_spots():
    """Small dense round spots, evenly scattered: thrown at random, kept where there is room, then pushed
    apart until they lie as regularly as on the animal. Smallest and closest on the snout."""
    rng = np.random.default_rng(7)
    last = place(0.250, 0)[0]
    gap = lambda a: np.interp(a, [0, 6, 13, 22, 32, last], [1.02, 1.12, 1.42, 1.72, 2.05, 2.55])
    limit = np.array([(place(d, 0)[0], np.interp(float(np.interp(d, *BORDER)), RINGS_Y(d)[::-1], ROUND(d)[::-1])) for d in np.linspace(0.0, 0.250, 50)])
    ground = lambda a: np.interp(a, limit[:, 0], limit[:, 1]) + 0.5
    kept = np.empty((0, 2))
    for _ in range(26000):
        a, b = rng.uniform(0.7, last), rng.uniform(0.0, 26.0)
        if b < ground(a) and b > 0.45 * gap(a) and (len(kept) == 0 or np.min(np.hypot(kept[:, 0] - a, kept[:, 1] - b)) > 0.93 * gap(a)):
            kept = np.vstack([kept, (a, b)])
    for _ in range(12):
        apart = kept[:, None] - kept[None]
        far = np.hypot(apart[..., 0], apart[..., 1]) + np.eye(len(kept)) * 99
        push = np.clip(1.22 * gap(kept[:, 0])[:, None] - far, 0, None) / far
        kept = kept + 0.16 * np.sum(apart * push[..., None], axis=1)
        kept[:, 0] = np.clip(kept[:, 0], 0.6, last + 0.3)
        kept[:, 1] = np.maximum(kept[:, 1], 0.42 * gap(kept[:, 0]))
    size = np.interp(kept[:, 0], [0, 6, 13, 22, 32, last], [0.27, 0.31, 0.41, 0.50, 0.57, 0.64]) * rng.uniform(0.88, 1.12, len(kept))
    bright = np.interp(kept[:, 0], [0, 10, 25], [0.72, 0.82, 0.92]) * np.clip((ground(kept[:, 0]) - kept[:, 1]) / 2.2 + 0.35, 0.3, 1)
    return [(a, b, s * 1.12, s, c) for (a, b), s, c in zip(kept, size, bright)]


def ROUND(d):
    """Way round from the back of every point of the ring at d."""
    return np.array([place(d, k)[1] for k in range(POINTS)])


def RINGS_Y(d):
    i = min(int(np.searchsorted(STATIONS, d, side="right")) - 1, len(STATIONS) - 2)
    f = (d - STATIONS[i]) / (STATIONS[i + 1] - STATIONS[i])
    return RINGS[i][:, 1] / LENGTH * (1 - f) + RINGS[i + 1][:, 1] / LENGTH * f


COLUMN = 0.0256  # the spots of the trunk stand in columns that far apart


def lean(d, k):
    """The columns are not quite upright: beside the pectoral fin their lower ends draw together above its hind corner."""
    return np.interp(d, [0.25, 0.300, 0.35, 0.44, 0.60], [0.020, 0.001, -0.013, -0.006, 0]) * np.clip((k - 2.0) / 4.6, 0, 1) ** 1.5


def trunk_pattern():
    """Columns of round spots between thin pale bars: the checkerboard. Returns the spots and the bars."""
    rng = np.random.default_rng(23)
    spots, bars = [], []
    rows = [(0.75, 0.78, 0.33, 0.60), (1.50, 0.86, 0.24, 0.80), (3.00, 1.00, 0.24, 0.80), (4.55, 1.08, 0.24, 0.80), (5.55, 1.10, 0.24, 0.585), (6.65, 1.10, 0.25, 0.50)]
    for n in range(21):
        d = 0.2685 + COLUMN * n
        for index, (k, size, first, last) in enumerate(rows):
            if not first <= d <= last or (index == 0 and 0.42 < d):
                continue
            k = k + (0.24 if n % 2 else -0.20) + rng.uniform(-0.16, 0.16) - (0.25 if d > 0.60 and index == 3 else 0)
            at = d + lean(d, k) + rng.uniform(-0.0022, 0.0022)
            a, b = place(at, k)
            radius = np.interp(d, [0.25, 0.32, 0.50, 0.62, 0.80], [0.60, 0.65, 0.66, 0.56, 0.40]) * size * rng.uniform(0.93, 1.08)
            spots.append((a, b, radius, radius * np.interp(k, [3, 6.6], [1.0, 1.12]), 0.97 if index < 5 else 0.85))
            # now and then a second, smaller one between two rows
            if index in (2, 3) and d < 0.56 and rng.random() < 0.22:
                a, b = place(at + rng.uniform(-0.003, 0.003), k + 0.75)
                spots.append((a, b, radius * 0.62, radius * 0.62, 0.8))
        # the bar behind this column
        d += COLUMN / 2
        strength = np.interp(d, [0.25, 0.44, 0.56, 0.68, 0.78], [1.0, 0.95, 0.62, 0.36, 0.12])
        phase = rng.uniform(0, 6.28)
        line = []
        for k in np.arange(0.25, 7.3, 0.35):
            at = d + lean(d, k) + 0.0024 * np.sin(k * 1.5 + phase)
            line.append(place(at, k))
        for a, b in broken(line, rng, 0.08):
            bars.append((line[a:b], 0.24, strength))
    # Behind the gills the bars run together into winding lines.
    for line in ([(0.269, 3.7), (0.263, 3.05), (0.252, 2.65), (0.239, 2.5), (0.231, 2.1)], [(0.241, 3.4), (0.245, 4.2), (0.252, 5.0), (0.262, 5.7)], [(0.256, 0.4), (0.253, 1.1), (0.258, 1.7), (0.266, 2.4)]):
        bars.append((smooth([place(*p) for p in line]), 0.24, 0.9))
    return spots, bars


def smooth(points):
    """A soft curve through a few points."""
    p = np.array(points)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    return [tuple(0.5 * (2 * p[i] + (p[i + 1] - p[i - 1]) * t + (2 * p[i - 1] - 5 * p[i] + 4 * p[i + 1] - p[i + 2]) * t ** 2 + (3 * p[i] - p[i - 1] - 3 * p[i + 1] + p[i + 2]) * t ** 3))
            for i in range(1, len(p) - 2) for t in ((0, 0.25, 0.5, 0.75) if i < len(p) - 3 else (0, 0.25, 0.5, 0.75, 1))]


def broken(line, rng, share):
    """Cuts a line at random points into pieces."""
    start, pieces = 0, []
    for i in range(1, len(line)):
        if rng.random() < share or i == len(line) - 1:
            if i - start >= 2:
                pieces.append((start, i + 1 if i == len(line) - 1 else i))
            start = i + 1
    return pieces


def draw_spots(a, b, spots, soft=0.17):
    """How much of a spot is at each place, 0..1: round shapes with an edge about one texel wide."""
    result = np.zeros(np.shape(a))
    for x, y, long, high, strength in spots:
        near = (np.abs(a - x) < long + 0.5) & (np.abs(b - y) < high + 0.5)
        if near.any():
            distance = np.hypot((a[near] - x) / long, (b[near] - y) / high)
            result[near] = np.maximum(result[near], strength * step(1 + soft / long, 1 - soft / long, distance))
    return result


def draw_lines(a, b, lines, soft=0.13):
    result = np.zeros(np.shape(a))
    for points, half, strength in lines:
        xs, ys = np.array(points).T
        near = (a > xs.min() - 1) & (a < xs.max() + 1) & (b > ys.min() - 1) & (b < ys.max() + 1)
        if near.any():
            distance, _ = paintkit.polyline_distance(a[near], b[near], points)
            result[near] = np.maximum(result[near], strength * step(half + soft, half - soft, distance))
    return result


def hide(colour, a, b, seed, strength=1.0):
    """Broad soft patches, and finer ones that are hardly seen. `a`, `b` in units."""
    warp = noise(a * 0.12, b * 0.12, seed + 1) * 2
    large = 0.60 * noise(a * 0.11 + warp, b * 0.15, seed) + 0.40 * noise(a * 0.34, b * 0.40 + warp, seed + 2)
    return colour * (1 + strength * (0.26 * (large - 0.5) + 0.07 * (noise(a * 1.4, b * 1.4, seed + 3) - 0.5)))[..., None]


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    round_ = t * np.interp(d, STATIONS, GIRTHS)
    along = np.interp(d, STATIONS, WAY)

    # Dark above, paler down the flank, white below a wavy border.
    border = np.interp(d, *BORDER)
    share = np.clip((y - border) / (top(d) - border), -1, 1)
    colour = hide(ramp(share, [-0.05, 0.12, 0.35, 0.75, 1.0], [(150, 160, 167), LOW, FLANK, BACK, (72, 82, 95)]), along, round_, 11)
    wave = 0.0085 * (noise(along * 0.32, 0 * along, 13) - 0.5) + 0.0050 * (noise(along * 0.95, 0 * along + 5, 14) - 0.5)
    fade = np.interp(d, [0, 0.03, 0.10, 0.25, 0.60, 0.80], [0.0012, 0.0025, 0.0070, 0.0085, 0.0070, 0.0030])
    pale = step(fade, -fade, y - border + wave * np.interp(d, [0.02, 0.10], [0, 1]))
    below = ramp(np.clip((border - y) / np.maximum(border - bot(d), 0.004), 0, 1), [0, 0.5, 1], [(214, 219, 219), WHITE, (232, 235, 233)])
    below = hide(below, along, round_, 17, 0.30)

    # The pattern. It thins out over the border.
    head = draw_spots(along, round_, HEAD_SPOTS)
    spots, bars = TRUNK
    dark = colour * (1 - 0.10 * step(0.23, 0.30, d) * step(0.72, 0.55, d) * step(0.25, 0.45, share))[..., None]  # ground between the bars is a little darker
    colour = mix(dark, BAR, 0.80 * draw_lines(along, round_, bars))
    marks = np.maximum(head, draw_spots(along, round_, spots))
    colour = mix(colour, (124, 135, 143), 0.45 * draw_spots(along, round_, [(a, b, r + 0.28, q + 0.28, s) for a, b, r, q, s in spots]))  # a soft rim holds them together from afar
    colour = mix(colour, SPOT, 0.95 * marks)
    # the snout is paler, its spots flow together
    colour = mix(colour, (150, 157, 160), 0.30 * step(0.050, 0.0, d))
    colour = mix(colour, below, pale)
    colour = mix(colour, (246, 246, 238), 0.65 * marks * pale * (d < 0.80))

    # The ridges: a paler crest over a soft shadow.
    for index, (line, start, end, strength) in enumerate(((2, 0.215, 0.74, 0.8), (4, 0.265, 0.78, 0.9), (6, 0.42, 0.875, 1.0))):
        near = np.interp(d, [start, start + 0.07, end - 0.04, end], [0, 1, 1, 0]) * strength
        units = np.interp(d, STATIONS, GIRTHS) * np.interp(d, STATIONS, SHARES[:, line])
        off = round_ - units
        colour = mix(colour, (138, 148, 156), 0.42 * near * step(0.34, 0.10, np.abs(off + 0.12)) * (1 - marks))
        colour *= (1 - 0.23 * near * step(-0.02, 0.22, off) * step(1.15, 0.25, off) * (1 - 0.8 * marks))[..., None]
    crest = np.interp(d, [0.14, 0.24, 0.76, 0.82], [0, 1, 1, 0])
    colour = mix(colour, (112, 122, 132), 0.40 * crest * step(0.40, 0.15, round_))
    colour *= (1 - 0.16 * crest * step(0.35, 0.55, round_) * step(1.3, 0.7, round_))[..., None]

    # What lies between the two lower ridges looks down a little and gets the least light in the game.
    dim = 0.27 * step(3.9, 4.3, k) * step(6.15, 5.85, k) + 0.28 * step(5.85, 6.15, k)
    colour *= (1 + dim * np.interp(d, [0.10, 0.34, 0.70, 0.78], [0, 1, 1, 0]) * (1 - pale))[..., None]

    # Eye socket, spiracle behind it.
    lid = np.hypot((d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"])
    colour = mix(colour, (150, 158, 160), 0.55 * step(2.9, 1.9, lid))
    colour = mix(colour, (52, 58, 66), 0.75 * step(1.9, 1.3, lid))
    spiracle = np.hypot((d - 0.0745) / 0.0036, (y - 0.0690 + 0.25 * (d - 0.0745)) / 0.0024)
    colour = mix(colour, (150, 158, 160), 0.45 * step(2.0, 1.4, spiracle))
    colour = mix(colour, (34, 38, 45), 0.95 * step(1.2, 0.85, spiracle))

    # The slit of the mouth between thin pale lips, up to its corner.
    line = np.interp(d, STATIONS[:HINGE + 1], [MOUTH_LINE[i] for i in range(HINGE + 1)])
    shut = np.hypot(np.maximum(d - MOUTH_END, 0), y - line)
    under = y < line - 0.0003  # the lower lip is pale to its edge, which shows when the mouth is open
    colour = mix(colour, (190, 194, 192), 0.72 * step(0.0052, 0.0030, shut))
    colour = mix(colour, (38, 40, 46), 0.94 * ~under * step(0.0025, 0.0012, shut / np.interp(d, [0.018, MOUTH_END], [1, 0.7])))
    fold, _ = paintkit.polyline_distance(d, y, [(MOUTH_END, 0.0680), (0.0385, 0.0645), (0.0400, 0.0590)])
    colour *= (1 - 0.24 * step(0.0022, 0.0009, fold))[..., None]

    # Five long gill slits, the last over the base of the pectoral fin.
    for i, at in enumerate(GILLS):
        low, high = (0.0480, 0.0455, 0.0445, 0.0490, 0.0570)[i], (0.0990, 0.1075, 0.1120, 0.1130, 0.1090)[i]
        rise = (y - low) / (high - low)
        curve = at + 0.0085 * np.clip(rise, 0, 1) ** 2 - 0.0035 * rise
        inside = (rise > 0) & (rise < 1)
        ends = np.sin(np.pi * np.clip(rise, 0, 1)) ** 0.4
        colour = mix(colour, (142, 151, 157), 0.62 * inside * (d < curve - 0.0008) * (d > curve - 0.0040 * ends))
        colour = mix(colour, (38, 43, 51), 0.86 * inside * step(0.0019, 0.0009, np.abs(d - curve - 0.0004) / np.maximum(ends, 0.4)))
        colour *= (1 - 0.18 * inside * (d > curve + 0.0018) * (d < curve + 0.0055))[..., None]

    # Soft shadow at the foot of the fins.
    pectoral = np.hypot((d - 0.258) / 0.056, (y - 0.0400) / 0.0100)
    pelvic = np.hypot((d - 0.522) / 0.044, (y - 0.0300) / 0.0070)
    colour *= (1 - 0.18 * step(1.2, 0.6, pectoral) * (k > 3))[..., None]
    colour *= (1 - 0.13 * step(1.2, 0.6, pelvic) * (k > 3))[..., None]
    on_back = ((d > 0.436) & (d < 0.555)) | ((d > 0.650) & (d < 0.700))
    colour *= (1 - 0.20 * step(2.2, 0.6, round_) * on_back)[..., None]
    return mix(colour, tail_ground(d, y), step(0.800, 0.850, d) * (1 - marks))


def tail_ground(p, q):
    """The tail fin: dark, paler towards the end of its lower lobe."""
    colour = ramp(q + 0.10 * (p - 0.86), [-0.06, -0.02, 0.03, 0.075, 0.13, 0.25], [(204, 210, 211), (168, 177, 181), (126, 137, 146), (99, 111, 123), (88, 99, 112), (74, 84, 97)])
    return hide(colour, p * LENGTH, q * LENGTH, 71)


def paint_eye(attrs):
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = np.broadcast_to(np.array((30, 32, 38), float), (*a.shape, 3)).copy()
    colour = mix(colour, (112, 116, 116), step(0.60, 0.78, rim))
    colour = mix(colour, (216, 222, 222), 0.9 * (np.hypot(a + 0.25, b - 0.30) < 0.24))
    return np.where((rim > 1.02)[..., None], (62, 69, 77), colour)


def fin_spots(part, gap, size, seed, margin, inside=None):
    """Spots in uneven rows over a fin, in units of its own plane, clear of the edge."""
    rng = np.random.default_rng(seed)
    kept = np.empty((0, 2))
    for _ in range(5000):
        p = rng.uniform(part.low, part.high)
        if inside is not None and not inside(*(p / LENGTH)):
            continue
        if paintkit.polyline_distance(np.array([p[0]]), np.array([p[1]]), part.outline)[0][0] < margin:
            continue
        if len(kept) == 0 or np.min(np.hypot(*(kept - p).T)) > gap:
            kept = np.vstack([kept, p])
    return [(*p, size * s, size * s, 0.92) for p, s in zip(kept, rng.uniform(0.82, 1.15, len(kept)))]


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    a, b = p * LENGTH, q * LENGTH
    edge, _ = paintkit.polyline_distance(p, q, [point / LENGTH for point in part.outline])
    ground = lambda colour: np.broadcast_to(np.array(colour, float), (*p.shape, 3)).copy()
    if name == "caudal":
        colour = tail_ground(p, q)
        colour *= (1 + 0.045 * np.sin((b - 0.9 * a) * 0.9 + 2 * noise(a * 0.2, b * 0.2, 87)) * step(0.004, 0.02, edge))[..., None]
        # a few spots behind the leading edge of the upper lobe and at the root
        spots = [(0.806 + 0.024 * i, 0.0905 + 0.0235 * i, 0.45 - 0.03 * i) for i in range(7)] + [(0.822, 0.0855, 0.42), (0.846, 0.1015, 0.40), (0.868, 0.1120, 0.34), (0.832, 0.0640, 0.42), (0.848, 0.0440, 0.42),
                 (0.862, 0.0640, 0.38), (0.862, 0.0200, 0.38), (0.852, 0.0800, 0.36), (0.892, 0.1300, 0.32), (0.866, -0.006, 0.34), (0.848, 0.0160, 0.34)]
        colour = mix(colour, (214, 217, 208), 0.80 * draw_spots(a, b, [(x * LENGTH, y * LENGTH, r, r, 1) for x, y, r in spots], 0.2))
        return colour * (1 - 0.22 * step(0.0055, 0.0010, edge))[..., None]
    if name == "pectoral":
        colour = hide(ground((90, 102, 115)), a, b, 79)
        colour = mix(colour, (140, 149, 154), 0.45 * step(0.0100, 0.0020, edge + 0.004 * (noise(a * 0.7, b * 0.7, 80) - 0.5)) * (p > 0.012))
        colour = mix(colour, SPOT, 0.93 * draw_spots(a, b, PECTORAL_SPOTS))
        return mix(colour, (188, 194, 194), 0.55 * step(0.0035, 0.0010, edge) * (p > 0.02))
    if name.endswith("_under") or name in ("anal", "pelvic"):
        base = (206, 212, 212) if name == "pectoral_under" else (188, 196, 199) if name == "pelvic_under" else (138, 149, 157) if name == "anal" else (110, 121, 131)
        colour = hide(ground(base), a, b, 83, 0.6)
        if name == "pectoral_under":
            colour = mix(colour, (232, 235, 233), 0.6 * step(0.05, 0.0, p))
        else:
            colour = mix(colour, (206, 212, 212), 0.55 * step(0.0110, 0.0025, edge) * (0.6 if name == "pelvic" else 1))
        return colour * (1 - (0.30 if name == "pectoral_under" else 0.10) * step(0.0060, 0.0010, edge))[..., None]
    # The back fins: dark, on the first one arcs and a few spots near the foot.
    colour = hide(ground((86, 97, 110)), a, b, 61)
    if name == "dorsal_1":
        arcs = [([(0.449, 0.147), (0.462, 0.152), (0.474, 0.160), (0.486, 0.172), (0.500, 0.180), (0.514, 0.180)], 0.9), ([(0.466, 0.140), (0.480, 0.148), (0.494, 0.160), (0.508, 0.166), (0.519, 0.162)], 0.9),
                ([(0.488, 0.138), (0.500, 0.146), (0.512, 0.148), (0.522, 0.142)], 0.8), ([(0.528, 0.182), (0.531, 0.165), (0.533, 0.148)], 0.6)]
        colour = mix(colour, BAR, 0.45 * draw_lines(a, b, [([(x * LENGTH, y * LENGTH) for x, y in line], 0.20, s) for line, s in arcs]))
        spots = [(0.456, 0.1525, 0.55), (0.472, 0.1500, 0.62), (0.488, 0.1555, 0.60), (0.476, 0.1690, 0.52), (0.503, 0.1555, 0.60), (0.492, 0.1800, 0.46), (0.520, 0.1530, 0.55), (0.513, 0.1735, 0.52),
                 (0.535, 0.1390, 0.52), (0.484, 0.1415, 0.60), (0.510, 0.1390, 0.58), (0.529, 0.1700, 0.42), (0.508, 0.1890, 0.38), (0.460, 0.1410, 0.55)]
        colour = mix(colour, SPOT, 0.85 * draw_spots(a, b, [(x * LENGTH, y * LENGTH, r, r, 1) for x, y, r in spots]))
        return colour * (1 - 0.18 * step(0.150, 0.200, q) - 0.12 * step(0.0045, 0.0010, edge))[..., None]
    colour = mix(colour, SPOT, 0.70 * draw_spots(a, b, [(0.668 * LENGTH, 0.1075 * LENGTH, 0.42, 0.42, 1), (0.684 * LENGTH, 0.1065 * LENGTH, 0.40, 0.40, 1)]))
    return colour * (1 - 0.20 * step(0.0050, 0.0010, edge))[..., None]


def paint_front(attrs):
    """The lips from ahead: pale, with the dark slit between them, and the nostrils."""
    x, y = attrs[..., 0], attrs[..., 1]
    line = MOUTH_LINE[0] + 0.00075 * (1 - x / 0.05)
    colour = ramp(y - line, [-0.008, -0.004, 0, 0.004, 0.0075, 0.0125], [(150, 154, 155), (152, 156, 157), (154, 159, 159), (156, 161, 161), (96, 106, 116), (84, 95, 107)])
    dots = draw_spots(x * LENGTH, y * LENGTH, [(0.6 + 1.02 * i, (0.0832 + 0.0012 * (i % 2)) * LENGTH, 0.26, 0.24, 0.6) for i in range(8)])
    colour = mix(colour, SPOT, dots)
    nostril = np.hypot((x - 0.0385) / 0.0040, (y - line - 0.0050) / 0.0015)
    colour = mix(colour, (44, 48, 55), 0.9 * step(1.25, 0.85, nostril))
    return mix(colour, (38, 40, 46), 0.95 * (y > line - 0.0003) * step(0.0018, 0.0010, y - line))


def paint_vault(attrs, floor):
    """Inside of the mouth: white, a grey band of the tiny teeth behind the lip, folds, darker towards the throat."""
    x, way = attrs[..., 0], attrs[..., 1]
    from_lip = np.minimum(way * 1.2, np.interp(way, PALATE[0], PALATE[1]) - x)
    colour = ramp(way, [0, 8, 16, 21, 24], [(236, 236, 232), (228, 229, 226), (204, 207, 206), (142, 148, 152), (92, 98, 105)])
    colour = mix(colour, (164, 169, 170), 0.75 * step(0.55, 0.95, from_lip) * step(2.3, 1.8, from_lip))
    swing = np.sin(x * 0.95 + 1.6 * noise(x * 0.2, way * 0.12, 98 + floor))
    return colour * (1 + 0.035 * swing * step(3, 7, way) + 0.10 * (noise(x * 0.25, way * 0.25, 97 + floor) - 0.5))[..., None]


def paint_throat(attrs):
    """Dark filter pads: black meshes in pale frames, seen at the end of the mouth."""
    u, v = attrs[..., 0], attrs[..., 1]
    colour = ramp(np.abs(v - 14), [0, 8, 14], [(34, 38, 45), (46, 51, 58), (112, 119, 124)])
    pad = np.abs(u % 9 - 4.5)
    colour = mix(colour, (112, 119, 124), 0.80 * step(3.4, 4.2, pad) * (np.abs(v - 14) < 12))
    colour = mix(colour, (66, 72, 80), 0.55 * ((v % 3) < 1) * (pad < 3.4))
    return colour


PALATE = (np.concatenate([[0], np.cumsum([np.hypot(b[RIDGE, 0] - a[RIDGE, 0], b[0, 2] - a[0, 2]) for a, b in zip(RINGS[:HINGE], RINGS[1:HINGE + 1])])]), [ring[RIDGE, 0] for ring in RINGS[:HINGE + 1]])
HEAD_SPOTS, TRUNK, PECTORAL_SPOTS = [], ([], []), []


def paint(model, parts):
    HEAD_SPOTS[:] = head_spots()
    for into, made in zip(TRUNK, trunk_pattern()):
        into[:] = made
    PECTORAL_SPOTS[:] = fin_spots(parts["pectoral"], 1.62, 0.42, 5, 0.70)
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        colour[box][mask[box]] = painter(attrs[box])[mask[box]]
        alpha[mask] = True
    show("skin", paint_skin)
    show("skin_back", paint_skin)
    show("eye", paint_eye)
    show("front", paint_front)
    show("roof", lambda attrs: paint_vault(attrs, 0))
    show("floor", lambda attrs: paint_vault(attrs, 1))
    show("throat", paint_throat)
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    return paintkit.bleed(colour, alpha, 2)


# ---------------------------------------------------------------------------------------------
# Animations. Ten metres of shark cruise with one slow beat after the other, and the head hardly turns.

CHAIN = ("body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)


def undulate(clip, amplitude, wave, share=1.0):
    """A wave travels down the body: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the sideways swing at places along the length, in shares of it, `wave` the wavelength."""
    def swing(d, phase):
        return share * np.interp(d, *amplitude) * np.sin(2 * np.pi * (phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        return -np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(CHAIN):
        clip.rotate(bone, lambda phase, i=index: (0, heading(i, phase) - (heading(i - 1, phase) if i else 0), 0))
    # animated positions count X the other way round; the body turns about 0.25
    clip.track("root", "position", lambda phase: (-LENGTH * np.interp(0.25, [0, JOINTS[0]], [swing(0.0, phase), swing(JOINTS[0], phase)]), 0.0, 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))
    stiff = ([0, 0.20, 0.43, 0.735, 0.805, 1.0], [0.010, 0.006, 0.014, 0.052, 0.0645, 0.108])

    idle = animkit.Clip(6.0, 40)
    undulate(idle, stiff, 1.35, 0.26)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.8 * sine(phase, 1, 60), 0, s * 3.0 * sine(phase, 1, 20)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, 0, s * 1.5 * sine(phase, 1, 90)))
    clips["idle"] = idle

    swim = animkit.Clip(2.4, 40)
    undulate(swim, stiff, 1.35)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (1 + 2.0 * sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 2))
    clips["swim"] = swim

    dart = animkit.Clip(1.2, 32)
    undulate(dart, ([0, 0.20, 0.43, 0.735, 0.805, 1.0], [0.016, 0.009, 0.022, 0.072, 0.0885, 0.145]), 1.30)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 22, -sign * 6))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 10, 0))
    clips["dart"] = dart

    # Out of the water it lies on its belly, with its fins spread on the ground. The tail comes up with
    # effort, sinks faster and stays down for a while; the gills labour with the jaw.
    flop = animkit.Clip(5.0, 50)

    def heave(phase, late=0.0):
        rise = np.clip((phase - late) / 0.34, 0, 1)
        fall = np.clip((phase - late - 0.36) / 0.20, 0, 1)
        return (rise * rise * (3 - 2 * rise)) * (1 - fall * fall * (3 - 2 * fall))
    for bone, rest, lift, late in (("rear", 4.0, 3.5, 0.02), ("tail", 5.0, 5.0, 0.07), ("caudal_fin", 2.0, 7.0, 0.12)):
        flop.rotate(bone, lambda phase, r=rest, l=lift, t=late: (r + l * heave(phase, t), 0.35 * l * np.sin(2 * np.pi * phase) * heave(phase, t), 0))
    flop.rotate("body", lambda phase: (-0.5 * heave(phase, 0.0), 0, 0))
    flop.rotate("jaw", lambda phase: (0.8 + 2.6 * max(0.0, sine(phase, 2, 200)), 0, 0))
    for side, sign in both:
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (24 + 5 * heave(phase, 0.05))))
        flop.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 24))
    clips["flop"] = flop

    # Straining plankton: the short slit becomes a wide round hole. The game blends it over the others.
    gape = animkit.Clip(1.0, 4)
    gape.hold("snout", "rotation", (-SNOUT_UP, 0, 0))
    gape.hold("jaw", "rotation", (JAW_DOWN, 0, 0))
    gape.hold("cheeks", "scale", (SPREAD, FOLD, 1))
    gape.hold("cheeks", "position", (0, -SINK * FOLD, 0))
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
    shark, fin_parts = build()
    print(f"{len(shark.faces())} faces, {shark.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in shark.faces()}):
            corners = np.concatenate([face.uvs for face in shark.faces() if face.island == part])
            print(part, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(shark)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(14, 7, 1.0)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
