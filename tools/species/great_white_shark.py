"""Great white shark (Carcharodon carcharias): model, texture and animations.

    python tools/species/great_white_shark.py            writes the three asset files
    python tools/species/great_white_shark.py --layout   writes a texture that shows the layout instead

An adult of 400 cm total length at real size: 16 units to the block, so 64 units from the snout to the tip of
the upper tail lobe. Heights are shares of that length above the axis of the body, `y`, measured on photographs of
living animals from the side; so are the distances `s` behind the snout. A shark filmed from two metres away
shows its head too long and its tail too short, therefore `real` turns `s` into the true share of the length, `d`, by
the published proportions of the species. Breadths are from photographs from the front and from above.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, write_json
from paintkit import mix, noise, ramp, step

NAME = "great_white_shark"
WIDTH, HEIGHT = 512, 512
DENSITY = 11  # texels per unit
EYE_DENSITY = 24
TOOTH_DENSITY = 18
LENGTH = 64.0
AXIS = 0.0940  # height of the axis of the body above the ground


def real(s):
    """From places along the photographs to places along the shark."""
    return np.interp(s, [0.000, 0.080, 0.145, 0.282, 0.345, 0.430, 0.550, 0.635, 0.755, 0.850, 1.000],
                     [0.000, 0.073, 0.133, 0.240, 0.300, 0.383, 0.505, 0.586, 0.716, 0.812, 1.000])


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width with the keels.
STATIONS_SEEN = [
    (0.000, 0.0045, -0.0060, 0.0065),
    (0.008, 0.0100, -0.0125, 0.0190),
    (0.025, 0.0165, -0.0215, 0.0285),
    (0.050, 0.0265, -0.0310, 0.0385),
    (0.080, 0.0375, -0.0375, 0.0480),
    (0.108, 0.0485, -0.0610, 0.0560),
    (0.145, 0.0605, -0.0745, 0.0650),
    (0.190, 0.0725, -0.0830, 0.0735),
    (0.235, 0.0815, -0.0870, 0.0800),
    (0.290, 0.0905, -0.0890, 0.0860),
    (0.345, 0.0985, -0.0905, 0.0900),
    (0.400, 0.1040, -0.0905, 0.0910),
    (0.460, 0.1035, -0.0860, 0.0880),
    (0.530, 0.0925, -0.0740, 0.0790),
    (0.600, 0.0755, -0.0600, 0.0665),
    (0.670, 0.0575, -0.0460, 0.0530),
    (0.740, 0.0405, -0.0350, 0.0395),
    (0.795, 0.0245, -0.0260, 0.0315),
    (0.850, 0.0105, -0.0130, 0.0290),  # the pit before the tail fin, where the keels are broadest
    (0.878, 0.0110, -0.0120, 0.0150),
    (0.902, 0.0020, -0.0010, 0.0010),
]
OUTLINE = Profile(("top", "bot", "w"), [(real(s), AXIS + top, AXIS + bot, w) for s, top, bot, w in STATIONS_SEEN])
STATIONS = np.array(OUTLINE.at)
LIP, HINGE, NECK, FRONT, REAR, TAIL = 4, 6, 8, 13, 16, 18
JOINTS = tuple(STATIONS[i] for i in (NECK, FRONT, REAR, TAIL))  # head | body | rear | tail | tail fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. The stalk of the tail is flat, with a sharp keel on each side.
SNOUT_SHAPE = [(0.42, 0.040), (0.77, 0.180), (0.97, 0.40), (1.00, 0.60), (0.87, 0.80), (0.61, 0.930), (0.31, 0.985)]
HEAD_SHAPE = [(0.39, 0.030), (0.74, 0.150), (0.95, 0.36), (1.00, 0.57), (0.92, 0.76), (0.70, 0.900), (0.37, 0.980)]
BODY_SHAPE = [(0.39, 0.032), (0.73, 0.140), (0.94, 0.31), (1.00, 0.52), (0.93, 0.71), (0.72, 0.870), (0.39, 0.968)]
STALK_SHAPE = [(0.27, 0.060), (0.48, 0.210), (0.62, 0.41), (1.00, 0.52), (0.62, 0.62), (0.47, 0.800), (0.26, 0.940)]
ROOT_SHAPE = [(0.18, 0.080), (0.32, 0.230), (0.44, 0.41), (1.00, 0.51), (0.44, 0.60), (0.31, 0.780), (0.17, 0.920)]
SHAPES = [(0.025, SNOUT_SHAPE), (0.100, HEAD_SHAPE), (0.190, HEAD_SHAPE), (0.345, BODY_SHAPE), (0.530, BODY_SHAPE), (0.850, STALK_SHAPE), (0.878, ROOT_SHAPE)]
POINTS = 9
WIDEST = 4
CORNER = 5
# The edges of the mouth, a wide crescent, from the middle of the front to the corner: x and y, and how far back.
# The lower jaw hangs a little, as it does in most sharks that swim past.
UPPER_LIP = [(0.0, -0.0370, 0.080), (0.0180, -0.0366, 0.0825), (0.0355, -0.0350, 0.0925), (0.0480, -0.0336, 0.1070), (0.0560, -0.0346, 0.1250), (0.0605, -0.0425, 0.1450)]
LOWER_LIP = [(0.0, -0.0465, 0.0860), (0.0170, -0.0460, 0.0885), (0.0335, -0.0440, 0.0975), (0.0460, -0.0418, 0.1100), (0.0545, -0.0412, 0.1270), (0.0605, -0.0425, 0.1450)]
# How far points of the rings beside the mouth lie behind their station.
BENT = {LIP - 1: (0, 0, 0, 0, 0.004, 0.013, 0.006, 0.0010, 0), LIP: (0, 0, 0.001, 0.005, 0.015, 0, 0, 0, 0), LIP + 1: (0, 0, 0, 0.002, 0.007, 0, 0.006, 0.0015, 0)}


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk, stalk and tail fin."""
    stops = [real(s) for s, _ in SHAPES]
    first, last = real(0.530), real(0.850)  # towards the stalk the flank turns into the upper side of the keel ever faster
    if first < d < last:
        d = first + (last - first) * ((d - first) / (last - first)) ** 2
    shapes = np.array([shape for _, shape in SHAPES])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


def lip(points):
    return [np.array([x * LENGTH, (AXIS + y) * LENGTH, z(real(s))]) for x, y, s in points]


def section(i):
    """Half ring across the body at a station, in units."""
    d, bent = STATIONS[i], BENT.get(i, (0,) * POINTS)
    points = [(0.0, 0.0), *shape_at(d), (0.0, 1.0)]
    # a point that lies further back also takes the height and width of that place
    ring = np.array([(fx * OUTLINE("w", d + b), top(d + b) - fy * (top(d + b) - bot(d + b)), d + b) for (fx, fy), b in zip(points, bent)])
    ring = ring * LENGTH - (0, 0, LENGTH / 2)
    upper = lip(UPPER_LIP)
    if i == LIP:
        ring[CORNER:] = upper[3::-1]
    elif i == LIP + 1:
        ring[CORNER] = upper[4]
    elif i == HINGE:
        ring[CORNER] = upper[5]
    return ring


# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along the
# flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH

EYE = dict(d=0.0715, y=AXIS - 0.0010, long=0.0060, high=0.0068)  # half axes
EYE_RIM = 1.22

LAYOUT = {"skin": (3, 3), "skin_back": (3, 206), "caudal": (374, 3), "dorsal_1": (378, 206), "dorsal_2": (480, 206), "anal": (480, 235), "eye": (480, 262),
          "pectoral": (3, 398), "pectoral_under": (155, 398), "pelvic": (307, 398), "pelvic_under": (307, 444), "mouth": (380, 300), "teeth": (380, 440)}


class Wedge:
    """A stiff shark's fin: a sheet with an outline of its own geometry, thick in the middle of its base and
    running out sharp. Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, outline):
        self.points = {name: np.array(point) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline = [self.points[name][:2] for name in outline.split()]
        every = np.array(list(self.points.values()))[:, :2]
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def uv(self, name, corner):
        p, q = self.points[name][:2]
        return corner[0] + (p - self.low[0]) * DENSITY, corner[1] + (self.high[1] - q) * DENSITY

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


def fins():
    sink = 0.010
    back = lambda d, h: (d, float(top(d)) - sink, h)
    belly = lambda d, h: (d, float(bot(d)) + sink * 0.6, h)
    over = lambda *points: [(d, float(top(d)) + height) for d, height in points]
    under = lambda *points: [(d, float(bot(d)) - depth) for d, depth in points]
    above = lambda *points: [(d, AXIS + height) for d, height in points]
    # Tall and triangular, its front edge above the hind part of the base of the pectoral fin.
    dorsal_1 = {"F": back(0.376, 0.0), "M": back(0.432, 0.0095), "R": back(0.480, 0.0040), "T": (0.455, AXIS + 0.162, 0.0036),
                **edge_points(above((0.404, 0.1370), (0.431, 0.1720), (0.455, 0.1960), (0.476, 0.2070), (0.4835, 0.1985), (0.4845, 0.1600), (0.4910, 0.1240), (0.5005, 0.1055), (0.5140, 0.0975), (0.5050, 0.0900)))}
    dorsal_2 = {"F": back(0.710, 0.0), "M": back(0.722, 0.0026), "R": back(0.734, 0.0010),
                **edge_points(over((0.7230, 0.0100), (0.7325, 0.0165), (0.7375, 0.0155), (0.7385, 0.0060), (0.7500, 0.0030), (0.7420, -0.0030)))}
    anal = {"F": belly(0.724, 0.0), "M": belly(0.736, 0.0026), "R": belly(0.748, 0.0010),
            **edge_points(under((0.7370, 0.0100), (0.7465, 0.0170), (0.7520, 0.0160), (0.7530, 0.0060), (0.7640, 0.0030), (0.7560, -0.0030)))}
    # The crescent of a fast swimmer: the lower lobe is nearly as long as the upper.
    caudal = {"A0": (0.812, AXIS - 0.001, 0.0), "A1": (0.858, AXIS + 0.004, 0.0), "A2": (0.915, AXIS + 0.066, 0.0), "A3": (0.880, AXIS - 0.060, 0.0)}
    edge = [(0.806, 0.0085), (0.836, 0.0390), (0.873, 0.0790), (0.918, 0.1150), (0.963, 0.1430), (1.000, 0.1580), (0.9935, 0.1380), (0.9850, 0.1190), (0.9740, 0.1160),
            (0.946, 0.0780), (0.919, 0.0400), (0.9025, 0.0060), (0.9000, -0.0280), (0.9080, -0.0680), (0.9210, -0.1080), (0.9290, -0.1330), (0.9130, -0.1310), (0.880, -0.1020), (0.8430, -0.0560), (0.804, -0.0110)]
    caudal.update(edge_points(above(*edge)))
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.022, 0.006, 0.0040), "B1": (-0.022, -0.034, 0.0095), "B2": (-0.022, -0.074, 0.0030), "M": (0.062, -0.052, 0.0048), "T": (0.142, -0.091, 0.0022),
                **edge_points([(0.046, -0.0080), (0.102, -0.0360), (0.150, -0.0740), (0.184, -0.1130), (0.199, -0.1430), (0.1870, -0.1440), (0.142, -0.1130), (0.090, -0.0930),
                               (0.050, -0.0970), (0.030, -0.1130), (0.011, -0.1100), (0.002, -0.0800)])}
    pelvic = {"B0": (-0.012, 0.002, 0.0014), "B1": (-0.012, -0.022, 0.0034), "B2": (-0.012, -0.044, 0.0010), "M": (0.018, -0.031, 0.0018),
              **edge_points([(0.018, -0.0110), (0.036, -0.0270), (0.041, -0.0370), (0.034, -0.0420), (0.018, -0.0450), (0.008, -0.0590), (0.002, -0.0570)])}
    small = (["F E1 E2 M", "M E2 E3 E4", "M E4 E5 E6"], ["F E1 E2 E4", "F E4 E5"], "F E1 E2 E3 E4 E5 E6")
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 M", "M E1 E2 T", "T E2 E3 E4", "T E4 E5 E6", "M T E6 E7", "M E7 R", "R E7 E8", "R E8 E9 E10"], ["F E2 E6 R", "E2 E4 E5 E6", "R E6 E8 E9"], "F E1 E2 E3 E4 E5 E6 E7 E8 E9 E10"),
        "dorsal_2": Wedge(dorsal_2, *small),
        "anal": Wedge(anal, *small),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3 A2", "A2 E3 E4 E10", "E4 E5 E8 E9", "E5 E6 E7 E8", "E4 E9 E10", "A1 A2 E10 E11", "A1 E11 E12", "A1 E12 E13 A3", "A3 E13 E14 E19", "E14 E15 E18 E19", "E15 E16 E17 E18", "A0 A1 A3 E19", "A0 E19 E20"],
                        ["A0 E2 E4 E11", "E4 E6 E8 E11", "A0 E11 E13 E19", "E13 E16 E18 E19"], " ".join(f"E{i}" for i in range(1, 21))),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "M E1 E2 T", "T E2 E3 E4", "T E4 E5 E6", "T E6 E7", "M T E7 E8", "M E8 E9", "B1 M E9 B2", "B2 E9 E10 E11", "B2 E11 E12"],
                          ["B0 E2 E8 B2", "E2 E3 E7 E8", "E3 E5 E6 E7", "B2 E8 E10 E12"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12"),
        "pelvic": Wedge(pelvic, ["B0 E1 M B1", "M E1 E2 E3", "M E3 E4 E5", "B1 M E5 B2", "B2 E5 E6 E7"], ["B0 E2 E4 B2", "B2 E4 E6 E7"], "B0 E1 E2 E3 E4 E5 E6 E7"),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def paired(d, x, y, droop, trail):
    """Frame of a right paired fin held out from the flank: where it starts, outwards, forwards, up."""
    out = unit([np.cos(np.radians(droop)), -np.sin(np.radians(droop)), 0])
    ahead = unit([0, np.sin(np.radians(trail)), -np.cos(np.radians(trail))])
    ahead = unit(ahead - out * np.dot(out, ahead))
    return np.array([x * LENGTH, (AXIS + y) * LENGTH, z(d)]), out, ahead, np.cross(ahead, out) * np.sign(np.cross(ahead, out)[1])


PECTORAL = paired(0.300, 0.0740, -0.0560, 29.0, 6.0)
PELVIC = paired(0.588, 0.0340, -0.0500, 40.0, -6.0)


def eye_frame():
    """Centre of the right eye on the skin of the head, the normal there, and the directions along and up in it."""
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    rings = [section(i) for i in range(HINGE + 1)]
    for i in range(HINGE):
        for k in range(1, CORNER):
            a, b, c, e = rings[i][k], rings[i + 1][k], rings[i + 1][k + 1], rings[i][k + 1]
            for corners in ((a, b, c), (a, c, e)):
                normal = unit(np.cross(corners[1] - corners[0], corners[2] - corners[0]))
                weights = np.linalg.solve(np.array([[*p[1:], 1.0] for p in corners]).T, [spot[1], spot[2], 1.0])
                if weights.min() >= 0 and abs(normal[0]) > 0.2:
                    spot[0] = weights @ [p[0] for p in corners]
                    normal = normal * np.sign(normal[0])
                    along = unit(np.array([0, 0.0, 1.0]) - normal * normal[2])
                    up = np.cross(along, normal)
                    return spot, normal, along, up if up[1] > 0 else -up
    raise ValueError("the eye lies beside the head")


TOOTH = 0.66     # breadth of a tooth of the upper jaw, in units
GUM = 1.10       # height of the band of gum that carries them
TOOTH_HIGH = 0.80


def mouth_way(points):
    return np.concatenate([[0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(points, points[1:])])])


def add_mouth(model, rings):
    """Palate and throat in the head, the upper teeth on a jaw of their own, the floor of the mouth and its teeth on the
    lower jaw."""
    snout, head, gums, jaw = (model.mesh(name) for name in ("snout", "head", "upper_jaw", "jaw"))
    upper, lower = lip(UPPER_LIP), lip(LOWER_LIP)
    way = mouth_way(upper)
    px, py = LAYOUT["mouth"]
    tx, ty = LAYOUT["teeth"]
    back = z(STATIONS[HINGE]) + 0.5
    corner_y = upper[-1][1]
    roof_y = corner_y + 1.5
    floor_y = (AXIS - 0.0560) * LENGTH
    # rows of points from the lip into the mouth
    roof = [p * (0.80, 1, 1) + (0, rise, deep) for p, rise, deep in zip(upper, (1.7, 1.7, 1.6, 1.4, 1.1, 0.8), (0.75, 0.70, 0.55, 0.40, 0.25, 0.10))]
    floor = [p * (0.86, 1, 1) + (0, rise, deep) for p, rise, deep in zip(lower, (0.42, 0.42, 0.40, 0.30, 0.15, -0.1), (0.62, 0.58, 0.48, 0.34, 0.22, 0.10))]
    wide = 0.80 * upper[-1][0]
    roof_back = [np.array([wide * share, roof_y, back]) for share in (0, 0.30, 0.58, 0.80, 0.93, 1.0)]
    floor_back = [np.array([wide * share, floor_y + 1.2 * share ** 3, back]) for share in (0, 0.30, 0.58, 0.80, 0.93, 1.0)]
    deep = DENSITY * 3.4

    def uv(j, row, below):
        return px + 0.5 + way[j] * DENSITY, py + (44 if below else 0) + row
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for mesh, line, near, far, below in ((snout, upper, roof, roof_back, False), (jaw, lower, floor, floor_back, True)):
            for a in range(5):
                for one, two, r1, r2 in ((line, near, 0, 7), (near, far, 7, deep)):
                    uvs = [uv(a, r1, below), uv(a + 1, r1, below), uv(a + 1, r2, below), uv(a, r2, below)]
                    mesh.add([p * flip for p in (one[a], one[a + 1], two[a + 1], two[a])], uvs, outward=(0, 1 if below else -1, 0), island="mouth",
                             attrs=[(u - px, v - py) for u, v in uvs], mirrored=side < 0)
        throat = [(0, roof_y + 0.3, back), (wide * 1.1, roof_y + 0.3, back), (wide * 0.75, floor_y - 0.3, back), (0, floor_y - 0.3, back)]
        head.add([np.asarray(p, float) * flip for p in throat], [uv(j, r, False) for j, r in ((0, deep - 2), (2, deep - 2), (2, deep), (0, deep))], outward=(0, 0, -1), island="mouth", mirrored=True)
        # Upper teeth hang from their gum behind the lip, lower ones stand on theirs within the upper row.
        for mesh, line, base, tip, row, high in ((gums, upper, (0.955, GUM, 0.22), (0.93, -TOOTH_HIGH + 0.20, 0.30), 0, GUM + TOOTH_HIGH - 0.20), (jaw, lower, (0.95, -0.12, 0.10), (0.90, TOOTH_HIGH * 0.72, 0.42), 36, 0.25 + TOOTH_HIGH * 0.8)):
            for a in range(5):
                points = []
                for j, (share, rise, inwards) in ((a, base), (a + 1, base), (a + 1, tip), (a, tip)):
                    small = (1, 1, 1, 0.9, 0.62, 0.25)[j]
                    share *= (1, 1, 1, 1, 0.95, 0.86)[j]  # well inside the corner
                    points.append((line[j] * (share, 1, 1) + (0, rise * (small if j > 3 else 1) if (rise > 0) == (mesh is gums) else rise * small, inwards * small)) * flip)
                places = [(tx + 0.5 + way[j] * TOOTH_DENSITY, ty + row + r) for j, r in ((a, 0), (a + 1, 0), (a + 1, high * TOOTH_DENSITY), (a, high * TOOTH_DENSITY))]
                mesh.add(points, places, outward=(0, 0, -1), island="teeth", attrs=[((u - tx) / TOOTH_DENSITY, (v - ty - row) / TOOTH_DENSITY, row) for u, v in places], mirrored=side < 0)
    return lower


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.40)[1], 0))
    body = model.bone("body", "root", middle_of(BODY_PIVOT))
    head = model.bone("head", "body", middle_of(JOINTS[0]))
    meshes = [head, body]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS[1:]):
        meshes.append(model.bone(name, parent, middle_of(d)))
    rings = [section(i) for i in range(len(STATIONS))]
    hinge = (0, rings[HINGE][CORNER, 1], rings[HINGE][CORNER, 2])
    snout = model.bone("snout", "head", hinge)  # all before the corner of the mouth and above it: it lifts for a bite
    model.bone("upper_jaw", "snout", hinge)
    jaw = model.bone("jaw", "head", hinge)
    parts = fins()
    for name, parent, part in (("dorsal_fin_1", "body", "dorsal_1"), ("dorsal_fin_2", "tail", "dorsal_2"), ("anal_fin", "tail", "anal")):
        d, y = parts[part].points["F"][:2] / LENGTH
        model.bone(name, parent, (0, y * LENGTH, z(d)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "rear", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])

    # The skin is two pieces on the texture, so the ring between them is there twice.
    split = FRONT + 1
    source = [*range(split), *range(FRONT, len(rings))]
    loft = Loft([rings[i] for i in source], DENSITY, anchor=WIDEST)
    for flat, i in zip(loft.flat, source):
        flat[:, 0] = (WAY[i] + rings[i][:, 2] - z(STATIONS[i])) * DENSITY
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat[:split]).min(axis=0)
    shift = np.array(LAYOUT["skin_back"]) - np.concatenate(loft.flat[split:]).min(axis=0) - corner
    loft.flat = [flat + shift if n >= split else flat for n, flat in enumerate(loft.flat)]
    joints = (0, NECK, split, REAR + 1, TAIL + 1)

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    lower = add_mouth(model, rings)
    chin = {(LIP, k): lower[8 - k] for k in range(CORNER, POINTS)} | {(LIP + 1, CORNER): lower[4]}
    for i, k, side, points, flat, attrs in loft.quads():
        if i == split - 1:
            continue
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        mesh = meshes[sum(i >= first for first in joints[1:])]
        if i < HINGE:
            mesh = snout
        if LIP <= i < HINGE and k >= CORNER:  # the lower jaw, whose edge hangs away from the upper one
            mesh = jaw
            points = [chin.get(at, loft.rings[at[0]][at[1]]) * np.array([side, 1, 1]) for at in ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1))]
        skin(mesh, points, flat, attrs, side, inside)

    for side in (1, -1):  # front of the snout
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 8)):
            snout.add([rings[0][j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (0.6, 0) for j in corners], outward=(0, 0, -1), island="skin",
                      attrs=[(*rings[0][j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends. It is
    # rounded about the pivot like a ball joint, so that it stays below the skin of the part in front.
    for index, mesh, height in zip(joints[1:], meshes[1:], (0.88, 0.90, 0.90, 0.86)):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * (ring[0, 1] - centre[1])
        front = (ring - centre) * (0.86, 1, 1)
        front[:, 1] *= np.where(front[:, 1] > 0, height, 0.90)
        sleeve = Loft([front + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] + (DENSITY * reach, 0), loft.flat[index]]  # shows the skin behind it
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Eyes: small low domes.
    spot, normal, along, up = eye_frame()
    reach = np.array([EYE["long"], EYE["high"]]) * LENGTH * EYE_RIM
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a / LENGTH, b / LENGTH)
    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer, inner = [eye_point(1.0, a, -0.03) for a in angles], [eye_point(0.68, a, 0.15) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            snout.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"head": (0, NECK), "body": (NECK, split - 1), "rear": (split, joints[3]), "tail": (joints[3], joints[4]), "caudal_fin": (joints[4], len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.08)[:2] for a in np.radians([45, 135, 225, 315])], without=("snout", "upper_jaw", "jaw"), tolerance=0.0096)

    upright_frame = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), upright_frame, LAYOUT[name], name, sides=(1,) if name == "caudal" else (1, -1))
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

BACK, FLANK, WHITE = (88, 89, 93), (130, 128, 125), (246, 246, 244)
BLACK = (40, 40, 44)
# Where the grey ends on the flank: a height for each place along the photographs.
BORDER = [(0.000, -0.060), (0.018, -0.045), (0.026, -0.0225), (0.045, -0.0215), (0.060, -0.0215), (0.080, -0.0245), (0.100, -0.0235), (0.130, -0.0235), (0.150, -0.0290), (0.165, -0.0350),
          (0.180, -0.0350), (0.196, -0.0310), (0.202, -0.0420), (0.220, -0.0480), (0.240, -0.0450), (0.252, -0.0400), (0.282, -0.0400), (0.288, -0.0290), (0.298, -0.0270), (0.304, -0.0480),
          (0.316, -0.0620), (0.335, -0.0690), (0.390, -0.0690), (0.405, -0.0780), (0.432, -0.0790), (0.447, -0.0590), (0.480, -0.0510), (0.500, -0.0470), (0.550, -0.0400), (0.590, -0.0340),
          (0.620, -0.0280), (0.636, -0.0150), (0.655, -0.0050), (0.690, -0.0020), (0.740, -0.0020), (0.790, -0.0040), (0.850, -0.0060), (0.890, -0.0100)]
# Gill slits: place and height of the upper end, of the middle and of the lower end.
GILLS = [((0.2790, 0.0420), (0.2835, 0.0000), (0.2845, -0.0400)), ((0.3030, 0.0430), (0.3075, 0.0000), (0.3080, -0.0480)), ((0.3255, 0.0400), (0.3290, 0.0000), (0.3260, -0.0640)),
         ((0.3460, 0.0390), (0.3465, -0.0050), (0.3340, -0.0660)), ((0.3600, 0.0360), (0.3560, -0.0100), (0.3420, -0.0560))]
SCARS = [((0.415, 0.052), (0.440, 0.057), (0.462, 0.058)), ((0.470, 0.010), (0.487, 0.004)), ((0.474, 0.014), (0.492, 0.009)), ((0.590, 0.035), (0.606, 0.029)), ((0.690, 0.026), (0.704, 0.030))]


def seen(points):
    return [(float(real(s)), AXIS + y) for s, y in points]


def hide(colour, a, b, seed, strength=1.0):
    """The skin looks smooth from a distance: only a soft cloudiness and the finest grain. `a`, `b` in units."""
    cloud = 0.6 * noise(a * 0.22, b * 0.34, seed) + 0.4 * noise(a * 0.7, b * 0.9, seed + 1)
    grain = paintkit.cell_random(np.floor(a * DENSITY / 2), np.floor(b * DENSITY / 2), seed + 2)
    return colour * (1 + strength * (0.13 * (cloud - 0.5) + 0.030 * (grain - 0.5)))[..., None]


def torn(a, b, seed):
    """Noise around 0 with large and small features: the ragged line between grey and white."""
    p, q = 0.80 * a + 0.60 * b, 0.80 * b - 0.60 * a  # turned, so that the grid of the noise does not show
    return 0.42 * (noise(p * 0.45, q * 0.45, seed) - 0.5) + 0.70 * (noise(p * 1.4, q * 1.4, seed + 1) - 0.5) + 0.75 * (noise(p * 3.2, q * 3.2, seed + 2) - 0.5)


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    round_ = t * np.interp(d, STATIONS, girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)
    low = (top(d) - y) / (top(d) - bot(d))  # 0 on the back, 1 on the belly
    height = y - AXIS

    grey = ramp(low, [0.0, 0.10, 0.28, 0.50, 0.80], [BACK, (92, 93, 96), (113, 112, 111), FLANK, (134, 131, 128)])
    grey = hide(grey, along, round_, 11)
    blotch = noise(along * 0.30, round_ * 0.42, 31)
    grey = mix(grey, grey * (1.06, 1.02, 0.94), step(0.45, 0.80, blotch) * step(0.08, 0.25, low))
    # head: darker over the snout and round the eye
    grey = mix(grey, (84, 84, 87), 0.45 * step(0.075, 0.0, d))
    white = ramp(low, [0.45, 0.70, 1.0], [(236, 236, 234), WHITE, (251, 251, 250)])
    white = hide(white, along, round_, 21, 0.45)

    # The border: sharp, ragged, with flecks of grey along it.
    line = np.interp(d, *np.array(seen(BORDER)).T)
    away = (y - line) * LENGTH  # units above the border
    rough = np.interp(d, [0.0, 0.05, 0.12, 0.16, 0.24, 0.50, 0.60, 0.80], [0.9, 0.5, 0.35, 0.8, 1.0, 1.1, 1.2, 0.5])
    away = away + rough * torn(along, round_, 41)
    dark = away > 0
    fleck = noise(along * 1.7 + round_ * 1.2, round_ * 1.9 - along * 1.1, 51)
    dark |= (away > -0.75 * rough) & (fleck > 0.78) & (d > 0.11)
    dark &= ~((away < 0.7) & (noise(along * 2.0, round_ * 2.2, 53) > 0.84) & (d > 0.15))
    dark |= (d > 0.64) & (k < 4.12)  # above the keel
    dark &= low < np.interp(d, [0.05, 0.10], [2.0, 0.93])
    colour = np.where(dark[..., None], grey, white)
    # just above the line the grey is darkest, as on most photographs
    colour = np.where((dark & (away < 1.6))[..., None], colour * (1 - 0.13 * step(1.6, 0.3, away))[..., None], colour)
    # Underside of the snout: the dark tip dissolves into the white in smudges.
    smudge = step(0.050, 0.010, d) * noise(along * 1.1, round_ * 1.1, 57)
    colour = mix(colour, (96, 95, 97), 0.75 * step(0.30, 0.55, smudge) * ~dark)

    # Fine dark specks on head and flank, and the pores of the snout.
    speck = noise(along * 2.6, round_ * 2.6, 61)
    colour = mix(colour, colour * 0.80, 0.7 * (speck > 0.90) * dark * step(0.12, 0.35, low))
    pores = paintkit.cell_random(np.floor(along * DENSITY), np.floor(round_ * DENSITY), 63) > 0.90
    colour = mix(colour, colour * 0.80, 0.6 * pores * (d < 0.060) * (d > 0.006) * (height < 0.012))

    # The foremost point of the snout catches the light, so it is painted duller.
    colour = mix(colour, (66, 66, 69), 0.8 * step(0.0090, 0.0010, d))

    # Socket of the eye: a dark ring and a faint fold above it.
    lid = np.hypot((d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"])
    colour = mix(colour, (70, 70, 73), 0.55 * step(2.1, 1.2, lid))
    fold, _ = paintkit.polyline_distance(d, y, [(EYE["d"] - 0.010, EYE["y"] + 0.0085), (EYE["d"], EYE["y"] + 0.0115), (EYE["d"] + 0.013, EYE["y"] + 0.0090)])
    colour = mix(colour, (146, 144, 142), 0.40 * step(0.0024, 0.0008, fold))

    # Nostril: a short upright comma.
    nostril, _ = paintkit.polyline_distance(d, y, seen([(0.0440, -0.0150), (0.0450, -0.0200), (0.0480, -0.0245)]))
    colour = mix(colour, (44, 40, 42), 0.90 * step(0.0017, 0.0009, nostril))

    # Lips: a line of darker flesh along the edge of both jaws, and the crease behind the corner.
    edge = np.array(UPPER_LIP)
    seam, _ = paintkit.polyline_distance(d, x, [(float(real(s)), a) for a, _, s in edge])
    colour = mix(colour, (178, 160, 156), 0.75 * step(0.0026, 0.0012, seam) * (k > 4.7) * (d < STATIONS[HINGE]))
    crease, _ = paintkit.polyline_distance(d, y, seen([(0.1440, -0.0390), (0.1490, -0.0440), (0.1530, -0.0500)]))
    colour = mix(colour, (120, 114, 113), 0.70 * step(0.0020, 0.0008, crease))

    # Five long gill slits, all before the pectoral fin: a dark line, behind it the pale edge of the next flap.
    for slit in GILLS:
        points = seen(slit)
        distance, where = paintkit.polyline_distance(d, y, points)
        at = np.interp(y, [p[1] for p in points][::-1], [p[0] for p in points][::-1])
        inside = (y < points[0][1]) & (y > points[-1][1])
        ends = np.clip(np.sin(np.pi * np.clip(where, 0, 1)) * 3, 0.45, 1)
        colour = mix(colour, colour * 1.12, 0.75 * inside * (d < at - 0.0010) * (d > at - 0.0058 * ends))
        colour *= (1 - 0.11 * inside * (d > at + 0.0010) * (d < at + 0.0060))[..., None]
        colour = mix(colour, (50, 48, 51), 0.92 * step(0.0021, 0.0011, distance / ends))

    # Old scars.
    for n, scar in enumerate(SCARS):
        distance, where = paintkit.polyline_distance(d, y, seen(scar))
        colour = mix(colour, (172, 171, 169), 0.38 * step(0.0013, 0.0006, distance))

    # Soft shadow at the foot of the fins.
    pectoral = np.hypot((d - 0.338) / 0.048, (height + 0.0580) / 0.0110)
    colour *= (1 - 0.22 * step(1.4, 0.6, pectoral) * step(0.030, 0.055, x))[..., None]
    pelvic = np.hypot((d - 0.612) / 0.030, (height + 0.0480) / 0.0070)
    colour *= (1 - 0.16 * step(1.3, 0.6, pelvic) * step(0.012, 0.030, x))[..., None]
    on_back = np.interp(d, [0.365, 0.390, 0.480, 0.510], [0, 1, 1, 0])
    colour *= (1 - 0.18 * step(1.6, 0.2, round_) * on_back)[..., None]
    # The keel: its upper side catches the light, below it lies a shadow.
    keel = step(0.740, 0.800, d) * step(0.890, 0.860, d)
    colour *= (1 + 0.10 * keel * step(1.0, 0.1, np.abs(k - 3.5) * 2) - 0.16 * keel * step(1.0, 0.1, np.abs(k - 4.5) * 2))[..., None]
    # In the tail fin the flesh takes the colours of the fin.
    return mix(colour, tail_colour(d, y), step(0.838, 0.862, d))


def paint_eye(attrs):
    """All black, with the reflection of the sky."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(30, 31, 36), (19, 19, 23), (24, 25, 30)])
    colour = mix(colour, (198, 206, 214), 0.9 * (np.maximum(np.abs(a + 0.34), np.abs(b - 0.40)) < 0.15))
    return np.where((rim > 0.98)[..., None], (74, 73, 76), colour)


def tail_colour(d, y):
    """Grey on both sides, darker towards the rear edge; the root of the lower lobe is mottled with white."""
    edge, _ = paintkit.polyline_distance(d, y, TAIL_EDGE[5:16])
    front, _ = paintkit.polyline_distance(d, y, TAIL_EDGE[0:6])
    a, b = d * LENGTH, y * LENGTH
    colour = ramp(y - AXIS, [-0.13, -0.03, 0.03, 0.15], [(108, 108, 110), (122, 121, 120), (122, 121, 120), (106, 106, 108)])
    colour = mix(colour, (86, 86, 90), 0.55 * step(0.022, 0.002, edge))
    colour = mix(colour, (78, 78, 81), 0.40 * step(0.012, 0.002, front))
    colour = hide(colour, a, b, 71)
    patch = np.hypot((d - 0.838 - 0.35 * (AXIS - 0.022 - y)) / 0.015, (y - AXIS + 0.030) / 0.026)
    pale = patch + 1.5 * torn(a, b, 77) < 0.70
    return np.where(pale[..., None], (226, 226, 223), colour)


TAIL_EDGE = [tuple(point / LENGTH) for point in fins()["caudal"].outline]


def paint_fin(name, attrs, part):
    """Colour of a fin, and which texels its frayed rear edge has lost."""
    p, q = attrs[..., 0], attrs[..., 1]
    whole = np.ones(p.shape, bool)
    a, b = p * LENGTH, q * LENGTH
    points = {key: point[:2] / LENGTH for key, point in part.points.items()}
    line_from = lambda *names: paintkit.polyline_distance(p, q, [points[n] for n in names])[0]
    fray = lambda distance, along, depth, seed: distance > depth * np.maximum(0, noise(along * 1.9, 0 * along, seed) * 1.7 - 0.85) + 0.3 * depth * (noise(along * 4.5, 0 * along, seed + 1) > 0.72)
    if name == "caudal":
        return tail_colour(p, q), fray(line_from("E9", "E10", "E11", "E12", "E13", "E14", "E15"), b, 0.0045, 75)
    ragged = 0.006 * (noise(a * 0.6, b * 0.6, 89) - 0.5)
    if name == "dorsal_1":
        share = (q - points["F"][1]) / (points["E4"][1] - points["F"][1])
        colour = ramp(share, [0.0, 0.25, 0.8, 1.0], [(106, 106, 108), (120, 119, 119), (110, 110, 112), (98, 98, 101)])
        rear = line_from("E5", "E6", "E7", "E8", "E9")
        colour = mix(colour, (82, 82, 86), 0.60 * step(0.022, 0.003, rear))
        colour = mix(colour, (124, 122, 121), 0.35 * step(0.010, 0.002, line_from("F", "E1", "E2", "E3")))
        return hide(colour, a, b, 61), fray(rear, b, 0.0065, 65) | (share < 0.12)
    if name == "dorsal_2":
        colour = np.broadcast_to(np.array((80, 80, 84), float), (*p.shape, 3))
        return hide(colour, a, b, 67), whole
    if name == "anal":
        colour = np.broadcast_to(np.array((232, 231, 228), float), (*p.shape, 3))
        colour = mix(colour, (120, 118, 118), 0.55 * step(0.006, 0.001, line_from("E2", "E3", "E4")))
        return hide(colour, a, b, 69), whole
    under = name.endswith("_under")
    outwards = np.clip(p / points["E3" if "pelvic" in name else "E5"][0], 0, 1)
    if "pectoral" in name:
        rear = line_from("E6", "E7", "E8", "E9", "E10")
        tip = np.hypot(p - points["E5"][0], q - points["E5"][1])
        if under:
            colour = ramp(outwards, [0.0, 0.8], [(248, 248, 246), (238, 238, 235)])
            colour = np.where((step(0.052, 0.044, tip + 1.6 * ragged) > 0.5)[..., None], BLACK, colour)
            colour = mix(colour, (150, 148, 147), 0.55 * step(0.0050, 0.0015, line_from("B0", "E1", "E2", "E3", "E4")))
            colour = mix(colour, (96, 95, 97), 0.65 * step(0.0060, 0.0020, line_from("E6", "E7")))
        else:
            colour = ramp(outwards, [0.0, 0.5, 1.0], [(104, 103, 104), (98, 98, 100), (84, 84, 88)])
            colour = mix(colour, (138, 136, 134), 0.40 * step(0.012, 0.002, line_from("B0", "E1", "E2", "E3")))
            colour = mix(colour, (70, 70, 74), 0.50 * step(0.016, 0.003, rear))
            free = np.hypot(p - points["E10"][0], q - points["E10"][1])  # the free rear corner shows some white
            colour = np.where((free + 1.5 * ragged < 0.012)[..., None], (128, 127, 126), colour)
        fan = np.sin(np.arctan2(q + 0.010, p + 0.050) * 46)
        colour = colour * (1 + 0.022 * fan * step(0.02, 0.06, p))[..., None]
        return hide(colour, a, b, 79), fray(rear, a, 0.0035, 81)
    if under:
        colour = ramp(outwards, [0.0, 1.0], [(247, 247, 245), (234, 233, 230)])
        colour = mix(colour, (110, 108, 109), 0.6 * step(0.0060, 0.0020, line_from("E3", "E4", "E5", "E6")))
    else:  # grey in front, white with ragged edges behind
        colour = np.broadcast_to(np.array((100, 99, 101), float), (*p.shape, 3))
        colour = np.where((line_from("E4", "E5", "E6", "E7") + 1.5 * ragged < 0.009)[..., None], (140, 139, 137), colour)
        colour = mix(colour, (72, 72, 75), 0.7 * step(0.012, 0.006, np.hypot(p - points["E3"][0], q - points["E3"][1])))
    return hide(colour, a, b, 83), whole


def paint_mouth(attrs):
    """Pale flesh, pink behind the lip and dark in the throat; the upper half of the picture is the palate."""
    s, row = attrs[..., 0], attrs[..., 1] % 44
    colour = ramp(row, [0, 1.0, 3, 14, 26, 38], [(206, 190, 184), (150, 100, 98), (88, 52, 54), (112, 70, 71), (74, 48, 51), (34, 24, 28)])
    fold = np.sin(row * 0.9 + 1.2 * noise(s * 0.2, row * 0.2, 97))
    return colour * (1 + 0.05 * fold)[..., None]


def paint_teeth(attrs):
    """Broad triangles above, more slender ones below, each row on its gum; colour and what is not cut out."""
    s, row, which = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    upper = which < 18
    pitch = TOOTH
    place = np.abs(s % pitch - pitch / 2) / (pitch / 2)  # 0 in the middle of a tooth, 1 between two
    gum = np.where(upper, GUM, 0.0)
    high = np.where(upper, TOOTH_HIGH - 0.20, 0.25 + TOOTH_HIGH * 0.8)
    out = np.clip((row - gum) / high, 0, 1)
    return s, place, gum, out, upper, row


def teeth_colour(attrs):
    s, place, gum, out, upper, row = paint_teeth(attrs)
    # above, 0 at the gum and 1 at the point; the picture of the lower teeth has its foot on top as well
    foot = np.where(upper, 0.10, 0.22)
    share = np.clip((out - foot) / (1 - foot), 0, 1)
    solid = np.where(out < foot, True, place < np.where(upper, 0.88, 0.70) * (1 - share) ** 0.9 + 0.04)
    solid = np.where(row < gum, True, solid)
    colour = ramp(out, [0.0, 0.25, 1.0], [(226, 214, 204), (244, 242, 236), (252, 251, 247)])
    flesh = ramp(row / GUM, [0.0, 0.6, 1.0], [(168, 104, 102), (186, 112, 110), (204, 150, 144)])
    flesh = flesh * (0.86 + 0.24 * noise(s * 4.0, row * 5.0, 91))[..., None]  # folded, as it is stretched over the roots
    is_flesh = np.where(upper, row < gum + 0.06, out < 0.16)
    return np.where(is_flesh[..., None], flesh, colour), solid


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    lost = np.zeros((HEIGHT, WIDTH), bool)
    girths = [np.hypot(*np.diff(section(i)[:, :2], axis=0).T).sum() for i in range(len(STATIONS))]

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        painted = painter(attrs[box])
        if isinstance(painted, tuple):
            painted, whole = painted
            lost[box] |= mask[box] & ~whole
        colour[box][mask[box]] = painted[mask[box]]
        alpha[mask] = True
    show("skin", lambda attrs: paint_skin(attrs, girths))
    show("eye", paint_eye)
    show("mouth", paint_mouth)
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~lost
    mask, attrs = paintkit.bake(faces, "teeth", WIDTH, HEIGHT)
    teeth, solid = teeth_colour(attrs)
    colour[mask], alpha[mask] = teeth[mask], solid[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. It has to swim to breathe, so even the idle animation is a slow cruise. The front of the body is stiff,
# as in a tuna: only the hind third beats.

SPINE = ("head", "body", "rear", "tail", "caudal_fin")
BODY_PIVOT = 0.36
ENDS = (0.0, *JOINTS, 1.0)
JAW_DROP, SNOUT_LIFT = 41, 9
PLACES = [0, JOINTS[0], JOINTS[1], JOINTS[2], JOINTS[3], 1.0]
STIFF = (PLACES, [0.013, 0.006, 0.013, 0.044, 0.066, 0.118])


def undulate(clip, amplitude, wave, share=1.0, bend=None, pitch=None):
    """A wave travels down the body: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the sideways swing at places along the length, in shares of it, `wave` the wavelength.
    `bend` adds degrees of a steady bend and `pitch` degrees of tilt to single bones."""
    bend, pitch = bend or {}, pitch or {}

    def swing(d, phase):
        return share * np.interp(d, *amplitude) * np.sin(2 * np.pi * (phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        return -np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(SPINE):
        carrier = {0: 1, 1: None}.get(index, index - 1)  # the bone it hangs on: head and rear both on the body
        clip.rotate(bone, lambda phase, i=index, c=carrier, name=bone: (
            pitch.get(name, 0), bend.get(name, 0) + heading(i, phase) - (0 if c is None else heading(c, phase)), 0))
    # animated positions count X the other way round
    clip.track("root", "position", lambda phase: (-LENGTH * np.interp(BODY_PIVOT, JOINTS[:2], [swing(JOINTS[0], phase), swing(JOINTS[1], phase)]), 0.0, 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))

    idle = animkit.Clip(3.2, 40)
    undulate(idle, STIFF, 1.35, 0.55)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.2 * sine(phase, 1, 60), 0, s * (1.0 + 1.6 * sine(phase, 1, 20))))
    idle.rotate("jaw", lambda phase: (0.8 + 1.4 * sine(phase, 1, 30), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(1.9, 36)
    undulate(swim, STIFF, 1.3)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 3, s * 1.2 * sine(phase, 1, 90 - 90 * s)))
    clips["swim"] = swim

    dart = animkit.Clip(0.333, 20)
    undulate(dart, (PLACES, [0.022, 0.010, 0.022, 0.066, 0.094, 0.160]), 1.25)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 26, -sign * 10))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 10, 0))
    clips["dart"] = dart

    # The display before a bite (Martin 2007): pectoral fins held sharply down all the while, the back hunched with
    # the snout raised, the mouth agape, and a slow, stiff beat.
    threat = animkit.Clip(2.6, 40)
    undulate(threat, (PLACES, [0.020, 0.010, 0.020, 0.044, 0.062, 0.105]), 1.5,
             pitch={"body": -4, "head": -15, "rear": -11, "tail": -6, "caudal_fin": 6})
    threat.rotate("root", lambda phase: (0.8 * sine(phase, 1, 40), 0, 3.5 * sine(phase, 1, 20)))
    for side, sign in both:
        threat.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 8, -s * (44 + 2 * sine(phase, 1, 30))))
        threat.hold(f"pelvic_{side}", "rotation", (0, 0, -sign * 12))
    threat.rotate("jaw", lambda phase: (17 + 3 * sine(phase, 1, 30), 0, 0))
    threat.hold("snout", "rotation", (-3, 0, 0))
    clips["threat"] = threat

    # Out of the water, on its left side: heavy beats that lift the tail and let it fall, then a long pause.
    flop = animkit.Clip(2.8, 56)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.30) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    ground = LENGTH * (OUTLINE("w", 0.35) - float(top(0.40) + bot(0.40)) / 2)  # from the axis of the roll down to the ground
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 1.0 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 2), ("head", 7), ("rear", -11), ("tail", -11), ("caudal_fin", -13)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 13 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))  # pressed flat between body and ground
    flop.hold("pelvic_left", "scale", (0.35, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 20 - 12 * max(0.0, curl(phase)), -12))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a bite. The snout lifts, the lower jaw drops, and
    # the upper jaw comes out from under the lip.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (JAW_DROP, 0, 0))
    gape.hold("snout", "rotation", (-SNOUT_LIFT, 0, 0))
    gape.hold("upper_jaw", "rotation", (12, 0, 0))
    gape.hold("upper_jaw", "position", (0, 0, -0.30))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(6, 3, 0.4)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
