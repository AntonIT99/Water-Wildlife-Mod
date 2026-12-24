"""Oceanic whitetip shark (Carcharhinus longimanus): model, texture and animations.

    python tools/species/oceanic_whitetip_shark.py            writes the three asset files
    python tools/species/oceanic_whitetip_shark.py --layout   writes a texture that shows the layout instead

An adult of 220 cm total length at real size: 16 units to the block, so 35.2 units from the snout to the tip
of the upper tail lobe. Proportions are shares of that length, `d` behind the tip of the snout and `y` above
the lowest point of the belly's line, measured on photographs of living animals from the side, breadths and the
reach of the pectoral fins on a photograph from below. The whole animal hangs LIFT higher, as its drooping
pectoral fins and the lower tail lobe reach far below the belly.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "oceanic_whitetip_shark"
WIDTH, HEIGHT = 512, 512
DENSITY = 20.5  # texels per unit
EYE_DENSITY = 38
LENGTH = 35.2
SCALE = LENGTH / 24  # small distances inside the mouth are given for an animal of 24 units
LIFT = 0.076


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width. From the side the snout is
# a low wedge, from below it is broad and round; the back rises to a hump before the first dorsal fin.
OUTLINE = Profile(("top", "bot", "w"), [(d, up + LIFT, down + LIFT, w) for d, up, down, w in (
    (0.000, 0.0510, 0.0440, 0.0100),
    (0.006, 0.0565, 0.0395, 0.0225),
    (0.020, 0.0635, 0.0345, 0.0375),
    (0.043, 0.0745, 0.0300, 0.0490),
    (0.064, 0.0845, 0.0275, 0.0550),  # the mouth
    (0.083, 0.0930, 0.0185, 0.0588),
    (0.106, 0.1022, 0.0138, 0.0622),
    (0.137, 0.1137, 0.0102, 0.0655),
    (0.172, 0.1262, 0.0076, 0.0685),
    (0.235, 0.1430, 0.0062, 0.0712),
    (0.300, 0.1568, 0.0060, 0.0712),
    (0.350, 0.1603, 0.0072, 0.0688),
    (0.420, 0.1525, 0.0112, 0.0632),
    (0.500, 0.1355, 0.0185, 0.0528),
    (0.570, 0.1200, 0.0262, 0.0415),
    (0.640, 0.1055, 0.0340, 0.0312),
    (0.705, 0.0895, 0.0408, 0.0222),
    (0.735, 0.0805, 0.0430, 0.0180),  # the pit before the tail fin
    (0.757, 0.0860, 0.0440, 0.0138),
    (0.800, 0.1020, 0.0520, 0.0086),
    (0.850, 0.1190, 0.0800, 0.0044),
    (0.910, 0.1380, 0.1240, 0.0008),
)])
JOINTS = (0.172, 0.500, 0.705, 0.757)  # head | body | rear | tail | tail fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The head is broad and flat below; the trunk is
# highest in the middle, falls away from the ridge of the back and is widest about its middle.
SNOUT_SHAPE = [(0.45, 0.045), (0.80, 0.165), (0.97, 0.34), (1.00, 0.63), (0.87, 0.83), (0.62, 0.950), (0.31, 0.990)]
HEAD_SHAPE = [(0.39, 0.035), (0.72, 0.145), (0.94, 0.33), (1.00, 0.62), (0.90, 0.81), (0.64, 0.935), (0.33, 0.988)]
BODY_SHAPE = [(0.33, 0.030), (0.66, 0.145), (0.91, 0.34), (1.00, 0.55), (0.93, 0.745), (0.70, 0.900), (0.37, 0.982)]
REAR_SHAPE = [(0.36, 0.040), (0.70, 0.160), (0.93, 0.34), (1.00, 0.52), (0.92, 0.70), (0.70, 0.865), (0.37, 0.970)]
FIN_SHAPE = [(0.30, 0.080), (0.60, 0.220), (0.86, 0.37), (1.00, 0.52), (0.86, 0.67), (0.56, 0.81), (0.26, 0.930)]
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk, stalk and tail fin."""
    stops = [0.030, 0.075, 0.150, 0.280, 0.500, 0.640, 0.735, 0.850]
    shapes = np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, REAR_SHAPE, REAR_SHAPE, FIN_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


STATIONS = np.array(OUTLINE.at)
NECK, FRONT, REAR, TAIL = (int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS)
# The mouth: its front runs along the ring LIP, whose points lie the further back the nearer they are to the
# corner; from there a slit along the line of points CORNER reaches the ring HINGE.
LIP, HINGE, CORNER = 4, 6, 5
BENT = {LIP - 1: (0, 0, 0, 0, 0.002, 0.007, 0.003, 0, 0), LIP: (0, 0, 0, 0, 0.004, 0.0225, 0.0115, 0.0030, 0), LIP + 1: (0, 0, 0, 0, 0.002, 0.0125, 0.005, 0.001, 0)}


# Heights of the line of the mouth, which rises a little towards its corner.
MOUTH_LINE = {(at, k): y + LIFT for (at, k), y in {(LIP, 7): 0.0285, (LIP, 6): 0.0300, (LIP, 5): 0.0335, (LIP + 1, 5): 0.0350, (HINGE, 5): 0.0350}.items()}


def section(i):
    """Half ring across the body at a station, in units."""
    d, bent = STATIONS[i], BENT.get(i, (0,) * POINTS)
    points = [(0.0, 0.0), *shape_at(d), (0.0, 1.0)]
    # a point that lies further back also takes the height and width of that place
    ring = np.array([(fx * OUTLINE("w", d + b), top(d + b) - fy * (top(d + b) - bot(d + b)), d + b) for (fx, fy), b in zip(points, bent)])
    for (at, k), height in MOUTH_LINE.items():
        if at == i:
            ring[k, 1] = height
            if k == CORNER:  # the cheek above it stays full
                ring[k, 0] *= 1.08
    return ring * LENGTH - (0, 0, LENGTH / 2)


# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along the
# flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH

EYE = dict(d=0.0745, y=0.0610 + LIFT, long=0.0053, high=0.0053)  # half axes
EYE_RIM = 1.25

LAYOUT = {"skin": (3, 3), "dorsal_1": (386, 3), "skin_back": (3, 157), "caudal": (308, 157), "pectoral": (3, 333), "pectoral_under": (204, 333), "pelvic": (405, 333), "pelvic_under": (405, 394),
          "dorsal_2": (3, 459), "anal": (66, 459), "eye": (130, 459), "mouth": (462, 333), "teeth": (462, 410)}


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


AXIS = 0.0610 + LIFT  # height of the stalk of the tail


def fins():
    sink = 0.008
    back = lambda d, h: (d, float(top(d)) - sink, h)
    over = lambda *points: [(d, float(top(d)) + height) for d, height in points]
    belly = lambda d, h: (d, float(bot(d)) + sink, h)
    under = lambda *points: [(d, float(bot(d)) - depth) for d, depth in points]
    # The mark of the species: very high, broad to the end and round at the tip like a paddle.
    dorsal_1 = {"F": back(0.330, 0.0), "M": back(0.398, 0.0075), "R": back(0.460, 0.0035), "T": (0.432, float(top(0.432)) + 0.078, 0.0024),
                **edge_points(over((0.357, 0.0270), (0.387, 0.0780), (0.408, 0.1090), (0.428, 0.1280), (0.449, 0.1345), (0.469, 0.1270), (0.4765, 0.1080),
                                   (0.4730, 0.0730), (0.4660, 0.0350), (0.4720, 0.0150), (0.4960, 0.0065), (0.4820, 0.0015)))}
    dorsal_2 = {"F": back(0.642, 0.0), "M": back(0.669, 0.0036), "R": back(0.692, 0.0014),
                **edge_points(over((0.660, 0.0170), (0.675, 0.0285), (0.689, 0.0290), (0.6905, 0.0145), (0.700, 0.0060), (0.724, 0.0035), (0.710, 0.0010)))}
    # The anal fin ends round and its rear edge is cut in deeply.
    anal = {"F": belly(0.644, 0.0), "M": belly(0.670, 0.0036), "R": belly(0.692, 0.0014),
            **edge_points(under((0.663, 0.0190), (0.680, 0.0350), (0.698, 0.0395), (0.7055, 0.0330), (0.6930, 0.0140), (0.722, 0.0045), (0.710, 0.0010)))}
    middle = lambda d: (d, float(top(d) + bot(d)) / 2, 0.0)
    caudal = {"A0": middle(0.760), "A1": middle(0.812), "A2": (0.905, 0.1300 + LIFT, 0.0)}
    edge = [(0.738, 0.0810), (0.775, 0.1010), (0.838, 0.1245), (0.918, 0.1495), (0.968, 0.1670), (0.990, 0.1710), (1.000, 0.1640), (0.984, 0.1410), (0.956, 0.1185), (0.943, 0.1270),
            (0.884, 0.0795), (0.832, 0.0440), (0.807, 0.0200), (0.812, -0.0170), (0.8210, -0.0450), (0.8190, -0.0660), (0.8030, -0.0660), (0.7700, -0.0330), (0.7360, 0.0420)]
    caudal.update(edge_points([(d, y + LIFT) for d, y in edge]))
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    # The pectoral fins are very long and hardly get narrower before their round tips.
    pectoral = {"B0": (-0.026, 0.004, 0.0040), "B1": (-0.026, -0.036, 0.0085), "B2": (-0.026, -0.084, 0.0030), "M": (0.075, -0.056, 0.0044), "T": (0.172, -0.098, 0.0022),
                **edge_points([(0.058, -0.0070), (0.122, -0.0300), (0.182, -0.0640), (0.224, -0.0980), (0.246, -0.1290), (0.247, -0.1510), (0.231, -0.1620), (0.198, -0.1530), (0.144, -0.1250),
                               (0.088, -0.1070), (0.055, -0.1120), (0.032, -0.1290), (0.012, -0.1240), (0.002, -0.0940)])}
    pelvic = {"B0": (-0.016, 0.002, 0.0014), "B1": (-0.016, -0.026, 0.0034), "B2": (-0.016, -0.054, 0.0012), "M": (0.023, -0.036, 0.0018),
              **edge_points([(0.024, -0.0110), (0.046, -0.0270), (0.0565, -0.0440), (0.050, -0.0565), (0.028, -0.0580), (0.011, -0.0750), (0.002, -0.0730)])}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 M", "M E1 E2 T", "T E2 E3 E4", "T E4 E5 E6", "T E6 E7 E8", "M T E8 E9", "M E9 R", "R E9 E10", "R E10 E11 E12"],
                          ["F E2 E8 R", "E2 E4 E6 E8", "E4 E5 E6", "R E8 E10 E11"], "F " + " ".join(f"E{i}" for i in range(1, 13))),
        "dorsal_2": Wedge(dorsal_2, ["F E1 M", "M E1 E2 E3", "M E3 E4 R", "R E4 E5", "R E5 E6 E7"], ["F E2 E3 R", "R E3 E5 E6"], "F E1 E2 E3 E4 E5 E6 E7"),
        "anal": Wedge(anal, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 R", "R E5 E6 E7"], ["F E2 E3 E5", "F E5 E6"], "F E1 E2 E3 E4 E5 E6 E7"),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3 A2", "A2 E3 E4 E10", "E4 E5 E8 E9", "E5 E6 E7 E8", "E4 E9 E10", "A1 A2 E10 E11", "A1 E11 E12", "A0 A1 E12 E13", "A0 E13 E18 E19", "E13 E14 E18", "E14 E15 E17 E18", "E15 E16 E17"],
                        ["A0 E1 E3 E11", "E3 E4 E9 E10", "E3 E10 E11", "E4 E6 E8 E9", "A0 E11 E13 E19", "E13 E15 E17 E19", "E15 E16 E17"], " ".join(f"E{i}" for i in range(1, 20))),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "M E1 E2", "M E2 E3 T", "T E3 E4 E5", "T E5 E6 E7", "T E7 E8 E9", "M T E9 E10", "B1 M E10 B2", "B2 E10 E11", "B2 E11 E12 E13", "B2 E13 E14"],
                          ["B0 E2 E10 B2", "E2 E4 E8 E9", "E2 E9 E10", "E4 E5 E7 E8", "E5 E6 E7", "B2 E10 E12 E13"], "B0 " + " ".join(f"E{i}" for i in range(1, 15))),
        "pelvic": Wedge(pelvic, ["B0 E1 M B1", "M E1 E2 E3", "M E3 E4 E5", "B1 M E5 B2", "B2 E5 E6 E7"], ["B0 E2 E4 B2", "E2 E3 E4", "B2 E4 E6 E7"], "B0 E1 E2 E3 E4 E5 E6 E7"),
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


PECTORAL = paired(0.228, 0.0600, 0.0420 + LIFT, 21.0, 5.0)
PELVIC = paired(0.535, 0.0290, 0.0400 + LIFT, 36.0, -7.0)


def eye_frame():
    """Centre of the right eye on its face of the head, that face's normal, and the directions along and up in it."""
    a, b = section(LIP), section(LIP + 1)
    centre, normal, _, _ = frame_of([a[WIDEST - 1], b[WIDEST - 1], b[WIDEST], a[WIDEST]])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    along = unit(np.array([0, 0.0, 1.0]) - normal * normal[2])
    up = np.cross(along, normal)
    return spot, normal, along, up if up[1] > 0 else -up


def add_mouth(model, rings):
    """Palate, throat and upper teeth in the head, the floor of the mouth and its teeth on the lower jaw."""
    head, jaw = model.mesh("head"), model.mesh("jaw")
    order = list(range(POINTS - 1, CORNER - 1, -1))  # from the middle to the corner
    lip = [rings[LIP][k] for k in order]
    hinge = [rings[HINGE][k] for k in order]
    way = np.concatenate([[0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(lip, lip[1:])])])
    px, py = LAYOUT["mouth"]
    tx, ty = LAYOUT["teeth"]
    roof_y = float(lip[-1][1]) + 0.12 * SCALE
    # rows of points from the lip into the mouth, each with its row on the texture
    roof = [np.array([p[0] * 0.82, roof_y, p[2] + 0.22 * SCALE]) for p in lip]
    roof_back = [np.array([p[0] * 0.80, roof_y - 0.03 * SCALE, z(STATIONS[HINGE] - 0.0015)]) for p in hinge]
    floor = [np.array([p[0] * 0.84, p[1] + rise * SCALE, p[2] + 0.20 * SCALE]) for p, rise in zip(lip, (0.10, 0.10, 0.12, 0.07))]
    floor_back = [np.array([p[0] * 0.84, p[1] + rise * SCALE, z(STATIONS[HINGE] - 0.0030)]) for p, rise in zip(hinge, (0.46, 0.43, 0.32, 0.05))]
    middle = rings[LIP + 1][CORNER]

    def uv(j, row, below):
        return px + 0.5 + float(np.interp(j, range(len(way)), way)) * DENSITY, py + (38 if below else 0) + row
    for side in (1, -1):
        flip = np.array([side, 1, 1])

        def add(mesh, points, uvs, below, **more):
            facing = (0, 1, 0) if below else (0, -1, 0)
            mesh.add([p * flip for p in points], uvs, outward=facing, island="mouth", attrs=[(u - px, v - py) for u, v in uvs], mirrored=side < 0, **more)
        for mesh, near, far, below in ((head, roof, roof_back, False), (jaw, floor, floor_back, True)):
            for a in range(3):
                add(mesh, [lip[a], lip[a + 1], near[a + 1], near[a]], [uv(a, 0, below), uv(a + 1, 0, below), uv(a + 1, 10, below), uv(a, 10, below)], below)
                add(mesh, [near[a], near[a + 1], far[a + 1], far[a]], [uv(a, 10, below), uv(a + 1, 10, below), uv(a + 1, 34, below), uv(a, 34, below)], below)
            for points in ([lip[3], middle, far[3], near[3]], [middle, hinge[3], far[3]]):  # beside the slit
                mesh.add([p * flip for p in points], [uv(2 + n / 4, 6 + 6 * n, below) for n in range(len(points))], outward=(0, 1 if below else -1, 0), island="mouth", mirrored=True)
        throat = [(0, roof_y, z(STATIONS[HINGE] - 0.0022)), roof_back[3] + (0.1, 0, 0), np.array([floor_back[3][0] * 0.55, floor_back[0][1], z(STATIONS[HINGE] - 0.0022)]), (0, floor_back[0][1], z(STATIONS[HINGE] - 0.0022))]
        head.add([np.asarray(p) * flip for p in throat], [uv(j, r, False) for j, r in ((0, 34), (2, 34), (2, 36), (0, 36))], outward=(0, 0, -1), island="mouth", mirrored=True)
        # Upper teeth hang behind the lip, lower ones stand on theirs; both lie hidden while the mouth is shut.
        for mesh, base, tip, row in ((head, (0.95, 0.15, 0.10), (0.90, -0.03, 0.24), 0), (jaw, (0.97, 0.00, 0.04), (0.94, 0.13, 0.12), 10)):
            for a in range(3):
                quad = [(lip[a], base), (lip[a + 1], base), (lip[a + 1], tip), (lip[a], tip)]
                points = [np.array([p[0] * s, p[1] + rise * SCALE, p[2] + deep * SCALE]) * flip for p, (s, rise, deep) in quad]
                if a == 2 and mesh is head:  # shorter towards the corner, where the lip would not hide them
                    points[2][1] += 0.07 * SCALE
                places = [(tx + 0.5 + way[a + m] * DENSITY, ty + row + r) for m, r in ((0, 0), (1, 0), (1, 6), (0, 6))]
                mesh.add(points, places, outward=(0, 0, -1), island="teeth", attrs=[(u - tx, v - ty) for u, v in places], mirrored=side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.40)[1], 0))
    body = model.bone("body", "root", middle_of(0.34))
    head = model.bone("head", "body", middle_of(JOINTS[0]))
    meshes = [head, body]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS[1:]):
        meshes.append(model.bone(name, parent, middle_of(d)))
    rings = [section(i) for i in range(len(STATIONS))]
    jaw = model.bone("jaw", "head", (0, rings[HINGE][CORNER, 1], rings[HINGE][CORNER, 2]))
    parts = fins()
    for name, parent, part in (("dorsal_fin_1", "body", "dorsal_1"), ("dorsal_fin_2", "rear", "dorsal_2"), ("anal_fin", "rear", "anal")):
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

    for i, k, side, points, flat, attrs in loft.quads():
        if i == split - 1:
            continue
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        mesh = jaw if LIP <= i < HINGE and k >= CORNER else meshes[sum(i >= first for first in joints[1:])]
        skin(mesh, points, flat, attrs, side, inside)
    add_mouth(model, rings)

    for side in (1, -1):  # front of the snout
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 8)):
            head.add([rings[0][j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (0.6, 0) for j in corners], outward=(0, 0, -1), island="skin",
                     attrs=[(*rings[0][j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends. It is
    # rounded about the pivot like a ball joint, so that it stays below the skin of the part in front. Behind the first
    # dorsal fin it lies closer under the skin, or one could look into the slit there when the shark arches its back.
    for index, mesh, width, height in zip(joints[1:], meshes[1:], (0.86, 0.90, 0.86, 0.86), (0.74, 0.98, 0.90, 0.90)):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * (ring[0, 1] - centre[1])
        front = (ring - centre) * (width, 1, 1)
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
    outer, inner = [eye_point(1.0, a, -0.02) for a in angles], [eye_point(0.68, a, 0.085) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            head.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"head": (0, NECK), "body": (NECK, split - 1), "rear": (split, joints[3]), "tail": (joints[3], joints[4]), "caudal_fin": (joints[4], len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0078)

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

BACK, FLANK, WHITE, BELLY = (104, 97, 86), (142, 133, 119), (233, 229, 219), (245, 242, 234)
TIP, DUSK, PALE = (243, 241, 234), (52, 48, 46), (190, 181, 167)
GILLS = (0.2000, 0.2130, 0.2255, 0.2375, 0.2480)


def hide(colour, a, b, seed, strength=1.0):
    """Clouds of two sizes and the finest grain. `a`, `b` in units."""
    cloud = 0.55 * noise(a * 0.36, b * 0.55, seed) + 0.45 * noise(a * 1.05, b * 1.30, seed + 1)
    grain = paintkit.cell_random(np.floor(a * DENSITY / 2), np.floor(b * DENSITY / 2), seed + 2)
    return colour * (1 + strength * (0.16 * (cloud - 0.5) + 0.032 * (grain - 0.5)))[..., None]


def ragged(distance, reach, a, b, seed, fray=1.0):
    """Whether a place belongs to a patch that ends `reach` from its middle: whole inside, torn into flecks towards
    the edge, with a few loose ones beyond. Flecks are several texels wide, or they would flicker from afar."""
    torn = 0.40 * noise(a * 1.4, b * 1.4, seed) + 0.34 * noise(a * 3.4, b * 3.4, seed + 1) + 0.26 * noise(a * 6.5, b * 6.5, seed + 2)
    return step(-0.0050, 0.0050, reach - distance + fray * 0.100 * (torn - 0.52))


def border(d):
    """How far below the back, as a share of the depth, the grey gives way to the white, and how softly."""
    at = [0.000, 0.030, 0.06, 0.10, 0.14, 0.18, 0.22, 0.28, 0.36, 0.44, 0.52, 0.60, 0.68, 0.74, 0.80]
    return (np.interp(d, at, [0.92, 0.66, 0.64, 0.62, 0.64, 0.69, 0.75, 0.80, 0.81, 0.80, 0.78, 0.76, 0.76, 0.78, 0.80]),
            np.interp(d, at, [0.09, 0.09, 0.09, 0.10, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.20, 0.20, 0.20, 0.20]))


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    round_ = t * np.interp(d, STATIONS, girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)
    low = (top(d) - y) / (top(d) - bot(d))  # 0 on the back, 1 on the belly

    # Bronze grey above, lighter down the flank, fading into the white below.
    grey = ramp(low, [0.0, 0.10, 0.30, 0.52, 0.80], [BACK, (109, 101, 90), (127, 118, 105), FLANK, (166, 157, 142)])
    white = ramp(low, [0.45, 0.70, 0.90, 1.0], [(203, 196, 183), WHITE, BELLY, BELLY])
    line, soft = border(d)
    waver = 0.060 * (noise(along * 0.6, 0 * along, 5) - 0.5) + 0.090 * (noise(along * 0.8 + 4, round_ * 1.1, 6) - 0.5)
    # On the cheek the grey ends in small flecks.
    waver = waver + 0.16 * (noise(along * 2.6, round_ * 2.6, 7) - 0.5) * np.interp(d, [0.02, 0.06, 0.18, 0.26], [0.3, 1, 1, 0.2])
    pale = step(-1, 1, (low - line - waver) / soft)
    pale = pale * pale * (3 - 2 * pale)
    colour = mix(grey, white, pale)

    # The faint pale band of the requiem sharks along the rear flank, with a darker shade below it.
    centre = np.interp(d, [0.30, 0.45, 0.62, 0.75], [0.440, 0.450, 0.470, 0.500])
    breadth = np.interp(d, [0.30, 0.50, 0.70], [0.050, 0.090, 0.130])
    strength = np.interp(d, [0.300, 0.440, 0.600, 0.715, 0.755], [0, 0.75, 1, 1, 0.4])
    band = np.cos(np.pi / 2 * np.clip(np.abs(low - centre + 0.6 * waver) / breadth, 0, 1)) ** 2 * strength
    below = np.cos(np.pi / 2 * np.clip((low - centre - 1.45 * breadth + 0.6 * waver) / breadth, -1, 1)) ** 2 * strength
    colour = mix(colour, (172, 162, 146), 0.36 * band)
    colour = mix(colour, (98, 90, 80), 0.30 * below * (1 - pale))
    colour = hide(colour, along, round_, 11)

    # A low ridge runs along the middle of the back from one dorsal fin to the other: a dark line between lighter sides.
    ridge = np.interp(d, [0.470, 0.500, 0.625, 0.650], [0, 1, 1, 0])
    colour = mix(colour, (142, 132, 117), 0.25 * ridge * step(0.34, 0.20, round_) * step(0.09, 0.14, round_))
    colour = mix(colour, (84, 77, 68), 0.50 * ridge * step(0.17, 0.03, round_))

    # Head: a dusky shade from the snout through the eye towards the gills.
    dusk = step(1.0, 0.1, np.abs(low - np.interp(d, [0.02, 0.05, 0.12, 0.20], [0.42, 0.46, 0.50, 0.52])) / 0.12) * np.interp(d, [0.010, 0.030, 0.13, 0.22], [0, 1, 0.8, 0])
    colour = mix(colour, (82, 76, 69), 0.36 * dusk * (1 - 0.7 * pale))
    # Small dark pores, the ampullae of Lorenzini, stand in loose rows on the snout.
    cells = np.floor(along * 3.4), np.floor(round_ * 3.4)
    pores = (paintkit.cell_random(*cells, 31) > 0.60) * step(0.085, 0.050, d) * (d > 0.006)
    spot = np.hypot(along * 3.4 - cells[0] - 0.5, round_ * 3.4 - cells[1] - 0.5) < 0.19
    colour *= (1 - 0.11 * pores * spot)[..., None]
    # The foremost point of the snout catches the light, so it is painted duller.
    colour = mix(colour, (112, 104, 93), 0.45 * step(0.0025, 0.0005, d))

    # Socket of the eye: a darker ring.
    lid = np.hypot((d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"])
    colour = mix(colour, (70, 65, 60), 0.55 * step(2.3, 1.3, lid))

    # Nostrils: a short slanting slit low on each side of the snout, with a pale flap before it.
    nostril, _ = paintkit.polyline_distance(d, y - LIFT, [(0.0270, 0.0450), (0.0300, 0.0425), (0.0350, 0.0395)])
    colour = mix(colour, (198, 190, 177), 0.50 * step(0.0050, 0.0030, nostril))
    colour = mix(colour, (56, 50, 47), 0.82 * step(0.0019, 0.0009, nostril))

    # Mouth: the dark line of the lips where the jaw parts from the head, and the furrow behind its corner.
    lip = np.interp(k, [5, 6, 7, 8], [STATIONS[LIP] + BENT[LIP][n] for n in (5, 6, 7, 8)])
    front = np.abs(d - lip) + 9 * (k < 5)
    slit = np.where((d > STATIONS[LIP] + BENT[LIP][5]) & (d < STATIONS[HINGE]), np.abs(k - 5) * 0.025 + 0.004 * step(0.0880, STATIONS[HINGE], d), 9)
    shut = np.minimum(front, slit)
    colour = mix(colour, (242, 238, 229), 0.55 * step(0.0085, 0.0030, shut) * (k >= 5))
    colour = mix(colour, (186, 177, 163), 0.45 * step(0.0060, 0.0025, shut) * (k < 5))
    # Softer towards the jaw, whose steep front would show every step of a hard edge.
    dark = np.where((k >= 5) & (d > lip), 0.75 * step(0.0046, 0.0002, shut), 0.88 * step(0.0028, 0.0010, shut))
    colour = mix(colour, (66, 56, 54), dark)

    # Five gill slits, the last two above the base of the pectoral fin and leaning back.
    for i, at in enumerate(GILLS):
        base, height = (0.0560, 0.0540, 0.0535, 0.0560, 0.0620)[i] + LIFT, (0.0330, 0.0365, 0.0375, 0.0350, 0.0280)[i]
        rise = (y - base) / height
        lean = (0.0000, 0.0010, 0.0020, 0.0045, 0.0070)[i]
        curve = at + lean * np.clip(rise, 0, 1) + 0.0030 * np.clip(rise, 0, 1) * (1 - np.clip(rise, 0, 1))
        inside = (rise > 0) & (rise < 1)
        ends = np.sin(np.pi * np.clip(rise, 0, 1)) ** 0.5
        colour = mix(colour, PALE, 0.40 * inside * (d < curve - 0.0010) * (d > curve - 0.0050 * ends))
        colour = mix(colour, (50, 45, 42), 0.86 * inside * step(0.0021, 0.0011, np.abs(d - curve - 0.0002) / np.maximum(ends, 0.35)))
        colour *= (1 - 0.13 * inside * (d > curve + 0.0014) * (d < curve + 0.0050))[..., None]

    # Soft shadow at the foot of the fins.
    pectoral = np.hypot((d - 0.268) / 0.052, (y - LIFT - 0.0430) / 0.0120)
    pelvic = np.hypot((d - 0.563) / 0.040, (y - LIFT - 0.0400) / 0.0090)
    colour *= (1 - 0.20 * step(1.3, 0.6, pectoral) * (k > 3))[..., None]
    colour *= (1 - 0.16 * step(1.3, 0.6, pelvic) * (k > 3))[..., None]
    on_back = np.maximum(np.interp(d, [0.320, 0.350, 0.455, 0.490], [0, 1, 1, 0]), np.interp(d, [0.635, 0.655, 0.690, 0.715], [0, 1, 1, 0]))
    colour *= (1 - 0.12 * step(0.9, 0.10, round_) * on_back)[..., None]
    # The pit before the tail fin: a dark crescent on the stalk.
    colour *= (1 - 0.20 * step(0.0080, 0.0020, np.abs(d - 0.735)) * step(0.34, 0.16, low))[..., None]
    # In the tail fin the flesh takes the colours of the fin.
    # Its upper facets catch more light than the flat fin beside them and are painted darker for it.
    tail = tail_colour(d, y) * (1 - np.interp(low, [0.25, 0.60], [1, 0]) * np.interp(d, [0.750, 0.765, 0.795, 0.815], [0.10, 0.22, 0.20, 0.14]))[..., None]
    return mix(colour, tail, step(0.742, 0.795, d))


def paint_eye(attrs):
    """A small round eye with a silvery iris, an upright slit of a pupil and a narrow pale lid."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.1, 0.8], [(216, 212, 194), (197, 192, 172), (152, 147, 130)])
    colour = np.where((np.hypot(a / 0.27, b / 0.64) < 1)[..., None], (22, 21, 22), colour)
    colour = mix(colour, (242, 243, 236), 0.85 * (np.maximum(np.abs(a + 0.34), np.abs(b - 0.36)) < 0.15))
    colour = np.where((rim > 0.80)[..., None], (62, 57, 53), colour)
    return np.where((rim > 1.02)[..., None], (170, 163, 150), colour)


def tail_colour(d, y):
    """Grey like the back, with ragged white on both tips: a large patch below, a small one above."""
    front, _ = paintkit.polyline_distance(d, y, TAIL_EDGE[0:6])
    rear, _ = paintkit.polyline_distance(d, y, TAIL_EDGE[6:15])
    height = y - AXIS
    a, b = d * LENGTH, y * LENGTH
    colour = ramp(height, [-0.120, -0.045, 0.000, 0.040, 0.110], [(169, 159, 144), (158, 148, 132), (142, 132, 118), (124, 115, 103), (113, 105, 94)])
    colour = mix(colour, (86, 79, 71), 0.55 * step(0.011, 0.002, rear + 0.006 * (noise(a, b, 73) - 0.5)) * step(-0.05, 0.0, height))
    colour = mix(colour, (151, 141, 125), 0.40 * step(0.010, 0.002, front) * step(0.99, 0.94, d))
    # a dusky shade before the white of the upper tip, on the small lobe behind the notch
    colour = mix(colour, (79, 73, 67), 0.55 * step(0.070, 0.030, np.hypot(d - TAIL_EDGE[5][0], y - TAIL_EDGE[5][1])))
    colour = hide(colour, a, b, 71)
    lower = np.hypot((d - 0.8150) * 0.9, y - LIFT + 0.0690)
    upper = np.hypot(d - 0.9990, y - LIFT - 0.1690)
    white = np.maximum(ragged(lower, 0.0480, a, b, 101), ragged(upper, 0.0200, a, b, 105, 0.45))
    return mix(colour, TIP, 0.95 * white)


TAIL_EDGE = [tuple(point / LENGTH) for point in fins()["caudal"].outline]


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    if name == "caudal":
        return tail_colour(p, q)
    a, b = p * LENGTH, q * LENGTH
    points = {key: point[:2] / LENGTH for key, point in part.points.items()}
    edge_from = lambda *names: paintkit.polyline_distance(p, q, [points[n] for n in names])[0]
    tip_from = lambda key, dp=0.0, dq=0.0: np.hypot(p - points[key][0] - dp, q - points[key][1] - dq)
    waver = 0.010 * (noise(a * 0.8, b * 0.8, 89) - 0.5)
    if name == "dorsal_1":
        height = (q - points["F"][1]) / (points["E5"][1] - points["F"][1])
        colour = ramp(height, [0.0, 0.30, 0.75, 1.0], [(111, 102, 89), (131, 121, 107), (124, 115, 102), (111, 103, 92)])
        colour = mix(colour, (90, 84, 75), 0.45 * step(0.012, 0.002, edge_from("F", "E1", "E2", "E3", "E4") + waver * 0.5))
        colour = mix(colour, (158, 148, 132), 0.40 * step(0.010, 0.002, edge_from("E7", "E8", "E9", "E10")))
        colour = hide(colour, a, b, 61)
        # the white reaches further down along the rear edge than along the front
        distance = np.maximum(points["E5"][1] - q, 0) + 0.45 * np.maximum(points["E6"][0] - p, 0)
        return mix(colour, TIP, 0.95 * ragged(distance, 0.0370, a, b, 111, 0.85))
    if name == "dorsal_2":
        height = (q - points["F"][1]) / (points["E3"][1] - points["F"][1])
        colour = ramp(height, [0.0, 0.4, 1.0], [(113, 104, 92), (104, 96, 85), (84, 77, 70)])
        colour = hide(mix(colour, DUSK, 0.65 * step(0.028, 0.010, tip_from("E3") + waver)), a, b, 67)
        return mix(colour, (214, 208, 196), 0.75 * ragged(edge_from("E2", "E3", "E4"), 0.0030, a, b, 113, 0.12))
    if name == "anal":
        depth = (points["F"][1] - q) / (points["F"][1] - points["E3"][1])
        colour = ramp(depth, [0.0, 0.30, 0.65, 1.0], [(196, 187, 172), (169, 159, 144), (113, 105, 94), (70, 64, 60)])
        return hide(mix(colour, DUSK, 0.80 * step(0.034, 0.012, tip_from("E3") + waver)), a, b, 69)
    under = name.endswith("_under")
    if "pectoral" in name:
        outwards = np.clip(p / points["E5"][0], 0, 1)
        colour = ramp(outwards, [0.0, 0.45, 0.85], [(241, 238, 229), (228, 223, 212), (212, 206, 193)] if under else [(113, 104, 92), (122, 113, 99), (115, 106, 95)])
        if under:
            # below, the fin is pale and clouded with grey, most of all before the tip
            cloud = ragged(np.abs(outwards - 0.70) * 0.16, 0.0060, a, b, 115, 1.15)
            colour = mix(colour, (156, 146, 131), 0.62 * cloud)
            colour = mix(colour, (151, 142, 128), 0.55 * step(0.008, 0.002, edge_from("B0", "E1", "E2", "E3", "E4")))
            colour = mix(colour, (147, 138, 124), 0.45 * step(0.010, 0.002, edge_from("E8", "E9", "E10", "E11")))
        else:
            colour = mix(colour, (93, 85, 76), 0.40 * step(0.012, 0.002, edge_from("B0", "E1", "E2", "E3")))
            colour = mix(colour, (158, 148, 132), 0.50 * step(0.018, 0.004, edge_from("E10", "E11", "E12", "E13")))
        # the rays inside show as faint streaks towards the edge
        fan = np.sin(np.arctan2(q + 0.010, p + 0.060) * 50)
        colour = hide(colour * (1 + 0.020 * fan * step(0.02, 0.07, p))[..., None], a, b, 79)
        # white from the tip inwards, a little further along the rear edge
        distance = np.hypot(p - 0.247, (q + 0.150) * 0.75)
        return mix(colour, TIP, 0.95 * ragged(distance, 0.0680, a, b, 117))
    outwards = np.clip(p / points["E3"][0], 0, 1)
    colour = ramp(outwards, [0.0, 0.6, 1.0], [(238, 234, 225), (222, 216, 204), (206, 199, 186)] if under else [(147, 137, 122), (129, 119, 105), (118, 108, 97)])
    return mix(hide(colour, a, b, 83), TIP, 0.95 * ragged(np.hypot(p - 0.0560, (q + 0.0530) * 0.8), 0.0240, a, b, 119, 0.65))


def paint_mouth(attrs):
    """Pale flesh, pinker behind the lip and dark in the throat; the upper half of the picture is the palate."""
    s, row = attrs[..., 0], attrs[..., 1] % 38
    colour = ramp(row, [0, 2, 9, 20, 32, 38], [(204, 184, 176), (208, 174, 166), (196, 150, 143), (146, 98, 95), (70, 45, 48), (36, 25, 28)])
    fold = np.sin(row * 1.1 + 0.8 * noise(s * 0.2, row * 0.2, 97))
    return colour * (1 + 0.05 * fold)[..., None]


def paint_teeth(attrs):
    """Broad triangles close together above, slender points below."""
    s, row = attrs[..., 0], attrs[..., 1]
    upper = row < 8
    spike = np.abs(s % 5 - 2.5)
    solid = np.where(upper, (row < 1.5) | (spike < np.interp(row, [1.5, 6], [2.5, 0.5])), (row < 11.2) | (np.abs(s % 4 - 2) < np.interp(row, [11.2, 15.5], [1.5, 0.6])))
    colour = ramp(np.where(upper, row, row - 10), [0, 1.5, 6], [(198, 162, 155), (234, 230, 218), (247, 245, 238)])
    return colour, solid


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    girths = [np.hypot(*np.diff(section(i)[:, :2], axis=0).T).sum() for i in range(len(STATIONS))]

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        colour[box][mask[box]] = painter(attrs[box])[mask[box]]
        alpha[mask] = True
    show("skin", lambda attrs: paint_skin(attrs, girths))
    show("eye", paint_eye)
    show("mouth", paint_mouth)
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "teeth", WIDTH, HEIGHT)
    teeth, solid = paint_teeth(attrs)
    colour[mask], alpha[mask] = teeth[mask], solid[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. It has to swim to breathe, so even the idle animation is a slow cruise.

SPINE = ("head", "body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
BODY_PIVOT = 0.34
GAPE = 36
STIFF = ([0, 0.172, 0.50, 0.705, 0.757, 1.0], [0.015, 0.009, 0.017, 0.048, 0.062, 0.115])
FLOP_HEIGHT = -(0.084 + LIFT - 0.071) * LENGTH  # brings the flank down to the ground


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

    # The long pectoral fins are wings that carry it: they are held out stiffly and give only a little.
    idle = animkit.Clip(2.2, 40)
    undulate(idle, STIFF, 1.30, 0.55)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0.8 * sine(phase, 1, 60), 0, s * (0.5 + 1.5 * sine(phase, 1, 20))))
    idle.rotate("jaw", lambda phase: (0.4 + 0.4 * sine(phase, 1, 30), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(1.25, 36)
    undulate(swim, STIFF, 1.25, 0.90)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 2, s * 1.4 * sine(phase, 1, 90 - 90 * s)))
    clips["swim"] = swim

    dart = animkit.Clip(0.5, 24)
    undulate(dart, ([0, 0.172, 0.50, 0.705, 0.757, 1.0], [0.028, 0.014, 0.030, 0.072, 0.090, 0.155]), 1.2)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 15, -sign * 5))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 10, 0))
    clips["dart"] = dart

    # The warning before a bite: the long pectoral fins pressed down stiffly, the back arched with the snout a little
    # raised, the mouth just open, and slow exaggerated beats in which the heavy front swings with the tail.
    threat = animkit.Clip(2.8, 48)
    undulate(threat, ([0, 0.172, 0.50, 0.705, 0.757, 1.0], [0.050, 0.022, 0.028, 0.060, 0.075, 0.125]), 1.5,
             bend={"rear": 4, "tail": 3, "caudal_fin": 4}, pitch={"body": -2, "head": -9, "rear": -8, "tail": -5, "caudal_fin": 6})
    threat.rotate("root", lambda phase: (1.0 * sine(phase, 2, 40), 3 * sine(phase, 1, 60), 5 * sine(phase, 1, 20)))
    for side, sign in both:
        threat.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 5, -s * (32 + 2 * sine(phase, 2, 30))))
        threat.hold(f"pelvic_{side}", "rotation", (0, 0, -sign * 12))
    threat.rotate("jaw", lambda phase: (6 + 1.5 * sine(phase, 1, 30), 0, 0))
    clips["threat"] = threat

    # Out of the water, on its left side: heavy beats that lift the tail and let it fall, then a short pause.
    flop = animkit.Clip(2.4, 56)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.30) + 0.12 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_HEIGHT + 0.7 * SCALE * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 3), ("head", 8), ("rear", -13), ("tail", -10), ("caudal_fin", -12)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 12 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))  # pressed flat between body and ground
    flop.hold("pelvic_left", "scale", (0.35, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 24 - 14 * max(0.0, curl(phase)), -12))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a bite.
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
    shark, fin_parts = build()
    print(f"{len(shark.faces())} faces, {shark.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in shark.faces()}):
            corners = np.concatenate([face.uvs for face in shark.faces() if face.island == part])
            print(part, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(shark)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(4, 3, 0.4)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
