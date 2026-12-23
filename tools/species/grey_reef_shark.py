"""Grey reef shark (Carcharhinus amblyrhynchos): model, texture and animations.

    python tools/species/grey_reef_shark.py            writes the three asset files
    python tools/species/grey_reef_shark.py --layout   writes a texture that shows the layout instead

An adult of 150 cm total length at real size: 16 units to the block, so 24 units from the snout to the tip
of the upper tail lobe. Proportions are shares of that length, `d` behind the tip of the snout and `y` above
the ground, measured on photographs of living animals from the side, breadths on photographs from above
and from the front. The belly hangs a hand's breadth above y = 0, as the shark never rests on it.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "grey_reef_shark"
WIDTH, HEIGHT = 512, 512
DENSITY = 26  # texels per unit
EYE_DENSITY = 44
LENGTH = 24.0


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0630, 0.0545, 0.0110),
    (0.008, 0.0705, 0.0480, 0.0235),
    (0.026, 0.0800, 0.0425, 0.0345),
    (0.048, 0.0900, 0.0375, 0.0405),
    (0.073, 0.1000, 0.0320, 0.0450),
    (0.108, 0.1130, 0.0195, 0.0505),
    (0.142, 0.1245, 0.0140, 0.0550),
    (0.205, 0.1430, 0.0095, 0.0605),
    (0.270, 0.1580, 0.0088, 0.0637),
    (0.340, 0.1680, 0.0083, 0.0650),
    (0.415, 0.1700, 0.0110, 0.0625),
    (0.490, 0.1620, 0.0180, 0.0560),
    (0.565, 0.1490, 0.0300, 0.0460),
    (0.645, 0.1325, 0.0435, 0.0335),
    (0.725, 0.1130, 0.0540, 0.0220),
    (0.768, 0.1000, 0.0575, 0.0170),
    (0.779, 0.0960, 0.0585, 0.0155),  # the pit before the tail fin
    (0.800, 0.1000, 0.0560, 0.0125),
    (0.835, 0.1160, 0.0700, 0.0068),
    (0.885, 0.1400, 0.1050, 0.0034),
    (0.940, 0.1650, 0.1530, 0.0008),
])
JOINTS = (0.205, 0.490, 0.725, 0.800)  # head | body | rear | tail | tail fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The head is flat below and widest low down.
SNOUT_SHAPE = [(0.46, 0.050), (0.82, 0.230), (0.98, 0.47), (1.00, 0.64), (0.88, 0.82), (0.62, 0.945), (0.31, 0.990)]
HEAD_SHAPE = [(0.40, 0.030), (0.77, 0.180), (0.96, 0.44), (1.00, 0.63), (0.88, 0.80), (0.63, 0.930), (0.32, 0.988)]
BODY_SHAPE = [(0.39, 0.030), (0.73, 0.145), (0.94, 0.32), (1.00, 0.52), (0.92, 0.715), (0.69, 0.885), (0.36, 0.978)]
REAR_SHAPE = [(0.39, 0.040), (0.72, 0.160), (0.93, 0.33), (1.00, 0.51), (0.92, 0.69), (0.70, 0.860), (0.37, 0.970)]
FIN_SHAPE = [(0.30, 0.080), (0.60, 0.220), (0.86, 0.37), (1.00, 0.52), (0.86, 0.67), (0.56, 0.81), (0.26, 0.930)]
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk, stalk and tail fin."""
    stops = [0.026, 0.090, 0.160, 0.300, 0.500, 0.645, 0.800, 0.840]
    shapes = np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, REAR_SHAPE, REAR_SHAPE, FIN_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


STATIONS = np.array(OUTLINE.at)
NECK, FRONT, REAR, TAIL = (int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS)
# The mouth: its front runs along the ring LIP, whose points lie the further back the nearer they are to the
# corner; from there a slit along the line of points CORNER reaches the ring HINGE.
LIP, HINGE, CORNER = 4, 6, 5
BENT = {LIP - 1: (0, 0, 0, 0, 0.003, 0.008, 0.003, 0, 0), LIP: (0, 0, 0, 0.002, 0.012, 0.031, 0.0155, 0.0042, 0), LIP + 1: (0, 0, 0, 0, 0.004, 0.014, 0.005, 0.001, 0)}


# Heights of the line of the mouth, which rises gently from its front to its corner.
MOUTH_LINE = {(LIP, 7): 0.0325, (LIP, 6): 0.0345, (LIP, 5): 0.0385, (LIP + 1, 5): 0.0418, (HINGE, 5): 0.0440}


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

EYE = dict(d=0.0920, y=0.0800, long=0.0088, high=0.0086)  # half axes
EYE_RIM = 1.25

LAYOUT = {"skin": (3, 3), "skin_back": (3, 158), "caudal": (346, 3), "dorsal_1": (346, 158), "dorsal_2": (440, 158), "anal": (440, 206), "eye": (440, 250),
          "pectoral": (3, 316), "pectoral_under": (142, 316), "pelvic": (282, 316), "pelvic_under": (346, 316), "mouth": (3, 420), "teeth": (60, 420)}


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


AXIS = 0.078  # height of the stalk of the tail


def fins():
    sink = 0.008
    back = lambda d, h: (d, float(top(d)) - sink, h)
    over = lambda *points: [(d, float(top(d)) + height) for d, height in points]
    belly = lambda d, h: (d, float(bot(d)) + sink, h)
    under = lambda *points: [(d, float(bot(d)) - depth) for d, depth in points]
    # Upright and slightly sickle-shaped, over the free rear tips of the pectoral fins.
    dorsal_1 = {"F": back(0.348, 0.0), "M": back(0.398, 0.0065), "R": back(0.440, 0.0025), "T": (0.420, float(top(0.420)) + 0.060, 0.0024),
                **edge_points(over((0.374, 0.0340), (0.397, 0.0690), (0.413, 0.0900), (0.426, 0.0985), (0.435, 0.0930), (0.437, 0.0600), (0.443, 0.0270), (0.454, 0.0110), (0.476, 0.0045), (0.466, 0.0020)))}
    dorsal_2 = {"F": back(0.676, 0.0), "M": back(0.697, 0.0030), "R": back(0.717, 0.0012),
                **edge_points(over((0.692, 0.0165), (0.707, 0.0260), (0.716, 0.0255), (0.718, 0.0140), (0.726, 0.0065), (0.744, 0.0048), (0.734, 0.0015)))}
    anal = {"F": belly(0.670, 0.0), "M": belly(0.692, 0.0030), "R": belly(0.716, 0.0012),
            **edge_points(under((0.690, 0.0190), (0.709, 0.0330), (0.719, 0.0350), (0.7185, 0.0190), (0.727, 0.0095), (0.746, 0.0060), (0.735, 0.0015)))}
    middle = lambda d: (d, float(top(d) + bot(d)) / 2, 0.0)
    caudal = {"A0": middle(0.803), "A1": middle(0.860), "A2": (0.930, 0.151, 0.0)}
    edge = [(0.785, 0.016), (0.835, 0.0415), (0.890, 0.0680), (0.950, 0.0980), (0.985, 0.1130), (1.000, 0.1150), (0.997, 0.1020), (0.981, 0.0800), (0.9665, 0.0830),
            (0.930, 0.0480), (0.890, 0.0110), (0.860, -0.0190), (0.846, -0.0430), (0.850, -0.0750), (0.860, -0.1060), (0.861, -0.1230), (0.850, -0.1200), (0.822, -0.0850), (0.779, -0.0190)]
    caudal.update(edge_points([(d, AXIS + height) for d, height in edge]))
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.024, 0.004, 0.0030), "B1": (-0.024, -0.024, 0.0065), "B2": (-0.024, -0.056, 0.0025), "M": (0.055, -0.044, 0.0036), "T": (0.118, -0.076, 0.0018),
                **edge_points([(0.042, -0.0105), (0.088, -0.0330), (0.128, -0.0640), (0.156, -0.0980), (0.164, -0.1200), (0.153, -0.1240), (0.118, -0.0985), (0.074, -0.0830),
                               (0.043, -0.0860), (0.027, -0.1010), (0.012, -0.0960), (0.002, -0.0680)])}
    pelvic = {"B0": (-0.014, 0.002, 0.0012), "B1": (-0.014, -0.024, 0.0030), "B2": (-0.014, -0.048, 0.0010), "M": (0.020, -0.034, 0.0016),
              **edge_points([(0.020, -0.0140), (0.040, -0.0310), (0.045, -0.0420), (0.038, -0.0470), (0.020, -0.0500), (0.009, -0.0660), (0.002, -0.0640)])}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 M", "M E1 E2 T", "T E2 E3 E4", "T E4 E5 E6", "M T E6 E7", "M E7 R", "R E7 E8", "R E8 E9 E10"], ["F E2 E6 R", "E2 E4 E5 E6", "R E6 E8 E9"], "F E1 E2 E3 E4 E5 E6 E7 E8 E9 E10"),
        "dorsal_2": Wedge(dorsal_2, ["F E1 M", "M E1 E2 E3", "M E3 E4 R", "R E4 E5", "R E5 E6 E7"], ["F E2 E3 R", "R E3 E5 E6"], "F E1 E2 E3 E4 E5 E6 E7"),
        "anal": Wedge(anal, ["F E1 M", "M E1 E2 E3", "M E3 E4 R", "R E4 E5", "R E5 E6 E7"], ["F E2 E3 R", "R E3 E5 E6"], "F E1 E2 E3 E4 E5 E6 E7"),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3 A2", "A2 E3 E4 E10", "E4 E5 E8 E9", "E5 E6 E7 E8", "E4 E9 E10", "A1 A2 E10 E11", "A1 E11 E12", "A0 A1 E12 E13", "A0 E13 E18 E19", "E13 E14 E18", "E14 E15 E17 E18", "E15 E16 E17"],
                        ["A0 E1 E3 E11", "E3 E4 E9 E10", "E3 E10 E11", "E4 E6 E8 E9", "A0 E11 E13 E19", "E13 E16 E19"], " ".join(f"E{i}" for i in range(1, 20))),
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
    return np.array([x * LENGTH, y * LENGTH, z(d)]), out, ahead, np.cross(ahead, out) * np.sign(np.cross(ahead, out)[1])


PECTORAL = paired(0.268, 0.0540, 0.0480, 20.0, 7.0)
PELVIC = paired(0.562, 0.0300, 0.0500, 38.0, -6.0)


def eye_frame():
    """Centre of the right eye on its face of the head, that face's normal, and the directions along and up in it."""
    a, b = section(LIP), section(LIP + 1)
    centre, normal, _, _ = frame_of([a[WIDEST - 2], b[WIDEST - 2], b[WIDEST - 1], a[WIDEST - 1]])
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
    roof_y = float(lip[-1][1]) + 0.12
    # rows of points from the lip into the mouth, each with its row on the texture
    roof = [np.array([p[0] * 0.82, roof_y, p[2] + 0.22]) for p in lip]
    roof_back = [np.array([p[0] * 0.80, roof_y - 0.03, z(0.140)]) for p in hinge]
    floor = [np.array([p[0] * 0.84, p[1] + rise, p[2] + 0.20]) for p, rise in zip(lip, (0.10, 0.10, 0.12, 0.07))]
    floor_back = [np.array([p[0] * 0.84, p[1] + rise, z(0.138)]) for p, rise in zip(hinge, (0.46, 0.43, 0.32, 0.05))]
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
        throat = [(0, roof_y, z(0.139)), roof_back[3] + (0.1, 0, 0), np.array([floor_back[3][0] * 0.55, floor_back[0][1], z(0.139)]), (0, floor_back[0][1], z(0.139))]
        head.add([np.asarray(p) * flip for p in throat], [uv(j, r, False) for j, r in ((0, 34), (2, 34), (2, 36), (0, 36))], outward=(0, 0, -1), island="mouth", mirrored=True)
        # Upper teeth hang behind the lip, lower ones stand on theirs; both lie hidden while the mouth is shut.
        for mesh, base, tip, row in ((head, (0.97, 0.17, 0.07), (0.95, -0.02, 0.10), 0), (jaw, (0.97, 0.00, 0.04), (0.94, 0.12, 0.13), 10)):
            for a in range(3):
                quad = [(lip[a], base), (lip[a + 1], base), (lip[a + 1], tip), (lip[a], tip)]
                points = [np.array([p[0] * s, p[1] + rise, p[2] + deep]) * flip for p, (s, rise, deep) in quad]
                if a == 2 and mesh is head:  # shorter towards the corner, where the lip would not hide them
                    points[2][1] += 0.07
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
    # rounded about the pivot like a ball joint, so that it stays below the skin of the part in front.
    for index, mesh, height in zip(joints[1:], meshes[1:], (0.86, 0.90, 0.90, 0.90)):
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
    outer, inner = [eye_point(1.0, a, -0.015) for a in angles], [eye_point(0.68, a, 0.075) for a in angles]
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

BACK, FLANK, WHITE, BELLY = (80, 80, 83), (108, 105, 103), (240, 239, 236), (250, 249, 247)
BLACK, PALE = (36, 35, 39), (204, 201, 196)
GILLS = (0.2230, 0.2350, 0.2470, 0.2585, 0.2690)


def hide(colour, a, b, seed, strength=1.0):
    """The skin looks smooth from a distance: only a soft cloudiness and the finest grain. `a`, `b` in units."""
    cloud = 0.6 * noise(a * 0.55, b * 0.8, seed) + 0.4 * noise(a * 1.6, b * 1.9, seed + 1)
    grain = paintkit.cell_random(np.floor(a * DENSITY / 2), np.floor(b * DENSITY / 2), seed + 2)
    return colour * (1 + strength * (0.10 * (cloud - 0.5) + 0.030 * (grain - 0.5)))[..., None]


def border(d):
    """How far below the back, as a share of the depth, the grey gives way to the white, and how softly."""
    at = [0.000, 0.035, 0.07, 0.10, 0.13, 0.17, 0.21, 0.26, 0.31, 0.36, 0.43, 0.52, 0.60, 0.68, 0.76, 0.84]
    return (np.interp(d, at, [0.70, 0.555, 0.53, 0.55, 0.52, 0.49, 0.52, 0.60, 0.60, 0.53, 0.52, 0.56, 0.60, 0.60, 0.58, 0.62]),
            np.interp(d, at, [0.05, 0.05, 0.06, 0.07, 0.08, 0.10, 0.11, 0.12, 0.13, 0.15, 0.15, 0.14, 0.13, 0.12, 0.13, 0.20]))


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    round_ = t * np.interp(d, STATIONS, girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)
    low = (top(d) - y) / (top(d) - bot(d))  # 0 on the back, 1 on the belly

    # Grey above, lighter down the flank, and a soft slightly wavering border to the white below.
    grey = ramp(low, [0.0, 0.10, 0.30, 0.50, 0.75], [BACK, (84, 83, 85), (96, 94, 93), FLANK, (124, 121, 119)])
    white = ramp(low, [0.35, 0.60, 0.85, 1.0], [(226, 224, 220), WHITE, BELLY, (250, 249, 247)])
    line, soft = border(d)
    waver = 0.050 * (noise(along * 1.1, 0 * along, 5) - 0.5) + 0.060 * (noise(along * 0.9 + 4, round_ * 1.4, 6) - 0.5)
    pale = step(-1, 1, (low - line - waver) / soft)
    pale = pale * pale * (3 - 2 * pale)
    colour = mix(grey, white, pale)

    # The faint pale wedge: from the white before the tail it runs forward and up into the grey of the flank.
    share = step(0.330, 0.620, d)
    centre, breadth = np.interp(share, [0, 1], [0.400, 0.500]), np.interp(share, [0, 0.35, 1], [0.040, 0.100, 0.110])
    wedge = np.cos(np.pi / 2 * np.clip(np.abs(low - centre + waver) / breadth, 0, 1)) ** 2 * np.interp(d, [0.320, 0.400, 0.600, 0.700], [0, 1, 1, 0])
    colour = mix(colour, (190, 187, 182), 0.38 * wedge)
    colour = hide(colour, along, round_, 11)
    # a trace of bronze on the upper flank
    colour = mix(colour, colour * (1.05, 1.0, 0.93), 0.7 * step(0.05, 0.2, low) * step(0.6, 0.35, low))

    # Head: dark round the edge of the snout, a pale stripe from below the eye to the gills under a dusky one.
    colour = mix(colour, (74, 73, 76), 0.42 * step(0.055, 0.0, d) * (1 - pale))
    dusk = step(1.0, 0.2, np.abs(low - np.interp(d, [0.10, 0.20], [0.385, 0.405])) / 0.085) * np.interp(d, [0.100, 0.112, 0.17, 0.23], [0, 1, 0.7, 0])
    colour = mix(colour, (98, 95, 95), 0.50 * dusk)
    dusk = step(1.0, 0.2, np.abs(low - np.interp(d, [0.02, 0.08], [0.40, 0.42])) / 0.090) * np.interp(d, [0.010, 0.030, 0.080, 0.085], [0, 1, 1, 0])
    colour = mix(colour, (92, 90, 91), 0.45 * dusk)

    # The foremost point of the snout catches the light, so it is painted duller.
    colour = mix(colour, (104, 102, 103), 0.65 * step(0.0025, 0.0010, d))

    # Socket of the eye: a pale lid in a darker ring.
    lid = np.hypot((d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"])
    colour = mix(colour, (74, 72, 74), 0.55 * step(1.95, 1.25, lid))

    # Nostrils: a short slanting slit on each side of the snout, with a pale flap before it.
    nostril, _ = paintkit.polyline_distance(d, y, [(0.0400, 0.0530), (0.0440, 0.0565), (0.0500, 0.0590)])
    colour = mix(colour, (190, 187, 183), 0.50 * step(0.0050, 0.0030, nostril))
    colour = mix(colour, (52, 47, 49), 0.88 * step(0.0021, 0.0010, nostril))

    # Mouth: the dark line of the lips where the jaw parts from the head, and the furrow behind its corner.
    lip = np.interp(k, [5, 6, 7, 8], [STATIONS[LIP] + BENT[LIP][n] for n in (5, 6, 7, 8)])
    front = np.abs(d - lip) + 9 * (k < 5)
    slit = np.where((d > lip) & (d < STATIONS[HINGE]), np.abs(k - 5) * 0.025, 9)
    slit = np.where(k < 5, np.where((d > STATIONS[LIP] + BENT[LIP][5]) & (d < STATIONS[HINGE]), np.abs(k - 5) * 0.025, 9), slit)
    shut = np.minimum(front, slit)
    colour = mix(colour, (246, 245, 242), 0.55 * step(0.0085, 0.0030, shut) * (k >= 5))
    colour = mix(colour, (170, 164, 161), 0.55 * step(0.0060, 0.0025, shut) * (k < 5))
    colour = mix(colour, (62, 54, 56), 0.88 * step(0.0024, 0.0010, shut))
    furrow, _ = paintkit.polyline_distance(d, k * 0.022, [(0.142, 0.110), (0.149, 0.112), (0.154, 0.118)])
    colour *= (1 - 0.30 * step(0.0034, 0.0010, furrow))[..., None]

    # Five gill slits, the last two above the base of the pectoral fin and leaning back.
    for i, at in enumerate(GILLS):
        base, height = (0.0510, 0.0500, 0.0510, 0.0545, 0.0600)[i], (0.0360, 0.0390, 0.0400, 0.0370, 0.0310)[i]
        rise = (y - base) / height
        lean = (-0.0015, -0.0005, 0.0010, 0.0045, 0.0080)[i]
        curve = at + lean * np.clip(rise, 0, 1) + 0.0030 * np.clip(rise, 0, 1) * (1 - np.clip(rise, 0, 1))
        inside = (rise > 0) & (rise < 1)
        ends = np.sin(np.pi * np.clip(rise, 0, 1)) ** 0.5
        colour = mix(colour, PALE, 0.42 * inside * (d < curve - 0.0010) * (d > curve - 0.0048 * ends))
        colour = mix(colour, (52, 47, 50), 0.88 * inside * step(0.0021, 0.0011, np.abs(d - curve - 0.0002) / np.maximum(ends, 0.35)))
        colour *= (1 - 0.13 * inside * (d > curve + 0.0014) * (d < curve + 0.0046))[..., None]

    # Soft shadow at the foot of the fins.
    pectoral = np.hypot((d - 0.296) / 0.042, (y - 0.0500) / 0.0110)
    pelvic = np.hypot((d - 0.585) / 0.036, (y - 0.0530) / 0.0080)
    colour *= (1 - 0.20 * step(1.3, 0.6, pectoral) * (k > 3))[..., None]
    colour *= (1 - 0.18 * step(1.3, 0.6, pelvic) * (k > 3))[..., None]
    on_back = np.maximum(np.interp(d, [0.335, 0.370, 0.430, 0.465], [0, 1, 1, 0]), np.interp(d, [0.665, 0.685, 0.712, 0.735], [0, 1, 1, 0]))
    colour *= (1 - 0.16 * step(0.55, 0.10, round_) * on_back)[..., None]
    # The pit before the tail fin: a dark crescent on the stalk.
    colour *= (1 - 0.30 * step(0.0065, 0.0020, np.abs(d - 0.779)) * step(0.34, 0.16, low))[..., None]
    # In the tail fin the flesh takes the colours of the fin, whose hind part is black.
    colour = mix(colour, tail_colour(d, y), step(0.795, 0.835, d))
    return colour


def paint_eye(attrs):
    """A round eye with a pale silvery iris, a dark upright slit of a pupil and a pale lid."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.1, 0.8], [(214, 208, 188), (192, 185, 163), (142, 137, 122)])
    colour = np.where((np.hypot(a / 0.25, b / 0.66) < 1)[..., None], (22, 21, 24), colour)
    colour = mix(colour, (244, 246, 242), 0.9 * (np.maximum(np.abs(a + 0.30), np.abs(b - 0.34)) < 0.13))
    colour = np.where((rim > 0.76)[..., None], (62, 59, 60), colour)
    return np.where((rim > 0.98)[..., None], (168, 164, 158), colour)


def tail_colour(d, y):
    """Grey, pale along the root and the front of the lower lobe, with a broad black band along the whole rear edge."""
    rear, where = paintkit.polyline_distance(d, y, TAIL_EDGE[5:16])
    edge, _ = paintkit.polyline_distance(d, y, TAIL_EDGE)
    height = y - AXIS
    colour = ramp(height, [-0.060, -0.014, 0.012, 0.090], [(240, 239, 236), (214, 212, 208), (136, 133, 131), (112, 110, 109)])
    front = step(0.016, 0.003, edge) * (height > 0.02) * (d < 0.985)
    colour = mix(colour, (100, 98, 99), 0.55 * front)
    colour = hide(colour, d * LENGTH, y * LENGTH, 71)
    breadth = np.interp(where, [0.0, 0.15, 0.35, 0.60, 0.72, 0.85, 1.0], [0.013, 0.015, 0.016, 0.018, 0.021, 0.026, 0.036])
    breadth = breadth + 0.004 * (noise(d * LENGTH * 1.3, y * LENGTH * 1.3, 73) - 0.5)
    return mix(colour, BLACK, 0.96 * step(breadth + 0.007, breadth - 0.004, rear))


TAIL_EDGE = [tuple(point / LENGTH) for point in fins()["caudal"].outline]


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    if name == "caudal":
        return tail_colour(p, q)
    edge, _ = paintkit.polyline_distance(p, q, [point / LENGTH for point in part.outline])
    a, b = p * LENGTH, q * LENGTH
    points = {key: point[:2] / LENGTH for key, point in part.points.items()}
    rear_from = lambda *names: paintkit.polyline_distance(p, q, [points[n] for n in names])[0]
    tip_from = lambda key: np.hypot(p - points[key][0], q - points[key][1])
    ragged = 0.006 * (noise(a * 1.3, b * 1.3, 89) - 0.5)
    if name == "dorsal_1":
        # Plain grey like the flank, only the tip and the thin rear edge a little paler.
        height = (q - points["F"][1]) / (points["E4"][1] - points["F"][1])
        colour = ramp(height, [0.0, 0.25, 0.8, 1.0], [(94, 93, 94), (112, 110, 109), (122, 119, 117), (130, 127, 125)])
        colour = mix(colour, (198, 195, 190), 0.75 * step(0.0045, 0.0015, rear_from("E3", "E4", "E5", "E6")))
        colour = mix(colour, (96, 94, 95), 0.40 * step(0.008, 0.002, rear_from("F", "E1", "E2", "E3")))
        return hide(colour, a, b, 61)
    if name == "dorsal_2":
        colour = np.broadcast_to(np.array((98, 96, 97), float), (*p.shape, 3))
        dark = step(0.026, 0.012, tip_from("E2") * 0.9 + ragged)
        dark = np.maximum(dark, step(0.0085, 0.0040, rear_from("E3", "E4", "E5", "E6") + ragged * 0.5))
        return hide(mix(colour, BLACK, 0.92 * dark), a, b, 67)
    if name == "anal":
        colour = np.broadcast_to(np.array((238, 236, 233), float), (*p.shape, 3))
        dark = step(0.026, 0.015, tip_from("E3") + ragged)
        dark = np.maximum(dark, step(0.0090, 0.0045, rear_from("E3", "E4", "E5", "E6") + ragged * 0.5))
        return hide(mix(colour, BLACK, 0.90 * dark), a, b, 69)
    under = name.endswith("_under")
    outwards = np.clip(p / points["E3" if "pelvic" in name else "E5"][0], 0, 1)
    if "pectoral" in name:
        colour = ramp(outwards, [0.0, 0.7], [(248, 247, 245), (234, 232, 229)] if under else [(92, 90, 91), (84, 83, 84)])
        dark = step(0.058, 0.026, tip_from("E5") + ragged)
        dark = np.maximum(dark * (0.95 if under else 0.88), 0.62 * step(0.011, 0.004, rear_from("E6", "E7", "E8") + ragged * 0.5))
        if not under:  # the hind edge pales towards the free inner corner
            colour = mix(colour, (128, 125, 124), 0.55 * step(0.012, 0.004, rear_from("E8", "E9", "E10", "E11")))
        else:
            colour = mix(colour, (150, 147, 146), 0.50 * step(0.006, 0.002, rear_from("B0", "E1", "E2", "E3")))
        # the rays inside show as faint streaks towards the edge
        fan = np.sin(np.arctan2(q + 0.010, p + 0.050) * 58)
        colour = colour * (1 + 0.022 * fan * step(0.02, 0.06, p))[..., None]
    else:
        colour = ramp(outwards, [0.0, 1.0], [(246, 245, 242), (230, 228, 224)] if under else [(122, 119, 118), (100, 98, 98)])
        dark = np.maximum(step(0.022, 0.010, tip_from("E3") + ragged), 0.75 * step(0.0085, 0.0035, rear_from("E4", "E5", "E6") + ragged * 0.5))
        dark = dark * 0.9
    return hide(mix(colour, BLACK, 0.95 * dark), a, b, 79 if "pectoral" in name else 83)


def paint_mouth(attrs):
    """Pale flesh, pinker behind the lip and dark in the throat; the upper half of the picture is the palate."""
    s, row = attrs[..., 0], attrs[..., 1] % 38
    colour = ramp(row, [0, 2, 9, 20, 32, 38], [(196, 178, 172), (202, 170, 163), (188, 144, 138), (138, 92, 91), (66, 42, 46), (34, 24, 28)])
    fold = np.sin(row * 1.1 + 0.8 * noise(s * 0.2, row * 0.2, 97))
    return colour * (1 + 0.05 * fold)[..., None]


def paint_teeth(attrs):
    """Triangular and close together above, more slender below."""
    s, row = attrs[..., 0], attrs[..., 1]
    upper = row < 8
    spike = np.abs(s % 4 - 2)
    solid = np.where(upper, (row < 2) | (spike < np.interp(row, [2, 6], [2.0, 0.6])), (row < 11.5) | (spike < 1.05))
    colour = ramp(np.where(upper, row, row - 10), [0, 1.5, 6], [(196, 160, 154), (232, 228, 216), (246, 244, 236)])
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
GAPE = 30
STIFF = ([0, 0.24, 0.49, 0.725, 0.80, 1.0], [0.018, 0.010, 0.020, 0.052, 0.070, 0.115])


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

    idle = animkit.Clip(3.0, 40)
    undulate(idle, STIFF, 1.25, 0.50)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.5 * sine(phase, 1, 60), 0, s * (1.0 + 2.0 * sine(phase, 1, 20))))
    idle.rotate("jaw", lambda phase: (1.0 + 1.0 * sine(phase, 1, 30), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(1.25, 32)
    undulate(swim, STIFF, 1.2)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 3, s * 1.5 * sine(phase, 1, 90 - 90 * s)))
    clips["swim"] = swim

    dart = animkit.Clip(0.333, 20)
    undulate(dart, ([0, 0.24, 0.49, 0.725, 0.80, 1.0], [0.032, 0.015, 0.032, 0.076, 0.098, 0.155]), 1.15)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 32, -sign * 10))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 12, 0))
    clips["dart"] = dart

    # The threat display (Johnson and Nelson 1973): snout raised, back hunched, pectoral fins held sharply down,
    # the tail bent to one side, and a stiff exaggerated wagging and rolling.
    threat = animkit.Clip(2.0, 40)
    undulate(threat, ([0, 0.24, 0.49, 0.725, 0.80, 1.0], [0.075, 0.020, 0.036, 0.070, 0.085, 0.125]), 1.5,
             bend={"rear": 13, "tail": 9, "caudal_fin": 10}, pitch={"body": -3, "head": -20, "rear": -13, "tail": -5, "caudal_fin": 8})
    threat.rotate("root", lambda phase: (1.5 * sine(phase, 2, 40), 5 * sine(phase, 1, 60), 13 * sine(phase, 1, 20)))
    for side, sign in both:
        threat.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 16, -s * (50 + 4 * sine(phase, 2, 30))))
        threat.hold(f"pelvic_{side}", "rotation", (0, 0, -sign * 14))
    threat.hold("jaw", "rotation", (3, 0, 0))
    clips["threat"] = threat

    # Out of the water, on its left side: heavy beats that lift the tail and let it fall, then a short pause.
    flop = animkit.Clip(2.0, 50)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.30) + 0.12 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.50 + 0.7 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 3), ("head", 9), ("rear", -14), ("tail", -11), ("caudal_fin", -13)):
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(3, 2, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
