"""Bluntnose sixgill shark (Hexanchus griseus): model, texture and animations.

    python tools/species/bluntnose_sixgill_shark.py            writes the three asset files
    python tools/species/bluntnose_sixgill_shark.py --layout   writes a texture that shows the layout instead

An animal of 300 cm total length at real size: 16 units to the block, so 48 units from the snout to the
tip of the tail. Proportions are shares of that length, `d` behind the tip of the snout and `y` above the
ground, measured on photographs of living animals from the side and from above.

What sets it apart: six gill slits instead of five, a single dorsal fin far back above the anal fin, and a
tail fin of a third of the length that hardly rises. The mouth is painted shut; the lower jaw hangs on the
bone `jaw`, and palate, throat and teeth behind it only show once that bone turns.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "bluntnose_sixgill_shark"
WIDTH, HEIGHT = 512, 256
DENSITY = 10.2  # texels per unit
EYE_DENSITY = 26
LENGTH = 48.0


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0795, 0.0670, 0.0160),
    (0.004, 0.0850, 0.0610, 0.0285),
    (0.014, 0.0905, 0.0545, 0.0405),
    (0.030, 0.0965, 0.0475, 0.0510),
    (0.050, 0.1025, 0.0410, 0.0590),
    (0.080, 0.1095, 0.0170, 0.0655),
    (0.110, 0.1160, 0.0100, 0.0700),
    (0.145, 0.1235, 0.0065, 0.0740),
    (0.195, 0.1370, 0.0045, 0.0765),
    (0.255, 0.1510, 0.0040, 0.0805),
    (0.330, 0.1635, 0.0040, 0.0835),
    (0.400, 0.1670, 0.0045, 0.0825),
    (0.460, 0.1640, 0.0075, 0.0770),
    (0.510, 0.1570, 0.0145, 0.0685),
    (0.560, 0.1480, 0.0245, 0.0560),
    (0.610, 0.1385, 0.0365, 0.0445),
    (0.655, 0.1305, 0.0475, 0.0345),
    (0.700, 0.1285, 0.0565, 0.0260),
    (0.750, 0.1310, 0.0690, 0.0190),
    (0.800, 0.1375, 0.0830, 0.0135),
    (0.860, 0.1470, 0.1020, 0.0085),
    (0.920, 0.1575, 0.1260, 0.0045),
    (0.965, 0.1665, 0.1600, 0.0008),
])
JOINTS = (0.460, 0.655, 0.800)  # body | rear | tail | tail fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The head is broad and flat, and from the front of
# the mouth to its corner the sixth point is the line of the lips.
SHAPES = {
    0.014: [(0.44, 0.060), (0.78, 0.190), (0.965, 0.38), (1.00, 0.58), (0.90, 0.80), (0.64, 0.950), (0.33, 1.000)],
    0.030: [(0.42, 0.050), (0.76, 0.170), (0.960, 0.37), (1.00, 0.62), (0.92, 0.87), (0.66, 0.975), (0.34, 1.000)],
    0.050: [(0.41, 0.045), (0.75, 0.155), (0.955, 0.37), (1.00, 0.68), (0.91, 0.94), (0.66, 0.985), (0.34, 1.000)],
    0.080: [(0.40, 0.040), (0.74, 0.145), (0.950, 0.31), (1.00, 0.52), (0.965, 0.692), (0.76, 0.920), (0.41, 0.985)],
    0.110: [(0.40, 0.038), (0.74, 0.142), (0.950, 0.30), (1.00, 0.49), (0.960, 0.656), (0.79, 0.890), (0.43, 0.980)],
    0.145: [(0.40, 0.036), (0.73, 0.140), (0.945, 0.30), (1.00, 0.48), (0.955, 0.641), (0.79, 0.870), (0.43, 0.975)],
    0.255: [(0.39, 0.035), (0.72, 0.145), (0.905, 0.295), (1.00, 0.52), (0.915, 0.735), (0.70, 0.890), (0.37, 0.980)],
    0.510: [(0.39, 0.035), (0.72, 0.145), (0.905, 0.295), (1.00, 0.52), (0.915, 0.735), (0.70, 0.890), (0.37, 0.980)],
    0.655: [(0.40, 0.045), (0.72, 0.165), (0.920, 0.33), (1.00, 0.52), (0.910, 0.700), (0.69, 0.865), (0.37, 0.970)],
    0.800: [(0.28, 0.100), (0.57, 0.230), (0.840, 0.37), (1.00, 0.52), (0.870, 0.680), (0.62, 0.840), (0.32, 0.950)],
    0.860: [(0.24, 0.100), (0.52, 0.240), (0.800, 0.38), (1.00, 0.52), (0.800, 0.660), (0.52, 0.800), (0.24, 0.930)],
}
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk, stalk and tail fin."""
    shapes = np.array(list(SHAPES.values()))
    return [tuple(np.interp(d, list(SHAPES), shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


STATIONS = np.array(OUTLINE.at)
FRONT, REAR, TAIL = (int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS)
# The mouth: its front runs along the ring LIP, whose points lie the further back the nearer they are to the
# corner; from there a slit along the line of points CORNER reaches the ring HINGE.
LIP, HINGE, CORNER = 4, 7, 5
BENT = {LIP - 1: (0, 0, 0, 0, 0.001, 0.007, 0.002, 0, 0), LIP: (0, 0, 0, 0, 0.002, 0.018, 0.0105, 0.0032, 0), LIP + 1: (0, 0, 0, 0, 0, 0.006, 0.001, 0, 0)}


def section(i):
    """Half ring across the body at a station, in units."""
    d, bent = STATIONS[i], BENT.get(i, (0,) * POINTS)
    points = [(0.0, 0.0), *shape_at(d), (0.0, 1.0)]
    # a point that lies further back also takes the width of that place
    return np.array([(fx * OUTLINE("w", d + b) * LENGTH, (top(d) - fy * (top(d) - bot(d))) * LENGTH, z(d + b)) for (fx, fy), b in zip(points, bent)])


# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along the
# flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH

EYE = dict(d=0.0660, y=0.0725, long=0.0098, high=0.0078)  # half axes
EYE_RIM = 1.30

LAYOUT = {"skin": (3, 3), "caudal": (3, 136), "pectoral": (180, 134), "pectoral_under": (262, 134), "pelvic": (180, 186), "pelvic_under": (222, 186),
          "dorsal": (264, 186), "anal": (264, 222), "eye": (420, 140), "mouth": (345, 134), "teeth": (345, 216)}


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

    def add_to(self, mesh, frame, corner, island, sides=(1, -1), mirror=False, borrowed=False, far=False, stretch=(-9, 9)):
        """`stretch` limits it to the faces between two places along p."""
        flip = np.array([-1.0 if mirror else 1.0, 1, 1])
        for index, side in enumerate(sides):
            for names in self.far_faces if far else self.faces:
                if not all(stretch[0] <= self.points[n][0] / LENGTH <= stretch[1] for n in names):
                    continue
                mesh.add([self.place(n, frame, 0 if far else side) * flip for n in names], [self.uv(n, corner) for n in names], outward=frame[3] * side * flip,
                         island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names], mirrored=mirror or borrowed or index > 0)


def edge_points(points):
    return {f"E{i}": (*point, 0.0) for i, point in enumerate(points, 1)}


AXIS = 0.100  # height of the stalk of the tail
BEND = JOINTS[2]  # here the blade of the tail fin bends


def fins():
    sink = 0.010
    back = lambda d, h: (d, float(top(d)) - sink, h)
    under = lambda d, h: (d, float(bot(d)) + sink, h)
    dorsal = {"F": back(0.548, 0.0), "M": back(0.590, 0.0050), "R": back(0.628, 0.0025),
              **edge_points([(d, float(top(d)) + h) for d, h in ((0.572, 0.0120), (0.598, 0.0330), (0.614, 0.0435), (0.627, 0.0455), (0.634, 0.0380), (0.632, 0.0180), (0.650, 0.0070), (0.645, 0.0030))])}
    anal = {"F": under(0.568, 0.0), "M": under(0.598, 0.0035), "R": under(0.626, 0.0015),
            **edge_points([(d, float(bot(d)) - h) for d, h in ((0.584, 0.0085), (0.604, 0.0235), (0.618, 0.0300), (0.629, 0.0290), (0.631, 0.0150), (0.647, 0.0065), (0.642, 0.0030))])}
    caudal = {"A0": (0.690, 0.0920, 0.0), "A1": (BEND, 0.1090, 0.0), "A2": (0.935, 0.1490, 0.0),
              **edge_points([(0.690, 0.1240), (0.745, 0.1390), (BEND, 0.1490), (0.880, 0.1640), (0.945, 0.1790), (0.982, 0.1890), (1.000, 0.1830), (0.993, 0.1600), (0.970, 0.1390),
                             (0.950, 0.1480), (0.930, 0.1170), (0.870, 0.0910), (BEND, 0.0665), (0.773, 0.0500), (0.758, 0.0260), (0.741, 0.0215), (0.705, 0.0430), (0.668, 0.0535)])}
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.022, 0.004, 0.0030), "B1": (-0.022, -0.028, 0.0060), "B2": (-0.022, -0.058, 0.0025), "M": (0.060, -0.048, 0.0034),
                **edge_points([(0.036, -0.011), (0.078, -0.028), (0.110, -0.047), (0.125, -0.064), (0.125, -0.081), (0.112, -0.091), (0.062, -0.082), (0.016, -0.078), (0.003, -0.066)])}
    pelvic = {"B0": (-0.014, 0.002, 0.0015), "B1": (-0.014, -0.030, 0.0035), "B2": (-0.014, -0.058, 0.0010),
              **edge_points([(0.022, -0.016), (0.044, -0.033), (0.054, -0.050), (0.050, -0.064), (0.022, -0.074), (0.007, -0.082), (0.001, -0.070)])}
    return {
        "dorsal": Wedge(dorsal, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 E6 R", "R E6 E7 E8"], ["F E3 E5 R", "R E5 E7"], "F E1 E2 E3 E4 E5 E6 E7 E8"),
        "anal": Wedge(anal, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 R", "R E5 E6 E7"], ["F E3 E4 R", "R E4 E6"], "F E1 E2 E3 E4 E5 E6 E7"),
        "caudal": Wedge(caudal, ["A0 E1 E2", "A0 E2 E3 A1", "A0 A1 E13 E14", "A0 E14 E17", "E14 E15 E16 E17", "A0 E17 E18",
                                 "A1 E3 E4 A2", "A2 E4 E5", "A2 E5 E6 E10", "E10 E6 E7 E8", "E10 E8 E9", "A2 E10 E11", "A1 A2 E11 E12", "A1 E12 E13"],
                        ["A0 E1 E3 A1", "A0 A1 E13 E14", "A0 E14 E15 E17", "A1 E3 E5 A2", "A2 E5 E7 E10", "E10 E7 E9", "A1 A2 E11 E13"], " ".join(f"E{i}" for i in range(1, 19))),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "E1 E2 M", "M E2 E3 E4", "M E4 E5 E6", "M E6 E7", "M E7 E8 E9", "B1 M E9 B2"], ["B0 E1 E3 E5", "B0 E5 E7 B2", "B2 E7 E8 E9"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9"),
        "pelvic": Wedge(pelvic, ["B0 E1 B1", "B1 E1 E2 E3", "B1 E3 E4", "B1 E4 E5 B2", "B2 E5 E6 E7"], ["B0 E2 E4 B2", "B2 E4 E6"], "B0 E1 E2 E3 E4 E5 E6 E7"),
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


PECTORAL = paired(0.248, 0.0690, 0.0340, 14.0, 8.0)
PELVIC = paired(0.474, 0.0500, 0.0300, 30.0, -8.0)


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
    """Palate, throat and teeth in the head, the floor of the mouth and its teeth on the lower jaw."""
    body, jaw = model.mesh("body"), model.mesh("jaw")
    order = list(range(POINTS - 1, CORNER - 1, -1))  # from the middle to the corner
    lip = [rings[LIP][k] for k in order]
    hinge = [rings[HINGE][k] for k in order]
    way = np.concatenate([[0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(lip, lip[1:])])])
    px, py = LAYOUT["mouth"]
    tx, ty = LAYOUT["teeth"]
    roof_y = float(lip[-1][1]) + 0.10
    # rows of points from the lip into the mouth, each with its row on the texture
    roof = [np.array([p[0] * 0.80, roof_y, p[2] + 0.42]) for p in lip]
    roof_back = [np.array([p[0] * 0.80, roof_y - 0.05, z(0.143)]) for p in hinge]
    floor = [np.array([p[0] * 0.84, p[1] + rise, p[2] + 0.36]) for p, rise in zip(lip, (0.12, 0.12, 0.10, 0.03))]
    floor_back = [np.array([p[0] * 0.84, p[1] + rise, z(0.138)]) for p, rise in zip(hinge, (0.75, 0.70, 0.45, 0.02))]
    middle = rings[LIP + 1][CORNER]

    def uv(j, row, below):
        return px + 0.5 + float(np.interp(j, range(len(way)), way)) * DENSITY, py + (38 if below else 0) + row
    for side in (1, -1):
        flip = np.array([side, 1, 1])

        def add(mesh, points, uvs, below, **more):
            facing = (0, 1, 0) if below else (0, -1, 0)
            mesh.add([p * flip for p in points], uvs, outward=facing, island="mouth", attrs=[(u - px, v - py) for u, v in uvs], mirrored=side < 0, **more)
        for mesh, near, far, below in ((body, roof, roof_back, False), (jaw, floor, floor_back, True)):
            for a in range(3):
                add(mesh, [lip[a], lip[a + 1], near[a + 1], near[a]], [uv(a, 0, below), uv(a + 1, 0, below), uv(a + 1, 10, below), uv(a, 10, below)], below)
                add(mesh, [near[a], near[a + 1], far[a + 1], far[a]], [uv(a, 10, below), uv(a + 1, 10, below), uv(a + 1, 34, below), uv(a, 34, below)], below)
            for points in ([lip[3], middle, far[3], near[3]], [middle, hinge[3], far[3]]):  # beside the slit
                mesh.add([p * flip for p in points], [uv(2 + n / 4, 6 + 6 * n, below) for n in range(len(points))], outward=(0, 1 if below else -1, 0), island="mouth", mirrored=True)
        throat = [(0, roof_y, z(0.142)), roof_back[3] + (0.2, 0, 0), np.array([floor_back[3][0] * 0.55, floor_back[0][1], z(0.142)]), (0, floor_back[0][1], z(0.142))]
        body.add([np.asarray(p) * flip for p in throat], [uv(j, r, False) for j, r in ((0, 34), (2, 34), (2, 36), (0, 36))], outward=(0, 0, -1), island="mouth", mirrored=True)
        # Upper teeth hang behind the lip, lower ones stand on theirs; both lie hidden while the mouth is shut.
        for mesh, base, tip, row in ((body, (0.97, 0.12, 0.10), (0.92, -0.20, 0.34), 0), (jaw, (0.97, 0.0, 0.06), (0.93, 0.28, 0.24), 10)):
            for a in range(3):
                quad = [(lip[a], base), (lip[a + 1], base), (lip[a + 1], tip), (lip[a], tip)]
                points = [np.array([p[0] * s, p[1] + rise, p[2] + deep]) * flip for p, (s, rise, deep) in quad]
                places = [(tx + 0.5 + way[a + m] * DENSITY, ty + row + r) for m, r in ((0, 0), (1, 0), (1, 8), (0, 8))]
                mesh.add(points, places, outward=(0, 0, -1), island="teeth", attrs=[(u - tx, v - ty) for u, v in places], mirrored=side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.40)[1], 0))
    meshes = [model.bone("body", "root", middle_of(0.30))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    rings = [section(i) for i in range(len(STATIONS))]
    jaw = model.bone("jaw", "body", (0, rings[HINGE][CORNER, 1], rings[HINGE][CORNER, 2]))
    parts = fins()
    for name, parent, part in (("dorsal_fin_2", "rear", "dorsal"), ("anal_fin", "rear", "anal")):
        d, y = parts[part].points["F"][:2] / LENGTH
        model.bone(name, parent, (0, y * LENGTH, z(d)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "rear", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])

    loft = Loft(rings, DENSITY, anchor=WIDEST)
    for i, flat in enumerate(loft.flat):
        flat[:, 0] = (WAY[i] + rings[i][:, 2] - z(STATIONS[i])) * DENSITY
        flat[:, 1] += rings[i][WIDEST, 1] * DENSITY  # the flank runs level across the texture, though the tail rises
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat).min(axis=0)
    joints = (0, FRONT, REAR, TAIL)

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        mesh = jaw if LIP <= i < HINGE and k >= CORNER else meshes[sum(i >= first for first in joints[1:])]
        skin(mesh, points, flat, attrs, side, inside)
    add_mouth(model, rings)

    for side in (1, -1):  # front of the snout
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 8)):
            body.add([rings[0][j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (0.6, 0) for j in corners], outward=(0, 0, -1), island="skin",
                     attrs=[(*rings[0][j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in zip(joints[1:], meshes[1:]):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * ring[WIDEST, 0]
        sleeve = Loft([(ring - centre) * (0.86, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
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
    outer, inner = [eye_point(1.0, a, -0.02) for a in angles], [eye_point(0.66, a, 0.15) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, FRONT), "rear": (FRONT, REAR), "tail": (REAR, TAIL), "caudal_fin": (TAIL, len(rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.08)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0068)

    upright_frame = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone, stretch in (("dorsal", "dorsal_fin_2", (-9, 9)), ("anal", "anal_fin", (-9, 9)), ("caudal", "tail", (0, BEND + 1e-6)), ("caudal", "caudal_fin", (BEND - 1e-6, 9))):
        parts[name].add_to(model.mesh(bone), upright_frame, LAYOUT[name], name, sides=(1,) if name == "caudal" else (1, -1), stretch=stretch)
        parts[name].add_to(model.far.setdefault(bone, Mesh()), upright_frame, LAYOUT[name], name, sides=(1,), borrowed=True, far=True, stretch=stretch)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        for side in ("right", "left"):
            bone, mirror = f"{name}_{side}", side == "left"
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[name], name, sides=(1,), mirror=mirror)
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[f"{name}_under"], f"{name}_under", sides=(-1,), mirror=mirror)
            parts[name].add_to(model.far.setdefault(bone, Mesh()), frame, LAYOUT[name], name, sides=(1,), mirror=mirror, borrowed=True, far=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.10, 0.22, 0.36, 0.50, 0.62, 0.74, 0.86, 1.00],
                 [(84, 76, 71), (91, 82, 77), (105, 96, 90), (128, 118, 110), (153, 142, 133), (178, 167, 157), (200, 190, 180), (202, 193, 184), (200, 192, 183)])
DARK, PALE = (62, 55, 52), (196, 188, 178)
# The six slits: where each starts high on the flank and ends below, along the body and as share of the way from back to belly.
GILLS = [((0.1900 + 0.0108 * i, 0.375 + 0.021 * i), (0.1690 + 0.0118 * i, (0.88, 0.86, 0.835, 0.80, 0.76, 0.715)[i])) for i in range(6)]


def scratches(along, round_, seed, count, reach, breadth):
    """Old scratches: long thin slightly bent lines, most of them running with the body. Strength 0..1."""
    result = np.zeros(np.shape(along))
    r = lambda index, n: float(paintkit.cell_random(index, n, seed))
    for i in range(count):
        x, y = r(i, 0) * WAY[-1], 0.8 + r(i, 1) * 9.0
        length, turn = reach[0] + (reach[1] - reach[0]) * r(i, 2) ** 2, (r(i, 3) - 0.5) * 1.5
        points = [(x + s * length * np.cos(turn), y + s * length * np.sin(turn) + 0.10 * length * (r(i, 4) - 0.5) * 4 * s * (1 - s)) for s in (0, 0.33, 0.66, 1)]
        near = (np.abs(along - x) < length + 1) & (np.abs(round_ - y) < length + 1)
        distance, where = paintkit.polyline_distance(along[near], round_[near], points)
        worn = step(0.25, 0.55, noise(along[near] * 2.2, round_[near] * 2.2, seed + i))  # broken in places
        result[near] = np.maximum(result[near], step(breadth, breadth * 0.5, distance) * np.sin(np.pi * np.clip(where, 0.05, 0.95)) ** 0.5 * worn * (0.5 + 0.5 * r(i, 5)))
    return result


def hide(colour, a, b, seed, strength=1.0):
    """The rough skin: mottling in two sizes and fine pale specks which come in clouds. `a`, `b` in units."""
    warp = noise(a * 0.35, b * 0.35, seed + 1) * 3
    large = 0.62 * noise(a * 0.30 + warp, b * 0.42, seed) + 0.38 * noise(a * 0.85, b * 1.0 + warp, seed + 2)
    colour = colour * (1 + strength * (0.26 * (large - 0.5) + 0.12 * (noise(a * 3.2, b * 3.2, seed + 3) - 0.5)))[..., None]
    grain = paintkit.cell_random(np.floor(a * DENSITY), np.floor(b * DENSITY), seed + 4)
    cloud = noise(a * 0.55 + 9, b * 0.7, seed + 5)
    colour = colour * (1 + 0.055 * strength * (grain - 0.5))[..., None]
    speck = grain > 1.0 - 0.030 * step(0.30, 0.80, cloud)
    return mix(colour, PALE, 0.16 * strength * speck)


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, y = d / LENGTH + 0.5, y / LENGTH
    round_ = t * np.interp(d, STATIONS, girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)
    texel = 1 / DENSITY / LENGTH

    # The tip of the snout and the flesh in the tail fin have no belly of their own.
    colour = ramp(t * np.interp(d, [0.0, 0.03, 0.09, 0.62, 0.80, 0.90], [0.62, 0.80, 1.0, 1.0, 0.80, 0.55]), *BACK_TO_BELLY)
    colour = hide(colour, along, round_, 11)
    cloud = noise(along * 0.16 + 3, round_ * 0.24, 7)
    colour *= (1 + 0.14 * (cloud - 0.5))[..., None]
    colour = mix(colour, PALE, 0.30 * step(0.06, 0.12, d) * scratches(along, round_, 31, 12, (0.8, 3.0), 0.08))

    # Lateral line: a thin paler thread on the upper flank, from above the gills into the tail.
    level = np.interp(d, [0.20, 0.30, 0.50, 0.66, 0.80, 0.95], [0.300, 0.300, 0.320, 0.370, 0.44, 0.50])
    reach = np.abs(t - level) * np.interp(d, STATIONS, girths)
    present = np.interp(d, [0.21, 0.29, 0.90, 0.95], [0, 1, 1, 0])
    colour *= (1 - 0.06 * present * step(0.28, 0.12, np.abs(reach - 0.14)))[..., None]
    colour = mix(colour, PALE, 0.34 * present * step(0.070, 0.040, reach))

    # Head: darker on top of the snout, with a pale edge and dark pores.
    colour *= (1 - 0.10 * step(0.07, 0.01, d) * step(0.45, 0.25, t))[..., None]
    pore = paintkit.cell_random(np.floor(along * 5), np.floor(round_ * 5), 45) > 0.88
    colour *= (1 - 0.10 * pore * step(0.060, 0.045, d))[..., None]

    # Socket round the eye with a pale lid that runs out in a point behind, and the small spiracle.
    ex, ey = (d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"]
    lid = np.hypot(ex, ey)
    colour *= (1 - 0.24 * step(2.6, 1.4, lid))[..., None]
    fold, _ = paintkit.polyline_distance(d, y, [(0.072, 0.0725), (0.086, 0.0735)])
    colour = mix(colour, (186, 182, 174), 0.55 * step(0.0030, 0.0012, fold))
    brow, _ = paintkit.polyline_distance(d, y, [(0.052, 0.0800), (0.062, 0.0850), (0.074, 0.0840), (0.084, 0.0790)])
    colour = mix(colour, (150, 140, 131), 0.40 * step(0.0030, 0.0010, brow))
    spiracle = np.hypot((d - 0.1280) / 0.0032, (y - 0.0980 - 0.16 * (d - 0.1280)) / 0.0021)
    colour = np.where((spiracle < 1.0)[..., None], (44, 38, 37), colour)

    # Nostrils close to the tip of the snout.
    nostril, _ = paintkit.polyline_distance(d, y, [(0.0095, 0.0690), (0.0150, 0.0625)])
    colour = mix(colour, (158, 148, 139), 0.50 * step(0.0056, 0.0036, nostril))
    colour = mix(colour, (40, 34, 33), 0.90 * step(0.0024, 0.0012, nostril))

    # Mouth: pale lips along a dark line where the jaw parts from the head, and the furrow behind its corner.
    lip = np.interp(k, [4, 5, 6, 7, 8], [STATIONS[LIP] + BENT[LIP][n] for n in (4, 5, 6, 7, 8)])
    front = np.abs(d - lip) + 9 * (k < 5)
    slit = np.where((d > lip) & (d < STATIONS[HINGE]), np.abs(k - 5) * 0.030, 9)
    shut = np.minimum(front, slit)
    jaw = (k > 5) & (d > lip) & (d < STATIONS[HINGE])
    colour = mix(colour, (188, 180, 170), 0.55 * jaw * step(0.0110, 0.0030, shut))
    colour *= (1 - 0.12 * ~jaw * step(0.0100, 0.0030, shut))[..., None]
    colour = mix(colour, (42, 34, 33), 0.92 * step(0.0026, 0.0012, shut))
    furrow, _ = paintkit.polyline_distance(d, k * 0.030, [(0.143, 0.150), (0.151, 0.147), (0.156, 0.153)])
    colour = mix(colour, (52, 44, 42), 0.75 * step(0.0030, 0.0012, furrow))

    # Six long gill slits before the pectoral fin, running down and forwards, each with a pale rear flap.
    for i, ((d0, t0), (d1, t1)) in enumerate(GILLS):
        down = (t - t0) / (t1 - t0)
        inside = (down > 0) & (down < 1)
        at = d0 + (d1 - d0) * down + 0.0040 * np.sin(np.pi * np.clip(down, 0, 1))
        off = (d - at) / texel
        colour = mix(colour, PALE, 0.42 * inside * (off < -0.62) * (off > -2.0))
        colour *= (1 - 0.16 * inside * (off > 0.62) * (off < 1.7))[..., None]
        colour = mix(colour, (38, 31, 31), 0.82 * inside * step(1.0, 0.55, np.abs(off)))

    # What looks up in the narrow tail is lit enough.
    colour *= (1 - 0.14 * step(0.70, 0.80, d) * step(0.30, 0.10, t))[..., None]

    # Soft shadow at the foot of the fins.
    pectoral = np.hypot((d - 0.278) / 0.046, (y - 0.0340) / 0.0110)
    pelvic = np.hypot((d - 0.503) / 0.042, (y - 0.0330) / 0.0090)
    colour *= (1 - 0.24 * step(1.2, 0.6, pectoral) * (k > 3))[..., None]
    colour *= (1 - 0.20 * step(1.2, 0.6, pelvic) * (k > 3))[..., None]
    colour *= (1 - 0.18 * step(0.8, 0.15, round_) * (d > 0.550) * (d < 0.635))[..., None]
    return colour


def paint_eye(attrs):
    """Pale green round a large dark pupil, in a pale lid. It glows only in a lamp, so it is quieter than in photos with a flash."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = ramp(b, [-1, 0, 1], [(176, 222, 190), (148, 204, 168), (112, 166, 134)])
    colour = mix(colour, (196, 232, 208), 0.55 * step(0.66, 0.56, rim))
    pupil = np.hypot(a * 1.05, b * 0.95)
    colour = mix(colour, (14, 30, 30), step(0.66, 0.57, pupil))
    colour = mix(colour, (226, 246, 236), 0.9 * (np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.11))
    colour = np.where((rim > 0.93)[..., None], (66, 84, 74), colour)
    return np.where((rim > 1.08)[..., None], (182, 180, 172), colour)


def paint_fin(name, attrs, part):
    """Skin like the body's, a little darker towards the edge; the rear edge itself is a narrow pale seam."""
    p, q = attrs[..., 0], attrs[..., 1]
    points = {n: point[:2] / LENGTH for n, point in part.points.items()}
    line = lambda names: paintkit.polyline_distance(p, q, [points[n] for n in names.split()])[0]
    edge = line(" ".join(n for n in points if n[0] == "E"))
    seam = line({"dorsal": "E4 E5 E6 E7", "anal": "E4 E5 E6", "caudal": "E7 E8 E9 E10 E11 E12 E13 E14 E15", "pectoral": "E5 E6 E7 E8 E9", "pelvic": "E4 E5 E6"}[name.removesuffix("_under")])
    a, b = p * LENGTH, q * LENGTH
    under = name.endswith("_under")
    base = {"dorsal": (112, 103, 97), "anal": (126, 117, 110), "caudal": (124, 115, 108)}.get(name, (156, 147, 138) if under else (98, 89, 84))
    colour = np.broadcast_to(np.array(base, float), (*p.shape, 3)).copy()
    colour = hide(colour, a, b, {"dorsal": 61, "anal": 67, "caudal": 71}.get(name, 79 if "pectoral" in name else 83), 0.85)
    # the horny rays inside show as faint streaks towards the edge
    if name in ("pectoral", "pectoral_under", "pelvic", "pelvic_under"):
        streak = np.arctan2(q + 0.032, p + 0.045) * 22
    elif name == "caudal":
        streak = (b - AXIS * LENGTH) * 1.5 - 0.35 * a + 0.8 * noise(a * 0.5, b * 0.5, 87)
    else:
        streak = (a + 0.55 * b) * 1.7
    colour *= (1 + 0.04 * np.sin(streak * 2) * step(0.004, 0.022, edge))[..., None]
    colour = mix(colour, DARK, (0.30 if under else 0.42) * step(0.0170, 0.0030, edge))
    return mix(colour, PALE, 0.46 * step(0.0034, 0.0016, seam))


def paint_mouth(attrs):
    """Whitish flesh, dark gums behind the lip and a dark throat; the upper half of the picture is the palate."""
    s, row = attrs[..., 0], attrs[..., 1] % 38
    colour = ramp(row, [0, 3, 9, 20, 30, 38], [(116, 104, 100), (92, 80, 79), (206, 186, 180), (196, 170, 165), (112, 86, 86), (40, 30, 32)])
    return colour * (1 + 0.05 * np.sin(row * 1.1 + 0.8 * noise(s * 0.2, row * 0.2, 97)) + 0.10 * (noise(s * 0.3, row * 0.3, 98) - 0.5))[..., None]


def paint_teeth(attrs):
    """Above, slender separate hooks; below, broad saws, each a slanting row of cusps that get lower."""
    s, row = attrs[..., 0], attrs[..., 1]
    spike = np.abs(s % 5 - 2.5)
    upper = (row < 2) | (spike < np.interp(row, [2, 8], [2.0, 0.5]))
    height = row - 10
    place = s % 9
    lower = (height < 7.6 - 0.45 * place - 1.6 * (place % 2 < 1)) & (place < 8)
    colour = np.where((row < 9)[..., None], ramp(row, [0, 2, 8], [(168, 146, 141), (206, 198, 182), (228, 223, 209)]), ramp(height, [0, 2, 8], [(178, 158, 150), (208, 200, 184), (232, 227, 212)]))
    return colour, np.where(row < 9, upper, lower)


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
    for island in ("dorsal", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "teeth", WIDTH, HEIGHT)
    teeth, solid = paint_teeth(attrs)
    colour[mask], alpha[mask] = teeth[mask], solid[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations: slow heavy beats of a long tail, about 0.35 lengths a second when it cruises.

CHAIN = ("body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
GAPE = 28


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
    # animated positions count X the other way round; the body turns about 0.30
    clip.track("root", "position", lambda phase: (-LENGTH * np.interp(0.30, [0, JOINTS[0]], [swing(0.0, phase), swing(JOINTS[0], phase)]), 0.0, 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))
    supple = ([0, 0.20, 0.46, 0.655, 0.80, 1.0], [0.016, 0.009, 0.022, 0.048, 0.076, 0.122])

    # Hanging in the water: a drifting tail, the pectoral fins trimming, the mouth pumping a little.
    idle = animkit.Clip(3.0, 32)
    undulate(idle, supple, 1.2, 0.26)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (2.5 * sine(phase, 1, 60), 0, s * 4.0 * sine(phase, 1, 20)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, 0, s * 1.5 * sine(phase, 1, 90)))
    idle.rotate("jaw", lambda phase: (0.3 + 1.6 * max(0.0, sine(phase, 1)) ** 1.5, 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(2.0, 40)
    undulate(swim, supple, 1.15)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (2 + 1.5 * sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 3))
    clips["swim"] = swim

    dart = animkit.Clip(0.8, 28)
    undulate(dart, ([0, 0.20, 0.46, 0.655, 0.80, 1.0], [0.030, 0.016, 0.036, 0.072, 0.106, 0.162]), 1.10)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 34, -sign * 8))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 14, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.80, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: heavy beats that lift the tail and let it fall, then a pause.
    flop = animkit.Clip(2.8, 56)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.30) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.25 + 0.9 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 3), ("rear", -11), ("tail", -14), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 12 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -30, 0))
    flop.hold("pectoral_left", "scale", (0.15, 1, 1))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(5, 2, 0.4)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
