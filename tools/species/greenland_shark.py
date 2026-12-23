"""Greenland shark (Somniosus microcephalus): model, texture and animations.

    python tools/species/greenland_shark.py            writes the three asset files
    python tools/species/greenland_shark.py --layout   writes a texture that shows the layout instead

An animal of 300 cm total length at real size: 16 units to the block, so 48 units from the snout to the
tip of the tail. Proportions are shares of that length, `d` behind the tip of the snout and `y` above the
ground, measured on photographs of whole animals from the side; the breadth follows from the nearly round
section, the tail fin from pictures of it spread out.

The skin is modelled and painted with the mouth shut. The part of it that is the lower jaw hangs on the
bone `jaw`, and what lies behind it, palate, throat and teeth, only shows once that bone turns.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "greenland_shark"
WIDTH, HEIGHT = 512, 512
DENSITY = 16  # texels per unit
EYE_DENSITY = 26
LENGTH = 48.0


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0665, 0.0475, 0.0120),
    (0.005, 0.0745, 0.0410, 0.0250),
    (0.017, 0.0850, 0.0335, 0.0345),
    (0.037, 0.0985, 0.0265, 0.0470),
    (0.060, 0.1120, 0.0205, 0.0565),
    (0.084, 0.1240, 0.0155, 0.0640),
    (0.108, 0.1345, 0.0115, 0.0695),
    (0.133, 0.1440, 0.0080, 0.0740),
    (0.170, 0.1550, 0.0055, 0.0780),
    (0.212, 0.1640, 0.0045, 0.0800),
    (0.258, 0.1705, 0.0040, 0.0790),
    (0.320, 0.1755, 0.0040, 0.0830),
    (0.390, 0.1770, 0.0040, 0.0840),
    (0.460, 0.1745, 0.0050, 0.0815),
    (0.530, 0.1675, 0.0095, 0.0745),
    (0.595, 0.1575, 0.0175, 0.0650),
    (0.655, 0.1470, 0.0275, 0.0540),
    (0.715, 0.1365, 0.0395, 0.0420),
    (0.765, 0.1290, 0.0500, 0.0325),
    (0.830, 0.1225, 0.0660, 0.0210),
    (0.862, 0.1310, 0.0800, 0.0120),
    (0.895, 0.1450, 0.1100, 0.0060),
    (0.935, 0.1580, 0.1510, 0.0008),
])
JOINTS = (0.530, 0.715, 0.830)  # body | rear | tail | tail fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
SNOUT_SHAPE = [(0.44, 0.045), (0.78, 0.175), (0.965, 0.36), (1.00, 0.56), (0.90, 0.77), (0.66, 0.93), (0.34, 0.99)]
HEAD_SHAPE = [(0.40, 0.035), (0.73, 0.140), (0.94, 0.33), (1.00, 0.55), (0.93, 0.745), (0.72, 0.915), (0.38, 0.985)]
BODY_SHAPE = [(0.39, 0.035), (0.72, 0.145), (0.93, 0.31), (1.00, 0.52), (0.92, 0.725), (0.70, 0.89), (0.37, 0.98)]
REAR_SHAPE = [(0.40, 0.045), (0.72, 0.165), (0.92, 0.33), (1.00, 0.52), (0.91, 0.70), (0.69, 0.865), (0.37, 0.97)]
KEEL_SHAPE = [(0.40, 0.050), (0.67, 0.190), (0.80, 0.36), (1.00, 0.51), (0.80, 0.66), (0.65, 0.83), (0.37, 0.955)]  # the stalk has a low keel
FIN_SHAPE = [(0.24, 0.100), (0.52, 0.240), (0.80, 0.38), (1.00, 0.52), (0.80, 0.66), (0.52, 0.80), (0.24, 0.930)]
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk, stalk and tail fin."""
    stops = [0.017, 0.084, 0.170, 0.320, 0.530, 0.655, 0.765, 0.830, 0.862]
    shapes = np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, REAR_SHAPE, KEEL_SHAPE, KEEL_SHAPE, FIN_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


STATIONS = np.array(OUTLINE.at)
FRONT, REAR, TAIL = (int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS)
# The mouth: its front runs along the ring LIP, whose points lie the further back the nearer they are to the
# corner; from there a slit along the line of points CORNER reaches the ring HINGE.
LIP, HINGE, CORNER = 5, 7, 5
BENT = {LIP - 1: (0, 0, 0, 0, 0.001, 0.005, 0.002, 0, 0), LIP: (0, 0, 0, 0.001, 0.007, 0.019, 0.0105, 0.0030, -0.001), LIP + 1: (0, 0, 0, 0, 0.002, 0.007, 0.002, 0, 0)}


def section(i):
    """Half ring across the body at a station, in units."""
    d, bent = STATIONS[i], BENT.get(i, (0,) * POINTS)
    points = [(0.0, 0.0), *shape_at(d), (0.0, 1.0)]
    points[CORNER] = (points[CORNER][0], points[CORNER][1] + {LIP: 0.065, LIP + 1: 0.030}.get(i, 0.0))  # the slit of the mouth rises backwards
    # a point that lies further back also takes the height and width of that place
    return np.array([(fx * OUTLINE("w", d + b) * LENGTH, (top(d + b) - fy * (top(d + b) - bot(d + b))) * LENGTH, z(d + b)) for (fx, fy), b in zip(points, bent)])


# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along the
# flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH

EYE = dict(d=0.0740, y=0.0730, long=0.0086, high=0.0064)  # half axes
EYE_RIM = 1.30

LAYOUT = {"skin": (3, 3), "skin_back": (3, 215), "caudal": (354, 218), "pectoral": (3, 414), "pectoral_under": (110, 414), "pelvic": (216, 414),
          "pelvic_under": (268, 414), "dorsal_1": (320, 416), "dorsal_2": (320, 464), "eye": (474, 4), "mouth": (420, 414), "teeth": (420, 490)}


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


AXIS = 0.097  # height of the stalk of the tail


def fins():
    sink = 0.010
    back = lambda d, h: (d, float(top(d)) - sink, h)
    over = lambda *points: [(d, float(top(d)) + height) for d, height in points]
    dorsal_1 = {"F": back(0.438, 0.0), "M": back(0.482, 0.0055), "R": back(0.520, 0.0030),
                **edge_points(over((0.462, 0.0115), (0.490, 0.0270), (0.509, 0.0345), (0.524, 0.0355), (0.533, 0.0290), (0.534, 0.0150), (0.552, 0.0060), (0.547, 0.0030)))}
    dorsal_2 = {"F": back(0.722, 0.0), "M": back(0.746, 0.0040), "R": back(0.770, 0.0020),
                **edge_points(over((0.744, 0.0125), (0.764, 0.0245), (0.777, 0.0275), (0.786, 0.0225), (0.787, 0.0120), (0.802, 0.0060), (0.797, 0.0030)))}
    middle = lambda d: (d, float(top(d) + bot(d)) / 2, 0.0)
    caudal = {"A0": middle(0.832), "A1": middle(0.885), "A2": (0.945, 0.160, 0.0)}
    edge = [(0.824, 0.018), (0.872, 0.053), (0.930, 0.091), (0.968, 0.115), (0.988, 0.121), (0.9985, 0.112), (1.000, 0.086), (0.988, 0.054), (0.975, 0.054), (0.960, 0.022),
            (0.947, -0.010), (0.944, -0.043), (0.938, -0.070), (0.924, -0.0835), (0.904, -0.081), (0.868, -0.054), (0.818, -0.024)]
    caudal.update(edge_points([(d, AXIS + height) for d, height in edge]))
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.022, 0.004, 0.0030), "B1": (-0.022, -0.030, 0.0060), "B2": (-0.022, -0.064, 0.0025), "M": (0.060, -0.052, 0.0034),
                **edge_points([(0.036, -0.013), (0.074, -0.032), (0.101, -0.052), (0.112, -0.072), (0.108, -0.092), (0.090, -0.103), (0.050, -0.098), (0.014, -0.090), (0.003, -0.076)])}
    pelvic = {"B0": (-0.014, 0.002, 0.0015), "B1": (-0.014, -0.030, 0.0035), "B2": (-0.014, -0.060, 0.0010),
              **edge_points([(0.022, -0.018), (0.042, -0.036), (0.050, -0.054), (0.044, -0.070), (0.020, -0.086), (0.006, -0.088), (0.001, -0.074)])}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 E6 R", "R E6 E7 E8"], ["F E3 E5 R", "R E5 E7"], "F E1 E2 E3 E4 E5 E6 E7 E8"),
        "dorsal_2": Wedge(dorsal_2, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 R", "R E5 E6 E7"], ["F E3 E4 R", "R E4 E6"], "F E1 E2 E3 E4 E5 E6 E7"),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3 A2", "A2 E3 E4 E5", "A2 E5 E6 E7", "A2 E7 E8 E9", "A1 A2 E9 E10", "A1 E10 E11", "A1 E11 E12", "A0 A1 E12 E16", "E12 E13 E14 E15", "E12 E15 E16", "A0 E16 E17"],
                        ["A0 E1 E3 A2", "A2 E3 E5 E7", "A2 E7 E9", "A0 A2 E9 E11", "A0 E11 E13 E15", "A0 E15 E17"], " ".join(f"E{i}" for i in range(1, 18))),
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


PECTORAL = paired(0.266, 0.0690, 0.0400, 16.5, 6.0)
PELVIC = paired(0.640, 0.0400, 0.0430, 36.0, -6.0)


def eye_frame():
    """Centre of the right eye on its face of the head, that face's normal, and the directions along and up in it."""
    a, b = section(LIP - 1), section(LIP)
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
    roof_back = [np.array([p[0] * 0.80, roof_y - 0.05, z(0.140)]) for p in hinge]
    floor = [np.array([p[0] * 0.84, p[1] + rise, p[2] + 0.36]) for p, rise in zip(lip, (0.34, 0.33, 0.26, 0.05))]
    floor_back = [np.array([p[0] * 0.84, p[1] + rise, z(0.134)]) for p, rise in zip(hinge, (0.55, 0.50, 0.35, 0.02))]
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
        throat = [(0, roof_y, z(0.139)), roof_back[3] + (0.2, 0, 0), np.array([floor_back[3][0] * 0.55, floor_back[0][1], z(0.139)]), (0, floor_back[0][1], z(0.139))]
        body.add([np.asarray(p) * flip for p in throat], [uv(j, r, False) for j, r in ((0, 34), (2, 34), (2, 36), (0, 36))], outward=(0, 0, -1), island="mouth", mirrored=True)
        # Upper teeth hang behind the lip, lower ones stand on theirs; both lie hidden while the mouth is shut.
        for mesh, base, tip, row in ((body, (0.96, 0.42, 0.22), (0.93, 0.10, 0.36), 0), (jaw, (0.97, 0.0, 0.06), (0.93, 0.36, 0.30), 10)):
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
    for name, parent, part in (("dorsal_fin_1", "body", "dorsal_1"), ("dorsal_fin_2", "tail", "dorsal_2")):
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
    joints = (0, split, REAR + 1, TAIL + 1)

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

    model.add_far(loft, corner, {"body": (0, split - 1), "rear": (split, joints[2]), "tail": (joints[2], joints[3]), "caudal_fin": (joints[3], len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.08)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0068)

    upright_frame = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("caudal", "caudal_fin")):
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

BACK_TO_BELLY = ([0.00, 0.08, 0.20, 0.34, 0.50, 0.62, 0.74, 0.86, 1.00],
                 [(94, 92, 93), (102, 99, 100), (117, 113, 113), (141, 136, 134), (155, 149, 147), (156, 150, 147), (152, 146, 143), (158, 152, 148), (162, 156, 151)])
DARK, PALE = (58, 54, 56), (182, 178, 172)
GILLS = (0.1990, 0.2115, 0.2235, 0.2345, 0.2445)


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
    colour = colour * (1 + strength * (0.58 * (large - 0.5) + 0.12 * (noise(a * 3.2, b * 3.2, seed + 3) - 0.5)))[..., None]
    grain = paintkit.cell_random(np.floor(a * DENSITY), np.floor(b * DENSITY), seed + 4)
    cloud = noise(a * 0.55 + 9, b * 0.7, seed + 5)
    colour = colour * (1 + 0.055 * strength * (grain - 0.5))[..., None]
    speck = grain > 1.0 - 0.050 * step(0.35, 0.80, cloud)
    return mix(colour, PALE, 0.40 * strength * speck)


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    round_ = t * np.interp(d, STATIONS, girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)

    # The tip of the snout and the flesh in the tail fin have no belly of their own.
    colour = ramp(t * np.interp(d, [0.0, 0.02, 0.06, 0.80, 0.87], [0.60, 0.80, 1.0, 1.0, 0.62]), *BACK_TO_BELLY)
    colour = hide(colour, along, round_, 11)
    # broad vague clouds: a darker back behind the head, paler flanks below the first dorsal fin
    cloud = noise(along * 0.16 + 3, round_ * 0.24, 7)
    colour *= (1 + 0.30 * (cloud - 0.5))[..., None]

    # Fine dark cross-lines on back and flanks, wavering and broken, a finger's breadth apart.
    way = along + 0.70 * noise(round_ * 0.40, along * 0.20, 21) + 0.13 * noise(round_ * 1.7, along * 0.8, 22)
    line = np.abs((way / 0.56) % 1 - 0.5) * 0.56
    present = (0.12 + 0.88 * step(0.26, 0.62, noise(way * 0.28, round_ * 0.42, 23))) * (0.30 + 1.4 * noise(way * 1.8, round_ * 0.7, 24)) * step(0.86, 0.66, t) * np.interp(d, [0.13, 0.24, 0.80, 0.90], [0, 1, 1, 0.2])
    colour *= (1 - 0.092 * present * step(0.080, 0.020, line))[..., None]
    colour *= (1 + 0.022 * present * step(0.14, 0.20, line))[..., None]

    colour = mix(colour, (190, 186, 181), 0.55 * step(0.05, 0.11, d) * scratches(along, round_, 31, 52, (0.8, 5.5), 0.085))
    colour = mix(colour, (72, 67, 67), 0.40 * scratches(along, round_, 57, 16, (0.8, 3.5), 0.095))

    # Lateral line: a trace of a paler thread along the upper flank.
    level = top(d) - np.interp(d, [0.12, 0.25, 0.60, 0.83], [0.040, 0.048, 0.046, 0.026])
    colour = mix(colour, PALE, 0.15 * step(0.0020, 0.0008, np.abs(y - level)) * (d > 0.14) * (d < 0.85) * (noise(along * 1.3, 0 * along, 41) > 0.25))

    # Head: a worn paler snout, darker at its very tip and below.
    colour = mix(colour, (164, 160, 156), 0.38 * step(0.110, 0.045, d + 0.10 * np.abs(t - 0.22)) * (t < 0.55) * (0.55 + 0.9 * (noise(along * 0.8, round_ * 0.9, 43) - 0.2)))
    colour *= (1 - 0.13 * step(0.014, 0.0, d))[..., None]
    # The pores of the snout are dark points.
    pore = paintkit.cell_random(np.floor(along * 5.3), np.floor(round_ * 5.3), 45) > 0.86
    inside = (np.abs((along * 5.3) % 1 - 0.5) < 0.17) & (np.abs((round_ * 5.3) % 1 - 0.5) < 0.17)
    colour *= (1 - 0.20 * pore * inside * step(0.075, 0.055, d))[..., None]

    # Socket and folds round the eye, a brow above it, the spiracle behind and above.
    ex, ey = (d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"]
    lid = np.hypot(ex, ey)
    colour *= (1 - 0.30 * step(2.7, 1.3, lid))[..., None]
    fold, _ = paintkit.polyline_distance(d, y, [(0.058, 0.0755), (0.067, 0.0825), (0.081, 0.0830), (0.094, 0.0765)])
    colour = mix(colour, (168, 163, 158), 0.38 * step(0.0024, 0.0008, fold))
    bag, _ = paintkit.polyline_distance(d, y, [(0.062, 0.0660), (0.071, 0.0630), (0.083, 0.0637), (0.098, 0.0690)])
    colour *= (1 - 0.20 * step(0.0022, 0.0008, bag))[..., None]
    spiracle = np.hypot((d - 0.1150) / 0.0042, (y - 0.0985 + 0.20 * (d - 0.1150)) / 0.0019)
    colour = mix(colour, (164, 158, 153), 0.45 * step(2.3, 1.5, spiracle))
    colour = np.where((spiracle < 1.0)[..., None], (30, 27, 29), colour)

    # Nostrils: a slanting slit on each side below the tip of the snout, with a pale flap.
    nostril, _ = paintkit.polyline_distance(d, y, [(0.0150, 0.0430), (0.0215, 0.0400), (0.0280, 0.0375)])
    colour = mix(colour, (160, 154, 150), 0.45 * step(0.0046, 0.0028, nostril))
    colour = mix(colour, (34, 30, 32), 0.90 * step(0.0018, 0.0008, nostril))

    # Mouth: the dark line of the lips where the jaw parts from the head, and the furrow behind its corner.
    lip = np.interp(k, [5, 6, 7, 8], [STATIONS[LIP] + BENT[LIP][n] for n in (5, 6, 7, 8)])
    front = np.abs(d - lip) + 9 * (k < 5)
    slit = np.where((d > lip) & (d < STATIONS[HINGE]), np.abs(k - 5) * 0.026, 9)
    shut = np.minimum(front, slit)
    colour = mix(colour, (170, 162, 157), 0.42 * step(0.0068, 0.0030, shut))
    colour = mix(colour, (38, 32, 34), 0.92 * step(0.0021, 0.0009, shut))
    furrow, _ = paintkit.polyline_distance(d, k * 0.026, [(at, 0.026 * line) for at, line in ((0.120, 4.60), (0.135, 4.75), (0.144, 5.15), (0.146, 5.60))])
    colour *= (1 - 0.22 * step(0.0036, 0.0008, furrow))[..., None]
    chin = (k > 5) * (d > lip) * step(0.022, 0.0, d - lip)
    colour *= (1 + 0.10 * chin)[..., None]

    # Five small low gill slits just before the pectoral fin.
    for i, at in enumerate(GILLS):
        base, height = 0.0215 + 0.0014 * i, (0.0290, 0.0285, 0.0275, 0.0255, 0.0235)[i]
        rise = (y - base) / height
        curve = at + 0.0050 * np.clip(rise, 0, 1) ** 2 - 0.0015 * rise
        inside = (rise > 0) & (rise < 1)
        ends = np.sin(np.pi * np.clip(rise, 0, 1)) ** 0.5
        colour = mix(colour, (172, 165, 160), 0.50 * inside * (d < curve - 0.0010) * (d > curve - 0.0058 * ends))
        colour = mix(colour, (34, 28, 31), 0.90 * inside * step(0.0020, 0.0009, np.abs(d - curve - 0.0002) / np.maximum(ends, 0.3)))
        colour *= (1 - 0.20 * inside * (d > curve + 0.0014) * (d < curve + 0.0046))[..., None]

    # Soft shadow at the foot of the fins.
    pectoral = np.hypot((d - 0.297) / 0.050, (y - 0.0400) / 0.0110)
    pelvic = np.hypot((d - 0.668) / 0.044, (y - 0.0460) / 0.0085)
    colour *= (1 - 0.24 * step(1.2, 0.6, pectoral) * (k > 3))[..., None]
    colour *= (1 - 0.20 * step(1.2, 0.6, pelvic) * (k > 3))[..., None]
    on_back = ((d > 0.440) & (d < 0.530)) | ((d > 0.724) & (d < 0.775))
    colour *= (1 - 0.22 * step(0.8, 0.15, round_) * on_back)[..., None]
    colour *= (1 - 0.16 * step(0.825, 0.870, d) * step(0.55, 0.25, t))[..., None]  # what looks up in the tail is lit enough
    # The keel of the stalk: a pale edge over a shadow.
    keel = np.interp(d, [0.72, 0.77, 0.86, 0.89], [0, 1, 1, 0])
    colour *= (1 + 0.13 * keel * step(0.45, 0.10, np.abs(k - 3.9)) - 0.12 * keel * step(0.5, 0.15, np.abs(k - 4.7)))[..., None]
    return colour


def paint_eye(attrs):
    """A small round pale eye, clouded blue-green, with a dim pupil."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = ramp(b, [-1, 0, 1], [(172, 192, 184), (150, 176, 170), (112, 140, 137)])
    colour = mix(colour, (206, 222, 212), 0.35 * step(0.90, 0.75, rim) * step(0.55, 0.70, rim))
    colour = mix(colour, (42, 62, 66), 0.82 * step(0.62, 0.46, np.hypot(a * 1.1, b * 0.9)))
    colour = mix(colour, (232, 240, 236), 0.9 * (np.maximum(np.abs(a + 0.28), np.abs(b - 0.36)) < 0.13))
    colour = np.where((rim > 0.90)[..., None], (48, 45, 47), colour)
    return np.where((rim > 1.12)[..., None], (94, 89, 88), colour)


def paint_fin(name, attrs, part):
    """Skin like the body's, darker towards the edge and blackish on it."""
    p, q = attrs[..., 0], attrs[..., 1]
    edge, _ = paintkit.polyline_distance(p, q, [point / LENGTH for point in part.outline])
    a, b = p * LENGTH, q * LENGTH
    under = name.endswith("_under")
    base = {"dorsal_1": (142, 137, 135), "dorsal_2": (142, 137, 135), "caudal": (154, 148, 146)}.get(name, (146, 140, 136) if under else (110, 106, 105))
    colour = np.broadcast_to(np.array(base, float), (*p.shape, 3)).copy()
    colour = hide(colour, a, b, {"dorsal_1": 61, "dorsal_2": 67, "caudal": 71}.get(name, 79 if "pectoral" in name else 83), 0.85)
    # the horny rays inside show as faint streaks towards the edge
    if name in ("pectoral", "pectoral_under", "pelvic", "pelvic_under"):
        streak = np.arctan2(q + 0.032, p + 0.045) * 26
    elif name == "caudal":
        streak = (b - AXIS * LENGTH) * 1.5 - 0.35 * a + 0.8 * noise(a * 0.5, b * 0.5, 87)
    else:
        streak = (a + 0.55 * b) * 1.7
    colour *= (1 + 0.055 * np.sin(streak * 2) * step(0.004, 0.022, edge))[..., None]
    if name == "caudal":
        # flesh runs on into the upper lobe; the web below it is a little paler
        spine, _ = paintkit.polyline_distance(p, q, [(0.83, 0.097), (0.88, 0.119), (0.93, 0.152), (0.975, 0.186)])
        colour *= (1 + 0.10 * step(0.016, 0.004, spine) - 0.08 * step(0.012, 0.020, spine) * step(0.034, 0.024, spine))[..., None]
    colour = mix(colour, DARK, (0.52 if under else 0.66) * step(0.0100, 0.0015, edge + 0.004 * (noise(a * 1.4, b * 1.4, 89) - 0.5)))
    if name in ("caudal", "pectoral", "dorsal_1"):
        colour = mix(colour, (186, 181, 175), 0.34 * scratches(a - part.low[0], b - part.low[1], 91, 9, (0.7, 2.6), 0.08))
    return colour


def paint_mouth(attrs):
    """Greyish flesh, pinker behind the lip and dark in the throat; the upper half of the picture is the palate."""
    s, row = attrs[..., 0], attrs[..., 1] % 38
    colour = ramp(row, [0, 3, 10, 20, 32, 38], [(134, 122, 118), (168, 146, 141), (156, 126, 122), (118, 88, 88), (62, 44, 47), (34, 25, 28)])
    fold = np.sin(row * 1.1 + 0.8 * noise(s * 0.2, row * 0.2, 97))
    return colour * (1 + 0.07 * fold + 0.10 * (noise(s * 0.3, row * 0.3, 98) - 0.5))[..., None]


def paint_teeth(attrs):
    """Above, slender separate spikes; below, a close low band of slanting blades."""
    s, row = attrs[..., 0], attrs[..., 1]
    spike = np.abs(s % 5 - 2.5)
    upper = (row < 2) | (spike < np.interp(row, [2, 8], [2.0, 0.5]))
    height = row - 10
    lower = height < 5 + 2 * ((s + 0.4 * height) % 4 < 2)
    colour = np.where((row < 9)[..., None], ramp(row, [0, 2, 8], [(168, 146, 141), (206, 198, 182), (228, 223, 209)]), ramp(height, [0, 2, 8], [(168, 146, 141), (196, 187, 170), (222, 216, 200)]))
    colour = colour * (1 - 0.16 * (row > 9) * ((s + 0.4 * height) % 4 < 1))[..., None]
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
    for island in ("dorsal_1", "dorsal_2", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "teeth", WIDTH, HEIGHT)
    teeth, solid = paint_teeth(attrs)
    colour[mask], alpha[mask] = teeth[mask], solid[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. No shark of its size moves as slowly: 0.15 beats of the tail a second when it cruises.

CHAIN = ("body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
GAPE = 30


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
    stiff = ([0, 0.25, 0.53, 0.715, 0.83, 1.0], [0.016, 0.008, 0.017, 0.044, 0.070, 0.108])

    # Hanging in the water: a drifting tail, the pectoral fins trimming, the mouth pumping a little.
    idle = animkit.Clip(5.6, 40)
    undulate(idle, stiff, 1.4, 0.24)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (2.0 * sine(phase, 1, 60), 0, s * 3.0 * sine(phase, 1, 20)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, 0, s * 1.5 * sine(phase, 1, 90)))
    idle.rotate("jaw", lambda phase: (0.4 + 1.8 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(6.5, 52)
    undulate(swim, stiff, 1.4)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (2 + 1.5 * sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 3))
    clips["swim"] = swim

    dart = animkit.Clip(1.66, 32)
    undulate(dart, ([0, 0.25, 0.53, 0.715, 0.83, 1.0], [0.030, 0.014, 0.028, 0.066, 0.100, 0.148]), 1.35)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 34, -sign * 8))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 14, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.85, 1))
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
