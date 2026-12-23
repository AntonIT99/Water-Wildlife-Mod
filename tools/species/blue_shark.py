"""Blue shark (Prionace glauca): model, texture and animations.

    python tools/species/blue_shark.py            writes the three asset files
    python tools/species/blue_shark.py --layout   writes a texture that shows the layout instead

An adult of 250 cm total length at real size: 16 units to the block, so 40 units from the snout to the tip
of the upper tail lobe. Proportions are shares of that length, `d` behind the tip of the snout and `y` above
the ground, measured on photographs of living animals from the side, breadths on photographs from above.
Such an animal weighs about 60 kg; this body would weigh some 70, so it is on the stout side of a very slender shark.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "blue_shark"
WIDTH, HEIGHT = 512, 512
DENSITY = 24  # texels per unit
MOUTH_DENSITY = 19
EYE_DENSITY = 36
LENGTH = 40.0


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0705, 0.0625, 0.0065),
    (0.007, 0.0745, 0.0590, 0.0135),
    (0.022, 0.0785, 0.0550, 0.0200),
    (0.045, 0.0845, 0.0490, 0.0280),
    (0.070, 0.0895, 0.0430, 0.0340),
    (0.099, 0.0940, 0.0375, 0.0390),
    (0.116, 0.0965, 0.0225, 0.0405),
    (0.146, 0.1015, 0.0165, 0.0430),
    (0.200, 0.1115, 0.0110, 0.0467),
    (0.262, 0.1215, 0.0075, 0.0495),
    (0.325, 0.1285, 0.0052, 0.0510),
    (0.395, 0.1325, 0.0055, 0.0495),
    (0.475, 0.1260, 0.0125, 0.0435),
    (0.550, 0.1130, 0.0265, 0.0350),
    (0.625, 0.0990, 0.0390, 0.0258),
    (0.700, 0.0865, 0.0455, 0.0175),
    (0.752, 0.0785, 0.0485, 0.0145),
    (0.768, 0.0755, 0.0495, 0.0130),  # the pit before the tail fin
    (0.790, 0.0840, 0.0520, 0.0100),
    (0.835, 0.1055, 0.0780, 0.0058),
    (0.885, 0.1290, 0.1080, 0.0030),
    (0.905, 0.1370, 0.1250, 0.0008),
])
JOINTS = (0.200, 0.475, 0.700, 0.790)  # head | body | rear | tail | tail fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The head is flat below and widest low down.
SNOUT_SHAPE = [(0.42, 0.050), (0.77, 0.200), (0.97, 0.42), (1.00, 0.62), (0.88, 0.81), (0.62, 0.940), (0.31, 0.990)]
HEAD_SHAPE = [(0.41, 0.030), (0.77, 0.160), (0.965, 0.37), (1.00, 0.63), (0.87, 0.81), (0.62, 0.935), (0.32, 0.988)]
BODY_SHAPE = [(0.39, 0.030), (0.73, 0.145), (0.94, 0.32), (1.00, 0.52), (0.92, 0.715), (0.69, 0.885), (0.36, 0.978)]
REAR_SHAPE = [(0.39, 0.040), (0.71, 0.160), (0.90, 0.33), (1.00, 0.52), (0.89, 0.70), (0.69, 0.860), (0.37, 0.970)]
FIN_SHAPE = [(0.30, 0.080), (0.60, 0.220), (0.86, 0.37), (1.00, 0.52), (0.86, 0.67), (0.56, 0.81), (0.26, 0.930)]
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk, stalk and tail fin."""
    stops = [0.022, 0.085, 0.146, 0.300, 0.475, 0.640, 0.790, 0.835]
    shapes = np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, REAR_SHAPE, REAR_SHAPE, FIN_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


STATIONS = np.array(OUTLINE.at)
NECK, FRONT, REAR, TAIL = (int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS)
# The mouth: its front runs along the ring LIP, whose points lie the further back the nearer they are to the
# corner; from there a slit along the line of points CORNER reaches the ring HINGE.
LIP, HINGE, CORNER = 5, 7, 5
BENT = {LIP - 1: (0, 0, 0, 0, 0.003, 0.008, 0.003, 0, 0), LIP: (0, 0, 0, 0.001, 0.010, 0.0245, 0.0100, 0.0020, 0), LIP + 1: (0, 0, 0, 0, 0.004, 0.014, 0.005, 0.001, 0)}


# Heights of the line of the mouth, which rises gently from its front to its corner.
MOUTH_LINE = {(LIP, 7): 0.0385, (LIP, 6): 0.0395, (LIP, 5): 0.0420, (LIP + 1, 5): 0.0430, (HINGE, 5): 0.0435}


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

EYE = dict(d=0.0850, y=0.0650, long=0.0078, high=0.0082)  # half axes
EYE_RIM = 1.25

LAYOUT = {"skin": (3, 2), "skin_back": (3, 163), "caudal": (284, 291), "dorsal_1": (398, 437), "dorsal_2": (226, 180), "anal": (310, 306), "eye": (474, 3),
          "pectoral": (6, 316), "pectoral_under": (19, 408), "pelvic": (404, 222), "pelvic_under": (458, 190), "mouth": (473, 42), "teeth": (473, 120)}


class Wedge:
    """A stiff shark's fin: a sheet with an outline of its own geometry, thick in the middle of its base and
    running out sharp. Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, outline, turn=0, droop=0.0):
        self.points = {name: np.array(point) * LENGTH for name, point in points.items()}
        turn = np.radians(turn)  # a swept fin lies along the texture instead of across it
        self.flat = {name: (p * np.cos(turn) - q * np.sin(turn), p * np.sin(turn) + q * np.cos(turn)) for name, (p, q, _) in self.points.items()}
        self.droop = droop / LENGTH  # how far the fin bows down on its way outwards
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline = [self.points[name][:2] for name in outline.split()]
        every = np.array(list(self.flat.values()))
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def uv(self, name, corner):
        p, q = self.flat[name]
        return corner[0] + (p - self.low[0]) * DENSITY, corner[1] + (self.high[1] - q) * DENSITY

    def place(self, name, frame, side):
        origin, p_axis, q_axis, normal = frame
        p, q, h = self.points[name]
        return origin + p * p_axis + q * q_axis + (side * h - self.droop * max(p, 0) ** 2) * normal

    def add_to(self, mesh, frame, corner, island, sides=(1, -1), mirror=False, borrowed=False, far=False):
        flip = np.array([-1.0 if mirror else 1.0, 1, 1])
        for index, side in enumerate(sides):
            for names in self.far_faces if far else self.faces:
                # Both sides of a bowed quad must be folded along the same diagonal, or one shows through the other.
                if np.dot(newell([self.place(n, frame, 0 if far else side) * flip for n in names]), frame[3] * side * flip) < 0:
                    names = [names[0], *names[:0:-1]]
                mesh.add([self.place(n, frame, 0 if far else side) * flip for n in names], [self.uv(n, corner) for n in names], outward=frame[3] * side * flip,
                         island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names], mirrored=mirror or borrowed or index > 0)


def edge_points(points):
    return {f"E{i}": (*point, 0.0) for i, point in enumerate(points, 1)}


AXIS = 0.063  # height of the stalk of the tail


def fins():
    sink = 0.008
    back = lambda d, h: (d, float(top(d)) - sink, h)
    over = lambda *points: [(d, float(top(d)) + height) for d, height in points]
    belly = lambda d, h: (d, float(bot(d)) + sink, h)
    under = lambda *points: [(d, float(bot(d)) - depth) for d, depth in points]
    # Set far back: the base ends nearer to the pelvic fins than it begins behind the pectorals. The tip is rounded.
    dorsal_1 = {"F": back(0.386, 0.0), "M": back(0.432, 0.0050), "R": back(0.466, 0.0020), "T": (0.4500, float(top(0.450)) + 0.040, 0.0018),
                **edge_points(over((0.408, 0.0240), (0.430, 0.0475), (0.446, 0.0610), (0.459, 0.0670), (0.468, 0.0655), (0.4735, 0.0440), (0.4755, 0.0200), (0.482, 0.0100), (0.499, 0.0050), (0.490, 0.0015)))}
    dorsal_2 = {"F": back(0.650, 0.0), "M": back(0.670, 0.0024), "R": back(0.692, 0.0010),
                **edge_points(over((0.664, 0.0125), (0.679, 0.0225), (0.690, 0.0230), (0.695, 0.0115), (0.703, 0.0055), (0.722, 0.0038), (0.712, 0.0012)))}
    anal = {"F": belly(0.640, 0.0), "M": belly(0.660, 0.0024), "R": belly(0.684, 0.0010),
            **edge_points(under((0.656, 0.0135), (0.672, 0.0235), (0.686, 0.0270), (0.6845, 0.0135), (0.694, 0.0070), (0.713, 0.0045), (0.703, 0.0012)))}
    middle = lambda d: (d, float(top(d) + bot(d)) / 2, 0.0)
    caudal = {"A0": middle(0.792), "A1": middle(0.850), "A2": (0.925, 0.141, 0.0)}
    edge = [(0.774, 0.0770), (0.806, 0.0960), (0.850, 0.1190), (0.900, 0.1400), (0.950, 0.1610), (0.980, 0.1740), (1.000, 0.1810), (0.9975, 0.1700), (0.981, 0.1500), (0.957, 0.1220), (0.945, 0.1290),
            (0.900, 0.0960), (0.860, 0.0650), (0.836, 0.0430), (0.8275, 0.0190), (0.831, -0.0090), (0.835, -0.0310), (0.829, -0.0385), (0.817, -0.0310), (0.795, 0.0010), (0.765, 0.0440)]
    caudal.update(edge_points(edge))
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    # The pectorals are the wings of a glider: from the axil to the tip as long as the head, narrow all the way.
    pectoral = {"B0": (-0.022, 0.004, 0.0), "B1": (-0.022, -0.022, 0.0050), "B2": (-0.022, -0.054, 0.0030), "M": (0.060, -0.044, 0.0028), "T": (0.150, -0.090, 0.0014),
                **edge_points([(0.050, -0.0100), (0.110, -0.0330), (0.165, -0.0640), (0.201, -0.0940), (0.217, -0.1160), (0.218, -0.1270), (0.206, -0.1330), (0.165, -0.1190), (0.110, -0.0960), (0.062, -0.0820),
                               (0.036, -0.0850), (0.019, -0.0980), (0.006, -0.0940), (-0.002, -0.0660)])}
    pelvic = {"B0": (-0.012, 0.002, 0.0), "B1": (-0.012, -0.020, 0.0024), "B2": (-0.012, -0.040, 0.0016), "M": (0.018, -0.030, 0.0013),
              **edge_points([(0.018, -0.0110), (0.036, -0.0270), (0.042, -0.0380), (0.037, -0.0430), (0.020, -0.0450), (0.008, -0.0600), (0.001, -0.0570)])}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 M", "M E1 E2 T", "T E2 E3 E4", "T E4 E5 E6", "M T E6 E7", "M E7 R", "R E7 E8", "R E8 E9 E10"], ["F E2 E6 R", "E2 E4 E5 E6", "R E6 E8 E9"], "F E1 E2 E3 E4 E5 E6 E7 E8 E9 E10"),
        "dorsal_2": Wedge(dorsal_2, ["F E1 M", "M E1 E2 E3", "M E3 E4 R", "R E4 E5", "R E5 E6 E7"], ["F E2 E3 R", "R E3 E5 E6"], "F E1 E2 E3 E4 E5 E6 E7"),
        "anal": Wedge(anal, ["F E1 M", "M E1 E2 E3", "M E3 E4 R", "R E4 E5", "R E5 E6 E7"], ["F E2 E3 R", "R E3 E5 E6"], "F E1 E2 E3 E4 E5 E6 E7"),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3 A2", "A2 E3 E4 E11", "E4 E5 E10 E11", "E5 E6 E9 E10", "E6 E7 E8 E9", "A1 A2 E11 E12", "A1 E12 E13", "A0 A1 E13 E14", "A0 E14 E20 E21", "E14 E15 E20", "E15 E16 E19 E20", "E16 E17 E18 E19"],
                        ["A0 E1 E3 E12", "E3 E5 E11 E12", "E5 E7 E9 E10", "E5 E10 E11", "A0 E12 E14 E21", "E14 E16 E18 E20", "E14 E20 E21"], " ".join(f"E{i}" for i in range(1, 22))),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "M E1 E2", "M E2 T", "T E2 E3 E4", "T E4 E5", "T E5 E6 E7", "T E7 E8", "M T E8 E9", "M E9 E10", "B1 M E10 E11", "B1 E11 B2", "B2 E11 E12 E13", "B2 E13 E14"],
                          ["B0 E2 E9 B2", "E2 E4 E7 E9", "E4 E5 E6 E7", "B2 E9 E10 E11", "B2 E11 E12 E13"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 E13 E14", turn=30, droop=0.30),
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


PECTORAL = paired(0.246, 0.0420, 0.0400, 14.0, 6.0)
PELVIC = paired(0.527, 0.0260, 0.0420, 38.0, -4.0)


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
    """Palate, throat and upper teeth in the head, the floor of the mouth and its teeth on the lower jaw."""
    head, jaw = model.mesh("head"), model.mesh("jaw")
    order = list(range(POINTS - 1, CORNER - 1, -1))  # from the middle to the corner
    lip = [rings[LIP][k] for k in order]
    hinge = [rings[HINGE][k] for k in order]
    way = np.concatenate([[0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(lip, lip[1:])])])
    px, py = LAYOUT["mouth"]
    tx, ty = LAYOUT["teeth"]
    roof_y = float(lip[-1][1]) + 0.22
    # rows of points from the lip into the mouth, each with its row on the texture
    roof = [np.array([p[0] * 0.82, roof_y, p[2] + 0.30]) for p in lip]
    roof_back = [np.array([p[0] * 0.80, roof_y - 0.06, z(0.144)]) for p in hinge]
    floor = [np.array([p[0] * 0.84, p[1] + rise, p[2] + 0.28]) for p, rise in zip(lip, (0.16, 0.16, 0.18, 0.10))]
    floor_back = [np.array([p[0] * 0.84, p[1] + rise, z(0.142)]) for p, rise in zip(hinge, (0.72, 0.68, 0.48, 0.05))]
    middle = rings[LIP + 1][CORNER]

    def uv(j, row, below):
        return px + 0.5 + float(np.interp(j, range(len(way)), way)) * MOUTH_DENSITY, py + (38 if below else 0) + row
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
        side_x, deep = hinge[3][0] * 0.86, float(rings[HINGE][-1, 1])
        throat = [(0, roof_y + 0.1, z(0.143)), (side_x, roof_y + 0.1, z(0.143)), (side_x * 0.80, deep + 0.45, z(0.143)), (0, deep + 0.12, z(0.143))]
        head.add([np.asarray(p) * flip for p in throat], [uv(j, r, False) for j, r in ((0, 34), (2, 34), (2, 36), (0, 36))], outward=(0, 0, -1), island="mouth", mirrored=True)
        # Upper teeth hang behind the lip, lower ones stand on theirs; both lie hidden while the mouth is shut.
        for mesh, base, tip, row in ((head, (0.97, 0.28, 0.10), (0.95, -0.03, 0.15), 0), (jaw, (0.97, 0.00, 0.06), (0.94, 0.20, 0.18), 10)):
            for a in range(3):
                quad = [(lip[a], base), (lip[a + 1], base), (lip[a + 1], tip), (lip[a], tip)]
                points = [np.array([p[0] * s, p[1] + rise, p[2] + deep]) * flip for p, (s, rise, deep) in quad]
                if a == 2 and mesh is head:  # shorter towards the corner, where the lip would not hide them
                    points[2][1] += 0.12
                places = [(tx + 0.5 + way[a + m] * MOUTH_DENSITY, ty + row + r) for m, r in ((0, 0), (1, 0), (1, 6), (0, 6))]
                mesh.add(points, places, outward=(0, 0, -1), island="teeth", attrs=[(u - tx, v - ty) for u, v in places], mirrored=side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.38)[1], 0))
    body = model.bone("body", "root", middle_of(0.33))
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
    outer, inner = [eye_point(1.0, a, -0.03) for a in angles], [eye_point(0.70, a, 0.11) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            head.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"head": (0, NECK), "body": (NECK, split - 1), "rear": (split, joints[3]), "tail": (joints[3], joints[4]), "caudal_fin": (joints[4], len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.08)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0078)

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

# The blue comes in three stages: indigo on the back, a bright metallic blue on the flank, pure white below. A flank
# that faces east or west is drawn at half its brightness, so its blue is painted as light as the photographs from above show it.
INDIGO, ULTRAMARINE, AZURE, SHEEN = (23, 42, 90), (33, 70, 143), (72, 136, 226), (138, 194, 244)
WHITE, BELLY, DUSK, PALE = (236, 243, 251), (248, 251, 254), (24, 33, 58), (196, 214, 234)
GILLS = (0.2060, 0.2190, 0.2310, 0.2425, 0.2525)


def hide(colour, a, b, seed, strength=1.0):
    """The skin looks smooth from a distance: only a soft cloudiness and the finest grain. `a`, `b` in units."""
    cloud = 0.6 * noise(a * 0.55, b * 0.8, seed) + 0.4 * noise(a * 1.6, b * 1.9, seed + 1)
    grain = paintkit.cell_random(np.floor(a * DENSITY / 2), np.floor(b * DENSITY / 2), seed + 2)
    return colour * (1 + strength * (0.10 * (cloud - 0.5) + 0.030 * (grain - 0.5)))[..., None]


def border(d):
    """How far below the back, as a share of the depth, the blue gives way to the white, and how softly."""
    at = [0.000, 0.03, 0.06, 0.085, 0.11, 0.15, 0.20, 0.26, 0.32, 0.40, 0.475, 0.55, 0.62, 0.70, 0.76, 0.84]
    return (np.interp(d, at, [0.62, 0.46, 0.41, 0.375, 0.36, 0.39, 0.46, 0.56, 0.62, 0.62, 0.59, 0.56, 0.53, 0.52, 0.52, 0.60]),
            np.interp(d, at, [0.05, 0.05, 0.045, 0.045, 0.045, 0.05, 0.05, 0.055, 0.06, 0.065, 0.065, 0.065, 0.07, 0.08, 0.10, 0.18]))


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    round_ = t * np.interp(d, STATIONS, girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)
    low = (top(d) - y) / (top(d) - bot(d))  # 0 on the back, 1 on the belly

    # `blue` is 0 on the ridge of the back and 1 where the white begins, so all stages follow the border.
    line, soft = border(d)
    waver = 0.030 * (noise(along * 0.7, 0 * along, 5) - 0.5) + 0.040 * (noise(along * 0.6 + 4, round_ * 0.9, 6) - 0.5)
    blue = (low - waver) / line
    colour = ramp(blue, [0.0, 0.14, 0.38, 0.66, 0.90, 1.05], [INDIGO, (25, 47, 101), ULTRAMARINE, (50, 104, 192), AZURE, (92, 156, 232)])
    # The metallic sheen, a long soft streak on the middle of the trunk.
    streak = np.cos(np.pi / 2 * np.clip(np.abs(blue - 0.80) / 0.26, 0, 1)) ** 2 * np.interp(d, [0.16, 0.30, 0.50, 0.70, 0.76], [0, 0.8, 1, 0.7, 0])
    colour = mix(colour, SHEEN, 0.55 * streak * (0.7 + 0.6 * noise(along * 0.5, round_ * 1.2, 21)))
    pale = step(-1, 1, (low - line - waver) / soft)
    pale = pale * pale * (3 - 2 * pale)
    white = ramp(low, [0.35, 0.60, 0.85, 1.0], [(226, 235, 246), WHITE, BELLY, (249, 250, 251)])
    colour = hide(mix(colour, white, pale), along, round_, 11)

    # Above the snout the blue is a little lighter, and its edge is dusky.
    colour = mix(colour, (46, 94, 172), 0.35 * step(0.075, 0.02, d) * (1 - pale))
    # The flat end of the snout faces the light, so it is painted duller.
    colour = colour * (1 - 0.24 * step(0.0016, 0.0004, d))[..., None]
    dusk = step(1.0, 0.2, np.abs(low - line + 0.05) / 0.07) * np.interp(d, [0.004, 0.02, 0.075, 0.078, 0.092, 0.100, 0.16, 0.20], [0, 1, 1, 0.4, 0.4, 1, 0.6, 0])
    colour = mix(colour, (26, 48, 98), 0.45 * dusk)

    # Socket of the eye: a thin darker ring round the white rim.
    lid = np.hypot((d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"])
    colour = mix(colour, (52, 68, 112), 0.45 * step(1.70, 1.25, lid))

    # Nostrils: a short slanting slit low on each side of the snout, half way to the eye, with a pale flap before it.
    nostril, _ = paintkit.polyline_distance(d, y, [(0.0455, 0.0615), (0.0490, 0.0580), (0.0535, 0.0560)])
    colour = mix(colour, (214, 224, 236), 0.60 * step(0.0036, 0.0022, nostril))
    colour = mix(colour, (44, 48, 70), 0.88 * step(0.0014, 0.0007, nostril))

    # Mouth: the dark line of the lips where the jaw parts from the head, and the furrow behind its corner.
    lip = np.interp(k, [5, 6, 7, 8], [STATIONS[LIP] + BENT[LIP][n] for n in (5, 6, 7, 8)])
    front = np.abs(d - lip) + 9 * (k < 5)
    slit = np.where((d > STATIONS[LIP] + BENT[LIP][5] * (k < 5)) & (d > lip) & (d < STATIONS[HINGE]), np.abs(k - 5) * 0.022, 9)
    shut = np.minimum(front, slit)
    colour = mix(colour, (184, 190, 204), 0.50 * step(0.0050, 0.0022, shut))
    colour = mix(colour, (58, 54, 70), 0.88 * step(0.0020, 0.0010, shut))
    furrow, _ = paintkit.polyline_distance(d, k * 0.022, [(0.146, 0.110), (0.1505, 0.112), (0.154, 0.117)])
    colour *= (1 - 0.30 * step(0.0024, 0.0008, furrow))[..., None]

    # Five small gill slits, the last two above the base of the pectoral fin.
    for i, at in enumerate(GILLS):
        base, height = (0.0420, 0.0410, 0.0415, 0.0440, 0.0480)[i], (0.0270, 0.0300, 0.0310, 0.0285, 0.0230)[i]
        rise = (y - base) / height
        lean = (-0.0015, -0.0005, 0.0010, 0.0030, 0.0055)[i]
        curve = at + lean * np.clip(rise, 0, 1) + 0.0024 * np.clip(rise, 0, 1) * (1 - np.clip(rise, 0, 1))
        inside = (rise > 0) & (rise < 1)
        ends = np.sin(np.pi * np.clip(rise, 0, 1)) ** 0.5
        colour = mix(colour, PALE, 0.45 * inside * (d < curve - 0.0008) * (d > curve - 0.0036 * ends))
        colour = mix(colour, (40, 46, 74), 0.85 * inside * step(0.0016, 0.0008, np.abs(d - curve - 0.0002) / np.maximum(ends, 0.35)))
        colour *= (1 - 0.14 * inside * (d > curve + 0.0010) * (d < curve + 0.0038))[..., None]

    # Soft shadow at the foot of the fins.
    pectoral = np.hypot((d - 0.274) / 0.042, (y - 0.0400) / 0.0080)
    pelvic = np.hypot((d - 0.546) / 0.030, (y - 0.0430) / 0.0060)
    colour *= (1 - 0.20 * step(1.3, 0.6, pectoral) * (k > 3))[..., None]
    colour *= (1 - 0.18 * step(1.3, 0.6, pelvic) * (k > 3))[..., None]
    on_back = np.maximum(np.interp(d, [0.380, 0.410, 0.455, 0.480], [0, 1, 1, 0]), np.interp(d, [0.645, 0.662, 0.686, 0.700], [0, 1, 1, 0]))
    colour *= (1 - 0.16 * step(0.75, 0.10, round_) * on_back)[..., None]
    # The weak keel of the stalk: a pale edge over a shadow. The pit before the tail fin is a dark crescent.
    keel = np.interp(d, [0.69, 0.73, 0.775, 0.80], [0, 1, 1, 0])
    colour *= (1 + 0.12 * keel * step(0.45, 0.10, np.abs(k - 3.8)) - 0.14 * keel * step(0.5, 0.15, np.abs(k - 4.6)))[..., None]
    colour *= (1 - 0.30 * step(0.0045, 0.0014, np.abs(d - 0.768)) * step(0.34, 0.16, low))[..., None]
    # In the tail fin the flesh takes the colours of the fin.
    return mix(colour, tail_colour(d, y), step(0.785, 0.825, d))


def paint_eye(attrs):
    """A large round eye, nearly all of it dark pupil, in a narrow iris and a thin white rim."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.1, 0.8], [(120, 126, 142), (92, 98, 118), (62, 68, 92)])
    colour = np.where((rim < 0.70)[..., None], (14, 16, 26), colour)
    colour = mix(colour, (236, 242, 250), 0.92 * (np.maximum(np.abs(a + 0.26), np.abs(b - 0.32)) < 0.14))
    colour = np.where((rim > 0.86)[..., None], (34, 40, 62), colour)
    return np.where((rim > 1.00)[..., None], (212, 222, 236), colour)


def tail_colour(d, y):
    """Blue like the back above, lighter along the root and on the lower lobe, with a dusky rear edge and tip."""
    rear, _ = paintkit.polyline_distance(d, y, TAIL_EDGE[6:18])
    edge, _ = paintkit.polyline_distance(d, y, TAIL_EDGE)
    height = y - np.interp(d, [0.79, 0.835, 0.885, 0.945, 1.0], [0.065, 0.088, 0.115, 0.146, 0.176])  # above the root of the upper lobe
    colour = ramp(height, [-0.105, -0.060, -0.025, 0.0, 0.020], [(112, 158, 218), (140, 184, 232), (98, 154, 226), (64, 122, 208), (42, 84, 162)])
    colour = mix(colour, (27, 54, 116), 0.50 * step(0.012, 0.003, edge) * (height > 0.004))
    colour = hide(colour, d * LENGTH, y * LENGTH, 71)
    breadth = 0.0055 + 0.004 * (noise(d * LENGTH * 0.8, y * LENGTH * 0.8, 73) - 0.5)
    dark = np.maximum(0.75 * step(breadth + 0.005, breadth - 0.002, rear), 0.55 * step(0.960, 0.990, d))
    return mix(colour, DUSK, np.maximum(dark, 0.55 * step(-0.012, -0.034, y)))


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
        # Blue as the back, a little lighter in the middle, with a thin dusky rear edge and tip.
        height = (q - points["F"][1]) / (points["E4"][1] - points["F"][1])
        colour = ramp(height, [0.0, 0.30, 0.75, 1.0], [(34, 70, 142), (54, 104, 186), (62, 118, 200), (48, 90, 162)])
        colour = mix(colour, (27, 52, 108), 0.45 * step(0.009, 0.002, rear_from("F", "E1", "E2", "E3")))
        colour = mix(colour, DUSK, 0.65 * step(0.0060, 0.0015, rear_from("E3", "E4", "E5", "E6", "E7") + ragged * 0.3))
        return hide(colour, a, b, 61)
    if name == "dorsal_2":
        colour = np.broadcast_to(np.array((48, 94, 174), float), (*p.shape, 3))
        dark = step(0.0070, 0.0020, rear_from("E2", "E3", "E4", "E5", "E6") + ragged * 0.4)
        return hide(mix(colour, DUSK, 0.70 * dark), a, b, 67)
    if name == "anal":
        colour = np.broadcast_to(np.array((222, 231, 243), float), (*p.shape, 3))
        dark = np.maximum(step(0.021, 0.008, tip_from("E3") + ragged), step(0.0065, 0.0025, rear_from("E3", "E4", "E5", "E6") + ragged * 0.4))
        return hide(mix(colour, (58, 70, 112), 0.85 * dark), a, b, 69)
    under = name.endswith("_under")
    outwards = np.clip(p / points["E3" if "pelvic" in name else "E6"][0], 0, 1)
    if "pectoral" in name:
        colour = ramp(outwards, [0.0, 0.5, 0.9], [(248, 250, 252), (232, 239, 248), (206, 218, 236)] if under else [(31, 66, 138), (40, 82, 158), (32, 64, 128)])
        dark = step(0.060, 0.016, tip_from("E6") + ragged)
        dark = np.maximum(dark * (0.75 if under else 0.80), 0.50 * step(0.008, 0.002, rear_from("E7", "E8", "E9", "E10", "E11") + ragged * 0.5))
        if not under:  # the front edge is darker, the hind edge pales towards the free inner corner
            colour = mix(colour, (24, 46, 98), 0.50 * step(0.012, 0.003, rear_from("B0", "E1", "E2", "E3", "E4")))
            colour = mix(colour, (92, 146, 214), 0.45 * step(0.012, 0.003, rear_from("E11", "E12", "E13", "E14")))
        else:
            colour = mix(colour, (120, 150, 204), 0.55 * step(0.0045, 0.0015, rear_from("B0", "E1", "E2", "E3")))
        # the rays inside show as faint streaks towards the edge
        fan = np.sin(np.arctan2(q + 0.010, p + 0.050) * 58)
        colour = colour * (1 + 0.022 * fan * step(0.02, 0.06, p))[..., None]
    else:
        colour = ramp(outwards, [0.0, 1.0], [(246, 249, 252), (232, 239, 247)] if under else [(62, 112, 188), (42, 84, 158)])
        dark = 0.6 * np.maximum(step(0.016, 0.006, tip_from("E3") + ragged), 0.75 * step(0.0060, 0.0020, rear_from("E4", "E5", "E6") + ragged * 0.5))
    return hide(mix(colour, DUSK, dark), a, b, 79 if "pectoral" in name else 83)


def paint_mouth(attrs):
    """Pale flesh, pinker behind the lip and dark in the throat; the upper half of the picture is the palate."""
    s, row = attrs[..., 0], attrs[..., 1] % 38
    colour = ramp(row, [0, 2, 9, 20, 32, 38], [(196, 178, 172), (202, 170, 163), (188, 144, 138), (138, 92, 91), (66, 42, 46), (34, 24, 28)])
    fold = np.sin(row * 1.1 + 0.8 * noise(s * 0.2, row * 0.2, 97))
    return colour * (1 + 0.05 * fold)[..., None]


def paint_teeth(attrs):
    """Slim pointed blades, three texels wide at the foot and one at the tip."""
    s, row = attrs[..., 0], attrs[..., 1]
    upper = row < 8
    spike = np.abs(s % 4 - 1.5)  # 0 in the middle of a tooth, 2 between two
    solid = spike < np.where(row % 10 < 2, 9, np.where(row % 10 < 4, 1.3, 0.7))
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
BODY_PIVOT = 0.33
GAPE = 32
# A sinuous swimmer: the whole rear half takes part in the wave.
SINUOUS = ([0, 0.20, 0.33, 0.475, 0.70, 0.79, 1.0], [0.020, 0.010, 0.011, 0.026, 0.068, 0.088, 0.142])


def undulate(clip, amplitude, wave, share=1.0, pitch=None):
    """A wave travels down the body: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the sideways swing at places along the length, in shares of it, `wave` the wavelength.
    `pitch` adds degrees of tilt to single bones."""
    pitch = pitch or {}

    def swing(d, phase):
        return share * np.interp(d, *amplitude) * np.sin(2 * np.pi * (phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        return -np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(SPINE):
        carrier = {0: 1, 1: None}.get(index, index - 1)  # the bone it hangs on: head and rear both on the body
        clip.rotate(bone, lambda phase, i=index, c=carrier, name=bone: (
            pitch.get(name, 0), heading(i, phase) - (0 if c is None else heading(c, phase)), 0))
    # animated positions count X the other way round
    clip.track("root", "position", lambda phase: (-LENGTH * np.interp(BODY_PIVOT, JOINTS[:2], [swing(JOINTS[0], phase), swing(JOINTS[1], phase)]), 0.0, 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))

    # The pectoral fins carry it like the wings of a glider and hardly move.
    idle = animkit.Clip(3.6, 40)
    undulate(idle, SINUOUS, 1.15, 0.55)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.5 * sine(phase, 1, 60), 0, s * (1.0 + 2.0 * sine(phase, 1, 20))))
    idle.rotate("jaw", lambda phase: (1.0 + 1.0 * sine(phase, 1, 30), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(2.0, 36)
    undulate(swim, SINUOUS, 1.1)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 2, s * 1.5 * sine(phase, 1, 90 - 90 * s)))
    clips["swim"] = swim

    dart = animkit.Clip(0.333, 20)
    undulate(dart, ([0, 0.20, 0.33, 0.475, 0.70, 0.79, 1.0], [0.032, 0.015, 0.016, 0.036, 0.084, 0.108, 0.170]), 1.1)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 30, -sign * 10))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 12, 0))
    clips["dart"] = dart

    # Before a bite: the pectoral fins held down, the back slightly arched, the mouth a little open, and a slow,
    # exaggerated swinging from side to side.
    threat = animkit.Clip(3.0, 48)
    undulate(threat, ([0, 0.20, 0.33, 0.475, 0.70, 0.79, 1.0], [0.075, 0.026, 0.018, 0.042, 0.092, 0.112, 0.165]), 1.2,
             pitch={"body": -3, "head": -9, "rear": -8, "tail": -4, "caudal_fin": 5})
    threat.rotate("root", lambda phase: (1.0 * sine(phase, 2, 40), 5 * sine(phase, 1, 60), 9 * sine(phase, 1, 20)))
    for side, sign in both:
        threat.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 10, -s * (38 + 3 * sine(phase, 2, 30))))
        threat.hold(f"pelvic_{side}", "rotation", (0, 0, -sign * 12))
    threat.rotate("jaw", lambda phase: (9 + 2 * sine(phase, 1, 0), 0, 0))
    clips["threat"] = threat

    # Out of the water, on its left side: heavy beats that lift the tail and let it fall, then a short pause.
    flop = animkit.Clip(2.8, 56)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.30) + 0.12 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.62 + 1.0 * max(0.0, -curl(phase)), 0))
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
    skin = [face for face in model.faces() if face.island == "skin" and not face.mirrored]
    split = FRONT + 0.5  # the skin lies there in two pieces, which must not touch either
    halves = [paintkit.coverage([face for face in skin if (np.mean([a[4] for a in face.attrs]) > split) == hind], WIDTH, HEIGHT) for hind in (False, True)]
    assert (sum(halves) <= 1).all(), "the two pieces of the skin overlap"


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
