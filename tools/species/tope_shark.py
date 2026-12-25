"""Tope or school shark (Galeorhinus galeus): model, texture and animations.

    python tools/species/tope_shark.py            writes the three asset files
    python tools/species/tope_shark.py --layout   writes a texture that shows the layout instead

An adult of 150 cm total length at real size: 16 units to the block, so 24 units from the snout to the tip
of the upper tail lobe. Proportions are shares of that length, `d` behind the tip of the snout and `y` above
the ground, measured on photographs of living and landed animals from the side, breadths on photographs from above.
The mark of the species is its tail: the end lobe behind the deep notch is half as long as the whole upper lobe.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "tope_shark"
WIDTH, HEIGHT = 512, 256
DENSITY = 22  # texels per unit
MOUTH_DENSITY = 22
EYE_DENSITY = 36
LENGTH = 24.0


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0600, 0.0530, 0.0065),
    (0.006, 0.0635, 0.0495, 0.0140),
    (0.022, 0.0695, 0.0440, 0.0230),
    (0.044, 0.0765, 0.0385, 0.0315),
    (0.060, 0.0815, 0.0350, 0.0362),
    (0.068, 0.0840, 0.0255, 0.0380),
    (0.102, 0.0935, 0.0175, 0.0435),
    (0.150, 0.1050, 0.0130, 0.0480),
    (0.200, 0.1165, 0.0100, 0.0520),
    (0.260, 0.1265, 0.0088, 0.0550),
    (0.330, 0.1320, 0.0085, 0.0560),
    (0.400, 0.1310, 0.0100, 0.0535),
    (0.465, 0.1260, 0.0165, 0.0475),
    (0.550, 0.1175, 0.0290, 0.0375),
    (0.630, 0.1095, 0.0400, 0.0280),
    (0.700, 0.1025, 0.0465, 0.0205),
    (0.745, 0.0985, 0.0510, 0.0165),
    (0.800, 0.1010, 0.0570, 0.0120),
    (0.820, 0.1105, 0.0690, 0.0092),
    (0.845, 0.1240, 0.0880, 0.0060),
    (0.885, 0.1500, 0.1260, 0.0030),
    (0.905, 0.1630, 0.1500, 0.0008),
])
JOINTS = (0.200, 0.465, 0.745, 0.800)  # head | body | rear | tail | tail fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The long snout is flat, its edge low and rounded.
SNOUT_SHAPE = [(0.42, 0.050), (0.77, 0.190), (0.97, 0.42), (1.00, 0.64), (0.86, 0.83), (0.60, 0.945), (0.30, 0.990)]
HEAD_SHAPE = [(0.41, 0.035), (0.76, 0.150), (0.955, 0.33), (1.00, 0.64), (0.88, 0.81), (0.62, 0.935), (0.32, 0.988)]
BODY_SHAPE = [(0.36, 0.030), (0.70, 0.150), (0.93, 0.33), (1.00, 0.54), (0.92, 0.735), (0.69, 0.895), (0.36, 0.978)]
REAR_SHAPE = [(0.37, 0.040), (0.70, 0.165), (0.91, 0.34), (1.00, 0.52), (0.89, 0.70), (0.68, 0.860), (0.36, 0.970)]
FIN_SHAPE = [(0.30, 0.080), (0.60, 0.220), (0.86, 0.37), (1.00, 0.52), (0.86, 0.67), (0.56, 0.81), (0.26, 0.930)]
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk, stalk and tail fin."""
    stops = [0.022, 0.066, 0.110, 0.260, 0.465, 0.640, 0.800, 0.845]
    shapes = np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, REAR_SHAPE, REAR_SHAPE, FIN_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


STATIONS = np.array(OUTLINE.at)
NECK, FRONT, REAR, TAIL = (int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS)
# The mouth, a crescent far below the snout: its front runs along the ring LIP, whose points lie the further back the
# nearer they are to the corner; from there a slit along the line of points CORNER reaches the ring HINGE.
LIP, HINGE, CORNER = 4, 6, 5
BENT = {LIP - 1: (0, 0, 0, 0, 0.001, 0.005, 0.002, 0, 0), LIP: (0, 0, 0, 0, 0.003, 0.0180, 0.0080, 0.0018, 0), LIP + 1: (0, 0, 0, 0, 0.001, 0.0190, 0.0070, 0.0015, 0)}
# Heights of the line of the mouth, which rises gently from its front to its corner.
MOUTH_LINE = {(LIP, 7): 0.0358, (LIP, 6): 0.0368, (LIP, 5): 0.0390, (LIP + 1, 5): 0.0400, (HINGE, 5): 0.0405}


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
                ring[k, 0] *= 1.03
    return ring * LENGTH - (0, 0, LENGTH / 2)


# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along the
# flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH

EYE = dict(d=0.0850, y=0.0610, long=0.0118, high=0.0070)  # half axes of a large almond
EYE_RIM = 1.25

LAYOUT = {"skin": (3, 2), "caudal": (386, 108), "dorsal_1": (4, 110), "dorsal_2": (4, 160), "anal": (4, 184), "eye": (50, 160),
          "pectoral": (76, 110), "pectoral_under": (159, 110), "pelvic": (242, 110), "pelvic_under": (278, 110), "mouth": (314, 110), "teeth": (346, 110)}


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



TAIL_ROOT, TAIL_RISE, TAIL_REACH = (0.805, 0.0960), 36.0, 0.241


def on_tail(u, v):
    """A place on the tail fin: `u` along its upper edge from root to tip, `v` square to it, downwards and back."""
    c, s = np.cos(np.radians(TAIL_RISE)), np.sin(np.radians(TAIL_RISE))
    return TAIL_ROOT[0] + TAIL_REACH * (u * c + v * s), TAIL_ROOT[1] + TAIL_REACH * (u * s - v * c)


def fins():
    sink = 0.008
    back = lambda d, h: (d, float(top(d)) - sink, h)
    over = lambda *points: [(d, float(top(d)) + height) for d, height in points]
    belly = lambda d, h: (d, float(bot(d)) + sink, h)
    under = lambda *points: [(d, float(bot(d)) - depth) for d, depth in points]
    # It begins just behind the pectorals: a triangle of medium size with a rounded tip and a hollow rear edge.
    dorsal_1 = {"F": back(0.322, 0.0), "M": back(0.368, 0.0045), "R": back(0.410, 0.0018), "T": (0.3840, float(top(0.384)) + 0.040, 0.0016),
                **edge_points(over((0.346, 0.0230), (0.368, 0.0490), (0.385, 0.0655), (0.394, 0.0690), (0.4015, 0.0640), (0.4080, 0.0380), (0.4160, 0.0170), (0.4250, 0.0080), (0.4430, 0.0040), (0.4340, 0.0012)))}
    # The second one is no larger than the anal fin right below it.
    dorsal_2 = {"F": back(0.684, 0.0), "M": back(0.704, 0.0020), "R": back(0.727, 0.0008),
                **edge_points(over((0.700, 0.0125), (0.715, 0.0225), (0.7245, 0.0238), (0.7290, 0.0120), (0.7370, 0.0058), (0.7560, 0.0036), (0.7460, 0.0012)))}
    anal = {"F": belly(0.690, 0.0), "M": belly(0.708, 0.0020), "R": belly(0.730, 0.0008),
            **edge_points(under((0.704, 0.0115), (0.719, 0.0205), (0.7295, 0.0215), (0.7315, 0.0110), (0.7390, 0.0055), (0.7560, 0.0038), (0.7470, 0.0012)))}
    middle = lambda d: (d, float(top(d) + bot(d)) / 2, 0.0)
    caudal = {"A0": middle(0.802), "A1": middle(0.855), "A2": (*on_tail(0.56, 0.095), 0.0)}
    edge = [(0.777, 0.0930), *(on_tail(u, v) for u, v in [
        (0.10, -0.012), (0.33, -0.018), (0.56, -0.016), (0.80, -0.010), (1.00, 0.0),
        # rear edge of the end lobe, its free corner and the notch
        (0.965, 0.055), (0.860, 0.165), (0.735, 0.275), (0.640, 0.345), (0.590, 0.330), (0.528, 0.200),
        # down along the hollow rear edge to the lower lobe
        (0.400, 0.205), (0.275, 0.245), (0.170, 0.320), (0.095, 0.440), (0.050, 0.485), (0.000, 0.465), (-0.060, 0.320)])]
    edge.append((0.776, 0.0590))
    caudal.update(edge_points(edge))
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.020, 0.004, 0.0), "B1": (-0.020, -0.020, 0.0040), "B2": (-0.020, -0.050, 0.0024), "M": (0.049, -0.045, 0.0022), "T": (0.105, -0.0750, 0.0011),
                **edge_points([(0.044, -0.0095), (0.088, -0.0355), (0.117, -0.0610), (0.1275, -0.0790), (0.1250, -0.0890), (0.1140, -0.0920), (0.079, -0.0800), (0.045, -0.0740),
                               (0.023, -0.0800), (0.009, -0.0780), (0.000, -0.0600)])}
    pelvic = {"B0": (-0.012, 0.002, 0.0), "B1": (-0.012, -0.018, 0.0022), "B2": (-0.012, -0.038, 0.0014), "M": (0.016, -0.028, 0.0013),
              **edge_points([(0.018, -0.0110), (0.036, -0.0270), (0.041, -0.0370), (0.036, -0.0420), (0.018, -0.0440), (0.008, -0.0580), (0.001, -0.0550)])}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 M", "M E1 E2 T", "T E2 E3 E4", "T E4 E5 E6", "M T E6 E7", "M E7 R", "R E7 E8", "R E8 E9 E10"], ["F E2 E6 R", "E2 E4 E5 E6", "R E6 E8 E9"], "F E1 E2 E3 E4 E5 E6 E7 E8 E9 E10"),
        "dorsal_2": Wedge(dorsal_2, ["F E1 M", "M E1 E2 E3", "M E3 E4 R", "R E4 E5", "R E5 E6 E7"], ["F E2 E3 R", "R E3 E5 E6"], "F E1 E2 E3 E4 E5 E6 E7"),
        "anal": Wedge(anal, ["F E1 M", "M E1 E2 E3", "M E3 E4 R", "R E4 E5", "R E5 E6 E7"], ["F E2 E3 R", "R E3 E5 E6"], "F E1 E2 E3 E4 E5 E6 E7"),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3", "A1 E3 E4 A2", "A2 E4 E5 E8", "E5 E6 E7 E8", "A2 E8 E9", "A2 E9 E10 E11", "A2 E11 E12", "A1 A2 E12 E13", "A1 E13 E14", "A0 A1 E14 E19",
                                 "E14 E15 E19", "E15 E16 E18 E19", "E16 E17 E18", "A0 E19 E20"],
                        ["A0 E1 E3 E14", "E3 E4 E12 E14", "E4 E6 E8 E12", "E8 E10 E12", "A0 E14 E19 E20", "E14 E16 E18 E19"], " ".join(f"E{i}" for i in range(1, 21))),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "M E1 E2", "M E2 E3 T", "T E3 E4 E5", "T E5 E6 E7", "M T E7", "B1 M E8 B2", "M E7 E8", "B2 E8 E9 E10", "B2 E10 E11"],
                          ["B0 E2 E7 B2", "E2 E4 E6 E7", "B2 E7 E8 E9"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11", droop=0.35),
        "pelvic": Wedge(pelvic, ["B0 E1 M B1", "M E1 E2 E3", "M E3 E4 E5", "B1 M E5 B2", "B2 E5 E6 E7"], ["B0 E2 E4 B2", "B2 E4 E6"], "B0 E1 E2 E3 E4 E5 E6 E7"),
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


PECTORAL = paired(0.215, 0.0460, 0.0380, 25.0, 7.0)
PELVIC = paired(0.520, 0.0290, 0.0420, 42.0, -6.0)


def eye_frame():
    """Centre of the right eye on its face of the head, that face's normal, and the directions along and up in it."""
    a, b = section(LIP + 1), section(HINGE)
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
    roof_y = float(lip[-1][1]) + 0.12
    # rows of points from the lip into the mouth, each with its row on the texture
    roof = [np.array([p[0] * 0.82, roof_y, p[2] + 0.16]) for p in lip]
    roof_back = [np.array([p[0] * 0.80, roof_y - 0.03, z(0.101)]) for p in hinge]
    floor = [np.array([p[0] * 0.84, p[1] + rise, p[2] + 0.15]) for p, rise in zip(lip, (0.09, 0.09, 0.10, 0.05))]
    floor_back = [np.array([p[0] * 0.84, p[1] + rise, z(0.100)]) for p, rise in zip(hinge, (0.38, 0.36, 0.26, 0.03))]
    middle = rings[LIP + 1][CORNER]

    def uv(j, row, below):
        return px + 0.5 + float(np.interp(j, range(len(way)), way)) * MOUTH_DENSITY, py + (24 if below else 0) + row
    for side in (1, -1):
        flip = np.array([side, 1, 1])

        def add(mesh, points, uvs, below, **more):
            facing = (0, 1, 0) if below else (0, -1, 0)
            mesh.add([p * flip for p in points], uvs, outward=facing, island="mouth", attrs=[(u - px, v - py) for u, v in uvs], mirrored=side < 0, **more)
        for mesh, near, far, below in ((head, roof, roof_back, False), (jaw, floor, floor_back, True)):
            for a in range(3):
                add(mesh, [lip[a], lip[a + 1], near[a + 1], near[a]], [uv(a, 0, below), uv(a + 1, 0, below), uv(a + 1, 6, below), uv(a, 6, below)], below)
                add(mesh, [near[a], near[a + 1], far[a + 1], far[a]], [uv(a, 6, below), uv(a + 1, 6, below), uv(a + 1, 20, below), uv(a, 20, below)], below)
            for points in ([lip[3], middle, far[3], near[3]], [middle, hinge[3], far[3]]):  # beside the slit
                mesh.add([p * flip for p in points], [uv(2 + n / 4, 4 + 4 * n, below) for n in range(len(points))], outward=(0, 1 if below else -1, 0), island="mouth", mirrored=True)
        side_x, deep = hinge[3][0] * 0.86, float(rings[HINGE][-1, 1])
        throat = [(0, roof_y + 0.05, z(0.1005)), (side_x, roof_y + 0.05, z(0.1005)), (side_x * 0.80, deep + 0.25, z(0.1005)), (0, deep + 0.07, z(0.1005))]
        head.add([np.asarray(p) * flip for p in throat], [uv(j, r, False) for j, r in ((0, 20), (2, 20), (2, 22), (0, 22))], outward=(0, 0, -1), island="mouth", mirrored=True)
        # Upper teeth hang behind the lip, lower ones stand on theirs; both lie hidden while the mouth is shut.
        for mesh, base, tip, row in ((head, (0.97, 0.15, 0.06), (0.95, -0.02, 0.08), 0), (jaw, (0.97, 0.00, 0.03), (0.94, 0.12, 0.10), 6)):
            for a in range(3):
                quad = [(lip[a], base), (lip[a + 1], base), (lip[a + 1], tip), (lip[a], tip)]
                points = [np.array([p[0] * s, p[1] + rise, p[2] + deep]) * flip for p, (s, rise, deep) in quad]
                if a == 2 and mesh is head:  # shorter towards the corner, where the lip would not hide them
                    points[2][1] += 0.06
                places = [(tx + 0.5 + way[a + m] * MOUTH_DENSITY, ty + row + r) for m, r in ((0, 0), (1, 0), (1, 4), (0, 4))]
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

    loft = Loft(rings, DENSITY, anchor=WIDEST)
    for flat, ring, way, d in zip(loft.flat, rings, WAY, STATIONS):
        flat[:, 0] = (way + ring[:, 2] - z(d)) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    joints = (0, NECK, FRONT, REAR, TAIL)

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
    outer, inner = [eye_point(1.0, a, -0.03) for a in angles], [eye_point(0.68, a, 0.07) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            head.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"head": (0, NECK), "body": (NECK, FRONT), "rear": (FRONT, REAR), "tail": (REAR, TAIL), "caudal_fin": (TAIL, len(rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0062)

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

# An even bronze grey above, white below. A flank that faces east or west is drawn at half its brightness, so the
# flank is painted lighter than the back, as the photographs show it.
RIDGE, BACK, FLANK, LOW = (97, 87, 79), (126, 113, 102), (166, 151, 137), (188, 175, 162)
WHITE, BELLY, DUSK, PALE = (233, 231, 227), (246, 245, 242), (72, 64, 60), (206, 199, 190)
GILLS = (0.1620, 0.1735, 0.1845, 0.1950, 0.2045)


def hide(colour, a, b, seed, strength=1.0):
    """The skin looks smooth from a distance: only a soft cloudiness and the finest grain. `a`, `b` in units."""
    cloud = 0.6 * noise(a * 0.55, b * 0.8, seed) + 0.4 * noise(a * 1.6, b * 1.9, seed + 1)
    grain = paintkit.cell_random(np.floor(a * DENSITY / 2), np.floor(b * DENSITY / 2), seed + 2)
    return colour * (1 + strength * (0.10 * (cloud - 0.5) + 0.032 * (grain - 0.5)))[..., None]


def border(d):
    """How far below the back, as a share of the depth, the grey gives way to the white, and how softly."""
    at = [0.000, 0.03, 0.06, 0.085, 0.11, 0.15, 0.20, 0.26, 0.33, 0.40, 0.475, 0.55, 0.62, 0.70, 0.76, 0.84]
    return (np.interp(d, at, [0.66, 0.66, 0.66, 0.64, 0.60, 0.62, 0.66, 0.68, 0.68, 0.67, 0.65, 0.63, 0.62, 0.62, 0.66, 0.80]),
            np.interp(d, at, [0.07, 0.07, 0.065, 0.06, 0.07, 0.08, 0.09, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.11, 0.13, 0.20]))


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    round_ = t * np.interp(d, STATIONS, girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)
    low = (top(d) - y) / (top(d) - bot(d))  # 0 on the back, 1 on the belly

    # `shade` is 0 on the ridge of the back and 1 where the white begins, so all stages follow the border.
    line, soft = border(d)
    waver = 0.035 * (noise(along * 0.8, 0 * along, 5) - 0.5) + 0.045 * (noise(along * 0.8 + 4, round_ * 1.1, 6) - 0.5)
    shade = (low - waver) / line
    colour = ramp(shade, [0.0, 0.14, 0.45, 0.80, 1.05], [RIDGE, (105, 94, 85), BACK, FLANK, LOW])
    # A faint bronze gleam along the middle of the trunk, as every living one shows it.
    gleam = np.cos(np.pi / 2 * np.clip(np.abs(shade - 0.70) / 0.22, 0, 1)) ** 2 * np.interp(d, [0.18, 0.32, 0.55, 0.72, 0.78], [0, 1, 1, 0.6, 0])
    colour = mix(colour, (204, 187, 167), 0.42 * gleam * (0.7 + 0.6 * noise(along * 0.6, round_ * 1.2, 21)))
    pale = step(-1, 1, (low - line - waver) / soft)
    pale = pale * pale * (3 - 2 * pale) * step(0.0004, 0.0040, d)
    white = ramp(low, [0.35, 0.60, 0.85, 1.0], [(218, 214, 208), WHITE, BELLY, (248, 247, 245)])
    colour = hide(mix(colour, white, pale), along, round_, 11)

    # The snout is translucent at its edges: there it is lighter and warmer, with the dark of the skull between.
    glassy = step(0.056, 0.022, d) * step(0.20, 0.55, low) * (1 - pale)
    glassy = np.maximum(glassy, 0.85 * step(0.018, 0.004, d) * (1 - pale))
    colour = mix(colour, (186, 164, 148), 0.62 * glassy)
    # The flat end of the snout faces the light, so it is painted duller.
    colour = colour * (1 - 0.20 * step(0.0016, 0.0004, d))[..., None]

    # Socket of the eye: a soft shade round the pale lid.
    lid = np.hypot((d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"])
    colour = mix(colour, (84, 74, 68), 0.45 * step(1.85, 1.25, lid))
    # The small spiracle behind the eye.
    colour = mix(colour, (60, 52, 48), 0.75 * step(0.0021, 0.0010, np.hypot(d - 0.1065, (y - 0.0625) * 1.2)))

    # Nostrils: a short slanting slit low on each side of the snout, nearer to the mouth than to its tip.
    nostril, _ = paintkit.polyline_distance(d, y, [(0.0420, 0.0500), (0.0450, 0.0465), (0.0490, 0.0445)])
    colour = mix(colour, (222, 212, 202), 0.55 * step(0.0042, 0.0026, nostril))
    colour = mix(colour, (58, 48, 46), 0.88 * step(0.0020, 0.0010, nostril))

    # Mouth: the dark line of the lips where the jaw parts from the head, and the furrow at its corner.
    lip = np.interp(k, [5, 6, 7, 8], [STATIONS[LIP] + BENT[LIP][n] for n in (5, 6, 7, 8)])
    front = np.abs(d - lip) + 9 * (k < 5)
    slit = np.where((d > STATIONS[LIP] + BENT[LIP][5] * (k < 5)) & (d > lip) & (d < STATIONS[HINGE]), np.abs(k - 5) * 0.022, 9)
    shut = np.minimum(front, slit)
    colour = mix(colour, (196, 180, 170), 0.50 * step(0.0056, 0.0026, shut))
    colour = mix(colour, (74, 58, 56), 0.88 * step(0.0024, 0.0013, shut))
    furrow, _ = paintkit.polyline_distance(d, k * 0.022, [(0.102, 0.110), (0.1055, 0.112), (0.108, 0.118)])
    colour *= (1 - 0.30 * step(0.0030, 0.0010, furrow))[..., None]

    # Five short gill slits, the last above the base of the pectoral fin.
    for i, at in enumerate(GILLS):
        base, height = (0.0400, 0.0390, 0.0395, 0.0410, 0.0445)[i], (0.0240, 0.0265, 0.0270, 0.0250, 0.0195)[i]
        rise = (y - base) / height
        lean = (-0.0010, 0.0000, 0.0015, 0.0030, 0.0045)[i]
        curve = at + lean * np.clip(rise, 0, 1)
        inside = (rise > 0) & (rise < 1)
        ends = np.sin(np.pi * np.clip(rise, 0, 1)) ** 0.5
        colour = mix(colour, PALE, 0.40 * inside * (d < curve - 0.0012) * (d > curve - 0.0046 * ends))
        colour = mix(colour, (76, 63, 57), 0.74 * inside * step(0.0024, 0.0012, np.abs(d - curve - 0.0002) / np.maximum(ends, 0.35)))
        colour *= (1 - 0.12 * inside * (d > curve + 0.0014) * (d < curve + 0.0046))[..., None]

    # Soft shadow at the foot of the fins.
    pectoral = np.hypot((d - 0.241) / 0.038, (y - 0.0380) / 0.0085)
    pelvic = np.hypot((d - 0.540) / 0.028, (y - 0.0430) / 0.0060)
    colour *= (1 - 0.20 * step(1.3, 0.6, pectoral) * (k > 3))[..., None]
    colour *= (1 - 0.16 * step(1.3, 0.6, pelvic) * (k > 3))[..., None]
    on_back = np.maximum(np.interp(d, [0.318, 0.345, 0.405, 0.430], [0, 1, 1, 0]), np.interp(d, [0.680, 0.697, 0.722, 0.738], [0, 1, 1, 0]))
    colour *= (1 - 0.14 * step(0.50, 0.08, round_) * on_back)[..., None]
    # In the tail fin the flesh takes the colours of the fin.
    return mix(colour, tail_colour(d, y), step(0.790, 0.835, d))


def paint_eye(attrs):
    """A large almond: a greenish iris round a wide dark pupil, in a thin pale lid."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.maximum(np.hypot(a, b), 0.50 * a * a + np.abs(b) * 1.02)  # pointed at both ends
    colour = ramp(b, [-0.8, 0.1, 0.8], [(162, 162, 134), (134, 136, 110), (92, 93, 78)])
    colour = np.where((np.hypot(a / 0.52, b / 0.72) < 1)[..., None], (18, 19, 22), colour)
    colour = mix(colour, (238, 242, 240), 0.92 * (np.maximum(np.abs(a + 0.17) * EYE["long"] / EYE["high"], np.abs(b - 0.36)) < 0.22))
    colour = np.where((rim > 0.94)[..., None], (62, 54, 50), colour)
    return np.where((rim > 1.08)[..., None], (134, 121, 110), colour)


def tail_colour(d, y):
    """Grey like the back, paler on the lower lobe, with a dusky end lobe and thin pale rear edges."""
    edge, _ = paintkit.polyline_distance(d, y, TAIL_EDGE)
    rear, _ = paintkit.polyline_distance(d, y, TAIL_EDGE[11:18])
    hind, _ = paintkit.polyline_distance(d, y, TAIL_EDGE[5:10])
    across = np.array([d - TAIL_ROOT[0], y - TAIL_ROOT[1]]) / TAIL_REACH
    c, s = np.cos(np.radians(TAIL_RISE)), np.sin(np.radians(TAIL_RISE))
    u, v = across[0] * c + across[1] * s, across[0] * s - across[1] * c
    colour = ramp(v, [-0.02, 0.06, 0.16, 0.30, 0.50], [(120, 108, 98), (146, 132, 120), (168, 153, 140), (174, 159, 146), (164, 149, 136)])
    colour = mix(colour, (120, 107, 98), 0.55 * step(0.50, 0.66, u))
    # the soft fold in which the end lobe joins the flesh
    colour = colour * (1 - 0.12 * step(0.035, 0.010, np.abs(u - 0.535 + 0.25 * (v - 0.2))) * step(0.05, 0.12, v))[..., None]
    rays = np.sin((u * 0.75 + v) * 62)
    colour = colour * (1 + 0.022 * rays * step(0.08, 0.16, v))[..., None]
    colour = hide(colour, d * LENGTH, y * LENGTH, 71)
    colour = mix(colour, DUSK, 0.40 * step(0.0075, 0.0020, hind))
    colour = mix(colour, DUSK, 0.30 * step(0.006, 0.0015, edge) * (v < 0.05))
    return mix(colour, (212, 203, 192), 0.55 * step(0.0048, 0.0018, rear))


TAIL_EDGE = [tuple(point / LENGTH) for point in fins()["caudal"].outline]


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    if name == "caudal":
        return tail_colour(p, q)
    a, b = p * LENGTH, q * LENGTH
    points = {key: point[:2] / LENGTH for key, point in part.points.items()}
    rear_from = lambda *names: paintkit.polyline_distance(p, q, [points[n] for n in names])[0]
    ragged = 0.004 * (noise(a * 1.6, b * 1.6, 89) - 0.5)
    if name in ("dorsal_1", "dorsal_2"):
        # As the back, lighter and a little translucent behind, the front edge and the tip a trace darker; no black tips.
        large = name == "dorsal_1"
        tip = "E4" if large else "E3"
        height = (q - points["F"][1]) / (points[tip][1] - points["F"][1])
        colour = ramp(height, [0.0, 0.30, 0.75, 1.0], [(132, 119, 107), (156, 141, 127), (160, 145, 132), (134, 121, 111)])
        colour = mix(colour, (106, 95, 87), 0.45 * step(0.007, 0.002, rear_from("F", "E1", "E2", "E3")))
        rear = rear_from("E5", "E6", "E7", "E8", "E9") if large else rear_from("E3", "E4", "E5", "E6")
        colour = mix(colour, (200, 187, 173), 0.50 * step(0.011, 0.002, rear + ragged) * (height < 0.92))
        return hide(colour, a, b, 61 if large else 67)
    if name == "anal":
        colour = ramp(-q, [-0.05, -0.030], [(206, 198, 189), (172, 160, 149)])
        colour = mix(colour, (226, 220, 212), 0.55 * step(0.006, 0.002, rear_from("E3", "E4", "E5", "E6") + ragged))
        return hide(colour, a, b, 69)
    under = name.endswith("_under")
    if "pectoral" in name:
        outwards = np.clip(p / points["E4"][0], 0, 1)
        colour = ramp(outwards, [0.0, 0.5, 1.0], [(244, 242, 238), (228, 223, 216), (200, 191, 181)] if under else [(110, 99, 90), (116, 104, 95), (100, 90, 82)])
        if under:
            colour = mix(colour, (150, 138, 127), 0.55 * step(0.0055, 0.0015, rear_from("B0", "E1", "E2", "E3", "E4")))
        else:
            colour = mix(colour, (84, 75, 69), 0.50 * step(0.010, 0.002, rear_from("B0", "E1", "E2", "E3", "E4")))
        # the rays inside show as faint streaks towards the edge, which ends in a thin white seam
        fan = np.sin(np.arctan2(q + 0.010, p + 0.050) * 52)
        colour = colour * (1 + 0.024 * fan * step(0.02, 0.05, p))[..., None]
        colour = mix(colour, (232, 227, 219), 0.85 * step(0.0052, 0.0022, rear_from("E5", "E6", "E7", "E8", "E9") + ragged * 0.4))
        return hide(colour, a, b, 79)
    outwards = np.clip(p / points["E3"][0], 0, 1)
    colour = ramp(outwards, [0.0, 1.0], [(246, 244, 240), (230, 225, 218)] if under else [(158, 145, 133), (124, 112, 102)])
    colour = mix(colour, (234, 229, 222), 0.80 * step(0.0056, 0.0022, rear_from("E3", "E4", "E5", "E6") + ragged * 0.4))
    return hide(colour, a, b, 83)


def paint_mouth(attrs):
    """Pale flesh, pinker behind the lip and dark in the throat; the upper half of the picture is the palate."""
    s, row = attrs[..., 0], attrs[..., 1] % 24 * 1.7
    colour = ramp(row, [0, 2, 9, 20, 32, 38], [(196, 178, 172), (202, 170, 163), (188, 144, 138), (138, 92, 91), (66, 42, 46), (34, 24, 28)])
    fold = np.sin(row * 1.1 + 0.8 * noise(s * 0.2, row * 0.2, 97))
    return colour * (1 + 0.05 * fold)[..., None]


def paint_teeth(attrs):
    """Small blades leaning towards the corners, two texels wide at the foot and one at the tip."""
    s, row = attrs[..., 0], attrs[..., 1]
    solid = (row % 6 < 1) | (s % 3 < np.where(row % 6 < 2, 2, 1))
    return ramp(row % 6, [0, 1, 4], [(196, 160, 154), (232, 228, 216), (246, 244, 236)]), solid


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
# Animations. It never rests on the ground, so even the idle animation is a slow cruise.

SPINE = ("head", "body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
BODY_PIVOT = 0.33
GAPE = 32
# A slender swimmer: the rear half takes part in the wave, the head hardly swings.
SINUOUS = ([0, 0.20, 0.33, 0.465, 0.745, 0.80, 1.0], [0.018, 0.009, 0.010, 0.023, 0.070, 0.084, 0.138])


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

    # The pectoral fins carry it and scull a little.
    idle = animkit.Clip(2.4, 40)
    undulate(idle, SINUOUS, 1.15, 0.55)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (2.0 * sine(phase, 1, 60), 0, s * (1.0 + 3.5 * sine(phase, 1, 20))))
    idle.rotate("jaw", lambda phase: (1.0 + 1.0 * sine(phase, 1, 30), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(1.1, 36)
    undulate(swim, SINUOUS, 1.1)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 2, s * 1.5 * sine(phase, 1, 90 - 90 * s)))
    clips["swim"] = swim

    dart = animkit.Clip(0.25, 20)
    undulate(dart, ([0, 0.20, 0.33, 0.465, 0.745, 0.80, 1.0], [0.030, 0.014, 0.015, 0.034, 0.088, 0.106, 0.172]), 1.1)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 30, -sign * 10))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 12, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: heavy beats that lift the tail and let it fall, then a short pause.
    flop = animkit.Clip(2.0, 56)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.30) + 0.12 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.32 + 0.6 * max(0.0, -curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(2, 1.5, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
