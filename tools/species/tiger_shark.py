"""Tiger shark (Galeocerdo cuvier): model, texture and animations.

    python tools/species/tiger_shark.py            writes the asset files, with a second texture for the young
    python tools/species/tiger_shark.py --layout   writes a texture that shows the layout instead

An adult of 330 cm total length at real size: 16 units to the block, so 52.8 units from the snout to the tip
of the upper tail lobe. Proportions are shares of that length, `d` behind the tip of the snout and `y` above
the ground, measured on photographs of living animals from the side, breadths on photographs from above,
from below and from the front. Tails that swing towards or away from the camera were set right by the length
in front of the tail fin. The sexes look alike. The young, up to about 150 cm, wear bold dark blotches on light grey.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "tiger_shark"
WIDTH, HEIGHT = 512, 512
DENSITY = 13  # texels per unit
EYE_DENSITY = 30
TEETH_DENSITY = 24
LENGTH = 52.8


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width. The snout is short and
# so blunt that it has most of its breadth at once; behind the pelvic fins the thick body becomes slender.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0000, 0.1265, 0.1080, 0.0190),
    (0.0060, 0.1320, 0.1010, 0.0330),
    (0.0180, 0.1370, 0.0910, 0.0415),
    (0.0340, 0.1410, 0.0790, 0.0480),  # front of the mouth
    (0.0435, 0.1435, 0.0580, 0.0508),
    (0.0660, 0.1490, 0.0470, 0.0562),
    (0.0960, 0.1560, 0.0375, 0.0614),  # corner of the mouth
    (0.1500, 0.1665, 0.0255, 0.0676),
    (0.2120, 0.1765, 0.0160, 0.0735),
    (0.2900, 0.1855, 0.0080, 0.0775),
    (0.3700, 0.1910, 0.0045, 0.0785),
    (0.4350, 0.1880, 0.0048, 0.0755),
    (0.5000, 0.1790, 0.0100, 0.0675),
    (0.5700, 0.1650, 0.0225, 0.0530),
    (0.6300, 0.1515, 0.0410, 0.0380),
    (0.6900, 0.1390, 0.0630, 0.0265),
    (0.7450, 0.1290, 0.0810, 0.0195),
    (0.7900, 0.1220, 0.0905, 0.0165),  # the pit before the tail fin
    (0.8350, 0.1370, 0.0980, 0.0085),
    (0.8850, 0.1650, 0.1300, 0.0042),
    (0.9400, 0.1930, 0.1780, 0.0008),
])
JOINTS = (0.212, 0.500, 0.690, 0.790)  # head | body | rear | tail | tail fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The head is a broad box, flat above, with the eyes at
# its upper edge; the stalk of the tail has a low keel on each side.
SNOUT_SHAPE = [(0.46, 0.030), (0.80, 0.130), (0.96, 0.34), (1.00, 0.56), (0.93, 0.78), (0.68, 0.935), (0.34, 0.990)]
HEAD_SHAPE = [(0.43, 0.025), (0.79, 0.110), (0.96, 0.34), (1.00, 0.60), (0.90, 0.800), (0.66, 0.930), (0.34, 0.985)]
BODY_SHAPE = [(0.40, 0.030), (0.74, 0.145), (0.95, 0.34), (1.00, 0.55), (0.91, 0.745), (0.67, 0.895), (0.35, 0.978)]
REAR_SHAPE = [(0.39, 0.045), (0.71, 0.170), (0.92, 0.34), (1.00, 0.51), (0.90, 0.68), (0.68, 0.855), (0.36, 0.970)]
STALK_SHAPE = [(0.36, 0.060), (0.62, 0.200), (0.82, 0.35), (1.00, 0.50), (0.82, 0.65), (0.61, 0.815), (0.34, 0.950)]
FIN_SHAPE = [(0.30, 0.080), (0.60, 0.220), (0.86, 0.37), (1.00, 0.52), (0.86, 0.67), (0.56, 0.81), (0.26, 0.930)]
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk, stalk and tail fin."""
    stops = [0.018, 0.080, 0.150, 0.300, 0.500, 0.630, 0.745, 0.790, 0.835]
    shapes = np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, REAR_SHAPE, STALK_SHAPE, STALK_SHAPE, FIN_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


def ridge(d):
    """Height of the low ridge along the back between the two dorsal fins."""
    return np.interp(d, [0.435, 0.500, 0.690, 0.745, 0.790], [0.0, 0.0035, 0.0035, 0.0020, 0.0])


STATIONS = np.array(OUTLINE.at)
NECK, FRONT, REAR, TAIL = (int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS)
# The mouth: its front runs along the ring LIP, whose points lie the further back the nearer they are to the
# corner; from there a slit along the line of points CORNER reaches the ring HINGE.
LIP, HINGE, CORNER = 3, 6, 4
BENT = {LIP - 1: (0, 0, 0, 0.002, 0.008, 0.005, 0.002, 0, 0), LIP: (0, 0, 0.003, 0.014), LIP + 1: (0, 0, 0.003, 0.014), LIP + 2: (0, 0, 0.001, 0.006)}
# The lips and the deep lower jaw under them, point by point from the corner to the middle: x, y, d.
LIPS = {LIP: [(0.0538, 0.0850, 0.0690), (0.0446, 0.0830, 0.0530), (0.0312, 0.0808, 0.0418), (0.0158, 0.0793, 0.0358), (0.0, 0.0790, 0.0340)],
        LIP + 1: [(0.0566, 0.0862, 0.0790), (0.0466, 0.0680, 0.0600), (0.0331, 0.0608, 0.0495), (0.0171, 0.0585, 0.0448), (0.0, 0.0580, 0.0435)],
        LIP + 2: [(0.0590, 0.0875, 0.0880), (0.0523, 0.0620, 0.0750), (0.0384, 0.0520, 0.0685), (0.0197, 0.0478, 0.0665), (0.0, 0.0470, 0.0660)],
        HINGE: [(0.0612, 0.0890, 0.0970), (0.0566, 0.0610, 0.0965), (0.0427, 0.0455, 0.0960), (0.0221, 0.0388, 0.0960), (0.0, 0.0375, 0.0960)]}


def section(i):
    """Half ring across the body at a station, in units."""
    d, bent = STATIONS[i], (*BENT.get(i, ()), *[0] * POINTS)[:POINTS]
    points = [(0.0, 0.0), *shape_at(d), (0.0, 1.0)]
    # a point that lies further back also takes the height and width of that place
    ring = np.array([(fx * OUTLINE("w", d + b), top(d + b) - fy * (top(d + b) - bot(d + b)), d + b) for (fx, fy), b in zip(points, bent)])
    ring[0, 1] += ridge(d)
    if i in LIPS:
        ring[CORNER:] = LIPS[i]
    return ring * LENGTH - (0, 0, LENGTH / 2)


# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along the
# flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH

EYE = dict(d=0.0590, y=0.1275, long=0.0066, high=0.0076)  # half axes
EYE_RIM = 1.25

LAYOUT = {"skin": (3, 3), "skin_back": (3, 204), "dorsal_1": (386, 3), "dorsal_2": (386, 84), "anal": (450, 84), "eye": (386, 122), "caudal": (330, 204),
          "pectoral": (3, 400), "pectoral_under": (128, 400), "pelvic": (254, 400), "pelvic_under": (312, 400), "mouth": (372, 400), "teeth": (254, 470)}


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


AXIS = 0.106  # height of the stalk of the tail


def fins():
    sink = 0.008
    back = lambda d, h: (d, float(top(d)) - sink, h)
    over = lambda *points: [(d, float(top(d)) + height) for d, height in points]
    belly = lambda d, h: (d, float(bot(d)) + sink, h)
    under = lambda *points: [(d, float(bot(d)) - depth) for d, depth in points]
    # Broad, its front edge rising in a gentle curve to a blunt tip, the hind edge steep, with a long free rear tip.
    dorsal_1 = {"F": back(0.343, 0.0), "M": back(0.400, 0.0070), "R": back(0.456, 0.0025), "T": (0.432, float(top(0.432)) + 0.048, 0.0026),
                **edge_points(over((0.376, 0.0210), (0.406, 0.0500), (0.430, 0.0715), (0.447, 0.0800), (0.458, 0.0770), (0.458, 0.0480), (0.464, 0.0230), (0.478, 0.0095), (0.500, 0.0050), (0.488, 0.0015)))}
    dorsal_2 = {"F": back(0.702, 0.0), "M": back(0.724, 0.0028), "R": back(0.746, 0.0010),
                **edge_points(over((0.722, 0.0125), (0.740, 0.0235), (0.751, 0.0240), (0.752, 0.0125), (0.760, 0.0070), (0.780, 0.0065), (0.768, 0.0020)))}
    anal = {"F": belly(0.708, 0.0), "M": belly(0.730, 0.0028), "R": belly(0.752, 0.0010),
            **edge_points(under((0.731, 0.0170), (0.752, 0.0320), (0.770, 0.0390), (0.7610, 0.0200), (0.766, 0.0100), (0.783, 0.0060), (0.771, 0.0015)))}
    middle = lambda d: (d, float(top(d) + bot(d)) / 2, 0.0)
    caudal = {"A0": middle(0.795), "A1": middle(0.860), "A2": (0.930, 0.1790, 0.0)}
    # A long slender upper lobe with a small notch before its tip, and a sickle for the lower one.
    edge = [(0.779, 0.0140), (0.830, 0.0350), (0.885, 0.0640), (0.943, 0.0940), (0.984, 0.1130), (1.000, 0.1190), (0.994, 0.1070), (0.977, 0.0900), (0.9690, 0.0920),
            (0.930, 0.0540), (0.892, 0.0180), (0.868, -0.0100), (0.860, -0.0320), (0.866, -0.0600), (0.880, -0.0880), (0.887, -0.1040), (0.876, -0.1025), (0.838, -0.0690), (0.782, -0.0170)]
    caudal.update(edge_points([(d, AXIS + height) for d, height in edge]))
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.022, 0.004, 0.0032), "B1": (-0.022, -0.028, 0.0075), "B2": (-0.022, -0.062, 0.0028), "M": (0.056, -0.042, 0.0042), "T": (0.106, -0.068, 0.0020),
                **edge_points([(0.044, -0.0060), (0.088, -0.0250), (0.123, -0.0530), (0.144, -0.0830), (0.148, -0.1000), (0.138, -0.1035), (0.106, -0.0860), (0.072, -0.0770),
                               (0.045, -0.0800), (0.029, -0.0910), (0.013, -0.0870), (0.002, -0.0700)])}
    pelvic = {"B0": (-0.014, 0.002, 0.0012), "B1": (-0.014, -0.027, 0.0030), "B2": (-0.014, -0.055, 0.0010), "M": (0.021, -0.037, 0.0016),
              **edge_points([(0.021, -0.0130), (0.041, -0.0330), (0.047, -0.0470), (0.039, -0.0510), (0.021, -0.0560), (0.009, -0.0750), (0.002, -0.0720)])}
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


PECTORAL = paired(0.234, 0.0530, 0.0560, 24.0, 6.0)
PELVIC = paired(0.577, 0.0300, 0.0430, 40.0, -11.0)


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
    last = len(order) - 1
    lip = [rings[LIP][k] for k in order]
    hinge = [rings[HINGE][k] for k in order]
    way = np.concatenate([[0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(lip, lip[1:])])])
    px, py = LAYOUT["mouth"]
    tx, ty = LAYOUT["teeth"]
    roof_y, deep = float(lip[-1][1]) + 0.25, z(0.0955)
    # rows of points from the lip into the mouth, each with its row on the texture
    roof = [np.array([p[0] * 0.84, roof_y, p[2] + 0.45]) for p in lip]
    roof_back = [np.array([p[0] * 0.80, roof_y - 0.05, deep]) for p in hinge]
    floor = [np.array([p[0] * 0.84, p[1] + rise, p[2] + 0.45]) for p, rise in zip(lip, (-0.10, -0.10, -0.12, -0.10, 0.0))]
    floor_back = [np.array([p[0] * 0.80, hinge[-1][1] - low, deep]) for p, low in zip(hinge, (0.95, 0.85, 0.60, 0.30, 0.0))]
    slit = [rings[i][CORNER] for i in range(LIP + 1, HINGE)]

    def uv(j, row, below):
        return px + 0.5 + float(np.interp(j, range(len(way)), way)) * DENSITY, py + (38 if below else 0) + row
    for side in (1, -1):
        flip = np.array([side, 1, 1])

        def add(mesh, points, uvs, below, **more):
            facing = (0, 1, 0) if below else (0, -1, 0)
            mesh.add([p * flip for p in points], uvs, outward=facing, island="mouth", attrs=[(u - px, v - py) for u, v in uvs], mirrored=side < 0, **more)
        for mesh, near, far, below in ((head, roof, roof_back, False), (jaw, floor, floor_back, True)):
            for a in range(last):
                add(mesh, [lip[a], lip[a + 1], near[a + 1], near[a]], [uv(a, 0, below), uv(a + 1, 0, below), uv(a + 1, 9, below), uv(a, 9, below)], below)
                add(mesh, [near[a], near[a + 1], far[a + 1], far[a]], [uv(a, 9, below), uv(a + 1, 9, below), uv(a + 1, 34, below), uv(a, 34, below)], below)
            for points in ([lip[last], slit[0], far[last], near[last]], [slit[0], slit[1], hinge[last], far[last]]):  # beside the slit
                mesh.add([p * flip for p in points], [uv(last - 1 + n / 4, 6 + 6 * n, below) for n in range(len(points))], outward=(0, 1 if below else -1, 0), island="mouth", mirrored=True)
        throat = [(0, roof_y, deep), roof_back[last], floor_back[last - 1], (0, floor_back[0][1], deep)]
        head.add([np.asarray(p) * flip for p in throat], [uv(j, r, False) for j, r in ((0, 34), (2, 34), (2, 36), (0, 36))], outward=(0, 0, -1), island="mouth", mirrored=True)
        size = (1.0, 1.0, 0.95, 0.80, 0.30)  # they become smaller towards the corner
        # Upper teeth hang behind the lip, lower ones stand on theirs; both lie hidden while the mouth is shut.
        for mesh, base, tip, row in ((head, (0.97, 0.20, 0.14), (0.94, -0.46, 0.34), 0), (jaw, (0.97, -0.10, 0.12), (0.92, 0.50, 0.36), 16)):
            for a in range(last):
                quad = [(lip[a], base, 1), (lip[a + 1], base, 1), (lip[a + 1], tip, size[a + 1]), (lip[a], tip, size[a])]
                points = [np.array([p[0] * s, p[1] + rise * share, p[2] + back]) * flip for p, (s, rise, back), share in quad]
                places = [(tx + 0.5 + way[a + m] * TEETH_DENSITY, ty + row + r) for m, r in ((0, 0), (1, 0), (1, 14), (0, 14))]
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
    # The chin drops steeply below the lip: there the texture advances with the way down, and catches up behind it.
    for i, share in zip(range(LIP + 1, HINGE + 1), (1.0, 0.65, 0.30)):
        way = rings[LIP + 1][CORNER:] - rings[LIP][CORNER:]
        loft.flat[i][CORNER:, 0] += share * (np.linalg.norm(way, axis=1) - way[:, 2]) * DENSITY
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
    for index, mesh, width, height in zip(joints[1:], meshes[1:], (0.86, 0.90, 0.86, 0.86), (0.86, 0.95, 0.90, 0.90)):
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
    outer, inner = [eye_point(1.0, a, -0.03) for a in angles], [eye_point(0.68, a, 0.14) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            head.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"head": (0, NECK), "body": (NECK, split - 1), "rear": (split, joints[3]), "tail": (joints[3], joints[4]), "caudal_fin": (joints[4], len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.10)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0080)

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

BACK, SIDE, LOW_SIDE, BELLY = (90, 88, 84), (142, 138, 128), (160, 157, 147), (247, 245, 236)
BAR, BETWEEN = (64, 60, 54), (182, 175, 159)
FIN, FIN_DARK = (98, 95, 87), (68, 65, 60)
GILLS = (0.1960, 0.2130, 0.2300, 0.2455, 0.2590)


def hide(colour, a, b, seed, strength=1.0):
    """The skin looks smooth from a distance: only a soft cloudiness and the finest grain. `a`, `b` in units."""
    cloud = 0.6 * noise(a * 0.30, b * 0.42, seed) + 0.4 * noise(a * 0.9, b * 1.0, seed + 1)
    grain = paintkit.cell_random(np.floor(a * DENSITY / 2), np.floor(b * DENSITY / 2), seed + 2)
    return colour * (1 + strength * (0.11 * (cloud - 0.5) + 0.035 * (grain - 0.5)))[..., None]


def smooth(t):
    return t * t * (3 - 2 * t)


def border(d):
    """How far below the back, as a share of the depth, the grey gives way to the white, and how softly."""
    at = [0.000, 0.020, 0.040, 0.070, 0.10, 0.15, 0.22, 0.30, 0.45, 0.55, 0.62, 0.70, 0.76, 0.84]
    return (np.interp(d, at, [0.46, 0.44, 0.44, 0.47, 0.53, 0.61, 0.70, 0.75, 0.77, 0.75, 0.69, 0.61, 0.58, 0.60]),
            np.interp(d, at, [0.05, 0.05, 0.05, 0.045, 0.045, 0.045, 0.045, 0.05, 0.05, 0.055, 0.07, 0.09, 0.10, 0.20]))


def bars(d, low):
    """How dark the marks are at each place, 0 to 1. Blurred upright bars, no two alike, of which the upper part
    is broken up into blotches; they fade towards the belly, and towards the head."""
    pace = 0.0232
    sway = 0.55 * (noise(d * 42, low * 3.5, 21) - 0.5) + 0.40 * (noise(d * 90, low * 6.0, 22) - 0.5)
    u = d / pace + 0.55 * (low - 0.3) + sway
    n = np.floor(u)
    own = [paintkit.cell_random(n, 0 * n, seed) for seed in (31, 32, 33, 34, 35)]
    across = np.abs(u - n - 0.5 - 0.22 * (own[0] - 0.5))
    # the breaks: each bar has its own, narrow at first and gone below the middle of the flank
    row = low * 4.6 + 1.0 * own[1] + 0.5 * (noise(d * 60, low * 4, 23) - 0.5)
    gap = 0.5 + 0.5 * np.cos(2 * np.pi * row)
    broken = np.interp(low, [0.0, 0.30, 0.46, 0.60], [0.80, 0.70, 0.30, 0.10]) * (0.35 + 0.65 * own[2])
    breadth = 0.175 + 0.11 * own[3] - 0.10 * gap * broken
    mark = smooth(step(breadth + 0.23, breadth - 0.13, across)) * (1 - broken * smooth(step(0.25, 1.0, gap))) * (0.80 + 0.20 * own[4])
    reach = np.interp(d, [0.25, 0.40, 0.55, 0.65, 0.80], [0.48, 0.60, 0.56, 0.51, 0.48]) + 0.16 * (own[4] - 0.5)
    fade = step(0.0, 0.05, low) * step(reach + 0.08, reach - 0.30, low)
    return mark * fade * np.interp(d, [0.235, 0.310, 0.400, 0.790, 0.830], [0, 0.55, 1.0, 1.0, 0.6])


# The young: almost black blotches in upright rows on light, cool grey, small and round on the back, drawn out into bars
# low on the flank. They are what the species is named after, and fade as it grows.
YOUNG_MARK, YOUNG_DARK = (40, 40, 49), (58, 60, 69)
YOUNG_GREY = [(104, 108, 115), (130, 135, 142), (182, 187, 190), (214, 217, 218), (232, 234, 232)]
YOUNG_REACH = ([0.24, 0.32, 0.45, 0.58, 0.68, 0.82], [0.58, 0.68, 0.69, 0.67, 0.64, 0.62])


def way_down(d, low):
    """Way over the skin from the middle of the back to a height, both as shares: of the length, and of the depth."""
    ways = []
    for i in (np.searchsorted(STATIONS, d) - 1, np.searchsorted(STATIONS, d)):
        ring = section(i)[:, :2] / LENGTH
        ways.append(np.interp(low, (ring[0, 1] - ring[:, 1]) / (ring[0, 1] - ring[-1, 1]), np.concatenate([[0], np.cumsum(np.hypot(*np.diff(ring, axis=0).T))])))
    i = np.searchsorted(STATIONS, d)
    return np.interp(d, STATIONS[i - 1:i + 1], ways)


def young_blotches():
    """Each blotch of one flank: place along the length, upper and lower end on the way down the skin, half breadth."""
    chance = np.random.default_rng(7)
    blotches, d, n = [], 0.246, 0
    while d < 0.806:
        end = way_down(d, np.interp(d, *YOUNG_REACH) + chance.uniform(-0.05, 0.05))
        s = (0.0, 0.011)[n % 2] + chance.uniform(0, 0.003)  # neighbours are staggered
        while s < end - 0.006:
            share = s / end
            high = chance.uniform(0.012, 0.020) if share < 0.45 else chance.uniform(0.024, 0.050)
            if end - s - high < 0.014:
                high = end - s
            breadth = chance.uniform(0.0064, 0.0080) * np.interp(d, [0.25, 0.42], [0.80, 1.0]) * (1 if share < 0.45 else 0.88)
            blotches.append((d + chance.uniform(-0.0018, 0.0018), s, s + high, breadth))
            # now and then two fuse
            s += high + (0.0075 if chance.random() > 0.15 else 0.001)
        d += np.interp(d, [0.25, 0.42, 0.80], [0.0185, 0.0230, 0.0215]) * chance.uniform(0.94, 1.06)
        n += 1
    return blotches


def young_marks(d, s):
    """How dark the blotches are, 0 to 1, at a way `s` down the skin, a share of the length."""
    a, b = d * LENGTH, s * LENGTH
    d, s = d + 0.0042 * (noise(a * 1.1, b * 0.9, 24) - 0.5), s + 0.0060 * (noise(a * 0.9, b * 1.1, 25) - 0.5)
    shade = np.zeros(d.shape)
    for at, first, last, breadth in young_blotches():
        breadth = breadth * np.interp(s, [last - 0.018, last], [1.0, 0.72])  # the bars taper downwards
        inner = min(0.0060, (last - first) / 2)
        off = s - np.clip(s, first + inner, last - inner)
        shade = np.maximum(shade, smooth(step(1.22, 0.78, np.hypot((d - at) / breadth, off / inner))))
    return shade


def paint_skin(attrs, girths, young=False):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    round_ = t * np.interp(d, STATIONS, girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)
    low = (top(d) - y) / (top(d) - bot(d))  # 0 on the back, 1 on the belly

    # Grey-brown above, lighter down the flank, and an uneven border to the white below, frayed like torn paper.
    line, soft = border(d)
    share = low / line
    share = share + (0.36 - share) * step(0.045, 0.012, d)  # the snout has no dark crest
    grey = ramp(share, [0.0, 0.12, 0.42, 0.75, 1.0], [BACK, (96, 94, 89), (122, 119, 110), SIDE, LOW_SIDE])
    white = ramp(low, [0.30, 0.60, 0.85, 1.0], [(226, 222, 206), (238, 235, 221), BELLY, (246, 244, 234)])
    waver = 0.055 * (noise(along * 0.45, 0 * along, 5) - 0.5) + 0.060 * (noise(along * 1.5, round_ * 1.5, 6) - 0.5) + 0.045 * (noise(along * 3.6, round_ * 2.6, 7) - 0.5)
    pale = smooth(step(-1, 1, (low - line - waver) / soft))
    # pale light between the bars, then the bars themselves
    marks = 0 if young else bars(d, low)
    upper = np.interp(d, [0.27, 0.38, 0.79, 0.83], [0, 1, 1, 0]) * step(0.03, 0.14, low) * step(0.66, 0.36, low)
    grey = ramp(share, [0.0, 0.10, 0.36, 0.70, 1.0], YOUNG_GREY) if young else mix(grey, BETWEEN, 0.40 * upper)
    if young:  # head and shoulders are plain, and darker than the ground between the blotches
        grey = mix(grey, ramp(share, [0.0, 0.5, 1.0], [(80, 84, 93), (112, 117, 126), (168, 173, 178)]), step(0.37, 0.20, d))
    grey = mix(grey, BAR, 0.84 * marks)
    colour = mix(grey, white, pale)
    # single specks of grey stand in the white just below the border
    specks = step(0.72, 0.86, noise(along * 2.3, round_ * 2.3, 9)) * step(0.08, 0.02, low - line) * (low > line) * step(0.02, 0.06, d)
    colour = mix(colour, (150, 146, 133), (0.0 if young else 0.55) * specks)
    colour = hide(colour, along, round_, 11)

    # Head: darker on its top, a paler cheek behind the eye.
    colour = mix(colour, (70, 74, 83) if young else (84, 82, 78), 0.45 * step(0.20, 0.05, d) * step(0.30, 0.10, low) * (1 - pale))
    cheek = np.hypot((d - 0.120) / 0.050, (low - 0.42) / 0.16)
    colour = mix(colour, (166, 162, 148), 0.35 * step(1.0, 0.3, cheek) * (1 - pale))
    # The pores of its electric sense, fine dark dots on the side of the snout.
    pores = (paintkit.cell_random(np.floor(along * DENSITY / 2), np.floor(round_ * DENSITY / 2), 41) > 0.93) * step(0.052, 0.040, d) * step(0.006, 0.014, d) * (low < 0.62)
    colour = colour * (1 - 0.11 * pores)[..., None]

    # Eye: a pale rim in a slightly darker socket, and the slit of the spiracle behind it.
    lid = np.hypot((d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"])
    colour = mix(colour, (86, 83, 75), 0.45 * step(2.05, 1.25, lid))
    # The foremost point of the snout catches the light, so it is painted duller.
    colour = colour * (1 - (0.18 * pale - 0.06) * step(0.0060, 0.0010, d))[..., None]
    spiracle, _ = paintkit.polyline_distance(d, y, [(0.0835, 0.1275), (0.0885, 0.1295)])
    colour = mix(colour, (48, 44, 40), 0.75 * step(0.0024, 0.0008, spiracle))

    # Nostrils: a slanting slit low on each side of the blunt snout, with a pale flap before it.
    nostril, _ = paintkit.polyline_distance(d, y, [(0.0130, 0.1010), (0.0150, 0.1050), (0.0185, 0.1070)])
    colour = mix(colour, (232, 228, 214), 0.60 * step(0.0060, 0.0035, nostril))
    colour = mix(colour, (56, 50, 47), 0.85 * step(0.0022, 0.0009, nostril))

    # Mouth: the dark line of the lips where the jaw parts from the head.
    corners = LIPS[LIP]
    lip = np.interp(k, [4, 5, 6, 7, 8], [corner[2] for corner in corners])
    # on the chin, which drops steeply, what counts is the way down from the lip
    down = np.interp(k, [4, 5, 6, 7, 8], [corner[1] for corner in corners]) - y
    ahead = np.where(d > lip, np.hypot(d - lip, np.maximum(down, 0)), lip - d)
    seam = np.abs(k - CORNER) * 0.030
    slit = np.where((d > lip) & (d < STATIONS[HINGE] + 0.001), seam, 9)
    slit = np.where(k < CORNER, np.where((d > corners[0][2]) & (d < STATIONS[HINGE] + 0.001), seam, 9), slit)
    shut = np.minimum(ahead + 9 * (k < CORNER), slit)
    colour = mix(colour, (244, 241, 229), 0.70 * step(0.0100, 0.0040, shut))
    colour = mix(colour, (66, 57, 54), 0.88 * step(0.0026, 0.0010, shut))
    # The labial furrow runs from the corner far forward above the upper lip, a fold in the pale skin.
    furrow, way = paintkit.polyline_distance(d, y, [(0.1010, 0.0875), (0.0940, 0.0945), (0.0760, 0.0925), (0.0580, 0.0900)])
    above = k < CORNER + 0.9
    colour = mix(colour, (236, 232, 218), 0.60 * step(0.0060, 0.0030, furrow) * above)
    colour = mix(colour, (140, 133, 122), 0.70 * step(0.0021, 0.0009, furrow) * above * step(1.02, 0.75, way))
    fold, _ = paintkit.polyline_distance(d, y, [(0.0990, 0.0880), (0.1060, 0.0830), (0.1090, 0.0770)])
    colour = mix(colour, (150, 143, 131), 0.32 * step(0.0022, 0.0009, fold))

    # Five gill slits, the last above the base of the pectoral fin, their upper ends leaning back.
    for i, at in enumerate(GILLS):
        base, height = (0.0900, 0.0850, 0.0815, 0.0810, 0.0830)[i], (0.0440, 0.0480, 0.0500, 0.0460, 0.0370)[i]
        rise = (y - base) / height
        lean = (0.0030, 0.0040, 0.0055, 0.0075, 0.0095)[i]
        curve = at + lean * np.clip(rise, 0, 1) - 0.0040 * np.clip(rise, 0, 1) * (1 - np.clip(rise, 0, 1))
        inside = (rise > 0) & (rise < 1)
        ends = np.sin(np.pi * np.clip(rise, 0, 1)) ** 0.5
        colour = mix(colour, (168, 162, 146), 0.50 * inside * (d < curve - 0.0010) * (d > curve - 0.0060 * ends))
        colour = mix(colour, (44, 40, 38), 0.90 * inside * step(0.0024, 0.0011, np.abs(d - curve - 0.0002) / np.maximum(ends, 0.35)))
        colour *= (1 - 0.15 * inside * (d > curve + 0.0014) * (d < curve + 0.0056))[..., None]

    # Soft shadow at the foot of the fins.
    pectoral = np.hypot((d - 0.264) / 0.042, (y - 0.0540) / 0.0110)
    pelvic = np.hypot((d - 0.605) / 0.036, (y - 0.0470) / 0.0080)
    colour *= (1 - 0.18 * step(1.3, 0.6, pectoral) * (k > 3))[..., None]
    colour *= (1 - 0.16 * step(1.3, 0.6, pelvic) * (k > 3))[..., None]
    # The ridge between the dorsal fins, dark and with a lighter foot.
    crest = np.interp(d, [0.470, 0.510, 0.690, 0.720], [0, 1, 1, 0])
    colour *= (1 - 0.18 * step(0.42, 0.12, round_) * crest)[..., None]
    # The keel on the stalk catches the light and throws a soft shadow below it.
    keel = np.interp(d, [0.58, 0.74, 0.790, 0.820], [0, 1, 1, 0])
    colour = mix(colour, (190, 185, 170), 0.22 * keel * step(0.30, 0.08, np.abs(k - 3.92)))
    colour *= (1 - 0.16 * keel * step(0.45, 0.10, np.abs(k - 4.45)))[..., None]
    # The pit before the tail fin: a dark crescent on the stalk.
    colour *= (1 - 0.28 * step(0.0065, 0.0020, np.abs(d - 0.787)) * step(0.34, 0.16, low))[..., None]
    # In the tail fin the flesh takes the colours of the fin.
    # which hangs upright in less light, so that the flesh is painted a little darker
    colour = mix(colour, tail_colour(d, y, young) * (1 - 0.18 * (k < 4))[..., None], step(0.800, 0.845, d))
    if young:  # over everything, so that the rows run on into the tail fin at full strength
        marks = young_marks(d, round_ / LENGTH) * step(0.840, 0.825, d) * step(0.225, 0.300, d + 0.03 * noise(along * 0.8, round_ * 0.8, 26))
        colour = mix(colour, YOUNG_MARK, 0.94 * np.maximum(marks, tail_dots(d, y)))
    return colour


def paint_eye(attrs):
    """A large dark eye: a black pupil in a dark brown iris, a glint, and the pale rim that makes it stand out."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = ramp(rim, [0.0, 0.45, 0.62, 0.84], [(16, 15, 16), (18, 17, 18), (46, 40, 34), (62, 54, 44)])
    colour = mix(colour, (236, 240, 236), 0.9 * (np.maximum(np.abs(a + 0.34), np.abs(b - 0.36)) < 0.16))
    lid = ramp(0.6 * a - 0.8 * b, [-0.6, 0.1, 0.8], [(134, 129, 116), (166, 160, 145), (226, 221, 205)])  # brightest below and behind
    colour = np.where((rim > 0.90)[..., None], lid, colour)
    return np.where((rim > 1.12)[..., None], (104, 100, 91), colour)


TAIL_EDGE = [tuple(point / LENGTH) for point in fins()["caudal"].outline]
TAIL_SPOTS = [(0.842, 0.0130, 0.0062), (0.861, 0.0290, 0.0066), (0.872, 0.0120, 0.0050), (0.884, 0.0420, 0.0060), (0.895, 0.0270, 0.0056), (0.908, 0.0535, 0.0056),
              (0.921, 0.0545, 0.0044), (0.934, 0.0690, 0.0052), (0.958, 0.0850, 0.0044), (0.850, -0.0230, 0.0058), (0.866, -0.0600, 0.0046)]


def spots(p, q, places):
    """Soft round blots at the given places: x, y and radius."""
    shade = np.zeros(p.shape)
    p, q = p + 0.007 * (noise(p * 95, q * 95, 51) - 0.5), q + 0.007 * (noise(p * 95, q * 95, 52) - 0.5)
    for a, b, r in places:
        shade = np.maximum(shade, smooth(step(1.60, 0.40, np.hypot(p - a, (q - b) * 0.8) / r)))
    return shade


def tail_dots(d, y):
    """The blotches of the young go on as two rows of dots along the upper lobe, smaller and smaller."""
    shade = np.zeros(d.shape)
    for n, at in enumerate(np.arange(0.8205, 0.965, 0.0095)):
        middle = np.interp(at, [0.795, 0.860, 0.930, 0.970], [float(top(0.795) + bot(0.795)) / 2, float(top(0.860) + bot(0.860)) / 2, 0.1790, 0.2020])
        radius = np.interp(at, [0.83, 0.96], [0.0066, 0.0044])
        apart = np.interp(at, [0.83, 0.96], [0.0105, 0.0055]) * (1, -1)[n % 2]
        shade = np.maximum(shade, smooth(step(1.25, 0.75, np.hypot(d - at, (y - middle - apart) * 0.85) / radius)))
    return shade


def tail_colour(d, y, young=False):
    """Grey-brown, dark along the front and at the tip of the upper lobe, paler at the root, with dark spots."""
    if young:
        edge, _ = paintkit.polyline_distance(d, y, TAIL_EDGE)
        colour = ramp(y - AXIS, [-0.100, -0.065, -0.020, 0.030, 0.090], [YOUNG_DARK, (112, 115, 122), (208, 211, 211), (184, 188, 191), (150, 155, 160)])
        colour = mix(colour, YOUNG_DARK, 0.80 * step(0.010, 0.003, edge) * (d > 0.80))
        return hide(mix(colour, YOUNG_DARK, 0.85 * step(0.945, 0.985, d)), d * LENGTH, y * LENGTH, 71)
    edge, _ = paintkit.polyline_distance(d, y, TAIL_EDGE)
    height = y - AXIS
    colour = ramp(height, [-0.100, -0.050, -0.012, 0.020, 0.090], [(116, 112, 103), (156, 152, 139), (176, 171, 157), (146, 141, 128), (120, 116, 106)])
    colour = mix(colour, FIN_DARK, 0.40 * spots(d, height, TAIL_SPOTS))
    colour = mix(colour, FIN_DARK, 0.45 * step(0.011, 0.002, edge) * (d > 0.80))
    colour = mix(colour, FIN_DARK, 0.75 * step(0.955, 0.995, d))
    colour = mix(colour, FIN_DARK, 0.45 * step(-0.075, -0.100, height))
    return hide(colour, d * LENGTH, y * LENGTH, 71)


YOUNG_DORSAL = [(0.376, 0.007, 0.0075, 0.0045), (0.396, 0.006, 0.0080, 0.0050), (0.418, 0.006, 0.0085, 0.0050), (0.440, 0.006, 0.0080, 0.0050), (0.461, 0.007, 0.0080, 0.0050),
                (0.391, 0.020, 0.0070, 0.0045), (0.409, 0.021, 0.0080, 0.0052), (0.430, 0.021, 0.0085, 0.0052), (0.450, 0.022, 0.0070, 0.0050),
                (0.412, 0.038, 0.0080, 0.0050), (0.432, 0.041, 0.0095, 0.0055), (0.450, 0.043, 0.0060, 0.0050)]


def paint_young_fin(name, attrs, part):
    """Slate fins with darker edges; the first dorsal fin is pale, with rows of blotches at its foot and dark towards the tip."""
    p, q = attrs[..., 0], attrs[..., 1]
    if name == "caudal":
        return mix(tail_colour(p, q, True), YOUNG_MARK, 0.94 * tail_dots(p, q))
    a, b = p * LENGTH, q * LENGTH
    points = {key: point[:2] / LENGTH for key, point in part.points.items()}
    from_line = lambda *names: paintkit.polyline_distance(p, q, [points[n] for n in names])[0]
    if name == "dorsal_1":
        foot = q - np.interp(p, *zip(points["F"], points["R"]))
        colour = ramp(foot / 0.088, [0.0, 0.25, 0.60, 0.80, 1.0], [(170, 175, 179), (200, 204, 205), (188, 192, 194), (112, 116, 124), YOUNG_DARK])
        colour = mix(colour, YOUNG_DARK, 0.85 * step(0.011, 0.004, from_line("F", "E1", "E2", "E3", "E4")))
        colour = mix(colour, YOUNG_DARK, 0.70 * step(0.007, 0.002, from_line("E5", "E6", "E7", "E8", "E9")))
        u, v = p + 0.005 * (noise(a * 1.1, b * 1.1, 51) - 0.5), foot + 0.005 * (noise(a * 1.1, b * 1.1, 52) - 0.5)
        shade = np.max([smooth(step(1.25, 0.75, np.hypot((u - x) / long, (v - y) / high))) for x, y, long, high in YOUNG_DORSAL], axis=0)
        return hide(mix(colour, YOUNG_MARK, 0.92 * shade), a, b, 61)
    if name in ("dorsal_2", "anal"):
        colour = np.broadcast_to(np.array((168, 173, 177) if name == "dorsal_2" else (222, 224, 222), float), (*p.shape, 3))
        dark = step(0.026, 0.010, np.hypot(p - points["E3"][0], q - points["E3"][1]))
        if name == "dorsal_2":
            dark = np.maximum(dark, step(0.009, 0.003, from_line("F", "E1", "E2", "E3")))
        return hide(mix(colour, YOUNG_DARK, 0.88 * dark), a, b, 67)
    if name.endswith("_under"):
        return paint_fin(name, attrs, part)
    outwards = np.clip(p / points["E5" if name == "pectoral" else "E3"][0], 0, 1)
    colour = ramp(outwards, [0.0, 0.5, 1.0], [(110, 114, 122), (90, 93, 102), YOUNG_DARK] if name == "pectoral" else [(128, 132, 138), (112, 116, 123), (76, 79, 88)])
    rim = from_line("E5", "E6", "E7", "E8", "E9", "E10") if name == "pectoral" else from_line("E3", "E4", "E5", "E6")
    return hide(mix(colour, YOUNG_DARK, 0.65 * step(0.009, 0.003, rim)), a, b, 79)


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    if name == "caudal":
        return tail_colour(p, q)
    a, b = p * LENGTH, q * LENGTH
    points = {key: point[:2] / LENGTH for key, point in part.points.items()}
    from_line = lambda *names: paintkit.polyline_distance(p, q, [points[n] for n in names])[0]
    tip_from = lambda key: np.hypot(p - points[key][0], q - points[key][1])
    ragged = 0.006 * (noise(a * 0.6, b * 0.6, 89) - 0.5)
    if name == "dorsal_1":
        # The bars of the flank run a little way up into the fin and end in blots.
        foot = q - np.interp(p, *zip(points["F"], points["R"]))
        height = foot / 0.088
        colour = ramp(height, [0.0, 0.25, 0.8, 1.0], [(112, 108, 98), (134, 130, 118), (120, 116, 105), (102, 98, 89)])
        blots = [(0.391, 0.015, 0.0068), (0.412, 0.024, 0.0084), (0.436, 0.019, 0.0078), (0.428, 0.044, 0.0080), (0.446, 0.056, 0.0062)]
        colour = mix(colour, FIN_DARK, 0.38 * spots(p, foot, blots))
        colour = mix(colour, FIN_DARK, 0.45 * step(0.009, 0.002, from_line("F", "E1", "E2", "E3", "E4")))
        colour = mix(colour, FIN_DARK, 0.45 * step(0.007, 0.002, from_line("E5", "E6", "E7", "E8", "E9")))
        return hide(colour, a, b, 61)
    if name in ("dorsal_2", "anal"):
        colour = np.broadcast_to(np.array((118, 114, 104) if name == "dorsal_2" else (182, 177, 163), float), (*p.shape, 3))
        dark = step(0.024, 0.008, tip_from("E3") + ragged)
        dark = np.maximum(dark, 0.7 * step(0.0065, 0.0025, from_line("E3", "E4", "E5", "E6") + ragged * 0.5))
        return hide(mix(colour, FIN_DARK, 0.80 * dark), a, b, 67)
    under = name.endswith("_under")
    if "pectoral" in name:
        outwards = np.clip(p / points["E5"][0], 0, 1)
        colour = ramp(outwards, [0.0, 0.5, 0.85, 1.0], [BELLY, (232, 228, 213), (196, 191, 175), (146, 140, 126)] if under else [(100, 96, 89), (90, 86, 79), (82, 78, 72), (72, 69, 64)])
        rim = from_line("E5", "E6", "E7", "E8", "E9", "E10")
        colour = mix(colour, (134, 128, 115) if under else FIN_DARK, 0.65 * step(0.009, 0.003, rim + ragged * 0.5))
        colour = mix(colour, (128, 122, 109) if under else FIN_DARK, 0.55 * step(0.006, 0.002, from_line("B0", "E1", "E2", "E3", "E4")))
        # the rays inside show as faint streaks towards the edge
        fan = np.sin(np.arctan2(q + 0.010, p + 0.050) * 52)
        colour = colour * (1 + 0.022 * fan * step(0.02, 0.06, p))[..., None]
        return hide(colour, a, b, 79)
    outwards = np.clip(p / points["E3"][0], 0, 1)
    colour = ramp(outwards, [0.0, 0.6, 1.0], [BELLY, (230, 226, 211), (176, 170, 154)] if under else [(116, 112, 102), (98, 95, 87), (78, 75, 68)])
    colour = mix(colour, (140, 134, 120) if under else FIN_DARK, 0.60 * step(0.0075, 0.0025, from_line("E3", "E4", "E5", "E6") + ragged * 0.5))
    return hide(colour, a, b, 83)


def paint_mouth(attrs):
    """Pale flesh, pinker behind the lip and dark in the throat; the upper half of the picture is the palate."""
    s, row = attrs[..., 0], attrs[..., 1] % 38
    colour = ramp(row, [0, 2, 9, 20, 32, 38], [(222, 210, 196), (208, 176, 166), (190, 146, 138), (140, 94, 92), (68, 44, 46), (36, 26, 28)])
    fold = np.sin(row * 1.1 + 0.8 * noise(s * 0.2, row * 0.2, 97))
    return colour * (1 + 0.05 * fold)[..., None]


def paint_teeth(attrs):
    """The cockscombs of the tiger shark: broad teeth, all bent towards the corner of the mouth, with a long
    curved front edge, and a deep notch in the hind one with a saw-toothed heel below it. Alike in both jaws."""
    s, row = attrs[..., 0], attrs[..., 1]
    down = np.where(row < 15, row, row - 16) / 14  # 0 at the gum, 1 at the tip
    f = (s / 13.0) % 1.0
    front = 0.02 + 0.66 * step(0.34, 1.0, down) ** 1.6
    hind = np.where(down < 0.62, 0.98 - 0.10 * step(0.30, 0.62, down), 0.76)
    solid = (down < 0.36) | ((f > front) & (f < hind))
    colour = ramp(down, [0, 0.30, 0.42, 1.0], [(206, 166, 156), (216, 186, 174), (234, 229, 214), (250, 248, 238)])
    return mix(colour, (186, 178, 158), 0.6 * ((f > hind - 0.09) & (down > 0.36))), solid


def paint(model, parts, young=False):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    girths = [np.hypot(*np.diff(section(i)[:, :2], axis=0).T).sum() for i in range(len(STATIONS))]

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        colour[box][mask[box]] = painter(attrs[box])[mask[box]]
        alpha[mask] = True
    show("skin", lambda attrs: paint_skin(attrs, girths, young))
    show("eye", paint_eye)
    show("mouth", paint_mouth)
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: (paint_young_fin if young else paint_fin)(island, attrs, parts[island.removesuffix("_under")]))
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
FLOP_HEIGHT = -1.1  # lying on its side the shark rests on the ground
# Slow and sinuous: the wave is short and takes hold of the body from the first dorsal fin on.
WAVE = 1.05
SINUOUS = ([0, 0.23, 0.50, 0.69, 0.79, 1.0], [0.028, 0.013, 0.031, 0.066, 0.086, 0.135])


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

    idle = animkit.Clip(3.4, 40)
    undulate(idle, SINUOUS, WAVE, 0.62)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.5 * sine(phase, 1, 60), 0, s * (1.0 + 2.0 * sine(phase, 1, 20))))
    idle.rotate("jaw", lambda phase: (0.5 + 0.5 * sine(phase, 1, 30), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(2.0, 36)
    undulate(swim, SINUOUS, WAVE)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 3, s * 1.5 * sine(phase, 1, 90 - 90 * s)))
    clips["swim"] = swim

    dart = animkit.Clip(0.333, 20)
    undulate(dart, ([0, 0.23, 0.50, 0.69, 0.79, 1.0], [0.036, 0.016, 0.036, 0.080, 0.104, 0.165]), 1.10)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 30, -sign * 8))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 12, 0))
    clips["dart"] = dart

    # Before a bite: pectoral fins held sharply down, back slightly arched, mouth agape, and slow exaggerated beats of the tail.
    threat = animkit.Clip(2.4, 44)
    undulate(threat, ([0, 0.23, 0.50, 0.69, 0.79, 1.0], [0.050, 0.018, 0.045, 0.096, 0.122, 0.180]), 1.10,
             pitch={"body": -2, "head": -9, "rear": -7, "tail": -4, "caudal_fin": 5})
    threat.rotate("root", lambda phase: (0, 0, 5 * sine(phase, 1, 20)))
    for side, sign in both:
        threat.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 10, -s * (38 + 3 * sine(phase, 1, 30))))
        threat.hold(f"pelvic_{side}", "rotation", (0, 0, -sign * 12))
    threat.rotate("jaw", lambda phase: (17 + 3 * sine(phase, 1, 60), 0, 0))
    clips["threat"] = threat

    # Out of the water, on its left side: heavy beats that lift the tail and let it fall, then a pause.
    flop = animkit.Clip(3.0, 60)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.30) + 0.10 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_HEIGHT + 1.2 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 2), ("head", 8), ("rear", -13), ("tail", -12), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 14 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))  # pressed flat between body and ground
    flop.hold("pelvic_left", "scale", (0.35, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 22 - 12 * max(0.0, curl(phase)), -10))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(5, 3, 0.5)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(shark, fin_parts, young=True))
