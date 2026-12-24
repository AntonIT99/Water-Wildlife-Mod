"""Leopard shark of the American Pacific (Triakis semifasciata): model, texture and animations.

    python tools/species/leopard_shark.py            writes the three asset files
    python tools/species/leopard_shark.py --layout   writes a texture that shows the layout instead

An adult of 130 cm total length at real size: 16 units to the block, so 20.8 units from the snout to the tip
of the upper tail lobe. Proportions are shares of that length, `d` behind the tip of the snout and `y` above the
ground. Places along the length were measured along the bent midline of whole animals photographed from the side,
breadths on one seen from straight above. It cruises just above the bottom, so all fin tips stay above y = 0.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "leopard_shark"
WIDTH, HEIGHT = 512, 512
DENSITY = 42  # texels per unit
EYE_DENSITY = 64
LENGTH = 20.8


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0550, 0.0400, 0.0150),
    (0.008, 0.0640, 0.0335, 0.0295),
    (0.024, 0.0695, 0.0295, 0.0390),
    (0.043, 0.0770, 0.0250, 0.0445),
    (0.064, 0.0840, 0.0205, 0.0485),
    (0.094, 0.0945, 0.0160, 0.0515),
    (0.130, 0.1040, 0.0125, 0.0530),
    (0.170, 0.1130, 0.0105, 0.0545),
    (0.215, 0.1205, 0.0096, 0.0560),
    (0.270, 0.1260, 0.0096, 0.0570),
    (0.335, 0.1285, 0.0096, 0.0550),
    (0.395, 0.1255, 0.0110, 0.0510),
    (0.455, 0.1190, 0.0150, 0.0450),
    (0.515, 0.1110, 0.0215, 0.0380),
    (0.570, 0.1035, 0.0280, 0.0320),
    (0.625, 0.0965, 0.0335, 0.0265),
    (0.680, 0.0900, 0.0370, 0.0215),
    (0.735, 0.0835, 0.0395, 0.0170),
    (0.790, 0.0780, 0.0410, 0.0130),
    (0.850, 0.0810, 0.0530, 0.0080),
    (0.910, 0.0880, 0.0685, 0.0045),
    (0.970, 0.0960, 0.0860, 0.0010),
])
JOINTS = (0.215, 0.455, 0.625, 0.790)  # head | body | rear | tail | tail fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The broad head is flat below.
SNOUT_SHAPE = [(0.42, 0.040), (0.78, 0.190), (0.96, 0.42), (1.00, 0.68), (0.90, 0.850), (0.64, 0.960), (0.32, 0.995)]
HEAD_SHAPE = [(0.38, 0.025), (0.71, 0.115), (0.91, 0.30), (1.00, 0.62), (0.93, 0.830), (0.68, 0.955), (0.34, 0.995)]
BODY_SHAPE = [(0.38, 0.030), (0.71, 0.130), (0.92, 0.30), (1.00, 0.54), (0.93, 0.760), (0.70, 0.925), (0.36, 0.990)]
REAR_SHAPE = [(0.39, 0.040), (0.72, 0.160), (0.93, 0.33), (1.00, 0.52), (0.92, 0.710), (0.70, 0.880), (0.37, 0.975)]
FIN_SHAPE = [(0.30, 0.080), (0.60, 0.220), (0.86, 0.37), (1.00, 0.52), (0.86, 0.670), (0.56, 0.810), (0.26, 0.930)]
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk, stalk and tail fin."""
    stops = [0.020, 0.064, 0.130, 0.270, 0.455, 0.625, 0.790, 0.850]
    shapes = np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, REAR_SHAPE, REAR_SHAPE, FIN_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


STATIONS = np.array(OUTLINE.at)
NECK, FRONT, REAR, TAIL = (int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS)
BLADE = TAIL  # from this station on the tail is so thin that half as many faces go round it


def section(d):
    """Half ring across the body, in units."""
    ring = np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), d) for fx, fy in [(0.0, 0.0), *shape_at(d), (0.0, 1.0)]])
    if d >= STATIONS[BLADE]:  # every other point lies between its neighbours, so that wider faces fit without a gap
        ring[1::2] = (ring[:-1:2] + ring[2::2]) / 2
    return ring * LENGTH - (0, 0, LENGTH / 2)


# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along the
# flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH

EYE = dict(d=0.0785, y=0.0595, long=0.0100, high=0.0059)  # half axes
EYE_RIM = 1.25
MOUTH = dict(front=0.045, corner=0.076, half=0.0345)

LAYOUT = {"skin": (3, 3), "skin_back": (3, 170),
          "pectoral": (3, 314), "pectoral_under": (135, 314), "dorsal_1": (267, 314), "dorsal_2": (394, 314),
          "caudal": (3, 420), "anal": (200, 420), "pelvic": (274, 420), "pelvic_under": (348, 420), "jaw": (422, 420), "eye": (458, 420)}


class Wedge:
    """A stiff shark's fin: a sheet with an outline of its own geometry, thick in the middle of its base and
    running out sharp. Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, outline, under=None):
        self.points = {name: np.array(point) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.under_faces = [f.split() for f in under or faces]  # a paired fin is flat below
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
            for names in self.far_faces if far else self.under_faces if side < 0 else self.faces:
                mesh.add([self.place(n, frame, 0 if far else side) * flip for n in names], [self.uv(n, corner) for n in names], outward=frame[3] * side * flip,
                         island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names], mirrored=mirror or borrowed or index > 0)


def edge_points(points):
    return {f"E{i}": (*point, 0.0) for i, point in enumerate(points, 1)}


def fins():
    sink = 0.007
    back = lambda d, h: (d, float(top(d)) - sink, h)
    belly = lambda d, h: (d, float(bot(d)) + sink, h)
    # Outlines as heights over the back or below the belly, so that each fin stands on the body as it is.
    over = lambda *points: edge_points([(d, float(top(min(d, 0.79))) + rise) for d, rise in points])
    below = lambda *points: edge_points([(d, float(bot(d)) - fall) for d, fall in points])
    # Large and broad, the rear edge nearly upright, the free rear tip short.
    dorsal_1 = {"F": back(0.312, 0.0), "M": back(0.368, 0.0060), "R": back(0.410, 0.0025), "T": (0.402, float(top(0.402)) + 0.036, 0.0022),
                **over((0.345, 0.0270), (0.376, 0.0560), (0.399, 0.0745), (0.420, 0.0810), (0.4360, 0.0760), (0.4340, 0.0460), (0.4390, 0.0210), (0.4640, 0.0070), (0.4460, 0.0020))}
    dorsal_2 = {"F": back(0.634, 0.0), "M": back(0.676, 0.0032), "R": back(0.710, 0.0014), "T": (0.698, float(top(0.698)) + 0.025, 0.0014),
                **over((0.662, 0.0230), (0.686, 0.0480), (0.7030, 0.0600), (0.7180, 0.0590), (0.7200, 0.0350), (0.7230, 0.0150), (0.7420, 0.0050), (0.7320, 0.0010))}
    anal = {"F": belly(0.678, 0.0), "M": belly(0.704, 0.0022), "R": belly(0.726, 0.0010),
            **below((0.700, 0.0200), (0.719, 0.0330), (0.7330, 0.0350), (0.7360, 0.0220), (0.7540, 0.0100), (0.7400, 0.0040))}
    middle = lambda d: (d, float(top(d) + bot(d)) / 2, 0.0)
    # Held low: the long upper lobe with its notch rises only slightly, the lower lobe is a mere corner.
    caudal = {"A0": middle(0.805), "A1": middle(0.865), "A2": (0.930, 0.0790, 0.0),
              **edge_points([(0.782, 0.0750), (0.800, 0.0800), (0.850, 0.0860), (0.905, 0.0935), (0.955, 0.1010), (0.988, 0.1010), (1.000, 0.0930), (0.996, 0.0750), (0.978, 0.0480), (0.966, 0.0385),
                             (0.950, 0.0540), (0.941, 0.0600), (0.915, 0.0480), (0.885, 0.0330), (0.866, 0.0150), (0.850, 0.0050), (0.836, 0.0060), (0.815, 0.0230), (0.786, 0.0440)])}
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.022, 0.004, 0.0030), "B1": (-0.022, -0.026, 0.0060), "B2": (-0.022, -0.058, 0.0025), "M": (0.046, -0.050, 0.0034), "T": (0.088, -0.080, 0.0016),
                **edge_points([(0.040, -0.0110), (0.080, -0.0370), (0.108, -0.0650), (0.122, -0.0880), (0.123, -0.1020), (0.112, -0.1100), (0.076, -0.1120), (0.042, -0.1100), (0.020, -0.1050), (0.006, -0.0920)])}
    pelvic = {"B0": (-0.014, 0.002, 0.0012), "B1": (-0.014, -0.024, 0.0030), "B2": (-0.014, -0.056, 0.0010), "M": (0.024, -0.041, 0.0018),
              **edge_points([(0.026, -0.0190), (0.050, -0.0430), (0.060, -0.0600), (0.054, -0.0690), (0.028, -0.0770), (0.010, -0.0880), (0.002, -0.0830)])}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 M", "M E1 E2 T", "T E2 E3 E4", "T E4 E5 E6", "M T E6 E7", "M E7 R", "R E7 E8 E9"], ["F E2 E7 R", "E2 E4 E5 E7", "R E7 E8 E9"], " ".join(["F"] + [f"E{i}" for i in range(1, 10)])),
        "dorsal_2": Wedge(dorsal_2, ["F E1 M", "M E1 E2 T", "T E2 E3 E4", "T E4 E5", "M T E5 E6", "M E6 R", "R E6 E7 E8"], ["F E2 E6 R", "E2 E3 E4 E6", "R E6 E7 E8"], " ".join(["F"] + [f"E{i}" for i in range(1, 9)])),
        "anal": Wedge(anal, ["F E1 M", "M E1 E2 E3", "M E3 E4 R", "R E4 E5 E6"], ["F E2 E3 R", "R E3 E5 E6"], "F E1 E2 E3 E4 E5 E6"),
        "caudal": Wedge(caudal, ["A0 E1 E2 E3", "A0 E3 A1", "A1 E3 E4 A2", "A2 E4 E5 E12", "E5 E6 E11 E12", "E6 E7 E8", "E6 E8 E9 E11", "E9 E10 E11", "A1 A2 E12 E13", "A1 E13 E14", "A0 A1 E14 E15", "A0 E15 E18 E19", "E15 E16 E17 E18", "A0 E19 E1"],
                        ["E1 E3 E14 E19", "E3 E5 E12 E14", "E5 E7 E10 E12", "E14 E16 E17 E19"], " ".join(f"E{i}" for i in range(1, 20))),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "M E1 E2 T", "T E2 E3 E4", "T E4 E5 E6", "M T E6 E7", "M E7 E8", "B1 M E8 B2", "B2 E8 E9 E10"], ["B0 E2 E8 B2", "E2 E4 E6 E8", "B2 E8 E9 E10"], " ".join(["B0"] + [f"E{i}" for i in range(1, 11)]),
                          under=["B0 E1 E8 B2", "E1 E2 E7 E8", "E2 E3 E6 E7", "E3 E4 E5 E6", "B2 E8 E9 E10"]),
        "pelvic": Wedge(pelvic, ["B0 E1 M B1", "M E1 E2 E3", "M E3 E4 E5", "B1 M E5 B2", "B2 E5 E6 E7"], ["B0 E2 E4 B2", "B2 E4 E6 E7"], "B0 E1 E2 E3 E4 E5 E6 E7",
                        under=["B0 E1 E5 B2", "E1 E2 E4 E5", "E2 E3 E4", "B2 E5 E6 E7"]),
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


PECTORAL = paired(0.2150, 0.0420, 0.0330, 9.5, 5.0)
PELVIC = paired(0.4680, 0.0260, 0.0300, 22.0, -2.0)


def eye_frame():
    """Centre of the right eye on its face of the head, that face's normal, and the directions along and up in it."""
    a, b = section(0.064), section(0.094)
    centre, normal, _, _ = frame_of([a[WIDEST - 1], b[WIDEST - 1], b[WIDEST], a[WIDEST]])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    along = unit(np.array([0, 0.0, 1.0]) - normal * normal[2])
    up = np.cross(along, normal)
    return spot, normal, along, up if up[1] > 0 else -up


def underside(x, d):
    """Height of the lower face of the body at a place, in units."""
    ring = section(d)[5:][::-1]
    return float(np.interp(x, ring[:, 0], ring[:, 1]))


def mouth_at(x):
    """How far back the arc of the mouth lies, in shares of the length, `x` likewise."""
    return MOUTH["front"] + (MOUTH["corner"] - MOUTH["front"]) * (np.abs(x) / MOUTH["half"]) ** 2.4


def add_jaw(model):
    """The lower jaw: a low plate below the head, whose front edge is the arc of the mouth, and before it the lobes
    of the nostrils, which hang down visibly in this species."""
    jaw, head = model.mesh("jaw"), model.mesh("head")

    def place(x, d):
        return LAYOUT["jaw"][0] + x * LENGTH * DENSITY, LAYOUT["jaw"][1] + (d - MOUTH["front"]) * LENGTH * DENSITY
    shares = (0.0, 0.013, 0.0235, 0.0305, MOUTH["half"])
    lips = [(x, float(mouth_at(x))) for x in shares]
    roots = [(x * 0.95, 0.112) for x in shares]
    drop = (0.075, 0.075, 0.068, 0.055, 0.020)
    low = [np.array([x * LENGTH, underside(x * LENGTH, d) - fall, z(d)]) for (x, d), fall in zip(lips, drop)]
    high = [p + (0, 0.16, 0.03) for p in low]
    rear = [np.array([x * LENGTH, underside(x * LENGTH, d) + 0.03, z(d)]) for x, d in roots]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a in range(4):
            places = [lips[a], lips[a + 1], roots[a + 1], roots[a]]
            jaw.add([p * flip for p in (low[a], low[a + 1], rear[a + 1], rear[a])], [place(*p) for p in places], outward=(0, -1, 0), island="jaw", attrs=places, mirrored=side < 0)
            jaw.add([p * flip for p in (low[a], low[a + 1], high[a + 1], high[a])], [place(0.003, MOUTH["front"] + 0.0006)] * 4, outward=(0, 0, -1), island="jaw", mirrored=True)
        lobe = [(0.0140, 0.0335, 0.03), (0.0235, 0.0405, 0.03), (0.0180, 0.0440, -0.09)]
        head.add([np.array([x * LENGTH, underside(x * LENGTH, d) + rise, z(d)]) * flip for x, d, rise in lobe], [place(x, 0.075 + n * 0.004) for n, (x, _, _) in enumerate(lobe)],
                 outward=(0, -0.3, -1), island="jaw", mirrored=True)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.40)[1], 0))
    body = model.bone("body", "root", middle_of(BODY_PIVOT))
    head = model.bone("head", "body", middle_of(JOINTS[0]))
    meshes = [head, body]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS[1:]):
        meshes.append(model.bone(name, parent, middle_of(d)))
    rings = [section(d) for d in STATIONS]
    model.bone("jaw", "head", (0, 0.030 * LENGTH, z(0.100)))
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

    def halved(sheet, segments):
        """The quads of a loft with two sectors in one."""
        for i in segments:
            for k in range(0, POINTS - 1, 2):
                corners = [(i, k), (i + 1, k), (i + 1, k + 2), (i, k + 2)]
                for side in (1, -1):
                    yield (i, k, side, [sheet.rings[a][b] * (side, 1, 1) for a, b in corners], [sheet.flat[a][b] for a, b in corners],
                           [(*sheet.rings[a][b], b, a, sheet.girth[a][b]) for a, b in corners])

    segments, blade = [i for i in range(len(loft.rings) - 1) if i != split - 1], BLADE + 1
    for i, k, side, points, flat, attrs in [*loft.quads([i for i in segments if i < blade]), *halved(loft, [i for i in segments if i >= blade])]:
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        mesh = meshes[sum(i >= first for first in joints[1:])]
        skin(mesh, points, flat, attrs, side, inside)
    add_jaw(model)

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
        for _, k, side, points, flat, attrs in halved(sleeve, [0]) if index > split else sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Eyes: small low domes.
    spot, normal, along, up = eye_frame()
    reach = np.array([EYE["long"], EYE["high"]]) * LENGTH * EYE_RIM
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a / LENGTH, b / LENGTH)
    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer, inner = [eye_point(1.0, a, -0.012) for a in angles], [eye_point(0.68, a, 0.060) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            head.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"head": (0, NECK), "body": (NECK, split - 1), "rear": (split, joints[3]), "tail": (joints[3], joints[4]), "caudal_fin": (joints[4], len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0048)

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
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it. The marks are
# laid out on the skin itself: `d` along the body and `s`, the way from the middle of the back down the flank,
# both in units. As left and right show the same texels, a saddle meets its other half on the back.

RIM, HEART, DOT = (58, 51, 47), (93, 84, 75), (62, 55, 51)
WHITE = (243, 242, 236)
GILLS = (0.1800, 0.1905, 0.2005, 0.2100, 0.2190)
# None lies across a joint of the bones, where it would tear when the animal bends.
# Saddles: place, half width, how far down the flank they reach as a share of the way to the belly, lean backwards.
SADDLES = [(0.100, 0.0085, 0.27, 0.10), (0.139, 0.0135, 0.36, 0.08), (0.202, 0.0185, 0.36, 0.05), (0.279, 0.0200, 0.45, 0.04), (0.358, 0.0205, 0.43, 0.02), (0.428, 0.0180, 0.47, 0.02),
           (0.513, 0.0190, 0.46, -0.02), (0.581, 0.0165, 0.51, 0.02), (0.652, 0.0160, 0.50, 0.0), (0.712, 0.0155, 0.53, 0.02), (0.765, 0.0130, 0.55, 0.0)]
# Large round spots below and between them: place, share of the way to the belly, length and height of half of it.
BLOTCHES = [(0.167, 0.445, 0.0085, 0.0090), (0.242, 0.580, 0.0130, 0.0135), (0.317, 0.555, 0.0155, 0.0160), (0.362, 0.655, 0.0080, 0.0075), (0.400, 0.570, 0.0140, 0.0150),
            (0.475, 0.605, 0.0125, 0.0120), (0.549, 0.625, 0.0100, 0.0095), (0.610, 0.640, 0.0080, 0.0075), (0.683, 0.650, 0.0065, 0.0060)]
# Marks of the tail fin, which are spots only: place, height, half length, half height.
TAIL_SPOTS = [(0.824, 0.0765, 0.0095, 0.0070), (0.855, 0.0800, 0.0090, 0.0060), (0.884, 0.0835, 0.0070, 0.0065), (0.913, 0.0885, 0.0085, 0.0060), (0.945, 0.0925, 0.0065, 0.0060),
              (0.842, 0.0560, 0.0065, 0.0055), (0.874, 0.0590, 0.0060, 0.0050), (0.905, 0.0655, 0.0050, 0.0045), (0.848, 0.0330, 0.0070, 0.0060), (0.875, 0.0430, 0.0045, 0.0040), (0.972, 0.0660, 0.0075, 0.0070)]


def hide(colour, a, b, seed, strength=1.0):
    """The skin looks smooth from a distance: only a soft cloudiness and the finest grain. `a`, `b` in units."""
    cloud = 0.6 * noise(a * 0.7, b * 0.9, seed) + 0.4 * noise(a * 2.0, b * 2.2, seed + 1)
    grain = paintkit.cell_random(np.floor(a * DENSITY / 2), np.floor(b * DENSITY / 2), seed + 2)
    return colour * (1 + strength * (0.10 * (cloud - 0.5) + 0.035 * (grain - 0.5)))[..., None]


def soft(edge0, edge1, x):
    t = step(edge0, edge1, x)
    return t * t * (3 - 2 * t)


def stain(colour, inward, size, heart=0.85, strength=0.93):
    """Paints a mark whose border is `inward` = 0, counted in units: dark all round, paler in the middle of large ones."""
    colour = mix(colour, RIM, strength * step(-0.030, 0.034, inward))
    return mix(colour, HEART, heart * step(0.060, 0.230, inward) * step(0.15, 0.28, size))


def saddle_depth(d, s, reach_of, seed=3):
    """How deep a place lies inside the nearest saddle, in units, and how large that saddle is."""
    way = np.hypot(s, 0.6)  # level where the two halves meet, or every border would have a kink on the back
    best, size = np.full(np.shape(d), -9.0), np.zeros(np.shape(d))
    for n, (at, half, reach, lean) in enumerate(SADDLES):
        half, end = half * LENGTH, reach * reach_of
        wobble = 0.24 * (noise(way * 1.7, d * 0 + 3 * n, seed) - 0.5) + 0.15 * (noise(d * 52, way * 2.6, seed + 1) - 0.5)
        a = np.abs((d - at) * LENGTH - lean * way - wobble)
        # each a little different: wider or narrower at its rounded lower end than on the back
        flare = 0.30 * float(paintkit.cell_random(n, 5, seed)) - 0.06
        half = half * (0.94 + flare * step(0.2, 0.9, s / end))
        turn = 1.15 * half
        over = np.maximum(s - (end - turn), 0) / 1.15
        inward = half - np.hypot(a, over)
        size = np.where(inward > best, half, size)
        best = np.maximum(best, inward)
    return best, size


def spot_depth(a, b, at, radii, n, seed):
    """The same for a round spot at `at`, all in units."""
    u, v = (a - at[0]) / radii[0], (b - at[1]) / radii[1]
    angle = np.arctan2(v, u)
    phase = 6.28 * float(paintkit.cell_random(n, 1, seed))
    return (1 + 0.07 * np.cos(2 * angle + phase) + 0.05 * np.cos(3 * angle + 2 * phase) - np.hypot(u, v)) * min(radii)


def small_dots(girth_at):
    """Little dots strewn in the gaps between the saddles, and more thinly between the large spots."""
    places = []
    for n in range(1, len(SADDLES)):
        before, after = SADDLES[n - 1], SADDLES[n]
        at = (before[0] + before[1] + after[0] - after[1]) / 2
        for row, (share, off) in enumerate(((0.09, 0.0), (0.225, 0.0025), (0.345, -0.0020), (0.455, 0.0015))):
            chance, size, slip = (float(paintkit.cell_random(n * 7 + row, c, 17)) for c in range(3))
            if chance < 0.66 and at > 0.11 and not (row == 3 and at < 0.24):
                places.append((at + off, (share + 0.09 * (slip - 0.5)) * girth_at(at), 0.050 + 0.070 * size))
    for n, (one, two) in enumerate(zip(BLOTCHES, BLOTCHES[1:])):
        at = (one[0] + two[0]) / 2
        for row, share in enumerate((0.545, 0.655)):
            chance, size, slip = (float(paintkit.cell_random(n * 5 + row, c, 23)) for c in range(3))
            if chance < 0.80 and at > 0.225:
                places.append((at + 0.009 * (slip - 0.5), (share + 0.05 * (slip - 0.4)) * girth_at(at), 0.050 + 0.065 * size))
    return places


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    girth_at = lambda at: np.interp(at, STATIONS, girths)
    s = t * girth_at(d)
    along = np.interp(d, STATIONS, WAY)

    # Silvery to bronze grey, paler down the flank, white below. The border runs low on the head.
    line = np.interp(d, [0, 0.007, 0.018, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.86], [1.05, 0.90, 0.68, 0.665, 0.67, 0.68, 0.70, 0.72, 0.76, 0.82, 1.10])
    waver = 0.030 * (noise(along * 1.1, 0 * along, 5) - 0.5)
    u = t / (line + waver)
    colour = ramp(u, [0.0, 0.14, 0.40, 0.68, 0.90, 1.04, 1.18, 1.45],
                  [(143, 137, 125), (153, 147, 134), (180, 174, 160), (203, 197, 184), (219, 215, 203), (237, 235, 227), WHITE, (247, 246, 241)])
    head = step(0.175, 0.105, d)
    colour = mix(colour, ramp(u, [0.0, 0.40, 0.80, 0.93, 1.02], [(121, 113, 102), (127, 119, 107), (142, 134, 121), (176, 169, 155), WHITE]), 0.85 * head)
    colour = hide(colour, along, s, 11)

    # Head: two broken bars from eye to eye, as the first of the saddles.
    waves = 0.0045 * np.sin(s * 5.2) + 0.0035 * (noise(s * 2.4, 0 * s, 41) - 0.5)
    for at, half, end, strength in ((0.058, 0.0036, 0.66, 0.50), (0.0765, 0.0056, 0.86, 0.72)):
        bar = step(half + 0.0009, half - 0.0009, np.abs(d - at - waves + 0.006 * (s / end) ** 2 * (at < 0.07))) * step(end + 0.05, end - 0.05, s)
        colour = mix(colour, (76, 69, 64), strength * bar)
    colour = colour * (1 - 0.14 * step(0.006, 0.0, d))[..., None]  # the tip faces the light
    # saddles, large spots, dots
    inward, size = saddle_depth(d, s, girth_at(d))
    colour = stain(colour, inward, size)
    for n, (at, share, long, high) in enumerate(BLOTCHES):
        centre = (at * LENGTH, share * girth_at(at))
        colour = stain(colour, spot_depth(d * LENGTH, s, centre, (long * LENGTH, high * LENGTH), n, 31), long * LENGTH, 0.80)
    for n, (at, place, radius) in enumerate(small_dots(girth_at)):
        colour = mix(colour, DOT, 0.86 * step(-0.016, 0.016, spot_depth(d * LENGTH, s, (at * LENGTH, place), (radius, radius * 1.12), n, 37)))

    # Socket of the eye: a pale lid, a dark spot behind it, the ridge below.
    lid = np.hypot((d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"])
    side = k > 1.6
    colour = mix(colour, (88, 81, 74), 0.55 * step(1.95, 1.40, lid) * side)
    ridge = np.hypot((d - EYE["d"] - 0.001) / 0.0165, (y - EYE["y"] + 0.0098) / 0.0021)
    colour = mix(colour, (178, 170, 155), 0.60 * step(1.2, 0.6, ridge) * side)
    colour = colour * (1 - 0.16 * step(1.2, 0.6, np.hypot((d - EYE["d"] - 0.001) / 0.0170, (y - EYE["y"] + 0.0138) / 0.0021)) * side)[..., None]
    spiracle = np.hypot((d - 0.0945) / 0.0024, (y - 0.0605) / 0.0017)
    colour = mix(colour, (48, 42, 40), 0.80 * step(1.3, 0.8, spiracle))

    # Five short gill slits, the last above the base of the pectoral fin.
    for i, at in enumerate(GILLS):
        foot, height = (0.0330, 0.0325, 0.0330, 0.0350, 0.0385)[i], (0.0255, 0.0275, 0.0270, 0.0245, 0.0205)[i]
        rise = (y - foot) / height
        share = np.clip(rise, 0, 1)
        curve = at + 0.0035 * share * (1 - share) + 0.0012 * share
        inside = (rise > 0) & (rise < 1)
        ends = np.maximum(np.sin(np.pi * share) ** 0.5, 0.35)
        colour = mix(colour, (214, 208, 195), 0.45 * inside * (d < curve - 0.0008) * (d > curve - 0.0042 * ends))
        colour = mix(colour, (58, 51, 48), 0.86 * inside * step(0.0021, 0.0011, np.abs(d - curve) / ends))
        colour = colour * (1 - 0.12 * inside * (d > curve + 0.0012) * (d < curve + 0.0040))[..., None]

    # Underside of the head: nostrils before their lobes, dark arc of the mouth, long furrows at its corners.
    below = k > 4.9
    nostril, _ = paintkit.polyline_distance(x, d, [(0.0255, 0.0290), (0.0205, 0.0325), (0.0165, 0.0345)])
    colour = mix(colour, (58, 48, 46), 0.85 * below * step(0.0026, 0.0012, nostril))
    arc = mouth_at(x)
    gape = below & (x < MOUTH["half"] + 0.001) & (d > arc - 0.0018) & (d < arc + 0.010 * step(1.05, 0.7, x / MOUTH["half"]))
    colour = np.where(gape[..., None], (72, 48, 46), colour)
    furrow, _ = paintkit.polyline_distance(x, d, [(0.0345, 0.0760), (0.0385, 0.0720), (0.0390, 0.0630)])
    colour = mix(colour, (118, 104, 96), 0.75 * (k > 4.2) * step(0.0022, 0.0008, furrow))

    # Soft shadow at the foot of the fins.
    pectoral = np.hypot((d - 0.243) / 0.040, (y - 0.0360) / 0.0080)
    pelvic = np.hypot((d - 0.492) / 0.032, (y - 0.0270) / 0.0060)
    colour = colour * (1 - 0.18 * step(1.3, 0.6, pectoral) * (k > 3))[..., None]
    colour = colour * (1 - 0.14 * step(1.3, 0.6, pelvic) * (k > 3))[..., None]
    # In the tail fin the flesh takes the colours of the fin.
    return mix(colour, tail_colour(d, y), step(0.798, 0.814, d))


def paint_jaw(attrs):
    x, d = attrs[..., 0], attrs[..., 1]
    behind = d - mouth_at(x)
    colour = np.broadcast_to(np.array(WHITE, float), (*x.shape, 3))
    colour = mix(colour, (204, 197, 185), 0.6 * step(0.0060, 0.002, behind))
    colour = mix(colour, (104, 94, 87), 0.80 * step(0.0016, 0.0004, behind))
    return colour * (1 - 0.06 * (behind > 0.0060) * (behind < 0.0085))[..., None]


def paint_eye(attrs):
    """A long oval eye with a silvery green iris and a level slit of a pupil, between pale lids."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.1, 0.8], [(200, 200, 176), (172, 173, 150), (120, 120, 104)])
    colour = np.where((np.hypot(a / 0.46, b / 0.42) < 1)[..., None], (17, 17, 19), colour)
    colour = mix(colour, (238, 242, 240), 0.9 * (np.maximum(np.abs(a + 0.26) * 1.7, np.abs(b - 0.30)) < 0.20))
    colour = np.where((rim > 0.80)[..., None], (52, 46, 43), colour)
    return np.where((rim > 1.02)[..., None], (150, 142, 128), colour)


def tail_colour(d, y):
    a, b = d * LENGTH, y * LENGTH
    edge, _ = paintkit.polyline_distance(d, y, TAIL_EDGE)
    colour = ramp(y, [0.010, 0.040, 0.066, 0.095], [(196, 189, 175), (208, 202, 187), (188, 180, 163), (158, 150, 134)])
    colour = hide(colour, a, b, 71)
    colour = mix(colour, (120, 111, 100), 0.45 * step(0.0042, 0.0012, edge))
    for n, (at, height, long, high) in enumerate(TAIL_SPOTS):
        colour = stain(colour, spot_depth(a, b, (at * LENGTH, height * LENGTH), (long * LENGTH, high * LENGTH), n, 53), 0.1)
    return colour


TAIL_EDGE = [tuple(point / LENGTH) for point in fins()["caudal"].outline]
# Spots of the other fins, in the plane of the fin: place, height or way outwards and forwards, radius.
FIN_SPOTS = {"dorsal_1": [(0.402, 0.146, 0.0040), (0.404, 0.161, 0.0050)],
             "dorsal_2": [(0.692, 0.110, 0.0042)],
             "anal": [(0.706, 0.0265, 0.0048), (0.722, 0.0180, 0.0034)],
             "pectoral": [(0.022, -0.030, 0.0068), (0.050, -0.055, 0.0058), (0.024, -0.078, 0.0052)],
             "pelvic": [(0.014, -0.028, 0.0062), (0.028, -0.044, 0.0042)]}


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    if name == "caudal":
        return tail_colour(p, q)
    a, b = p * LENGTH, q * LENGTH
    edge, where = paintkit.polyline_distance(p, q, [point / LENGTH for point in part.outline])
    if name.endswith("_under"):
        colour = hide(np.broadcast_to(np.array((238, 236, 228), float), (*p.shape, 3)), a, b, 83)
        return mix(colour, (172, 164, 151), 0.55 * step(0.011, 0.002, edge) * (p > 0.002))
    if name.startswith("dorsal"):
        height = (q - top(p)) / (part.high[1] / LENGTH - top(p))
        colour = ramp(height, [0.0, 0.30, 0.75, 1.0], [(146, 139, 126), (160, 153, 139), (134, 127, 115), (100, 93, 85)])
        colour = hide(colour, a, b, 61)
        # the saddles run on to the foot of the fin, narrowing and leaning back as its front edge does
        up = np.maximum(q - top(p), 0) * LENGTH
        inward, size = saddle_depth(p - 0.55 * up / LENGTH, 0 * p, np.full(p.shape, 3.0))
        limit = 0.62 if name == "dorsal_1" else 0.46
        marked = stain(colour, inward - 0.26 * up, size)
        colour = mix(colour, marked, step(limit, 0.45 * limit, up + 0.25 * (noise(a * 2.5, b * 2.5, 63) - 0.5)))
    elif name == "anal":
        colour = hide(np.broadcast_to(np.array((178, 171, 157), float), (*p.shape, 3)), a, b, 67)
    else:
        colour = ramp(p, [0.0, 0.05, 0.12], [(150, 143, 130), (128, 121, 109), (110, 103, 93)])
        fan = np.sin(np.arctan2(q + 0.010, p + 0.050) * 58)
        colour = hide(colour, a, b, 79) * (1 + 0.022 * fan * step(0.02, 0.06, p))[..., None]
    for n, (u, v, radius) in enumerate(FIN_SPOTS[name]):
        colour = stain(colour, spot_depth(a, b, (u * LENGTH, v * LENGTH), (radius * LENGTH, radius * LENGTH), n, 59), 0.1, strength=0.85)
    front = where < 0.42
    colour = mix(colour, (104, 96, 87), 0.42 * step(0.0040, 0.0015, edge) * front)
    return mix(colour, (212, 206, 192), 0.55 * step(0.0036, 0.0016, edge) * ~front * (p > 0.002))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    girths = [np.hypot(*np.diff(section(d)[:, :2], axis=0).T).sum() for d in STATIONS]

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        colour[box][mask[box]] = painter(attrs[box])[mask[box]]
        alpha[mask] = True
    show("skin", lambda attrs: paint_skin(attrs, girths))
    show("jaw", paint_jaw)
    show("eye", paint_eye)
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    return paintkit.bleed(colour, alpha, 2)


# ---------------------------------------------------------------------------------------------
# Animations. The front stays fairly steady and the rear half swings widely. No gape: it takes crabs, clams and
# worms from the bottom, and hunts nothing in the game.

SPINE = ("head", "body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
BODY_PIVOT = 0.33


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
    swing = ([0, 0.215, 0.455, 0.625, 0.790, 1.0], [0.024, 0.012, 0.030, 0.053, 0.078, 0.118])

    # Barely moving above the bottom: a slow, small wave, the pectoral fins held out and trimming.
    idle = animkit.Clip(3.0, 40)
    undulate(idle, swing, 1.25, 0.45)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (2.0 * sine(phase, 1, 60), 0, s * 1.8 * sine(phase, 1, 20)))
    idle.rotate("jaw", lambda phase: (1.0 + 1.0 * sine(phase, 2, 30), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(1.3, 36)
    undulate(swim, swing, 1.25)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 4, s * 1.5 * sine(phase, 1, 90 - 90 * s)))
    clips["swim"] = swim

    dart = animkit.Clip(0.36, 20)
    undulate(dart, ([0, 0.215, 0.455, 0.625, 0.790, 1.0], [0.028, 0.014, 0.040, 0.072, 0.100, 0.150]), 1.30)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 30, sign * 4))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 12, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: heavy beats that lift the tail and let it fall, then a short pause.
    flop = animkit.Clip(1.8, 50)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.30) + 0.12 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_DROP + 0.6 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 3), ("head", 11), ("rear", -14), ("tail", -15), ("caudal_fin", -14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))  # pressed flat between body and ground
    flop.hold("pelvic_left", "scale", (0.35, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 24 - 14 * max(0.0, curl(phase)), -10))
    clips["flop"] = flop
    return clips


# On its side the animal turns about the bone root; this lets the flank, and not the midline, touch the ground.
FLOP_DROP = 0.18 + OUTLINE("w", 0.30) * LENGTH - float(top(0.40) + bot(0.40)) / 2 * LENGTH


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
