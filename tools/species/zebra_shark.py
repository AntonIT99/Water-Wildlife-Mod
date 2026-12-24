"""Zebra shark (Stegostoma tigrinum): model, texture and animations.

    python tools/species/zebra_shark.py            writes the asset files, with a second texture for the young
    python tools/species/zebra_shark.py --layout   writes a texture that shows the layout instead

An adult of 200 cm total length at real size: 16 units to the block, so 32 units from the snout to the tip of
the tail fin, which is almost half of it. Proportions are shares of that length, `d` behind the tip of the
snout and `y` above the ground, measured along the bent body on photographs of living animals from the side,
breadths on photographs from above and below. The belly is flat, as the animal often lies on the sand. Three ridges
run along the back and two sides: they are edges of the mesh. The young, up to about 70 cm, are
almost black with white bars and drops, which gave the species its name.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "zebra_shark"
WIDTH, HEIGHT = 512, 512
DENSITY = 26        # texels per unit
UNDER_DENSITY = 16  # the plain undersides of the paired fins need less
EYE_DENSITY = 60
LENGTH = 32.0


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0525, 0.0410, 0.0085),
    (0.002, 0.0600, 0.0345, 0.0200),
    (0.007, 0.0695, 0.0262, 0.0325),
    (0.018, 0.0800, 0.0190, 0.0450),
    (0.036, 0.0915, 0.0130, 0.0545),
    (0.060, 0.1020, 0.0090, 0.0605),
    (0.092, 0.1130, 0.0068, 0.0640),
    (0.135, 0.1265, 0.0063, 0.0660),
    (0.185, 0.1385, 0.0063, 0.0660),
    (0.240, 0.1475, 0.0063, 0.0645),
    (0.300, 0.1520, 0.0063, 0.0620),
    (0.370, 0.1490, 0.0090, 0.0550),
    (0.435, 0.1405, 0.0215, 0.0440),
    (0.505, 0.1325, 0.0440, 0.0330),
    (0.575, 0.1275, 0.0680, 0.0240),
    (0.625, 0.1275, 0.0772, 0.0195),
    (0.675, 0.1292, 0.0852, 0.0160),
    (0.730, 0.1328, 0.0940, 0.0128),
    (0.785, 0.1375, 0.1032, 0.0103),
    (0.840, 0.1430, 0.1128, 0.0081),
    (0.895, 0.1490, 0.1240, 0.0058),
    (0.968, 0.1580, 0.1430, 0.0020),
])
JOINTS = (0.300, 0.435, 0.575, 0.675, 0.785, 0.895)  # body | middle | rear, and the long tail fin in four parts
CHAIN = ("body", "middle", "rear", "tail", "tail_2", "caudal_fin", "caudal_tip")
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. On the trunk the points 0, 2 and 4 are the ridges, with a
# hollow below each of them; the head is smooth and round.
HEAD_SHAPE = [(0.40, 0.030), (0.73, 0.130), (0.93, 0.31), (1.00, 0.57), (0.95, 0.77), (0.77, 0.92), (0.42, 0.99)]
BODY_SHAPE = [(0.13, 0.052), (0.55, 0.105), (0.725, 0.27), (1.00, 0.42), (0.925, 0.53), (0.945, 0.76), (0.56, 0.965)]
TAIL_SHAPE = [(0.28, 0.070), (0.64, 0.150), (0.78, 0.31), (1.00, 0.47), (0.90, 0.62), (0.70, 0.82), (0.38, 0.95)]
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def shape_at(d):
    """The cross-section passes gradually from head to trunk and tail."""
    stops, shapes = [0.095, 0.235, 0.50, 0.65], np.array([HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, TAIL_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


def section(d):
    """Half ring across the body, in units."""
    return np.array([(fx * half_width(d) * LENGTH, (top(d) - fy * (top(d) - bot(d))) * LENGTH, z(d)) for fx, fy in [(0.0, 0.0), *shape_at(d), (0.0, 1.0)]])


FRONT = tuple(d for d in OUTLINE.at if d <= JOINTS[1])
BACK = tuple(d for d in OUTLINE.at if d >= JOINTS[1])
# The skin is two pieces on the texture, so the ring between them is there twice.
SPLIT = len(FRONT)
STATIONS = np.array(FRONT + BACK)
# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along
# the flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH
FIRST_MIDDLE, FIRST_REAR, FIRST_TAIL, FIRST_TAIL_2, FIRST_CAUDAL, FIRST_TIP = FRONT.index(JOINTS[0]), SPLIT, *(SPLIT + BACK.index(joint) for joint in JOINTS[2:])

EYE = dict(d=0.0770, y=0.0640, long=0.190, high=0.150)  # half axes in units
EYE_RIM = 1.25
SPIRACLE = dict(d=0.0935, y=0.0625, long=0.0030, high=0.0066)
GILLS = (0.1440, 0.1545, 0.1650, 0.1750, 0.1810)  # the last two almost touch

LAYOUT = {"skin": (3, 3), "skin_back": (3, 188), "caudal": (3, 314), "pectoral": (360, 322), "dorsal_1": (3, 432), "pectoral_under": (125, 436), "pelvic": (416, 3),
          "dorsal_2": (416, 82), "anal": (416, 128), "pelvic_under": (215, 436), "jaw": (263, 436), "eye": (300, 436), "barbel": (337, 438)}


class Wedge:
    """A stiff shark's fin: a sheet with an outline of its own geometry, thick in the middle of its base and
    running out sharp. Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, outline):
        self.points = {name: np.array(point) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline = [self.points[name][:2] for name in outline.split()]
        every = np.array(list(self.points.values()))[:, :2]
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def uv(self, name, density, corner):
        p, q = self.points[name][:2]
        return corner[0] + (p - self.low[0]) * density, corner[1] + (self.high[1] - q) * density

    def place(self, name, frame, side):
        origin, p_axis, q_axis, normal = frame
        p, q, h = self.points[name]
        return origin + p * p_axis + q * q_axis + side * h * normal

    def add_to(self, mesh, frame, density, corner, island, sides=(1, -1), mirror=False, borrowed=False, far=False):
        flip = np.array([-1.0 if mirror else 1.0, 1, 1])
        for index, side in enumerate(sides):
            for names in self.far_faces if far else self.faces:
                mesh.add([self.place(n, frame, 0 if far else side) * flip for n in names], [self.uv(n, density, corner) for n in names], outward=frame[3] * side * flip,
                         island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names], mirrored=mirror or borrowed or index > 0)


CAUDAL_EDGE = "U1 U2 U3 U4 U5 T1 T2 T3 T4 T5 N L8 L7 L6 L5 L4 L3 L2 L1 L0"


def fins():
    sink = 0.010

    def stand(d, thick, down=False):
        """A point of the base of a fin on the midline, sunk into the body."""
        return d, float(bot(d) + sink if down else top(d) - sink), thick

    def upright(points, down=False):
        """The free edge, from places along the length and heights over the outline of the body."""
        return {f"E{i}": (d, float(bot(d) - h if down else top(d) + h), 0.0) for i, (d, h) in enumerate(points, 1)}

    # The ridge of the back rises without a step into the long first dorsal fin; the second follows closely.
    dorsal_1 = {"F": stand(0.302, 0.0), "M": stand(0.372, 0.0085), "R": stand(0.420, 0.0030),
                **upright([(0.325, 0.0110), (0.356, 0.0350), (0.381, 0.0555), (0.394, 0.0640), (0.4075, 0.0665), (0.4170, 0.0570), (0.4175, 0.0300), (0.4240, 0.0130), (0.4320, 0.0030)])}
    dorsal_2 = {"F": stand(0.437, 0.0), "M": stand(0.476, 0.0060), "R": stand(0.508, 0.0022),
                **upright([(0.461, 0.0110), (0.482, 0.0290), (0.4935, 0.0375), (0.5025, 0.0355), (0.5060, 0.0180), (0.5180, 0.0025)])}
    anal = {"F": stand(0.497, 0.0, True), "M": stand(0.527, 0.0050, True), "R": stand(0.553, 0.0018, True),
            **upright([(0.517, 0.0190), (0.537, 0.0370), (0.551, 0.0435), (0.564, 0.0390), (0.5655, 0.0130)], down=True)}
    axis = lambda d: (d, float((top(d) + bot(d)) / 2), 0.0)
    # The tail fin: a narrow seam above the flesh, below it a long low band that starts with a blunt corner instead of
    # a lobe and is cut by a notch before the tip.
    caudal = {"A0": axis(0.590), "A1": axis(0.675), "A2": axis(0.785), "A3": axis(0.895), "A4": axis(0.955),
              "U1": (0.610, 0.1265, 0), "U2": (0.675, 0.1335, 0), "U3": (0.785, 0.1445, 0), "U4": (0.895, 0.1575, 0), "U5": (0.965, 0.1680, 0),
              "T1": (0.990, 0.1710, 0), "T2": (1.000, 0.1650, 0), "T3": (0.999, 0.1480, 0), "T4": (0.986, 0.1300, 0), "T5": (0.966, 0.1215, 0), "N": (0.9540, 0.1340, 0),
              "L8": (0.946, 0.1165, 0), "L7": (0.895, 0.0980, 0), "L6": (0.785, 0.0675, 0), "L5": (0.675, 0.0430, 0),
              "L4": (0.655, 0.0395, 0), "L3": (0.636, 0.0385, 0), "L2": (0.620, 0.0440, 0), "L1": (0.600, 0.0590, 0), "L0": (0.580, 0.0750, 0)}
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.020, 0.006, 0.0045), "B1": (-0.020, -0.034, 0.0090), "B2": (-0.020, -0.076, 0.0035), "M": (0.055, -0.052, 0.0045),
                "E1": (0.040, -0.008, 0), "E2": (0.094, -0.031, 0), "E3": (0.136, -0.050, 0), "E4": (0.156, -0.071, 0), "E5": (0.160, -0.094, 0),
                "E6": (0.148, -0.115, 0), "E7": (0.116, -0.125, 0), "E8": (0.055, -0.118, 0), "E9": (0.012, -0.104, 0), "E10": (-0.004, -0.090, 0)}
    pelvic = {"B0": (-0.020, 0.006, 0.0030), "B1": (-0.020, -0.030, 0.0065), "B2": (-0.020, -0.064, 0.0020),
              "E1": (0.030, -0.014, 0), "E2": (0.054, -0.036, 0), "E3": (0.060, -0.055, 0), "E4": (0.052, -0.073, 0), "E5": (0.008, -0.083, 0)}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 E2 M", "M E2 E3 E4", "M E4 E5 E6", "M E6 E7 R", "R E7 E8 E9"], ["F E2 E4 M", "M E4 E6 R"], "F E1 E2 E3 E4 E5 E6 E7 E8 E9"),
        "dorsal_2": Wedge(dorsal_2, ["F E1 E2 M", "M E2 E3 E4", "M E4 E5 R", "R E5 E6"], ["F E3 E4 R"], "F E1 E2 E3 E4 E5 E6"),
        "anal": Wedge(anal, ["F E1 E2 M", "M E2 E3 E4", "M E4 E5 R"], ["F E2 E4 R"], "F E1 E2 E3 E4 E5"),
        # The long tail fin is cut upright where its bones meet, so that it bends there without a gap; all four parts share one picture.
        "caudal_root": Wedge(caudal, ["A0 U1 U2 A1", "A0 A1 L5 L4", "A0 L4 L3 L2", "A0 L2 L1 L0"], ["L0 U1 U2 L5", "L0 L5 L4 L3"], CAUDAL_EDGE),
        "caudal_front": Wedge(caudal, ["A1 U2 U3 A2", "A1 A2 L6 L5"], ["L5 U2 U3 L6"], CAUDAL_EDGE),
        "caudal": Wedge(caudal, ["A2 U3 U4 A3", "A2 A3 L7 L6"], ["L6 U3 U4 L7"], CAUDAL_EDGE),
        "caudal_tip": Wedge(caudal, ["A3 U4 U5 A4", "A4 U5 T1 T2", "A4 T2 T3 T4", "A4 T4 T5 N", "A3 A4 N L8", "A3 L8 L7"], ["L7 U4 U5 L8", "L8 U5 T2 T4"], CAUDAL_EDGE),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "M E1 E2", "M E2 E3 E4", "M E4 E5 E6", "M E6 E7 E8", "B1 M E8 E9", "B1 E9 E10 B2"], ["B0 E2 E4 E6", "B0 E6 E8 B2"],
                          "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 B2"),
        "pelvic": Wedge(pelvic, ["B0 E1 B1", "B1 E1 E2 E3", "B1 E3 E4 E5", "B1 E5 B2"], ["B0 E2 E4 E5", "B0 E5 B2"], "B0 E1 E2 E3 E4 E5"),
    }


CAUDAL_PARTS = ("caudal_root", "caudal_front", "caudal", "caudal_tip")


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def paired(d, x, y, droop, trail):
    """Frame of a right paired fin held out from the flank: where it starts, outwards, forwards, up."""
    out = unit([np.cos(np.radians(droop)), -np.sin(np.radians(droop)), 0])
    ahead = unit([0, np.sin(np.radians(trail)), -np.cos(np.radians(trail))])
    ahead = unit(ahead - out * np.dot(out, ahead))
    return np.array([x * LENGTH, y * LENGTH, z(d)]), out, ahead, np.cross(ahead, out) * np.sign(np.cross(ahead, out)[1])


PECTORAL = paired(0.176, 0.0560, 0.0330, 10.0, 3.0)
PELVIC = paired(0.345, 0.0470, 0.0270, 20.0, -4.0)


def underside(x, d):
    """Height of the lower face of the body at a place, in units."""
    ring = section(d)[5:][::-1]
    return float(np.interp(x, ring[:, 0], ring[:, 1]))


MOUTH = dict(front=0.0190, corner=0.0290, half=0.0300)
BARBEL = dict(x=0.0190, d=0.0080)


def mouth_at(x):
    """How far back the nearly straight mouth lies, in shares of the length, `x` likewise."""
    return MOUTH["front"] + (MOUTH["corner"] - MOUTH["front"]) * (np.abs(x) / MOUTH["half"]) ** 3.5


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, 2.3, 0))
    meshes = [model.bone("body", "root", middle_of(0.18))]
    for name, parent, d in zip(CHAIN[1:], CHAIN, JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    jaw = model.bone("jaw", "body", (0, 0.045 * LENGTH, z(0.075)))
    parts = fins()
    for name, parent, part in (("dorsal_fin_1", "middle", "dorsal_1"), ("dorsal_fin_2", "rear", "dorsal_2"), ("anal_fin", "rear", "anal")):
        d, y = parts[part].points["F"][:2] / LENGTH
        model.bone(name, parent, (0, y * LENGTH, z(d)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "middle", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])

    loft = Loft([section(d) for d in STATIONS], DENSITY, anchor=WIDEST)
    for flat, way in zip(loft.flat, WAY):
        flat[:, 0] = way * DENSITY
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat[:SPLIT]).min(axis=0)
    shift = np.array(LAYOUT["skin_back"]) - np.concatenate(loft.flat[SPLIT:]).min(axis=0) - corner
    loft.flat = [flat + shift if i >= SPLIT else flat for i, flat in enumerate(loft.flat)]
    joints = (0, FIRST_MIDDLE, FIRST_REAR, FIRST_TAIL, FIRST_TAIL_2, FIRST_CAUDAL, FIRST_TIP)

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        if i == SPLIT - 1:
            continue
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        skin(meshes[sum(i >= first for first in joints[1:])], points, flat, attrs, side, inside)

    ring, flat, girth = loft.rings[0], loft.flat[0], loft.girth[0]  # front of the snout
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 8)):
            body.add([ring[j] * (side, 1, 1) for j in corners], [flat[j] + corner + (0.6, 0) for j in corners], outward=(0, 0, -1), island="skin",
                     attrs=[(*ring[j], j, 0, girth[j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in zip(joints[1:], meshes[1:]):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * ring[WIDEST, 0]
        sleeve = Loft([(ring - centre) * (0.91, 0.97, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] + (DENSITY * reach, 0), loft.flat[index]]  # shows the skin behind it
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(POINTS - 1)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Lower jaw: a low plate below the head, whose front edge is the nearly straight line of the mouth.
    def jaw_uv(x, d):
        return LAYOUT["jaw"][0] + x * LENGTH * DENSITY, LAYOUT["jaw"][1] + (d - MOUTH["front"]) * LENGTH * DENSITY
    shares = (0.0, 0.0165, 0.0250, MOUTH["half"])
    lips = [(x, float(mouth_at(x))) for x in shares]
    roots = [(x * 1.02, 0.068) for x in shares]
    low = [np.array([x * LENGTH, underside(x * LENGTH, d) - fall, z(d)]) for (x, d), fall in zip(lips, (0.045, 0.045, 0.035, 0.015))]
    high = [p + (0, 0.26, 0.05) for p in low]
    rear = [np.array([x * LENGTH, underside(x * LENGTH, d) + 0.05, z(d)]) for x, d in roots]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a in range(3):
            places = [lips[a], lips[a + 1], roots[a + 1], roots[a]]
            jaw.add([p * flip for p in (low[a], low[a + 1], rear[a + 1], rear[a])], [jaw_uv(*p) for p in places], outward=(0, -1, 0), island="jaw", attrs=places, mirrored=side < 0)
            jaw.add([p * flip for p in (low[a], low[a + 1], high[a + 1], high[a])], [jaw_uv(*lips[j]) for j in (a, a + 1, a + 1, a)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Barbels: short three-sided thorns hanging from the inner corners of the nostrils.
    root = np.array([BARBEL["x"] * LENGTH, underside(BARBEL["x"] * LENGTH, BARBEL["d"]) + 0.08, z(BARBEL["d"])])
    tip = root + np.array([0.0005, -0.0100, 0.0045]) * LENGTH
    rim = [root + 0.075 * np.array([np.cos(a), 0, np.sin(a)]) for a in np.radians([90, 210, 330])]
    u, v = LAYOUT["barbel"]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a in range(3):
            body.add([p * flip for p in (rim[a], rim[(a + 1) % 3], tip)], [(u, v), (u + 5, v), (u + 2.5, v + 14)], inside=(root + tip) / 2 * flip, island="barbel",
                     attrs=[(0, 0), (1, 0), (0.5, 1)], mirrored=side < 0 or a > 0)

    # Eyes: very small low domes on the flank of the head, looking where that face looks.
    ring_a, ring_b = section(0.060), section(0.092)
    centre, normal, _, _ = frame_of([ring_a[3], ring_b[3], ring_b[4], ring_a[4]])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    along = unit(np.array([0, 0.08, 1.0]) - normal * np.dot(normal, [0, 0.08, 1.0]))
    up = np.cross(along, normal)
    up = up if up[1] > 0 else -up
    reach = np.array([EYE["long"], EYE["high"]]) * EYE_RIM
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a, b)

    angles = np.radians(np.arange(6) * 60)
    outer, inner = [eye_point(1.0, a, -0.03) for a in angles], [eye_point(0.66, a, 0.075) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)] + [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, FIRST_MIDDLE), "middle": (FIRST_MIDDLE, SPLIT - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_TAIL_2),
                                 "tail_2": (FIRST_TAIL_2, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, FIRST_TIP), "caudal_tip": (FIRST_TIP, len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.12)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0085)

    upright_frame = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal_root", "tail"), ("caudal_front", "tail_2"), ("caudal", "caudal_fin"), ("caudal_tip", "caudal_tip")):
        island = "caudal" if name in CAUDAL_PARTS else name
        sides = (1,) if island == "caudal" else (1, -1)
        parts[name].add_to(model.mesh(bone), upright_frame, DENSITY, LAYOUT[island], island, sides=sides)
        parts[name].add_to(model.far.setdefault(bone, Mesh()), upright_frame, DENSITY, LAYOUT[island], island, sides=(1,), borrowed=True, far=True)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        for side in ("right", "left"):
            bone, mirror = f"{name}_{side}", side == "left"
            parts[name].add_to(model.mesh(bone), frame, DENSITY, LAYOUT[name], name, sides=(1,), mirror=mirror)
            parts[name].add_to(model.mesh(bone), frame, UNDER_DENSITY, LAYOUT[f"{name}_under"], f"{name}_under", sides=(-1,), mirror=mirror)
            parts[name].add_to(model.far.setdefault(bone, Mesh()), frame, DENSITY, LAYOUT[name], name, sides=(1,), mirror=mirror, borrowed=True, far=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.14, 0.30, 0.44, 0.56, 0.66, 0.74, 0.82, 1.00],
                 [(174, 142, 90), (182, 150, 97), (194, 163, 109), (206, 177, 124), (214, 188, 138), (222, 201, 157), (230, 215, 180), (234, 222, 192), (235, 224, 197)])
SPOT = (58, 39, 27)
SIDEWAYS = 0.588  # from here on the pattern lies on flesh and fin of the tail alike, in a plain view from the side


def grain(a, b, seed):
    """The rough skin: single scales that catch a little more or less light, `a` and `b` in units."""
    fine = paintkit.cell_random(np.floor(a * DENSITY), np.floor(b * DENSITY), seed)
    return 0.040 * (noise(a * 9, b * 9, seed + 1) - 0.5) + 0.040 * (fine > 0.86) - 0.025 * (fine < 0.12)


def clouds(a, b, seed):
    """Faint, large changes of the tone of the skin."""
    return 0.08 * (noise(a * 0.42, b * 0.55, seed) - 0.5) + 0.06 * (noise(a * 1.3, b * 1.6, seed + 1) - 0.5)


def belly_colour(t):
    """Form as well as colour: light on the shoulder of the back, a turn into shadow low on the flank."""
    shade = np.interp(t, [0.0, 0.05, 0.18, 0.32, 0.50, 0.66, 0.76, 0.86, 1.0], [0.95, 0.98, 1.04, 1.04, 1.0, 0.95, 0.95, 0.99, 1.0])
    return ramp(t, *BACK_TO_BELLY) * shade[..., None]


def girth_at(d):
    """Way from the middle of the back to that of the belly, in shares of the length."""
    return np.hypot(*np.diff(section(d)[:, :2], axis=0).T).sum() / LENGTH


def scatter(low, high, spacing, inside, seed):
    """Spots spread evenly but without rows over a rectangle: (p, q, room), where `spacing` is the distance they keep.
    First dropped at random where there is room, then pushed apart a little."""
    chance = np.random.default_rng(seed)
    spots = np.zeros((0, 3))
    for _ in range(9000):
        p, q = chance.uniform(low, high)
        room = float(spacing(p, q))
        if room <= 0 or not inside(p, q):
            continue
        if len(spots) and (np.hypot(spots[:, 0] - p, spots[:, 1] - q) < 0.46 * (spots[:, 2] + room)).any():
            continue
        spots = np.vstack([spots, (p, q, room)])
    for _ in range(12):
        away = spots[:, None, :2] - spots[None, :, :2]
        gap = np.hypot(away[..., 0], away[..., 1]) + np.eye(len(spots))
        push = np.clip(0.5 * (spots[:, None, 2] + spots[None, :, 2]) * 1.12 - gap, 0, None) * (1 - np.eye(len(spots)))
        spots[:, :2] += 0.18 * (away / gap[..., None] * push[..., None]).sum(axis=1)
    return spots


def add_spots(colour, a, b, spots, share, seed, strength=1.0):
    """Paints crisp blots, each with its own size, slant and slightly longer than wide across the body."""
    chance = np.random.default_rng(seed)
    nearest = np.full(np.shape(a), np.inf)
    depth = np.ones(np.shape(a))
    for p, q, room in spots:
        size, long, slant, dark = room * share * chance.uniform(0.80, 1.14), chance.uniform(1.0, 1.42), chance.uniform(-0.45, 0.45), chance.uniform(0.84, 1.0)
        da, db = a - p, b - q
        across, down = da * np.cos(slant) + db * np.sin(slant), db * np.cos(slant) - da * np.sin(slant)
        away = np.hypot(across * long ** 0.5, down / long ** 0.5) / size
        depth = np.where(away < nearest, dark, depth)
        nearest = np.minimum(nearest, away)
    # a slightly darker skin around each blot, then the blot itself, darkest in its middle
    colour = colour * (1 - 0.10 * step(1.7, 1.1, nearest))[..., None]
    blot = np.asarray(SPOT) * (1 + 0.22 * step(0.35, 1.0, nearest))[..., None]
    return mix(colour, blot, 0.93 * strength * depth * step(1.13, 0.90, nearest))


def skin_spots(tail):
    """Those of head and trunk by the way down the skin, those of the tail by their height."""
    def spacing(d, s):
        share = s / girth_at(d)
        room = np.interp(d, [0.024, 0.060, 0.105, 0.160, 0.250, 0.420, 0.560], [0.0060, 0.0084, 0.0118, 0.0158, 0.0188, 0.0180, 0.0160])
        return room * np.interp(share, [0.0, 0.10, 0.34, 0.56, 0.66], [0.86, 0.88, 1.0, 1.0, 0.72])

    def on_trunk(d, s):
        share = s / girth_at(d)
        if paintkit.cell_random(d * 4000, s * 4000, 3) > np.interp(d, [0.024, 0.066], [0.10, 1.0]):
            return False  # they thin out towards the plain snout
        if 0.137 < d < 0.187 and ways(d, 0.068) < s < ways(d, 0.028):
            return False  # the gill slits
        if np.hypot((d - EYE["d"]) / 0.0105, (s - ways(EYE["d"], EYE["y"])) / 0.0095) < 1 or np.hypot((d - SPIRACLE["d"]) / 0.0075, (s - ways(SPIRACLE["d"], SPIRACLE["y"])) / 0.0115) < 1:
            return False
        return share < np.interp(d, [0.026, 0.080, 0.150, 0.300, 0.450, 0.590], [0.30, 0.52, 0.61, 0.655, 0.66, 0.80])
    trunk = scatter((0.026, 0.0), (SIDEWAYS - 0.002, 0.19), spacing, on_trunk, 5)
    trunk = trunk[(trunk[:, 0] < SIDEWAYS) & (trunk[:, 1] > -0.002)]
    trunk[:, 1] = clear_of_back(trunk[:, 1], trunk[:, 2])
    # where the two patterns meet, those of the tail have the right of way
    return np.array([spot for spot in trunk if np.hypot(tail[:, 0] - spot[0], tail[:, 1] - side_height(spot[0], spot[1])).min() > 0.0125])


def clear_of_back(way, room):
    """The flanks mirror each other, so a spot at the middle of the back lies right on it or well beside it, or it would be a double one."""
    beside = 0.46 * room
    return np.where(way < 0.45 * beside, 0.0, np.maximum(way, beside))


def side_height(d, way):
    """Height in a view from the side at which the skin shows the pattern of the tail. It follows the way down the skin,
    evenly from back to belly, so that nothing smears over the narrow back."""
    girth = np.interp(d, STATIONS, [girth_at(at) for at in STATIONS])
    return top(d) - way / girth * (top(d) - bot(d))


def ways(d, y):
    """Way down the skin from the middle of the back to a height, in shares of the length."""
    ring = section(d)[:, :2] / LENGTH
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ring, axis=0).T))])
    return float(np.interp(-y, -ring[:, 1], arc))


def tail_spots(parts):
    edge = [point / LENGTH for point in parts["caudal"].outline]

    def spacing(d, y):
        return np.interp(d, [0.60, 0.75, 0.90, 1.0], [0.0160, 0.0150, 0.0132, 0.0115]) * np.interp((y - bot(d)) / 0.03, [-1.2, 0.0], [0.80, 1.0])
    spots = scatter((SIDEWAYS + 0.004, 0.035), (1.0, 0.172), spacing, lambda d, y: within(d, y, edge) and polyline_distance(np.array(d), np.array(y), edge)[0] > 0.0038, 8)
    below = top(spots[:, 0]) - spots[:, 1]
    spots[:, 1] = np.where(below > -0.003, top(spots[:, 0]) - clear_of_back(below, spots[:, 2]), spots[:, 1])
    return spots


def within(p, q, outline):
    """Whether a point lies in a polygon."""
    inside = False
    for (ap, aq), (bp, bq) in zip(outline, outline[1:] + outline[:1]):
        if (aq > q) != (bq > q) and p < (bp - ap) * (q - aq) / (bq - aq) + ap:
            inside = not inside
    return inside


def paint_plain_skin(attrs, girths):
    """The skin with its form, slits and openings, but without spots."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d / LENGTH + 0.5
    round_ = t * np.interp(ring, np.arange(len(girths)), girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)
    dy = y / LENGTH

    # The tip of the snout has no dark ridge, and the flesh in the tail fin no pale underside of its own.
    place = t * np.interp(d, [0.0, 0.010, 0.030, 0.560, 0.700], [0.72, 0.90, 1.0, 1.0, 0.62])
    colour = belly_colour(np.maximum(place, np.interp(d, [0.0, 0.030, 0.180], [0.24, 0.18, 0.0])))
    fade = np.interp(t, [0.6, 0.85], [1.0, 0.5])
    colour *= (1 + fade * (clouds(along, round_, 1) + grain(along, round_, 5)))[..., None]

    # The ridges: a pale crest, a hollow in shadow below it.
    strong = np.interp(d, [0.10, 0.20, 0.55, 0.72], [0, 1, 1, 0])
    for crest in (0, 2, 4):
        colour *= (1 + 0.13 * strong * step(0.22, 0.05, np.abs(k - crest)))[..., None]
        colour *= (1 - 0.10 * strong * step(0.10, 0.45, k - crest) * step(1.25, 0.55, k - crest))[..., None]

    # Head: a hollow before and below the eye, a brow over it, the large upright spiracle just behind it.
    flank = (k > 1) & (k < 7)
    eye = np.hypot((d - EYE["d"]) / 0.0150, (dy - EYE["y"]) / 0.0105)
    colour *= (1 - 0.13 * step(1.0, 0.45, eye) * flank)[..., None]
    brow = np.hypot((d - EYE["d"]) / 0.0180, (dy - EYE["y"] - 0.0110) / 0.0042)
    colour *= (1 + 0.08 * step(1.0, 0.4, brow) * flank)[..., None]
    spiracle = np.hypot((d - SPIRACLE["d"]) / SPIRACLE["long"], (dy - SPIRACLE["y"]) / SPIRACLE["high"])
    colour = mix(colour, (226, 200, 154), 0.75 * step(1.75, 1.35, spiracle) * flank)
    colour = mix(colour, (52, 36, 28), 0.95 * step(1.12, 0.85, spiracle) * flank)
    snout = np.hypot(d / 0.050, (dy - 0.058) / 0.036)
    colour *= (1 - 0.07 * step(1.0, 0.3, snout))[..., None]

    # Five gill slits before and above the root of the pectoral fin, each with a paler flap in front of it.
    for i, at in enumerate(GILLS):
        base, height = (0.0300, 0.0310, 0.0330, 0.0380, 0.0420)[i], (0.0290, 0.0310, 0.0310, 0.0280, 0.0250)[i]
        up = (dy - base) / height
        line = at + 0.0045 * np.clip(up, 0, 1) ** 2 - 0.0025 * up
        inside = step(0, 0.10, up) * step(1, 0.90, up) * flank
        front = 0.0068 if i < 4 else 0.0030
        colour *= (1 + 0.07 * inside * (d < line) * step(front, 0.0010, line - d))[..., None]
        colour = mix(colour, (84, 60, 42), 0.72 * inside * step(0.0019, 0.0008, np.abs(d - line - 0.0008)))

    # Soft shadow behind the root of the pectoral fin, at the pelvic fins and along the foot of the fins on the back.
    for at, high, long in ((0.232, 0.0290, 0.050), (0.390, 0.0300, 0.045)):
        root = np.hypot((d - at) / long, (dy - high) / 0.0100)
        colour *= (1 - 0.15 * step(1.0, 0.45, root) * flank)[..., None]
    for a, b in ((0.330, 0.420), (0.455, 0.510)):
        colour *= (1 - 0.12 * step(0.75, 0.25, round_) * step(a - 0.012, a + 0.012, d) * step(b + 0.012, b - 0.008, d))[..., None]
    return colour


def paint_under_head(colour, attrs):
    """Nostrils with a pale rim, the groove from each to the mouth and the dark line of the mouth."""
    dx, d, k = attrs[..., 0] / LENGTH, attrs[..., 2] / LENGTH + 0.5, attrs[..., 3]
    below = k > 4.6
    nostril = np.hypot((dx - 0.0235) / 0.0046, (d - 0.0085) / 0.0032)
    colour = mix(colour, (232, 210, 176), 0.65 * step(1.75, 1.2, nostril) * below)
    colour = mix(colour, (70, 48, 38), 0.85 * step(1.05, 0.6, nostril) * below)
    groove, _ = polyline_distance(dx, d, [(0.0200, 0.0110), (0.0205, 0.0185)])
    colour = mix(colour, (112, 82, 62), 0.65 * below * step(0.0020, 0.0008, groove))
    furrow, _ = polyline_distance(dx, d, [(0.0300, 0.0300), (0.0345, 0.0270), (0.0350, 0.0220)])
    colour = mix(colour, (128, 96, 72), 0.6 * (k > 4.2) * step(0.0022, 0.0008, furrow))
    arc = mouth_at(dx)
    gape = below & (dx < MOUTH["half"] + 0.0015) & (d > arc - 0.0022) & (d < arc + 0.0070)
    return np.where(gape[..., None], (84, 52, 46), colour)


def paint_skin(attrs, girths, parts):
    d, ring, t = attrs[..., 2] / LENGTH + 0.5, attrs[..., 4], attrs[..., 5]
    colour = paint_plain_skin(attrs, girths)
    way = t * np.interp(ring, np.arange(len(girths)), girths) / LENGTH
    colour = add_spots(colour, d, way, skin_spots(tail_spots(parts)), 0.380, 31, np.interp(d, [0.024, 0.075], [0.40, 1.0]))
    on_tail = d > SIDEWAYS - 0.012
    colour = np.where(on_tail[..., None], add_spots(colour, d, side_height(d, way), tail_spots(parts), 0.345, 32), colour)
    return paint_under_head(colour, attrs)


# The young: nearly black, with white bars over the back, drops along the tail and rows of spots between them.
DARK, WHITE = (47, 35, 31), (240, 231, 204)
BARS = ((0.120, 0.0050, 0.40), (0.168, 0.0058, 0.52), (0.222, 0.0062, 0.45), (0.276, 0.0060, 0.55), (0.330, 0.0062, 0.52), (0.383, 0.0062, 0.52), (0.432, 0.0066, 0.50),
        (0.478, 0.0068, 0.50), (0.524, 0.0070, 0.52), (0.568, 0.0070, 0.55))  # place, half width, how far down the girth
DROPS = np.arange(0.612, 0.985, 0.0405)


def young_marks(d, way, t):
    """Bars and spots of head and trunk, 0..1; they waver a little on their way down and end in a rounded drop."""
    marks = np.zeros(np.shape(d))
    for i, (at, half, reach) in enumerate(BARS):
        lean = 0.0085 * np.sin(way * 62 + 2.3 * i) * step(0.0, 0.03, way) + (0.10 if i % 2 else -0.05) * way
        wide = 1.25 * half * (0.78 + 0.42 * np.clip(t / reach, 0, 1) ** 2 - 0.15 * np.sin(way * 95 + i))
        end = np.clip((t - reach + 0.06) / 0.06, 0, 2)
        marks = np.maximum(marks, step(1.12, 0.88, np.hypot(np.abs(d - at - lean) / wide, end)))
    # spots in rows between and below the bars
    ends = [b[0] for b in BARS]
    spots = []
    for i, (a, b) in enumerate(zip(ends, ends[1:])):
        if b > 0.56:
            break  # there the drops of the tail begin
        girth = girth_at((a + b) / 2)
        spots += [((a + b) / 2 + 0.004, 0.27 * girth, 0.0044), ((a + b) / 2 + 0.002, 0.47 * girth, 0.0052), ((a + b) / 2 - 0.004, 0.625 * girth, 0.0062), (b, 0.665 * girth, 0.0052)]
    spots += [(0.072, 0.020, 0.0030), (0.094, 0.034, 0.0036), (0.099, 0.012, 0.0032), (0.108, 0.080, 0.0042), (0.055, 0.041, 0.0028), (0.128, 0.076, 0.0042)]
    for p, q, size in spots:
        marks = np.maximum(marks, step(1.15, 0.85, np.hypot(d - p, (way - q) / 1.25) / size))
    return marks


def young_tail_marks(d, y):
    """Drops from the upper edge of the tail, small spots along its middle and the lower band."""
    marks = np.zeros(np.shape(d))
    for i, at in enumerate(DROPS):
        shrink = np.interp(at, [0.6, 0.98], [1.0, 0.62])
        middle = float(0.62 * top(at) + 0.38 * bot(at)) + 0.004 * shrink
        marks = np.maximum(marks, step(1.12, 0.88, np.hypot((d - at) / (0.0068 * shrink), (y - middle) / (0.0185 * shrink))))
        floor = np.interp(at, [0.60, 0.636, 0.70, 0.85, 0.946, 0.986], [0.059, 0.0385, 0.048, 0.085, 0.1165, 0.130])
        between = at + 0.020
        for share, size in ((0.60, 0.0052), (0.22, 0.0046)):
            height = floor + share * (float(bot(between)) - floor) + 0.003
            marks = np.maximum(marks, step(1.15, 0.85, np.hypot(d - between - (0.006 if share > 0.5 else -0.007), y - height) / (size * shrink)))
    return marks


YOUNG_SPOTS = {
    "pectoral": [(0.018, -0.022, 0.0050), (0.022, -0.062, 0.0060), (0.050, -0.036, 0.0060), (0.056, -0.080, 0.0064), (0.084, -0.056, 0.0062), (0.090, -0.098, 0.0060),
                 (0.116, -0.074, 0.0058), (0.134, -0.096, 0.0048), (0.026, -0.096, 0.0048)],
    "pelvic": [(0.014, -0.026, 0.0048), (0.036, -0.044, 0.0052), (0.014, -0.062, 0.0048), (0.042, -0.066, 0.0040)],
    "dorsal_1": [(0.3995, 0.196, 0.0062), (0.408, 0.168, 0.0048)],
    "dorsal_2": [(0.4985, 0.158, 0.0050)],
    "anal": [(0.535, 0.036, 0.0052), (0.555, 0.022, 0.0050)],
}


def dark_skin(colour, pale=0.0):
    """The colours of the adult turned into those of the young, `pale` where the underside stays light."""
    form = colour.mean(axis=-1, keepdims=True) / 160
    dark = np.asarray(DARK) * (0.55 + 0.45 * form)
    return mix(dark, colour * (0.93, 0.90, 0.88), pale)


def paint_young_skin(attrs, girths):
    d, ring, t = attrs[..., 2] / LENGTH + 0.5, attrs[..., 4], attrs[..., 5]
    plain = paint_plain_skin(attrs, girths)
    way = t * np.interp(ring, np.arange(len(girths)), girths) / LENGTH
    pale = step(0.70, 0.80, t + 0.03 * (noise(d * 90, way * 90, 61) - 0.5)) * step(0.575, 0.50, d)
    colour = dark_skin(plain, pale)
    marks = np.where(d < SIDEWAYS, young_marks(d, way, t), young_tail_marks(d, side_height(d, way)))
    form = np.clip(plain.mean(axis=-1, keepdims=True) / 165, 0.88, 1.06)
    colour = mix(colour, np.asarray(WHITE) * form, 0.96 * marks)
    return paint_under_head(colour, attrs)


def paint_young_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    plain = paint_plain_fin(name, attrs, part)
    if name.endswith("_under"):
        edge, _ = polyline_distance(p, q, [point / LENGTH for point in part.outline])
        return dark_skin(plain, 0.9 * step(0.004, 0.022, edge) + 0.1)
    colour = dark_skin(plain)
    if name == "caudal":
        marks = young_tail_marks(p, q)
    else:
        marks = np.zeros(np.shape(p))
        for a, b, size in YOUNG_SPOTS[name]:
            marks = np.maximum(marks, step(1.15, 0.85, np.hypot(p - a, q - b) / size))
        if name.startswith("dorsal"):  # the bars of the back climb the fins
            marks = np.maximum(marks, young_marks(p, 0 * p, np.clip((q - top(p)) / 0.085, 0, 1)))
    return mix(colour, WHITE, 0.94 * marks)


def paint_jaw(attrs, girths):
    x, d = attrs[..., 0], attrs[..., 1]
    colour = belly_colour(1 - x * LENGTH / np.interp(d, STATIONS, girths))
    behind = d - mouth_at(x)
    colour = mix(colour, (222, 196, 162), 0.35 * step(0.0090, 0.0040, behind))  # the pale lip
    return colour * (1 - 0.10 * step(0.0025, 0.0, np.abs(behind - 0.0120)))[..., None]


def paint_eye(attrs):
    """A tiny pale eye with a dark level slit, in a dark fold of skin."""
    a, b = attrs[..., 0], attrs[..., 1]
    rim = np.hypot(a / EYE["long"], b / EYE["high"])
    colour = ramp(b / EYE["high"], [-1, 0.2, 1.0], [(214, 206, 180), (196, 186, 158), (146, 130, 104)])
    pupil = np.hypot(a / (0.55 * EYE["long"]), (b + 0.05 * a) / (0.36 * EYE["high"])) < 1
    colour = np.where(pupil[..., None], (24, 21, 22), colour)
    colour = np.where((rim > 0.90)[..., None], (66, 48, 36), colour)
    return np.where((rim > 1.10)[..., None], (150, 122, 82), colour)


def paint_barbel(attrs):
    return ramp(attrs[..., 1], [0, 0.35, 1], [(190, 160, 114), (196, 168, 122), (204, 178, 134)])


def paint_plain_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    edge, _ = polyline_distance(p, q, [point / LENGTH for point in part.outline])
    low, high = part.low / LENGTH, part.high / LENGTH
    a, b, seed = p * LENGTH, q * LENGTH, 20 + 7 * len(name)
    if name.endswith("_under"):
        colour = ramp(np.clip(p / high[0], 0, 1), [0, 0.5, 1.0], [(234, 221, 192), (226, 211, 180), (208, 190, 156)])
        colour = mix(colour, (164, 140, 106), 0.45 * step(0.014, 0.002, edge) * (p > 0.004))
        return colour * (1 + 0.025 * (noise(a * 2.5, b * 2.5, seed) - 0.5))[..., None]
    if name in ("pectoral", "pelvic"):
        colour = ramp(np.clip(p / high[0], 0, 1), [0, 0.25, 0.7, 1.0], [(196, 166, 114), (190, 159, 107), (183, 151, 99), (176, 143, 92)])
        rays = np.arctan2(q - 0.030, p + 0.060) * 46
        behind = step(-0.01, -0.09, q + 0.45 * p)
    elif name == "caudal":
        # as the flesh it surrounds, and paler towards the lower edge of the band
        colour = ramp(q - 0.5 * (top(p) + bot(p)), [-0.060, -0.030, -0.012, 0.004, 0.018, 0.03], [(218, 194, 146), (212, 186, 136), (206, 178, 126), (198, 168, 115), (186, 154, 101), (176, 143, 92)])
        rays = (p - 0.55 * (0.5 * (top(p) + bot(p)) - q)) * 210
        behind = step(0.0, -0.045, q - 0.5 * (top(p) + bot(p)))
        colour *= (1 - 0.22 * step(0.955, 0.995, p))[..., None]  # the lobe behind the notch is dark
    else:
        height = np.abs(q - (bot(p) if name == "anal" else top(p))) / 0.066
        colour = ramp(height, [0, 0.3, 0.7, 1.0], [(222, 201, 157), (216, 192, 146), (208, 181, 133), (198, 169, 120)] if name == "anal" else [(180, 148, 96), (190, 159, 106), (200, 170, 117), (206, 177, 125)])
        rays = (p - 0.45 * np.abs(q - low[1])) * 200
        behind = step(0.35, 1.0, (p - low[0]) / (high[0] - low[0]))
    colour *= (1 + clouds(a, b, seed) + grain(a, b, seed + 3))[..., None]
    # rays of horn show faintly in the thin hind part; the edge itself is worn and paler
    colour *= (1 + 0.026 * behind * np.sin(rays * 2 * np.pi / 3.2) * step(0.002, 0.010, edge))[..., None]
    return mix(colour, (222, 196, 146), 0.30 * step(0.0030, 0.0010, edge))


FIN_SPACING = {"dorsal_1": 0.0160, "dorsal_2": 0.0140, "anal": 0.0160, "pectoral": 0.0148, "pelvic": 0.0145}


def paint_fin(name, attrs, part, parts):
    colour, p, q = paint_plain_fin(name, attrs, part), attrs[..., 0], attrs[..., 1]
    if name == "caudal":
        return add_spots(colour, p, q, tail_spots(parts), 0.345, 32)
    if name not in FIN_SPACING:
        return colour
    edge, low, high = [point / LENGTH for point in part.outline], part.low / LENGTH, part.high / LENGTH

    def spacing(a, b):  # smaller and denser towards the tips of the paired fins
        return FIN_SPACING[name] * (np.interp(a / high[0], [0.1, 1.0], [1.05, 0.66]) if name in ("pectoral", "pelvic") else 1.0)

    def inside(a, b):
        hidden = name.startswith("dorsal") and b < top(a) + 0.002 or name == "anal" and b > bot(a) - 0.006
        return within(a, b, edge) and not hidden and polyline_distance(np.array(a), np.array(b), edge)[0] > 0.0042
    return add_spots(colour, p, q, scatter(low, high, spacing, inside, 40 + len(name)), 0.330, 41)


def paint(model, parts, young=False):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    girths = [girth_at(d) * LENGTH for d in STATIONS]

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs[mask][None])[0]
        alpha[mask] = True
    show("skin", lambda attrs: paint_young_skin(attrs, girths) if young else paint_skin(attrs, girths, parts))
    show("jaw", lambda attrs: dark_skin(paint_jaw(attrs, girths), 1.0) if young else paint_jaw(attrs, girths))
    show("eye", paint_eye)
    show("barbel", paint_barbel)
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        part = parts[island.removesuffix("_under")]
        show(island, lambda attrs: paint_young_fin(island, attrs, part) if young else paint_fin(island, attrs, part, parts))
    return paintkit.bleed(colour, alpha, 2)


# ---------------------------------------------------------------------------------------------
# Animations.

ENDS = (0.0, *JOINTS, 1.0)


def undulate(clip, amplitude, wave):
    """A wave travels down the body: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the sideways swing at places along the length, in shares of it, `wave` the wavelength."""
    def swing(d, phase):
        return np.interp(d, *amplitude) * np.sin(2 * np.pi * (phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        return -np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(CHAIN):
        clip.rotate(bone, lambda phase, i=index: (0, heading(i, phase) - (heading(i - 1, phase) if i else 0), 0))
    # animated positions count X the other way round
    clip.track("root", "position", lambda phase: (-LENGTH * (swing(0.0, phase) * 0.40 + swing(JOINTS[0], phase) * 0.60), 0.0, 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))

    # Hovering just above the ground: slight slow waves in the long tail, the pectoral fins held out and hardly moving.
    idle = animkit.Clip(4.0, 48)
    undulate(idle, ([0, 0.2, 0.43, 0.7, 1.0], [0.003, 0.003, 0.008, 0.022, 0.044]), 0.95)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (4 + 2.5 * sine(phase, 1, 90 - 60 * s))))
    idle.rotate("jaw", lambda phase: (0.3 + 1.8 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    clips["idle"] = idle

    # Cruising, 0.6 beats a second: supple as an eel, the wave grows large in the tail.
    swim = animkit.Clip(1.667, 32)
    undulate(swim, ([0, 0.2, 0.43, 0.7, 1.0], [0.018, 0.014, 0.034, 0.078, 0.125]), 0.92)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (7 + 1.5 * sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 4))
    clips["swim"] = swim

    dart = animkit.Clip(0.556, 22)
    undulate(dart, ([0, 0.2, 0.43, 0.7, 1.0], [0.026, 0.020, 0.046, 0.094, 0.142]), 0.95)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 38, sign * 4))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 12, sign * 5))
    clips["dart"] = dart

    # Out of the water, on its left side: heavy beats that lift the tail and let it fall, then a short pause.
    flop = animkit.Clip(2.8, 56)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.30) + 0.12 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.45 + 1.0 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 4), ("middle", -9), ("rear", -11), ("tail", -9), ("tail_2", -9), ("caudal_fin", -9), ("caudal_tip", -8)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 7 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))  # pressed flat between body and ground
    flop.hold("pelvic_left", "scale", (0.35, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 24 - 14 * max(0.0, curl(phase)), -12))
    clips["flop"] = flop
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(4, 2, 0.4)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(shark, fin_parts, young=True))
