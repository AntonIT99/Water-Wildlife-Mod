"""Nurse shark (Ginglymostoma cirratum): model, texture and animations.

    python tools/species/nurse_shark.py            writes the asset files, with a second texture for the young
    python tools/species/nurse_shark.py --layout   writes a texture that shows the layout instead

An adult of 240 cm total length at real size: 16 units to the block, so 38.4 units from the snout to the tip
of the tail fin. Proportions are shares of that length, `d` behind the tip of the snout and `y` above the
ground, measured on photographs of living animals from the side, breadths on photographs from above and from
the front. It is a shark of the bottom: its flat belly lies just above y = 0 and the pectoral fins touch it. The young, up to about 60 cm,
are greyer and wear small black spots, each in a paler ring.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "nurse_shark"
WIDTH, HEIGHT = 512, 512
DENSITY = 23        # texels per unit
UNDER_DENSITY = 20  # the plain undersides of the paired fins need less
EYE_DENSITY = 60
LENGTH = 38.4


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0600, 0.0470, 0.0125),
    (0.006, 0.0700, 0.0370, 0.0345),
    (0.018, 0.0790, 0.0305, 0.0505),
    (0.036, 0.0855, 0.0245, 0.0635),
    (0.060, 0.0915, 0.0190, 0.0730),
    (0.090, 0.0985, 0.0135, 0.0795),
    (0.125, 0.1070, 0.0090, 0.0820),
    (0.165, 0.1155, 0.0060, 0.0805),
    (0.215, 0.1240, 0.0052, 0.0755),
    (0.280, 0.1320, 0.0052, 0.0685),
    (0.355, 0.1350, 0.0052, 0.0630),
    (0.430, 0.1310, 0.0080, 0.0550),
    (0.500, 0.1215, 0.0165, 0.0440),
    (0.565, 0.1115, 0.0275, 0.0345),
    (0.630, 0.1040, 0.0370, 0.0270),
    (0.700, 0.0995, 0.0450, 0.0200),
    (0.755, 0.1010, 0.0550, 0.0150),
    (0.830, 0.1075, 0.0745, 0.0095),
    (0.890, 0.1140, 0.0900, 0.0060),
    (0.965, 0.1225, 0.1120, 0.0015),
])
JOINTS = (0.280, 0.430, 0.565, 0.700, 0.830)  # body | middle | rear | tail | tail fin | its hind half
CHAIN = ("body", "middle", "rear", "tail", "caudal_fin", "caudal_tip")
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The head is broad and low, flat below and widest
# low down; the belly is flat, as the animal lies on it.
SNOUT_SHAPE = [(0.42, 0.045), (0.76, 0.17), (0.95, 0.37), (1.00, 0.60), (0.92, 0.80), (0.68, 0.95), (0.35, 1.00)]
HEAD_SHAPE = [(0.40, 0.030), (0.73, 0.135), (0.93, 0.33), (1.00, 0.59), (0.93, 0.80), (0.70, 0.95), (0.36, 1.00)]
BODY_SHAPE = [(0.37, 0.030), (0.69, 0.130), (0.90, 0.30), (1.00, 0.53), (0.94, 0.76), (0.71, 0.94), (0.37, 1.00)]
TAIL_SHAPE = [(0.40, 0.045), (0.73, 0.170), (0.92, 0.33), (1.00, 0.52), (0.92, 0.71), (0.70, 0.88), (0.36, 0.98)]
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk and tail."""
    stops, shapes = [0.02, 0.07, 0.15, 0.28, 0.43, 0.60], np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, TAIL_SHAPE])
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
FIRST_MIDDLE, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL, FIRST_TIP = FRONT.index(JOINTS[0]), SPLIT, *(SPLIT + BACK.index(joint) for joint in JOINTS[2:])

EYE = dict(d=0.0650, y=0.0600, long=0.190, high=0.140)  # half axes in units
EYE_RIM = 1.25

LAYOUT = {"skin": (3, 3), "skin_back": (20, 183), "caudal": (244, 268), "pectoral": (156, 320), "dorsal_1": (375, 308), "pectoral_under": (50, 348), "pelvic": (418, 20),
          "dorsal_2": (419, 88), "anal": (418, 164), "pelvic_under": (325, 365), "jaw": (383, 403), "eye": (19, 18), "barbel": (457, 20)}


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


CAUDAL_EDGE = "E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 E13 E14 E15 E16 E17"


def fins():
    sink = 0.010

    def stand(d, thick, down=False):
        """A point of the base of a fin on the midline, sunk into the body."""
        return d, float(bot(d) + sink if down else top(d) - sink), thick

    def upright(points, down=False):
        """The free edge, from places along the length and heights over the outline of the body."""
        return {f"E{i}": (d, float(bot(d) - h if down else top(d) + h), 0.0) for i, (d, h) in enumerate(points, 1)}

    dorsal_1 = {"F": stand(0.434, 0.0), "M": stand(0.492, 0.0110), "R": stand(0.545, 0.0040),
                **upright([(0.476, 0.0420), (0.506, 0.0835), (0.518, 0.0975), (0.530, 0.1020), (0.541, 0.0930), (0.5425, 0.0580), (0.549, 0.0250), (0.562, 0.0065)])}
    dorsal_2 = {"F": stand(0.572, 0.0), "M": stand(0.617, 0.0080), "R": stand(0.658, 0.0030),
                **upright([(0.605, 0.0330), (0.630, 0.0620), (0.642, 0.0700), (0.654, 0.0640), (0.657, 0.0340), (0.672, 0.0050)])}
    anal = {"F": stand(0.622, 0.0, True), "M": stand(0.658, 0.0060, True), "R": stand(0.690, 0.0020, True),
            **upright([(0.648, 0.0240), (0.668, 0.0395), (0.682, 0.0425), (0.694, 0.0350), (0.703, 0.0060)], down=True)}
    axis = lambda d: (d, float((top(d) + bot(d)) / 2), 0.0)
    # The tail fin is low and long: a narrow seam above the flesh, a rounded corner instead of a lower lobe, a notch before the tip.
    caudal = {"A0": axis(0.706), "A1": axis(0.830), "A2": axis(0.900),
              "E1": (0.704, 0.0460, 0), "E2": (0.726, 0.0300, 0), "E3": (0.744, 0.0195, 0), "E4": (0.758, 0.0185, 0), "E5": (0.775, 0.0265, 0),
              "E6": (0.830, 0.0520, 0), "E7": (0.895, 0.0780, 0), "E8": (0.944, 0.1020, 0), "E9": (0.957, 0.0980, 0), "E10": (0.982, 0.1060, 0),
              "E11": (0.997, 0.1240, 0), "E12": (1.000, 0.1360, 0), "E13": (0.990, 0.1395, 0), "E14": (0.930, 0.1330, 0), "E15": (0.830, 0.1185, 0),
              "E16": (0.750, 0.1080, 0), "E17": (0.706, 0.0980, 0)}
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.022, 0.006, 0.0050), "B1": (-0.022, -0.034, 0.0100), "B2": (-0.022, -0.078, 0.0040), "M": (0.050, -0.056, 0.0050),
                "E1": (0.036, -0.013, 0), "E2": (0.082, -0.039, 0), "E3": (0.117, -0.068, 0), "E4": (0.134, -0.094, 0), "E5": (0.134, -0.112, 0),
                "E6": (0.119, -0.122, 0), "E7": (0.056, -0.106, 0), "E8": (0.012, -0.108, 0), "E9": (-0.004, -0.098, 0)}
    pelvic = {"B0": (-0.020, 0.006, 0.0030), "B1": (-0.020, -0.034, 0.0070), "B2": (-0.020, -0.074, 0.0020),
              "E1": (0.027, -0.020, 0), "E2": (0.046, -0.044, 0), "E3": (0.048, -0.060, 0), "E4": (0.036, -0.075, 0), "E5": (0.004, -0.094, 0)}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 E6 E7", "M E7 E8 R"], ["F E3 E5 R"], "F E1 E2 E3 E4 E5 E6 E7 E8"),
        "dorsal_2": Wedge(dorsal_2, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 E6 R"], ["F E2 E4 R"], "F E1 E2 E3 E4 E5 E6"),
        "anal": Wedge(anal, ["F E1 E2 M", "M E2 E3 E4", "M E4 E5 R"], ["F E2 E4 R"], "F E1 E2 E3 E4 E5"),
        # The long tail fin bends once more in its middle, along the line E15 A1 E6; both halves share one picture.
        "caudal": Wedge(caudal, ["A0 E1 E2 E3", "A0 E3 E4 A1", "A1 E4 E5 E6", "A0 A1 E15 E16", "A0 E16 E17"], ["E17 E1 E4 E6", "E17 E6 E15"], CAUDAL_EDGE),
        "caudal_tip": Wedge(caudal, ["A1 E6 E7 A2", "A2 E7 E8", "A2 E8 E9 E10", "A2 E10 E11 E12", "A2 E12 E13 E14", "A1 A2 E14 E15"],
                            ["E15 E6 E7 E14", "E14 E7 E10", "E14 E10 E12 E13"], CAUDAL_EDGE),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "M E1 E2", "M E2 E3 E4", "M E4 E5 E6", "M E6 E7 E8", "B1 M E8 E9", "B1 E9 B2"], ["B0 E2 E4 E6", "B0 E6 E8 B2"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9 B2"),
        "pelvic": Wedge(pelvic, ["B0 E1 B1", "B1 E1 E2 E3", "B1 E3 E4 E5", "B1 E5 B2"], ["B0 E2 E4 E5", "B0 E5 B2"], "B0 E1 E2 E3 E4 E5"),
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


PECTORAL = paired(0.166, 0.0745, 0.0290, 9.0, 3.0)
PELVIC = paired(0.436, 0.0440, 0.0230, 16.0, 2.0)


def underside(x, d):
    """Height of the lower face of the body at a place, in units."""
    ring = section(d)[5:][::-1]
    return float(np.interp(x, ring[:, 0], ring[:, 1]))


MOUTH = dict(front=0.0165, corner=0.0330, half=0.0370)
BARBEL = dict(x=0.0170, d=0.0085)


def mouth_at(x):
    """How far back the nearly straight mouth lies, in shares of the length, `x` likewise."""
    return MOUTH["front"] + (MOUTH["corner"] - MOUTH["front"]) * (np.abs(x) / MOUTH["half"]) ** 3.5


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, 2.5, 0))
    meshes = [model.bone("body", "root", middle_of(0.18))]
    for name, parent, d in zip(CHAIN[1:], CHAIN, JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    jaw = model.bone("jaw", "body", (0, 0.045 * LENGTH, z(0.075)))
    parts = fins()
    for name, parent, part in (("first_dorsal_fin", "rear", "dorsal_1"), ("second_dorsal_fin", "tail", "dorsal_2"), ("anal_fin", "tail", "anal")):
        d, y = parts[part].points["F"][:2] / LENGTH
        model.bone(name, parent, (0, y * LENGTH, z(d)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "rear", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])

    loft = Loft([section(d) for d in STATIONS], DENSITY, anchor=WIDEST)
    for flat, way in zip(loft.flat, WAY):
        flat[:, 0] = way * DENSITY
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat[:SPLIT]).min(axis=0)
    shift = np.array(LAYOUT["skin_back"]) - np.concatenate(loft.flat[SPLIT:]).min(axis=0) - corner
    loft.flat = [flat + shift if i >= SPLIT else flat for i, flat in enumerate(loft.flat)]
    joints = (0, FIRST_MIDDLE, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL, FIRST_TIP)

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
    shares = (0.0, 0.0200, 0.0310, MOUTH["half"])
    lips = [(x, float(mouth_at(x))) for x in shares]
    roots = [(x * 1.02, 0.080) for x in shares]
    low = [np.array([x * LENGTH, underside(x * LENGTH, d) - fall, z(d)]) for (x, d), fall in zip(lips, (0.13, 0.13, 0.09, 0.03))]
    high = [p + (0, 0.26, 0.05) for p in low]
    rear = [np.array([x * LENGTH, underside(x * LENGTH, d) + 0.05, z(d)]) for x, d in roots]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a in range(3):
            places = [lips[a], lips[a + 1], roots[a + 1], roots[a]]
            jaw.add([p * flip for p in (low[a], low[a + 1], rear[a + 1], rear[a])], [jaw_uv(*p) for p in places], outward=(0, -1, 0), island="jaw", attrs=places, mirrored=side < 0)
            jaw.add([p * flip for p in (low[a], low[a + 1], high[a + 1], high[a])], [jaw_uv(*lips[j]) for j in (a, a + 1, a + 1, a)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Barbels: three-sided thorns hanging from the inner corners of the nostrils.
    root = np.array([BARBEL["x"] * LENGTH, underside(BARBEL["x"] * LENGTH, BARBEL["d"]) + 0.08, z(BARBEL["d"])])
    tip = root + np.array([0.0005, -0.0185, 0.0035]) * LENGTH
    rim = [root + 0.085 * np.array([np.cos(a), 0, np.sin(a)]) for a in np.radians([90, 210, 330])]
    u, v = LAYOUT["barbel"]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a in range(3):
            body.add([p * flip for p in (rim[a], rim[(a + 1) % 3], tip)], [(u, v), (u + 5, v), (u + 2.5, v + 17)], inside=(root + tip) / 2 * flip, island="barbel",
                     attrs=[(0, 0), (1, 0), (0.5, 1)], mirrored=side < 0 or a > 0)

    # Eyes: very small low domes on the flank of the head, looking where that face looks.
    ring_a, ring_b = section(0.060), section(0.090)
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

    model.add_far(loft, corner, {"body": (0, FIRST_MIDDLE), "middle": (FIRST_MIDDLE, SPLIT - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL),
                                 "caudal_fin": (FIRST_CAUDAL, FIRST_TIP), "caudal_tip": (FIRST_TIP, len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.12)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0060)

    upright_frame = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone in (("dorsal_1", "first_dorsal_fin"), ("dorsal_2", "second_dorsal_fin"), ("anal", "anal_fin"), ("caudal", "caudal_fin"), ("caudal_tip", "caudal_tip")):
        island = name.removesuffix("_tip")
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

BACK_TO_BELLY = ([0.00, 0.12, 0.28, 0.42, 0.54, 0.64, 0.73, 0.82, 1.00],
                 [(109, 93, 73), (114, 97, 77), (125, 107, 84), (138, 119, 94), (148, 129, 103), (161, 143, 116), (177, 161, 134), (187, 173, 147), (191, 178, 153)])
GILLS = (0.1240, 0.1390, 0.1535, 0.1670, 0.1735)  # the last two almost touch


def grain(a, b, seed):
    """The rough skin: single scales that catch a little more or less light, `a` and `b` in units."""
    fine = paintkit.cell_random(np.floor(a * DENSITY), np.floor(b * DENSITY), seed)
    return 0.045 * (noise(a * 9, b * 9, seed + 1) - 0.5) + 0.050 * (fine > 0.86) - 0.030 * (fine < 0.12)


def clouds(a, b, seed):
    """Faint, large changes of the tone of the skin."""
    return 0.09 * (noise(a * 0.42, b * 0.55, seed) - 0.5) + 0.08 * (noise(a * 1.3, b * 1.6, seed + 1) - 0.5)


def belly_colour(t):
    """Form as well as colour: light on the shoulder of the back, a turn into shadow low on the flank."""
    shade = np.interp(t, [0.0, 0.05, 0.18, 0.32, 0.50, 0.66, 0.76, 0.86, 1.0], [0.93, 0.97, 1.05, 1.05, 0.99, 0.93, 0.93, 0.99, 1.0])
    return ramp(t, *BACK_TO_BELLY) * shade[..., None]


# The young: the same skin, darker and greyer, with broad faint saddles and small black spots, each in a paler ring.
SPOT, RING, SPOT_SIZE = (27, 24, 28), (172, 156, 146), 0.0050


def young_tone(colour, d, pale=0.0):
    """The colours of the adult turned into those of the young. `d` places the saddles, `pale` keeps the underside light."""
    grey = colour.mean(axis=-1, keepdims=True)
    colour = (0.45 * colour + 0.55 * grey) * (0.83, 0.785, 0.775)
    colour = mix(colour, colour * 1.18, pale)
    # one tone from 0.24 to 0.32: at the joint there the sleeve looks out over the back and shows the skin from behind it
    saddle = np.interp(d, [0.08, 0.17, 0.24, 0.32, 0.385, 0.455, 0.515, 0.565, 0.615, 0.680, 0.745, 0.800, 0.860, 0.915, 0.965],
                       [0.0, -1, 1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1])
    return colour * (1 + 0.15 * np.sin(saddle * np.pi / 2) * (1 - 0.7 * pale))[..., None]


def young_skin_spots():
    """Spots of one flank: place along the length and way down the skin from the middle of the back, in shares of the length."""
    chance = np.random.default_rng(12)
    places = []
    for n, d in enumerate(np.arange(0.050, 0.715, 0.0265)):
        way = np.hypot(*np.diff(section(d)[:, :2], axis=0).T).sum() / LENGTH
        for s in np.arange((0.017, 0.037)[n % 2], 0.74 * way, 0.044):
            places.append((d + chance.uniform(-0.007, 0.007), s + chance.uniform(-0.006, 0.006)))
    # the eye and the mouth stay free
    return [(d, s) for d, s in places if d > 0.10 or s < 0.055]


# Those of the fins, in the coordinates of each fin; those of the tail fin lie on its flesh as well.
YOUNG_SPOTS = {
    "caudal": [(0.735, 0.0890), (0.752, 0.0640), (0.774, 0.0960), (0.792, 0.0560), (0.806, 0.0820), (0.829, 0.1050), (0.838, 0.0690), (0.862, 0.0900),
               (0.884, 0.1140), (0.896, 0.0920), (0.920, 0.1090), (0.944, 0.1240), (0.972, 0.1200)],
    "dorsal_1": [(0.474, 0.1420), (0.497, 0.1610), (0.514, 0.1360), (0.523, 0.1830), (0.532, 0.1540)],
    "dorsal_2": [(0.606, 0.1200), (0.629, 0.1400), (0.645, 0.1190), (0.646, 0.1610)],
    "anal": [(0.655, 0.0220), (0.679, 0.0130)],
    "pectoral": [(0.018, -0.0260), (0.030, -0.0680), (0.054, -0.0420), (0.070, -0.0800), (0.088, -0.0600), (0.108, -0.0940), (0.022, -0.0960)],
    "pelvic": [(0.014, -0.0330), (0.029, -0.0550), (0.012, -0.0700)],
}


def add_spots(colour, a, b, places, size=SPOT_SIZE):
    away = np.min([np.hypot(a - x, b - y) for x, y in places], axis=0) / size
    colour = mix(colour, RING, 0.36 * step(2.20, 1.40, away))
    return mix(colour, SPOT, 0.96 * step(1.12, 0.85, away))


def paint_young_skin(attrs, girths):
    d, k, ring, t = attrs[..., 2] / LENGTH + 0.5, attrs[..., 3], attrs[..., 4], attrs[..., 5]
    colour = young_tone(paint_skin(attrs, girths), d, step(0.62, 0.84, t) * step(0.76, 0.66, d))
    way = t * np.interp(ring, np.arange(len(girths)), girths) / LENGTH
    on_trunk = add_spots(colour, d, way, young_skin_spots())
    return np.where((d < 0.722)[..., None], on_trunk, add_spots(colour, d, attrs[..., 1] / LENGTH, YOUNG_SPOTS["caudal"]))


def paint_young_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    beside = name.startswith("pe")  # the paired fins have no place along the body, and so no saddles
    colour = young_tone(paint_fin(name, attrs, part), 0 * p if beside else p, 1.0 if name.endswith("_under") else 0.0)
    if beside:
        colour = colour * 0.88  # they lie flat in the full light from above
    return add_spots(colour, p, q, YOUNG_SPOTS[name]) if name in YOUNG_SPOTS else colour


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d / LENGTH + 0.5
    round_ = t * np.interp(ring, np.arange(len(girths)), girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)
    dy, dx = y / LENGTH, x / LENGTH

    # The tip of the snout has no dark ridge, and like the flesh in the tail fin no pale underside of its own.
    place = t * np.interp(d, [0.0, 0.010, 0.030, 0.640, 0.760], [0.72, 0.90, 1.0, 1.0, 0.72])
    colour = belly_colour(np.maximum(place, np.interp(d, [0.0, 0.030, 0.220], [0.26, 0.21, 0.0])))
    colour *= (1 - 0.10 * step(0.70, 0.80, d) * step(0.55, 0.35, t))[..., None]
    fade = np.interp(t, [0.6, 0.85], [1.0, 0.55])
    colour *= (1 + fade * (clouds(along, round_, 1) + grain(along, round_, 5)))[..., None]
    warm = noise(along * 0.5, round_ * 0.7, 9)
    colour = mix(colour, colour * (1.02, 0.99, 0.93), 0.7 * warm)

    colour *= (1 + 0.13 * step(0.8, 0.0, ring))[..., None]  # so that the blunt tip does not stand out as a dark button

    # Head: the crown a little paler, a hollow before and below the eye, the spiracle just behind it.
    crown = np.hypot((d - 0.055) / 0.060, t / 0.24)
    colour *= (1 + 0.07 * step(1.0, 0.2, crown))[..., None]
    flank = (k > 1) & (k < 7)
    eye = np.hypot((d - EYE["d"]) / 0.0170, (dy - EYE["y"]) / 0.0105)
    colour *= (1 - 0.17 * step(1.0, 0.45, eye) * flank)[..., None]
    brow = np.hypot((d - EYE["d"]) / 0.0200, (dy - EYE["y"] - 0.0115) / 0.0045)
    colour *= (1 + 0.09 * step(1.0, 0.4, brow) * flank)[..., None]
    spiracle = np.hypot((d - 0.0800) / 0.0026, (dy - 0.0580) / 0.0020)
    colour = mix(colour, (82, 63, 47), 0.75 * step(1.45, 0.75, spiracle) * flank)
    cheek = np.hypot((d - 0.100) / 0.030, (dy - 0.043) / 0.022)
    colour *= (1 + 0.05 * step(1.0, 0.2, cheek) * flank)[..., None]

    # Five gill slits before and above the root of the pectoral fin, each with a paler flap in front of it.
    for i, at in enumerate(GILLS):
        base, height = (0.0260, 0.0270, 0.0285, 0.0330, 0.0370)[i], (0.0310, 0.0330, 0.0330, 0.0300, 0.0270)[i]
        up = (dy - base) / height
        line = at + 0.0050 * np.clip(up, 0, 1) ** 2 - 0.0030 * up
        inside = step(0, 0.10, up) * step(1, 0.90, up) * flank
        front = 0.0072 if i < 4 else 0.0030
        colour *= (1 + 0.10 * inside * (d < line) * step(front, 0.0010, line - d))[..., None]
        colour = mix(colour, (66, 50, 39), 0.70 * inside * step(0.0019, 0.0008, np.abs(d - line - 0.0008)))
        colour *= (1 - 0.12 * inside * (d >= line) * step(0.0060, 0.0018, d - line))[..., None]

    # The line of sense organs along the flank, hardly to be seen.
    line = np.interp(d, [0.17, 0.35, 0.70, 0.95], [0.080, 0.086, 0.077, 0.114])
    colour *= (1 - 0.07 * step(0.0016, 0.0006, np.abs(dy - line)) * (d > 0.18) * (d < 0.72) * flank)[..., None]

    # Underside of the head: nostrils with a pale rim, the groove from each to the mouth, the dark line of the mouth.
    below = k > 4.6
    nostril = np.hypot((dx - 0.0225) / 0.0052, (d - 0.0085) / 0.0034)
    colour = mix(colour, (214, 192, 160), 0.65 * step(1.75, 1.2, nostril) * below)
    colour = mix(colour, (70, 50, 40), 0.85 * step(1.05, 0.6, nostril) * below)
    groove, _ = polyline_distance(dx, d, [(0.0185, 0.0110), (0.0195, 0.0160)])
    colour = mix(colour, (92, 68, 53), 0.65 * below * step(0.0020, 0.0008, groove))
    furrow, _ = polyline_distance(dx, d, [(0.0365, 0.0330), (0.0410, 0.0290), (0.0420, 0.0230)])
    colour = mix(colour, (108, 82, 63), 0.6 * (k > 4.2) * step(0.0022, 0.0008, furrow))
    arc = mouth_at(dx)
    gape = below & (dx < MOUTH["half"] + 0.0015) & (d > arc - 0.0022) & (d < arc + 0.0070)
    colour = np.where(gape[..., None], (74, 48, 43), colour)

    # Soft shadow behind the root of the pectoral fin, at the pelvic fins and along the foot of the fins on the back.
    root = np.hypot((d - 0.212) / 0.052, (dy - 0.0290) / 0.0100)
    colour *= (1 - 0.20 * step(1.0, 0.45, root) * flank)[..., None]
    root = np.hypot((d - 0.478) / 0.050, (dy - 0.0260) / 0.0085)
    colour *= (1 - 0.16 * step(1.0, 0.45, root) * flank)[..., None]
    for a, b in ((0.440, 0.552), (0.578, 0.664)):
        colour *= (1 - 0.17 * step(0.75, 0.25, round_) * step(a - 0.012, a + 0.012, d) * step(b + 0.012, b - 0.008, d))[..., None]
    return colour


def paint_jaw(attrs, girths):
    x, d = attrs[..., 0], attrs[..., 1]
    colour = belly_colour(1 - x * LENGTH / np.interp(d, STATIONS, girths))
    behind = d - mouth_at(x)
    colour *= (1 + 0.05 * step(0.004, 0.010, behind) * (noise(x * LENGTH * 5, d * LENGTH * 5, 71) - 0.5))[..., None]
    colour = mix(colour, (206, 187, 160), 0.45 * step(0.0090, 0.0040, behind))  # the pale lip
    return colour * (1 - 0.10 * step(0.0025, 0.0, np.abs(behind - 0.0120)))[..., None]


def paint_eye(attrs):
    """A tiny pale eye with a dark level slit, in a dark fold of skin."""
    a, b = attrs[..., 0], attrs[..., 1]
    rim = np.hypot(a / EYE["long"], b / EYE["high"])
    colour = ramp(b / EYE["high"], [-1, 0.2, 1.0], [(196, 190, 170), (180, 172, 150), (128, 116, 98)])
    pupil = np.hypot(a / (0.50 * EYE["long"]), (b + 0.05 * a) / (0.34 * EYE["high"])) < 1
    colour = np.where(pupil[..., None], (24, 21, 22), colour)
    colour = np.where((rim > 0.92)[..., None], (58, 45, 36), colour)
    return np.where((rim > 1.10)[..., None], (104, 83, 61), colour)


def paint_barbel(attrs):
    return ramp(attrs[..., 1], [0, 0.35, 1], [(158, 133, 101), (190, 166, 132), (206, 184, 150)])


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    edge, _ = polyline_distance(p, q, [point / LENGTH for point in part.outline])
    low, high = part.low / LENGTH, part.high / LENGTH
    a, b, seed = p * LENGTH, q * LENGTH, 20 + 7 * len(name)
    if name.endswith("_under"):
        colour = ramp(np.clip(p / high[0], 0, 1), [0, 0.5, 1.0], [(190, 173, 145), (181, 163, 134), (160, 139, 110)])
        colour = mix(colour, (138, 116, 89), 0.45 * step(0.014, 0.002, edge) * (p > 0.004))
        return colour * (1 + 0.06 * (noise(a * 2.5, b * 2.5, seed) - 0.5))[..., None]
    if name in ("pectoral", "pelvic"):
        share = np.clip(p / high[0], 0, 1)
        colour = ramp(share, [0, 0.25, 0.7, 1.0], [(143, 121, 94), (138, 116, 89), (130, 108, 82), (121, 100, 76)])
        rays = np.arctan2(q - 0.030, p + 0.060) * 46
        behind = step(-0.01, -0.09, q + 0.45 * p)
    elif name == "caudal":
        middle = 0.5 * (top(p) + bot(p))
        colour = ramp(q - middle, [-0.055, -0.020, 0.0, 0.018, 0.03], [(142, 120, 93), (151, 128, 100), (149, 126, 98), (140, 118, 91), (132, 111, 85)])
        rays = (p - 0.55 * (middle - q)) * 210
        behind = step(0.0, -0.045, q - middle)
        colour *= (1 - 0.10 * step(0.90, 1.0, p))[..., None]
    else:
        height = np.abs(q - (bot(p) if name == "anal" else top(p))) / (0.043 if name == "anal" else 0.102 if name == "dorsal_1" else 0.070)
        colour = ramp(height, [0, 0.3, 0.75, 1.0], [(156, 134, 106), (148, 126, 98), (142, 120, 93), (134, 112, 86)] if name == "anal" else [(122, 102, 78), (138, 116, 89), (146, 123, 95), (134, 112, 86)])
        rays = (p - 0.45 * np.abs(q - low[1])) * 200
        behind = step(0.35, 1.0, (p - low[0]) / (high[0] - low[0]))
    colour *= (1 + clouds(a, b, seed) + grain(a, b, seed + 3))[..., None]
    # rays of horn show faintly in the thin hind part; the edge itself is worn and paler, with a darker seam inside
    colour *= (1 + 0.026 * behind * np.sin(rays * 2 * np.pi / 3.2) * step(0.002, 0.010, edge))[..., None]
    colour *= (1 - 0.08 * step(0.0150, 0.0030, edge) * behind)[..., None]
    return mix(colour, (166, 144, 114), 0.22 * step(0.0030, 0.0010, edge))


def paint(model, parts, young=False):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    girths = [np.hypot(*np.diff(section(d)[:, :2], axis=0).T).sum() for d in STATIONS]

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha[mask] = True
    show("skin", lambda attrs: (paint_young_skin if young else paint_skin)(attrs, girths))
    show("jaw", lambda attrs: young_tone(paint_jaw(attrs, girths), 0 * attrs[..., 1], 1.0) if young else paint_jaw(attrs, girths))
    show("eye", paint_eye)
    show("barbel", paint_barbel)
    tone = (0.975, 1.0, 1.02)  # brings the fins to the greyer brown of the body
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: (paint_young_fin if young else paint_fin)(island, attrs, parts[island.removesuffix("_under")]) * tone)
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
    clip.track("root", "position", lambda phase: (-LENGTH * (swing(0.0, phase) * 0.36 + swing(JOINTS[0], phase) * 0.64), 0.0, 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))

    # At rest on the bottom: belly and pectoral fins on the ground, the tail laid in a slight bend. It pumps water
    # over its gills, which lifts the chin a little, and nothing else moves but the tip of the tail.
    idle = animkit.Clip(4.8, 48)
    for bone, bend, sway in (("body", -2.0, 0.0), ("middle", 3.0, 0.0), ("rear", 4.0, 0.0), ("tail", 4.0, 0.3), ("caudal_fin", 4.0, 0.5), ("caudal_tip", 4.0, 0.6)):
        idle.rotate(bone, lambda phase, b=bend, s=sway: (0, b + s * sine(phase, 1), 0))
    idle.rotate("jaw", lambda phase: (0.3 + 2.2 * max(0.0, sine(phase, 3)) ** 1.5, 0, 0))
    clips["idle"] = idle

    # Cruising low, 0.7 beats a second: a slow wave through all of the long body, the pectoral fins held out level.
    swim = animkit.Clip(1.43, 26)
    undulate(swim, ([0, 0.2, 0.43, 0.7, 1.0], [0.020, 0.016, 0.034, 0.062, 0.090]), 1.1)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (8 + 1.5 * sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 4))
    clips["swim"] = swim

    dart = animkit.Clip(0.5, 18)
    undulate(dart, ([0, 0.2, 0.43, 0.7, 1.0], [0.030, 0.022, 0.044, 0.080, 0.118]), 1.1)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 22, sign * 5))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 10, sign * 5))
    clips["dart"] = dart

    # Out of the water, on its left side: heavy beats that lift the tail and let it fall, then a short pause.
    flop = animkit.Clip(2.8, 56)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.30) + 0.12 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.95 + 1.0 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 4), ("middle", -9), ("rear", -11), ("tail", -11), ("caudal_fin", -8), ("caudal_tip", -8)):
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
