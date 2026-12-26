"""Short-tail nurse shark (Pseudoginglymostoma brevicaudatum): model, texture and animations.

    python tools/species/short_tail_nurse_shark.py            writes the asset files
    python tools/species/short_tail_nurse_shark.py --layout   writes a texture that shows the layout instead

An adult of 70 cm total length at real size: 16 units to the block, so 11.2 units from the snout to the tip
of the tail fin. Proportions are shares of that length, `d` behind the tip of the snout and `y` above the
ground, measured on photographs of fresh and living animals from above, from below and obliquely from the side. It is a
shark of the bottom: its flat belly lies just above y = 0 and the pectoral fins touch it. Its marks are the broad
oval head, two dorsal fins of the same size and shape far back, and a tail fin of only a fifth of the length.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "short_tail_nurse_shark"
WIDTH, HEIGHT = 512, 256
DENSITY = 40        # texels per unit
UNDER_DENSITY = 32  # the plain undersides of the paired fins need less
EYE_DENSITY = 100
LENGTH = 11.2
FINE = 38.4 / LENGTH  # turns units into the ones in which the grain of the skin is stated, those of a big nurse shark


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0630, 0.0460, 0.0200),
    (0.007, 0.0745, 0.0350, 0.0430),
    (0.020, 0.0840, 0.0265, 0.0590),
    (0.042, 0.0925, 0.0180, 0.0715),
    (0.072, 0.0995, 0.0115, 0.0800),
    (0.110, 0.1060, 0.0075, 0.0845),
    (0.155, 0.1125, 0.0050, 0.0845),
    (0.205, 0.1195, 0.0045, 0.0790),
    (0.270, 0.1275, 0.0045, 0.0725),
    (0.355, 0.1310, 0.0045, 0.0690),
    (0.440, 0.1260, 0.0075, 0.0605),
    (0.500, 0.1165, 0.0145, 0.0490),
    (0.560, 0.1065, 0.0240, 0.0385),
    (0.620, 0.0990, 0.0330, 0.0310),
    (0.695, 0.0950, 0.0430, 0.0245),
    (0.790, 0.0980, 0.0545, 0.0170),
    (0.845, 0.1050, 0.0690, 0.0115),
    (0.895, 0.1130, 0.0850, 0.0070),
    (0.968, 0.1270, 0.1140, 0.0015),
])
JOINTS = (0.270, 0.440, 0.620, 0.790, 0.895)  # body | middle | rear | tail | tail fin | its hind half
CHAIN = ("body", "middle", "rear", "tail", "caudal_fin", "caudal_tip")
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The head is broad and low, flat below and widest
# low down; the belly is flat, as the animal lies on it.
SNOUT_SHAPE = [(0.42, 0.050), (0.76, 0.18), (0.95, 0.38), (1.00, 0.60), (0.92, 0.80), (0.70, 0.95), (0.36, 1.00)]
HEAD_SHAPE = [(0.41, 0.028), (0.74, 0.130), (0.94, 0.33), (1.00, 0.58), (0.94, 0.80), (0.72, 0.95), (0.37, 1.00)]
BODY_SHAPE = [(0.36, 0.028), (0.68, 0.125), (0.90, 0.30), (1.00, 0.54), (0.95, 0.77), (0.73, 0.94), (0.38, 1.00)]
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
    stops, shapes = [0.02, 0.07, 0.17, 0.28, 0.44, 0.62], np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, TAIL_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


def section(d):
    """Half ring across the body, in units."""
    return np.array([(fx * half_width(d) * LENGTH, (top(d) - fy * (top(d) - bot(d))) * LENGTH, z(d)) for fx, fy in [(0.0, 0.0), *shape_at(d), (0.0, 1.0)]])


STATIONS = OUTLINE.at
# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along
# the flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH
FIRST_MIDDLE, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL, FIRST_TIP = (list(STATIONS).index(joint) for joint in JOINTS)

EYE = dict(d=0.0740, y=0.0660, long=0.078, high=0.058)  # half axes in units
EYE_RIM = 1.35

LAYOUT = {"skin": (3, 3), "pectoral": (3, 130), "pectoral_under": (76, 134), "caudal": (136, 134), "dorsal_1": (136, 197), "dorsal_2": (198, 197), "anal": (260, 197),
          "pelvic": (242, 134), "pelvic_under": (284, 134), "jaw": (322, 134), "eye": (372, 134), "barbel": (400, 134)}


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


CAUDAL_EDGE = "E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 E13 E14 E15 E16"
SECOND = 0.150  # how far the second dorsal fin stands behind the first


def fins():
    sink = 0.010

    def stand(d, thick, down=False):
        """A point of the base of a fin on the midline, sunk into the body."""
        return d, float(bot(d) + sink if down else top(d) - sink), thick

    def upright(points, down=False):
        """The free edge, from places along the length and heights over the outline of the body."""
        return {f"E{i}": (d, float(bot(d) - h if down else top(d) + h), 0.0) for i, (d, h) in enumerate(points, 1)}

    def dorsal(back):
        """Both dorsal fins have the same size and rounded shape, the mark of the species."""
        return {"F": stand(0.488 + back, 0.0), "M": stand(0.546 + back, 0.0085), "R": stand(0.588 + back, 0.0030),
                **upright([(d + back, h) for d, h in [(0.518, 0.0300), (0.541, 0.0570), (0.557, 0.0685), (0.575, 0.0715), (0.592, 0.0645), (0.601, 0.0460), (0.603, 0.0230), (0.612, 0.0060)]])}
    anal = {"F": stand(0.668, 0.0, True), "M": stand(0.712, 0.0055, True), "R": stand(0.742, 0.0020, True),
            **upright([(0.698, 0.0220), (0.722, 0.0375), (0.739, 0.0440), (0.753, 0.0390), (0.759, 0.0060)], down=True)}
    axis = lambda d: (d, float((top(d) + bot(d)) / 2), 0.0)
    # The tail fin is short: a low seam above the flesh, a rounded lobe below, a notch and a blunt end lobe.
    caudal = {"A0": axis(0.794), "A1": axis(0.895), "A2": axis(0.950),
              "E1": (0.780, 0.0585, 0), "E2": (0.832, 0.0405, 0), "E3": (0.868, 0.0300, 0), "E4": (0.895, 0.0290, 0), "E5": (0.913, 0.0385, 0),
              "E6": (0.930, 0.0620, 0), "E7": (0.941, 0.0850, 0), "E8": (0.951, 0.0950, 0), "E9": (0.974, 0.0930, 0), "E10": (0.993, 0.1080, 0),
              "E11": (1.000, 0.1250, 0), "E12": (0.991, 0.1400, 0), "E13": (0.965, 0.1450, 0), "E14": (0.895, 0.1320, 0), "E15": (0.840, 0.1165, 0),
              "E16": (0.785, 0.0960, 0)}
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.022, 0.006, 0.0050), "B1": (-0.022, -0.032, 0.0095), "B2": (-0.022, -0.070, 0.0040), "M": (0.050, -0.058, 0.0050),
                "E1": (0.036, -0.011, 0), "E2": (0.081, -0.034, 0), "E3": (0.113, -0.061, 0), "E4": (0.127, -0.087, 0), "E5": (0.125, -0.109, 0),
                "E6": (0.104, -0.128, 0), "E7": (0.060, -0.132, 0), "E8": (0.020, -0.114, 0), "E9": (0.000, -0.092, 0)}
    pelvic = {"B0": (-0.020, 0.006, 0.0030), "B1": (-0.020, -0.034, 0.0070), "B2": (-0.020, -0.076, 0.0020),
              "E1": (0.030, -0.018, 0), "E2": (0.050, -0.043, 0), "E3": (0.053, -0.062, 0), "E4": (0.040, -0.080, 0), "E5": (0.006, -0.100, 0)}
    faces = ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 E6 E7", "M E7 E8 R"]
    return {
        "dorsal_1": Wedge(dorsal(0.0), faces, ["F E2 E4 E5", "F E5 E6 R"], "F E1 E2 E3 E4 E5 E6 E7 E8"),
        "dorsal_2": Wedge(dorsal(SECOND), faces, ["F E2 E4 E5", "F E5 E6 R"], "F E1 E2 E3 E4 E5 E6 E7 E8"),
        "anal": Wedge(anal, ["F E1 E2 M", "M E2 E3 E4", "M E4 E5 R"], ["F E2 E4 R"], "F E1 E2 E3 E4 E5"),
        # The tail fin bends once more in its middle, along the line E4 A1 E14; both halves share one picture.
        "caudal": Wedge(caudal, ["A0 E1 E2", "A0 E2 E3 A1", "A1 E3 E4", "A0 A1 E14 E15", "A0 E15 E16"], ["E1 E3 E4", "E1 E4 E14 E16"], CAUDAL_EDGE),
        "caudal_tip": Wedge(caudal, ["A1 E4 E5 E6", "A1 E6 E7 A2", "A2 E7 E8", "A2 E8 E9 E10", "A2 E10 E11 E12", "A2 E12 E13", "A1 A2 E13 E14"],
                            ["E4 E5 E7", "E4 E7 E14", "E14 E7 E8 E13", "E13 E8 E10 E12"], CAUDAL_EDGE),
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


PECTORAL = paired(0.196, 0.0740, 0.0260, 9.0, 3.0)
PELVIC = paired(0.452, 0.0480, 0.0205, 14.0, 2.0)


def underside(x, d):
    """Height of the lower face of the body at a place, in units."""
    ring = section(d)[5:][::-1]
    return float(np.interp(x, ring[:, 0], ring[:, 1]))


MOUTH = dict(front=0.0330, corner=0.0480, half=0.0440)
NOSTRIL = dict(x=0.0390, d=0.0190)
BARBEL = dict(x=0.0325, d=0.0205)


def mouth_at(x):
    """How far back the nearly straight mouth lies, in shares of the length, `x` likewise."""
    return MOUTH["front"] + (MOUTH["corner"] - MOUTH["front"]) * (np.abs(x) / MOUTH["half"]) ** 3.5


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, 0.065 * LENGTH, 0))
    meshes = [model.bone("body", "root", middle_of(0.18))]
    for name, parent, d in zip(CHAIN[1:], CHAIN, JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    jaw = model.bone("jaw", "body", (0, 0.045 * LENGTH, z(0.090)))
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
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    joints = (0, FIRST_MIDDLE, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL, FIRST_TIP)

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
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
        sleeve = Loft([(ring - centre) * (0.91, 0.92, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] + (DENSITY * reach, 0), loft.flat[index]]  # shows the skin behind it
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(POINTS - 1)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Lower jaw: a low plate below the head, whose front edge is the nearly straight line of the mouth.
    def jaw_uv(x, d):
        return LAYOUT["jaw"][0] + x * LENGTH * DENSITY, LAYOUT["jaw"][1] + (d - MOUTH["front"]) * LENGTH * DENSITY
    shares = (0.0, 0.0220, 0.0360, MOUTH["half"])
    lips = [(x, float(mouth_at(x))) for x in shares]
    roots = [(x * 1.02, 0.095) for x in shares]
    low = [np.array([x * LENGTH, underside(x * LENGTH, d) - fall, z(d)]) for (x, d), fall in zip(lips, (0.040, 0.040, 0.030, 0.010))]
    high = [p + (0, 0.080, 0.015) for p in low]
    rear = [np.array([x * LENGTH, underside(x * LENGTH, d) + 0.015, z(d)]) for x, d in roots]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a in range(3):
            places = [lips[a], lips[a + 1], roots[a + 1], roots[a]]
            jaw.add([p * flip for p in (low[a], low[a + 1], rear[a + 1], rear[a])], [jaw_uv(*p) for p in places], outward=(0, -1, 0), island="jaw", attrs=places, mirrored=side < 0)
            jaw.add([p * flip for p in (low[a], low[a + 1], high[a + 1], high[a])], [jaw_uv(*lips[j]) for j in (a, a + 1, a + 1, a)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Barbels: three-sided thorns hanging, very short, from the inner corners of the nostrils.
    root = np.array([BARBEL["x"] * LENGTH, underside(BARBEL["x"] * LENGTH, BARBEL["d"]) + 0.02, z(BARBEL["d"])])
    tip = root + np.array([-0.0020, -0.0095, 0.0055]) * LENGTH
    rim = [root + 0.042 * np.array([np.cos(a), 0, np.sin(a)]) for a in np.radians([90, 210, 330])]
    u, v = LAYOUT["barbel"]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a in range(3):
            body.add([p * flip for p in (rim[a], rim[(a + 1) % 3], tip)], [(u, v), (u + 4, v), (u + 2, v + 7)], inside=(root + tip) / 2 * flip, island="barbel",
                     attrs=[(0, 0), (1, 0), (0.5, 1)], mirrored=side < 0 or a > 0)

    # Eyes: small low domes on the flank of the head, looking where that face looks.
    ring_a, ring_b = section(0.072), section(0.110)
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
    outer, inner = [eye_point(1.0, a, -0.009) for a in angles], [eye_point(0.66, a, 0.026) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)] + [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, FIRST_MIDDLE), "middle": (FIRST_MIDDLE, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL),
                                 "caudal_fin": (FIRST_CAUDAL, FIRST_TIP), "caudal_tip": (FIRST_TIP, len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.035)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0060)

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
                 [(84, 69, 62), (88, 72, 65), (97, 79, 70), (108, 88, 77), (118, 97, 84), (125, 104, 90), (131, 110, 96), (137, 117, 102), (141, 121, 106)])
GILLS = (0.1500, 0.1665, 0.1825, 0.1970, 0.2050)  # the last two almost touch


def grain(a, b, seed):
    """The rough skin: single scales that catch a little more or less light, `a` and `b` in units."""
    fine = paintkit.cell_random(np.floor(a * DENSITY), np.floor(b * DENSITY), seed)
    return 0.05 * (noise(a * 14, b * 14, seed + 1) - 0.5) + 0.050 * (fine > 0.86) - 0.030 * (fine < 0.12)


def clouds(a, b, seed):
    """Faint, large changes of the tone of the skin."""
    a, b = a * FINE, b * FINE
    return 0.09 * (noise(a * 0.42, b * 0.55, seed) - 0.5) + 0.08 * (noise(a * 1.3, b * 1.6, seed + 1) - 0.5)


def belly_colour(t):
    """Form as well as colour: light on the shoulder of the back, a turn into shadow low on the flank."""
    shade = np.interp(t, [0.0, 0.05, 0.18, 0.32, 0.50, 0.66, 0.76, 0.86, 1.0], [0.93, 0.97, 1.05, 1.05, 0.99, 0.93, 0.93, 0.99, 1.0])
    return ramp(t, *BACK_TO_BELLY) * shade[..., None]


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d / LENGTH + 0.5
    round_ = t * np.interp(ring, np.arange(len(girths)), girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)
    dy, dx = y / LENGTH, x / LENGTH

    # The tip of the snout has no dark ridge, and like the flesh in the tail fin no pale underside of its own.
    place = t * np.interp(d, [0.0, 0.010, 0.030, 0.660, 0.800], [0.66, 0.84, 1.0, 1.0, 0.66])
    colour = belly_colour(np.maximum(place, np.interp(d, [0.0, 0.030, 0.220], [0.26, 0.21, 0.0])))
    fade = np.interp(t, [0.6, 0.85], [1.0, 0.55])
    colour *= (1 + fade * (clouds(along, round_, 1) + grain(along, round_, 5)))[..., None]
    warm = noise(along * 0.5 * FINE, round_ * 0.7 * FINE, 9)
    colour = mix(colour, colour * (1.04, 0.99, 0.94), 0.8 * warm)
    colour *= (1 + 0.04 * step(0.8, 0.0, ring))[..., None]  # so that the blunt tip does not stand out as a dark button

    # Head: the crown a little paler, a hollow before and below the eye, a brow above it, the tiny spiracle behind.
    crown = np.hypot((d - 0.070) / 0.070, t / 0.24)
    colour *= (1 + 0.07 * step(1.0, 0.2, crown))[..., None]
    flank = (k > 1) & (k < 7)
    eye = np.hypot((d - EYE["d"]) / 0.0210, (dy - EYE["y"]) / 0.0130)
    colour *= (1 - 0.18 * step(1.0, 0.45, eye) * flank)[..., None]
    brow = np.hypot((d - EYE["d"]) / 0.0230, (dy - EYE["y"] - 0.0120) / 0.0055)
    colour *= (1 + 0.11 * step(1.0, 0.4, brow) * flank)[..., None]
    spiracle = np.hypot((d - 0.0955) / 0.0028, (dy - 0.0625) / 0.0022)
    colour = mix(colour, (46, 36, 33), 0.75 * step(1.5, 0.7, spiracle) * flank)
    cheek = np.hypot((d - 0.120) / 0.032, (dy - 0.048) / 0.024)
    colour *= (1 + 0.06 * step(1.0, 0.2, cheek) * flank)[..., None]

    # Five gill slits before and above the root of the pectoral fin, each with a paler flap in front of it. The last is the longest.
    for i, at in enumerate(GILLS):
        base, height = (0.0290, 0.0295, 0.0310, 0.0350, 0.0370)[i], (0.0290, 0.0310, 0.0320, 0.0310, 0.0330)[i]
        up = (dy - base) / height
        line = at + 0.0050 * np.clip(up, 0, 1) ** 2 - 0.0030 * up
        inside = step(0, 0.10, up) * step(1, 0.90, up) * flank
        front = 0.0085 if i < 4 else 0.0035
        colour *= (1 + 0.13 * inside * (d < line) * step(front, 0.0015, line - d))[..., None]
        colour = mix(colour, (38, 29, 27), 0.78 * inside * step(0.0024, 0.0012, np.abs(d - line - 0.0010)))
        colour *= (1 - 0.12 * inside * (d >= line) * step(0.0070, 0.0022, d - line))[..., None]

    # The line of sense organs along the flank, hardly to be seen.
    line = np.interp(d, [0.20, 0.36, 0.62, 0.79, 0.95], [0.086, 0.088, 0.074, 0.080, 0.118])
    colour *= (1 - 0.07 * step(0.0022, 0.0010, np.abs(dy - line)) * (d > 0.215) * (d < 0.78) * flank)[..., None]

    # Underside of the head: nostrils with a pale rim, the groove from each to the mouth, the dark line of the mouth
    # and the furrow of the lips at its corners.
    below = k > 4.6
    nostril = np.hypot((dx - NOSTRIL["x"]) / 0.0058, (d - NOSTRIL["d"]) / 0.0042)
    colour = mix(colour, (158, 134, 117), 0.60 * step(1.8, 1.2, nostril) * below)
    colour = mix(colour, (40, 28, 26), 0.88 * step(1.05, 0.6, nostril) * below)
    groove, _ = polyline_distance(dx, d, [(0.0365, 0.0215), (0.0370, 0.0330)])
    colour = mix(colour, (62, 45, 40), 0.65 * below * step(0.0026, 0.0012, groove))
    furrow, _ = polyline_distance(dx, d, [(0.0440, 0.0540), (0.0495, 0.0490), (0.0505, 0.0400), (0.0460, 0.0310)])
    colour = mix(colour, (72, 54, 48), 0.6 * (k > 4.2) * step(0.0028, 0.0012, furrow))
    arc = mouth_at(dx)
    gape = below & (dx < MOUTH["half"] + 0.0015) & (d > arc - 0.0026) & (d < arc + 0.0070)
    colour = np.where(gape[..., None], (52, 32, 31), colour)

    # Soft shadow behind the root of the pectoral fin, at the pelvic fins and along the foot of the fins on the back.
    root = np.hypot((d - 0.240) / 0.052, (dy - 0.0260) / 0.0110)
    colour *= (1 - 0.18 * step(1.0, 0.45, root) * flank)[..., None]
    root = np.hypot((d - 0.494) / 0.050, (dy - 0.0240) / 0.0090)
    colour *= (1 - 0.16 * step(1.0, 0.45, root) * flank)[..., None]
    for a, b in ((0.494, 0.594), (0.494 + SECOND, 0.594 + SECOND)):
        colour *= (1 - 0.17 * step(0.75, 0.25, round_ * FINE) * step(a - 0.012, a + 0.012, d) * step(b + 0.012, b - 0.008, d))[..., None]
    return colour


def paint_jaw(attrs, girths):
    x, d = attrs[..., 0], attrs[..., 1]
    colour = belly_colour(1 - x * LENGTH / np.interp(d, STATIONS, girths))
    behind = d - mouth_at(x)
    colour *= (1 + 0.05 * step(0.004, 0.010, behind) * (noise(x * LENGTH * 12, d * LENGTH * 12, 71) - 0.5))[..., None]
    colour = mix(colour, (128, 105, 92), 0.60 * step(0.0100, 0.0040, behind))  # the pale lip
    colour = mix(colour, (86, 68, 60), 0.8 * step(0.0040, 0.0018, behind))  # its edge, which also colours the front of the jaw
    return colour * (1 - 0.12 * step(0.0030, 0.0, np.abs(behind - 0.0130)))[..., None]


def paint_eye(attrs):
    """A small grey-brown eye with a dark level slit, in a dark fold of skin."""
    a, b = attrs[..., 0], attrs[..., 1]
    rim = np.hypot(a / EYE["long"], b / EYE["high"])
    colour = ramp(b / EYE["high"], [-1, 0.2, 1.0], [(128, 117, 101), (114, 102, 87), (82, 70, 60)])
    pupil = np.hypot(a / (0.56 * EYE["long"]), (b + 0.05 * a) / (0.42 * EYE["high"])) < 1
    colour = np.where(pupil[..., None], (18, 15, 17), colour)
    colour = np.where((rim > 0.92)[..., None], (40, 31, 29), colour)
    return np.where((rim > 1.14)[..., None], (74, 60, 53), colour)


def paint_barbel(attrs):
    return ramp(attrs[..., 1], [0, 0.35, 1], [(92, 74, 65), (98, 80, 70), (108, 88, 77)])


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    edge, _ = polyline_distance(p, q, [point / LENGTH for point in part.outline])
    low, high = part.low / LENGTH, part.high / LENGTH
    a, b, seed = p * LENGTH, q * LENGTH, 20 + 7 * len(name)
    if name.endswith("_under"):
        colour = ramp(np.clip(p / high[0], 0, 1), [0, 0.5, 1.0], [(124, 104, 91), (118, 98, 86), (92, 75, 67)])
        colour = mix(colour, (70, 56, 51), 0.55 * step(0.016, 0.002, edge) * (p > 0.004))
        return colour * (1 + 0.06 * (noise(a * 8, b * 8, seed) - 0.5))[..., None]
    if name in ("pectoral", "pelvic"):
        share = np.clip(p / high[0], 0, 1)
        colour = ramp(share, [0, 0.25, 0.7, 1.0], [(94, 77, 68), (89, 73, 65), (80, 65, 59), (71, 57, 53)])
        rays = np.arctan2(q - 0.030, p + 0.060) * 46
        behind = step(-0.01, -0.09, q + 0.45 * p)
    elif name == "caudal":
        middle = 0.5 * (top(p) + bot(p))
        colour = ramp(q - middle, [-0.070, -0.030, 0.0, 0.018, 0.03], [(84, 68, 61), (96, 79, 69), (99, 81, 71), (90, 74, 66), (82, 67, 60)])
        rays = (p - 0.55 * (middle - q)) * 170
        behind = step(0.0, -0.045, q - middle)
        colour *= (1 - 0.10 * step(0.93, 1.0, p))[..., None]
    else:
        height = np.abs(q - (bot(p) if name == "anal" else top(p))) / (0.044 if name == "anal" else 0.0705)
        colour = ramp(height, [0, 0.3, 0.75, 1.0], [(100, 82, 72), (94, 77, 68), (88, 72, 64), (78, 63, 57)] if name == "anal" else [(80, 65, 59), (90, 74, 66), (92, 75, 67), (78, 63, 57)])
        rays = (p - 0.45 * np.abs(q - low[1])) * 170
        behind = step(0.35, 1.0, (p - low[0]) / (high[0] - low[0]))
    colour *= (1 + clouds(a, b, seed) + grain(a, b, seed + 3))[..., None]
    # rays of horn show faintly in the thin hind part, which is darker towards the edge; the edge itself is worn and paler
    colour *= (1 + 0.030 * behind * np.sin(rays * 2 * np.pi / 3.2) * step(0.002, 0.010, edge))[..., None]
    colour *= (1 - 0.12 * step(0.0200, 0.0040, edge) * behind)[..., None]
    return mix(colour, (122, 101, 90), 0.28 * step(0.0036, 0.0014, edge))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    girths = [np.hypot(*np.diff(section(d)[:, :2], axis=0).T).sum() for d in STATIONS]

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha[mask] = True
    show("skin", lambda attrs: paint_skin(attrs, girths))
    show("jaw", lambda attrs: paint_jaw(attrs, girths))
    show("eye", paint_eye)
    show("barbel", paint_barbel)
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]) * (1.0 if island.endswith("_under") else 1.10))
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
    idle = animkit.Clip(3.6, 48)
    for bone, bend, sway in (("body", -2.0, 0.0), ("middle", 3.0, 0.0), ("rear", 4.0, 0.0), ("tail", 4.0, 0.3), ("caudal_fin", 4.0, 0.5), ("caudal_tip", 4.0, 0.6)):
        idle.rotate(bone, lambda phase, b=bend, s=sway: (0, b + s * sine(phase, 1), 0))
    idle.rotate("jaw", lambda phase: (0.3 + 2.2 * max(0.0, sine(phase, 3)) ** 1.5, 0, 0))
    clips["idle"] = idle

    # Cruising low at half a length a second, a little under one beat a second: a slow wave through all of the long body, the pectoral fins held out level.
    swim = animkit.Clip(1.1, 24)
    undulate(swim, ([0, 0.2, 0.43, 0.7, 1.0], [0.022, 0.016, 0.034, 0.062, 0.088]), 1.1)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (8 + 1.5 * sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 4))
    clips["swim"] = swim

    dart = animkit.Clip(0.36, 16)
    undulate(dart, ([0, 0.2, 0.43, 0.7, 1.0], [0.030, 0.022, 0.044, 0.080, 0.118]), 1.1)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 22, sign * 5))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 10, sign * 5))
    clips["dart"] = dart

    # Out of the water, on its left side: heavy beats that lift the tail and let it fall, then a short pause.
    flop = animkit.Clip(2.2, 56)

    def curl(phase):
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.30) + 0.12 * np.sin(2 * np.pi * 8 * phase) * (phase >= 0.75)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.30 + 0.32 * max(0.0, -curl(phase)), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(1.4, 0.8, 0.15)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
