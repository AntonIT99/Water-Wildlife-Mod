"""Small-spotted catshark (Scyliorhinus canicula): model, texture and animations.

    python tools/species/small_spotted_catshark.py            writes the three asset files
    python tools/species/small_spotted_catshark.py --layout   writes a texture that shows the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the snout to the
end of the tail fin. Proportions are shares of that length, `d` behind the tip of the snout and `y` above
the ground, measured on a photograph of a whole animal beside a scale, breadths on photographs from above
and below. The shark rests on its flat belly, which lies at y = 0.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json

NAME = "small_spotted_catshark"
WIDTH, HEIGHT = 512, 256
DENSITY = 80        # texels per unit: a small spot is about four texels wide
UNDER_DENSITY = 48  # the plain undersides of the paired fins need less
EYE_DENSITY = 130
LENGTH = 9.6


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0355, 0.0240, 0.0100),
    (0.007, 0.0430, 0.0165, 0.0235),
    (0.017, 0.0495, 0.0125, 0.0365),
    (0.033, 0.0570, 0.0090, 0.0475),
    (0.055, 0.0660, 0.0065, 0.0560),
    (0.085, 0.0765, 0.0040, 0.0610),
    (0.115, 0.0840, 0.0020, 0.0620),
    (0.150, 0.0900, 0.0008, 0.0595),
    (0.190, 0.0965, 0.0000, 0.0570),
    (0.240, 0.1030, 0.0000, 0.0560),
    (0.300, 0.1060, 0.0000, 0.0545),
    (0.360, 0.1045, 0.0000, 0.0510),
    (0.420, 0.1000, 0.0030, 0.0450),
    (0.470, 0.0945, 0.0090, 0.0385),
    (0.520, 0.0890, 0.0140, 0.0335),
    (0.573, 0.0850, 0.0180, 0.0290),
    (0.635, 0.0785, 0.0225, 0.0240),
    (0.700, 0.0730, 0.0260, 0.0190),
    (0.750, 0.0680, 0.0275, 0.0155),
    (0.795, 0.0635, 0.0295, 0.0125),
    (0.870, 0.0610, 0.0400, 0.0075),
    (0.930, 0.0700, 0.0570, 0.0045),
    (0.978, 0.0725, 0.0675, 0.0015),
])
JOINTS = (0.300, 0.520, 0.700, 0.795)  # body | middle | rear | tail | tail fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The belly is flat, as the animal lies on it.
SNOUT_SHAPE = [(0.40, 0.04), (0.72, 0.15), (0.94, 0.36), (1.00, 0.58), (0.92, 0.79), (0.70, 0.95), (0.36, 1.00)]
HEAD_SHAPE = [(0.38, 0.02), (0.70, 0.10), (0.88, 0.26), (1.00, 0.54), (0.94, 0.78), (0.72, 0.95), (0.37, 1.00)]
BODY_SHAPE = [(0.37, 0.03), (0.69, 0.13), (0.88, 0.28), (1.00, 0.53), (0.94, 0.76), (0.72, 0.94), (0.37, 1.00)]
TAIL_SHAPE = [(0.42, 0.045), (0.76, 0.17), (0.92, 0.325), (1.00, 0.52), (0.93, 0.71), (0.70, 0.89), (0.36, 0.985)]
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(d, shape):
    """Half ring across the body, in units."""
    return np.array([(fx * half_width(d) * LENGTH, (top(d) - fy * (top(d) - bot(d))) * LENGTH, z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk and tail."""
    stops, shapes = [0.02, 0.055, 0.12, 0.24, 0.42, 0.60], np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, TAIL_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


FRONT = (0.000, 0.007, 0.017, 0.033, 0.055, 0.085, 0.115, 0.150, 0.190, 0.240, 0.300, 0.360, 0.420, 0.470, 0.520)
BACK = (0.520, 0.573, 0.635, 0.700, 0.750, 0.795, 0.870, 0.930, 0.978)
# The skin is two pieces on the texture, so the ring between them is there twice.
SPLIT = len(FRONT)
STATIONS = np.array(FRONT + BACK)
# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along
# the flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH
FIRST_MIDDLE, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = FRONT.index(JOINTS[0]), SPLIT, SPLIT + BACK.index(JOINTS[2]), SPLIT + BACK.index(JOINTS[3])

EYE = dict(d=0.056, y=0.0425, long=0.128, high=0.078)  # half axes in units
EYE_RIM = 1.18

LAYOUT = {"skin": (3, 3), "skin_back": (3, 136), "pectoral": (425, 3), "pectoral_under": (437, 90), "pelvic": (398, 122), "pelvic_under": (490, 122),
          "caudal": (352, 176), "dorsal_1": (192, 210), "dorsal_2": (95, 224), "anal": (3, 226), "eye": (146, 224), "jaw": (250, 200)}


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


def on_photo(x, y):
    """A point of the hind half of the measured photograph, as length and height."""
    return (x + 1608) / 3224, y / 3224


def upright(base, edge, down=False):
    """Points of a fin on the midline: from their height over the outline of the body on the photograph."""
    (x0, y0), (x1, y1) = base
    points = {}
    for i, (x, y) in enumerate(edge, 1):
        d, _ = on_photo(x, y)
        height = abs(np.interp(x, [x0, x1], [y0, y1]) - y) / 3224
        points[f"E{i}"] = (d, float(bot(d) - height if down else top(d) + height), 0.0)
    return points


def on_tail(x, y):
    """The tail of the preserved animal is bent upwards; this lays it nearly in line with the body."""
    dx, up, turn = x - 960, 390 - y, np.radians(-5.5)
    return 0.797 + 0.974 * (dx * np.cos(turn) - up * np.sin(turn)) / 3224, 0.0465 + (dx * np.sin(turn) + up * np.cos(turn)) / 3224, 0.0


def fins():
    sink = 0.007
    stand = lambda d, h, down=False: (d, float(bot(d) + sink if down else top(d) - sink), h)
    dorsal_1 = {"F": stand(0.543, 0.0), "M": stand(0.574, 0.0040), "R": stand(0.600, 0.0020),
                **upright(((155, 200), (330, 262)), [(225, 152), (286, 116), (319, 102), (344, 105), (357, 128), (350, 182), (353, 256)])}
    dorsal_2 = {"F": stand(0.714, 0.0), "M": stand(0.742, 0.0028), "R": stand(0.764, 0.0014),
                **upright(((700, 298), (865, 324)), [(778, 263), (838, 247), (870, 251), (882, 274), (892, 320)])}
    anal = {"F": stand(0.587, 0.0, True), "M": stand(0.645, 0.0024, True), "R": stand(0.692, 0.0010, True),
            **upright(((290, 462), (640, 445)), [(372, 498), (465, 540), (505, 548), (540, 534), (652, 462)], down=True)}
    axis = lambda d: (d, float((top(d) + bot(d)) / 2), 0.0)
    caudal = {"A0": axis(0.797), "A1": axis(0.870), "A2": axis(0.945)}
    edge = [(965, 442), (1080, 492), (1215, 537), (1262, 532), (1296, 494), (1400, 398), (1482, 347), (1562, 364), (1614, 344), (1618, 212), (1590, 188), (1440, 243), (1300, 276), (1100, 338)]
    caudal.update({f"E{i}": on_tail(*at) for i, at in enumerate(edge, 1)})
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.014, 0.004, 0.0022), "B1": (-0.014, -0.028, 0.0050), "B2": (-0.014, -0.060, 0.0022), "M": (0.042, -0.052, 0.0026),
                "E1": (0.030, -0.017, 0), "E2": (0.064, -0.044, 0), "E3": (0.087, -0.069, 0), "E4": (0.095, -0.084, 0), "E5": (0.090, -0.097, 0),
                "E6": (0.050, -0.105, 0), "E7": (0.012, -0.102, 0), "E8": (0.001, -0.088, 0)}
    pelvic = {"B0": (-0.010, 0.004, 0.0012), "B1": (-0.010, -0.032, 0.0030), "B2": (-0.010, -0.064, 0.0010),
              "E1": (0.021, -0.021, 0), "E2": (0.034, -0.042, 0), "E3": (0.034, -0.053, 0), "E4": (0.012, -0.087, 0), "E5": (0.002, -0.089, 0)}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 E6", "M E6 E7 R"], ["F E3 E5 R"], "F E1 E2 E3 E4 E5 E6 E7"),
        "dorsal_2": Wedge(dorsal_2, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 R"], ["F E2 E4 R"], "F E1 E2 E3 E4 E5"),
        "anal": Wedge(anal, ["F E1 E2 M", "M E2 E3 E4", "M E4 E5 R"], ["F E2 E4 R"], "F E1 E2 E3 E4 E5"),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3 E4", "A1 E4 E5 E6", "A1 E6 E7 A2", "A2 E7 E8 E9", "A2 E9 E10 E11", "A2 E11 E12", "A1 A2 E12 E13", "A0 A1 E13 E14"],
                        ["A0 E1 E3 E5", "A0 E5 E7 A2", "A2 E7 E9 E11", "A0 A2 E11 E14"], "E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 E13 E14"),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "E1 E2 M", "M E2 E3 E4", "M E4 E5 E6", "M E6 E7 E8", "B1 M E8 B2"], ["B0 E2 E4 E6", "B0 E6 E8 B2"], "B0 E1 E2 E3 E4 E5 E6 E7 E8"),
        "pelvic": Wedge(pelvic, ["B0 E1 B1", "B1 E1 E2 E3", "B1 E3 E4 B2", "B2 E4 E5"], ["B0 E2 E4 B2"], "B0 E1 E2 E3 E4 E5"),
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


PECTORAL = paired(0.152, 0.0555, 0.0265, 13.0, 3.0)
PELVIC = paired(0.402, 0.0400, 0.0160, 14.0, 2.0)


def underside(x, d):
    """Height of the lower face of the body at a place, in units."""
    ring = section(d, shape_at(d))[5:][::-1]
    return float(np.interp(x, ring[:, 0], ring[:, 1]))


MOUTH = dict(front=0.029, corner=0.063, half=0.043)


def mouth_at(x):
    """How far back the arc of the mouth lies, in shares of the length, `x` likewise."""
    return MOUTH["front"] + (MOUTH["corner"] - MOUTH["front"]) * (np.abs(x) / MOUTH["half"]) ** 3.0


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, 0.45, 0))
    meshes = [model.bone("body", "root", middle_of(0.20))]
    for name, parent, d in zip(("middle", "rear", "tail", "caudal_fin"), ("body", "middle", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    jaw = model.bone("jaw", "body", (0, 0.10, z(0.088)))
    parts = fins()
    for name, parent, part in (("first_dorsal_fin", "rear", "dorsal_1"), ("anal_fin", "rear", "anal"), ("second_dorsal_fin", "tail", "dorsal_2")):
        d, y = parts[part].points["F"][:2] / LENGTH
        model.bone(name, parent, (0, y * LENGTH, z(d)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "middle", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])

    loft = Loft([section(d, shape_at(d)) for d in STATIONS], DENSITY, anchor=WIDEST)
    for flat, way in zip(loft.flat, WAY):
        flat[:, 0] = way * DENSITY
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat[:SPLIT]).min(axis=0)
    shift = np.array(LAYOUT["skin_back"]) - np.concatenate(loft.flat[SPLIT:]).min(axis=0) - corner
    loft.flat = [flat + shift if i >= SPLIT else flat for i, flat in enumerate(loft.flat)]
    joints = (0, FIRST_MIDDLE, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL)

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        if i == SPLIT - 1:
            continue
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        skin(meshes[sum(i >= first for first in joints[1:])], points, flat, attrs, side, inside)

    for ring, flat, girth, ahead, index in ((loft.rings[0], loft.flat[0], loft.girth[0], -1, 0),):  # front of the snout
        for side in (1, -1):
            for corners in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 8)):
                body.add([ring[j] * (side, 1, 1) for j in corners], [flat[j] + corner + (0.6, 0) for j in corners], outward=(0, 0, ahead), island="skin",
                         attrs=[(*ring[j], j, index, girth[j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in zip(joints[1:], meshes[1:]):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * ring[WIDEST, 0]
        sleeve = Loft([(ring - centre) * (0.84, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] + (DENSITY * reach, 0), loft.flat[index]]  # shows the skin behind it
        for _, k, side, points, flat, attrs in sleeve.quads(sectors=range(POINTS - 1)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Lower jaw: a low plate below the head, whose front edge is the arc of the mouth.
    def jaw_uv(x, d):
        return LAYOUT["jaw"][0] + x * LENGTH * DENSITY, LAYOUT["jaw"][1] + (d - MOUTH["front"]) * LENGTH * DENSITY
    shares = (0.0, 0.018, 0.029, 0.0375, MOUTH["half"])
    lips = [(x, float(mouth_at(x))) for x in shares]
    roots = [(x * 0.95, 0.100) for x in shares]
    drop = (0.012, 0.012, 0.011, 0.009, 0.005)
    low = [np.array([x * LENGTH, underside(x * LENGTH, d) - fall, z(d)]) for (x, d), fall in zip(lips, drop)]
    high = [p + (0, 0.05, 0.012) for p in low]
    rear = [np.array([x * LENGTH, underside(x * LENGTH, d) + 0.020, z(d)]) for x, d in roots]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a in range(4):
            places = [lips[a], lips[a + 1], roots[a + 1], roots[a]]
            jaw.add([p * flip for p in (low[a], low[a + 1], rear[a + 1], rear[a])], [jaw_uv(*p) for p in places], outward=(0, -1, 0), island="jaw", attrs=places, mirrored=side < 0)
            jaw.add([p * flip for p in (low[a], low[a + 1], high[a + 1], high[a])], [jaw_uv(*lips[j]) for j in (a, a + 1, a + 1, a)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Eyes: long low domes on the upper side of the head, looking where that face looks.
    ring_a, ring_b = section(0.040, shape_at(0.040)), section(0.074, shape_at(0.074))
    centre, normal, _, _ = frame_of([ring_a[3], ring_b[3], ring_b[4], ring_a[4]])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    along = unit(np.array([0, 0.12, 1.0]) - normal * np.dot(normal, [0, 0.12, 1.0]))  # the hind corner sits a little higher
    up = np.cross(along, normal)
    up = up if up[1] > 0 else -up
    reach = np.array([EYE["long"], EYE["high"]]) * EYE_RIM
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a, b)

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer, inner = [eye_point(1.0, a, -0.006) for a in angles], [eye_point(0.68, a, 0.040) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, FIRST_MIDDLE), "middle": (FIRST_MIDDLE, SPLIT - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL),
                                 "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0050)

    upright_frame = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone in (("dorsal_1", "first_dorsal_fin"), ("dorsal_2", "second_dorsal_fin"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        sides = (1,) if name == "caudal" else (1, -1)
        parts[name].add_to(model.mesh(bone), upright_frame, DENSITY, LAYOUT[name], name, sides=sides)
        parts[name].add_to(model.far.setdefault(bone, Mesh()), upright_frame, DENSITY, LAYOUT[name], name, sides=(1,), borrowed=True, far=True)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        for side in ("right", "left"):
            bone, mirror = f"{name}_{side}", side == "left"
            parts[name].add_to(model.mesh(bone), frame, DENSITY, LAYOUT[name], name, sides=(1,), mirror=mirror)
            parts[name].add_to(model.mesh(bone), frame, UNDER_DENSITY, LAYOUT[f"{name}_under"], f"{name}_under", sides=(-1,), mirror=mirror)
            parts[name].add_to(model.far.setdefault(bone, Mesh()), frame, DENSITY, LAYOUT[name], name, sides=(1,), mirror=mirror, borrowed=True, far=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.10, 0.22, 0.34, 0.46, 0.56, 0.65, 0.74, 1.00],
                 [(126, 104, 74), (131, 108, 77), (148, 124, 89), (178, 151, 110), (207, 180, 137), (222, 198, 156), (236, 219, 188), (244, 235, 214), (247, 240, 224)])
SPOT = (62, 40, 28)
# Vague darker saddles: place, half width there, how far down the girth they reach, strength.
SADDLES = [(0.095, 0.020, 0.34, 0.22), (0.172, 0.018, 0.50, 0.26), (0.245, 0.017, 0.46, 0.24), (0.325, 0.022, 0.62, 0.34), (0.405, 0.017, 0.48, 0.26),
           (0.475, 0.016, 0.50, 0.28), (0.562, 0.022, 0.66, 0.34), (0.645, 0.016, 0.52, 0.26), (0.725, 0.019, 0.62, 0.34), (0.800, 0.014, 0.60, 0.26), (0.880, 0.015, 0.70, 0.24)]


GILLS = (0.1100, 0.1200, 0.1300, 0.1395, 0.1485)


def scatter(low, high, spacing, count, seed):
    """Places in a rectangle, none closer to another than `spacing` there: evenly strewn, but in no rows."""
    tries = np.arange(count)
    x = low[0] + (high[0] - low[0]) * paintkit.cell_random(tries, 0, seed)
    y = low[1] + (high[1] - low[1]) * paintkit.cell_random(tries, 1, seed)
    gaps = spacing(x, y)
    chosen = np.zeros((0, 3))
    for px, py, gap in zip(x, y, gaps):
        if np.isfinite(gap) and not (np.hypot(chosen[:, 0] - px, chosen[:, 1] - py) < (chosen[:, 2] + gap) / 2).any():
            chosen = np.vstack([chosen, (px, py, gap)])
    return chosen


def spots(x, y, places, share, seed, density, stretch=1.5):
    """Strength 0..1 of irregular round spots at the points (x, y); the radius is a share of the gap to the next."""
    result = np.zeros(np.shape(x))
    wobble = 0.30 * (paintkit.noise(x * 22, y * 22, seed + 3) - 0.5)
    for index, (px, py, gap) in enumerate(places):
        size, turn, longer = (float(paintkit.cell_random(index, n, seed)) for n in (5, 6, 7))
        radius = gap * share * (0.72 + 0.60 * size)
        near = (np.abs(x - px) < 2.2 * radius) & (np.abs(y - py) < 2.2 * radius)
        a, b = x[near] - px, y[near] - py
        c, s, longer = np.cos(np.pi * turn), np.sin(np.pi * turn), 1 + (stretch - 1) * longer
        distance = np.hypot((a * c + b * s) / longer ** 0.5, (b * c - a * s) * longer ** 0.5) * (1 + wobble[near])
        result[near] = np.maximum(result[near], np.clip((radius - distance) * density + 0.5, 0, 1))
    return result


def on_belly(t, d):
    """Where between back and belly the colour of a place comes from: the tip of the snout and the flesh in the
    tail fin have no white underside of their own."""
    return t * np.interp(d, [0.0, 0.012, 0.030, 0.780, 0.870], [0.62, 0.85, 1.0, 1.0, 0.60])


def belly_colour(t):
    shade = np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.66, 0.74, 0.84, 1.0], [0.90, 0.95, 1.02, 1.05, 1.02, 0.97, 0.94, 0.99, 1.0])
    return paintkit.ramp(t, *BACK_TO_BELLY) * shade[..., None]


def paint_skin(mask, attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d / LENGTH + 0.5
    round_ = t * np.interp(ring, np.arange(len(girths)), girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)

    # form as well as colour: a ridge in shade along the back, light on its shoulder, a turn into shadow over the belly
    colour = belly_colour(on_belly(t, d))
    fade = paintkit.step(0.72, 0.58, t)
    blotch = paintkit.noise(along * 2.2, round_ * 2.6, 1)
    colour *= (1 + fade * (0.15 * (blotch - 0.5) + 0.06 * (paintkit.noise(along * 11, round_ * 11, 2) - 0.5)))[..., None]
    for at, half, reach, strength in SADDLES:
        frayed = d + 0.010 * (paintkit.noise(along * 3.5, round_ * 5, 4) - 0.5) * 2
        width = half * (1 - 0.35 * np.clip(t / reach, 0, 1))
        dark = paintkit.step(width, width * 0.55, np.abs(frayed - at)) * paintkit.step(reach, reach * 0.72, t)
        colour = paintkit.mix(colour, (98, 70, 46), 1.05 * strength * dark)

    def spacing(a, s):
        place = np.interp(a, WAY, STATIONS)
        share = s / np.interp(place, STATIONS, girths)
        gap = np.interp(share, [0, 0.25, 0.42, 0.58, 0.68], [0.080, 0.080, 0.092, 0.116, 0.150])
        gap = gap * np.interp(place, [0, 0.05, 0.13, 0.45, 0.70, 0.85, 1.0], [0.86, 0.86, 0.96, 1.0, 1.24, 1.36, 1.36])
        eye = np.hypot((place - EYE["d"]) / 0.019, (share - 0.35) / 0.12) < 1
        # beside the middle of the back a spot would run into its own mirror image; those on it come at random, not in a row
        middle = (s < 0.044) & ((s > 0.014) | (paintkit.noise(a * 7, a * 0, 8) < 0.56))
        # they thin out towards the belly along no line, and leave the gill slits clear
        lowest = np.interp(place, [0.10, 0.17], [0.58, 0.70]) - 0.13 * paintkit.noise(a * 5, s * 2, 9)
        gills = (np.min([np.abs(place - at) for at in GILLS], axis=0) < 0.0042) & (share > 0.42)
        return np.where((share > lowest) | gills | eye | middle | (place < 0.007), np.inf, gap)
    places = scatter((0.0, 0.0), (WAY[-1], 1.15), spacing, 14000, 11)
    marks = spots(along, round_, places, 0.300, 21, DENSITY)
    depth = np.interp(t, [0, 0.40, 0.60, 0.70], [0.88, 0.86, 0.72, 0.45])
    colour = paintkit.mix(colour, SPOT, marks * depth)

    # Head: pale lids round the eye, the spiracle behind it, five gill slits.
    dy = y / LENGTH
    lid = np.hypot((d - EYE["d"]) * LENGTH / EYE["long"], (dy - EYE["y"] - 0.12 * (d - EYE["d"])) * LENGTH / EYE["high"])
    colour = paintkit.mix(colour, (226, 200, 150), 0.45 * paintkit.step(1.42, 1.25, lid) * (k > 1))
    colour *= (1 - 0.16 * (lid > 1.38) * paintkit.step(1.80, 1.42, lid) * (k > 1))[..., None]
    spiracle = np.hypot((d - 0.0775) / 0.0040, (dy - 0.0405) / 0.0036)
    colour = paintkit.mix(colour, (224, 196, 148), 0.55 * (spiracle < 1.75))
    colour = np.where((spiracle < 1.0)[..., None], (44, 28, 22), colour)
    for i, at in enumerate(GILLS):
        base, height = 0.0215 + 0.0016 * i + 0.002 * (i == 4), 0.0195 - 0.0010 * i - 0.002 * (i == 4)
        up = (dy - base) / height
        line = at + 0.0035 * np.clip(up, 0, 1) ** 2 - 0.0012 * up
        inside = (up > 0) & (up < 1)
        colour = paintkit.mix(colour, (240, 218, 176), 0.62 * inside * (d < line) * (d > line - 0.0036))
        colour = paintkit.mix(colour, (72, 42, 34), 0.88 * inside * paintkit.step(0.0021, 0.0009, np.abs(d - line - 0.0010)))
        colour *= (1 - 0.13 * inside * (d >= line + 0.0022) * (d < line + 0.0044))[..., None]

    colour *= (1 - 0.10 * paintkit.step(0.5, 0.0, ring))[..., None]  # the tip faces the light

    # Underside of the head: the flaps of the nostrils, the furrows at the corner of the mouth, its dark arc.
    below = k > 5.3
    dx = x / LENGTH
    arc = mouth_at(dx)
    nostril, _ = paintkit.polyline_distance(dx, d, [(0.0250, 0.0165), (0.0205, 0.0190), (0.0190, 0.0215)])
    flap, _ = paintkit.polyline_distance(dx, d, [(0.0190, 0.0215), (0.0140, 0.0262), (0.0055, 0.0268), (0.0012, 0.0243)])
    colour = paintkit.mix(colour, (196, 164, 138), 0.60 * below * paintkit.step(0.0019, 0.0006, flap))
    colour = paintkit.mix(colour, (92, 58, 50), 0.85 * below * paintkit.step(0.0027, 0.0014, nostril))
    furrow, _ = paintkit.polyline_distance(dx, d, [(0.0430, 0.0630), (0.0480, 0.0600), (0.0495, 0.0520)])
    colour = paintkit.mix(colour, (170, 126, 106), 0.6 * (k > 4.6) * paintkit.step(0.0019, 0.0006, furrow))
    gape = below & (dx < MOUTH["half"] + 0.001) & (d > arc - 0.0017) & (d < arc + 0.007 * paintkit.step(1.0, 0.7, dx / MOUTH["half"]))
    colour = np.where(gape[..., None], (84, 44, 42), colour)

    # soft shadow behind the root of the pectoral fin and along the foot of the fins on the back
    root = np.hypot((d - 0.186) / 0.040, (dy - 0.0230) / 0.0075)
    colour *= (1 - 0.20 * paintkit.step(1.0, 0.55, root) * (k > 3) * (k < 7))[..., None]
    on_back = ((d > 0.545) & (d < 0.602)) | ((d > 0.716) & (d < 0.768))
    colour *= (1 - 0.22 * paintkit.step(0.045, 0.015, round_) * on_back)[..., None]
    return colour


def paint_jaw(attrs, girths):
    x, d = attrs[..., 0], attrs[..., 1]
    colour = belly_colour(1 - x * LENGTH / np.interp(d, STATIONS, girths))
    behind = d - mouth_at(x)
    colour = paintkit.mix(colour, (228, 192, 174), 0.6 * paintkit.step(0.0055, 0.002, behind))
    colour = paintkit.mix(colour, (150, 100, 90), 0.8 * paintkit.step(0.0016, 0.0004, behind))
    colour *= (1 - 0.07 * (behind > 0.0055) * (behind < 0.0080))[..., None]
    return colour


def paint_eye(attrs):
    """A dark cat's eye: bronze iris, the pupil a long level slit, pale lids."""
    a, b = attrs[..., 0], attrs[..., 1]
    rim = np.hypot(a / EYE["long"], b / EYE["high"])
    colour = paintkit.ramp(b / EYE["high"], [-1, -0.1, 0.55, 1.0], [(96, 74, 42), (74, 54, 34), (48, 38, 34), (26, 24, 32)])
    pupil = np.hypot(a / (0.66 * EYE["long"]), (b + 0.10 * a) / (0.36 * EYE["high"])) < 1
    colour = np.where(pupil[..., None], (12, 11, 15), colour)
    colour = np.where((rim > 0.88)[..., None], (30, 24, 24), colour)
    colour = np.where((rim > 0.96)[..., None], (226, 204, 152), colour)
    colour = np.where((np.maximum(np.abs(a + 0.040), np.abs(b - 0.026)) < 0.0100)[..., None], (232, 236, 236), colour)
    return colour


# For each fin its colour, how far apart its spots stand and where the flesh of the body ends in it.
def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    edge, _ = paintkit.polyline_distance(p, q, [point / LENGTH for point in part.outline])
    low, high = part.low / LENGTH, part.high / LENGTH
    a, b = p * LENGTH, q * LENGTH
    if name.endswith("_under"):
        colour = np.broadcast_to(np.array((244, 233, 212), float), (*p.shape, 3)).copy()
        colour = paintkit.mix(colour, (206, 180, 150), 0.60 * paintkit.step(0.012, 0.002, edge) * (p > 0.003))
        return colour * (1 + 0.05 * (paintkit.noise(a * 6, b * 6, 5) - 0.5))[..., None]
    if name in ("pectoral", "pelvic"):
        share = np.clip(p / high[0], 0, 1)
        colour = paintkit.ramp(share, [0, 0.35, 1.0], [(172, 146, 106), (160, 135, 98), (146, 122, 88)])
        gap, size, seed = (0.165, 0.255, 31) if name == "pectoral" else (0.145, 0.25, 37)
    elif name == "anal":
        colour = paintkit.ramp((q - low[1]) / (high[1] - low[1]), [0, 1], [(182, 157, 118), (194, 169, 129)])
        gap, size, seed = 0.20, 0.17, 42
    elif name == "caudal":
        height = q - 0.5 * (top(p) + bot(p))
        colour = paintkit.ramp(height, [-0.055, -0.02, 0.0, 0.02], [(224, 201, 160), (222, 197, 154), (196, 168, 124), (164, 138, 100)])
        gap, size, seed = 0.155, 0.25, 45
    else:
        colour = paintkit.ramp((q - low[1]) / (high[1] - low[1]), [0, 1], [(170, 144, 106), (202, 176, 134)])
        gap, size, seed = 0.125, 0.29, 49
    colour *= (1 + 0.12 * (paintkit.noise(a * 4, b * 4, seed) - 0.5))[..., None]
    places = scatter(low * LENGTH, high * LENGTH, lambda u, v: np.full(u.shape, gap), 1200, seed)
    off, _ = paintkit.polyline_distance(places[:, 0] / LENGTH, places[:, 1] / LENGTH, [point / LENGTH for point in part.outline])
    places = places[off > (0.0062 if name in ("pectoral", "pelvic") else 0.0048)]  # none is cut in half by the edge
    colour = paintkit.mix(colour, SPOT, 0.86 * spots(a, b, places, size, seed, DENSITY))
    colour = paintkit.mix(colour, (232, 208, 164), 0.40 * paintkit.step(0.0045, 0.0020, edge))
    return colour


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    girths = [np.hypot(*np.diff(section(d, shape_at(d))[:, :2], axis=0).T).sum() for d in STATIONS]

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha[mask] = True
    show("skin", lambda mask, attrs: paint_skin(mask, attrs, girths))
    show("jaw", lambda mask, attrs: paint_jaw(attrs, girths))
    show("eye", lambda mask, attrs: paint_eye(attrs))
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda mask, attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    return paintkit.bleed(colour, alpha, 2)


# ---------------------------------------------------------------------------------------------
# Animations.

CHAIN = ("body", "middle", "rear", "tail", "caudal_fin")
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
    clip.track("root", "position", lambda phase: (-LENGTH * (swing(0.0, phase) * 1 / 3 + swing(JOINTS[0], phase) * 2 / 3), 0.0, 0))


def animations():
    clips = {}

    # At rest: it lies on its belly and pectoral fins, slightly curved, and only pumps water over its gills.
    idle = animkit.Clip(3.6, 36)
    # The tail fin is lifted a little, so that its lower lobe touches the ground instead of sinking in.
    for bone, lift, bend, sway in (("body", 0, -3.0, 0.0), ("middle", 0, 6.0, 0.0), ("rear", 0, 8.0, 0.0), ("tail", 0, 8.0, 0.4), ("caudal_fin", 5, 9.0, 0.9)):
        idle.rotate(bone, lambda phase, l=lift, b=bend, s=sway: (l, b + s * animkit.sine(phase, 1), 0))
    idle.hold("anal_fin", "rotation", (0, 0, 38))  # it gives way to the side on the ground
    idle.rotate("jaw", lambda phase: (0.4 + 2.6 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    clips["idle"] = idle

    # Cruising just above the ground: a slow wave through all of the body, the pectoral fins held out level.
    swim = animkit.Clip(1.25, 25)
    undulate(swim, ([0, 0.2, 0.5, 0.8, 1.0], [0.022, 0.018, 0.040, 0.066, 0.078]), 1.0)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (9 + 1.5 * animkit.sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 6))
    clips["swim"] = swim

    dart = animkit.Clip(0.33, 12)
    undulate(dart, ([0, 0.2, 0.5, 0.8, 1.0], [0.032, 0.024, 0.052, 0.084, 0.098]), 1.05)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, sign * 6))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 10, sign * 6))
    clips["dart"] = dart

    # On land: it stays on its belly and throws head and tail to the same side, then to the other, rolling
    # so that both ends come off the ground. After the burst it lies still for a moment, with a last twitch.
    flop = animkit.Clip(1.6, 32)

    def curl(phase):
        return np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3) + 0.16 * np.sin(2 * np.pi * 3 * phase) * (phase >= 2 / 3)
    for bone, degrees in (("body", -20), ("middle", 20), ("rear", 20), ("tail", 17), ("caudal_fin", 14)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("root", lambda phase: (0, 0, -14 * curl(phase)))
    flop.track("root", "position", lambda phase: (0, 0.13 * abs(curl(phase)), 0))
    flop.rotate("jaw", lambda phase: (1 + 5 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (4 + 10 * max(0.0, s * curl(phase)))))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(1.5, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
