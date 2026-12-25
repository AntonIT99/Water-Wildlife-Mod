"""Nursehound (Scyliorhinus stellaris): model, texture and animations.

    python tools/species/nursehound.py            writes the three asset files
    python tools/species/nursehound.py --layout   writes a texture that shows the layout instead

An adult of 110 cm total length at real size: 16 units to the block, so 17.6 units from the snout to the
end of the tail fin. Proportions are shares of that length, `d` behind the tip of the snout and `y` above
the ground, measured on photographs of a swimming and a stranded animal from the side, breadths on some from
above. The shark rests on its flat belly, which lies at y = 0. It is much stouter than the small-spotted
catshark, with a broader head, larger fins and few large marks among its spots.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json

NAME = "nursehound"
WIDTH, HEIGHT = 512, 256
DENSITY = 40        # texels per unit: a small spot is about six texels wide, a large mark 25
UNDER_DENSITY = 24  # the plain undersides of the paired fins need less
EYE_DENSITY = 70
MOUTH_DENSITY = 20
LENGTH = 17.6


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0350, 0.0255, 0.0080),
    (0.005, 0.0435, 0.0165, 0.0270),
    (0.017, 0.0530, 0.0110, 0.0465),
    (0.033, 0.0625, 0.0080, 0.0595),
    (0.055, 0.0735, 0.0055, 0.0685),
    (0.085, 0.0860, 0.0035, 0.0750),
    (0.115, 0.0955, 0.0018, 0.0758),
    (0.150, 0.1040, 0.0008, 0.0752),
    (0.190, 0.1120, 0.0000, 0.0740),
    (0.240, 0.1185, 0.0000, 0.0725),
    (0.300, 0.1215, 0.0000, 0.0710),
    (0.360, 0.1200, 0.0000, 0.0665),
    (0.420, 0.1145, 0.0022, 0.0585),
    (0.470, 0.1080, 0.0075, 0.0495),
    (0.520, 0.1010, 0.0125, 0.0420),
    (0.573, 0.0945, 0.0165, 0.0355),
    (0.635, 0.0870, 0.0205, 0.0290),
    (0.700, 0.0800, 0.0235, 0.0230),
    (0.750, 0.0745, 0.0255, 0.0190),
    (0.795, 0.0695, 0.0280, 0.0155),
    (0.870, 0.0655, 0.0395, 0.0092),
    (0.930, 0.0740, 0.0570, 0.0055),
    (0.978, 0.0770, 0.0690, 0.0018),
])
JOINTS = (0.300, 0.520, 0.700, 0.795)  # body | middle | rear | tail | tail fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The belly is flat, as the animal lies on it.
SNOUT_SHAPE = [(0.40, 0.04), (0.72, 0.15), (0.94, 0.36), (1.00, 0.58), (0.92, 0.79), (0.70, 0.95), (0.36, 1.00)]
HEAD_SHAPE = [(0.42, 0.015), (0.76, 0.09), (0.93, 0.27), (1.00, 0.54), (0.94, 0.78), (0.72, 0.95), (0.37, 1.00)]
BODY_SHAPE = [(0.39, 0.03), (0.71, 0.13), (0.90, 0.29), (1.00, 0.53), (0.94, 0.76), (0.72, 0.94), (0.37, 1.00)]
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


FRONT = (0.000, 0.005, 0.017, 0.033, 0.055, 0.085, 0.115, 0.150, 0.190, 0.240, 0.300, 0.360, 0.420, 0.470, 0.520)
BACK = (0.520, 0.573, 0.635, 0.700, 0.750, 0.795, 0.870, 0.930, 0.978)
# The skin is two pieces on the texture, so the ring between them is there twice.
SPLIT = len(FRONT)
STATIONS = np.array(FRONT + BACK)
# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along
# the flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH
FIRST_MIDDLE, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = FRONT.index(JOINTS[0]), SPLIT, SPLIT + BACK.index(JOINTS[2]), SPLIT + BACK.index(JOINTS[3])

EYE = dict(d=0.0635, y=0.0500, long=0.235, high=0.118)  # half axes in units
EYE_RIM = 1.18

LAYOUT = {"skin": (1, 1), "skin_back": (1, 144), "caudal": (234, 190), "pectoral": (395, 35), "pectoral_under": (379, 202), "pelvic": (473, 181), "dorsal_1": (395, 1),
          "anal": (430, 40), "jaw": (434, 182), "dorsal_2": (302, 226), "pelvic_under": (1, 1), "eye": (41, 0), "mouth": (127, 227)}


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


def fins():
    sink = 0.007
    stand = lambda d, h, down=False: (d, float(bot(d) + sink if down else top(d) - sink), h)
    above = lambda d, h: (d, float(top(d) + h), 0.0)
    below = lambda d, h: (d, float(bot(d) - h), 0.0)
    dorsal_1 = {"F": stand(0.532, 0.0), "M": stand(0.568, 0.0046), "R": stand(0.602, 0.0022),
                "E1": above(0.570, 0.0235), "E2": above(0.598, 0.0400), "E3": above(0.614, 0.0465), "E4": above(0.626, 0.0445), "E5": above(0.631, 0.0330),
                "E6": above(0.624, 0.0120), "E7": above(0.636, 0.0020)}
    dorsal_2 = {"F": stand(0.700, 0.0), "M": stand(0.728, 0.0032), "R": stand(0.755, 0.0015),
                "E1": above(0.740, 0.0225), "E2": above(0.766, 0.0345), "E3": above(0.780, 0.0340), "E4": above(0.785, 0.0230), "E5": above(0.787, 0.0025)}
    anal = {"F": stand(0.610, 0.0, True), "M": stand(0.658, 0.0028, True), "R": stand(0.702, 0.0012, True),
            "E1": below(0.645, 0.0185), "E2": below(0.676, 0.0315), "E3": below(0.692, 0.0335), "E4": below(0.703, 0.0280), "E5": below(0.724, 0.0020)}
    axis = lambda d: (d, float((top(d) + bot(d)) / 2), 0.0)
    caudal = {"A0": axis(0.797), "A1": axis(0.870), "A2": axis(0.945)}
    # The tail fin lies nearly in line with the body; its end is cut off almost square behind a notch.
    edge = [(0.798, 0.0290), (0.832, 0.0120), (0.860, 0.0015), (0.874, 0.0010), (0.886, 0.0085), (0.918, 0.0330), (0.947, 0.0510), (0.966, 0.0450), (0.986, 0.0455),
            (1.000, 0.0800), (0.990, 0.0925), (0.952, 0.0870), (0.905, 0.0755), (0.840, 0.0690)]
    caudal.update({f"E{i}": (*at, 0.0) for i, at in enumerate(edge, 1)})
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.016, 0.005, 0.0025), "B1": (-0.016, -0.034, 0.0056), "B2": (-0.016, -0.072, 0.0024), "M": (0.048, -0.060, 0.0029),
                "E1": (0.036, -0.016, 0), "E2": (0.076, -0.043, 0), "E3": (0.102, -0.070, 0), "E4": (0.111, -0.088, 0), "E5": (0.104, -0.105, 0),
                "E6": (0.060, -0.119, 0), "E7": (0.016, -0.118, 0), "E8": (0.002, -0.103, 0)}
    pelvic = {"B0": (-0.012, 0.004, 0.0014), "B1": (-0.012, -0.036, 0.0034), "B2": (-0.012, -0.072, 0.0012),
              "E1": (0.024, -0.022, 0), "E2": (0.041, -0.046, 0), "E3": (0.041, -0.060, 0), "E4": (0.015, -0.098, 0), "E5": (0.002, -0.100, 0)}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 E6", "M E6 E7 R"], ["F E2 E4 E7"], "F E1 E2 E3 E4 E5 E6 E7"),
        "dorsal_2": Wedge(dorsal_2, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 R"], ["F E2 E3 E5"], "F E1 E2 E3 E4 E5"),
        "anal": Wedge(anal, ["F E1 E2 M", "M E2 E3 E4", "M E4 E5 R"], ["F E2 E4 E5"], "F E1 E2 E3 E4 E5"),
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


PECTORAL = paired(0.166, 0.0690, 0.0295, 13.0, 3.0)
PELVIC = paired(0.428, 0.0470, 0.0190, 14.0, 2.0)


def underside(x, d):
    """Height of the lower face of the body at a place, in units."""
    ring = section(d, shape_at(d))[5:][::-1]
    return float(np.interp(x, ring[:, 0], ring[:, 1]))


MOUTH = dict(front=0.0310, corner=0.0700, half=0.0510)
HINGE, THROAT = 0.082, 0.108  # where the lower jaw turns and where it ends


def mouth_at(x):
    """How far back the arc of the mouth lies, in shares of the length, `x` likewise."""
    return MOUTH["front"] + (MOUTH["corner"] - MOUTH["front"]) * (np.abs(x) / MOUTH["half"]) ** 3.0


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, 0.95, 0))
    meshes = [model.bone("body", "root", middle_of(0.20))]
    for name, parent, d in zip(("middle", "rear", "tail", "caudal_fin"), ("body", "middle", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    jaw = model.bone("jaw", "body", (0, 0.16, z(HINGE)))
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

    def lining_uv(x, d):
        return LAYOUT["mouth"][0] + x * LENGTH * MOUTH_DENSITY, LAYOUT["mouth"][1] + (d - MOUTH["front"]) * LENGTH * MOUTH_DENSITY
    shares = (0.0, 0.0215, 0.0345, 0.0445, MOUTH["half"])
    lips = [(x, float(mouth_at(x))) for x in shares]
    mids, roots = [(x, HINGE + 0.003) for x in shares], [(x * 0.95, THROAT) for x in shares]
    drop = (0.036, 0.036, 0.033, 0.026, 0.014)
    low = [np.array([x * LENGTH, underside(x * LENGTH, d) - fall, z(d)]) for (x, d), fall in zip(lips, drop)]
    high = [p + (0, 0.075, 0.020) for p in low]
    middle, rear = ([np.array([x * LENGTH, underside(x * LENGTH, d) + rise, z(d)]) for x, d in row] for row, rise in ((mids, -0.016), (roots, 0.036)))
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a in range(4):
            for (front, before), (back, after) in (((low, lips), (middle, mids)), ((middle, mids), (rear, roots))):
                places = [before[a], before[a + 1], after[a + 1], after[a]]
                jaw.add([p * flip for p in (front[a], front[a + 1], back[a + 1], back[a])], [jaw_uv(*p) for p in places], outward=(0, -1, 0), island="jaw", attrs=places,
                        mirrored=side < 0)
            jaw.add([p * flip for p in (low[a], low[a + 1], high[a + 1], high[a])], [jaw_uv(lips[j][0] * 0.96, lips[j][1] + 0.0065) for j in (a, a + 1, a + 1, a)], outward=(0, 0, -1), island="jaw", mirrored=True)
            places = [lips[a], lips[a + 1], roots[a + 1], roots[a]]  # the floor of the mouth, seen only while it is open
            jaw.add([p * flip for p in (high[a], high[a + 1], rear[a + 1] + (0, 0.05, 0), rear[a] + (0, 0.05, 0))], [lining_uv(*p) for p in places], outward=(0, 1, 0), island="mouth",
                    attrs=places, mirrored=side < 0)

    # Eyes: long low domes on the upper side of the head, looking where that face looks.
    ring_a, ring_b = section(0.044, shape_at(0.044)), section(0.083, shape_at(0.083))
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
    outer, inner = [eye_point(1.0, a, -0.012) for a in angles], [eye_point(0.68, a, 0.062) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, FIRST_MIDDLE), "middle": (FIRST_MIDDLE, SPLIT - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL),
                                 "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], tolerance=0.0050)
    # From afar the jaw is a plain plate, a little lower, as it covers the dark roof of the mouth.
    model.far["jaw"] = Mesh()
    def far_corner(a, side, points, places):
        return points[a] * (side, 1, 1) + (0, -0.05, 0), jaw_uv(*places[a])
    for a, b, side, other in ((2, 2, -1, 1), (2, 4, 1, 1), (2, 4, -1, -1)):
        corners = [far_corner(a, side, low, lips), far_corner(b, other, low, lips), far_corner(b, other, rear, roots), far_corner(a, side, rear, roots)]
        model.far["jaw"].add([p for p, _ in corners], [uv for _, uv in corners], outward=(0, -1, 0), island="jaw", mirrored=True)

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
                 [(108, 91, 75), (114, 96, 79), (131, 112, 93), (158, 137, 115), (187, 166, 142), (209, 190, 166), (229, 214, 193), (241, 231, 215), (246, 239, 227)])
SPOT = (56, 38, 30)
# Dusky saddles: place, half width there, how far down the girth they reach, strength.
SADDLES = [(0.215, 0.022, 0.40, 0.30), (0.325, 0.026, 0.52, 0.42), (0.435, 0.022, 0.48, 0.36),
           (0.565, 0.028, 0.58, 0.46), (0.655, 0.018, 0.46, 0.34), (0.738, 0.024, 0.60, 0.46), (0.822, 0.018, 0.56, 0.36), (0.905, 0.018, 0.70, 0.36)]


GILLS = (0.1220, 0.1330, 0.1440, 0.1545, 0.1645)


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


def marks_large(x, y, places, seed, density):
    """The large marks: irregular blots, many of them rings or hooks round a paler middle. Returns how dark a place
    is, 0..1."""
    dark = np.zeros(np.shape(x))
    ragged = (paintkit.noise(x * 3.4, y * 3.4, seed + 3) - 0.5) + 0.6 * (paintkit.noise(x * 8, y * 8, seed + 4) - 0.5)
    for index, (px, py, gap) in enumerate(places):
        size, turn, longer, kind, opening = (float(paintkit.cell_random(index, n, seed)) for n in (5, 6, 7, 8, 9))
        radius = gap * (0.17 + 0.17 * size ** 1.5)
        a, b = x - px, y - py
        c, s, longer = np.cos(np.pi * turn), np.sin(np.pi * turn), 1 + 0.7 * longer
        u, v = (a * c + b * s) / longer ** 0.5, (b * c - a * s) * longer ** 0.5
        distance = np.hypot(u, v) + 0.62 * radius * ragged
        blot = np.clip((radius - distance) * density * 0.42 + 0.5, 0, 1)
        if kind < 0.60 and radius > 0.17:  # a ring, mostly open to one side
            core = np.clip((radius * 0.46 - distance) * density * 0.45 + 0.5, 0, 1)
            angle = np.abs((np.arctan2(v, u) - 2 * np.pi * opening + np.pi) % (2 * np.pi) - np.pi)
            gate = np.clip((0.75 - angle) * 3, 0, 1) * (distance > radius * 0.35) if kind < 0.38 else 0.0
            blot = blot * (1 - 0.58 * np.maximum(core, gate))
        dark = np.maximum(dark, blot)
    return dark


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
    blotch = paintkit.noise(along * 1.1, round_ * 1.3, 1)
    colour *= (1 + fade * (0.17 * (blotch - 0.5) + 0.07 * (paintkit.noise(along * 6, round_ * 6, 2) - 0.5)))[..., None]
    # pale clouds in the skin between the marks
    cloud = paintkit.noise(along * 1.9, round_ * 1.9, 14)
    colour = paintkit.mix(colour, (222, 200, 176), 0.36 * fade * paintkit.step(0.12, 0.22, t) * paintkit.step(0.60, 0.80, cloud) * paintkit.step(0.10, 0.20, d))
    for at, half, reach, strength in SADDLES:
        frayed = d + 0.016 * (paintkit.noise(along * 1.8, round_ * 2.6, 4) - 0.5) * 2
        width = half * (1 - 0.35 * np.clip(t / reach, 0, 1))
        dark = paintkit.step(width, width * 0.45, np.abs(frayed - at)) * paintkit.step(reach, reach * 0.62, t)
        colour = paintkit.mix(colour, (74, 54, 42), strength * dark)

    def girth_at(a):
        return np.interp(np.interp(a, WAY, STATIONS), STATIONS, girths)

    def spacing_large(a, s):
        place, share = np.interp(a, WAY, STATIONS), s / girth_at(a)
        gap = np.interp(place, [0.18, 0.30, 0.55, 0.75, 1.0], [0.70, 0.86, 0.82, 0.68, 0.54])
        return np.where((place < 0.185) | (place > 0.965) | (s < 0.42 * gap) | (share > np.interp(place, [0.2, 0.5, 0.8], [0.56, 0.60, 0.72])), np.inf, gap)
    large_places = scatter((0.0, 0.0), (WAY[-1], 3.9), spacing_large, 5000, 11)
    large = marks_large(along, round_, large_places, 23, DENSITY)
    colour = paintkit.mix(colour, SPOT, large * np.interp(t, [0, 0.45, 0.62, 0.72], [0.84, 0.84, 0.74, 0.55]))

    def spacing(a, s):
        place, share = np.interp(a, WAY, STATIONS), s / girth_at(a)
        gap = np.interp(share, [0, 0.25, 0.42, 0.58, 0.68], [0.25, 0.255, 0.30, 0.37, 0.47])
        gap = gap * np.interp(place, [0, 0.05, 0.13, 0.24, 0.45, 0.85, 1.0], [0.66, 0.68, 0.80, 1.00, 1.06, 0.95, 0.88])
        eye = np.hypot((place - EYE["d"]) / 0.020, (share - 0.36) / 0.11) < 1
        # beside the middle of the back a spot would run into its own mirror image; those on it come at random, not in a row
        middle = (s < 0.125) & ((s > 0.035) | (paintkit.noise(a * 3.5, a * 0, 8) < 0.56))
        # they thin out towards the belly along no line, and leave the gill slits clear
        lowest = np.interp(place, [0.10, 0.19], [0.58, 0.69]) - 0.13 * paintkit.noise(a * 2.6, s * 1.1, 9)
        gills = (place > GILLS[0] - 0.005) & (place < GILLS[-1] + 0.006) & (share > 0.40)
        crowded = (np.hypot(a[:, None] - large_places[:, 0], s[:, None] - large_places[:, 1]) < 0.36 * large_places[:, 2] + 0.06).any(axis=1)
        return np.where(crowded | (share > lowest) | gills | eye | middle | (place < 0.007), np.inf, gap)
    places = scatter((0.0, 0.0), (WAY[-1], 3.9), spacing, 14000, 11)
    marks = spots(along, round_, places, 0.235, 21, DENSITY * 0.8, 1.7)
    depth = np.interp(t, [0, 0.40, 0.60, 0.70], [0.80, 0.80, 0.70, 0.45])
    colour = paintkit.mix(colour, SPOT, marks * depth)

    # The texels crowd together at the tip of the snout: one quiet tone there.
    tip = paintkit.ramp(t, [0.0, 0.45, 0.70, 1.0], [(128, 109, 90), (150, 130, 109), (196, 178, 155), (218, 203, 183)])
    colour = paintkit.mix(colour, tip, paintkit.step(0.017, 0.006, d))

    # Head: pale lids round the eye, the spiracle behind it, five gill slits.
    dy = y / LENGTH
    lid = np.hypot((d - EYE["d"]) * LENGTH / EYE["long"], (dy - EYE["y"] - 0.12 * (d - EYE["d"])) * LENGTH / EYE["high"])
    colour = paintkit.mix(colour, (222, 200, 172), 0.50 * paintkit.step(1.42, 1.25, lid) * (k > 1))
    colour *= (1 - 0.16 * (lid > 1.38) * paintkit.step(1.80, 1.42, lid) * (k > 1))[..., None]
    # The lids run out into a crease before and behind the eye, as on a cat's.
    crease, _ = paintkit.polyline_distance(d, dy, [(0.0450, 0.0440), (0.0500, 0.0478)])
    hind, _ = paintkit.polyline_distance(d, dy, [(0.0775, 0.0525), (0.0820, 0.0535)])
    colour = paintkit.mix(colour, (66, 48, 40), 0.62 * paintkit.step(0.0019, 0.0007, np.minimum(crease, hind)) * (k > 1))
    spiracle = np.hypot((d - 0.0870) / 0.0032, (dy - 0.0500) / 0.0040)
    colour = paintkit.mix(colour, (216, 190, 164), 0.35 * paintkit.step(2.1, 1.3, spiracle))
    colour = np.where((spiracle < 1.0)[..., None], (44, 28, 22), colour)
    for i, at in enumerate(GILLS):
        base, height = 0.0270 + 0.0022 * i + 0.003 * (i == 4), 0.0210 - 0.0012 * i - 0.003 * (i == 4)
        up = (dy - base) / height
        line = at + 0.0035 * np.clip(up, 0, 1) ** 2 - 0.0012 * up
        inside = np.clip(5 * np.minimum(up, 1 - up), 0, 1)
        colour = paintkit.mix(colour, (226, 206, 182), 0.62 * inside * (d < line) * (d > line - 0.0036))
        colour = paintkit.mix(colour, (72, 42, 34), 0.88 * inside * paintkit.step(0.0021, 0.0009, np.abs(d - line - 0.0010)))
        colour *= (1 - 0.13 * inside * (d >= line + 0.0022) * (d < line + 0.0044))[..., None]

    # Underside of the head: the flaps of the nostrils, the furrows at the corner of the mouth, its dark arc.
    below = k > 5.3
    dx = x / LENGTH
    arc = mouth_at(dx)
    # The flaps of the nostrils are small and lie far apart, well ahead of the mouth.
    nostril, _ = paintkit.polyline_distance(dx, d, [(0.0330, 0.0165), (0.0280, 0.0188), (0.0262, 0.0212)])
    flap, _ = paintkit.polyline_distance(dx, d, [(0.0262, 0.0212), (0.0215, 0.0240), (0.0170, 0.0222), (0.0165, 0.0190)])
    colour = paintkit.mix(colour, (190, 158, 138), 0.65 * below * paintkit.step(0.0022, 0.0008, flap))
    colour = paintkit.mix(colour, (84, 54, 48), 0.85 * below * paintkit.step(0.0029, 0.0014, nostril))
    furrow, _ = paintkit.polyline_distance(dx, d, [(0.0505, 0.0700), (0.0555, 0.0675), (0.0580, 0.0600)])
    colour = paintkit.mix(colour, (160, 122, 104), 0.6 * (k > 4.6) * paintkit.step(0.0022, 0.0008, furrow))
    # Roof of the mouth, hidden by the closed jaw: a band of small teeth behind the lip, then dark flesh.
    behind = d - arc
    inside = below & (dx < MOUTH["half"] + 0.001) & (behind > -0.0016) & (d < HINGE + 0.002 - 0.013 * (dx / MOUTH["half"]) ** 4)
    roof = paintkit.ramp(behind, [0.0, 0.0010, 0.0020, 0.0060, 0.0085, 0.05], [(92, 52, 48), (92, 52, 48), (222, 208, 190), (214, 196, 178), (150, 84, 80), (78, 38, 40)])
    colour = np.where(inside[..., None], roof, colour)

    # soft shadow behind the root of the pectoral fin and along the foot of the fins on the back
    root = np.hypot((d - 0.206) / 0.046, (dy - 0.0260) / 0.0085)
    colour *= (1 - 0.20 * paintkit.step(1.0, 0.55, root) * (k > 3) * (k < 7))[..., None]
    on_back = ((d > 0.536) & (d < 0.604)) | ((d > 0.703) & (d < 0.757))
    colour *= (1 - 0.22 * paintkit.step(0.10, 0.03, round_) * on_back)[..., None]
    return colour


def paint_jaw(attrs, girths):
    x, d = attrs[..., 0], attrs[..., 1]
    colour = belly_colour(1 - x * LENGTH / np.interp(d, STATIONS, girths))
    behind = d - mouth_at(x)
    colour = paintkit.mix(colour, (226, 196, 180), 0.6 * paintkit.step(0.0055, 0.002, behind))
    colour = paintkit.mix(colour, (150, 100, 90), 0.8 * paintkit.step(0.0016, 0.0004, behind))
    colour *= (1 - 0.07 * (behind > 0.0055) * (behind < 0.0080))[..., None]
    return colour


def paint_lining(attrs):
    """The floor of the mouth: a narrow band of teeth along the lip, the tongue behind it."""
    x, d = attrs[..., 0], attrs[..., 1]
    behind = d - mouth_at(x)
    colour = paintkit.ramp(behind, [0.0, 0.0015, 0.0030, 0.0070, 0.0100, 0.05], [(176, 128, 116), (222, 208, 190), (214, 196, 178), (150, 84, 80), (164, 100, 94), (96, 48, 48)])
    return colour


def paint_eye(attrs):
    """A dark cat's eye: bronze iris, the pupil a long level slit, pale lids."""
    a, b = attrs[..., 0], attrs[..., 1]
    rim = np.hypot(a / EYE["long"], b / EYE["high"])
    colour = paintkit.ramp(b / EYE["high"], [-1, -0.1, 0.55, 1.0], [(142, 132, 104), (118, 108, 84), (72, 64, 56), (34, 30, 34)])
    pupil = np.hypot(a / (0.74 * EYE["long"]), (b + 0.10 * a) / (0.34 * EYE["high"])) < 1
    colour = np.where(pupil[..., None], (12, 11, 15), colour)
    colour = np.where((rim > 0.90)[..., None], (58, 44, 38), colour)
    colour = np.where((rim > 0.98)[..., None], (184, 160, 136), colour)
    colour = np.where((np.maximum(np.abs(a + 0.075), np.abs(b - 0.040)) < 0.0150)[..., None], (232, 236, 236), colour)
    return colour


# For each fin its colour, how far apart its spots stand and where the flesh of the body ends in it.
def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    edge, _ = paintkit.polyline_distance(p, q, [point / LENGTH for point in part.outline])
    low, high = part.low / LENGTH, part.high / LENGTH
    a, b = p * LENGTH, q * LENGTH
    if name.endswith("_under"):
        colour = np.broadcast_to(np.array((243, 234, 220), float), (*p.shape, 3)).copy()
        colour = paintkit.mix(colour, (196, 172, 150), 0.55 * paintkit.step(0.012, 0.002, edge) * (p > 0.003))
        return colour * (1 + 0.05 * (paintkit.noise(a * 3, b * 3, 5) - 0.5))[..., None]
    if name in ("pectoral", "pelvic"):
        share = np.clip(p / high[0], 0, 1)
        colour = paintkit.ramp(share, [0, 0.35, 1.0], [(146, 126, 105), (138, 118, 98), (128, 109, 91)])
        gap, size, seed = (0.36, 0.25, 31) if name == "pectoral" else (0.34, 0.25, 37)
    elif name == "anal":
        colour = paintkit.ramp((q - low[1]) / (high[1] - low[1]), [0, 1], [(180, 158, 134), (190, 168, 143)])
        gap, size, seed = 0.40, 0.25, 42
    elif name == "caudal":
        height = q - 0.5 * (top(p) + bot(p))
        colour = paintkit.ramp(height, [-0.055, -0.02, 0.0, 0.02], [(206, 186, 162), (200, 178, 152), (168, 144, 120), (138, 115, 96)])
        gap, size, seed = 0.36, 0.27, 45
    else:
        colour = paintkit.ramp((q - low[1]) / (high[1] - low[1]), [0, 1], [(140, 117, 98), (166, 142, 120)])
        gap, size, seed = 0.34, 0.26, 49 if name == "dorsal_1" else 54
    colour *= (1 + 0.12 * (paintkit.noise(a * 2.2, b * 2.2, seed) - 0.5))[..., None]
    places = scatter(low * LENGTH, high * LENGTH, lambda u, v: np.full(u.shape, gap), 1200, seed)
    off, _ = paintkit.polyline_distance(places[:, 0] / LENGTH, places[:, 1] / LENGTH, [point / LENGTH for point in part.outline])
    places = places[off > (0.0085 if name in ("pectoral", "pelvic") else 0.0070)]  # none is cut in half by the edge
    colour = paintkit.mix(colour, SPOT, 0.86 * spots(a, b, places, size, seed, DENSITY))
    colour = paintkit.mix(colour, (228, 212, 192), 0.50 * paintkit.step(0.0042, 0.0016, edge))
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
    show("mouth", lambda mask, attrs: paint_lining(attrs))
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
    idle = animkit.Clip(4.0, 40)
    # The tail fin is lifted a little, so that its lower lobe touches the ground instead of sinking in.
    for bone, lift, bend, sway in (("body", 0, -3.0, 0.0), ("middle", 0, 6.0, 0.0), ("rear", 0, 8.0, 0.0), ("tail", 0, 8.0, 0.4), ("caudal_fin", 5, 9.0, 0.9)):
        idle.rotate(bone, lambda phase, l=lift, b=bend, s=sway: (l, b + s * animkit.sine(phase, 1), 0))
    idle.hold("anal_fin", "rotation", (0, 0, 50))  # it gives way to the side on the ground
    idle.rotate("jaw", lambda phase: (0.4 + 2.6 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    clips["idle"] = idle

    # Cruising just above the ground: a slow wave through all of the body, the pectoral fins held out level.
    swim = animkit.Clip(1.3, 26)
    undulate(swim, ([0, 0.2, 0.5, 0.8, 1.0], [0.022, 0.018, 0.040, 0.066, 0.078]), 1.0)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (9 + 1.5 * animkit.sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 6))
    clips["swim"] = swim

    dart = animkit.Clip(0.36, 12)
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
    flop.track("root", "position", lambda phase: (0, 0.29 * abs(curl(phase)), 0))
    flop.rotate("jaw", lambda phase: (1 + 5 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (4 + 10 * max(0.0, s * curl(phase)))))
    clips["flop"] = flop

    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (30, 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(2.5, 1.5, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
