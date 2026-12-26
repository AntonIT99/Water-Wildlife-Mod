"""Pyjama shark (Poroderma africanum): model, texture and animations.

    python tools/species/pyjama_shark.py            writes the three asset files
    python tools/species/pyjama_shark.py --layout   writes a texture that shows the layout instead

An adult of 90 cm total length at real size: 16 units to the block, so 14.4 units from the snout to the end of
the tail fin. Proportions are shares of that length, `d` behind the tip of the snout and `y` above the ground,
measured on photographs of swimming animals from the side and from above. The shark rests on its flat belly,
which lies at y = 0. It is a stout catshark with a pointed head, a first dorsal fin far back and a short tail.

When threatened it curls up into a ring with its tail over the head, animation `curl`. So its body is divided into
ten bones, and inside each joint lies a sleeve turned about the joint's own axis: however far the joint bends to
either side, that sleeve closes the outside of the bend, and the stripes run on over it.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json

NAME = "pyjama_shark"
WIDTH, HEIGHT = 512, 256
DENSITY = 47        # texels per unit
UNDER_DENSITY = 24  # the plain undersides of the paired fins need less
EYE_DENSITY = 80
MOUTH_DENSITY = 20
BARBEL_DENSITY = 40
LENGTH = 14.4


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0420, 0.0325, 0.0070),
    (0.006, 0.0500, 0.0250, 0.0190),
    (0.020, 0.0590, 0.0185, 0.0335),
    (0.040, 0.0690, 0.0115, 0.0465),
    (0.062, 0.0775, 0.0070, 0.0560),
    (0.090, 0.0865, 0.0040, 0.0650),
    (0.125, 0.0965, 0.0015, 0.0718),
    (0.165, 0.1050, 0.0000, 0.0745),
    (0.205, 0.1110, 0.0000, 0.0745),
    (0.250, 0.1165, 0.0000, 0.0735),
    (0.325, 0.1200, 0.0000, 0.0705),
    (0.400, 0.1170, 0.0010, 0.0635),
    (0.475, 0.1105, 0.0065, 0.0535),
    (0.545, 0.1040, 0.0130, 0.0440),
    (0.630, 0.0955, 0.0190, 0.0345),
    (0.710, 0.0870, 0.0245, 0.0255),
    (0.785, 0.0795, 0.0310, 0.0170),
    (0.860, 0.0750, 0.0430, 0.0095),
    (0.925, 0.0825, 0.0625, 0.0050),
    (0.975, 0.0850, 0.0760, 0.0015),
])
CHAIN = ("body", "middle", "middle_2", "middle_3", "middle_4", "rear", "rear_2", "tail", "tail_2", "caudal_fin")
JOINTS = (0.200, 0.265, 0.335, 0.405, 0.475, 0.545, 0.630, 0.710, 0.785)  # between one bone of the chain and the next
SLEEVE = np.radians(40)  # how far a joint may bend before its sleeve ends
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. The belly is flat, as the animal lies on it.
SNOUT_SHAPE = [(0.42, 0.04), (0.76, 0.17), (0.96, 0.40), (1.00, 0.62), (0.86, 0.88), (0.50, 1.00)]
HEAD_SHAPE = [(0.43, 0.02), (0.78, 0.12), (0.96, 0.36), (1.00, 0.60), (0.89, 0.86), (0.54, 1.00)]
BODY_SHAPE = [(0.40, 0.03), (0.74, 0.14), (0.95, 0.35), (1.00, 0.57), (0.88, 0.84), (0.52, 1.00)]
TAIL_SHAPE = [(0.42, 0.045), (0.78, 0.18), (0.97, 0.39), (0.99, 0.57), (0.82, 0.82), (0.44, 0.98)]
POINTS = 8
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk and tail."""
    stops, shapes = [0.02, 0.055, 0.12, 0.24, 0.42, 0.60], np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, TAIL_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


def section(d):
    """Half ring across the body, in units."""
    return np.array([(fx * half_width(d) * LENGTH, (top(d) - fy * (top(d) - bot(d))) * LENGTH, z(d)) for fx, fy in [(0.0, 0.0), *shape_at(d), (0.0, 1.0)]])


FRONT = (0.000, 0.006, 0.020, 0.040, 0.062, 0.090, 0.125, 0.165, 0.200, 0.265, 0.335, 0.405, 0.475)
BACK = (0.475, 0.545, 0.630, 0.710, 0.785, 0.860, 0.925, 0.975)
# The skin is two pieces on the texture, so the ring between them is there twice.
SPLIT = len(FRONT)
STATIONS = np.array(FRONT + BACK)
# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along
# the flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH
FIRST = [0] + [SPLIT + BACK.index(at) if at in BACK else FRONT.index(at) for at in JOINTS]  # first ring of each bone

EYE = dict(d=0.0625, y=0.0610, long=0.170, high=0.088)  # half axes in units
EYE_RIM = 1.20

LAYOUT = {"skin": (2, 2), "skin_back": (2, 135), "caudal": (343, 2), "pectoral": (343, 62), "pelvic": (431, 39), "dorsal_1": (183, 213), "pectoral_under": (339, 135), "jaw": (479, 87),
          "anal": (2, 2), "dorsal_2": (219, 149), "pelvic_under": (2, 14), "eye": (337, 0), "mouth": (2, 106), "barbel": (71, 2)}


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
    # The first dorsal fin leans far back; it is clearly larger than the second.
    dorsal_1 = {"F": stand(0.548, 0.0), "M": stand(0.584, 0.0048), "R": stand(0.622, 0.0022),
                "E1": above(0.590, 0.0285), "E2": above(0.622, 0.0480), "E3": above(0.641, 0.0555), "E4": above(0.654, 0.0525), "E5": above(0.654, 0.0370),
                "E6": above(0.642, 0.0140), "E7": above(0.656, 0.0020)}
    dorsal_2 = {"F": stand(0.712, 0.0), "M": stand(0.736, 0.0030), "R": stand(0.758, 0.0014),
                "E1": above(0.742, 0.0170), "E2": above(0.765, 0.0265), "E3": above(0.779, 0.0265), "E4": above(0.784, 0.0170), "E5": above(0.789, 0.0020)}
    anal = {"F": stand(0.634, 0.0, True), "M": stand(0.672, 0.0028, True), "R": stand(0.706, 0.0012, True),
            "E1": below(0.662, 0.0180), "E2": below(0.690, 0.0300), "E3": below(0.704, 0.0310), "E4": below(0.714, 0.0240), "E5": below(0.732, 0.0020)}
    axis = lambda d: (d, float((top(d) + bot(d)) / 2), 0.0)
    caudal = {"A0": axis(0.787), "A1": axis(0.860), "A2": axis(0.935)}
    # A short tail fin with a deep, rounded lower lobe; its end is cut off almost square behind a notch.
    edge = [(0.788, 0.0330), (0.812, 0.0130), (0.836, 0.0015), (0.852, 0.0020), (0.868, 0.0165), (0.902, 0.0420), (0.938, 0.0570), (0.957, 0.0500), (0.982, 0.0480),
            (1.000, 0.0830), (0.988, 0.0980), (0.948, 0.0965), (0.900, 0.0865), (0.835, 0.0785)]
    caudal.update({f"E{i}": (*at, 0.0) for i, at in enumerate(edge, 1)})
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.016, 0.004, 0.0025), "B1": (-0.016, -0.032, 0.0056), "B2": (-0.016, -0.066, 0.0024), "M": (0.050, -0.056, 0.0029),
                "E1": (0.040, -0.012, 0), "E2": (0.082, -0.034, 0), "E3": (0.110, -0.060, 0), "E4": (0.119, -0.082, 0), "E5": (0.110, -0.101, 0),
                "E6": (0.064, -0.118, 0), "E7": (0.018, -0.112, 0), "E8": (0.003, -0.095, 0)}
    pelvic = {"B0": (-0.012, 0.004, 0.0014), "B1": (-0.012, -0.032, 0.0034), "B2": (-0.012, -0.064, 0.0012),
              "E1": (0.030, -0.018, 0), "E2": (0.059, -0.044, 0), "E3": (0.061, -0.060, 0), "E4": (0.024, -0.098, 0), "E5": (0.002, -0.104, 0)}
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


PECTORAL = paired(0.183, 0.0670, 0.0295, 12.0, 3.0)
PELVIC = paired(0.412, 0.0500, 0.0190, 14.0, 2.0)


def underside(x, d):
    """Height of the lower face of the body at a place, in units."""
    ring = section(d)[5:][::-1]
    return float(np.interp(x, ring[:, 0], ring[:, 1]))


MOUTH = dict(front=0.0390, corner=0.0720, half=0.0465)
HINGE, THROAT = 0.082, 0.108  # where the lower jaw turns and where it ends


def mouth_at(x):
    """How far back the arc of the mouth lies, in shares of the length, `x` likewise."""
    return MOUTH["front"] + (MOUTH["corner"] - MOUTH["front"]) * (np.abs(x) / MOUTH["half"]) ** 3.0


BARBEL = dict(x=0.0245, d=0.0325)  # its root, on the flap of the nostril


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, 0.80, 0))
    meshes = [model.bone("body", "root", middle_of(0.16))]
    for name, parent, d in zip(CHAIN[1:], CHAIN, JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    jaw = model.bone("jaw", "body", (0, 0.13, z(HINGE)))
    parts = fins()
    for name, parent, part in (("first_dorsal_fin", "rear_2", "dorsal_1"), ("anal_fin", "tail", "anal"), ("second_dorsal_fin", "tail_2", "dorsal_2")):
        d, y = parts[part].points["F"][:2] / LENGTH
        model.bone(name, parent, (0, y * LENGTH, z(d)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "middle_4", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])

    loft = Loft([section(d) for d in STATIONS], DENSITY, anchor=WIDEST)
    for flat, way in zip(loft.flat, WAY):
        flat[:, 0] = way * DENSITY
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat[:SPLIT]).min(axis=0)
    shift = np.array(LAYOUT["skin_back"]) - np.concatenate(loft.flat[SPLIT:]).min(axis=0) - corner
    loft.flat = [flat + shift if i >= SPLIT else flat for i, flat in enumerate(loft.flat)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        if i == SPLIT - 1:
            continue
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        skin(meshes[sum(i >= first for first in FIRST[1:])], points, flat, attrs, side, inside)

    for side in (1, -1):  # front of the snout
        ring, flat = loft.rings[0], loft.flat[0]
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 7)):
            body.add([ring[j] * (side, 1, 1) for j in corners], [flat[j] + corner + (0.6, 0) for j in corners], outward=(0, 0, -1), island="skin",
                     attrs=[(*ring[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part. It is that part's first ring turned forwards about the
    # axis of the joint, so on the outside of a bend it always lies exactly where the skin of both parts would meet.
    turned = []
    for index, mesh in zip(FIRST[1:], meshes[1:]):
        ring = loft.rings[index]
        ahead = np.stack([ring[:, 0] * np.cos(SLEEVE), ring[:, 1], ring[:, 2] - ring[:, 0] * np.sin(SLEEVE)], axis=1)
        for k in range(WIDEST):  # the back sinks towards the head: the sleeve has to stay below it
            ahead[k, 1] = min(ring[k, 1], section(0.5 + ahead[k, 2] / LENGTH)[k, 1]) - 0.015 * (k > 0)
        flat = loft.flat[index] + np.stack([ring[:, 0] * SLEEVE * DENSITY, np.zeros(POINTS)], axis=1)  # shows the skin behind it
        turned.append((index, ahead, flat))
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        for k in range(POINTS - 1):
            for side in (1, -1):
                skin(mesh, [p * (side, 1, 1) for p in (ahead[k], ring[k], ring[k + 1], ahead[k + 1])], [flat[k], loft.flat[index][k], loft.flat[index][k + 1], flat[k + 1]],
                     None, side, centre, borrowed=True)

    # Lower jaw: a low plate below the head, whose front edge is the arc of the mouth.
    def jaw_uv(x, d):
        return LAYOUT["jaw"][0] + x * LENGTH * DENSITY, LAYOUT["jaw"][1] + (d - MOUTH["front"]) * LENGTH * DENSITY

    def lining_uv(x, d):
        return LAYOUT["mouth"][0] + x * LENGTH * MOUTH_DENSITY, LAYOUT["mouth"][1] + (d - MOUTH["front"]) * LENGTH * MOUTH_DENSITY
    shares = (0.0, 0.0205, 0.0320, 0.0405, MOUTH["half"])
    lips = [(x, float(mouth_at(x))) for x in shares]
    mids, roots = [(x, HINGE + 0.003) for x in shares], [(x * 0.95, THROAT) for x in shares]
    drop = (0.040, 0.040, 0.036, 0.028, 0.012)
    low = [np.array([x * LENGTH, underside(x * LENGTH, d) - fall, z(d)]) for (x, d), fall in zip(lips, drop)]
    high = [p + (0, 0.070, 0.018) for p in low]
    middle, rear = ([np.array([x * LENGTH, underside(x * LENGTH, d) + rise, z(d)]) for x, d in row] for row, rise in ((mids, -0.036), (roots, 0.030)))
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

    # Barbels: short stout lobes hanging from the flaps of the nostrils just before the mouth.
    x, d = BARBEL["x"], BARBEL["d"]
    y = underside(x * LENGTH, d)
    foot = [np.array([(x + a) * LENGTH, y + 0.040, z(d + b)]) for a, b in ((-0.0085, -0.0040), (0.0080, -0.0030), (0.0005, 0.0085))]
    middle_foot = np.mean(foot, axis=0)
    blunt = [middle_foot + (p - middle_foot) * 0.42 + (0.03, -0.185, 0.10) for p in foot]
    for name, side in (("right", 1), ("left", -1)):
        flip = np.array([side, 1, 1])
        mesh = model.bone(f"barbel_{name}", "body", middle_foot * flip)
        at = np.array(LAYOUT["barbel"])
        width, long = 0.18 * BARBEL_DENSITY, 0.20 * BARBEL_DENSITY
        centre = (middle_foot + np.mean(blunt, axis=0)) / 2 * flip
        for j in range(3):
            a, b = j, (j + 1) % 3
            mesh.add([p * flip for p in (foot[a], foot[b], blunt[b], blunt[a])], [at, at + (width, 0), at + (width * 0.75, long), at + (width * 0.25, long)], inside=centre,
                     island="barbel", attrs=[(0.0, 0), (0.0, 0), (1.0, 0), (1.0, 0)], mirrored=j > 0 or side < 0)
        mesh.add([p * flip for p in blunt], [at + (width * 0.3, long * 0.9), at + (width * 0.7, long * 0.9), at + (width * 0.5, long * 0.7)], inside=centre, island="barbel", mirrored=True)

    # Eyes: long low domes on the upper side of the head, looking where that face looks.
    ring_a, ring_b = section(0.040), section(0.090)
    centre, normal, _, _ = frame_of([ring_a[2], ring_b[2], ring_b[3], ring_a[3]])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    along = unit(np.array([0, 0.16, 1.0]) - normal * np.dot(normal, [0, 0.16, 1.0]))  # the hind corner sits a little higher
    up = np.cross(along, normal)
    up = up if up[1] > 0 else -up
    reach = np.array([EYE["long"], EYE["high"]]) * EYE_RIM
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a, b)

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer, inner = [eye_point(1.0, a, -0.012) for a in angles], [eye_point(0.70, a, 0.050) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    ends = [*FIRST[1:], len(loft.rings) - 1]
    model.add_far(loft, corner, {name: (first, SPLIT - 1 if last == SPLIT else last) for name, first, last in zip(CHAIN, FIRST, ends)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], tolerance=0.0125)
    # The ring it curls into has to be closed from afar too, but only on its outside, the right flank.
    for name, (index, ahead, flat) in zip(CHAIN[1:], turned):
        ring, centre = loft.rings[index], (0, loft.rings[index][[0, -1], 1].mean(), loft.rings[index][0, 2])
        for a, b in ((0, 2), (2, 4), (4, 5)):
            model.far[name].add([ahead[a], ring[a], ring[b], ahead[b]], [uv + corner for uv in (flat[a], loft.flat[index][a], loft.flat[index][b], flat[b])], inside=centre, island="skin", mirrored=True)
    # The plain throat from afar is flatter than the real one and would show the roof of the mouth beside the jaw. There it
    # borrows the skin of the breast instead.
    breast = corner[0] + DENSITY * np.interp([0.0, 0.110, 0.115, 0.160], STATIONS, WAY)
    for face in model.far["body"].faces:
        if face.island == "skin" and any(abs(p[0]) < 1e-6 and p[1] < 0.6 for p in face.points) and min(p[2] for p in face.points) < z(0.11):
            face.uvs = [(float(np.interp(u, breast[:2], breast[2:])), v) for u, v in face.uvs]
    # From afar the jaw is a plain plate that lies just below that throat.
    model.far["jaw"] = Mesh()

    def far_corner(a, side, points, places):
        return points[a] * (side, 1, 1) + (0, -0.03, 0), jaw_uv(*places[a])
    for a, b, side, other in ((2, 2, -1, 1), (2, 4, 1, 1), (2, 4, -1, -1)):
        corners = [far_corner(a, side, low, lips), far_corner(b, other, low, lips), far_corner(b, other, rear, roots), far_corner(a, side, rear, roots)]
        model.far["jaw"].add([p for p, _ in corners], [uv for _, uv in corners], outward=(0, -1, 0), island="jaw", mirrored=True)
    model.far["barbel_left"] = model.far["barbel_right"] = Mesh()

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

BACK_TO_BELLY = ([0.00, 0.15, 0.30, 0.45, 0.58, 0.68, 0.78, 1.00],
                 [(150, 139, 128), (158, 147, 135), (168, 157, 145), (178, 168, 156), (200, 191, 179), (222, 214, 203), (232, 226, 216), (234, 228, 219)])
STRIPE = (46, 39, 38)
FIN = (112, 102, 95)
# The stripes of one side, from the back down: along the length their middle as a share of the way round to the belly, half their
# breadth in units and their strength. The first one meets that of the other side on the back behind the head, where both
# become one broad band; the last one is weak and broken by the gill slits.
STRIPES = [
    [(0.010, 0.080, 0.025, 0.4), (0.030, 0.090, 0.050, 0.9), (0.080, 0.100, 0.080, 1.0), (0.140, 0.092, 0.110, 1.0), (0.200, 0.072, 0.130, 1.0), (0.260, 0.045, 0.140, 1.0),
     (0.340, 0.020, 0.165, 1.0), (0.540, 0.012, 0.155, 1.0), (0.640, 0.000, 0.120, 1.0), (0.760, 0.000, 0.090, 0.9), (0.880, 0.000, 0.060, 0.6)],
    [(0.012, 0.260, 0.025, 0.3), (0.035, 0.240, 0.045, 0.9), (0.062, 0.235, 0.070, 1.0), (0.110, 0.255, 0.115, 1.0), (0.180, 0.270, 0.155, 1.0), (0.300, 0.270, 0.170, 1.0),
     (0.460, 0.280, 0.150, 1.0), (0.580, 0.300, 0.125, 1.0), (0.700, 0.340, 0.085, 1.0), (0.780, 0.390, 0.060, 0.9), (0.900, 0.450, 0.045, 0.7)],
    [(0.076, 0.415, 0.030, 0.4), (0.090, 0.410, 0.070, 1.0), (0.130, 0.430, 0.115, 1.0), (0.200, 0.460, 0.140, 1.0), (0.300, 0.475, 0.145, 1.0), (0.460, 0.500, 0.120, 1.0),
     (0.560, 0.530, 0.085, 1.0), (0.660, 0.560, 0.055, 0.8), (0.740, 0.590, 0.035, 0.0)],
    [(0.080, 0.560, 0.035, 0.0), (0.098, 0.560, 0.060, 0.75), (0.150, 0.590, 0.060, 0.8), (0.200, 0.625, 0.040, 0.7), (0.250, 0.640, 0.065, 0.9), (0.330, 0.650, 0.060, 0.8),
     (0.400, 0.660, 0.035, 0.0)],
]
GILLS = (0.1370, 0.1500, 0.1625, 0.1745, 0.1850)


def on_belly(t, d):
    """Where between back and belly the colour of a place comes from: the tip of the snout and the flesh in the
    tail fin have no white underside of their own."""
    return t * np.interp(d, [0.0, 0.012, 0.030, 0.780, 0.870], [0.62, 0.85, 1.0, 1.0, 0.62])


def belly_colour(t):
    shade = np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.66, 0.74, 0.84, 1.0], [0.92, 0.96, 1.02, 1.05, 1.02, 0.97, 0.95, 0.99, 1.0])
    return paintkit.ramp(t, *BACK_TO_BELLY) * shade[..., None]


def paint_skin(mask, attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d / LENGTH + 0.5
    girth = np.interp(ring, np.arange(len(girths)), girths)
    round_ = t * girth  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)

    colour = belly_colour(on_belly(t, d))
    fade = paintkit.step(0.76, 0.58, t)
    colour *= (1 + (0.35 + 0.65 * fade) * (0.10 * (paintkit.noise(along * 1.3, round_ * 1.6, 1) - 0.5) + 0.05 * (paintkit.noise(along * 7, round_ * 7, 2) - 0.5)))[..., None]

    # Stripes with a slightly ragged edge; on the tail they fall apart into rows of blotches.
    ragged = 0.050 * (paintkit.noise(along * 2.6, round_ * 1.2, 4) - 0.5) + 0.022 * (paintkit.noise(along * 7, round_ * 5, 5) - 0.5)
    dark = np.zeros(d.shape)
    for index, stripe in enumerate(STRIPES):
        at = np.array(stripe)
        middle, breadth, strength = (np.interp(d, at[:, 0], at[:, c]) for c in (1, 2, 3))
        strength = np.where((d < at[0, 0]) | (d > at[-1, 0]), 0, strength)
        gaps = paintkit.noise(along * 2.1 + 3.7 * index, 0 * along, 6 + index)
        broken = paintkit.step(0.60, 0.74, d) * paintkit.step(0.62, 0.36, gaps)
        breadth = breadth * (1 - 0.95 * broken) + ragged * np.interp(d, [0, 0.12], [0.3, 1.0])
        inside = np.clip((breadth - np.abs(round_ - middle * girth)) * DENSITY * 0.42 + 0.5, 0, 1)
        dark = np.maximum(dark, inside * strength * (breadth > 0.012))
    grain = 1 + 0.16 * (paintkit.noise(along * 5, round_ * 5, 12) - 0.5)
    colour = paintkit.mix(colour, np.array(STRIPE) * grain[..., None], 0.93 * dark)

    # The texels crowd together at the tip of the snout: one quiet tone there.
    tip = paintkit.ramp(t, [0.0, 0.45, 0.70, 1.0], [(120, 110, 102), (142, 131, 121), (184, 174, 163), (212, 204, 193)])
    colour = paintkit.mix(colour, tip, paintkit.step(0.020, 0.006, d))
    # The snout is dusky down to the nostrils.
    colour *= (1 - 0.13 * paintkit.step(0.075, 0.03, d) * paintkit.step(0.62, 0.45, t))[..., None]

    # Head: pale lids round the eye, the spiracle close behind it, five gill slits.
    dy = y / LENGTH
    upper = (k > 1) & (k < 5)
    lid = np.hypot((d - EYE["d"]) * LENGTH / EYE["long"], (dy - EYE["y"] - 0.16 * (d - EYE["d"])) * LENGTH / (EYE["high"] * 0.92))
    colour = paintkit.mix(colour, (196, 184, 170), 0.55 * paintkit.step(1.75, 1.35, lid) * upper)
    crease, _ = paintkit.polyline_distance(d, dy, [(0.0450, 0.0560), (0.0500, 0.0585)])
    colour = paintkit.mix(colour, STRIPE, 0.60 * paintkit.step(0.0019, 0.0007, crease) * upper)
    spiracle = np.hypot((d - 0.0835) / 0.0036, (dy - 0.0620) / 0.0030)
    colour = paintkit.mix(colour, (206, 194, 180), 0.65 * paintkit.step(2.0, 1.3, spiracle) * upper)
    colour = np.where(((spiracle < 1.0) & upper)[..., None], (40, 31, 30), colour)
    for i, at in enumerate(GILLS):
        base, height = 0.0290 + 0.0030 * i + 0.002 * (i == 4), 0.0230 - 0.0016 * i - 0.003 * (i == 4)
        up = (dy - base) / height
        line = at + 0.0035 * np.clip(up, 0, 1) ** 2 - 0.0012 * up
        inside = np.clip(5 * np.minimum(up, 1 - up), 0, 1)
        colour = paintkit.mix(colour, (208, 198, 186), 0.62 * inside * (d < line) * (d > line - 0.0044))
        colour = paintkit.mix(colour, (52, 38, 36), 0.88 * inside * paintkit.step(0.0025, 0.0010, np.abs(d - line - 0.0012)))
        colour *= (1 - 0.13 * inside * (d >= line + 0.0026) * (d < line + 0.0052))[..., None]

    # Underside of the head: the nostrils, the furrows at the corner of the mouth, its dark arc.
    below = k > 5.2
    dx = x / LENGTH
    nostril, _ = paintkit.polyline_distance(dx, d, [(0.0315, 0.0225), (0.0275, 0.0250), (0.0255, 0.0285)])
    flap, _ = paintkit.polyline_distance(dx, d, [(0.0250, 0.0290), (0.0215, 0.0325), (0.0175, 0.0330)])
    colour = paintkit.mix(colour, (188, 172, 160), 0.75 * below * paintkit.step(0.0026, 0.0010, flap))
    colour = paintkit.mix(colour, (74, 54, 50), 0.85 * below * paintkit.step(0.0030, 0.0014, nostril))
    furrow, _ = paintkit.polyline_distance(dx, d, [(0.0460, 0.0720), (0.0505, 0.0690), (0.0525, 0.0620)])
    colour = paintkit.mix(colour, (140, 118, 108), 0.6 * (k > 4.6) * paintkit.step(0.0024, 0.0008, furrow))
    # Roof of the mouth, hidden by the closed jaw: a band of small teeth behind the lip, then dark flesh.
    behind = d - mouth_at(dx)
    inside = below & (dx < MOUTH["half"] + 0.001) & (behind > -0.0018) & (d < HINGE + 0.002 - 0.013 * (dx / MOUTH["half"]) ** 4)
    roof = paintkit.ramp(behind, [0.0, 0.0012, 0.0024, 0.0066, 0.0095, 0.05], [(92, 58, 56), (92, 58, 56), (222, 212, 196), (214, 202, 186), (150, 88, 86), (78, 40, 42)])
    colour = np.where(inside[..., None], roof, colour)

    # towards the end of the tail the flesh takes on the tone of the fin around it
    colour *= (1 - 0.17 * paintkit.step(0.80, 0.88, d))[..., None]
    # soft shadow behind the root of the pectoral fin
    root = np.hypot((d - 0.216) / 0.042, (dy - 0.0260) / 0.0095)
    colour *= (1 - 0.18 * paintkit.step(1.0, 0.55, root) * (k > 3) * (k < 6))[..., None]
    return colour


def paint_jaw(attrs, girths):
    x, d = attrs[..., 0], attrs[..., 1]
    colour = belly_colour(1 - x * LENGTH / np.interp(d, STATIONS, girths))
    behind = d - mouth_at(x)
    colour = paintkit.mix(colour, (236, 226, 216), 0.7 * paintkit.step(0.0065, 0.002, behind))
    colour = paintkit.mix(colour, (158, 112, 104), 0.8 * paintkit.step(0.0018, 0.0004, behind))
    colour *= (1 - 0.08 * (behind > 0.0065) * (behind < 0.0092))[..., None]
    return colour


def paint_lining(attrs):
    """The floor of the mouth: a narrow band of teeth along the lip, the tongue behind it."""
    behind = attrs[..., 1] - mouth_at(attrs[..., 0])
    return paintkit.ramp(behind, [0.0, 0.0018, 0.0036, 0.0080, 0.0115, 0.05], [(180, 136, 126), (222, 212, 196), (214, 202, 186), (150, 88, 86), (166, 106, 102), (96, 52, 54)])


def paint_eye(attrs):
    """A cat's eye: iris of dull gold, the pupil a long level slit, pale lids."""
    a, b = attrs[..., 0], attrs[..., 1]
    rim = np.hypot(a / EYE["long"], b / EYE["high"])
    colour = paintkit.ramp(b / EYE["high"], [-1, -0.1, 0.55, 1.0], [(188, 158, 108), (168, 134, 84), (112, 88, 58), (52, 42, 36)])
    pupil = np.hypot(a / (0.72 * EYE["long"]), b / (0.32 * EYE["high"])) < 1
    colour = np.where(pupil[..., None], (14, 12, 14), colour)
    colour = np.where((rim > 0.88)[..., None], (44, 36, 34), colour)
    return np.where((rim > 1.02)[..., None], (190, 178, 164), colour)


def paint_barbel(attrs):
    return paintkit.ramp(attrs[..., 0], [0, 1], [(196, 184, 172), (224, 214, 203)])


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    edge, _ = paintkit.polyline_distance(p, q, [point / LENGTH for point in part.outline])
    low, high = part.low / LENGTH, part.high / LENGTH
    a, b = p * LENGTH, q * LENGTH
    if name.endswith("_under"):
        colour = np.broadcast_to(np.array((222, 214, 204), float), (*p.shape, 3)).copy()
        colour = paintkit.mix(colour, (150, 138, 128), 0.60 * paintkit.step(0.016, 0.002, edge) * (p > 0.003))
        return colour * (1 + 0.05 * (paintkit.noise(a * 3, b * 3, 5) - 0.5))[..., None]
    pale = np.array((150, 140, 130), float)
    if name in ("pectoral", "pelvic"):
        share = np.clip(p / high[0], 0, 1)
        colour = paintkit.ramp(share, [0, 0.30, 1.0], [(152, 141, 130), (134, 123, 114), FIN])
    elif name == "anal":
        colour = paintkit.ramp((q - low[1]) / (high[1] - low[1]), [0, 1], [(140, 130, 121), (182, 172, 160)])
    elif name == "caudal":
        height = q - 0.5 * (top(p) + bot(p))
        colour = paintkit.ramp(height, [-0.055, -0.02, 0.0, 0.02], [(156, 146, 136), (176, 165, 153), (172, 161, 149), (140, 129, 120)])
    else:
        colour = paintkit.ramp((q - low[1]) / (high[1] - low[1]), [0, 0.35, 1], [(92, 82, 78), (128, 117, 109), (148, 137, 128)])
    # diffuse dusky clouds, larger than a stripe is broad
    seed = sum(map(ord, name))
    cloud = paintkit.noise(a * 2.0, b * 2.0, seed)
    colour = colour * (1 + 0.05 * (paintkit.noise(a * 7, b * 7, seed + 1) - 0.5))[..., None]
    colour = paintkit.mix(colour, (72, 64, 61), 0.42 * paintkit.step(0.52, 0.85, cloud) * paintkit.step(0.006, 0.016, edge))
    # a thin pale seam, broader along the hind edge
    return paintkit.mix(colour, pale + 50, 0.55 * paintkit.step(0.0044, 0.0016, edge))


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    girths = [np.hypot(*np.diff(section(d)[:, :2], axis=0).T).sum() for d in STATIONS]

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha[mask] = True
    show("skin", lambda mask, attrs: paint_skin(mask, attrs, girths))
    show("jaw", lambda mask, attrs: paint_jaw(attrs, girths))
    show("mouth", lambda mask, attrs: paint_lining(attrs))
    show("eye", lambda mask, attrs: paint_eye(attrs))
    show("barbel", lambda mask, attrs: paint_barbel(attrs))
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda mask, attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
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
    # animated positions count X the other way round; the body turns about 0.16 of the length
    clip.track("root", "position", lambda phase: (-LENGTH * (swing(0.0, phase) * 0.2 + swing(0.2, phase) * 0.8), 0.0, 0))


def ring_pose(clip, phase=0.0):
    """Where the joints and the end of the tail lie in a pose of the chain, in units: a small copy of what the game does."""
    matrix, places = np.eye(4), []
    pivots = [np.array([0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d)]) for d in (0.16, *JOINTS)]
    for bone, pivot in zip(CHAIN, pivots):
        value = next(iter(clip.bones.get(bone, {}).get("rotation", {"0": (0, 0, 0)}).values()))
        rx, ry, rz = np.radians(value) * (-1, -1, 1)
        rot_x = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        rot_y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        rot_z = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        local = np.eye(4)
        local[:3, :3] = rot_z @ rot_y @ rot_x
        local[:3, 3] = pivot - local[:3, :3] @ pivot
        matrix = matrix @ local
        places.append(matrix.copy())
    # the skin itself, both flanks at every station, moved with its bone
    points = []
    for d in STATIONS:
        bone = sum(d > at for at in JOINTS)
        for side in (1, -1):
            points.append((places[bone] @ (side * half_width(d) * LENGTH, 0.5 * (top(d) + bot(d)) * LENGTH, z(d), 1))[:3])
    points.append((places[-1] @ (0, 0.09 * LENGTH, z(1.0), 1))[:3])
    return np.array(points)


# The ring: how far each bone after the head turns to the animal's left, how far it is lifted at its hind end, how far rolled.
CURL = (("middle", 30, 0, 0), ("middle_2", 30, 0, 0), ("middle_3", 32, 0, 0), ("middle_4", 33, 0, 0), ("rear", 34, 0, 0), ("rear_2", 35, 4, 0),
        ("tail", 36, 3, -2), ("tail_2", 36, 2, -1), ("caudal_fin", 7, -3, 66))


def animations():
    clips = {}

    # At rest: it lies on its belly and pectoral fins, slightly curved, and only pumps water over its gills.
    idle = animkit.Clip(4.0, 40)
    bends = (-3.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0, 4.0, 4.5, 6.0)
    for index, (bone, bend) in enumerate(zip(CHAIN, bends)):
        sway = 0.4 * max(0, index - 7)
        lift = 3 if bone == "caudal_fin" else 0
        idle.rotate(bone, lambda phase, l=lift, b=bend, s=sway: (l, b + s * animkit.sine(phase, 1), 0))
    idle.hold("anal_fin", "rotation", (0, 0, 40))  # it gives way to the side on the ground
    idle.rotate("jaw", lambda phase: (0.4 + 2.6 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    clips["idle"] = idle

    # Cruising just above the ground: a slow wave through all of the body, the pectoral fins held out level.
    swim = animkit.Clip(1.3, 26)
    undulate(swim, ([0, 0.2, 0.5, 0.8, 1.0], [0.022, 0.018, 0.040, 0.066, 0.078]), 1.0)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (8 + 1.5 * animkit.sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 6))
    clips["swim"] = swim

    dart = animkit.Clip(0.36, 12)
    undulate(dart, ([0, 0.2, 0.5, 0.8, 1.0], [0.032, 0.024, 0.052, 0.084, 0.098]), 1.05)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 22, sign * 6))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 10, sign * 6))
    clips["dart"] = dart

    # On land: it stays on its belly and throws head and tail to the same side, then to the other, rolling
    # so that both ends come off the ground. After the burst it lies still for a moment, with a last twitch.
    flop = animkit.Clip(1.6, 32)

    def beat(phase):
        return np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3) + 0.16 * np.sin(2 * np.pi * 3 * phase) * (phase >= 2 / 3)
    for bone, degrees in zip(CHAIN, (-22, 10, 9, 9, 9, 9, 9, 9, 8, 8)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * beat(phase), 0))
    flop.hold("anal_fin", "rotation", (0, 0, 40))
    flop.rotate("root", lambda phase: (0, 0, -14 * beat(phase)))
    flop.track("root", "position", lambda phase: (0, 0.24 * abs(beat(phase)), 0))
    flop.rotate("jaw", lambda phase: (1 + 5 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (4 + 10 * max(0.0, s * beat(phase)))))
    clips["flop"] = flop

    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (30, 0, 0))
    clips["gape"] = gape

    # Threatened: curled up on its belly into a ring, the tail over eyes and snout. Only the mouth breathes, very slowly.
    curl = animkit.Clip(2.5, 25)
    for bone, turn, lift, roll in CURL:
        curl.hold(bone, "rotation", (lift, turn, roll))
    for bone, value in (("pectoral_right", (0, 25, 4)), ("pectoral_left", (0, 0, -50)), ("pelvic_left", (0, 0, -25))):
        curl.hold(bone, "rotation", value)
    curl.rotate("jaw", lambda phase: (0.3 + 0.9 * (1 - np.cos(2 * np.pi * phase)), 0, 0))
    ring = ring_pose(curl)
    centre = (ring.min(axis=0) + ring.max(axis=0)) / 2
    curl.hold("root", "position", (round(float(centre[0]), 3), 0, round(float(-centre[2]), 3)))
    print("ring: %.2f x %.2f of the length" % tuple(np.ptp(ring, axis=0)[[0, 2]] / LENGTH))
    clips["curl"] = curl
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
    if not args.layout:
        check_layout(shark)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(2.5, 1.5, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
