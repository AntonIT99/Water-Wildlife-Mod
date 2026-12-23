"""Port Jackson shark (Heterodontus portusjacksoni): model, texture and animations.

    python tools/species/port_jackson_shark.py            writes the three asset files
    python tools/species/port_jackson_shark.py --layout   writes a texture that shows the layout instead

An adult of 110 cm total length at real size: 16 units to the block, so 17.6 units from the snout to the
tip of the tail. Proportions are shares of that length, `d` behind the tip of the snout and `y` above the
ground, measured on photographs and plates of whole animals from the side, breadths on photographs from
the front and from above. The shark rests on its flat belly and its broad pectoral fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json

NAME = "port_jackson_shark"
WIDTH, HEIGHT = 512, 512
DENSITY = 40        # texels per unit: 704 along the animal
UNDER_DENSITY = 26  # the plain undersides of the paired fins need less
EYE_DENSITY = 62
LENGTH = 17.6


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of the middle of the back and of the belly, half
# width. The ridges above the eyes rise higher than this; they are part of the cross-sections.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0740, 0.0490, 0.0270),
    (0.008, 0.0920, 0.0465, 0.0430),
    (0.024, 0.1130, 0.0445, 0.0555),
    (0.046, 0.1330, 0.0400, 0.0640),
    (0.068, 0.1450, 0.0290, 0.0690),
    (0.090, 0.1500, 0.0150, 0.0725),
    (0.112, 0.1520, 0.0090, 0.0745),
    (0.136, 0.1540, 0.0075, 0.0755),
    (0.170, 0.1570, 0.0062, 0.0755),
    (0.215, 0.1605, 0.0057, 0.0740),
    (0.270, 0.1640, 0.0057, 0.0710),
    (0.330, 0.1640, 0.0060, 0.0655),
    (0.420, 0.1550, 0.0095, 0.0530),
    (0.480, 0.1455, 0.0190, 0.0440),
    (0.540, 0.1350, 0.0310, 0.0360),
    (0.600, 0.1250, 0.0425, 0.0295),
    (0.660, 0.1160, 0.0515, 0.0240),
    (0.730, 0.1060, 0.0580, 0.0185),
    (0.800, 0.1050, 0.0660, 0.0140),
    (0.875, 0.1370, 0.1030, 0.0075),
    (0.962, 0.1810, 0.1700, 0.0015),
])
JOINTS = (0.420, 0.660, 0.800)  # body | rear | tail | tail fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back; a ridge lies above it. High and narrow above, broad and
# flat below: from the front the animal is a pear, from the side its flanks lean inwards.
SHAPES = {
    0.000: [(0.45, 0.04), (0.78, 0.16), (0.96, 0.38), (1.00, 0.58), (0.93, 0.80), (0.68, 0.95), (0.35, 1.00)],
    0.024: [(0.44, 0.03), (0.74, 0.14), (0.92, 0.38), (1.00, 0.62), (0.96, 0.82), (0.74, 0.96), (0.38, 1.00)],
    0.046: [(0.38, 0.00), (0.63, 0.05), (0.82, 0.30), (1.00, 0.63), (0.97, 0.82), (0.78, 0.96), (0.40, 1.00)],
    0.068: [(0.36, -0.040), (0.57, -0.02), (0.72, 0.27), (1.00, 0.65), (0.97, 0.83), (0.80, 0.95), (0.42, 1.00)],
    0.090: [(0.37, -0.110), (0.535, -0.090), (0.680, 0.27), (1.00, 0.66), (0.97, 0.83), (0.80, 0.95), (0.42, 1.00)],
    0.112: [(0.37, -0.105), (0.535, -0.080), (0.700, 0.28), (1.00, 0.66), (0.97, 0.83), (0.80, 0.95), (0.42, 1.00)],
    0.136: [(0.34, -0.005), (0.570, 0.045), (0.780, 0.28), (1.00, 0.66), (0.97, 0.83), (0.80, 0.95), (0.42, 1.00)],
    0.215: [(0.28, 0.02), (0.560, 0.11), (0.800, 0.31), (0.98, 0.60), (1.00, 0.79), (0.82, 0.94), (0.42, 1.00)],
    0.330: [(0.25, 0.02), (0.540, 0.12), (0.790, 0.32), (0.97, 0.59), (1.00, 0.78), (0.82, 0.94), (0.42, 1.00)],
    0.480: [(0.33, 0.035), (0.650, 0.15), (0.870, 0.34), (1.00, 0.58), (0.97, 0.77), (0.76, 0.93), (0.40, 1.00)],
    0.660: [(0.40, 0.05), (0.760, 0.19), (0.940, 0.36), (1.00, 0.54), (0.94, 0.73), (0.70, 0.91), (0.36, 0.99)],
}
SHAPE_AT, SHAPE = np.array(list(SHAPES)), np.array(list(SHAPES.values()))
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def shape_at(d):
    return [tuple(np.interp(d, SHAPE_AT, SHAPE[:, k, c]) for c in (0, 1)) for k in range(SHAPE.shape[1])]


def section(d):
    """Half ring across the body, in units. Where the tail is thin, two of its points lie on their neighbours,
    which saves the faces between them."""
    ring = np.array([(fx * half_width(d) * LENGTH, (top(d) - fy * (top(d) - bot(d))) * LENGTH, z(d)) for fx, fy in [(0.0, 0.0), *shape_at(d), (0.0, 1.0)]])
    if d > JOINTS[1] + 0.001:
        ring[1], ring[7] = ring[0], ring[8]
    return ring


FRONT = (0.000, 0.008, 0.024, 0.046, 0.068, 0.090, 0.112, 0.136, 0.195, 0.265, 0.335, 0.420)
BACK = (0.420, 0.480, 0.540, 0.600, 0.660, 0.730, 0.800, 0.875, 0.962)
# The skin is two pieces on the texture, so the ring between them is there twice.
SPLIT = len(FRONT)
STATIONS = np.array(FRONT + BACK)
# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along
# the flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS)) + 0.35 * np.diff(OUTLINE("top", STATIONS)) * (STATIONS[1:] < 0.1)))]) * LENGTH
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = SPLIT, SPLIT + BACK.index(JOINTS[1]), SPLIT + BACK.index(JOINTS[2])

EYE = dict(d=0.092, y=0.1330, long=0.225, high=0.140)  # half axes in units
EYE_RIM = 1.25

LAYOUT = {"skin": (3, 3), "skin_back": (3, 208), "pectoral": (3, 362), "caudal": (138, 376), "dorsal_1": (292, 362), "dorsal_2": (420, 360), "anal": (420, 436),
          "pelvic": (440, 212), "pelvic_under": (440, 285), "pectoral_under": (420, 3), "spine": (480, 90), "eye": (425, 90), "jaw": (425, 124)}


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


SINK = 0.008  # how deep the fins on the midline stand in the body


def on_back(d, height, thick=0.0):
    return d, float(top(d)) + height, thick


def under_belly(d, depth, thick=0.0):
    return d, float(bot(d)) - depth, thick


# The spines before the dorsal fins: foot in front, foot behind, free tip; length and height above the back.
SPINES = {"dorsal_1": ((0.326, 0.018), (0.350, 0.030), (0.3535, 0.073)), "dorsal_2": ((0.596, 0.009), (0.617, 0.019), (0.6225, 0.056))}


def fins():
    dorsal_1 = {"F": on_back(0.272, -SINK), "M": on_back(0.345, -SINK, 0.0075), "R": on_back(0.398, -SINK, 0.0030),
                "E1": on_back(0.334, 0.034, 0.0030), "E2": on_back(0.364, 0.085), "E3": on_back(0.394, 0.116), "E4": on_back(0.424, 0.127), "E5": on_back(0.443, 0.119),
                "E6": on_back(0.436, 0.092), "E7": on_back(0.424, 0.050), "E8": on_back(0.430, 0.012), "E9": on_back(0.424, 0.004)}
    dorsal_2 = {"F": on_back(0.560, -SINK), "M": on_back(0.612, -SINK, 0.0050), "R": on_back(0.650, -SINK, 0.0020),
                "E1": on_back(0.603, 0.023, 0.0020), "E2": on_back(0.632, 0.062), "E3": on_back(0.655, 0.086), "E4": on_back(0.676, 0.091), "E5": on_back(0.686, 0.083),
                "E6": on_back(0.675, 0.040), "E7": on_back(0.684, 0.012), "E8": on_back(0.678, 0.005)}
    anal = {"F": under_belly(0.655, -SINK), "M": under_belly(0.685, -SINK, 0.0035), "R": under_belly(0.712, -SINK, 0.0015),
            "E1": under_belly(0.686, 0.023), "E2": under_belly(0.716, 0.036), "E3": under_belly(0.735, 0.036), "E4": under_belly(0.728, 0.018), "E5": under_belly(0.742, 0.001)}
    axis = lambda d: (d, float((top(d) + bot(d)) / 2), 0.0)
    caudal = {"A0": axis(0.798), "A1": axis(0.875), "A2": axis(0.940)}
    # measured on a plate in pure side view: along the lower lobe, up to the notch, round the end of the upper lobe
    edge = [(0.786, 0.066), (0.820, 0.045), (0.856, 0.028), (0.890, 0.024), (0.905, 0.034), (0.890, 0.060), (0.884, 0.082), (0.908, 0.103),
            (0.930, 0.111), (0.940, 0.096), (0.966, 0.101), (0.988, 0.145), (1.000, 0.190), (0.988, 0.198), (0.945, 0.183), (0.872, 0.145), (0.790, 0.100)]
    caudal.update({f"E{i}": (*at, 0.0) for i, at in enumerate(edge, 1)})
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.018, 0.004, 0.0040), "B1": (-0.018, -0.036, 0.0095), "B2": (-0.018, -0.080, 0.0035), "M": (0.062, -0.072, 0.0055),
                "E1": (0.040, -0.012, 0), "E2": (0.094, -0.042, 0), "E3": (0.138, -0.080, 0), "E4": (0.164, -0.116, 0), "E5": (0.166, -0.138, 0),
                "E6": (0.144, -0.149, 0), "E7": (0.070, -0.139, 0), "E8": (0.018, -0.136, 0), "E9": (0.000, -0.112, 0)}
    pelvic = {"B0": (-0.014, 0.003, 0.0020), "B1": (-0.014, -0.030, 0.0050), "B2": (-0.014, -0.066, 0.0015),
              "E1": (0.034, -0.025, 0), "E2": (0.066, -0.057, 0), "E3": (0.067, -0.072, 0), "E4": (0.016, -0.092, 0), "E5": (0.000, -0.086, 0)}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 E6", "M E6 E7 R", "R E7 E8 E9"], ["F E1 E3 E4", "F E4 E5 E7", "F E7 E8 R"], "F E1 E2 E3 E4 E5 E6 E7 E8 E9"),
        "dorsal_2": Wedge(dorsal_2, ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 E6 R", "R E6 E7 E8"], ["F E1 E3 E5", "F E5 E6 R"], "F E1 E2 E3 E4 E5 E6 E7 E8"),
        "anal": Wedge(anal, ["F E1 M", "M E1 E2 E3", "M E3 E4 R", "R E4 E5"], ["F E1 E3 E5"], "F E1 E2 E3 E4 E5"),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "E2 E3 E4 E7", "E4 E5 E6 E7", "A1 E2 E7", "A1 E7 E8 A2", "E8 E9 A2", "A2 E9 E10 E11", "A2 E11 E12 E13", "A2 E13 E14 E15", "A1 A2 E15 E16", "A0 A1 E16 E17"],
                        ["A0 E1 E3 E7", "E3 E4 E5 E7", "A0 E7 E9 E16", "E9 E10 E11 E12", "E9 E12 E13 E16", "A0 E16 E17"], "E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 E13 E14 E15 E16 E17"),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "E1 E2 E3 M", "M E3 E4 E5", "M E5 E6 E7", "M E7 E8 E9", "B1 M E9 B2"], ["B0 E1 E3 E5", "B0 E5 E6 E8", "B0 E8 E9 B2"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9"),
        "pelvic": Wedge(pelvic, ["B0 E1 B1", "B1 E1 E2 E3", "B1 E3 E4 B2", "B2 E4 E5"], ["B0 E2 E3 E4", "B0 E4 E5 B2"], "B0 E1 E2 E3 E4 E5"),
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


PECTORAL = paired(0.206, 0.0700, 0.0400, 10.5, 2.0)
PELVIC = paired(0.470, 0.0400, 0.0360, 20.0, -5.0)

# The lower jaw is a scoop of its own under the snout: rows from the lip to the throat, each from the middle
# outwards, as (x, y, d). The arc of the lip is the line of the mouth.
JAW = [[(0.0, 0.0465, 0.0060), (0.021, 0.0465, 0.0085), (0.0415, 0.0490, 0.0200), (0.0585, 0.0530, 0.0460)],
       [(0.0, 0.0330, 0.0085), (0.022, 0.0330, 0.0120), (0.0440, 0.0360, 0.0250), (0.0625, 0.0420, 0.0500)],
       [(0.0, 0.0110, 0.0420), (0.025, 0.0115, 0.0450), (0.0470, 0.0160, 0.0560), (0.0645, 0.0290, 0.0680)],
       [(0.0, 0.0085, 0.1120), (0.028, 0.0088, 0.1120), (0.0500, 0.0128, 0.1120), (0.0645, 0.0240, 0.1040)]]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, 1.30, 0))
    meshes = [model.bone("body", "root", middle_of(0.25))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    jaw = model.bone("jaw", "body", (0, 0.030 * LENGTH, z(0.095)))
    parts = fins()
    for name, parent, part in (("dorsal_fin_1", "body", "dorsal_1"), ("dorsal_fin_2", "rear", "dorsal_2"), ("anal_fin", "tail", "anal")):
        d, y = parts[part].points["M"][:2] / LENGTH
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
    joints = (0, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL)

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
        chosen = [0, 1, 2, 3, 4, 5, 6, 7, 8] if index == FIRST_REAR else [0, 2, 4, 6, 8]
        ring = loft.rings[index][chosen]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.94, 0.97, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=len(chosen) // 2)
        painted = loft.flat[index][chosen]
        sleeve.flat = [painted + (DENSITY * reach, 0), painted]  # shows the skin behind it
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Lower jaw. On the texture its rows run outwards from the middle, one below the other.
    rows = [[np.array([x, y, d]) for x, y, d in row] for row in JAW]
    down = np.concatenate([[0.0], np.cumsum([np.linalg.norm(b[1] - a[1]) for a, b in zip(rows, rows[1:])])])
    jaw_uv = lambda a, j: (LAYOUT["jaw"][0] + abs(rows[a][j][0]) * LENGTH * DENSITY, LAYOUT["jaw"][1] + down[a] * LENGTH * DENSITY)

    def scoop(across, along, borrowed=False):
        mesh = Mesh()
        for side in (1, -1):
            for a, b in zip(along, along[1:]):
                for j, k in zip(across, across[1:]):
                    corners = [(a, j), (a, k), (b, k), (b, j)]
                    mesh.add([(rows[r][c][0] * side * LENGTH, rows[r][c][1] * LENGTH, z(rows[r][c][2])) for r, c in corners], [jaw_uv(*rc) for rc in corners],
                             inside=(0, 0.045 * LENGTH, z(0.075)), island="jaw", attrs=[(*rows[r][c], r) for r, c in corners], mirrored=borrowed or side < 0)
        return mesh
    jaw.faces += scoop(range(4), range(4)).faces

    # Eyes: low domes on the steep wall below the ridges, looking where that wall looks.
    ring_a, ring_b = section(0.074), section(0.110)
    centre, normal, _, _ = frame_of([ring_a[2], ring_b[2], ring_b[3], ring_a[3]])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    along = unit(np.array([0, -0.10, 1.0]) - normal * np.dot(normal, [0, -0.10, 1.0]))
    up = np.cross(along, normal)
    up = up if up[1] > 0 else -up
    reach = np.array([EYE["long"], EYE["high"]]) * EYE_RIM
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a, b)

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer, inner = [eye_point(1.0, a, -0.010) for a in angles], [eye_point(0.66, a, 0.085) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, SPLIT - 1), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], tolerance=FAR_TOLERANCE)
    model.far["jaw"] = scoop((0, 2, 3), (0, 1, 3), True)

    upright_frame = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        sides = (1,) if name == "caudal" else (1, -1)
        parts[name].add_to(model.mesh(bone), upright_frame, DENSITY, LAYOUT[name], name, sides=sides)
        parts[name].add_to(model.far.setdefault(bone, Mesh()), upright_frame, DENSITY, LAYOUT[name], name, sides=(1,), borrowed=True, far=True)
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2")):
        fore, hind, tip = (np.array([0, on_back(d, h)[1] * LENGTH, z(d)]) for d, h in SPINES[name])
        x0, y0, long = *LAYOUT["spine"], 40
        for side in (1, -1):
            wide = hind + (side * 0.085, 0, 0)
            model.mesh(bone).add([fore, wide, tip], [(x0, y0 + long), (x0 + 7, y0 + long), (x0 + 3.5, y0)], outward=(side, 0, -0.3), island="spine",
                                 attrs=[(0, 0), (1, 0), (0.5, 1)], mirrored=side < 0 or name == "dorsal_2")
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        for side in ("right", "left"):
            bone, mirror = f"{name}_{side}", side == "left"
            parts[name].add_to(model.mesh(bone), frame, DENSITY, LAYOUT[name], name, sides=(1,), mirror=mirror)
            parts[name].add_to(model.mesh(bone), frame, UNDER_DENSITY, LAYOUT[f"{name}_under"], f"{name}_under", sides=(-1,), mirror=mirror)
            parts[name].add_to(model.far.setdefault(bone, Mesh()), frame, DENSITY, LAYOUT[name], name, sides=(1,), mirror=mirror, borrowed=True, far=True)
    return model, parts


FAR_TOLERANCE = 0.0074

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.12, 0.26, 0.42, 0.56, 0.66, 0.74, 0.82, 1.00],
                 [(108, 95, 78), (122, 107, 87), (156, 138, 112), (186, 167, 138), (203, 186, 159), (218, 205, 181), (231, 221, 202), (238, 231, 216), (241, 236, 223)])
HARNESS = (50, 39, 33)
RIM = (214, 205, 186)  # the pale hem of the fins
GILLS = (0.1660, 0.1820, 0.1975, 0.2120, 0.2255)
GIRTHS = np.array([np.hypot(*np.diff(section(d)[:, :2], axis=0).T).sum() for d in STATIONS]) / LENGTH


def girth_at(d, high):
    """Way from the middle of the back round the flank down to a height, given as a share of the body's
    height there: 1 on the back, 0 on the belly. In shares of the length."""
    ring = section(d) / LENGTH
    way = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ring[:, :2], axis=0).T))])
    level = np.minimum.accumulate(ring[2:, 1])
    y = float(bot(d) + high * (top(d) - bot(d)))
    return float(np.interp(-y, -level, way[2:]))


def band(d, r, points, widths):
    """A band of changing width along points (place, share of the height): 1 inside, soft at the edges."""
    line = [(at, girth_at(at, high) if high < 1 else 0.0) for at, high in points]
    distance, along = paintkit.polyline_distance(d, r, line)
    width = np.interp(along * (len(points) - 1), np.arange(len(points)), widths) / 2
    return paintkit.step(width + 0.0035, width - 0.0035, distance)


def belly_colour(t):
    shade = np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.66, 0.74, 0.84, 1.0], [0.92, 0.96, 1.02, 1.04, 1.01, 0.96, 0.94, 0.99, 1.0])
    return paintkit.ramp(t, *BACK_TO_BELLY) * shade[..., None]


def harness(d, r, x, wobble):
    """How dark the marking is at a place."""
    d, r = d + wobble[0], r + wobble[1]
    # from the nape along the back, down before the first dorsal fin and forward to the root of the pectoral fin
    dark = 0.86 * band(d, r, [(0.128, 1), (0.190, 1), (0.285, 1)], [0.030, 0.022, 0.030])
    dark = np.maximum(dark, 0.96 * band(d, r, [(0.276, 1), (0.294, 0.86), (0.306, 0.70), (0.308, 0.54), (0.300, 0.36), (0.284, 0.20), (0.270, 0.13)], [0.030, 0.021, 0.023, 0.026, 0.030, 0.028, 0.024]))
    # its hind limb encloses a pale triangle and runs back along the flank, then down to the pelvic fin
    dark = np.maximum(dark, 0.90 * band(d, r, [(0.298, 0.80), (0.325, 0.725), (0.354, 0.625), (0.395, 0.545)], [0.018, 0.015, 0.018, 0.024]))
    dark = np.maximum(dark, 0.95 * band(d, r, [(0.304, 0.43), (0.335, 0.49), (0.370, 0.535), (0.410, 0.530), (0.448, 0.475), (0.480, 0.375), (0.500, 0.245), (0.508, 0.130)],
                                        [0.026, 0.020, 0.022, 0.027, 0.026, 0.026, 0.024, 0.016]))
    # behind the first dorsal fin: the ridge of the back, and a fainter stripe beside it down to the tail fin
    dark = np.maximum(dark, 0.72 * band(d, r, [(0.335, 1), (0.420, 1), (0.560, 1), (0.700, 1), (0.830, 1), (0.950, 1)], [0.024, 0.022, 0.020, 0.018, 0.013, 0.006]))
    dark = np.maximum(dark, 0.44 * band(d, r, [(0.405, 0.70), (0.480, 0.69), (0.600, 0.67), (0.720, 0.63), (0.810, 0.60), (0.880, 0.45)], [0.010, 0.014, 0.014, 0.012, 0.010, 0.006]))
    # darker saddles below the dorsal fins
    dark = np.maximum(dark, 0.60 * band(d, r, [(0.580, 1), (0.612, 1), (0.655, 1)], [0.022, 0.050, 0.026]))
    return np.maximum(dark, 0.50 * band(d, r, [(0.340, 1), (0.385, 1), (0.440, 1)], [0.024, 0.044, 0.024]))


def eye_bar(d, r):
    """Across the forehead, through the eye and down the cheek, where it ends broad and round."""
    dark = 0.94 * band(d, r, [(0.080, 1), (0.083, 0.99), (0.090, 0.86), (0.088, 0.68), (0.083, 0.52), (0.079, 0.40)], [0.027, 0.029, 0.037, 0.035, 0.037, 0.030])
    return np.maximum(dark, 0.26 * band(d, r, [(0.148, 0.82), (0.150, 0.64), (0.146, 0.48)], [0.010, 0.022, 0.014]))


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    r = t * np.interp(ring, np.arange(len(GIRTHS)), GIRTHS)  # way from the middle of the back, in shares of the length
    along = np.interp(d, STATIONS, WAY)
    round_ = r * LENGTH

    # The snout and the flesh in the tail fin have no white underside of their own.
    colour = belly_colour(t * np.interp(d, [0.0, 0.014, 0.040, 0.760, 0.840], [0.66, 0.80, 1.0, 1.0, 0.58]))
    fade = paintkit.step(0.80, 0.62, t)
    colour *= (1 + fade * (0.11 * (paintkit.noise(along * 1.1, round_ * 1.3, 1) - 0.5) + 0.07 * (paintkit.noise(along * 4.5, round_ * 4.5, 2) - 0.5)
                           + 0.05 * (paintkit.noise(along * 17, round_ * 17, 5) - 0.5)))[..., None]
    # the snout is a little darker towards its tip
    colour = paintkit.mix(colour, (104, 88, 72), 0.40 * paintkit.step(0.046, 0.004, d) * paintkit.step(0.72, 0.45, t))

    # Form: the ridges above the eyes catch the light, the hollow between and behind them does not.
    ridge = paintkit.step(0.060, 0.084, d) * paintkit.step(0.140, 0.122, d)
    wobble = (0.0050 * (paintkit.noise(along * 1.6, round_ * 1.6, 7) - 0.5) * 2, 0.0040 * (paintkit.noise(along * 1.6, round_ * 1.6, 8) - 0.5) * 2)
    marks = np.maximum(harness(d, r, x, wobble), eye_bar(d + wobble[0], r + wobble[1]))
    marks = marks * np.interp(y, [0.018, 0.034], [0.0, 1.0])
    colour = paintkit.mix(colour, HARNESS, marks * (1 - 0.14 * paintkit.noise(along * 6, round_ * 6, 9)))
    crest = np.clip(1 - np.abs(k - 1.5) / 0.75, 0, 1) * ridge
    colour = paintkit.mix(colour, (206, 186, 152), 0.36 * crest)
    colour *= (1 - 0.15 * ridge * (k < 0.8))[..., None]

    # Head: lids round the eye, the small spiracle behind and below it.
    lid = np.hypot((d - EYE["d"]) * LENGTH / EYE["long"], (y - EYE["y"] + 0.10 * (d - EYE["d"])) * LENGTH / EYE["high"])
    colour = paintkit.mix(colour, (150, 128, 98), 0.55 * paintkit.step(1.62, 1.40, lid) * (k > 1.6) * (k < 4))
    spiracle = np.hypot((d - 0.1165) / 0.0030, (y - 0.1010) / 0.0030)
    colour = paintkit.mix(colour, (212, 194, 160), 0.45 * (spiracle < 1.9))
    colour = np.where((spiracle < 1.0)[..., None], (36, 27, 24), colour)

    # Five gill slits, the first the longest, the last ones above the root of the pectoral fin.
    for i, at in enumerate(GILLS):
        low, high = (0.0330, 0.0390, 0.0480, 0.0560, 0.0610)[i], (0.1010, 0.0995, 0.0970, 0.0940, 0.0900)[i]
        up = (y - low) / (high - low)
        line = at + 0.0100 * np.clip(up, 0, 1) - 0.0085 * np.clip(up, 0, 1) ** 2
        inside = (up > 0) & (up < 1)
        colour = paintkit.mix(colour, (236, 222, 194), 0.42 * inside * (d < line) * (d > line - 0.0062))
        colour = paintkit.mix(colour, (62, 44, 38), 0.86 * inside * paintkit.step(0.0024, 0.0012, np.abs(d - line - 0.0012)))
        colour *= (1 - 0.14 * inside * (d >= line + 0.0026) * (d < line + 0.0060))[..., None]

    # The pig's snout: round pale nostrils in front, each joined to the mouth by a groove, and the gape under it.
    front = d < 0.060
    lips = np.interp(d, [0.0, 0.015, 0.027, 0.048, 0.056], [0.0480, 0.0485, 0.0505, 0.0540, 0.0530])
    colour = paintkit.mix(colour, (205, 176, 150), 0.62 * front * paintkit.step(0.0125, 0.0080, np.abs(y - lips - 0.006)) * paintkit.step(0.060, 0.044, d))
    nostril = np.hypot((x - 0.0320) / 0.0088, (y - 0.0620) / 0.0080)
    colour = paintkit.mix(colour, (224, 194, 170), 0.85 * front * (d < 0.026) * paintkit.step(1.12, 0.92, nostril))
    colour = paintkit.mix(colour, (120, 88, 72), 0.75 * front * (d < 0.026) * paintkit.step(0.22, 0.08, np.abs(nostril - 1.10)))
    colour = np.where((front & (d < 0.026) & (np.hypot((x - 0.0330) / 0.0044, (y - 0.0610) / 0.0036) < 1))[..., None], (66, 38, 36), colour)
    colour = np.where((front & (y < lips - 0.0010) & (x < 0.0600) & (d < 0.045))[..., None], (72, 44, 42), colour)
    furrow, _ = paintkit.polyline_distance(d, y, [(0.048, 0.0530), (0.059, 0.0560), (0.063, 0.0640)])
    colour = paintkit.mix(colour, (112, 84, 70), 0.60 * (k > 3) * paintkit.step(0.0026, 0.0010, furrow))

    # soft shadow above the root of the pectoral fin and along the foot of the fins on the back
    root = np.hypot((d - 0.252) / 0.052, (y - 0.0360) / 0.0100)
    colour *= (1 - 0.16 * paintkit.step(1.0, 0.55, root) * (k > 3) * (k < 7))[..., None]
    foot = ((d > 0.285) & (d < 0.402)) | ((d > 0.572) & (d < 0.655))
    return colour * (1 - 0.14 * paintkit.step(0.018, 0.008, r) * foot)[..., None]


def paint_jaw(attrs):
    x, y, d, row = (attrs[..., i] for i in range(4))
    colour = belly_colour(1 - 0.27 * np.clip(x / 0.0645, 0, 1) ** 1.5)
    colour = paintkit.mix(colour, (188, 169, 140), 0.85 * paintkit.step(0.026, 0.052, x) * paintkit.step(3.0, 1.2, row))
    colour = paintkit.mix(colour, (196, 160, 136), 0.75 * paintkit.step(1.3, 0.3, row))
    colour = paintkit.mix(colour, (128, 88, 78), 0.80 * paintkit.step(0.24, 0.10, row))
    return colour * (1 - 0.08 * (row > 0.85) * (row < 1.25))[..., None]


def paint_eye(attrs):
    """A small cat's eye: bronze iris, the pupil a level slit, a dark lid with a pale hem."""
    a, b = attrs[..., 0], attrs[..., 1]
    rim = np.hypot(a / EYE["long"], b / EYE["high"])
    colour = paintkit.ramp(b / EYE["high"], [-1, -0.1, 0.55, 1.0], [(168, 134, 82), (146, 112, 66), (104, 78, 50), (54, 42, 36)])
    pupil = np.hypot(a / (0.62 * EYE["long"]), (b + 0.06 * a) / (0.34 * EYE["high"])) < 1
    colour = np.where(pupil[..., None], (14, 12, 15), colour)
    colour = np.where((rim > 0.80)[..., None], (34, 27, 25), colour)
    colour = np.where((rim > 1.04)[..., None], (74, 60, 49), colour)
    return np.where((np.maximum(np.abs(a + 0.070), np.abs(b - 0.050)) < 0.0165)[..., None], (226, 228, 224), colour)


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    edge, where = paintkit.polyline_distance(p, q, [point / LENGTH for point in part.outline])
    low, high = part.low / LENGTH, part.high / LENGTH
    a, b = p * LENGTH, q * LENGTH
    grain = 0.10 * (paintkit.noise(a * 1.6, b * 1.6, 31) - 0.5) + 0.06 * (paintkit.noise(a * 9, b * 9, 32) - 0.5)
    hem = paintkit.step(0.0062, 0.0018, edge)
    if name.endswith("_under"):
        colour = np.broadcast_to(np.array((236, 227, 209), float), (*p.shape, 3)).copy()
        colour = paintkit.mix(colour, (186, 166, 140), 0.55 * paintkit.step(0.030, 0.006, edge) * (p > 0.010))
        colour = paintkit.mix(colour, (232, 224, 206), 0.6 * hem * (p > 0.010))
        return colour * (1 + 0.6 * grain)[..., None]
    if name in ("pectoral", "pelvic"):
        share = np.clip(p / high[0], 0, 1)
        colour = paintkit.ramp(share, [0, 0.30, 0.75, 1.0], [(174, 153, 122), (150, 130, 103), (128, 110, 88), (118, 101, 82)])
        if name == "pectoral":  # the end of the harness runs out on the root of the fin
            streak, along = paintkit.polyline_distance(p, q, [(-0.020, -0.066), (0.012, -0.066), (0.050, -0.076)])
            width = np.interp(along, [0, 0.5, 1], [0.013, 0.012, 0.004])
            colour = paintkit.mix(colour, HARNESS, 0.80 * paintkit.step(width + 0.007, width - 0.005, streak) * np.interp(along, [0.45, 1.0], [1, 0.45]))
        else:
            colour = paintkit.mix(colour, HARNESS, 0.45 * paintkit.step(0.030, 0.010, np.hypot(p, q + 0.030)))
        rest = p > 0.004
    elif name == "caudal":
        height = q - np.interp(p, [0.786, 0.875, 1.0], [0.086, 0.130, 0.196])
        colour = paintkit.ramp(height, [-0.100, -0.045, -0.020, 0.0, 0.015], [(144, 127, 103), (166, 147, 120), (186, 167, 138), (168, 149, 121), (136, 119, 96)])
        colour = paintkit.mix(colour, (92, 76, 62), 0.40 * paintkit.step(0.020, 0.006, np.hypot(p - 0.893, q - 0.036)))
        rest = p > 0.800
    elif name == "anal":
        colour = paintkit.ramp((q - low[1]) / (high[1] - low[1]), [0, 1], [(138, 120, 95), (184, 164, 134)])
        rest = q < float(bot(0.69)) - 0.003
    else:
        up = (q - low[1]) / (high[1] - low[1])
        colour = paintkit.ramp(up, [0, 0.35, 1], [(136, 119, 95), (168, 149, 121), (144, 127, 103)])
        start, stop = (0.352, 0.402) if name == "dorsal_1" else (0.622, 0.656)
        smear, _ = paintkit.polyline_distance(p, q, [(start, float(top(start)) + 0.050 * high[1] / 0.29), (stop, float(top(stop)) + 0.002)])
        colour = paintkit.mix(colour, HARNESS, 0.40 * paintkit.step(0.026, 0.002, smear))
        rest = q > top(p) + 0.004
    colour = colour * (1 + grain)[..., None]
    colour *= (1 - 0.10 * paintkit.step(0.020, 0.010, edge) * paintkit.step(0.004, 0.008, edge) * rest)[..., None]
    return paintkit.mix(colour, RIM, 0.62 * hem * rest)


def paint_spine(attrs):
    """Bare horn: dark at its foot, ivory at its tip."""
    colour = paintkit.ramp(attrs[..., 1], [0.0, 0.25, 0.6, 1.0], [(140, 122, 97), (158, 140, 114), (194, 180, 154), (222, 212, 188)])
    return colour * np.interp(attrs[..., 0], [0, 0.5, 1], [0.94, 1.0, 0.90])[..., None]


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha[mask] = True
    show("skin", paint_skin)
    show("jaw", paint_jaw)
    show("eye", paint_eye)
    show("spine", paint_spine)
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    return paintkit.bleed(colour, alpha, 2)


# ---------------------------------------------------------------------------------------------
# Animations.

CHAIN = ("body", "rear", "tail", "caudal_fin")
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
    # animated positions count X the other way round; the body turns about a point between its ends
    share = 0.25 / JOINTS[0]
    clip.track("root", "position", lambda phase: (-LENGTH * (swing(0.0, phase) * (1 - share) + swing(JOINTS[0], phase) * share), 0.0, 0))


def animations():
    clips = {}

    # At rest: it lies on its belly and its pectoral fins, slightly curved, the tail lowered to the ground,
    # and only pumps water over its gills.
    idle = animkit.Clip(3.0, 30)
    for bone, lower, bend in (("body", 0, -2.0), ("rear", -1.2, 5.0), ("tail", -1.2, 6.0), ("caudal_fin", -0.5, 7.0)):
        idle.hold(bone, "rotation", (lower, bend, 0))
    idle.rotate("jaw", lambda phase: (0.3 + 2.4 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    clips["idle"] = idle

    # Cruising just above the ground: a slow wave through all of the body, the pectoral fins held out level.
    swim = animkit.Clip(1.11, 24)
    undulate(swim, ([0, 0.2, 0.42, 0.66, 0.8, 1.0], [0.018, 0.012, 0.022, 0.046, 0.060, 0.082]), 1.0)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (9.5 + 1.2 * animkit.sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 8))
    clips["swim"] = swim

    dart = animkit.Clip(0.33, 12)
    undulate(dart, ([0, 0.2, 0.42, 0.66, 0.8, 1.0], [0.028, 0.018, 0.032, 0.066, 0.084, 0.110]), 1.05)
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 24, sign * 4))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 12, sign * 6))
    clips["dart"] = dart

    # On land it lies on its side, the lower fins pressed under it, and beats head and tail off the ground.
    flop = animkit.Clip(1.6, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.35) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.12 + 0.55 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -14), ("tail", -16), ("caudal_fin", -15)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (1 + 6 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    # the lower fins lie flat on the ground beside the belly, the upper ones hang a little
    flop.hold("pectoral_left", "rotation", (0, 0, 82))
    flop.hold("pelvic_left", "rotation", (0, 0, 66))
    flop.rotate("pectoral_right", lambda phase: (0, 0, -14 + 12 * curl(phase)))
    flop.hold("pelvic_right", "rotation", (0, 0, -10))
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
    replaced = sum(len(shark.mesh(name).faces) for name in shark.far)
    print(f"{len(shark.faces())} faces, {shark.far_faces()} from afar, which replace {replaced}")
    if args.layout:
        for part in sorted({face.island for face in shark.faces()}):
            corners = np.concatenate([face.uvs for face in shark.faces() if face.island == part])
            print(part, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(shark)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(2.5, 1.2, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
