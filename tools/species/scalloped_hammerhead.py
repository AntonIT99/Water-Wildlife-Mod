"""Scalloped hammerhead (Sphyrna lewini): model, texture and animations.

    python tools/species/scalloped_hammerhead.py            writes the three asset files
    python tools/species/scalloped_hammerhead.py --layout   writes a texture that shows the layout instead

An adult of 240 cm total length at real size: 16 units to the block, so 38.4 units from the front edge of the
head to the tip of the upper tail lobe. Proportions are shares of that length, `d` behind the front edge, `y`
above the ground and `x` out from the middle, measured on photographs of living sharks from the side and above, and
the outline of the hammer on a dead one seen from straight above.

The mark of the species is the front edge of the hammer: an arch with a deep notch in the middle, a shallower dent on
either side of it and another at each nostril, just before the eye. The hammer is a wing of its own geometry: a sheet above
and one below, which run together in the front, side and rear edges and pass into the first ring of the trunk behind the mouth.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "scalloped_hammerhead"
WIDTH, HEIGHT = 512, 512
DENSITY = 19  # texels per unit
EYE_DENSITY = 46
TEETH_DENSITY = 24
LENGTH = 38.4


def z(d):
    return (d - 0.5) * LENGTH


# Outline of trunk and the flesh of the tail, from the ring behind the mouth: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.112, 0.0890, 0.0170, 0.0440),
    (0.155, 0.1050, 0.0125, 0.0475),
    (0.200, 0.1185, 0.0085, 0.0515),
    (0.245, 0.1290, 0.0060, 0.0535),
    (0.295, 0.1350, 0.0050, 0.0540),
    (0.350, 0.1345, 0.0055, 0.0525),
    (0.470, 0.1230, 0.0140, 0.0435),
    (0.530, 0.1140, 0.0220, 0.0365),
    (0.590, 0.1035, 0.0300, 0.0285),
    (0.645, 0.0925, 0.0365, 0.0215),
    (0.690, 0.0800, 0.0410, 0.0165),
    (0.708, 0.0755, 0.0425, 0.0150),  # the pit before the tail fin
    (0.726, 0.0810, 0.0415, 0.0122),
    (0.762, 0.0990, 0.0610, 0.0066),
    (0.800, 0.1110, 0.0920, 0.0008),  # runs out inside the sheet of the fin
])
JOINTS = (0.155, 0.470, 0.645, 0.726)  # head | body | rear | tail | tail fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The back narrows to a ridge under the tall fin.
HEAD_SHAPE = [(0.32, 0.035), (0.65, 0.170), (0.925, 0.45), (1.00, 0.63), (0.95, 0.80), (0.68, 0.92), (0.35, 0.985)]
BODY_SHAPE = [(0.27, 0.045), (0.54, 0.170), (0.82, 0.38), (1.00, 0.62), (0.985, 0.785), (0.78, 0.915), (0.41, 0.982)]
REAR_SHAPE = [(0.34, 0.040), (0.66, 0.160), (0.90, 0.34), (1.00, 0.54), (0.97, 0.73), (0.73, 0.880), (0.37, 0.972)]
FIN_SHAPE = [(0.30, 0.080), (0.60, 0.220), (0.86, 0.37), (1.00, 0.52), (0.86, 0.67), (0.56, 0.81), (0.26, 0.930)]
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from head to trunk, stalk and tail fin."""
    stops = [0.112, 0.260, 0.420, 0.600, 0.726, 0.775]
    shapes = np.array([HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, REAR_SHAPE, REAR_SHAPE, FIN_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


STATIONS = np.array(OUTLINE.at)
NECK, FRONT, REAR, TAIL = (int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS)


def section(i):
    """Half ring across the body at a station, in units."""
    d = STATIONS[i]
    points = [(0.0, 0.0), *shape_at(d), (0.0, 1.0)]
    ring = np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), d) for fx, fy in points])
    return ring * LENGTH - (0, 0, LENGTH / 2)


# The texture advances with the way along the flank instead of with the length.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH

# The right half of the hammer as (x, y, d). F front edge, A and B rows across the upper side, R rear edge; a and b
# the rows of the lower side; L the upper lip, C the chin. P0 to P8 are the points of the first ring of the trunk.
HAMMER = {
    "F0": (0.0000, 0.0395, 0.0115), "F1": (0.0100, 0.0395, 0.0018), "FP": (0.0250, 0.0394, 0.0000), "F2": (0.0450, 0.0393, 0.0118), "FL": (0.0590, 0.0392, 0.0112),
    "FM": (0.0750, 0.0391, 0.0165), "F3": (0.0890, 0.0390, 0.0260), "FN": (0.0985, 0.0390, 0.0365), "F4": (0.1030, 0.0390, 0.0445), "F5": (0.1085, 0.0392, 0.0490), "F6": (0.1210, 0.0395, 0.0440),
    "A0": (0.0000, 0.0545, 0.0340), "A1": (0.0230, 0.0520, 0.0300), "A2": (0.0540, 0.0452, 0.0360), "A3": (0.0850, 0.0440, 0.0460),
    "A5": (0.1090, 0.0470, 0.0580), "A6": (0.1260, 0.0462, 0.0510),
    "B0": (0.0000, 0.0725, 0.0660), "B1": (0.0260, 0.0665, 0.0650), "B2": (0.0540, 0.0478, 0.0650), "B3": (0.0850, 0.0436, 0.0680), "B6": (0.1275, 0.0450, 0.0790),
    "R2": (0.0560, 0.0405, 0.0850), "R3": (0.0820, 0.0390, 0.0850), "R5": (0.1030, 0.0390, 0.0895), "R6": (0.1175, 0.0393, 0.0945), "RN": (0.0480, 0.0470, 0.1000),
    "a0": (0.0000, 0.0300, 0.0290), "a1": (0.0240, 0.0302, 0.0230), "a2": (0.0540, 0.0328, 0.0310), "a3": (0.0850, 0.0340, 0.0430),
    "a5": (0.1090, 0.0315, 0.0580), "a6": (0.1260, 0.0328, 0.0510),
    "b2": (0.0540, 0.0325, 0.0620), "b3": (0.0850, 0.0343, 0.0660), "b6": (0.1275, 0.0332, 0.0790),
    "L0": (0.0000, 0.0262, 0.0540), "L1": (0.0190, 0.0266, 0.0600), "L2": (0.0320, 0.0290, 0.0820),
    "C0": (0.0000, 0.0190, 0.0630), "C1": (0.0170, 0.0200, 0.0690), "C2": (0.0280, 0.0240, 0.0900),
}
HAMMER.update({f"P{k}": (point[0] / LENGTH, point[1] / LENGTH, STATIONS[0]) for k, point in enumerate(section(0))})
ABOVE = [f.split() for f in ("F0 F1 A1 A0", "F1 FP A1", "FP F2 A2 A1", "F2 FL A2", "FL FM A3 A2", "FM F3 A3", "F3 FN A3", "FN F4 A3", "F4 A5 A3", "F4 F5 A5", "F5 F6 A6 A5",
                             "A0 A1 B1 B0", "A1 A2 B2 B1", "A2 A3 B3 B2", "A3 A5 B6 B3", "A5 A6 B6", "B2 B3 R3 R2", "B3 B6 R5 R3", "B6 R6 R5",
                             "B0 B1 P1 P0", "B1 P2 P1", "B1 B2 P3 P2", "B2 R2 RN", "B2 RN P3", "RN P4 P3")]
BELOW = [f.split() for f in ("F0 F1 a1 a0", "F1 FP a1", "FP F2 a2 a1", "F2 FL a2", "FL FM a3 a2", "FM F3 a3", "F3 FN a3", "FN F4 a3", "F4 a5 a3", "F4 F5 a5", "F5 F6 a6 a5",
                             "a0 a1 L1 L0", "a1 a2 b2 L1", "a2 a3 b3 b2", "a3 a5 b6 b3", "a5 a6 b6", "b2 b3 R3 R2", "b3 b6 R5 R3", "b6 R6 R5",
                             "L1 b2 R2 L2", "L2 R2 RN", "L2 RN P5", "RN P4 P5")]
END = [f.split() for f in ("F6 A6 a6", "A6 B6 b6 a6", "B6 R6 b6")]
JAW = [f.split() for f in ("L0 L1 C1 C0", "L1 L2 C2 C1", "L2 P5 C2", "C0 C1 P7 P8", "C1 C2 P6 P7", "C2 P5 P6")]
LIP = ("L0", "L1", "L2", "P5")
FAR_ABOVE = [f.split() for f in ("F0 FP B2 B0", "FP FL B2", "FL F4 A6 B2", "B2 A6 B6", "B2 B6 R6 R3", "B2 R3 R2", "B0 B2 P2 P0", "B2 R2 P4 P2")]
FAR_BELOW = [f.split() for f in ("F0 FP b2 L0", "FP FL b2", "FL F4 a6 b2", "b2 a6 b6", "b2 b6 R6 R3", "b2 R3 R2", "L0 b2 R2 P5", "R2 P4 P5")]
FAR_END = [f.split() for f in ("F6 A6 a6", "A6 B6 b6 a6")]
FAR_JAW = [f.split() for f in ("L0 P5 P7 C0", "C0 P7 P8")]

EYE = dict(d=0.0600, y=0.0396, long=0.0066, high=0.0062)  # half axes
EYE_RIM = 1.20

LAYOUT = {"skin": (3, 3), "caudal": (286, 3), "skin_back": (3, 176), "dorsal_1": (370, 176), "eye": (474, 176), "teeth": (474, 215), "mouth": (474, 240),
          "above": (3, 335), "below": (113, 335), "jaw": (216, 335), "end": (216, 392), "pectoral": (256, 335), "pectoral_under": (383, 335),
          "pelvic": (3, 422), "pelvic_under": (64, 422), "dorsal_2": (125, 422), "anal": (196, 422)}


def hammer_flat(island, x, y, d):
    """Where a point of the hammer lies on its part of the texture, in shares of the length: seen from above or
    below, but drawn out a little where the surface is steep."""
    if island == "above":
        return x + 0.5 * (0.0890 - y), d
    if island == "jaw":
        return x, d - 0.052 + 0.6 * (0.0335 - y)
    if island == "end":
        return d - 0.045, 0.048 - y
    return x + max(0.0, y - 0.0325), d


class Wedge:
    """A stiff shark's fin: a sheet with an outline of its own geometry, thick in the middle of its base and
    running out sharp. Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, outline, thin=True):
        self.thin = thin  # from afar a mere sheet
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
                mesh.add([self.place(n, frame, 0 if far and self.thin else side) * flip for n in names], [self.uv(n, corner) for n in names], outward=frame[3] * side * flip,
                         island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names], mirrored=mirror or borrowed or index > 0)


def edge_points(points):
    return {f"E{i}": (*point, 0.0) for i, point in enumerate(points, 1)}


AXIS = 0.0590  # height of the stalk of the tail


def fins():
    sink = 0.007
    back = lambda d, h: (d, float(top(d)) - sink, h)
    over = lambda *points: [(d, float(top(d)) + height) for d, height in points]
    belly = lambda d, h: (d, float(bot(d)) + sink, h)
    under = lambda *points: [(d, float(bot(d)) - depth) for d, depth in points]
    # Moderately tall, blunt at the tip and only a little hollow behind.
    dorsal_1 = {"F": back(0.262, 0.0), "M": back(0.315, 0.0066), "R": back(0.356, 0.0022), "T": (0.3400, float(top(0.340)) + 0.068, 0.0026),
                **edge_points([(0.2870, 0.1660), (0.3080, 0.1980), (0.3280, 0.2240), (0.3440, 0.2395), (0.3600, 0.2450), (0.3690, 0.2410), (0.3655, 0.2120), (0.3620, 0.1780),
                               (0.3650, 0.1540), (0.3730, 0.1410), (0.4000, 0.1315), (0.3750, 0.1290)])}
    # Very low, with a tip that trails behind almost to the tail fin; the anal fin below it is larger and deeply cut out behind.
    dorsal_2 = {"F": back(0.618, 0.0), "M": back(0.640, 0.0028), "R": back(0.660, 0.0011),
                **edge_points([(0.6320, 0.1040), (0.6450, 0.1115), (0.6570, 0.1135), (0.6590, 0.1050), (0.6660, 0.0970), (0.6800, 0.0915), (0.7050, 0.0875), (0.6820, 0.0835)])}
    anal = {"F": belly(0.582, 0.0), "M": belly(0.614, 0.0030), "R": belly(0.645, 0.0011),
            **edge_points([(0.6020, 0.0170), (0.6190, 0.0030), (0.6370, -0.0040), (0.6340, 0.0100), (0.6390, 0.0215), (0.6530, 0.0290), (0.6810, 0.0335), (0.6640, 0.0375)])}
    # Thick along the spine like the other fins: a flat sheet would be lit differently from the flesh on it.
    caudal = {"A0": (0.7280, 0.0630, 0.0072), "A1": (0.7880, 0.0965, 0.0043), "A2": (0.8600, 0.1300, 0.0026), "A3": (0.9200, 0.1570, 0.0014), "L": (0.7580, 0.0120, 0.0024)}
    edge = [(0.7100, 0.0755), (0.7500, 0.1060), (0.8000, 0.1370), (0.8600, 0.1640), (0.9200, 0.1830), (0.9650, 0.1950), (1.0000, 0.2010), (0.9790, 0.1690), (0.9590, 0.1740),
            (0.9050, 0.1330), (0.8520, 0.0930), (0.8080, 0.0580), (0.7860, 0.0300), (0.7790, 0.0040), (0.7810, -0.0200), (0.7880, -0.0410), (0.7690, -0.0330), (0.7390, 0.0020), (0.7090, 0.0425)]
    caudal.update(edge_points(edge))
    caudal["E9"] = (*edge[8], 0.0005)  # else both sides of the tip would lie in one plane and flicker
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.024, 0.004, 0.0028), "B1": (-0.024, -0.028, 0.0058), "B2": (-0.024, -0.060, 0.0024), "M": (0.040, -0.043, 0.0034), "T": (0.078, -0.064, 0.0016),
                **edge_points([(0.0320, -0.0110), (0.0630, -0.0280), (0.0870, -0.0490), (0.1040, -0.0710), (0.1080, -0.0860), (0.0980, -0.0880), (0.0740, -0.0820), (0.0510, -0.0800),
                               (0.0320, -0.0840), (0.0190, -0.0920), (0.0080, -0.0890), (0.0010, -0.0700)])}
    # Their rear edge is straight, where that of the great hammerhead is cut out like a sickle.
    pelvic = {"B0": (-0.016, 0.002, 0.0012), "B1": (-0.016, -0.020, 0.0030), "B2": (-0.016, -0.044, 0.0010), "M": (0.016, -0.028, 0.0016),
              **edge_points([(0.0200, -0.0130), (0.0370, -0.0270), (0.0460, -0.0400), (0.0350, -0.0480), (0.0230, -0.0560), (0.0120, -0.0640), (0.0050, -0.0690), (0.0000, -0.0560)])}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 M", "M E1 E2 T", "T E2 E3", "T E3 E4", "T E4 E5 E6", "T E6 E7", "M T E7 E8", "M E8 E9 R", "R E9 E10", "R E10 E11 E12"],
                          ["F E2 T M", "T E2 E4 E5", "T E5 E7 E8", "M T E8 R", "R E8 E10 E11"], "F E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12", thin=False),
        "dorsal_2": Wedge(dorsal_2, ["F E1 M", "M E1 E2", "M E2 E3 E4", "M E4 E5 R", "R E5 E6", "R E6 E7 E8"], ["F E2 E3 E5", "F E5 E6 R", "R E6 E7"], "F E1 E2 E3 E4 E5 E6 E7 E8"),
        "anal": Wedge(anal, ["F E1 M", "M E1 E2", "M E2 E3 E4", "M E4 E5 R", "R E5 E6", "R E6 E7 E8"], ["F E2 E3 E5", "F E5 E6 R", "R E6 E7"], "F E1 E2 E3 E4 E5 E6 E7 E8"),
        "caudal": Wedge(caudal, ["A0 E1 E2 A1", "A1 E2 E3 A2", "A2 E3 E4 E5", "A2 E5 A3", "A3 E5 E6 E7", "A3 E7 E9", "E7 E8 E9", "A3 E9 E10", "A2 A3 E10 E11", "A1 A2 E11 E12", "A0 A1 E12 E13",
                                 "A0 E13 L", "E13 E14 L", "L E14 E15", "L E15 E16 E17", "L E17 E18", "A0 L E18 E19"],
                        ["A0 E1 E3 E12", "E3 E5 E10 E12", "E5 E7 E8 E10", "A0 E12 E13 E19", "E13 E15 E18 E19", "E15 E16 E18"], " ".join(f"E{i}" for i in range(1, 20))),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "M E1 E2 T", "T E2 E3", "T E3 E4", "T E4 E5 E6", "M T E6 E7", "M E7 E8", "B1 M E8 E9", "B1 E9 B2", "B2 E9 E10", "B2 E10 E11 E12"],
                          ["B0 E2 E8 B2", "E2 E3 E7 E8", "E3 E5 E6 E7", "B2 E8 E10 E12"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12"),
        "pelvic": Wedge(pelvic, ["B0 E1 M B1", "M E1 E2", "M E2 E3 E4", "B1 M E5 B2", "M E4 E5", "B2 E5 E6 E7"], ["B0 E2 E5 B2", "E2 E3 E5", "B2 E5 E7"], "B0 E1 E2 E3 E4 E5 E6 E7 E8"),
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


PECTORAL = paired(0.212, 0.0455, 0.0320, 28.0, 6.0)
PELVIC = paired(0.470, 0.0295, 0.0290, 42.0, -5.0)


def spot(name):
    x, y, d = HAMMER[name]
    return np.array([x * LENGTH, y * LENGTH, z(d)])


def hammer_uv(name, island):
    u, v = hammer_flat(island, *HAMMER[name])
    return LAYOUT[island][0] + u * LENGTH * DENSITY, LAYOUT[island][1] + v * LENGTH * DENSITY


def add_hammer(mesh, faces, island, outward, borrowed=False):
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for names in faces:
            mesh.add([spot(n) * flip for n in names], [hammer_uv(n, island) for n in names], outward=np.array(outward) * flip,
                     island=island, attrs=[HAMMER[n] for n in names], mirrored=borrowed or side < 0)


def add_mouth(head, jaw):
    """Palate, throat and upper teeth in the head, the floor of the mouth and its teeth on the lower jaw."""
    lip = [spot(n) for n in LIP]
    way = np.concatenate([[0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(lip, lip[1:])])]) / 5.0
    px, py = LAYOUT["mouth"]
    tx, ty = LAYOUT["teeth"]
    # rows of points from the lip into the mouth: up behind the lip, then back to the throat; the floor is hollow
    roof = [np.array([p[0] * 0.93, p[1] + rise, p[2] + 0.10]) for p, rise in zip(lip, (0.40, 0.40, 0.36, 0.18))]
    roof_back = [np.array([p[0] * 0.85, 1.64, z(0.1150)]) for p in lip]
    floor_back = [np.array([p[0] * 0.75, height, z(0.1105)]) for p, height in zip(lip, (0.83, 0.86, 0.98, 1.16))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])

        def add(mesh, points, uvs, facing):
            uvs = [(px + 0.5 + u, py + v) for u, v in uvs]
            mesh.add([p * flip for p in points], uvs, outward=facing, island="mouth", attrs=[(u - px, v - py) for u, v in uvs], mirrored=side < 0)
        for a in range(3):
            u, w = way[a] * DENSITY, way[a + 1] * DENSITY
            add(head, [lip[a], lip[a + 1], roof[a + 1], roof[a]], [(u, 0), (w, 0), (w, 4), (u, 4)], (0, -1, 0.3))
            add(head, [roof[a], roof[a + 1], roof_back[a + 1], roof_back[a]], [(u, 4), (w, 4), (w, 22), (u, 22)], (0, -1, 0))
            add(jaw, [lip[a], lip[a + 1], floor_back[a + 1], floor_back[a]], [(u, 30), (w, 30), (w, 52), (u, 52)], (0, 1, 0))
        add(head, [roof_back[0], roof_back[3], floor_back[3], floor_back[0]], [(0, 22), (way[3] * DENSITY, 22), (way[3] * DENSITY, 28), (0, 28)], (0, 0, -1))
        # Upper teeth hang behind the lip, lower ones stand on theirs; both lie hidden while the mouth is shut.
        for mesh, base, tip, row in ((head, (0.96, 0.31, 0.09), (0.95, 0.02, 0.14), 0), (jaw, (0.97, -0.02, 0.05), (0.93, 0.22, 0.17), 10)):
            for a in range(3):
                quad = [(lip[a], base), (lip[a + 1], base), (lip[a + 1], tip), (lip[a], tip)]
                points = [np.array([p[0] * s, p[1] + rise, p[2] + deep]) * flip for p, (s, rise, deep) in quad]
                if a == 2:  # shorter towards the corner, where the lip would not hide them
                    points[2][1] = points[1][1] + 0.06 * np.sign(tip[1] - base[1])
                places = [(tx + 0.5 + way[a + m] * TEETH_DENSITY, ty + row + r) for m, r in ((0, 0), (1, 0), (1, 8), (0, 8))]
                mesh.add(points, places, outward=(0, 0, -1), island="teeth", attrs=[(u - tx, v - ty) for u, v in places], mirrored=side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.35)[1], 0))
    body = model.bone("body", "root", middle_of(BODY_PIVOT))
    head = model.bone("head", "body", middle_of(JOINTS[0]))
    meshes = [head, body]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS[1:]):
        meshes.append(model.bone(name, parent, middle_of(d)))
    rings = [section(i) for i in range(len(STATIONS))]
    jaw = model.bone("jaw", "head", (0, *spot("P5")[1:]))
    parts = fins()
    for name, parent, part in (("dorsal_fin_1", "body", "dorsal_1"), ("dorsal_fin_2", "rear", "dorsal_2"), ("anal_fin", "rear", "anal")):
        d, y = parts[part].points["F"][:2] / LENGTH
        model.bone(name, parent, (0, y * LENGTH, z(d)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "body", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])

    # The skin is two pieces on the texture, so the ring between them is there twice.
    split = FRONT + 1
    source = [*range(split), *range(FRONT, len(rings))]
    loft = Loft([rings[i] for i in source], DENSITY, anchor=WIDEST)
    for flat, i in zip(loft.flat, source):
        flat[:, 0] = WAY[i] * DENSITY
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat[:split]).min(axis=0)
    shift = np.array(LAYOUT["skin_back"]) - np.concatenate(loft.flat[split:]).min(axis=0) - corner
    loft.flat = [flat + shift if n >= split else flat for n, flat in enumerate(loft.flat)]
    joints = (0, NECK, split, REAR + 1, TAIL + 1)

    for i, k, side, points, flat, attrs in loft.quads():
        if i == split - 1:
            continue
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in loft.rings[i:i + 2]]), np.mean([p[2] for p in points]))
        meshes[sum(i >= first for first in joints[1:])].add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=side < 0)

    add_hammer(head, ABOVE, "above", (0.3, 1, -0.1))
    add_hammer(head, BELOW, "below", (0.2, -1, 0))
    add_hammer(head, END, "end", (1, 0, 0))
    add_hammer(jaw, JAW, "jaw", (0.3, -1, -0.3))
    add_mouth(head, jaw)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends. It is
    # rounded about the pivot like a ball joint, so that it stays below the skin of the part in front.
    for index, mesh, height in zip(joints[1:], meshes[1:], (0.79, 0.90, 0.88, 0.79)):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.40 * (ring[0, 1] - centre[1])
        front = (ring - centre) * (0.84, 1, 1)
        front[:, 1] *= np.where(front[:, 1] > 0, height, 0.88)
        front += centre - (0, 0, reach)
        shown = -1 if index == NECK else 1  # the skin before the joint or behind it, wherever it is plain
        around = [k for k in range(POINTS) if k != 7]
        for k, m in zip(around, around[1:]):
            for side in (1, -1):
                corners = [(front, k), (ring, k), (ring, m), (front, m)]
                uvs = [loft.flat[index][j] + corner + (shown * DENSITY * reach * (r is front), 0) for r, j in corners]
                mesh.add([r[j] * (side, 1, 1) for r, j in corners], uvs, inside=centre, island="skin", mirrored=True)

    # Eyes: domes that bulge from the ends of the hammer.
    end = [spot(n) for n in ("A6", "B6", "b6", "a6")]
    normal = unit(newell(end)) * np.sign(newell(end)[0])
    centre = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    centre[0] = end[0][0] - (normal[1] * (centre[1] - end[0][1]) + normal[2] * (centre[2] - end[0][2])) / normal[0]
    along = unit(np.array([0, 0.0, 1.0]) - normal * normal[2])
    up = np.cross(along, normal) * np.sign(np.cross(along, normal)[1])
    reach = np.array([EYE["long"], EYE["high"]]) * LENGTH * EYE_RIM
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return centre + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a / LENGTH, b / LENGTH)
    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer, inner = [eye_point(1.0, a, -0.03) for a in angles], [eye_point(0.66, a, 0.20) for a in angles]
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)] + [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for face in faces:
            head.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"head": (0, NECK), "body": (NECK, split - 1), "rear": (split, joints[3]), "tail": (joints[3], joints[4]), "caudal_fin": (joints[4], len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.12)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0070)
    model.far["caudal_fin"] = Mesh()  # from afar the sheet of the fin is enough
    far = model.far["head"]
    add_hammer(far, FAR_ABOVE, "above", (0.3, 1, -0.1), borrowed=True)
    add_hammer(far, FAR_BELOW, "below", (0.2, -1, 0), borrowed=True)
    add_hammer(far, FAR_END, "end", (1, 0, -0.3), borrowed=True)
    add_hammer(far, FAR_JAW, "jaw", (0.3, -1, -0.3), borrowed=True)

    upright_frame = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), upright_frame, LAYOUT[name], name, sides=(1, -1))
        parts[name].add_to(model.far.setdefault(bone, Mesh()), upright_frame, LAYOUT[name], name, sides=(1,) if parts[name].thin else (1, -1), borrowed=True, far=True)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        for side in ("right", "left"):
            bone, mirror = f"{name}_{side}", side == "left"
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[name], name, sides=(1,), mirror=mirror)
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[f"{name}_under"], f"{name}_under", sides=(-1,), mirror=mirror)
            parts[name].add_to(model.far.setdefault(bone, Mesh()), frame, LAYOUT[name], name, sides=(1,), mirror=mirror, borrowed=True, far=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

BACK, SHOULDER, FLANK, LOW_FLANK = (98, 95, 87), (126, 122, 111), (156, 151, 138), (184, 179, 165)
WHITE, BELLY = (238, 235, 226), (246, 244, 237)
DUSK, DARK, PALE = (62, 57, 52), (46, 41, 40), (178, 170, 154)
GILLS = (0.1580, 0.1690, 0.1800, 0.1905, 0.2005)


def plain(colour, like):
    return np.broadcast_to(np.array(colour, float), (*like.shape, 3))


def hide(colour, a, b, seed, strength=1.0):
    """The skin looks smooth from a distance: only a soft cloudiness and the finest grain. `a`, `b` in units."""
    cloud = 0.6 * noise(a * 0.28, b * 0.4, seed) + 0.4 * noise(a * 0.8, b * 0.95, seed + 1)
    grain = paintkit.cell_random(np.floor(a * DENSITY / 2), np.floor(b * DENSITY / 2), seed + 2)
    return colour * (1 + strength * (0.10 * (cloud - 0.5) + 0.030 * (grain - 0.5)))[..., None]


def grey(low):
    """Bronze grey, light for a hammerhead, lighter down the flank; `low` is 0 on the back and 1 on the belly."""
    return ramp(low, [0.0, 0.14, 0.34, 0.58, 0.82], [BACK, (110, 107, 97), SHOULDER, FLANK, LOW_FLANK])


def border(d):
    """How far below the back, as a share of the depth, the grey gives way to the white, and how softly."""
    at = [0.112, 0.135, 0.165, 0.205, 0.250, 0.300, 0.400, 0.470, 0.540, 0.610, 0.685, 0.745]
    return (np.interp(d, at, [0.640, 0.615, 0.595, 0.590, 0.610, 0.640, 0.650, 0.625, 0.610, 0.660, 0.760, 0.800]),
            np.interp(d, at, [0.045, 0.050, 0.060, 0.070, 0.075, 0.080, 0.085, 0.095, 0.110, 0.130, 0.160, 0.190]))


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    round_ = t * np.interp(d, STATIONS, girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)
    low = (top(d) - y) / (top(d) - bot(d))  # 0 on the back, 1 on the belly

    line, soft = border(d)
    waver = 0.045 * (noise(along * 0.5, 0 * along, 5) - 0.5) + 0.055 * (noise(along * 0.45 + 4, round_ * 0.7, 6) - 0.5)
    waver = waver * step(0.112, 0.145, d)
    pale = step(-1, 1, (low - line - waver) / soft)
    pale = pale * pale * (3 - 2 * pale)
    colour = mix(grey(low), ramp(low, [0.60, 0.80, 1.0], [WHITE, BELLY, BELLY]), pale)
    colour = hide(colour, along, round_, 11, 1 - 0.4 * pale)

    # The muscles show through the skin of the flank as faint slanting folds, and the lateral line as a thin light one.
    fold = np.sin(along * 10.0 + 22.0 * np.abs(low - 0.42)) * np.interp(d, [0.22, 0.30, 0.60, 0.68], [0, 1, 1, 0]) * step(0.12, 0.25, low) * step(0.75, 0.6, low)
    colour *= (1 + 0.018 * fold)[..., None]
    lateral = np.abs(low - np.interp(d, [0.16, 0.30, 0.50, 0.70], [0.27, 0.31, 0.36, 0.42])) * (top(d) - bot(d))
    colour = mix(colour, colour * 1.10, step(0.0022, 0.0010, lateral) * np.interp(d, [0.16, 0.22, 0.66, 0.70], [0, 1, 1, 0]))

    # Five gill slits, the last above the base of the pectoral fin.
    for i, at in enumerate(GILLS):
        base, height = (0.0290, 0.0280, 0.0285, 0.0320, 0.0380)[i], (0.0370, 0.0410, 0.0430, 0.0410, 0.0350)[i]
        rise = (y - base) / height
        bow = np.clip(rise, 0, 1)
        curve = at + (0.0000, 0.0005, 0.0015, 0.0030, 0.0050)[i] * bow + 0.0040 * bow * (1 - bow)
        inside, ends = (rise > 0) & (rise < 1), np.sin(np.pi * bow) ** 0.5
        colour = mix(colour, PALE, 0.28 * inside * (d < curve - 0.0012) * (d > curve - 0.0052 * ends))
        colour = mix(colour, (66, 59, 54), 0.80 * inside * step(0.0021, 0.0009, np.abs(d - curve) / np.maximum(ends, 0.35)))
        colour *= (1 - 0.12 * inside * (d > curve + 0.0012) * (d < curve + 0.0040))[..., None]

    # Soft shadow at the foot of the fins.
    pectoral = np.hypot((d - 0.264) / 0.044, (y - 0.0330) / 0.0090)
    pelvic = np.hypot((d - 0.512) / 0.030, (y - 0.0275) / 0.0075)
    colour *= (1 - 0.13 * step(1.3, 0.6, pectoral) * (k > 3))[..., None]
    colour *= (1 - 0.09 * step(1.3, 0.6, pelvic) * step(0.012, 0.024, x) * (k > 3))[..., None]
    on_back = np.maximum(np.interp(d, [0.244, 0.268, 0.345, 0.375], [0, 1, 1, 0]), np.interp(d, [0.614, 0.632, 0.660, 0.690], [0, 1, 1, 0]))
    colour *= (1 - 0.14 * step(1.1, 0.2, round_) * on_back)[..., None]
    # The pit before the tail fin: a dark crescent on the stalk.
    colour *= (1 - 0.28 * step(0.0050, 0.0015, np.abs(d - 0.708)) * step(0.34, 0.16, low))[..., None]
    colour = mix(colour, tail_colour(d, y), step(0.719, 0.755, d))
    # The flesh that runs out in the tail fin faces the light more than the sheet around it; this evens the two out.
    return colour * (1 - 0.20 * np.interp(d, [0.722, 0.745, 0.775, 0.796], [0, 0.8, 1, 0.8]) * step(0.50, 0.30, low))[..., None]


FRONT_EDGE = [HAMMER[n][::2] for n in ("F0", "F1", "FP", "F2", "FL", "FM", "F3", "FN", "F4", "F5", "F6")]
REAR_EDGE = [HAMMER[n][::2] for n in ("R6", "R5", "R3", "R2", "RN")]


MOUTH = [HAMMER[n][::2] for n in LIP[:3]] + [(0.0335, 0.0870)]


def nostril(x, d):
    """The slit of the nostril in the notch of the front edge, and the groove that leads to it along that edge."""
    slit, _ = paintkit.polyline_distance(x, d, [(0.1020, 0.0440), (0.1062, 0.0480), (0.1085, 0.0525)])
    groove, share = paintkit.polyline_distance(x, d, [(0.1025, 0.0460), (0.0860, 0.0295), (0.0720, 0.0215)])
    return step(0.0027, 0.0014, slit), step(0.0022, 0.0009, groove) * (1 - share)


def paint_above(attrs):
    x, y, d = (attrs[..., i] for i in range(3))
    low = (0.0890 - y) / 0.074
    out = step(0.030, 0.062, x) * step(0.112, 0.088, d)
    # the front of the head is as dark as the back, although it lies as low as the flank
    colour = mix(grey(low * (0.95 - 0.60 * step(0.112, 0.060, d))), (106, 102, 92), 0.85 * out)
    edge, _ = paintkit.polyline_distance(x, d, FRONT_EDGE)
    rear, _ = paintkit.polyline_distance(x, d, REAR_EDGE)
    colour = mix(colour, (92, 88, 79), 0.45 * step(0.010, 0.002, edge))
    colour = mix(colour, (128, 123, 111), 0.40 * step(0.009, 0.001, rear) * out)
    # the skull between the wings, and a shallow trough on either side of it
    colour *= (1 - 0.07 * np.exp(-((x - 0.044) / 0.010) ** 2) * step(0.015, 0.035, d))[..., None]
    # the steep sides of the neck get little light, which would look like a slit beside the flat hammer
    colour = colour * (1 + 0.09 * step(0.034, 0.040, x) * step(0.060, 0.050, x) * step(0.066, 0.090, d))[..., None]
    colour = hide(colour, d * LENGTH, x * LENGTH, 21)
    slit, groove = nostril(x, d)
    colour = mix(colour, DARK, 0.85 * slit)
    return mix(colour, DUSK, 0.55 * groove)


def paint_below(attrs):
    x, y, d = (attrs[..., i] for i in range(3))
    colour = plain(BELLY, x)
    colour = mix(colour, (222, 215, 200), 0.6 * step(0.070, 0.130, x))
    # dusky clouds towards the ends and a soft shade along the rear edge
    cloud = noise(x * LENGTH * 0.9, d * LENGTH * 0.6, 31)
    colour = mix(colour, (176, 168, 152), 0.60 * step(0.48, 0.80, cloud) * step(0.065, 0.100, x))
    rear, _ = paintkit.polyline_distance(x, d, REAR_EDGE)
    colour = mix(colour, (170, 162, 146), 0.45 * step(0.008, 0.001, rear))
    colour = mix(colour, grey(0.60), step(0.0425, 0.0465, y) * step(0.090, 0.104, d))
    colour = hide(colour, d * LENGTH, x * LENGTH, 33, 0.6)
    lips, _ = paintkit.polyline_distance(x, d, MOUTH)
    colour = mix(colour, (196, 176, 164), 0.55 * step(0.0060, 0.0020, lips))
    colour = mix(colour, (90, 77, 74), 0.85 * step(0.0024, 0.0010, lips))
    slit, groove = nostril(x, d)
    colour = mix(colour, DARK, 0.90 * slit)
    return mix(colour, (139, 129, 116), 0.65 * groove)


def paint_jaw(attrs):
    x, y, d = (attrs[..., i] for i in range(3))
    colour = plain(BELLY, x)
    colour = mix(colour, (214, 206, 192), 0.15 * step(0.0215, 0.0285, y))
    colour = hide(colour, d * LENGTH, x * LENGTH, 37, 0.6)
    lips, _ = paintkit.polyline_distance(x, d, MOUTH)
    return mix(colour, (139, 116, 109), 0.75 * step(0.0021, 0.0009, lips) * (y > 0.0240))


def paint_end(attrs):
    """The end of the hammer: grey above, white below, with the socket of the eye."""
    x, y, d = (attrs[..., i] for i in range(3))
    colour = mix(plain((110, 105, 95), y), WHITE, step(0.0375, 0.0355, y))
    lid = np.hypot((d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"])
    return mix(colour, (88, 81, 74), 0.6 * step(1.9, 1.2, lid))


def paint_eye(attrs):
    """A big round eye with a pale silvery iris, a dark slightly upright pupil and a pale lid."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.1, 0.8], [(176, 169, 148), (150, 143, 124), (106, 100, 88)])
    colour = np.where((np.hypot(a / 0.54, b / 0.62) < 1)[..., None], (20, 19, 22), colour)
    colour = mix(colour, (240, 242, 238), 0.9 * (np.maximum(np.abs(a + 0.26), np.abs(b - 0.28)) < 0.13))
    colour = np.where((rim > 0.80)[..., None], (50, 46, 43), colour)
    return np.where((rim > 1.00)[..., None], (96, 90, 80), colour)


def tail_colour(d, y):
    """Grey like the flank, paler in the lower lobe, which has a dark blotch at its tip; the rear edge is thin and dusky."""
    rear, _ = paintkit.polyline_distance(d, y, TAIL_EDGE[7:16])
    front, _ = paintkit.polyline_distance(d, y, TAIL_EDGE[0:7])
    height = y - AXIS
    colour = ramp(height, [-0.100, -0.030, 0.010, 0.110], [(168, 163, 149), (182, 177, 162), (152, 147, 133), (128, 123, 111)])
    colour = mix(colour, (84, 79, 71), 0.55 * step(0.009, 0.002, front))
    colour = mix(colour, (84, 78, 70), 0.55 * step(0.007, 0.001, rear))
    # the blotch of the lower lobe, and a faint tip above
    blotch = step(0.036, 0.022, np.hypot(d - TAIL_EDGE[15][0], y - TAIL_EDGE[15][1]))
    dusk = np.maximum(1.25 * blotch, 0.7 * step(0.045, 0.010, np.hypot(d - 1.0, y - TAIL_EDGE[6][1])))
    return hide(mix(colour, DUSK, 0.60 * dusk), d * LENGTH, y * LENGTH, 71)


TAIL_EDGE = [tuple(point / LENGTH) for point in fins()["caudal"].outline]


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    if name == "caudal":
        return tail_colour(p, q)
    a, b = p * LENGTH, q * LENGTH
    points = {key: point[:2] / LENGTH for key, point in part.points.items()}
    line_from = lambda *names: paintkit.polyline_distance(p, q, [points[n] for n in names])[0]
    tip_from = lambda key: np.hypot(p - points[key][0], q - points[key][1])
    ragged = 0.006 * (noise(a * 0.7, b * 0.7, 89) - 0.5)
    if name == "dorsal_1":
        # Plain like the back, a little lighter in the middle of the blade, with a thin darker rear edge.
        height = (q - points["F"][1]) / (points["E5"][1] - points["F"][1])
        colour = ramp(height, [0.0, 0.25, 0.7, 1.0], [(116, 112, 102), (132, 127, 115), (132, 127, 116), (108, 104, 94)])
        colour = mix(colour, (78, 74, 66), 0.50 * step(0.012, 0.002, line_from("F", "E1", "E2", "E3", "E4", "E5")))
        colour = mix(colour, (70, 66, 59), 0.55 * step(0.007, 0.001, line_from("E5", "E6", "E7", "E8", "E9", "E10", "E11")))
        return hide(colour, a, b, 61)
    if name == "dorsal_2":
        dark = np.maximum(step(0.050, 0.012, tip_from("E3") + ragged), 0.7 * step(0.008, 0.002, line_from("E3", "E4", "E5", "E6", "E7")))
        return hide(mix(plain((126, 121, 110), p), DUSK, 0.65 * dark), a, b, 67)
    if name == "anal":
        dark = np.maximum(step(0.034, 0.010, tip_from("E3") + ragged), 0.5 * step(0.007, 0.002, line_from("E3", "E4", "E5", "E6", "E7")))
        colour = mix(plain((186, 178, 161), p), (214, 208, 194), step(0.0, 0.03, q))
        return hide(mix(colour, (90, 84, 75), 0.70 * dark), a, b, 69)
    under = name.endswith("_under")
    pectoral = "pectoral" in name
    outwards = np.clip(p / points["E5" if pectoral else "E3"][0], 0, 1)
    if under:
        colour = ramp(outwards, [0.0, 0.7, 1.0], [BELLY, (234, 230, 220), (214, 209, 197)])
        colour = mix(colour, (174, 165, 148), 0.55 * step(0.007, 0.002, line_from("B0", "E1", "E2", "E3", "E4")))
    elif pectoral:
        colour = ramp(outwards, [0.0, 0.3, 0.8], [(146, 141, 128), (130, 125, 113), (112, 107, 97)])
    else:
        colour = ramp(outwards, [0.0, 0.5, 1.0], [(150, 145, 131), (138, 133, 120), (122, 117, 106)])
    if pectoral:
        dark = np.maximum(step(0.052, 0.014, tip_from("E5") + ragged), 0.6 * step(0.009, 0.002, line_from("E6", "E7", "E8", "E9") + ragged * 0.5))
        fan = np.sin(np.arctan2(q + 0.010, p + 0.050) * 46)  # the rays inside show as faint streaks towards the edge
        colour = colour * (1 + 0.020 * fan * step(0.02, 0.06, p))[..., None]
    else:
        dark = np.maximum(step(0.030, 0.008, tip_from("E3") + ragged), 0.5 * step(0.007, 0.002, line_from("E3", "E4", "E5", "E6")))
    return hide(mix(colour, DUSK, (0.80 if under else 0.55) * dark), a, b, 79 if pectoral else 83)


def paint_mouth(attrs):
    """Pale flesh, pinker behind the lip and dark in the throat; the upper half of the picture is the palate."""
    s, row = attrs[..., 0], attrs[..., 1] % 30
    colour = ramp(row, [0, 2, 7, 15, 22, 30], [(200, 182, 172), (206, 176, 168), (190, 148, 141), (138, 94, 92), (66, 42, 46), (34, 24, 28)])
    return colour * (1 + 0.05 * np.sin(row * 1.1 + 0.8 * noise(s * 0.2, row * 0.2, 97)))[..., None]


def paint_teeth(attrs):
    """Triangular and close together above, more slender below."""
    s, row = attrs[..., 0], attrs[..., 1]
    upper = row < 9
    spike = np.abs(s % 5 - 2.5)
    solid = np.where(upper, (row < 3) | (spike < np.interp(row, [3, 8], [2.5, 0.5])), (row < 12.5) | (spike < np.interp(row, [12, 18], [1.8, 0.5])))
    return ramp(np.where(upper, row, row - 10), [0, 2.0, 7], [(196, 160, 154), (230, 226, 214), (244, 242, 234)]), solid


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
    for island, painter in (("above", paint_above), ("below", paint_below), ("jaw", paint_jaw), ("end", paint_end), ("eye", paint_eye), ("mouth", paint_mouth)):
        show(island, painter)
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "teeth", WIDTH, HEIGHT)
    teeth, solid = paint_teeth(attrs)
    colour[mask], alpha[mask] = teeth[mask], solid[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. It has to swim to breathe, so even the idle animation is a slow cruise.

SPINE = ("head", "body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
BODY_PIVOT = 0.32
GAPE = 34
PLACES = [0, 0.155, 0.32, 0.47, 0.645, 0.726, 1.0]
STIFF = (PLACES, [0.014, 0.008, 0.007, 0.018, 0.043, 0.062, 0.120])


def undulate(clip, amplitude, wave, share=1.0, search=0.0):
    """A wave travels down the body: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the sideways swing at places along the length, in shares of it, `wave` the wavelength,
    `search` the degrees by which the head swings from side to side."""
    def swing(d, phase):
        return share * np.interp(d, *amplitude) * np.sin(2 * np.pi * (phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        return -np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(SPINE):
        carrier = {0: 1, 1: None}.get(index, index - 1)  # the bone it hangs on: head and rear both on the body
        clip.rotate(bone, lambda phase, i=index, c=carrier: (
            0, heading(i, phase) - (0 if c is None else heading(c, phase)) + (search * animkit.sine(phase, 1, 20) if i == 0 else 0), 0))

    # Animated positions count X the other way round.
    clip.track("root", "position", lambda phase: (-LENGTH * swing(BODY_PIVOT, phase), 0, 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))

    idle = animkit.Clip(3.0, 40)
    undulate(idle, STIFF, 1.25, share=0.65, search=4.0)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.5 * sine(phase, 1, 60), 0, s * (1.0 + 2.0 * sine(phase, 1, 20))))
    idle.rotate("jaw", lambda phase: (1.0 + 1.0 * sine(phase, 1, 30), 0, 0))
    clips["idle"] = idle

    # Upright at all times: rolling over on its side to save strength is known from the great hammerhead. At its unhurried
    # third of a length per second one beat of the tail takes a second and a half.
    swim = animkit.Clip(1.5, 28)
    undulate(swim, STIFF, 1.2, search=2.5)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 3, s * 1.0 * sine(phase, 1, 20)))
    clips["swim"] = swim

    dart = animkit.Clip(0.333, 20)
    undulate(dart, (PLACES, [0.026, 0.013, 0.010, 0.030, 0.066, 0.090, 0.155]), 1.15)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 30, -sign * 10))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 12, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: heavy beats that lift the tail and let it fall, then a long pause.
    flop = animkit.Clip(3.2, 64)

    def curl(phase):
        beat = np.sin(2 * np.pi * 5 * phase) * (phase < 0.6)
        return beat * (1.0 if beat > 0 else 0.25) + 0.08 * np.sin(2 * np.pi * 5 * phase) * (phase >= 0.6)
    flop.hold("root", "rotation", (0, FLOP_LEAN, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_HEIGHT + 0.7 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 2), ("head", 6), ("rear", -10), ("tail", -9), ("caudal_fin", -12)):
        rest = 6 if bone == "head" else 0
        flop.rotate(bone, lambda phase, a=degrees, r=rest: (0, r + a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 12 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))  # pressed flat between body and ground
    flop.hold("pelvic_left", "scale", (0.35, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 24 - 12 * max(0.0, curl(phase)), -12))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a bite.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
    return clips


# On its side the trunk would sink into the ground by the difference between its half width and the height of the pivot.
FLOP_HEIGHT = (0.0540 - 0.0700) * LENGTH + 0.35
FLOP_LEAN = 5  # it rests on the end of the hammer and on the tail, with the head held off the ground


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(5, 4, 0.3)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
