"""Angelshark (Squatina squatina): model, texture and animations.

    python tools/species/angelshark.py            writes the three asset files
    python tools/species/angelshark.py --layout   writes a texture that shows the layout instead

An adult of 140 cm total length at real size: 16 units to the block, so 22.4 units from the snout to the tip of
the tail. Proportions are shares of that length: `d` behind the tip of the snout, `x` from the midline, `y` above the
ground. The outline seen from above is measured on photographs of living animals taken from above, the heights and the
fins of the tail on others from the side and from the front. The shark lies on its flat belly.

The trunk is a skin over rings. The paired fins are thick sheets of their own whose upper side rises to the shoulder and
leaves the skin of the back at its own height, so that body and wing read as one. The outer half of each pectoral
fin is a bone of its own, which lets a ripple run over the wing.
"""
import argparse
from functools import lru_cache

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, Profile, frame_of, newell, write_json
from paintkit import mix, noise, step
from raster import fan, triangle

NAME = "angelshark"
WIDTH, HEIGHT = 384, 256
DENSITY = 24        # texels per unit: a texel is about 2.6 mm of shark
UNDER_DENSITY = 10  # the plain white undersides and the inside of the mouth need less
EYE_DENSITY = 44
LENGTH = 22.4


def z(d):
    return (d - 0.5) * LENGTH


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def at(x, y, d):
    return np.array([x * LENGTH, y * LENGTH, z(d)])


def add(mesh, points, uvs, outward, **more):
    """As Mesh.add, but a face that must be turned round stays folded along the same diagonal, so that both sides of the animal are alike."""
    if np.dot(newell(points), outward) < 0:
        order = [0, *range(len(points) - 1, 0, -1)]
        points, uvs = [points[i] for i in order], [uvs[i] for i in order]
        more["attrs"] = [more["attrs"][i] for i in order]
    mesh.add(points, uvs, **more)


# ---------------------------------------------------------------------------------------------
# The trunk. Height of the middle of the back and of the underside, half width. In front of the hinge of the jaw the
# underside is the roof of the mouth; the lower jaw is a part of its own.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0500, 0.0340, 0.0270),
    (0.005, 0.0570, 0.0330, 0.0450),
    (0.015, 0.0635, 0.0325, 0.0610),
    (0.035, 0.0705, 0.0320, 0.0770),
    (0.062, 0.0770, 0.0315, 0.0925),
    (0.078, 0.0805, 0.0040, 0.1000),
    (0.108, 0.0860, 0.0030, 0.1140),
    (0.133, 0.0905, 0.0030, 0.1190),
    (0.152, 0.0940, 0.0030, 0.1075),
    (0.205, 0.1000, 0.0030, 0.1050),
    (0.270, 0.1025, 0.0030, 0.1030),
    (0.340, 0.1000, 0.0030, 0.0970),
    (0.410, 0.0935, 0.0030, 0.0850),
    (0.500, 0.0820, 0.0040, 0.0650),
    (0.560, 0.0750, 0.0060, 0.0530),
    (0.635, 0.0685, 0.0100, 0.0430),
    (0.695, 0.0655, 0.0145, 0.0365),
    (0.755, 0.0645, 0.0205, 0.0305),
    (0.820, 0.0660, 0.0290, 0.0245),
    (0.885, 0.0705, 0.0405, 0.0165),
    (0.920, 0.0715, 0.0510, 0.0085),
    (0.950, 0.0700, 0.0620, 0.0015),
])
STATIONS = tuple(OUTLINE.at)
NECK = 0.152
JOINTS = (NECK, 0.500, 0.635, 0.755, 0.885)
CHAIN = ("head", "body", "rear", "tail", "tail_2", "caudal_fin")
SPLIT = STATIONS.index(0.500)  # the skin is two pieces on the texture
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the half width
# and of the depth below the back. The head is flat with low brows over the eyes, the trunk a dome with full shoulders.
SHAPES = {
    0.000: [(0.28, 0.00), (0.56, 0.04), (0.80, 0.22), (0.95, 0.50), (1.00, 0.80), (0.90, 1.00)],
    0.035: [(0.26, 0.00), (0.52, 0.02), (0.75, 0.19), (0.92, 0.46), (1.00, 0.80), (0.92, 1.00)],
    0.062: [(0.25, 0.01), (0.50, 0.00), (0.73, 0.18), (0.91, 0.47), (1.00, 0.83), (0.92, 1.00)],
    0.078: [(0.25, 0.01), (0.48, 0.01), (0.71, 0.13), (0.90, 0.33), (1.00, 0.58), (0.90, 0.93)],
    0.133: [(0.25, 0.015), (0.49, 0.055), (0.72, 0.17), (0.90, 0.37), (1.00, 0.62), (0.88, 0.95)],
    0.205: [(0.25, 0.015), (0.49, 0.060), (0.71, 0.18), (0.88, 0.39), (1.00, 0.70), (0.90, 1.00)],
    0.410: [(0.27, 0.015), (0.52, 0.070), (0.74, 0.20), (0.90, 0.42), (1.00, 0.72), (0.88, 1.00)],
    0.635: [(0.32, 0.030), (0.62, 0.130), (0.86, 0.33), (0.98, 0.58), (0.97, 0.83), (0.70, 1.00)],
    0.885: [(0.36, 0.050), (0.68, 0.160), (0.90, 0.36), (1.00, 0.58), (0.94, 0.82), (0.60, 1.00)],
}
SHAPE_AT, SHAPE = np.array(list(SHAPES)), np.array(list(SHAPES.values()))
POINTS = 8
EDGE = 6  # from this point to the middle of the belly the skin is flat, white and on a place of its own


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(d):
    """Half ring across the body, in units. On the thin tail one point lies on its neighbour, which saves faces."""
    shape = [tuple(np.interp(d, SHAPE_AT, SHAPE[:, k, c]) for c in (0, 1)) for k in range(SHAPE.shape[1])]
    width, high, low = OUTLINE("w", d), top(d), bot(d)
    ring = np.array([(fx * width * LENGTH, (high - fy * (high - low)) * LENGTH, z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])
    if d > 0.634:
        ring[1] = ring[0]
    return ring


RINGS = [section(d) for d in STATIONS]


def way_round(ring):
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ring[:, :2], axis=0).T))])


WAYS = np.array([way_round(ring) for ring in RINGS])


def skin_uv(i, k):
    """The skin unrolled from the middle of the back: straight above it the texture is the view from above."""
    return np.array([STATIONS[i] * LENGTH, WAYS[i][k]]) * DENSITY


def belly_uv(point):
    return np.array([point[2], abs(point[0])]) * UNDER_DENSITY


@lru_cache(maxsize=None)
def facets():
    result = []
    for a, b in zip(RINGS, RINGS[1:]):
        for k in range(EDGE - 1):
            quad = [a[k], b[k], b[k + 1], a[k + 1]]
            for corners in ([quad[j] for j in t] for t in fan(4)):
                matrix = np.array([[p[0] for p in corners], [p[2] for p in corners], [1, 1, 1]])
                if abs(np.linalg.det(matrix)) > 1e-9:
                    result.append((np.linalg.inv(matrix), [p[1] for p in corners]))
    return np.array([m for m, _ in result]), np.array([h for _, h in result])


def skin_height(x, d):
    """Height of the back at a place seen from above, as a share of the length."""
    matrices, heights = facets()
    weights = matrices @ [x * LENGTH, z(d), 1]
    inside = weights.min(axis=1) > -1e-6
    assert inside.any(), (x, d)
    return float((weights[inside] * heights[inside]).sum(axis=1).max() / LENGTH)


# ---------------------------------------------------------------------------------------------
# Paired fins seen from above: name: (x, d, height of the upper side). None: just below the skin of the back.
RIM = 0.0065
LOW = 0.0030
PECTORAL = {
    "A0": (0.082, 0.172, None), "A1": (0.080, 0.220, None), "A2": (0.079, 0.280, None), "A3": (0.075, 0.345, None),
    "N": (0.099, 0.172, 0.0260), "L": (0.127, 0.148, 0.0120), "E1": (0.158, 0.1775, 0.0085),                       # the free front lobe
    "B0": (0.128, 0.188, 0.0360), "B1": (0.128, 0.232, 0.0480), "B2": (0.128, 0.290, 0.0440), "B3": (0.120, 0.348, 0.0350),
    "H0": (0.196, 0.2120, RIM), "H1": (0.193, 0.246, 0.0290), "H2": (0.193, 0.298, 0.0215), "H3": (0.193, 0.3680, 0.0100),  # the fold
    "T1": (0.243, 0.2610, RIM), "T2": (0.276, 0.2965, RIM), "T3": (0.2900, 0.3190, 0.0080), "T4": (0.2830, 0.3340, 0.0100), "T5": (0.243, 0.3420, 0.0100), "I": (0.238, 0.296, 0.0170),
    "C1": (0.161, 0.4000, 0.0160), "C2": (0.146, 0.4130, 0.0180), "C3": (0.126, 0.4000, 0.0220), "C4": (0.101, 0.3620, 0.0300),
}
PECTORAL_TOP = {
    "": ["A0 N L B0", "L E1 B0", "E1 H0 H1 B0", "A0 B0 B1 A1", "B0 H1 B1", "B1 H1 H2 B2", "A1 B1 B2 A2", "A2 B2 B3 A3", "B2 H2 H3 B3", "B3 H3 C1", "B3 C1 C2 C3", "A3 B3 C3 C4"],
    "_tip": ["H0 T1 I H1", "T1 T2 I", "I T2 T3 T4", "I T4 T5", "I T5 H3 H2", "H1 I H2"]}
FOLD = [("H0", "E1"), ("H1", "B1"), ("H2", "B2"), ("H3", "C1")]  # points of the fold and where the fin goes on towards the body
PECTORAL_UNDER = {"": ["A0 N L E1", "A0 E1 H0 A2", "A2 H0 H3 A3", "A3 H3 C1 C4", "C4 C1 C2 C3"], "_tip": ["H0 T1 T5 H3", "T1 T2 T5", "T2 T3 T4 T5"]}
PECTORAL_FAR = {"": ["A0 L E1 A1", "A1 E1 H0 H2", "A1 H2 A3", "A3 H2 H3 C1", "A3 C1 C2 C4"], "_tip": ["H0 T1 H2", "H2 T1 T3 T4", "H2 T4 H3"]}
PECTORAL_FAR_UNDER = {"": ["A0 L H0 A3", "A3 H0 H3 C2"], "_tip": ["H0 T3 T4 H3"]}
PECTORAL_RIM = "N L E1 H0 T1 T2 T3 T4 T5 H3 C1 C2 C3 C4"
PELVIC = {
    "a0": (0.074, 0.362, None), "a1": (0.063, 0.440, None), "a2": (0.050, 0.510, None), "a3": (0.036, 0.575, None),
    "p1": (0.120, 0.4060, 0.0070), "p2": (0.146, 0.4760, RIM), "p3": (0.1600, 0.5080, RIM), "p4": (0.1600, 0.5240, RIM), "p5": (0.138, 0.5440, RIM), "p6": (0.096, 0.5830, 0.0070),
    "p7": (0.060, 0.6140, 0.0090), "p8": (0.045, 0.6230, 0.0100), "p9": (0.036, 0.6050, 0.0180),
    "m1": (0.103, 0.440, 0.0310), "m2": (0.104, 0.500, 0.0285), "m3": (0.070, 0.560, 0.0240),
}
PELVIC_TOP = ["a0 p1 m1 a1", "p1 p2 m1", "m1 p2 p3 m2", "m2 p3 p4 p5", "a1 m1 m2 a2", "m2 p5 p6 m3", "a2 m2 m3 a3", "m3 p6 p7", "a3 m3 p7 p8", "a3 p8 p9"]
PELVIC_UNDER = ["a0 p1 p2 a2", "p2 p3 p4 p5", "a2 p2 p5 p6", "a2 p6 p7 p8"]
PELVIC_FAR = ["a0 p1 p2 a1", "a1 p2 p4 a2", "a2 p4 p6", "a2 p6 p8 a3"]
PELVIC_FAR_UNDER = ["a0 p2 p4 a2", "a2 p4 p6 p8"]
PELVIC_RIM = "p1 p2 p3 p4 p5 p6 p7 p8 p9"


class Wing:
    """A paired fin: thick at the shoulder, thin at the rim, its underside flat on the ground."""

    def __init__(self, points, rim, island):
        self.points, self.rim, self.island = points, rim.split(), island

    def upper(self, name):
        x, d, y = self.points[name]
        return at(x, skin_height(x, d) - 0.0040 if y is None else y, d)

    def lower(self, name):
        x, d, y = self.points[name]
        return self.upper(name) if name in self.rim else at(x, LOW, d)

    def add_to(self, mesh, faces, side, under=False, far=False):
        density, island = (UNDER_DENSITY, f"{self.island}_under") if under else (DENSITY, self.island)
        for names in faces:
            names = names.split()
            spots = [self.points[n][:2] for n in names]
            add(mesh, [(self.lower(n) if under else self.upper(n)) * (side, 1, 1) for n in names], [np.array([d, x]) * LENGTH * density for x, d in spots],
                (0, -1 if under else 1, 0), island=island, attrs=spots, mirrored=far or side < 0)


    def add_flap(self, mesh, side):
        """The outer half reaches a little way under the skin of the inner one, so that no crack opens when the fin bends."""
        rows = []
        for name, towards in FOLD:
            here, there = self.points[name], self.points[towards]
            inner = [a + 0.18 * (b - a) for a, b in zip(here, there)]
            rows.append([(self.upper(name), here[:2]), (at(inner[0], inner[2] - 0.0010, inner[1]), tuple(inner[:2]))])
        for a, b in zip(rows, rows[1:]):
            corners = [a[0], b[0], b[1], a[1]]
            add(mesh, [p * (side, 1, 1) for p, _ in corners], [np.array([d, x]) * LENGTH * DENSITY for _, (x, d) in corners], (0, 1, 0),
                island=self.island, attrs=[spot for _, spot in corners], mirrored=True)


WINGS = {"pectoral": Wing(PECTORAL, PECTORAL_RIM, "pectoral"), "pelvic": Wing(PELVIC, PELVIC_RIM, "pelvic")}

# ---------------------------------------------------------------------------------------------
# Fins on the midline: (d, y, half thickness). Two equal dorsal fins, far back; the lower lobe of the tail fin is the longer one.
SINK = 0.006


def dorsal(front, size):
    def on_back(p, q, thick=0.0):
        d = front + p * size
        return d, float(top(d)) + (q * size if q > 0 else q), thick
    return {"F": on_back(0, -SINK), "M": on_back(0.030, -SINK, 0.0045), "R": on_back(0.056, -SINK, 0.0018),
            "E1": on_back(0.019, 0.028, 0.0015), "E2": on_back(0.035, 0.050), "E3": on_back(0.047, 0.0585), "E4": on_back(0.060, 0.0540), "E5": on_back(0.069, 0.0350),
            "E6": on_back(0.0685, 0.0150), "E7": on_back(0.062, 0.0025)}


DORSAL_FACES, DORSAL_FAR, DORSAL_RIM = ["F E1 M", "M E1 E2 E3", "M E3 E4 E5", "M E5 E6", "M E6 E7 R"], ["F E2 E3 E4", "F E4 E6 R"], "F E1 E2 E3 E4 E5 E6 E7"
CAUDAL = {"A0": (0.880, 0.0555), "A1": (0.930, 0.0625), "A2": (0.962, 0.0680),
          "U0": (0.884, 0.0690), "U1": (0.910, 0.1000), "U2": (0.934, 0.1330), "U3": (0.950, 0.1450), "U4": (0.966, 0.1420), "U5": (0.974, 0.1190), "U6": (0.972, 0.0900),
          "L6": (0.984, 0.0660), "L5": (0.998, 0.0430), "L4": (1.000, 0.0270), "L3": (0.988, 0.0145), "L2": (0.950, 0.0130), "L1": (0.915, 0.0250), "L0": (0.882, 0.0430)}
CAUDAL_FACES = ["A0 A1 U1 U0", "A1 U2 U1", "A1 U4 U3 U2", "A1 A2 U5 U4", "A2 U6 U5", "A0 L0 L1 A1", "A1 L1 L2", "A1 L2 L3 L4", "A1 L4 L5 A2", "A2 L5 L6 U6"]
CAUDAL_FAR = ["A0 U2 U4 A1", "A1 U4 U6 A2", "A0 L0 L2 A1", "A1 L2 L4 L5", "A1 L5 L6 U6"]
CAUDAL_RIM = "U0 U1 U2 U3 U4 U5 U6 L6 L5 L4 L3 L2 L1 L0"
MEDIAN = {
    "dorsal_1": ("dorsal_fin_1", "tail", dorsal(0.643, 1.0), DORSAL_FACES, DORSAL_FAR, DORSAL_RIM),
    "dorsal_2": ("dorsal_fin_2", "tail_2", dorsal(0.765, 0.95), DORSAL_FACES, DORSAL_FAR, DORSAL_RIM),
    "caudal": ("caudal_fin", None, {n: (*p, 0.0) for n, p in CAUDAL.items()}, CAUDAL_FACES, CAUDAL_FAR, CAUDAL_RIM),
}


def add_median(mesh, part, far=False):
    _, _, points, faces, far_faces, _ = MEDIAN[part]
    for side in (1,) if far or part == "caudal" else (1, -1):
        for names in far_faces if far else faces:
            corners = [points[n] for n in names.split()]
            mesh.add([at(0 if far else side * h, y, d) for d, y, h in corners], [np.array([d, -y]) * LENGTH * DENSITY for d, y, _ in corners], outward=(side, 0, 0),
                     island=part, attrs=[(d, y) for d, y, _ in corners], mirrored=far or side < 0)


# ---------------------------------------------------------------------------------------------
# The lower jaw is a scoop: rows from the lip to the throat, each from the middle outwards, as (x, y, d). The arc of the
# lip is the line of the mouth, at the very front of the head and almost as wide as it.
JAW = [[(0.0, 0.0335, 0.0015), (0.026, 0.0332, 0.0035), (0.0480, 0.0328, 0.0110), (0.0680, 0.0325, 0.0280), (0.0850, 0.0320, 0.0600)],
       [(0.0, 0.0220, 0.0010), (0.026, 0.0220, 0.0030), (0.0490, 0.0220, 0.0110), (0.0700, 0.0225, 0.0280), (0.0880, 0.0240, 0.0620)],
       [(0.0, 0.0065, 0.0130), (0.026, 0.0065, 0.0150), (0.0460, 0.0068, 0.0230), (0.0630, 0.0085, 0.0380), (0.0830, 0.0125, 0.0680)],
       [(0.0, 0.0035, 0.0840), (0.026, 0.0035, 0.0840), (0.0460, 0.0036, 0.0840), (0.0640, 0.0050, 0.0840), (0.0830, 0.0100, 0.0850)]]
FLOOR = (0.0120, 0.0130, 0.0160, 0.0210, 0.0270)  # height of the floor of the mouth at its hind end, from the middle outwards
HINGE = (0.0290, 0.0760)  # y, d

# Lobes of skin below the edge of the head: foot (x, y, d) and hem of the sheet they are cut from.
LOBES = [((0.0700, 0.0350, 0.0340), (0.0800, 0.0040, 0.0320)), ((0.0855, 0.0350, 0.0600), (0.0990, 0.0035, 0.0590)),
         ((0.0990, 0.0310, 0.0900), (0.1130, 0.0040, 0.0900)), ((0.1110, 0.0300, 0.1240), (0.1220, 0.0050, 0.1260))]
# Beside each nostril hangs a flap with two barbels: middle, y and d of the sheet they are cut from, from above to below.
BARBEL = [(0.0425, 0.0500, 0.0060), (0.0440, 0.0330, 0.0005), (0.0465, 0.0080, -0.0020)]
BARBEL_WIDE = 0.0310

EYE = dict(at=(0.0475, 0.0600), long=0.150, high=0.120)  # half axes in units
EYE_RIM = 1.5
SPIRACLE = (0.0590, 0.0860)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, 1.0, 0))
    model.bone("body", "root", (0, 0.030 * LENGTH, z(0.460)))  # turns about its hind end, so that a strike lifts the front
    model.bone("head", "body", (0, 0.055 * LENGTH, z(NECK)))
    for name, parent, d in zip(CHAIN[2:], CHAIN[1:], JOINTS[1:]):
        model.bone(name, parent, middle_of(d))
    model.bone("jaw", "head", at(0, *HINGE))
    for bone, parent, points, *_ in MEDIAN.values():
        if parent:
            model.bone(bone, parent, at(0, points["M"][1], points["M"][0]))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", at(sign * 0.082, 0.062, 0.265))
        model.bone(f"pectoral_{side}_tip", f"pectoral_{side}", at(sign * 0.1945, 0.016, 0.290))
        model.bone(f"pelvic_{side}", "body", at(sign * 0.055, 0.030, 0.480))
    starts = [0, *(STATIONS.index(d) for d in JOINTS)]
    owner = lambda i: CHAIN[sum(i >= start for start in starts) - 1]

    # The skin of the trunk.
    def skin(mesh, i, j, points, far=False):
        name = "skin" if j <= SPLIT else "skin_back"
        for k, m in zip(points, points[1:]):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            spots = [RINGS[a][b] for a, b in corners]
            inside = (0, np.mean([RINGS[a][[0, -1], 1].mean() for a in (i, j)]), np.mean([p[2] for p in spots]))
            belly = k >= EDGE or far and m == POINTS - 1
            attrs = [(p[0] / LENGTH, p[1] / LENGTH, STATIONS[a], b, WAYS[a][b]) for p, (a, b) in zip(spots, corners)]
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in spots], [belly_uv(p) for p in spots] if belly else [skin_uv(*c) for c in corners], inside=inside,
                         island="belly" if belly else name, attrs=attrs, mirrored=far or side < 0)
    for i in range(len(RINGS) - 1):
        hidden = 0.20 < STATIONS[i] < 0.33  # its flank lies inside the pectoral fin
        for points in ((0, 1, 2, 3, 4, 5), (6, 7)) if hidden else (range(POINTS),):
            skin(model.mesh(owner(i)), i, i + 1, points)

    # A sleeve inside each joint fills the gap that opens when it bends. It shows the skin beside it.
    for index, start in enumerate(starts[1:]):
        chosen = [0, 2, 3, 4, 5, 6, 7] if index == 0 else [0, 3, 5, 7]
        ring = RINGS[start]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        # The head reaches back into the trunk, the parts of the tail reach forward.
        mesh, way = model.mesh("head" if index == 0 else CHAIN[index + 1]), 1 if index == 0 else -1
        reach = 0.7 if index == 0 else 0.40 * ring[:, 0].max()
        inner = (ring - centre) * (0.90, 0.92, 1) + centre + (0, 0, way * reach)
        name = "skin" if start <= SPLIT else "skin_back"
        lift = np.array([1.0, 0]) * reach * DENSITY
        for k, m in zip(chosen, chosen[1:]):
            points = [ring[k], ring[m], inner[m], inner[k]]
            if k >= EDGE:
                uvs, island = [belly_uv(p) for p in points], "belly"
            elif m > EDGE:  # flank and belly in one: white
                uvs, island = [belly_uv(p * (0.5, 1, 1)) for p in points], "belly"
            else:
                toward = -lift if start == SPLIT or index == 0 else lift
                uvs, island = [skin_uv(start, k), skin_uv(start, m), skin_uv(start, m) + toward, skin_uv(start, k) + toward], name
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in points], uvs, inside=centre, island=island, mirrored=True)

    # The blunt front of the snout.
    head, cap = model.mesh("head"), Mesh()
    ring = RINGS[0]
    for side in (1, -1):
        for corners in ((0, 2, 3, 4), (0, 4, 5, 6), (0, 6, 7)):
            for mesh, borrowed in ((head, side < 0), (cap, True)):
                mesh.add([ring[j] * (side, 1, 1) for j in corners], [np.array([ring[j][0], -ring[j][1]]) * DENSITY for j in corners], outward=(0, 0, -1), island="snout",
                         attrs=[(ring[j][0] / LENGTH, ring[j][1] / LENGTH) for j in corners], mirrored=borrowed)

    # Lower jaw: the scoop, on the texture unrolled along the lip, and the floor of the mouth.
    rows = [[np.array(point) for point in row] for row in JAW]
    down = np.concatenate([[0.0], np.cumsum([np.linalg.norm(b[1] - a[1]) for a, b in zip(rows, rows[1:])])]) * LENGTH
    across = np.concatenate([[0.0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(rows[1], rows[1][1:])])]) * LENGTH

    def scoop(columns, along, far=False):
        mesh = Mesh()
        for side in (1, -1):
            for j, k in zip(columns, columns[1:]):
                for a, b in zip(along, along[1:]):
                    corners = [(a, j), (a, k), (b, k), (b, j)]
                    mesh.add([at(*rows[r][c]) * (side, 1, 1) for r, c in corners], [np.array([across[c], down[r]]) * 14 for r, c in corners],
                             inside=at(0, 0.040, 0.075), island="jaw", attrs=[(*rows[r][c], r) for r, c in corners], mirrored=far or side < 0)
                if not far:
                    corners = [rows[0][j], rows[0][k], *(np.array([rows[0][c][0], FLOOR[c], 0.0850]) for c in (k, j))]
                    mesh.add([at(*c) * (side, 1, 1) for c in corners], [np.array([c[2], c[0]]) * LENGTH * 14 for c in corners], outward=(0, 1, 0),
                             island="floor", attrs=[(c[0], c[2]) for c in corners], mirrored=side < 0)
        return mesh
    model.mesh("jaw").faces += scoop(range(5), range(4)).faces

    # Lobes of skin and barbels, cut out by the alpha of the texture.
    feet = np.array([foot for foot, _ in LOBES])
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(feet, axis=0), axis=1))]) * LENGTH
    deep = max(np.linalg.norm(np.subtract(a, b)) for a, b in LOBES) * LENGTH
    for i in range(len(LOBES) - 1):
        corners = [(i, 0), (i + 1, 0), (i + 1, 1), (i, 1)]
        for side in (1, -1):
            head.add([at(*LOBES[a][b]) * (side, 1, 1) for a, b in corners], [np.array([along[a], deep * b]) * DENSITY for a, b in corners], outward=(side, 0.6, -0.2), island="lobes",
                     attrs=[(feet[a][2], b) for a, b in corners], mirrored=side < 0)
    half = unit((0.93, 0.0, 0.36)) * BARBEL_WIDE * LENGTH / 2
    long = (BARBEL[0][1] - BARBEL[-1][1]) * LENGTH
    for a, b in ((0, 1), (1, 2)):
        points = [at(*BARBEL[a]) - half, at(*BARBEL[a]) + half, at(*BARBEL[b]) + half, at(*BARBEL[b]) - half]
        share = [(BARBEL[0][1] - BARBEL[i][1]) * LENGTH / long for i in (a, a, b, b)]
        for side in (1, -1):
            for mesh, borrowed in ((head, side < 0), (cap, True)):
                mesh.add([p * (side, 1, 1) for p in points], [np.array([u * BARBEL_WIDE * LENGTH, v * long]) * 32 for u, v in zip((0, 1, 1, 0), share)], outward=(0.3 * side, 0.2, -1), island="barbel",
                         attrs=list(zip((0, 1, 1, 0), share)), mirrored=borrowed)

    # Eyes: low domes that look up and outwards.
    ex, ed = EYE["at"]
    surface = lambda x, d: at(x, skin_height(x, d), d)
    _, normal, _, _ = frame_of([surface(ex - 0.008, ed), surface(ex + 0.012, ed - 0.006), surface(ex + 0.012, ed + 0.006)])
    normal = normal if normal[1] > 0 else -normal
    normal = unit(normal + (0.45, 0, -0.15))
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    reach = np.array([EYE["long"], EYE["high"]]) * EYE_RIM

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return surface(ex, ed) + a * back + b * up + height * normal, np.array([a, -b]) * EYE_DENSITY, (a, b)
    angles = np.radians(np.arange(6) * 60 + 30)
    outer, inner = [eye_point(1.0, a, -0.045) for a in angles], [eye_point(0.74, a, 0.050) for a in angles]
    faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)] + [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
    for side in (1, -1):
        for face in faces:
            head.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)
        flat = [eye_point(1.0, a, 0.040) for a in np.radians([45, 135, 225, 315])]
        cap.add([p * (side, 1, 1) for p, _, _ in flat], [uv for _, uv, _ in flat], outward=normal * (side, 1, 1), island="eye", mirrored=True)

    # Fins.
    for part, (bone, *_) in MEDIAN.items():
        add_median(model.mesh(bone), part)
    for side, sign in (("right", 1), ("left", -1)):
        for piece in ("", "_tip"):
            mesh = model.mesh(f"pectoral_{side}{piece}")
            WINGS["pectoral"].add_to(mesh, PECTORAL_TOP[piece], sign)
            WINGS["pectoral"].add_to(mesh, PECTORAL_UNDER[piece], sign, under=True)
        WINGS["pectoral"].add_flap(model.mesh(f"pectoral_{side}_tip"), sign)
        WINGS["pelvic"].add_to(model.mesh(f"pelvic_{side}"), PELVIC_TOP, sign)
        WINGS["pelvic"].add_to(model.mesh(f"pelvic_{side}"), PELVIC_UNDER, sign, under=True)

    # What is seen from afar: fewer rings and points, no sleeves, lobes or thickness of the upright fins.
    far = lambda name: model.far.setdefault(name, Mesh())
    kept = [STATIONS.index(d) for d in (0.0, 0.015, 0.062, 0.078, 0.133, 0.152, 0.270, 0.410, 0.500, 0.635, 0.755, 0.885, 0.950)]
    for i, j in zip(kept, kept[1:]):
        points = (0, 3, 5, 6) if STATIONS[i] < 0.07 else (0, 3, 5, 7) if STATIONS[i] < 0.15 or STATIONS[i] >= 0.41 else (0, 2, 4, 7)
        skin(far(owner(i)), i, j, points, far=True)
    far("head").faces += cap.faces
    far("jaw").faces += scoop((0, 2, 4), (0, 2, 3), True).faces
    for part, (bone, *_) in MEDIAN.items():
        add_median(far(bone), part, far=True)
    for side, sign in (("right", 1), ("left", -1)):
        for piece in ("", "_tip"):
            WINGS["pectoral"].add_to(far(f"pectoral_{side}{piece}"), PECTORAL_FAR[piece], sign, far=True)
            WINGS["pectoral"].add_to(far(f"pectoral_{side}{piece}"), PECTORAL_FAR_UNDER[piece], sign, under=True, far=True)
        WINGS["pelvic"].add_to(far(f"pelvic_{side}"), PELVIC_FAR, sign, far=True)
        WINGS["pelvic"].add_to(far(f"pelvic_{side}"), PELVIC_FAR_UNDER, sign, under=True, far=True)

    # Until here every part has its own corner of the texture at (0, 0); now each finds its place.
    places = pack(model.faces())
    for face in [*model.faces(), *(f for mesh in model.far.values() for f in mesh.faces)]:
        face.uvs = [(u + places[face.island][0], v + places[face.island][1]) for u, v in face.uvs]
    return model


def pack(faces):
    """Where each part goes on the texture: the largest first, each at the highest spot with room for its outline."""
    taken, places, shapes = np.zeros((HEIGHT, WIDTH), bool), {}, {}
    for island in sorted({face.island for face in faces}):
        uvs = [np.asarray(face.uvs) for face in faces if face.island == island]
        every = np.concatenate(uvs)
        shift = 2 - np.floor(every.min(axis=0))
        w, h = (np.ceil(every.max(axis=0)) + shift + 2).astype(int)
        mask = np.zeros((h, w), bool)
        for uv in uvs:
            for corners in fan(len(uv)):
                hit = triangle(uv[list(corners)] + shift, w, h)
                if hit is not None:
                    mask[hit[0], hit[1]] = True
        mask = paintkit.grow(mask, 1)
        shapes[island] = (shift, mask[:, mask.any(axis=0)], int(np.argmax(mask.any(axis=0))))
    for island, (shift, mask, left) in sorted(shapes.items(), key=lambda item: (-item[1][1].size, item[0])):
        h, w = mask.shape
        first, last = mask.argmax(axis=0), h - mask[::-1].argmax(axis=0)
        above = np.concatenate([np.zeros((1, WIDTH), int), np.cumsum(taken, axis=0)])
        columns = np.arange(WIDTH - w + 1)[:, None] + np.arange(w)
        for y in range(HEIGHT - h + 1):
            free = (above[y + last, columns] == above[y + first, columns]).all(axis=1)
            if free.any():
                x = int(np.argmax(free))
                break
        else:
            raise ValueError(f"no room for {island}")
        rows = np.arange(h)[:, None]
        taken[y:y + h, x:x + w] |= (rows >= first) & (rows < last)
        places[island] = shift + (x - left, y)
    return places


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it. Skin and paired fins
# share one pattern, laid over the animal as seen from above, so that nothing breaks off where they meet.

GROUND, SAND, UMBER = (152, 134, 107), (174, 157, 128), (130, 107, 82)
DARK, DOT, PALE = (88, 72, 55), (72, 59, 46), (200, 185, 154)
WHITE, BELLY = (238, 234, 220), (230, 224, 208)
# Vague dark blotches: x, d, half length, half breadth, all in shares of the length, and strength.
BLOTCHES = [(0.052, 0.190, 0.022, 0.016, 0.8), (0.040, 0.262, 0.026, 0.017, 0.9), (0.068, 0.318, 0.022, 0.018, 0.9), (0.030, 0.372, 0.022, 0.015, 0.8), (0.066, 0.425, 0.022, 0.016, 0.8),
            (0.030, 0.470, 0.024, 0.014, 0.8), (0.028, 0.560, 0.020, 0.012, 0.7), (0.160, 0.232, 0.018, 0.018, 0.7), (0.128, 0.268, 0.019, 0.016, 0.7), (0.118, 0.345, 0.018, 0.017, 0.8),
            (0.104, 0.470, 0.021, 0.016, 0.8), (0.126, 0.512, 0.016, 0.014, 0.8), (0.078, 0.540, 0.018, 0.013, 0.7), (0.026, 0.120, 0.018, 0.012, 0.6), (0.084, 0.112, 0.014, 0.013, 0.6), (0.020, 0.040, 0.016, 0.013, 0.4),
            (0.012, 0.668, 0.018, 0.014, 0.7), (0.012, 0.742, 0.016, 0.012, 0.7), (0.010, 0.845, 0.018, 0.012, 0.7)]
# The net of pale lines of the young, of which an adult keeps a trace.
NET = [[(0.0, 0.098), (0.030, 0.105), (0.060, 0.128), (0.078, 0.160)], [(0.060, 0.128), (0.052, 0.215), (0.058, 0.290), (0.050, 0.350), (0.052, 0.440), (0.036, 0.540), (0.020, 0.640)],
       [(0.0, 0.228), (0.052, 0.215)], [(0.0, 0.335), (0.050, 0.350), (0.095, 0.335)], [(0.052, 0.440), (0.095, 0.425)]]


def dots(a, b, seed, cell, radius, chance):
    """Small round spots, one at the most in every cell of a grid: how much of each texel they cover."""
    ix, iy = np.floor(a / cell), np.floor(b / cell)
    lot = lambda n: paintkit.cell_random(ix, iy, seed + n)
    size = radius * (0.75 + 0.5 * lot(3))
    away = np.hypot(a / cell - ix - 0.30 - 0.40 * lot(1), b / cell - iy - 0.30 - 0.40 * lot(2)) * cell
    return step(size + 0.030, size - 0.015, away) * (np.broadcast_to(lot(4), np.shape(a)) < chance)


def hide(x, d, r=None):
    """The upper side: clouded, finely speckled, with dark dots gathered on vague blotches. `r` is the way round the flank
    instead of the distance from the midline, for the small things that would smear on a steep side."""
    r = x if r is None else r
    a, b, u, v = d * LENGTH, r * LENGTH, d * LENGTH, x * LENGTH
    colour = np.broadcast_to(np.array(GROUND, float), (*np.shape(a), 3))
    colour = mix(colour, SAND, 0.65 * step(0.45, 0.75, noise(u * 0.55 + 3, v * 0.55 + 5, 11)))
    colour = mix(colour, UMBER, 0.55 * step(0.50, 0.80, noise(u * 0.60 + 40, v * 0.60 + 9, 12)))
    ragged = 0.75 * (noise(u * 1.5, v * 1.5, 13) - 0.5) + 0.35 * (noise(u * 4, v * 4, 14) - 0.5)
    blotch = np.zeros(np.shape(a))
    for cx, cd, long, broad, strength in BLOTCHES:
        blotch = np.maximum(blotch, strength * step(1.25, 0.45, np.hypot((d - cd) / long, (x - cx) / broad) + ragged))
    colour = mix(colour, DARK, 0.62 * blotch)
    for line in NET:
        away, _ = paintkit.polyline_distance(x, d, line)
        colour = mix(colour, PALE, 0.26 * step(0.0050, 0.0015, away + 0.004 * (noise(u * 2, v * 2, 15) - 0.4)) * step(0.35, 0.6, noise(u * 1.1, v * 1.1, 16)))
    # The fine speckle: weak, and in grains wider than a texel, or it would shimmer. Two layers turned against each
    # other, because one alone shows the grid it is made on.
    turned = lambda way: (a * np.cos(way) + b * np.sin(way) + 50, b * np.cos(way) - a * np.sin(way) + 50)
    (p, q), (s, t) = turned(0.5), turned(1.25)
    grain = (noise(p * 8, q * 8, 17) + noise(s * 9.5, t * 9.5, 18)) / 2
    grain = 0.48 + (grain - 0.48) * (0.45 + 0.55 * step(0.0, 0.022, x))  # calmer at the midline, where its mirror image begins
    colour = mix(colour, DARK, (0.34 + 0.12 * blotch) * step(0.52, 0.68, grain))
    colour = mix(colour, PALE, 0.32 * step(0.44, 0.28, grain))
    colour = mix(colour, DOT, (0.30 + 0.30 * blotch) * dots(p, q, 21, 0.40, 0.050, 0.55))
    colour = mix(colour, DOT, (0.42 + 0.22 * blotch) * dots(s, t, 26, 0.90, 0.078, 0.55))
    return mix(colour, PALE, 0.50 * dots(p + 3, t + 11, 31, 0.95, 0.050, 0.55) * (1 - 0.6 * blotch))


def white_side(a, b, seed):
    return np.array(BELLY, float) * (0.965 + 0.06 * noise(a * 1.2, b * 1.2, seed))[..., None]


def paint_skin(attrs):
    x, y, d, k, r = (attrs[..., i] for i in range(5))
    r = r / LENGTH
    colour = hide(x, d, r)
    # Form: full shoulders, a shallow furrow along the spine between the muscles of the back.
    colour *= np.interp(k, [0, 1, 2, 3, 4, 5, 6], [0.96, 1.02, 1.05, 1.04, 1.0, 0.98, 1.0])[..., None]
    trunk = step(0.13, 0.18, d) * step(0.62, 0.52, d)
    colour *= (1 - 0.10 * trunk * step(0.010, 0.002, x))[..., None]
    # The flat edge below the flank is white; on the tail it shows as a pale keel, on the head speckles run out in it.
    border = np.interp(d, [0, 0.02, 0.07, 0.135, 0.16, 0.50, 0.62, 0.90, 0.95], [5.0, 4.95, 4.75, 4.75, 5.2, 5.2, 4.55, 4.6, 5.8])
    pale = step(-0.30, 0.28, k - border + 0.55 * (noise(d * LENGTH * 5, r * LENGTH * 5, 35) - 0.5))
    colour = mix(colour, WHITE, 0.94 * pale)
    # Head: a hollow between the eyes, low brows.
    head = step(0.125, 0.09, d)
    colour *= (1 - 0.10 * step(1.0, 0.3, np.hypot((d - 0.066) / 0.022, x / 0.024)))[..., None]
    brow = np.hypot((d - EYE["at"][1]) / 0.020, (x - EYE["at"][0]) / 0.017)
    colour = mix(colour, SAND, 0.38 * step(1.0, 0.6, brow))
    # The spiracle behind the eye: a long crescent, wider than the eye, its front flap white.
    p, q = (d - SPIRACLE[1]) * LENGTH, (x - SPIRACLE[0]) * LENGTH
    p, q = p * 0.88 + q * 0.47, q * 0.88 - p * 0.47  # across the head, its outer end further forward
    bow = p + 0.55 * q * q
    inside = np.abs(q) < 0.27
    colour = mix(colour, UMBER, 0.45 * step(1.7, 1.1, np.hypot(q / 0.30, bow / 0.13)))
    colour = np.where((inside & (np.abs(bow + 0.035) < 0.045))[..., None], (222, 212, 188), colour)
    colour = np.where((inside & (np.abs(bow - 0.045) < 0.036))[..., None], (56, 45, 38), colour)
    # Behind the head the gill slits lie hidden in a crease that runs up from the notch at the neck.
    crease, along = paintkit.polyline_distance(x, d, [(0.121, 0.134), (0.106, 0.146), (0.090, 0.158), (0.074, 0.174)])
    colour = mix(colour, (52, 42, 34), 0.85 * step(0.0034, 0.0014, crease) * step(1.0, 0.65, along) * step(5.3, 5.0, k))
    colour = mix(colour, PALE, 0.35 * step(0.0024, 0.0010, np.abs(crease - 0.0045)) * step(0.9, 0.5, along) * (d < 0.166 - 0.75 * (x - 0.085)))
    # The upper lip.
    front = step(0.075, 0.062, d)
    colour = mix(colour, (206, 186, 156), 0.55 * front * step(4.4, 5.0, k))
    # Soft shadow at the foot of the dorsal fins.
    foot = ((d > 0.648) & (d < 0.700)) | ((d > 0.770) & (d < 0.820))
    return colour * (1 - 0.14 * foot * step(0.014, 0.006, r))[..., None]


def paint_belly(attrs):
    """White; in front of the hinge of the jaw it is the roof of the mouth, with a band of small teeth."""
    x, y, d = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    colour = white_side(d * LENGTH, x * LENGTH, 41)
    colour = mix(colour, (196, 180, 152), 0.35 * step(0.60, 0.85, noise(d * LENGTH * 0.7, x * LENGTH * 0.7, 42)))
    roof = mix(np.broadcast_to(np.array((208, 164, 150), float), colour.shape), (66, 38, 38), step(0.015, 0.060, d))
    colour = np.where((d < 0.0640)[..., None], roof, colour)
    return np.where(((d >= 0.0640) & (d < 0.079) & (y > 0.017) & (x < 0.080))[..., None], (74, 46, 42), colour)


def paint_snout(attrs):
    """The blunt front of the head: the upper lip bulges in the middle below an arched fold."""
    x, y = attrs[..., 0], attrs[..., 1]
    colour = hide(x + 0.3, y + 0.02)
    arch = 0.0465 - 0.0065 * (x / 0.027) ** 2
    colour = mix(colour, (198, 178, 148), 0.60 * (y < arch))
    return mix(colour, (84, 66, 52), 0.65 * step(0.0014, 0.0006, np.abs(y - arch)))


def paint_jaw(attrs):
    x, y, d, row = (attrs[..., i] for i in range(4))
    a, b = d * LENGTH, x * LENGTH
    colour = white_side(a, b, 45)
    colour = mix(colour, (170, 142, 116), 0.50 * step(1.3, 0.4, row) * step(0.42, 0.68, noise(b * 2.2, row * 2.0 + a, 46)))
    colour = mix(colour, (222, 190, 172), 0.55 * step(0.9, 0.3, row))
    colour = mix(colour, (104, 72, 62), 0.75 * step(0.16, 0.03, row))
    return colour * (1 - 0.12 * step(0.35, 0.1, np.abs(row - 1.0)))[..., None]


def paint_floor(attrs):
    x, d = attrs[..., 0], attrs[..., 1]
    lip = np.interp(x, [0, 0.026, 0.048, 0.068, 0.085], [0.0015, 0.0035, 0.011, 0.028, 0.060])
    colour = mix(np.broadcast_to(np.array((212, 168, 154), float), (*x.shape, 3)), (60, 36, 36), step(0.028, 0.076, d))
    teeth = (d - lip < 0.012) & (d - lip > 0.002) & (noise(d * LENGTH * 9, x * LENGTH * 9, 47) > 0.42)
    return np.where(teeth[..., None], (240, 234, 214), colour)


def paint_eye(attrs):
    """A small dark eye with a blue-grey shine, in a ring of folded skin."""
    a, b = attrs[..., 0], attrs[..., 1]
    rim = np.hypot(a / EYE["long"], b / EYE["high"])
    colour = np.broadcast_to(np.array((22, 24, 26), float), (*a.shape, 3))
    colour = mix(colour, (96, 112, 112), 0.8 * step(0.45, 0.70, rim))
    colour = np.where((rim > 0.86)[..., None], (50, 40, 32), colour)
    lid = mix(np.broadcast_to(np.array(PALE, float), colour.shape), GROUND, step(1.12, 1.4, rim))
    colour = np.where((rim > 1.06)[..., None], lid, colour)
    return np.where((np.hypot(a + 0.045, b - 0.040) < 0.022)[..., None], (206, 220, 220), colour)


def paint_wing(name, attrs):
    x, d = attrs[..., 0], attrs[..., 1]
    points = PECTORAL if name.startswith("pectoral") else PELVIC
    rim = (PECTORAL_RIM if name.startswith("pectoral") else PELVIC_RIM).split()
    lead = rim[rim.index("L"):rim.index("T3") + 1] if name.startswith("pectoral") else ["p1", "p2", "p3"]
    edge, _ = paintkit.polyline_distance(x, d, [points[n][:2] for n in rim])
    front, _ = paintkit.polyline_distance(x, d, [points[n][:2] for n in lead])
    if name.endswith("_under"):
        colour = white_side(d * LENGTH, x * LENGTH, 41)
        return mix(colour, (176, 156, 126), 0.45 * step(0.014, 0.004, edge))
    colour = hide(x, d)
    # Folds fan out from the shoulder to the hind edge: dark hollows between pale strands of muscle.
    if name == "pectoral":
        for start, end, broad, deep in (((0.128, 0.262), (0.262, 0.318), 0.0110, 0.30), ((0.122, 0.300), (0.215, 0.348), 0.0085, 0.22)):
            away, along = paintkit.polyline_distance(x, d, [start, end])
            fade = step(0.0, 0.25, along) * step(1.0, 0.8, along)
            colour = mix(colour, DARK, deep * step(broad, broad * 0.25, away) * fade)
        away, along = paintkit.polyline_distance(x, d, [(0.130, 0.285), (0.250, 0.330)])
        colour = mix(colour, PALE, 0.22 * step(0.0075, 0.002, away) * step(0.05, 0.3, along))
        colour = mix(colour, (52, 42, 34), 0.45 * step(0.0045, 0.0015, paintkit.segment_distance(x, d, (0.099, 0.172), (0.127, 0.148))[0]) * (x < 0.118))
    # The front edge is thick and white, the hind edge thin with a narrow pale hem.
    colour = mix(colour, SAND, 0.35 * step(0.016, 0.006, edge))
    colour = mix(colour, WHITE, 0.90 * step(0.0062, 0.0036, front))
    return mix(colour, PALE, 0.45 * step(0.0045, 0.0025, edge) * (front > 0.006))


def paint_median(name, attrs):
    """Dorsal and tail fins: dark along the front edge, pale and without speckles towards the rear."""
    d, y = attrs[..., 0], attrs[..., 1]
    points = MEDIAN[name][2]
    line = lambda names: paintkit.polyline_distance(d, y, [points[n][:2] for n in names])[0]
    colour = hide(y + 0.4, d)
    if name == "caudal":
        axis = line(["A0", "A1", "A2"])
        front = np.minimum(line(["U0", "U1", "U2", "U3"]), line(["L0", "L1", "L2", "L3"]))
        rear = line(["U3", "U4", "U5", "U6", "L6", "L5", "L4"])
        colour = mix(colour, (200, 178, 138), 0.70 * step(0.010, 0.030, axis))
        colour = mix(colour, DARK, 0.55 * step(0.020, 0.004, front) * step(0.003, 0.010, axis))
        colour = mix(colour, (222, 208, 176), 0.80 * step(0.011, 0.003, rear))
    else:
        front, rear = line(["F", "E1", "E2", "E3"]), line(["E3", "E4", "E5", "E6", "E7"])
        share = front / np.maximum(front + rear, 1e-6)
        colour = mix(colour, (212, 194, 158), 0.88 * step(0.30, 0.62, share))
        colour = mix(colour, (74, 60, 46), 0.80 * step(0.44, 0.16, share))
        colour = mix(colour, (226, 214, 186), 0.85 * step(0.0085, 0.0030, rear))
    return colour * 1.2  # upright sheets get little light in the game


def paint_lobes(attrs):
    """White flaps of skin: a pointed one beside the corner of the mouth, a long low one before the neck."""
    d, v = attrs[..., 0], attrs[..., 1]
    depth = np.interp(d, [0.034, 0.046, 0.055, 0.062, 0.067, 0.076, 0.086, 0.096, 0.106, 0.116, 0.124], [0.20, 0.42, 0.55, 0.96, 0.96, 0.48, 0.45, 0.72, 0.80, 0.62, 0.40])
    colour = mix(np.broadcast_to(np.array((206, 190, 160), float), (*d.shape, 3)), WHITE, step(0.1, 0.4, v))
    return colour, v < depth


def paint_barbel(attrs):
    """The flap of the nostril ends in two barbels, the outer one longer and bent."""
    u, v = attrs[..., 0], attrs[..., 1]
    alpha = (v < 0.44) & (np.abs(u - 0.50) < np.interp(v, [0, 0.15, 0.44], [0.16, 0.30, 0.40]))
    outer = 0.76 + 0.15 * np.sin(np.clip(v - 0.35, 0, 1) * 3.0)
    alpha |= (v > 0.3) & (v < 0.98) & (np.abs(u - outer) < np.interp(v, [0.3, 0.98], [0.15, 0.08]))
    alpha |= (v > 0.3) & (v < 0.82) & (np.abs(u - 0.24 + 0.16 * (v - 0.3)) < np.interp(v, [0.3, 0.82], [0.14, 0.075]))
    colour = paintkit.ramp(v, [0, 0.35, 1], [(168, 146, 114), (212, 196, 164), (240, 234, 214)])
    hole = np.hypot((u - 0.50) / 0.13, (v - 0.17) / 0.075) < 1
    return np.where(hole[..., None], (62, 44, 38), colour), alpha


PAINTERS = {"skin": paint_skin, "skin_back": paint_skin, "belly": paint_belly, "snout": paint_snout, "jaw": paint_jaw, "floor": paint_floor, "eye": paint_eye}


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    painters = dict(PAINTERS)
    painters |= {name: lambda attrs, n=name: paint_wing(n, attrs) for name in ("pectoral", "pelvic", "pectoral_under", "pelvic_under")}
    painters |= {name: lambda attrs, n=name: paint_median(n, attrs) for name in MEDIAN}
    for island, painter in painters.items():
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for island, painter in (("lobes", paint_lobes), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        sheet, solid = painter(attrs)
        colour[mask], alpha[mask] = sheet[mask], solid[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

ENDS = (0.0, *JOINTS[1:], 1.0)
BOTH = (("right", 1), ("left", -1))
SUNK = 0.0965 * LENGTH  # how deep it lies in the sand


def undulate(clip, amplitude, wave):
    """A wave travels down the tail: each bone lies along the chord of the bent midline between its joints. The broad front, head and
    body in one, hardly swings. `amplitude` gives the swing at places along the length, in shares of it, `wave` the wavelength."""
    def swing(d, phase):
        return np.interp(d, *amplitude) * np.sin(2 * np.pi * (phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        return -np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(CHAIN[1:]):
        clip.rotate(bone, lambda phase, i=index: (0, heading(i, phase) - (heading(i - 1, phase) if i else 0), 0))
    share = 0.460 / JOINTS[1]  # the body turns about this place between its ends; animated positions count X the other way round
    clip.track("root", "position", lambda phase: (-LENGTH * (swing(0.0, phase) * (1 - share) + swing(JOINTS[1], phase) * share), 0.35, 0))


def ripple(clip, root, tip, lift=0.0, cycles=1):
    """The wings lie level; a slight wave runs outwards over them and on to the pelvic fins."""
    for side, sign in BOTH:
        clip.rotate(f"pectoral_{side}", lambda p, s=sign: (0, 0, s * (lift + root * animkit.sine(p, cycles))))
        clip.rotate(f"pectoral_{side}_tip", lambda p, s=sign: (0, 0, s * (lift + tip * animkit.sine(p, cycles, 75))))
        clip.rotate(f"pelvic_{side}", lambda p, s=sign: (0, 0, s * (lift + root * animkit.sine(p, cycles, 120))))


def animations():
    clips = {}

    # Flat on the ground. Water enters through the spiracles: the throat sinks and rises, the back hardly.
    idle = animkit.Clip(5.0, 50)
    breath = lambda p: 0.5 - 0.5 * np.cos(4 * np.pi * p)
    stir = lambda p, start, end: np.sin(np.pi * np.clip((p - start) / (end - start), 0, 1)) ** 2
    idle.hold("rear", "rotation", (0, 5, 0))
    idle.hold("tail", "rotation", (0, 7, 0))
    idle.rotate("tail_2", lambda p: (0, 7 + 2 * stir(p, 0.50, 0.85), 0))
    idle.rotate("caudal_fin", lambda p: (0, 6 + 5 * stir(p, 0.55, 0.92), 0))
    idle.track("body", "scale", lambda p: (1, 1 + 0.018 * breath(p), 1))
    idle.rotate("jaw", lambda p: (1.6 * breath(p), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(1.5, 30)
    undulate(swim, ([0, 0.25, 0.50, 0.635, 0.755, 0.885, 1.0], [0.010, 0.004, 0.012, 0.040, 0.066, 0.096, 0.125]), 1.0)
    ripple(swim, 2.5, 6.0, lift=2.0)
    clips["swim"] = swim

    # Fleeing: three beats a second, the wings swept back a little and pressed down.
    dart = animkit.Clip(0.34, 14)
    undulate(dart, ([0, 0.25, 0.50, 0.635, 0.755, 0.885, 1.0], [0.014, 0.006, 0.018, 0.056, 0.088, 0.122, 0.155]), 1.05)
    for side, sign in BOTH:
        dart.rotate(f"pectoral_{side}", lambda p, s=sign: (0, s * 4, s * (-3 + 2 * animkit.sine(p, 1))))
        dart.rotate(f"pectoral_{side}_tip", lambda p, s=sign: (0, 0, s * (-7 + 4 * animkit.sine(p, 1, 75))))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 6, -sign * 3))
    clips["dart"] = dart

    # Out of the water it stays on its belly: head and tail are thrown up to one side, then to the other, then it lies and gasps.
    flop = animkit.Clip(1.8, 36)

    def beat(phase):
        return np.sin(np.pi * ((phase * 3) % 1.0)) ** 1.5 * (phase < 2 / 3)
    swing = lambda phase: beat(phase) * (1 if phase < 1 / 3 else -1)
    flop.rotate("body", lambda p: (-4 * beat(p), -6 * swing(p), 6 * swing(p)))
    flop.rotate("head", lambda p: (-12 * beat(p), 0, 0))
    for bone, up, turn in (("rear", 9, 14), ("tail", 8, 17), ("tail_2", 6, 18), ("caudal_fin", 4, 18)):
        flop.rotate(bone, lambda p, u=up, t=turn: (u * beat(p), t * swing(p), 0))
    flop.track("root", "position", lambda p: (0, 0.65 * beat(p), 0))
    flop.rotate("jaw", lambda p: (1 + 9 * beat(p) + 5 * max(0.0, animkit.sine(p, 3)) * (p >= 2 / 3), 0, 0))
    for side, sign in BOTH:
        flop.rotate(f"pectoral_{side}", lambda p, s=sign: (0, 0, s * 9 * beat(p)))
        flop.rotate(f"pectoral_{side}_tip", lambda p, s=sign: (0, 0, s * 15 * beat(p)))
        flop.rotate(f"pelvic_{side}", lambda p, s=sign: (0, 0, s * 9 * beat(p)))
    clips["flop"] = flop

    # The strike: head and neck snap up, the jaw stays low and is thrust out. The game blends this pose over the others.
    gape = animkit.Clip(1.0, 4)
    gape.hold("body", "rotation", (-7, 0, 0))
    gape.hold("rear", "rotation", (7, 0, 0))
    gape.hold("head", "rotation", (-25, 0, 0))
    gape.hold("jaw", "rotation", (42, 0, 0))
    gape.hold("jaw", "position", (0, 0, -0.35))
    for side, sign in BOTH:
        gape.hold(f"pectoral_{side}", "rotation", (4, 0, -sign * 2))
        gape.hold(f"pelvic_{side}", "rotation", (7, 0, 0))
        gape.hold(f"pectoral_{side}_tip", "rotation", (0, 0, -sign * 4))
    clips["gape"] = gape

    # By day in the sand, whose surface is at y = 0: eyes, spiracles, a low dome of the back and the tips of the dorsal fins look out.
    buried = animkit.Clip(5.0, 50)
    buried.track("root", "position", lambda p: (0, -SUNK + 0.012 * breath(p), 0))
    # The front is tilted up, or the back would lie bare before the low eyes came out.
    buried.hold("body", "rotation", (-3, 0, 0))
    buried.hold("head", "rotation", (-4, 0, 0))
    buried.hold("rear", "rotation", (3.5, 3, 0))
    buried.hold("tail", "rotation", (0, 4, 0))
    buried.hold("tail_2", "rotation", (-1.5, 4, 0))
    buried.hold("caudal_fin", "rotation", (-26, 4, 0))
    buried.rotate("jaw", lambda p: (0.8 * breath(p), 0, 0))
    clips["buried"] = buried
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
    for face in [*model.faces(), *(f for mesh in model.far.values() for f in mesh.faces)]:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    shark = build()
    points = np.array([p for bone in shark.bones.values() for face in bone.mesh.faces for p in face.points])
    print(f"{len(shark.faces())} faces, {shark.far_faces()} from afar, from {points.min(axis=0).round(3)} to {points.max(axis=0).round(3)}")
    if not args.layout:
        check_layout(shark)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(2.5, 1.2, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark)))
