"""Goblin shark (Mitsukurina owstoni): model, texture and animations.

    python tools/species/goblin_shark.py            writes the three asset files
    python tools/species/goblin_shark.py --layout   writes a texture that shows the layout instead

An animal of 300 cm total length at real size: 16 units to the block, so 48 units from the tip of the snout to
that of the tail. Proportions are shares of that length, `d` behind the tip of the snout and `y` above the
ground. They were measured on a photograph of a whole preserved animal from the side, straightened, with the shorter
snout of a grown one; heads and colours follow fresh animals.

The jaws lie drawn back in the outline of the head, as in life. For the strike they shoot out: the bone `upper_jaw`
is a sleeve of gum and skin, of which only the teeth show until then and which still reaches into the head afterwards; the
lower jaw hangs on `jaw`, moves along and turns.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "goblin_shark"
WIDTH, HEIGHT = 512, 512
DENSITY = 16  # texels per unit
EYE_DENSITY = 26
LENGTH = 48.0


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0950, 0.0900, 0.0070),
    (0.007, 0.0985, 0.0865, 0.0135),
    (0.024, 0.1015, 0.0840, 0.0185),
    (0.050, 0.1045, 0.0812, 0.0218),
    (0.077, 0.1080, 0.0780, 0.0245),
    (0.113, 0.1135, 0.0500, 0.0300),
    (0.127, 0.1160, 0.0262, 0.0340),
    (0.145, 0.1195, 0.0195, 0.0378),
    (0.175, 0.1250, 0.0140, 0.0420),
    (0.210, 0.1300, 0.0100, 0.0452),
    (0.255, 0.1345, 0.0065, 0.0480),
    (0.310, 0.1368, 0.0042, 0.0500),
    (0.370, 0.1362, 0.0042, 0.0488),
    (0.430, 0.1328, 0.0070, 0.0452),
    (0.490, 0.1275, 0.0135, 0.0402),
    (0.550, 0.1212, 0.0225, 0.0342),
    (0.610, 0.1150, 0.0325, 0.0280),
    (0.665, 0.1098, 0.0425, 0.0222),
    (0.710, 0.1072, 0.0510, 0.0170),
    (0.752, 0.1090, 0.0590, 0.0122),
    (0.800, 0.1155, 0.0735, 0.0084),
    (0.860, 0.1258, 0.0930, 0.0052),
    (0.955, 0.1440, 0.1385, 0.0004),
])
JOINTS = (0.430, 0.550, 0.710, 0.860)  # body | rear | tail | tail fin | its hind half
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
SNOUT_SHAPE = [(0.42, 0.060), (0.76, 0.200), (0.96, 0.40), (1.00, 0.60), (0.86, 0.79), (0.60, 0.92), (0.30, 0.985)]  # a flat blade
BASE_SHAPE = [(0.40, 0.045), (0.73, 0.155), (0.94, 0.37), (1.00, 0.73), (0.82, 0.89), (0.55, 0.96), (0.27, 0.990)]
HEAD_SHAPE = [(0.38, 0.035), (0.70, 0.130), (0.92, 0.30), (1.00, 0.53), (0.94, 0.745), (0.74, 0.905), (0.40, 0.985)]
BODY_SHAPE = [(0.37, 0.035), (0.70, 0.140), (0.93, 0.32), (1.00, 0.54), (0.93, 0.745), (0.71, 0.905), (0.38, 0.985)]
REAR_SHAPE = [(0.38, 0.045), (0.71, 0.165), (0.93, 0.33), (1.00, 0.52), (0.91, 0.70), (0.68, 0.870), (0.36, 0.970)]
FIN_SHAPE = [(0.30, 0.080), (0.60, 0.220), (0.86, 0.37), (1.00, 0.52), (0.82, 0.67), (0.54, 0.82), (0.26, 0.940)]
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from the blade of the snout to head, trunk and tail."""
    stops = [0.050, 0.077, 0.113, 0.175, 0.310, 0.490, 0.610, 0.710, 0.800]
    shapes = np.array([SNOUT_SHAPE, BASE_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, REAR_SHAPE, REAR_SHAPE, FIN_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


STATIONS = np.array(OUTLINE.at)
FRONT, REAR, TAIL, TIP = (int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS)
# The mouth: the snout ends below at the ring BASE. The lips meet along the ring LIP and then back along the line of points
# CORNER to the ring HINGE; the skin below is the lower jaw. The eye lies above the line of points RIM.
BASE, LIP, HINGE, RIM, CORNER = 4, 5, 7, 4, 5
PLACED = {  # x, y, d of the points about the mouth, which form no plane section
    (LIP, 4): (0.0288, 0.0765, 0.1100), (LIP, 5): (0.0236, 0.0520, 0.1070), (LIP, 6): (0.0172, 0.0506, 0.0990), (LIP, 7): (0.0090, 0.0500, 0.0945), (LIP, 8): (0.0, 0.0498, 0.0930),
    (LIP + 1, 4): (0.0338, 0.0710, 0.1270), (LIP + 1, 5): (0.0308, 0.0492, 0.1240), (LIP + 1, 6): (0.0265, 0.0370, 0.1240), (LIP + 1, 7): (0.0150, 0.0290, 0.1240), (LIP + 1, 8): (0.0, 0.0270, 0.1240),
    (HINGE, 4): (0.0378, 0.0660, 0.1450), (HINGE, 5): (0.0362, 0.0455, 0.1410), (HINGE, 6): (0.0315, 0.0305, 0.1420), (HINGE, 7): (0.0180, 0.0215, 0.1440), (HINGE, 8): (0.0, 0.0195, 0.1450),
}


def section(i):
    """Half ring across the body at a station, in units."""
    d = STATIONS[i]
    ring = []
    for k, (fx, fy) in enumerate([(0.0, 0.0), *shape_at(d), (0.0, 1.0)]):
        x, y, at = PLACED.get((i, k), (fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), d))
        ring.append((x * LENGTH, y * LENGTH, z(at)))
    return np.array(ring)


# The texture advances with the way along the flank instead of with the length, so that nothing smears on the blunt tip.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH

EYE = dict(d=0.0985, y=0.0905, long=0.0050, high=0.0042)  # half axes
EYE_RIM = 1.30

LAYOUT = {"skin": (3, 3), "skin_back": (3, 172), "caudal": (3, 312), "pectoral": (250, 330), "pectoral_under": (330, 330), "pelvic": (410, 330),
          "pelvic_under": (410, 376), "dorsal_1": (250, 424), "dorsal_2": (330, 424), "anal": (410, 424), "eye": (474, 4), "gum": (3, 422), "mouth": (160, 440),
          "teeth": (250, 474)}


class Wedge:
    """A fin: a sheet with an outline of its own geometry, which may be thick in the middle of its base and
    run out sharp. Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, outline):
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

    def add_to(self, mesh, frame, corner, island, sides=(1, -1), mirror=False, borrowed=False, far=False, only=None):
        flip = np.array([-1.0 if mirror else 1.0, 1, 1])
        for index, side in enumerate(sides):
            for names in only or (self.far_faces if far else self.faces):
                mesh.add([self.place(n, frame, 0 if far else side) * flip for n in names], [self.uv(n, corner) for n in names], outward=frame[3] * side * flip,
                         island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names], mirrored=mirror or borrowed or index > 0)


def edge_points(points):
    return {f"E{i}": (*point, 0.0) for i, point in enumerate(points, 1)}


# The faces of the tail fin that move with its hind half, near and far; the line J1 J2 J3 is the joint.
CAUDAL = (["A0 E1 E2 J1", "A0 J1 J2", "A0 J2 A1", "A1 J2 J3 E10", "A1 E10 E11 E12", "A1 E12 A0"],
          ["J1 E3 E4 A2", "J1 A2 J2", "A2 E4 E5 E6", "A2 E6 E7", "J2 A2 E7 E8", "J2 E8 E9 J3"])
NOTCH = [(0.956, 0.1040), (0.9490, 0.1215)]
CAUDAL_FAR = (["A0 E1 J1 J2", "A0 J2 J3 E11", "A0 E11 E12"], ["J1 E4 E7 J2", "E4 E5 E6 E7", "J2 E7 E8 J3"])


def fins():
    sink = 0.010
    back = lambda d, h: (d, float(top(d)) - sink, h)
    over = lambda *points: [(d, float(top(d)) + height) for d, height in points]
    # low and rounded, the hind lobe free above the back
    dorsal_1 = {"F": back(0.340, 0.0), "M": back(0.378, 0.0050), "R": back(0.410, 0.0022),
                **edge_points(over((0.360, 0.0095), (0.379, 0.0205), (0.397, 0.0265), (0.413, 0.0262), (0.424, 0.0195), (0.4255, 0.0085), (0.419, 0.0015)))}
    dorsal_2 = {"F": back(0.569, 0.0), "M": back(0.601, 0.0040), "R": back(0.624, 0.0018),
                **edge_points(over((0.586, 0.0090), (0.602, 0.0185), (0.617, 0.0238), (0.631, 0.0236), (0.640, 0.0175), (0.641, 0.0080), (0.635, 0.0020)))}
    under = lambda *points: [(d, float(bot(d)) - depth) for d, depth in points]
    # long, low and deeper behind, reaching nearly to the tail fin
    anal = {"F": (0.578, float(bot(0.578)) + 0.008, 0.0), "M": (0.620, float(bot(0.620)) + 0.010, 0.0), "R": (0.668, float(bot(0.668)) + 0.010, 0.0),
            **edge_points(under((0.600, 0.0085), (0.622, 0.0195), (0.643, 0.0275), (0.663, 0.0305), (0.680, 0.0280), (0.692, 0.0195), (0.694, 0.0090), (0.684, 0.0020)))}
    middle = lambda d: (d, float(top(d) + bot(d)) / 2, 0.0)
    caudal = {"A0": middle(0.722), "A1": (0.790, 0.0790, 0.0), "J1": (0.860, 0.1292, 0.0), "J2": middle(0.860), "J3": (0.860, 0.0600, 0.0), "A2": (0.940, 0.1320, 0.0)}
    edge = [(0.735, 0.1070), (0.790, 0.1165), (0.925, 0.1420), (0.976, 0.1500), (0.993, 0.1470), (1.000, 0.1375), (0.990, 0.1245), (0.968, 0.1145),
            (0.915, 0.0880), (0.805, 0.0340), (0.768, 0.0205), (0.702, 0.0520)]
    caudal.update(edge_points(edge))
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.016, 0.004, 0.0024), "B1": (-0.016, -0.020, 0.0050), "B2": (-0.016, -0.046, 0.0020), "M": (0.044, -0.040, 0.0026),
                **edge_points([(0.028, -0.008), (0.056, -0.022), (0.075, -0.038), (0.083, -0.055), (0.079, -0.071), (0.064, -0.080), (0.036, -0.075), (0.011, -0.062), (0.002, -0.052)])}
    pelvic = {"B0": (-0.012, 0.002, 0.0), "B1": (-0.012, -0.030, 0.0), "B2": (-0.012, -0.058, 0.0),
              **edge_points([(0.017, -0.016), (0.034, -0.036), (0.041, -0.056), (0.037, -0.076), (0.021, -0.090), (0.007, -0.089), (0.001, -0.072)])}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 E2 M", "M E2 E3 E4", "M E4 E5 R", "R E5 E6 E7"], ["F E2 E4 R", "R E4 E6"], "F E1 E2 E3 E4 E5 E6 E7"),
        "dorsal_2": Wedge(dorsal_2, ["F E1 E2 M", "M E2 E3 E4", "M E4 E5 R", "R E5 E6 E7"], ["F E2 E4 R", "R E4 E6"], "F E1 E2 E3 E4 E5 E6 E7"),
        "anal": Wedge(anal, ["F E1 E2 M", "M E2 E3 E4", "M E4 E5 R", "R E5 E6", "R E6 E7 E8"], ["F E2 E4 R", "R E4 E6 E8"], "F E1 E2 E3 E4 E5 E6 E7 E8"),
        "caudal": Wedge(caudal, CAUDAL[0] + CAUDAL[1], CAUDAL_FAR[0] + CAUDAL_FAR[1], "E1 E2 J1 E3 E4 E5 E6 E7 E8 E9 J3 E10 E11 E12"),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "E1 E2 M", "M E2 E3 E4", "M E4 E5 E6", "M E6 E7", "M E7 E8 B2", "B1 M B2", "B2 E8 E9"], ["B0 E2 E4 E6", "B0 E6 E7 B2"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9"),
        "pelvic": Wedge(pelvic, ["B0 E1 E2 B1", "B1 E2 E3 E4", "B1 E4 E5 B2", "B2 E5 E6 E7"], ["B0 E2 E4 B2", "B2 E4 E6"], "B0 E1 E2 E3 E4 E5 E6 E7"),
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


PECTORAL = paired(0.250, 0.0425, 0.0340, 20.0, 5.0)
PELVIC = paired(0.442, 0.0245, 0.0215, 37.0, -7.0)


def eye_frame():
    """Centre of the right eye on its face of the head, that face's normal, and the directions along and up in it."""
    a, b = section(LIP - 1), section(LIP)
    centre, normal, _, _ = frame_of([a[RIM - 1], b[RIM - 1], b[RIM], a[RIM]])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    along = unit(np.array([0, 0.0, 1.0]) - normal * normal[2])
    up = np.cross(along, normal)
    return spot, normal, along, up if up[1] > 0 else -up


STRIKE = (0.0, -0.013, -0.090)  # how far the jaws shoot out: down and forwards, shares of the length
# The upper jaw, x, y, d: the middle line of its back and the edge beside it, and the hidden end of the sleeve, from the middle
# above round to the middle below. Struck out, that still lies inside the head behind the ring HINGE.
RIDGE = [(0.0, 0.0650, 0.1020), (0.0, 0.0775, 0.1240), (0.0, 0.0870, 0.1490)]
SHOULDER = [(0.0100, 0.0610, 0.0995), (0.0195, 0.0670, 0.1110), (0.0285, 0.0705, 0.1280), (0.0332, 0.0725, 0.1470)]
SLEEVE = [(0.0, 0.0975, 0.246), (0.0350, 0.0810, 0.246), (0.0340, 0.0610, 0.246), (0.0280, 0.0480, 0.246), (0.0160, 0.0385, 0.246), (0.0, 0.0365, 0.246)]


def lips(rings):
    """The line on which the jaws meet, from the middle in front to the corner."""
    return [rings[LIP][k] for k in range(POINTS - 1, CORNER - 1, -1)] + [rings[i][CORNER] for i in range(LIP + 1, HINGE + 1)]


def add_mouth(model, rings):
    """What the skin hides while the mouth is shut: roof and sleeve of the jaws, palate, throat and floor. And the teeth, which show."""
    upper, jaw = model.mesh("upper_jaw"), model.mesh("jaw")
    at = lambda x, y, d: np.array([x * LENGTH, y * LENGTH, z(d)])
    gx, gy = LAYOUT["gum"]
    hinge = rings[HINGE]
    line = lips(rings)
    lip = [p * (0.97, 1, 1) + (0, 0.0030 * LENGTH, 0.0025 * LENGTH) for p in line]
    ridge, shoulder = [at(*point) for point in RIDGE], [at(*point) for point in SHOULDER]
    front = [hinge[k] * (0.90, 1, 1) + (0, 0.007 * LENGTH, -0.010 * LENGTH) for k in (6, 7, 8)]
    near, end = [ridge[2], shoulder[3], lip[5], *front], [at(*point) for point in SLEEVE]
    arc = lambda points: np.concatenate([[0], np.cumsum([np.hypot(*(b - a)[:2]) for a, b in zip(points, points[1:])])])
    near_way, end_way = arc(near), arc(end)

    def gum(p, way):
        return gx + 0.5 + (p[2] - z(0.077)) * DENSITY, gy + 0.5 + way * DENSITY
    crown = {id(p): 0.0 for p in ridge}  # how far round from the middle of its back each point of the upper jaw lies
    for points, over in ((shoulder, 0.0), (lip, 0.9)):
        for p in points:
            crown[id(p)] = near_way[1] * p[0] / shoulder[3][0] + over
    for side in (1, -1):
        flip = np.array([side, 1, 1])

        def add(mesh, points, uvs, island, corner, outward, borrowed=False):
            mesh.add([p * flip for p in points], uvs, outward=np.asarray(outward, float) * flip, island=island, attrs=[(u - corner[0], v - corner[1]) for u, v in uvs], mirrored=borrowed or side < 0)
        (r0, r1, r2), (s0, s1, s2, s3) = ridge, shoulder
        for points in ([lip[0], lip[1], s0, r0], [lip[1], lip[2], s1, s0], [lip[2], lip[3], s1], [lip[3], lip[4], s2, s1], [lip[4], lip[5], s3, s2], [r0, s0, s1, r1], [r1, s1, s2], [r1, s2, s3, r2]):
            middle = np.mean(points, axis=0)
            add(upper, points, [gum(p, crown[id(p)]) for p in points], "gum", (gx, gy), middle - at(0, 0.050, 0.125))
        for k in range(5):
            points, ways = [near[k], end[k], end[k + 1], near[k + 1]], [near_way[k], end_way[k], end_way[k + 1], near_way[k + 1]]
            upper.add([p * flip for p in points], [gum(p, way) for p, way in zip(points, ways)], inside=(0, 0.055 * LENGTH, points[0][2] / 2 + points[1][2] / 2), island="gum",
                      attrs=[(u - gx, v - gy) for u, v in (gum(p, way) for p, way in zip(points, ways))], mirrored=side < 0)
        # Palate and floor are seen as from below and above, the floor beside the palate.
        for mesh, height, shift, facing in ((upper, 0.0085, 0, -1), (jaw, -0.0085, 34, 1)):
            mx, my = LAYOUT["mouth"][0] + shift, LAYOUT["mouth"][1]
            inner = [at(0, 0.050 + height, 0.108), at(0, 0.047 + height, 0.143)]
            for points in ([line[0], line[1], line[2], inner[0]], [inner[0], line[2], line[3], line[4]], [inner[0], line[4], line[5], inner[1]]):
                add(mesh, points, [(mx + 0.5 + p[0] * DENSITY, my + 0.5 + (p[2] - z(0.090)) * DENSITY) for p in points], "mouth", LAYOUT["mouth"], (0, facing, 0))
        mx, my = LAYOUT["mouth"]
        throat = [at(0, 0.062, 0.139), at(0.0300, 0.060, 0.139), at(0.0250, 0.034, 0.139), at(0, 0.027, 0.139)]
        add(upper, throat, [(mx + 1 + n, my + 40) for n in (0, 8, 8, 0)][:2] + [(mx + 9, my + 41), (mx + 1, my + 41)], "mouth", (mx, my), (0, 0, -1), borrowed=True)
        # Teeth stand outside the lips and cross those of the other jaw, so they show with the mouth shut.
        way = np.concatenate([[0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(line, line[1:])])])
        tx, ty = LAYOUT["teeth"]
        away = [unit([p[0], 0, (p[2] - z(0.128)) * 0.8]) for p in line]
        away[-1] = np.array([1.0, 0, 0])
        for mesh, root, tip, out_root, out_tip, row in ((upper, 0.10, -0.52, 0.03, (0.16, 0.16, 0.14, 0.12, 0.09, 0.05), 0), (jaw, -0.10, 0.50, 0.03, (0.36, 0.34, 0.26, 0.16, 0.12, 0.05), 12)):
            for a in range(len(line) - 1):
                spots = [(a, root, out_root, 0), (a + 1, root, out_root, 0), (a + 1, tip, out_tip[a + 1], 1), (a, tip, out_tip[a], 1)]
                points = [line[n] + away[n] * out + (0, rise, 0) for n, rise, out, _ in spots]
                uvs = [(tx + 0.5 + way[n] * DENSITY, ty + row + 10 * low) for n, _, _, low in spots]
                add(mesh, points, uvs, "teeth", (tx, ty), away[a])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.40)[1], 0))
    meshes = [model.bone("body", "root", middle_of(0.30))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin", "caudal_tip"), ("body", "rear", "tail", "caudal_fin"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    rings = [section(i) for i in range(len(STATIONS))]
    hinge = (0, rings[HINGE][CORNER, 1], rings[HINGE][CORNER, 2])
    jaw = [model.bone(name, "body", hinge) for name in ("upper_jaw", "jaw")][1]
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
    joints = (0, split, REAR + 1, TAIL + 1, TIP + 1)

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        if i == split - 1:
            continue
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        mesh = meshes[sum(i >= first for first in joints[1:])]
        if BASE <= i < HINGE and k >= RIM:
            mesh = jaw if i >= LIP and k >= CORNER else body
            inside = (0, 0.060 * LENGTH, z(0.128))
        skin(mesh, points, flat, attrs, side, inside)
    add_mouth(model, rings)

    for side in (1, -1):  # front of the snout
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 8)):
            body.add([rings[0][j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (0.6, 0) for j in corners], outward=(0, 0, -1), island="skin",
                     attrs=[(*rings[0][j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in zip(joints[1:4], meshes[1:4]):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * ring[WIDEST, 0]
        sleeve = Loft([(ring - centre) * (0.91, 0.965, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] + (DENSITY * reach, 0), loft.flat[index]]  # shows the skin behind it
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Eyes: small low domes.
    spot, normal, along, up = eye_frame()
    reach = np.array([EYE["long"], EYE["high"]]) * LENGTH * EYE_RIM
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a / LENGTH, b / LENGTH)
    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer, inner = [eye_point(1.0, a, -0.02) for a in angles], [eye_point(0.66, a, 0.10) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, split - 1), "rear": (split, joints[2]), "tail": (joints[2], joints[3]), "caudal_fin": (joints[3], joints[4]), "caudal_tip": (joints[4], len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.08)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw", "upper_jaw"), tolerance=0.0060)

    upright_frame = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin")):
        parts[name].add_to(model.mesh(bone), upright_frame, LAYOUT[name], name, sides=(1,) if name == "anal" else (1, -1))
        parts[name].add_to(model.far.setdefault(bone, Mesh()), upright_frame, LAYOUT[name], name, sides=(1,), borrowed=True, far=True)
    for bone, near, far in zip(("caudal_fin", "caudal_tip"), CAUDAL, CAUDAL_FAR):
        parts["caudal"].add_to(model.mesh(bone), upright_frame, LAYOUT["caudal"], "caudal", sides=(1,), only=[f.split() for f in near])
        parts["caudal"].add_to(model.far[bone], upright_frame, LAYOUT["caudal"], "caudal", sides=(1,), borrowed=True, far=True, only=[f.split() for f in far])
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        for side in ("right", "left"):
            bone, mirror = f"{name}_{side}", side == "left"
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[name], name, sides=(1,), mirror=mirror)
            if name == "pectoral":
                parts[name].add_to(model.mesh(bone), frame, LAYOUT[f"{name}_under"], f"{name}_under", sides=(-1,), mirror=mirror)
            parts[name].add_to(model.far.setdefault(bone, Mesh()), frame, LAYOUT[name], name, sides=(1,), mirror=mirror, borrowed=True, far=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.
# The skin is so thin that the blood shows through: pink over a pale grey, bluish where fins and gills are thin.

BACK_TO_BELLY = ([0.00, 0.10, 0.24, 0.40, 0.56, 0.72, 0.86, 1.00],
                 [(186, 158, 162), (192, 164, 167), (206, 177, 178), (230, 194, 194), (246, 208, 205), (249, 214, 210), (246, 215, 210), (238, 212, 206)])
BLOOD, PALE, BLUE, EDGE = (220, 146, 146), (248, 230, 224), (174, 176, 204), (118, 127, 164)
GILLS = (0.1960, 0.2085, 0.2205, 0.2315, 0.2415)


def hide(colour, a, b, seed, strength=1.0):
    """Flabby thin skin: soft clouds of more or less blood, a faint grain. `a`, `b` in units."""
    warp = noise(a * 0.35, b * 0.35, seed + 1) * 3
    large = 0.62 * noise(a * 0.30 + warp, b * 0.42, seed) + 0.38 * noise(a * 0.85, b * 1.0 + warp, seed + 2)
    colour = colour * (1 + strength * (0.20 * (large - 0.5) + 0.06 * (noise(a * 3.2, b * 3.2, seed + 3) - 0.5)))[..., None]
    colour = mix(colour, BLOOD, 0.34 * strength * step(0.52, 0.85, noise(a * 0.42 + 5, b * 0.55 + warp, seed + 6)))
    colour = mix(colour, (186, 176, 190), 0.36 * strength * step(0.55, 0.85, noise(a * 0.36 + 31, b * 0.6 + warp, seed + 7)))
    grain = paintkit.cell_random(np.floor(a * DENSITY), np.floor(b * DENSITY), seed + 4)
    return colour * (1 + 0.035 * strength * (grain - 0.5))[..., None]


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    round_ = t * np.interp(d, STATIONS, girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)

    # The flat snout and the flesh in the tail fin have no pale belly of their own.
    colour = ramp(k / 8 * np.interp(d, [0.0, 0.05, 0.10, 0.72, 0.82], [0.75, 0.85, 1.0, 1.0, 0.70]), *BACK_TO_BELLY)
    colour = hide(colour, along, round_, 11)
    # The snout is greyer above and translucent pale below; its ridge shows the cartilage.
    snout = step(0.095, 0.065, d)
    colour = mix(colour, (196, 174, 175), 0.45 * snout * step(4.6, 2.6, k))
    colour = mix(colour, (238, 216, 209), 0.45 * snout * step(4.4, 6.0, k))
    colour = mix(colour, (216, 196, 192), 0.50 * snout * step(0.40, 0.10, np.abs(k - 0.0)) * step(0.004, 0.014, d))
    colour = mix(colour, (160, 146, 154), 0.35 * step(0.014, 0.0, d))
    # The pores of the snout are fine darker points.
    pore = paintkit.cell_random(np.floor(along * 4.7), np.floor(round_ * 4.7), 45) > 0.72
    inside = (np.abs((along * 4.7) % 1 - 0.5) < 0.17) & (np.abs((round_ * 4.7) % 1 - 0.5) < 0.17)
    colour *= (1 - 0.09 * pore * inside * step(0.108, 0.090, d))[..., None]

    # Lateral line: a paler thread along the upper flank which follows the back into the tail.
    level = top(d) - np.interp(d, [0.15, 0.30, 0.60, 0.75, 0.93], [0.034, 0.042, 0.034, 0.020, 0.008])
    colour = mix(colour, PALE, 0.42 * step(0.0022, 0.0007, np.abs(y - level)) * (d > 0.16) * (k < 6) * (0.55 + 0.45 * noise(along * 0.9, 0 * along, 41)))
    # Muscle shows through the flank as faint slanting bands.
    muscle = np.sin(2 * np.pi * (along / 0.95 + 0.9 * np.abs(t - 0.42)))
    colour *= (1 + 0.012 * muscle * np.interp(d, [0.27, 0.36, 0.80, 0.90], [0, 1, 1, 0]) * step(0.86, 0.66, t) * step(0.16, 0.30, t))[..., None]

    # Gills: the skin over them is thin and bluish, with five short dark slits.
    region = np.hypot((d - 0.219) / 0.040, (y - 0.055) / 0.034)
    colour = mix(colour, (176, 160, 184), 0.60 * step(1.15, 0.45, region + 0.3 * (noise(along * 0.8, round_ * 0.8, 51) - 0.5)))
    for i, at in enumerate(GILLS):
        base, height = 0.0330 + 0.0012 * i, (0.0320, 0.0325, 0.0310, 0.0285, 0.0255)[i]
        rise = (y - base) / height
        curve = at + 0.0085 * np.clip(rise, 0, 1) ** 2 - 0.0020 * rise
        inside = (rise > 0) & (rise < 1)
        ends = np.sin(np.pi * np.clip(rise, 0, 1)) ** 0.5
        colour = mix(colour, (242, 212, 208), 0.55 * inside * (d < curve - 0.0010) * (d > curve - 0.0062 * ends))
        colour = mix(colour, (124, 66, 82), 0.85 * inside * step(0.0022, 0.0010, np.abs(d - curve - 0.0002) / np.maximum(ends, 0.3)))
        colour *= (1 - 0.13 * inside * (d > curve + 0.0014) * (d < curve + 0.0050))[..., None]

    # A flush on cheek and throat, the socket of the eye, the tiny spiracle behind it.
    cheek = np.hypot((d - 0.128) / 0.034, (y - 0.062) / 0.026)
    colour = mix(colour, (232, 164, 164), 0.45 * step(1.2, 0.3, cheek))
    ex, ey = (d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"]
    lid = np.hypot(ex, ey)
    colour = mix(colour, (152, 124, 138), 0.55 * step(2.6, 1.3, lid) * (k < 5))
    brow, _ = paintkit.polyline_distance(d, y, [(0.089, 0.0940), (0.096, 0.0985), (0.104, 0.0980), (0.112, 0.0945)])
    colour = mix(colour, (232, 210, 206), 0.40 * step(0.0022, 0.0008, brow))
    spiracle = np.hypot((d - 0.1240) / 0.0022, (y - 0.0930) / 0.0014)
    colour = np.where((spiracle < 1.0)[..., None], (96, 62, 72), colour)

    # Nostrils: just before the mouth, at the edge of the snout's underside.
    slot = np.hypot((d - 0.0700) / 0.0026, (k - 5.55) / 0.62)
    colour = mix(colour, (232, 208, 202), 0.55 * step(2.3, 1.4, slot))
    colour = mix(colour, (84, 48, 58), 0.90 * step(1.05, 0.75, slot))

    # A fold where the snout ends below, and the dark line of the lips.
    colour = mix(colour, (186, 126, 132), 0.50 * step(0.16, 0.03, np.abs(ring - BASE)) * step(4.2, 5.0, k))
    front = np.where(k >= CORNER, np.abs(ring - LIP) * np.where(ring < LIP, 0.029, 0.026), 9)
    slit = np.where((ring > LIP) & (ring < HINGE - 0.2), np.abs(k - CORNER) * 0.022, 9)
    shut = np.minimum(front, slit)
    gums = step(0.0100, 0.0030, shut)
    colour = mix(colour, (212, 132, 134), 0.62 * gums)
    colour = mix(colour, (104, 42, 52), 0.90 * step(0.0024, 0.0010, shut))
    behind = np.interp(k, [4.4, 5.0, 5.6, 6.2], [0.1445, 0.1470, 0.1510, 0.1560])  # the furrow round the corner of the mouth
    colour = mix(colour, (190, 128, 134), 0.45 * step(0.0030, 0.0008, np.abs(d - behind)) * step(4.3, 4.7, k) * step(6.3, 5.8, k))

    # Soft shadow at the foot of the fins, a flush where the paired ones begin.
    pectoral = np.hypot((d - 0.272) / 0.036, (y - 0.0340) / 0.0100)
    pelvic = np.hypot((d - 0.470) / 0.042, (y - 0.0230) / 0.0080)
    for near in (pectoral, pelvic):
        colour = mix(colour, (214, 150, 154), 0.45 * step(1.3, 0.5, near) * (k > 3))
    for at, reach in ((0.380, 0.046), (0.602, 0.036)):
        colour *= (1 - 0.13 * step(1.0, 0.45, np.hypot((d - at) / reach, round_ / 0.9)))[..., None]
    # The flesh of the tail pales into the bluish web around it.
    tail = np.interp(d, [0.72, 0.80, 0.94], [0, 0.35, 0.95])
    rim = step(0.25, 0.0, np.minimum(t, 1 - t))
    colour = mix(colour, BLUE, tail * (0.35 + 0.65 * rim))
    return colour


def paint_eye(attrs):
    """A small dark eye with a pale bluish ring, without any lid."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = ramp(b, [-1, 0, 1], [(158, 178, 190), (128, 148, 166), (98, 112, 134)])
    colour = mix(colour, (20, 22, 30), step(0.74, 0.60, rim))
    colour = mix(colour, (214, 226, 232), 0.9 * (np.maximum(np.abs(a + 0.26), np.abs(b - 0.32)) < 0.15))
    colour = np.where((rim > 0.96)[..., None], (112, 80, 92), colour)
    return np.where((rim > 1.14)[..., None], (170, 138, 146), colour)


def paint_fin(name, attrs, part):
    """Pink at the root, where blood shines through, bluish grey in the thin outer part and dark along the edge."""
    p, q = attrs[..., 0], attrs[..., 1]
    line = [point / LENGTH for point in part.outline]
    edge, _ = paintkit.polyline_distance(p, q, line)
    a, b = p * LENGTH, q * LENGTH
    under = name.endswith("_under")
    root = (234, 206, 201) if under else (222, 194, 194)
    if name.startswith(("pectoral", "pelvic")):
        out = step(0.004, 0.052 if "pectoral" in name else 0.034, p + 0.25 * np.abs(q + 0.04))
    elif name == "caudal":
        flesh, _ = paintkit.polyline_distance(p, q, [(0.71, 0.082), (0.80, 0.098), (0.86, 0.112), (0.93, 0.132)])
        out = step(0.004, np.interp(p, [0.72, 0.80, 0.94], [0.052, 0.034, 0.010]), flesh)
    elif name == "anal":
        out = step(0.000, 0.026, bot(p) - q)
    else:
        out = step(0.000, 0.022, q - top(p))
    cloud = noise(a * 0.7, b * 0.7, 63)
    colour = mix(np.broadcast_to(np.array(root, float), (*p.shape, 3)), BLUE, np.clip(out * (0.72 + 0.35 * cloud), 0, 0.95) * (0.80 if under else 1))
    colour = hide(colour, a, b, {"dorsal_1": 61, "dorsal_2": 67, "caudal": 71, "anal": 73}.get(name, 79 if "pectoral" in name else 83), 0.6)
    # the horny rays inside show as faint streaks towards the edge
    if name.startswith(("pectoral", "pelvic")):
        streak = np.arctan2(q + 0.022, p + 0.045) * 30
    elif name == "caudal":
        streak = (a * 0.85 + b * 0.75) * 1.9 + 0.6 * noise(a * 0.5, b * 0.5, 87)
    elif name == "anal":
        streak = (a - 0.7 * b) * 1.8
    else:
        streak = (a - 0.55 * b) * 1.8
    colour *= (1 + (0.022 if name == "caudal" else 0.045) * np.sin(streak * 2) * step(0.002, 0.012, edge) * out)[..., None]
    if name in ("pectoral", "pelvic"):
        colour *= 0.86  # they look up into the light
    outer = step(0.05, 0.45, out)
    return mix(colour, EDGE, (0.62 if under else 0.80) * outer * step(0.0115, 0.0020, edge + 0.005 * (noise(a * 1.4, b * 1.4, 89) - 0.5)))


def paint_gum(attrs):
    """The gum behind the teeth is flushed with blood; the skin drawn out behind it is pale and stretched in lengthwise folds."""
    u, v = attrs[..., 0] / DENSITY, attrs[..., 1] / DENSITY
    colour = ramp(u, [0.7, 1.6, 2.6, 4.0, 5.6, 8.1], [(226, 156, 154), (216, 132, 134), (218, 142, 143), (228, 172, 168), (226, 176, 172), (196, 132, 136)])
    colour = mix(colour, (238, 208, 201), 0.7 * step(2.6, 4.0, v) * step(2.0, 3.6, u))
    colour = mix(colour, (200, 92, 100), 0.40 * step(0.50, 0.85, noise(u * 0.6, v * 1.3, 93)))
    fold = noise(u * 0.45, v * 3.4, 94) - 0.5
    return colour * (1 + 0.16 * fold)[..., None]


def paint_mouth(attrs):
    """Pink behind the lips, dark red and then black towards the throat."""
    s, row = attrs[..., 0], attrs[..., 1]
    colour = ramp(row, [0, 5, 14, 26, 34, 40], [(206, 126, 126), (198, 112, 114), (172, 84, 90), (126, 52, 60), (74, 28, 36), (40, 16, 22)])
    return colour * (1 + 0.10 * (noise(s * 0.3, row * 0.3, 98) - 0.5) + 0.04 * np.sin(row * 1.3))[..., None]


def paint_teeth(attrs):
    """Long thin nails with gaps between them, longest in front and small towards the corner."""
    s, row = attrs[..., 0], attrs[..., 1]
    lower = row >= 11
    height = np.where(lower, row - 12, row)
    s = s + 2.0 * lower
    tooth = np.floor(s / 4)
    long = np.interp(s, [0, 16, 30, 56], [8.6, 7.4, 4.2, 2.2]) * (0.72 + 0.42 * paintkit.cell_random(tooth, lower.astype(int), 99))
    spike = np.floor(s) % 4
    solid = ((spike == 1) | ((spike == 2) & (height < 0.35 * long))) & (height < long)
    gum = height < 1.4
    colour = ramp(height / np.maximum(long, 1), [0, 0.35, 1], [(222, 190, 178), (232, 218, 202), (242, 236, 224)])
    return np.where(gum[..., None], (214, 138, 140), colour), solid | gum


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
    show("eye", paint_eye)
    show("gum", paint_gum)
    show("mouth", paint_mouth)
    for island in ("dorsal_1", "dorsal_2", "anal", "caudal", "pectoral", "pelvic", "pectoral_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # the notch below the tip of the tail fin
    rows, columns = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    cut = [parts["caudal"].low[0] + (columns - LAYOUT["caudal"][0]) / DENSITY, parts["caudal"].high[1] - (rows - LAYOUT["caudal"][1]) / DENSITY]
    away, where = paintkit.polyline_distance(*cut, np.array(NOTCH) * LENGTH)
    alpha[away < 0.34 - 0.28 * where] = False
    mask, attrs = paintkit.bake(faces, "teeth", WIDTH, HEIGHT)
    teeth, solid = paint_teeth(attrs)
    colour[mask], alpha[mask] = teeth[mask], solid[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. A sluggish animal that drifts and lets its long soft tail sweep.

CHAIN = ("body", "rear", "tail", "caudal_fin", "caudal_tip")
ENDS = (0.0, *JOINTS, 1.0)
GAPE = 34


def undulate(clip, amplitude, wave, share=1.0):
    """A wave travels down the body: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the sideways swing at places along the length, in shares of it, `wave` the wavelength."""
    def swing(d, phase):
        return share * np.interp(d, *amplitude) * np.sin(2 * np.pi * (phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        return -np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(CHAIN):
        clip.rotate(bone, lambda phase, i=index: (0, heading(i, phase) - (heading(i - 1, phase) if i else 0), 0))
    # animated positions count X the other way round; the body turns about 0.30
    clip.track("root", "position", lambda phase: (-LENGTH * np.interp(0.30, [0, JOINTS[0]], [swing(0.0, phase), swing(JOINTS[0], phase)]), 0.0, 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))
    soft = ([0, 0.25, 0.43, 0.55, 0.71, 0.86, 1.0], [0.012, 0.006, 0.013, 0.027, 0.056, 0.092, 0.130])

    # Hanging in the water almost without motion: the tail drifts, the pectoral fins trim, the gills are pumped a little.
    idle = animkit.Clip(4.0, 40)
    undulate(idle, soft, 1.25, 0.17)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.5 * sine(phase, 1, 60), 0, s * 2.5 * sine(phase, 1, 20)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, 0, s * 1.5 * sine(phase, 1, 90)))
    idle.rotate("jaw", lambda phase: (1.2 * max(0.0, sine(phase, 1)) ** 1.5, 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(2.0, 40)
    undulate(swim, soft, 1.15)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, 0, s * (2 + 1.5 * sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, 0, sign * 3))
    clips["swim"] = swim

    dart = animkit.Clip(0.9, 30)
    undulate(dart, ([0, 0.25, 0.43, 0.55, 0.71, 0.86, 1.0], [0.026, 0.012, 0.024, 0.046, 0.086, 0.126, 0.165]), 1.15)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 36, -sign * 8))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 14, 0))
    for fin in ("dorsal_fin_1", "dorsal_fin_2", "anal_fin"):
        dart.hold(fin, "scale", (1, 0.82, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: a limp body whose tail is lifted and falls, then a pause.
    flop = animkit.Clip(2.6, 52)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.30) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.9 + 0.8 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 3), ("rear", -8), ("tail", -11), ("caudal_fin", -13), ("caudal_tip", -12)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 11 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -30, 0))
    flop.hold("pectoral_left", "scale", (0.15, 1, 1))
    flop.hold("pelvic_left", "scale", (0.35, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 24 - 14 * max(0.0, curl(phase)), -12))
    clips["flop"] = flop

    # The strike: both jaws far out in front of the head, the mouth wide open. The game blends it over the others.
    gape = animkit.Clip(1.0, 4)
    out = tuple(share * LENGTH for share in STRIKE)
    gape.hold("upper_jaw", "position", out)
    gape.hold("upper_jaw", "rotation", (-4, 0, 0))
    gape.hold("jaw", "position", out)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(5, 2, 0.4)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
