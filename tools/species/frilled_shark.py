"""Frilled shark (Chlamydoselachus anguineus): model, texture and animations.

    python tools/species/frilled_shark.py            writes the three asset files
    python tools/species/frilled_shark.py --layout   writes a texture that shows the layout instead

An animal of 150 cm total length at real size: 16 units to the block, so 24 units from the snout to the
tip of the tail. Proportions are shares of that length, `d` behind the tip of the snout and `y` above the
ground, measured on photographs of whole animals from the side.

The mouth opens at the tip of the head and its slit follows one line of points (LIP) back to behind the
eye: what lies below it hangs on the bone `jaw`. The frills of the gills are flaps of their own that stand
off the skin; the first pair runs on under the throat.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "frilled_shark"
WIDTH, HEIGHT = 512, 512
DENSITY = 28  # texels per unit
EYE_DENSITY = 40
LENGTH = 24.0
RAISE = 0.0055  # lifts the animal so that its lowest fins touch the ground


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head, trunk and the flesh of the tail: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0000, 0.0555, 0.0428, 0.0100),
    (0.0075, 0.0628, 0.0365, 0.0228),
    (0.0260, 0.0705, 0.0305, 0.0335),
    (0.0480, 0.0762, 0.0260, 0.0385),
    (0.0640, 0.0795, 0.0232, 0.0405),
    (0.0800, 0.0822, 0.0208, 0.0418),
    (0.1060, 0.0858, 0.0180, 0.0415),
    (0.1320, 0.0886, 0.0168, 0.0392),
    (0.1620, 0.0915, 0.0150, 0.0372),
    (0.2250, 0.0955, 0.0122, 0.0366),
    (0.3100, 0.0978, 0.0110, 0.0372),
    (0.4050, 0.0978, 0.0112, 0.0368),
    (0.5000, 0.0955, 0.0145, 0.0340),
    (0.6050, 0.0908, 0.0238, 0.0270),
    (0.7200, 0.0842, 0.0372, 0.0165),
    (0.7900, 0.0818, 0.0450, 0.0100),
    (0.8600, 0.0820, 0.0560, 0.0058),
    (0.9250, 0.0850, 0.0680, 0.0030),
    (0.9800, 0.0885, 0.0800, 0.0006),
])
CHAIN = ("body", "trunk", "rear", "tail", "caudal_fin")
JOINTS = (0.310, 0.500, 0.720, 0.860)
PIVOT = 0.155  # the head and front turn about this place
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The belly carries a pair of low folds of skin.
HEAD_SHAPE = [(0.46, 0.025), (0.80, 0.095), (0.945, 0.215), (1.00, 0.500), (0.970, 0.70), (0.80, 0.90), (0.42, 0.990)]
NECK_SHAPE = [(0.42, 0.028), (0.76, 0.130), (0.95, 0.300), (1.00, 0.520), (0.940, 0.72), (0.74, 0.89), (0.38, 0.985)]
BODY_SHAPE = [(0.38, 0.030), (0.71, 0.140), (0.91, 0.310), (1.00, 0.520), (0.920, 0.73), (0.70, 0.90), (0.34, 1.000)]
REAR_SHAPE = [(0.38, 0.045), (0.70, 0.170), (0.92, 0.330), (1.00, 0.510), (0.910, 0.70), (0.68, 0.865), (0.35, 0.975)]
FIN_SHAPE = [(0.30, 0.090), (0.60, 0.220), (0.86, 0.360), (1.00, 0.500), (0.860, 0.64), (0.60, 0.780), (0.30, 0.910)]
LIP_HEIGHT = ([0.0, 0.0075, 0.026, 0.048, 0.064, 0.080], [0.0484, 0.0463, 0.0430, 0.0406, 0.0390, 0.0378])
POINTS = 9
WIDEST = 4
LIP = 5     # the point of every ring of the head at which the jaws part
STATIONS = np.array(OUTLINE.at)
HINGE = 5   # ring at the corner of the mouth
FIRST = [int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS]


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def lip_at(d):
    return np.interp(d, *LIP_HEIGHT)


def shape_at(d):
    stops = [0.080, 0.132, 0.225, 0.405, 0.605, 0.720, 0.860]
    shapes = np.array([HEAD_SHAPE, NECK_SHAPE, BODY_SHAPE, BODY_SHAPE, REAR_SHAPE, REAR_SHAPE, FIN_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


def section(i):
    """Half ring across the body at a station, in units."""
    d = STATIONS[i]
    high, low = float(top(d)), float(bot(d))
    points = [(0.0, 0.0), *shape_at(d), (0.0, 0.985 if 0.2 < d < 0.52 else 1.0)]
    ring = [(fx * OUTLINE("w", d), high - fy * (high - low)) for fx, fy in points]
    if i <= HINGE:  # the jaws part along the lip, and the two points below it share what is left
        lip = float(lip_at(d))
        ring[LIP] = (ring[LIP][0], lip)
        ring[WIDEST] = (ring[WIDEST][0], lip + 0.42 * (ring[3][1] - lip))
        ring[LIP + 1] = (ring[LIP + 1][0], lip - 0.62 * (lip - low))
        ring[LIP + 2] = (ring[LIP + 2][0], lip - 0.95 * (lip - low))
    return np.array([(x * LENGTH, (y + RAISE) * LENGTH, z(d)) for x, y in ring])


RINGS = [section(i) for i in range(len(STATIONS))]
# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along the
# flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def on_skin(d, k):
    """The point of the skin at `d` on the line of points `k`, and the direction outwards there."""
    i = int(np.clip(np.searchsorted(STATIONS, d) - 1, 0, len(STATIONS) - 2))
    s = (d - STATIONS[i]) / (STATIONS[i + 1] - STATIONS[i])
    ring = RINGS[i] * (1 - s) + RINGS[i + 1] * s
    if k == POINTS - 1:
        return ring[k], np.array([0.0, -1.0, 0.0])
    place = lambda at: np.array([np.interp(at, range(POINTS), ring[:, c]) for c in range(3)])
    before, after = place(max(k - 0.8, 0)), place(min(k + 0.8, POINTS - 1))
    return place(k), unit([before[1] - after[1], after[0] - before[0], 0.0])


# The gills: where the free edge of each flap lies, the lines of points at its upper and lower end, how far it stands off.
GILLS = [(0.1130, 2.3, 8, 0.17), (0.1222, 3.0, 7.3, 0.155), (0.1310, 3.05, 7.0, 0.150), (0.1396, 3.15, 6.7, 0.140), (0.1478, 3.3, 6.35, 0.130), (0.1556, 3.5, 6.0, 0.115)]
GILL_LENGTH = 0.0105


def gill_edge(d, k):
    """Each slit curves forwards towards the throat."""
    return d + np.interp(k, [2, 3, 4, 5, 6, 7, 8], [-0.0020, 0.0, 0.0012, 0.0008, -0.0010, -0.0042, -0.0066])


EYE = dict(d=0.0368, y=0.0545, long=0.0082, high=0.0064)  # half axes
EYE_RIM = 1.28

LAYOUT = {"skin": (3, 3), "skin_back": (3, 116), "caudal": (344, 118), "pectoral": (3, 222), "pectoral_under": (66, 222), "pelvic": (130, 222),
          "pelvic_under": (174, 222), "dorsal": (220, 222), "anal": (220, 262), "eye": (330, 222), "palate": (3, 300), "floor": (70, 300), "teeth": (140, 300),
          "gill": (380, 222)}


class Sheet:
    """A fin of its own outline: flat, or with a thick base that runs out sharp. Points are (p, q, half thickness)
    in shares of the length."""

    def __init__(self, points, faces, far, outline):
        self.points = {name: np.array(point) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline = [self.points[name][:2] for name in outline.split()]
        every = np.array(list(self.points.values()))[:, :2]
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def uv(self, name, corner):
        p, q = self.points[name][:2]
        return corner[0] + (p - self.low[0]) * DENSITY, corner[1] + (self.high[1] - q) * DENSITY

    def add_to(self, mesh, frame, corner, island, side=0, mirror=False, borrowed=False, far=False, only=None):
        origin, p_axis, q_axis, normal = frame
        flip = np.array([-1.0 if mirror else 1.0, 1, 1])

        def place(name):
            p, q, h = self.points[name]
            return (origin + p * p_axis + q * q_axis + (0 if far else side * h) * normal) * flip
        for names in self.far_faces if far else self.faces:
            if only and not only(np.mean([self.points[n][0] for n in names]) / LENGTH):
                continue
            mesh.add([place(n) for n in names], [self.uv(n, corner) for n in names], outward=normal * (side or 1) * flip, island=island,
                     attrs=[tuple(self.points[n][:2] / LENGTH) for n in names], mirrored=mirror or borrowed)


def edge_points(points):
    return {f"E{i}": (*point, 0.0) for i, point in enumerate(points, 1)}


def axis(d):
    """The line along which the spine runs into the tail fin."""
    return np.interp(d, [0.72, 0.79, 0.86, 1.0], [0.0607, 0.0634, 0.0690, 0.0870])


def fins():
    sink = 0.007
    back = lambda d: (d, float(top(d)) - sink, 0.0)
    belly = lambda d: (d, float(bot(d)) + sink, 0.0)
    over = lambda *points: edge_points([(d, float(top(min(d, 0.74))) + h) for d, h in points])
    under = lambda *points: edge_points([(d, float(bot(min(d, 0.725))) - h) for d, h in points])
    dorsal = {"F": back(0.636), "M": back(0.690), "R": back(0.722), **over((0.655, 0.0035), (0.690, 0.0130), (0.722, 0.0215), (0.744, 0.0240), (0.7525, 0.0195), (0.7475, 0.0085), (0.7490, 0.0020), (0.740, -0.0020))}
    anal = {"F": belly(0.622), "M": belly(0.672), "R": belly(0.720), **under((0.640, 0.0070), (0.662, 0.0200), (0.688, 0.0300), (0.716, 0.0335), (0.738, 0.0285), (0.7515, 0.0160), (0.7540, 0.0040), (0.7440, -0.0020))}
    upper = [(0.752, 0.0135), (0.800, 0.0215), (0.860, 0.0235), (0.930, 0.0205), (0.972, 0.0160), (0.993, 0.0085), (1.000, 0.0010)]
    lower = [(0.990, -0.0120), (0.976, -0.0150), (0.966, -0.0105), (0.962, -0.0215), (0.925, -0.0345), (0.890, -0.0430), (0.860, -0.0475), (0.834, -0.0468), (0.812, -0.0390), (0.790, -0.0265), (0.758, -0.0150)]
    caudal = {"A0": (0.752, float(axis(0.752)), 0.0), "A1": (0.812, float(axis(0.812)), 0.0), "A2": (0.860, float(axis(0.860)), 0.0), "A3": (0.930, float(axis(0.930)), 0.0), "A4": (0.968, float(axis(0.968)), 0.0),
              **edge_points([(d, float(axis(d)) + h) for d, h in upper + lower])}
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    pectoral = {"B0": (-0.012, 0.004, 0.0020), "B1": (-0.012, -0.026, 0.0050), "B2": (-0.012, -0.056, 0.0015), "M": (0.026, -0.038, 0.0028),
                **edge_points([(0.020, -0.0075), (0.043, -0.0215), (0.0595, -0.0390), (0.0640, -0.0540), (0.0575, -0.0670), (0.0410, -0.0730), (0.0180, -0.0700), (0.0020, -0.0600)])}
    pelvic = {"B0": (-0.010, 0.004, 0.0010), "B1": (-0.010, -0.030, 0.0030), "B2": (-0.010, -0.066, 0.0005),
              **edge_points([(0.018, -0.0130), (0.0370, -0.0330), (0.0465, -0.0540), (0.0440, -0.0730), (0.0280, -0.0890), (0.0080, -0.0940), (0.0010, -0.0820)])}
    return {
        "dorsal": Sheet(dorsal, ["F E1 E2 M", "M E2 E3 R", "R E3 E4 E5", "R E5 E6", "R E6 E7 E8"], ["F E2 E4 R", "R E4 E6 E8"], "F E1 E2 E3 E4 E5 E6 E7 E8"),
        "anal": Sheet(anal, ["F E1 E2 M", "M E2 E3", "M E3 E4 R", "R E4 E5", "R E5 E6", "R E6 E7 E8"], ["F E2 E3 R", "R E3 E5 E7"], "F E1 E2 E3 E4 E5 E6 E7 E8"),
        "caudal": Sheet(caudal, ["A0 E1 E2 A1", "A1 E2 E3 A2", "A2 E3 E4 A3", "A3 E4 E5 A4", "A4 E5 E6 E7", "A4 E7 E8 E9", "A4 E9 E10", "A3 A4 E10 E11", "A3 E11 E12 E13", "A2 A3 E13 E14",
                                 "A1 A2 E14 E15", "A1 E15 E16 E17", "A0 A1 E17 E18"],
                        ["A0 E1 E3 A2", "A2 E3 E5 E7", "A2 E7 E9", "A2 E9 E11 E14", "A0 A2 E14 E16"], " ".join(f"E{i}" for i in range(1, 19))),
        "pectoral": Sheet(pectoral, ["B0 E1 M B1", "E1 E2 M", "M E2 E3 E4", "M E4 E5 E6", "M E6 E7", "B1 M E7 B2", "B2 E7 E8"], ["B0 E2 E4 E6", "B0 E6 E7 B2"], "B0 E1 E2 E3 E4 E5 E6 E7 E8"),
        "pelvic": Sheet(pelvic, ["B0 E1 B1", "B1 E1 E2 E3", "B1 E3 E4", "B1 E4 E5 B2", "B2 E5 E6 E7"], ["B0 E2 E4 B2", "B2 E4 E6"], "B0 E1 E2 E3 E4 E5 E6 E7"),
    }


def paired(d, x, y, droop, trail):
    """Frame of a right paired fin held out from the flank: where it starts, outwards, forwards, up."""
    out = unit([np.cos(np.radians(droop)), -np.sin(np.radians(droop)), 0])
    ahead = unit([0, np.sin(np.radians(trail)), -np.cos(np.radians(trail))])
    ahead = unit(ahead - out * np.dot(out, ahead))
    up = np.cross(ahead, out)
    return np.array([x * LENGTH, (y + RAISE) * LENGTH, z(d)]), out, ahead, up * np.sign(up[1])


PECTORAL = paired(0.1640, 0.0315, 0.0290, 26.0, 5.0)
PELVIC = paired(0.5060, 0.0235, 0.0260, 38.0, -6.0)
UPRIGHT = np.array([0, RAISE * LENGTH, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0])


def eye_frame():
    """Centre of the right eye on its face of the head, that face's normal, and the directions along and up in it."""
    a, b = RINGS[2], RINGS[3]
    centre, normal, _, _ = frame_of([a[3], b[3], b[4], a[4]])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, (EYE["y"] + RAISE) * LENGTH, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    along = unit(np.array([0, 0.0, 1.0]) - normal * normal[2])
    up = np.cross(along, normal)
    return spot, normal, along, up if up[1] > 0 else -up


ARCH = ([0, 1, 2, 3, 4, 5], [0.05, 0.10, 0.17, 0.23, 0.27, 0.30])     # how far the palate vaults over the lips, in units
TROUGH = ([0, 1, 2, 3, 4, 5], [0.03, 0.06, 0.10, 0.15, 0.20, 0.27])   # and how deep the floor of the mouth lies below them


def add_mouth(model):
    """Palate, throat and upper teeth in the head; floor of the mouth and lower teeth on the jaw."""
    body, jaw = model.mesh("body"), model.mesh("jaw")
    lips = [RINGS[i][LIP] for i in range(HINGE + 1)]
    way = np.concatenate([[0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(lips, lips[1:])])])
    for mesh, name, heights, sign in ((body, "palate", ARCH, 1), (jaw, "floor", TROUGH, -1)):
        px, py = LAYOUT[name]
        middle = [np.array([0, lip[1] + sign * np.interp(i, *heights), lip[2]]) for i, lip in enumerate(lips)]
        uv = lambda i, inwards: (px + 1 + way[i] * DENSITY, py + 1 + inwards * lips[i][0] * DENSITY)
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            for i in range(HINGE):
                places = [uv(i, 0), uv(i + 1, 0), uv(i + 1, 1), uv(i, 1)]
                mesh.add([p * flip for p in (lips[i], lips[i + 1], middle[i + 1], middle[i])], places, outward=(0, -sign, 0), island=name,
                         attrs=[((u - px - 1) / DENSITY, (v - py - 1) / DENSITY) for u, v in places], mirrored=side < 0)
        if sign > 0:
            back = middle[-1]
    for side in (1, -1):    # the throat
        flip = np.array([side, 1, 1])
        px, py = LAYOUT["palate"]
        low = np.array([0, lips[-1][1] - 0.36, lips[-1][2] + 0.02])
        body.add([p * flip for p in (lips[-1] + (0, 0, 0.02), back + (0, 0, 0.02), low)], [(px + way[-1] * DENSITY + 5, py + v) for v in (3, 27, 26)], outward=(0, 0, -1), island="throat")
    # The outer row of teeth: a sheet along each jaw, cut out into three-pointed teeth. Shut, it is sunk in the other jaw.
    px, py = LAYOUT["teeth"]
    for mesh, row, base, tip in ((body, 0, (0.95, 0.03), 0.74), (jaw, 9, (0.955, -0.02), 0.88)):
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            # In the thin tips of the jaws the teeth are shorter, so that they stay hidden.
            sizes = [0.55 * float(p[1] - ring[-1, 1]) for p, ring in zip(lips, RINGS)] if mesh is body else [0.17, 0.20, 0.21, 0.21, 0.20, 0.17]
            line = [(np.array([0.0, lips[0][1], lips[0][2]]), -lips[0][0], sizes[0])] + list(zip(lips, way, sizes))
            for (a, u, high), (b, v, higher) in zip(line, line[1:]):
                deep = np.array([0, 0, 0.05])
                sign = -1 if mesh is body else 1
                points = [p * (share, 1, 1) + (0, rise, 0) + deep for p, share, rise in ((a, *base), (b, *base), (b, tip, sign * higher), (a, tip, sign * high))]
                places = [(px + 10 + at * DENSITY, py + row + r) for at, r in ((u, 0), (v, 0), (v, 7), (u, 7))]
                mesh.add([p * flip for p in points], places, outward=(side * 1.0, 0, -0.6), island="teeth", attrs=[(s - px - 10, t - py) for s, t in places], mirrored=side < 0)


def add_gills(model):
    """Six flaps on each side whose frilled edges stand off the skin; the first pair meets under the throat."""
    body = model.mesh("body")
    px, py = LAYOUT["gill"]
    for index, (at, first, last, lift) in enumerate(GILLS):
        roots, edges, way = [], [], [0.0]
        lines = [first, *range(int(first) + 1, int(np.ceil(last))), last]
        for k in lines:
            d = gill_edge(at, k)
            root, _ = on_skin(d - GILL_LENGTH, k)
            edge, out = on_skin(d, k)
            rise = lift * np.interp((k - first) / (last - first), [0, 0.25, 0.75, 1], [0.12, 1, 1, 1.0 if last == 8 else 0.15])
            roots.append(root - 0.01 * out)
            edges.append(edge + rise * out)
            if len(edges) > 1:
                way.append(way[-1] + float(np.linalg.norm(edges[-1] - edges[-2])))
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            for n in range(len(roots) - 1):
                places = [(px + 1 + way[n + a] * DENSITY, py + index * 11 + b) for a, b in ((0, 0), (1, 0), (1, 8), (0, 8))]
                body.add([p * flip for p in (roots[n], roots[n + 1], edges[n + 1], edges[n])], places, outward=((roots[n] + roots[n + 1]) * (1, 1, 0) - (0, 2 * 1.3, 0)) * flip, island="gill",
                         attrs=[(way[n + a] * DENSITY, b, index, way[-1] * DENSITY, lines[n + a]) for a, b in ((0, 0), (1, 0), (1, 8), (0, 8))], mirrored=side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, (float(top(d) + bot(d)) / 2 + RAISE) * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.40)[1], 0))
    meshes = [model.bone("body", "root", middle_of(PIVOT))]
    for name, parent, d in zip(CHAIN[1:], CHAIN, JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    jaw = model.bone("jaw", "body", (0, RINGS[HINGE][LIP, 1], RINGS[HINGE][LIP, 2]))
    parts = fins()
    for name, part in (("dorsal_fin_2", "dorsal"), ("anal_fin", "anal")):
        d, y = parts[part].points["F"][:2] / LENGTH
        model.bone(name, "rear", (0, (y + RAISE) * LENGTH, z(d)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "rear", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])

    # The skin is two pieces on the texture, so the ring between them is there twice.
    split = FIRST[1] + 1
    source = [*range(split), *range(FIRST[1], len(RINGS))]
    loft = Loft([RINGS[i] for i in source], DENSITY, anchor=WIDEST)
    for flat, i in zip(loft.flat, source):
        flat[:, 0] = WAY[i] * DENSITY
    corner = np.array(LAYOUT["skin"]) - np.concatenate(loft.flat[:split]).min(axis=0)
    shift = np.array(LAYOUT["skin_back"]) - np.concatenate(loft.flat[split:]).min(axis=0) - corner
    loft.flat = [flat + shift if n >= split else flat for n, flat in enumerate(loft.flat)]
    joints = (FIRST[0], split, FIRST[2] + 1, FIRST[3] + 1)

    for i, k, side, points, flat, attrs in loft.quads():
        if i == split - 1:
            continue
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        mesh = jaw if i < HINGE and k >= LIP else meshes[sum(i >= first for first in joints)]
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=side < 0)
    add_mouth(model)
    add_gills(model)

    middle = np.array([0, RINGS[0][LIP, 1], RINGS[0][LIP, 2]])
    for side in (1, -1):  # front of the snout and of the chin
        for mesh, corners in ((body, (0, 1, 2, 3)), (body, (0, 3, 4, 5)), (body, (0, 5, "m")), (jaw, ("m", 5, 6, 7)), (jaw, ("m", 7, 8))):
            points = [(middle if j == "m" else RINGS[0][j]) * (side, 1, 1) for j in corners]
            at = [LIP if j == "m" else j for j in corners]
            mesh.add(points, [loft.flat[0][j] + corner + (0.6, 0) for j in at], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in zip(joints, meshes[1:]):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.38 * ring[WIDEST, 0]
        ahead = (ring - centre) * (0.90, 0.965, 1) + centre - (0, 0, reach)
        for a, b in zip(range(POINTS), range(1, POINTS)):
            uvs = [loft.flat[index][k] + corner + (extra, 0) for k, extra in ((a, 0.5), (b, 0.5), (b, DENSITY * reach), (a, DENSITY * reach))]
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (ring[a], ring[b], ahead[b], ahead[a])], uvs, inside=centre, island="skin", mirrored=True)

    # Eyes: low domes.
    spot, normal, along, up = eye_frame()
    reach = np.array([EYE["long"], EYE["high"]]) * LENGTH * EYE_RIM
    eye_centre = np.array(LAYOUT["eye"]) + reach * EYE_DENSITY + 1

    def eye_point(share, angle, height):
        a, b = reach[0] * share * np.cos(angle), reach[1] * share * np.sin(angle)
        return spot + a * along + b * up + height * normal, eye_centre + EYE_DENSITY * np.array([a, -b]), (a / LENGTH, b / LENGTH)
    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer, inner = [eye_point(1.0, a, -0.015) for a in angles], [eye_point(0.66, a, 0.085) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, joints[0]), "trunk": (joints[0], split - 1), "rear": (split, joints[2]), "tail": (joints[2], joints[3]), "caudal_fin": (joints[3], len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.05)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0033)

    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin")):
        parts[name].add_to(model.mesh(bone), UPRIGHT, LAYOUT[name], name)
        parts[name].add_to(model.far.setdefault(bone, Mesh()), UPRIGHT, LAYOUT[name], name, borrowed=True, far=True)
    # The blade of the tail bends at the joint in its middle.
    for bone, only in (("tail", lambda p: p < JOINTS[3]), ("caudal_fin", lambda p: p > JOINTS[3])):
        parts["caudal"].add_to(model.mesh(bone), UPRIGHT, LAYOUT["caudal"], "caudal", only=only)
        parts["caudal"].add_to(model.far[bone], UPRIGHT, LAYOUT["caudal"], "caudal", borrowed=True, far=True, only=only)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        for side in ("right", "left"):
            bone, mirror = f"{name}_{side}", side == "left"
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[name], name, side=1, mirror=mirror)
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[f"{name}_under"], f"{name}_under", side=-1, mirror=mirror)
            parts[name].add_to(model.far.setdefault(bone, Mesh()), frame, LAYOUT[name], name, mirror=mirror, borrowed=True, far=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.10, 0.24, 0.40, 0.55, 0.70, 0.84, 1.00],
                 [(78, 63, 55), (82, 66, 57), (92, 74, 64), (119, 97, 83), (125, 102, 87), (123, 100, 87), (119, 97, 85), (115, 94, 83)])
DARK, PALE = (56, 45, 42), (172, 152, 138)
FRILL, FRILL_PALE, SLIT = (146, 78, 68), (172, 108, 95), (56, 38, 35)
TOOTH = (226, 220, 206)
TOOTH_STEP = 5.0  # texels from one tooth to the next


def hide(colour, a, b, seed, strength=1.0):
    """Skin of a living one: soft clouds, faint wrinkles across the body and the fine grain of the denticles. `a`, `b` in units."""
    warp = noise(a * 0.5, b * 0.5, seed + 1) * 3
    large = 0.6 * noise(a * 0.45 + warp, b * 0.7, seed) + 0.4 * noise(a * 1.5, b * 1.7 + warp, seed + 2)
    colour = colour * (1 + strength * (0.30 * (large - 0.5) + 0.10 * (noise(a * 5.5, b * 5.5, seed + 3) - 0.5)))[..., None]
    grain = paintkit.cell_random(np.floor(a * DENSITY), np.floor(b * DENSITY), seed + 4)
    colour = colour * (1 + 0.050 * strength * (grain - 0.5))[..., None]
    return mix(colour, PALE, 0.16 * strength * (grain > 1.0 - 0.05 * step(0.35, 0.8, noise(a * 0.9 + 9, b * 1.1, seed + 5))))


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH - RAISE
    round_ = t * np.interp(d, STATIONS, girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)

    colour = ramp(t * np.interp(d, [0.0, 0.03, 0.80, 0.87], [0.75, 1.0, 1.0, 0.75]), *BACK_TO_BELLY)
    colour = hide(colour, along, round_, 11)
    # Wavering vertical wrinkles on the flank, most of them low down: the skin hangs loosely.
    way = along + 0.95 * noise(round_ * 0.8, along * 0.4, 21) + 0.10 * noise(round_ * 3, along, 22)
    line = np.abs((way / 0.42) % 1 - 0.5)
    fold = step(0.40, 0.70, noise(way * 0.6, round_ * 0.8, 23)) * step(0.10, 0.25, t) * step(0.95, 0.80, t) * np.interp(d, [0.16, 0.22, 0.72, 0.80], [0, 1, 1, 0])
    colour *= (1 - 0.05 * fold * step(0.16, 0.04, line) + 0.02 * fold * step(0.34, 0.46, line))[..., None]

    # Lateral line: an open groove, a pale thread over a soft shadow, close below the back, later along the spine.
    level = np.where(d < 0.62, top(d) - np.interp(d, [0.10, 0.17, 0.62], [0.0120, 0.0150, 0.0185]), np.interp(d, [0.62, 0.72, 0.79, 0.98], [float(top(0.62)) - 0.0185, 0.0665, 0.0660, 0.0850]))
    off = (y - level) * LENGTH * DENSITY
    present = (d > 0.125) * (d < 0.965)
    colour *= (1 - 0.10 * present * step(1.6, 0.4, np.abs(off + 1.2)))[..., None]
    colour = mix(colour, PALE, 0.26 * present * step(1.3, 0.2, np.abs(off - 0.4)) * (0.5 + 0.7 * noise(along * 2, 0 * along, 41)))

    # The pair of folds along the belly: a pale ridge over a dark crease.
    ridge = np.interp(d, [0.17, 0.21, 0.47, 0.50], [0, 1, 1, 0])
    away = (k - 7.0) * np.interp(d, STATIONS, girths) * 0.12 * DENSITY
    colour = mix(colour, (156, 134, 122), 0.55 * ridge * step(1.7, 0.7, np.abs(away)))
    colour *= (1 - 0.30 * ridge * step(1.6, 0.6, np.abs(away - 3.0)) - 0.20 * ridge * step(1.6, 0.6, np.abs(away + 3.0)))[..., None]

    # Head: a darker crown, a cheek that swells over the jaw, fine pale denticles about the lips.
    colour = mix(colour, (106, 86, 74), step(0.0035, 0.0010, d))  # the blunt tip shows the first column of texels only
    lip = lip_at(d)
    head = step(0.105, 0.085, d)
    above = (y - lip) * LENGTH * DENSITY  # texels over the slit of the mouth
    colour *= (1 - 0.10 * head * step(0.30, 0.12, t))[..., None]
    cheek = np.hypot((d - 0.084) / 0.024, (y - 0.0440) / 0.0150)
    colour *= (1 + 0.11 * step(1.0, 0.3, cheek) - 0.10 * step(0.45, 0.0, np.abs(cheek - 1.15)))[..., None]
    grain = paintkit.cell_random(np.floor(along * DENSITY), np.floor(round_ * DENSITY), 45)
    colour = mix(colour, (186, 168, 154), 0.42 * (grain > 0.80) * step(9, 3, np.abs(above)) * (d > 0.0035) * step(0.094, 0.078, d))

    # Nostril on the side of the snout, parted by a flap of skin.
    nostril = np.hypot((d - 0.0150) / 0.0030, (y - 0.0530 + 0.5 * (d - 0.0150)) / 0.0021)
    colour = mix(colour, (150, 128, 116), 0.55 * step(1.9, 1.3, nostril))
    colour = np.where((nostril < 1.0)[..., None], (40, 28, 27), colour)
    colour = np.where(((nostril < 1.0) & (np.abs(d - 0.0150) < 0.0008))[..., None], (132, 92, 82), colour)
    # The socket of the eye and the brow over it, the tiny spiracle behind.
    ex, ey = (d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"]
    colour *= (1 - 0.26 * step(2.0, 1.2, np.hypot(ex, ey)))[..., None]
    brow, _ = paintkit.polyline_distance(d, y, [(0.0235, 0.0585), (0.0320, 0.0650), (0.0430, 0.0655), (0.0510, 0.0600)])
    colour = mix(colour, (148, 126, 114), 0.45 * step(0.0022, 0.0008, brow))
    spiracle = np.hypot((d - 0.0640) / 0.0017, (y - 0.0650) / 0.0010)
    colour = np.where((spiracle < 1.0)[..., None], (46, 34, 33), colour)

    # The mouth, shut: a dark slit up to its corner, and teeth that stand out along both lips.
    corner = STATIONS[HINGE]
    slit = d < corner + 0.0015
    colour = mix(colour, (150, 122, 110), 0.40 * slit * step(4.8, 3.0, np.abs(above)))
    colour = mix(colour, (70, 49, 45), 0.8 * slit * step(2.3, 1.2, np.abs(above)))
    colour = np.where((slit & (np.abs(above) < 0.75))[..., None], (38, 25, 25), colour)
    place = along * DENSITY
    for sign, start in ((1, 1.0), (-1, 3.0)):
        at = (place - start) % TOOTH_STEP
        reach = above * sign
        size = np.interp(d, [0.004, 0.05, corner - 0.006], [1.0, 0.9, 0.55])
        shows = (d > 0.0035) * (d < corner - 0.005)
        colour = mix(colour, TOOTH, 0.88 * size * shows * (at < 1.0) * (reach > 0.4) * (reach < 2.4))
        colour = mix(colour, TOOTH, 0.50 * size * shows * (at >= 1.0) * (at < 2.0) * (reach > 0.4) * (reach < 1.5))
    crease, _ = paintkit.polyline_distance(d, y, [(corner, 0.0378), (0.0865, 0.0350), (0.0905, 0.0290)])
    colour *= (1 - 0.30 * step(0.0022, 0.0006, crease))[..., None]

    # The gills. Under the flaps the skin shows the same: a red edge and the dark slit behind it.
    for index, (at, first, last, _) in enumerate(GILLS):
        behind = (d - gill_edge(at, k)) * LENGTH * DENSITY
        inside = (k > first + 0.1) & (k < last - (0.1 if last < 8 else -1))
        colour = mix(colour, (134, 106, 95), 0.5 * inside * (behind < -1.6) * (behind > -4.5))
        colour = np.where((inside & (behind >= -1.6) & (behind < 0.4))[..., None], np.where((np.floor(round_ * DENSITY) % 3 > 0)[..., None], FRILL, FRILL_PALE), colour)
        ends = np.sin(np.pi * np.clip((k - first) / (min(last, 8.0) - first) if last < 8 else 0.5 * (k - first) / (last - first), 0, 1)) ** 0.6
        colour = np.where((inside & (behind >= 0.4) & (behind < 0.4 + 1.3 * ends))[..., None], SLIT, colour)

    # Soft shadow at the foot of the fins.
    pectoral = np.hypot((d - 0.192) / 0.036, (y - 0.0330) / 0.0090)
    pelvic = np.hypot((d - 0.538) / 0.042, (y - 0.0300) / 0.0080)
    colour *= (1 - 0.22 * step(1.2, 0.6, pectoral) * (k > 3) - 0.18 * step(1.2, 0.6, pelvic) * (k > 3))[..., None]
    colour *= (1 - 0.18 * step(0.45, 0.10, round_) * np.interp(d, [0.62, 0.66, 0.715, 0.745], [0, 1, 1, 0]))[..., None]
    # The tail grows thin: it takes on the colour of its fin.
    return mix(colour, colour * (0.93, 0.91, 0.92), step(0.76, 0.90, d))


def paint_eye(attrs):
    """A large oval eye without lids: a wide dark pupil in a green iris."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = ramp(b, [-1, 0, 1], [(112, 132, 104), (82, 106, 86), (52, 70, 60)])
    colour = np.where((np.hypot(a * 1.05, b * 0.98) < 0.70)[..., None], (20, 28, 28), colour)
    colour = mix(colour, (48, 74, 66), 0.7 * (np.hypot(a * 1.05, b * 0.98) < 0.70) * step(-0.05, -0.55, b))
    colour = mix(colour, (206, 220, 212), 0.90 * (np.abs(a + 0.26) < 0.14) * (np.abs(b - 0.34) < 0.16))
    colour = np.where((rim > 0.92)[..., None], (44, 34, 32), colour)
    return np.where((rim > 1.06)[..., None], (104, 83, 73), colour)


def paint_fin(name, attrs, part):
    """Skin like the body's, with the streaks of the horny rays, darker towards the edge."""
    p, q = attrs[..., 0], attrs[..., 1]
    edge, _ = paintkit.polyline_distance(p, q, [point / LENGTH for point in part.outline])
    a, b = p * LENGTH, q * LENGTH
    under = name.endswith("_under")
    paired_fin = name.startswith("pe")
    base = (113, 92, 81) if under else (77, 62, 54) if paired_fin else (123, 100, 86)
    colour = np.broadcast_to(np.array(base, float), (*p.shape, 3)).copy()
    colour = hide(colour, a, b, {"dorsal": 61, "anal": 67, "caudal": 71}.get(name, 79 if "pectoral" in name else 83), 0.9)
    if paired_fin:
        streak = np.arctan2(q + 0.022, p + 0.034) * 30
    elif name == "caudal":
        streak = (a + (1.1 if name == "caudal" else 0) * b) * 13 + 0.8 * noise(a, b, 87)
    else:
        streak = (a + (-0.75 if name == "dorsal" else 0.75) * b) * 13
    flesh = 0.0
    if name == "caudal":
        flesh = step(0.0135, 0.0070, np.abs(q - axis(p) + 0.001)) * step(0.985, 0.93, p)
        colour = mix(colour, colour * 1.13, flesh)
        colour *= (1 - 0.13 * step(0.0024, 0.0008, np.abs(q - axis(p) + 0.0125)) * step(0.97, 0.94, p))[..., None]
        thread = np.abs(q - np.interp(p, [0.72, 0.79, 0.98], [0.0665, 0.0660, 0.0850])) * LENGTH * DENSITY
        colour *= (1 - 0.20 * (thread < 0.6) * (p < 0.965))[..., None]
    colour *= (1 + 0.050 * np.sin(streak * 2) * step(0.002, 0.012, edge) * (1 - flesh))[..., None]
    if paired_fin:  # the fleshy base, then the thin web
        colour = mix(colour, colour * 1.12, step(0.022, 0.006, p))
    colour = mix(colour, DARK, 0.50 * step(0.0060, 0.0008, edge + 0.004 * (noise(a * 2.6, b * 2.6, 89) - 0.5)) * (1 if not under else 0.85))
    hem = paintkit.cell_random(np.floor(a * 7), np.floor(b * 7), 93) > 0.35
    return mix(colour, (142, 124, 113), 0.38 * hem * step(0.0018, 0.0012, edge) * (np.abs(p) > 0.004))


def paint_flesh(attrs, floor):
    """Palate or floor of the mouth: rows of small teeth cross the gum behind the lip, the rest is bare flesh."""
    s, inwards = attrs[..., 0] * DENSITY, attrs[..., 1] * DENSITY
    back = s / 60
    if floor:
        colour = ramp(back + 0.012 * inwards, [0, 0.3, 0.7, 1.1], [(148, 116, 108), (190, 158, 147), (212, 184, 172), (206, 158, 148)])
    else:
        colour = ramp(back + 0.012 * inwards, [0, 0.3, 0.7, 1.1], [(116, 86, 80), (146, 106, 98), (188, 138, 128), (204, 148, 138)])
    colour = colour * (1 + 0.10 * (noise(s * 0.25, inwards * 0.25, 97) - 0.5) + 0.05 * np.sin(inwards * 0.9 + 0.1 * s))[..., None]
    colour = mix(colour, (72, 48, 46), 0.65 * step(3.0, 1.0, inwards))
    # Each row slants backwards into the mouth, its teeth one behind the other.
    slant = (s - 0.55 * inwards - (1.0 if floor else 4.5)) % 7.0
    rows = np.interp(s, [0, 12, 46, 54], [9, 15, 12, 5])
    gum = (inwards > 1.5) & (inwards < rows)
    colour = mix(colour, (112, 76, 70), 0.40 * gum)
    tooth = gum & (slant < 2.0) & ((inwards - 1.5) % 2.9 < 2.1)
    return np.where(tooth[..., None], np.array(TOOTH) * np.interp(inwards, [2, 15], [1.0, 0.86])[..., None], colour)


def paint_teeth(attrs):
    """Slender teeth with three points each, one row hanging and one standing."""
    s, row = np.floor(attrs[..., 0]), attrs[..., 1]
    lower = row > 8
    height = np.where(lower, row - 9, row)
    at = (s + np.where(lower, 4, 0)) % 8
    middle, flank = at == 3, (at == 1) | (at == 5)
    solid = (height < 1.2) | ((at > 0) & (at < 6) & (height < 3.0)) | (middle & (height < 6.9)) | (flank & (height < 5.0))
    colour = ramp(height, [0, 1.0, 1.6, 7], [(120, 84, 78), (138, 102, 94), (214, 206, 190), (240, 236, 226)])
    return colour, solid


def paint_gill(attrs):
    """A flap: skin, then the red blood-rich frill with its fringe cut out."""
    s, row, index, length, k = (attrs[..., i] for i in range(5))
    colour = ramp(row + 0.8 * (noise(s * 0.35, index * 3, 51) - 0.5), [0, 2.0, 4.6, 5.6, 6.6, 8], [(92, 72, 64), (122, 97, 86), (136, 106, 94), (140, 86, 76), FRILL, (164, 88, 77)])
    thread = (np.floor(s) + np.floor(index)) % 3
    colour = np.where((thread == 0)[..., None] & (row > 5.0)[..., None], colour * 0.88, colour)
    colour = np.where((thread == 1)[..., None] & (row > 5.6)[..., None], mix(colour, FRILL_PALE, 0.45), colour)
    colour = colour * (1 + 0.10 * (noise(s * 0.6, index * 7 + row * 0.3, 53) - 0.5))[..., None]
    fringe = 6.6 + 1.4 * (thread == 1) + 0.5 * noise(s * 0.5, index * 5, 55)
    return colour, row < fringe


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    girths = [np.hypot(*np.diff(ring[:, :2], axis=0).T).sum() for ring in RINGS]

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        colour[box][mask[box]] = painter(attrs[box])[mask[box]]
        alpha[mask] = True
    show("skin", lambda attrs: paint_skin(attrs, girths))
    show("eye", paint_eye)
    show("palate", lambda attrs: paint_flesh(attrs, False))
    show("floor", lambda attrs: paint_flesh(attrs, True))
    for island in ("dorsal", "anal", "caudal", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    px, py = LAYOUT["palate"]
    px = int(px + np.linalg.norm(np.diff([ring[LIP] for ring in RINGS[:HINGE + 1]], axis=0), axis=1).sum() * DENSITY) + 4
    colour[py:py + 30, px:px + 3] = ramp(np.arange(30), [0, 10, 30], [(172, 112, 104), (128, 70, 66), (74, 38, 38)])[:, None]
    alpha[py:py + 30, px:px + 3] = True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for island, painter in (("teeth", paint_teeth), ("gill", paint_gill)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        shown, solid = painter(attrs)
        colour[mask], alpha[mask] = shown[mask], solid[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations: a slow eel, its head nearly still.

ENDS = (0.0, *JOINTS, 1.0)
PLACES = [0, 0.15, 0.31, 0.50, 0.72, 0.86, 1.0]
CRUISE = (PLACES, [0.011, 0.006, 0.013, 0.029, 0.051, 0.068, 0.088])
GAPE = 42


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
    # animated positions count X the other way round
    clip.track("root", "position", lambda phase: (-LENGTH * np.interp(PIVOT, [0, JOINTS[0]], [swing(0.0, phase), swing(JOINTS[0], phase)]), 0.0, 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))

    # Hanging in mid-water: a faint slow wave, the pectoral fins trimming, a slow breath.
    idle = animkit.Clip(4.0, 40)
    undulate(idle, CRUISE, 1.05, 0.34)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (3.0 * sine(phase, 1, 60), 0, s * 6.0 * sine(phase, 1, 20)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, 0, s * 3.0 * sine(phase, 1, 100)))
    idle.rotate("jaw", lambda phase: (1.0 + 1.0 * sine(phase, 1), 0, 0))
    clips["idle"] = idle

    # Cruising, 0.3 lengths a second: one wave on the body, one beat in 1.7 seconds.
    swim = animkit.Clip(1.7, 34)
    undulate(swim, CRUISE, 1.00)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 8, s * (3 + 2.5 * sine(phase, 1, 90 - 90 * s))))
        swim.hold(f"pelvic_{side}", "rotation", (0, sign * 4, sign * 4))
    clips["swim"] = swim

    dart = animkit.Clip(0.5, 20)
    undulate(dart, (PLACES, [0.018, 0.010, 0.021, 0.043, 0.069, 0.088, 0.112]), 1.08)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 42, -sign * 8))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 16, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.75, 1))
    dart.hold("anal_fin", "scale", (1, 0.80, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: it writhes in slow beats.
    flop = animkit.Clip(2.0, 48)

    def curl(phase, lag=0.0):
        beat = sine(phase, 2, lag)
        return beat * (1.0 if beat > 0 else 0.35)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.36 + 0.55 * max(0.0, -curl(phase)), 0))
    for bone, degrees, lag in (("body", 6, 0), ("trunk", -10, 10), ("rear", -15, 30), ("tail", -17, 50), ("caudal_fin", -16, 70)):
        flop.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * curl(phase, l), 0))
    flop.rotate("jaw", lambda phase: (8 + 8 * sine(phase, 2, 40), 0, 0))
    flop.hold("pectoral_left", "rotation", (0, -30, 0))
    flop.hold("pectoral_left", "scale", (0.25, 1, 1))
    flop.hold("pelvic_left", "scale", (0.35, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 24 - 14 * max(0.0, curl(phase)), -12))
    clips["flop"] = flop

    # Holds the mouth wide open; the game blends it over the others for a bite.
    gape = animkit.Clip(1.0, 4)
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(3, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
