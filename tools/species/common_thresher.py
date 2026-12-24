"""Common thresher shark (Alopias vulpinus): model, texture and animations.

    python tools/species/common_thresher.py            writes the three asset files
    python tools/species/common_thresher.py --layout   writes a texture that shows the layout instead

A grown animal of 400 cm total length at real size: 16 units to the block, so 64 units from the snout to the tip of
the upper tail lobe, which is half of it. Proportions are shares of that length, `d` behind the tip of the snout and
`y` above the ground, measured on photographs of landed, stranded and leaping animals. Such a shark weighs about 160 kg.

Marks that tell it from the other two threshers: the white of the belly rises in a ragged patch above the base of the
pectoral fins, the eye is of moderate size, and there is a furrow at the corner of the mouth.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "common_thresher"
WIDTH, HEIGHT = 512, 512
DENSITY = 17  # texels per unit
MOUTH_DENSITY = 19
EYE_DENSITY = 32
LENGTH = 64.0


def z(d):
    return (d - 0.5) * LENGTH


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.0802, 0.0785, 0.0010),
    (0.004, 0.0870, 0.0745, 0.0080),
    (0.015, 0.0945, 0.0700, 0.0165),
    (0.024, 0.0990, 0.0672, 0.0215),
    (0.034, 0.1035, 0.0638, 0.0262),
    (0.049, 0.1095, 0.0535, 0.0320),
    (0.064, 0.1145, 0.0480, 0.0368),
    (0.088, 0.1215, 0.0415, 0.0415),
    (0.118, 0.1285, 0.0370, 0.0445),
    (0.155, 0.1350, 0.0350, 0.0460),
    (0.205, 0.1390, 0.0350, 0.0465),
    (0.255, 0.1385, 0.0360, 0.0445),
    (0.300, 0.1345, 0.0390, 0.0400),
    (0.350, 0.1270, 0.0435, 0.0338),
    (0.400, 0.1175, 0.0490, 0.0268),
    (0.445, 0.1085, 0.0535, 0.0205),
    (0.480, 0.1025, 0.0560, 0.0160),
    (0.503, 0.0995, 0.0565, 0.0132),  # the pit before the tail fin
])
JOINTS = (0.300, 0.445, 0.503, 0.635, 0.760, 0.880)  # body | rear | tail | the four pieces of the tail lobe
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The head is flat below and widest low down.
SNOUT_SHAPE = [(0.42, 0.050), (0.77, 0.200), (0.97, 0.42), (1.00, 0.62), (0.88, 0.81), (0.62, 0.940), (0.31, 0.990)]
HEAD_SHAPE = [(0.41, 0.030), (0.77, 0.160), (0.965, 0.37), (1.00, 0.63), (0.87, 0.81), (0.62, 0.935), (0.32, 0.988)]
BODY_SHAPE = [(0.39, 0.030), (0.73, 0.145), (0.94, 0.32), (1.00, 0.52), (0.92, 0.715), (0.69, 0.885), (0.36, 0.978)]
REAR_SHAPE = [(0.39, 0.040), (0.71, 0.160), (0.90, 0.33), (1.00, 0.52), (0.89, 0.70), (0.69, 0.860), (0.37, 0.970)]
POINTS = 9
WIDEST = 4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def shape_at(d):
    """The cross-section passes gradually from snout to head, trunk and stalk."""
    stops = [0.012, 0.045, 0.080, 0.155, 0.300, 0.400, 0.503]
    shapes = np.array([SNOUT_SHAPE, HEAD_SHAPE, HEAD_SHAPE, BODY_SHAPE, BODY_SHAPE, REAR_SHAPE, REAR_SHAPE])
    return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]


STATIONS = np.array(OUTLINE.at)
REAR, TAIL, CAUDAL = (int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS[:3])
# The mouth: its front runs along the ring LIP, whose points lie the further back the nearer they are to the
# corner; from there a slit along the line of points CORNER reaches the ring HINGE.
LIP, HINGE, CORNER = 4, 6, 5
BENT = {LIP - 1: (0, 0, 0, 0, 0.001, 0.003, 0.001, 0, 0), LIP: (0, 0, 0, 0.0005, 0.004, 0.0120, 0.0050, 0.0010, 0), LIP + 1: (0, 0, 0, 0, 0.001, 0.005, 0.002, 0, 0)}
MOUTH_LINE = {(LIP, 7): 0.0640, (LIP, 6): 0.0644, (LIP, 5): 0.0646, (LIP + 1, 5): 0.0640, (HINGE, 5): 0.0632}


def section(i):
    """Half ring across the body at a station, in units."""
    d, bent = STATIONS[i], BENT.get(i, (0,) * POINTS)
    points = [(0.0, 0.0), *shape_at(d), (0.0, 1.0)]
    # a point that lies further back also takes the height and width of that place
    ring = np.array([(fx * OUTLINE("w", d + b), top(d + b) - fy * (top(d + b) - bot(d + b)), d + b) for (fx, fy), b in zip(points, bent)])
    for (at, k), height in MOUTH_LINE.items():
        if at == i:
            ring[k, 1] = height
            if k == CORNER:  # the cheek above it stays full
                ring[k, 0] *= 1.08
    return ring * LENGTH - (0, 0, LENGTH / 2)


# On the blunt snout the skin runs outwards as much as backwards. The texture advances with the way along the
# flank instead of with the length, so that nothing smears there.
WAY = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(STATIONS), np.diff(OUTLINE("w", STATIONS))))]) * LENGTH

EYE = dict(d=0.0420, y=0.0810, long=0.0062, high=0.0060)  # half axes
EYE_RIM = 1.18


# The upper lobe of the tail, a blade that is thickest near its front edge, where the spine runs: height of that edge,
# depth below it and half thickness.
LOBE = Profile(("top", "deep", "w"), [
    (0.503, 0.0995, 0.0430, 0.0132),
    (0.540, 0.1205, 0.0635, 0.0118),
    (0.572, 0.1385, 0.0675, 0.0108),
    (0.635, 0.1665, 0.0580, 0.0088),
    (0.700, 0.1890, 0.0490, 0.0070),
    (0.760, 0.2065, 0.0420, 0.0056),
    (0.820, 0.2210, 0.0360, 0.0044),
    (0.880, 0.2325, 0.0295, 0.0032),
    (0.940, 0.2405, 0.0215, 0.0021),
    (1.000, 0.2445, 0.0030, 0.0005),
])
LOBE_SHAPE = [(0.0, 0.0), (1.0, 0.24), (0.62, 0.62), (0.0, 1.0)]  # share of the half thickness and of the depth
LOBE_SPLIT = 0.760  # lies on the texture in two pieces
NOTCH = 0.966  # the small cut in the lower edge before the tip


def lobe_ring(d):
    return np.array([(x * LOBE("w", d), LOBE("top", d) - y * LOBE("deep", d), d - 0.5) for x, y in LOBE_SHAPE]) * LENGTH


ROOT = (0, 0, 1, 1, 1, 2, 2, 3, 3)  # to which point of the lobe's first ring each point of the last ring of the skin runs


def lobe_flat():
    """The lobe laid straight for the texture: the way along its middle line, and the distance from that line."""
    middle = LOBE("top", LOBE.at) - LOBE("deep", LOBE.at) / 2
    slope = np.arctan(np.gradient(middle, LOBE.at))
    way = np.concatenate([[0], np.cumsum(np.hypot(np.diff(LOBE.at), np.diff(middle)))])
    flat = {}
    for d, m, a, s in zip(LOBE.at, middle, slope, way):
        off = lobe_ring(d)[:, 1] - m * LENGTH
        if d == LOBE.at[0]:  # where it takes over from the round stalk the skin is unrolled
            ring = section(CAUDAL)
            off = (0.5 - Loft.share(ring)) * np.hypot(*np.diff(ring[:, :2], axis=0).T).sum()
        flat[float(d)] = np.stack([s * LENGTH + off * np.sin(a), -off * np.cos(a)], axis=1) * DENSITY
    return flat


LOBE_FLAT = lobe_flat()


def pack(sizes, gap=4):
    """Finds each part of the texture a place, the largest first: as high up as possible, then as far left."""
    taken, places = np.zeros((HEIGHT + 1, WIDTH + 1), bool), {}
    for name, (w, h) in sorted(sizes.items(), key=lambda item: (-item[1][1] * item[1][0], item[0])):
        w, h = int(np.ceil(w)) + gap, int(np.ceil(h)) + gap
        total = np.pad(taken[:HEIGHT, :WIDTH].astype(int).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        used = total[h:, w:] - total[:-h, w:] - total[h:, :-w] + total[:-h, :-w]
        ys, xs = np.nonzero(used == 0)
        if not len(ys):
            raise ValueError(f"no room on the texture for {name}, {w} x {h}")
        places[name] = (int(xs[0]) + gap // 2, int(ys[0]) + gap // 2)
        taken[ys[0]:ys[0] + h, xs[0]:xs[0] + w] = True
    return places


class Wedge:
    """A stiff shark's fin: a sheet with an outline of its own geometry, thick in the middle of its base and
    running out sharp. Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, outline, turn=0, droop=0.0):
        self.points = {name: np.array(point) * LENGTH for name, point in points.items()}
        turn = np.radians(turn)  # a swept fin lies along the texture instead of across it
        self.flat = {name: (p * np.cos(turn) - q * np.sin(turn), p * np.sin(turn) + q * np.cos(turn)) for name, (p, q, _) in self.points.items()}
        self.droop = droop / LENGTH  # how far the fin bows down on its way outwards
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline = [self.points[name][:2] for name in outline.split()]
        every = np.array(list(self.flat.values()))
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def uv(self, name, corner):
        p, q = self.flat[name]
        return corner[0] + (p - self.low[0]) * DENSITY, corner[1] + (self.high[1] - q) * DENSITY

    def place(self, name, frame, side):
        origin, p_axis, q_axis, normal = frame
        p, q, h = self.points[name]
        return origin + p * p_axis + q * q_axis + (side * h - self.droop * max(p, 0) ** 2) * normal

    def add_to(self, mesh, frame, corner, island, sides=(1, -1), mirror=False, borrowed=False, far=False):
        flip = np.array([-1.0 if mirror else 1.0, 1, 1])
        for index, side in enumerate(sides):
            for names in self.far_faces if far else self.faces:
                if index and not any(self.points[n][2] for n in names):
                    continue  # without thickness both sides would lie in one plane and flicker
                # Both sides of a bowed quad must be folded along the same diagonal, or one shows through the other.
                if np.dot(newell([self.place(n, frame, 0 if far else side) * flip for n in names]), frame[3] * side * flip) < 0:
                    names = [names[0], *names[:0:-1]]
                mesh.add([self.place(n, frame, 0 if far else side) * flip for n in names], [self.uv(n, corner) for n in names], outward=frame[3] * side * flip,
                         island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names], mirrored=mirror or borrowed or index > 0)


def edge_points(points):
    return {f"E{i}": (*point, 0.0) for i, point in enumerate(points, 1)}


def fins():
    sink = 0.006
    back = lambda d, h: (d, float(top(d)) - sink, h)
    over = lambda *points: [(d, float(top(d)) + height) for d, height in points]
    belly = lambda d, h: (d, float(bot(d)) + sink, h)
    under = lambda *points: [(d, float(bot(d)) - depth) for d, depth in points]
    # High and upright, half way between pectoral and pelvic fins.
    dorsal_1 = {"F": back(0.226, 0.0), "M": back(0.256, 0.0042), "R": back(0.280, 0.0016), "T": (0.2670, float(top(0.267)) + 0.039, 0.0016),
                **edge_points(over((0.2385, 0.0215), (0.2520, 0.0445), (0.2650, 0.0625), (0.2750, 0.0705), (0.2810, 0.0695), (0.2800, 0.0520), (0.2780, 0.0300), (0.2805, 0.0130), (0.2950, 0.0045), (0.2890, 0.0010)))}
    dorsal_2 = {"F": back(0.421, 0.0), "R": back(0.437, 0.0), **edge_points(over((0.4290, 0.0075), (0.4360, 0.0095), (0.4390, 0.0040), (0.4510, 0.0030), (0.4450, 0.0002)))}
    anal = {"F": belly(0.434, 0.0), "R": belly(0.449, 0.0), **edge_points(under((0.4420, 0.0085), (0.4500, 0.0120), (0.4510, 0.0050), (0.4610, 0.0035), (0.4560, 0.0002)))}
    lower = {"A": (0.502, 0.0700, 0.0), "M": (0.529, 0.0490, 0.0030), "B": (0.566, 0.0820, 0.0),
             **edge_points([(0.4970, 0.0580), (0.5120, 0.0450), (0.5330, 0.0245), (0.5510, 0.0090), (0.5565, 0.0085), (0.5545, 0.0260), (0.5535, 0.0440), (0.5595, 0.0590), (0.5740, 0.0740)])}
    # Paired fins: p runs outwards from the flank, q forwards, so that the leading edge is on top of the picture.
    # The pectorals are sickles as long as the head and half as much again, running out in a narrow point.
    pectoral = {"B0": (-0.016, 0.002, 0.0), "B1": (-0.016, -0.022, 0.0042), "B2": (-0.016, -0.046, 0.0022), "M": (0.045, -0.034, 0.0024), "T": (0.108, -0.0655, 0.0011),
                **edge_points([(0.038, -0.0060), (0.080, -0.0230), (0.114, -0.0470), (0.137, -0.0730), (0.1475, -0.0930), (0.1480, -0.1000), (0.1420, -0.1010), (0.120, -0.0880), (0.084, -0.0710), (0.047, -0.0600),
                               (0.026, -0.0610), (0.012, -0.0700), (0.004, -0.0690), (-0.002, -0.0520)])}
    pelvic = {"B0": (-0.012, 0.002, 0.0), "B1": (-0.012, -0.018, 0.0022), "B2": (-0.012, -0.040, 0.0013), "M": (0.021, -0.029, 0.0013),
              **edge_points([(0.021, -0.0080), (0.046, -0.0290), (0.0570, -0.0450), (0.0550, -0.0500), (0.0270, -0.0460), (0.011, -0.0600), (0.003, -0.0590)])}
    return {
        "dorsal_1": Wedge(dorsal_1, ["F E1 M", "M E1 E2 T", "T E2 E3 E4", "T E4 E5 E6", "M T E6 E7", "M E7 R", "R E7 E8", "R E8 E9 E10"], ["F E2 E6 R", "E2 E4 E5 E6", "R E6 E8 E9"], "F E1 E2 E3 E4 E5 E6 E7 E8 E9 E10"),
        "dorsal_2": Wedge(dorsal_2, ["F E1 E3 R", "E1 E2 E3", "R E3 E4 E5"], ["F E1 E2 R"], "F E1 E2 E3 E4 E5"),
        "anal": Wedge(anal, ["F E1 E3 R", "E1 E2 E3", "R E3 E4 E5"], ["F E1 E2 R"], "F E1 E2 E3 E4 E5"),
        "lower": Wedge(lower, ["A E1 E2 M", "M E2 E3 E7", "E3 E4 E5 E6", "E3 E6 E7", "M E7 E8 E9", "A M E9 B"], ["A E1 E3 E7", "E3 E4 E5 E7", "A E7 E9 B"], "E1 E2 E3 E4 E5 E6 E7 E8 E9"),
        "pectoral": Wedge(pectoral, ["B0 E1 M B1", "M E1 E2", "M E2 T", "T E2 E3 E4", "T E4 E5", "T E5 E6 E7", "T E7 E8", "M T E8 E9", "M E9 E10", "B1 M E10 E11", "B1 E11 B2", "B2 E11 E12 E13", "B2 E13 E14"],
                          ["B0 E2 E9 B2", "E2 E4 E7 E9", "E4 E5 E6 E7", "B2 E9 E10 E11", "B2 E11 E12 E13"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12 E13 E14", turn=33, droop=0.45),
        "pelvic": Wedge(pelvic, ["B0 E1 M B1", "M E1 E2 E3", "M E3 E4 E5", "B1 M E5 B2", "B2 E5 E6 E7"], ["B0 E2 E4 B2", "B2 E4 E6 E7"], "B0 E1 E2 E3 E4 E5 E6 E7", turn=35),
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


PECTORAL = paired(0.130, 0.0400, 0.0530, 13.2, 6.0)
PELVIC = paired(0.345, 0.0215, 0.0600, 33.0, 2.0)


def eye_frame():
    """Centre of the right eye on its face of the head, that face's normal, and the directions along and up in it."""
    a, b = section(LIP), section(LIP + 1)
    centre, normal, _, _ = frame_of([a[WIDEST - 1], b[WIDEST - 1], b[WIDEST], a[WIDEST]])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, EYE["y"] * LENGTH, z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    along = unit(np.array([0, 0.0, 1.0]) - normal * normal[2])
    up = np.cross(along, normal)
    return spot, normal, along, up if up[1] > 0 else -up


def add_mouth(model, rings):
    """Palate, throat and upper teeth in the head, the floor of the mouth and its teeth on the lower jaw."""
    head, jaw = model.mesh("body"), model.mesh("jaw")
    order = list(range(POINTS - 1, CORNER - 1, -1))  # from the middle to the corner
    lip = [rings[LIP][k] for k in order]
    hinge = [rings[HINGE][k] for k in order]
    way = np.concatenate([[0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(lip, lip[1:])])])
    px, py = LAYOUT["mouth"]
    tx, ty = LAYOUT["teeth"]
    roof_y = float(lip[-1][1]) + 0.22
    # rows of points from the lip into the mouth, each with its row on the texture
    roof = [np.array([p[0] * 0.82, roof_y, p[2] + 0.30]) for p in lip]
    roof_back = [np.array([p[0] * 0.80, roof_y - 0.06, z(STATIONS[HINGE]) - 0.10]) for p in hinge]
    floor = [np.array([p[0] * 0.84, p[1] + rise, p[2] + 0.28]) for p, rise in zip(lip, (0.16, 0.16, 0.18, 0.10))]
    floor_back = [np.array([p[0] * 0.84, p[1] + rise, z(STATIONS[HINGE]) - 0.18]) for p, rise in zip(hinge, (0.72, 0.68, 0.48, 0.05))]
    middle = rings[LIP + 1][CORNER]

    def uv(j, row, below):
        return px + 0.5 + float(np.interp(j, range(len(way)), way)) * MOUTH_DENSITY, py + (38 if below else 0) + row
    for side in (1, -1):
        flip = np.array([side, 1, 1])

        def add(mesh, points, uvs, below, **more):
            facing = (0, 1, 0) if below else (0, -1, 0)
            mesh.add([p * flip for p in points], uvs, outward=facing, island="mouth", attrs=[(u - px, v - py) for u, v in uvs], mirrored=side < 0, **more)
        for mesh, near, far, below in ((head, roof, roof_back, False), (jaw, floor, floor_back, True)):
            for a in range(3):
                add(mesh, [lip[a], lip[a + 1], near[a + 1], near[a]], [uv(a, 0, below), uv(a + 1, 0, below), uv(a + 1, 10, below), uv(a, 10, below)], below)
                add(mesh, [near[a], near[a + 1], far[a + 1], far[a]], [uv(a, 10, below), uv(a + 1, 10, below), uv(a + 1, 34, below), uv(a, 34, below)], below)
            for points in ([lip[3], middle, far[3], near[3]], [middle, hinge[3], far[3]]):  # beside the slit
                mesh.add([p * flip for p in points], [uv(2 + n / 4, 6 + 6 * n, below) for n in range(len(points))], outward=(0, 1 if below else -1, 0), island="mouth", mirrored=True)
        side_x, deep = hinge[3][0] * 0.86, float(rings[HINGE][-1, 1])
        throat = [(0, roof_y + 0.1, z(STATIONS[HINGE]) - 0.12), (side_x, roof_y + 0.1, z(STATIONS[HINGE]) - 0.12), (side_x * 0.80, deep + 0.45, z(STATIONS[HINGE]) - 0.12), (0, deep + 0.12, z(STATIONS[HINGE]) - 0.12)]
        head.add([np.asarray(p) * flip for p in throat], [uv(j, r, False) for j, r in ((0, 34), (2, 34), (2, 36), (0, 36))], outward=(0, 0, -1), island="mouth", mirrored=True)
        # Upper teeth hang behind the lip, lower ones stand on theirs; both lie hidden while the mouth is shut.
        for mesh, base, tip, row in ((head, (0.97, 0.28, 0.10), (0.95, -0.03, 0.15), 0), (jaw, (0.97, 0.00, 0.06), (0.94, 0.20, 0.18), 10)):
            for a in range(2):
                quad = [(lip[a], base), (lip[a + 1], base), (lip[a + 1], tip), (lip[a], tip)]
                points = [np.array([p[0] * s, p[1] + rise, p[2] + deep]) * flip for p, (s, rise, deep) in quad]
                places = [(tx + 0.5 + way[a + m] * MOUTH_DENSITY, ty + row + r) for m, r in ((0, 0), (1, 0), (1, 6), (0, 6))]
                mesh.add(points, places, outward=(0, 0, -1), island="teeth", attrs=[(u - tx, v - ty) for u, v in places], mirrored=side < 0)


SPINE = ("body", "rear", "tail", "caudal_fin", "caudal_middle", "caudal_rear", "caudal_tip")
LOBE_BONES = SPINE[3:]


def middle_of(d):
    if d > JOINTS[2]:
        return 0.0, float(LOBE("top", d) - LOBE("deep", d) / 2) * LENGTH, z(d)
    return 0.0, float(top(d) + bot(d)) / 2 * LENGTH, z(d)


def add_lobe(model):
    """The upper lobe of the tail: a closed blade in four pieces, so that it can swing like a whip."""
    stations = [float(d) for d in LOBE.at]
    first = {piece: np.concatenate([flat for d, flat in LOBE_FLAT.items() if (d >= LOBE_SPLIT if piece == "lobe_tip" else d <= LOBE_SPLIT)]).min(axis=0) for piece in ("lobe", "lobe_tip")}

    def place(d, k, piece):
        return LOBE_FLAT[d][k] - first[piece] + LAYOUT[piece]

    def attributes(d, k):
        ring = lobe_ring(d)
        return d, ring[k, 1] / LENGTH, LOBE_SHAPE[k][1]

    def bar(mesh, a, b, points, borrowed):
        piece = "lobe" if b <= LOBE_SPLIT else "lobe_tip"
        ra, rb = lobe_ring(a), lobe_ring(b)
        inside = np.mean([ra[0], ra[-1], rb[0], rb[-1]], axis=0)
        for k, m in zip(points, points[1:]):
            corners = [(a, ra, k), (b, rb, k), (b, rb, m), (a, ra, m)]
            for side in (1, -1):
                mesh.add([ring[j] * (side, 1, 1) for _, ring, j in corners], [place(d, j, piece) for d, _, j in corners], inside=inside,
                         island=piece, attrs=[attributes(d, j) for d, _, j in corners], mirrored=borrowed or side < 0)

    # From the round stalk to the blade: a ring of nine points narrows to one of four.
    stalk, blade, d, e = section(CAUDAL), lobe_ring(stations[1]), *stations[:2]
    inside = (0, (stalk[0, 1] + stalk[-1, 1]) / 2, (stalk[0, 2] + blade[0, 2]) / 2)
    for mesh, points in ((model.mesh(LOBE_BONES[0]), range(POINTS)), (model.far.setdefault(LOBE_BONES[0], Mesh()), (0, 2, WIDEST, 6, 8))):
        for k, m in zip(points, list(points)[1:]):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (stalk[k], blade[ROOT[k]], blade[ROOT[m]], stalk[m])], [place(d, k, "lobe"), place(e, ROOT[k], "lobe"), place(e, ROOT[m], "lobe"), place(d, m, "lobe")],
                         inside=inside, island="lobe", attrs=[(d, stalk[k, 1] / LENGTH, 0), attributes(e, ROOT[k]), attributes(e, ROOT[m]), (d, stalk[m, 1] / LENGTH, 0)], mirrored=side < 0 or len(points) < POINTS)

    ends = (*JOINTS[2:], 1.0)
    for bone, start, end in zip(LOBE_BONES, ends, ends[1:]):
        own = [d for d in stations[1:] if start - 1e-6 <= d <= end + 1e-6]
        for a, b in zip(own, own[1:]):
            bar(model.mesh(bone), a, b, (0, 1, 2, 3), False)
        bar(model.far.setdefault(bone, Mesh()), own[0], own[-1], (0, 1, 3), True)
        if start > 0.51:  # a slim tongue reaches into the piece in front and fills the gap that a bend opens
            ring, piece = lobe_ring(start), "lobe" if start < LOBE_SPLIT else "lobe_tip"
            reach = 1.1 * LOBE("w", start) * LENGTH
            slope = (LOBE("top", start) - LOBE("top", start - 0.03)) / 0.03
            tongue = ring * (0.55, 1, 1) - (0, reach * slope, reach)
            tongue[:, 1] = ring[:, 1].mean() - reach * slope + (ring[:, 1] - ring[:, 1].mean()) * 0.97
            for k in range(3):
                for side in (1, -1):
                    model.mesh(bone).add([p * (side, 1, 1) for p in (tongue[k], ring[k], ring[k + 1], tongue[k + 1])],
                                         [place(start, k, piece) + (3, 0), place(start, k, piece), place(start, k + 1, piece), place(start, k + 1, piece) + (3, 0)],
                                         inside=ring.mean(axis=0) * (0, 1, 1), island=piece, mirrored=True)


def build():
    global LAYOUT
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, middle_of(0.25)[1], 0))
    meshes = [model.bone("body", "root", middle_of(0.20))]
    for name, parent, d in zip(SPINE[1:], SPINE, JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    body = meshes[0]
    rings = [section(i) for i in range(len(STATIONS))]
    jaw = model.bone("jaw", "body", (0, rings[HINGE][CORNER, 1], rings[HINGE][CORNER, 2]))
    parts = fins()
    for name, parent, part in (("dorsal_fin_1", "body", "dorsal_1"), ("dorsal_fin_2", "rear", "dorsal_2"), ("anal_fin", "rear", "anal")):
        d, y = parts[part].points["F"][:2] / LENGTH
        model.bone(name, parent, (0, y * LENGTH, z(d)))
    for name, parent, frame in (("pectoral", "body", PECTORAL), ("pelvic", "rear", PELVIC)):
        model.bone(f"{name}_left", parent, frame[0] * (-1, 1, 1))
        model.bone(f"{name}_right", parent, frame[0])

    # The skin is two pieces on the texture, so the ring between them is there twice.
    joints = (0, REAR + 1, TAIL + 1, CAUDAL + 1)
    source = [*range(REAR + 1), *range(REAR, CAUDAL + 1)]
    pieces = {"skin": slice(0, joints[1]), "skin_back": slice(joints[1], len(source))}
    loft = Loft([rings[i] for i in source], DENSITY, anchor=WIDEST)
    for flat, i in zip(loft.flat, source):
        flat[:, 0] = (WAY[i] + rings[i][:, 2] - z(STATIONS[i])) * DENSITY
    sizes = {name: np.ptp(np.concatenate(loft.flat[piece]), axis=0) + 1 for name, piece in pieces.items()}
    sizes |= {"mouth": (42, 74), "teeth": (42, 18),
             "eye": 2 * np.array([EYE["long"], EYE["high"]]) * LENGTH * EYE_RIM * EYE_DENSITY + 2}
    for piece in ("lobe", "lobe_tip"):
        sizes[piece] = np.ptp(np.concatenate([flat for d, flat in LOBE_FLAT.items() if (d >= LOBE_SPLIT if piece == "lobe_tip" else d <= LOBE_SPLIT)]), axis=0) + 1
    for name, part in parts.items():
        for island in (name, f"{name}_under") if name in ("pectoral", "pelvic") else (name,):
            sizes[island] = (part.high - part.low) * DENSITY + 1
    LAYOUT = pack(sizes)
    corner = np.zeros(2)
    for name, piece in pieces.items():
        shift = np.array(LAYOUT[name]) - np.concatenate(loft.flat[piece]).min(axis=0)
        loft.flat[piece] = [flat + shift for flat in loft.flat[piece]]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        if i + 1 == joints[1]:
            continue
        pair = loft.rings[i:i + 2]
        inside = (0, np.mean([ring[[0, -1], 1].mean() for ring in pair]), np.mean([p[2] for p in points]))
        mesh = jaw if LIP <= i < HINGE and k >= CORNER else meshes[sum(i >= first for first in joints[1:])]
        skin(mesh, points, flat, attrs, side, inside)
    add_mouth(model, rings)

    for side in (1, -1):  # front of the snout
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 8)):
            body.add([rings[0][j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (0.6, 0) for j in corners], outward=(0, 0, -1), island="skin",
                     attrs=[(*rings[0][j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends. It is
    # rounded about the pivot like a ball joint, so that it stays below the skin of the part in front.
    for index, mesh, height in zip(joints[1:], meshes[1:], (0.90, 0.90, 0.90)):
        ring = loft.rings[index]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.42 * (ring[0, 1] - centre[1])
        front = (ring - centre) * (0.86, height, 1)
        sleeve = Loft([front + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] + (DENSITY * reach * (-1 if index == joints[3] else 1), 0), loft.flat[index]]  # shows the skin beside it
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
    outer, inner = [eye_point(1.0, a, -0.03) for a in angles], [eye_point(0.70, a, 0.11) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, joints[1] - 1), "rear": (joints[1], joints[2]), "tail": (joints[2], joints[3])},
                  mouth=0, lip=WIDEST, eye=[eye_point(1.0, a, 0.08)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0078)
    add_lobe(model)

    upright_frame = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("lower", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), upright_frame, LAYOUT[name], name, sides=(1,) if name in ("dorsal_2", "anal") else (1, -1))
        parts[name].add_to(model.far.setdefault(bone, Mesh()), upright_frame, LAYOUT[name], name, sides=(1,), borrowed=True, far=True)
    for name, frame in (("pectoral", PECTORAL), ("pelvic", PELVIC)):
        for side in ("right", "left"):
            bone, mirror = f"{name}_{side}", side == "left"
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[name], name, sides=(1,), mirror=mirror)
            parts[name].add_to(model.mesh(bone), frame, LAYOUT[f"{name}_under"], f"{name}_under", sides=(-1,), mirror=mirror)
            parts[name].add_to(model.far.setdefault(bone, Mesh()), frame, LAYOUT[name], name, sides=(1,), mirror=mirror, borrowed=True, far=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

# Dark purplish grey on the back, a coppery gleam along the upper flank, silver below it, and a white that ends in a
# ragged edge. A flank that faces east or west is drawn at half its brightness, so the flank is painted light.
RIDGE, BACK, COPPER, SILVER, TEAL = (58, 60, 80), (76, 76, 97), (152, 136, 140), (182, 184, 192), (164, 180, 194)
WHITE, SHADE, FIN = (246, 247, 247), (74, 72, 90), (64, 66, 84)
GILLS = (0.1030, 0.1115, 0.1195, 0.1275, 0.1350)


def hide(colour, a, b, seed, strength=1.0):
    """The skin looks smooth from a distance: only a soft cloudiness and the finest grain. `a`, `b` in units."""
    cloud = 0.6 * noise(a * 0.45, b * 0.7, seed) + 0.4 * noise(a * 1.3, b * 1.6, seed + 1)
    grain = paintkit.cell_random(np.floor(a * DENSITY / 2), np.floor(b * DENSITY / 2), seed + 2)
    return colour * (1 + strength * (0.11 * (cloud - 0.5) + 0.035 * (grain - 0.5)))[..., None]


def bump(d, *points):
    return np.interp(d, [p[0] for p in points], [p[1] for p in points])


def white_from(d):
    """How far below the back, as a share of the depth, the white begins. It rises steeply above the pectoral fin."""
    return bump(d, (0, 0.86), (0.020, 0.90), (0.034, 0.80), (0.050, 0.72), (0.075, 0.70), (0.100, 0.76), (0.126, 0.78), (0.136, 0.66), (0.142, 0.49), (0.160, 0.455), (0.180, 0.48),
                (0.205, 0.56), (0.240, 0.64), (0.280, 0.71), (0.315, 0.76), (0.335, 0.70), (0.352, 0.60), (0.375, 0.62), (0.392, 0.76), (0.415, 0.82), (0.440, 0.88), (0.475, 0.98), (0.5, 1.3))


def paint_skin(attrs, girths):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, x, y = d / LENGTH + 0.5, x / LENGTH, y / LENGTH
    round_ = t * np.interp(d, STATIONS, girths)  # way from the middle of the back, in units
    along = np.interp(d, STATIONS, WAY)
    low = (top(d) - y) / (top(d) - bot(d))  # 0 on the back, 1 on the belly

    waver = 0.05 * (noise(along * 0.35, round_ * 0.5, 5) - 0.5)
    colour = ramp(low + waver, [0.0, 0.10, 0.24, 0.38, 0.52, 0.72, 1.0], [RIDGE, BACK, (102, 95, 113), COPPER, SILVER, TEAL, (160, 170, 182)])
    # The head and the shoulder above the gills are darker, and duller than the flank.
    hood = bump(d, (0.0, 1.0), (0.10, 1.0), (0.135, 0.85), (0.165, 0.0)) * step(0.80, 0.52, low)
    head = ramp(low, [0.0, 0.25, 0.50, 0.75, 1.0], [RIDGE, (74, 72, 88), (98, 90, 102), (134, 126, 134), (150, 146, 152)])
    colour = mix(colour, head, 0.85 * hood)
    gleam = np.cos(np.pi / 2 * np.clip(np.abs(low - 0.34) / 0.10, 0, 1)) ** 2 * bump(d, (0.05, 0), (0.10, 0.7), (0.20, 1), (0.36, 1), (0.46, 0.3), (0.50, 0))
    colour = mix(colour, (202, 178, 172), 0.40 * gleam * (0.6 + 0.8 * noise(along * 0.4, round_, 21)))
    colour = mix(colour, SHADE, 0.55 * step(0.034, 0.012, np.hypot((d - 0.121), (low - 0.60) * 0.085)))
    # Behind the pelvic fins the whole stalk is dark.
    colour = mix(colour, ramp(low, [0, 0.3, 0.6, 1.0], [RIDGE, (92, 90, 106), (142, 134, 140), (112, 112, 126)]), 0.8 * step(0.40, 0.48, d))

    # The white and its ragged edge: coarse tongues, finer teeth, and islands of either colour in the other.
    rough = bump(d, (0.05, 0.10), (0.12, 0.35), (0.14, 0.8), (0.20, 1.0), (0.46, 1.25))
    edge = low - white_from(d) - rough * (0.13 * (noise(along * 0.75, round_ * 0.75, 31) - 0.5) + 0.12 * (noise(along * 1.9, round_ * 2.4, 32) - 0.5))
    spots = noise(along * 1.15 + 7, round_ * 1.5, 34)
    edge += 0.22 * step(0.66, 0.84, spots) * step(0.27, 0.32, d) * step(0.49, 0.46, d) * step(0.26, 0.10, np.abs(edge)) - 0.24 * step(0.28, 0.14, spots) * step(0.21, 0.27, d)
    soft = bump(d, (0, 0.07), (0.10, 0.05), (0.14, 0.014), (0.5, 0.014))
    white = step(-1, 1, edge / soft)
    pale = ramp(low, [0.40, 0.65, 1.0], [(232, 234, 236), (242, 243, 243), WHITE])
    colour = hide(mix(colour, pale, white), along, round_, 11)
    # Below the snout the skin is dusky up to the mouth.
    colour = mix(colour, (112, 108, 122), 0.75 * step(0.026, 0.012, d) * step(0.55, 0.85, low))

    # Socket of the eye: a thin darker ring round the pale rim.
    lid = np.hypot((d - EYE["d"]) / EYE["long"], (y - EYE["y"]) / EYE["high"])
    colour = mix(colour, (52, 52, 68), 0.45 * step(1.75, 1.25, lid))
    nostril, _ = paintkit.polyline_distance(d, y, [(0.0175, 0.0762), (0.0195, 0.0742), (0.0220, 0.0735)])
    colour = mix(colour, (48, 48, 60), 0.75 * step(0.0011, 0.0005, nostril))

    # Mouth: the dark line of the lips where the jaw parts from the head, and the furrow behind its corner.
    lip = np.interp(k, [5, 6, 7, 8], [STATIONS[LIP] + BENT[LIP][n] for n in (5, 6, 7, 8)])
    front = np.abs(d - lip) + 9 * (k < 5)
    slit = np.where((d > STATIONS[LIP] + BENT[LIP][5] * (k < 5)) & (d > lip) & (d < STATIONS[HINGE]), np.abs(k - 5) * 0.016, 9)
    shut = np.minimum(front, slit)
    colour = mix(colour, (196, 186, 190), 0.55 * step(0.0036, 0.0016, shut))
    colour = mix(colour, (54, 46, 56), 0.90 * step(0.0014, 0.0007, shut))
    furrow, _ = paintkit.polyline_distance(d, y, [(0.0580, 0.0655), (0.0625, 0.0648), (0.0655, 0.0628), (0.0665, 0.0598)])
    colour = mix(colour, (70, 60, 70), 0.55 * step(0.0013, 0.0006, furrow))

    # Five short gill slits, the last two above the base of the pectoral fin.
    for i, at in enumerate(GILLS):
        base, height = (0.0560, 0.0550, 0.0550, 0.0570, 0.0600)[i], (0.0175, 0.0200, 0.0205, 0.0190, 0.0165)[i]
        rise = (y - base) / height
        curve = at + (0.0010, 0.0018, 0.0026, 0.0034, 0.0042)[i] * np.clip(rise, 0, 1)
        inside = (rise > 0) & (rise < 1)
        ends = np.sin(np.pi * np.clip(rise, 0, 1)) ** 0.5
        colour = mix(colour, (212, 208, 212), 0.60 * inside * (d < curve - 0.0006) * (d > curve - 0.0030 * ends))
        colour = mix(colour, (44, 42, 56), 0.88 * inside * step(0.0013, 0.0006, np.abs(d - curve - 0.0002) / np.maximum(ends, 0.35)))

    # Soft shadow at the foot of the fins.
    pectoral = np.hypot((d - 0.153) / 0.032, (y - 0.0500) / 0.0055)
    pelvic = np.hypot((d - 0.362) / 0.024, (y - 0.0590) / 0.0045)
    colour *= (1 - 0.18 * np.maximum(step(1.3, 0.6, pectoral), step(1.3, 0.6, pelvic)) * (k > 3))[..., None]
    on_back = bump(d, (0.222, 0), (0.240, 1), (0.275, 1), (0.290, 0))
    colour *= (1 - 0.15 * step(0.9, 0.10, round_) * on_back)[..., None]
    # The pit before the tail fin is a dark crescent.
    colour *= (1 - 0.32 * step(0.0036, 0.0010, np.abs(d - 0.503)) * step(0.34, 0.16, low))[..., None]
    return mix(colour, lobe_colour(d, y), step(0.472, 0.502, d))


def paint_eye(attrs):
    """A round eye of moderate size, nearly all of it dark pupil, in a grey iris and a pale rim."""
    a, b = attrs[..., 0] / EYE["long"], attrs[..., 1] / EYE["high"]
    rim = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.1, 0.8], [(176, 176, 180), (146, 148, 156), (100, 102, 114)])
    colour = np.where((rim < 0.62)[..., None], (14, 16, 24), colour)
    colour = mix(colour, (232, 238, 244), 0.92 * (np.maximum(np.abs(a + 0.26), np.abs(b - 0.32)) < 0.14))
    colour = np.where((rim > 0.88)[..., None], (38, 40, 54), colour)
    return np.where((rim > 1.04)[..., None], (122, 116, 128), colour)


def lobe_colour(d, y):
    """The colours of the flank run on over the upper lobe, darker along its edges and towards the tip."""
    across = (LOBE("top", d) - y) / LOBE("deep", d)
    a, b = d * LENGTH, y * LENGTH
    colour = ramp(across + 0.10 * (noise(a * 0.5, b * 0.8, 41) - 0.5), [0.0, 0.12, 0.32, 0.55, 0.80, 0.95, 1.05],
                  [RIDGE, (84, 82, 98), (144, 132, 138), (166, 166, 176), (144, 150, 164), (92, 92, 108), (74, 74, 92)])
    colour = mix(colour, FIN, bump(d, (0.70, 0.0), (0.90, 0.35), (1.0, 0.75)))
    return hide(colour, a, b, 45)


def paint_lobe(attrs):
    d, y, across = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    colour = lobe_colour(d, y)
    # A narrow cut that slants forwards, and behind it the small end lobe.
    notch = (across > 0.45) & (np.abs(d - NOTCH - 0.004 * (across - 1)) < 0.0012 + 0.0032 * (across - 0.45) / 0.55)
    return colour, ~notch


def paint_fin(name, attrs, part):
    p, q = attrs[..., 0], attrs[..., 1]
    a, b = p * LENGTH, q * LENGTH
    points = {key: point[:2] / LENGTH for key, point in part.points.items()}
    line = lambda names: paintkit.polyline_distance(p, q, [points[n] for n in names.split()])[0]
    tip = lambda key: np.hypot(p - points[key][0], q - points[key][1])
    ragged = 0.006 * (noise(a * 1.1, b * 1.1, 89) - 0.5)
    if name == "dorsal_1":
        height = (q - points["F"][1]) / (points["E4"][1] - points["F"][1])
        colour = ramp(height, [0.0, 0.3, 0.8, 1.0], [(78, 77, 97), (98, 96, 114), (90, 90, 108), (68, 70, 86)])
        colour = mix(colour, (52, 54, 70), 0.6 * step(0.007, 0.0015, line("F E1 E2 E3 E4")))
        colour = mix(colour, (52, 54, 70), 0.5 * step(0.005, 0.001, line("E5 E6 E7 E8 E9")))
        return hide(colour, a, b, 61)
    if name in ("dorsal_2", "anal"):
        return hide(np.broadcast_to(np.array(FIN if name == "dorsal_2" else (96, 94, 108), float), (*p.shape, 3)), a, b, 67)
    if name == "lower":
        colour = mix(lobe_colour(p, q), (92, 92, 108), step(0.060, 0.040, q))
        colour = mix(colour, (190, 184, 188), 0.55 * step(0.012, 0.004, line("E1 E2 E3") + ragged) * step(0.020, 0.040, q))  # pale front edge
        colour = mix(colour, (58, 60, 76), 0.75 * np.maximum(step(0.008, 0.002, line("E4 E5 E6 E7 E8")), step(0.022, 0.008, tip("E4"))))
        return hide(colour, a, b, 71)
    under = name.endswith("_under")
    if "pectoral" in name:
        outwards = np.clip(p / points["E6"][0], 0, 1)
        colour = ramp(outwards, [0.0, 0.5, 1.0], [(150, 148, 158), (124, 124, 138), (92, 92, 108)] if under else [(72, 72, 92), (66, 68, 88), (56, 58, 76)])
        colour = mix(colour, (52, 54, 70), 0.6 * step(0.008, 0.002, line("B0 E1 E2 E3 E4 E5")))
        if under:  # the white of the belly runs out on the root of the fin
            colour = mix(colour, (240, 241, 241), step(-0.006, 0.006, 0.030 - p + 0.040 * (noise(a * 0.8, b * 0.8, 91) - 0.5)))
            colour = mix(colour, (64, 66, 82), 0.6 * step(0.010, 0.002, line("E7 E8 E9 E10 E11") + ragged))
        else:
            colour = mix(colour, (108, 104, 120), 0.45 * step(0.014, 0.003, line("E10 E11 E12 E13 E14")))
        colour = colour * (1 + 0.022 * np.sin(np.arctan2(q + 0.010, p + 0.050) * 58) * step(0.02, 0.06, p))[..., None]
        colour = hide(colour, a, b, 79)
        return mix(colour, (206, 206, 210), 0.85 * step(0.0080, 0.0040, tip("E6") + 0.5 * ragged))
    outwards = np.clip(p / points["E3"][0], 0, 1)
    colour = ramp(outwards, [0.0, 0.5, 1.0], [(236, 236, 237), (196, 194, 200), (112, 112, 126)] if under else [(104, 100, 114), (76, 76, 94), (58, 60, 78)])
    colour = mix(colour, FIN, 0.6 * step(0.006, 0.0015, line("B0 E1 E2 E3 E4 E5")))
    colour = hide(colour, a, b, 83)
    return mix(colour, (190, 190, 196), 0.6 * step(0.0045, 0.0020, tip("E3") + 0.3 * ragged))


def paint_mouth(attrs):
    """Pale flesh, pinker behind the lip and dark in the throat; the upper half of the picture is the palate."""
    s, row = attrs[..., 0], attrs[..., 1] % 38
    colour = ramp(row, [0, 2, 9, 20, 32, 38], [(196, 178, 172), (202, 170, 163), (188, 144, 138), (138, 92, 91), (66, 42, 46), (34, 24, 28)])
    return colour * (1 + 0.05 * np.sin(row * 1.1 + 0.8 * noise(s * 0.2, row * 0.2, 97)))[..., None]


def paint_teeth(attrs):
    """Very small smooth blades, as befits a hunter of sardines."""
    s, row = attrs[..., 0], attrs[..., 1] % 10
    spike = np.abs(s % 3 - 1)
    solid = (row < 4) & (spike < 0.7)
    return ramp(row, [0, 1.5, 4], [(236, 226, 218), (250, 246, 238), (255, 253, 248)]), solid


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    girths = [np.hypot(*np.diff(section(i)[:, :2], axis=0).T).sum() for i in range(len(STATIONS))]
    holes = np.zeros((HEIGHT, WIDTH), bool)

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        painted = painter(attrs[box])
        if isinstance(painted, tuple):  # with the texels to leave out
            painted, solid = painted
            holes[box] |= mask[box] & ~solid
        colour[box][mask[box]] = painted[mask[box]]
        alpha[mask] = True
    show("skin", lambda attrs: paint_skin(attrs, girths))
    show("eye", paint_eye)
    show("mouth", paint_mouth)
    show("lobe", paint_lobe)
    show("lobe_tip", paint_lobe)
    for island in ("dorsal_1", "dorsal_2", "anal", "lower", "pectoral", "pelvic", "pectoral_under", "pelvic_under"):
        show(island, lambda attrs: paint_fin(island, attrs, parts[island.removesuffix("_under")]))
    shown = alpha
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # Where the notch reaches the edge of the lobe, the bled margin must be open too.
    alpha &= ~(holes | paintkit.grow(holes, 3) & ~shown)
    mask, attrs = paintkit.bake(faces, "teeth", WIDTH, HEIGHT)
    teeth, solid = paint_teeth(attrs)
    colour[mask], alpha[mask] = teeth[mask], solid[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. It has to swim to breathe, so even the idle animation is a slow cruise.

ENDS = (0.0, *JOINTS, 1.0)
BODY_PIVOT = 0.20
GAPE = 30
# The trunk stays stiff; the tail begins the stroke, and the long lobe follows it with a growing lag.
SWING = ([0, 0.12, 0.30, 0.445, 0.503, 0.635, 0.76, 0.88, 1.0], [0.011, 0.005, 0.009, 0.026, 0.037, 0.066, 0.096, 0.126, 0.158])


def undulate(clip, amplitude, wave, share=1.0):
    """A wave travels down the animal: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the sideways swing at places along the length, in shares of it, `wave` the wavelength."""
    def swing(d, phase):
        return share * np.interp(d, *amplitude) * np.sin(2 * np.pi * (phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        return -np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(SPINE):
        clip.rotate(bone, lambda phase, i=index: (0, heading(i, phase) - (heading(i - 1, phase) if i else 0), 0))
    # animated positions count X the other way round
    clip.track("root", "position", lambda phase: (-LENGTH * np.interp(BODY_PIVOT, ENDS[:2], [swing(ENDS[0], phase), swing(ENDS[1], phase)]), 0.0, 0))


def sharpest(clips):
    """The greatest angle at any joint of the spine in each clip, in degrees: beyond 20 the joints would show."""
    return {key: max(abs(value[1]) for bone in SPINE[1:] for value in clip.bones[bone]["rotation"].values()) for key, clip in clips.items() if SPINE[1] in clip.bones}


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))

    idle = animkit.Clip(3.6, 40)
    undulate(idle, SWING, 1.55, 0.65)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.5 * sine(phase, 1, 60), 0, s * (1.0 + 2.0 * sine(phase, 1, 20))))
    idle.rotate("jaw", lambda phase: (1.0 + 1.0 * sine(phase, 1, 30), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(1.667, 36)
    undulate(swim, SWING, 1.5)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 2, s * 1.5 * sine(phase, 1, 90 - 90 * s)))
    clips["swim"] = swim

    dart = animkit.Clip(0.5, 20)
    undulate(dart, (SWING[0], [0.020, 0.010, 0.014, 0.035, 0.049, 0.083, 0.118, 0.154, 0.190]), 1.8)
    for side, sign in both:
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 32, -sign * 8))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 14, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: heavy beats that lift the tail and let it fall, then a short pause.
    flop = animkit.Clip(3.0, 60)

    def curl(phase, lag=0.0):
        phase = (phase - lag) % 1.0
        beat = np.sin(2 * np.pi * 4 * phase) * (phase < 0.75)
        return beat * (1.0 if beat > 0 else 0.25)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_DROP + 1.2 * max(0.0, -curl(phase)), 0))
    for index, (bone, degrees) in enumerate(zip(SPINE, (3, -11, -10, -9, -9, -9, -9))):
        flop.rotate(bone, lambda phase, a=degrees, i=index: (0, a * curl(phase, 0.018 * max(0, i - 1)), 0))
    flop.rotate("jaw", lambda phase: (3 + 12 * max(0.0, sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.10, 1, 1))  # pressed flat between body and ground
    flop.hold("pelvic_left", "scale", (0.35, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 24 - 14 * max(0.0, curl(phase)), -12))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a bite.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
    return clips


FLOP_DROP = -2.6  # lying on its side the animal rests on its flank instead of its belly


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
    skin = [face for face in model.faces() if face.island == "skin" and not face.mirrored]
    parts = [paintkit.coverage([face for face in skin if (np.mean([a[4] for a in face.attrs]) > REAR + 0.5) == hind], WIDTH, HEIGHT) for hind in (False, True)]
    assert (sum(parts) <= 1).all(), "the two pieces of the skin overlap"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    shark, fin_parts = build()
    print(f"{len(shark.faces())} faces, {shark.far_faces()} from afar, joints bent by at most", sharpest(animations()))
    if args.layout:
        for part in sorted({face.island for face in shark.faces()}):
            corners = np.concatenate([face.uvs for face in shark.faces() if face.island == part])
            print(part, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(shark)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shark.json(bounds=(5, 3, 0.4)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shark) if args.layout else paint(shark, fin_parts)))
    if args.layout:
        check_layout(shark)
