"""Ganges river dolphin or susu (Platanista gangetica): model, texture and animations. Both sexes look alike.

    python tools/species/ganges_river_dolphin.py            writes the asset files
    python tools/species/ganges_river_dolphin.py --layout   writes a texture that shows the layout instead

An animal of 220 cm at real size: 16 units to the block, so 35.2 units from the tip of the beak to the notch of the flukes.
Proportions are shares of that length, `d` behind the tip of the beak and `y` above the ground. The outline follows a
drawing from the side and photographs of living animals at the surface, the breadth a plate that shows one from above.

The beak is laterally flattened, narrowest in front of the forehead and a little wider at its tip. The long front teeth stand
outside the closed jaws: two strips, one fixed to each jaw, from which the texture cuts teeth that pass between each other.
The two flanks have texels of their own, because the slit of the blowhole lies left of the middle.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, step

NAME = "ganges_river_dolphin"
WIDTH, HEIGHT = 512, 512
DENSITY = 14.0  # texels per unit
EYE_DENSITY, TOOTH_DENSITY = 20, 24
LENGTH = 35.2
HEAD_JOINT = 0.262
BODY_JOINT, TAIL_JOINT, FLUKE_JOINT = JOINTS = (0.570, 0.740, 0.885)
AXIS = 0.0850  # height of the flukes
GAPE = 15

# Outline: height of back and underside, half width. As far as the corner of the mouth the underside is that of the lower jaw.
OUTLINE = [
    (0.002, 0.0985, 0.0735, 0.0080), (0.012, 0.1010, 0.0695, 0.0128), (0.045, 0.1005, 0.0680, 0.0122), (0.085, 0.1035, 0.0700, 0.0102),
    (0.117, 0.1090, 0.0718, 0.0122), (0.127, 0.1230, 0.0718, 0.0205), (0.145, 0.1560, 0.0700, 0.0375), (0.170, 0.1780, 0.0650, 0.0535),
    (0.205, 0.1875, 0.0545, 0.0670), (0.234, 0.1895, 0.0460, 0.0715), (0.262, 0.1900, 0.0395, 0.0725), (0.305, 0.2010, 0.0290, 0.0785),
    (0.360, 0.2150, 0.0170, 0.0855), (0.425, 0.2245, 0.0090, 0.0890), (0.500, 0.2250, 0.0057, 0.0870), (0.570, 0.2180, 0.0078, 0.0800),
    (0.625, 0.2070, 0.0125, 0.0705), (0.668, 0.1945, 0.0178, 0.0600), (0.700, 0.1800, 0.0225, 0.0515), (0.740, 0.1590, 0.0295, 0.0415),
    (0.790, 0.1355, 0.0400, 0.0310), (0.840, 0.1200, 0.0510, 0.0215), (0.885, 0.1110, 0.0590, 0.0155), (0.925, 0.1015, 0.0690, 0.0095),
    (0.965, 0.0890, 0.0810, 0.0040)]
CORNER = 8  # ring at the corner of the mouth
LIPS_OUT = [0.0076, 0.0122, 0.0116, 0.0098, 0.0112, 0.0142, 0.0195, 0.0315, 0.0570]  # half width between the lips, which flare at the cheeks
# Rises above the outline: the low crest of the forehead, then the hump with its keel along the stalk.
RIDGE = [(0.117, 0.0), (0.127, 0.0020), (0.145, 0.0036), (0.170, 0.0036), (0.205, 0.0014), (0.234, 0.0), (0.570, 0.0), (0.625, 0.0050), (0.668, 0.0215),
         (0.700, 0.0138), (0.740, 0.0075), (0.790, 0.0062), (0.840, 0.0052), (0.885, 0.0035), (0.925, 0.0)]
# Line where the jaws meet: nearly straight, rising a little at the tip and towards the corner below the eye.
MOUTH = [(0.0, 0.0862), (0.012, 0.0850), (0.045, 0.0835), (0.085, 0.0842), (0.117, 0.0852), (0.145, 0.0862), (0.170, 0.0874), (0.205, 0.0905)]

# Cross-sections are ellipses; these are the depths of their points, as shares from the back to the belly.
HEAD_SHARES = [0, 0.035, 0.140, 0.300, 0.470, 0.625, 0.750, 0.915, 1]
BODY_SHARES = [0, 0.032, 0.125, 0.275, 0.460, 0.650, 0.825, 0.955, 1]
POINTS, ANCHOR, LIP = 9, 3, 6

EYE_AT, EYE = (0.2030, 0.1160), (0.27, 0.21)   # place; half axes of the mound it lies on, in units
EAR_AT = (0.2520, 0.1200)
FLIPPER_AT = (0.368, 0.066)
BLOW = (0.199, 0.236, 0.27)   # the slit: from, to, units to the left of the middle
JAW_AT = [0.0030, 0.0130, 0.045, 0.085, 0.117, 0.145, 0.170, 0.2045, 0.213, 0.228]
TOOTH_PATH = [(0.0, 0.0008), (0.0088, 0.0030), (0.0138, 0.0130), (0.0128, 0.050), (0.0108, 0.104)]  # half width, d; round the tip
TOOTH_HEIGHT = 0.0118
PITCH = 8  # texels from tooth to tooth; the other jaw's stand halfway between

LAYOUT = {"skin_right": (3, 3), "skin_left": (3, 176), "fluke": (3, 350), "fluke_under": (74, 350), "flipper": (146, 350), "flipper_under": (230, 350),
          "jaw": (316, 350), "floor": (316, 392), "eye": (440, 350), "teeth_upper": (316, 420), "teeth_lower": (316, 436), "mouth": (440, 376), "black": (456, 376), "wall": (472, 376), "chin": (488, 376), "fold": (440, 392)}
PATCH = 10  # side of the plain patches


def z(d):
    return (d - 0.5) * LENGTH


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


outline = Profile(("top", "bot", "w"), OUTLINE)
STATIONS = outline.at


def mouth_line(d):
    """Straight between the rings, as the lip of the skin is."""
    return float(np.interp(d, STATIONS, np.interp(STATIONS, *np.array(MOUTH).T)))


def lips(d):
    return float(np.interp(d, STATIONS[:CORNER + 1], LIPS_OUT))


def section(i):
    """Half ring across the body, in units. Before the corner of the mouth it ends at the lip and goes on as the palate."""
    d = STATIONS[i]
    top, bot, w = (float(outline(name, d)) for name in ("top", "bot", "w"))
    shares = np.array(HEAD_SHARES) + (np.array(BODY_SHARES) - HEAD_SHARES) * step(STATIONS[CORNER], 0.300, d)
    round_ = np.sqrt(np.clip(1 - (2 * shares - 1) ** 2, 0, 1)) ** 0.94
    x, y = round_ * w, top - shares * (top - bot)
    if i <= CORNER:  # the lip lies on the line of the mouth, below the overhanging cheek
        lip = mouth_line(d)
        y = np.where(shares <= shares[LIP], top - shares / shares[LIP] * (top - lip), lip - (shares - shares[LIP]) / (1 - shares[LIP]) * (lip - bot))
        x[LIP + 1] *= lips(d) / x[LIP]
        x[LIP] = lips(d)
        x[LIP - 1] = max(x[LIP], 0.80 * x[LIP - 1] + 0.20 * x[LIP])
    if i < CORNER:
        x[LIP + 1:], y[LIP + 1:] = 0, lip + min(0.20 * (top - lip), 0.006) * (i > 0)
    y[0] += np.interp(d, *np.array(RIDGE).T)
    return np.stack([x, y, np.full(POINTS, d - 0.5)], axis=1) * LENGTH


RINGS = [section(i) for i in range(len(STATIONS))]
RING_JOINTS = [int(np.argmin(np.abs(STATIONS - joint))) for joint in (HEAD_JOINT, *JOINTS)]
# On snout and forehead the skin runs outwards more than backwards; there the texture advances with that way.
ALONG = np.array(STATIONS) * LENGTH
for n in range(CORNER - 1, -1, -1):
    ALONG[n] = ALONG[n + 1] - np.linalg.norm(RINGS[n + 1] - RINGS[n], axis=1)[1:LIP].mean()
LOFT = Loft(RINGS, DENSITY, anchor=ANCHOR)
for n, flat_ in enumerate(LOFT.flat):
    flat_[:, 0] = ALONG[n] * DENSITY
# the palate shows a patch, so its places take no room
LOWEST = np.concatenate([f if n >= CORNER else f[:LIP + 1] for n, f in enumerate(LOFT.flat)]).min(axis=0)
LOFT.flat = [flat_ - LOWEST for flat_ in LOFT.flat]

# The painter counts the way round the head as if the lower jaw belonged to it.
LIP_SHARE = float(Loft.share(RINGS[CORNER])[LIP])
for n in range(CORNER):
    LOFT.girth[n] = LOFT.girth[n] / LOFT.girth[n][LIP] * LIP_SHARE


def ring_at(d):
    n = float(np.interp(d, STATIONS, np.arange(len(STATIONS))))
    i = min(int(n), len(RINGS) - 2)
    return RINGS[i] * (1 - n + i) + RINGS[i + 1] * (n - i)


def beside(d, y):
    """Point of the flank at a height."""
    ring = ring_at(d)
    k = float(np.interp(-y * LENGTH, -ring[:LIP + 2, 1], range(LIP + 2)))
    return np.array([np.interp(k, range(POINTS), ring[:, 0]), y * LENGTH, z(d)])


def patch(name, count):
    x, y = np.array(LAYOUT[name]) + 2
    return [(x, y), (x + PATCH - 4, y), (x + PATCH - 4, y + PATCH - 4), (x, y + PATCH - 4)][:count]


# ---------------------------------------------------------------------------------------------
# Flippers and flukes: flat lens-shaped bodies with two sides that meet at the outline.

class Blade:
    """Points are (p, q, half thickness) in shares of the length. `cut` is the outline the texture cuts out, if it differs from that of the faces."""

    def __init__(self, points, faces, far, around, cut=None):
        self.points = {name: np.array((*point, 0.0)[:3]) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline = [self.points[name][:2] for name in around.split()]
        self.cut = None if cut is None else np.array(cut) * LENGTH
        every = np.array(list(self.points.values()))[:, :2]
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def add_to(self, mesh, frame, island, side, turned=False, mirror=False, borrowed=False, far=False):
        origin, p_axis, q_axis, normal = frame
        flip = np.array([-1.0 if mirror else 1.0, 1, 1])

        def uv(name):
            p, q = self.points[name][:2]
            place = (p - self.low[0], self.high[1] - q)
            return np.asarray(LAYOUT[island]) + DENSITY * np.array(place[::-1] if turned else place)
        for names in self.far_faces if far else self.faces:
            points = []
            for name in names:
                p, q, thick = self.points[name]
                points.append((origin + p * p_axis + q * q_axis + (side * 0.0008 * LENGTH if far else side * thick) * normal) * flip)
            mesh.add(points, [uv(n) for n in names], outward=normal * side * flip, island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names],
                     mirrored=mirror or borrowed)


# The flipper is a fan: narrow at the root, widest at its squared-off end, where the five fingers stand out as scallops.
# p runs outwards, q forwards.
FINGERS = [((-0.004, 0.0165), (0.052, 0.0270), (0.100, 0.0390), (0.1440, 0.0400)), ((-0.004, 0.0085), (0.052, 0.0135), (0.100, 0.0195), (0.1480, 0.0205)),
           ((-0.004, 0.0000), (0.052, -0.0010), (0.098, -0.0010), (0.1430, -0.0010)), ((-0.004, -0.0085), (0.050, -0.0145), (0.092, -0.0200), (0.1330, -0.0225)),
           ((-0.004, -0.0165), (0.048, -0.0255), (0.084, -0.0355), (0.1190, -0.0420))]


def fan_edge():
    """The outline cut out of the fan: rounded finger ends with notches of the web between them."""
    tips = [np.array(finger[-1]) for finger in FINGERS]
    edge = [(-0.04, 0.0240), (0.000, 0.0232), (0.020, 0.0262), (0.060, 0.0345), (0.100, 0.0445), (0.128, 0.0480), (0.1420, 0.0460)]
    for a, b in zip(tips, tips[1:]):
        edge += [tuple(a + (0.0005, 0.0030)), tuple(a + (-0.0005, -0.0035)), tuple((a + b) / 2 - (0.0060, 0))]
    return edge + [tuple(tips[-1] + (0.0005, 0.0030)), (0.1165, -0.0470), (0.104, -0.0485), (0.080, -0.0415), (0.045, -0.0320), (0.015, -0.0245), (-0.04, -0.0240)]


FLIPPER = Blade({"B0": (-0.030, 0.0165, 0.0030), "B1": (-0.026, 0.0000, 0.0105), "B2": (-0.020, -0.0215, 0.0030),
                 "L1": (0.055, 0.0340), "L2": (0.105, 0.0480), "F": (0.1500, 0.0500), "E": (0.1500, -0.0010), "R": (0.1200, -0.0500),
                 "T1": (0.082, -0.0430), "T2": (0.015, -0.0250), "M1": (0.040, 0.0020, 0.0085), "M2": (0.092, 0.0020, 0.0050)},
                ["B0 L1 M1 B1", "L1 L2 M2 M1", "L2 F E M2", "M2 E R", "M2 R T1", "M1 M2 T1 T2", "B1 M1 T2 B2"],
                ["B0 L1 T1 B2", "L1 L2 R T1", "L2 F E R"], "B0 L1 L2 F E R T1 T2 B2", cut=fan_edge())

# For the flukes p runs outwards and q is d with the sign turned.
FLUKE = Blade({"R": (0.0, -0.8900, 0.0090), "C0": (0.0, -0.9500, 0.0105), "N": (0.0, -1.0000, 0.0010), "L0": (0.0095, -0.8850),
               "L1": (0.0310, -0.9200), "L2": (0.0670, -0.9530), "L3": (0.0980, -0.9850), "T0": (0.1220, -1.0200), "T1": (0.1230, -1.0350),
               "T2": (0.1060, -1.0310), "T3": (0.0720, -1.0130), "T4": (0.0320, -1.0095), "T5": (0.0080, -1.0100),
               "C1": (0.0340, -0.9680, 0.0075), "C2": (0.0760, -0.9880, 0.0045)},
              ["R L0 L1 C1", "R C1 C0", "L1 L2 C2 C1", "L2 L3 T0 C2", "C2 T0 T1 T2", "C1 C2 T2 T3", "C0 C1 T3 T4", "C0 T4 T5 N"],
              ["R L2 T3 N", "L2 T0 T1 T3", "R L1 L2"], "L0 L1 L2 L3 T0 T1 T2 T3 T4 T5 N")
FLUKE_FRAME = (np.array([0, AXIS * LENGTH, z(0)]), np.array([1.0, 0, 0]), np.array([0, 0, -1.0]), np.array([0, 1.0, 0]))


def flipper_frame(droop, sweep, tilt):
    """Held out from the flank, drooping and swept back."""
    droop, sweep, tilt = np.radians((droop, sweep, tilt))
    out = np.array([np.cos(droop), -np.sin(droop), 0])
    ahead = np.array([0, np.sin(tilt), -np.cos(tilt)])
    ahead = unit(ahead - out * np.dot(out, ahead))
    out, ahead = np.cos(sweep) * out - np.sin(sweep) * ahead, np.cos(sweep) * ahead + np.sin(sweep) * out
    normal = np.cross(ahead, out)
    return beside(*FLIPPER_AT) - (0.45, 0, 0), out, ahead, normal if normal[1] > 0 else -normal


FLIPPER_FRAME = flipper_frame(14, 30, 26)


# ---------------------------------------------------------------------------------------------
# Head

def eye_place():
    d, y = EYE_AT
    spot = beside(d, y)
    along, up = unit(beside(d + 0.008, y) - spot), unit(spot - beside(d, y - 0.008))
    normal = unit(np.cross(up, along))
    normal = normal if normal[0] > 0 else -normal
    corner = np.array(LAYOUT["eye"]) + np.array(EYE) * EYE_DENSITY + 1

    def place(share, angle, height):
        a, b = EYE[0] * share * np.cos(angle), EYE[1] * share * np.sin(angle)
        return spot + a * along + b * up + (0.06 * height - 0.02) * normal, corner + EYE_DENSITY * np.array([a, -b]), (a, b)
    return place


def add_eye(mesh, count=6):
    """A low mound on each side with the pinhole of the eye in it."""
    place = eye_place()
    angles = 2 * np.pi * (np.arange(count) + 0.5) / count
    outer, top = [place(1.0, a, 0) for a in angles], [place(0.55, a, 1) for a in angles]
    faces = [[outer[j], outer[(j + 1) % count], top[(j + 1) % count], top[j]] for j in range(count)]
    faces += [[top[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
    normal = frame_of([outer[j][0] for j in (0, 1, 3, 4)])[1]
    normal = normal * np.sign(normal[0])
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for face in faces:
            mesh.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)


def jaw_rings():
    """Half rings of the lower jaw: the middle of its upper side, the lip, the side, the middle of its underside.
    The last one lies within the throat, so that no gap opens behind the jaw."""
    rings = []
    shares = np.array(HEAD_SHARES[LIP:])
    round_ = np.sqrt(1 - (2 * shares - 1) ** 2) ** 0.94
    for d in JAW_AT:
        deep = step(STATIONS[CORNER], JAW_AT[-1], d)
        inner = 1 - 0.08 * deep
        lip, bot = mouth_line(d) + 0.0003 - 0.004 * deep, float(outline("bot", d)) + 0.004 * deep
        high = lip - bot
        wide = lips(min(d, STATIONS[CORNER])) * inner * round_ / round_[0]
        rings.append(np.array([(0, lip - (0.10 if d > 0.01 else 0) * high, 0), *((wide[k], lip - (shares[k] - shares[0]) / (1 - shares[0]) * high, 0) for k in range(3))]) * LENGTH
                     + (0, 0, z(d)))
    return rings


def add_jaw(mesh):
    rings = jaw_rings()
    start = rings[0][0, 2]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a, b in zip(rings, rings[1:]):
            inside = (0, (a[:, 1].mean() + b[:, 1].mean()) / 2, (a[0, 2] + b[0, 2]) / 2)
            for island, first, last in (("floor", 0, 1), ("jaw", 1, 3)):
                if island == "floor" and b[0, 2] > z(STATIONS[CORNER]):
                    continue  # hidden in the throat
                px, py = LAYOUT[island]
                for k in range(first, last):
                    corners = [(a, k), (b, k), (b, k + 1), (a, k + 1)]
                    uvs, attrs = [], []
                    for ring, m in corners:
                        way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ring[first:last + 1], axis=0), axis=1))])
                        uvs.append((px + (ring[0, 2] - start) * DENSITY, py + way[m - first] * DENSITY))
                        attrs.append((ring[0, 2] - start, way[m - first], way[-1]))
                    mesh.add([ring[m] * flip for ring, m in corners], uvs, outward=(0, 1, 0) if island == "floor" else None, inside=None if island == "floor" else inside,
                             island=island, attrs=attrs, mirrored=side < 0)
        front = np.array([0, mouth_line(0) * LENGTH - 0.22, z(0.0)])
        for k, m in ((0, 1), (1, 2), (2, 3)):
            mesh.add([front, rings[0][k] * flip, rings[0][m] * flip], patch("chin", 3), outward=(0, 1 if m == 1 else -0.2, -1), island="chin", mirrored=side < 0)


def add_far_jaw(mesh):
    """`Model.add_far` tapers the lower jaw evenly from the throat to its tip; this one is slender as far as the cheeks."""
    behind = z(STATIONS[CORNER]) + 1e-6
    mesh.faces = [face for face in mesh.faces if any(q > behind or y > mouth_line(q / LENGTH + 0.5) * LENGTH + 0.02 for _, y, q in face.points)]
    rings = [jaw_rings()[i] for i in (1, 4, 7)]
    px, py = LAYOUT["jaw"]
    for side in (1, -1):
        for a, b in zip(rings, rings[1:]):
            for k in (1, 2):
                corners = [(a, k), (b, k), (b, k + 1), (a, k + 1)]
                uvs = [(px + (ring[0, 2] - z(JAW_AT[0])) * DENSITY, py + np.linalg.norm(np.diff(ring[1:m + 1], axis=0), axis=1).sum() * DENSITY) for ring, m in corners]
                mesh.add([ring[m] * (side, 1, 1) for ring, m in corners], uvs, inside=(0, a[1:, 1].mean(), (a[0, 2] + b[0, 2]) / 2), island="jaw", mirrored=True)
    mesh.add([rings[0][1], rings[0][3], rings[0][1] * (-1, 1, 1)], patch("chin", 3), outward=(0, 0, -1), island="chin", mirrored=True)


def add_teeth(head, jaw):
    """A strip round the front half of each jaw, just outside the lips. The upper teeth reach down over the lower jaw and the other way round."""
    path = np.array(TOOTH_PATH)
    along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))]) * LENGTH
    for mesh, island, way in ((head, "teeth_upper", -1), (jaw, "teeth_lower", 1)):
        px, py = np.array(LAYOUT[island]) + 1
        for i in range(len(path) - 1):
            corners = []
            for n, out in ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1)):
                w, d = path[n]
                foot = np.array([w * (1 + 0.07 * out), mouth_line(d) - way * 0.0030 + way * out * TOOTH_HEIGHT, d - 0.5]) * LENGTH
                corners.append((foot, (px + along[n] * TOOTH_DENSITY, py + out * TOOTH_HEIGHT * LENGTH * TOOTH_DENSITY), (along[n], out * TOOTH_HEIGHT * LENGTH)))
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p, _, _ in corners], [uv for _, uv, _ in corners], outward=(side, 0, -0.5), island=island,
                         attrs=[at for _, _, at in corners], mirrored=side < 0)


def add_snout(mesh, far=False):
    """Closes the skin in front of its first ring."""
    ring = RINGS[0]
    front = np.array([0, ring[LIP, 1] + 0.42 * (ring[0, 1] - ring[LIP, 1]), z(0.0)])
    for side in (1, -1):
        for corners in ((0, LIP),) if far else ((0, 2), (2, 4), (4, LIP), (LIP, LIP + 1)):
            mesh.add([front] + [ring[k] * (side, 1, 1) for k in corners], patch("wall", 3), outward=(0, 0, -1), island="wall", mirrored=far)


# ---------------------------------------------------------------------------------------------

def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(outline("top", d) + outline("bot", d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.45)[1], 0))
    body = model.bone("body", "root", middle_of(0.40))
    head = model.bone("head", "body", middle_of(HEAD_JOINT))
    meshes = [model.bone(name, parent, middle_of(d)) for name, parent, d in zip(("rear", "tail", "flukes"), ("body", "rear", "tail"), JOINTS)]
    jaw = model.bone("jaw", "head", (0, MOUTH[-1][1] * LENGTH, z(STATIONS[CORNER])))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"flipper_{side}", "body", beside(*FLIPPER_AT) * (sign, 1, 1))

    def skin(mesh, i, side, points, flat, attrs):
        name = "skin_right" if side > 0 else "skin_left"
        inside = (0, LOFT.rings[i][[0, LIP] if i < CORNER else [0, -1], 1].mean(), np.mean([p[2] for p in points]))
        mesh.add(points, [uv + LAYOUT[name] for uv in flat], inside=inside, island=name, attrs=attrs)

    for i, k, side, points, flat, attrs in LOFT.quads(range(RING_JOINTS[0])):
        if i < CORNER and k >= LIP:  # palate and back of the mouth
            island = "fold" if i == CORNER - 1 else "black" if i == 0 else "mouth"  # the fold of skin that shows behind the lowered jaw
            uvs = patch(island, 4)
            if island == "fold" and k == LIP:  # folded inwards, or it would come through the jaw
                head.add([points[n] for n in (0, 1, 3)], patch("black", 3), outward=(0, -1, -0.3), island="black", mirrored=side < 0)
                points, uvs = points[1:], uvs[1:]
            head.add(points, uvs, outward=(0, -1, -0.3), island=island, mirrored=side < 0)
        else:
            skin(head, i, side, points, flat, attrs)
    add_snout(head)
    add_eye(head)
    add_jaw(jaw)
    add_teeth(head, jaw)

    joints = [*RING_JOINTS, len(LOFT.rings) - 1]
    for mesh, first, last in zip((body, *meshes), joints, joints[1:]):
        for i, _, side, points, flat, attrs in LOFT.quads(range(first, last)):
            skin(mesh, i, side, points, flat, attrs)
        # A sleeve inside each joint moves with the hind part and fills the gap that opens when the joint bends. It follows
        # the skin in front of the joint, as the body tapers quickly behind the hump.
        every = 1 if first <= RING_JOINTS[2] else 2
        ring = LOFT.rings[first][::every]
        reach = 0.20 * (ring[0, 1] - ring[-1, 1])
        ahead = ring_at(ring[0, 2] / LENGTH + 0.5 - reach / LENGTH)[::every]
        centre = np.array([0, ahead[[0, -1], 1].mean(), ahead[0, 2]])
        sleeve = Loft([(ahead - centre) * (0.93, 0.89, 1) + centre, ring], DENSITY, anchor=0)
        flat_ = LOFT.flat[first][::every]
        sleeve.flat = [flat_ + (DENSITY * reach, 0), flat_]  # shows the skin behind it
        for _, _, side, points, flat, _ in sleeve.quads():
            name = "skin_right" if side > 0 else "skin_left"
            mesh.add(points, [uv + LAYOUT[name] for uv in flat], inside=centre, island=name, mirrored=True)

    for island, side in (("fluke", 1), ("fluke_under", -1)):
        for mirror in (False, True):
            FLUKE.add_to(meshes[2], FLUKE_FRAME, island, side, mirror=mirror)
    for island, side in (("flipper", 1), ("flipper_under", -1)):
        for name, mirror in (("right", False), ("left", True)):
            FLIPPER.add_to(model.mesh(f"flipper_{name}"), FLIPPER_FRAME, island, side, turned=True, mirror=mirror)

    eye = eye_place()
    model.add_far(LOFT, np.array(LAYOUT["skin_right"]), {"head": (0, joints[0]), "body": (joints[0], joints[1]), "rear": (joints[1], joints[2]), "tail": (joints[2], joints[3]),
                                                         "flukes": (joints[3], joints[4])},
                  mouth=CORNER, lip=LIP, eye=[eye(1.0, a, 0.6)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=FAR_TOLERANCE)
    add_far_jaw(model.far["head"])
    add_snout(model.far["head"], far=True)
    for name, mirror in (("right", False), ("left", True)):
        mesh = model.far[f"flipper_{name}"] = Mesh()
        FLIPPER.add_to(mesh, FLIPPER_FRAME, "flipper", 1, turned=True, mirror=mirror, borrowed=True, far=True)
        for island, side in (("fluke", 1), ("fluke_under", -1)):  # paler below, a hair apart
            FLUKE.add_to(model.far["flukes"], FLUKE_FRAME, island, side, mirror=mirror, borrowed=True, far=True)
    return model


FAR_TOLERANCE = 0.0110

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it. `t` is the share of the
# way round the body from the middle of the back to the middle of the belly.

BACK, UPPER, FLANK, LOWER, BELLY = (98, 83, 78), (117, 100, 94), (145, 125, 118), (174, 151, 143), (196, 173, 164)
FLUKE_TOP, FLUKE_UNDER = (104, 88, 82), (146, 126, 119)
DUSK, ROSE, WORN = (78, 64, 60), (186, 148, 137), (168, 149, 141)
BEAK, BEAK_UNDER, GUM = (114, 91, 82), (198, 162, 147), (92, 48, 44)

GIRTH = np.array([np.hypot(*np.diff(ring[:, :2], axis=0).T).sum() for ring in RINGS])


def line(d, y, points):
    """Distance in units from a line drawn on the flank through (d, y)."""
    return paintkit.polyline_distance(d * LENGTH, y * LENGTH, np.array(points) * LENGTH)


def paint_skin(attrs, side):
    x, y, along, k, _, t = (attrs[..., i] for i in range(6))
    d = along / LENGTH + 0.5
    a, b = d * LENGTH, t * np.interp(d, STATIONS, GIRTH)
    y = y / LENGTH

    def cloud(wide, high, seed):
        """Noise -0.5..0.5, different on the two flanks but without a seam on back and belly."""
        own, shared = noise(a / wide, side * b / high + 50, seed), noise(a / wide, b / high, seed + 1)
        return own + (shared - own) * step(0.80, 0.97, t) - 0.5

    drift = 0.16 * cloud(3.4, 1.7, 11) + 0.07 * cloud(1.2, 0.9, 13)
    colour = paintkit.ramp(t + drift, [0.02, 0.18, 0.40, 0.62, 0.86], [BACK, UPPER, FLANK, LOWER, BELLY])
    colour = mix(colour, np.multiply(UPPER, 0.98), 0.62 * step(0.66, 0.86, d) * step(1.05, 0.55, t))  # the stalk is darker all round
    colour = mix(colour, ROSE, 0.55 * step(0.60, 0.95, t + drift) * step(0.10, 0.30, cloud(4.5, 2.4, 15) + 0.25) * step(0.72, 0.60, d))

    # Head: a rosy forehead with a darker crest, dusky from the eye over the cheek to the flipper.
    front = step(0.118, 0.135, d) * step(0.225, 0.185, d)
    colour = mix(colour, (156, 128, 118), 0.60 * front * step(0.05, 0.16, t) * step(0.52, 0.34, t))
    colour = mix(colour, DUSK, 0.35 * front * step(0.10, 0.03, t))
    band, where = line(d, y, [(0.160, 0.0985), (0.185, 0.1050), (0.215, 0.1000), (0.255, 0.0900), (0.300, 0.0850), (0.350, 0.0840)])
    colour = mix(colour, DUSK, (0.62 - 0.34 * where) * step(1.05, 0.15, band + 1.2 * cloud(1.6, 1.0, 17)))
    pale, _ = line(d, y, [(0.176, 0.1200), (0.186, 0.1330), (0.200, 0.1400)])
    colour = mix(colour, (178, 146, 132), 0.50 * step(0.60, 0.10, pale))

    # Beak: brown above, paler towards the lips, and the dark gum of the front teeth along them.
    beak = step(0.128, 0.116, d - 0.012 * step(0.35, 0.75, t))
    above = (y - np.interp(d, *np.array(MOUTH).T)) * LENGTH
    upper = paintkit.ramp(t, [0, 0.30, 0.55, LIP_SHARE], [np.multiply(BEAK, 0.90), BEAK, np.multiply(BEAK, 1.10), (142, 108, 95)])
    colour = mix(colour, upper, beak)
    lip = (k <= LIP + 0.01) * (d < STATIONS[CORNER])
    colour = mix(colour, GUM, lip * step(0.150, 0.122, d) * step(0.24, 0.14, above) * (0.25 + 0.75 * step(0.115, 0.075, d)))
    colour = mix(colour, (70, 48, 45), 0.80 * lip * step(0.15, 0.06, above) * step(0.100, 0.130, d))
    corner, _ = line(d, y, [(0.198, 0.0895), (0.208, 0.0915), (0.216, 0.0930)])
    colour = mix(colour, (70, 50, 46), 0.75 * step(0.17, 0.07, corner))
    ledge, _ = line(d, y, [(0.206, 0.0850), (0.219, 0.0880)])  # pale fold below the corner
    colour = mix(colour, ROSE, 0.55 * step(0.30, 0.10, ledge) * (d > STATIONS[CORNER] - 0.002))

    # shade in the crease between beak and forehead, in the neck and round the eye
    crease = np.abs(d - 0.1185 - 0.018 * np.clip(t / LIP_SHARE, 0, 1) ** 2) * LENGTH
    colour = mix(colour, DUSK, 0.60 * step(0.42, 0.10, crease) * step(0.62, 0.40, t))
    neck = np.abs(d - 0.256 - 0.012 * np.sin(np.pi * t)) * LENGTH
    colour = mix(colour, DUSK, 0.30 * step(0.95, 0.10, neck) * step(0.95, 0.75, t))
    colour = mix(colour, DUSK, 0.45 * step(0.75, 0.35, np.hypot((d - EYE_AT[0]) * LENGTH, (y - EYE_AT[1]) * LENGTH * 1.2)))
    ear = np.hypot((d - EAR_AT[0]) * LENGTH, (y - EAR_AT[1]) * LENGTH)
    colour = mix(colour, (150, 126, 116), 0.5 * step(0.34, 0.16, ear))
    colour = mix(colour, (52, 40, 38), 0.90 * (ear < 0.075))

    # wrinkles across the trunk, thickest behind the head; each ends somewhere on the flank
    for n in range(26):
        at = 0.232 + 0.0142 * n + 0.004 * np.sin(5.1 * n)
        bend = 0.0045 * np.sin(1.7 * t * 3 + 2.3 * n) + 0.0040 * cloud(2.0, 1.3, 40 + n)
        here = step(0.085, 0.035, np.abs(d - at - bend) * LENGTH)
        reach = 0.25 + 0.45 * float(paintkit.cell_random(n, 7 + side)) * (1 if n < 9 else 0.7)
        broken = step(-0.12, 0.10, cloud(1.0, 1.5, 70 + n))
        colour = mix(colour, DUSK, (0.26 if n < 6 else 0.15) * here * broken * step(reach, reach - 0.12, t))

    # The hump and the keel behind it are rubbed paler along their edge, with shade at their foot.
    keel = np.interp(d, *np.array(RIDGE).T) * LENGTH * (d > 0.55)
    colour = mix(colour, WORN, 0.50 * step(0.10, 0.45, keel) * step(0.40, 0.10, b))
    colour = mix(colour, DUSK, 0.42 * step(0.10, 0.45, keel) * step(0.45, 0.80, b) * step(1.9, 0.9, b))
    # shadow behind the flipper, navel and slits of the belly
    fd, fy = FLIPPER_AT
    colour = colour * (1 - 0.24 * step(1.4, 0.5, np.hypot((d - fd - 0.010) / 0.036, (y - fy) / 0.017)))[..., None]
    colour = mix(colour, (142, 114, 106), 0.7 * step(0.26, 0.10, np.hypot((d - 0.520) * LENGTH * 0.6, x)) * (t > 0.9))
    colour = mix(colour, (104, 78, 74), 0.8 * step(1.0, 0.6, np.hypot((d - 0.665) * LENGTH / 1.3, x / 0.15)) * (t > 0.9))

    # old scratches and healed bites, others on each flank
    colour = mix(colour, WORN, 0.42 * scratches(a, b, side))
    if side < 0:  # the slit of the blowhole, in a low rim with folds around it
        from_, to, off = BLOW
        shift = np.abs(x) - off - 0.10 * np.sin(np.pi * step(from_, to, d))
        inside = step(from_ - 0.006, from_ + 0.002, d) * step(to + 0.006, to - 0.002, d)
        near = (t < 0.22) & (d > 0.18) & (d < 0.25)
        colour = mix(colour, (142, 121, 112), 0.65 * near * inside * step(0.36, 0.16, np.abs(shift)))
        colour = mix(colour, (36, 27, 27), near * step(0.085, 0.045, np.abs(shift)) * (d > from_) * (d < to))

    stalk = mix(np.broadcast_to(np.array(FLUKE_TOP, float), colour.shape), FLUKE_UNDER, step(0.46, 0.54, t))  # runs over into the flukes
    colour = mix(colour, stalk, step(0.85, 0.90, d))

    cloudy = 0.20 * cloud(3.0, 1.3, 31) + 0.10 * cloud(1.1, 0.7, 33) + 0.055 * cloud(0.33, 0.28, 35)
    return colour * (1 + cloudy * (1 - 0.5 * beak))[..., None]


def scratches(a, b, side):
    result = np.zeros(np.shape(a))
    marks = (((21.5, 4.4, 2.4, 0.30, 3), (12.8, 5.0, 1.7, -0.45, 2), (27.2, 2.6, 1.5, 0.12, 2), (16.6, 2.2, 1.2, 0.8, 1)) if side > 0 else
             ((18.2, 3.6, 2.2, -0.25, 3), (24.3, 5.1, 1.6, 0.40, 2), (10.6, 3.4, 1.2, 0.55, 2), (28.6, 3.0, 1.2, -0.1, 1)))
    for x, y, long, lean, count in marks:
        way, across = np.array([np.cos(lean), np.sin(lean)]), np.array([-np.sin(lean), np.cos(lean)])
        for n in range(count):
            start = np.array([x, y]) + 0.34 * n * across + 0.2 * n * way
            points = [start + s * long * (1 - 0.15 * n) * way + 0.25 * s * s * across for s in (0, 0.33, 0.66, 1)]
            distance, where = paintkit.polyline_distance(a, b, points)
            result = np.maximum(result, step(0.10, 0.05, distance) * np.sin(np.pi * np.clip(where, 0.08, 0.92)))
    return result


def paint_eye(attrs):
    """No more than a pinhole in a paler rim: the animal is all but blind."""
    a, b = attrs[..., 0], attrs[..., 1]
    away = np.hypot(a, b * 1.15)
    colour = np.broadcast_to(np.array((92, 76, 71), float), (*a.shape, 3)).copy()
    colour = mix(colour, (140, 118, 110), 0.65 * step(0.20, 0.15, away))
    return mix(colour, (24, 18, 20), step(0.110, 0.080, away))


def paint_jaw(attrs):
    """Pinkish and pale, dusky at the tip, with the dark gum of the front teeth along the lip."""
    a, b, whole = (attrs[..., i] for i in range(3))
    d = a / LENGTH + JAW_AT[0]
    share = b / np.maximum(whole, 0.1)
    colour = paintkit.ramp(share, [0, 0.35, 1.0], [np.multiply(BEAK_UNDER, 1.06), BEAK_UNDER, np.multiply(BEAK_UNDER, 0.93)])
    colour = mix(colour, (128, 98, 87), 0.80 * step(0.055, 0.008, d))
    colour = mix(colour, LOWER, 0.60 * step(0.165, 0.205, d))
    colour = colour * (1 + 0.12 * (noise(a * 0.7, b * 1.3, 83) - 0.5) + 0.06 * (noise(a * 2.6, b * 2.8, 84) - 0.5))[..., None]
    colour = mix(colour, GUM, 0.90 * step(0.27, 0.17, b) * step(0.105, 0.070, d))
    return mix(colour, (96, 68, 62), 0.70 * step(0.14, 0.05, b) * step(0.07, 0.10, d))


def paint_floor(attrs):
    """Upper side of the lower jaw: gum and the narrow tongue."""
    a, b, whole = (attrs[..., i] for i in range(3))
    across = b / np.maximum(whole, 0.05)
    colour = mix(np.broadcast_to(np.array((184, 122, 114), float), (*a.shape, 3)), (144, 86, 82), step(0.45, 0.70, across))
    colour = mix(colour, (104, 58, 58), 0.7 * step(4.6, 6.6, a))
    colour = mix(colour, (82, 52, 48), step(0.80, 0.90, across))  # the dark lip, all that shows of it while the mouth is closed
    return colour * (0.95 + 0.10 * noise(a * 1.4, b * 1.6, 89))[..., None]


def paint_teeth(a, b, lower):
    """Colour and cut-out of a row of needles: longest at the tip, shrinking to stumps in the middle of the beak."""
    column = (np.floor(a * TOOTH_DENSITY).astype(int) + (PITCH // 2 if lower else 0)) % PITCH
    long = np.interp(a, [0, 0.5, 1.6, 2.7, 3.7], [0.35, 0.41, 0.36, 0.25, 0.13])
    share = b / long
    thick = np.where(a < 2.2, share < 0.35, False)
    solid = (share < 1) & ((column == 1) | (column == 2) & (share < 0.78) | (column == 0) & thick)
    colour = paintkit.ramp(share, [0, 0.35, 1.0], [(186, 140, 108), (228, 202, 160), (250, 240, 214)])
    return colour, solid


def paint_blade(island, attrs, blade):
    p, q = attrs[..., 0], attrs[..., 1]
    a, b = p * LENGTH, q * LENGTH
    under = island.endswith("under")
    shape = blade.outline if blade.cut is None else blade.cut
    edge, _ = paintkit.polyline_distance(a, b, shape)
    grain = 1 + 0.16 * (noise(a * 0.6, b * 0.6, 101 + under) - 0.5) + 0.08 * (noise(a * 2.2, b * 2.2, 103) - 0.5)
    if blade is FLIPPER:
        base = np.array((176, 149, 140) if under else (138, 116, 108), float)
        colour = np.broadcast_to(base, (*p.shape, 3)) * grain[..., None]
        colour = mix(colour, FLANK if not under else LOWER, step(0.035, -0.005, p))
        ridge = np.min([paintkit.polyline_distance(a, b, np.array(finger) * LENGTH)[0] for finger in FINGERS], axis=0)
        gap = np.interp(p, [0, 0.14], [0.14, 0.34])  # half the way to the next finger
        ray = np.clip(ridge / gap, 0, 1.2)
        out = step(0.010, 0.075, p)
        colour = mix(colour, np.multiply(base, 1.12), 0.70 * out * step(0.55, 0.10, ray))
        colour = mix(colour, np.multiply(base, 0.74), 0.70 * out * step(0.50, 1.0, ray))
        colour = mix(colour, np.multiply(base, 0.72), 0.45 * step(0.24, 0.08, edge) * out)
        return colour
    base = np.array(FLUKE_UNDER if under else FLUKE_TOP, float)
    colour = np.broadcast_to(base, (*p.shape, 3)) * grain[..., None]
    colour = mix(colour, np.multiply(base, 1.17), 0.60 * step(0.35, 1.5, edge))
    for n, (start, end) in enumerate((((0.004, -0.930), (0.060, -1.005)), ((0.010, -0.920), (0.085, -1.005)), ((0.014, -0.915), (0.108, -1.015)))):
        vein, where = paintkit.polyline_distance(a, b, np.array([start, end]) * LENGTH)  # faint ridges fanning out from the stalk
        colour = mix(colour, np.multiply(base, 0.80), 0.40 * step(0.16, 0.04, vein) * np.sin(np.pi * np.clip(where, 0, 1)))
    colour = mix(colour, base * 0.94, step(0.60, 0.15, a))
    return mix(colour, DUSK, 0.55 * step(0.28, 0.08, edge))


def inside_outline(p, q, shape):
    """Whether points lie within a polygon."""
    inside = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(shape, np.roll(shape, -1, axis=0)):
        if aq != bq:
            inside ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return inside


def paint(faces):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        colour[box][mask[box]] = painter(attrs[box])[mask[box]]
        alpha[mask] = True
        return mask, attrs
    show("skin_right", lambda attrs: paint_skin(attrs, 1))
    show("skin_left", lambda attrs: paint_skin(attrs, -1))
    show("eye", paint_eye)
    show("jaw", paint_jaw)
    show("floor", paint_floor)
    fans = [show(island, lambda attrs, i=island: paint_blade(i, attrs, FLIPPER)) for island in ("flipper", "flipper_under")]
    for island in ("fluke", "fluke_under"):
        show(island, lambda attrs, i=island: paint_blade(i, attrs, FLUKE))
    for name, plain in (("mouth", (152, 92, 88)), ("black", (88, 50, 48)), ("wall", (110, 84, 75)), ("chin", (122, 92, 82)), ("fold", (150, 122, 113))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for mask, attrs in fans:
        alpha[paintkit.grow(mask, 2)] = False
        alpha |= mask & inside_outline(attrs[..., 0] * LENGTH, attrs[..., 1] * LENGTH, FLIPPER.cut)
    for island in ("teeth_upper", "teeth_lower"):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        teeth, solid = paint_teeth(attrs[..., 0], attrs[..., 1], island == "teeth_lower")
        colour[mask], alpha[mask] = teeth[mask], solid[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Whales beat their flukes up and down.

CHAIN = ("body", "rear", "tail", "flukes")
ENDS = (0.0, *JOINTS, 1.0)
ROLL = 80


def undulate(clip, amplitude, wave, share=1.0, lag=0.0, beats=1, roll=0.0, lift=0.0, nod=None):
    """A wave travels down the body, up and down: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the swing at places along the length, in shares of it, `wave` the wavelength; the flukes lag
    behind by further `lag` degrees. Positive degrees about X lift what lies behind a joint. The head holds against most of
    the swing of the body; `nod` adds to it. `roll` degrees lay the animal on its side, `lift` units above its usual place."""
    def swing(d, phase):
        return share * np.interp(d, *amplitude) * np.sin(2 * np.pi * (beats * phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        phase = phase - (lag / 360 / beats if index == 3 else 0)
        return np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(CHAIN):
        clip.rotate(bone, lambda phase, i=index: (heading(i, phase) - (heading(i - 1, phase) if i else 0), 0, 0))
    more = nod or (lambda phase: (0, 0, 0))
    clip.rotate("head", lambda phase: np.add((-0.75 * heading(0, phase), 0, 0), more(phase)))
    lean = np.radians(roll)

    def bob(phase):
        rise = LENGTH * np.interp(0.40, [0, JOINTS[0]], [swing(0.0, phase), swing(JOINTS[0], phase)])
        return rise * np.sin(lean), lift + rise * np.cos(lean), 0  # the file counts X the other way round than the game draws it
    clip.track("root", "position", bob)
    if roll:
        clip.hold("root", "rotation", (0, 0, roll))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))
    swing = ([0, 0.25, 0.57, 0.74, 0.885, 1.0], [0.0050, 0.0030, 0.0145, 0.0390, 0.0665, 0.0990])

    # Hovering: the fans scull in turn while the head sways from side to side, scanning with sound.
    idle = animkit.Clip(4.0, 40)
    undulate(idle, swing, 1.5, 0.18, nod=lambda phase: (1.5 * sine(phase, 2, 40), 7.0 * sine(phase), 1.5 * sine(phase, 1, 60)))
    for side, sign in both:
        idle.rotate(f"flipper_{side}", lambda phase, s=sign: (9.0 * sine(phase, 2, 90 + 90 * s), s * 4.0 * sine(phase, 2, 90 * s), s * 7.0 * sine(phase, 2, 90 * s)))
    clips["idle"] = idle

    # Two beats of 1.25 s; on its side, the nod of the head takes both.
    swim = animkit.Clip(2.5, 56)
    undulate(swim, swing, 1.5, 0.90, lag=18, beats=2, nod=lambda phase: (0, 2.5 * sine(phase), 0))
    for side, sign in both:
        swim.rotate(f"flipper_{side}", lambda phase, s=sign: (2.0 * sine(phase, 2, 90), s * 8, s * 4.0 * sine(phase, 2, 200)))
    clips["swim"] = swim

    on_side = animkit.Clip(2.5, 56)
    undulate(on_side, swing, 1.5, 0.90, lag=18, beats=2, roll=ROLL, lift=SIDE_LIFT, nod=lambda phase: (9.0 * sine(phase, 1, 30), 0, 0))
    for side, sign in both:
        if side == LOWER_FLIPPER:
            on_side.rotate(f"flipper_{side}", lambda phase, s=sign: (FEEL[0] + 3.0 * sine(phase, 1, 60), s * (FEEL[1] + 4.0 * sine(phase, 2, 20)), s * FEEL[2]))
        else:
            on_side.rotate(f"flipper_{side}", lambda phase, s=sign: (2.0 * sine(phase, 2, 90), s * 14, s * (-6 + 4.0 * sine(phase, 2, 200))))
    clips["side"] = on_side

    dart = animkit.Clip(0.4, 24)
    undulate(dart, swing, 1.5, 1.20, lag=14)
    for side, sign in both:
        dart.rotate(f"flipper_{side}", lambda phase, s=sign: (0, s * 30, s * (-4 + 1.5 * sine(phase, 1, 200))))
    clips["dart"] = dart

    # Stranded on its belly: the tail rests on the ground, is lifted with an effort and sinks back; a heavy
    # breath swells the body in between.
    flop = animkit.Clip(3.2, 44)

    def effort(phase, delay=0.0):
        p = (phase - delay) % 1.0
        return np.sin(np.pi * p / 0.55) ** 2 if p < 0.55 else 0.0

    def breath(phase):
        p = (phase - 0.55) % 1.0
        return np.sin(np.pi * p / 0.45) ** 2 if p < 0.45 else 0.0
    for bone, rest, lift, delay in (("rear", -4.5, 9.0, 0.0), ("tail", -7.0, 15.0, 0.04), ("flukes", 6.0, -10.0, 0.09)):
        flop.rotate(bone, lambda phase, r=rest, f=lift, l=delay: (r + f * effort(phase, l), 0, 0))
    flop.rotate("body", lambda phase: (-0.8 * effort(phase, 0.02), 0, 0))
    flop.rotate("head", lambda phase: (5 - 7 * effort(phase, 0.05), 0, 0))
    flop.track("root", "scale", lambda phase: (1 + 0.018 * breath(phase), 1 + 0.018 * breath(phase), 1))
    flop.track("root", "position", lambda phase: (0, 0.018 * breath(phase) * 0.11 * LENGTH, 0))
    flop.rotate("jaw", lambda phase: (1 + 4 * breath(phase) + 1.5 * effort(phase), 0, 0))
    for side, sign in both:
        flop.rotate(f"flipper_{side}", lambda phase, s=sign: (0, s * (4 - 9 * effort(phase, 0.03)), s * (6 + 4 * effort(phase, 0.03))))
    clips["flop"] = flop

    # Holds the beak open; the game lays it over the others for a bite.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
    return clips


SIDE_LIFT, LOWER_FLIPPER, FEEL = 1.6, "left", (0, 46, 6)


def layout_picture(faces):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(faces):
    for island in sorted({face.island for face in faces}):
        uvs = np.concatenate([face.uvs for face in faces if face.island == island])
        print(f"  {island:14}", uvs.min(axis=0).round(1), uvs.max(axis=0).round(1))
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{island} leaves the texture"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    dolphin = build()
    every = dolphin.faces()
    print(f"{len(every)} faces, {dolphin.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", dolphin.json(bounds=(3, 2, 0.5)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(every) if args.layout else paint(every)))
    check_layout(every)
