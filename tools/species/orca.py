"""Orca (Orcinus orca): model, texture and animations of female and male.

    python tools/species/orca.py            writes the asset files
    python tools/species/orca.py --layout   writes textures that show the layout instead

An animal of 600 cm at real size: 16 units to the block, so 96 units from the snout to the notch of the flukes.
Proportions are shares of that length, `d` behind the snout and `y` above the ground. The outline follows a photograph
of a female swimming under water, taken from the side; the white of the underside follows leaping animals seen from below.

The male has the same length here, as the game scales him. His dorsal fin is twice as high and straight, and his
flippers are half as long again; those are meshes of their own (`Model.male`). Both sexes have the same colours.

The single blowhole lies in the middle, 0.105 behind the snout, and is painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, step

NAME = "orca"
WIDTH, HEIGHT = 512, 512
DENSITY = 7.0  # texels per unit
EYE_DENSITY = 14
LENGTH = 96.0
BODY_JOINT, TAIL_JOINT, FLUKE_JOINT = JOINTS = (0.540, 0.730, 0.868)
AXIS = 0.1130  # height of the flukes
GAPE = 34

# Outline: height of back and underside, half width. As far as the corner of the mouth the underside is that of the lower jaw.
OUTLINE = [
    (0.003, 0.1400, 0.1190, 0.0135), (0.009, 0.1475, 0.1130, 0.0240), (0.018, 0.1580, 0.1070, 0.0340), (0.031, 0.1700, 0.1000, 0.0440),
    (0.050, 0.1800, 0.0905, 0.0540), (0.088, 0.1880, 0.0705, 0.0665), (0.108, 0.1905, 0.0620, 0.0715), (0.132, 0.1930, 0.0520, 0.0770),
    (0.163, 0.1965, 0.0405, 0.0830), (0.205, 0.2000, 0.0285, 0.0895), (0.255, 0.2035, 0.0150, 0.0950), (0.315, 0.2045, 0.0050, 0.0985),
    (0.380, 0.2045, 0.0020, 0.0985), (0.440, 0.2010, 0.0065, 0.0955), (0.490, 0.1965, 0.0140, 0.0905), (0.540, 0.1900, 0.0225, 0.0835),
    (0.590, 0.1825, 0.0315, 0.0750), (0.640, 0.1755, 0.0405, 0.0650), (0.685, 0.1700, 0.0480, 0.0550), (0.730, 0.1650, 0.0555, 0.0455),
    (0.780, 0.1595, 0.0640, 0.0355), (0.825, 0.1540, 0.0720, 0.0270), (0.868, 0.1470, 0.0805, 0.0200), (0.910, 0.1360, 0.0905, 0.0140),
    (0.955, 0.1190, 0.1070, 0.0060)]
CORNER = 5  # ring at the corner of the mouth
MOUTH = [(0.0, 0.1290), (0.012, 0.1245), (0.031, 0.1180), (0.050, 0.1125), (0.070, 0.1085), (0.088, 0.1080)]  # line where the jaws meet

# Cross-sections are ellipses; these are the depths of their points, as shares from the back to the belly.
HEAD_SHARES = [0, 0.022, 0.085, 0.180, 0.295, 0.410, 0.520, 0.620, 0.700, 0.840, 0.955, 1]
BODY_SHARES = [0, 0.022, 0.085, 0.180, 0.295, 0.425, 0.560, 0.690, 0.805, 0.900, 0.973, 1]
POINTS, ANCHOR, LIP = 12, 5, 8

EYE_AT, EYE = (0.0790, 0.1190), (0.80, 0.55)   # place; half axes with the lids, in units
FLIPPER_AT = (0.196, 0.072)
BLOW_AT = 0.105
JAW_AT = [0.0045, 0.0145, 0.030, 0.050, 0.070, 0.088, 0.106]
TEETH = 9  # on each side of each jaw; 10 to 14 are known, the hindmost of them hidden here

LAYOUT = {"skin": (3, 3), "skin_back": (3, 228), "dorsal": (402, 3), "fluke": (402, 182), "fluke_under": (402, 262), "flipper": (300, 232),
          "jaw": (300, 400), "floor": (400, 400), "eye": (480, 400), "teeth": (480, 424), "mouth": (300, 480), "black": (320, 480), "wall": (340, 480)}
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


def section(i):
    """Half ring across the body, in units. Before the corner of the mouth it ends at the lip and goes on as the palate."""
    d = STATIONS[i]
    top, bot, w = (float(outline(name, d)) for name in ("top", "bot", "w"))
    shares = np.array(HEAD_SHARES) + (np.array(BODY_SHARES) - HEAD_SHARES) * step(STATIONS[CORNER], 0.205, d)
    round_ = np.sqrt(np.clip(1 - (2 * shares - 1) ** 2, 0, 1)) ** 0.94
    x, y = round_ * w, top - shares * (top - bot)
    if i <= CORNER:  # the lip lies on the line of the mouth
        lip = mouth_line(d)
        y = np.where(shares <= shares[LIP], top - shares / shares[LIP] * (top - lip), lip - (shares - shares[LIP]) / (1 - shares[LIP]) * (lip - bot))
    if i < CORNER:
        x[LIP + 1:] = x[LIP] * np.array([0.78, 0.42, 0])
        y[LIP + 1:] = lip + (top - lip) * np.array([0.05, 0.20, 0.24]) * (i > 0)
    return np.stack([x, y, np.full(POINTS, d - 0.5)], axis=1) * LENGTH


RINGS = [section(i) for i in range(len(STATIONS))]
RING_JOINTS = [int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS]
# On the blunt snout the skin runs outwards more than backwards; there the texture advances with that way.
ALONG = np.array(STATIONS) * LENGTH
for n in range(4, -1, -1):
    ALONG[n] = ALONG[n + 1] - np.linalg.norm(RINGS[n + 1] - RINGS[n], axis=1)[1:LIP].mean()
# The skin is two pieces on the texture, so the ring between them is there twice.
SPLIT = RING_JOINTS[0] + 1
SOURCE = [*range(SPLIT), *range(SPLIT - 1, len(RINGS))]
LOFT = Loft([RINGS[i] for i in SOURCE], DENSITY, anchor=ANCHOR)
for flat_, n in zip(LOFT.flat, SOURCE):
    flat_[:, 0] = ALONG[n] * DENSITY
for part, name_ in ((slice(0, SPLIT), "skin"), (slice(SPLIT, None), "skin_back")):
    # the palate shows a patch, so its places take no room
    shift = np.array(LAYOUT[name_]) - np.concatenate([f if SOURCE[part.start + n] >= CORNER else f[:LIP + 1] for n, f in enumerate(LOFT.flat[part])]).min(axis=0)
    LOFT.flat[part] = [flat_ + shift for flat_ in LOFT.flat[part]]

# The painter counts the way round the head as if the lower jaw belonged to it.
LIP_SHARE = float(Loft.share(RINGS[CORNER])[LIP])
for n in range(CORNER):
    LOFT.girth[n] = LOFT.girth[n] / LOFT.girth[n][LIP] * LIP_SHARE


def beside(d, y):
    """Point of the flank at a height."""
    n = float(np.interp(d, STATIONS, np.arange(len(STATIONS))))
    i = min(int(n), len(RINGS) - 2)
    ring = RINGS[i] * (1 - n + i) + RINGS[i + 1] * (n - i)
    k = float(np.interp(-y * LENGTH, -ring[:LIP + 2, 1], range(LIP + 2)))
    return np.array([np.interp(k, range(POINTS), ring[:, 0]), y * LENGTH, z(d)])


def patch(name, count):
    x, y = np.array(LAYOUT[name]) + 2
    return [(x, y), (x + PATCH - 4, y), (x + PATCH - 4, y + PATCH - 4), (x, y + PATCH - 4)][:count]


# ---------------------------------------------------------------------------------------------
# Fins, flippers and flukes: flat lens-shaped bodies with two sides that meet at the outline.

class Blade:
    """Points are (p, q, half thickness) in shares of the length."""

    def __init__(self, points, faces, far, around):
        self.points = {name: np.array((*point, 0.0)[:3]) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline = [self.points[name][:2] for name in around.split()]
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


def flipper(long, broad):
    """A rounded paddle; p runs outwards, q forwards."""
    points = {"B0": (-0.014, 0.0190, 0.0040), "B1": (-0.014, 0.0000, 0.0110), "B2": (-0.014, -0.0220, 0.0040),
              "E1": (0.014, 0.0235), "E2": (0.046, 0.0290), "E3": (0.083, 0.0250), "E4": (0.109, 0.0110), "E5": (0.119, -0.0080), "E6": (0.111, -0.0260),
              "E7": (0.084, -0.0355), "E8": (0.048, -0.0350), "E9": (0.016, -0.0265), "M1": (0.022, 0.0000, 0.0098), "M2": (0.068, -0.0030, 0.0072)}
    points = {name: (p * (long if p > 0 else 1), q * (broad if p > 0 else (1 + broad) / 2), *rest) for name, (p, q, *rest) in points.items()}
    return Blade(points, ["B0 E1 M1 B1", "E1 E2 M2 M1", "E2 E3 E4 M2", "M2 E4 E5 E6", "M2 E6 E7 E8", "M1 M2 E8 E9", "B1 M1 E9 B2"],
                 ["B0 E2 E8 B2", "E2 E4 E6 E8", "E4 E5 E6"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9 B2")


HER_FLIPPER, HIS_FLIPPER = flipper(1.06, 1.14), flipper(1.52, 1.58)

# The dorsal fins stand in the plane of symmetry: p is d, q the height above the ground.
HER_FIN = Blade({"F0": (0.334, 0.1950), "F1": (0.346, 0.2160), "F2": (0.359, 0.2480), "F3": (0.375, 0.2830), "F4": (0.393, 0.3070), "F5": (0.411, 0.3165),
                 "T": (0.429, 0.3130), "R5": (0.4245, 0.3010), "R4": (0.4170, 0.2790), "R3": (0.4165, 0.2480), "R2": (0.4240, 0.2180), "R1": (0.4400, 0.1930),
                 "M0": (0.390, 0.1930, 0.0115), "M1": (0.390, 0.2190, 0.0088), "M2": (0.392, 0.2520, 0.0062), "M3": (0.399, 0.2870, 0.0036)},
                ["F0 F1 M1 M0", "F1 F2 M2 M1", "F2 F3 M3 M2", "F3 F4 F5 M3", "M3 F5 T R5", "M2 M3 R5 R4", "M2 R4 R3", "M1 M2 R3 R2", "M0 M1 R2 R1"],
                ["F0 F2 R3 R1", "F2 F4 R4 R3", "F4 F5 T R4"], "F0 F1 F2 F3 F4 F5 T R5 R4 R3 R2 R1")
HIS_FIN = Blade({"F0": (0.314, 0.1950), "F1": (0.332, 0.2210), "F2": (0.357, 0.2800), "F3": (0.384, 0.3500), "F4": (0.405, 0.4030), "F5": (0.4165, 0.4290),
                 "T": (0.4270, 0.4380), "R5": (0.4355, 0.4300), "R4": (0.4375, 0.4000), "R3": (0.4350, 0.3400), "R2": (0.4360, 0.2700), "R1": (0.4540, 0.1910),
                 "M0": (0.385, 0.1930, 0.0145), "M1": (0.387, 0.2270, 0.0118), "M2": (0.398, 0.2850, 0.0090), "M3": (0.413, 0.3650, 0.0058)},
                ["F0 F1 M1 M0", "F1 F2 M2 M1", "F2 F3 M3 M2", "F3 F4 M3", "M3 F4 F5 T", "M3 T R5 R4", "M2 M3 R4 R3", "M1 M2 R3 R2", "M0 M1 R2 R1"],
                [], "F0 F1 F2 F3 F4 F5 T R5 R4 R3 R2 R1")
FIN_FRAME = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))

# For the flukes p runs outwards and q is d with the sign turned.
FLUKE = Blade({"R": (0.0, -0.8900, 0.0085), "C0": (0.0, -0.9450, 0.0115), "N": (0.0, -0.9960, 0.0010), "L0": (0.0140, -0.9020),
               "L1": (0.0400, -0.9130), "L2": (0.0720, -0.9320), "L3": (0.1000, -0.9570), "T0": (0.1240, -0.9920), "T1": (0.1230, -1.0020),
               "T2": (0.0960, -1.0000), "T3": (0.0620, -0.9990), "T4": (0.0250, -1.0050), "T5": (0.0070, -1.0060),
               "C1": (0.0360, -0.9560, 0.0085), "C2": (0.0740, -0.9680, 0.0052)},
              ["R L0 L1 C1", "R C1 C0", "L1 L2 C2 C1", "L2 L3 T0 C2", "C2 T0 T1 T2", "C1 C2 T2 T3", "C0 C1 T3 T4", "C0 T4 T5 N"],
              ["R L2 T3 N", "L2 T0 T1 T3", "R L1 L2"], "L0 L1 L2 L3 T0 T1 T2 T3 T4 T5 N")
FLUKE_FRAME = (np.array([0, AXIS * LENGTH, z(0)]), np.array([1.0, 0, 0]), np.array([0, 0, -1.0]), np.array([0, 1.0, 0]))


def flipper_frame(droop, sweep, tilt=12):
    """Held out from the flank, drooping and swept back."""
    droop, sweep, tilt = np.radians((droop, sweep, tilt))
    out = np.array([np.cos(droop), -np.sin(droop), 0])
    ahead = np.array([0, np.sin(tilt), -np.cos(tilt)])
    ahead = unit(ahead - out * np.dot(out, ahead))
    out, ahead = np.cos(sweep) * out - np.sin(sweep) * ahead, np.cos(sweep) * ahead + np.sin(sweep) * out
    normal = np.cross(ahead, out)
    return beside(*FLIPPER_AT), out, ahead, normal if normal[1] > 0 else -normal


HER_FRAME, HIS_FRAME = flipper_frame(39, 33), flipper_frame(22, 33)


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
        return spot + a * along + b * up + (0.26 * height - 0.07) * normal, corner + EYE_DENSITY * np.array([a, -b]), (a / EYE[0], b / EYE[1])
    return place


def add_eye(mesh, count=8):
    """A low mound on each side."""
    place = eye_place()
    angles = 2 * np.pi * (np.arange(count) + 0.5) / count
    outer, top = [place(1.0, a, 0) for a in angles], [place(0.60, a, 1) for a in angles]
    faces = [[outer[j], outer[(j + 1) % count], top[(j + 1) % count], top[j]] for j in range(count)]
    faces += [[top[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    normal = frame_of([outer[j][0] for j in (0, 2, 4, 6)])[1]
    normal = normal * np.sign(normal[0])
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for face in faces:
            mesh.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)


def jaw_rings():
    """Half rings of the lower jaw: the middle of its upper side, the gum, the lip, the side, below it, the middle of its underside.
    The last one lies within the throat, so that no gap opens behind the jaw."""
    rings = []
    shares = np.array(HEAD_SHARES[LIP:])
    round_ = np.sqrt(1 - (2 * shares - 1) ** 2) ** 0.94
    for d in JAW_AT:
        inner = 0.975 if d > STATIONS[CORNER] else 0.90 if d < 0.01 else 0.995
        lip, bot = mouth_line(d) - 0.0003, float(outline("bot", d)) + (0.002 if d < 0.01 else 0.003 if inner == 0.975 else 0)
        high = lip - bot
        x, y = round_ * float(outline("w", d)) * inner, lip - (shares - shares[0]) / (1 - shares[0]) * high
        rings.append(np.array([(0, lip - (0.10 if d > 0.01 else 0) * high, 0), (0.80 * x[0], lip - 0.02 * high, 0), *((x[k], y[k], 0) for k in range(4))]) * LENGTH + (0, 0, z(d)))
    return rings


def add_jaw(mesh):
    rings = jaw_rings()
    start = rings[0][0, 2]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a, b in zip(rings, rings[1:]):
            inside = (0, (a[:, 1].mean() + b[:, 1].mean()) / 2, (a[0, 2] + b[0, 2]) / 2)
            for island, first, last in (("floor", 0, 2), ("jaw", 2, 5)):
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
        px, py = LAYOUT["jaw"]
        for corners in ((0, 2, 3), (0, 3, 4, 5)):
            mesh.add([rings[0][k] * flip for k in corners], [(px + 0.5, py + 0.5 + 0.8 * k) for k in corners], outward=(0, 0, -1), island="jaw", mirrored=True)


def add_teeth(body, jaw):
    """Conical teeth that lean back a little; those of the lower jaw stand between those of the upper one."""
    px, py = LAYOUT["teeth"]
    for mesh, way, first in ((body, -1, 0.0200), (jaw, 1, 0.0165)):
        for n in range(TEETH):
            share = n / (TEETH - 1)
            d = first + share * 0.049
            high, wide = np.interp(share, [0, 0.15, 0.7, 1], [0.60, 0.85, 0.85, 0.60]), 0.24
            foot = np.array([float(outline("w", d)) * 0.905 * 0.81, mouth_line(d) - 0.0004, d - 0.5]) * LENGTH
            tip = foot + (-0.05, way * high, 0.12)
            base = [foot + np.array(p) for p in ((wide, -way * 0.12, 0), (-wide * 0.6, -way * 0.12, -wide), (-wide * 0.6, -way * 0.12, wide))]
            for side in (1, -1):
                flip = np.array([side, 1, 1])
                for m in range(3):
                    u = px + 1 + 7 * m
                    mesh.add([base[m] * flip, base[(m + 1) % 3] * flip, tip * flip], [(u, py + 8), (u + 5, py + 8), (u + 2.5, py + 1)], inside=foot * flip, island="teeth",
                             attrs=[(0, 0), (1, 0), (0.5, 1)], mirrored=n > 0 or side < 0 or way > 0)


def add_snout(mesh, far=False):
    """Closes the skin in front of its first ring."""
    ring = RINGS[0]
    front = np.array([0, ring[LIP, 1] + 0.42 * (ring[0, 1] - ring[LIP, 1]), z(0.0)])
    for side in (1, -1):
        for corners in ((0, 2, 5), (5, LIP, 11)) if far else ((0, 1, 2), (2, 3, 4), (4, 5, 6), (6, 7, 8), (8, 11)):
            points = [front] + [ring[k] * (side, 1, 1) for k in corners]
            mesh.add(points, patch("black", len(points)), outward=(0, 0, -1), island="black", mirrored=far)


# ---------------------------------------------------------------------------------------------

def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(outline("top", d) + outline("bot", d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.40)[1], 0))
    body = model.bone("body", "root", middle_of(0.34))
    meshes = [model.bone(name, parent, middle_of(d)) for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS)]
    jaw = model.bone("jaw", "body", (0, MOUTH[-1][1] * LENGTH, z(STATIONS[CORNER])))
    fin = model.bone("dorsal_fin_1", "body", (0, 0.195 * LENGTH, z(0.390)))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", beside(*FLIPPER_AT) * (sign, 1, 1))

    for i, k, side, points, flat, attrs in LOFT.quads(range(SPLIT - 1)):
        if i < CORNER and k >= LIP:  # palate and back of the mouth
            island = "wall" if i == CORNER - 1 else "black" if k == LIP or i == 0 else "mouth"  # a dark lip runs along the palate
            uvs = patch(island, 4)
            if island == "wall" and k == LIP:  # folded inwards, or it would come through the jaw
                body.add([points[n] for n in (0, 1, 3)], patch("black", 3), outward=(0, -1, -0.3), island="black", mirrored=side < 0)
                points, uvs = points[1:], uvs[1:]
            body.add(points, uvs, outward=(0, -1, -0.3), island=island, mirrored=side < 0)
        else:
            body.add(points, flat, inside=(0, points[0][1] * 0 + LOFT.rings[i][[0, LIP], 1].mean(), np.mean([p[2] for p in points])), island="skin", attrs=attrs, mirrored=side < 0)
    add_snout(body)
    add_eye(body)
    add_jaw(jaw)
    add_teeth(body, jaw)

    joints = [SPLIT, RING_JOINTS[1] + 1, RING_JOINTS[2] + 1, len(LOFT.rings) - 1]
    for mesh, first, last in zip(meshes, joints, joints[1:]):
        for i, _, side, points, flat, attrs in LOFT.quads(range(first, last)):
            mesh.add(points, flat, inside=(0, LOFT.rings[i][:, 1].mean(), np.mean([p[2] for p in points])), island="skin", attrs=attrs, mirrored=side < 0)
        # A sleeve inside each joint moves with the hind part and fills the gap that opens when the joint bends.
        ring = LOFT.rings[first]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.28 * (ring[0, 1] - ring[-1, 1])
        sleeve = Loft([(ring - centre) * (0.90, 0.88, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=ANCHOR)
        sleeve.flat = [LOFT.flat[first] + (DENSITY * reach, 0), LOFT.flat[first]]  # shows the skin behind it
        for _, _, side, points, flat, _ in sleeve.quads():
            mesh.add(points, flat, inside=centre, island="skin", mirrored=True)

    for island, side in (("fluke", 1), ("fluke_under", -1)):
        for mirror in (False, True):
            FLUKE.add_to(meshes[2], FLUKE_FRAME, island, side, mirror=mirror)

    def limbs(blade, frame, dorsal, meshes_, far=False):
        for name, mirror in (("right", False), ("left", True)):
            for side in (1,) if far else (1, -1):
                blade.add_to(meshes_.setdefault(f"pectoral_{name}", Mesh()), frame, "flipper", side, turned=True, mirror=mirror, borrowed=far or side < 0, far=far)
        for side in (1,) if far else (1, -1):
            dorsal.add_to(meshes_.setdefault("dorsal_fin_1", Mesh()), FIN_FRAME, "dorsal", side, borrowed=far or side < 0, far=far)
    limbs(HER_FLIPPER, HER_FRAME, HER_FIN, {"pectoral_left": model.mesh("pectoral_left"), "pectoral_right": model.mesh("pectoral_right"), "dorsal_fin_1": fin})
    limbs(HIS_FLIPPER, HIS_FRAME, HIS_FIN, model.male)

    eye = eye_place()
    model.add_far(LOFT, np.zeros(2), {"body": (0, SPLIT - 1), "rear": (joints[0], joints[1]), "tail": (joints[1], joints[2]), "caudal_fin": (joints[2], joints[3])},
                  mouth=CORNER, lip=LIP, eye=[eye(1.0, a, 0.6)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0058)
    add_snout(model.far["body"], far=True)
    limbs(HER_FLIPPER, HER_FRAME, HER_FIN, model.far, far=True)
    for mirror in (False, True):
        for island, side in (("fluke", 1), ("fluke_under", -1)):  # white below, black above, a hair apart
            FLUKE.add_to(model.far["caudal_fin"], FLUKE_FRAME, island, side, mirror=mirror, borrowed=True, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it. `t` is the share of the
# way round the body from the middle of the back to the middle of the belly.

WHITE, CREAM, SHADOW = (240, 242, 241), (236, 233, 223), (212, 218, 223)
BLACK, SHEEN, LOW = (29, 30, 35), (45, 47, 55), (23, 24, 28)
SADDLE = (138, 142, 150)

GIRTH = np.array([np.hypot(*np.diff(ring[:, :2], axis=0).T).sum() for ring in RINGS])

# Edge of the white on the underside, as (d, t): the throat, narrow between the flippers, then a band along the belly.
THROAT = [(0.080, LIP_SHARE - 0.004), (0.094, LIP_SHARE + 0.004), (0.110, LIP_SHARE + 0.030), (0.135, 0.735), (0.160, 0.785), (0.182, 0.835), (0.200, 0.895), (0.216, 0.930),
          (0.236, 0.932), (0.262, 0.905), (0.300, 0.880), (0.350, 0.868), (0.400, 0.862), (0.435, 0.850), (0.500, 0.830), (0.560, 0.845), (0.620, 0.880),
          (0.670, 0.905), (0.705, 0.930), (0.728, 0.970), (0.740, 1.010)]
# The lobe that sweeps up the flank, and the saddle behind the dorsal fin.
LOBE = [(0.432, 0.880), (0.452, 0.800), (0.470, 0.700), (0.492, 0.610), (0.522, 0.555), (0.560, 0.530), (0.600, 0.530), (0.640, 0.550), (0.668, 0.585), (0.678, 0.620),
        (0.668, 0.650), (0.640, 0.675), (0.606, 0.705), (0.582, 0.750), (0.570, 0.800), (0.568, 0.880)]
HOOK = [(0.440, -0.08), (0.428, 0.060), (0.402, 0.115), (0.382, 0.165), (0.374, 0.225), (0.378, 0.290), (0.392, 0.345), (0.404, 0.330), (0.410, 0.275), (0.432, 0.240),
        (0.468, 0.190), (0.510, 0.125), (0.556, 0.070), (0.592, 0.030), (0.600, -0.08)]


def smooth(points, closed, times=2):
    """Rounds the corners of a line."""
    points = np.asarray(points, float)
    for _ in range(times):
        nexts = np.roll(points, -1, axis=0) if closed else points[1:]
        heads = points if closed else points[:-1]
        between = np.stack([0.75 * heads + 0.25 * nexts, 0.25 * heads + 0.75 * nexts], axis=1).reshape(-1, 2)
        points = between if closed else np.concatenate([points[:1], between, points[-1:]])
    return points


def within(d, t, girth, points):
    """Distance to the edge of a closed shape in units, positive inside."""
    points = smooth(points, True)
    inside = np.zeros(d.shape, bool)
    best = np.full(d.shape, np.inf)
    for (d1, t1), (d2, t2) in zip(points, np.roll(points, -1, axis=0)):
        if t1 != t2:
            inside ^= ((t1 > t) != (t2 > t)) & (d < (d2 - d1) * (t - t1) / (t2 - t1) + d1)
        ax, ay, bx, by = (d - d1) * LENGTH, (t - t1) * girth, (d2 - d1) * LENGTH, (t2 - t1) * girth
        s = np.clip((ax * bx + ay * by) / np.maximum(bx * bx + by * by, 1e-9), 0, 1)
        best = np.minimum(best, np.hypot(ax - s * bx, ay - s * by))
    return np.where(inside, best, -best)


def cover(distance, soft=0.16):
    return step(-soft / 2, soft / 2, distance)


def black(a, b, t, seed=11):
    """Glossy black: a broad sheen on the upper flank and faint clouds."""
    colour = paintkit.ramp(t, [0, 0.10, 0.24, 0.42, 0.62, 1.0], [BLACK, np.multiply(BLACK, 1.12), SHEEN, np.multiply(BLACK, 1.12), BLACK, LOW])
    cloud = noise(a * 0.13 + 1.6 * noise(a * 0.2, b * 0.2, seed + 1), b * 0.24, seed)
    return colour * (1 + 0.22 * (cloud - 0.5) + 0.10 * (noise(a * 0.75, b * 0.85, seed + 2) - 0.5))[..., None]


def paint_skin(attrs):
    x, y, along, k, _, t = (attrs[..., i] for i in range(6))
    d = along / LENGTH + 0.5
    girth = np.interp(d, STATIONS, GIRTH)
    a, b = d * LENGTH, t * girth
    y = y / LENGTH
    colour = black(a, b, t)

    # saddle: soft towards the back, with darker wisps
    wisp = noise(a * 0.55 + b * 0.35, b * 0.9, 31) - 0.5
    saddle = step(-0.35, 0.75, within(d, t, girth, HOOK) + 0.8 * wisp)
    colour = mix(colour, np.multiply(SADDLE, 1.0), 0.86 * saddle * (0.86 + 0.28 * noise(a * 0.30, b * 0.7, 33)) * np.interp(d, [0.46, 0.60], [1, 0.62]))

    # the white of throat, belly and flank
    edge = np.asarray(smooth(THROAT, False))
    under = (t - np.interp(d, edge[:, 0], edge[:, 1])) * girth * np.interp(d, [0.17, 0.19, 0.22, 0.24], [0.9, 0.7, 0.7, 0.9])
    white = np.maximum(cover(under) * (d < 0.745), cover(within(d, t, girth, LOBE))) * (d > 0.0878)
    pale = paintkit.ramp(t, [0.45, 0.60, 0.80, 1.0], [WHITE, WHITE, (232, 235, 236), SHADOW])
    pale = mix(pale, np.multiply(CREAM, np.interp(t, [0.6, 1.0], [1.0, 0.93])[..., None]), step(0.24, 0.12, d))
    pale = pale * (1 + 0.035 * (noise(a * 0.22, b * 0.30, 41) - 0.5) + 0.02 * (noise(a * 0.9, b, 43) - 0.5))[..., None]
    colour = mix(colour, pale, white)
    # navel and the slit in front of the stalk
    colour = mix(colour, (120, 124, 130), 0.75 * step(0.42, 0.15, np.hypot((d - 0.462) * LENGTH * 0.6, x)) * (t > 0.9))
    colour = mix(colour, (70, 72, 78), 0.80 * step(1.0, 0.6, np.hypot((d - 0.655) * LENGTH / 2.4, x / 0.30)) * (t > 0.9))

    # the patch behind the eye: round in front, narrower behind, where it lies a little lower
    dx, dy = (d - 0.1115) * LENGTH, (y - 0.1330) * LENGTH
    p, q = dx * np.cos(0.17) - dy * np.sin(0.17), dy * np.cos(0.17) + dx * np.sin(0.17)
    half = 1.62 * np.interp(p, [-3.9, 3.9], [1.05, 0.80])
    patch_ = (1 - np.sqrt((p / 3.95) ** 2 + (q / half) ** 2)) * 1.6
    colour = mix(colour, np.multiply(WHITE, 0.985), cover(patch_) * (k < LIP))

    # head: a grey gleam along the upper lip, a shallow fold round the eye and behind the mouth, the blowhole
    if (d < 0.2).any():
        lip = np.interp(d, *np.array(MOUTH).T)
        colour = mix(colour, (60, 61, 68), 0.45 * step(0.55, 0.15, np.abs((y - lip) * LENGTH - 0.75)) * (d < 0.086))
        colour = mix(colour, (12, 12, 15), 0.85 * step(0.34, 0.12, (y - lip) * LENGTH) * (d < 0.089) * (k < LIP + 0.01))
        ex, ey = (d - EYE_AT[0]) * LENGTH, (y - EYE_AT[1]) * LENGTH
        ring = np.hypot(ex * 0.75, ey)
        colour = mix(colour, (62, 63, 70), 0.45 * step(0.35, 0.1, np.abs(ring - 0.92)) * (1 - white) * (cover(patch_) < 0.1) * (d < 0.12))
        hole = np.hypot((d - BLOW_AT) * LENGTH + 0.45 * x * x, 0)
        near = (t < 0.12) & (np.abs(d - BLOW_AT) < 0.02)
        colour = mix(colour, (74, 76, 84), 0.7 * near * step(0.75, 0.35, hole) * step(1.35, 1.0, np.abs(x)))
        colour = mix(colour, (6, 6, 8), near * step(0.30, 0.16, hole) * step(1.05, 0.85, np.abs(x)))

    # a few old rakes of teeth, faint
    colour = mix(colour, (96, 99, 107), 0.30 * rakes(a, b) * (1 - white) * (1 - 0.7 * saddle))
    # shadow where flipper and fin join
    fd, fy = FLIPPER_AT
    colour = colour * (1 - 0.35 * step(1.3, 0.6, np.hypot((d - fd) / 0.026, (y - fy) / 0.014)) * (k > 4))[..., None]
    return colour


def rakes(a, b):
    result = np.zeros(np.shape(a))
    for x, y, long, lean, count in ((57, 7.0, 4.6, 0.32, 3), (33, 10.5, 3.6, -0.25, 2)):
        way, across = np.array([np.cos(lean), np.sin(lean)]), np.array([-np.sin(lean), np.cos(lean)])
        for n in range(count):
            start = np.array([x, y]) + 0.62 * n * across + 0.3 * n * way
            points = [start + s * long * (1 - 0.15 * n) * way + 0.5 * s * s * across for s in (0, 0.33, 0.66, 1)]
            distance, where = paintkit.polyline_distance(a, b, points)
            result = np.maximum(result, step(0.17, 0.07, distance) * np.sin(np.pi * np.clip(where, 0.08, 0.92)))
    return result


def paint_eye(attrs):
    """A small dark brown eye between grey lids."""
    a, b = attrs[..., 0], attrs[..., 1]
    colour = np.broadcast_to(np.array((40, 41, 47), float), (*a.shape, 3)).copy()
    opening = np.hypot(a / 0.70, b / 0.56)
    colour = mix(colour, (74, 75, 83), 0.8 * step(1.45, 1.15, opening))
    colour = mix(colour, (70, 46, 34), step(1.05, 0.92, opening))
    colour = mix(colour, (10, 9, 11), step(0.62, 0.48, np.hypot(a / 0.62, b / 0.60)))
    return mix(colour, (214, 222, 228), 0.9 * (np.maximum(np.abs(a + 0.18), np.abs(b - 0.18) * 0.8) < 0.10))


def paint_jaw(attrs):
    """White up to the narrow dark lip, which is broader at the tip."""
    a, b, whole = (attrs[..., i] for i in range(3))
    colour = mix(np.broadcast_to(np.array(CREAM, float), (*a.shape, 3)), np.multiply(CREAM, 0.93), step(0.45, 1.0, b / np.maximum(whole, 0.1)))
    colour = colour * (1 + 0.03 * (noise(a * 0.4, b * 0.5, 83) - 0.5))[..., None]
    lip = np.interp(a, [0, 0.8, 2.0, 7.6, 8.4], [0.62, 0.40, 0.24, 0.24, 0.40])
    return mix(colour, BLACK, cover(lip - b))


def paint_floor(attrs):
    """Upper side of the lower jaw: dark lip, pink gum and a paler tongue."""
    a, b, whole = (attrs[..., i] for i in range(3))
    across = b / np.maximum(whole, 0.05)
    colour = mix(np.broadcast_to(np.array((206, 142, 142), float), (*a.shape, 3)), (178, 108, 112), step(0.45, 0.62, across))
    colour = mix(colour, (120, 66, 72), step(5.5, 8.5, a))
    colour = mix(colour, BLACK, step(0.90, 0.95, across))
    return colour * (0.96 + 0.08 * noise(a * 0.7, b * 0.8, 89))[..., None]


def paint_blade(island, attrs, blade):
    p, q = attrs[..., 0], attrs[..., 1]
    a, b = p * LENGTH, q * LENGTH
    edge, _ = paintkit.polyline_distance(a, b, blade.outline)
    colour = np.broadcast_to(np.array(BLACK, float), (*p.shape, 3)).copy()
    colour = colour * (1 + 0.24 * (noise(a * 0.22, b * 0.22, 101) - 0.5) + 0.10 * (noise(a * 0.8, b * 0.8, 102) - 0.5))[..., None]
    if island == "fluke_under":  # white with a black rim, broad and ragged behind
        rear = np.interp(p, [0, 0.03, 0.09, 0.125], [0.978, 0.980, 0.984, 0.976]) + 0.004 * (noise(a * 0.8, 3.3, 107) - 0.5)
        front = edge - np.interp(p, [0, 0.03, 0.10], [1.2, 0.45, 0.75])
        shape = np.minimum(front, (rear + q) * LENGTH)
        tone = mix(np.broadcast_to(np.array(WHITE, float), colour.shape), SHADOW, step(0.02, 0.0, p) * 0.7)
        return mix(colour, tone * (1 + 0.04 * (noise(a * 0.5, b * 0.5, 109) - 0.5))[..., None], cover(shape) * step(0.0895, 0.0905, -q - 0.8))
    sheen = step(0.4, 1.6, edge) * step(4.5, 2.2, edge)
    colour = mix(colour, SHEEN, 0.55 * sheen)
    return mix(colour, (66, 68, 76), 0.45 * step(0.30, 0.10, edge))


def paint(faces, fin, paddle):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        colour[box][mask[box]] = painter(attrs[box])[mask[box]]
        alpha[mask] = True
    show("skin", paint_skin)
    show("eye", paint_eye)
    show("jaw", paint_jaw)
    show("floor", paint_floor)
    for island, blade in (("dorsal", fin), ("flipper", paddle), ("fluke", FLUKE), ("fluke_under", FLUKE)):
        show(island, lambda attrs, i=island, s=blade: paint_blade(i, attrs, s))
    show("teeth", lambda attrs: paintkit.ramp(attrs[..., 1], [0, 0.3, 1], [(206, 188, 160), (236, 228, 206), (248, 244, 232)]))
    for name, plain in (("mouth", (168, 98, 104)), ("black", BLACK), ("wall", (150, 84, 90))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["wall"]
    colour[py:py + PATCH, px + PATCH - 4:px + PATCH] = np.multiply(CREAM, 0.95)
    return paintkit.bleed(colour, alpha, 2)


# ---------------------------------------------------------------------------------------------
# Animations. Whales beat their flukes up and down.

CHAIN = ("body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)


def undulate(clip, amplitude, wave, share=1.0, lag=0.0):
    """A wave travels down the body, up and down: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the swing at places along the length, in shares of it, `wave` the wavelength; the flukes lag
    behind by further `lag` degrees. Positive degrees about X lift what lies behind a joint."""
    def swing(d, phase):
        return share * np.interp(d, *amplitude) * np.sin(2 * np.pi * (phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        phase = phase - (lag / 360 if index == 3 else 0)
        return np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(CHAIN):
        clip.rotate(bone, lambda phase, i=index: (heading(i, phase) - (heading(i - 1, phase) if i else 0), 0, 0))
    clip.track("root", "position", lambda phase: (0, LENGTH * np.interp(0.34, [0, JOINTS[0]], [swing(0.0, phase), swing(JOINTS[0], phase)]), 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))
    swing = ([0, 0.25, 0.54, 0.73, 0.868, 1.0], [0.0060, 0.0030, 0.0120, 0.0370, 0.0660, 0.1000])

    # Gliding: the flukes hardly stir, the flippers scull.
    idle = animkit.Clip(5.0, 40)
    undulate(idle, swing, 1.5, 0.20)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (4.0 * sine(phase, 1, 60), 0, s * 5.0 * sine(phase, 1, 20 + 25 * s)))
    idle.rotate("jaw", lambda phase: (0.3 + 0.3 * sine(phase, 1, 90), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(1.8, 36)
    undulate(swim, swing, 1.5, 0.90, lag=18)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.5 * sine(phase, 1, 90), s * 8, s * 3.0 * sine(phase, 1, 200)))
    clips["swim"] = swim

    dart = animkit.Clip(0.9, 36)
    undulate(dart, swing, 1.5, 1.25, lag=14)
    for side, sign in both:
        dart.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 30, s * (-6 + 1.5 * sine(phase, 1, 200))))
    clips["dart"] = dart

    # Stranded, upright on its belly: the tail rests on the ground, is lifted with an effort and sinks back; a heavy
    # breath swells the body in between.
    flop = animkit.Clip(4.0, 48)

    def effort(phase, delay=0.0):
        p = (phase - delay) % 1.0
        return np.sin(np.pi * p / 0.55) ** 2 if p < 0.55 else 0.0

    def breath(phase):
        p = (phase - 0.55) % 1.0
        return np.sin(np.pi * p / 0.45) ** 2 if p < 0.45 else 0.0
    for bone, rest, lift, delay in (("rear", -5.0, 7.0, 0.0), ("tail", -5.0, 11.0, 0.04), ("caudal_fin", 4.0, -9.0, 0.09)):
        flop.rotate(bone, lambda phase, r=rest, f=lift, l=delay: (r + f * effort(phase, l), 0, 0))
    flop.rotate("body", lambda phase: (-0.8 * effort(phase, 0.02), 0, 0))
    flop.track("root", "scale", lambda phase: (1 + 0.018 * breath(phase), 1 + 0.018 * breath(phase), 1))
    flop.track("root", "position", lambda phase: (0, 0.018 * breath(phase) * 0.1 * LENGTH, 0))
    flop.rotate("jaw", lambda phase: (2 + 6 * breath(phase) + 2 * effort(phase), 0, 0))
    for side, sign in both:
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (4 - 9 * effort(phase, 0.03)), s * (12 + 4 * effort(phase, 0.03))))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a bite.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
    return clips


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
    whale = build()
    hers = whale.faces()
    his = [face for name, bone in whale.bones.items() for face in whale.male.get(name, bone.mesh).faces]
    print(f"{len(hers)} faces, {whale.far_faces()} from afar, male {len(his)}")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", whale.json(bounds=(8, 5, 1.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for file, faces, fin_, paddle_ in ((NAME, hers, HER_FIN, HER_FLIPPER), (f"{NAME}_male", his, HIS_FIN, HIS_FLIPPER)):
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(faces) if args.layout else paint(faces, fin_, paddle_)))
        check_layout(faces)
