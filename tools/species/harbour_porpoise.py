"""Harbour porpoise (Phocoena phocoena): model, texture and animations. Both sexes look alike.

    python tools/species/harbour_porpoise.py            writes the asset files
    python tools/species/harbour_porpoise.py --layout   writes a texture that shows the layout instead

An animal of 160 cm at real size: 16 units to the block, so 25.6 units from the snout to the notch of the flukes.
Proportions are shares of that length, `d` behind the snout and `y` above the ground. The outline follows photographs of
whole animals from the side, laid out straight along the middle of the body.

No beak: the forehead rises steeply from the lip and runs into the back without a crease. The body is as round as a barrel
and passes into a stalk with a keel above and below. The blowhole lies in the middle and is painted, as is the dark stripe
from the mouth to the flipper. The tiny spade-shaped teeth are cut out of a strip in each jaw.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, step

NAME = "harbour_porpoise"
WIDTH, HEIGHT = 512, 256
DENSITY = 20.0  # texels per unit
EYE_DENSITY, TOOTH_DENSITY = 24, 32
LENGTH = 25.6
# The first joint lies behind the dorsal fin, so that the fin stays in the back when the stalk bends.
BODY_JOINT, TAIL_JOINT, FLUKE_JOINT = JOINTS = (0.600, 0.745, 0.872)
AXIS = 0.1270  # height of the flukes
GAPE = 28

# Outline: height of back and underside, half width. As far as the corner of the mouth the underside is that of the lower jaw.
OUTLINE = [
    (0.003, 0.1030, 0.0725, 0.0215), (0.011, 0.1185, 0.0640, 0.0300), (0.027, 0.1405, 0.0540, 0.0430), (0.047, 0.1590, 0.0450, 0.0545),
    (0.068, 0.1730, 0.0370, 0.0640), (0.100, 0.1880, 0.0275, 0.0745), (0.140, 0.2010, 0.0190, 0.0840), (0.195, 0.2120, 0.0125, 0.0925),
    (0.260, 0.2200, 0.0085, 0.0980), (0.335, 0.2240, 0.0078, 0.1000), (0.410, 0.2245, 0.0100, 0.0975), (0.475, 0.2220, 0.0155, 0.0920),
    (0.540, 0.2160, 0.0255, 0.0830), (0.600, 0.2070, 0.0385, 0.0715), (0.670, 0.1945, 0.0570, 0.0560), (0.745, 0.1810, 0.0765, 0.0385),
    (0.812, 0.1690, 0.0920, 0.0245), (0.872, 0.1560, 0.1040, 0.0150), (0.915, 0.1435, 0.1120, 0.0100), (0.952, 0.1320, 0.1200, 0.0045)]
CORNER = 4  # ring at the corner of the mouth
# Line where the jaws meet: short and straight, rising towards the eye.
MOUTH = [(0.0, 0.0855), (0.002, 0.0858), (0.011, 0.0880), (0.027, 0.0925), (0.047, 0.0988), (0.068, 0.1065)]

# Cross-sections are ellipses; these are the depths of their points, as shares from the back to the belly.
HEAD_SHARES = [0, 0.028, 0.110, 0.230, 0.365, 0.490, 0.600, 0.700, 0.840, 0.955, 1]
BODY_SHARES = [0, 0.024, 0.095, 0.205, 0.340, 0.490, 0.640, 0.775, 0.885, 0.970, 1]
POINTS, ANCHOR, LIP = 11, 4, 7

EYE_AT, EYE = (0.1010, 0.1220), (0.30, 0.22)   # place; half axes with the lids, in units
FLIPPER_AT = (0.212, 0.060)
BLOW_AT = 0.108
JAW_AT = [0.0035, 0.0110, 0.027, 0.047, 0.068, 0.088]

LAYOUT = {"skin": (3, 3), "dorsal": (3, 175), "fluke": (100, 175), "fluke_under": (170, 175), "flipper": (240, 174),
          "jaw": (278, 175), "floor": (326, 175), "eye": (364, 175), "teeth": (326, 212), "mouth": (386, 175), "black": (402, 175), "wall": (418, 175), "throat": (434, 175)}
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


def around(share, d):
    """Half width of the body at a depth, 0 on the back and 1 on the belly, as a share of the greatest one."""
    keeled = 0.96 + 0.55 * step(0.62, 0.84, d)  # the stalk has a sharp keel above and below
    return np.sqrt(np.clip(1 - (2 * np.asarray(share) - 1) ** 2, 0, 1)) ** keeled


def lip_height(d, top, bot):
    """The line of the mouth, and its continuation behind the corner, which sinks into the usual spacing of the points."""
    corner = STATIONS[CORNER]
    if d <= corner:
        return mouth_line(d)
    usual = lambda high, low: high - HEAD_SHARES[LIP] * (high - low)
    raised = mouth_line(corner) - usual(float(outline("top", corner)), float(outline("bot", corner)))
    fade = float(step(0.42, corner, d))
    return usual(top, bot) + raised * fade * fade * (3 - 2 * fade)


def section(i):
    """Half ring across the body, in units. Before the corner of the mouth it ends at the lip and goes on as the palate."""
    d = STATIONS[i]
    top, bot, w = (float(outline(name, d)) for name in ("top", "bot", "w"))
    shares = np.array(HEAD_SHARES) + (np.array(BODY_SHARES) - HEAD_SHARES) * step(0.10, 0.42, d)
    lip = lip_height(d, top, bot)
    straight = top - shares * (top - bot)
    bent = np.where(shares <= shares[LIP], top - shares / shares[LIP] * (top - lip), lip - (shares - shares[LIP]) / (1 - shares[LIP]) * (lip - bot))
    y = bent + (straight - bent) * step(0.10, 0.42, d)
    x = around((top - y) / (top - bot), d) * w
    if i < CORNER:
        x[LIP + 1:] = x[LIP] * np.array([0.60, 0.60, 0])
        y[LIP + 1:] = lip + (top - lip) * np.array([0.16, 0.16, 0.24]) * (i > 0)
    return np.stack([x, y, np.full(POINTS, d - 0.5)], axis=1) * LENGTH


RINGS = [section(i) for i in range(len(STATIONS))]
RING_JOINTS = [int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS]
# On the forehead the skin runs outwards more than backwards; there the texture advances with that way.
ALONG = np.array(STATIONS) * LENGTH
for n in range(CORNER - 1, -1, -1):
    ALONG[n] = ALONG[n + 1] - np.linalg.norm(RINGS[n + 1] - RINGS[n], axis=1)[1:LIP].mean()
LOFT = Loft(RINGS, DENSITY, anchor=ANCHOR)
for n, flat_ in enumerate(LOFT.flat):
    flat_[:, 0] = ALONG[n] * DENSITY
# the palate shows a patch, so its places take no room
SHIFT = np.array(LAYOUT["skin"]) - np.concatenate([f if n >= CORNER else f[:LIP + 1] for n, f in enumerate(LOFT.flat)]).min(axis=0)
LOFT.flat = [flat_ + SHIFT for flat_ in LOFT.flat]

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


# A short flipper with a rounded tip; p runs outwards, q forwards.
FLIPPER = Blade({"B0": (-0.024, 0.0210, 0.0030), "B1": (-0.020, 0.0000, 0.0095), "B2": (-0.020, -0.0240, 0.0030),
                 "E1": (-0.002, 0.0265), "E2": (0.042, 0.0245), "E3": (0.083, 0.0130), "E4": (0.112, -0.0040), "E5": (0.130, -0.0240), "E6": (0.123, -0.0350),
                 "E7": (0.092, -0.0360), "E8": (0.052, -0.0320), "E9": (0.014, -0.0270), "M1": (0.022, 0.0000, 0.0085), "M2": (0.068, -0.0070, 0.0055)},
                ["B0 E1 M1 B1", "E1 E2 M2 M1", "E2 E3 E4 M2", "M2 E4 E5 E6", "M2 E6 E7 E8", "M1 M2 E8 E9", "B1 M1 E9 B2"],
                ["B0 E2 E8 B2", "E2 E4 E6 E8", "E4 E5 E6"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9 B2")

# The dorsal fin, a low triangle on a broad base, stands in the plane of symmetry: p is d, q the height above the ground.
DORSAL = Blade({"F0": (0.418, 0.2176), "F1": (0.452, 0.2282), "F2": (0.485, 0.2407), "F3": (0.520, 0.2557), "F4": (0.548, 0.2670), "F5": (0.560, 0.2698),
                "T": (0.570, 0.2683), "R5": (0.5745, 0.2614), "R4": (0.5745, 0.2484), "R3": (0.5770, 0.2338), "R2": (0.5850, 0.2184), "R1": (0.6000, 0.1950),
                "M0": (0.500, 0.2050, 0.0130), "M1": (0.510, 0.2257, 0.0095), "M2": (0.528, 0.2419, 0.0062), "M3": (0.547, 0.2549, 0.0035)},
               ["F0 F1 M1 M0", "F1 F2 M2 M1", "F2 F3 M3 M2", "F3 F4 F5 M3", "M3 F5 T R5", "M2 M3 R5 R4", "M2 R4 R3", "M1 M2 R3 R2", "M0 M1 R2 R1"],
               ["F0 F2 R3 R1", "F2 F4 R4 R3", "F4 F5 T R4"], "F0 F1 F2 F3 F4 F5 T R5 R4 R3 R2 R1")
DORSAL_FRAME = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))

# For the flukes p runs outwards and q is d with the sign turned.
FLUKE = Blade({"R": (0.0, -0.8980, 0.0085), "C0": (0.0, -0.9450, 0.0100), "N": (0.0, -0.9840, 0.0010), "L0": (0.0110, -0.9080),
               "L1": (0.0380, -0.9180), "L2": (0.0730, -0.9370), "L3": (0.1020, -0.9610), "T0": (0.1220, -0.9870), "T1": (0.1240, -0.9980),
               "T2": (0.1000, -0.9930), "T3": (0.0650, -0.9910), "T4": (0.0250, -0.9990), "T5": (0.0070, -0.9970),
               "C1": (0.0360, -0.9580, 0.0075), "C2": (0.0760, -0.9690, 0.0045)},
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


FLIPPER_FRAME = flipper_frame(26, 24)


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
        return spot + a * along + b * up + (0.10 * height - 0.03) * normal, corner + EYE_DENSITY * np.array([a, -b]), (a / EYE[0], b / EYE[1])
    return place


def add_eye(mesh, count=6):
    """A low mound on each side."""
    place = eye_place()
    angles = 2 * np.pi * (np.arange(count) + 0.5) / count
    outer, top = [place(1.0, a, 0) for a in angles], [place(0.60, a, 1) for a in angles]
    faces = [[outer[j], outer[(j + 1) % count], top[(j + 1) % count], top[j]] for j in range(count)]
    faces += [[top[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
    normal = frame_of([outer[j][0] for j in (0, 1, 3, 4)])[1]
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
    for d in JAW_AT:
        inner = 0.970 if d > STATIONS[CORNER] else 0.95 if d < 0.01 else 1.0
        lip, bot = mouth_line(d) + 0.0004, float(outline("bot", d)) + (0.002 if d < 0.01 else 0.003 if inner == 0.970 else 0)
        high = lip - bot
        y = lip - (shares - shares[0]) / (1 - shares[0]) * high
        top, low = float(outline("top", d)), float(outline("bot", d))
        x = around((top - y) / (top - low), d) * float(outline("w", d)) * inner
        x[-1] = 0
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
                if island == "floor" and b is rings[-1]:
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
        px, py = LAYOUT["jaw"]
        depth = (rings[0][0, 1] - rings[0][:, 1]) * DENSITY
        for corners in ((0, 2, 3), (0, 3, 4, 5)):
            mesh.add([rings[0][k] * flip for k in corners], [(px + 0.5 + 0.5 * (k % 2), py + 0.5 + depth[k]) for k in corners], outward=(0, 0, -1), island="jaw", mirrored=True)


def add_teeth(body, jaw):
    """A strip in each jaw, from which the texture cuts the small teeth."""
    px, py = np.array(LAYOUT["teeth"]) + 1
    places = (0.0110, 0.030, 0.060)
    for mesh, way in ((body, -1), (jaw, 1)):
        for a, b in zip(places, places[1:]):
            corners = []
            for d, out in ((a, 0), (b, 0), (b, 1), (a, 1)):
                foot = np.array([float(outline("w", d)) * 0.917 * (0.86 if way > 0 else 0.74), mouth_line(d) - way * 0.0010, d - 0.5]) * LENGTH
                along, across = (d - places[0]) * LENGTH, 0.125 * out
                corners.append((foot + (0, way * across, 0), (px + along * TOOTH_DENSITY, py + across * TOOTH_DENSITY), (along, across)))
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p, _, _ in corners], [uv for _, uv, _ in corners], outward=(side, 0, 0), island="teeth",
                         attrs=[at for _, _, at in corners], mirrored=side < 0 or way > 0)


def add_snout(mesh, far=False):
    """Closes the skin in front of its first ring."""
    ring = RINGS[0]
    front = np.array([0, ring[LIP, 1] + 0.42 * (ring[0, 1] - ring[LIP, 1]), z(0.0)])
    for side in (1, -1):
        for corners in ((0, 2, 4), (4, LIP, 10)) if far else ((0, 1, 2), (2, 3, 4), (4, 5, 6), (6, LIP, 10)):
            points = [front] + [ring[k] * (side, 1, 1) for k in corners]
            mesh.add(points, patch("wall", len(points)), outward=(0, 0, -1), island="wall", mirrored=far)


# ---------------------------------------------------------------------------------------------

def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(outline("top", d) + outline("bot", d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.40)[1], 0))
    body = model.bone("body", "root", middle_of(0.34))
    meshes = [model.bone(name, parent, middle_of(d)) for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS)]
    jaw = model.bone("jaw", "body", (0, MOUTH[-1][1] * LENGTH, z(STATIONS[CORNER])))
    model.bone("dorsal_fin_1", "body", (0, 0.218 * LENGTH, z(0.500)))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", beside(*FLIPPER_AT) * (sign, 1, 1))

    for i, k, side, points, flat, attrs in LOFT.quads(range(RING_JOINTS[0])):
        if i < CORNER and k >= LIP:  # palate and back of the mouth
            island = "throat" if i == CORNER - 1 else "black" if k == LIP or i == 0 else "mouth"  # a dark lip runs along the palate
            uvs = patch(island, 4)
            if island == "throat" and k == LIP:  # folded inwards, or it would come through the jaw
                body.add([points[n] for n in (0, 1, 3)], patch("black", 3), outward=(0, -1, -0.3), island="black", mirrored=side < 0)
                points, uvs = points[1:], uvs[1:]
            body.add(points, uvs, outward=(0, -1, -0.3), island=island, mirrored=side < 0)
        else:
            body.add(points, flat, inside=(0, points[0][1] * 0 + LOFT.rings[i][[0, LIP], 1].mean(), np.mean([p[2] for p in points])), island="skin", attrs=attrs, mirrored=side < 0)
    add_snout(body)
    add_eye(body)
    add_jaw(jaw)
    add_teeth(body, jaw)

    joints = [*RING_JOINTS, len(LOFT.rings) - 1]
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

    def limbs(meshes_, far=False):
        for name, mirror in (("right", False), ("left", True)):
            for side in (1,) if far else (1, -1):
                FLIPPER.add_to(meshes_.setdefault(f"pectoral_{name}", Mesh()), FLIPPER_FRAME, "flipper", side, turned=True, mirror=mirror, borrowed=far or side < 0, far=far)
        for side in (1,) if far else (1, -1):
            DORSAL.add_to(meshes_.setdefault("dorsal_fin_1", Mesh()), DORSAL_FRAME, "dorsal", side, borrowed=far or side < 0, far=far)
    limbs({name: model.mesh(name) for name in ("pectoral_left", "pectoral_right", "dorsal_fin_1")})

    eye = eye_place()
    model.add_far(LOFT, np.zeros(2), {"body": (0, joints[0]), "rear": (joints[0], joints[1]), "tail": (joints[1], joints[2]), "caudal_fin": (joints[2], joints[3])},
                  mouth=CORNER, lip=LIP, eye=[eye(1.0, a, 0.6)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0085)
    add_snout(model.far["body"], far=True)
    limbs(model.far, far=True)
    for mirror in (False, True):
        for island, side in (("fluke", 1), ("fluke_under", -1)):  # paler below, a hair apart
            FLUKE.add_to(model.far["caudal_fin"], FLUKE_FRAME, island, side, mirror=mirror, borrowed=True, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it. `t` is the share of the
# way round the body from the middle of the back to the middle of the belly.

BACK, FLANK, LOW = (72, 77, 86), (134, 140, 148), (194, 198, 202)
BELLY, WARM = (240, 238, 235), (236, 227, 222)
DARK, LIPS = (50, 54, 62), (58, 61, 68)

GIRTH = np.array([np.hypot(*np.diff(ring[:, :2], axis=0).T).sum() for ring in RINGS])

# Where the dark back begins to pale and where the belly is white, as (d, t). Between them lies the mottled flank, which
# is broadest and highest ahead of the dorsal fin.
BACK_EDGE = [(0.0, 0.50), (0.060, 0.42), (0.110, 0.36), (0.170, 0.32), (0.250, 0.27), (0.340, 0.26), (0.420, 0.30), (0.500, 0.36), (0.580, 0.42),
             (0.660, 0.45), (0.740, 0.50), (0.800, 0.62), (0.850, 0.85), (0.890, 1.15)]
WHITE_EDGE = [(0.0, LIP_SHARE), (0.068, LIP_SHARE + 0.01), (0.120, 0.68), (0.190, 0.67), (0.250, 0.58), (0.330, 0.51), (0.420, 0.52), (0.500, 0.57), (0.580, 0.63),
              (0.660, 0.69), (0.740, 0.75), (0.800, 0.88), (0.840, 1.10)]


def paint_skin(attrs):
    x, y, along, k, _, t = (attrs[..., i] for i in range(6))
    d = along / LENGTH + 0.5
    girth = np.interp(d, STATIONS, GIRTH)
    a, b = d * LENGTH, t * girth
    y = y / LENGTH

    # Flecks drawn out along the body break the transition up, most of all ahead of the dorsal fin.
    flank = step(0.13, 0.24, d) * step(0.62, 0.46, d)
    cloud = noise(a * 0.55, b * 0.8, 21) - 0.5
    fleck = noise(a * 1.5 + 0.8 * noise(a, b, 24), b * 2.3, 22) - 0.5
    grain = noise(a * 3.6, b * 5.0, 23) - 0.5
    speck = paintkit.cell_random(np.floor(a * DENSITY / 2), np.floor(b * DENSITY / 2), 26) - 0.5
    place = t + 0.05 * cloud + (0.015 + 0.045 * flank) * speck + (0.03 + 0.10 * flank) * fleck + (0.02 + 0.03 * flank) * grain
    upper, lower = np.interp(d, *np.array(BACK_EDGE).T), np.interp(d, *np.array(WHITE_EDGE).T)
    share = np.clip((place - upper) / np.maximum(lower - upper, 0.15), -1, 2)
    colour = paintkit.ramp(share, [-0.55, 0.0, 0.40, 0.75, 1.10], [np.multiply(BACK, 0.94), np.multiply(BACK, 1.10), FLANK, LOW, BELLY])
    colour = mix(colour, WARM, 0.6 * noise(a * 0.3, b * 0.4, 25) * step(1.05, 1.3, share))

    # head: grey down to the lip, a little paler on the cheek
    lip = np.interp(d, *np.array(MOUTH).T)
    above = (y - lip) * LENGTH
    head = step(0.085, 0.055, d) * (k <= LIP + 0.01)
    colour = mix(colour, paintkit.ramp(t, [0, 0.35, LIP_SHARE], [np.multiply(BACK, 0.98), np.multiply(BACK, 1.12), (112, 117, 125)]), 0.85 * head)

    # dark lips, and the stripe from the corner of the mouth to the flipper
    colour = mix(colour, LIPS, 0.90 * step(0.30, 0.10, above) * (d < 0.069) * (k < LIP + 0.01))
    corner, _ = paintkit.polyline_distance(a, y * LENGTH, np.array([(0.066, 0.1065), (0.074, 0.1090), (0.080, 0.1105)]) * LENGTH)
    colour = mix(colour, LIPS, 0.85 * step(0.17, 0.07, corner))
    band, where = paintkit.polyline_distance(a, y * LENGTH, np.array([(0.070, 0.1030), (0.100, 0.0900), (0.140, 0.0760), (0.180, 0.0670), (0.205, 0.0630)]) * LENGTH)
    colour = mix(colour, (84, 88, 96), 0.72 * step(0.25 + 0.14 * where, 0.08, band))

    # shade round the eye
    ex, ey = (d - EYE_AT[0]) * LENGTH, (y - EYE_AT[1]) * LENGTH
    colour = mix(colour, DARK, 0.60 * step(0.62, 0.32, np.hypot(ex, ey * 1.3)))

    # the blowhole: a crescent open towards the snout, in a paler rim
    hole = np.abs((d - BLOW_AT) * LENGTH + 0.75 * x * x)
    near = (t < 0.16) & (np.abs(d - BLOW_AT) < 0.035)
    colour = mix(colour, (104, 110, 119), 0.65 * near * step(0.42, 0.20, hole) * step(0.68, 0.48, np.abs(x)))
    colour = mix(colour, (24, 26, 31), near * step(0.13, 0.07, hole) * step(0.46, 0.36, np.abs(x)))

    # navel and the slit in front of the stalk
    colour = mix(colour, (176, 166, 162), 0.7 * step(0.18, 0.07, np.hypot((d - 0.470) * LENGTH * 0.6, x)) * (t > 0.9))
    colour = mix(colour, (122, 118, 122), 0.8 * step(1.0, 0.6, np.hypot((d - 0.655) * LENGTH / 0.9, x / 0.12)) * (t > 0.9))
    # shadow behind the flipper
    fd, fy = FLIPPER_AT
    colour = colour * (1 - 0.18 * step(1.3, 0.6, np.hypot((d - fd) / 0.030, (y - fy) / 0.013)) * (k > 4))[..., None]
    return colour * (1 + 0.07 * cloud + 0.05 * grain + 0.035 * speck)[..., None]


def paint_eye(attrs):
    """A small dark eye between grey lids."""
    a, b = attrs[..., 0], attrs[..., 1]
    colour = np.broadcast_to(np.array(DARK, float), (*a.shape, 3)).copy()
    opening = np.hypot(a / 0.66, b / 0.62)
    colour = mix(colour, (96, 102, 111), 0.8 * step(1.40, 1.15, opening))
    colour = mix(colour, (38, 31, 30), step(1.05, 0.90, opening))
    colour = mix(colour, (13, 12, 15), step(0.70, 0.52, np.hypot(a / 0.60, b / 0.66)))
    return mix(colour, (214, 222, 228), 0.9 * (np.maximum(np.abs(a + 0.17), np.abs(b - 0.22) * 0.75) < 0.12))


def paint_jaw(attrs):
    """White below, with a dark lip that is broadest at the chin."""
    a, b, whole = (attrs[..., i] for i in range(3))
    colour = mix(np.broadcast_to(np.multiply(BELLY, 0.96), (*a.shape, 3)), WARM, 0.5 * step(0.35, 1.0, b / np.maximum(whole, 0.1)))
    fleck = noise(a * 2.2, b * 3.0, 83) - 0.5
    colour = mix(colour, (140, 145, 152), 0.75 * step(0.75, 0.15, b + 0.35 * fleck))
    colour = mix(colour, (112, 116, 124), 0.70 * step(0.75, 0.10, a + 0.3 * b))
    return mix(colour, LIPS, 0.90 * step(0.26, 0.10, b))


def paint_floor(attrs):
    """Upper side of the lower jaw: dark lip, pink gum and the tongue."""
    a, b, whole = (attrs[..., i] for i in range(3))
    across = b / np.maximum(whole, 0.05)
    colour = mix(np.broadcast_to(np.array((206, 146, 146), float), (*a.shape, 3)), (180, 116, 120), step(0.45, 0.62, across))
    colour = mix(colour, (120, 70, 78), step(1.0, 1.7, a))
    colour = mix(colour, (92, 90, 96), step(0.86, 0.94, across))
    return colour * (0.96 + 0.08 * noise(a * 2.0, b * 2.2, 89))[..., None]


def paint_teeth(a, b):
    """Colour and cut-out of the row of small spades: one texel each with a gap of one, 20 in all; 19 to 28 are known."""
    colour = paintkit.ramp(b, [0, 0.05, 0.12], [(206, 168, 160), (232, 224, 206), (246, 243, 234)])
    return colour, (np.floor(a * TOOTH_DENSITY) % 2 < 1) | (b < 0.03)


def paint_blade(island, attrs, blade):
    p, q = attrs[..., 0], attrs[..., 1]
    a, b = p * LENGTH, q * LENGTH
    edge, _ = paintkit.polyline_distance(a, b, blade.outline)
    base = {"fluke_under": (92, 97, 106), "flipper": (60, 64, 72)}.get(island, np.multiply(BACK, 0.98))
    colour = np.broadcast_to(np.array(base, float), (*p.shape, 3)).copy()
    colour = mix(colour, np.multiply(base, 1.20), 0.55 * step(0.2, 1.0, edge))
    if island == "dorsal":  # takes on the colour of the back at its foot
        colour = mix(colour, np.multiply(BACK, 0.96), step(0.238, 0.222, q))
    colour = colour * (1 + 0.12 * (noise(a * 0.7, b * 0.7, 101) - 0.5) + 0.06 * (noise(a * 2.6, b * 2.6, 102) - 0.5))[..., None]
    return mix(colour, DARK, 0.60 * step(0.24, 0.07, edge))


def paint(faces):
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
    for island, blade in (("dorsal", DORSAL), ("flipper", FLIPPER), ("fluke", FLUKE), ("fluke_under", FLUKE)):
        show(island, lambda attrs, i=island, s=blade: paint_blade(i, attrs, s))
    for name, plain in (("mouth", (172, 108, 114)), ("black", (84, 78, 84)), ("wall", (78, 83, 92)), ("throat", (172, 172, 173))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "teeth", WIDTH, HEIGHT)
    teeth, solid = paint_teeth(attrs[..., 0], attrs[..., 1])
    colour[mask], alpha[mask] = teeth[mask], solid[mask]
    return colour, alpha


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
    swing = ([0, 0.25, 0.60, 0.745, 0.872, 1.0], [0.0070, 0.0030, 0.0170, 0.0400, 0.0680, 0.1050])

    # Gliding: the flukes hardly stir, the flippers scull.
    idle = animkit.Clip(3.0, 36)
    undulate(idle, swing, 1.5, 0.20)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (4.0 * sine(phase, 1, 60), 0, s * 5.0 * sine(phase, 1, 20 + 25 * s)))
    idle.rotate("jaw", lambda phase: (0.3 + 0.3 * sine(phase, 1, 90), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(0.85, 32)
    undulate(swim, swing, 1.5, 0.90, lag=18)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.5 * sine(phase, 1, 90), s * 8, s * 3.0 * sine(phase, 1, 200)))
    clips["swim"] = swim

    dart = animkit.Clip(0.36, 30)
    undulate(dart, swing, 1.5, 1.25, lag=14)
    for side, sign in both:
        dart.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 30, s * (-6 + 1.5 * sine(phase, 1, 200))))
    clips["dart"] = dart

    # Stranded, upright on its belly: the tail rests on the ground, is lifted with an effort and sinks back; a heavy
    # breath swells the body in between.
    flop = animkit.Clip(2.4, 44)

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
    porpoise = build()
    every = porpoise.faces()
    print(f"{len(every)} faces, {porpoise.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", porpoise.json(bounds=(2.5, 2, 0.4)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(every) if args.layout else paint(every)))
    check_layout(every)
