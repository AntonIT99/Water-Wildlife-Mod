"""Commerson's dolphin (Cephalorhynchus commersonii): model, texture and animations. Both sexes look alike from the side.

    python tools/species/commersons_dolphin.py            writes the asset files
    python tools/species/commersons_dolphin.py --layout   writes a texture that shows the layout instead

An animal of 140 cm at real size: 16 units to the block, so 22.4 units from the snout to the end of the flukes.
Proportions are shares of that length, `d` behind the snout and `y` above the ground. The outline follows photographs of
whole animals from the side, laid out straight along the middle of the body.

Stout, without a beak: the head is a blunt cone whose upper line runs evenly from the lip into the back. The black of the
head ends just behind the blowhole on the back and slants down to the flippers, which it takes in; below it encloses a white
throat and ends in a point on the breast. The black of the dorsal fin spreads forwards and backwards and swallows the stalk.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, step

NAME = "commersons_dolphin"
WIDTH, HEIGHT = 512, 256
DENSITY = 21.5  # texels per unit
EYE_DENSITY, TOOTH_DENSITY = 24, 32
LENGTH = 22.4
# The first joint lies behind the dorsal fin, so that the fin stays in the back when the stalk bends.
BODY_JOINT, TAIL_JOINT, FLUKE_JOINT = JOINTS = (0.640, 0.745, 0.875)
AXIS = 0.1270  # height of the flukes
GAPE = 28

# Outline: height of back and underside, half width. As far as the corner of the mouth the underside is that of the lower jaw.
OUTLINE = [
    (0.0060, 0.1035, 0.0695, 0.0250), (0.0165, 0.1215, 0.0605, 0.0385), (0.033, 0.1365, 0.0533, 0.0485), (0.051, 0.1495, 0.0463, 0.0565),
    (0.082, 0.1695, 0.0365, 0.0680), (0.120, 0.1895, 0.0270, 0.0795), (0.165, 0.2080, 0.0185, 0.0895), (0.235, 0.2275, 0.0112, 0.0990),
    (0.325, 0.2395, 0.0078, 0.1040), (0.425, 0.2412, 0.0090, 0.1022), (0.515, 0.2355, 0.0155, 0.0940),
    (0.580, 0.2265, 0.0245, 0.0840), (0.640, 0.2145, 0.0365, 0.0710), (0.700, 0.2005, 0.0525, 0.0560), (0.745, 0.1897, 0.0655, 0.0445),
    (0.820, 0.1720, 0.0870, 0.0270), (0.875, 0.1585, 0.1010, 0.0170), (0.918, 0.1455, 0.1110, 0.0110), (0.955, 0.1330, 0.1195, 0.0045)]
CORNER = 4  # ring at the corner of the mouth
# Line where the jaws meet: low on the head, short and almost straight.
MOUTH = [(0.0, 0.0830), (0.004, 0.0833), (0.0165, 0.0848), (0.033, 0.0874), (0.051, 0.0906), (0.082, 0.0970)]

# Cross-sections are ellipses; these are the depths of their points, as shares from the back to the belly.
HEAD_SHARES = [0, 0.028, 0.110, 0.230, 0.365, 0.490, 0.600, 0.700, 0.840, 0.955, 1]
BODY_SHARES = [0, 0.024, 0.095, 0.205, 0.340, 0.490, 0.640, 0.775, 0.885, 0.970, 1]
POINTS, ANCHOR, LIP = 11, 4, 7

EYE_AT, EYE = (0.1220, 0.1130), (0.27, 0.20)   # place; half axes with the lids, in units
FLIPPER_AT = (0.245, 0.052)
BLOW_AT = 0.122
JAW_AT = [0.0040, 0.0165, 0.033, 0.051, 0.082, 0.102]

LAYOUT = {"skin": (3, 3), "dorsal": (3, 178), "fluke": (112, 178), "fluke_under": (184, 178), "flipper": (256, 178),
          "jaw": (350, 178), "floor": (408, 178), "eye": (466, 178), "teeth": (408, 212), "mouth": (256, 222), "black": (272, 222), "wall": (288, 222), "throat": (304, 222)}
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


# The flipper is a broad paddle with a round end; p runs outwards, q forwards.
FLIPPER = Blade({"B0": (-0.034, 0.0230, 0.0030), "B1": (-0.020, 0.0000, 0.0100), "B2": (-0.020, -0.0260, 0.0030),
                 "E1": (0.018, 0.0235), "E2": (0.050, 0.0290), "E3": (0.096, 0.0260), "E4": (0.132, 0.0140), "E5": (0.149, -0.0040), "E6": (0.148, -0.0220),
                 "E7": (0.124, -0.0360), "E8": (0.068, -0.0350), "E9": (0.018, -0.0285), "M1": (0.028, 0.0000, 0.0090), "M2": (0.085, -0.0070, 0.0060)},
                ["B0 E1 M1 B1", "E1 E2 M2 M1", "E2 E3 E4 M2", "M2 E4 E5 E6", "M2 E6 E7 E8", "M1 M2 E8 E9", "B1 M1 E9 B2"],
                ["B0 E2 E8 B2", "E2 E4 E7 E8", "E4 E5 E6 E7"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9 B2")

# The dorsal fin, a round lobe that leans back over its hollow rear edge, stands in the plane of symmetry: p is d, q the height.
DORSAL = Blade({"F0": (0.440, 0.2360), "F1": (0.490, 0.2450), "F2": (0.530, 0.2610), "F3": (0.565, 0.2790), "F4": (0.591, 0.2895), "F5": (0.613, 0.2915),
                "T": (0.631, 0.2850), "R5": (0.6390, 0.2725), "R4": (0.6350, 0.2550), "R3": (0.6320, 0.2380), "R2": (0.6355, 0.2220), "R1": (0.6400, 0.2030),
                "M0": (0.545, 0.2180, 0.0150), "M1": (0.556, 0.2400, 0.0105), "M2": (0.580, 0.2575, 0.0070), "M3": (0.605, 0.2720, 0.0042)},
               ["F0 F1 M1 M0", "F1 F2 M2 M1", "F2 F3 M3 M2", "F3 F4 F5 M3", "M3 F5 T R5", "M2 M3 R5 R4", "M2 R4 R3", "M1 M2 R3 R2", "M0 M1 R2 R1"],
               ["F0 F2 R3 R1", "F2 F4 R4 R3", "F4 F5 T", "F4 T R5 R4"], "F0 F1 F2 F3 F4 F5 T R5 R4 R3 R2 R1")
DORSAL_FRAME = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))

# For the flukes p runs outwards and q is d with the sign turned.
FLUKE = Blade({"R": (0.0, -0.9000, 0.0090), "C0": (0.0, -0.9420, 0.0105), "N": (0.0, -0.9690, 0.0010), "L0": (0.0115, -0.9080),
               "L1": (0.0420, -0.9150), "L2": (0.0830, -0.9340), "L3": (0.1160, -0.9590), "T0": (0.1350, -0.9820), "T1": (0.1370, -0.9950),
               "T2": (0.1180, -1.0000), "T3": (0.0740, -0.9870), "T4": (0.0290, -0.9880), "T5": (0.0090, -0.9890),
               "C1": (0.0400, -0.9540, 0.0080), "C2": (0.0860, -0.9680, 0.0048)},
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


FLIPPER_FRAME = flipper_frame(42, 34)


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
    places = (0.0165, 0.035, 0.074)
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
    front = np.array([0, ring[LIP, 1] + 0.50 * (ring[0, 1] - ring[LIP, 1]), z(0.0)])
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
    model.bone("dorsal_fin_1", "body", (0, 0.232 * LENGTH, z(0.545)))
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
                FLIPPER.add_to(meshes_.setdefault(f"pectoral_{name}", Mesh()), FLIPPER_FRAME, "flipper", side, mirror=mirror, borrowed=far or side < 0, far=far)
        for side in (1,) if far else (1, -1):
            DORSAL.add_to(meshes_.setdefault("dorsal_fin_1", Mesh()), DORSAL_FRAME, "dorsal", side, borrowed=far or side < 0, far=far)
    limbs({name: model.mesh(name) for name in ("pectoral_left", "pectoral_right", "dorsal_fin_1")})

    eye = eye_place()
    model.add_far(LOFT, np.zeros(2), {"body": (0, joints[0]), "rear": (joints[0], joints[1]), "tail": (joints[1], joints[2]), "caudal_fin": (joints[2], joints[3])},
                  mouth=CORNER, lip=LIP, eye=[eye(1.0, a, 0.6)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw",), tolerance=0.0062)
    add_snout(model.far["body"], far=True)
    limbs(model.far, far=True)
    for mirror in (False, True):
        for island, side in (("fluke", 1), ("fluke_under", -1)):  # paler below, a hair apart
            FLUKE.add_to(model.far["caudal_fin"], FLUKE_FRAME, island, side, mirror=mirror, borrowed=True, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it. `t` is the share of the
# way round the body from the middle of the back to the middle of the belly.

BLACK, SHEEN, DEEP = (41, 41, 47), (60, 61, 69), (26, 26, 31)
WHITE, SHADE, WARM = (245, 247, 247), (216, 222, 226), (246, 242, 237)

GIRTH = np.array([np.hypot(*np.diff(ring[:, :2], axis=0).T).sum() for ring in RINGS])

# End of the black head, as (t, d): just behind the blowhole on the back, white furthest forward on the upper flank, then
# slanting down to the flippers and to a point on the breast.
HEAD_EDGE = [(0.0, 0.176), (0.08, 0.169), (0.20, 0.164), (0.32, 0.169), (0.42, 0.183), (0.52, 0.206), (0.60, 0.234), (0.68, 0.266), (0.75, 0.290),
             (0.84, 0.298), (0.91, 0.312), (0.96, 0.348), (1.0, 0.395)]
# Lower edge of the black that spreads from the dorsal fin, as (d, t). Behind it the whole stalk is black.
BACK_EDGE = [(0.290, -0.25), (0.335, -0.09), (0.362, 0.03), (0.400, 0.12), (0.450, 0.185), (0.520, 0.245), (0.600, 0.315), (0.660, 0.350), (0.710, 0.385), (0.745, 0.42),
             (0.768, 0.49), (0.784, 0.60), (0.793, 0.75), (0.803, 1.30)]
# Half width of the white throat, in shares of the length.
THROAT = [(0.0, 0.0), (0.010, 0.010), (0.030, 0.0250), (0.060, 0.0350), (0.100, 0.0400), (0.150, 0.0400), (0.180, 0.0330), (0.200, 0.0200), (0.212, -0.010)]
# Half width of the drop round the genital slit, round in front and pointed behind.
DROP = [(0.518, -0.006), (0.526, 0.012), (0.540, 0.0225), (0.560, 0.0270), (0.585, 0.0240), (0.620, 0.0130), (0.655, 0.002), (0.665, -0.006)]


def black_skin(a, b, t):
    """The dark parts: a soft gloss on top, deepest black below."""
    colour = paintkit.ramp(t, [0.0, 0.22, 0.60, 1.0], [np.multiply(BLACK, 1.12), SHEEN, BLACK, DEEP])
    return colour * (1 + 0.16 * (noise(a * 0.6, b * 0.8, 31) - 0.5) + 0.07 * (noise(a * 2.4, b * 3.0, 32) - 0.5))[..., None]


def paint_skin(attrs):
    x, y, along, k, _, t = (attrs[..., i] for i in range(6))
    d = along / LENGTH + 0.5
    girth = np.interp(d, STATIONS, GIRTH)
    a, b = d * LENGTH, t * girth
    y = y / LENGTH
    cloud = noise(a * 0.45, b * 0.6, 21) - 0.5
    grain = noise(a * 1.8, b * 2.2, 23) - 0.5
    ragged = 0.16 * cloud + 0.16 * grain

    # white: faintly grey towards the back, warm on the belly
    colour = paintkit.ramp(t, [0.0, 0.30, 0.62, 1.0], [SHADE, mix(np.array(SHADE, float), WHITE, 0.6), WHITE, WARM])
    colour = colour * (1 + (0.05 * cloud + 0.025 * grain) * step(0.0, 0.16, t))[..., None]
    smoky = step(1.9, 0.0, (t - np.interp(d, *np.array(BACK_EDGE).T)) * girth) * (d > 0.30)
    colour = mix(colour, (166, 173, 181), 0.55 * smoky * step(0.30, 0.40, d))

    dark = black_skin(a, b, t)
    head = (np.interp(t, *np.array(HEAD_EDGE).T) - d) * LENGTH + ragged
    black = step(-0.16, 0.16, head)
    spread = (np.interp(d, *np.array(BACK_EDGE).T) - t) * girth + 0.8 * ragged
    soft = 0.22 + 0.45 * step(0.50, 0.36, d)
    black = np.maximum(black, step(-soft, soft, spread))
    drop = (np.interp(d, *np.array(DROP).T) - x / LENGTH) * LENGTH + 0.4 * ragged
    black = np.maximum(black, step(-0.10, 0.10, drop) * (t > 0.7))
    throat = (np.interp(d, *np.array(THROAT).T) - x / LENGTH) * LENGTH + 0.3 * ragged
    black = np.minimum(black, 1 - step(-0.10, 0.10, throat) * (t > 0.7))
    colour = mix(colour, dark, black)

    # the lips, and a crease behind the corner of the mouth
    lip = np.interp(d, *np.array(MOUTH).T)
    above = (y - lip) * LENGTH
    mouth = (d < 0.083) & (k < LIP + 0.01)
    colour = mix(colour, (72, 72, 80), 0.55 * step(0.42, 0.24, above) * mouth)
    colour = mix(colour, (17, 17, 21), 0.95 * step(0.15, 0.05, above) * mouth)
    corner, _ = paintkit.polyline_distance(a, y * LENGTH, np.array([(0.080, 0.0970), (0.089, 0.0992), (0.094, 0.0990)]) * LENGTH)
    colour = mix(colour, (17, 17, 21), 0.85 * step(0.14, 0.05, corner))

    # the eye lies in a shallow, slightly paler hollow
    ex, ey = (d - EYE_AT[0]) * LENGTH, (y - EYE_AT[1]) * LENGTH
    ring = np.hypot(ex, ey * 1.25)
    colour = mix(colour, (76, 76, 84), 0.60 * step(0.62, 0.36, ring))

    # the blowhole: a crescent open towards the snout, in a paler rim
    hole = np.abs((d - BLOW_AT) * LENGTH + 0.75 * x * x)
    near = (t < 0.20) & (np.abs(d - BLOW_AT) < 0.035)
    colour = mix(colour, (88, 89, 98), 0.65 * near * step(0.40, 0.18, hole) * step(0.62, 0.42, np.abs(x)))
    colour = mix(colour, (12, 12, 15), near * step(0.13, 0.07, hole) * step(0.42, 0.32, np.abs(x)))

    # navel, and the slit within the black drop
    colour = mix(colour, (178, 172, 168), 0.7 * step(0.18, 0.07, np.hypot((d - 0.455) * LENGTH * 0.6, x)) * (t > 0.9))
    colour = mix(colour, (14, 14, 17), 0.8 * step(1.0, 0.6, np.hypot((d - 0.585) * LENGTH / 0.7, x / 0.10)) * (t > 0.9))
    return colour


def paint_eye(attrs):
    """A small dark eye; only the lids and a glint set it off from the black head."""
    a, b = attrs[..., 0], attrs[..., 1]
    colour = np.broadcast_to(np.array((58, 58, 65), float), (*a.shape, 3)).copy()
    opening = np.hypot(a / 0.70, b / 0.64)
    colour = mix(colour, (50, 38, 34), step(1.10, 0.92, opening))
    colour = mix(colour, (9, 8, 11), step(0.78, 0.58, opening))
    return mix(colour, (206, 214, 222), 0.9 * (np.maximum(np.abs(a + 0.17), np.abs(b - 0.22) * 0.75) < 0.13))


def paint_jaw(attrs):
    """White below as the throat, black along the lip and at the tip."""
    a, b, whole = (attrs[..., i] for i in range(3))
    d = a / LENGTH + JAW_AT[0]
    white = (np.interp(d, *np.array(THROAT).T) - (whole - b) / LENGTH) * LENGTH + 0.05 * (noise(a * 1.8, b * 2.2, 83) - 0.5)
    dark = black_skin(a, b, np.full(a.shape, 0.7))
    colour = mix(dark, np.multiply(WARM, 0.99), step(-0.08, 0.08, white))
    return mix(colour, (17, 17, 21), 0.9 * step(0.16, 0.06, b))


def paint_floor(attrs):
    """Upper side of the lower jaw: dark lip, pink gum and the tongue."""
    a, b, whole = (attrs[..., i] for i in range(3))
    across = b / np.maximum(whole, 0.05)
    colour = mix(np.broadcast_to(np.array((206, 146, 146), float), (*a.shape, 3)), (180, 116, 120), step(0.45, 0.62, across))
    colour = mix(colour, (120, 70, 78), step(1.2, 1.9, a))
    colour = mix(colour, (30, 28, 32), step(0.86, 0.94, across))
    colour = mix(colour, (24, 22, 26), step(0.17, 0.11, a))  # the lip in front, which the upper jaw leaves in sight
    return colour * (0.96 + 0.08 * noise(a * 2.0, b * 2.2, 89))[..., None]


def paint_teeth(a, b):
    """Colour and cut-out of the row of small spades: one texel each with a gap of one, about 30 are known on each side of a jaw, too small to show."""
    colour = paintkit.ramp(b, [0, 0.05, 0.12], [(206, 168, 160), (232, 224, 206), (246, 243, 234)])
    return colour, (np.floor(a * TOOTH_DENSITY) % 2 < 1) | (b < 0.03)


def paint_blade(island, attrs, blade):
    p, q = attrs[..., 0], attrs[..., 1]
    a, b = p * LENGTH, q * LENGTH
    edge, _ = paintkit.polyline_distance(a, b, blade.outline)
    base = np.multiply(BLACK, 1.12) if island == "fluke_under" else np.array(BLACK, float)
    colour = np.broadcast_to(base, (*p.shape, 3)).copy()
    colour = mix(colour, SHEEN, 0.70 * step(0.15, 0.9, edge))
    if island == "dorsal":  # takes on the colour of the back at its foot
        colour = mix(colour, np.multiply(BLACK, 1.12), step(0.255, 0.235, q))
    if island == "flipper":  # and here that of the breast
        colour = mix(colour, (25, 25, 30), step(0.055, 0.015, p))
    colour = colour * (1 + 0.16 * (noise(a * 0.7, b * 0.7, 101) - 0.5) + 0.07 * (noise(a * 2.6, b * 2.6, 102) - 0.5))[..., None]
    return mix(colour, DEEP, 0.65 * step(0.24, 0.07, edge))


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
    for name, plain in (("mouth", (172, 108, 114)), ("black", (30, 28, 32)), ("wall", (62, 62, 70)), ("throat", (58, 46, 50))):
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
    swing = ([0, 0.25, 0.64, 0.745, 0.875, 1.0], [0.0070, 0.0030, 0.0170, 0.0400, 0.0680, 0.1050])

    # Gliding: the flukes hardly stir, the flippers scull.
    idle = animkit.Clip(2.6, 36)
    undulate(idle, swing, 1.5, 0.20)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (4.0 * sine(phase, 1, 60), 0, s * 5.0 * sine(phase, 1, 20 + 25 * s)))
    idle.rotate("jaw", lambda phase: (0.3 + 0.3 * sine(phase, 1, 90), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(0.62, 32)
    undulate(swim, swing, 1.5, 0.90, lag=18)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.5 * sine(phase, 1, 90), s * 8, s * 3.0 * sine(phase, 1, 200)))
    clips["swim"] = swim

    dart = animkit.Clip(0.30, 30)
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
    dolphin = build()
    every = dolphin.faces()
    print(f"{len(every)} faces, {dolphin.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", dolphin.json(bounds=(2.5, 2, 0.4)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(every) if args.layout else paint(every)))
    check_layout(every)
