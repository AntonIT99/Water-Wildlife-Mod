"""Beluga whale (Delphinapterus leucas): model, textures and animations; the young are grey.

    python tools/species/beluga_whale.py            writes the asset files
    python tools/species/beluga_whale.py --layout   writes textures that show the layout instead

An animal of 400 cm at real size: 16 units to the block, so 64 units from the snout to the rear edge of the flukes.
Proportions are shares of that length, `d` behind the snout and `y` above the ground. The outline follows a stranded
animal photographed from the side, head and mouth one swimming under water, the breadth one taken from above, flippers
and flukes several seen from below and behind.

The melon bulges over the short beak, with a crease between them, so the first rings of the skin are not flat but
follow the head, and a face of its own closes them in front. There is no dorsal fin, only a low ridge along the back.

The single blowhole lies in the middle, 0.106 behind the snout, and is painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, step

NAME = "beluga_whale"
WIDTH, HEIGHT = 512, 512
DENSITY = 10.0  # texels per unit
EYE_DENSITY = 18
LENGTH = 64.0
BODY_JOINT, TAIL_JOINT, FLUKE_JOINT = JOINTS = (0.540, 0.730, 0.868)
AXIS = 0.1045  # height of the flukes
GAPE = 26

# The head in front of the corner of the mouth, ring by ring from the middle of the forehead to the upper lip: half
# width, height, place behind the snout. The sixth point lies in the crease between melon and beak.
HEAD = [
    [(0, .1345, .0085), (.0085, .1338, .0088), (.0165, .1305, .0100), (.0212, .1245, .0115), (.0215, .1180, .0130), (.0194, .1128, .0138), (.0186, .1075, .0100), (.0175, .1010, .0070)],
    [(0, .1452, .0185), (.0115, .1441, .0187), (.0232, .1395, .0197), (.0305, .1315, .0210), (.0320, .1230, .0222), (.0300, .1146, .0230), (.0288, .1075, .0205), (.0280, .0982, .0185)],
    [(0, .1520, .0350), (.0135, .1506, .0350), (.0280, .1448, .0355), (.0375, .1352, .0360), (.0402, .1245, .0365), (.0386, .1135, .0370), (.0378, .1045, .0360), (.0365, .0938, .0350)],
    [(0, .1552, .0540), (.0148, .1537, .0540), (.0305, .1475, .0540), (.0412, .1375, .0540), (.0448, .1260, .0540), (.0440, .1140, .0540), (.0430, .1030, .0540), (.0412, .0893, .0540)]]
# In the middle of the face, from the melon through the crease and the beak to the lip: height, place.
FACE = [(.1262, .0060), (.1185, .0068), (.1130, .0080), (.1072, .0022), (.1008, .0006)]
# Behind it: height of back and underside, half width.
OUTLINE = [
    (0.0735, 0.1558, 0.0660, 0.0462), (0.0920, 0.1540, 0.0628, 0.0478), (0.1100, 0.1510, 0.0595, 0.0492),
    (0.1350, 0.1490, 0.0540, 0.0525), (0.1650, 0.1535, 0.0400, 0.0640), (0.2050, 0.1645, 0.0240, 0.0760), (0.2550, 0.1760, 0.0105, 0.0840),
    (0.3150, 0.1845, 0.0040, 0.0875), (0.3900, 0.1900, 0.0030, 0.0872), (0.4650, 0.1905, 0.0058, 0.0830), (0.5400, 0.1862, 0.0128, 0.0745),
    (0.5900, 0.1802, 0.0203, 0.0668), (0.6400, 0.1715, 0.0292, 0.0580), (0.6850, 0.1630, 0.0382, 0.0488), (0.7300, 0.1535, 0.0496, 0.0385),
    (0.7800, 0.1435, 0.0608, 0.0285), (0.8250, 0.1358, 0.0702, 0.0203), (0.8680, 0.1290, 0.0790, 0.0142), (0.9100, 0.1220, 0.0870, 0.0100),
    (0.9550, 0.1120, 0.0970, 0.0045)]
RIDGE = [(0.38, 0.0), (0.45, 0.0040), (0.55, 0.0048), (0.60, 0.0030), (0.66, 0.0)]  # rises above the back
CORNER = len(HEAD)  # ring at the corner of the mouth
CORNER_AT = (0.0735, 0.0912)
CHIN = [(0.0, 0.0850), (0.006, 0.0815), (0.0185, 0.0780), (0.035, 0.0735), (0.054, 0.0695), (0.0735, 0.0660), (0.0920, 0.0628)]  # underside of the lower jaw

# Cross-sections are ellipses; these are the depths of their points, as shares from the back to the belly.
HEAD_SHARES = [0, 0.028, 0.110, 0.225, 0.355, 0.480, 0.605, 0.720, 0.860, 0.962, 1]
BODY_SHARES = [0, 0.024, 0.092, 0.200, 0.335, 0.485, 0.640, 0.780, 0.895, 0.973, 1]
POINTS, ANCHOR, LIP = 11, 4, 7

EYE_AT, EYE = (0.0935, 0.1010), (0.44, 0.33)   # place; half axes with the lids, in units
FLIPPER_AT = (0.196, 0.058)
BLOW_AT = 0.106
JAW_AT = [0.0070, 0.0185, 0.035, 0.054, 0.0735, 0.090]

LAYOUT = {"skin": (3, 3), "skin_back": (3, 210), "fluke": (412, 3), "fluke_under": (412, 82), "flipper": (412, 162),
          "jaw": (300, 215), "floor": (300, 268), "face": (300, 310), "eye": (370, 310), "teeth": (412, 310), "mouth": (300, 350), "wall": (320, 350), "lip": (340, 350)}
PATCH = 10  # side of the plain patches


def z(d):
    return (d - 0.5) * LENGTH



def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)



outline = Profile(("top", "bot", "w"), OUTLINE)


def section(d):
    """Half ring across the body behind the corner of the mouth, in units."""
    top, bot, w = (float(outline(name, d)) for name in ("top", "bot", "w"))
    shares = np.array(HEAD_SHARES) + (np.array(BODY_SHARES) - HEAD_SHARES) * step(OUTLINE[0][0], 0.205, d)
    x, y = np.sqrt(np.clip(1 - (2 * shares - 1) ** 2, 0, 1)) ** 0.92 * w, top - shares * (top - bot)
    if d == CORNER_AT[0]:  # the lip lies on the line of the mouth
        lip = CORNER_AT[1]
        y = np.where(shares <= shares[LIP], top - shares / shares[LIP] * (top - lip), lip - (shares - shares[LIP]) / (1 - shares[LIP]) * (lip - bot))
    y[0] += np.interp(d, *np.array(RIDGE).T)
    return np.stack([x, y, np.full(POINTS, d - 0.5)], axis=1) * LENGTH


def head_section(i):
    """As far as the lip; then it goes on as the palate."""
    ring = np.array(HEAD[i], float)
    (x, y, d), top = ring[LIP], ring[0, 1]
    palate = [(x * wide, y + (top - y) * high * (i > 0), d) for wide, high in ((0.80, 0.04), (0.42, 0.16), (0, 0.20))]
    return (np.concatenate([ring, palate]) - (0, 0, 0.5)) * LENGTH


RINGS = [head_section(i) for i in range(CORNER)] + [section(row[0]) for row in OUTLINE]
STATIONS = np.array([ring[LIP, 2] / LENGTH + 0.5 for ring in RINGS])
RING_JOINTS = [int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS]
# On the blunt melon the skin runs outwards more than backwards; there the texture advances with that way.
ALONG = np.array(STATIONS) * LENGTH
for n in range(CORNER, -1, -1):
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

LIPS = np.array([ring[LIP] for ring in RINGS[:CORNER + 1]]) / LENGTH + (0, 0, 0.5)  # half width, height, place
LIPS = np.concatenate([LIPS, [[outline("w", 0.092) * 0.90, CORNER_AT[1] + 0.001, 0.092]]])


def mouth_line(d):
    return float(np.interp(d, LIPS[:, 2], LIPS[:, 1]))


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
# Flippers and flukes: lens-shaped bodies with two sides that meet at the outline.

class Blade:
    """Points are (p, q, half thickness) in shares of the length. `curl` lifts what lies further out than `flat`."""

    def __init__(self, points, faces, far, around, curl=0.0, flat=0.0):
        self.points = {name: np.array((*point, 0.0)[:3]) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline = [self.points[name][:2] for name in around.split()]
        self.curl, self.flat = curl, flat * LENGTH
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
                lift = self.curl * max(0.0, p - self.flat) ** 2 / LENGTH
                points.append((origin + p * p_axis + q * q_axis + (lift + side * (0.0008 * LENGTH if far else thick)) * normal) * flip)
            mesh.add(points, [uv(n) for n in names], outward=normal * side * flip, island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names],
                     mirrored=mirror or borrowed)


# A broad paddle, square at the end; p runs outwards, q forwards.
FLIPPER = Blade({"B0": (-0.016, 0.0190, 0.0040), "B1": (-0.016, 0.0000, 0.0110), "B2": (-0.016, -0.0190, 0.0040),
                 "E1": (0.014, 0.0215), "E2": (0.050, 0.0290), "E3": (0.084, 0.0275), "E4": (0.103, 0.0150), "E5": (0.110, -0.0060), "E6": (0.104, -0.0270),
                 "E7": (0.080, -0.0360), "E8": (0.046, -0.0310), "E9": (0.014, -0.0210), "M1": (0.022, 0.0010, 0.0098), "M2": (0.066, -0.0020, 0.0070)},
                ["B0 E1 M1 B1", "E1 E2 M2 M1", "E2 E3 E4 M2", "M2 E4 E5 E6", "M2 E6 E7 E8", "M1 M2 E8 E9", "B1 M1 E9 B2"],
                ["B0 E2 E8 B2", "E2 E4 E6 E8", "E4 E5 E6"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9 B2", curl=5.0, flat=0.045)

# For the flukes p runs outwards and q is d with the sign turned. Their rear edge bulges on both sides of the notch.
FLUKE = Blade({"R": (0.0, -0.8850, 0.0070), "C0": (0.0, -0.9350, 0.0105), "N": (0.0, -0.9770, 0.0010), "L0": (0.0120, -0.8980),
               "L1": (0.0380, -0.9080), "L2": (0.0720, -0.9230), "L3": (0.1000, -0.9420), "T0": (0.1190, -0.9650), "T1": (0.1160, -0.9760),
               "T2": (0.0920, -0.9900), "T3": (0.0600, -0.9990), "T4": (0.0300, -0.9970), "T5": (0.0080, -0.9870),
               "C1": (0.0370, -0.9480, 0.0080), "C2": (0.0740, -0.9560, 0.0050)},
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



FLIPPER_FRAME = flipper_frame(39, 34, 20)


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



def add_eye(mesh, count=6):
    """A low mound on each side."""
    place = eye_place()
    angles = 2 * np.pi * np.arange(count) / count
    outer, top = [place(1.0, a, 0) for a in angles], [place(0.62, a, 1) for a in angles]
    faces = [[outer[j], outer[(j + 1) % count], top[(j + 1) % count], top[j]] for j in range(count)]
    faces += [[top[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
    normal = frame_of([outer[j][0] for j in (0, 2, 4)])[1]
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
    round_ = np.sqrt(np.clip(1 - (2 * shares - 1) ** 2, 0, 1)) ** 0.92
    round_ = round_ / round_[0]
    for d in JAW_AT:
        behind = d > CORNER_AT[0]
        lip, bot = mouth_line(d), float(np.interp(d, *np.array(CHIN).T)) + (0.003 if behind else 0)
        high, wide = lip - bot, float(np.interp(d, LIPS[:, 2], LIPS[:, 0])) * (0.93 if behind else 1.0)
        x, y = round_ * wide, lip - (shares - shares[0]) / (1 - shares[0]) * high
        rings.append(np.array([(0, lip - (0.10 if d > 0.01 else 0.02) * high, 0), (0.80 * x[0], lip - 0.02 * high, 0), *((x[k], y[k], 0) for k in range(4))]) * LENGTH + (0, 0, z(d)))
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
        # the chin, a little ahead of the first ring
        ring = rings[0]
        lip, chin = np.array([0, ring[2, 1], z(FACE[-1][1])]), np.array([0, 0.0905 * LENGTH, z(0.0010)])
        for points, ahead in (((ring[0], ring[1], ring[2], lip), (0, 1, -0.3)), ((lip, ring[2], ring[3], chin), (0, 0, -1)), ((chin, ring[3], ring[4], ring[5]), (0, -0.3, -1))):
            face_on(mesh, points, side, ahead)


def face_on(mesh, points, side, outward=(0, 0, -1), borrowed=False):
    """A face of the front of the head, whose texture is seen from ahead. Both sides show the same texels."""
    px, py = LAYOUT["face"]
    uvs = [(px + 1 + p[0] * DENSITY, py + (0.137 * LENGTH - p[1]) * DENSITY) for p in points]
    mesh.add([p * (side, 1, 1) for p in points], uvs, outward=outward, island="face", attrs=[(p[0], p[1] / LENGTH) for p in points], mirrored=side < 0 or borrowed)


def add_teeth(body, jaw):
    """A row of blunt pegs in each half of each jaw, cut out of the texture."""
    px, py = LAYOUT["teeth"]
    for mesh, way in ((body, -1), (jaw, 1)):
        for a, b, u in ((0.0160, 0.0350, 0), (0.0350, 0.0560, 12)):
            foot = [np.array([np.interp(d, LIPS[:, 2], LIPS[:, 0]) * 0.86, mouth_line(d) - way * 0.0015, d - 0.5]) * LENGTH for d in (a, b)]
            points = [foot[0], foot[1], foot[1] + (-0.05, way * 0.34, 0), foot[0] + (-0.05, way * 0.34, 0)]
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in points], [(px + u, py + 8), (px + u + 12, py + 8), (px + u + 12, py), (px + u, py)], outward=(side, 0, 0), island="teeth",
                         attrs=[(u, 0), (u + 12, 0), (u + 12, 1), (u, 1)], mirrored=side < 0 or way > 0)


def add_face(mesh):
    """Closes the skin in front of its first ring: melon, crease, beak."""
    ring, middle = RINGS[0], [np.array([0, y * LENGTH, z(d)]) for y, d in FACE]
    for side in (1, -1):
        for points in ((middle[0], ring[0], ring[1], ring[2]), (middle[0], ring[2], ring[3]), (middle[0], ring[3], ring[4], middle[1]), (middle[1], ring[4], ring[5], middle[2]),
                       (middle[2], ring[5], ring[6], middle[3]), (middle[3], ring[6], ring[7], middle[4])):
            face_on(mesh, points, side)


def add_far_face(mesh):
    """The same with few faces, the chin included; `Model.add_far` makes the lower jaw 0.4 times as high there as the throat is."""
    ring, corner = RINGS[0].copy(), RINGS[CORNER]
    throat = corner[LIP + 1:] - corner[LIP]
    ring[LIP + 1:, 0] = ring[LIP, 0] * corner[LIP + 1:, 0] / corner[LIP, 0]
    ring[LIP + 1:, 1] = ring[LIP, 1] + 0.4 * throat[:, 1]
    middle = [np.array([0, y * LENGTH, z(d)]) for y, d in FACE]
    for side in (1, -1):
        for points in ((middle[0], ring[0], ring[2], ring[4]), (middle[0], ring[4], ring[LIP], middle[4]), (middle[4], ring[LIP], ring[LIP + 2], ring[LIP + 3])):
            face_on(mesh, points, side, borrowed=True)


# ---------------------------------------------------------------------------------------------

def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(outline("top", d) + outline("bot", d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.40)[1], 0))
    body = model.bone("body", "root", middle_of(0.34))
    meshes = [model.bone(name, parent, middle_of(d)) for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS)]
    jaw = model.bone("jaw", "body", (0, CORNER_AT[1] * LENGTH, z(CORNER_AT[0])))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", beside(*FLIPPER_AT) * (sign, 1, 1))

    for i, k, side, points, flat, attrs in LOFT.quads(range(SPLIT - 1)):
        if i < CORNER and k >= LIP:  # palate and back of the mouth
            island = "wall" if i == CORNER - 1 else "lip" if k == LIP or i == 0 else "mouth"  # a pale lip runs along the palate
            uvs = patch(island, 4)
            if island == "wall" and k == LIP:  # folded inwards, or it would come through the jaw
                body.add([points[n] for n in (0, 1, 3)], patch("lip", 3), outward=(0, -1, -0.3), island="lip", mirrored=side < 0)
                points, uvs = points[1:], uvs[1:]
            body.add(points, uvs, outward=(0, -1, -0.3), island=island, mirrored=side < 0)
        else:
            body.add(points, flat, inside=(0, LOFT.rings[i][[0, LIP], 1].mean(), np.mean([p[2] for p in points]) + (0.02 * LENGTH if i < 2 else 0)), island="skin", attrs=attrs, mirrored=side < 0)
    add_face(body)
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

    for mirror in (False, True):
        for island, side in (("fluke", 1), ("fluke_under", -1)):
            FLUKE.add_to(meshes[2], FLUKE_FRAME, island, side, mirror=mirror)
        for side in (1, -1):
            FLIPPER.add_to(model.mesh("pectoral_left" if mirror else "pectoral_right"), FLIPPER_FRAME, "flipper", side, turned=True, mirror=mirror, borrowed=side < 0)

    eye = eye_place()
    model.add_far(LOFT, np.zeros(2), {"body": (0, SPLIT - 1), "rear": (joints[0], joints[1]), "tail": (joints[1], joints[2]), "caudal_fin": (joints[2], joints[3])},
                  mouth=CORNER, lip=LIP, eye=[eye(1.0, a, 0.6)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw", "pectoral_left", "pectoral_right"), tolerance=0.0046)
    add_far_face(model.far["body"])
    for mirror in (False, True):
        FLUKE.add_to(model.far["caudal_fin"], FLUKE_FRAME, "fluke", 1, mirror=mirror, borrowed=True, far=True)
        FLIPPER.add_to(model.far["pectoral_left" if mirror else "pectoral_right"], FLIPPER_FRAME, "flipper", 1, turned=True, mirror=mirror, borrowed=True, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the animal, as paintkit.bake reports it. `t` is the share of the
# way round the body from the middle of the back to the middle of the belly. A look holds the colours of an age.

GROWN = dict(back=(246, 244, 236), flank=(248, 247, 242), belly=(250, 249, 245), warm=(245, 236, 215), cool=(228, 234, 237), fold=(192, 199, 204), line=(136, 134, 134),
             rim=(120, 116, 112), eye=(92, 90, 92), clouds=0.35, spots=0.0)
YOUNG = dict(back=(106, 104, 113), flank=(124, 120, 128), belly=(142, 137, 142), warm=(118, 108, 107), cool=(98, 101, 114), fold=(84, 83, 92), line=(56, 54, 62),
             rim=(70, 68, 76), eye=(72, 70, 78), clouds=0.70, spots=1.0)

GIRTH = np.array([np.hypot(*np.diff(ring[:LIP + 1 if n < CORNER else None, :2], axis=0).T).sum() / (LIP_SHARE if n < CORNER else 1) for n, ring in enumerate(RINGS)])

# Folds of skin and blubber as lines of (d, t), with their strength: rings round the neck, long ones on flank and belly.
FOLDS = [([(0.122, 0.99), (0.126, 0.80), (0.130, 0.62), (0.127, 0.45)], 1.00), ([(0.142, 0.99), (0.146, 0.82), (0.147, 0.66)], 0.75), ([(0.112, 0.92), (0.112, 0.76), (0.108, 0.64)], 0.55),
         ([(0.255, 0.800), (0.320, 0.775), (0.400, 0.785), (0.480, 0.765), (0.560, 0.780), (0.640, 0.760)], 0.95), ([(0.300, 0.895), (0.380, 0.880), (0.470, 0.890), (0.560, 0.875), (0.610, 0.880)], 0.80),
         ([(0.360, 0.660), (0.430, 0.650), (0.500, 0.665), (0.565, 0.655)], 0.55), ([(0.225, 0.600), (0.232, 0.690), (0.250, 0.745)], 0.55), ([(0.585, 0.560), (0.650, 0.570), (0.710, 0.555)], 0.40)]


def smooth(points, closed, times=2):
    """Rounds the corners of a line."""
    points = np.asarray(points, float)
    for _ in range(times):
        nexts = np.roll(points, -1, axis=0) if closed else points[1:]
        heads = points if closed else points[:-1]
        between = np.stack([0.75 * heads + 0.25 * nexts, 0.25 * heads + 0.75 * nexts], axis=1).reshape(-1, 2)
        points = between if closed else np.concatenate([points[:1], between, points[-1:]])
    return points



def tint(look, a, b, t):
    """The plain skin with its soft clouds."""
    colour = paintkit.ramp(t, [0, 0.30, 0.70, 1.0], [look["back"], look["flank"], look["flank"], look["belly"]])
    cloud = noise(a * 0.30 + 1.2 * noise(a * 0.4, b * 0.4, 12), b * 0.34, 11)
    colour = mix(colour, look["warm"], look["clouds"] * step(0.50, 0.90, cloud))
    colour = mix(colour, look["cool"], look["clouds"] * step(0.45, 0.10, cloud))
    return colour * (1 + 0.022 * (noise(a * 0.9, b * 0.9, 13) - 0.5) + 0.014 * (noise(a * 3.1, b * 3.1, 14) - 0.5))[..., None]


def paint_skin(attrs, look):
    x, y, along, k, _, t = (attrs[..., i] for i in range(6))
    d, y = along / LENGTH + 0.5, y / LENGTH
    girth = np.interp(d, STATIONS, GIRTH)
    a, b = d * LENGTH, t * girth
    colour = tint(look, a, b, t)

    # young ones are mottled with paler blotches, most on the head
    blotch = step(0.66, 0.78, noise(a * 0.55 + noise(a, b, 22), b * 0.60, 21)) * np.interp(d, [0.10, 0.30], [0.42, 0.22])
    colour = mix(colour, (158, 156, 166), look["spots"] * blotch)
    # folds: a shaded line with a lighter roll below it
    for points, strength in FOLDS:
        line = smooth(points, False)
        near = (d > line[:, 0].min() - 0.02) & (d < line[:, 0].max() + 0.02)
        if near.any():
            way = np.stack([line[:, 0] * LENGTH, line[:, 1] * np.interp(line[:, 0], STATIONS, GIRTH)], axis=1)
            distance, where = paintkit.polyline_distance(a, b, way)
            fade = np.sin(np.pi * np.clip(where, 0.04, 0.96)) ** 0.6
            colour = mix(colour, look["fold"], near * strength * 0.75 * fade * step(0.62, 0.05, distance))
    # the ridge along the back, scarred and notched; the skin beside it lies in its shadow
    ridge = step(0.40, 0.45, d) * step(0.665, 0.61, d)
    colour = mix(colour, look["fold"], 0.70 * ridge * step(0.45, 0.10, np.abs(b - 0.95)))
    colour = mix(colour, look["line"], 0.42 * ridge * step(0.55, 0.25, b) * step(0.60, 0.80, noise(a * 1.5, 0.5, 31)))
    # navel and the slit in front of the stalk
    colour = mix(colour, look["fold"], 0.9 * step(0.42, 0.15, np.hypot((d - 0.462) * LENGTH * 0.6, x)) * (t > 0.9))
    colour = mix(colour, look["line"], 0.6 * step(1.0, 0.6, np.hypot((d - 0.655) * LENGTH / 1.7, x / 0.20)) * (t > 0.9))
    # a few old scratches
    for points in ([(24, 5.0), (26, 5.5), (28.5, 5.6)], [(31, 8.0), (32.5, 7.3), (33.6, 7.1)], [(17.5, 6.4), (18.6, 7.4)], [(39, 3.6), (41, 4.4)]):
        distance, where = paintkit.polyline_distance(a, b, points)
        colour = mix(colour, look["fold"], 0.55 * step(0.16, 0.05, distance) * np.sin(np.pi * np.clip(where, 0.1, 0.9)))

    if (d < 0.2).any():
        up = (y - np.interp(d, LIPS[:, 2], LIPS[:, 1])) * LENGTH
        # crease between melon and beak, running back over the cheek
        crease = np.interp(d, [0.010, 0.023, 0.037, 0.054, 0.066], [0.1130, 0.1146, 0.1135, 0.1105, 0.1060])
        colour = mix(colour, look["fold"], 0.95 * step(0.52, 0.10, np.abs(y - crease) * LENGTH) * step(0.070, 0.045, d))
        # the lips, and the smile that runs on behind the corner of the mouth
        front = d < CORNER_AT[0]
        colour = mix(colour, look["line"], 0.85 * front * step(0.24, 0.08, up))
        smile = [(CORNER_AT[0] * LENGTH - 0.3, CORNER_AT[1] * LENGTH), (0.0785 * LENGTH, 0.0925 * LENGTH), (0.0815 * LENGTH, 0.0955 * LENGTH)]
        distance, _ = paintkit.polyline_distance(a, y * LENGTH, smile)
        colour = mix(colour, look["line"], 0.80 * step(0.24, 0.08, distance) * (d < 0.09))
        # fine wrinkles and a soft shadow round the eye
        away = np.hypot((d - EYE_AT[0]) * LENGTH * 0.85, (y - EYE_AT[1]) * LENGTH)
        colour = mix(colour, look["fold"], 0.70 * step(1.05, 0.45, away) * (d < 0.12))
        colour = mix(colour, look["fold"], 0.28 * step(0.20, 0.04, np.abs(away - 1.05)) * step(EYE_AT[0] - 0.004, EYE_AT[0] + 0.010, d) * (d < 0.125))
        # the blowhole, a crescent open to the front, on a slight swelling
        near = (t < 0.15) & (np.abs(d - BLOW_AT) < 0.03)
        hole = np.abs((d - BLOW_AT) * LENGTH + 0.55 * x * x)
        colour = mix(colour, look["fold"], 0.85 * near * step(0.75, 0.30, hole) * step(1.05, 0.70, np.abs(x)))
        colour = mix(colour, (48, 44, 48), near * step(0.24, 0.12, hole) * step(0.74, 0.58, np.abs(x)))
    # shadow where the flipper joins
    fd, fy = FLIPPER_AT
    return mix(colour, look["fold"], 0.55 * step(1.3, 0.5, np.hypot((d - fd) / 0.026, (y - fy) / 0.014)) * (k > 4))


def paint_eye(attrs, look):
    """A small dark eye between soft lids."""
    a, b = attrs[..., 0], attrs[..., 1]
    colour = np.broadcast_to(np.array(look["fold"], float), (*a.shape, 3)).copy()
    opening = np.hypot(a / 0.66, b / 0.58)
    colour = mix(colour, look["eye"], step(1.40, 1.10, opening))
    colour = mix(colour, (44, 34, 32), step(1.08, 0.94, opening))
    colour = mix(colour, (12, 11, 14), step(0.66, 0.50, opening))
    return mix(colour, (206, 214, 220), 0.9 * (np.maximum(np.abs(a + 0.18), np.abs(b - 0.22) * 0.8) < 0.12))


def paint_jaw(attrs, look):
    a, b, whole = (attrs[..., i] for i in range(3))
    d, t = a / LENGTH + JAW_AT[0], LIP_SHARE + (1 - LIP_SHARE) * np.clip(b / np.maximum(whole, 0.1), 0, 1)
    colour = tint(look, d * LENGTH, t * np.interp(d, STATIONS, GIRTH), t)  # goes on as the throat
    fold, _ = paintkit.polyline_distance(a, b, [(1.1, 1.9), (2.2, 1.6), (3.3, 1.7)])
    colour = mix(colour, look["fold"], 0.55 * step(0.45, 0.10, fold))
    return mix(colour, look["line"], 0.70 * step(0.20, 0.06, b))


def paint_face(attrs, look):
    """The front of the head from ahead: melon, crease, beak, the line of the mouth and the chin."""
    x, y = attrs[..., 0], attrs[..., 1]
    colour = tint(look, np.full(x.shape, 0.6), x + 2, np.full(x.shape, 0.4))
    colour = mix(colour, look["fold"], 0.90 * step(0.42, 0.08, np.abs(y - 0.1130) * LENGTH))
    return mix(colour, look["line"], 0.80 * step(0.17, 0.07, np.abs(y - 0.1009) * LENGTH))


def paint_floor(attrs, look):
    """Upper side of the lower jaw: lip, pink gum and a paler tongue."""
    a, b, whole = (attrs[..., i] for i in range(3))
    across = b / np.maximum(whole, 0.05)
    colour = mix(np.broadcast_to(np.array((222, 162, 160), float), (*a.shape, 3)), (196, 128, 130), step(0.45, 0.62, across))
    colour = mix(colour, (136, 80, 86), step(3.4, 5.2, a))
    colour = mix(mix(colour, look["flank"], step(0.80, 0.86, across)), look["line"], step(0.92, 0.95, across))
    return colour * (0.96 + 0.08 * noise(a * 0.7, b * 0.8, 89))[..., None]


def paint_blade(island, attrs, look, blade):
    p, q = attrs[..., 0], attrs[..., 1]
    a, b = p * LENGTH, q * LENGTH
    colour = tint(look, a + 9, b, np.full(p.shape, 0.75 if island == "fluke_under" else 0.35))
    names = [f"T{n}" for n in range(1, 6)] + ["N"] if blade is FLUKE else [f"E{n}" for n in range(4, 9)]
    hind, _ = paintkit.polyline_distance(a, b, [blade.points[n][:2] for n in names])
    edge, _ = paintkit.polyline_distance(a, b, blade.outline)
    colour = mix(colour, look["fold"], 0.45 * step(0.9, 0.1, edge))
    ragged = 0.30 * noise(a * 1.3, b * 1.3, 107)
    # flukes darken to a brownish rear edge with age
    if blade is FLUKE:
        colour = mix(colour, look["fold"], 0.55 * step(2.4, 0.4, hind))
        colour = mix(colour, look["rim"], 0.85 * step(0.46 + ragged, 0.16 + ragged, hind))
        return mix(colour, look["fold"], 0.6 * step(0.35, 0.05, p * LENGTH) * step(-0.900, -0.930, q))
    return mix(colour, look["rim"], 0.35 * step(0.20 + ragged, 0.05 + ragged, hind))


def paint(faces, look):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        colour[box][mask[box]] = painter(attrs[box], look)[mask[box]]
        alpha[mask] = True
    for island, painter in (("skin", paint_skin), ("eye", paint_eye), ("jaw", paint_jaw), ("floor", paint_floor), ("face", paint_face)):
        show(island, painter)
    for island, blade in (("flipper", FLIPPER), ("fluke", FLUKE), ("fluke_under", FLUKE)):
        show(island, lambda attrs, look_, i=island, s=blade: paint_blade(i, attrs, look_, s))
    for name, plain in (("mouth", (196, 130, 132)), ("lip", np.multiply(look["flank"], 0.96)), ("wall", (158, 94, 100))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # the teeth last, as their gaps stay clear
    px, py = LAYOUT["teeth"]
    alpha[py - 2:py + 11, px - 2:px + 27] = False
    for n in range(8):
        colour[py:py + 9, px + 3 * n:px + 3 * n + 2] = paintkit.ramp(np.arange(9) / 8, [0, 0.6, 1], [(246, 242, 226), (238, 228, 202), (214, 190, 164)])[:, None]
        alpha[py + (n % 7 == 0):py + 9, px + 3 * n:px + 3 * n + 2] = True
    alpha[py + 7:py + 9, px:px + 24], colour[py + 7:py + 9, px:px + 24] = True, (210, 150, 148)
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
    skins = whale.faces()
    print(f"{len(skins)} faces, {whale.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", whale.json(bounds=(6, 3, 0.8)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for file, look_ in ((NAME, GROWN), (f"{NAME}_young", YOUNG)):
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(skins) if args.layout else paint(skins, look_)))
    check_layout(skins)
