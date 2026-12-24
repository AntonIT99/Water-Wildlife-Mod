"""Narwhal (Monodon monoceros): model, texture and animations of female and male.

    python tools/species/narwhal.py            writes the asset files
    python tools/species/narwhal.py --layout   writes textures that show the layout instead

An animal of 450 cm at real size, without the tusk: 16 units to the block, so 72 units from the snout to the notch of the
flukes. Proportions are shares of that length, `d` behind the snout and `y` above the ground. There is hardly a photograph
of a whole animal from the side: the breadth and the ridge follow one taken from the air, head and flipper animals held at
the surface, and the depth of the body stranded ones.

Only the male has the tusk, a bone without faces in the female (`Model.male`). It comes out of the upper lip left of the
middle and winds to the left. His flukes are a mesh of their own too: their front edge is hollow and the tips point
outwards, where hers are swept back. He is paler, with fewer spots, as old animals are.

The single blowhole lies in the middle, 0.100 behind the snout, and is painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, step

NAME = "narwhal"
WIDTH, HEIGHT = 512, 512
DENSITY = 8.5  # texels per unit
EYE_DENSITY = 16
LENGTH = 72.0
BODY_JOINT, TAIL_JOINT, FLUKE_JOINT = JOINTS = (0.540, 0.730, 0.868)
AXIS = 0.1075  # height of the flukes
GAPE = 26

# Outline: height of back and underside, half width. As far as the corner of the mouth the underside is that of the lower jaw.
OUTLINE = [
    (0.003, 0.1195, 0.0800, 0.0165), (0.009, 0.1335, 0.0710, 0.0285), (0.019, 0.1465, 0.0630, 0.0390), (0.034, 0.1568, 0.0555, 0.0480),
    (0.052, 0.1632, 0.0490, 0.0550), (0.070, 0.1662, 0.0435, 0.0600), (0.092, 0.1668, 0.0378, 0.0642), (0.118, 0.1665, 0.0310, 0.0682),
    (0.155, 0.1692, 0.0215, 0.0740), (0.205, 0.1775, 0.0125, 0.0820), (0.270, 0.1875, 0.0060, 0.0895), (0.340, 0.1942, 0.0030, 0.0935),
    (0.410, 0.1968, 0.0028, 0.0940), (0.475, 0.1945, 0.0055, 0.0905), (0.540, 0.1882, 0.0125, 0.0830), (0.605, 0.1785, 0.0240, 0.0710),
    (0.670, 0.1670, 0.0390, 0.0570), (0.730, 0.1560, 0.0540, 0.0430), (0.800, 0.1435, 0.0705, 0.0300), (0.868, 0.1322, 0.0850, 0.0195),
    (0.912, 0.1235, 0.0935, 0.0135), (0.955, 0.1125, 0.1015, 0.0060)]
CORNER = 5  # ring at the corner of the mouth
MOUTH = [(0.0, 0.0915), (0.009, 0.0885), (0.019, 0.0865), (0.034, 0.0860), (0.052, 0.0880), (0.070, 0.0925)]  # line where the jaws meet

# Cross-sections are ellipses; these are the depths of their points, as shares from the back to the belly.
HEAD_SHARES = [0, 0.022, 0.085, 0.180, 0.285, 0.385, 0.475, 0.550, 0.615, 0.800, 0.945, 1]
BODY_SHARES = [0, 0.022, 0.085, 0.180, 0.295, 0.425, 0.560, 0.690, 0.805, 0.900, 0.973, 1]
POINTS, ANCHOR, LIP = 12, 5, 8

EYE_AT, EYE = (0.0860, 0.0985), (0.56, 0.40)   # place; half axes with the lids, in units
FLIPPER_AT = (0.198, 0.060)
BLOW_AT = 0.100
JAW_AT = [0.0045, 0.0090, 0.019, 0.034, 0.052, 0.070, 0.088]
RIDGE = (0.532, 0.688)

LAYOUT = {"skin": (3, 3), "skin_back": (3, 228), "fluke": (402, 170), "fluke_under": (402, 262), "flipper": (300, 232),
          "jaw": (300, 370), "floor": (380, 370), "eye": (480, 370), "ridge": (3, 440), "tusk": (3, 474),
          "mouth": (300, 440), "black": (320, 440), "wall": (340, 440), "lip": (360, 440)}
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
# Flippers and flukes: flat lens-shaped bodies with two sides that meet at the outline.

class Blade:
    """Points are (p, q, half thickness, lift) in shares of the length; the lift bends the blade out of its plane."""

    def __init__(self, points, faces, far, around):
        self.points = {name: np.array((*point, 0.0, 0.0)[:4]) * LENGTH for name, point in points.items()}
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
                p, q, thick, lift = self.points[name]
                points.append((origin + p * p_axis + q * q_axis + (lift + side * (0.0008 * LENGTH if far else thick)) * normal) * flip)
            mesh.add(points, [uv(n) for n in names], outward=normal * side * flip, island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names],
                     mirrored=mirror or borrowed)


# Short and broad, p outwards and q forwards; the tip curls up, more so in old animals.
FLIPPER = Blade({"B0": (-0.014, 0.0165, 0.0040), "B1": (-0.014, 0.0000, 0.0100), "B2": (-0.014, -0.0180, 0.0040),
                 "E1": (0.014, 0.0200), "E2": (0.042, 0.0215, 0, 0.0020), "E3": (0.068, 0.0165, 0, 0.0095), "E4": (0.086, 0.0060, 0, 0.0200), "E5": (0.0895, -0.0060, 0, 0.0230),
                 "E6": (0.081, -0.0170, 0, 0.0180), "E7": (0.060, -0.0235, 0, 0.0075), "E8": (0.034, -0.0245, 0, 0.0010), "E9": (0.012, -0.0205),
                 "M1": (0.018, 0.0000, 0.0085), "M2": (0.054, -0.0015, 0.0055, 0.0045)},
                ["B0 E1 M1 B1", "E1 E2 M2 M1", "E2 E3 E4 M2", "M2 E4 E5 E6", "M2 E6 E7 E8", "M1 M2 E8 E9", "B1 M1 E9 B2"],
                ["B0 E2 E8 B2", "E2 E4 E6 E8", "E4 E5 E6"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9 B2")


def ridge():
    """The low ridge that stands in place of a dorsal fin; p is d, q the height above the ground."""
    crest = [0.0005, 0.0070, 0.0105, 0.0095, 0.0070, 0.0005]
    places = np.linspace(*RIDGE, len(crest))
    points = {}
    for n, (d, high) in enumerate(zip(places, crest)):
        back = float(outline("top", d))
        points[f"B{n}"], points[f"C{n}"] = (d, back - 0.0030, 0.0010 if n in (0, 5) else 0.0095), (d, back + high, 0.0008)
    count = range(len(crest) - 1)
    return Blade(points, [f"B{n} C{n} C{n + 1} B{n + 1}" for n in count], ["B0 C1 C4 B5"],
                 " ".join([f"C{n}" for n in range(len(crest))]))


RIDGE_BLADE = ridge()
RIDGE_FRAME = (np.array([0, 0, z(0)]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))

# For the flukes p runs outwards and q is d with the sign turned. The rear edge of each half is strongly convex.
FLUKE_FACES = ["R L0 L1 C1", "R C1 C0", "L1 L2 C2 C1", "L2 L3 T0 C2", "C2 T0 T1 T2", "C1 C2 T2 T3", "C0 C1 T3 T4", "C0 T4 T5 N"]
FLUKE_AROUND = "L0 L1 L2 L3 T0 T1 T2 T3 T4 T5 N"
HER_FLUKE = Blade({"R": (0.0, -0.8900, 0.0085), "C0": (0.0, -0.9450, 0.0110), "N": (0.0, -0.9960, 0.0010), "L0": (0.0140, -0.9020),
                   "L1": (0.0430, -0.9150), "L2": (0.0800, -0.9350), "L3": (0.1100, -0.9590), "T0": (0.1310, -0.9870), "T1": (0.1300, -0.9970),
                   "T2": (0.1010, -1.0140), "T3": (0.0620, -1.0220), "T4": (0.0250, -1.0190), "T5": (0.0070, -1.0080),
                   "C1": (0.0380, -0.9620, 0.0080), "C2": (0.0800, -0.9730, 0.0050)},
                  FLUKE_FACES, ["R L2 T3 N", "L2 T0 T1 T3", "R L1 L2"], FLUKE_AROUND)
HIS_FLUKE = Blade({"R": (0.0, -0.8900, 0.0085), "C0": (0.0, -0.9450, 0.0110), "N": (0.0, -0.9960, 0.0010), "L0": (0.0140, -0.9060),
                   "L1": (0.0430, -0.9270), "L2": (0.0820, -0.9360), "L3": (0.1140, -0.9310), "T0": (0.1390, -0.9210), "T1": (0.1410, -0.9330),
                   "T2": (0.1210, -0.9820), "T3": (0.0740, -1.0200), "T4": (0.0270, -1.0240), "T5": (0.0070, -1.0100),
                   "C1": (0.0400, -0.9680, 0.0080), "C2": (0.0850, -0.9650, 0.0050)},
                  FLUKE_FACES, [], FLUKE_AROUND)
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


FLIPPER_FRAME = flipper_frame(34, 30)

# The tusk: from inside the head through the left side of the upper lip, which is at -X, then straight on, a little to
# the left and downwards. Places along it are in units from the lip.
TUSK_LONG, TUSK_SIDES = 32.0, 6
TUSK_ROOT = np.array([-0.0190, 0.1010, 0.0070 - 0.5]) * LENGTH
TUSK_WAY = unit((-0.045, -0.035, -1.0))
TUSK = [(-1.6, 0.56), (3.5, 0.56), (8.5, 0.52), (13.5, 0.46), (18.5, 0.395), (23.5, 0.32), (28.5, 0.23), (31.0, 0.15), (TUSK_LONG, 0.0)]  # place, radius
TUSK_TURN = 25  # degrees by which each ring is turned further, so that the outline winds too
TUSK_HIGH = 5.0  # texels of each side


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
        lip, bot = mouth_line(d) + 0.0005, float(outline("bot", d)) + (0.002 if d < 0.01 else 0.003 if inner == 0.975 else 0)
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


def add_snout(mesh, far=False):
    """Closes the skin in front of its first ring."""
    ring = RINGS[0]
    front = np.array([0, ring[LIP, 1] + 0.42 * (ring[0, 1] - ring[LIP, 1]), z(0.0)])
    for side in (1, -1):
        for corners in ((0, 2, 5), (5, LIP, 11)) if far else ((0, 1, 2), (2, 3, 4), (4, 5, 6), (6, 7, 8), (8, 11)):
            points = [front] + [ring[k] * (side, 1, 1) for k in corners]
            mesh.add(points, patch("black", len(points)), outward=(0, 0, -1), island="black", mirrored=far)


def add_tusk(mesh):
    """A narrowing six-sided rod. Seen from its root, a line on it that runs away turns anticlockwise: it winds to the left."""
    right = unit(np.cross(TUSK_WAY, (0, 1, 0)))
    up = np.cross(right, TUSK_WAY)
    px, py = LAYOUT["tusk"]

    def corner(n, k):
        s, radius = TUSK[n]
        # `right` and `up` as seen when looking along the tusk, so growing angles are anticlockwise
        angle = np.radians(360 / TUSK_SIDES * k + TUSK_TURN * n)
        return TUSK_ROOT + s * TUSK_WAY + radius * (np.cos(angle) * right + np.sin(angle) * up), (px + (s - TUSK[0][0]) * DENSITY, py + k * TUSK_HIGH), (s, angle)
    for n in range(len(TUSK) - 1):
        axis = TUSK_ROOT + (TUSK[n][0] + TUSK[n + 1][0]) / 2 * TUSK_WAY
        for k in range(TUSK_SIDES):
            points, uvs, attrs = zip(*(corner(*at) for at in ((n, k), (n + 1, k), (n + 1, k + 1), (n, k + 1))))
            mesh.add(list(points), list(uvs), inside=axis, island="tusk", attrs=list(attrs))
    # the lip stands up round the root as a low collar
    for k in range(TUSK_SIDES):
        ring = []
        for m, s, radius in ((k, 0.9, 0.60), (k + 1, 0.9, 0.60), (k + 1, -0.9, 1.05), (k, -0.9, 1.05)):
            angle = 2 * np.pi * m / TUSK_SIDES
            ring.append(TUSK_ROOT + s * TUSK_WAY + radius * (np.cos(angle) * right + np.sin(angle) * up))
        mesh.add(ring, patch("lip", 4), inside=TUSK_ROOT, island="lip", mirrored=True)


# ---------------------------------------------------------------------------------------------

def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(outline("top", d) + outline("bot", d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.40)[1], 0))
    body = model.bone("body", "root", middle_of(0.34))
    meshes = [model.bone(name, parent, middle_of(d)) for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS)]
    jaw = model.bone("jaw", "body", (0, MOUTH[-1][1] * LENGTH, z(STATIONS[CORNER])))
    model.bone("dorsal_fin_2", "rear", (0, (float(outline("top", 0.61)) - 0.01) * LENGTH, z(0.61)))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", beside(*FLIPPER_AT) * (sign, 1, 1))
    model.bone("tusk", "body", TUSK_ROOT)
    model.male["tusk"] = Mesh()
    add_tusk(model.male["tusk"])

    for i, k, side, points, flat, attrs in LOFT.quads(range(SPLIT - 1)):
        if i < CORNER and k >= LIP:  # palate and back of the mouth
            island = "wall" if i == CORNER - 1 else "black" if k == LIP or i == 0 else "mouth"  # a dark lip runs along the palate
            uvs = patch(island, 4)
            if island == "wall" and k == LIP:  # folded inwards, or it would come through the jaw
                body.add([points[n] for n in (0, 1, 3)], patch("black", 3), outward=(0, -1, -0.3), island="black", mirrored=side < 0)
                points, uvs = points[1:], uvs[1:]
            body.add(points, uvs, outward=(0, -1, -0.3), island=island, mirrored=side < 0)
        else:
            body.add(points, flat, inside=(0, LOFT.rings[i][[0, LIP], 1].mean(), np.mean([p[2] for p in points])), island="skin", attrs=attrs, mirrored=side < 0)
    add_snout(body)
    add_eye(body)
    add_jaw(jaw)

    joints = [SPLIT, RING_JOINTS[1] + 1, RING_JOINTS[2] + 1, len(LOFT.rings) - 1]
    model.male["caudal_fin"] = Mesh()
    for meshes_, first, last in zip(([meshes[0]], [meshes[1]], [meshes[2], model.male["caudal_fin"]]), joints, joints[1:]):
        for mesh in meshes_:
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

    for blade, mesh in ((HER_FLUKE, meshes[2]), (HIS_FLUKE, model.male["caudal_fin"])):
        for island, side in (("fluke", 1), ("fluke_under", -1)):
            for mirror in (False, True):
                blade.add_to(mesh, FLUKE_FRAME, island, side, mirror=mirror)

    def limbs(meshes_, far=False):
        for name, mirror in (("right", False), ("left", True)):
            for side in (1,) if far else (1, -1):
                FLIPPER.add_to(meshes_[f"pectoral_{name}"], FLIPPER_FRAME, "flipper", side, turned=True, mirror=mirror, borrowed=far or side < 0, far=far)
        for side in (1,) if far else (1, -1):
            RIDGE_BLADE.add_to(meshes_["dorsal_fin_2"], RIDGE_FRAME, "ridge", side, borrowed=far or side < 0, far=far)
    limbs({name: bone.mesh for name, bone in model.bones.items()})

    eye = eye_place()
    model.add_far(LOFT, np.zeros(2), {"body": (0, SPLIT - 1), "rear": (joints[0], joints[1]), "tail": (joints[1], joints[2]), "caudal_fin": (joints[2], joints[3])},
                  mouth=CORNER, lip=LIP, eye=[eye(1.0, a, 0.6)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw", "pectoral_left", "pectoral_right", "dorsal_fin_2"),
                  tolerance=0.0058)
    add_snout(model.far["body"], far=True)
    limbs(model.far, far=True)
    for mirror in (False, True):
        for island, side in (("fluke", 1), ("fluke_under", -1)):  # paler below, a hair apart
            HER_FLUKE.add_to(model.far["caudal_fin"], FLUKE_FRAME, island, side, mirror=mirror, borrowed=True, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it. `t` is the share of the
# way round the body from the middle of the back to the middle of the belly.

DARK, BROWN = (43, 40, 41), (78, 71, 68)
GREY, PALE, WHITE = (146, 143, 138), (201, 199, 192), (229, 228, 222)
BELLY = (214, 215, 213)
FACE = (46, 43, 44)

GIRTH = np.array([np.hypot(*np.diff(ring[:, :2], axis=0).T).sum() for ring in RINGS])


def cover(distance, soft=0.16):
    return step(-soft / 2, soft / 2, distance)


def spread(value, much=1.9):
    """Noise crowds round its middle; this spreads it evenly over 0..1."""
    return np.clip((value - 0.5) * much + 0.5, 0, 1)


def mottled(a, b, t, d, male):
    """Dark spots on a pale ground: they run together on the back and the head and thin out towards the belly."""
    share = np.interp(t, [0, 0.10, 0.26, 0.45, 0.62, 0.76, 0.88, 1], [0.93, 0.80, 0.52, 0.36, 0.22, 0.05, -0.1, -0.2] if male else [1.0, 0.96, 0.82, 0.66, 0.46, 0.18, -0.02, -0.2])
    # The dark back ends behind the ridge, and the tail stock is paler again in the male.
    share = share - np.interp(d, [0.55, 0.72, 0.90], [0, 0.16, 0.10] if male else [0, 0.06, 0.0]) * (t < 0.8)
    # Face and nape are dark, the chin less far back than the forehead.
    face = step(np.interp(t, [0, 0.4, 0.7, 1], [0.25, 0.17, 0.125, 0.080]), np.interp(t, [0, 0.4, 0.7, 1], [0.08, 0.05, 0.035, 0.020]), d)
    share = share + (0.75 if male else 0.85) * face + 0.6 * step(0.050, 0.025, d)
    share = share + 0.34 * (noise(a * 0.17 + 5, b * 0.24, 21) - 0.5) * step(0.92, 0.78, t)
    warp = 0.9 * noise(a * 0.5, b * 0.5, 23)
    spots = 0.62 * spread(noise(a * 1.05 + warp, b * 1.55 + warp, 25)) + 0.38 * spread(noise(a * 1.9, b * 2.6 + warp, 27))
    spots = spread(spots, 1.35)
    dark = step(-0.10, 0.10, share - spots)
    ground = paintkit.ramp(t, [0, 0.22, 0.45, 0.70, 0.88, 1.0], [PALE, PALE, (212, 210, 203), WHITE, (232, 232, 227), BELLY] if male else [GREY, (160, 157, 151), (182, 180, 173), (212, 211, 205), WHITE, BELLY])
    ground = ground * (1 + 0.10 * (noise(a * 0.3, b * 0.4, 29) - 0.5) + 0.05 * (noise(a * 1.1, b * 1.2, 31) - 0.5))[..., None]
    tone = paintkit.ramp(t, [0, 0.20, 0.36, 0.62, 0.85], [np.multiply(DARK, 1.06), (58, 54, 54), (62, 57, 56), BROWN, (104, 97, 93)])
    tone = mix(tone, FACE, 0.7 * face)
    tone = tone * (1 + 0.22 * (noise(a * 0.22, b * 0.3, 33) - 0.5) + 0.10 * (noise(a * 0.9, b, 35) - 0.5))[..., None]
    return mix(ground, tone, dark)


def paint_skin(attrs, male):
    x, y, along, k, _, t = (attrs[..., i] for i in range(6))
    d = along / LENGTH + 0.5
    girth = np.interp(d, STATIONS, GIRTH)
    a, b = d * LENGTH, t * girth
    y = y / LENGTH
    colour = mottled(a, b, t, d, male)

    # the dark line of the ridge, which begins well before it rises
    line = np.interp(d, [0.44, 0.50, 0.66, 0.72], [0, 1, 1, 0])
    colour = mix(colour, np.multiply(DARK, 0.92), line * step(1.25, 0.75, b + 0.7 * (noise(a * 0.7, 2.2, 41) - 0.5)))
    # navel and the slit in front of the stalk
    colour = mix(colour, (138, 136, 134), 0.6 * step(0.40, 0.15, np.hypot((d - 0.480) * LENGTH * 0.6, x)) * (t > 0.9))
    colour = mix(colour, (104, 100, 99), 0.75 * step(1.0, 0.6, np.hypot((d - (0.640 if male else 0.675)) * LENGTH / 2.0, x / 0.26)) * (t > 0.9))

    if (d < 0.2).any():
        lip = np.interp(d, *np.array(MOUTH).T)
        above = (y - lip) * LENGTH
        upper = (d < 0.071) * (k < LIP + 0.01)
        colour = mix(colour, (150, 146, 141), 0.38 * upper * step(0.42, 0.10, np.abs(above - 0.50)) * step(0.008, 0.03, d) * step(0.070, 0.055, d))  # pale edge of the lip
        colour = mix(colour, (22, 20, 21), 0.9 * step(0.26, 0.10, above) * upper)
        # a fold runs on from the corner of the mouth, and a faint one marks the neck
        fold, _ = paintkit.polyline_distance(d * LENGTH, y * LENGTH, np.array([(0.070, 0.0925), (0.076, 0.0935), (0.081, 0.0915)]) * LENGTH)
        colour = mix(colour, (24, 22, 23), 0.7 * step(0.24, 0.08, fold) * (k > 3))
        ex, ey = (d - EYE_AT[0]) * LENGTH, (y - EYE_AT[1]) * LENGTH
        colour = mix(colour, (112, 106, 103), 0.55 * step(0.30, 0.08, np.abs(np.hypot(ex * 0.75, ey) - 0.72)) * (d < 0.12))
        neck = np.abs(d - (0.137 - 0.020 * (t - 0.4))) * LENGTH
        colour = colour * (1 - 0.13 * step(1.3, 0.2, neck) * step(0.12, 0.25, t) * step(0.85, 0.65, t))[..., None]
        # the blowhole, a crescent with its horns forward
        hole = np.abs((d - BLOW_AT) * LENGTH + 0.42 * x * x)
        near = (t < 0.14) & (np.abs(d - BLOW_AT) < 0.022)
        colour = mix(colour, (104, 99, 97), 0.7 * near * step(0.62, 0.32, hole) * step(1.15, 0.9, np.abs(x)))
        colour = mix(colour, (10, 9, 10), near * step(0.26, 0.14, hole) * step(0.95, 0.78, np.abs(x)))
    # shadow where the flipper joins
    fd, fy = FLIPPER_AT
    return colour * (1 - 0.30 * step(1.3, 0.6, np.hypot((d - fd) / 0.024, (y - fy) / 0.012)) * (k > 4))[..., None]


def paint_eye(attrs):
    """A small dark eye between dark lids."""
    a, b = attrs[..., 0], attrs[..., 1]
    colour = np.broadcast_to(np.array((56, 52, 52), float), (*a.shape, 3)).copy()
    opening = np.hypot(a / 0.70, b / 0.58)
    colour = mix(colour, (104, 97, 94), 0.8 * step(1.45, 1.15, opening))
    colour = mix(colour, (52, 36, 30), step(1.05, 0.92, opening))
    colour = mix(colour, (10, 9, 11), step(0.66, 0.52, np.hypot(a / 0.62, b / 0.60)))
    return mix(colour, (214, 222, 228), 0.9 * (np.maximum(np.abs(a + 0.20), np.abs(b - 0.20) * 0.8) < 0.13))


def paint_jaw(attrs, male):
    """The skin goes on over the chin; its lip is pale, with a dark line where the jaws meet."""
    a, b, whole = (attrs[..., i] for i in range(3))
    across = b / np.maximum(whole, 0.1)
    d = JAW_AT[0] + a / LENGTH
    t = LIP_SHARE + (1 - LIP_SHARE) * across
    colour = mottled(d * LENGTH, t * np.interp(d, STATIONS, GIRTH), t, d, male)
    colour = mix(colour, (150, 146, 141), 0.38 * step(0.42, 0.10, np.abs(b - 0.50)) * step(0.4, 1.8, a) * step(4.7, 3.6, a))
    return mix(colour, (22, 20, 21), cover(0.16 - b))


def paint_floor(attrs):
    """Upper side of the lower jaw: dark lip, pink gum without teeth and a paler tongue."""
    a, b, whole = (attrs[..., i] for i in range(3))
    across = b / np.maximum(whole, 0.05)
    colour = mix(np.broadcast_to(np.array((198, 146, 146), float), (*a.shape, 3)), (164, 108, 112), step(0.45, 0.62, across))
    colour = mix(colour, (112, 66, 72), step(3.8, 5.8, a))
    colour = mix(colour, FACE, step(0.88, 0.94, across))
    return colour * (0.96 + 0.08 * noise(a * 0.7, b * 0.8, 89))[..., None]


def paint_blade(island, attrs, blade, male):
    """Flippers and flukes are pale within and have a broad dark rim."""
    p, q = attrs[..., 0], attrs[..., 1]
    a, b = p * LENGTH, q * LENGTH
    if island == "ridge":
        colour = np.broadcast_to(np.array(DARK, float), (*p.shape, 3))
        return colour * (0.92 + 0.30 * noise(a * 0.5, b * 1.1, 101))[..., None]
    edge, _ = paintkit.polyline_distance(a, b, blade.outline)
    rough = noise(a * 0.75, b * 0.75, 103) - 0.5
    if island == "flipper":
        rim = 0.62 + 1.5 * step(0.045, 0.085, p) + 0.9 * rough
        ground, low = (150, 147, 142) if male else (104, 99, 97), 0.42
    else:
        rim = np.interp(p, [0, 0.012, 0.03, 0.10, 0.135], [0.0, 0.1, 0.65, 1.0, 1.7]) + 1.2 * rough
        ground, low = ((196, 195, 190) if male else (150, 147, 143), 0.36) if island == "fluke" else ((214, 213, 208) if male else (190, 188, 183), 0.22)
    inner = np.broadcast_to(np.array(ground, float), (*p.shape, 3))
    # fine streaks fan out from the root, and spots as on the body
    way = np.arctan2(b + 0.90 * LENGTH, a + 1.0) if island != "flipper" else b * 0.25
    streak = noise(way * 9, a * 0.10, 105) - 0.5
    spots = spread(0.6 * noise(a * 0.7, b * 0.9, 107) + 0.4 * noise(a * 1.5, b * 1.7, 109))
    inner = mix(inner, BROWN, 0.75 * step(-0.08, 0.08, low * (0.55 if male else 1.0) - spots)) * (1 + 0.20 * streak)[..., None]
    dark = np.multiply(np.broadcast_to(np.array(DARK, float), (*p.shape, 3)), (1 + 0.20 * (noise(a * 0.3, b * 0.3, 111) - 0.5))[..., None])
    return mix(dark, inner, step(-0.12, 0.22, edge - rim))


def paint_tusk(attrs):
    """Ivory with furrows that wind to the left, brown from algae towards the root and polished at the tip."""
    s, angle = attrs[..., 0], attrs[..., 1]
    colour = paintkit.ramp(s, [0, 5, 14, 24, 28, 32], [(150, 128, 98), (170, 148, 115), (201, 183, 150), (224, 211, 183), (243, 237, 222), (250, 247, 238)])
    # Three furrows side by side, each once round the tusk in 4 units. The angle that stays the same along a furrow grows with s.
    furrow = np.abs(((3 * (angle / (2 * np.pi) - s / 4.0)) % 1.0) - 0.5) * 2
    colour = mix(colour, np.multiply(colour, 0.62), step(0.42, 0.72, furrow) * np.interp(s, [27, 30.5], [1, 0.0]))
    colour = mix(colour, np.minimum(np.multiply(colour, 1.10), 252), step(0.35, 0.05, furrow))
    return colour * (0.95 + 0.10 * noise(s * 1.3, angle * 1.5, 121))[..., None]


def paint(faces, male):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    present = {face.island for face in faces}

    def show(island, painter):
        if island not in present:
            return
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        colour[box][mask[box]] = painter(attrs[box])[mask[box]]
        alpha[mask] = True
    show("skin", lambda attrs: paint_skin(attrs, male))
    show("eye", paint_eye)
    show("jaw", lambda attrs: paint_jaw(attrs, male))
    show("floor", paint_floor)
    fluke = HIS_FLUKE if male else HER_FLUKE
    for island, blade in (("ridge", RIDGE_BLADE), ("flipper", FLIPPER), ("fluke", fluke), ("fluke_under", fluke)):
        show(island, lambda attrs, i=island, s=blade: paint_blade(i, attrs, s, male))
    show("tusk", paint_tusk)
    for name, plain in (("mouth", (160, 104, 108)), ("black", FACE), ("wall", (142, 84, 90)), ("lip", np.multiply(FACE, 0.8))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["wall"]  # its outer edge shows beside the closed jaw
    colour[py:py + PATCH, px + PATCH - 4:px + PATCH] = (74, 70, 69)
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
    his_far = sum(len(whale.male.get(name, whale.far.get(name, bone.mesh)).faces) for name, bone in whale.bones.items())
    print(f"{len(hers)} faces, {whale.far_faces()} from afar, male {len(his)}, {his_far} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", whale.json(bounds=(8, 4, 1.0)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for file, faces, male_ in ((NAME, hers, False), (f"{NAME}_male", his, True)):
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(faces) if args.layout else paint(faces, male_)))
        check_layout(faces)
