"""Amazon river dolphin, boto (Inia geoffrensis): model, textures and animations; grown males are pink.

    python tools/species/amazon_river_dolphin.py            writes the asset files
    python tools/species/amazon_river_dolphin.py --layout   writes textures that show the layout instead

An animal of 205 cm at real size: 16 units to the block, so 32.8 units from the tip of the beak to the notch of the flukes.
Proportions are shares of that length, `d` behind the tip of the beak and `y` above the ground. The outline follows a
drawing and a museum model seen from the side, the head photographs of animals that lift it out of the water, breadth,
flippers and flukes animals seen from above.

The melon rises steeply over the foot of the beak, so the rings of the skin there are not flat but lean with the forehead.
The neck bends: the head is a bone of its own. The back carries a long low keel instead of a dorsal fin. Both sides of the
animal have texels of their own, so that blotches and scars are not mirrored and the blowhole can lie left of the middle.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, step

NAME = "amazon_river_dolphin"
WIDTH, HEIGHT = 512, 512
DENSITY = 15.5  # texels per unit
EYE_DENSITY, TOOTH_DENSITY = 20, 20
LENGTH = 32.8
NECK, REAR_JOINT, TAIL_JOINT, FLUKE_JOINT = JOINTS = (0.258, 0.560, 0.735, 0.870)
AXIS = 0.1045  # height of the flukes
GAPE = 20

# Points of a half ring: 0 on the back, LIP at the upper lip, the last one on the belly.
POINTS, ANCHOR, LIP = 10, 4, 6
HEAD_SHARES = [0, 0.035, 0.125, 0.250, 0.370, 0.480, 0.580, 0.770, 0.930, 1]  # depth of the points, from back to belly
BODY_SHARES = [0, 0.030, 0.115, 0.250, 0.420, 0.600, 0.760, 0.890, 0.970, 1]

# The upper beak: place, top, lip, half width. It needs fewer corners than the trunk, so some points of its rings fall together.
BEAK = [(0.0035, 0.1080, 0.0985, 0.0085), (0.0140, 0.1120, 0.0985, 0.0122), (0.0450, 0.1145, 0.1012, 0.0115), (0.0900, 0.1180, 0.1030, 0.0134)]
# The forehead, ring by ring from its middle to the lip: half width, height, place.
MELON = [
    [(0, .1225, .1300), (.0085, .1218, .1300), (.0150, .1195, .1295), (.0188, .1160, .1290), (.0205, .1115, .1285), (.0212, .1070, .1285), (.0212, .1025, .1285)],
    [(0, .1445, .1358), (.0130, .1427, .1366), (.0225, .1355, .1392), (.0272, .1270, .1415), (.0282, .1188, .1435), (.0288, .1105, .1445), (.0288, .1020, .1445)],
    [(0, .1625, .1455), (.0165, .1602, .1463), (.0305, .1515, .1487), (.0375, .1380, .1520), (.0395, .1258, .1545), (.0398, .1135, .1555), (.0395, .1020, .1555)],
    [(0, .1735, .1640), (.0190, .1712, .1645), (.0358, .1615, .1660), (.0452, .1450, .1685), (.0490, .1310, .1700), (.0494, .1165, .1700), (.0482, .1026, .1700)]]
# Behind the corner of the mouth: height of back and underside, half width.
OUTLINE = [
    (0.1870, 0.1758, 0.0560, 0.0555), (0.2180, 0.1735, 0.0445, 0.0628), (0.2580, 0.1672, 0.0390, 0.0615),
    (0.3000, 0.1790, 0.0225, 0.0745), (0.3600, 0.1935, 0.0110, 0.0862), (0.4550, 0.2075, 0.0066, 0.0908),
    (0.5600, 0.2085, 0.0100, 0.0835), (0.6120, 0.2045, 0.0155, 0.0760), (0.6560, 0.1980, 0.0230, 0.0680), (0.6920, 0.1885, 0.0310, 0.0598),
    (0.7350, 0.1740, 0.0420, 0.0490), (0.8000, 0.1530, 0.0592, 0.0340), (0.8700, 0.1330, 0.0765, 0.0195),
    (0.9550, 0.1110, 0.0980, 0.0050)]
KEEL = [(0.40, 0.0), (0.50, 0.0050), (0.56, 0.0115), (0.612, 0.0178), (0.656, 0.0215), (0.692, 0.0085), (0.735, 0.0)]  # rises above the back
CORNER = len(BEAK) + len(MELON)  # ring at the corner of the mouth
CORNER_AT = (OUTLINE[0][0], 0.1055)
CHIN = [(0.0, 0.0915), (0.0035, 0.0895), (0.014, 0.0868), (0.045, 0.0868), (0.090, 0.0852), (0.128, 0.0790), (0.155, 0.0690), (0.187, 0.0560), (0.208, 0.0490)]
FACE = [(0.1040, 0.0), (0.0985, 0.0002), (0.0935, 0.0)]  # tip of the beak in the middle: above, between and below the lips

EYE_AT, EYE = (0.2045, 0.1235), (0.30, 0.23)  # place; half axes with the lids, in units
FLIPPER_AT = (0.300, 0.0800)
BLOW_AT = (0.2150, -0.18)  # place; to the left of the middle, in units
JAW_AT = [0.0035, 0.0140, 0.0450, 0.0900, 0.1285, 0.1445, 0.1555, 0.1870, 0.2050]
TEETH_AT, TEETH = (0.0120, 0.0450, 0.0900, 0.1285, 0.1580), 25  # where the strips of teeth bend; teeth in a row

LAYOUT = {"skin": (3, 3), "skin_left": (3, 168), "flipper": (3, 336), "flipper_under": (114, 336), "fluke": (225, 336), "fluke_under": (300, 336),
          "jaw": (376, 336), "floor": (376, 384), "palate": (376, 418), "jaw_left": (376, 452), "teeth": (3, 412), "eye": (120, 412), "face": (145, 412), "wall": (165, 412)}
PATCH = 10  # side of the plain patch


def z(d):
    return (d - 0.5) * LENGTH


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


outline = Profile(("top", "bot", "w"), OUTLINE)


def section(d):
    """Half ring across the body behind the corner of the mouth, in units."""
    top, bot, w = (float(outline(name, d)) for name in ("top", "bot", "w"))
    shares = np.array(HEAD_SHARES) + (np.array(BODY_SHARES) - HEAD_SHARES) * step(OUTLINE[0][0], 0.300, d)
    x, y = np.sqrt(np.clip(1 - (2 * shares - 1) ** 2, 0, 1)) ** 0.92 * w, top - shares * (top - bot)
    if d == CORNER_AT[0]:  # the lip lies on the line of the mouth
        lip = CORNER_AT[1]
        y = np.where(shares <= shares[LIP], top - shares / shares[LIP] * (top - lip), lip - (shares - shares[LIP]) / (1 - shares[LIP]) * (lip - bot))
    # fat cheeks, below the eyes
    x *= 1 + 0.07 * np.exp(-((d - 0.212) / 0.018) ** 2) * np.exp(-((y - 0.090) / 0.022) ** 2)
    keel = float(np.interp(d, *np.array(KEEL).T))
    y[0] += keel
    y[1] += 0.42 * keel
    x[1] *= 1 - 14 * keel
    return np.stack([x, y, np.full(POINTS, d - 0.5)], axis=1) * LENGTH


def head_section(i):
    """As far as the lip; then it goes on as the palate."""
    if i < len(BEAK):
        d, top, lip, w = BEAK[i]
        shoulder, side = (0.62 * w, top - 0.10 * (top - lip), d), (0.97 * w, top - 0.48 * (top - lip), d)
        ring = np.array([(0, top, d), shoulder, shoulder, side, side, (w, lip, d), (w, lip, d)])
    else:
        ring = np.array(MELON[i - len(BEAK)], float)
    (x, y, d), top = ring[LIP], ring[0, 1]
    inner = (0.80 * x, y + 0.05 * (top - y) * (i > 0), d)
    return (np.concatenate([ring, [inner, inner, (0, y + 0.16 * (top - y) * (i > 0), d)]]) - (0, 0, 0.5)) * LENGTH


RINGS = [head_section(i) for i in range(CORNER)] + [section(row[0]) for row in OUTLINE]
STATIONS = np.array([ring[LIP, 2] / LENGTH + 0.5 for ring in RINGS])
RING_JOINTS = [int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS]
# On the steep forehead the skin runs upwards more than backwards; there the texture advances with that way.
ALONG = np.array(STATIONS) * LENGTH
for n in range(CORNER, -1, -1):
    ALONG[n] = ALONG[n + 1] - np.linalg.norm(RINGS[n + 1] - RINGS[n], axis=1)[:LIP].mean()
LOFT = Loft(RINGS, DENSITY, anchor=ANCHOR)
for n, flat_ in enumerate(LOFT.flat):
    flat_[:, 0] = ALONG[n] * DENSITY
# the palate has a place of its own, so it takes no room here
SHIFT = np.array(LAYOUT["skin"]) - np.concatenate([f if n >= CORNER else f[:LIP + 1] for n, f in enumerate(LOFT.flat)]).min(axis=0)
LOFT.flat = [flat_ + SHIFT for flat_ in LOFT.flat]
LEFT = np.subtract(LAYOUT["skin_left"], LAYOUT["skin"])

# The painter counts the way round the head as if the lower jaw belonged to it.
LIP_SHARE = float(Loft.share(RINGS[CORNER])[LIP])
for n in range(CORNER):
    LOFT.girth[n] = LOFT.girth[n] / LOFT.girth[n][LIP] * LIP_SHARE

LIPS = np.array([ring[LIP] for ring in RINGS[:CORNER + 1]]) / LENGTH + (0, 0, 0.5)  # half width, height, place
LIPS = np.concatenate([LIPS, [[outline("w", JAW_AT[-1]) * 0.88, CORNER_AT[1] + 0.001, JAW_AT[-1]]]])


def lip(d):
    """Half width and height of the lip."""
    return float(np.interp(d, LIPS[:, 2], LIPS[:, 0])), float(np.interp(d, LIPS[:, 2], LIPS[:, 1]))


def beside(d, y):
    """Point of the right flank at a height."""
    n = float(np.interp(d, STATIONS, np.arange(len(STATIONS))))
    i = min(int(n), len(RINGS) - 2)
    ring = RINGS[i] * (1 - n + i) + RINGS[i + 1] * (n - i)
    k = float(np.interp(-y * LENGTH, -ring[:, 1], range(POINTS)))
    return np.array([np.interp(k, range(POINTS), ring[:, 0]), y * LENGTH, z(d)])


def patch(name, count):
    x, y = np.array(LAYOUT[name]) + 2
    return [(x, y), (x + PATCH - 4, y), (x + PATCH - 4, y + PATCH - 4), (x, y + PATCH - 4)][:count]


# ---------------------------------------------------------------------------------------------
# Flippers and flukes: lens-shaped bodies with two sides that meet at the outline.

class Blade:
    """Points are (p, q, half thickness) in shares of the length. `curl` lifts what lies further out than `flat`."""

    def __init__(self, points, faces, far, around, hind, curl=0.0, flat=0.0):
        self.points = {name: np.array((*point, 0.0)[:3]) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline, self.hind = ([self.points[name][:2] for name in names.split()] for names in (around, hind))
        self.curl, self.flat = curl, flat * LENGTH
        every = np.array(list(self.points.values()))[:, :2]
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def add_to(self, mesh, frame, island, side, mirror=False, borrowed=False, far=False):
        origin, p_axis, q_axis, normal = frame
        flip = np.array([-1.0 if mirror else 1.0, 1, 1])
        for names in self.far_faces if far else self.faces:
            points, uvs = [], []
            for name in names:
                p, q, thick = self.points[name]
                lift = self.curl * max(0.0, p - self.flat) ** 2 / LENGTH
                points.append((origin + p * p_axis + q * q_axis + (lift + side * (0.0008 * LENGTH if far else thick)) * normal) * flip)
                uvs.append(np.asarray(LAYOUT[island]) + DENSITY * np.array((p - self.low[0], self.high[1] - q)))
            mesh.add(points, uvs, outward=normal * side * flip, island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names], mirrored=mirror or borrowed)


# A very broad paddle with a curved front edge and a blunt tip that points backwards; p runs outwards, q forwards.
FLIPPER = Blade({"B0": (-0.024, 0.0130, 0.0060), "B1": (-0.018, 0.0000, 0.0125), "B2": (-0.018, -0.0260, 0.0040),
                 "E1": (0.016, 0.0270), "E2": (0.062, 0.0430), "E3": (0.105, 0.0400), "E4": (0.146, 0.0220), "E5": (0.176, -0.0050), "E6": (0.186, -0.0290),
                 "E7": (0.168, -0.0450), "E8": (0.112, -0.0500), "E9": (0.058, -0.0450), "E10": (0.018, -0.0330),
                 "M1": (0.024, 0.0020, 0.0110), "M2": (0.074, 0.0000, 0.0085), "M3": (0.128, -0.0100, 0.0050)},
                ["B0 E1 M1 B1", "E1 E2 M2 M1", "E2 E3 M3 M2", "E3 E4 E5 M3", "M3 E5 E6 E7", "M2 M3 E7 E8", "M1 M2 E8 E9", "B1 M1 E10 B2", "M1 E9 E10"],
                ["B0 E2 E9 B2", "E2 E4 E7 E9", "E4 E5 E6 E7"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 B2", "E6 E7 E8 E9 E10", curl=1.6, flat=0.07)

# For the flukes p runs outwards and q is d with the sign turned.
FLUKE = Blade({"R": (0.0, -0.8850, 0.0075), "C0": (0.0, -0.9450, 0.0100), "N": (0.0, -1.0000, 0.0010), "L0": (0.0100, -0.9000),
               "L1": (0.0400, -0.9120), "L2": (0.0820, -0.9330), "L3": (0.1150, -0.9580), "T0": (0.1360, -0.9860), "T1": (0.1340, -0.9990),
               "T2": (0.1060, -1.0060), "T3": (0.0680, -1.0080), "T4": (0.0300, -1.0170), "T5": (0.0070, -1.0140),
               "C1": (0.0390, -0.9580, 0.0075), "C2": (0.0820, -0.9730, 0.0045)},
              ["R L0 L1 C1", "R C1 C0", "L1 L2 C2 C1", "L2 L3 T0 C2", "C2 T0 T1 T2", "C1 C2 T2 T3", "C0 C1 T3 T4", "C0 T4 T5 N"],
              ["R L2 T3 N", "L2 T0 T1 T3", "R L1 L2"], "L0 L1 L2 L3 T0 T1 T2 T3 T4 T5 N", "T1 T2 T3 T4 T5 N")
FLUKE_FRAME = (np.array([0, AXIS * LENGTH, z(0)]), np.array([1.0, 0, 0]), np.array([0, 0, -1.0]), np.array([0, 1.0, 0]))


def flipper_frame(droop, sweep, tilt):
    """Held out from the flank, drooping and swept back, the front edge tilted up."""
    droop, sweep, tilt = np.radians((droop, sweep, tilt))
    out = np.array([np.cos(droop), -np.sin(droop), 0])
    ahead = np.array([0, np.sin(tilt), -np.cos(tilt)])
    ahead = unit(ahead - out * np.dot(out, ahead))
    out, ahead = np.cos(sweep) * out - np.sin(sweep) * ahead, np.cos(sweep) * ahead + np.sin(sweep) * out
    normal = np.cross(ahead, out)
    return beside(*FLIPPER_AT), out, ahead, normal if normal[1] > 0 else -normal


FLIPPER_FRAME = flipper_frame(33, 47, 5)


# ---------------------------------------------------------------------------------------------
# Head

def eye_place():
    d, y = EYE_AT
    spot = beside(d, y)
    along, up = unit(beside(d + 0.006, y) - spot), unit(beside(d, y + 0.006) - spot)
    normal = unit(np.cross(up, along))
    normal = normal if normal[0] > 0 else -normal
    corner = np.array(LAYOUT["eye"]) + np.array(EYE) * EYE_DENSITY + 1

    def place(share, angle, height):
        a, b = EYE[0] * share * np.cos(angle), EYE[1] * share * np.sin(angle)
        return spot + a * along + b * up + (0.11 * height - 0.05) * normal, corner + EYE_DENSITY * np.array([a, -b]), (a / EYE[0], b / EYE[1])
    return place, normal


def add_eye(mesh, count=6):
    """A low mound on each side; the eye itself is very small."""
    place, normal = eye_place()
    angles = 2 * np.pi * np.arange(count) / count
    outer, top = [place(1.0, a, 0) for a in angles], [place(0.58, a, 1) for a in angles]
    faces = [[outer[j], outer[(j + 1) % count], top[(j + 1) % count], top[j]] for j in range(count)]
    faces += [[top[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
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
        (wide, top), bot = lip(d), float(np.interp(d, *np.array(CHIN).T)) + (0.004 if behind else 0)
        high = top - bot
        x, y = round_ * wide * (0.94 if behind else 1.0), top - (shares - shares[0]) / (1 - shares[0]) * high
        rings.append(np.array([(0, top - (0.12 if d > 0.01 else 0.02) * high, 0), (0.80 * x[0], top - 0.03 * high, 0), *((x[k], y[k], 0) for k in range(4))]) * LENGTH + (0, 0, z(d)))
    return rings


def strip(mesh, rings, first, last, island, outward=None, left=None):
    """Skins the points `first` to `last` of the rings; the texture counts the way along and across from the first of them.
    Both sides show the same texels, unless the left one has an island of its own."""
    start, (px, py) = rings[0][0, 2], LAYOUT[island]
    for a, b in zip(rings, rings[1:]):
        inside = (0, (a[:, 1].mean() + b[:, 1].mean()) / 2, (a[0, 2] + b[0, 2]) / 2)
        for k in range(first, last):
            points, uvs, attrs = [], [], []
            for ring, m in ((a, k), (b, k), (b, k + 1), (a, k + 1)):
                way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ring[first:last + 1], axis=0), axis=1))])
                points.append(ring[m])
                uvs.append((px + (ring[0, 2] - start) * DENSITY, py + way[m - first] * DENSITY))
                attrs.append((ring[m, 2] / LENGTH + 0.5, way[m - first], way[-1], *ring[m, :2]))
            for side in (1, -1):
                own = left and side < 0
                mesh.add([p * (side, 1, 1) for p in points], [np.add(uv, np.subtract(LAYOUT[left], LAYOUT[island])) for uv in uvs] if own else uvs,
                         outward=outward, inside=None if outward else inside, island=left if own else island,
                         attrs=[(*at[:3], at[3] * side, at[4]) for at in attrs], mirrored=side < 0 and not left)


def face_on(mesh, points, side, outward=(0, 0, -1), borrowed=False):
    """A face of the tip of the beak, whose texture is seen from ahead. Both sides show the same texels."""
    px, py = LAYOUT["face"]
    uvs = [(px + 1 + p[0] * DENSITY, py + 1 + (0.112 * LENGTH - p[1]) * DENSITY) for p in points]
    mesh.add([p * (side, 1, 1) for p in points], uvs, outward=outward, island="face", attrs=[(p[0], p[1] / LENGTH) for p in points], mirrored=side < 0 or borrowed)


def add_teeth(head, jaw):
    """A strip in each jaw, from which the texture cuts the small teeth."""
    px, py = np.array(LAYOUT["teeth"]) + 1
    for mesh, way in ((head, -1), (jaw, 1)):
        for a, b in zip(TEETH_AT, TEETH_AT[1:]):
            corners = []
            for d, out in ((a, 0), (b, 0), (b, 1), (a, 1)):
                (wide, high), across = lip(d), 0.25 * out
                foot = np.array([wide * (0.86 if way > 0 else 0.80), high - way * 0.0010, d - 0.5]) * LENGTH
                along = (d - TEETH_AT[0]) * LENGTH
                corners.append((foot + (0, way * across, 0), (px + along * TOOTH_DENSITY, py + across * TOOTH_DENSITY), (along, across)))
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p, _, _ in corners], [uv for _, uv, _ in corners], outward=(side, 0, 0), island="teeth",
                         attrs=[at for _, _, at in corners], mirrored=side < 0 or way > 0)


# ---------------------------------------------------------------------------------------------

def add_skin(mesh, segments, sectors=range(POINTS - 1)):
    """The skin of both sides, each with texels of its own."""
    for i, _, side, points, flat, attrs in LOFT.quads(segments, sectors):
        inside = (0, LOFT.rings[i][[0, LIP if i < CORNER else -1], 1].mean(), np.mean([p[2] for p in points]) + (0.03 * LENGTH if len(BEAK) - 1 <= i < CORNER else 0))
        mesh.add(points, [uv + LEFT for uv in flat] if side < 0 else flat, inside=inside, island="skin_left" if side < 0 else "skin",
                 attrs=[(a[0] * side, *a[1:]) for a in attrs])


def add_sleeve(mesh, n, reach):
    """Goes on from ring `n` into the neighbouring part, moves with this one and fills the gap that opens when the joint bends."""
    ring = LOFT.rings[n]
    centre = np.array([0, ring[[1, -1], 1].mean(), ring[0, 2]])
    kept = range(POINTS) if n < RING_JOINTS[3] else (0, 1, 3, 5, 7, 9)
    for a, b in zip(kept, kept[1:]):
        for side in (1, -1):
            points = [(centre + (ring[k] - centre) * (wide, wide, 1) + (0, 0, way)) * (side, 1, 1) for k, wide, way in ((a, 1, 0), (b, 1, 0), (b, 0.90, reach), (a, 0.90, reach))]
            uvs = [LOFT.flat[n][k] - (DENSITY * way, 0) for k, way in ((a, 0), (b, 0), (b, reach), (a, reach))]  # shows the skin it goes on from
            mesh.add(points, uvs, inside=centre, island="skin", mirrored=True)


def thin_far_jaw(mesh):
    """`Model.add_far` gives the closed lower jaw the outline of a fish; this makes it as slender as the beak is."""
    lips = np.array([ring[LIP] for ring in RINGS[:CORNER + 1]])
    whole = lips[-1, 1] - RINGS[CORNER][-1, 1]
    for face in mesh.faces:
        for n, (x, y, along) in enumerate(face.points):
            high = float(np.interp(along, lips[:, 2], lips[:, 1]))
            if along < lips[-1, 2] - 1e-6 and y < high - 1e-6:
                deep = (0.4 + 0.6 * (along - lips[0, 2]) / (lips[-1, 2] - lips[0, 2])) * whole
                chin = float(np.interp(along / LENGTH + 0.5, *np.array(CHIN).T)) * LENGTH
                face.points[n] = (x, high - (high - y) / deep * (high - chin), along)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(outline("top", d) + outline("bot", d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.42)[1], 0))
    body = model.bone("body", "root", middle_of(0.40))
    head = model.bone("head", "body", middle_of(NECK + 0.012))
    jaw = model.bone("jaw", "head", (0, CORNER_AT[1] * LENGTH, z(CORNER_AT[0])))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"flipper_{side}", "body", beside(*FLIPPER_AT) * (sign, 1, 1))
    behind = [model.bone(name, parent, middle_of(d)) for name, parent, d in zip(("rear", "tail", "flukes"), ("body", "rear", "tail"), JOINTS[1:])]

    neck, *joints = [*RING_JOINTS, len(RINGS) - 1]
    add_skin(head, range(CORNER), range(LIP))
    add_skin(head, range(CORNER, neck))
    add_skin(body, range(neck, joints[0]))
    add_sleeve(head, neck, 0.045 * LENGTH)
    for mesh, first, last in zip(behind, joints, joints[1:]):
        add_skin(mesh, range(first, last))
        add_sleeve(mesh, first, -0.28 * (RINGS[first][1, 1] - RINGS[first][-1, 1]))

    # the mouth: palate, its back wall, the lower jaw, the teeth
    strip(head, [ring[[LIP, LIP + 1, LIP + 3]] for ring in RINGS[:CORNER]], 0, 2, "palate", outward=(0, -1, 0))
    front, back = RINGS[CORNER - 1], RINGS[CORNER]
    # it ends above the skin of the throat, or it would show under the chin when the mouth is open
    deep, foot = back[LIP + 1] * (0.9, 1, 1) + (0, 0.004 * LENGTH, 0), back[LIP + 3] + (0, 0.018 * LENGTH, 0)
    for side in (1, -1):
        for points in ((front[LIP], back[LIP], front[LIP + 1]), (front[LIP + 1], back[LIP], deep, front[LIP + 3]), (front[LIP + 3], deep, foot)):
            head.add([p * (side, 1, 1) for p in points], patch("wall", len(points)), outward=(0, -1, -0.3), island="wall", mirrored=side < 0)
    rings = jaw_rings()
    strip(jaw, rings, 0, 2, "floor", outward=(0, 1, 0))
    strip(jaw, rings, 2, 5, "jaw", left="jaw_left")
    add_teeth(head, jaw)
    ring, chin, middle = RINGS[0], rings[0], [np.array([0, y * LENGTH, z(d)]) for y, d in FACE]
    for side in (1, -1):
        for points in ((middle[0], ring[0], ring[1]), (middle[0], ring[1], ring[3]), (middle[0], ring[3], ring[LIP], middle[1])):
            face_on(head, points, side)
        for points in ((middle[1], chin[2], chin[3], middle[2]), (middle[2], chin[3], chin[4], chin[5])):
            face_on(jaw, points, side)
    add_eye(head)

    for mirror in (False, True):
        for under, side in (("", 1), ("_under", -1)):
            FLUKE.add_to(behind[2], FLUKE_FRAME, f"fluke{under}", side, mirror=mirror)
            FLIPPER.add_to(model.mesh("flipper_left" if mirror else "flipper_right"), FLIPPER_FRAME, f"flipper{under}", side, mirror=mirror)

    eye, _ = eye_place()
    model.add_far(LOFT, np.zeros(2), {"head": (0, neck), "body": (neck, joints[0]), "rear": (joints[0], joints[1]), "tail": (joints[1], joints[2]), "flukes": (joints[2], joints[3])},
                  mouth=CORNER, lip=LIP, eye=[eye(1.0, a, 0.6)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw", "flipper_left", "flipper_right"), tolerance=0.0075)
    thin_far_jaw(model.far["head"])
    for mirror in (False, True):
        FLUKE.add_to(model.far["flukes"], FLUKE_FRAME, "fluke", 1, mirror=mirror, borrowed=True, far=True)
        FLIPPER.add_to(model.far["flipper_left" if mirror else "flipper_right"], FLIPPER_FRAME, "flipper", 1, mirror=mirror, borrowed=True, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the animal, as paintkit.bake reports it. `t` is the share of the
# way round the body from the middle of the back to the middle of the belly.
# Females are grey above and pinkish below. Males lose the grey with age, by abrasion: pink skin with grey remains on the
# back, the keel and the head, which break up into freckles at their edges, and many scars from fights with other males.

FEMALE = dict(back=(137, 137, 147), flank=(168, 163, 170), low=(214, 184, 184), belly=(238, 202, 197), fold=(110, 101, 110), blush=(224, 170, 168), beak=(186, 170, 174),
              grey=(126, 125, 134), remains=0.0, scars=0.35, scar=(204, 200, 204), warmth=0.17, lid=(146, 139, 146))
MALE = dict(back=(206, 146, 151), flank=(227, 163, 165), low=(238, 182, 179), belly=(246, 202, 196), fold=(172, 104, 112), blush=(224, 136, 140), beak=(234, 178, 176),
            grey=(140, 128, 137), remains=1.0, scars=1.0, scar=(244, 212, 207), warmth=0.45, lid=(204, 144, 148))
GUM, TOOTH = (226, 146, 146), (92, 68, 52)


def noise3(x, y, z_, size, seed):
    """Smooth noise 0..1 in space, with features about `size` units wide: it has no seam where the two sides meet."""
    x, y, z_ = (np.asarray(v, float) / size for v in (x, y, z_))
    # turned, so that its cells do not line up with the animal
    x, y, z_ = 0.64 * x - 0.48 * y + 0.60 * z_ + 50, 0.60 * x + 0.80 * y + 50, -0.48 * x + 0.36 * y + 0.80 * z_ + 50
    ix, iy, iz = np.floor(x), np.floor(y), np.floor(z_)
    fx, fy, fz = (f * f * (3 - 2 * f) for f in (x - ix, y - iy, z_ - iz))
    total = 0
    for cx in (0, 1):
        for cy in (0, 1):
            for cz in (0, 1):
                weight = (fx if cx else 1 - fx) * (fy if cy else 1 - fy) * (fz if cz else 1 - fz)
                total = total + weight * cell_random(ix + cx, iy + cy, seed + 101 * (iz + cz).astype(np.int64))
    return total


def tint(look, x, y, along, t):
    """The skin with its soft clouds; `x`, `y` and `along` in units."""
    cloud = noise3(x, y, along, 3.2, 11) - 0.5
    t = np.clip(t + 0.16 * cloud + 0.07 * (noise3(x, y, along, 1.1, 12) - 0.5), 0, 1)
    colour = paintkit.ramp(t, [0.08, 0.36, 0.60, 0.90], [look["back"], look["flank"], look["low"], look["belly"]])
    colour = mix(colour, look["blush"], look["warmth"] * step(0.50, 0.80, noise3(x, y, along, 2.0, 13)) * step(0.10, 0.45, t))
    return colour * (1 + 0.090 * (noise3(x, y, along, 1.4, 14) - 0.5) + 0.050 * (noise3(x, y, along, 0.34, 15) - 0.5))[..., None]


def remains(colour, look, x, y, along, amount):
    """Grey skin that is left where `amount` is high, in patches that dissolve into freckles."""
    patchy = amount + 0.62 * (noise3(x, y, along, 2.4, 21) - 0.5) + 0.42 * (noise3(x, y, along, 0.8, 22) - 0.5) + 0.22 * (noise3(x, y, along, 0.33, 24) - 0.5)
    freckles = noise3(x, y, along, 0.22, 23)
    cover = 0.30 * step(0.16, 0.50, patchy) + 0.48 * step(0.46, 0.68, patchy) + 0.30 * step(0.30, 0.50, patchy) * step(0.52, 0.66, freckles) * step(0.68, 0.46, patchy)
    return mix(colour, look["grey"], look["remains"] * cover)


GIRTH = np.array([np.hypot(*np.diff(ring[:LIP + 1 if n < CORNER else None, :2], axis=0).T).sum() / (LIP_SHARE if n < CORNER else 1) for n, ring in enumerate(RINGS)])

# Folds of skin as lines of (d, t), with their strength: round the neck, behind the flippers, along the belly.
FOLDS = [([(0.250, 0.99), (0.252, 0.82), (0.258, 0.64), (0.256, 0.42), (0.250, 0.26)], 0.80), ([(0.274, 0.97), (0.278, 0.80), (0.284, 0.66)], 0.60),
         ([(0.232, 0.96), (0.232, 0.82), (0.226, 0.70)], 0.50), ([(0.345, 0.700), (0.390, 0.720), (0.450, 0.735), (0.520, 0.725)], 0.42),
         ([(0.400, 0.860), (0.480, 0.855), (0.560, 0.870), (0.620, 0.860)], 0.38), ([(0.262, 0.30), (0.270, 0.16), (0.271, 0.02)], 0.35)]


def rakes(count, seed, low, high):
    """Scars: bundles of parallel lines of (d, way round in units, signed by side), as teeth leave them, and single ones."""
    lines = []
    for n in range(count):
        d, s, lean, long_, many = (float(cell_random(n, k, seed)) for k in range(5))
        d, s = low + (high - low) * d, (s - 0.5) * 11.0
        angle, long_, many = (lean - 0.5) * 2.4, 0.8 + 1.8 * long_, 1 + int(many * 3.4)
        for m in range(many):
            ahead, across = d * LENGTH + 0.10 * m, s + 0.42 * m
            lines.append([(ahead, across), (ahead + 0.5 * long_ * np.cos(angle), across + 0.5 * long_ * np.sin(angle) + 0.08), (ahead + long_ * np.cos(angle), across + long_ * np.sin(angle))])
    return lines


SCARS = {"few": rakes(9, 5, 0.26, 0.78), "many": rakes(24, 9, 0.27, 0.84)}


def smooth(points, times=2):
    """Rounds the corners of a line."""
    points = np.asarray(points, float)
    for _ in range(times):
        between = np.stack([0.75 * points[:-1] + 0.25 * points[1:], 0.25 * points[:-1] + 0.75 * points[1:]], axis=1).reshape(-1, 2)
        points = np.concatenate([points[:1], between, points[-1:]])
    return points


def paint_skin(attrs, look):
    x, y, along, k, _, t = (attrs[..., i] for i in range(6))
    d, up = along / LENGTH + 0.5, y / LENGTH
    girth = np.interp(d, STATIONS, GIRTH)
    a, b = d * LENGTH, t * girth
    colour = tint(look, x, y, along, t)
    beak = step(0.150, 0.110, d)
    colour = mix(colour, look["beak"], 0.60 * beak)

    # where the grey stays longest: the keel and the back, the top of the head and of the beak
    crest = np.interp(d, [0, 0.10, 0.17, 0.26, 0.36, 0.50, 0.66, 0.76, 1.0], [0.42, 0.40, 0.60, 0.56, 0.48, 0.58, 0.74, 0.50, 0.36])
    colour = remains(colour, look, x, y, along, crest - 0.62 * step(0.10, 0.52, t))
    # the edge of the keel is worn, and the skin beside its foot lies a little deeper
    keel = step(0.50, 0.58, d) * step(0.715, 0.675, d)
    colour = mix(colour, look["scar"], 0.30 * keel * step(0.30, 0.05, b))
    colour = mix(colour, look["fold"], 0.30 * keel * step(0.55, 0.05, np.abs(b - 1.35)))

    for points, strength in FOLDS:
        line = smooth(points)
        near = (d > line[:, 0].min() - 0.02) & (d < line[:, 0].max() + 0.02)
        if near.any():
            way = np.stack([line[:, 0] * LENGTH, line[:, 1] * np.interp(line[:, 0], STATIONS, GIRTH)], axis=1)
            distance, where = paintkit.polyline_distance(a, b, way)
            fade = np.sin(np.pi * np.clip(where, 0.04, 0.96)) ** 0.6
            colour = mix(colour, look["fold"], near * strength * 0.70 * fade * step(0.42, 0.04, distance))
    for points in SCARS["many" if look is MALE else "few"]:
        distance, where = paintkit.polyline_distance(a, b * np.where(x < 0, -1, 1), points)
        colour = mix(colour, look["scar"], 0.36 * step(0.14, 0.02, distance) * np.sin(np.pi * np.clip(where, 0.12, 0.88)))
    # navel and the slit in front of the stalk
    colour = mix(colour, look["fold"], 0.7 * step(0.32, 0.10, np.hypot((d - 0.475) * LENGTH * 0.6, x)) * (t > 0.9))
    colour = mix(colour, look["fold"], 0.8 * step(1.0, 0.6, np.hypot((d - 0.665) * LENGTH / 1.3, x / 0.14)) * (t > 0.9))
    # shadow where the flipper joins
    fd, fy = FLIPPER_AT
    colour = mix(colour, look["fold"], 0.50 * step(1.35, 0.5, np.hypot((d - fd - 0.004) / 0.030, (up - fy) / 0.016)) * (k > 4))

    if (d < 0.26).any():
        line = np.interp(d, LIPS[:, 2], LIPS[:, 1])
        above = (up - line) * LENGTH
        # the crease between forehead and beak, which runs down to the cheek
        crease = smooth([(0.1300, 0.1262), (0.1330, 0.1235), (0.1400, 0.1190), (0.1530, 0.1160), (0.1720, 0.1130)])
        distance, where = paintkit.polyline_distance(d * LENGTH, y, crease * LENGTH)
        colour = mix(colour, look["fold"], 0.62 * step(0.34, 0.04, distance) * step(1.0, 0.5, where) * (d > 0.120))
        # the lips and the corner of the mouth, which turns up towards the eye
        front = d < CORNER_AT[0] + 0.002
        colour = mix(colour, look["fold"], 0.85 * front * step(0.17, 0.05, above) * (above > -0.1))
        distance, _ = paintkit.polyline_distance(a, y, np.array([CORNER_AT, (0.1920, 0.1075), (0.1950, 0.1105)]) * LENGTH)
        colour = mix(colour, look["fold"], 0.80 * step(0.20, 0.05, distance))
        distance, _ = paintkit.polyline_distance(a, y, np.array([(0.1990, 0.1000), (0.2060, 0.0950), (0.2110, 0.0880)]) * LENGTH)
        colour = mix(colour, look["fold"], 0.30 * step(0.30, 0.05, distance))
        # stiff short bristles stand in pits on the beak
        cells = np.floor(a / 0.42), np.floor(b / 0.30)
        aside = np.hypot((a / 0.42 % 1 - 0.25 - 0.5 * cell_random(*cells, 42)) * 0.42, (b / 0.30 % 1 - 0.3 - 0.4 * cell_random(*cells, 43)) * 0.30)
        bristle = (cell_random(*cells, 41) > 0.35) & (aside < 0.045)
        colour = mix(colour, look["fold"], 0.60 * bristle * (d < 0.125) * (t < 0.42))
        # the soft hollow round the eye
        away = np.hypot((d - EYE_AT[0]) * LENGTH * 0.85, (up - EYE_AT[1]) * LENGTH)
        colour = mix(colour, look["fold"], 0.34 * step(0.80, 0.30, away))
        colour = mix(colour, look["fold"], 0.24 * step(0.16, 0.04, np.abs(away - 0.86)) * (d > EYE_AT[0] - 0.004))
        # the blowhole: a crescent, left of the middle, on a slight swelling
        near = (t < 0.30) & (np.abs(d - BLOW_AT[0]) < 0.03)
        across = x - BLOW_AT[1]
        hole = np.abs((d - BLOW_AT[0]) * LENGTH + 0.50 * across * across + 0.16 * across)
        colour = mix(colour, look["fold"], 0.70 * near * step(0.42, 0.12, hole) * step(0.66, 0.36, np.abs(across)))
        colour = mix(colour, (74, 60, 66), near * step(0.12, 0.05, hole) * step(0.44, 0.32, np.abs(across)))
    return colour


def paint_eye(attrs, look):
    """A very small dark eye between soft lids."""
    a, b = attrs[..., 0], attrs[..., 1]
    colour = np.broadcast_to(np.array(look["lid"], float), (*a.shape, 3)).copy()
    opening = np.hypot(a / 0.50, b / 0.44)
    colour = mix(colour, (92, 70, 74), step(1.35, 1.00, opening))
    colour = mix(colour, (20, 17, 21), step(0.92, 0.74, opening))
    return mix(colour, (170, 172, 178), 0.70 * (np.maximum(np.abs(a + 0.14), np.abs(b - 0.14) * 0.8) < 0.09))


def paint_jaw(attrs, look):
    d, b, whole, x, y = (attrs[..., i] for i in range(5))
    t = LIP_SHARE + (1 - LIP_SHARE) * np.clip(b / np.maximum(whole, 0.1), 0, 1)
    colour = tint(look, x, y, z(d), t)  # goes on as the throat
    colour = mix(colour, look["beak"], 0.35 * step(0.150, 0.110, d) * step(0.90, 0.62, t))
    colour = remains(colour, look, x, y, z(d), np.interp(d, [0, 0.12, 0.18], [0.0, -0.05, 0.0]))
    fold, _ = paintkit.polyline_distance(d * LENGTH, b, [(4.1, 0.95), (4.9, 1.05), (5.8, 1.15)])
    colour = mix(colour, look["fold"], 0.30 * step(0.30, 0.06, fold))
    return mix(colour, look["fold"], 0.55 * step(0.14, 0.05, b))


def paint_face(attrs, look):
    """The blunt tip of the beak from ahead, a little paler or pinker than the rest: the skin is worn there."""
    x, y = attrs[..., 0], attrs[..., 1]
    colour = mix(tint(look, x, y * LENGTH, np.full(x.shape, z(0.0)), np.full(x.shape, 0.5)), look["beak"], 0.5)
    return mix(colour, look["fold"], 0.75 * step(0.10, 0.04, np.abs(y - FACE[1][0]) * LENGTH))


def paint_mouth(attrs, look, lower):
    """Inside of a jaw: the pale lip, the pink gum with the sockets of the teeth, the middle; the tongue lies far back."""
    d, b, whole, x, _ = (attrs[..., i] for i in range(5))
    out = np.abs(x) / np.maximum(np.interp(d, LIPS[:, 2], LIPS[:, 0]) * LENGTH, 0.05)  # 0 in the middle, 1 at the lip
    colour = np.broadcast_to(np.array(GUM, float), (*d.shape, 3)).copy()
    colour = mix(colour, (208, 120, 122), step(0.62, 0.40, out))
    colour = mix(colour, (194, 104, 108), step(0.12, 0.16, d) * step(0.85, 0.65, out))
    if lower:
        colour = mix(colour, (232, 150, 148), step(0.135, 0.145, d) * step(0.55, 0.40, out))
    pitch = (TEETH_AT[-1] - TEETH_AT[0]) * LENGTH / TEETH
    tooth = np.abs((d - TEETH_AT[0]) * LENGTH / pitch % 1.0 - 0.5) < 0.28
    colour = mix(colour, TOOTH, 0.85 * tooth * (np.abs(out - 0.80) < 0.09) * (d > TEETH_AT[0]) * (d < TEETH_AT[-1]))
    colour = mix(colour, np.add(np.multiply(look["beak"], 0.6), np.multiply(GUM, 0.35)), step(0.88, 0.93, out))
    return colour * (0.96 + 0.08 * noise3(x, b, d * LENGTH, 0.6, 89))[..., None]


def paint_teeth(a, b):
    """Colour and cut-out of the row of small cones, stained brown towards the tip."""
    pitch = (TEETH_AT[-1] - TEETH_AT[0]) * LENGTH / TEETH
    away = np.abs((a / pitch) % 1.0 - 0.5) * pitch
    colour = paintkit.ramp(b, [0, 0.10, 0.24], [(176, 138, 112), (128, 98, 76), TOOTH])
    return colour, away < np.interp(b, [0, 0.07, 0.20, 0.25], [0.066, 0.064, 0.040, 0.02])


def paint_blade(island, attrs, look, blade):
    p, q = attrs[..., 0], attrs[..., 1]
    a, b = p * LENGTH, q * LENGTH
    under, fluke = island.endswith("_under"), blade is FLUKE
    where = (a, np.zeros_like(a), -b) if fluke else (a + 30, np.zeros_like(a), b)
    colour = tint(look, *where, np.full(p.shape, 0.80 if under else 0.26))
    edge, _ = paintkit.polyline_distance(a, b, blade.outline)
    hind, _ = paintkit.polyline_distance(a, b, blade.hind)
    if look is MALE:
        colour = remains(colour, look, *where, np.where(under, 0.10, 0.30) + 0.20 * step(1.6, 0.2, hind))
    # faint streaks run out to the hind edge, over the bones of the hand and the fibres of the flukes
    if fluke:
        streaks = noise3(np.arctan2(a + 0.2, -(b + 0.86 * LENGTH)) * 9, b * 0.12, np.zeros_like(a), 0.55, 61)
    else:
        streaks = noise3((b + 0.10 * a) * 1.0, a * 0.16, np.zeros_like(a), 0.50, 62)
    colour = colour * (1 + 0.09 * (streaks - 0.5))[..., None]
    colour = mix(colour, look["fold"], 0.34 * step(0.70, 0.05, edge))
    colour = mix(colour, look["fold"], 0.36 * step(1.30, 0.15, hind))
    if fluke:
        colour = mix(colour, look["fold"], 0.35 * step(0.30, 0.05, a) * step(-0.930, -0.960, q))
    return colour


def ragged(attrs, blade, seed, depth):
    """Whether a texel is still there: the hind edge is nibbled."""
    a, b = attrs[..., 0] * LENGTH, attrs[..., 1] * LENGTH
    hind, where = paintkit.polyline_distance(a, b, blade.hind)
    way = where * 9.0
    bite = depth * step(0.58, 0.90, noise3(way, 0 * way, 0 * way, 0.50, seed))
    return hind > bite * step(0.0, 0.12, where) * step(0.92, 0.80, where)


def paint(faces, look):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    cut = np.zeros((HEIGHT, WIDTH), bool)

    def show(island, painter, holes=None):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        colour[box][mask[box]] = painter(attrs[box])[mask[box]]
        alpha[mask] = True
        if holes is not None:
            cut[box] |= mask[box] & ~holes(attrs[box])
    show("skin", lambda at: paint_skin(at, look))
    show("skin_left", lambda at: paint_skin(at, look))
    show("eye", lambda at: paint_eye(at, look))
    show("jaw", lambda at: paint_jaw(at, look))
    show("jaw_left", lambda at: paint_jaw(at, look))
    show("face", lambda at: paint_face(at, look))
    show("floor", lambda at: paint_mouth(at, look, True))
    show("palate", lambda at: paint_mouth(at, look, False))
    for part, blade, seed, depth in (("flipper", FLIPPER, 71, 0.16), ("fluke", FLUKE, 75, 0.30)):
        for island in (part, f"{part}_under"):
            show(island, lambda at, i=island, s=blade: paint_blade(i, at, look, s), lambda at, s=blade, n=seed, deep=depth: ragged(at, s, n, deep))
    px, py = LAYOUT["wall"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (190, 100, 106), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~cut
    # the teeth last, as their gaps stay clear
    mask, attrs = paintkit.bake(faces, "teeth", WIDTH, HEIGHT)
    teeth, solid = paint_teeth(attrs[..., 0], attrs[..., 1])
    colour[mask], alpha[mask] = teeth[mask], solid[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Dolphins beat their flukes up and down.

CHAIN = ("body", "rear", "tail", "flukes")
ENDS = (0.0, *JOINTS[1:], 1.0)


def undulate(clip, amplitude, wave, share=1.0, lag=0.0, look=lambda phase: (0, 0, 0)):
    """A wave travels down the body, up and down: each bone lies along the chord of the bent midline between its joints.
    `amplitude` gives the swing at places along the length, in shares of it, `wave` the wavelength; the flukes lag
    behind by further `lag` degrees. The bending neck keeps the head steady; `look` turns it further.
    Positive degrees about X lift what lies behind a joint."""
    def swing(d, phase):
        return share * np.interp(d, *amplitude) * np.sin(2 * np.pi * (phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        phase = phase - (lag / 360 if index == 3 else 0)
        return np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(CHAIN):
        clip.rotate(bone, lambda phase, i=index: (heading(i, phase) - (heading(i - 1, phase) if i else 0), 0, 0))
    clip.rotate("head", lambda phase: np.add(look(phase), (-0.75 * heading(0, phase), 0, 0)))
    clip.track("root", "position", lambda phase: (0, LENGTH * np.interp(0.40, [0, JOINTS[1]], [swing(0.0, phase), swing(JOINTS[1], phase)]), 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))
    swing = ([0, 0.25, 0.56, 0.735, 0.870, 1.0], [0.0100, 0.0040, 0.0160, 0.0430, 0.0740, 0.1080])

    # Hovering: the flukes hardly stir, the big flippers scull in turn, the head looks about.
    idle = animkit.Clip(4.0, 40)
    undulate(idle, swing, 1.4, 0.20, look=lambda phase: (1.6 * sine(phase, 1, 40), 7.0 * sine(phase, 1, 10), 0))
    for side, sign in both:
        idle.rotate(f"flipper_{side}", lambda phase, s=sign: (7.0 * sine(phase, 1, 60 + 40 * s), s * 5.0 * sine(phase, 1, 40 * s), s * 6.0 * sine(phase, 1, 40 * s - 30)))
    clips["idle"] = idle

    swim = animkit.Clip(1.25, 36)
    undulate(swim, swing, 1.4, 0.90, lag=18)
    for side, sign in both:
        swim.rotate(f"flipper_{side}", lambda phase, s=sign: (3.0 * sine(phase, 1, 90), s * (6 + 3.0 * sine(phase, 1, 130)), s * (-2 + 5.0 * sine(phase, 1, 200))))
    clips["swim"] = swim

    dart = animkit.Clip(0.4, 24)
    undulate(dart, swing, 1.4, 1.20, lag=14)
    for side, sign in both:
        dart.rotate(f"flipper_{side}", lambda phase, s=sign: (0, s * 24, s * (-7 + 2.0 * sine(phase, 1, 200))))
    clips["dart"] = dart

    # Stranded, upright on its belly: the tail rests on the ground, is lifted with an effort and sinks back; a heavy
    # breath swells the body in between, and the head is raised a little.
    flop = animkit.Clip(4.0, 48)

    def effort(phase, delay=0.0):
        p = (phase - delay) % 1.0
        return np.sin(np.pi * p / 0.55) ** 2 if p < 0.55 else 0.0

    def breath(phase):
        p = (phase - 0.55) % 1.0
        return np.sin(np.pi * p / 0.45) ** 2 if p < 0.45 else 0.0
    for bone, rest, lift, delay in (("rear", -5.0, 8.0, 0.0), ("tail", -6.0, 14.0, 0.04), ("flukes", 5.0, -8.0, 0.09)):
        flop.rotate(bone, lambda phase, r=rest, f=lift, l=delay: (r + f * effort(phase, l), 0, 0))
    flop.rotate("body", lambda phase: (-0.8 * effort(phase, 0.02), 0, 0))
    flop.rotate("head", lambda phase: (4.0 - 9.0 * effort(phase, 0.05), 2.5 * sine(phase, 1, 30), 0))
    flop.track("root", "scale", lambda phase: (1 + 0.020 * breath(phase), 1 + 0.020 * breath(phase), 1))
    flop.track("root", "position", lambda phase: (0, 0.020 * breath(phase) * 0.105 * LENGTH, 0))
    flop.rotate("jaw", lambda phase: (1.5 + 5.0 * breath(phase), 0, 0))
    for side, sign in both:
        flop.rotate(f"flipper_{side}", lambda phase, s=sign: (0, s * (4 - 10 * effort(phase, 0.03)), s * (2 - 9 * effort(phase, 0.03))))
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
    skins = dolphin.faces()
    print(f"{len(skins)} faces, {dolphin.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", dolphin.json(bounds=(4, 2, 0.5)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for file, look_ in ((NAME, FEMALE), (f"{NAME}_male", MALE)):
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(skins) if args.layout else paint(skins, look_)))
    check_layout(skins)
