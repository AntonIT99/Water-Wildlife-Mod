"""Sperm whale (Physeter macrocephalus): model, texture and animations of female and male.

    python tools/species/sperm_whale.py            writes the asset files
    python tools/species/sperm_whale.py --layout   writes textures that show the layout instead

An animal of 1100 cm at real size: 16 units to the block, so 176 units from the front of the head to the notch of the
flukes. Proportions are shares of that length, `d` behind the front of the head and `y` above the ground. The outline of
the female follows photographs of swimming animals taken from the side, her breadth one taken from the air; head and jaw
follow stranded ones too.

The male has the same length here, as the game scales him. His head is a third of it instead of a quarter, so the front
of his body, his jaw and his flippers are meshes of their own (`Model.male`), which meet the shared hind body at the
ring of its first joint. The jaw turns about the same point in both.

The lower jaw is a thin rod in a groove of the head's underside; what is inside the mouth is painted on that groove and
on the upper side of the jaw. The single blowhole lies left of the middle, so it is a small mound of its own: the skin
shows the same texels on both sides.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, step

NAME = "sperm_whale"
WIDTH, HEIGHT = 512, 512
DENSITY = 4.5  # texels per unit
EYE_DENSITY, BLOW_DENSITY = 13, 10
LENGTH = 176.0
BODY_JOINT, TAIL_JOINT, FLUKE_JOINT = JOINTS = (0.540, 0.730, 0.868)
JAW_PIVOT = (0.221, 0.028)
FLIPPER_PIVOT = 0.318  # between the places of hers and his
AXIS = 0.1095          # height of the flukes

# Outlines: height of back and underside, half width. Up to the corner of the mouth the underside is the upper lip.
HIND = [
    (0.540, 0.1965, 0.0012, 0.0825), (0.590, 0.1932, 0.0022, 0.0780), (0.637, 0.1885, 0.0048, 0.0715), (0.684, 0.1808, 0.0098, 0.0630),
    (0.730, 0.1722, 0.0175, 0.0528), (0.768, 0.1645, 0.0275, 0.0430), (0.803, 0.1572, 0.0400, 0.0338), (0.836, 0.1505, 0.0540, 0.0255),
    (0.868, 0.1440, 0.0685, 0.0188), (0.905, 0.1345, 0.0850, 0.0140), (0.940, 0.1230, 0.0985, 0.0095)]
FEMALE = dict(
    outline=[(0.0033, 0.1377, 0.0814, 0.0257), (0.0084, 0.1480, 0.0661, 0.0370), (0.0151, 0.1561, 0.0546, 0.0456), (0.0234, 0.1615, 0.0458, 0.0519),
             (0.034, 0.1645, 0.0397, 0.0559), (0.055, 0.1670, 0.0345, 0.0588), (0.082, 0.1698, 0.0325, 0.0613), (0.114, 0.1735, 0.0325, 0.0645), (0.152, 0.1770, 0.0335, 0.0680), (0.190, 0.1800, 0.0350, 0.0715),
             (0.222, 0.1830, 0.0125, 0.0750), (0.262, 0.1875, 0.0065, 0.0800), (0.310, 0.1930, 0.0030, 0.0845), (0.365, 0.1975, 0.0015, 0.0870),
             (0.420, 0.1995, 0.0012, 0.0875), (0.480, 0.1987, 0.0010, 0.0862)],
    front=(0.112, 0.0), corner=9, eye=(0.2370, 0.0740), flipper=(0.306, 0.047), blow=(0.0265, -0.0185),
    jaw=[(0.0560, 0.0050, 0.0360, 0.0270), (0.0640, 0.0098, 0.0385, 0.0222), (0.0950, 0.0116, 0.0390, 0.0192), (0.1290, 0.0140, 0.0385, 0.0172),
         (0.1600, 0.0195, 0.0385, 0.0152), (0.1900, 0.0315, 0.0385, 0.0120), (0.2220, 0.0330, 0.0385, 0.0150)])
MALE = dict(
    outline=[(0.0038, 0.1528, 0.0812, 0.0306), (0.0097, 0.1674, 0.0633, 0.0442), (0.0174, 0.1783, 0.0499, 0.0544), (0.0269, 0.1862, 0.0396, 0.0619),
             (0.039, 0.1905, 0.0324, 0.0666), (0.062, 0.1937, 0.0265, 0.0700), (0.096, 0.1958, 0.0245, 0.0724), (0.138, 0.1975, 0.0252, 0.0750), (0.180, 0.1980, 0.0280, 0.0775), (0.222, 0.1968, 0.0320, 0.0795),
             (0.253, 0.1953, 0.0110, 0.0810), (0.300, 0.1945, 0.0060, 0.0830), (0.342, 0.1960, 0.0030, 0.0855), (0.390, 0.1983, 0.0015, 0.0872),
             (0.440, 0.1995, 0.0012, 0.0875), (0.490, 0.1985, 0.0010, 0.0858)],
    front=(0.117, 0.0), corner=9, eye=(0.2820, 0.0740), flipper=(0.334, 0.047), blow=(0.0285, -0.0210),
    jaw=[(0.0920, 0.0050, 0.0285, 0.0190), (0.1000, 0.0100, 0.0315, 0.0142), (0.1290, 0.0118, 0.0325, 0.0120), (0.1620, 0.0145, 0.0332, 0.0114),
         (0.1920, 0.0205, 0.0340, 0.0110), (0.2220, 0.0340, 0.0358, 0.0104), (0.2540, 0.0340, 0.0360, 0.0140)])

# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the half width
# and of the depth below the back. The head is a rounded box, broad above and narrower at the lips.
BOW_SHAPE = [(0.37, 0.028), (0.69, 0.095), (0.91, 0.215), (1.00, 0.385), (0.98, 0.570), (0.87, 0.745), (0.66, 0.890), (0.36, 0.975), (0.0, 1.0)]
HEAD_SHAPE = [(0.39, 0.012), (0.72, 0.060), (0.93, 0.170), (1.00, 0.335), (0.985, 0.525), (0.90, 0.710), (0.70, 0.880), (0.35, 0.988), (0.0, 0.950)]
JOWL_SHAPE = [(0.39, 0.012), (0.72, 0.060), (0.93, 0.170), (1.00, 0.335), (0.985, 0.525), (0.90, 0.710), (0.74, 0.870), (0.48, 0.980), (0.0, 0.925)]
NECK_SHAPE = [(0.37, 0.018), (0.69, 0.082), (0.91, 0.200), (1.00, 0.365), (0.985, 0.545), (0.89, 0.725), (0.69, 0.880), (0.38, 0.972), (0.0, 1.0)]
BODY_SHAPE = [(0.342, 0.030), (0.643, 0.115), (0.868, 0.245), (0.988, 0.410), (0.985, 0.585), (0.868, 0.752), (0.643, 0.885), (0.342, 0.970), (0.0, 1.0)]
STOCK_SHAPE = [(0.27, 0.045), (0.56, 0.150), (0.83, 0.285), (0.99, 0.425), (0.99, 0.575), (0.83, 0.715), (0.56, 0.850), (0.27, 0.955), (0.0, 1.0)]
POINTS, ANCHOR, LIP = 10, 4, 8
BOW = 3
FRONT_DENSITY = 3.7

LAYOUT = {"skin": (3, 3), "skin_back": (3, 246), "front": (314, 351), "flipper": (456, 62), "flipper_under": (456, 151), "fluke": (408, 246), "fluke_under": (408, 357),
          "eye": (332, 250), "blow": (332, 300), "floor": (191, 440), "jaw": (172, 468), "hump": (3, 478), "teeth": (96, 484)}


def z(d):
    return (d - 0.5) * LENGTH


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class Shape:
    """The skin of one sex, from the front of the head to the flukes, as rings and as places on the texture."""

    def __init__(self, facts):
        self.facts = facts
        self.outline = Profile(("top", "bot", "w"), facts["outline"] + HIND)
        self.stations = np.array(self.outline.at)
        self.corner = facts["corner"]  # ring at the corner of the mouth
        self.joints = [int(np.argmin(np.abs(self.stations - joint))) for joint in JOINTS]
        self.rings = [self.section(i) for i in range(len(self.stations))]
        # On the blunt front the skin runs outwards more than backwards; there the texture advances with that way.
        self.along = self.stations * LENGTH
        for i in range(6, -1, -1):
            step_ = np.linalg.norm(self.rings[i + 1] - self.rings[i], axis=1)
            self.along[i] = self.along[i + 1] - step_[1:8].mean()
        # The front as far as the ring BOW lies apart on the texture, both sides of it, spread out round its middle.
        self.front = np.array([0.0, facts["front"][0] * LENGTH, z(facts["front"][1])])
        self.rays = np.array([unit(p[:2] - self.front[:2]) for p in self.rings[0]])
        steps = [np.linalg.norm(b - a, axis=1) for a, b in zip([self.front[None], *self.rings[:BOW]], self.rings[:BOW + 1])]
        self.ways = np.cumsum(steps, axis=0)  # of each ring and point from the middle
        self.girths = np.array([np.hypot(*np.diff(ring[:, :2], axis=0).T).sum() for ring in self.rings])
        # The skin is two pieces on the texture, so the ring between them is there twice.
        first = self.joints[0]
        self.source = [*range(first + 1), *range(first, len(self.rings))]
        self.split = first + 1
        self.loft = Loft([self.rings[i] for i in self.source], DENSITY, anchor=ANCHOR)
        for flat, i in zip(self.loft.flat, self.source):
            flat[:, 0] = self.along[i] * DENSITY
        for part, name in ((slice(0, self.split), "skin"), (slice(self.split, None), "skin_back")):
            shift = np.array(LAYOUT[name]) - np.concatenate(self.loft.flat[part]).min(axis=0)
            self.loft.flat[part] = [flat + shift for flat in self.loft.flat[part]]

    def shape_at(self, i):
        d, corner = self.stations[i], self.stations[self.corner]
        stops = [0.008, self.stations[5], corner, self.stations[self.corner + 1], self.stations[self.corner + 4], 0.60, 0.80]
        shapes = np.array([BOW_SHAPE, HEAD_SHAPE, JOWL_SHAPE, NECK_SHAPE, BODY_SHAPE, BODY_SHAPE, STOCK_SHAPE])
        return [tuple(np.interp(d, stops, shapes[:, k, c]) for c in (0, 1)) for k in range(shapes.shape[1])]

    def section(self, i):
        """Half ring across the body, in units. The trunk is uneven, with vague folds that run lengthwise."""
        d = self.stations[i]
        top, bot, w = (float(self.outline(name, d)) for name in ("top", "bot", "w"))
        points = np.array([(0.0, 0.0), *self.shape_at(i)])
        k = np.arange(POINTS)
        folds = 0.075 * np.interp(d, [0.30, 0.36, 0.72, 0.80], [0, 1, 1, 0.3]) * (noise(d * 7.0 + 5.3 * k, 1.9 * k, 5) - 0.5)
        folds[[0, -1]] *= 0.3
        middle = (top + bot) / 2
        # At the corner of the mouth the underside drops from lip to throat; the flank above it takes no notice.
        smooth = float(np.interp(d, *np.array([(at, low) for at, _, low, _ in self.facts["outline"] + HIND if at < 0.10 or at > 0.36]).T))
        depth = top - (bot + (smooth - bot) * np.interp(k, [0, 5, 6, 7, 8], [1, 1, 0.75, 0.35, 0]))
        y = middle + (top - points[:, 1] * depth - middle) * (1 + folds)
        return np.stack([points[:, 0] * w * (1 + folds) * LENGTH, y * LENGTH, np.full(POINTS, z(d))], axis=1)

    def ring_at(self, d):
        """The ring at any place, and its number with a fraction."""
        n = float(np.interp(d, self.stations, np.arange(len(self.stations))))
        i = min(int(n), len(self.rings) - 2)
        return self.rings[i] * (1 - n + i) + self.rings[i + 1] * (n - i), n

    def attrs(self, d, k):
        """What the painter of the skin wants to know, at a place given by its length and its point of the ring."""
        ring, n = self.ring_at(d)
        place = [np.interp(k, range(POINTS), ring[:, c]) for c in range(3)]
        return (*place, k, n, np.interp(k, range(POINTS), Loft.share(ring)))

    def uv(self, d, k):
        """Texel of a place on the hind piece of the skin."""
        n = float(np.interp(d, self.stations, np.arange(len(self.stations)))) + 1
        i = min(int(n), len(self.loft.flat) - 2)
        flat = self.loft.flat[i] * (1 - n + i) + self.loft.flat[i + 1] * (n - i)
        return np.array([np.interp(k, range(POINTS), flat[:, c]) for c in (0, 1)])

    def top(self, d):
        return float(self.outline("top", d))

    def beside(self, d, y):
        """Point of the flank at a height, and its place on the ring."""
        ring, _ = self.ring_at(d)
        k = float(np.interp(-y * LENGTH, -ring[:LIP + 1, 1], range(LIP + 1)))
        return np.array([np.interp(k, range(POINTS), ring[:, 0]), y * LENGTH, z(d)]), k

    def above(self, d, x):
        """Point of the back at a distance from the middle, and its place on the ring."""
        ring, _ = self.ring_at(d)
        k = float(np.interp(abs(x) * LENGTH, ring[:ANCHOR + 1, 0], range(ANCHOR + 1)))
        return np.array([x * LENGTH, np.interp(k, range(POINTS), ring[:, 1]), z(d)]), k


HER, HIM = Shape(FEMALE), Shape(MALE)


# ---------------------------------------------------------------------------------------------
# Flippers and flukes: flat lens-shaped bodies with an upper and a lower side that meet at the outline.

class Blade:
    """Points are (p, q, half thickness, rise) in shares of the length."""

    def __init__(self, points, faces, far, outline):
        self.points = {name: np.array((*point, 0.0, 0.0)[:4]) * LENGTH for name, point in points.items()}
        self.faces, self.far_faces = [f.split() for f in faces], [f.split() for f in far]
        self.outline = [self.points[name][:2] for name in outline.split()]
        every = np.array(list(self.points.values()))[:, :2]
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def add_to(self, mesh, frame, corner, island, side, turned=False, mirror=False, borrowed=False, far=False):
        origin, p_axis, q_axis, normal = frame
        flip = np.array([-1.0 if mirror else 1.0, 1, 1])

        def uv(name):
            p, q = self.points[name][:2]
            place = (p - self.low[0], self.high[1] - q)
            return np.asarray(corner) + DENSITY * np.array(place[::-1] if turned else place)
        for names in self.far_faces if far else self.faces:
            points = []
            for name in names:
                p, q, thick, rise = self.points[name]
                points.append((origin + p * p_axis + q * q_axis + ((0 if far else side) * thick + rise) * normal) * flip)
            mesh.add(points, [uv(n) for n in names], outward=normal * side * flip, island=island, attrs=[tuple(self.points[n][:2] / LENGTH) for n in names],
                     mirrored=mirror or borrowed)


# p runs outwards, q forwards.
FLIPPER = Blade({"B0": (-0.022, 0.0170, 0.0030), "B1": (-0.022, 0.0000, 0.0100), "B2": (-0.022, -0.0190, 0.0030),
                 "E1": (0.020, 0.0225), "E2": (0.048, 0.0205), "E3": (0.072, 0.0120), "E4": (0.0855, -0.0020), "E5": (0.0850, -0.0170), "E6": (0.070, -0.0275),
                 "E7": (0.042, -0.0290), "E8": (0.010, -0.0235), "M1": (0.026, 0.0010, 0.0085), "M2": (0.058, -0.0030, 0.0058)},
                ["B0 E1 M1 B1", "E1 E2 M2 M1", "E2 E3 E4 M2", "M2 E4 E5 E6", "M1 M2 E6 E7", "M1 E7 E8", "B1 M1 E8 B2"],
                ["B0 E2 E7 B2", "E2 E4 E5 E7"], "B0 E1 E2 E3 E4 E5 E6 E7 E8 B2")
# For the flukes q is d with the sign turned. The straight rear edges end in rounded corners beside a deep notch.
FLUKE = Blade({"R": (0.0, -0.8850, 0.0080), "C0": (0.0, -0.9420, 0.0125), "N": (0.0, -1.0000, 0.0010), "L0": (0.0120, -0.8950, 0.0),
               "L1": (0.0370, -0.9110, 0.0, -0.0005), "L2": (0.0670, -0.9330, 0.0, -0.0020), "L3": (0.0960, -0.9590, 0.0, -0.0040), "L4": (0.1180, -0.9850, 0.0, -0.0060),
               "T0": (0.1260, -1.0010, 0.0, -0.0070), "T1": (0.1200, -1.0095, 0.0, -0.0065), "T2": (0.0900, -1.0120, 0.0, -0.0035), "T3": (0.0520, -1.0190, 0.0, -0.0010),
               "T4": (0.0190, -1.0235), "T5": (0.0065, -1.0160), "C1": (0.0350, -0.9560, 0.0095, -0.0005), "C2": (0.0650, -0.9720, 0.0066, -0.0020), "C3": (0.0950, -0.9870, 0.0036, -0.0040)},
              ["R L0 L1 C1", "R C1 C0", "L1 L2 C2 C1", "L2 L3 C3 C2", "L3 L4 T0 C3", "C3 T0 T1 T2", "C2 C3 T2 T3", "C1 C2 T3 T4", "C0 C1 T4 T5", "C0 T5 N"],
              ["R L2 T3 N", "L2 L4 T1 T3", "R L1 L2"], "L0 L1 L2 L3 L4 T0 T1 T2 T3 T4 T5 N")
FLUKE_FRAME = (np.array([0, AXIS * LENGTH, z(0)]), np.array([1.0, 0, 0]), np.array([0, 0, -1.0]), np.array([0, 1.0, 0]))


def flipper_frame(shape):
    """Held out from the flank, drooping and swept back."""
    d, y = shape.facts["flipper"]
    spot, _ = shape.beside(d, y)
    droop, sweep, tilt = np.radians((34, 30, 8))
    out = np.array([np.cos(droop), -np.sin(droop), 0])
    ahead = np.array([0, np.sin(tilt), -np.cos(tilt)])
    ahead = unit(ahead - out * np.dot(out, ahead))
    out, ahead = np.cos(sweep) * out - np.sin(sweep) * ahead, np.cos(sweep) * ahead + np.sin(sweep) * out
    normal = np.cross(ahead, out)
    return spot, out, ahead, normal if normal[1] > 0 else -normal


# ---------------------------------------------------------------------------------------------
# Parts of the head

def dome(mesh, place, island, inner, corners, sides, count=8):
    """A low mound: `place(share, angle, height)` gives a point, its texel and what its painter wants to know."""
    angles = 2 * np.pi * (np.arange(count) + 0.5) / count
    outer, top = [place(1.0, a, 0) for a in angles], [place(inner, a, 1) for a in angles]
    centre = np.mean([p for p, _, _ in outer], axis=0)
    faces = [[outer[j], outer[(j + 1) % count], top[(j + 1) % count], top[j]] for j in range(count)]
    faces += [[top[j] for j in quad] for quad in corners]
    normal = frame_of([outer[j][0] for j in (0, 2, 4, 6)])[1]
    normal = normal * np.sign(np.dot(normal, np.mean([p for p, _, _ in top], axis=0) - centre))
    for side in sides:
        flip = np.array([side, 1, 1])
        for face in faces:
            mesh.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island=island, attrs=[a for _, _, a in face],
                     mirrored=len(sides) > 1 and side < 0)


OCTAGON = ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))
EYE = (1.55, 1.05)     # half axes with the lids, in units
BLOW = (3.4, 1.9)      # half axes of the mound of the blowhole


def eye_place(shape):
    d, y = shape.facts["eye"]
    spot, _ = shape.beside(d, y)
    behind, below = shape.beside(d + 0.01, y)[0] - spot, spot - shape.beside(d, y - 0.01)[0]
    along, up = unit(behind), unit(below)
    normal = unit(np.cross(up, along))
    normal = normal if normal[0] > 0 else -normal
    corner = np.array(LAYOUT["eye"]) + np.array(EYE) * EYE_DENSITY + 1

    def place(share, angle, height):
        a, b = EYE[0] * share * np.cos(angle), EYE[1] * share * np.sin(angle)
        return spot + a * along + b * up + (0.50 * height - 0.12) * normal, corner + EYE_DENSITY * np.array([a, -b]), (a / EYE[0], b / EYE[1])
    return place


def blow_place(shape):
    d0, x0 = shape.facts["blow"]
    corner = np.array(LAYOUT["blow"]) + np.array(BLOW) * BLOW_DENSITY + 1

    def place(share, angle, height):
        a, b = BLOW[0] * share * np.cos(angle), BLOW[1] * share * np.sin(angle)
        d = max(d0 + a / LENGTH, 0.0035)
        point, k = shape.above(d, x0 + b / LENGTH)
        return point + np.array([0, 0.75 * height - 0.25, -0.35 * height]), corner + BLOW_DENSITY * np.array([a, b]), (*shape.attrs(d, k), a, b)
    return place


def jaw_rings(shape):
    """Half rings of the lower jaw: the middle of its upper side, the gum, the side, below it, and the middle of its underside."""
    rings = []
    for d, w, top, bot in shape.facts["jaw"]:
        high = top - bot
        rings.append(np.array([(0, top - 0.10 * high, 0), (np.interp(w, [0.014, 0.030], [0.80, 0.93]) * w, top, 0), (w, top - 0.32 * high, 0), (0.74 * w, bot + 0.18 * high, 0), (0, bot, 0)]) * LENGTH + (0, 0, z(d)))
    return rings


TEETH = 21  # on each side of the lower jaw; 18 to 26 are known


def add_jaw(mesh, shape, far=False):
    rings = jaw_rings(shape)
    if far:
        rings = [rings[i] for i in (0, 3, 5)]
        rings[0] = jaw_rings(shape)[1]
    start = rings[0][0, 2]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a, b in zip(rings, rings[1:]):
            inside = (0, (a[1:, 1].mean() + b[1:, 1].mean()) / 2, (a[0, 2] + b[0, 2]) / 2)
            for island, first, last in (("floor", 0, 1), ("jaw", 1, 4)):
                px, py = LAYOUT[island]
                for k in range(first, last):
                    corners = [(a, k), (b, k), (b, k + 1), (a, k + 1)]
                    uvs, attrs = [], []
                    for ring, m in corners:
                        way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ring[first:last + 1], axis=0), axis=1))])
                        uvs.append((px + (ring[0, 2] - start) * DENSITY, py + way[m - first] * DENSITY))
                        attrs.append((ring[0, 2] - start, way[m - first], way[-1], m))
                    mesh.add([ring[m] * flip for ring, m in corners], uvs, inside=inside, island=island, attrs=attrs, mirrored=side < 0 or far)
        tip = rings[0]
        px, py = LAYOUT["jaw"]
        for corners in ((0, 1, 2), (0, 2, 3, 4)):
            mesh.add([tip[k] * flip for k in corners], [(px + 0.6 + 0.3 * k, py + 1.0 + 1.5 * k) for k in corners], outward=(0, 0, -1), island="jaw", mirrored=True)
    if far:
        return
    # Each tooth is a cone of three sides that leans outwards a little.
    px, py = LAYOUT["teeth"]
    stations = np.array([f[0] for f in shape.facts["jaw"]])
    gum = np.array([ring[1] for ring in rings])
    for n in range(TEETH):
        share = n / (TEETH - 1)
        d = stations[0] + 0.0045 + share * (stations[4] - stations[0] - 0.002)
        foot = np.array([np.interp(d, stations, gum[:, c]) for c in range(3)]) * (0.88, 1, 1)
        high, wide = np.interp(share, [0, 0.12, 0.6, 1], [0.95, 1.25, 1.20, 0.70]), 0.31
        tip = foot + (0.14, high, 0.16)
        base = [foot + np.array(p) for p in ((wide, -0.22, 0), (-wide * 0.6, -0.22, -wide), (-wide * 0.6, -0.22, wide))]
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            for m in range(3):
                u = px + 1 + 6 * m
                mesh.add([base[m] * flip, base[(m + 1) % 3] * flip, tip * flip], [(u, py + 9), (u + 5, py + 9), (u + 2.5, py + 1)], inside=foot * flip, island="teeth",
                         attrs=[(0, 0), (1, 0), (0.5, 1)], mirrored=n > 0 or side < 0)


# ---------------------------------------------------------------------------------------------
# Hump and knuckles on the back, the same for both

HUMP = [(0.598, -0.0040, 0.0085), (0.627, 0.0075, 0.0165), (0.648, 0.0185, 0.0180), (0.663, 0.0205, 0.0160), (0.681, 0.0110, 0.0145), (0.703, -0.0040, 0.0085)]
KNUCKLES = [(0.7160, 0.0062, "rear"), (0.7490, 0.0056, "tail"), (0.7735, 0.0060, "tail"), (0.8020, 0.0044, "tail"), (0.8245, 0.0040, "tail"), (0.8500, 0.0028, "tail")]


def add_hump(mesh, far=False):
    px, py = LAYOUT["hump"]
    rows = [HUMP[i] for i in (0, 2, 3, 5)] if far else HUMP
    rings = []
    for d, high, w in rows:
        top = HER.top(d)
        points = np.array([(0, top + high), (0.52 * w, top + 0.70 * high - 0.0008), (w, top - 0.0105)]) * LENGTH
        rings.append((d, points, np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])))
    for (d1, a, way1), (d2, b, way2) in zip(rings, rings[1:]):
        for k in range(2):
            corners = [(d1, a, way1, k), (d2, b, way2, k), (d2, b, way2, k + 1), (d1, a, way1, k + 1)]
            uvs = [(px + (d - HUMP[0][0]) * LENGTH * DENSITY, py + way[m] * DENSITY) for d, _, way, m in corners]
            for side in (1, -1):
                mesh.add([(ring[m, 0] * side, ring[m, 1], z(d)) for d, ring, _, m in corners], uvs, inside=(0, (HER.top(d1) - 0.02) * LENGTH, z((d1 + d2) / 2)), island="hump",
                         attrs=[(d * LENGTH, way[m]) for d, _, way, m in corners], mirrored=side < 0 or far)


def add_knuckles(model):
    """Low bumps on the ridge of the stalk; they show the skin they stand on."""
    for d, high, bone in KNUCKLES:
        half, w = 0.0100 + 0.8 * high, 0.0055 + 0.35 * high
        places = {"F": (d - half, 0, -0.002), "B": (d + half, 0, -0.002), "C": (d - 0.0025, 0, high), "D": (d + 0.0045, 0, high * 0.85), "S": (d, w, -0.0065)}
        for names in ("F S C", "C S D", "D S B"):
            for side in (1, -1):
                points = [(places[n][1] * side * LENGTH, (HER.top(places[n][0]) + places[n][2]) * LENGTH, z(places[n][0])) for n in names.split()]
                uvs = [HER.uv(places[n][0], 1.0 if n == "S" else 0.0) + ((0, 0.4) if n != "S" else (0, 0)) for n in names.split()]
                model.mesh(bone).add(points, uvs, inside=(0, (HER.top(d) - 0.02) * LENGTH, z(d)), island="skin", mirrored=True)


# ---------------------------------------------------------------------------------------------

def add_front(mesh, shape, far=False):
    """The blunt front of the head, from its middle to the ring BOW, with texels for both sides."""
    places = shape.ways[..., None] * shape.rays  # ring, point, (sideways, up)
    corner = np.array(LAYOUT["front"]) + 1 + np.array([places[..., 0].max(), places[..., 1].max()]) * FRONT_DENSITY

    def add(names, side):
        points = [shape.front if n is None else shape.rings[n[0]][n[1]] * (side, 1, 1) for n in names]
        flat = [np.zeros(2) if n is None else places[n] * (side, 1) for n in names]
        mesh.add(points, [corner + p * (FRONT_DENSITY, -FRONT_DENSITY) for p in flat], inside=(0, shape.front[1], z(0.06)), island="front", attrs=[tuple(p) for p in flat], mirrored=far)
    for side in (1, -1):
        for k in range(0, POINTS - 1, 2):
            add([None] + [(1 if far else 0, m) for m in range(k, min(k + 3, POINTS))], side)
        points = [*range(0, POINTS - 1, 2), POINTS - 1] if far else range(POINTS)
        for i, j in ((1, BOW),) if far else ((i, i + 1) for i in range(BOW)):
            for k, m in zip(points, points[1:]):
                add([(i, k), (j, k), (j, m), (i, m)], side)


def add_body(mesh, shape):
    """Everything on the bone `body` that differs between the sexes."""
    for i, k, side, points, flat, attrs in shape.loft.quads(range(BOW, shape.split - 1)):
        a, b = shape.loft.rings[i], shape.loft.rings[i + 1]
        inside = np.array([0, (a[ANCHOR, 1] + b[ANCHOR, 1]) / 2, points[0][2] + 0.5 * (points[1][2] - points[0][2])])
        if k == LIP:  # the groove of the lower jaw looks down, and forward at the corner of the mouth
            mesh.add(points, flat, outward=(0, -1, 0), island="skin", attrs=attrs, mirrored=side < 0)
        else:
            mesh.add(points, flat, inside=inside, island="skin", attrs=attrs, mirrored=side < 0)
    add_front(mesh, shape)
    dome(mesh, eye_place(shape), "eye", 0.62, OCTAGON, (1, -1))
    dome(mesh, blow_place(shape), "blow", 0.60, OCTAGON, (1,))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(HER.outline("top", d) + HER.outline("bot", d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.40)[1], 0))
    meshes = [model.bone("body", "root", middle_of(0.34))]
    for name, parent, d in zip(("rear", "tail", "caudal_fin"), ("body", "rear", "tail"), JOINTS):
        meshes.append(model.bone(name, parent, middle_of(d)))
    jaw = model.bone("jaw", "body", (0, JAW_PIVOT[1] * LENGTH, z(JAW_PIVOT[0])))
    hump = model.bone("dorsal_fin_2", "rear", (0, (HER.top(0.65) - 0.01) * LENGTH, z(0.65)))
    pivot = HER.beside(FLIPPER_PIVOT, 0.047)[0]
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", pivot * (sign, 1, 1))

    add_body(meshes[0], HER)
    add_jaw(jaw, HER)
    loft = HER.loft
    joints = [HER.split, HER.joints[1] + 1, HER.joints[2] + 1, len(loft.rings) - 1]
    for mesh, first, last in zip(meshes[1:], joints, joints[1:]):
        for i, k, side, points, flat, attrs in loft.quads(range(first, last)):
            inside = (0, loft.rings[i][:, 1].mean(), np.mean([p[2] for p in points]))
            # the numbers of the rings count the doubled one once
            mesh.add(points, flat, inside=inside, island="skin", attrs=[(*a[:4], a[4] - 1, a[5]) for a in attrs], mirrored=side < 0)
        # A sleeve inside each joint moves with the hind part and fills the gap that opens when the joint bends.
        ring = loft.rings[first]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.30 * (ring[0, 1] - ring[-1, 1])
        sleeve = Loft([(ring - centre) * (0.90, 0.88, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=ANCHOR)
        sleeve.flat = [loft.flat[first] + (DENSITY * reach, 0), loft.flat[first]]  # shows the skin behind it
        for _, _, side, points, flat, _ in sleeve.quads():
            mesh.add(points, flat, inside=centre, island="skin", mirrored=True)
    add_hump(hump)
    add_knuckles(model)
    for island, side in (("fluke", 1), ("fluke_under", -1)):
        for mirror in (False, True):
            FLUKE.add_to(meshes[3], FLUKE_FRAME, LAYOUT[island], island, side, mirror=mirror)

    def flippers(shape, meshes_, far=False):
        for name, mirror in (("right", False), ("left", True)):
            mesh = meshes_[f"pectoral_{name}"] = meshes_.get(f"pectoral_{name}", Mesh())
            for island, side in (("flipper", 1),) if far else (("flipper", 1), ("flipper_under", -1)):
                FLIPPER.add_to(mesh, flipper_frame(shape), LAYOUT[island], island, side, turned=True, mirror=mirror, borrowed=far, far=far)
    flippers(HER, {name: model.mesh(name) for name in ("pectoral_left", "pectoral_right")})

    for name in ("body", "jaw"):
        model.male[name] = Mesh()
    add_body(model.male["body"], HIM)
    add_jaw(model.male["jaw"], HIM)
    flippers(HIM, model.male)

    eye = eye_place(HER)
    model.add_far(loft, np.zeros(2), {"body": (BOW, HER.split - 1), "rear": (joints[0], joints[1]), "tail": (joints[1], joints[2]), "caudal_fin": (joints[2], joints[3])},
                  mouth=0, lip=LIP, eye=[eye(1.0, a, 0.6)[:2] for a in np.radians([45, 135, 225, 315])], tolerance=0.0066)
    add_front(model.far["body"], HER, far=True)
    model.far["jaw"], model.far["dorsal_fin_2"] = Mesh(), Mesh()
    add_jaw(model.far["jaw"], HER, far=True)
    add_hump(model.far["dorsal_fin_2"], far=True)
    flippers(HER, model.far, far=True)
    for mirror in (False, True):
        FLUKE.add_to(model.far["caudal_fin"], FLUKE_FRAME, LAYOUT["fluke"], "fluke", 1, mirror=mirror, borrowed=True, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it. `along` and `round_`
# are ways on the skin in units: from the front backwards, and from the middle of the back down.

BACK, FLANK, BELLY = (98, 93, 91), (119, 113, 110), (142, 135, 130)
PALE, WHITE, DEEP = (176, 169, 163), (228, 225, 217), (44, 40, 41)


def soft(a, b, seed):
    """Broad vague clouds and finer ones within them, about 1 on average."""
    warp = 2.5 * noise(a * 0.10, b * 0.10, seed + 1)
    large = noise(a * 0.070 + warp, b * 0.11 + warp, seed)
    middle = noise(a * 0.24, b * 0.30 + warp, seed + 2)
    small = noise(a * 0.80, b * 0.95, seed + 3)
    return 1 + 0.20 * (large - 0.5) + 0.13 * (middle - 0.5) + 0.07 * (small - 0.5)


def furrows(along, round_, seed):
    """The skin of the trunk is shrivelled like a prune: ripples a hand's breadth or two apart that run lengthwise, waver,
    fade and are cut off by their neighbours. Returns the dark of the furrows and the light on the folds between them."""
    bend = 5.0 * noise(along * 0.040, round_ * 0.055, seed) + 1.9 * noise(along * 0.13, round_ * 0.14, seed + 1) + 0.55 * noise(along * 0.42, round_ * 0.40, seed + 2)
    result = []
    for period, shift, number in ((2.35, 0.0, 3), (1.45, 0.8 * noise(along * 0.09, round_ * 0.3, seed + 9), 4)):
        way = (round_ + bend + shift) / period
        fold = np.abs(way % 1 - 0.5) * 2  # 1 in the furrow, 0 on the fold
        row = np.floor(way + 0.5)         # each furrow has lengths where it is deep and others where it is gone
        deep = step(0.30, 0.72, noise(along * 0.085 + 7.3 * row, 3.1 * row, seed + number))
        result.append((step(0.50, 1.0, fold) ** 1.6 * deep, step(0.45, 0.0, fold) * (0.4 + 0.6 * deep)))
    (dark, light), (dark2, light2) = result
    first = step(0.35, 0.65, noise(along * 0.045, round_ * 0.09, seed + 5))  # places with broad and with narrow folds
    return dark * first + 0.75 * dark2 * (1 - first), light * first + 0.75 * light2 * (1 - first)


def scratches(a, b, box, seed, count, reach, breadth, rakes=1, turn=1.2, lean=0.0):
    """Old scars: long, thin, slightly bent lines within a box (a0, a1, b0, b1), in groups of parallel ones. Strength 0..1."""
    result = np.zeros(np.shape(a))
    r = lambda index, n: float(paintkit.cell_random(index, n, seed))
    for i in range(count):
        x, y = box[0] + r(i, 0) * (box[1] - box[0]), box[2] + r(i, 1) * (box[3] - box[2])
        length, angle, bow = reach[0] + (reach[1] - reach[0]) * r(i, 2) ** 1.6, lean + (r(i, 3) - 0.5) * 2 * turn, 0.26 * (r(i, 4) - 0.5)
        way, across = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
        near = (np.abs(a - x) < length + 3) & (np.abs(b - y) < length + 3)
        if not near.any():
            continue
        for n in range(1 + int(r(i, 5) * rakes)):
            start = np.array([x, y]) + n * (0.95 + 0.5 * r(i, 6)) * across + n * 0.8 * (r(i, 7 + n) - 0.5) * way
            long = length * (1 - 0.35 * r(i, 12 + n))
            points = [start + (s - 0.5) * long * way + bow * long * 4 * s * (1 - s) * across for s in (0, 0.25, 0.5, 0.75, 1)]
            distance, where = paintkit.polyline_distance(a[near], b[near], points)
            strength = (0.55 + 0.45 * r(i, 17)) * np.sin(np.pi * np.clip(where, 0.04, 0.96)) ** 0.5 * (0.6 + 0.4 * step(0.3, 0.5, noise(a[near] * 0.9, b[near] * 0.9, seed + i)))
            result[near] = np.maximum(result[near], step(breadth, breadth * 0.45, distance) * strength)
    return result


def suckers(a, b, box, seed, count, size):
    """Round marks left by squid: pale rings, the small ones filled."""
    result = np.zeros(np.shape(a))
    r = lambda index, n: float(paintkit.cell_random(index, n, seed))
    for i in range(count):
        x, y = box[0] + r(i, 0) * (box[1] - box[0]), box[2] + r(i, 1) * (box[3] - box[2])
        radius = size[0] + (size[1] - size[0]) * r(i, 2) ** 3
        distance = np.hypot(a - x, b - y)
        mark = step(0.24, 0.08, np.abs(distance - radius)) if radius > 0.45 else step(radius + 0.12, radius - 0.10, distance)
        result = np.maximum(result, mark * (0.5 + 0.5 * r(i, 3)))
    return result


def head_marks(colour, along, round_, male, clear):
    """Scars and marks of squid on the head; `clear` keeps them off mouth and eye."""
    clear = clear * step(3.0, 8.5, round_)  # both sides are alike: a scar across the middle would become an arrow
    if male:
        scars = np.maximum(scratches(along, round_, (-10, 40, 3, 40), 311, 30, (6, 26), 0.23, rakes=4, turn=0.75, lean=0.30),
                           scratches(along, round_, (-10, 26, 4, 34), 877, 24, (4, 15), 0.21, rakes=2, turn=1.5))
        colour = mix(colour, (192, 185, 178), 0.62 * clear * scars)
        return mix(colour, (188, 181, 174), 0.50 * clear * suckers(along, round_, (-8, 50, 4, 40), 401, 40, (0.28, 0.95)))
    colour = mix(colour, PALE, 0.42 * clear * scratches(along, round_, (-6, 38, 6, 38), 211, 24, (3, 13), 0.20, rakes=1, turn=1.4))
    return mix(colour, PALE, 0.48 * clear * suckers(along, round_, (-4, 42, 8, 38), 223, 20, (0.25, 0.72)))


def paint_skin(attrs, shape, male, scarred=1.0):
    x, y, _, k, ring, t = (attrs[..., i] for i in range(6))
    count = np.arange(len(shape.stations))
    d, along = np.interp(ring, count, shape.stations), np.interp(ring, count, shape.along)
    round_ = t * np.interp(ring, count, shape.girths)
    x, y = x / LENGTH, y / LENGTH
    corner, eye = shape.stations[shape.corner], shape.facts["eye"]
    lower = np.interp(ring, count, [r[-1, 1] / LENGTH if i > shape.corner else r[LIP, 1] / LENGTH for i, r in enumerate(shape.rings)])

    shade = np.clip(t, 0, 1)
    colour = paintkit.ramp(shade, [0.0, 0.16, 0.42, 0.72, 0.90, 1.0], [np.multiply(BACK, 0.96), BACK, FLANK, np.multiply(FLANK, 1.03), BELLY, BELLY])
    colour *= soft(along, round_, 11)[..., None]
    # the front of the head is paler and worn, more so in old males
    worn = step(0.115, 0.0, d + 0.05 * (noise(along * 0.2, round_ * 0.2, 17) - 0.5)) if not male else step(0.190, 0.0, d + 0.07 * (noise(along * 0.2, round_ * 0.2, 17) - 0.5))
    colour = mix(colour, (168, 160, 155) if male else (146, 139, 134), (0.70 if male else 0.42) * worn * (0.55 + 0.75 * noise(along * 0.33, round_ * 0.30, 19)))

    # Furrows of the trunk: they begin behind the eye and fade on the belly and the stalk of the tail.
    neck = eye[0] + 0.030 + 0.030 * (noise(round_ * 0.13, along * 0.05, 23) - 0.5) + 0.030 * np.abs(t - 0.45)
    present = step(neck, neck + 0.050, d) * np.interp(d, [0.72, 0.90], [1, 0.25]) * np.interp(t, [0, 0.05, 0.80, 0.97], [0.55, 1, 1, 0.45]) * (0.45 + 0.85 * noise(along * 0.06, round_ * 0.10, 29))
    dark, light = furrows(along, round_, 31)
    colour *= (1 - 0.34 * np.clip(present, 0, 1.1) * dark + 0.13 * np.clip(present, 0, 1.1) * light)[..., None]
    # a pale patch round the navel, broken at its edge
    patch = np.hypot((d - 0.500) / 0.075, (1 - t) / 0.17) + 0.9 * (noise(along * 0.28, round_ * 0.35, 37) - 0.5)
    colour = mix(colour, (172, 165, 159), 0.60 * step(1.0, 0.72, patch))
    colour *= (1 - 0.28 * (t > 0.9) * step(1.0, 0.3, np.hypot((d - 0.520) / 0.0055, x / 0.0045)) - 0.40 * (t > 0.9) * step(1.0, 0.3, np.hypot((d - 0.712) / 0.024, x / 0.0045)))[..., None]

    # The mouth. White lips with ragged edges and dark specks; inside, the pink-white groove with a socket for every tooth.
    tip = shape.facts["jaw"][0][0]
    ragged = 0.0050 * noise(along * 0.55, round_ * 0.3, 41) + 0.0022 * noise(along * 1.6, round_, 43)
    band = np.interp(d, [tip - 0.018, tip + 0.008, corner - 0.03, corner + 0.004], [-0.002, 0.0080, 0.0070, 0.0])
    lips = step(-0.0004, 0.0012, band + ragged - 0.0035 - (y - lower)) * (d < corner + 0.004) * (d > tip - 0.028) * (k > 6)
    colour = mix(colour, WHITE, 0.90 * np.maximum(lips, (k > LIP) * step(tip - 0.013, tip - 0.003, d) * (d < corner - 0.001)))
    speck = noise(along * 1.05, round_ * 1.2 + 3 * k, 47)
    colour = mix(colour, (78, 72, 72), 0.80 * step(0.80, 0.88, speck) * ((k > 6) & (lips > 0.5) & (k < LIP + 0.25)))
    groove = (k > LIP + 0.25) * (d > tip + 0.002) * (d < corner - 0.001)
    colour = mix(colour, (206, 168, 162), 0.55 * groove * step(LIP + 0.3, LIP + 0.9, k))
    socket_x = 0.88 * 0.80 * np.interp(d, [f[0] for f in shape.facts["jaw"]], [f[1] for f in shape.facts["jaw"]])
    socket = np.hypot((((d - tip - 0.0045) * LENGTH) % 1.0) - 0.5, (x - socket_x) * LENGTH)
    colour = mix(colour, (120, 78, 78), 0.60 * groove * step(0.42, 0.24, socket) * (d < corner - 0.028))
    # The hinge lies further behind her corner than behind his: only as far as it may the open jaw uncover the inside.
    reach = JAW_PIVOT[0] - corner
    throat = (k > LIP) * (d > corner - 0.001) * step(corner + reach + 0.002, corner + reach - 0.008, d)
    colour = mix(colour, (120, 74, 74), 0.85 * throat * step(0.030, 0.018, x))
    # the fold in which the mouth ends
    fold, _ = paintkit.polyline_distance(d, y, [(corner - 0.012, lower_at(shape, corner - 0.012) + 0.0035), (corner, 0.0385), (corner + 0.009, 0.0418), (corner + 0.017, 0.0428), (corner + 0.024, 0.0415), (corner + 0.030, 0.0380)])
    colour *= (1 - 0.45 * step(0.0030, 0.0008, fold) * (k > 4) * (k < LIP - 0.2))[..., None]
    under, _ = paintkit.polyline_distance(d, y, [(corner - 0.002, 0.0440), (corner + 0.014, 0.0490), (corner + 0.032, 0.0460)])
    colour *= (1 + 0.16 * step(0.0032, 0.0010, under) * (k > 4) * (k < LIP - 0.2))[..., None]

    # The eye lies in a shallow hollow between folds.
    ex, ey = (d - eye[0]) * LENGTH, (y - eye[1]) * LENGTH
    colour *= (1 - 0.13 * step(3.8, 1.8, np.hypot(ex * 0.72, ey)))[..., None]
    for line, dark in (([(-2.6, 0.6), (-1.2, 1.9), (0.6, 2.1), (2.4, 1.1), (3.6, 0.9)], 0.26), ([(-2.2, -0.9), (-0.8, -1.9), (1.0, -1.9), (2.8, -0.7)], 0.22), ([(-2.6, -2.2), (-0.4, -3.1), (2.2, -2.6)], 0.12), ([(-1.6, 3.1), (0.8, 3.3), (3.0, 2.5)], 0.10)):
        crease, where = paintkit.polyline_distance(ex, ey, line)
        colour *= (1 - dark * step(0.42, 0.10, crease) * np.sin(np.pi * np.clip(where, 0.05, 0.95)) ** 0.5)[..., None]
    clear = step(3.0, 4.6, np.hypot(ex * 0.8, ey)) * (1 - lips) * (k < LIP) * step(eye[0] + 0.09, eye[0] + 0.02, d)
    colour = head_marks(colour, along, round_, male, clear * scarred)
    # a few scars further back
    colour = mix(colour, PALE, (0.42 if male else 0.26) * scratches(along, round_, (50, 160, 5, 46), 91, 22 if male else 13, (4, 15), 0.22, rakes=2, turn=0.8) * (d > eye[0] + 0.06))

    # Shadow where flipper, hump and flukes join.
    fd, fy = shape.facts["flipper"]
    colour *= (1 - 0.26 * step(1.25, 0.6, np.hypot((d - fd - 0.004) / 0.030, (y - fy) / 0.013)) * (k > 3))[..., None]
    colour *= (1 - 0.15 * step(3.4, 1.4, round_) * step(0.022, 0.0, np.abs(d - 0.652) - 0.035))[..., None]
    colour *= (1 - 0.10 * step(0.86, 0.94, d))[..., None]
    return colour


def lower_at(shape, d):
    return np.interp(d, shape.stations[:shape.corner + 1], [r[LIP, 1] / LENGTH for r in shape.rings[:shape.corner + 1]])


def paint_front(attrs, shape, male):
    """The front continues the skin of the head along the rays from its middle, but has scars of its own on each side."""
    p, q = attrs[..., 0], attrs[..., 1]
    angle, way = np.arctan2(np.abs(p), q), np.hypot(p, q)
    angles = np.arctan2(shape.rays[:, 0], shape.rays[:, 1])
    k = np.interp(angle, angles, range(POINTS))
    ways = np.stack([np.interp(k, range(POINTS), row) for row in shape.ways])
    ring = np.zeros(p.shape)
    for i in range(BOW):
        ring = np.where(way > ways[i], i + (way - ways[i]) / (ways[i + 1] - ways[i]), ring)
    number = np.clip(np.floor(ring).astype(int), 0, BOW)
    place = lambda c: np.stack([np.interp(k, range(POINTS), r[:, c]) for r in shape.rings[:BOW + 2]])
    x, y = (np.take_along_axis(v, number[None], 0)[0] * (1 - ring + number) + np.take_along_axis(v, number[None] + 1, 0)[0] * (ring - number) for v in (place(0), place(1)))
    t = np.interp(k, range(POINTS), Loft.share(shape.rings[1]))
    outer = np.clip(way / ways[-1], 0, 1)
    edge = paint_skin(np.stack([x, y, y * 0, k, ring, t], axis=-1), shape, male, step(0.62, 0.98, outer))
    # towards the middle, where the rays crowd, a plain noise takes over
    plain = np.multiply((150, 143, 139) if male else (130, 123, 119), 1.0) * soft(p + 40, q, 61)[..., None]
    colour = mix(plain, edge, step(0.15, 0.75, outer))
    inside = step(1.0, 0.72, outer)
    if male:
        colour = mix(colour, (198, 191, 184), 0.60 * inside * scratches(p, q, (-12, 12, -13, 9), 71, 19, (5, 17), 0.26, rakes=3, turn=1.3, lean=0.7))
        return mix(colour, (192, 185, 178), 0.50 * inside * suckers(p, q, (-11, 11, -14, 8), 75, 15, (0.3, 0.95)))
    colour = mix(colour, PALE, 0.42 * inside * scratches(p, q, (-10, 10, -11, 8), 73, 9, (3, 9), 0.24, turn=1.5))
    return mix(colour, PALE, 0.45 * inside * suckers(p, q, (-9, 9, -11, 7), 77, 8, (0.3, 0.7)))


def paint_hump(attrs):
    along, down = attrs[..., 0], attrs[..., 1]
    dark, light = furrows(along, down, 31)
    colour = np.multiply(BACK, 0.96) * soft(along, down, 11)[..., None]
    return colour * (1 - 0.18 * dark + 0.05 * light + 0.05 * step(1.6, 0.3, down) - 0.14 * step(3.5, 6.5, down))[..., None]


def paint_eye(attrs):
    """A small dark eye between thick lids."""
    a, b = attrs[..., 0], attrs[..., 1]
    colour = np.broadcast_to(np.array((98, 93, 91), float), (*a.shape, 3)).copy()
    colour *= (1 - 0.12 * step(0.35, 0.75, b) + 0.12 * step(-0.45, -0.85, b))[..., None]
    opening = np.hypot(a / 0.66, (b + 0.03) / 0.42)
    colour = mix(colour, (124, 118, 114), 0.40 * step(1.55, 1.25, opening))
    colour = mix(colour, (52, 45, 45), step(1.16, 1.02, opening))
    ball = np.hypot(a / 0.40, (b + 0.03) / 0.40)
    colour = mix(colour, (36, 44, 58), step(1.05, 0.9, ball) * (opening < 1.05))
    colour = mix(colour, (12, 13, 18), step(0.62, 0.45, ball) * (opening < 1.05))
    return mix(colour, (208, 216, 220), 0.9 * (np.maximum(np.abs(a + 0.16), np.abs(b - 0.14) * 0.8) < 0.08))


def paint_blow(attrs, shape, male):
    """One nostril, bent like an S, between swollen lips."""
    colour = paint_skin(attrs[..., :6], shape, male)
    a, b = attrs[..., 6], attrs[..., 7]
    slit, where = paintkit.polyline_distance(a, b, [(q, -0.62 * np.sin(q * 1.75) * (0.75 + 0.12 * abs(q)) + 0.10 * q) for q in np.linspace(-2.4, 2.4, 13)])
    edge = np.hypot(a / BLOW[0], b / BLOW[1])
    colour *= (1 - 0.16 * step(0.75, 0.95, edge) * step(1.05, 0.95, edge))[..., None]
    colour = mix(colour, (152, 144, 139), 0.50 * step(0.95, 0.50, slit))
    return mix(colour, (24, 20, 22), step(0.40, 0.20, slit) * np.interp(where, [0, 0.12, 0.9, 1], [0.6, 1, 1, 0.6]))


def paint_jaw(attrs):
    """White round the lips with dark specks, grey below and towards the throat."""
    a, b, whole, k = (attrs[..., i] for i in range(4))
    grey = np.multiply(FLANK, 1.06) * soft(a, b + 60, 81)[..., None]
    edge = np.interp(a, [0, 6, 14, 19, 24], [3.8, 2.4, 1.9, 1.0, -0.7]) + 1.3 * (noise(a * 0.55, b * 0.4, 83) - 0.5) + 0.7 * (noise(a * 1.7, b * 1.4, 84) - 0.5)
    colour = mix(grey, WHITE, 0.90 * step(0.25, -0.25, b - edge))
    colour = mix(colour, (80, 74, 73), 0.75 * step(0.76, 0.86, noise(a * 1.0, b * 1.25, 87)) * (a > 1.5))
    return colour * (1 - 0.10 * step(0.75, 1.0, b / np.maximum(whole, 0.1)))[..., None]


def paint_floor(attrs):
    """The upper side of the lower jaw: white gums, pink in the middle, darker in the throat."""
    a, b, whole = (attrs[..., i] for i in range(3))
    across = b / np.maximum(whole, 0.05)  # 0 in the middle, 1 at the gum
    colour = mix(np.broadcast_to(np.array(WHITE, float), (*a.shape, 3)), (208, 160, 154), 0.75 * step(0.72, 0.25, across) * step(1, 5, a))
    colour = mix(colour, (136, 84, 84), step(20, 29, a))
    return colour * (0.95 + 0.10 * noise(a * 0.6, b * 0.8, 89))[..., None]


def paint_blade(name, attrs, blade):
    p, q = attrs[..., 0], attrs[..., 1]
    a, b = p * LENGTH, q * LENGTH
    edge, _ = paintkit.polyline_distance(p, q, [point / LENGTH for point in blade.outline])
    under, fluke = name.endswith("_under"), name.startswith("fluke")
    colour = np.broadcast_to(np.array((112, 105, 102) if under else (86, 81, 79), float), (*p.shape, 3)).copy()
    colour *= soft(a + 30, b, 101 if fluke else 107)[..., None]
    # shallow furrows run from the root to the rear edge
    streak = np.arctan2(p + 0.02, -(q + 0.86)) * 26 if fluke else (b + 0.22 * a) * 1.1
    colour *= (1 + 0.075 * (noise(streak, a * 0.10, 103) - 0.5) * 2 * step(0.0, 0.02, edge))[..., None]
    if fluke:
        colour *= (1 - 0.10 * step(0.030, 0.0, p) * step(-0.985, -0.95, q))[..., None]
        rear = step(0.0085, 0.0010, edge + 0.004 * (noise(a * 0.7, b * 0.7, 109) - 0.4)) * (q < -0.99) * step(0.122, 0.100, p)
        colour = mix(colour, (150, 143, 138), 0.45 * rear)
        colour = mix(colour, PALE, 0.30 * scratches(a, -b, (3, 21, 162, 180), 131 if under else 113, 11, (4, 13), 0.17, turn=0.8, lean=0.9))
    else:
        colour = mix(colour, (142, 135, 130), 0.35 * step(0.0045, 0.0008, edge) * (p > 0.02))
        colour *= (1 - 0.16 * step(0.012, -0.004, p))[..., None]
        colour = mix(colour, PALE, 0.30 * scratches(a, b, (2, 14, -4, 3), 127, 5, (2, 6), 0.18, turn=0.6))
    return colour


def paint(faces, shape, male):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        colour[box][mask[box]] = painter(attrs[box])[mask[box]]
        alpha[mask] = True
    show("skin", lambda attrs: paint_skin(attrs, shape, male))
    show("front", lambda attrs: paint_front(attrs, shape, male))
    show("blow", lambda attrs: paint_blow(attrs, shape, male))
    show("eye", paint_eye)
    show("jaw", paint_jaw)
    show("floor", paint_floor)
    show("hump", paint_hump)
    for island in ("fluke", "fluke_under", "flipper", "flipper_under"):
        show(island, lambda attrs: paint_blade(island, attrs, FLUKE if island.startswith("fluke") else FLIPPER))
    show("teeth", lambda attrs: paintkit.ramp(attrs[..., 1], [0, 0.3, 1], [(196, 176, 152), (232, 222, 200), (246, 241, 228)]))
    return paintkit.bleed(colour, alpha, 2)


# ---------------------------------------------------------------------------------------------
# Animations. Whales beat their flukes up and down, and nothing this heavy moves quickly.

CHAIN = ("body", "rear", "tail", "caudal_fin")
ENDS = (0.0, *JOINTS, 1.0)
GAPE = 56


def undulate(clip, amplitude, wave, share=1.0, rest=(0, 0, 0, 0), lag=0.0):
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
        clip.rotate(bone, lambda phase, i=index: (rest[i] + heading(i, phase) - (heading(i - 1, phase) if i else 0), 0, 0))
    clip.track("root", "position", lambda phase: (0, LENGTH * np.interp(0.34, [0, JOINTS[0]], [swing(0.0, phase), swing(JOINTS[0], phase)]), 0))


def animations():
    clips, sine = {}, animkit.sine
    both = (("right", 1), ("left", -1))
    swing = ([0, 0.25, 0.54, 0.73, 0.868, 1.0], [0.0050, 0.0030, 0.0110, 0.0340, 0.0620, 0.0930])

    # Gliding: the flukes hardly stir, the flippers scull.
    idle = animkit.Clip(7.0, 42)
    undulate(idle, swing, 1.5, 0.20)
    for side, sign in both:
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (3.5 * sine(phase, 1, 60), 0, s * 4.0 * sine(phase, 1, 20 + 25 * s)))
    idle.rotate("jaw", lambda phase: (0.6 + 0.6 * sine(phase, 1, 90), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(3.0, 40)
    undulate(swim, swing, 1.5, 0.95, lag=18)
    for side, sign in both:
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (1.5 * sine(phase, 1, 90), s * 8, s * 2.5 * sine(phase, 1, 200)))
    clips["swim"] = swim

    dart = animkit.Clip(1.6, 40)
    undulate(dart, swing, 1.5, 1.30, lag=14)
    for side, sign in both:
        dart.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 34, s * (-8 + 1.5 * sine(phase, 1, 200))))
    clips["dart"] = dart

    # Stranded, upright on its belly: the tail rests on the ground, is lifted with an effort and sinks back; a heavy
    # breath swells the body in between.
    flop = animkit.Clip(5.0, 50)

    def effort(phase, delay=0.0):
        p = (phase - delay) % 1.0
        return np.sin(np.pi * p / 0.55) ** 2 if p < 0.55 else 0.0

    def breath(phase):
        return np.sin(np.pi * ((phase - 0.55) % 1.0) / 0.45) ** 2 if (phase - 0.55) % 1.0 < 0.45 else 0.0
    for bone, rest, lift, delay in (("rear", -7.0, 5.5, 0.0), ("tail", -9.0, 10.0, 0.04), ("caudal_fin", 11.0, -10.0, 0.09)):
        flop.rotate(bone, lambda phase, r=rest, f=lift, l=delay: (r + f * effort(phase, l), 0, 0))
    flop.rotate("body", lambda phase: (-0.6 * effort(phase, 0.02), 0, 0))
    flop.track("root", "scale", lambda phase: (1 + 0.018 * breath(phase), 1 + 0.018 * breath(phase), 1))
    flop.track("root", "position", lambda phase: (0, 0.018 * breath(phase) * 0.1 * LENGTH, 0))
    flop.rotate("jaw", lambda phase: (2 + 7 * breath(phase) + 2 * effort(phase), 0, 0))
    for side, sign in both:
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (4 - 9 * effort(phase, 0.03)), s * (14 + 3 * effort(phase, 0.03))))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", whale.json(bounds=(14, 7, 1.0)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for file, faces, shape in ((NAME, hers, HER), (f"{NAME}_male", his, HIM)):
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(faces) if args.layout else paint(faces, shape, shape is HIM)))
        check_layout(faces)
