"""Spiny spider crab (Maja brachydactyla): model, textures and animations.

    python tools/species/spiny_spider_crab.py            writes the asset files
    python tools/species/spiny_spider_crab.py --layout   writes textures that show the layout instead

One with a carapace 12 cm wide without its spines, at real size, 16 units to the block, so 1.92 units. It stands on the
ground, y = 0, on round legs of moderate length, its shell a high dome with two horns in front and a row of spines on either side.

All measures below are shares of the width of the carapace: x to the side, y up, and z from the tip of the horns
backwards; `place` turns them into units of the model. Outline, spines and legs after photographs of shells and living
animals. Every limb is a chain of stiff pieces. The animations say where feet, body and claws are; `Leg.solve` finds the
joints, so that a foot on the ground stays where it is while the body moves over it.

Grown males have claws longer than any leg and held out in a bow, females claws as thin as their legs. The joints lie
elsewhere, so the male has claws of his own: the bones `great_claw_…` are his, and carry faces only on their children `_male`,
while the `_male` children of the bones `claw_…` are empty and hide hers. His own texture has the narrow tail below.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "spiny_spider_crab"
WIDTH, HEIGHT = 256, 256
SIZE = 1.92                 # width of the carapace in units
MIDDLE = 0.62               # where the middle of the animal lies, behind the tips of the horns
DENSITY = 100               # texels to the width of the carapace


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, z):
    return SIZE * np.array([x, y, z - MIDDLE])


# ---------------------------------------------------------------------------------------------
# Body. Points of the right half; the left mirrors them. The dome rises over the rim in three steps: A, B and the crown.

SHELL_POINTS = {
    "r0": (0, 0.520, 0.170), "r1": (0.100, 0.525, 0.155), "r2": (0.160, 0.512, 0.225), "r3": (0.222, 0.503, 0.310), "r4": (0.302, 0.493, 0.415),
    "r5": (0.385, 0.483, 0.525), "r6": (0.455, 0.473, 0.645), "r7": (0.496, 0.463, 0.775), "r8": (0.490, 0.453, 0.905), "r9": (0.428, 0.443, 1.025),
    "r10": (0.312, 0.435, 1.118), "r11": (0.165, 0.430, 1.172), "r12": (0, 0.428, 1.190),
    "A0": (0, 0.632, 0.240), "A1": (0.105, 0.625, 0.255), "A2": (0.195, 0.640, 0.370), "A3": (0.296, 0.672, 0.490), "A4": (0.400, 0.682, 0.635),
    "A5": (0.442, 0.672, 0.790), "A6": (0.412, 0.654, 0.930), "A7": (0.285, 0.620, 1.062), "A8": (0.140, 0.600, 1.122), "A9": (0, 0.594, 1.138),
    "B0": (0, 0.792, 0.385), "B1": (0.120, 0.772, 0.405), "B2": (0.232, 0.812, 0.585), "B3": (0.292, 0.838, 0.755), "B4": (0.245, 0.792, 0.940),
    "B5": (0.108, 0.748, 1.035), "B6": (0, 0.742, 1.045),
    "C0": (0, 0.898, 0.545), "C1": (0.112, 0.868, 0.590), "D0": (0, 0.866, 0.705), "D1": (0.125, 0.852, 0.715), "E0": (0, 0.892, 0.820), "E1": (0.112, 0.862, 0.850)}
RIM = [SHELL_POINTS[f"r{i}"] for i in range(13)]
RIM_TO_DOME = ["A0", "A1", "A1", "A2", "A3", "A3", "A4", "A5", "A6", "A7", "A7", "A8", "A9"]
DOME = ["A0 A1 B1 B0", "A1 A2 B1", "A2 A3 B2 B1", "A3 A4 B2", "A4 A5 B3 B2", "A5 A6 B3", "A6 A7 B4 B3", "A7 A8 B5 B4", "A8 A9 B6 B5",
        "B0 B1 C1 C0", "B1 B2 C1", "C0 C1 D1 D0", "B2 D1 C1", "B2 B3 D1", "D0 D1 E1 E0", "B3 E1 D1", "B3 B4 E1", "B4 B5 E1", "E0 E1 B5 B6"]

# Below: a wall that draws in from the rim, and the breastplate with the tail folded under it.
BELOW = {"u0": (0, 0.430, 0.225), "u1": (0.150, 0.420, 0.270), "u2": (0.245, 0.400, 0.400), "u3": (0.365, 0.380, 0.570), "u4": (0.420, 0.360, 0.800),
         "u5": (0.320, 0.340, 1.020), "u6": (0, 0.330, 1.100),
         "v0": (0, 0.265, 0.300), "v1": (0.120, 0.265, 0.320), "v2": (0.235, 0.250, 0.480), "v3": (0.280, 0.235, 0.720), "v4": (0.200, 0.242, 0.940),
         "v5": (0, 0.245, 0.990), "w": (0, 0.225, 0.650)}
RIM_TO_BELOW = ["u0", "u0", "u1", "u1", "u2", "u3", "u3", "u4", "u4", "u5", "u5", "u6", "u6"]
BELLY = ["u0 u1 v1 v0", "u1 u2 v2 v1", "u2 u3 v3 v2", "u3 u4 v3", "u4 u5 v4 v3", "u5 u6 v5 v4", "v0 v1 v2 w", "w v2 v3", "w v3 v4 v5"]
FACING = {"u0 u1 v1 v0", "u1 u2 v2 v1"}  # drawn on the texture as seen from the front, like the wall before the cheeks

HORN_FOOT, HORN_TIP = np.array([0.058, 0.540, 0.200]), np.array([0.124, 0.572, 0.000])
# The long spines along the front side: tip, foot, half the breadth of the foot. The first stands over the eye.
SIDE_SPINES = [((0.196, 0.585, 0.095), (0.128, 0.545, 0.215), 0.034), ((0.292, 0.550, 0.215), (0.196, 0.520, 0.290), 0.034), ((0.395, 0.548, 0.300), (0.272, 0.525, 0.385), 0.040),
               ((0.500, 0.545, 0.408), (0.362, 0.525, 0.505), 0.044), ((0.590, 0.538, 0.555), (0.440, 0.515, 0.640), 0.044), ((0.622, 0.520, 0.725), (0.476, 0.500, 0.770), 0.040),
               ((0.588, 0.500, 0.925), (0.480, 0.490, 0.900), 0.030)]
# Spines on the back: foot on the shell (across, along) and height. Those off the middle stand on both sides.
BACK_SPINES = [(0, 0.330, 0.085), (0, 0.450, 0.070), (0, 0.565, 0.085), (0, 0.815, 0.085), (0, 0.960, 0.070), (0.055, 1.120, 0.090), (0.175, 0.440, 0.060), (0.255, 0.575, 0.070),
               (0.355, 0.660, 0.075), (0.300, 0.800, 0.070), (0.405, 0.815, 0.070), (0.215, 0.960, 0.060), (0.340, 0.960, 0.065)]

CENTRE = np.array([0, 0.42, 0.68])
TOP_MIDDLE, TOP_CENTRE = 0.70, (69, 64)
BELOW_CORNER, FRONT_CORNER = (139, 2), (194, 3)

# The same from afar, of the same points.
FAR_RIM = [0, 1, 3, 5, 7, 9, 10, 12]
FAR_RIM_TO_DOME = ["A0", "A1", "B1", "A3", "A5", "A6", "A7", "A9"]
FAR_DOME = ["A0 A1 B1 C0", "B1 A3 C1 C0", "A3 A5 B3 C1", "C0 C1 E1 E0", "C1 B3 E1", "A5 A6 B3", "B3 A6 A7 E1", "E0 E1 A7 A9"]


def top_uv(name):
    """Seen from above, but with the steep flanks spread outwards, so that their texels are not stretched."""
    x, _, z = SHELL_POINTS[name]
    out = np.array([x, z - TOP_MIDDLE])
    wider = {"r": 0.170, "A": 0.055}.get(name[0], 0)
    if name in ("r0", "r1"):
        wider = 0.06
    out = out + wider * out / max(np.hypot(*out), 1e-9)
    return out * DENSITY


def add_top(mesh, names, far=False):
    """A face of the shell and its mirror image; the picture shows both sides."""
    for side in (1, -1):
        there = [np.array(SHELL_POINTS[n]) * (side, 1, 1) for n in names]
        mesh.add([place(*p) for p in there], [top_uv(n) * (side, 1) + TOP_CENTRE for n in names], outward=np.mean(there, axis=0) - (0, 0.30, 0.68), island="top",
                 attrs=[(*SHELL_POINTS[n], side, *top_uv(n) / DENSITY) for n in names], mirrored=far)


def add_plate(mesh, island, points, far=False):
    """A face below the rim and its mirror image, with one picture for both."""
    for side in (1, -1):
        there = [np.array(p) * (side, 1, 1) for p in points]
        uvs = [(BELOW_CORNER[0] + p[0] * DENSITY, BELOW_CORNER[1] + (p[2] - 0.15) * DENSITY) if island == "below" else
               (FRONT_CORNER[0] + p[0] * DENSITY, FRONT_CORNER[1] + (0.53 - p[1]) * DENSITY) for p in points]
        mesh.add([place(*p) for p in there], uvs, outward=np.mean(there, axis=0) - CENTRE, island=island, attrs=[tuple(p) for p in there], mirrored=far or side < 0)


PATCHES = {"eye": (246, 3, 9, 8), "stalk": (246, 13, 9, 4), "feeler": (248, 19, 3, 22), "thorn": (234, 3, 9, 11), "spine": (234, 16, 11, 18), "horn": (195, 38, 13, 26),
           "weed_0": (193, 68, 28, 26), "weed_1": (225, 68, 28, 26), "weed_2": (193, 98, 28, 26)}  # corner and size


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


def surface(x, z):
    """Height and normal of the shell above a place."""
    names = [f"{a} {b} {c}".split() for a, b, c in ((f"r{i}", f"r{i + 1}", RIM_TO_DOME[i]) for i in range(12))]
    names += [n for q in DOME for n in ([q.split()[:3], [q.split()[0], *q.split()[2:]]] if len(q.split()) == 4 else [q.split()])]
    names += [[f"r{i + 1}", RIM_TO_DOME[i + 1], RIM_TO_DOME[i]] for i in range(12)]
    for three in names:
        a, b, c = (np.array(SHELL_POINTS[n]) for n in three)
        flat = np.array([[b[0] - a[0], c[0] - a[0]], [b[2] - a[2], c[2] - a[2]]])
        if abs(np.linalg.det(flat)) < 1e-9:
            continue
        s, t = np.linalg.solve(flat, (abs(x) - a[0], z - a[2]))
        if s >= -1e-6 and t >= -1e-6 and s + t <= 1 + 1e-6:
            normal = unit(np.cross(b - a, c - a))
            return a + s * (b - a) + t * (c - a), normal if normal[1] > 0 else -normal
    raise ValueError((x, z))


def add_cone(mesh, look, foot, tip, radius, sides, turn=0.0, flat=1.0):
    """A spine of three or four sides, its open foot a little under the shell."""
    along = unit(tip - foot)
    a = unit(np.cross(along, (0, 1, 0.02)))
    b = np.cross(a, along)
    ring = [foot + radius * (np.cos(t) * a + flat * np.sin(t) * b) for t in np.radians(turn + np.arange(sides) * 360 / sides)]
    for i in range(sides):
        mesh.add([place(*ring[i]), place(*ring[(i + 1) % sides]), place(*tip)], patch(look, [(0, 1), (1, 1), (0.5, 0)]), inside=place(*(foot + 0.3 * (tip - foot))), island=look, mirrored=True)


# Tufts of weed that grow on it: picture, foot on the shell, heading of the sheet, breadth, height. Not alike on both sides, as in life.
WEEDS = [("weed_0", 0.215, 0.70, 20, 0.29, 0.25), ("weed_1", -0.225, 0.84, 105, 0.27, 0.22), ("weed_2", -0.300, 0.62, -35, 0.27, 0.24), ("weed_1", 0.265, 0.94, 70, 0.25, 0.20), ("weed_2", 0.075, 0.38, -15, 0.25, 0.20)]
LEG_WEEDS = {"leg_right_1": ("weed_2", 0.62), "leg_left_2": ("weed_0", 0.55), "leg_left_1": ("weed_1", 0.72), "leg_right_3": ("weed_1", 0.60)}


def add_weed(mesh, look, foot, along, up, breadth, height):
    """One sheet; its foot is under the skin on which it grows."""
    a, u = SIZE * breadth / 2 * unit(along), SIZE * height * unit(up)
    low = foot - 0.06 * u
    mesh.add([low - a, low + a, low + a + u, low - a + u], patch(look, [(0, 1), (1, 1), (1, 0), (0, 0)]), island=look, mirrored=True)


def add_shell_weed(mesh, weed):
    look, x, z, turn, breadth, height = weed
    point, normal = surface(x, z)
    side = np.sign(x)
    along = np.array([np.cos(np.radians(turn)), 0, np.sin(np.radians(turn))])
    normal = normal * (side, 1, 1)
    add_weed(mesh, look, place(*(point * (side, 1, 1))), along - normal * np.dot(along, normal), normal + (0, 0.5, 0.15), breadth, height)


def add_body(mesh):
    for i in range(12):
        add_top(mesh, [f"r{i}", f"r{i + 1}", RIM_TO_DOME[i + 1], RIM_TO_DOME[i]])
        add_plate(mesh, "front" if i < 4 else "below", [RIM[i], RIM[i + 1], BELOW[RIM_TO_BELOW[i + 1]], BELOW[RIM_TO_BELOW[i]]])
    for names in DOME:
        add_top(mesh, names.split())
    for names in BELLY:
        add_plate(mesh, "front" if names in FACING else "below", [BELOW[n] for n in names.split()])
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        add_cone(mesh, "horn", HORN_FOOT * flip, HORN_TIP * flip, 0.056, 4, 45)
        for tip, foot, half in SIDE_SPINES:
            add_cone(mesh, "spine", np.array(foot) * flip, np.array(tip) * flip, 1.05 * half, 3, 90)
        for x, z, height in BACK_SPINES:
            if x or side > 0:
                point, normal = surface(x, z)
                lean = normal + (0, 0.35, 0) + ((0, 0, 0.8) if z > 1.1 else (0, 0, 0))
                add_cone(mesh, "thorn", (point - 0.008 * normal) * flip, (point + height * unit(lean)) * flip, 0.034, 3, 90)
        foot = np.array([0.112, 0.500, 0.180])  # the feelers beside the horns
        points = [foot, foot + (0.018, 0.004, 0), foot + (0.075, 0.075, -0.215)]
        mesh.add([place(*(p * flip)) for p in points], patch("feeler", [(0, 1), (1, 1), (0.5, 0)]), outward=(0, 1, 0.4), island="feeler", mirrored=True)
    for weed in WEEDS:
        add_shell_weed(mesh, weed)


def add_far_body(mesh):
    for i in range(len(FAR_RIM) - 1):
        add_top(mesh, [f"r{FAR_RIM[i]}", f"r{FAR_RIM[i + 1]}", FAR_RIM_TO_DOME[i + 1], FAR_RIM_TO_DOME[i]], far=True)
    for names in FAR_DOME:
        add_top(mesh, names.split(), far=True)
    below = [BELOW[n] for n in ("v0", "v2", "v4", "v5")]
    add_plate(mesh, "front", [RIM[0], RIM[3], below[1], below[0]], far=True)
    for i, end, a, b in ((3, 7, 1, 1), (7, 9, 1, 2), (9, 12, 2, 3)):
        add_plate(mesh, "below", [RIM[i], RIM[end], below[b], below[a]], far=True)
    add_plate(mesh, "below", below, far=True)
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for look, tip, foot, half in [("horn", HORN_TIP, HORN_FOOT, 0.050)] + [("spine", *spine) for spine in SIDE_SPINES[1:6]]:
            tip, foot = np.array(tip), np.array(foot)
            across = 1.1 * half * unit(np.cross(tip - foot, (0, 1, 0)))
            mesh.add([place(*(p * flip)) for p in (foot - across, foot + across, tip)], patch(look, [(0, 1), (1, 1), (0.5, 0)]), outward=(0, 1, 0), island=look, mirrored=True)
    for weed in WEEDS[:3]:
        add_shell_weed(mesh, weed)


EYE_ROOT, EYE_TIP = np.array([0.150, 0.508, 0.225]), np.array([0.212, 0.540, 0.172])


def add_eye(mesh, side, far=False):
    """A small dark egg on a short stalk, in its socket between the spine above and the one behind."""
    foot, tip = place(*(EYE_ROOT * (side, 1, 1))), place(*(EYE_TIP * (side, 1, 1)))
    along = unit(tip - foot)
    a = unit(np.cross(along, (0, 0, 1)))
    b = np.cross(along, a)

    def ring(share, radius):
        return [foot + share * (tip - foot) + SIZE * radius * (np.cos(t) * a + np.sin(t) * b) for t in np.radians([20, 110, 200, 290])]
    root, wide, middle = ring(0, 0.020), ring(0.55, 0.031), (foot + tip) / 2
    for i in range(4):
        j = (i + 1) % 4
        if not far:
            mesh.add([root[i], root[j], wide[j], wide[i]], patch("stalk", [(0, 1), (1, 1), (1, 0), (0, 0)]), inside=middle, island="stalk", mirrored=True)
        mesh.add([wide[i], wide[j], tip], patch("eye", [(0, 1), (1, 1), (0.5, 0)]), inside=middle, island="eye", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Limbs, round, of five sides with one edge above; simpler ones of four.

def section(point, along, up, high, wide, sides=5):
    up = unit(up - along * np.dot(up, along))
    side = np.cross(along, up)
    return np.array([point + high * np.cos(t) * up + wide * np.sin(t) * side for t in np.arange(sides) * 2 * np.pi / sides])


def add_tube(mesh, island, rings, spots, corner, breadth, first, far=False):
    """Skin over rings of five corners. `spots` says how far along the limb each ring lies on the texture; across,
    the picture runs from the upper edge to the lower side, the same on both flanks. From afar two sheets, a roof with the picture of the upper side."""
    sides = [(0, 1, 0, 0.4), (1, 2, 0.4, 0.8), (2, 3, 0.8, 1.0), (4, 3, 0.4, 0.8), (0, 4, 0, 0.4)] if not far else [(0, 1, 0, 0.6), (0, 3, 0, 0.6)]
    for i in range(len(rings) - 1):
        middle = (rings[i].mean(axis=0) + rings[i + 1].mean(axis=0)) / 2
        for number, (k, m, q0, q1) in enumerate(sides):
            ends = [(i, k, q0), (i + 1, k, q0), (i + 1, m, q1), (i, m, q1)]
            mesh.add([rings[r][c] for r, c, _ in ends], [(corner[0] + spots[r] * DENSITY, corner[1] + q * breadth) for r, _, q in ends], inside=middle,
                     island=island, attrs=[(spots[r], q) for r, _, q in ends], mirrored=bool(not first or number > 2 or far))


#        hip              heading of the thigh and of the shin, length, height of the knee, thickness
LEGS = {1: ((0.320, 0.350, 0.555), -21, -30, 1.00, 0.790, 1.00),
        2: ((0.350, 0.345, 0.695), -2, -4, 0.95, 0.770, 0.97),
        3: ((0.335, 0.340, 0.835), 21, 30, 0.88, 0.730, 0.92),
        4: ((0.250, 0.335, 0.960), 48, 62, 0.78, 0.660, 0.84)}
THIGH, SHIN = 0.88, 1.10
UPPER_CORNER, LOWER_CORNER, LEG_BREADTH = ((3, 132), (106, 132)), ((3, 154), (120, 154)), 18


def heading(degrees):
    """From the crab's right (0) towards its tail (90)."""
    return np.array([np.cos(np.radians(degrees)), 0, np.sin(np.radians(degrees))])


class Leg:
    def __init__(self, number, side):
        hip, out, on, size, knee, thick = LEGS[number]
        self.number, self.side, self.size, self.thick = number, side, size, thick
        flip = np.array([side, 1, 1])
        self.hip = place(*hip)
        rise = SIZE * (knee - hip[1])
        thigh, shin = SIZE * THIGH * size, SIZE * SHIN * size
        self.knee = self.hip + np.sqrt(thigh ** 2 - rise ** 2) * heading(out) + (0, rise, 0)
        self.foot = self.knee + np.sqrt(shin ** 2 - self.knee[1] ** 2) * heading(on) - (0, self.knee[1], 0)
        self.hip, self.knee, self.foot = self.hip * flip, self.knee * flip, self.foot * flip
        a, b = self.knee - self.hip, self.foot - self.knee
        self.thigh, self.shin = np.linalg.norm(a), np.linalg.norm(b)
        self.hinge = unit(np.cross(a, b))
        self.name = f"leg_{'right' if side > 0 else 'left'}_{number}"

    def solve(self, foot, hip):
        """How thigh and shin are turned, in the space of the model, when the foot stands there."""
        way = foot - hip
        far = min(np.linalg.norm(way), 0.999 * (self.thigh + self.shin))
        e = unit(way)
        rest = self.foot - self.hip
        yaw = np.arctan2(way[2], way[0]) - np.arctan2(rest[2], rest[0])
        n = about((0, -1, 0), np.degrees(yaw)) @ self.hinge
        n = unit(n - e * np.dot(e, n))
        cos = np.clip((self.thigh ** 2 + far ** 2 - self.shin ** 2) / (2 * self.thigh * far), -1, 1)
        knee = self.thigh * (cos * e + np.sqrt(1 - cos ** 2) * np.cross(e, n))
        shin = far * e - knee
        return self.turned(knee, shin, n)

    def fold(self, hip, out, rise, on):
        """The same when the thigh points to `out` and rises by some degrees, and the shin lies towards `on` on the ground."""
        up = np.sin(np.radians(rise))
        thigh = self.thigh * (np.sqrt(1 - up ** 2) * heading(out) + (0, up, 0))
        low = hip[1] + thigh[1]
        shin = np.sqrt(self.shin ** 2 - low ** 2) * heading(on) - (0, low, 0)
        thigh, shin = thigh * (self.side, 1, 1), shin * (self.side, 1, 1)
        return self.turned(thigh, shin, np.cross(thigh, shin))

    def turned(self, thigh, shin, hinge):
        return frame(thigh, hinge) @ frame(self.knee - self.hip, self.hinge).T, frame(shin, hinge) @ frame(self.foot - self.knee, self.hinge).T

    def rings(self, sides=5):
        """Thigh, and shin with wrist and claw: its first ring is a cuff over the end of the thigh, however the knee bends."""
        s = SIZE * self.thick
        up = np.array([0, 1.0, 0])
        a, b = unit(self.knee - self.hip), unit(self.foot - self.knee)
        out = np.cross(self.hinge, b)
        out = out if out[1] > 0 else -out     # the side of the bow
        upper = [section(self.hip + share * (self.knee - self.hip), a, up, s * h, s * w, sides) for share, h, w in ((-0.03, 0.060, 0.056), (0.45, 0.078, 0.072), (1.0, 0.056, 0.055))]
        upper[-1] = section(self.knee, a, out, 0.056 * s, 0.055 * s, sides)
        lower = [section(self.knee - 0.045 * s * a, unit(3 * a + b), out, 0.071 * s, 0.069 * s, sides)]
        if sides == 5:
            lower += [section(self.knee + 0.014 * s * unit(b - a), unit(a + b), out, 0.080 * s, 0.072 * s, sides)]
        lower += [section(self.knee + self.shin * share * b + SIZE * self.size * bow * out, unit(b + tilt * out), out, s * h, s * w, sides)
                  for share, bow, tilt, h, w in ((0.42, 0.060, 0.15, 0.067, 0.062), (0.68, 0.075, -0.2, 0.045, 0.042))]
        return upper, lower + [np.repeat([self.foot], sides, axis=0)]


UPPER_SPOTS, LOWER_SPOTS = (0.0, 0.42, 0.88), (0.0, 0.05, 0.45, 0.74, 1.10)


def add_leg(model, leg):
    variant, first = (leg.number + 1) % 2, leg.side > 0 and leg.number in (2, 3)
    upper, lower = leg.rings()
    thigh = model.bone(leg.name, "body", leg.hip)
    shin = model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    add_tube(thigh, f"upper_{variant}", upper, UPPER_SPOTS, UPPER_CORNER[variant], LEG_BREADTH, first)
    add_tube(shin, f"lower_{variant}", lower, LOWER_SPOTS, LOWER_CORNER[variant], LEG_BREADTH, first)
    if leg.name in LEG_WEEDS:
        look, share = LEG_WEEDS[leg.name]
        along = unit(leg.knee - leg.hip)
        point = leg.hip + share * (leg.knee - leg.hip) + (0, 0.032 * SIZE, 0)
        add_weed(thigh, look, point, along, np.array([0, 1.0, 0]) - 0.6 * along, 0.24, 0.19)
    upper, lower = leg.rings(4)
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()

    def roof(ring_):  # its eaves lie a little lower than the flanks, as nothing closes it from below
        return np.array([ring_[0], ring_[1] + 0.35 * (ring_[2] - ring_[0]) / 2, ring_[2], ring_[3] + 0.35 * (ring_[2] - ring_[0]) / 2])
    add_tube(thigh, f"upper_{variant}", [roof(upper[1] + 0.9 * (upper[0].mean(axis=0) - upper[1].mean(axis=0))), roof(upper[2])], (0.01, 0.88), UPPER_CORNER[variant], LEG_BREADTH, False, far=True)
    add_tube(shin, f"lower_{variant}", [roof(lower[0]), roof(lower[2]), lower[3]], (0.0, 0.74, 1.10), LOWER_CORNER[variant], LEG_BREADTH, False, far=True)


# A claw: arm and wrist are one piece, the hand with its fixed finger another, the movable finger the third.
class Build:
    """Joints and measures of a claw of one sex. Hand and fingers: along, upper and lower edge, half thickness."""

    def __init__(self, bone, look, elbow, wrist, along, thick, spots, palm, fixed, fixed_tip, moving, moving_tip, arm, hands, breadth):
        self.bone, self.look, self.elbow, self.wrist, self.along, self.thick, self.spots = bone, look, elbow, wrist, unit(along), thick, spots
        self.palm, self.fixed, self.fixed_tip, self.moving, self.moving_tip = palm, fixed, fixed_tip, moving, moving_tip
        self.arm_corner, self.hand_corners, self.arm_breadth = arm, hands, breadth
        self.top = max(p[1] for p in (*palm, *moving)) + 0.01
        self.length = fixed_tip[0]


SHOULDER = (0.250, 0.360, 0.400)
HAND_UP = (0, 1, -0.35)
FEMALE = Build("claw", "her", (0.590, 0.440, 0.155), (0.655, 0.425, 0.010), (-0.56, -0.36, -0.75), 0.74, (0.0, 0.36, 0.52, 0.66),
               [(-0.022, 0.036, -0.036, 0.032), (0.170, 0.066, -0.060, 0.050), (0.400, 0.060, -0.058, 0.042)],
               [(0.385, -0.004, -0.057, 0.034), (0.540, -0.026, -0.055, 0.023)], (0.690, -0.018),
               [(0.370, 0.060, 0.006, 0.031), (0.540, 0.058, 0.024, 0.023)], (0.685, -0.002), (162, 233), {"out": (3, 232), "in": (82, 232)}, 16)
MALE = Build("great_claw", "his", (0.850, 0.550, -0.070), (0.955, 0.530, -0.290), (-0.46, -0.24, -0.85), 1.0, (0.0, 0.64, 0.82, 1.05),
             [(-0.030, 0.078, -0.070, 0.062), (0.290, 0.130, -0.112, 0.092), (0.650, 0.120, -0.112, 0.076)],
             [(0.620, -0.006, -0.110, 0.060), (0.870, -0.046, -0.104, 0.040)], (1.130, -0.036),
             [(0.600, 0.119, 0.012, 0.054), (0.870, 0.112, 0.044, 0.040)], (1.120, -0.004), (3, 176), {"out": (3, 204), "in": (124, 204)}, 24)


class Claw:
    def __init__(self, side, build):
        self.side, self.build = side, build
        self.flip = np.array([side, 1, 1])
        self.shoulder, self.elbow, self.wrist = (place(*p) for p in (SHOULDER, build.elbow, build.wrist))
        self.size = SIZE
        self.along = build.along
        self.up = unit(np.array(HAND_UP) - self.along * np.dot(HAND_UP, self.along))
        self.out = np.cross(self.up, self.along)  # away from the mouth
        if self.out[2] > 0:
            self.out = -self.out
        self.name = f"{build.bone}_{'right' if side > 0 else 'left'}"

    def at(self, a, b, c):
        """A point of the hand: along it, up, and towards its outer face."""
        return (self.wrist + self.size * (a * self.along + b * self.up + c * self.out)) * self.flip

    def axes(self):
        """Along the hand and towards the movable finger, in the space of the model."""
        return self.along * self.flip, self.up * self.flip

    def reach(self):
        return (self.wrist - self.shoulder) * self.flip


def add_hand_face(claw, points):
    """Seen on the texture from the side on which it lies."""
    look = "out" if np.mean(points, axis=0)[2] > 0 else "in"
    x, y = claw.build.hand_corners[look]
    return [claw.at(*p) for p in points], [(x + 4 + a * DENSITY, y + (claw.build.top - b) * DENSITY) for a, b, _ in points], f"{claw.build.look}_hand_{look}"


def add_claw(model, claw):
    b_, male = claw.build, claw.build is MALE
    first = claw.side > 0
    names = [claw.name, f"{claw.name}_hand", f"{claw.name}_finger"]
    arm, hand, finger = (model.bone(name, parent, pivot) for name, parent, pivot in zip(names, ["body", *names[:2]], (claw.shoulder * claw.flip, claw.wrist * claw.flip, claw.at(b_.moving[0][0] + 0.02, 0.4 * b_.moving[0][1], 0))))
    if male:  # hers have no such claws, and the bones themselves stay empty
        arm, hand, finger = (model.male.setdefault(name, Mesh()) for name in names)
    else:
        for name in names:
            model.male[name] = Mesh()
    s, t = claw.size, claw.size * b_.thick
    a, b = unit(claw.elbow - claw.shoulder), unit(claw.wrist - claw.elbow)
    up = np.array([0, 1.0, 0])
    knee = unit(a + b)
    rings = [section(claw.shoulder, a, up, 0.058 * t, 0.052 * t), section(claw.elbow - 0.075 * t * a, a, up, 0.088 * t, 0.068 * t),
             section(claw.elbow + 0.055 * t * knee, knee, up, 0.104 * t, 0.090 * t), section(claw.wrist + 0.012 * s * b, b, up, 0.062 * t, 0.056 * t)]
    rings = [r * claw.flip for r in rings]
    island = f"{b_.look}_arm"
    add_tube(arm, island, rings, b_.spots, b_.arm_corner, b_.arm_breadth, first)

    def hexagon(at, top, low, thick):
        mid, half = (top + low) / 2, (top - low) / 2
        return [(at, top, 0), (at, mid + 0.42 * half, thick), (at, mid - 0.42 * half, thick), (at, low, 0), (at, mid - 0.42 * half, -thick), (at, mid + 0.42 * half, -thick)]

    def diamond(at, top, low, thick, lean=0.5):
        return [(at, top, 0), (at, low + lean * (top - low), thick), (at, low, 0), (at, low + lean * (top - low), -thick)]

    def skin(mesh, rings_, far=False, inner=False):
        for r0, r1 in zip(rings_, rings_[1:]):
            middle = claw.at(*((np.mean(r0, axis=0) + np.mean(r1, axis=0)) / 2))
            for i in range(len(r0)):
                j = (i + 1) % len(r0)
                points = [r0[i], r1[i], r1[j], r0[j]]
                space, uvs, name = add_hand_face(claw, points)
                mesh.add(space, uvs, inside=middle, island=name, attrs=[(*p, float(inner)) for p in points], mirrored=far or not first)

    palm = [hexagon(*p) for p in b_.palm]
    skin(hand, palm)
    for half in ((0, 1, 2, 3), (3, 4, 5, 0)):
        points = [palm[-1][i] for i in half]
        space, uvs, name = add_hand_face(claw, points)
        hand.add(space, [(u - 1.5, v) for u, v in uvs], outward=claw.along * claw.flip, island=name, mirrored=True)
    skin(hand, [diamond(*p) for p in b_.fixed] + [[(*b_.fixed_tip, 0)] * 4])
    skin(finger, [diamond(*p) for p in b_.moving] + [[(*b_.moving_tip, 0)] * 4], inner=True)
    if male:
        return  # drawn like this from afar too

    far_arm, far_hand, far_finger = (model.far.setdefault(name, Mesh()) for name in names)
    add_tube(far_arm, island, [rings[0], rings[2], rings[3]], (b_.spots[0], b_.spots[2], b_.spots[3]), b_.arm_corner, b_.arm_breadth, False, far=True)
    skin(far_hand, [diamond(*p) for p in (b_.palm[0], (0.20, 0.066, -0.060, 0.050), (0.42, -0.006, -0.057, 0.034))] + [[(*b_.fixed_tip, 0)] * 4], far=True)
    for thick in (0.030, -0.030):
        space, uvs, name = add_hand_face(claw, [(0.24, 0.066, 0), (*b_.moving_tip, 0), (0.42, 0.010, thick)])
        far_finger.add(space, uvs, outward=claw.out * claw.flip * np.sign(thick), island=name, mirrored=True)


SIDES = (("left", -1), ("right", 1))
BODY = place(0, 0.38, 0.65)     # what the body turns about


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", BODY)
    add_body(body)
    model.far["body"] = Mesh()
    add_far_body(model.far["body"])
    for name, side in SIDES:
        add_eye(model.bone(f"eye_{name}", "body", place(*(EYE_ROOT * (side, 1, 1)))), side)
        model.far[f"eye_{name}"] = Mesh()
        add_eye(model.far[f"eye_{name}"], side, far=True)
    for _, side in SIDES:
        for build_ in (FEMALE, MALE):
            add_claw(model, Claw(side, build_))
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side))
    return model


# ---------------------------------------------------------------------------------------------
# Painting. `male` has the narrow tail, all else is alike.

SHELL = [(108, 60, 48), (142, 80, 60), (172, 98, 70), (192, 120, 86), (210, 148, 110)]
PALE, WHITE = (232, 190, 150), (246, 232, 212)
GROWTH = [(84, 82, 54), (122, 116, 76), (158, 148, 102)]


def line(x, z, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, z, points)[0])


def knobs(x, z, spacing, seed):
    """Rounded knobs scattered evenly: for each place how high it lies on the nearest one, how deep in the shade behind it, and a number of its own."""
    high, shade, own = np.zeros(np.shape(x)), np.zeros(np.shape(x)), np.zeros(np.shape(x))
    column, row = np.floor(x / spacing), np.floor(z / spacing)
    for dx in (-1, 0, 1):
        for dz in (-1, 0, 1):
            i, j = column + dx + 500, row + dz + 500
            px, pz = (i - 500 + 0.2 + 0.6 * cell_random(i, j, seed)) * spacing, (j - 500 + 0.2 + 0.6 * cell_random(i, j, seed + 1)) * spacing
            size = spacing * (0.24 + 0.18 * cell_random(i, j, seed + 2))
            top = step(size, 0.35 * size, np.hypot(x - px, z - pz))
            own = np.where(top > high, cell_random(i, j, seed + 3), own)
            high = np.maximum(high, top)
            shade = np.maximum(shade, step(1.7 * size, 0.7 * size, np.hypot(x - px, z - pz - 0.35 * size)))
    return high, shade * (1 - high), own


def paint_top(attrs, male):
    """Orange-red to pinkish brown, rough with pale knobs, with grey-green growth in patches and a few barnacles."""
    side, y, z = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    # Knobs and clouds are laid out on the shell unrolled, or they would run down its steep flanks in streaks.
    x, along = attrs[..., 3] * attrs[..., 4], attrs[..., 5] + TOP_MIDDLE
    wobble = 0.03 * (noise(side * 18 + 3, z * 18, 5) - 0.5)
    cloud = 0.60 * noise(x * 6 + 20, along * 6 + 9, 11) + 0.40 * noise(x * 14 + 40, along * 14, 12)
    colour = ramp(0.50 + 0.85 * (cloud - 0.5) + 0.10 * step(0.60, 0.88, y), [0.10, 0.32, 0.52, 0.74, 0.95], SHELL)
    colour = mix(colour, (196, 92, 52), 0.55 * step(0.60, 0.46, y + 0.5 * wobble))                              # the flanks a purer orange-red
    colour = mix(colour, (178, 100, 88), 0.45 * step(0.52, 0.74, noise(x * 5 + 31, along * 5, 17)))                 # some patches pinker
    # shallow furrows round the stomach and the heart
    for points, width, depth in (([(0.170, 0.430), (0.170, 0.540), (0.130, 0.640), (0.140, 0.740), (0.155, 0.850), (0.110, 0.940), (0, 0.960)], 0.050, 0.50),
                                 ([(0.130, 0.690), (0, 0.700)], 0.045, 0.42), ([(0.170, 0.430), (0.250, 0.420), (0.310, 0.420)], 0.040, 0.36)):
        colour = mix(colour, (88, 50, 42), depth * line(side + wobble, z + wobble, points, width))
    grown = noise(x * 5.2 + 60, along * 5.2 + 13, 21) * 0.65 + noise(x * 13 + 7, along * 13 + 80, 22) * 0.35
    grown = step(0.50, 0.60, grown + 0.05 * step(0.62, 0.85, y))
    colour = mix(colour, ramp(noise(x * 22 + 5, along * 22, 23), [0.2, 0.5, 0.8], GROWTH), 0.74 * grown)
    high, shade, own = knobs(x, along, 0.066, 31)
    colour = mix(colour, colour * (0.70, 0.64, 0.62), 0.62 * shade)
    colour = mix(colour, ramp(own, [0, 0.6, 1], [(206, 120, 82), (224, 160, 118), PALE]), high * (0.62 - 0.22 * grown))
    for i, (px, pz) in enumerate([(0.10, 0.66), (0.140, 0.62), (-0.27, 0.50), (-0.09, 0.90), (0.36, 0.76), (-0.33, 1.00)]):  # barnacles
        away = np.hypot(x - px, along - pz)
        size = 0.018 + 0.007 * float(cell_random(i, 3, 44))
        colour = mix(colour, (214, 198, 172), 0.75 * step(size + 0.006, size - 0.004, away))
        colour = mix(colour, (142, 114, 92), 0.6 * step(0.011, 0.005, away))
    grain = cell_random(np.floor(x * DENSITY + 200), np.floor(along * DENSITY), 37)
    colour = colour + ((grain > 0.86) * 9.0 - (grain < 0.14) * 7.0)[..., None]
    rim = polyline_distance(side, z, [(p[0], p[2]) for p in RIM])[0]
    return mix(colour, PALE, 0.35 * step(0.016, 0.006, rim) * (0.4 + 0.6 * cell_random(np.floor(side * 40), np.floor(z * 40), 41)))


def tail_width(z, male):
    """Half the breadth of the tail folded under the breast: a narrow tongue in males, a round lid in females."""
    if male:
        return np.interp(z, (0.40, 0.44, 0.66, 0.86, 0.92, 1.10), (0.012, 0.045, 0.062, 0.100, 0.115, 0.100))
    return 0.255 * np.sqrt(np.clip(1 - ((z - 0.72) / 0.335) ** 2, 0, 1))


def paint_below(attrs, male):
    """Pale orange with the furrows of the breastplate; her lid is deep red with white dots and a pale ridge."""
    x, y, z = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    colour = mix(np.full((*x.shape, 3), (226, 172, 122.0)), (204, 134, 88), noise(x * 12, z * 12, 51))
    flat = step(0.32, 0.29, y)
    for i, at in enumerate((0.42, 0.53, 0.64, 0.76, 0.88)):  # plates, one for each pair of limbs
        colour = mix(colour, (142, 86, 58), 0.6 * flat * line(x, z, [(0.05, at + 0.012), (0.30, at - 0.045 + 0.03 * i)], 0.014))
    half, front = tail_width(z, male), 0.41 if male else 0.395
    tail = (z > front) & (x < half) & (y < 0.335)
    high, _, _ = knobs(x, z, 0.045, 57)
    if male:
        colour = mix(colour, (236, 188, 142), 0.8 * tail)
    else:
        colour = mix(colour, ramp(noise(x * 9, z * 9, 58), [0.2, 0.8], [(150, 48, 40), (186, 72, 50)]), 0.92 * tail)
        colour = mix(colour, (236, 184, 156), 0.62 * tail * high)
        colour = mix(colour, (238, 200, 158), 0.85 * tail * step(0.040, 0.025, x + 0.010 * np.sin(z * 60)))
    colour = mix(colour, (108, 58, 42), 0.75 * (z > front - 0.01) * (y < 0.335) * step(0.016, 0.006, np.abs(x - half)) * (half > 0))
    for at in (0.50, 0.58, 0.66, 0.74, 0.82, 0.91):
        colour = mix(colour, (122, 62, 46), 0.50 * tail * step(0.011, 0.004, np.abs(z - at - 0.10 * x)))
    wall = step(0.365, 0.430, y + 0.05 * (noise(x * 20, z * 20, 53) - 0.5))
    flank = mix(np.full((*x.shape, 3), (186, 100, 62.0)), (134, 76, 54), noise(x * 16, z * 16, 54))
    flank = mix(flank, GROWTH[1], 0.55 * step(0.55, 0.70, noise(x * 9 + 4, z * 9, 56)))
    high, shade, _ = knobs(z, y * 1.4, 0.060, 59)
    colour = mix(colour, mix(mix(flank, (96, 56, 44), 0.4 * shade), PALE, 0.5 * high), 0.90 * wall)
    grain = cell_random(np.floor(x * DENSITY), np.floor(z * DENSITY), 55)
    return colour * (1 + 0.05 * (grain - 0.5))[..., None]


def paint_front(attrs, male):
    """The face: the outer jaws like two doors, brown hairy cheeks, and the shadow under the horns."""
    x, y = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (196, 116, 74.0)), (156, 88, 60), noise(x * 16, y * 16, 61))
    colour = mix(colour, GROWTH[1], 0.45 * step(0.5, 0.7, noise(x * 11 + 8, y * 11, 63)))
    doors = (x < 0.098) & (y < 0.412)
    colour = mix(colour, (224, 158, 108), 0.85 * doors)
    for points, width, depth in (([(0, 0.25), (0, 0.415)], 0.012, 0.8), ([(0.100, 0.25), (0.100, 0.400), (0.066, 0.418), (0, 0.418)], 0.014, 0.8),
                                 ([(0.064, 0.25), (0.066, 0.410)], 0.010, 0.5), ([(0.0, 0.355), (0.064, 0.365)], 0.010, 0.45), ([(0.112, 0.330), (0.18, 0.385), (0.27, 0.410)], 0.014, 0.5)):
        colour = mix(colour, (92, 50, 38), depth * line(x, y, points, width))
    breast = step(0.12, 0.17, x) * step(0.385, 0.335, y)
    colour = mix(colour, mix(np.full((*x.shape, 3), (226, 172, 122.0)), (204, 134, 88), noise(x * 12, y * 12, 51)), 0.9 * breast)
    colour = mix(colour, (120, 66, 48), 0.75 * step(0.435, 0.480, y + 0.03 * (noise(x * 30, y * 30, 62) - 0.5)))
    return mix(colour, (54, 34, 30), 0.75 * step(0.050, 0.028, np.hypot(x - 0.158, y - 0.490)))  # the eye's socket


LEG_COLOURS = [(158, 70, 42), (188, 88, 50), (206, 110, 66), (222, 156, 108)]


def paint_limb(s, q, seed, joints, tip=None):
    """Reddish orange, blotched with pale yellow in large soft spots, with pale bands at the joints, bristles and a black point. q: 0 at the upper edge, 1 below."""
    colour = ramp(q + 0.20 * (noise(s * 7, q * 3, seed) - 0.5), [0.0, 0.30, 0.62, 0.92], LEG_COLOURS)
    cloud = noise(s * 9 + 5, q * 2.6, seed + 1)
    colour = mix(colour, (134, 58, 40), 0.45 * step(0.42, 0.24, cloud))
    spots = noise(s * 15 + 9, q * 4.2 + 3, seed + 2)
    colour = mix(colour, (234, 176, 118), 0.72 * step(0.62, 0.74, spots))
    colour = mix(colour, GROWTH[1], 0.50 * step(0.62, 0.76, noise(s * 6 + 2, q * 2, seed + 4)) * step(0.55, 0.25, q))
    bristles = cell_random(np.floor(s * 50), np.floor(q * 9), seed + 3)
    colour = mix(colour, (110, 62, 42), 0.32 * (bristles > 0.86))
    for at, width, strength in joints:
        colour = mix(colour, (240, 196, 142), strength * step(width, 0.35 * width, np.abs(s - at)))
        colour = mix(colour, (124, 58, 42), 0.5 * strength * step(0.022, 0.008, np.abs(s - at - 1.25 * width)))
    if tip is not None:
        colour = mix(colour, (178, 104, 56), 0.6 * step(tip - 0.36, tip - 0.20, s))
        colour = mix(colour, (44, 32, 30), 0.95 * step(tip - 0.155, tip - 0.105, s))
    return colour


def paint_arm(attrs, build_):
    """Like a leg, but set with pale knobs above."""
    s, q = attrs[..., 0], attrs[..., 1]
    elbow, end = (build_.spots[1] + build_.spots[2]) / 2, build_.spots[3]
    colour = paint_limb(s, q, 91, ((elbow - 0.03, 0.040, 0.65), (end, 0.040, 0.7)))
    high, shade, _ = knobs(s, q * 0.24, 0.055, 95)
    upper = step(0.75, 0.55, q)
    return mix(mix(colour, (112, 50, 38), 0.45 * shade * upper), (240, 200, 156), 0.65 * high * upper)


def paint_hand(attrs, outer, build_):
    """Smooth and pale orange, finely dotted; the fingers white from the knuckle on."""
    a, b, moving = attrs[..., 0], attrs[..., 1], attrs[..., 3] > 0.5
    size, knuckle = build_.length, build_.palm[2][0]
    at, top, low, _ = np.transpose(build_.palm)
    top, low = np.interp(a, at, top), np.interp(a, at, low)
    height = step(0.0, 1.0, (b - low) / (top - low))
    cloud = noise(a * 9, b * 9, 71 if outer else 72)
    colour = ramp(height + 0.35 * (cloud - 0.5), [0.0, 0.35, 0.75, 1.0], [(238, 184, 134), (228, 146, 92), (214, 118, 68), (196, 96, 56)])
    colour = mix(colour, (242, 196, 150), 0.42 * knobs(a, b, 0.050, 73)[0] * step(knuckle, knuckle - 0.12 * size, a))
    white = step(knuckle - 0.10 * size, knuckle + 0.09 * size, a + 0.06 * size * (cloud - 0.5))
    colour = mix(colour, mix(np.full((*a.shape, 3), (250, 240, 226.0)), (240, 206, 184), 0.6 * step(0.35, 0.0, (a - knuckle) / (size - knuckle))), white)
    # the gap between the fingers, with blunt teeth along both edges
    cut = np.interp(a, (build_.fixed[0][0], build_.fixed[1][0], size), (build_.fixed[0][1], build_.fixed[1][1], build_.fixed_tip[1]))
    over = np.interp(a, (build_.moving[0][0], build_.moving[1][0], build_.moving_tip[0]), (build_.moving[0][2], build_.moving[1][2], build_.moving_tip[1]))
    near = np.where(a > knuckle, np.where(moving, np.abs(b - over), np.abs(b - cut)), 1)
    colour = mix(colour, (196, 150, 126), 0.28 * step(0.018, 0.008, near) * (np.floor(a * 40) % 2 == 0))
    colour = mix(colour, (150, 70, 46), 0.35 * step(0.018, 0.008, np.abs(a - knuckle - 0.01)) * step(0.35, 0.55, height))   # the hinge
    return mix(colour, (244, 204, 154), 0.6 * step(0.045, 0.01, a))


UPPER_JOINTS, LOWER_JOINTS = ((0.88, 0.045, 0.7), (0.0, 0.06, 0.6)), ((0.0, 0.040, 0.6), (0.20, 0.035, 0.75), (0.68, 0.035, 0.7))


def painters(male):
    result = {"top": lambda m: paint_top(m, male), "below": lambda m: paint_below(m, male), "front": lambda m: paint_front(m, male)}
    for variant in (0, 1):
        result[f"upper_{variant}"] = lambda m, v=variant: paint_limb(m[..., 0], m[..., 1], 101 + 10 * v, UPPER_JOINTS)
        result[f"lower_{variant}"] = lambda m, v=variant: paint_limb(m[..., 0], m[..., 1], 131 + 10 * v, LOWER_JOINTS, LOWER_SPOTS[-1])
    for build_ in (FEMALE, MALE):
        result[f"{build_.look}_arm"] = lambda m, b=build_: paint_arm(m, b)
        for look in ("out", "in"):
            result[f"{build_.look}_hand_{look}"] = lambda m, look=look, b=build_: paint_hand(m, look == "out", b)
    return result


def every_face(model):
    return model.faces() + [face for mesh in model.male.values() for face in mesh.faces]


def weed(width, height, seed, stems, colours, thick):
    """A tuft of branching weed, cut out: stems fan out from the foot and fork on their way up."""
    yy, xx = np.mgrid[0:height, 0:width] + 0.0
    alpha, tone = np.zeros((height, width), bool), np.zeros((height, width))
    for i in range(stems):
        spread = (i + 0.5) / stems - 0.5 + 0.12 * (float(cell_random(i, 1, seed)) - 0.5)
        reach = 0.68 + 0.32 * float(cell_random(i, 2, seed))
        foot = np.array([width / 2 + spread * width * 0.42, height + 0.0])
        tip = np.array([width / 2 + spread * width * 0.94, height * (1 - reach) + 1.0 + 5 * abs(spread)])
        bend = foot + 0.5 * (tip - foot) + (-spread * 4.0, 0)
        strokes = [(foot, bend), (bend, tip)]
        for j, share in enumerate((0.35, 0.60, 0.80)):
            start = foot + 2 * share * (bend - foot) if share < 0.5 else bend + (2 * share - 1) * (tip - bend)
            way = (1 if (i + j) % 2 else -1) * (2.5 + 2.5 * float(cell_random(i, j + 5, seed)))
            strokes.append((start, start + (way, -3.0 - 2.5 * float(cell_random(j, i, seed)))))
        for n, (a, b) in enumerate(strokes):
            away, _ = paintkit.segment_distance(xx + 0.5, yy + 0.5, a, b)
            hit = away < (thick if n < 2 else 0.8 * thick)
            tone = np.where(hit, 0.35 + 0.5 * (1 - yy / height) + 0.3 * (float(cell_random(i, n, seed + 1)) - 0.5), tone)
            alpha |= hit
    alpha[:, 0] = alpha[:, -1] = alpha[0] = False
    return ramp(tone, [0.2, 0.6, 1.0], colours), alpha


def paint(model, male):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)

    def rows(name, stops, colours):
        x, y, w, h = PATCHES[name]
        colour[y:y + h, x:x + w] = ramp(np.linspace(0, 1, h), stops, colours)[:, None]
        alpha[y:y + h, x:x + w] = True
    rows("eye", [0, 0.4, 0.85, 1], [(104, 96, 84), (66, 56, 48), (44, 36, 32), (112, 66, 48)])
    rows("stalk", [0, 1], [(176, 100, 66), (134, 74, 52)])
    rows("feeler", [0, 1], [(222, 166, 118), (170, 88, 56)])
    rows("thorn", [0, 0.35, 1], [(240, 206, 164), (218, 142, 96), (160, 88, 64)])
    rows("spine", [0, 0.22, 0.6, 1], [(246, 218, 180), (232, 164, 112), (204, 106, 68), (164, 82, 58)])
    rows("horn", [0, 0.18, 0.6, 1], [(244, 212, 172), (226, 148, 98), (200, 100, 64), (160, 82, 58)])
    for name in ("spine", "horn"):  # a little rough, with one pale streak
        x, y, w, h = PATCHES[name]
        grain = cell_random(*np.meshgrid(np.arange(w) // 2, np.arange(h) // 2), 81)
        colour[y:y + h, x:x + w] *= (0.94 + 0.12 * grain)[..., None]
    x, y, w, h = PATCHES["eye"]
    colour[y + 3, x + 4:x + 6] = (150, 142, 128)  # a glint, so that the eye does not look like a hole
    for name, seed, stems, colours, thick in (("weed_0", 3, 5, [(62, 80, 34), (98, 122, 48), (146, 164, 74)], 0.85), ("weed_1", 7, 5, [(88, 68, 32), (136, 106, 46), (184, 150, 72)], 0.80),
                                              ("weed_2", 12, 5, [(84, 32, 32), (128, 48, 44), (168, 78, 60)], 0.75)):
        x, y, w, h = PATCHES[name]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = weed(w, h, seed, stems, colours, thick)
    faces = every_face(model)
    for island, painter in painters(male).items():
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(attrs[mask])
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = mask | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
    return colour, alpha


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = every_face(model)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * k) % 200 + 55 for k in (67, 131, 197)]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    faces = every_face(model)
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


# ---------------------------------------------------------------------------------------------
# Animations. A pose is given in the space of the model: where the body is and how it is turned, where each foot stands,
# and where arms and hands point. `write_pose` makes from it what each bone does relative to its parent.

def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def frame(along, up):
    along = unit(along)
    up = unit(up - along * np.dot(up, along))
    return np.stack([along, up, np.cross(along, up)], axis=1)


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def tilt(pitch=0.0, roll=0.0, yaw=0.0):
    """Front up, right side down, turned to the right; degrees."""
    return about((0, -1, 0), yaw) @ about((1, 0, 0), pitch) @ about((0, 0, -1), roll)


class Pose:
    def __init__(self):
        self.shift, self.turn = np.zeros(3), np.eye(3)
        self.feet = {}    # how far each foot is from its resting place, in shares of the carapace
        self.folded = {}  # or how a leg is folded: headings of thigh and shin, and how steeply the thigh rises between them
        self.arms = {}    # for each claw how arm and hand are turned on the body, and how far the finger is open
        self.eyes = {}


def rotations(pose, legs, claws):
    """What each bone does relative to its parent, as matrices."""
    result = {"body": pose.turn}
    for leg in legs:
        hip = BODY + SIZE * pose.shift + pose.turn @ (leg.hip - BODY)
        if leg.name in pose.folded:
            thigh, shin = leg.fold(hip, *pose.folded[leg.name])
        else:
            thigh, shin = leg.solve(leg.foot + SIZE * np.asarray(pose.feet.get(leg.name, (0, 0, 0)), float), hip)
        result[leg.name], result[f"{leg.name}_lower"] = pose.turn.T @ thigh, thigh.T @ shin
    for claw in claws:
        arm, hand, gape = pose.arms.get(claw.name, (np.eye(3), np.eye(3), 0))
        along, up = claw.axes()
        result[claw.name], result[f"{claw.name}_hand"] = arm, arm.T @ hand
        result[f"{claw.name}_finger"] = about(np.cross(along, up), gape)
    for name, side in SIDES:
        result[f"eye_{name}"] = pose.eyes.get(side, np.eye(3))
    return result


def both_claws():
    return [Claw(side, build_) for build_ in (FEMALE, MALE) for _, side in SIDES]


def make_clip(length, steps, pose_at):
    clip = animkit.Clip(length, steps)
    legs, claws = [Leg(number, side) for _, side in SIDES for number in LEGS], both_claws()
    cache = {}

    def at(phase):
        if phase not in cache:
            pose = pose_at(phase)
            cache[phase] = pose, rotations(pose, legs, claws)
        return cache[phase]
    clip.track("body", "position", lambda phase: SIZE * at(phase)[0].shift * (-1, 1, 1))
    for bone in at(0.0)[1]:
        before = []

        def steady(phase, bone=bone, before=before):
            """Keeps an angle from jumping between -180 and 180 from one keyframe to the next."""
            value = angles(at(phase)[1][bone])
            if before:
                value = value - 360 * np.round((value - before[0]) / 360)
            before[:] = [value]
            return value
        clip.rotate(bone, steady)
    return clip


def aim(claw, arm, hand, up, arm_up=(0, 1, 0)):
    """Turns that point arm and hand in these directions, given for the right side and in the space of the body."""
    along, over = claw.axes()
    f = claw.flip
    first = frame(np.array(arm) * f, np.array(arm_up) * f) @ frame(claw.reach(), (0, 1, 0)).T
    second = frame(np.array(hand) * f, np.array(up) * f) @ frame(along, over).T
    return first, second


def bump(phase, start, end):
    """Rises from 0 to 1 and falls back between two moments."""
    share = np.clip((phase - start) / (end - start), 0, 1)
    return np.sin(np.pi * share) ** 2

# Legs of a crab that is held and lies down, for `Leg.fold`: the thighs rise steeply and the shins are drawn in.
FOLDED = {1: (-19, 38, -46), 2: (-1, 42, -22), 3: (22, 40, 68), 4: (50, 34, 108)}
STRIDE_TIME, ON_GROUND = 1.12, 0.58
STRIDE = STRIDE_TIME * ON_GROUND        # at one carapace width per second


def animations():
    sine = animkit.sine
    claws = both_claws()
    clips = {}

    def nudge(claw, arm_turn, hand_turn, gape, hand_lift=0.0):
        """Small movements from the resting place: arm and hand turned outwards, the hand raised, the finger opened."""
        side = claw.side
        arm = about((0, -side, 0), arm_turn)
        hand = arm @ about(np.cross(claw.axes()[0], (0, 1, 0)), hand_lift) @ about((0, -side, 0), hand_turn)
        return arm, hand, gape

    def idle(phase):
        pose = Pose()
        pose.shift = np.array([0.014 * sine(phase), 0.012 * sine(phase, 2, 40), 0.008 * sine(phase, 1, 100)])
        pose.turn = tilt(0.9 * sine(phase, 1, 60), 0.8 * sine(phase, 1, 20))
        pick, feel, tap = bump(phase, 0.12, 0.40), bump(phase, 0.55, 0.85), bump(phase, 0.45, 0.62)
        for claw in claws:
            pose.arms[claw.name] = nudge(claw, 2 * pick, -5 * pick, 14 * pick + 3 * feel, 9 * pick) if claw.side > 0 else nudge(claw, 1.5 * feel, 6 * feel, 11 * feel, 6 * feel)
        early = bump(phase, 0.02, 0.18)
        pose.feet = {"leg_right_2": (0.10 * tap, 0.12 * tap, -0.05 * tap), "leg_left_4": (0, 0.07 * early, 0.05 * early), "leg_left_1": (-0.04 * feel, 0.08 * feel, -0.05 * feel)}
        pose.eyes = {1: tilt(0, 12 * bump(phase, 0.30, 0.42)), -1: tilt(0, -10 * bump(phase, 0.70, 0.80))}
        return pose
    clips["idle"] = make_clip(4.4, 48, idle)

    def walk(way):
        """Sideways, to the left (-1) or right (1), stalking. A foot on the ground stays there, so under the body it moves back;
        neighbouring feet, and the two of a pair, take turns."""
        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0.010 * sine(phase, 2, 30), 0.012 * sine(phase, 2, 90), 0])
            pose.turn = tilt(0.7 * sine(phase), way * 1.2 + 0.8 * sine(phase, 1, 90))
            for name, side in SIDES:
                for number in LEGS:
                    at = (phase + 0.5 * ((number + (side > 0)) % 2) + 0.03 * number) % 1.0
                    if at < ON_GROUND:
                        along, lift = 1 - 2 * at / ON_GROUND, 0.0
                    else:
                        share = (at - ON_GROUND) / (1 - ON_GROUND)
                        along, lift = -np.cos(np.pi * share), np.sin(np.pi * share)
                    pose.feet[f"leg_{name}_{number}"] = (way * along * STRIDE / 2 - side * (0.10 if number < 4 else 0.02), 0.20 * lift, 0)
                pose.eyes[side] = tilt(0, 5 * way)
            for claw in claws:
                swing = 2 * sine(phase, 1, 90 * claw.side)
                pose.arms[claw.name] = nudge(claw, 1 + swing, 1 + swing, 3, 7)
            return pose
        return pose_at
    clips["walk_left"], clips["walk_right"] = (make_clip(STRIDE_TIME, 40, walk(way)) for way in (-1, 1))

    def threat(phase):
        pose = Pose()
        breath = sine(phase)
        pose.shift = np.array([0.014 * sine(phase, 1, 90), 0.075 + 0.010 * breath, 0.05])
        pose.turn = tilt(17 + 1.2 * breath, 0)
        for claw in claws:
            side = claw.side
            wave = sine(phase, 1, 60 + 50 * side)
            first, second = aim(claw, (0.72, 0.36 + 0.03 * wave, -0.62), (0.62, 0.62 + 0.05 * wave, -0.48), (-0.58, 0.80, 0.14))
            pose.arms[claw.name] = first, second, 24 + 4 * wave
        for name, side in SIDES:
            pose.feet[f"leg_{name}_1"] = (0, 0, 0.10)
            pose.feet[f"leg_{name}_4"] = (side * 0.06, 0, -0.04)
        return pose
    clips["threat"] = make_clip(2.8, 32, threat)

    def flop(phase):
        pose = Pose()
        pose.shift = np.array([0.006 * sine(phase), -0.215 + 0.004 * sine(phase, 2), 0])
        pose.turn = tilt(0.6 * sine(phase, 1, 60), 0.6 * sine(phase))
        for name, side in SIDES:
            for number in LEGS:
                curl = bump(phase, 0.1 + 0.18 * number - 0.09 * (side > 0), 0.28 + 0.18 * number - 0.09 * (side > 0))
                out, rise, on = FOLDED[number]
                pose.folded[f"leg_{name}_{number}"] = out, rise + 3 * curl, on + 7 * curl * (1 if number > 2 else -1)
        for claw in claws:
            pose.arms[claw.name] = nudge(claw, -5, -4, 3 + 9 * bump(phase, 0.3 + 0.15 * claw.side, 0.6 + 0.15 * claw.side), 15)
        return pose
    clips["flop"] = make_clip(3.6, 40, flop)
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    crab = build()
    hers, his = sum(len(b.mesh.faces) for b in crab.bones.values()), sum(len(crab.male.get(n, b.mesh).faces) for n, b in crab.bones.items())
    print(f"{hers} faces, {crab.far_faces()} from afar; a male {his}, {sum(len(crab.male.get(n, crab.far.get(n, b.mesh)).faces) for n, b in crab.bones.items())} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", crab.json(bounds=(1.0, 0.4, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for look in ("", "_male"):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{look}.png", *(layout_picture(crab) if args.layout else paint(crab, look == "_male")))
    check_layout(crab)
