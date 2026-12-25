"""Velvet swimming crab (Necora puber): model, texture and animations.

    python tools/species/velvet_crab.py            writes the asset files
    python tools/species/velvet_crab.py --layout   writes a texture that shows the layout instead

An adult whose shell is 7 cm wide between the last teeth of its edge, 16 units to the block, so 1.12 units. It stands on
the ground, y = 0, with its claws folded in front and its paddles held out behind.

All measures below are shares of that width: x to the side, y up, and z from the front edge backwards; `place` turns them
into units of the model. Outline and limbs after photographs: the shell is 0.78 as long as wide, the space between the eyes
a third of the width, a claw's hand 0.57 long, a walking leg 0.84. Every limb is a chain of stiff pieces. The animations say
where feet, body and claws are; `Leg.solve` finds the joints, so that a foot on the ground stays where it is while the body
moves over it.

A crab goes sideways, but the game turns every animal so that -Z is the way it goes. While it crawls and swims, the bone
`root` therefore holds the whole crab turned by 90 degrees, its left side ahead.

Male and female look alike from above, so there is one picture.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "velvet_crab"
WIDTH, HEIGHT = 256, 256
SIZE = 1.12                 # width of the shell in units
MIDDLE = 0.39               # where the middle of its length lies
DENSITY = 128               # texels to the width of the shell
SIDES = (("left", -1), ("right", 1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, z):
    return SIZE * np.array([x, y, z - MIDDLE])


# ---------------------------------------------------------------------------------------------
# Body. Points of the right half; the left mirrors them.

RIM = {"front": (0, 0.372, 0.010), "brow": (0.165, 0.368, 0.022), "socket_in": (0.184, 0.366, 0.056), "socket_out": (0.272, 0.358, 0.058),
       "edge_1": (0.376, 0.350, 0.128), "edge_2": (0.442, 0.342, 0.222), "edge_3": (0.466, 0.336, 0.310), "side_1": (0.402, 0.322, 0.470),
       "side_2": (0.318, 0.305, 0.630), "corner": (0.245, 0.290, 0.738), "back": (0, 0.284, 0.780)}
DOME = {"m0": (0, 0.428, 0.070), "m1": (0.165, 0.416, 0.092), "m2": (0.290, 0.400, 0.140), "m3": (0.374, 0.386, 0.230), "m4": (0.392, 0.380, 0.325),
        "m5": (0.312, 0.380, 0.500), "m6": (0.190, 0.366, 0.670), "m7": (0, 0.366, 0.706),
        "a0": (0, 0.458, 0.195), "a1": (0.215, 0.444, 0.235), "b0": (0, 0.470, 0.430), "b1": (0.215, 0.448, 0.440)}
RIM_TO_DOME = ["m0", "m1", "m1", "m2", "m2", "m3", "m4", "m5", "m6", "m6", "m7"]
CROWN = ["m0 m1 a1 a0", "m1 m2 a1", "m2 m3 a1", "m3 m4 b1 a1", "m4 m5 b1", "m5 m6 b1", "m6 m7 b0 b1", "a0 a1 b1 b0"]

# Below: a wall that draws in from the rim, and the breastplate with the tail folded under it.
BELOW = {"u0": (0, 0.270, 0.045), "u1": (0.150, 0.268, 0.062), "u2": (0.300, 0.270, 0.125), "u3": (0.388, 0.275, 0.250), "u4": (0.372, 0.262, 0.390),
         "u5": (0.280, 0.222, 0.570), "u6": (0.200, 0.200, 0.700), "u7": (0, 0.196, 0.732),
         "v0": (0, 0.180, 0.100), "v1": (0.130, 0.180, 0.112), "v2": (0.240, 0.166, 0.215), "v3": (0.240, 0.162, 0.440), "v4": (0.145, 0.174, 0.650),
         "v5": (0, 0.174, 0.680), "w": (0, 0.150, 0.380)}
RIM_TO_BELOW = ["u0", "u1", "u1", "u2", "u2", "u3", "u3", "u4", "u5", "u6", "u7"]
BELLY = ["u0 u1 v1 v0", "u1 u2 v2 v1", "u2 u3 v2", "u3 u4 v3 v2", "u4 u5 v3", "u5 u6 v4 v3", "u6 u7 v5 v4", "v0 v1 v2 w", "w v2 v3", "w v3 v4 v5"]
FACING = {"u0 u1 v1 v0"}    # drawn on the texture as seen from the front, like the wall above it
FRONT_WALLS = 5

# The same from afar.
FAR_RIM = [(0, 0.372, 0.006), (0.280, 0.360, 0.034), (0.425, 0.345, 0.125), (0.494, 0.336, 0.262), (0.402, 0.322, 0.470), (0.250, 0.291, 0.734), (0, 0.284, 0.780)]
FAR_DOME = [(0, 0.455, 0.160), (0.260, 0.425, 0.190), (0.250, 0.425, 0.480), (0, 0.452, 0.530)]

TOP_CORNER, BELOW_CORNER, FRONT_CORNER = (76, 15), (152, 2), (3, 130)

# Five sharp teeth on each side, all pointing forwards: where their bases meet, and their tips as (x, z).
TOOTH_ENDS = [0.272, 0.326, 0.376, 0.417, 0.446, 0.466]
TOOTH_TIPS = [(0.303, 0.020), (0.364, 0.046), (0.420, 0.092), (0.466, 0.152), (0.500, 0.228)]


def along_edge(x):
    """The rim between the eye and the last tooth, at this distance from the middle."""
    points = np.array([RIM[n] for n in ("socket_out", "edge_1", "edge_2", "edge_3")])
    return np.array([np.interp(x, points[:, 0], points[:, i]) for i in range(3)])


def make_teeth():
    teeth = []
    for a, b, (x, z) in zip(TOOTH_ENDS, TOOTH_ENDS[1:], TOOTH_TIPS):
        first, last = along_edge(a), along_edge(b)
        teeth.append((np.array([x, (first[1] + last[1]) / 2 - 0.006, z]), first, last))
    return teeth


TEETH = make_teeth()
FRINGE = [(0, 0.372, 0.010), (0.165, 0.368, 0.022), (0.172, 0.362, -0.014), (0, 0.366, -0.034)]     # a sheet from which the small teeth of the brow are cut


def brow(x):
    """How far forward the brow with its small uneven teeth reaches, as z; every second texel column or so is a gap."""
    side = np.abs(x)
    base = 0.010 + 0.012 * side / 0.165
    #        middle pair, then ever lower ones towards the eye
    teeth = [(0.016, 0.013, 0.036), (0.047, 0.013, 0.032), (0.077, 0.011, 0.022), (0.105, 0.012, 0.028), (0.143, 0.016, 0.026)]
    return base - np.maximum.reduce([high * step(half, 0.3 * half, np.abs(side - at)) for at, half, high in teeth])


def body_uv(island, point):
    """A picture from above, below or in front. Steep parts near the edge are drawn a little further out, which keeps their texels square."""
    x, y, z = point
    if island == "top":
        spread = 1 + 1.0 * (0.485 - y)
        return TOP_CORNER[0] + x * spread * DENSITY, TOP_CORNER[1] + (0.40 + (z - 0.40) * spread) * DENSITY
    if island == "below":
        spread = 1 + 1.2 * (y - 0.15)
        return BELOW_CORNER[0] + abs(x) * spread * DENSITY, BELOW_CORNER[1] + (0.40 + (z - 0.40) * spread) * DENSITY
    return FRONT_CORNER[0] + (abs(x) + 0.5 * max(z - 0.06, 0) * (y > 0.2)) * DENSITY, FRONT_CORNER[1] + (0.375 - y) * DENSITY


CENTRE = np.array([0, 0.31, 0.38])


def add_plate(mesh, island, points, far=False, outward=None):
    """A face of the body and its mirror image. The top of the shell has a picture of both sides, the rest one for both."""
    for side in (1, -1):
        there = [np.array(p) * (side, 1, 1) for p in points]
        direction = np.mean(there, axis=0) - CENTRE if outward is None else np.array(outward)
        mesh.add([place(*p) for p in there], [body_uv(island, p) for p in there], outward=direction, island=island,
                 attrs=[tuple(p) for p in there], mirrored=far or (side < 0 and island != "top"))


def add_body(mesh):
    rim = list(RIM.values())
    up = (0, 1, 0)
    for i in range(len(rim) - 1):
        add_plate(mesh, "top", [rim[i], rim[i + 1], DOME[RIM_TO_DOME[i + 1]], DOME[RIM_TO_DOME[i]]], outward=up)
        add_plate(mesh, "front" if i < FRONT_WALLS else "below", [rim[i], rim[i + 1], BELOW[RIM_TO_BELOW[i + 1]], BELOW[RIM_TO_BELOW[i]]])
    for names in CROWN:
        add_plate(mesh, "top", [DOME[n] for n in names.split()], outward=up)
    for names in BELLY:
        add_plate(mesh, "front" if names in FACING else "below", [BELOW[n] for n in names.split()])
    for tip, a, b in TEETH:
        add_plate(mesh, "top", [a, tip, b], outward=up)
    add_plate(mesh, "top", FRINGE, outward=up)


def add_far_body(mesh):
    to_dome = (0, 1, 1, 1, 2, 2, 3)
    for i in range(len(FAR_RIM) - 1):
        add_plate(mesh, "top", [FAR_RIM[i], FAR_RIM[i + 1], FAR_DOME[to_dome[i + 1]], FAR_DOME[to_dome[i]]], far=True, outward=(0, 1, 0))
    add_plate(mesh, "top", [FAR_RIM[3], FAR_DOME[1], FAR_DOME[2]], far=True, outward=(0, 1, 0))
    add_plate(mesh, "top", FAR_DOME, far=True, outward=(0, 1, 0))
    v0, v2, v4, v5 = (BELOW[n] for n in ("v0", "v2", "v4", "v5"))
    add_plate(mesh, "front", [FAR_RIM[0], FAR_RIM[1], v2, v0], far=True, outward=(0, -0.3, -1))
    for points in ([FAR_RIM[1], FAR_RIM[2], FAR_RIM[3], v2], [FAR_RIM[3], FAR_RIM[4], v4, v2], [FAR_RIM[4], FAR_RIM[6], v5, v4], [v0, v2, v4, v5]):
        add_plate(mesh, "below", points, far=True)


PATCHES = {"eye": (230, 4, 12, 10), "pupil": (245, 4, 8, 8), "stalk": (230, 17, 12, 7), "feeler": (246, 15, 3, 26), "jaw": (230, 44, 12, 14),
           "thorn": (230, 62, 9, 9)}  # corner and size


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


# A big red ball on a short dark stalk, looking outwards, forwards and a little up.
EYE_ROOT, EYE_TIP = np.array([0.214, 0.350, 0.062]), np.array([0.268, 0.400, -0.026])


def add_eye(mesh, side, far=False):
    flip = (side, 1, 1)
    foot, tip = place(*(EYE_ROOT * flip)), place(*(EYE_TIP * flip))
    along = unit(tip - foot)
    a = unit(np.cross(along, (0, 1, 0)))
    b = np.cross(along, a)

    def ring(share, radius, corners):
        turns = 2 * np.pi * (np.arange(corners) + 0.5) / corners
        return [foot + share * (tip - foot) + SIZE * radius * (np.cos(t) * a + np.sin(t) * b) for t in turns]

    def belt(name, first, second, low, high, inside):
        for i in range(len(first)):
            j = (i + 1) % len(first)
            mesh.add([first[i], first[j], second[j], second[i]], patch(name, [(0, low), (1, low), (1, high), (0, high)]), inside=inside, island=name, mirrored=True)
    middle = foot + 0.7 * (tip - foot)
    if far:
        end = ring(1.04, 0.040, 4)
        belt("eye", ring(0.36, 0.044, 4), end, 0.6, 0.2, middle)
        mesh.add(end, patch("eye", [(0, 0), (1, 0), (1, 0.3), (0, 0.3)]), outward=along, island="eye", mirrored=True)
        return
    belt("stalk", ring(0, 0.032, 4), ring(0.56, 0.036, 4), 1, 0, foot + 0.28 * (tip - foot))
    rings = [ring(0.44, 0.034, 6), ring(0.73, 0.046, 6), ring(1.02, 0.027, 6)]
    belt("eye", rings[0], rings[1], 1, 0.5, middle)
    belt("eye", rings[1], rings[2], 0.5, 0, middle)
    round_ = [(0.5 + 0.5 * np.cos(np.pi * (k + 0.5) / 3), 0.5 + 0.5 * np.sin(np.pi * (k + 0.5) / 3)) for k in range(6)]
    for half in ((0, 1, 2, 3), (3, 4, 5, 0)):
        mesh.add([rings[2][k] for k in half], patch("pupil", [round_[k] for k in half]), outward=along, island="pupil", mirrored=True)


# The two pairs of feelers: root, tip and half breadth; and the outer jaws, which close the mouth like two doors.
ANTENNA = np.array([0.160, 0.352, 0.026]), np.array([0.215, 0.560, -0.130]), 0.0075
ANTENNULE = np.array([0.055, 0.340, 0.030]), np.array([0.070, 0.395, -0.060]), 0.0090
JAW_PIVOT = (0.045, 0.182, 0.100)


def add_feeler(mesh, side, shape, sheets):
    root, tip, half = shape
    along = unit(tip - root)
    first = unit(np.cross(along, (0, 0, 1)))
    for across in (first, np.cross(along, first))[:sheets]:
        points = [root - half * across, root + half * across, tip]
        mesh.add([place(*(p * (side, 1, 1))) for p in points], patch("feeler", [(0, 0), (1, 0), (0.5, 1)]), outward=(0, 1, 0.3), island="feeler", mirrored=True)


def add_jaw(mesh, side):
    x = np.array([side, 1, 1])
    top, low = [(0.002, 0.266, 0.030), (0.070, 0.268, 0.032), (0.134, 0.268, 0.056)], [(0.002, 0.180, 0.076), (0.050, 0.178, 0.080), (0.078, 0.180, 0.106)]
    for k, (u0, u1) in enumerate(((0, 0.55), (0.55, 1))):
        mesh.add([place(*(np.array(p) * x)) for p in (top[k], top[k + 1], low[k + 1], low[k])], patch("jaw", [(u0, 0), (u1, 0), (u1, 1), (u0, 1)]),
                 outward=(0, -0.3, -1), island="jaw", mirrored=True)
    mesh.add([place(*(np.array(p) * x)) for p in (low[0], low[1], low[2], (0.002, 0.190, 0.112))], patch("jaw", [(0, 0.9), (0.55, 0.9), (1, 0.9), (0.3, 1)]),
             outward=(0, -1, 0), island="jaw", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Limbs. A piece has four edges: one above, one below, and one on either side.

def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def frame(along, up):
    along = unit(along)
    up = unit(up - along * np.dot(up, along))
    return np.stack([along, up, np.cross(along, up)], axis=1)


def section(point, along, up, high, wide):
    up = unit(up - along * np.dot(up, along))
    side = np.cross(along, up)
    return np.array([point + high * up, point + wide * side, point - high * up, point - wide * side])


def add_tube(mesh, island, rings, spots, corner, breadth, first, far=False):
    """Skin over rings of four corners. `spots` says how far along the limb each ring lies on the texture; across,
    the picture runs from the upper edge to the lower one, the same on both sides."""
    for i in range(len(rings) - 1):
        middle = (rings[i].mean(axis=0) + rings[i + 1].mean(axis=0)) / 2
        for k in (range(4) if not far else (0, 1)):
            across = [(0, 0.5), (0.5, 1), (1, 0.5), (0.5, 0)][k]
            m = (k + 1) % 4
            if far:  # two sheets, each from the upper edge to the lower
                k, m, across = (0, 1, (0, 1)) if k == 0 else (0, 3, (0, 1))
            ends = [(i, k, across[0]), (i + 1, k, across[0]), (i + 1, m, across[1]), (i, m, across[1])]
            mesh.add([rings[r][c] for r, c, _ in ends], [(corner[0] + spots[r] * DENSITY, corner[1] + q * breadth) for r, _, q in ends], inside=middle,
                     island=island, attrs=[(spots[r], q) for r, _, q in ends], mirrored=bool(not first or k > 1 or far))


def roof(ring):
    """From afar both sheets hang from the upper edge, as wide as the leg looks."""
    low = ring[2]
    return np.array([ring[0], low + 1.2 * (ring[1] - ring.mean(axis=0)), low, low + 1.2 * (ring[3] - ring.mean(axis=0))])


def heading(degrees):
    """From the crab's right (0) towards its tail (90)."""
    return np.array([np.cos(np.radians(degrees)), 0, np.sin(np.radians(degrees))])


# The three pairs that walk: hip, heading of the thigh and of the shin, size, height of the knee.
LEGS = {1: ((0.235, 0.218, 0.270), -22, -36, 0.97, 0.325),
        2: ((0.240, 0.216, 0.405), 6, 5, 1.04, 0.332),
        3: ((0.215, 0.214, 0.530), 27, 40, 1.00, 0.322)}
THIGH, SHIN = 0.350, 0.490
UPPER_CORNER, LOWER_CORNER, LEG_BREADTH = ((72, 168), (72, 185)), ((124, 168), (124, 185)), 14
UPPER_SPOTS, LOWER_SPOTS = (0.0, 0.16, 0.35), (0.0, 0.110, 0.300, 0.490)


class Leg:
    def __init__(self, number, side):
        hip, out, on, size, knee = LEGS[number]
        self.number, self.side, self.size = number, side, size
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
        return self.turned(knee, far * e - knee, n)

    def turned(self, thigh, shin, hinge=None):
        """The turns that point thigh and shin in these directions."""
        hinge = unit(np.cross(thigh, shin)) if hinge is None else hinge
        return frame(thigh, hinge) @ frame(self.knee - self.hip, self.hinge).T, frame(shin, hinge) @ frame(self.foot - self.knee, self.hinge).T

    def rings(self):
        """Flat thigh; wrist and shin, whose narrower end stays inside the thigh however the knee bends; and the blade of the claw."""
        s = SIZE * self.size
        up = np.array([0, 1.0, 0])
        a, b = unit(self.knee - self.hip), unit(self.foot - self.knee)
        out = np.cross(self.hinge, b)
        out = out if out[1] > 0 else -out     # the side of the bow
        upper = [section(self.hip + share * (self.knee - self.hip), a, up, s * h, s * w) for share, h, w in ((-0.05, 0.030, 0.022), (0.45, 0.048, 0.034), (0.985, 0.039, 0.030))]
        lower = [section(self.knee - 0.020 * s * a, unit(a + b), out, 0.036 * s, 0.026 * s)]
        lower += [section(self.knee + self.shin * share * b + s * bow * out, unit(b + tilt * out), out, s * h, s * w)
                  for share, bow, tilt, h, w in ((0.225, 0.014, 0.12, 0.046, 0.034), (0.610, 0.016, -0.1, 0.037, 0.026))]
        return upper, lower + [np.repeat([self.foot], 4, axis=0)]


def add_leg(model, leg):
    variant, first = leg.number % 2, leg.side > 0 and leg.number < 3
    upper, lower = leg.rings()
    thigh = model.bone(leg.name, "body", leg.hip)
    shin = model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    add_tube(thigh, f"upper_{variant}", upper, UPPER_SPOTS, UPPER_CORNER[variant], LEG_BREADTH, first)
    add_tube(shin, f"lower_{variant}", lower, LOWER_SPOTS, LOWER_CORNER[variant], LEG_BREADTH, first)
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()
    add_tube(thigh, f"upper_{variant}", [roof(upper[1] + 0.9 * (upper[0].mean(axis=0) - upper[1].mean(axis=0))), roof(upper[2])], (0.0, 0.35), UPPER_CORNER[variant], LEG_BREADTH, False, far=True)
    add_tube(shin, f"lower_{variant}", [roof(lower[0]), roof(lower[2]), lower[3]], (0.0, 0.300, 0.490), LOWER_CORNER[variant], LEG_BREADTH, False, far=True)


# The last pair, which swims: a stout stalk and two flat oval plates.
PADDLE = [(0.165, 0.226, 0.640), (0.395, 0.285, 0.752), (0.555, 0.330, 0.835), (0.655, 0.372, 1.080)]
PADDLE_UP = (-0.12, 1, -0.22)       # where the plates look
STALK_CORNER, STALK_SPOTS = (194, 168), (0.0, 0.155, 0.270)
PLATES = {"plate": ((3, 204), [(-0.08, 0.030), (0.45, 0.070), (1.05, 0.038)], 0.024),    # corner on the texture; along and half breadth; half thickness
          "blade": ((36, 204), [(-0.08, 0.026), (0.28, 0.070), (0.66, 0.062), (1.0, 0.004)], 0.017)}


class Paddle:
    def __init__(self, side):
        self.side = side
        self.points = [place(*p) * (side, 1, 1) for p in PADDLE]
        self.up = np.array(PADDLE_UP, float) * (side, 1, 1)
        self.names = [f"paddle_{'right' if side > 0 else 'left'}{end}" for end in ("", "_plate", "_blade")]

    def turned(self, directions, ups):
        """The turns that point the three pieces in these directions, their upper sides to `ups`."""
        return [frame(np.array(d, float), np.array(u, float)) @ frame(b - a, self.up).T for d, u, a, b in zip(directions, ups, self.points, self.points[1:])]


def add_paddle(model, paddle):
    first = paddle.side > 0
    hip, knee, wrist, tip = paddle.points
    a = unit(knee - hip)
    stalk = model.bone(paddle.names[0], "body", hip)
    rings = [section(hip + share * (knee - hip), a, paddle.up, SIZE * h, SIZE * w) for share, h, w in ((-0.05, 0.028, 0.034), (0.55, 0.030, 0.048), (1.03, 0.027, 0.042))]
    add_tube(stalk, "stub", rings, STALK_SPOTS, STALK_CORNER, 16, first)
    far = model.far[paddle.names[0]] = Mesh()
    add_tube(far, "stub", [roof(rings[0]), roof(rings[2])], (0.0, 0.270), STALK_CORNER, 16, False, far=True)
    parent = paddle.names[0]
    for name, bone, start, end in (("plate", paddle.names[1], knee, wrist), ("blade", paddle.names[2], wrist, tip)):
        mesh = model.bone(bone, parent, start)
        parent = bone
        corner, stations, thick = PLATES[name]
        way = end - start
        along, up, across = frame(way, paddle.up).T
        long = np.linalg.norm(way) / SIZE

        def spot(share, sideways, high):
            return start + share * way + SIZE * (sideways * across + high * up)

        def uv(share, sideways):
            return corner[0] + 2 + (share + 0.08) * long * DENSITY, corner[1] + (0.074 + sideways) * DENSITY
        ridge = [0.45 * thick] + [thick] * (len(stations) - 2) + [0.35 * thick if name == "plate" else 0.0]
        for i in range(len(stations) - 1):
            (s0, w0), (s1, w1) = stations[i:i + 2]
            for half in (1, -1):    # vaulted above, nearly flat below
                corners = [(s0, 0, ridge[i]), (s1, 0, ridge[i + 1]), (s1, half * w1, 0), (s0, half * w0, 0)]
                mesh.add([spot(*c) for c in corners], [uv(s, w) for s, w, _ in corners], outward=up, island=name,
                         attrs=[(s, w) for s, w, _ in corners], mirrored=not first)
            corners = [(s0, -w0, 0), (s1, -w1, 0), (s1, w1, 0), (s0, w0, 0)]
            mesh.add([spot(s, w, h - 0.2 * thick) for s, w, h in corners], [uv(s, w) for s, w, _ in corners], outward=-up, island=name, mirrored=True)
        far = model.far[bone] = Mesh()
        outline_ = [stations[0], (stations[1][0], 1.05 * stations[1][1]), stations[-1]] if name == "blade" else [(-0.08, 0.050), (1.05, 0.054)]
        for (s0, w0), (s1, w1) in zip(outline_, outline_[1:]):
            shape = [(s0, -w0), (s1, -w1), (s1, w1), (s0, w0)]
            far.add([spot(s, w, 0) for s, w in shape], [uv(s, 0.94 * w) for s, w in shape], outward=up, island=name, mirrored=True)


# A claw: arm and wrist are one piece, the hand with its fixed finger another, the movable finger the third.
SHOULDER, ELBOW, WRIST = (0.190, 0.222, 0.140), (0.560, 0.262, -0.010), (0.602, 0.252, -0.125)
HAND_ALONG, HAND_UP = unit((-0.70, -0.24, -0.50)), (0, 1, 0.30)
ARM_CORNER, ARM_BREADTH = (3, 168), 28
ARM_SPOTS = (0.0, 0.190, 0.340, 0.420, 0.510)
HAND_CORNERS = {"hand_out": (76, 131), "hand_in": (162, 131)}
FINGER_PIVOT = (0.285, 0.048)
HAND_TOP = 0.108
PALM = [(-0.030, 0.036, -0.032, 0.034), (0.110, 0.090, -0.070, 0.074), (0.295, 0.096, -0.084, 0.054)]     # along, upper and lower edge, half thickness
FIXED = [(0.280, 0.004, -0.080, 0.040), (0.420, -0.026, -0.074, 0.029)]
FIXED_TIP = (0.572, -0.018)
MOVING = [(0.255, 0.090, 0.010, 0.033), (0.410, 0.092, 0.032, 0.027)]
MOVING_TIP = (0.566, 0.004)


class Claw:
    def __init__(self, side):
        self.side = side
        self.flip = np.array([side, 1, 1])
        self.shoulder, self.elbow, self.wrist = (place(*p) for p in (SHOULDER, ELBOW, WRIST))
        self.size = SIZE * (1.0 if side > 0 else 0.95)  # the right one is usually the stronger
        self.along = HAND_ALONG
        self.up = unit(np.array(HAND_UP) - HAND_ALONG * np.dot(HAND_UP, HAND_ALONG))
        self.out = np.cross(self.up, self.along)  # away from the mouth
        if self.out[2] > 0:
            self.out = -self.out
        self.name = f"claw_{'right' if side > 0 else 'left'}"

    def at(self, a, b, c):
        """A point of the hand: along it, up, and towards its outer face."""
        return (self.wrist + self.size * (a * self.along + b * self.up + c * self.out)) * self.flip

    def axes(self):
        """Along the hand and towards the movable finger, in the space of the model."""
        return self.along * self.flip, self.up * self.flip

    def reach(self):
        return (self.wrist - self.shoulder) * self.flip


def hand_uv(island, a, b):
    x, y = HAND_CORNERS[island]
    return x + 6 + a * DENSITY, y + (HAND_TOP - b) * DENSITY


def add_claw(model, claw):
    first = claw.side > 0
    arm = model.bone(claw.name, "body", claw.shoulder * claw.flip)
    hand = model.bone(f"{claw.name}_hand", claw.name, claw.wrist * claw.flip)
    finger = model.bone(f"{claw.name}_finger", f"{claw.name}_hand", claw.at(*FINGER_PIVOT, 0))
    s = claw.size
    a, b = unit(claw.elbow - claw.shoulder), unit(claw.wrist - claw.elbow)
    up = np.array([0, 1.0, 0.25])
    knee = unit(a + b)
    long = claw.elbow - claw.shoulder
    rings = [section(claw.shoulder, a, up, 0.040 * s, 0.044 * s), section(claw.shoulder + 0.50 * long, a, up, 0.056 * s, 0.066 * s),
             section(claw.shoulder + 0.90 * long, a, up, 0.052 * s, 0.060 * s), section(claw.elbow + 0.045 * s * knee, knee, up, 0.072 * s, 0.078 * s),
             section(claw.wrist + 0.008 * s * b, b, up, 0.044 * s, 0.048 * s)]
    # the strong spine of the wrist stands on its inner side and points forwards, two sheets across each other
    fore = min((1, 3), key=lambda k: rings[3][k][0])
    middle = rings[3].mean(axis=0)
    root = middle + 0.80 * (rings[3][fore] - middle) + 0.25 * (rings[3][0] - middle)
    spine = root + s * 0.125 * unit((-0.62, 0.12, -0.72))
    thorns = [[root + s * 0.030 * way, root - s * 0.030 * way, spine] for way in (np.array([0, 1.0, 0]), unit(np.cross(spine - root, (0, 1, 0))))]
    rings = [r * claw.flip for r in rings]
    add_tube(arm, "arm", rings, ARM_SPOTS, ARM_CORNER, ARM_BREADTH, first)
    for thorn in thorns:
        arm.add([p * claw.flip for p in thorn], patch("thorn", [(0, 1), (1, 1), (0.5, 0)]), outward=(0, 1, 0.1), island="thorn", mirrored=True)

    def hexagon(at, top, low, thick):
        mid, half = (top + low) / 2, (top - low) / 2
        return [(at, top, 0), (at, mid + 0.45 * half, thick), (at, mid - 0.45 * half, thick), (at, low, 0), (at, mid - 0.45 * half, -thick), (at, mid + 0.45 * half, -thick)]

    def diamond(at, top, low, thick, lean=0.5):
        return [(at, top, 0), (at, low + lean * (top - low), thick), (at, low, 0), (at, low + lean * (top - low), -thick)]

    def lay(mesh, points, uvs=None, far=False, moving=False, **more):
        """A face of the hand, seen on the texture from the side on which it lies."""
        island = "hand_out" if np.mean(points, axis=0)[2] > 0 else "hand_in"
        mesh.add([claw.at(*p) for p in points], [hand_uv(island, *p[:2]) for p in (uvs or points)], island=island,
                 attrs=[(*p, float(moving)) for p in points], mirrored=far or not first or uvs is not None, **more)

    def plain(points, moving):
        """From afar the fingers borrow the picture of their backs, without the bright teeth of the cutting edge."""
        return [(p[0], max(p[1], 0.045 - 0.10 * (p[0] - 0.255)) if moving else min(p[1], -0.040 + 0.05 * (p[0] - 0.280)), p[2]) for p in points]

    def skin(mesh, rings_, far=False, moving=False, finger=False):
        for r0, r1 in zip(rings_, rings_[1:]):
            inside = claw.at(*((np.mean(r0, axis=0) + np.mean(r1, axis=0)) / 2))
            for i in range(len(r0)):
                j = (i + 1) % len(r0)
                face = [r0[i], r1[i], r1[j], r0[j]]
                lay(mesh, face, uvs=plain(face, moving) if finger else None, far=far, moving=moving, inside=inside)

    palm = [hexagon(*p) for p in PALM]
    skin(hand, palm)
    for half in ((0, 1, 2, 3), (3, 4, 5, 0)):
        points = [palm[-1][i] for i in half]
        lay(hand, points, uvs=[(p[0] - 0.012, p[1], p[2]) for p in points], outward=claw.along * claw.flip)
    skin(hand, [diamond(*p) for p in FIXED] + [[(*FIXED_TIP, 0)] * 4])
    skin(finger, [diamond(*p) for p in MOVING] + [[(*MOVING_TIP, 0)] * 4], moving=True)

    # from afar
    far_arm = model.far[claw.name] = Mesh()
    add_tube(far_arm, "arm", [rings[0], rings[2], rings[4]], (0.0, 0.34, 0.51), ARM_CORNER, ARM_BREADTH, False, far=True)
    far_hand = model.far[f"{claw.name}_hand"] = Mesh()
    skin(far_hand, [diamond(*p) for p in (PALM[0], (0.290, 0.096, -0.084, 0.072))], far=True)
    skin(far_hand, [diamond(*FIXED[0])] + [[(*FIXED_TIP, 0)] * 4], far=True, finger=True)
    far_finger = model.far[f"{claw.name}_finger"] = Mesh()
    skin(far_finger, [diamond(*MOVING[0])] + [[(*MOVING_TIP, 0)] * 4], far=True, moving=True, finger=True)


BODY = place(0, 0.31, 0.38)     # what the body turns about


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    add_body(model.bone("body", "root", BODY))
    model.far["body"] = Mesh()
    add_far_body(model.far["body"])
    for name, side in SIDES:
        flip = (side, 1, 1)
        add_eye(model.bone(f"eye_{name}", "body", place(*(EYE_ROOT * flip))), side)
        model.far[f"eye_{name}"] = Mesh()
        add_eye(model.far[f"eye_{name}"], side, far=True)
        add_feeler(model.bone(f"antenna_{name}", "body", place(*(ANTENNA[0] * flip))), side, ANTENNA, 2)
        add_feeler(model.bone(f"antennule_{name}", "body", place(*(ANTENNULE[0] * flip))), side, ANTENNULE, 1)
        add_jaw(model.bone(f"jaw_{name}", "body", place(*(np.array(JAW_PIVOT) * flip))), side)
        for part in ("antenna", "antennule", "jaw"):
            model.far[f"{part}_{name}"] = Mesh()
    for _, side in SIDES:
        add_claw(model, Claw(side))
        for number in LEGS:
            add_leg(model, Leg(number, side))
        add_paddle(model, Paddle(side))
    return model


# ---------------------------------------------------------------------------------------------
# Painting

SHELL = [(46, 38, 33), (66, 53, 42), (88, 70, 53), (112, 90, 67), (142, 118, 90)]
BARE = (50, 51, 56)             # the hard shell where the velvet is worn away
CREAM, ORANGE, RED = (226, 208, 174), (178, 112, 66), (178, 62, 46)
VIOLET, BLUE, NIGHT = (78, 58, 122), (58, 88, 190), (28, 25, 40)
GRAIN = (60, 32, 44)            # granules on the claws


def line(x, z, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, z, points)[0])


def outline():
    """The edge of the right half without its teeth, as (x, z)."""
    return [(x, z) for x, _, z in RIM.values()]


def speckle(u, v, seed, share):
    """Single texels, at most one in each block of four."""
    iu, iv = np.floor(u), np.floor(v)
    bu, bv = np.floor(iu / 2), np.floor(iv / 2)
    lone = np.floor(cell_random(bu, bv, seed) * 3.999) == (iu - 2 * bu) + 2 * (iv - 2 * bv)
    return lone & (cell_random(bu, bv, seed + 1) < share)


# Short dark dents, where the muscles hold on inside, and the furrow between stomach and gills.
DENTS = [[(0.062, 0.262), (0.108, 0.252)], [(0.215, 0.370), (0.265, 0.352)], [(0.170, 0.480), (0.210, 0.468)]]
FURROWS = [([(0.300, 0.215), (0.235, 0.300), (0.180, 0.385), (0.130, 0.440)], 0.026, 0.34),
           ([(0.130, 0.440), (0.135, 0.520), (0.095, 0.610)], 0.024, 0.32)]


def paint_top(attrs):
    """Muddy brown velvet, in patches worn to blue-black, with few dents; paler, reddish teeth."""
    x, z = attrs[..., 0], attrs[..., 2]
    side = np.abs(x)
    wobble = 0.022 * (noise(side * 18 + 3, z * 18, 5) - 0.5)
    cloud = 0.60 * noise(x * 6 + 32, z * 6 + 9, 11) + 0.40 * noise(x * 15 + 40, z * 15, 12)
    fluff = noise(x * 52 + 60, z * 34, 13)
    edge, _ = polyline_distance(side, z, outline())
    swelling = np.maximum.reduce([step(0.17, 0.03, np.hypot(side * 0.8, z - 0.33)), 0.9 * step(0.13, 0.03, np.hypot(side - 0.30, z - 0.42)), 0.7 * step(0.10, 0.02, np.hypot(side, z - 0.56))])
    tone = 0.44 + 0.62 * (cloud - 0.5) + 0.26 * (fluff - 0.5) + 0.12 * swelling - 0.10 * step(0.10, 0.02, edge)
    colour = ramp(tone, [0.08, 0.28, 0.48, 0.70, 0.92], SHELL)
    worn = step(0.58, 0.74, noise(x * 8 + 70, z * 8 + 5, 17)) * step(0.75, 0.45, fluff)
    colour = mix(colour, BARE, 0.60 * worn)
    for points, width, depth in FURROWS:
        colour = mix(colour, (34, 29, 28), depth * line(side + wobble, z + wobble, points, width))
    for points in DENTS:
        colour = mix(colour, (30, 26, 28), 0.52 * line(side, z + 0.6 * wobble, points, 0.021))
    colour = mix(colour, (164, 140, 108), 0.30 * speckle(x * DENSITY, z * DENSITY, 31, 0.05 + 0.20 * step(0.45, 0.75, cloud)))
    # a pale hem behind, with a dark seam inside it
    behind = step(0.42, 0.52, z)
    colour = mix(colour, (40, 33, 32), 0.55 * behind * step(0.012, 0.005, np.abs(edge - 0.026)))
    colour = mix(colour, (134, 108, 80), 0.65 * behind * step(0.016, 0.008, edge))
    # teeth: how far beyond the rim
    rim = np.array([RIM[n] for n in ("socket_out", "edge_1", "edge_2", "edge_3")])
    beyond = np.where((side > 0.272) & (side < 0.51), np.interp(side, rim[:, 0], rim[:, 2], right=0.40) - z, -1)
    colour = mix(colour, (134, 88, 62), 0.80 * step(-0.006, 0.014, beyond))
    colour = mix(colour, (188, 140, 104), 0.80 * step(0.034, 0.060, beyond))
    colour = mix(colour, (142, 84, 60), 0.80 * step(0.020, 0.004, z) * (side < 0.175))
    colour = mix(colour, (26, 22, 26), 0.80 * step(0.046, 0.028, np.hypot(side - 0.228, 0.95 * (z - 0.054))))   # the eye's socket
    return colour + ((cell_random(np.floor(x * DENSITY), np.floor(z * DENSITY), 37) - 0.5) * 6.0)[..., None]


def tail_half(z):
    """Half the breadth of the tail under the breastplate: a triangle, hinged behind and pointing forwards."""
    return np.interp(z, (0.215, 0.240, 0.420, 0.560, 0.600, 0.70), (0.0, 0.018, 0.050, 0.082, 0.112, 0.120))


def paint_below(attrs):
    """Cream breastplate with its furrows and the tail; the wall under the edge is brown and hairy."""
    x, y, z = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    colour = mix(np.full((*x.shape, 3), (214.0, 198.0, 166.0)), (182, 158, 122), noise(x * 12, z * 12, 51))
    flat = y < 0.20
    for i, at in enumerate((0.250, 0.330, 0.410, 0.490, 0.570)):  # plates, one for each pair of limbs
        colour = mix(colour, (134, 108, 80), 0.65 * flat * line(x, z, [(0.02, at + 0.010), (0.26, at - 0.045 + 0.022 * i)], 0.012))
    half = tail_half(z)
    tail = (z > 0.215) & (x < half) & flat
    colour = mix(colour, (222, 206, 176), 0.85 * tail)
    colour = mix(colour, (112, 86, 62), 0.75 * flat * (z > 0.205) * step(0.013, 0.005, np.abs(x - half)))
    for at in (0.350, 0.455, 0.545, 0.590, 0.635):
        colour = mix(colour, (142, 116, 88), 0.55 * tail * step(0.010, 0.004, np.abs(z - at - 0.08 * x)))
    hair = noise(x * 40, z * 40, 53)
    colour = mix(colour, mix(np.full((*x.shape, 3), (146.0, 110.0, 74.0)), (108, 80, 56), hair), 0.90 * step(0.190, 0.225, y + 0.03 * (hair - 0.5)))
    colour = mix(colour, (78, 60, 46), 0.80 * step(0.270, 0.310, y + 0.03 * (hair - 0.5)))
    return colour + ((cell_random(np.floor(x * DENSITY), np.floor(z * DENSITY), 55) - 0.5) * 6)[..., None]


def paint_front(attrs):
    """Orange-brown cheeks; between the eyes cream hollows for the small feelers, and under them a bright blue lip."""
    x, y = np.abs(attrs[..., 0]), attrs[..., 1]
    cloud = 0.6 * noise(x * 14, y * 14, 61) + 0.4 * noise(x * 45, y * 30, 63)
    colour = ramp(cloud, [0.15, 0.5, 0.85], [(140, 98, 62), (176, 130, 84), (204, 162, 112)])
    colour = mix(colour, (80, 60, 45), 0.85 * step(0.318, 0.350, y + 0.020 * (cloud - 0.5) - 0.10 * np.maximum(x - 0.25, 0)))
    colour = mix(colour, mix(np.full((*x.shape, 3), (146.0, 110.0, 74.0)), (108, 80, 56), cloud), step(0.27, 0.40, x))      # as on the wall behind
    colour = mix(colour, CREAM, 0.35 * step(0.225, 0.190, y))
    # cream hollows for the small feelers, crossed by orange-brown folds, and below them a lip that widens towards its ends
    span = step(0.150, 0.138, x)
    colour = mix(colour, (136, 94, 62), 0.85 * span * step(0.290, 0.298, y))
    colour = mix(colour, (222, 200, 164), 0.90 * step(0.020, 0.030, x) * step(0.146, 0.132, x + 0.9 * np.maximum(y - 0.318, 0)) * step(0.296, 0.302, y) * step(0.350, 0.342, y))
    colour = mix(colour, (150, 96, 62), 0.85 * line(x, y, [(0.028, 0.306), (0.062, 0.322), (0.074, 0.350)], 0.013))
    lip = step(0.128, 0.118, x) * step(0.2745, 0.2755, y) * step(0.2905, 0.2895, y - 0.009 * (x > 0.080))
    colour = mix(colour, mix(np.full((*x.shape, 3), (226.0, 234.0, 244.0)), (96, 142, 236), step(0.050, 0.100, x)), 0.95 * lip)
    colour = mix(colour, (70, 108, 218), 0.90 * lip * step(0.2835, 0.2825, y) * step(0.010, 0.040, x))
    colour = mix(colour, NIGHT, 0.80 * step(0.118, 0.108, x) * step(0.2755, 0.2745, y) * step(0.262, 0.267, y))
    colour = mix(colour, CREAM, 0.75 * line(x, y, [(0.178, 0.326), (0.215, 0.310), (0.262, 0.322)], 0.011))    # the lower rim of the eye's socket
    colour = mix(colour, (26, 22, 26), 0.90 * step(0.044, 0.034, np.hypot(x - 0.222, y - 0.356)))
    return colour


def paint_limb(s, q, seed, joints, tip=None, hip=None):
    """A brown leg between two pale fringes of hair, with dark blue lines along it that shine in places.
    q: 0 at the upper edge, 1 at the lower."""
    cloud = noise(s * 16, q * 4, seed)
    colour = ramp(cloud, [0.1, 0.5, 0.9], [(84, 66, 50), (108, 87, 66), (134, 111, 84)])
    colour = mix(colour, (164, 138, 102), 0.80 * step(0.13, 0.05, np.minimum(q, 1 - q)))
    ends = np.minimum.reduce([np.abs(s - at) for at in joints])
    shine = step(0.35, 0.60, noise(s * 11 + 9, q * 2, seed + 1))
    lines = np.maximum(step(0.105, 0.045, np.abs(q - 0.27)), step(0.105, 0.045, np.abs(q - 0.71))) * step(0.012, 0.022, ends)
    colour = mix(colour, (44, 38, 72), 0.92 * lines)
    colour = mix(colour, BLUE, 0.85 * lines * shine)
    if hip is not None:
        colour = mix(colour, RED, 0.55 * step(hip, 0.02, s))
    for at in joints:
        near = np.abs(s - at)
        colour = mix(colour, (188, 176, 176), 0.40 * step(0.018, 0.008, near) * step(0.62, 0.40, q))
        colour = mix(colour, RED, 0.38 * step(0.011, 0.004, near) * step(0.45, 0.25, q))
    if tip is not None:
        colour = mix(colour, (58, 42, 40), 0.75 * step(tip - 0.045, tip - 0.012, s))
    return colour + ((cell_random(np.floor(s * DENSITY), np.floor(q * LEG_BREADTH), seed + 2) - 0.5) * 6)[..., None]


def beads(along, across, level, seed, share=0.8):
    """An uneven row of granules, one or two texels long."""
    cell = np.floor(along * DENSITY / 3 + cell_random(np.floor(level * 1000), 0, seed) * 3)
    inside = np.mod(np.floor(along * DENSITY + 3 * cell_random(np.floor(level * 1000), 0, seed) * 3) , 3) < 1 + (cell_random(cell, 7, seed) > 0.35)
    return inside * (cell_random(cell, 3, seed) < share) * step(1.15 / DENSITY, 0.65 / DENSITY, np.abs(across - level))


def paint_arm(attrs):
    """Brown velvet with granules, paler below; the knob of the wrist is darker and more granular, orange-red at the joints."""
    s, q = attrs[..., 0], attrs[..., 1]
    cloud = 0.6 * noise(s * 14, q * 4, 91) + 0.4 * noise(s * 45, q * 12, 92)
    colour = ramp(cloud, [0.15, 0.5, 0.85], [(76, 59, 46), (104, 82, 61), (134, 109, 81)])
    colour = mix(colour, (190, 162, 124), 0.80 * step(0.66, 0.92, q + 0.2 * (cloud - 0.5)))
    wrist = step(0.350, 0.375, s)
    dots = cell_random(np.floor(s * DENSITY / 3), np.floor(q * ARM_BREADTH / 3), 95)
    inner = (np.mod(np.floor(s * DENSITY), 3) < 2) & (np.mod(np.floor(q * ARM_BREADTH), 3) < 2)
    colour = mix(colour, GRAIN, 0.70 * inner * (dots < 0.20 + 0.45 * wrist) * step(0.68, 0.55, q))
    colour = mix(colour, CREAM, 0.70 * step(0.095, 0.040, s))
    colour = mix(colour, ORANGE, 0.60 * step(0.015, 0.006, np.abs(s - 0.348)))
    colour = mix(colour, (200, 110, 78), 0.55 * step(0.480, 0.505, s))
    return colour + ((cell_random(np.floor(s * DENSITY), np.floor(q * ARM_BREADTH), 93) - 0.5) * 6)[..., None]


def paint_hand(attrs, outer):
    """Brown with rows of dark granules, a row of pale ones along the lower edge; fingers striped blue and violet, blue-black at
    the ends. The inner face is paler."""
    a, b, moving = attrs[..., 0], attrs[..., 1], attrs[..., 3] > 0.5
    at, top, low, _ = np.transpose(PALM)
    height = (b - np.interp(a, at, low)) / (np.interp(a, at, top) - np.interp(a, at, low))
    cloud = 0.6 * noise(a * 14, b * 14, 71 if outer else 72) + 0.4 * noise(a * 45, b * 45, 73)
    colour = ramp(cloud, [0.15, 0.5, 0.85], [(92, 70, 54), (122, 95, 70), (152, 123, 90)])
    colour = mix(colour, (208, 184, 146), (0.80 if not outer else 0.45) * step(0.55, 0.20, height + 0.2 * (cloud - 0.5)))
    palm = step(0.015, 0.035, a) * step(0.300, 0.285, a)
    across = height * 0.165
    for k, level in enumerate((0.95, 0.83, 0.70, 0.56) if outer else (0.93, 0.78)):
        colour = mix(colour, GRAIN, (0.75 - 0.09 * k) * palm * beads(a, across, level * 0.165, 200 + k))
    if outer:
        colour = mix(colour, (104, 98, 160), 0.55 * palm * beads(a, across, 0.40 * 0.165, 210, 0.7))
    colour = mix(colour, (222, 212, 206), 0.70 * palm * beads(a, across, 0.12 * 0.165, 211, 0.95))
    colour = mix(colour, (196, 98, 66), 0.80 * step(0.024, 0.004, a))
    # fingers: ridges along them, and between them brown furrows
    along = np.where(moving, step(0.262, 0.285, a), step(0.285, 0.325, a))
    cut = np.interp(a, (0.280, 0.420, 0.572), (0.004, -0.026, -0.018))
    over = np.interp(a, (0.255, 0.410, 0.566), (0.010, 0.032, 0.004))
    back = np.interp(a, (0.255, 0.410, 0.566), (0.090, 0.092, 0.004))
    sole = np.interp(a, (0.280, 0.420, 0.572), (-0.080, -0.074, -0.018))
    share = np.where(moving, (b - over) / np.maximum(back - over, 0.004), (cut - b) / np.maximum(cut - sole, 0.004))   # 0 at the cutting edge, 1 at the back
    ridge = ramp(a, [0.27, 0.34, 0.42, 0.49], [(84, 92, 176), BLUE, VIOLET, NIGHT])
    finger = ramp(a, [0.27, 0.38, 0.46], [(104, 74, 64), (66, 46, 60), NIGHT])
    grainy = 0.70 + 0.30 * (cell_random(np.floor(a * DENSITY / 2), np.floor(share * 4), 215) > 0.35)
    finger = mix(finger, ridge, grainy * np.maximum(step(0.20, 0.11, np.abs(share - 0.80)), step(0.15, 0.08, np.abs(share - 0.36))))
    colour = mix(colour, finger, along)
    colour = mix(colour, (206, 196, 206), 0.75 * moving * step(0.018, 0.010, np.abs(a - 0.274)) * step(0.06, 0.078, b))   # the hinge
    near = np.where(moving, np.abs(b - over), np.abs(b - cut))
    colour = mix(colour, (214, 184, 176), 0.85 * (a > 0.315) * (a < 0.500) * step(0.012, 0.007, near) * (np.mod(np.floor(a * DENSITY), 4) < 2))
    return colour + ((cell_random(np.floor(a * DENSITY), np.floor(b * DENSITY), 77) - 0.5) * 6.0)[..., None]


def paint_plate(attrs, seed, tip):
    """An oval sheet of grey-brown with a pale fringe, a dark blue line inside it and another along the middle."""
    s, w = attrs[..., 0], attrs[..., 1]
    stations = np.array(PLATES["blade" if tip else "plate"][1])
    rim = np.interp(s, stations[:, 0], stations[:, 1]) - np.abs(w)
    if tip:
        rim = np.minimum(rim, 0.22 * (1 - s) + 0.002)
    colour = mix(np.full((*s.shape, 3), (118.0, 96.0, 74.0)), (142, 119, 92), noise(s * 6 + 3, w * 40, seed))
    shine = step(0.30, 0.60, noise(s * 3 + 9, np.sign(w) * 3 + 5, seed + 1))
    lines = np.maximum(step(0.0085, 0.0045, np.abs(rim - 0.0205)), step(0.0070, 0.0035, np.abs(w)) * step(0.12, 0.20, s) * step(0.86, 0.76, s))
    lines = lines * step(0.02, 0.10, s) * (1 if tip else step(1.0, 0.90, s))
    colour = mix(colour, (42, 36, 72), 0.92 * lines)
    colour = mix(colour, BLUE, 0.80 * lines * shine)
    colour = mix(colour, (178, 152, 114), 0.85 * step(0.012, 0.006, rim))
    colour = mix(colour, RED, 0.70 * step(0.030, 0.012, np.hypot(0.16 * (s if tip else s - 1.0), w)))
    return colour + ((cell_random(np.floor(s * 28), np.floor(w * DENSITY), seed + 2) - 0.5) * 6)[..., None]


def painters():
    result = {"top": paint_top, "below": paint_below, "front": paint_front, "arm": paint_arm,
              "hand_out": lambda m: paint_hand(m, True), "hand_in": lambda m: paint_hand(m, False),
              "stub": lambda m: paint_limb(m[..., 0], m[..., 1], 141, (0.030, 0.265), hip=0.06),
              "plate": lambda m: paint_plate(m, 151, False), "blade": lambda m: paint_plate(m, 161, True)}
    for v in (0, 1):
        result[f"upper_{v}"] = lambda m, v=v: paint_limb(m[..., 0], m[..., 1], 101 + 10 * v, (0.342,), hip=0.10)
        result[f"lower_{v}"] = lambda m, v=v: paint_limb(m[..., 0], m[..., 1], 121 + 10 * v, (0.112, 0.302), tip=0.490)
    return result


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"eye": ([0, 0.45, 0.8, 1], [(246, 48, 60), (232, 28, 46), (188, 18, 36), (92, 16, 28)]),
             "pupil": ([0, 1], [(242, 46, 60), (238, 40, 54)]),
             "stalk": ([0, 0.4, 1], [(30, 26, 32), (44, 38, 42), (70, 58, 54)]),
             "feeler": ([0, 0.3, 1], [(120, 62, 44), (138, 74, 50), (110, 66, 52)]),
             "jaw": ([0, 0.3, 1], [(204, 148, 94), (182, 130, 86), (150, 108, 76)]),
             "thorn": ([0, 0.35, 1], [(214, 196, 176), (150, 100, 78), (92, 70, 58)])}
    for name, (stops, tones) in fills.items():
        x, y, w, h = PATCHES[name]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = ramp(np.linspace(0, 1, h), stops, tones)[:, None], True
    x, y, w, h = PATCHES["pupil"]
    colour[y + 3:y + 5, x + 3:x + 5] = (52, 8, 18)
    x, y, w, h = PATCHES["stalk"]
    colour[y + 1:y + 3, x + 2:x + 4] = colour[y + 1:y + 3, x + 8:x + 10] = (214, 200, 176)
    x, y, w, h = PATCHES["jaw"]
    ys, xs = np.mgrid[y:y + h, x:x + w]
    colour[y:y + h, x:x + w] *= (0.86 + 0.28 * noise(xs / 3.0, ys / 3.0, 221))[..., None]
    colour[y + 3:y + h - 2, x + 6] = (134, 94, 66)          # the seam between their two rows of plates
    colour[y + 2:y + 5, x + 1:x + 4] = (222, 172, 118)       # in front of them hang the cream-white palps
    colour[y + 5:y + 11, x + 1:x + 3] = (244, 234, 212)
    colour[y + 9:y + 11, x + 2] = (182, 130, 86)
    colour[y + 1:y + h, x] = (130, 92, 66)
    for island, painter in painters().items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(attrs[mask])
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = mask | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
        if island == "top":     # the gaps between the teeth of the brow
            gap = mask & (np.abs(attrs[..., 0]) < 0.176) & (attrs[..., 2] < brow(attrs[..., 0]))
            alpha &= ~paintkit.grow(gap, 3) | (mask & ~gap)
    return colour, alpha


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * k) % 200 + 55 for k in (67, 131, 197)]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, at {np.argwhere(count > 1)[:5].tolist()}"


# ---------------------------------------------------------------------------------------------
# Animations. A pose is given in the space of the crab, before `root` turns it: where the body is and how it is turned, where
# each foot stands, and where the limbs point. `rotations` makes from it what each bone does relative to its parent.

def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def tilt(pitch=0.0, roll=0.0, yaw=0.0):
    """Front up, right side down, turned to the right; degrees."""
    return about((0, -1, 0), yaw) @ about((1, 0, 0), pitch) @ about((0, 0, -1), roll)


class Pose:
    def __init__(self):
        self.shift, self.turn = np.zeros(3), np.eye(3)
        self.feet = {}      # by (number, side): how far a foot is from its resting place, in shares of the width
        self.legs = {}      # or where thigh and shin point, in the space of the body
        self.arms = {}      # by side: how arm and hand are turned on the body, and how far the finger is open
        self.paddles = {}   # by side: how the three pieces are turned on the body
        self.small = {}     # by name: eyes, feelers and jaws


def rotations(pose, legs, claws, paddles):
    """What each bone does relative to its parent, as matrices."""
    result = {"body": pose.turn}
    for leg in legs:
        key = leg.number, leg.side
        if key in pose.legs:
            thigh, shin = leg.turned(*(np.array(d, float) for d in pose.legs[key]))
            result[leg.name] = thigh
        else:
            hip = BODY + SIZE * pose.shift + pose.turn @ (leg.hip - BODY)
            thigh, shin = leg.solve(leg.foot + SIZE * np.asarray(pose.feet.get(key, (0, 0, 0)), float), hip)
            result[leg.name] = pose.turn.T @ thigh
        result[f"{leg.name}_lower"] = thigh.T @ shin
    for claw in claws:
        arm, hand, gape = pose.arms.get(claw.side, (np.eye(3), np.eye(3), 0))
        along, up = claw.axes()
        result[claw.name], result[f"{claw.name}_hand"] = arm, arm.T @ hand
        result[f"{claw.name}_finger"] = about(np.cross(along, up), gape)
    for paddle in paddles:
        before = np.eye(3)
        for name, turn in zip(paddle.names, pose.paddles.get(paddle.side, [np.eye(3)] * 3)):
            result[name], before = before.T @ turn, turn
    for part in ("eye", "antenna", "antennule", "jaw"):
        for name, _ in SIDES:
            result[f"{part}_{name}"] = pose.small.get(f"{part}_{name}", np.eye(3))
    return result


def make_clip(length, steps, pose_at, root=((0, 0, 0), (0, 0, 0))):
    clip = animkit.Clip(length, steps)
    legs, claws, paddles = [Leg(n, side) for _, side in SIDES for n in LEGS], [Claw(side) for _, side in SIDES], [Paddle(side) for _, side in SIDES]
    cache = {}

    def at(phase):
        if phase not in cache:
            pose = pose_at(phase)
            cache[phase] = pose, rotations(pose, legs, claws, paddles)
        return cache[phase]
    clip.hold("root", "rotation", root[0])
    clip.hold("root", "position", [SIZE * v for v in root[1]])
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
    return np.sin(np.pi * np.clip((phase - start) / (end - start), 0, 1)) ** 2


STRIDE_TIME, ON_GROUND = 0.50, 0.58
STRIDE = 0.8 * STRIDE_TIME * ON_GROUND      # at 0.8 widths of the shell per second
SIDEWAYS = (0, 90, 0)                       # `root` while the left side leads


def animations():
    sine = animkit.sine
    claws, paddles = {side: Claw(side) for _, side in SIDES}, {side: Paddle(side) for _, side in SIDES}
    clips = {}

    def nudge(side, arm_turn, hand_turn, gape, hand_lift=0.0, arm_lift=0.0):
        """Small movements from the resting place: arm and hand turned outwards and raised, the finger opened."""
        claw = claws[side]
        arm = about((0, -side, 0), arm_turn) @ about((0, 0, side), arm_lift)
        hand = arm @ about(np.cross(claw.axes()[0], (0, 1, 0)), hand_lift) @ about((0, -side, 0), hand_turn)
        return arm, hand, gape

    def drift(side, amount, phase, cycles=1):
        """The paddles held out behind, hardly moving."""
        up = [about((0, 0, side), amount * sine(phase, cycles, 40 * k + 50 * side)) for k in range(3)]
        return [up[0], up[0] @ up[1], up[0] @ up[1] @ up[2]]

    def face(pose, phase, flicks, chew, feel=6.0):
        """Eyes, feelers and jaws. The small feelers twitch down quickly, one after the other, as when it smells the water."""
        for name, side in SIDES:
            twitch = max(bump(phase, t, t + 0.05) for t in flicks) if side > 0 else max(bump(phase, t + 0.025, t + 0.075) for t in flicks)
            pose.small[f"antennule_{name}"] = tilt(6 * sine(phase, 1, 60 * side) - 34 * twitch)
            pose.small[f"antenna_{name}"] = tilt(feel * sine(phase, 1, 50 + 60 * side), 0, feel * sine(phase, 2 if feel > 5 else 1, 80 * side))
            pose.small[f"jaw_{name}"] = tilt(2.5 + 2.5 * sine(phase, chew, 90 + 90 * side)) @ about((0, -side, 0), 2.5 + 2.5 * sine(phase, chew, 90 * side))

    def idle(phase):
        pose = Pose()
        pose.shift = np.array([0.006 * sine(phase), 0.005 * sine(phase, 2, 40), 0.004 * sine(phase, 1, 100)])
        pose.turn = tilt(1.0 * sine(phase, 1, 60), 0.8 * sine(phase, 1, 20))
        pick, feel, tap = bump(phase, 0.10, 0.42), bump(phase, 0.55, 0.88), bump(phase, 0.45, 0.60)
        pose.arms = {1: nudge(1, 3 * pick, -7 * pick, 3 + 15 * pick + 3 * feel, 7 * pick), -1: nudge(-1, 2 * feel, 8 * feel, 3 + 13 * feel, 6 * feel)}
        pose.feet = {(2, 1): (0.03 * tap, 0.05 * tap, -0.02 * tap), (3, -1): (0, 0.04 * bump(phase, 0.02, 0.14), 0.02 * bump(phase, 0.02, 0.14))}
        pose.paddles = {side: drift(side, 3, phase) for _, side in SIDES}
        face(pose, phase, (0.05, 0.13, 0.38, 0.62, 0.70), 5)
        pose.small["eye_right"], pose.small["eye_left"] = tilt(0, 14 * bump(phase, 0.30, 0.44)), tilt(0, -12 * bump(phase, 0.70, 0.82))
        return pose
    clips["idle"] = make_clip(3.6, 72, idle)

    def rest(phase):
        """Lower on its legs, only breathing."""
        pose = Pose()
        pose.shift = np.array([0, -0.045 + 0.003 * sine(phase), 0])
        pose.turn = tilt(-1.0 + 0.5 * sine(phase, 1, 60), 0)
        for _, side in SIDES:
            pose.arms[side] = nudge(side, -2 + 0.6 * sine(phase, 1, 60 * side), -2, 1 + 1.0 * sine(phase, 1, 90), 2 + 0.8 * sine(phase, 1, 40), 2)
            pose.paddles[side] = drift(side, 1.2, phase)
        face(pose, phase, (0.20, 0.66), 3, 3.0)
        return pose
    clips["rest"] = make_clip(4.0, 80, rest)

    def crawl(phase):
        """Sideways, to the left. A foot on the ground stays there, so under the body it moves back; neighbouring feet, and the
        two of a pair, take turns. The legs ahead pull and those behind push."""
        pose = Pose()
        pose.shift = np.array([0.004 * sine(phase, 2, 30), 0.012 + 0.007 * sine(phase, 2, 90), 0])
        pose.turn = tilt(0.8 * sine(phase), 1.5 + 0.8 * sine(phase, 1, 90))
        for name, side in SIDES:
            for number in LEGS:
                at = (phase + 0.5 * ((number + (side > 0)) % 2) + 0.04 * number) % 1.0
                if at < ON_GROUND:
                    along, lift = 2 * at / ON_GROUND - 1, 0.0
                else:
                    share = (at - ON_GROUND) / (1 - ON_GROUND)
                    along, lift = np.cos(np.pi * share), np.sin(np.pi * share)
                pose.feet[number, side] = (along * STRIDE / 2 - side * 0.030, 0.065 * lift, 0)
            swing = 2.5 * sine(phase, 1, 90 * side)
            pose.arms[side] = nudge(side, 3 + swing, 2 + swing, 3, 7, 3)
            pose.paddles[side] = [about((0, 0, side), 16) @ turn for turn in drift(side, 4, phase)]     # clear of the last walking pair
            pose.small[f"eye_{name}"] = tilt(0, -5)
        pose.small |= {f"antenna_{name}": tilt(3 * sine(phase, 1, 90 * side), 0, 3 * sine(phase, 1, 60)) for name, side in SIDES}
        return pose
    clips["crawl"] = make_clip(STRIDE_TIME, 50, crawl, (SIDEWAYS, (0, 0, 0)))

    def scull(side, phase, beats, reach):
        """A paddle goes round behind the body like a screw: up and down, and feathered so that it always pushes away from the
        way ahead. The two plates bend after the stalk."""
        def swing(lag):
            return sine(phase, beats, lag + (0 if side > 0 else 150))
        up, late, last = swing(0), swing(45), swing(80)
        lead = swing(90)
        directions = [(side * (0.78 + 0.10 * lead), 0.42 + 0.30 * reach * up, 0.55 - 0.12 * lead),
                      (side * (0.62 + 0.22 * lead), 0.38 + 0.62 * reach * late, 0.72 - 0.10 * lead),
                      (side * (0.36 + 0.30 * lead), 0.32 + 0.85 * reach * last, 0.86)]
        ups = [about(directions[k], side * twist * reach * lead) @ np.array([side * -0.45, 1.0, -0.35]) for k, twist in enumerate((12, 38, 52))]
        return paddles[side].turned(directions, ups)

    def swim(beats, reach, flat):
        """The left claw reaches ahead and the right one is folded away; the legs are drawn along behind."""
        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0, 0.170 - 0.105 * flat + 0.008 * sine(phase, beats, 40), 0])
            pose.turn = tilt(5 - 3 * flat + 0.8 * sine(phase, beats, 100), 9 - 5 * flat + 1.0 * sine(phase, beats, 20))
            sway = sine(phase, 1, 60)
            first, second = aim(claws[-1], (0.95, 0.02 + 0.02 * sway, -0.36 + 0.14 * flat), (0.97, 0.02 + 0.03 * sway, -0.16 + 0.10 * flat), (0.0, 1.0, 0.45))
            pose.arms[-1] = first, second, 2
            pose.arms[1] = nudge(1, -5 + 1.0 * sway, -14, 1, 6 + sway, 4)
            for number in LEGS:
                back, ripple = (number - 2) * 0.24 + 0.14, 0.05 * sine(phase, 1, 60 * number)
                pose.legs[number, 1] = (0.95, 0.10 - 0.06 * flat + ripple, back), (0.95, -0.34 + 0.16 * flat + ripple, back + 0.08)
                pose.legs[number, -1] = (-0.72, -0.10 + ripple, 0.10 + 1.6 * back), (0.62 + 0.25 * flat, -0.50 + 0.15 * flat + ripple, 0.10 + 1.1 * back)
            for name, side in SIDES:
                pose.paddles[side] = scull(side, phase, beats, reach)
                pose.small[f"eye_{name}"] = tilt(-22, 14)
                pose.small[f"antenna_{name}"] = tilt(0, 0, 34 + 4 * sine(phase, 1, 80 * side))
            return pose
        return pose_at
    clips["swim"] = make_clip(0.8, 64, swim(2, 1.0, 0.0), (SIDEWAYS, (0, 0, 0)))
    clips["dart"] = make_clip(0.36, 48, swim(2, 1.1, 1.0), (SIDEWAYS, (0, 0, 0)))

    def threat(phase):
        pose = Pose()
        breath = sine(phase)
        pose.shift = np.array([0.010 * sine(phase, 1, 90), 0.055 + 0.006 * breath, 0.02])
        pose.turn = tilt(20 + 1.5 * breath, 0)
        for _, side in SIDES:
            wave = sine(phase, 1, 60 + 50 * side)
            first, second = aim(claws[side], (0.95, 0.12 + 0.03 * wave, -0.24), (0.80, 0.56 + 0.05 * wave, -0.16), (-0.56, 0.80, 0.10))
            pose.arms[side] = first, second, 34 + 5 * wave
            pose.feet[1, side] = (side * -0.02, 0, -0.02)
            pose.feet[3, side] = (side * 0.02, 0, 0.02)
            pose.paddles[side] = [turn @ about((1, 0, 0), 12) for turn in drift(side, 3, phase)]
        face(pose, phase, (0.3, 0.8), 3)
        return pose
    clips["threat"] = make_clip(2.4, 48, threat)

    def flop(phase):
        """On its back, rocking on the shell; the legs grope for the ground and the paddles beat now and then."""
        pose = Pose()
        rock = sine(phase, 2)
        pose.shift = np.array([0.012 * rock, 0, 0])
        pose.turn = tilt(2 * sine(phase, 2, 70), 3.0 * rock)
        for _, side in SIDES:
            for number in LEGS:
                kick, curl = sine(phase, 3, 95 * number + 60 * side), sine(phase, 3, 95 * number + 60 * side + 70)
                back = (number - 2) * 0.38
                pose.legs[number, side] = (side * 0.80, -0.42 - 0.24 * kick, back), (side * (-0.22 + 0.34 * curl), -0.80, 0.8 * back + 0.12 * kick)
            open_ = bump(phase, 0.25 + 0.18 * side, 0.60 + 0.18 * side)
            first, second = aim(claws[side], (0.90, -0.22 - 0.12 * open_, -0.45), (0.10 + 0.55 * open_, -0.22 - 0.14 * open_, -0.86), (-0.15, 0.95, 0.10))
            pose.arms[side] = first, second, 6 + 26 * open_
            flap = bump(phase, 0.05, 0.30) + bump(phase, 0.52, 0.80)
            pose.paddles[side] = [about((0, 0, side), -14) @ turn for turn in drift(side, 4 + 9 * flap, phase, 4)]
        face(pose, phase, (0.4,), 4)
        for name, side in SIDES:    # laid back, clear of the ground
            pose.small[f"antenna_{name}"] = tilt(-38 + 3 * sine(phase, 2, 70 * side), 0, side * 30)
        return pose
    clips["flop"] = make_clip(2.4, 96, flop, ((0, 0, 180), (0, 0.472, 0)))
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    crab = build()
    print(f"{len(crab.faces())} faces, {crab.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", crab.json(bounds=(0.4, 0.3, 0.04)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(crab) if args.layout else paint(crab)))
    check_layout(crab)

