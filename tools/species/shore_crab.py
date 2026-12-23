"""Common shore crab (Carcinus maenas): model, texture and animations.

    python tools/species/shore_crab.py            writes the three asset files
    python tools/species/shore_crab.py --layout   writes a texture that shows the layout instead

An adult with a carapace 6 cm wide at real size, 16 units to the block, so 0.96 units. It stands on the ground,
y = 0, with its claws folded in front.

Not a fish, so nothing here follows their plan. All measures below are shares of the width of the carapace, as in the
books: x to the side, y up, and z from the front edge backwards; `place` turns them into units of the model.
Every limb is a chain of stiff pieces. The animations say where feet, body and claws are; `Leg.solve` finds the joints,
so that a foot on the ground stays where it is while the body moves over it.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "shore_crab"
WIDTH, HEIGHT = 256, 128
SIZE = 0.96                 # width of the carapace in units
LENGTHEN, MIDDLE = 1.06, 0.39  # the outline is drawn a little too short; where its middle lies
DENSITY = 100               # texels to the width of the carapace


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, z):
    return SIZE * np.array([x, y, z * LENGTHEN - MIDDLE])


# ---------------------------------------------------------------------------------------------
# Body. Points of the right half; the left mirrors them.

RIM = {"front": (0, 0.452, 0.026), "gap": (0.040, 0.452, 0.030), "brow": (0.106, 0.450, 0.040), "socket_in": (0.116, 0.456, 0.090),
       "socket_out": (0.180, 0.454, 0.096), "notch_1": (0.262, 0.450, 0.122), "notch_2": (0.322, 0.446, 0.160), "notch_3": (0.386, 0.441, 0.230),
       "notch_4": (0.434, 0.434, 0.328), "behind": (0.452, 0.428, 0.400), "side_1": (0.385, 0.410, 0.500), "side_2": (0.300, 0.392, 0.605),
       "side_3": (0.195, 0.372, 0.690), "corner": (0.150, 0.362, 0.725), "back": (0, 0.360, 0.735)}
# The five teeth between the eye and the widest place, each on two points of the rim, and the lobes between the eyes:
# one in the middle and one on either side of it.
TEETH = [((0.236, 0.446, 0.048), "socket_out", "notch_1"), ((0.303, 0.442, 0.078), "notch_1", "notch_2"), ((0.370, 0.436, 0.122), "notch_2", "notch_3"),
         ((0.439, 0.430, 0.196), "notch_3", "notch_4"), ((0.500, 0.424, 0.310), "notch_4", "behind")]
LOBE_MIDDLE = [(0.034, 0.452, 0.029), (0.016, 0.446, -0.003)]
LOBE_SIDE = [(0.042, 0.452, 0.030), (0.106, 0.450, 0.040), (0.090, 0.445, 0.013), (0.060, 0.445, 0.007)]

DOME = {"m0": (0, 0.542, 0.130), "m1": (0.105, 0.540, 0.155), "m2": (0.205, 0.536, 0.195), "m3": (0.305, 0.524, 0.265), "m4": (0.350, 0.514, 0.370),
        "m5": (0.310, 0.505, 0.480), "m6": (0.225, 0.490, 0.570), "m7": (0.120, 0.462, 0.640), "m8": (0, 0.460, 0.655),
        "a0": (0, 0.598, 0.270), "a1": (0.105, 0.592, 0.285), "b0": (0, 0.584, 0.420), "b1": (0.085, 0.570, 0.415), "b2": (0.215, 0.584, 0.380),
        "c0": (0, 0.562, 0.545), "c1": (0.100, 0.560, 0.535)}
RIM_TO_DOME = ["m0", "m1", "m1", "m1", "m2", "m2", "m3", "m3", "m4", "m4", "m5", "m6", "m7", "m7", "m8"]
CROWN = ["m0 m1 a1 a0", "m1 m2 b2 a1", "m2 m3 b2", "m3 m4 b2", "m4 m5 b2", "m5 m6 c1 b2", "a0 a1 b1 b0", "a1 b2 b1", "b1 b2 c1", "b0 b1 c1 c0",
         "c1 m6 m7", "c0 c1 m7 m8"]

# Below: a wall that draws in from the rim, and the breastplate with the tail folded under it.
BELOW = {"u0": (0, 0.345, 0.075), "u1": (0.130, 0.345, 0.095), "u2": (0.270, 0.350, 0.200), "u3": (0.345, 0.345, 0.340), "u4": (0.290, 0.310, 0.500),
         "u5": (0.150, 0.290, 0.640), "u6": (0, 0.285, 0.655),
         "v0": (0, 0.205, 0.135), "v1": (0.105, 0.205, 0.145), "v2": (0.200, 0.195, 0.270), "v3": (0.205, 0.190, 0.430), "v4": (0.125, 0.195, 0.590),
         "v5": (0, 0.195, 0.610), "w": (0, 0.185, 0.380)}
RIM_TO_BELOW = ["u0", "u0", "u1", "u1", "u1", "u2", "u2", "u3", "u3", "u3", "u4", "u4", "u5", "u5", "u6"]
BELLY = ["u0 u1 v1 v0", "u1 u2 v2 v1", "u2 u3 v3 v2", "u3 u4 v3", "u4 u5 v4 v3", "u5 u6 v5 v4", "v0 v1 v2 w", "w v2 v3", "w v3 v4 v5"]
FACING = {"u0 u1 v1 v0", "u1 u2 v2 v1"}  # drawn on the texture as seen from the front, like the wall before the notches

TOP_CORNER, BELOW_CORNER, FRONT_CORNER = (2 + 50, 2), (108, 4), (162, 4)
CENTRE = np.array([0, 0.36, 0.37])

# The same from afar.
FAR_RIM = [(0, 0.450, 0.008), (0.110, 0.448, 0.025), (0.245, 0.446, 0.068), (0.385, 0.436, 0.150), (0.485, 0.426, 0.312), (0.300, 0.392, 0.605), (0.150, 0.362, 0.725), (0, 0.360, 0.735)]
FAR_DOME = [(0, 0.585, 0.24), (0.215, 0.570, 0.30), (0.215, 0.570, 0.42), (0, 0.560, 0.55)]


def body_uv(island, point):
    x, y, z = point
    if island == "top":
        return TOP_CORNER[0] + x * DENSITY, TOP_CORNER[1] + z * LENGTHEN * DENSITY + 1
    if island == "below":
        return BELOW_CORNER[0] + abs(x) * DENSITY, BELOW_CORNER[1] + z * LENGTHEN * DENSITY
    return FRONT_CORNER[0] + abs(x) * DENSITY, FRONT_CORNER[1] + (0.46 - y) * DENSITY


def add_plate(mesh, island, points, far=False, outward=None):
    """A face of the body and its mirror image. The top of the shell has a picture of both sides, the rest one for both."""
    for side in (1, -1):
        there = [np.array(p) * (side, 1, 1) for p in points]
        direction = np.mean(there, axis=0) - CENTRE if outward is None else np.array(outward)
        mesh.add([place(*p) for p in there], [body_uv(island, p) for p in there], outward=direction, island=island,
                 attrs=[tuple(p) for p in there], mirrored=far or (side < 0 and island != "top"))


def middle_lobe():
    (a, ay, az), (b, by, bz) = LOBE_MIDDLE
    return [(-a, ay, az), (a, ay, az), (b, by, bz), (-b, by, bz)]


def add_body(mesh):
    rim = list(RIM.values())
    for i in range(len(rim) - 1):
        add_plate(mesh, "top", [rim[i], rim[i + 1], DOME[RIM_TO_DOME[i + 1]], DOME[RIM_TO_DOME[i]]], outward=(0, 1, 0))
        add_plate(mesh, "front" if i < 5 else "below", [rim[i], rim[i + 1], BELOW[RIM_TO_BELOW[i + 1]], BELOW[RIM_TO_BELOW[i]]])
    for names in CROWN:
        add_plate(mesh, "top", [DOME[n] for n in names.split()], outward=(0, 1, 0))
    for names in BELLY:
        add_plate(mesh, "front" if names in FACING else "below", [BELOW[n] for n in names.split()])
    for tip, a, b in TEETH:
        add_plate(mesh, "top", [RIM[a], tip, RIM[b]], outward=(0, 1, 0))
    add_plate(mesh, "top", LOBE_SIDE, outward=(0, 1, 0))
    lobe = middle_lobe()
    mesh.add([place(*p) for p in lobe], [body_uv("top", p) for p in lobe], outward=(0, 1, 0), island="top", attrs=lobe)
    for side in (1, -1):  # the feelers beside the forehead
        foot = np.array([0.098, 0.425, 0.045])
        points = [foot, foot + (0.020, 0.004, 0), foot + (0.050, 0.075, -0.170)]
        mesh.add([place(*(p * (side, 1, 1))) for p in points], patch("feeler", [(0, 0), (1, 0), (0.5, 1)]), outward=(0, 1, 0.4), island="feeler", mirrored=True)


def add_far_body(mesh):
    for i in range(len(FAR_RIM) - 1):
        a, b = min(3, (0, 0, 1, 1, 2, 2, 3, 3)[i]), min(3, (0, 0, 1, 1, 2, 2, 3, 3)[i + 1])
        add_plate(mesh, "top", [FAR_RIM[i], FAR_RIM[i + 1], FAR_DOME[b], FAR_DOME[a]], far=True, outward=(0, 1, 0))
    add_plate(mesh, "top", FAR_DOME, far=True, outward=(0, 1, 0))
    below = [BELOW[n] for n in ("v0", "v2", "v4", "v5")]
    add_plate(mesh, "front", [FAR_RIM[0], FAR_RIM[2], below[1], below[0]], far=True)
    for i, (a, b) in ((2, (1, 1)), (4, (1, 2)), (5, (2, 3))):
        end = {2: 4, 4: 5, 5: 7}[i]
        add_plate(mesh, "below", [FAR_RIM[i], FAR_RIM[end], below[b], below[a]], far=True)
    add_plate(mesh, "below", below, far=True)


PATCHES = {"eye": (218, 4, 12, 9), "stalk": (218, 15, 12, 6), "feeler": (232, 4, 3, 16)}  # corner and size


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


EYE_ROOT, EYE_TIP = np.array([0.140, 0.440, 0.105]), np.array([0.156, 0.520, 0.052])


def add_eye(mesh, side, far=False):
    """A dark egg on a short stalk, standing in its socket."""
    foot, tip = place(*(EYE_ROOT * (side, 1, 1))), place(*(EYE_TIP * (side, 1, 1)))
    along = unit(tip - foot)
    a = unit(np.cross(along, (0, 0, 1)))
    b = np.cross(along, a)
    turns = np.radians([45, 135, 225, 315])

    def ring(share, radius):
        return [foot + share * (tip - foot) + SIZE * radius * (np.cos(t) * a + np.sin(t) * b) for t in turns]
    rings = [ring(0, 0.024), ring(0.45, 0.026), ring(0.74, 0.034)]
    if far:
        rings = [ring(0, 0.03), ring(0.6, 0.038)]
    for i in range(4):
        j = (i + 1) % 4
        middle = (foot + tip) / 2
        if not far:
            mesh.add([rings[0][i], rings[0][j], rings[1][j], rings[1][i]], patch("stalk", [(0, 1), (1, 1), (1, 0), (0, 0)]), inside=middle, island="stalk", mirrored=True)
            mesh.add([rings[1][i], rings[1][j], rings[2][j], rings[2][i]], patch("eye", [(0, 1), (1, 1), (1, 0.5), (0, 0.5)]), inside=middle, island="eye", mirrored=True)
        mesh.add([rings[-1][i], rings[-1][j], tip], patch("eye", [(0, 0.5), (1, 0.5), (0.5, 0)]), inside=middle, island="eye", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Limbs. A piece has four edges: one above, one below, and one on either side.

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


#        hip              heading of the thigh and of the shin, size, height of the knee
LEGS = {1: ((0.280, 0.285, 0.350), -22, -46, 0.95, 0.480),
        2: ((0.270, 0.280, 0.455), -4, -8, 1.02, 0.500),
        3: ((0.230, 0.275, 0.560), 17, 22, 1.00, 0.485),
        4: ((0.165, 0.270, 0.640), 46, 66, 0.84, 0.430)}
THIGH, SHIN = 0.50, 0.665
UPPER_CORNER, LOWER_CORNER, LEG_BREADTH = ((108, 92), (108, 109)), ((168, 92), (168, 109)), 13


def heading(degrees):
    """From the crab's right (0) towards its tail (90)."""
    return np.array([np.cos(np.radians(degrees)), 0, np.sin(np.radians(degrees))])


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

    def rings(self):
        """Thigh; wrist, shin and claw with a narrower end that stays inside the thigh however the knee bends."""
        s = SIZE * self.size * (1 if self.number < 4 else 1.1)
        up = np.array([0, 1.0, 0])
        a, b = unit(self.knee - self.hip), unit(self.foot - self.knee)
        out = np.cross(self.hinge, b)
        out = out if out[1] > 0 else -out     # the side of the bow
        paddle = 1.12 if self.number == 4 else 1
        upper = [section(self.hip + share * (self.knee - self.hip), a, up, s * h, s * w) for share, h, w in ((-0.04, 0.040, 0.036), (0.42, 0.062, 0.044), (0.975, 0.050, 0.038))]
        lower = [section(self.knee - 0.032 * s * a, a, up, 0.048 * s, 0.036 * s), section(self.knee + 0.012 * s * b, unit(a + b), out, 0.056 * s, 0.043 * s)]
        lower += [section(self.knee + self.shin * share * b + s * bow * out, unit(b + tilt * out), out, s * h, s * w)
                  for share, bow, tilt, h, w in ((0.215, 0.036, 0.2, 0.046 * paddle, 0.036), (0.625, 0.036, -0.1, 0.040 * paddle, 0.030))]
        tip = np.repeat([self.foot], 4, axis=0)
        return upper, lower + [tip]


UPPER_SPOTS, LOWER_SPOTS = (0.01, 0.22, 0.51), (0.0, 0.05, 0.17, 0.44, 0.70)


def add_leg(model, leg):
    variant, first = (leg.number + 1) % 2, leg.side > 0 and leg.number in (2, 3)
    upper, lower = leg.rings()
    thigh = model.bone(leg.name, "body", leg.hip)
    shin = model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    add_tube(thigh, f"upper_{variant}", upper, UPPER_SPOTS, UPPER_CORNER[variant], LEG_BREADTH, first)
    add_tube(shin, f"lower_{variant}", lower, LOWER_SPOTS, LOWER_CORNER[variant], LEG_BREADTH, first)
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()

    def roof(ring_):  # as wide as the leg looks: both sheets hang from the upper edge
        low = ring_[2]
        return np.array([ring_[0], low + 1.1 * (ring_[1] - ring_.mean(axis=0)), low, low + 1.1 * (ring_[3] - ring_.mean(axis=0))])
    add_tube(thigh, f"upper_{variant}", [roof(upper[1] + 0.9 * (upper[0].mean(axis=0) - upper[1].mean(axis=0))), roof(upper[2])], (0.01, 0.51), UPPER_CORNER[variant], LEG_BREADTH, False, far=True)
    add_tube(shin, f"lower_{variant}", [roof(lower[1]), roof(lower[3]), lower[4]], (0.05, 0.44, 0.70), LOWER_CORNER[variant], LEG_BREADTH, False, far=True)


# A claw: arm and wrist are one piece, the hand with its fixed finger another, the movable finger the third.
SHOULDER, ELBOW, WRIST = (0.235, 0.285, 0.290), (0.455, 0.325, 0.165), (0.480, 0.350, 0.010)
HAND_ALONG, HAND_UP = unit((-0.72, -0.30, -0.62)), (0, 1, -0.35)
ARM_CORNER, ARM_BREADTH = (2, 90), 26
HAND_CORNERS = {"hand_out": (162, 34), "hand_in": (162, 62)}
FINGER_PIVOT = (0.300, 0.065)
HAND_TOP = 0.145


class Claw:
    def __init__(self, side):
        self.side = side
        self.flip = np.array([side, 1, 1])
        self.shoulder, self.elbow, self.wrist = (place(*p) for p in (SHOULDER, ELBOW, WRIST))
        self.size = SIZE * (1.0 if side > 0 else 0.94)  # one is always a little stronger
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


PALM = [(-0.030, 0.034, -0.034, 0.032), (0.150, 0.124, -0.106, 0.090), (0.325, 0.118, -0.124, 0.058)]     # along, upper and lower edge, half thickness
FIXED = [(0.300, 0.004, -0.121, 0.052), (0.460, -0.040, -0.112, 0.036)]
FIXED_TIP = (0.625, -0.030)
MOVING = [(0.275, 0.116, 0.012, 0.040), (0.450, 0.136, 0.054, 0.040)]
MOVING_TIP = (0.615, -0.004)


def add_hand_face(mesh, claw, points, far=False):
    """Seen on the texture from the side on which it lies."""
    inside = np.mean([p for p in points], axis=0)
    outer = inside[2] > 0
    island = "hand_out" if outer else "hand_in"
    x, y = HAND_CORNERS[island]
    space = [claw.at(*p) for p in points]
    return space, [(x + 4 + a * DENSITY, y + (HAND_TOP - b) * DENSITY) for a, b, _ in points], island


def add_claw(model, claw):
    first = claw.side > 0
    arm = model.bone(claw.name, "body", claw.shoulder * claw.flip)
    hand = model.bone(f"{claw.name}_hand", claw.name, claw.wrist * claw.flip)
    finger = model.bone(f"{claw.name}_finger", f"{claw.name}_hand", claw.at(*FINGER_PIVOT, 0))
    s = claw.size
    a, b = unit(claw.elbow - claw.shoulder), unit(claw.wrist - claw.elbow)
    up = np.array([0, 1.0, 0])
    knee = unit(a + b)
    rings = [section(claw.shoulder, a, up, 0.050 * s, 0.045 * s), section(claw.elbow - 0.055 * s * a, a, up, 0.072 * s, 0.055 * s),
             section(claw.elbow + 0.050 * s * knee, knee, up, 0.092 * s, 0.082 * s), section(claw.wrist + 0.012 * s * b, b, up, 0.056 * s, 0.050 * s)]
    rings = [r * claw.flip for r in rings]
    spots = (0.0, 0.22, 0.34, 0.50)
    add_tube(arm, "arm", rings, spots, ARM_CORNER, ARM_BREADTH, first)
    # the thorn on the inner side of the wrist
    thorn = [claw.elbow + 0.02 * s * a + s * np.array(p) for p in ((-0.03, 0.045, -0.055), (-0.055, 0.030, 0.0), (-0.115, 0.050, -0.075))]
    arm.add([p * claw.flip for p in thorn], [(ARM_CORNER[0] + u, ARM_CORNER[1] + v) for u, v in ((30, 3), (36, 3), (33, 8))], outward=(0, 1, 0), island="arm", mirrored=True)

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
                space, uvs, island = add_hand_face(mesh, claw, points)
                mesh.add(space, uvs, inside=middle, island=island, attrs=[(*p, float(inner)) for p in points], mirrored=far or not first)

    palm = [hexagon(*p) for p in PALM]
    skin(hand, palm)
    for half in ((0, 1, 2, 3), (3, 4, 5, 0)):
        points = [palm[-1][i] for i in half]
        space, uvs, island = add_hand_face(hand, claw, points)
        hand.add(space, [(u - 1.5, v) for u, v in uvs], outward=claw.along * claw.flip, island=island, mirrored=True)
    skin(hand, [diamond(*p) for p in FIXED] + [[(*FIXED_TIP, 0)] * 4])
    skin(finger, [diamond(*p) for p in MOVING] + [[(*MOVING_TIP, 0)] * 4], inner=True)

    # from afar
    far_arm = model.far[claw.name] = Mesh()
    add_tube(far_arm, "arm", [rings[0], rings[2], rings[3]], (0.0, 0.34, 0.50), ARM_CORNER, ARM_BREADTH, False, far=True)
    far_hand = model.far[f"{claw.name}_hand"] = Mesh()
    skin(far_hand, [diamond(*p) for p in (PALM[0], (0.18, 0.125, -0.112, 0.098), (0.33, -0.012, -0.121, 0.055))] + [[(*FIXED_TIP, 0)] * 4], far=True)
    far_finger = model.far[f"{claw.name}_finger"] = Mesh()
    for thick in (0.045, -0.045):
        space, _, _ = add_hand_face(far_finger, claw, [(0.17, 0.122, 0), (*MOVING_TIP, 0), (0.32, 0.02, thick)])
        _, uvs, island = add_hand_face(far_finger, claw, [(0.28, 0.115, 0), (*MOVING_TIP, 0), (0.38, 0.085, thick)])  # clear of its teeth
        far_finger.add(space, uvs, outward=claw.out * claw.flip * np.sign(thick), island=island, mirrored=True)


SIDES = (("left", -1), ("right", 1))
BODY = place(0, 0.30, 0.37)     # what the body turns about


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
        add_claw(model, Claw(side))
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side))
    return model


# ---------------------------------------------------------------------------------------------
# Painting.

SHELL = [(37, 41, 28), (58, 62, 34), (88, 90, 44), (121, 117, 57), (154, 144, 76)]
PALE = (188, 172, 98)


def outline():
    """The true edge of the right half, teeth and lobes included, as (x, z)."""
    points = [(0, -0.003), (0.016, -0.003), (0.034, 0.029), (0.042, 0.030), (0.060, 0.007), (0.090, 0.013), (0.106, 0.040), (0.116, 0.090), (0.180, 0.096)]
    for tip, _, b in TEETH:
        points += [(tip[0], tip[2]), (RIM[b][0], RIM[b][2])]
    return points + [(RIM[n][0], RIM[n][2]) for n in ("side_1", "side_2", "side_3", "corner", "back")]


def line(x, z, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, z, points)[0])


def paint_top(attrs):
    """Dark mottled olive; furrows between the regions of the shell, pale marks along them, granules in rows."""
    x, z = attrs[..., 0], attrs[..., 2]
    side = np.abs(x)
    wobble = 0.030 * (noise(side * 22 + 3, z * 22, 5) - 0.5)
    cloud = 0.55 * noise(side * 11 + 2, z * 11 + 9, 11) + 0.25 * noise(x * 13 + 40, z * 13, 12) + 0.20 * noise(x * 30 + 70, z * 30, 13)
    tone = 0.50 + 1.35 * (cloud - 0.5)
    # the swellings catch what light there is, the slopes to the edge fall off
    swelling = np.maximum.reduce([step(0.13, 0.02, np.hypot(side * 0.8, z - 0.26)), step(0.13, 0.03, np.hypot(side - 0.235, z - 0.40)), 0.8 * step(0.10, 0.02, np.hypot(side, z - 0.54))])
    edge, _ = polyline_distance(side, z, outline())
    tone = tone + 0.11 * swelling - 0.10 * step(0.12, 0.03, edge)
    tone = tone + 0.08 * step(0.50, 0.68, z)
    colour = ramp(tone, [0.10, 0.32, 0.52, 0.74, 0.95], SHELL)
    colour = mix(colour, colour * (0.92, 1.02, 1.0), step(0.45, 0.75, noise(x * 6 + 20, z * 6, 17)))
    # furrows: round the stomach, the H in the middle, and outwards to the last tooth
    for points, width, depth in (([(0.215, 0.165), (0.165, 0.245), (0.130, 0.325), (0.100, 0.375), (0.045, 0.400), (0, 0.405)], 0.026, 0.42),
                                 ([(0.100, 0.375), (0.086, 0.435), (0.098, 0.500), (0.080, 0.575)], 0.024, 0.42),
                                 ([(0.140, 0.315), (0.230, 0.295), (0.330, 0.305), (0.420, 0.335)], 0.020, 0.30),
                                 ([(0.0, 0.10), (0.0, 0.22)], 0.016, 0.22)):
        colour = mix(colour, (30, 33, 24), depth * line(side + wobble, z + wobble, points, width))
    # pale marks beside the furrows, most of them broken into drops
    drops = 0.45 + 0.55 * step(0.35, 0.6, noise(side * 48, z * 48, 23))
    for points, width, strength in (([(0.122, 0.385), (0.112, 0.420), (0.122, 0.470)], 0.018, 0.85), ([(0.060, 0.385), (0.030, 0.392)], 0.014, 0.6),
                                    ([(0.128, 0.292), (0.150, 0.275)], 0.018, 0.85), ([(0.060, 0.600), (0.095, 0.580), (0.118, 0.605), (0.106, 0.640)], 0.015, 0.7),
                                    ([(0.190, 0.470), (0.235, 0.500), (0.250, 0.545)], 0.016, 0.45), ([(0.050, 0.150), (0.110, 0.135)], 0.016, 0.45)):
        colour = mix(colour, PALE, strength * drops * line(side + wobble, z - wobble, points, width))
    for px, pz, size in ((0.190, 0.278, 0.013), (0.232, 0.273, 0.011), (0.275, 0.276, 0.013), (0.322, 0.283, 0.011), (0.365, 0.292, 0.013), (0.405, 0.305, 0.011), (0.055, 0.262, 0.010), (0.280, 0.205, 0.010)):
        colour = mix(colour, PALE, 0.8 * step(size, 0.5 * size, np.hypot(side - px, z - pz)))
    # scattered freckles, pale and dark
    ix, iz = np.floor(x * DENSITY / 2), np.floor(z * LENGTHEN * DENSITY / 2)
    chance = cell_random(ix, iz, 31)
    colour = mix(colour, PALE, 0.34 * (chance > 0.945))
    colour = mix(colour, (32, 36, 26), 0.26 * (chance < 0.075))
    # granules, densest in front
    grain = cell_random(np.floor(x * DENSITY), np.floor(z * LENGTHEN * DENSITY), 37)
    colour = colour + ((grain > 0.80) * 13.0 * step(0.75, 0.25, z) - (grain < 0.15) * 5.0)[..., None]
    # a beaded rim, and dark skin under the teeth
    beads = 0.55 + 0.45 * cell_random(np.floor(side * 50), np.floor(z * 50), 41)
    colour = mix(colour, (166, 164, 108), 0.62 * beads * step(0.016, 0.008, edge))
    return colour


SHELL_BELOW = (206, 194, 134)


def paint_below(attrs):
    """Yellowish breastplate of a male with its furrows, and on it the narrow tail; green towards the edge."""
    x, y, z = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    colour = mix(np.full((*x.shape, 3), SHELL_BELOW), (182, 176, 116), noise(x * 14, z * 14, 51))
    flat = y < 0.25
    for i, at in enumerate((0.235, 0.315, 0.395, 0.475, 0.555)):  # plates, one for each pair of limbs
        colour = mix(colour, (142, 126, 78), 0.6 * flat * line(x, z, [(0.05, at + 0.01), (0.23, at - 0.035 + 0.02 * i)], 0.011))
    half = np.interp(z, (0.22, 0.27, 0.42, 0.50, 0.66), (0.012, 0.030, 0.042, 0.075, 0.085))  # the tail points forwards
    tail = (z > 0.215) & (x < half)
    colour = mix(colour, (222, 212, 158), 0.8 * tail)
    colour = mix(colour, (128, 112, 68), 0.75 * (z > 0.205) * step(0.013, 0.005, np.abs(x - half)))
    for at in (0.29, 0.35, 0.41, 0.48, 0.55, 0.61):
        colour = mix(colour, (150, 136, 88), 0.55 * tail * step(0.010, 0.004, np.abs(z - at)))
    green = step(0.27, 0.42, y + 0.05 * (noise(x * 20, z * 20, 53) - 0.5))
    colour = mix(colour, mix(np.full((*x.shape, 3), (112, 112, 62.0)), (74, 78, 44), noise(x * 25, z * 25, 54)), 0.85 * green)
    grain = cell_random(np.floor(x * DENSITY), np.floor(z * DENSITY), 55)
    return colour * (1 + 0.05 * (grain - 0.5))[..., None]


def paint_front(attrs):
    """The face: the outer jaws like two doors, yellow cheeks with a dark seam, and the shadow under the forehead."""
    x, y = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (206, 186, 96)), (178, 162, 84), noise(x * 18, y * 18, 61))
    doors = (x < 0.092) & (y < 0.385)
    colour = mix(colour, (216, 198, 116), 0.8 * doors)
    for points, width, depth in (([(0, 0.18), (0, 0.39)], 0.010, 0.8), ([(0.094, 0.18), (0.094, 0.375), (0.06, 0.392), (0, 0.392)], 0.011, 0.8),
                                 ([(0.062, 0.18), (0.062, 0.385)], 0.009, 0.5), ([(0.0, 0.315), (0.062, 0.325)], 0.009, 0.5),
                                 ([(0.10, 0.27), (0.18, 0.325), (0.30, 0.355)], 0.012, 0.6)):
        colour = mix(colour, (92, 78, 40), depth * line(x, y, points, width))
    colour = mix(colour, SHELL_BELOW, 0.8 * step(0.250, 0.205, y))
    colour = mix(colour, (70, 70, 40), 0.85 * step(0.388, 0.425, y + 0.03 * (noise(x * 30, y * 30, 62) - 0.5)))
    colour = mix(colour, (30, 30, 22), 0.75 * step(0.050, 0.030, np.hypot(x - 0.148, y - 0.440)))  # the eye's socket
    return colour


def paint_limb(s, q, seed, joints, tip=None):
    """Green above with dark spots, paler below, brownish at the joints. q: 0 at the upper edge, 1 at the lower."""
    colour = ramp(q + 0.25 * (noise(s * 16, q * 3, seed) - 0.5), [0.0, 0.35, 0.65, 1.0], [(74, 84, 50), (101, 108, 62), (128, 128, 78), (164, 154, 102)])
    spots = noise(s * 46 + 5, q * 6, seed + 1)
    colour = mix(colour, (58, 64, 42), 0.50 * step(0.62, 0.80, spots) * step(0.95, 0.5, q))
    colour = mix(colour, (168, 160, 100), 0.28 * step(0.30, 0.18, spots))
    for at, width, strength in joints:
        colour = mix(colour, (150, 104, 64), strength * step(width, 0.3 * width, np.abs(s - at)))
    if tip is not None:
        colour = mix(colour, (150, 92, 46), 0.85 * step(tip - 0.17, tip - 0.02, s))
        colour = mix(colour, (96, 56, 34), 0.7 * step(tip - 0.05, tip - 0.01, s))
    return colour


def paint_arm(attrs):
    s, q = attrs[..., 0], attrs[..., 1]
    colour = paint_limb(s, q, 91, ((0.24, 0.022, 0.55), (0.49, 0.025, 0.5)))
    grain = cell_random(np.floor(s * DENSITY), np.floor(q * ARM_BREADTH), 93)
    return colour + ((grain > 0.8) * 11.0)[..., None]


def paint_hand(attrs, outer):
    """Outer face mottled green above, pale below; inner face pale. The movable finger is dark, with a brown tip."""
    a, b, moving = attrs[..., 0], attrs[..., 1], attrs[..., 3] > 0.5
    at, top, low, _ = np.transpose(PALM)
    top, low = np.interp(a, at, top), np.interp(a, at, low)
    height = step(0.0, 1.0, (b - low) / (top - low)) if outer else step(0.38, 0.90, (b - low) / (top - low))
    cloud = noise(a * 15, b * 15, 71 if outer else 72)
    back = ramp(cloud, [0.2, 0.5, 0.8], [(66, 72, 42), (98, 100, 56), (136, 130, 74)])
    front = mix(np.full((*a.shape, 3), (214, 202, 154)), (190, 176, 122), cloud)
    share = height + 0.45 * (cloud - 0.5) + (0.06 if outer else 0.0)
    colour = mix(front, back, step(0.34, 0.66, share) * np.maximum(height > 0.5, step(0.36, 0.16, a + 0.08 * (cloud - 0.5))))
    if outer:
        colour = mix(colour, colour * 0.84, 0.7 * line(a, b, [(0.05, -0.02), (0.18, 0.005), (0.30, 0.0)], 0.014))  # a ridge along the palm
        colour = mix(colour, (50, 54, 36), 0.5 * (cell_random(np.floor(a * 50), np.floor(b * 50), 73) > 0.90) * step(0.35, 0.6, height))
    # the fixed finger is pale and fades to brown at its end
    colour = mix(colour, (184, 174, 126) if outer else (218, 206, 166), (0.8 if outer else 0.5) * ~moving * step(0.26, 0.42, a))
    colour = mix(colour, (124, 76, 60), 0.85 * ~moving * step(0.53, 0.61, a))
    lid = ramp(a, [0.28, 0.42, 0.62], [(82, 84, 50), (64, 60, 42), (92, 54, 44)])
    lid = mix(lid, (112, 100, 64), 0.5 * step(0.5, 0.8, noise(a * 24, b * 30, 75)))
    colour = np.where(moving[..., None], lid, colour)
    # blunt teeth along both cutting edges
    cut = np.interp(a, (0.30, 0.46, 0.625), (0.010, -0.040, -0.030))
    over = np.interp(a, (0.265, 0.45, 0.615), (0.020, 0.054, -0.004))
    near = np.where(moving, np.abs(b - over), np.abs(b - cut))
    colour = mix(colour, (226, 212, 184), 0.75 * (a > 0.34) * (a < 0.57) * step(0.017, 0.008, near) * (np.floor(a * 45) % 2 == 0))
    colour = mix(colour, (150, 104, 64), 0.5 * step(0.035, 0.01, a))
    grain = cell_random(np.floor(a * DENSITY), np.floor(b * DENSITY), 77)
    return colour + ((grain > 0.82) * 9.0)[..., None]


UPPER_JOINTS, LOWER_JOINTS = ((0.51, 0.03, 0.65), (0.02, 0.06, 0.4)), ((0.0, 0.035, 0.6), (0.17, 0.022, 0.6), (0.44, 0.024, 0.65))
PAINTERS = {"top": paint_top, "below": paint_below, "front": paint_front, "arm": paint_arm,
            "hand_out": lambda m: paint_hand(m, True), "hand_in": lambda m: paint_hand(m, False),
            "upper_0": lambda m: paint_limb(m[..., 0], m[..., 1], 101, UPPER_JOINTS), "upper_1": lambda m: paint_limb(m[..., 0], m[..., 1], 111, UPPER_JOINTS),
            "lower_0": lambda m: paint_limb(m[..., 0], m[..., 1], 121, LOWER_JOINTS, 0.70), "lower_1": lambda m: paint_limb(m[..., 0], m[..., 1], 131, LOWER_JOINTS, 0.70)}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"eye": ramp(np.linspace(0, 1, 9), [0, 0.35, 0.8, 1], [(104, 96, 74), (52, 46, 38), (34, 30, 27), (74, 68, 44)]),
             "stalk": ramp(np.linspace(0, 1, 6), [0, 1], [(116, 108, 62), (76, 74, 44)]),
             "feeler": ramp(np.linspace(0, 1, 16), [0, 1], [(128, 92, 58), (166, 140, 92)])}
    for name, rows in fills.items():
        x, y, w, h = PATCHES[name]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = rows[:, None], True
    x, y, w, h = PATCHES["eye"]
    colour[y + 5, x + 4:x + 8] = (112, 108, 94)  # a glint, so that the eye does not look like a hole
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(attrs[mask])
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = mask | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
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
        self.arms = {}    # for each side how arm and hand are turned on the body, and how far the finger is open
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
        arm, hand, gape = pose.arms.get(claw.side, (np.eye(3), np.eye(3), 0))
        along, up = claw.axes()
        result[claw.name], result[f"{claw.name}_hand"] = arm, arm.T @ hand
        result[f"{claw.name}_finger"] = about(np.cross(along, up), gape)
    for name, side in SIDES:
        result[f"eye_{name}"] = pose.eyes.get(side, np.eye(3))
    return result


def make_clip(length, steps, pose_at):
    clip = animkit.Clip(length, steps)
    legs, claws = [Leg(number, side) for _, side in SIDES for number in LEGS], [Claw(side) for _, side in SIDES]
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


# Legs of a crab that lies down, for `Leg.fold`: the front pairs hooked forwards round the claws, the others along the body.
FOLDED = {1: (-10, 20, -88), 2: (6, 23, -64), 3: (26, 23, 92), 4: (50, 20, 126)}
STRIDE_TIME, ON_GROUND = 0.64, 0.56
STRIDE = STRIDE_TIME * ON_GROUND        # at one carapace width per second


def animations():
    sine = animkit.sine
    claws = {side: Claw(side) for _, side in SIDES}
    clips = {}

    def nudge(side, arm_turn, hand_turn, gape, hand_lift=0.0):
        """Small movements from the resting place: arm and hand turned outwards, the hand raised, the finger opened."""
        claw = claws[side]
        arm = about((0, -side, 0), arm_turn)
        hand = arm @ about(np.cross(claw.axes()[0], (0, 1, 0)), hand_lift) @ about((0, -side, 0), hand_turn)
        return arm, hand, gape

    def idle(phase):
        pose = Pose()
        pose.shift = np.array([0.012 * sine(phase), 0.007 * sine(phase, 2, 40), 0.006 * sine(phase, 1, 100)])
        pose.turn = tilt(1.0 * sine(phase, 1, 60), 0.9 * sine(phase, 1, 20))
        pick, feel, tap = bump(phase, 0.12, 0.40), bump(phase, 0.55, 0.85), bump(phase, 0.45, 0.60)
        pose.arms = {1: nudge(1, 2 * pick, -6 * pick, 16 * pick + 3 * feel, 8 * pick), -1: nudge(-1, 1.5 * feel, 7 * feel, 12 * feel, 5 * feel)}
        pose.feet = {"leg_right_2": (0.05 * tap, 0.07 * tap, -0.02 * tap), "leg_left_4": (0, 0.05 * bump(phase, 0.02, 0.14), 0.03 * bump(phase, 0.02, 0.14))}
        pose.eyes = {1: tilt(0, 14 * bump(phase, 0.30, 0.42)), -1: tilt(0, -12 * bump(phase, 0.70, 0.80))}
        return pose
    clips["idle"] = make_clip(3.6, 48, idle)

    def walk(way):
        """Sideways, to the left (-1) or right (1). A foot on the ground stays there, so under the body it moves back;
        neighbouring feet, and the two of a pair, take turns."""
        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0.008 * sine(phase, 2, 30), 0.020 + 0.012 * sine(phase, 2, 90), 0])
            pose.turn = tilt(0.8 * sine(phase), way * 1.5 + 0.8 * sine(phase, 1, 90))
            for name, side in SIDES:
                for number in LEGS:
                    at = (phase + 0.5 * ((number + (side > 0)) % 2) + 0.03 * number) % 1.0
                    if at < ON_GROUND:
                        along, lift = 1 - 2 * at / ON_GROUND, 0.0
                    else:
                        share = (at - ON_GROUND) / (1 - ON_GROUND)
                        along, lift = -np.cos(np.pi * share), np.sin(np.pi * share)
                    pose.feet[f"leg_{name}_{number}"] = (way * along * STRIDE / 2 - side * 0.05, 0.10 * lift, 0)
                swing = 3 * sine(phase, 1, 90 * side)
                pose.arms[side] = nudge(side, 2 + swing, 2 + swing, 3, 7)
                pose.eyes[side] = tilt(0, 5 * way)
            return pose
        return pose_at
    clips["walk_left"], clips["walk_right"] = (make_clip(STRIDE_TIME, 32, walk(way)) for way in (-1, 1))

    def threat(phase):
        pose = Pose()
        breath = sine(phase)
        pose.shift = np.array([0.012 * sine(phase, 1, 90), 0.085 + 0.008 * breath, 0.03])
        pose.turn = tilt(24 + 1.5 * breath, 0)
        for name, side in SIDES:
            wave = sine(phase, 1, 60 + 50 * side)
            first, second = aim(claws[side], (0.92, 0.14 + 0.03 * wave, -0.36), (0.84, 0.50 + 0.05 * wave, -0.32), (-0.50, 0.86, 0.10))
            pose.arms[side] = first, second, 34 + 5 * wave
            pose.feet[f"leg_{name}_1"] = (side * -0.02, 0, -0.03)
            pose.feet[f"leg_{name}_4"] = (side * 0.06, 0, -0.04)
        return pose
    clips["threat"] = make_clip(2.4, 32, threat)

    def flop(phase):
        pose = Pose()
        pose.shift = np.array([0.006 * sine(phase), -0.165 + 0.004 * sine(phase, 2), 0])
        pose.turn = tilt(0.6 * sine(phase, 1, 60), 0.6 * sine(phase))
        for name, side in SIDES:
            for number in LEGS:
                curl = bump(phase, 0.1 + 0.18 * number - 0.09 * (side > 0), 0.28 + 0.18 * number - 0.09 * (side > 0))
                out, rise, on = FOLDED[number]
                pose.folded[f"leg_{name}_{number}"] = out, rise + 3 * curl, on + 9 * curl * (1 if number > 2 else -1)
            pose.arms[side] = nudge(side, -5, -4, 3 + 9 * bump(phase, 0.3 + 0.15 * side, 0.6 + 0.15 * side), 15)
        return pose
    clips["flop"] = make_clip(3.2, 40, flop)
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    crab = build()
    print(f"{len(crab.faces())} faces, {crab.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", crab.json(bounds=(0.4, 0.3, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(crab) if args.layout else paint(crab)))
    check_layout(crab)
