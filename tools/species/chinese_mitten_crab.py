"""Chinese mitten crab (Eriocheir sinensis): model, texture and animations.

    python tools/species/chinese_mitten_crab.py            writes the three asset files
    python tools/species/chinese_mitten_crab.py --layout   writes a texture that shows the layout instead

An adult with a carapace 6 cm wide at real size, 16 units to the block, so 0.96 units. It stands on the ground,
y = 0, high on its long legs, with its furry claws hanging in front.

Built like the shore crab: all measures below are shares of the width of the carapace, x to the side, y up, and z from
the front edge backwards; `place` turns them into units of the model. Every limb is a chain of stiff pieces. The
animations say where feet, body and claws are; `Leg.solve` finds the joints, so that a foot on the ground stays where it
is while the body moves over it.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "chinese_mitten_crab"
WIDTH, HEIGHT = 256, 256
SIZE = 0.96                 # width of the carapace in units
MIDDLE = 0.45               # where the middle of its length lies
DENSITY = 100               # texels to the width of the carapace


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, z):
    return SIZE * np.array([x, y, z - MIDDLE])


# ---------------------------------------------------------------------------------------------
# Body. Points of the right half; the left mirrors them.

RIM = {"front": (0, 0.480, 0.034), "gap": (0.092, 0.482, 0.036), "brow": (0.168, 0.482, 0.046), "socket_in": (0.176, 0.486, 0.088),
       "socket_out": (0.262, 0.482, 0.098), "notch_1": (0.338, 0.474, 0.122), "notch_2": (0.405, 0.464, 0.186), "notch_3": (0.446, 0.454, 0.268),
       "notch_4": (0.476, 0.447, 0.340), "side_1": (0.500, 0.436, 0.460), "side_2": (0.480, 0.428, 0.590), "side_3": (0.400, 0.418, 0.730),
       "corner": (0.262, 0.408, 0.850), "back": (0, 0.404, 0.900)}
# Four teeth on each side, the first behind the eye and the last very small, and four between the eyes.
TEETH = [((0.306, 0.476, 0.034), "socket_out", "notch_1"), ((0.398, 0.464, 0.098), "notch_1", "notch_2"), ((0.456, 0.454, 0.176), "notch_2", "notch_3"),
         ((0.482, 0.448, 0.280), "notch_3", "notch_4")]
LOBES = [((0.046, 0.468, -0.006), "front", "gap"), ((0.140, 0.470, -0.002), "gap", "brow")]

DOME = {"m0": (0, 0.560, 0.105), "m1": (0.110, 0.588, 0.125), "m2": (0.225, 0.578, 0.175), "m3": (0.335, 0.566, 0.265), "m4": (0.408, 0.556, 0.430),
        "m5": (0.365, 0.546, 0.605), "m6": (0.230, 0.522, 0.755), "m7": (0, 0.512, 0.805),
        "a0": (0, 0.618, 0.250), "a1": (0.120, 0.640, 0.265), "b0": (0, 0.648, 0.440), "b1": (0.110, 0.620, 0.450), "b2": (0.255, 0.634, 0.370),
        "c0": (0, 0.612, 0.620), "c1": (0.140, 0.622, 0.610)}
RIM_TO_DOME = ["m0", "m1", "m1", "m1", "m2", "m2", "m3", "m3", "m4", "m4", "m5", "m5", "m6", "m7"]
CROWN = ["m0 m1 a1 a0", "m1 m2 b2 a1", "m2 m3 b2", "m3 m4 b2", "m4 m5 c1 b2", "m5 m6 c1", "a0 a1 b1 b0", "a1 b2 b1", "b1 b2 c1", "b0 b1 c1 c0",
         "c0 c1 m6 m7"]

# Below: a wall that draws in from the rim, and the breastplate with the tail folded under it.
BELOW = {"u0": (0, 0.365, 0.085), "u1": (0.150, 0.360, 0.100), "u2": (0.305, 0.350, 0.170), "u3": (0.410, 0.335, 0.370), "u4": (0.365, 0.320, 0.590),
         "u5": (0.215, 0.305, 0.790), "u6": (0, 0.300, 0.825),
         "v0": (0, 0.205, 0.150), "v1": (0.120, 0.205, 0.160), "v2": (0.235, 0.195, 0.300), "v3": (0.250, 0.190, 0.510), "v4": (0.155, 0.195, 0.725),
         "v5": (0, 0.195, 0.755), "w": (0, 0.185, 0.460)}
RIM_TO_BELOW = ["u0", "u1", "u1", "u1", "u2", "u2", "u2", "u3", "u3", "u3", "u4", "u4", "u5", "u6"]
BELLY = ["u0 u1 v1 v0", "u1 u2 v2 v1", "u2 u3 v3 v2", "u3 u4 v3", "u4 u5 v4 v3", "u5 u6 v5 v4", "v0 v1 v2 w", "w v2 v3", "w v3 v4 v5"]
FACING = {"u0 u1 v1 v0", "u1 u2 v2 v1"}  # drawn on the texture as seen from the front, like the wall before the notches

TOP_CORNER, BELOW_CORNER, FRONT_CORNER = (2 + 50, 3), (108, 4), (162, 4)
CENTRE = np.array([0, 0.38, 0.45])

# The same from afar.
FAR_RIM = [(0, 0.476, 0.010), (0.155, 0.476, 0.020), (0.310, 0.474, 0.065), (0.435, 0.456, 0.185), (0.500, 0.436, 0.440), (0.400, 0.418, 0.730), (0.262, 0.408, 0.850), (0, 0.404, 0.900)]
FAR_DOME = [(0, 0.605, 0.21), (0.270, 0.605, 0.27), (0.290, 0.610, 0.50), (0, 0.600, 0.68)]
FAR_TO_DOME = (0, 0, 1, 1, 2, 2, 3, 3)


def body_uv(island, point):
    x, y, z = point
    if island == "top":
        return TOP_CORNER[0] + x * DENSITY, TOP_CORNER[1] + z * DENSITY + 1
    if island == "below":
        return BELOW_CORNER[0] + abs(x) * DENSITY, BELOW_CORNER[1] + z * DENSITY
    return FRONT_CORNER[0] + abs(x) * DENSITY, FRONT_CORNER[1] + (0.49 - y) * DENSITY


def add_plate(mesh, island, points, far=False, outward=None):
    """A face of the body and its mirror image. The top of the shell has a picture of both sides, the rest one for both."""
    for side in (1, -1):
        there = [np.array(p) * (side, 1, 1) for p in points]
        direction = np.mean(there, axis=0) - CENTRE if outward is None else np.array(outward)
        mesh.add([place(*p) for p in there], [body_uv(island, p) for p in there], outward=direction, island=island,
                 attrs=[tuple(p) for p in there], mirrored=far or (side < 0 and island != "top"))


def add_body(mesh):
    rim = list(RIM.values())
    for i in range(len(rim) - 1):
        add_plate(mesh, "top", [rim[i], rim[i + 1], DOME[RIM_TO_DOME[i + 1]], DOME[RIM_TO_DOME[i]]], outward=(0, 1, 0))
        add_plate(mesh, "front" if i < 5 else "below", [rim[i], rim[i + 1], BELOW[RIM_TO_BELOW[i + 1]], BELOW[RIM_TO_BELOW[i]]])
    for names in CROWN:
        add_plate(mesh, "top", [DOME[n] for n in names.split()], outward=(0, 1, 0))
    for names in BELLY:
        add_plate(mesh, "front" if names in FACING else "below", [BELOW[n] for n in names.split()])
    for tip, a, b in LOBES + TEETH:
        add_plate(mesh, "top", [RIM[a], tip, RIM[b]], outward=(0, 1, 0))
    for side in (1, -1):  # the feelers beside the forehead
        foot = np.array([0.150, 0.440, 0.060])
        points = [foot, foot + (0.018, 0.004, 0), foot + (0.045, 0.050, -0.150)]
        mesh.add([place(*(p * (side, 1, 1))) for p in points], patch("feeler", [(0, 0), (1, 0), (0.5, 1)]), outward=(0, 1, 0.4), island="feeler", mirrored=True)


def add_far_body(mesh):
    for i in range(len(FAR_RIM) - 1):
        a, b = FAR_TO_DOME[i], FAR_TO_DOME[i + 1]
        add_plate(mesh, "top", [FAR_RIM[i], FAR_RIM[i + 1], FAR_DOME[b], FAR_DOME[a]], far=True, outward=(0, 1, 0))
    add_plate(mesh, "top", FAR_DOME, far=True, outward=(0, 1, 0))
    below = [BELOW[n] for n in ("v0", "v2", "v4", "v5")]
    add_plate(mesh, "front", [FAR_RIM[0], FAR_RIM[2], below[1], below[0]], far=True)
    for i, end, a, b in ((2, 4, 1, 1), (4, 5, 1, 2), (5, 7, 2, 3)):
        add_plate(mesh, "below", [FAR_RIM[i], FAR_RIM[end], below[b], below[a]], far=True)
    add_plate(mesh, "below", below, far=True)


PATCHES = {"eye": (218, 4, 12, 9), "stalk": (218, 15, 12, 6), "feeler": (232, 4, 3, 16)}  # corner and size


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


EYE_ROOT, EYE_TIP = np.array([0.212, 0.462, 0.112]), np.array([0.226, 0.538, 0.052])


def add_eye(mesh, side, far=False):
    """A dark egg on a short stalk, standing in its socket."""
    foot, tip = place(*(EYE_ROOT * (side, 1, 1))), place(*(EYE_TIP * (side, 1, 1)))
    along = unit(tip - foot)
    a = unit(np.cross(along, (0, 0, 1)))
    b = np.cross(along, a)
    turns = np.radians([45, 135, 225, 315])

    def ring(share, radius):
        return [foot + share * (tip - foot) + SIZE * radius * (np.cos(t) * a + np.sin(t) * b) for t in turns]
    rings = [ring(0, 0.024), ring(0.50, 0.027), ring(0.76, 0.032)]
    if far:
        rings = [ring(0, 0.03), ring(0.6, 0.036)]
    middle = (foot + tip) / 2
    for i in range(4):
        j = (i + 1) % 4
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
LEGS = {1: ((0.310, 0.300, 0.350), -31, -30, 0.74, 0.625),
        2: ((0.330, 0.295, 0.470), -15, -9, 0.98, 0.765),
        3: ((0.300, 0.290, 0.600), 12, 20, 1.00, 0.760),
        4: ((0.205, 0.285, 0.715), 38, 58, 0.76, 0.600)}
THIGH, SHIN = 0.76, 1.06
UPPER_CORNER, LOWER_CORNER, LEG_BREADTH = ((4, 136), (4, 155)), ((90, 136), (90, 155)), 16
HAIR_CORNER, HAIR_HIGH = (90, 176), 8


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
        """Thigh; wrist, shin and claw with a narrower end that stays inside the thigh however the knee bends. The legs are
        flat, twice as high as thick."""
        s = SIZE * self.size ** 0.6     # the short legs are not as much thinner as they are shorter
        up = np.array([0, 1.0, 0])
        a, b = unit(self.knee - self.hip), unit(self.foot - self.knee)
        out = np.cross(self.hinge, b)
        self.bow = out = out if out[1] > 0 else -out
        upper = [section(self.hip + share * (self.knee - self.hip), a, up, s * h, s * w) for share, h, w in ((-0.04, 0.050, 0.040), (0.48, 0.074, 0.053), (0.985, 0.058, 0.045))]
        lower = [section(self.knee - 0.030 * s * a, unit(a + 0.4 * b), up, 0.053 * s, 0.041 * s)]
        lower += [section(self.knee + self.shin * share * b + s * bow * out, unit(b + tilt * out), out, s * h, s * w)
                  for share, bow, tilt, h, w in ((0.215, 0.066, 0.25, 0.060, 0.047), (0.640, 0.078, -0.12, 0.038, 0.031))]
        return upper, lower + [np.repeat([self.foot], 4, axis=0)]


UPPER_SPOTS, LOWER_SPOTS = (0.01, 0.37, 0.755), (0.0, 0.23, 0.68, 1.06)


def add_leg(model, leg):
    variant, first = (leg.number + 1) % 2, leg.side > 0 and leg.number in (2, 3)
    upper, lower = leg.rings()
    thigh = model.bone(leg.name, "body", leg.hip)
    shin = model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    add_tube(thigh, f"upper_{variant}", upper, UPPER_SPOTS, UPPER_CORNER[variant], LEG_BREADTH, first)
    add_tube(shin, f"lower_{variant}", lower, LOWER_SPOTS, LOWER_CORNER[variant], LEG_BREADTH, first)
    # a thin row of hairs along the back of shin and claw
    x, y = HAIR_CORNER          # lit from above when the leg is folded
    crest = [lower[1][0], lower[2][0], leg.foot + 0.22 * (lower[2][0] - leg.foot)]
    for (p, q), (s, t) in zip(zip(crest, crest[1:]), ((0.23, 0.68), (0.68, 0.98))):
        high = SIZE * (HAIR_HIGH - 1) / DENSITY * leg.bow
        shift = 0.03 * SIZE * unit(q - p)
        points = [p - 0.12 * high, q - 0.12 * high, q + high + shift, p + high + shift]
        places = [(s, 0), (t, 0), (t, 1), (s, 1)]
        shin.add(points, [(x + s_ * DENSITY, y + (1 - h) * HAIR_HIGH) for s_, h in places], outward=np.cross(leg.bow, q - p) * leg.side * (1 if leg.number < 3 else -1), island="hair", attrs=places,
                 mirrored=not (leg.side > 0 and leg.number == 3))
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()

    def roof(ring_):  # as wide as the leg looks: both sheets hang from the upper edge
        low = ring_[2]
        return np.array([ring_[0], low + 1.1 * (ring_[1] - ring_.mean(axis=0)), low, low + 1.1 * (ring_[3] - ring_.mean(axis=0))])
    add_tube(thigh, f"upper_{variant}", [roof(upper[1] + 0.9 * (upper[0].mean(axis=0) - upper[1].mean(axis=0))), roof(upper[2])], (0.01, 0.755), UPPER_CORNER[variant], LEG_BREADTH, False, far=True)
    add_tube(shin, f"lower_{variant}", [roof(lower[0]), roof(lower[1]), roof(lower[2]), lower[3]] if leg.number in (2, 3) else [roof(lower[0]), roof(lower[1]), lower[3]],
             LOWER_SPOTS if leg.number in (2, 3) else (0.0, 0.23, 1.06), LOWER_CORNER[variant], LEG_BREADTH, False, far=True)


# A claw: arm and wrist are one piece, the hand with its fixed finger another, the movable finger the third.
SHOULDER, ELBOW, WRIST = (0.250, 0.310, 0.240), (0.480, 0.385, 0.060), (0.490, 0.395, -0.105)
HAND_ALONG, HAND_UP = unit((-0.62, -0.42, -0.58)), (0, 1, -0.45)
ARM_CORNER, ARM_BREADTH = (4, 104), 28
HAND_CORNERS = {"hand_out": (162, 44), "hand_in": (162, 80)}
FUR_CORNERS = {"fur_out": (4, 178), "fur_in": (4, 216)}
FINGER_PIVOT = (0.290, 0.060)
HAND_TOP, FUR_TOP = 0.150, 0.120


class Claw:
    def __init__(self, side):
        self.side = side
        self.flip = np.array([side, 1, 1])
        self.shoulder, self.elbow, self.wrist = (place(*p) for p in (SHOULDER, ELBOW, WRIST))
        self.size = SIZE            # both are equally strong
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


PALM = [(-0.030, 0.042, -0.044, 0.038), (0.130, 0.124, -0.128, 0.088), (0.300, 0.120, -0.134, 0.066)]     # along, upper and lower edge, half thickness
FIXED = [(0.280, 0.004, -0.132, 0.058), (0.440, -0.052, -0.124, 0.040)]
FIXED_TIP = (0.610, -0.052)
MOVING = [(0.262, 0.118, 0.010, 0.046), (0.440, 0.104, 0.018, 0.042)]
MOVING_TIP = (0.620, -0.030)

# The mitten: a thick pad on either face of the palm. Its top lies `high` above the middle of the hand, and from there long hair
# falls over the edges; its ragged ends are cut out of the texture. (along, up, towards the outer face)
FUR = {"fur_out": ([(0.020, -0.050, 0.040), (0.110, -0.172, 0.036), (0.330, -0.178, 0.034), (0.450, -0.070, 0.050), (0.400, 0.105, 0.054), (0.150, 0.080, 0.072)],
                   [(0.085, -0.045), (0.140, -0.110), (0.300, -0.112), (0.360, -0.050), (0.325, 0.048), (0.165, 0.038)], 0.142),
       "fur_in": ([(0.080, -0.165, -0.034), (0.390, -0.165, -0.034), (0.410, 0.070, -0.052), (0.110, 0.045, -0.076)],
                  [(0.140, -0.100), (0.320, -0.100), (0.330, 0.018), (0.160, 0.000)], -0.122)}


def add_fur(mesh, claw):
    for island, (hem, top, high) in FUR.items():
        x, y = FUR_CORNERS[island]
        top = [(a, b, high) for a, b in top]

        def lay(points, heights, island=island, x=x, y=y, high=high):
            mesh.add([claw.at(*p) for p in points], [(x + a * DENSITY, y + (FUR_TOP - b) * DENSITY) for a, b, _ in points], outward=claw.out * claw.flip * np.sign(high),
                     island=island, attrs=[(p[0], p[1], h) for p, h in zip(points, heights)], mirrored=claw.side < 0)
        for i in range(len(hem)):
            j = (i + 1) % len(hem)
            lay([hem[i], hem[j], top[j], top[i]], (0, 0, 1, 1))
        for corners in ((0, 1, 2, 3), (3, 4, 5, 0)) if len(top) == 6 else ((0, 1, 2, 3),):
            lay([top[i] for i in corners], (1, 1, 1, 1))


def on_hand(claw, points):
    """Points of the hand in space, and where they are on the texture: seen from the side on which they lie."""
    island = "hand_out" if np.mean(points, axis=0)[2] > 0 else "hand_in"
    x, y = HAND_CORNERS[island]
    return [claw.at(*p) for p in points], [(x + 4 + a * DENSITY, y + (HAND_TOP - b) * DENSITY) for a, b, _ in points], island


def add_claw(model, claw):
    first = claw.side > 0
    arm = model.bone(claw.name, "body", claw.shoulder * claw.flip)
    hand = model.bone(f"{claw.name}_hand", claw.name, claw.wrist * claw.flip)
    finger = model.bone(f"{claw.name}_finger", f"{claw.name}_hand", claw.at(*FINGER_PIVOT, 0))
    s = claw.size
    a, b = unit(claw.elbow - claw.shoulder), unit(claw.wrist - claw.elbow)
    up = np.array([0, 1.0, 0])
    knee = unit(a + b)
    rings = [section(claw.shoulder, a, up, 0.055 * s, 0.050 * s), section(claw.elbow - 0.060 * s * a, a, up, 0.080 * s, 0.060 * s),
             section(claw.elbow + 0.055 * s * knee, knee, up, 0.104 * s, 0.092 * s), section(claw.wrist + 0.012 * s * b, b, up, 0.064 * s, 0.058 * s)]
    rings = [r * claw.flip for r in rings]
    spots = (0.0, 0.25, 0.37, 0.53)
    add_tube(arm, "arm", rings, spots, ARM_CORNER, ARM_BREADTH, first)
    # the strong thorn on the inner side of the wrist
    root = claw.elbow + 0.075 * s * knee
    for low, high in ((-0.035, 0.012), (0.012, 0.050)):
        thorn = [root + s * np.array(p) for p in ((-0.055, high, 0.030 if high < 0.03 else -0.010), (-0.055, low, 0.030 if low > 0 else -0.010), (-0.205, -0.010, -0.045))]
        arm.add([p * claw.flip for p in thorn], [(ARM_CORNER[0] + u, ARM_CORNER[1] + v) for u, v in ((60, 6), (66, 6), (63, 16))], outward=(0, low + high, -1), island="thorn", mirrored=True)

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
                space, uvs, island = on_hand(claw, points)
                mesh.add(space, uvs, inside=middle, island=island, attrs=[(*p, float(inner)) for p in points], mirrored=far or not first)

    palm = [hexagon(*p) for p in PALM]
    skin(hand, palm)
    for half in ((0, 1, 2, 3), (3, 4, 5, 0)):
        space, uvs, island = on_hand(claw, [palm[-1][i] for i in half])
        hand.add(space, [(u - 1.5, v) for u, v in uvs], outward=claw.along * claw.flip, island=island, mirrored=True)
    skin(hand, [diamond(*p) for p in FIXED] + [[(*FIXED_TIP, 0)] * 4])
    skin(finger, [diamond(*p) for p in MOVING] + [[(*MOVING_TIP, 0)] * 4], inner=True)
    add_fur(hand, claw)

    # from afar the hand is as thick as its fur, which is also painted on the skin beneath
    far_arm = model.far[claw.name] = Mesh()
    add_tube(far_arm, "arm", [rings[0], rings[2], rings[3]], (0.0, 0.37, 0.53), ARM_CORNER, ARM_BREADTH, False, far=True)
    far_hand = model.far[f"{claw.name}_hand"] = Mesh()
    skin(far_hand, [diamond(*p) for p in (PALM[0], (0.17, 0.125, -0.150, 0.135), (0.38, 0.000, -0.150, 0.095))] + [[(*FIXED_TIP, 0)] * 4], far=True)
    far_finger = model.far[f"{claw.name}_finger"] = Mesh()
    for thick in (0.050, -0.050):
        space, _, _ = on_hand(claw, [(0.25, 0.124, 0), (*MOVING_TIP, 0), (0.34, 0.02, thick)])
        _, uvs, island = on_hand(claw, [(0.36, 0.095, thick), (*MOVING_TIP, 0), (0.44, 0.045, thick)])
        far_finger.add(space, uvs, outward=claw.out * claw.flip * np.sign(thick), island=island, mirrored=True)


SIDES = (("left", -1), ("right", 1))
BODY = place(0, 0.32, 0.45)     # what the body turns about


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

SHELL = [(50, 44, 27), (78, 69, 38), (107, 96, 53), (136, 124, 73), (164, 151, 98)]
PALE = (206, 192, 138)
CREAM = (214, 204, 162)
HAIR = [(50, 34, 24), (76, 52, 34), (102, 72, 47), (132, 98, 65)]


def outline():
    """The true edge of the right half, teeth included, as (x, z)."""
    points = [(0, RIM["front"][2])]
    for tip, _, b in LOBES + [(RIM["socket_in"], "brow", "socket_out")] + TEETH:
        points += [(tip[0], tip[2]), (RIM[b][0], RIM[b][2])]
    return points + [(RIM[n][0], RIM[n][2]) for n in ("side_1", "side_2", "side_3", "corner", "back")]


def line(x, z, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, z, points)[0])


def paint_top(attrs):
    """Olive-brown, finely granulated and mottled. The hollows between the swellings are dark; ridges of pale beads stand behind
    the forehead, and a pale bow marks the hind edge of the stomach."""
    x, z = attrs[..., 0], attrs[..., 2]
    side = np.abs(x)
    wobble = 0.024 * (noise(side * 24 + 3, z * 24, 5) - 0.5)
    cloud = 0.50 * noise(side * 9 + 2, z * 9 + 9, 11) + 0.28 * noise(x * 13 + 40, z * 13, 12) + 0.22 * noise(x * 30 + 70, z * 30, 13)
    tone = 0.52 + 1.05 * (cloud - 0.5)
    swelling = np.maximum.reduce([step(0.14, 0.03, np.hypot(side - 0.09, (z - 0.27) * 1.2)), step(0.15, 0.03, np.hypot(side - 0.29, z - 0.40)),
                                  step(0.12, 0.02, np.hypot(side, z - 0.46)), 0.8 * step(0.15, 0.03, np.hypot(side - 0.12, z - 0.68))])
    edge, _ = polyline_distance(side, z, outline())
    tone = tone + 0.13 * swelling - 0.12 * step(0.10, 0.03, edge)
    colour = ramp(tone, [0.10, 0.32, 0.52, 0.74, 0.95], SHELL)
    colour = mix(colour, colour * (1.02, 0.98, 0.93), step(0.45, 0.75, noise(x * 6 + 20, z * 6, 17)))
    # hollows: the pits beside the stomach, the furrow across to the edge, and those beside the heart
    for points, width, depth in (([(0.060, 0.205), (0.110, 0.215), (0.165, 0.200), (0.180, 0.235)], 0.030, 0.55), ([(0.0, 0.17), (0.0, 0.30)], 0.018, 0.35),
                                 ([(0.170, 0.250), (0.165, 0.330), (0.140, 0.420), (0.120, 0.480)], 0.028, 0.42), ([(0.165, 0.390), (0.270, 0.375), (0.390, 0.385)], 0.026, 0.24),
                                 ([(0.110, 0.500), (0.070, 0.535), (0.0, 0.545)], 0.030, 0.30), ([(0.135, 0.540), (0.120, 0.600), (0.140, 0.660)], 0.026, 0.40)):
        colour = mix(colour, (43, 37, 24), depth * line(side + wobble, z + wobble, points, width))
    # beaded ridges, each just before a hollow
    beads = 0.55 + 0.45 * (cell_random(np.floor(side * 50), np.floor(z * 50), 41) > 0.35)
    for points, width, strength in (([(0.030, 0.128), (0.095, 0.122)], 0.013, 0.80), ([(0.155, 0.165), (0.215, 0.178)], 0.013, 0.65), ([(0.045, 0.250), (0.080, 0.254)], 0.012, 0.50),
                                    ([(0.105, 0.548), (0.060, 0.572), (0.0, 0.580)], 0.012, 0.42)):
        colour = mix(colour, PALE, strength * beads * line(side, z, points, width))
    for px, pz, size in ((0.140, 0.418, 0.012), (0.280, 0.292, 0.012), (0.290, 0.304, 0.012), (0.300, 0.314, 0.012)):
        colour = mix(colour, (200, 186, 134), 0.60 * step(size, 0.5 * size, np.hypot(side - px, z - pz)))
    # granules: fine dark and pale grains all over
    grain = cell_random(np.floor(x * DENSITY), np.floor(z * DENSITY), 37)
    colour = colour + ((grain > 0.78) * 12.0 - (grain < 0.22) * 9.0)[..., None]
    chance = cell_random(np.floor(x * DENSITY / 2), np.floor(z * DENSITY / 2), 31)
    colour = mix(colour, (52, 44, 28), 0.24 * (chance < 0.10))
    # the keel along the flanks, and the beaded rim
    colour = mix(colour, (178, 164, 108), 0.40 * line(side, z, [(0.435, 0.46), (0.425, 0.58), (0.350, 0.71), (0.235, 0.81)], 0.012))
    colour = mix(colour, (190, 176, 122), 0.68 * beads * step(0.016, 0.007, edge))
    return colour


def paint_below(attrs):
    """Cream breastplate of a male with its furrows, and on it the narrow tail; brownish towards the edge."""
    x, y, z = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    colour = mix(np.full((*x.shape, 3), CREAM), (194, 182, 138), noise(x * 14, z * 14, 51))
    flat = y < 0.25
    for i, at in enumerate((0.27, 0.37, 0.47, 0.57, 0.67)):  # plates, one for each pair of limbs
        colour = mix(colour, (148, 130, 92), 0.55 * flat * line(x, z, [(0.05, at + 0.01), (0.27, at - 0.035 + 0.02 * i)], 0.011))
    half = np.interp(z, (0.25, 0.31, 0.52, 0.62, 0.80), (0.014, 0.034, 0.050, 0.088, 0.100))  # the tail points forwards
    tail = (z > 0.245) & (x < half)
    colour = mix(colour, (226, 218, 182), 0.8 * tail)
    colour = mix(colour, (136, 118, 82), 0.70 * (z > 0.235) * step(0.013, 0.005, np.abs(x - half)))
    for at in (0.34, 0.41, 0.49, 0.58, 0.66, 0.74):
        colour = mix(colour, (158, 142, 102), 0.55 * tail * step(0.010, 0.004, np.abs(z - at)))
    dark = step(0.31, 0.43, y + 0.05 * (noise(x * 20, z * 20, 53) - 0.5))
    colour = mix(colour, mix(np.full((*x.shape, 3), (142, 128, 82.0)), (104, 92, 56), noise(x * 25, z * 25, 54)), 0.85 * dark)
    grain = cell_random(np.floor(x * DENSITY), np.floor(z * DENSITY), 55)
    return colour * (1 + 0.06 * (grain - 0.5))[..., None]


def paint_front(attrs):
    """The face: pale swollen cheeks crossed by beaded ridges, the two outer jaws with the gap that they leave between them,
    and the shadow under the forehead."""
    x, y = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (202, 188, 142)), (170, 152, 104), noise(x * 18, y * 18, 61))
    doors = (x < 0.112) & (y < 0.390)
    colour = mix(colour, (186, 170, 124), 0.75 * doors)
    gap = 0.020 * np.clip(1 - np.abs(y - 0.30) / 0.085, 0, 1)
    colour = mix(colour, (66, 48, 32), 0.85 * (x < 0.006 + gap))
    for points, width, depth in (([(0.112, 0.20), (0.114, 0.375), (0.07, 0.398), (0, 0.398)], 0.012, 0.75), ([(0.074, 0.20), (0.078, 0.385)], 0.009, 0.45),
                                 ([(0.022, 0.315), (0.074, 0.322)], 0.009, 0.45), ([(0.120, 0.290), (0.200, 0.345), (0.330, 0.380)], 0.011, 0.65),
                                 ([(0.170, 0.390), (0.250, 0.418), (0.340, 0.430)], 0.010, 0.55)):
        colour = mix(colour, (104, 82, 50), depth * line(x, y, points, width))
    beads = cell_random(np.floor(x * 50), 0, 63) > 0.4
    colour = mix(colour, (234, 224, 184), 0.7 * beads * line(x, y, [(0.120, 0.304), (0.200, 0.359), (0.330, 0.394)], 0.011))
    colour = mix(colour, CREAM, 0.7 * step(0.260, 0.215, y) * (x > 0.03))
    colour = mix(colour, (86, 74, 46), 0.80 * step(0.425, 0.462, y + 0.03 * (noise(x * 30, y * 30, 62) - 0.5)))
    colour = mix(colour, (36, 31, 23), 0.75 * step(0.058, 0.034, np.hypot(x - 0.218, y - 0.468)))  # the eye's socket
    return colour


def paint_limb(s, q, seed, joints, tip=None):
    """Yellowish olive-brown, darker and speckled along the upper edge, paler below. q: 0 at the upper edge, 1 at the lower."""
    colour = ramp(q + 0.25 * (noise(s * 13, q * 3, seed) - 0.5), [0.0, 0.30, 0.65, 1.0], [(96, 80, 46), (132, 114, 68), (160, 142, 90), (188, 172, 122)])
    spots = noise(s * 34 + 5, q * 5, seed + 1)
    colour = mix(colour, (78, 64, 38), 0.50 * step(0.60, 0.80, spots) * step(0.95, 0.4, q))
    colour = mix(colour, (190, 174, 118), 0.26 * step(0.32, 0.18, spots))
    grain = cell_random(np.floor(s * DENSITY), np.floor(q * LEG_BREADTH), seed + 2)
    colour = colour + ((grain > 0.82) * 9.0 - (grain < 0.16) * 9.0)[..., None]
    for at, width, strength in joints:
        colour = mix(colour, (142, 92, 50), strength * step(width, 0.3 * width, np.abs(s - at)))
    if tip is not None:
        colour = mix(colour, (178, 140, 78), 0.80 * step(tip - 0.32, tip - 0.10, s))
        colour = mix(colour, (112, 76, 42), 0.7 * step(tip - 0.07, tip - 0.01, s))
    return colour


def paint_arm(attrs):
    s, q = attrs[..., 0], attrs[..., 1]
    colour = paint_limb(s, q, 91, ((0.27, 0.022, 0.50), (0.52, 0.025, 0.5)))
    grain = cell_random(np.floor(s * DENSITY), np.floor(q * ARM_BREADTH), 93)
    return colour * 0.96 + ((grain > 0.72) * 15.0 * step(0.9, 0.5, q))[..., None]


def hem_distance(island, a, b):
    """How far inside the pad's hem a point lies; negative outside."""
    hem = [p[:2] for p in FUR[island][0]]
    inside = np.full(np.shape(a), np.inf)
    for (ax, ay), (bx, by) in zip(hem, hem[1:] + hem[:1]):  # its corners run counter-clockwise
        inside = np.minimum(inside, ((bx - ax) * (b - ay) - (by - ay) * (a - ax)) / np.hypot(bx - ax, by - ay))
    return inside


def paint_hair(a, b, seed):
    """Dense brown fur, combed towards the fingers and downwards, in strands and tufts."""
    along, across = 0.86 * a - 0.50 * b, 0.50 * a + 0.86 * b
    bent = across + 0.016 * np.sin(along * 26 + seed)
    strand = 0.55 * noise(along * 15, bent * 62, seed) + 0.45 * noise(along * 9 + 7, bent * 26, seed + 1)
    colour = ramp(strand, [0.18, 0.42, 0.62, 0.85], HAIR)
    return mix(colour, (40, 27, 18), 0.40 * step(0.24, 0.12, noise(along * 7 + 3, bent * 34, seed + 2)))


def paint_fur(attrs, island):
    a, b, high = np.moveaxis(attrs, -1, 0)
    colour = paint_hair(a, b, 81 if island == "fur_out" else 85)
    colour = mix(colour, colour * 0.72, 0.8 * step(0.75, 0.25, high))    # deep between the hairs near the skin
    ends = cell_random(np.floor(a * 100), np.floor(b * 100), 88) > 0.45
    return mix(colour, (152, 116, 80), 0.55 * ends * step(0.50, 0.20, high))


def fur_kept(attrs, island):
    """The hair ends in points of different length: seen along the hem, every few texels another tuft."""
    a, b, high = np.moveaxis(attrs, -1, 0)
    around = np.arctan2(b + 0.04, a - 0.22)
    cell = np.floor(around * 11)
    reach = 0.12 + 0.62 * cell_random(cell, 0 * cell, 95)
    spike = np.abs(around * 11 - cell - 0.5) * 2
    return high > np.minimum(0.9, reach * (0.35 + 0.65 * spike) + 0.14 * cell_random(np.floor(a * 100), np.floor(b * 100), 96))


def paint_hand(attrs, outer):
    """Granulated olive-brown above, whitish at the lower edge and on the bare fingers, and brown where the fur grows."""
    a, b, moving = attrs[..., 0], attrs[..., 1], attrs[..., 3] > 0.5
    at, top, low, _ = np.transpose(PALM)
    top, low = np.interp(a, at, top), np.interp(a, at, low)
    height = step(0.0, 1.0, (b - low) / (top - low))
    cloud = noise(a * 15, b * 15, 71 if outer else 72)
    back = ramp(cloud, [0.2, 0.5, 0.8], [(98, 84, 48), (128, 112, 66), (154, 138, 86)])
    front = mix(np.full((*a.shape, 3), (222, 214, 184)), (200, 188, 148), cloud)
    colour = mix(front, back, step(0.42, 0.62, height + 0.25 * (cloud - 0.5)))
    colour = mix(colour, (222, 210, 166), 0.7 * (cell_random(np.floor(a * 50), np.floor(b * 50), 73) > 0.80) * step(0.45, 0.65, height))
    # fingers: whitish, with the upper base of the movable one still brown
    finger = step(0.27, 0.40, a + 0.03 * (cloud - 0.5))
    bone = ramp(a, [0.30, 0.48, 0.62], [(208, 194, 154), (228, 220, 194), (236, 228, 206)])
    bone = mix(bone, (188, 174, 138), 0.45 * step(0.5, 0.8, noise(a * 24, b * 30, 75)) * step(0.58, 0.45, a))
    colour = mix(colour, bone, finger)
    colour = mix(colour, (182, 146, 92), 0.55 * step(0.580, 0.615, a))
    # blunt teeth along both cutting edges, dark gaps between them
    cut, over = np.interp(a, (0.28, 0.44, 0.61), (0.004, -0.052, -0.052)), np.interp(a, (0.262, 0.44, 0.62), (0.010, 0.018, -0.030))
    near = np.where(moving, np.abs(b - over), np.abs(b - cut))
    colour = mix(colour, (142, 116, 82), 0.70 * (a > 0.36) * (a < 0.585) * step(0.017, 0.009, near) * (np.floor(a * 50) % 3 == 0))
    colour = mix(colour, (150, 106, 62), 0.45 * step(0.035, 0.01, a))
    grain = cell_random(np.floor(a * DENSITY), np.floor(b * DENSITY), 77)
    colour = colour + ((grain > 0.82) * 7.0)[..., None]
    island = "fur_out" if outer else "fur_in"
    ragged = hem_distance(island, a, b) - 0.010 - 0.028 * noise(a * 55, b * 55, 78)
    return np.where((ragged > 0)[..., None], paint_hair(a, b, 81 if outer else 85) * 0.92, colour)


UPPER_JOINTS, LOWER_JOINTS = ((0.75, 0.035, 0.6), (0.02, 0.06, 0.4)), ((0.0, 0.035, 0.5), (0.23, 0.022, 0.6), (0.68, 0.024, 0.65))
PAINTERS = {"top": paint_top, "below": paint_below, "front": paint_front, "arm": paint_arm,
            "hand_out": lambda m: paint_hand(m, True), "hand_in": lambda m: paint_hand(m, False),
            "upper_0": lambda m: paint_limb(m[..., 0], m[..., 1], 101, UPPER_JOINTS), "upper_1": lambda m: paint_limb(m[..., 0], m[..., 1], 111, UPPER_JOINTS),
            "lower_0": lambda m: paint_limb(m[..., 0], m[..., 1], 121, LOWER_JOINTS, 1.06), "lower_1": lambda m: paint_limb(m[..., 0], m[..., 1], 131, LOWER_JOINTS, 1.06)}


def leg_hair(attrs):
    """Colour of the hairs on the legs, and which texels they cover: thin, leaning towards the tip, some longer than others."""
    s, h = attrs[..., 0], attrs[..., 1]
    column = np.floor(s * DENSITY - 1.6 * h)
    chance = cell_random(column, 0 * column, 97)
    length = np.where(chance > 0.60, 0.40 + 0.60 * cell_random(column, 0 * column, 98), 0.0) * np.interp(s, (0.23, 0.32, 0.70, 0.98), (0.6, 1, 1, 0.55))
    return ramp(h, [0, 1], [(104, 82, 48), (150, 122, 76)]), h < length


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"eye": ramp(np.linspace(0, 1, 9), [0, 0.35, 0.8, 1], [(122, 116, 100), (58, 52, 44), (34, 30, 27), (96, 88, 66)]),
             "stalk": ramp(np.linspace(0, 1, 6), [0, 1], [(168, 158, 124), (112, 100, 68)]),
             "feeler": ramp(np.linspace(0, 1, 16), [0, 1], [(150, 124, 80), (184, 164, 118)])}
    for name, rows in fills.items():
        x, y, w, h = PATCHES[name]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = rows[:, None], True
    x, y, w, h = PATCHES["eye"]
    colour[y + 5, x + 4:x + 8] = (124, 118, 104)  # a glint, so that the eye does not look like a hole
    x, y = ARM_CORNER[0] + 58, ARM_CORNER[1] + 4  # the thorn
    colour[y:y + 14, x:x + 10], alpha[y:y + 14, x:x + 10] = ramp(np.linspace(0, 1, 14), [0, 0.5, 1], [(158, 142, 94), (218, 206, 170), (232, 222, 192)])[:, None], True
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(attrs[mask])
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = mask | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
    for island in (*FUR, "hair"):  # cut out, so nothing may spread beyond them
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        colour[mask], kept = leg_hair(attrs[mask]) if island == "hair" else (paint_fur(attrs[mask], island), fur_kept(attrs[mask], island))
        alpha[mask] = kept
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
            pose.feet[f"leg_{name}_1"] = (side * -0.02, 0, 0.06)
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
            pose.arms[side] = nudge(side, -2, 6, 3 + 9 * bump(phase, 0.3 + 0.15 * side, 0.6 + 0.15 * side), 22)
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
