"""Dungeness crab (Metacarcinus magister): model, texture and animations.

    python tools/species/dungeness_crab.py            writes the three asset files
    python tools/species/dungeness_crab.py --layout   writes a texture that shows the layout instead

An adult with a carapace 17 cm wide at real size, 16 units to the block, so 2.72 units. It stands on the ground,
y = 0, with its pale claws folded in front of the shell.

Built like the shore crab: all measures below are shares of the width of the carapace, x to the side, y up, and z from
the front edge backwards; `place` turns them into units of the model. Every limb is a chain of stiff pieces. The
animations say where feet, body and claws are; `Leg.solve` finds the joints, so that a foot on the ground stays where
it is while the body moves over it.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "dungeness_crab"
WIDTH, HEIGHT = 256, 256
SIZE = 2.72                 # width of the carapace in units
MIDDLE = 0.34               # where the middle of the shell lies, behind its front edge
DENSITY = 150               # texels to the width of the carapace


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, z):
    return SIZE * np.array([x, y, z - MIDDLE])


# ---------------------------------------------------------------------------------------------
# Body. Points of the right half; the left mirrors them.

# The notches between the ten small teeth on each side, from the eye to the widest place, which is the tenth and largest tooth.
NOTCHES = np.array([(0.124, 0.352, 0.030), (0.172, 0.352, 0.022), (0.222, 0.352, 0.028), (0.270, 0.351, 0.043), (0.315, 0.349, 0.066), (0.355, 0.347, 0.095),
                    (0.391, 0.344, 0.130), (0.421, 0.341, 0.172), (0.446, 0.337, 0.220), (0.464, 0.332, 0.272), (0.482, 0.326, 0.350)])
for _i in range(1, 10, 2):   # every other notch lies on the straight edge between its neighbours, which carries two teeth
    NOTCHES[_i] = (NOTCHES[_i - 1] + NOTCHES[_i + 1]) / 2
RIM = {"front": (0, 0.352, 0.018), "brow": (0.070, 0.352, 0.022), "socket": (0.098, 0.354, 0.060),
       **{f"notch_{i}": tuple(NOTCHES[i]) for i in range(0, 11, 2)},
       "side_1": (0.362, 0.318, 0.448), "side_2": (0.246, 0.308, 0.570), "side_3": (0.125, 0.302, 0.655), "back": (0, 0.300, 0.680)}
TOOTH_OUT, TOOTH_AT, TOOTH_DROP = 0.021, 0.36, 0.004     # how far a tooth stands out, how near its front end its tip is, how far it hangs
LAST_TOOTH = (0.500, 0.323, 0.330)
LOBE_MIDDLE = [(0.016, 0.352, 0.019), (0.004, 0.345, -0.006)]
LOBE_SIDE = [(0.024, 0.352, 0.019), (0.070, 0.352, 0.022), (0.052, 0.346, -0.004)]

DOME = {"m0": (0, 0.404, 0.100), "m1": (0.145, 0.410, 0.105), "m2": (0.280, 0.406, 0.155), "m3": (0.365, 0.395, 0.240), "m4": (0.385, 0.384, 0.335),
        "m5": (0.280, 0.382, 0.450), "m6": (0.165, 0.368, 0.560), "m7": (0, 0.364, 0.592),
        "a0": (0, 0.440, 0.205), "a1": (0.140, 0.450, 0.215), "a2": (0.235, 0.443, 0.315), "a3": (0.130, 0.428, 0.455), "a4": (0, 0.420, 0.470), "c": (0, 0.456, 0.325)}
RIM_TO_DOME = ["m0", "m1", "m1", "m1", "m1", "m2", "m3", "m3", "m4", "m5", "m6", "m6", "m7"]
CROWN = ["m0 m1 a1 a0", "m1 m2 a1", "m2 m3 a2 a1", "m3 m4 a2", "m4 m5 a3 a2", "m5 m6 a3", "m6 m7 a4 a3", "a0 a1 a2 c", "c a2 a3 a4"]

# Below: a wall that draws in from the rim, and the breastplate with the tail folded under it.
BELOW = {"u0": (0, 0.250, 0.070), "u1": (0.125, 0.250, 0.080), "u2": (0.270, 0.258, 0.140), "u3": (0.345, 0.250, 0.300), "u4": (0.275, 0.225, 0.440),
         "u5": (0.150, 0.205, 0.570), "u6": (0, 0.200, 0.600),
         "v0": (0, 0.120, 0.125), "v1": (0.110, 0.116, 0.135), "v2": (0.190, 0.104, 0.240), "v3": (0.190, 0.100, 0.380), "v4": (0.115, 0.104, 0.530),
         "v5": (0, 0.104, 0.550)}
RIM_TO_BELOW = ["u0", "u1", "u1", "u1", "u1", "u2", "u2", "u3", "u3", "u4", "u5", "u5", "u6"]
BELLY = ["u0 u1 v1 v0", "u1 u2 v2 v1", "u2 u3 v3 v2", "u3 u4 v3", "u4 u5 v4 v3", "u5 u6 v5 v4", "v0 v1 v2 v5", "v2 v3 v4 v5"]
FACING = {"u0 u1 v1 v0", "u1 u2 v2 v1"}  # drawn on the texture as seen from the front, like the wall before the third tooth
FRONT_WALLS = 5

TOP_CORNER, BELOW_CORNER, FRONT_CORNER = (2 + 83, 4), (170, 5), (90, 158)
CENTRE = np.array([0, 0.28, 0.34])

# The same from afar.
FAR_RIM = [(0, 0.350, 0.004), (0.200, 0.350, 0.015), (0.345, 0.346, 0.075), (0.445, 0.336, 0.195), (0.500, 0.323, 0.322), (0.246, 0.308, 0.565), (0.125, 0.302, 0.655), (0, 0.300, 0.680)]
FAR_DOME = [(0, 0.440, 0.190), (0.245, 0.432, 0.230), (0.235, 0.422, 0.410), (0, 0.412, 0.490)]


def teeth():
    """Each tooth as three points: the notch before it, its tip, which leans forwards, the notch behind it."""
    result = []
    for a, b in zip(NOTCHES[:-2], NOTCHES[1:]):
        way = b - a
        out = unit((way[2], 0, -way[0]))
        result.append([a, a + TOOTH_AT * way + TOOTH_OUT * out - (0, TOOTH_DROP, 0), b])
    return [*result, [NOTCHES[-2], np.array(LAST_TOOTH), NOTCHES[-1]]]


def body_uv(island, point):
    x, y, z = point
    if island == "top":
        return TOP_CORNER[0] + x * DENSITY, TOP_CORNER[1] + z * DENSITY + 1
    if island == "below":
        return BELOW_CORNER[0] + abs(x) * DENSITY, BELOW_CORNER[1] + z * DENSITY
    return FRONT_CORNER[0] + abs(x) * DENSITY, FRONT_CORNER[1] + (0.36 - y) * DENSITY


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
        add_plate(mesh, "front" if i < FRONT_WALLS else "below", [rim[i], rim[i + 1], BELOW[RIM_TO_BELOW[i + 1]], BELOW[RIM_TO_BELOW[i]]])
    for names in CROWN:
        add_plate(mesh, "top", [DOME[n] for n in names.split()], outward=(0, 1, 0))
    for names in BELLY:
        add_plate(mesh, "front" if names in FACING else "below", [BELOW[n] for n in names.split()])
    for tooth in teeth():
        add_plate(mesh, "top", tooth, outward=(0, 1, 0))
    add_plate(mesh, "top", LOBE_SIDE, outward=(0, 1, 0))
    lobe = middle_lobe()
    mesh.add([place(*p) for p in lobe], [body_uv("top", p) for p in lobe], outward=(0, 1, 0), island="top", attrs=lobe)
    for side in (1, -1):  # the feelers beside the forehead
        foot = np.array([0.050, 0.338, 0.010])
        points = [foot, foot + (0.010, 0.002, 0), foot + (0.012, 0.045, -0.085)]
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


PATCHES = {"eye": (138, 206, 12, 9), "stalk": (138, 218, 12, 6), "feeler": (153, 206, 3, 16), "hair": (160, 206, 44, 24), "saw": (208, 206, 40, 6)}  # corner and size


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


EYE_ROOT, EYE_TIP = np.array([0.095, 0.347, 0.074]), np.array([0.101, 0.380, 0.014])


def add_eye(mesh, side, far=False):
    """A dark egg on a short stalk, standing in its socket."""
    foot, tip = place(*(EYE_ROOT * (side, 1, 1))), place(*(EYE_TIP * (side, 1, 1)))
    along = unit(tip - foot)
    a = unit(np.cross(along, (0, 0, 1)))
    b = np.cross(along, a)
    turns = np.radians([45, 135, 225, 315])

    def ring(share, radius):
        return [foot + share * (tip - foot) + SIZE * radius * (np.cos(t) * a + np.sin(t) * b) for t in turns]
    rings = [ring(0, 0.015), ring(0.40, 0.016), ring(0.74, 0.020)]
    if far:
        rings = [ring(0, 0.020), ring(0.6, 0.027)]
    hidden = max(range(4), key=lambda i: (rings[0][i] + rings[0][(i + 1) % 4])[2])     # this side of the stalk faces the shell
    for i in range(4):
        j = (i + 1) % 4
        middle = (foot + tip) / 2
        if not far:
            if i != hidden:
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
LEGS = {1: ((0.270, 0.180, 0.265), -14, -36, 0.98, 0.320),
        2: ((0.265, 0.175, 0.355), 0, -4, 1.04, 0.325),
        3: ((0.225, 0.170, 0.445), 20, 24, 1.00, 0.315),
        4: ((0.160, 0.165, 0.520), 46, 66, 0.88, 0.285)}
THIGH, SHIN = 0.36, 0.43
UPPER_CORNER, LOWER_CORNER, LEG_BREADTH = ((4, 206), (4, 230)), ((68, 206), (68, 230)), 18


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
        s = SIZE * self.size
        last = self.number == 4      # flat: low, and broad as seen from above
        up = np.array([0, 1.0, 0])
        a, b = unit(self.knee - self.hip), unit(self.foot - self.knee)
        out = np.cross(self.hinge, b)
        out = out if out[1] > 0 else -out     # the side of the bow
        paddle, flat = (0.90, 1.35) if last else (1, 1)
        upper = [section(self.hip + share * (self.knee - self.hip), a, up, s * h, s * w * flat) for share, h, w in ((-0.04, 0.040, 0.036), (0.42, 0.062, 0.044), (0.975, 0.050, 0.038))]
        lower = [section(self.knee - 0.032 * s * a, a, up, 0.048 * s, 0.036 * s), section(self.knee + 0.012 * s * b, unit(a + b), out, 0.056 * s, 0.043 * s)]
        lower += [section(self.knee + self.shin * share * b + s * bow * out, unit(b + tilt * out), out, s * h, s * w * flat)
                  for share, bow, tilt, h, w in ((0.215, 0.036, 0.2, 0.046 * paddle, 0.036), (0.625, 0.036, -0.1, 0.040 * paddle, 0.030))]
        tip = np.repeat([self.foot], 4, axis=0)
        return upper, lower + [tip]


UPPER_SPOTS, LOWER_SPOTS = (0.01, 0.15, 0.36), (0.0, 0.035, 0.125, 0.285, 0.43)


def add_leg(model, leg):
    variant, first = (leg.number + 1) % 2, leg.side > 0 and leg.number in (2, 3)
    upper, lower = leg.rings()
    thigh = model.bone(leg.name, "body", leg.hip)
    shin = model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    add_tube(thigh, f"upper_{variant}", upper, UPPER_SPOTS, UPPER_CORNER[variant], LEG_BREADTH, first)
    add_tube(shin, f"lower_{variant}", lower, LOWER_SPOTS, LOWER_CORNER[variant], LEG_BREADTH, first)
    # the short fringe: a sheet through the shin that stands out a little above and below it; the flat last pair looks fringed without
    if leg.number < 4:
        near, end = (lower[i][[0, 2]] for i in (2, 3))
        near, end = near + 0.10 * (near - end), end + 0.22 * (end - near)
        beyond = 0.013 * SIZE * leg.size
        corners = [near[0] + beyond * unit(near[0] - near[1]), end[0] + beyond * unit(end[0] - end[1]),
                   end[1] - beyond * unit(end[0] - end[1]), near[1] - beyond * unit(near[0] - near[1])]
        shin.add(corners, patch("hair", [(0, 0), (1, 0), (1, 1), (0, 1)]), outward=(0, 0, -1), island="hair", mirrored=True)
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()

    def roof(ring_):  # as wide as the leg looks: both sheets hang from the upper edge
        low = ring_[2]
        return np.array([ring_[0], low + 1.1 * (ring_[1] - ring_.mean(axis=0)), low, low + 1.1 * (ring_[3] - ring_.mean(axis=0))])
    add_tube(thigh, f"upper_{variant}", [roof(upper[1] + 0.9 * (upper[0].mean(axis=0) - upper[1].mean(axis=0))), roof(upper[2] + 0.12 * (upper[2] - upper[1]))], (0.01, 0.36), UPPER_CORNER[variant], LEG_BREADTH, False, far=True)
    add_tube(shin, f"lower_{variant}", [roof(lower[0]), roof(lower[3]), lower[4]], (0.035, 0.285, 0.43), LOWER_CORNER[variant], LEG_BREADTH, False, far=True)


# A claw: arm and wrist are one piece, the hand with its fixed finger another, the movable finger the third.
SHOULDER, ELBOW, WRIST = (0.225, 0.190, 0.190), (0.450, 0.215, 0.105), (0.515, 0.225, -0.018)
HAND_ALONG, HAND_UP = unit((-0.80, -0.19, -0.22)), (0, 1, -0.30)
ARM_CORNER, ARM_BREADTH = (4, 158), 40
HAND_CORNERS = {"hand_out": (4, 110), "hand_in": (112, 110)}
FINGER_PIVOT = (0.300, 0.060)
HAND_TOP = 0.145


class Claw:
    def __init__(self, side):
        self.side = side
        self.flip = np.array([side, 1, 1])
        self.shoulder, self.elbow, self.wrist = (place(*p) for p in (SHOULDER, ELBOW, WRIST))
        self.size = 0.92 * SIZE       # both alike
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


PALM = [(-0.028, 0.050, -0.052, 0.046), (0.140, 0.122, -0.104, 0.084), (0.315, 0.112, -0.112, 0.064)]     # along, upper and lower edge, half thickness
FIXED = [(0.295, 0.000, -0.110, 0.054), (0.440, -0.036, -0.100, 0.038)]
FIXED_TIP = (0.600, -0.052)
MOVING = [(0.270, 0.108, 0.006, 0.050), (0.430, 0.094, 0.004, 0.042)]
MOVING_TIP = (0.595, -0.040)
SAWS = {"hand": [((0.010, 0.060), (0.140, 0.120), 0.0, 0.45), ((0.140, 0.120), (0.312, 0.111), 0.45, 1.0)], "finger": [((0.285, 0.107), (0.430, 0.094), 0.55, 1.0)]}
SAW_HEIGHT = 0.024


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
    rings = [section(claw.shoulder, a, up, 0.060 * s, 0.052 * s), section(claw.elbow - 0.060 * s * a, a, up, 0.082 * s, 0.060 * s),
             section(claw.elbow + 0.050 * s * knee, knee, up, 0.112 * s, 0.092 * s), section(claw.wrist + 0.012 * s * b, b, up, 0.072 * s, 0.064 * s)]
    rings = [r * claw.flip for r in rings]
    spots = (0.0, 0.17, 0.30, 0.46)
    add_tube(arm, "arm", rings, spots, ARM_CORNER, ARM_BREADTH, first)
    # closes the wrist, which shows beside the narrower root of the hand
    arm.add(rings[-1], [(ARM_CORNER[0] + u * DENSITY, ARM_CORNER[1] + v * ARM_BREADTH) for u, v in ((0.40, 0.30), (0.45, 0.45), (0.40, 0.60), (0.35, 0.45))],
            outward=(claw.wrist - claw.elbow) * claw.flip, island="arm", mirrored=True)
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

    # the saw along the upper edge of hand and finger: thin sheets with their teeth cut out
    for mesh, name in ((hand, "hand"), (finger, "finger")):
        for (a0, b0), (a1, b1), u0, u1 in SAWS[name]:
            points = [claw.at(a0, b0 - 0.004, 0), claw.at(a1, b1 - 0.004, 0), claw.at(a1, b1 + SAW_HEIGHT, 0), claw.at(a0, b0 + SAW_HEIGHT, 0)]
            mesh.add(points, patch("saw", [(u0, 1), (u1, 1), (u1, 0), (u0, 0)]), outward=claw.out * claw.flip, island="saw", mirrored=True)

    # from afar
    far_arm = model.far[claw.name] = Mesh()
    add_tube(far_arm, "arm", [rings[0], rings[2], rings[3]], (0.0, 0.30, 0.46), ARM_CORNER, ARM_BREADTH, False, far=True)
    far_hand = model.far[f"{claw.name}_hand"] = Mesh()
    skin(far_hand, [diamond(*p) for p in (PALM[0], (0.18, 0.120, -0.108, 0.090), (0.33, -0.014, -0.114, 0.050))] + [[(*FIXED_TIP, 0)] * 4], far=True)
    far_finger = model.far[f"{claw.name}_finger"] = Mesh()
    for thick in (0.045, -0.045):
        space, _, _ = add_hand_face(far_finger, claw, [(0.17, 0.122, 0), (*MOVING_TIP, 0), (0.32, 0.02, thick)])
        _, uvs, island = add_hand_face(far_finger, claw, [(0.28, 0.115, 0), (*MOVING_TIP, 0), (0.38, 0.085, thick)])  # clear of its teeth
        far_finger.add(space, uvs, outward=claw.out * claw.flip * np.sign(thick), island=island, mirrored=True)


SIDES = (("left", -1), ("right", 1))
BODY = place(0, 0.22, 0.34)     # what the body turns about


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

SHELL = [(78, 48, 47), (104, 64, 58), (131, 83, 70), (158, 108, 86), (184, 138, 108)]
MARGIN = (190, 154, 118)
PALE = (222, 200, 168)
CREAM = (236, 220, 186)
WHITE = (247, 242, 228)
PURPLE = (112, 58, 62)


def outline():
    """The edge of the right half behind the teeth, as (x, z)."""
    return [(0, 0.0), (0.066, 0.002), (0.098, 0.052), *[(x, z) for x, _, z in NOTCHES], *[(RIM[n][0], RIM[n][2]) for n in ("side_1", "side_2", "side_3", "back")]]


def line(x, z, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, z, points)[0])


def paint_top(attrs):
    """Reddish to purplish brown, fading to tan towards the edge, with a dark line along it; fine pale granules all over,
    and the cream scars where the muscles hold on inside."""
    x, z = attrs[..., 0], attrs[..., 2]
    side = np.abs(x)
    cloud = 0.6 * noise(x * 7 + 40, z * 7, 211) + 0.4 * noise(x * 17 + 70, z * 17, 212)
    edge, _ = polyline_distance(side, z, outline())
    beyond = np.zeros(x.shape, bool)      # on a tooth, outside the line through the notches
    for a, b in zip(NOTCHES, NOTCHES[1:]):
        way = b - a
        beyond |= ((side - a[0]) * way[2] - (z - a[2]) * way[0] > 0) & (edge < 0.04) & (z < 0.36) & (side > 0.12)
    inward = np.where(beyond, 0, edge)
    # the swellings over stomach, gills and heart, and the slope down to the edge
    swelling = np.maximum.reduce([step(0.15, 0.03, np.hypot(side * 0.9, z - 0.20)), step(0.16, 0.04, np.hypot(side - 0.27, z - 0.28)), 0.8 * step(0.10, 0.02, np.hypot(side, z - 0.46))])
    tone = 0.40 + 0.55 * (cloud - 0.5) + 0.10 * swelling
    colour = ramp(tone, [0.10, 0.32, 0.50, 0.70, 0.92], SHELL)
    colour = mix(colour, (104, 62, 70), 0.42 * step(0.05, 0.16, inward) * step(0.35, 0.65, noise(side * 6 + 9, z * 6, 215)))   # a purplish cast
    tan = step(0.150, 0.025, inward + 0.05 * (noise(side * 9 + 5, z * 9, 216) - 0.5))
    colour = mix(colour, MARGIN, 0.72 * tan)
    # shallow furrows: round the stomach and beside the heart
    wobble = 0.016 * (noise(side * 20 + 3, z * 20, 205) - 0.5)
    for points, width, depth in (([(0.180, 0.115), (0.158, 0.195), (0.126, 0.270), (0.090, 0.330), (0.040, 0.362), (0, 0.368)], 0.018, 0.26),
                                 ([(0.090, 0.330), (0.080, 0.400), (0.095, 0.470), (0.130, 0.545)], 0.017, 0.26),
                                 ([(0.130, 0.265), (0.215, 0.225), (0.320, 0.210)], 0.016, 0.16), ([(0, 0.05), (0, 0.16)], 0.012, 0.18)):
        colour = mix(colour, (70, 38, 40), depth * line(side + wobble, z + wobble, points, width))
    # granules: single pale pixels, closest together on the tan edge
    grain = cell_random(np.floor(x * DENSITY), np.floor(z * DENSITY), 237)
    colour = mix(colour, PALE, 0.20 * (grain > 0.80))
    colour = mix(colour, (92, 52, 50), (0.12 + 0.10 * tan) * (grain < 0.20))
    for points, width in (([(0.106, 0.350), (0.094, 0.385), (0.096, 0.420), (0.112, 0.448), (0.106, 0.466)], 0.0085), ([(0.122, 0.276), (0.136, 0.250), (0.160, 0.240), (0.176, 0.250)], 0.0085), ([(0.232, 0.212), (0.240, 0.206)], 0.009), ([(0.268, 0.222), (0.274, 0.220)], 0.008)):
        colour = mix(colour, (226, 204, 172), 0.55 * line(side + 0.5 * wobble, z, points, width))
    colour = mix(colour, (226, 204, 172), 0.65 * step(0.016, 0.009, np.hypot(side - 0.104, z - 0.350)))
    # the edge: a purplish line behind pale teeth, a plain ridge along the back
    front = step(0.09, 0.13, side) * step(0.37, 0.33, z)
    colour = mix(colour, PURPLE, 0.62 * front * step(0.020, 0.008, np.abs(inward - 0.006)) * ~beyond)
    out = np.where(beyond, edge, 0)
    colour = mix(colour, mix(np.full((*x.shape, 3), (142, 80, 74)), (232, 206, 170), step(0.004, 0.013, out)), 0.9 * beyond)
    for at in NOTCHES[1:-1]:
        colour = mix(colour, (76, 42, 44), 0.60 * step(0.013, 0.005, np.hypot(side - at[0], z - at[2])))
    colour = mix(colour, (120, 66, 62), 0.55 * step(0.016, 0.006, edge) * (z > 0.36))
    colour = mix(colour, (206, 170, 132), 0.50 * step(0.012, 0.004, np.abs(edge - 0.024)) * (z > 0.40))
    colour = mix(colour, (190, 146, 112), 0.55 * step(0.030, 0.010, edge) * (side < 0.08))
    colour = mix(colour, (72, 40, 40), 0.6 * step(0.034, 0.018, np.hypot(side - 0.100, z - 0.042)))  # the eye's socket
    return colour


def paint_below(attrs):
    """Cream underside; breastplate with its furrows and the narrow tail of a male."""
    x, y, z = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    colour = mix(np.full((*x.shape, 3), CREAM), (224, 198, 154), noise(x * 12, z * 12, 251))
    flat = y < 0.16
    for i, at in enumerate((0.210, 0.278, 0.346, 0.414, 0.478)):  # plates, one for each pair of limbs
        colour = mix(colour, (178, 140, 104), 0.55 * flat * line(x, z, [(0.05, at + 0.01), (0.20, at - 0.030 + 0.016 * i)], 0.009))
    half = np.interp(z, (0.20, 0.25, 0.38, 0.45, 0.60), (0.010, 0.022, 0.034, 0.058, 0.068))  # the tail points forwards
    tail = (z > 0.195) & (x < half) & (y < 0.21)
    colour = mix(colour, (246, 234, 206), 0.8 * tail)
    colour = mix(colour, (164, 122, 92), 0.75 * (z > 0.190) * (y < 0.21) * step(0.010, 0.004, np.abs(x - half)))
    for at in (0.27, 0.32, 0.37, 0.42, 0.48, 0.54):
        colour = mix(colour, (190, 152, 116), 0.55 * tail * step(0.008, 0.003, np.abs(z - at)))
    rim = step(0.265, 0.330, y + 0.03 * (noise(x * 20, z * 20, 253) - 0.5))
    colour = mix(colour, (186, 142, 98), 0.70 * rim)
    hair = cell_random(np.floor(x * DENSITY), np.floor(z * DENSITY), 255)
    return mix(colour, (164, 124, 86), 0.25 * (hair > 0.86) * ~flat)


def paint_front(attrs):
    """The face: the outer jaws like two cream doors, golden-brown cheeks with short hair, a pale line under the teeth."""
    x, y = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (222, 182, 124)), (192, 146, 94), noise(x * 18, y * 18, 261))
    colour = mix(colour, CREAM, 0.7 * step(0.20, 0.13, y))
    half = np.interp(y, (0.10, 0.20, 0.27, 0.300), (0.070, 0.086, 0.074, 0.030))
    doors = step(half + 0.004, half - 0.004, x)
    colour = mix(colour, mix(np.full((*x.shape, 3), (248, 224, 172)), (226, 186, 130), noise(x * 26, y * 26, 264)), 0.85 * doors)
    colour = mix(colour, (112, 70, 52), 0.55 * step(0.009, 0.003, np.abs(x - half)))
    for points, width, depth in (([(0, 0.10), (0, 0.30)], 0.007, 0.75), ([(0.050, 0.10), (0.056, 0.20), (0.050, 0.285)], 0.006, 0.40),
                                 ([(0.0, 0.222), (0.050, 0.240)], 0.006, 0.50), ([(0.10, 0.19), (0.18, 0.225), (0.30, 0.250)], 0.009, 0.30)):
        colour = mix(colour, (104, 62, 48), depth * line(x, y, points, width))
    hair = cell_random(np.floor(x * DENSITY), np.floor(y * DENSITY / 3), 263)
    colour = mix(colour, (222, 188, 136), 0.24 * (hair > 0.74) * (1 - doors))
    colour = mix(colour, (138, 92, 66), 0.50 * step(0.290, 0.325, y + 0.02 * (noise(x * 30, y * 30, 262) - 0.5)))
    colour = mix(colour, (214, 178, 136), 0.60 * step(0.334, 0.342, y))
    colour = mix(colour, (56, 34, 32), 0.75 * step(0.036, 0.020, np.hypot(x - 0.098, y - 0.337)))  # the eye's socket
    return colour


HAIR = (146, 104, 70)


def paint_limb(s, q, seed, joints, tip=None):
    """Purplish brown along the upper edge, orange-tan on the side, cream below and at the joints; short fringes of hair and golden
    tips. q: 0 at the upper edge, 1 at the lower."""
    colour = ramp(q + 0.18 * (noise(s * 22, q * 3, seed) - 0.5), [0.0, 0.24, 0.55, 1.0], [(136, 82, 68), (176, 116, 80), (208, 154, 104), (232, 200, 152)])
    colour = mix(colour, (150, 86, 66), 0.30 * step(0.62, 0.80, noise(s * 60 + 5, q * 7, seed + 1)))
    colour = mix(colour, (228, 190, 142), 0.35 * step(0.10, 0.03, np.abs(q - 0.46)))     # the ridge along the middle
    tuft = cell_random(np.floor(s * DENSITY), 0 * q, seed + 3)
    if tip is not None:
        reach = 0.10 + 0.14 * tuft
        colour = mix(colour, HAIR, 0.40 * (tuft > 0.35) * np.maximum(q > 1 - reach, q < 0.7 * reach) * step(tip - 0.02, tip - 0.06, s))
    else:
        colour = mix(colour, HAIR, 0.30 * (tuft > 0.45) * (q > 0.92 - 0.12 * tuft) * step(0.10, 0.16, s))
    if tip is not None:
        colour = mix(colour, (234, 194, 128), 0.75 * step(0.290, 0.350, s))
        colour = mix(colour, (120, 78, 52), 0.85 * step(tip - 0.020, tip - 0.008, s))
    for at, width, strength in joints:
        colour = mix(colour, (238, 212, 168), strength * step(width, 0.3 * width, np.abs(s - at)))
    return colour


def paint_arm(attrs):
    s, q = attrs[..., 0], attrs[..., 1]
    cloud = noise(s * 14, q * 4, 291)
    colour = ramp(q + 0.25 * (cloud - 0.5), [0.0, 0.34, 0.60, 0.95], [(124, 70, 68), (158, 98, 82), (212, 168, 130), (240, 224, 192)])
    grain = cell_random(np.floor(s * DENSITY), np.floor(q * ARM_BREADTH), 293)
    colour = mix(colour, (228, 204, 172), 0.24 * (grain > 0.82) * (q < 0.6))
    colour = mix(colour, PURPLE, 0.20 * (grain < 0.12))
    for at in (0.185, 0.45):
        colour = mix(colour, (234, 206, 164), 0.45 * step(0.020, 0.006, np.abs(s - at)))
    return colour


def paint_hand(attrs, outer):
    """Cream, with a purplish upper edge and rows of dark-rimmed granules; the fingers run out into white tips."""
    a, b, moving = attrs[..., 0], attrs[..., 1], attrs[..., 3] > 0.5
    at, top, low, _ = np.transpose(PALM)
    top, low = np.interp(a, at, top), np.interp(a, at, low)
    height = (b - low) / (top - low)
    cloud = 0.6 * noise(a * 11, b * 11, 271 if outer else 272) + 0.4 * noise(a * 26, b * 26, 273)
    share = height + 0.26 * (cloud - 0.5) - (0.0 if outer else 0.20)
    colour = ramp(share, [0.0, 0.58, 0.82, 1.02], [(252, 244, 222), (244, 226, 190), (218, 172, 138), (150, 88, 80)])
    column = np.floor(a * DENSITY)
    if outer:
        for level in (0.066, 0.022, -0.022, -0.066):      # five ridges of granules run along the palm
            ridge = np.abs(b - level * np.interp(a, (0, 0.14, 0.32), (0.45, 1, 1)))
            colour = mix(colour, (164, 100, 84), 0.36 * ~moving * (a < 0.30) * step(0.0055, 0.003, ridge) * (column % 3 != 0))
    grain = cell_random(column, np.floor(b * DENSITY), 277)
    colour = mix(colour, (156, 90, 80), 0.26 * (grain < 0.16) * step(0.35, 0.7, height) * step(0.46, 0.36, a))
    colour = mix(colour, (236, 208, 164), 0.55 * step(0.030, 0.008, a))
    # where the movable finger is hinged
    colour = mix(colour, (122, 58, 52), 0.60 * ~moving * line(a, b, [(0.268, 0.112), (0.282, 0.060), (0.296, 0.004)], 0.012))
    colour = mix(colour, (142, 74, 62), 0.55 * moving * step(0.315, 0.285, a))
    colour = mix(colour, WHITE, step(0.33, 0.45, a + 0.03 * (cloud - 0.5)))
    # blunt white teeth along both cutting edges, dark between them
    cut = np.interp(a, (0.295, 0.440, 0.600), (0.000, -0.036, -0.052))
    over = np.interp(a, (0.270, 0.430, 0.595), (0.006, 0.004, -0.040))
    near = np.where(moving, np.abs(b - over), np.abs(b - cut))
    colour = mix(colour, (176, 132, 108), 0.60 * (a > 0.33) * (a < 0.56) * step(0.011, 0.005, near) * (column % 4 < 2))
    return colour


UPPER_JOINTS, LOWER_JOINTS = ((0.36, 0.020, 0.60),), ((0.0, 0.020, 0.50), (0.125, 0.012, 0.60), (0.285, 0.012, 0.65))
PAINTERS = {"top": paint_top, "below": paint_below, "front": paint_front, "arm": paint_arm,
            "hand_out": lambda m: paint_hand(m, True), "hand_in": lambda m: paint_hand(m, False),
            "upper_0": lambda m: paint_limb(m[..., 0], m[..., 1], 301, UPPER_JOINTS), "upper_1": lambda m: paint_limb(m[..., 0], m[..., 1], 311, UPPER_JOINTS),
            "lower_0": lambda m: paint_limb(m[..., 0], m[..., 1], 321, LOWER_JOINTS, 0.43), "lower_1": lambda m: paint_limb(m[..., 0], m[..., 1], 331, LOWER_JOINTS, 0.43)}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"eye": ramp(np.linspace(0, 1, 9), [0, 0.35, 0.8, 1], [(96, 88, 78), (44, 38, 36), (26, 22, 24), (120, 100, 78)]),
             "stalk": ramp(np.linspace(0, 1, 6), [0, 1], [(232, 208, 164), (184, 138, 104)]),
             "feeler": ramp(np.linspace(0, 1, 16), [0, 1], [(196, 150, 104), (232, 204, 156)])}
    for name, rows in fills.items():
        x, y, w, h = PATCHES[name]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = rows[:, None], True
    x, y, w, h = PATCHES["eye"]
    colour[y + 5, x + 4:x + 8] = (150, 146, 134)  # a glint, so that the eye does not look like a hole
    x, y, w, h = PATCHES["hair"]
    across = np.arange(w)
    for rows, seed in ((np.arange(h), 341), (np.arange(h)[::-1], 343)):   # hairs of uneven length, with gaps
        length = np.where(across % 4 == 3, 1, 2 + 2 * cell_random(across, across * 0, seed)) * step(w + 6, w - 12, across)
        there = (rows[:, None] >= 6 - length) & (rows[:, None] < h // 2)
        colour[y:y + h, x:x + w][there] = (mix(np.full((h, w, 3), HAIR), (186, 144, 100), cell_random(across, across * 0, seed + 1)[None, :] * np.ones((h, 1))))[there]
        alpha[y:y + h, x:x + w] |= there
    x, y, w, h = PATCHES["saw"]
    rows, columns = np.mgrid[0:h, 0:w]
    there = rows >= np.array([0, 1, 3, 5, 3])[columns % 5]       # teeth that lean forwards
    colour[y:y + h, x:x + w] = ramp(rows / (h - 1), [0, 0.5, 1], [(255, 250, 232), (250, 232, 200), (214, 164, 136)])
    alpha[y:y + h, x:x + w] = there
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
        pose.shift = np.array([0.006 * sine(phase), -0.080 + 0.004 * sine(phase, 2), 0])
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", crab.json(bounds=(0.7, 0.4, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(crab) if args.layout else paint(crab)))
    check_layout(crab)
