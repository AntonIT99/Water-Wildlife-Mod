"""Snow crab (Chionoecetes opilio): model, textures and animations.

    python tools/species/snow_crab.py            writes the asset files
    python tools/species/snow_crab.py --layout   writes textures that show the layout instead

One with a carapace 10 cm wide at real size, 16 units to the block, so 1.6 units. It stands on the ground, y = 0, on long
arched legs, with its claws folded in front.

All measures below are shares of the width of the carapace: x to the side, y up, and z from the tip of the snout
backwards; `place` turns them into units of the model. Outline of the carapace after photographs of shells seen from above
(as long as wide, narrowing in front of the gills to a snout with two points); the legs of a large male span six widths when
stretched, and are held arched here. Every limb is a chain of stiff pieces. The animations say where feet, body and claws
are; `Leg.solve` finds the joints, so that a foot on the ground stays where it is while the body moves over it.

Grown males have much longer and larger claws. Not only the hand but the arm is longer, so their wrist lies elsewhere and the
male cannot borrow the joints of the female: the bones `great_claw_…` are his, and carry faces only on their children `_male`,
while the `_male` children of the bones `claw_…` are empty and hide hers.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "snow_crab"
WIDTH, HEIGHT = 256, 256
SIZE = 1.6                  # width of the carapace in units
MIDDLE = 0.51               # where the middle of the shell lies, behind the tip of the snout
DENSITY = 100               # texels to the width of the carapace


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, z):
    return SIZE * np.array([x, y, z - MIDDLE])


# ---------------------------------------------------------------------------------------------
# Body. Points of the right half; the left mirrors them.

RIM = {"front": (0, 0.522, 0.045), "horn": (0.030, 0.532, -0.008), "snout": (0.088, 0.522, 0.066), "socket_in": (0.106, 0.508, 0.128),
       "socket_out": (0.178, 0.500, 0.142), "tooth": (0.238, 0.505, 0.078), "neck": (0.268, 0.492, 0.200), "cheek": (0.308, 0.486, 0.300),
       "notch": (0.360, 0.480, 0.378), "shoulder": (0.448, 0.470, 0.462), "wide": (0.492, 0.460, 0.590), "flank": (0.474, 0.448, 0.740),
       "rear": (0.390, 0.432, 0.880), "corner": (0.222, 0.416, 0.972), "back": (0, 0.410, 1.018)}
# Low spines along the edge: tip, and where on the rim they stand (from one point to the next, shares of the way).
SPINES = [((0.312, 0.489, 0.232), "neck", "cheek", 0.10, 0.60), ((0.354, 0.483, 0.318), "cheek", "notch", 0.05, 0.60), ((0.430, 0.474, 0.396), "notch", "shoulder", 0.30, 0.80),
          ((0.498, 0.466, 0.488), "shoulder", "wide", 0.08, 0.45), ((0.518, 0.460, 0.575), "shoulder", "wide", 0.62, 1.00), ((0.509, 0.453, 0.672), "wide", "flank", 0.30, 0.65)]

DOME = {"m0": (0, 0.598, 0.150), "m1": (0.082, 0.590, 0.170), "m2": (0.190, 0.576, 0.250), "m3": (0.262, 0.596, 0.375), "m4": (0.388, 0.596, 0.530),
        "m5": (0.408, 0.584, 0.675), "m6": (0.335, 0.556, 0.815), "m7": (0.195, 0.522, 0.905), "m8": (0, 0.508, 0.935),
        "a0": (0, 0.676, 0.320), "a1": (0.118, 0.660, 0.335), "b0": (0, 0.645, 0.475), "b1": (0.118, 0.624, 0.490), "c1": (0.250, 0.672, 0.590),
        "d0": (0, 0.662, 0.610), "d1": (0.092, 0.638, 0.615), "e0": (0, 0.598, 0.780), "e1": (0.125, 0.612, 0.785)}
RIM_TO_DOME = ["m0", "m0", "m1", "m1", "m2", "m2", "m2", "m3", "m3", "m4", "m4", "m5", "m6", "m7", "m8"]
CROWN = ["m0 m1 a1 a0", "m1 m2 a1", "m2 m3 a1", "m3 b1 a1", "a0 a1 b1 b0", "m3 m4 c1", "m3 c1 b1", "m4 m5 c1", "m5 m6 c1", "b1 c1 d1", "b0 b1 d1 d0",
         "d1 c1 e1", "d0 d1 e1 e0", "c1 m6 e1", "m6 m7 e1", "e0 e1 m7 m8"]

# Below: a wall that draws in from the rim, and the breastplate with the tail folded under it.
BELOW = {"u0": (0, 0.425, 0.110), "u1": (0.135, 0.415, 0.150), "u2": (0.250, 0.398, 0.270), "u3": (0.395, 0.380, 0.450), "u4": (0.415, 0.362, 0.670),
         "u5": (0.290, 0.332, 0.870), "u6": (0, 0.325, 0.930),
         "v0": (0, 0.272, 0.190), "v1": (0.115, 0.272, 0.205), "v2": (0.235, 0.262, 0.370), "v3": (0.255, 0.250, 0.600), "v4": (0.165, 0.256, 0.800),
         "v5": (0, 0.256, 0.835), "w": (0, 0.240, 0.520)}
RIM_TO_BELOW = ["u0", "u0", "u0", "u1", "u1", "u2", "u2", "u2", "u3", "u3", "u4", "u4", "u5", "u5", "u6"]
BELLY = ["u0 u1 v1 v0", "u1 u2 v2 v1", "u2 u3 v3 v2", "u3 u4 v3", "u4 u5 v4 v3", "u5 u6 v5 v4", "v0 v1 v2 w", "w v2 v3", "w v3 v4 v5"]
FACING = {"u0 u1 v1 v0", "u1 u2 v2 v1"}  # drawn on the texture as seen from the front, like the wall before the cheeks

TOP_CORNER, BELOW_CORNER, FRONT_CORNER = (2 + 52, 3), (110, 3), (166, 4)
CENTRE = np.array([0, 0.42, 0.52])

# The same from afar.
FAR_RIM = [(0, 0.522, 0.015), (0.080, 0.522, 0.050), (0.238, 0.505, 0.100), (0.310, 0.486, 0.300), (0.452, 0.470, 0.455), (0.500, 0.458, 0.620), (0.390, 0.432, 0.880), (0.222, 0.416, 0.972), (0, 0.410, 1.018)]
FAR_DOME = {"a0": (0, 0.670, 0.320), "a1": (0.140, 0.648, 0.340), "c1": (0.265, 0.670, 0.590), "d0": (0, 0.650, 0.590), "e1": (0.130, 0.600, 0.790), "e0": (0, 0.595, 0.790)}
FAR_RIM_TO_DOME = ["a0", "a1", "a1", "a1", "c1", "c1", "c1", "e1", "e0"]
FAR_CROWN = ["a0 a1 c1 d0", "d0 c1 e1 e0"]


def body_uv(island, point):
    x, y, z = point
    if island == "top":
        return TOP_CORNER[0] + x * DENSITY, TOP_CORNER[1] + z * DENSITY
    if island == "below":
        return BELOW_CORNER[0] + abs(x) * DENSITY, BELOW_CORNER[1] + z * DENSITY
    return FRONT_CORNER[0] + abs(x) * DENSITY, FRONT_CORNER[1] + (0.54 - y) * DENSITY


def add_plate(mesh, island, points, far=False, outward=None):
    """A face of the body and its mirror image. The top of the shell has a picture of both sides, the rest one for both."""
    for side in (1, -1):
        there = [np.array(p) * (side, 1, 1) for p in points]
        direction = np.mean(there, axis=0) - CENTRE if outward is None else np.array(outward)
        mesh.add([place(*p) for p in there], [body_uv(island, p) for p in there], outward=direction, island=island,
                 attrs=[tuple(p) for p in there], mirrored=far or (side < 0 and island != "top"))


def spine_faces():
    """Tip and foot of every spine; the foot reaches a little under the shell."""
    for tip, a, b, start, end in SPINES:
        a, b = np.array(RIM[a]), np.array(RIM[b])
        yield a + start * (b - a), np.array(tip), a + end * (b - a)


def add_body(mesh):
    rim = list(RIM.values())
    for i in range(len(rim) - 1):
        add_plate(mesh, "top", [rim[i], rim[i + 1], DOME[RIM_TO_DOME[i + 1]], DOME[RIM_TO_DOME[i]]], outward=(0, 1, 0))
        add_plate(mesh, "front" if i < 6 else "below", [rim[i], rim[i + 1], BELOW[RIM_TO_BELOW[i + 1]], BELOW[RIM_TO_BELOW[i]]])
    for names in CROWN:
        add_plate(mesh, "top", [DOME[n] for n in names.split()], outward=(0, 1, 0))
    for names in BELLY:
        add_plate(mesh, "front" if names in FACING else "below", [BELOW[n] for n in names.split()])
    for spine in spine_faces():
        add_plate(mesh, "top", spine, outward=(0, 1, 0))
    for side in (1, -1):  # the feelers beside the snout, short in this family
        foot = np.array([0.090, 0.490, 0.090])
        points = [foot, foot + (0.020, 0.004, 0), foot + (0.034, 0.018, -0.105)]
        mesh.add([place(*(p * (side, 1, 1))) for p in points], patch("feeler", [(0, 0), (1, 0), (0.5, 1)]), outward=(0, 1, 0.4), island="feeler", mirrored=True)


def add_far_body(mesh):
    for i in range(len(FAR_RIM) - 1):
        add_plate(mesh, "top", [FAR_RIM[i], FAR_RIM[i + 1], FAR_DOME[FAR_RIM_TO_DOME[i + 1]], FAR_DOME[FAR_RIM_TO_DOME[i]]], far=True, outward=(0, 1, 0))
    for names in FAR_CROWN:
        add_plate(mesh, "top", [FAR_DOME[n] for n in names.split()], far=True, outward=(0, 1, 0))
    below = [BELOW[n] for n in ("v0", "v2", "v4", "v5")]
    add_plate(mesh, "front", [FAR_RIM[0], FAR_RIM[2], below[1], below[0]], far=True)
    for i, end, a, b in ((2, 4, 1, 1), (4, 6, 1, 2), (6, 8, 2, 3)):
        add_plate(mesh, "below", [FAR_RIM[i], FAR_RIM[end], below[b], below[a]], far=True)
    add_plate(mesh, "below", below, far=True)


PATCHES = {"eye": (222, 4, 12, 9), "stalk": (222, 15, 12, 6), "feeler": (238, 4, 3, 16)}  # corner and size


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


EYE_ROOT, EYE_TIP = np.array([0.128, 0.500, 0.150]), np.array([0.196, 0.546, 0.072])


def add_eye(mesh, side, far=False):
    """A dark egg on a short stalk, standing in its socket."""
    foot, tip = place(*(EYE_ROOT * (side, 1, 1))), place(*(EYE_TIP * (side, 1, 1)))
    along = unit(tip - foot)
    a = unit(np.cross(along, (0, 0, 1)))
    b = np.cross(along, a)
    turns = np.radians([20, 110, 200, 290])

    def ring(share, radius):
        return [foot + share * (tip - foot) + SIZE * radius * (np.cos(t) * a + np.sin(t) * b) for t in turns]
    rings = [ring(0, 0.026), ring(0.26, 0.033), ring(0.70, 0.040)]
    if far:
        rings = [ring(0, 0.034), ring(0.6, 0.042)]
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
            if far:  # two sheets, a roof with the picture of the upper side
                k, m, across = (0, 1, (0, 0.56)) if k == 0 else (0, 3, (0, 0.56))
            ends = [(i, k, across[0]), (i + 1, k, across[0]), (i + 1, m, across[1]), (i, m, across[1])]
            mesh.add([rings[r][c] for r, c, _ in ends], [(corner[0] + spots[r] * DENSITY, corner[1] + q * breadth) for r, _, q in ends], inside=middle,
                     island=island, attrs=[(spots[r], q) for r, _, q in ends], mirrored=bool(not first or k > 1 or far))


#        hip              heading of the thigh and of the shin, length, height of the knee, thickness
LEGS = {1: ((0.330, 0.365, 0.440), -30, -44, 1.00, 0.840, 1.00),
        2: ((0.345, 0.360, 0.550), -7, -11, 1.06, 0.880, 1.02),
        3: ((0.325, 0.355, 0.660), 19, 25, 1.02, 0.850, 0.98),
        4: ((0.235, 0.345, 0.765), 48, 62, 0.58, 0.620, 0.62)}
THIGH, SHIN = 1.22, 1.36
UPPER_CORNER, LOWER_CORNER, LEG_BREADTH = ((2, 110), (130, 110)), ((2, 131), (2, 152)), 18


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

    def rings(self):
        """Thigh; wrist, shin and claw with a narrower end that stays inside the thigh however the knee bends. All flat, higher than wide."""
        s = SIZE * self.thick
        up = np.array([0, 1.0, 0])

        def blade(point, along, over, high, wide):
            """Widest low down, so that the flank with its white stripe faces up and outwards, where it is seen."""
            ring = section(point, along, over, high, wide)
            return ring + np.outer((0, 1, 0, 1), 0.36 * (ring[2] - ring[0]) / 2)
        a, b = unit(self.knee - self.hip), unit(self.foot - self.knee)
        out = np.cross(self.hinge, b)
        out = out if out[1] > 0 else -out     # the side of the bow
        upper = [blade(self.hip + share * (self.knee - self.hip), a, up, s * h, s * w) for share, h, w in ((-0.03, 0.056, 0.046), (0.40, 0.090, 0.058), (0.985, 0.070, 0.050))]
        lower = [blade(self.knee - 0.034 * s * a, a, up, 0.064 * s, 0.044 * s), blade(self.knee + 0.012 * s * b, unit(a + b), out, 0.078 * s, 0.056 * s)]
        lower += [blade(self.knee + self.shin * share * b + SIZE * self.size * bow * out, unit(b + tilt * out), out, s * h, s * w)
                  for share, bow, tilt, h, w in ((0.27, 0.075, 0.2, 0.068, 0.050), (0.675, 0.080, -0.15, 0.050, 0.037))]
        tip = np.repeat([self.foot], 4, axis=0)
        return upper, lower + [tip]


UPPER_SPOTS, LOWER_SPOTS = (0.0, 0.50, 1.23), (0.0, 0.05, 0.37, 0.92, 1.36)


def add_leg(model, leg):
    variant, first = (leg.number + 1) % 2, leg.side > 0 and leg.number in (2, 3)
    upper, lower = leg.rings()
    thigh = model.bone(leg.name, "body", leg.hip)
    shin = model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    add_tube(thigh, f"upper_{variant}", upper, UPPER_SPOTS, UPPER_CORNER[variant], LEG_BREADTH, first)
    add_tube(shin, f"lower_{variant}", lower, LOWER_SPOTS, LOWER_CORNER[variant], LEG_BREADTH, first)
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()

    def roof(ring_):  # its eaves lie a little lower than the flanks, as nothing closes it from below
        return np.array([ring_[0], ring_[1] + 0.35 * (ring_[2] - ring_[0]) / 2, ring_[2], ring_[3] + 0.35 * (ring_[2] - ring_[0]) / 2])
    add_tube(thigh, f"upper_{variant}", [roof(upper[1] + 0.9 * (upper[0].mean(axis=0) - upper[1].mean(axis=0))), roof(upper[2])], (0.01, 1.23), UPPER_CORNER[variant], LEG_BREADTH, False, far=True)
    add_tube(shin, f"lower_{variant}", [roof(lower[1]), roof(lower[3]), lower[4]], (0.05, 0.92, 1.36), LOWER_CORNER[variant], LEG_BREADTH, False, far=True)


# A claw: arm and wrist are one piece, the hand with its fixed finger another, the movable finger the third.
class Build:
    """Joints and measures of a claw of one sex. Hand and fingers: along, upper and lower edge, half thickness."""

    def __init__(self, bone, look, elbow, wrist, along, thick, spots, palm, fixed, fixed_tip, moving, moving_tip, arm, hands, breadth):
        self.bone, self.look, self.elbow, self.wrist, self.along, self.thick, self.spots = bone, look, elbow, wrist, unit(along), thick, spots
        self.palm, self.fixed, self.fixed_tip, self.moving, self.moving_tip = palm, fixed, fixed_tip, moving, moving_tip
        self.arm_corner, self.hand_corners, self.arm_breadth = arm, hands, breadth
        self.top = max(p[1] for p in (*palm, *moving)) + 0.01
        self.length = fixed_tip[0]


SHOULDER = (0.262, 0.372, 0.300)
HAND_UP = (0, 1, -0.35)
FEMALE = Build("claw", "her", (0.585, 0.415, 0.110), (0.640, 0.410, -0.050), (-0.60, -0.30, -0.74), 0.62, (0.0, 0.20, 0.40, 0.54),
               [(-0.022, 0.030, -0.030, 0.026), (0.130, 0.070, -0.066, 0.052), (0.290, 0.060, -0.068, 0.040)],
               [(0.275, -0.004, -0.067, 0.032), (0.430, -0.030, -0.066, 0.022)], (0.610, -0.022),
               [(0.260, 0.060, 0.006, 0.028), (0.430, 0.064, 0.026, 0.022)], (0.605, -0.002), (144, 131), {"out": (2, 212), "in": (72, 212)}, 14)
MALE = Build("great_claw", "his", (0.840, 0.470, -0.010), (0.925, 0.455, -0.215), (-0.66, -0.30, -0.69), 1.0, (0.0, 0.34, 0.70, 0.92),
             [(-0.030, 0.050, -0.050, 0.046), (0.200, 0.128, -0.118, 0.096), (0.470, 0.108, -0.122, 0.074)],
             [(0.445, -0.006, -0.120, 0.056), (0.690, -0.050, -0.116, 0.038)], (0.980, -0.040),
             [(0.425, 0.107, 0.012, 0.050), (0.690, 0.108, 0.044, 0.038)], (0.970, -0.004), (144, 152), {"out": (2, 180), "in": (108, 180)}, 24)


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
    skin(far_hand, [diamond(*p) for p in (b_.palm[0], (0.15, 0.072, -0.069, 0.058), (0.30, -0.006, -0.068, 0.036))] + [[(*b_.fixed_tip, 0)] * 4], far=True)
    for thick in (0.030, -0.030):
        space, uvs, name = add_hand_face(claw, [(0.17, 0.070, 0), (*b_.moving_tip, 0), (0.30, 0.012, thick)])
        far_finger.add(space, uvs, outward=claw.out * claw.flip * np.sign(thick), island=name, mirrored=True)


SIDES = (("left", -1), ("right", 1))
BODY = place(0, 0.38, 0.52)     # what the body turns about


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
# Painting. `male` is a little stronger in colour, and has the narrow tail.

SHELL = [(112, 74, 50), (148, 102, 68), (180, 131, 90), (204, 159, 114), (221, 187, 145)]
PALE, WHITE, BELLY_COLOUR = (240, 217, 180), (244, 234, 212), (238, 220, 178)


def outline():
    """The edge of the right half as (x, z), without the spines."""
    return [(p[0], p[2]) for p in RIM.values()]


def line(x, z, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, z, points)[0])


# Warts of the shell: across, along, radius. The rows on the swellings after shells seen from above; both sides have them.
WARTS = [(0.0, 0.175, 0.012), (0.040, 0.215, 0.011), (0.0, 0.255, 0.013), (0.062, 0.290, 0.012), (0.0, 0.325, 0.014), (0.110, 0.300, 0.012), (0.048, 0.365, 0.012),
         (0.0, 0.400, 0.012), (0.098, 0.390, 0.011), (0.155, 0.260, 0.011), (0.200, 0.300, 0.012), (0.245, 0.330, 0.011), (0.0, 0.565, 0.013), (0.0, 0.625, 0.015),
         (0.045, 0.595, 0.011), (0.0, 0.690, 0.012), (0.205, 0.500, 0.015), (0.262, 0.470, 0.013), (0.250, 0.550, 0.017), (0.318, 0.520, 0.015), (0.205, 0.590, 0.014),
         (0.292, 0.610, 0.017), (0.368, 0.500, 0.012), (0.358, 0.585, 0.015), (0.238, 0.660, 0.015), (0.320, 0.690, 0.014), (0.410, 0.560, 0.012), (0.408, 0.660, 0.013),
         (0.262, 0.745, 0.012), (0.350, 0.760, 0.012), (0.182, 0.715, 0.012), (0.428, 0.735, 0.010), (0.200, 0.820, 0.010), (0.290, 0.835, 0.010), (0.085, 0.770, 0.010),
         (0.0, 0.850, 0.010), (0.110, 0.870, 0.009)]


def paint_top(attrs, male):
    """Tan to light orange-brown, with an H of dark furrows between the swellings, pale warts and a pale, spiny edge."""
    x, z = attrs[..., 0], attrs[..., 2]
    side = np.abs(x)
    wobble = 0.026 * (noise(side * 20 + 3, z * 20, 5) - 0.5)
    cloud = 0.50 * noise(x * 7 + 20, z * 7 + 9, 11) + 0.30 * noise(x * 15 + 40, z * 15, 12) + 0.20 * noise(x * 32 + 70, z * 32, 13)
    tone = 0.53 + 0.85 * (cloud - 0.5)
    swelling = np.maximum.reduce([step(0.17, 0.03, np.hypot(side - 0.275, z - 0.60)), step(0.14, 0.03, np.hypot(side * 0.8, z - 0.315)), 0.8 * step(0.08, 0.02, np.hypot(side, z - 0.62))])
    edge, _ = polyline_distance(side, z, outline())
    tone = tone + 0.15 * swelling - 0.07 * step(0.10, 0.04, edge)
    colour = ramp(tone, [0.10, 0.32, 0.52, 0.74, 0.95], SHELL)
    colour = mix(colour, colour * (1.05, 0.90, 0.78), 0.6 * step(0.45, 0.72, noise(x * 5 + 31, z * 5, 17)))        # some patches more orange
    colour = mix(colour, (176, 132, 128), 0.30 * step(0.58, 0.80, noise(x * 6 + 9, z * 6 + 4, 18)) * swelling)      # a hint of the sheen
    colour = mix(colour, (214, 178, 124), 0.42 * step(0.80, 0.93, z + wobble))                                     # yellower behind
    # the H: a furrow along the inner side of each gill chamber, joined between stomach and heart; and one in front of the gills
    for points, width, depth in (([(0.165, 0.395), (0.128, 0.450), (0.112, 0.500), (0.118, 0.570), (0.098, 0.640), (0.108, 0.715), (0.150, 0.800)], 0.042, 0.46),
                                 ([(0.115, 0.490), (0.060, 0.482), (0, 0.488)], 0.034, 0.36),
                                 ([(0.165, 0.395), (0.230, 0.395), (0.300, 0.385), (0.350, 0.380)], 0.036, 0.34),
                                 ([(0, 0.740), (0.060, 0.735), (0.108, 0.715)], 0.022, 0.34),
                                 ([(0.0, 0.050), (0.0, 0.140)], 0.020, 0.55), ([(0.100, 0.150), (0.090, 0.215), (0.120, 0.250)], 0.022, 0.34)):
        colour = mix(colour, (92, 54, 38), depth * line(side + wobble, z + wobble, points, width))
    # warts, each with a little shade behind it
    for px, pz, size in WARTS:
        strength = 0.42 + 0.40 * float(cell_random(int(pz * 1000), int(px * 1000), 7)) + 0.12 * (size > 0.0135)
        px = px + 0.010 * (cell_random(int(px * 1000), int(pz * 1000), 3) - 0.5) * np.sign(x) * (px > 0)  # not quite alike on both sides
        colour = mix(colour, (112, 66, 44), 0.24 * step(2.2 * size, 1.1 * size, np.hypot(side - px, z - pz - 0.006)))
        colour = mix(colour, PALE, strength * step(1.35 * size, 0.55 * size, np.hypot(side - px, z - pz)))
    grain = cell_random(np.floor(x * DENSITY + 200), np.floor(z * DENSITY), 37)
    colour = colour + ((grain > 0.86) * 13.0 - (grain < 0.14) * 7.0)[..., None]
    beads = 0.5 + 0.5 * cell_random(np.floor(side * 50), np.floor(z * 50), 41)
    colour = mix(colour, PALE, 0.62 * beads * step(0.018, 0.007, edge))
    for start, tip, end in spine_faces():  # pale spines, with a pale foot on the shell
        colour = mix(colour, PALE, 0.8 * step(0.040, 0.015, np.hypot(side - tip[0], z - tip[2])))
    colour = mix(colour, (232, 176, 122), 0.6 * step(0.050, 0.010, z))
    return colour * ((1.0, 0.93, 0.86) if male else 1.0)


def paint_below(attrs, male):
    """Yellowish white, with the furrows of the breastplate; on it the tail, a round lid in females and a narrow one in males."""
    x, y, z = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    colour = mix(np.full((*x.shape, 3), BELLY_COLOUR), (222, 196, 146), noise(x * 12, z * 12, 51))
    flat = step(0.31, 0.28, y)
    for i, at in enumerate((0.300, 0.405, 0.510, 0.615, 0.720)):  # plates, one for each pair of limbs
        colour = mix(colour, (176, 144, 98), 0.6 * flat * line(x, z, [(0.05, at + 0.012), (0.27, at - 0.045 + 0.03 * i)], 0.013))
    if male:
        half = np.interp(z, (0.33, 0.37, 0.56, 0.70, 0.74, 0.86), (0.010, 0.036, 0.062, 0.110, 0.125, 0.105))
    else:
        half = 0.205 * np.sqrt(np.clip(1 - ((z - 0.60) / 0.285) ** 2, 0, 1))
    front = 0.33 if male else 0.315
    tail = (z > front) & (x < half) & (y < 0.31)
    colour = mix(colour, (246, 230, 194), 0.75 * tail)
    colour = mix(colour, (150, 112, 74), 0.75 * (z > front - 0.01) * (y < 0.31) * step(0.014, 0.005, np.abs(x - half)) * (half > 0))
    for at in (0.41, 0.48, 0.55, 0.62, 0.69, 0.76):
        colour = mix(colour, (186, 150, 106), 0.55 * tail * step(0.011, 0.004, np.abs(z - at - 0.10 * x)))
    wall = step(0.375, 0.440, y + 0.05 * (noise(x * 20, z * 20, 53) - 0.5))
    colour = mix(colour, mix(np.full((*x.shape, 3), (206, 148, 98.0)), (178, 118, 76), noise(x * 22, z * 22, 54)), 0.85 * wall)
    grain = cell_random(np.floor(x * DENSITY), np.floor(z * DENSITY), 55)
    colour = mix(colour, PALE, 0.5 * wall * (grain > 0.86))
    return colour * (1 + 0.05 * (grain - 0.5))[..., None]


def paint_front(attrs, male):
    """The face: the outer jaws like two doors, pale cheeks washed with orange, and the shadow under the snout."""
    x, y = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (232, 194, 140)), (212, 158, 106), noise(x * 16, y * 16, 61))
    doors = (x < 0.098) & (y < 0.412)
    colour = mix(colour, (242, 218, 172), 0.85 * doors)
    for points, width, depth in (([(0, 0.25), (0, 0.415)], 0.010, 0.8), ([(0.100, 0.25), (0.100, 0.400), (0.066, 0.418), (0, 0.418)], 0.012, 0.8),
                                 ([(0.064, 0.25), (0.066, 0.410)], 0.009, 0.5), ([(0.0, 0.355), (0.064, 0.365)], 0.009, 0.45),
                                 ([(0.112, 0.330), (0.18, 0.385), (0.27, 0.410)], 0.013, 0.5)):
        colour = mix(colour, (116, 72, 44), depth * line(x, y, points, width))
    colour = mix(colour, BELLY_COLOUR, 0.8 * step(0.320, 0.280, y))
    colour = mix(colour, (152, 92, 58), 0.85 * step(0.430, 0.475, y + 0.03 * (noise(x * 30, y * 30, 62) - 0.5)))
    colour = mix(colour, (232, 190, 140), 0.7 * step(0.022, 0.010, np.abs(x - 0.075)) * (y > 0.43) * (y < 0.49))
    return mix(colour, (54, 36, 30), 0.80 * step(0.062, 0.036, np.hypot(x - 0.152, y - 0.490)))  # the eye's socket


LEG_COLOURS = [(158, 94, 56), (184, 117, 70), (206, 144, 94), (238, 220, 180)]


def paint_limb(s, q, seed, joints, male, tip=None):
    """Orange-brown above, a white stripe along the side, yellowish white below. q: 0 at the upper edge, 1 at the lower."""
    colour = ramp(q + 0.16 * (noise(s * 9, q * 3, seed) - 0.5), [0.0, 0.20, 0.42, 0.70], LEG_COLOURS)
    cloud = noise(s * 13 + 5, q * 3, seed + 1)
    colour = mix(colour, (140, 78, 46), 0.42 * step(0.55, 0.80, cloud) * step(0.55, 0.35, q))
    colour = mix(colour, (222, 164, 108), 0.35 * step(0.35, 0.18, cloud) * step(0.55, 0.35, q))
    colour = mix(colour, (214, 160, 108), 0.5 * step(0.07, 0.03, np.abs(q - 0.56)))
    colour = mix(colour, WHITE, 0.92 * step(0.095, 0.055, np.abs(q - 0.41 - 0.02 * noise(s * 11, 0, seed + 2))))
    if male:
        colour = colour * (1.0, 0.94, 0.87)
    thorns = cell_random(np.floor(s * 50), np.floor(q * 18), seed + 3) > 0.90  # scattered over the upper side
    colour = mix(colour, PALE, 0.28 * thorns * step(0.32, 0.26, q))
    for at, width, strength in joints:
        colour = mix(colour, (238, 204, 156), strength * step(width, 0.35 * width, np.abs(s - at)))
    if tip is not None:
        colour = mix(colour, (222, 148, 74), 0.75 * step(tip - 0.44, tip - 0.26, s))
        colour = mix(colour, (240, 206, 140), 0.65 * step(tip - 0.28, tip - 0.12, s))
        colour = mix(colour, (112, 70, 44), 0.8 * step(tip - 0.07, tip - 0.02, s))
    return colour


def paint_arm(attrs, male):
    s, q = attrs[..., 0], attrs[..., 1]
    end, elbow = (MALE if male else FEMALE).spots[3], (MALE if male else FEMALE).spots[1:3]
    colour = paint_limb(s, q, 91, ((elbow[0] + 0.3 * (elbow[1] - elbow[0]), 0.035, 0.6), (end, 0.035, 0.6)), male)
    grain = cell_random(np.floor(s * 100), np.floor(q * (24 if male else 14)), 93)
    return mix(colour, PALE, 0.42 * (grain > 0.91) * step(0.36, 0.28, q))


def paint_hand(attrs, outer, build, male):
    """Orange-brown above with rows of pale thorns, whitish below and inside; the fingers whitish with a flush of orange."""
    a, b, moving = attrs[..., 0], attrs[..., 1], attrs[..., 3] > 0.5
    size = build.length
    at, top, low, _ = np.transpose(build.palm)
    top, low = np.interp(a, at, top), np.interp(a, at, low)
    height = step(0.0, 1.0, (b - low) / (top - low))
    cloud = noise(a * 12, b * 12, 71 if outer else 72)
    back = ramp(cloud, [0.2, 0.5, 0.8], [(170, 94, 50), (196, 118, 66), (216, 146, 90)])
    front = mix(np.full((*a.shape, 3), (246, 232, 198)), (234, 206, 158), cloud)
    share = height + 0.30 * (cloud - 0.5)
    colour = mix(front, back, step(0.26, 0.48, share) if outer else step(0.62, 0.86, share))
    if male:
        colour = colour * (1.0, 0.95, 0.89)
    # thorns in rows, along the upper edge and the middle of the palm
    for row in ((0.93, 0.62, 0.38) if outer else (0.93,)):
        near = step(0.10, 0.04, np.abs(height - row) * (top - low) / 0.14)
        colour = mix(colour, PALE, 0.55 * near * (np.floor(a * 33 + 9 * row) % 3 == 0) * (a < 0.95 * at[2]))
    knuckle = build.palm[2][0]
    white = step(knuckle - 0.20 * size, knuckle + 0.03 * size, a + 0.05 * size * (cloud - 0.5))
    colour = mix(colour, (248, 236, 212), 0.90 * white)
    flush = step(0.5, 1.0, (a - knuckle) / (size - knuckle)) * step(1.0, 0.93, a / size)
    colour = mix(colour, (232, 146, 104), 0.45 * flush)
    # the gap between the fingers, with blunt teeth along both edges
    points = build.moving if moving.any() else build.fixed
    cut = np.interp(a, (build.fixed[0][0], build.fixed[1][0], size), (build.fixed[0][1], build.fixed[1][1], build.fixed_tip[1]))
    over = np.interp(a, (points[0][0], points[1][0], build.moving_tip[0]), (build.moving[0][2], build.moving[1][2], build.moving_tip[1]))
    near = np.where(moving, np.abs(b - over), np.abs(b - cut)) * (a > knuckle)
    near = np.where(a > knuckle, near, 1)
    colour = mix(colour, (196, 142, 102), 0.45 * step(0.016, 0.008, near) * (np.floor(a * 50) % 2 == 0))
    colour = mix(colour, (242, 208, 162), 0.6 * step(0.040, 0.01, a))
    grain = cell_random(np.floor(a * DENSITY + 9), np.floor(b * DENSITY + 99), 77)
    return colour + ((grain > 0.84) * 9.0)[..., None]


UPPER_JOINTS, LOWER_JOINTS = ((1.24, 0.045, 0.7), (0.0, 0.07, 0.7)), ((0.0, 0.05, 0.6), (0.38, 0.035, 0.7), (0.92, 0.035, 0.7))


def painters(male):
    result = {"top": paint_top, "below": paint_below, "front": paint_front}
    for variant in (0, 1):
        result[f"upper_{variant}"] = lambda m, own, v=variant: paint_limb(m[..., 0], m[..., 1], 101 + 10 * v, UPPER_JOINTS, own)
        result[f"lower_{variant}"] = lambda m, own, v=variant: paint_limb(m[..., 0], m[..., 1], 121 + 10 * v, LOWER_JOINTS, own, LOWER_SPOTS[-1])
    result = {name: lambda m, f=f: f(m, male) for name, f in result.items()}
    for build_, own in ((FEMALE, False), (MALE, True)):
        result[f"{build_.look}_arm"] = lambda m, own=own: paint_arm(m, own)
        for look in ("out", "in"):
            result[f"{build_.look}_hand_{look}"] = lambda m, look=look, b=build_, own=own: paint_hand(m, look == "out", b, own)
    return result


def every_face(model):
    return model.faces() + [face for mesh in model.male.values() for face in mesh.faces]


def paint(model, male):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"eye": ramp(np.linspace(0, 1, 9), [0, 0.35, 0.8, 1], [(118, 112, 94), (84, 78, 64), (52, 46, 39), (124, 84, 56)]),
             "stalk": ramp(np.linspace(0, 1, 6), [0, 1], [(206, 140, 88), (168, 104, 64)]),
             "feeler": ramp(np.linspace(0, 1, 16), [0, 1], [(206, 132, 78), (232, 184, 130)])}
    for name, rows in fills.items():
        x, y, w, h = PATCHES[name]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = rows[:, None], True
    x, y, w, h = PATCHES["eye"]
    colour[y + 4, x + 4:x + 8] = (138, 134, 120)  # a glint, so that the eye does not look like a hole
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
FOLDED = {1: (-30, 38, -84), 2: (-6, 42, -48), 3: (22, 40, 68), 4: (50, 34, 108)}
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
            first, second = aim(claw, (0.80, 0.30 + 0.03 * wave, -0.52), (0.62, 0.62 + 0.05 * wave, -0.48), (-0.58, 0.80, 0.14))
            pose.arms[claw.name] = first, second, 24 + 4 * wave
        for name, side in SIDES:
            pose.feet[f"leg_{name}_1"] = (side * -0.04, 0, -0.05)
            pose.feet[f"leg_{name}_4"] = (side * 0.06, 0, -0.04)
        return pose
    clips["threat"] = make_clip(2.8, 32, threat)

    def flop(phase):
        pose = Pose()
        pose.shift = np.array([0.006 * sine(phase), -0.225 + 0.004 * sine(phase, 2), 0])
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
