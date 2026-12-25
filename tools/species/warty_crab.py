"""Warty crab, or yellow crab (Eriphia verrucosa): model, texture and animations.

    python tools/species/warty_crab.py            writes the three asset files
    python tools/species/warty_crab.py --layout   writes a texture that shows the layout instead

An adult with a carapace 7 cm wide at real size, 16 units to the block, so 1.12 units. It stands on the ground,
y = 0, with its claws folded in front of the shell. The right claw is the crusher, larger and smooth; the left one is
slimmer and set with rows of dark warts.

Built like the edible crab: all measures below are shares of the width of the carapace, x to the side, y up, and z from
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

NAME = "warty_crab"
WIDTH, HEIGHT = 256, 256
SIZE = 1.12                 # width of the carapace in units
MIDDLE = 0.385              # where the middle of the shell lies, behind its front edge
DENSITY = 140               # texels to the width of the carapace


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, z):
    return SIZE * np.array([x, y, z - MIDDLE])


# ---------------------------------------------------------------------------------------------
# Body. Points of the right half; the left mirrors them.

# A deep, thick shell: broadest in its front third, then drawing in along almost straight sides to a narrow hind edge.
RIM = {"notch": (0, 0.398, 0.036), "lobe": (0.080, 0.402, 0.016), "socket_in": (0.182, 0.412, 0.034), "socket": (0.242, 0.422, 0.064),
       "socket_out": (0.312, 0.408, 0.060), "edge_1": (0.392, 0.394, 0.122), "edge_2": (0.454, 0.382, 0.207), "widest": (0.477, 0.372, 0.310),
       "edge_4": (0.461, 0.358, 0.430), "side": (0.355, 0.340, 0.610), "corner": (0.225, 0.325, 0.738), "back": (0, 0.320, 0.770)}
DOME = {"m0": (0, 0.474, 0.092), "m1": (0.155, 0.484, 0.092), "m2": (0.290, 0.482, 0.150), "m3": (0.385, 0.466, 0.250), "m4": (0.396, 0.452, 0.390),
        "m5": (0.305, 0.436, 0.560), "m6": (0.180, 0.402, 0.680), "m7": (0, 0.400, 0.695),
        "a0": (0, 0.528, 0.200), "a1": (0.155, 0.532, 0.215), "a2": (0.255, 0.522, 0.350), "a3": (0.140, 0.500, 0.535), "a4": (0, 0.500, 0.550), "c": (0, 0.556, 0.360)}
RIM_TO_DOME = ["m0", "m1", "m1", "m1", "m2", "m2", "m3", "m3", "m4", "m5", "m6", "m7"]
CROWN = ["m0 m1 a1 a0", "m1 m2 a1", "m2 m3 a2 a1", "m3 m4 a2", "m4 m5 a3 a2", "m5 m6 a3", "m6 m7 a4 a3", "a0 a1 a2 c", "c a2 a3 a4"]

# Below: a wall that draws in from the rim, and the breastplate with the tail folded under it.
BELOW = {"u0": (0, 0.268, 0.088), "u1": (0.215, 0.274, 0.112), "u2": (0.325, 0.278, 0.165), "u3": (0.375, 0.262, 0.340), "u4": (0.300, 0.236, 0.550),
         "u5": (0.170, 0.215, 0.680), "u6": (0, 0.210, 0.700),
         "v0": (0, 0.124, 0.140), "v1": (0.125, 0.120, 0.150), "v2": (0.210, 0.106, 0.270), "v3": (0.212, 0.102, 0.440), "v4": (0.130, 0.106, 0.630),
         "v5": (0, 0.108, 0.650), "w": (0, 0.092, 0.400)}
RIM_TO_BELOW = ["u0", "u0", "u1", "u1", "u1", "u2", "u2", "u3", "u3", "u4", "u5", "u6"]
BELLY = ["u0 u1 v1 v0", "u1 u2 v2 v1", "u2 u3 v3 v2", "u3 u4 v3", "u4 u5 v4 v3", "u5 u6 v5 v4", "v0 v1 v2 w", "w v2 v3", "w v3 v4 v5"]
FACING = {"u0 u1 v1 v0", "u1 u2 v2 v1"}  # drawn on the texture as seen from the front, like the walls of the face
FRONT_WALLS = 6

# Where the edge behind the socket carries its teeth: root before, tip, root behind. The seven grow smaller backwards.
TOOTH_EDGE = np.array([RIM[n] for n in ("socket_out", "edge_1", "edge_2", "widest", "edge_4")])
TEETH = [(0.00, 0.16, 0.050), (0.17, 0.32, 0.050), (0.33, 0.47, 0.046), (0.48, 0.61, 0.042), (0.62, 0.74, 0.036), (0.75, 0.85, 0.028), (0.87, 0.95, 0.020)]

TOP_CORNER, BELOW_CORNER, FRONT_CORNER = (75, 5), (150, 3), (3, 118)
CENTRE = np.array([0, 0.30, 0.37])

# The same from afar.
FAR_RIM = [(0, 0.400, 0.010), (0.240, 0.408, 0.030), (0.430, 0.390, 0.130), (0.498, 0.372, 0.300), (0.355, 0.340, 0.610), (0.170, 0.322, 0.755), (0, 0.320, 0.770)]
FAR_DOME = [(0, 0.532, 0.190), (0.265, 0.512, 0.240), (0.240, 0.484, 0.510), (0, 0.496, 0.560)]


def along_edge(share):
    """A point of the toothed edge, 0 at the socket and 1 where the teeth end, and the direction that leads away from the shell."""
    steps = np.linalg.norm(np.diff(TOOTH_EDGE, axis=0), axis=1)
    at = share * steps.sum()
    i = int(min(np.searchsorted(np.cumsum(steps), at), len(steps) - 1))
    way = TOOTH_EDGE[i + 1] - TOOTH_EDGE[i]
    return TOOTH_EDGE[i] + way * (at - steps[:i].sum()) / steps[i], unit((way[2], 0, -way[0]))


def teeth():
    """Each as three points; the tips lean forwards."""
    result = []
    for start, end, reach in TEETH:
        (a, out), (b, _) = along_edge(start), along_edge(end)
        tip = a + 0.40 * (b - a) + reach * unit(out + (0, 0, -0.45)) + (0, 0.004, 0)
        tip[0] = min(tip[0], 0.5)
        result.append([a, tip, b])
    return result


def body_uv(island, point):
    x, y, z = point
    if island == "top":
        return TOP_CORNER[0] + x * DENSITY, TOP_CORNER[1] + z * DENSITY
    if island == "below":
        return BELOW_CORNER[0] + abs(x) * DENSITY, BELOW_CORNER[1] + z * DENSITY
    return FRONT_CORNER[0] + abs(x) * DENSITY, FRONT_CORNER[1] + (0.43 - y) * DENSITY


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
        add_plate(mesh, "front" if i < FRONT_WALLS else "below", [rim[i], rim[i + 1], BELOW[RIM_TO_BELOW[i + 1]], BELOW[RIM_TO_BELOW[i]]])
    for names in CROWN:
        add_plate(mesh, "top", [DOME[n] for n in names.split()], outward=(0, 1, 0))
    for names in BELLY:
        add_plate(mesh, "front" if names in FACING else "below", [BELOW[n] for n in names.split()])
    for tooth in teeth():
        add_plate(mesh, "top", tooth, outward=(0, 1, 0))
    for side in (1, -1):
        # the spines of the forehead, cut out of a sheet before each of its two lobes, and the feelers under it
        points = [np.array(p) * (side, 1, 1) for p in ((0.004, 0.404, 0.040), (0.190, 0.418, 0.032), (0.186, 0.412, -0.012), (0.010, 0.392, -0.010))]
        mesh.add([place(*p) for p in points], patch("spines", [(0, 1), (1, 1), (1, 0), (0, 0)]), outward=(0, 1, 0), island="spines", mirrored=True)
        foot = np.array([0.120, 0.375, 0.020])
        points = [foot, foot + (0.012, 0.002, 0), foot + (0.030, 0.030, -0.120)]
        mesh.add([place(*(p * (side, 1, 1))) for p in points], patch("feeler", [(0, 0), (1, 0), (0.5, 1)]), outward=(0, 1, 0.4), island="feeler", mirrored=True)


def add_far_body(mesh):
    inner = (0, 1, 1, 1, 2, 3, 3)
    for i in range(len(FAR_RIM) - 1):
        add_plate(mesh, "top", [FAR_RIM[i], FAR_RIM[i + 1], FAR_DOME[inner[i + 1]], FAR_DOME[inner[i]]], far=True, outward=(0, 1, 0))
    add_plate(mesh, "top", FAR_DOME, far=True, outward=(0, 1, 0))
    below = [BELOW[n] for n in ("v0", "v2", "v4", "v5")]
    add_plate(mesh, "front", [FAR_RIM[0], FAR_RIM[2], below[1], below[0]], far=True)
    add_plate(mesh, "below", [FAR_RIM[2], FAR_RIM[3], below[1]], far=True)
    add_plate(mesh, "below", [FAR_RIM[3], FAR_RIM[4], below[2], below[1]], far=True)
    add_plate(mesh, "below", [FAR_RIM[4], FAR_RIM[6], below[3], below[2]], far=True)
    add_plate(mesh, "below", below, far=True)


# corner and size
PATCHES = {"eye": (232, 4, 16, 16), "feeler": (228, 24, 3, 16), "spines": (228, 44, 26, 8), "hair": (105, 230, 62, 20), "tuft": (171, 230, 54, 12)}


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


EYE_ROOT, EYE_TIP = np.array([0.240, 0.396, 0.076]), np.array([0.253, 0.478, 0.026])


def add_eye(mesh, side, far=False):
    """A red-brown eye on a short, thick, pale yellow stalk that stands in a deep socket."""
    foot, tip = place(*(EYE_ROOT * (side, 1, 1))), place(*(EYE_TIP * (side, 1, 1)))
    along = unit(tip - foot)
    a = unit(np.cross(along, (0, 0, 1)))
    b = np.cross(along, a)
    turns = np.radians([45, 135, 225, 315])

    def ring(share, radius):
        return [foot + share * (tip - foot) + SIZE * radius * (np.cos(t) * a + np.sin(t) * b) for t in turns]
    low, high = ring(0, 0.026), ring(0.58, 0.034)
    middle = (foot + tip) / 2
    if far:
        front = foot - (0, 0, 0.040 * SIZE)
        for way in (-1, 1):  # the front half, somewhat larger than the eye
            mesh.add([front, foot + (way * 0.044 * SIZE, 0, 0), tip], patch("eye", [(0.5, 0.75), (0 if way < 0 else 1, 0.75), (0.5, 0)]), outward=(way, 0.5, -1), island="eye", mirrored=True)
        return
    for i in range(4):
        j = (i + 1) % 4
        mesh.add([low[i], low[j], high[j], high[i]], patch("eye", [(0, 1), (1, 1), (1, 0.5), (0, 0.5)]), inside=middle, island="eye", mirrored=True)
        mesh.add([high[i], high[j], tip], patch("eye", [(0, 0.5), (1, 0.5), (0.5, 0)]), inside=middle, island="eye", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Limbs. A piece has four edges: one above, one below, and one on either side.

def section(point, along, up, high, wide):
    up = unit(up - along * np.dot(up, along))
    side = np.cross(along, up)
    return np.array([point + high * up, point + wide * side, point - high * up, point - wide * side])


def add_tube(mesh, island, rings, spots, corner, breadth, first, far=False, inner=None, low=1):
    """Skin over rings of four corners. `spots` says how far along the limb each ring lies on the texture; across,
    the picture runs from the upper edge to the lower one, the same on both sides unless `inner` names an island and
    a corner of its own for the side that looks forwards, to the mouth.
    From afar it reaches down to the share `low` of the picture."""
    for i in range(len(rings) - 1):
        middle = (rings[i].mean(axis=0) + rings[i + 1].mean(axis=0)) / 2
        for k in (range(4) if not far else (0, 1)):
            across = [(0, 0.5), (0.5, 1), (1, 0.5), (0.5, 0)][k]
            m = (k + 1) % 4
            name, (x, y) = (island, corner) if inner is None or k < (1 if far else 2) else inner
            if far:  # two sheets, each from the upper edge to the lower
                k, m, across = (0, 1, (0, low)) if k == 0 else (0, 3, (0, low))
            ends = [(i, k, across[0]), (i + 1, k, across[0]), (i + 1, m, across[1]), (i, m, across[1])]
            mesh.add([rings[r][c] for r, c, _ in ends], [(x + spots[r] * DENSITY, y + q * breadth) for r, _, q in ends], inside=middle,
                     island=name, attrs=[(spots[r], q) for r, _, q in ends], mirrored=bool(not first or (k > 1 and inner is None) or far))


#        hip              heading of the thigh and of the shin, size, height of the knee
LEGS = {1: ((0.285, 0.190, 0.300), -14, -34, 0.96, 0.345),
        2: ((0.280, 0.185, 0.405), 2, -4, 1.03, 0.355),
        3: ((0.245, 0.180, 0.505), 22, 24, 1.00, 0.345),
        4: ((0.180, 0.175, 0.595), 46, 60, 0.88, 0.310)}
THIGH, SHIN = 0.36, 0.42
UPPER_CORNER, LOWER_CORNER, LEG_BREADTH = (105, 208), (160, 208), 18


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
        s = SIZE * self.size * (1 if self.number < 4 else 1.08)
        up = np.array([0, 1.0, 0])
        a, b = unit(self.knee - self.hip), unit(self.foot - self.knee)
        out = np.cross(self.hinge, b)
        out = out if out[1] > 0 else -out     # the side of the bow
        upper = [section(self.hip + share * (self.knee - self.hip), a, up, s * h, s * w) for share, h, w in ((-0.04, 0.044, 0.038), (0.42, 0.064, 0.046), (0.975, 0.054, 0.042))]
        lower = [section(self.knee - 0.032 * s * a, a, up, 0.050 * s, 0.038 * s), section(self.knee + 0.030 * s * b, unit(a + 2 * b), out, 0.059 * s, 0.047 * s),
                 section(self.knee + self.shin * 0.58 * b + 0.036 * s * out, b, out, 0.046 * s, 0.035 * s)]
        tip = np.repeat([self.foot], 4, axis=0)
        return upper, lower + [tip]


UPPER_SPOTS, LOWER_SPOTS = (0.01, 0.15, 0.36), (0.0, 0.045, 0.245, 0.42)


def add_leg(model, leg):
    first = leg.side > 0 and leg.number == 2
    upper, lower = leg.rings()
    thigh = model.bone(leg.name, "body", leg.hip)
    shin = model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    add_tube(thigh, "upper", upper, UPPER_SPOTS, UPPER_CORNER, LEG_BREADTH, first)
    add_tube(shin, "lower", lower, LOWER_SPOTS, LOWER_CORNER, LEG_BREADTH, first)
    # the bristles: a sheet through the shin that stands out above and below it, and a comb along the upper edge of the thigh
    beyond = 0.030 * SIZE * leg.size
    near, end = lower[1][[0, 2]], lower[2][[0, 2]]
    end = end + 0.38 * (leg.foot - end)
    corners = [near[0] + beyond * unit(near[0] - near[1]), end[0] + beyond * unit(end[0] - end[1]),
               end[1] - beyond * unit(end[0] - end[1]), near[1] - beyond * unit(near[0] - near[1])]
    shin.add(corners, patch("hair", [(0, 0), (1, 0), (1, 1), (0, 1)]), outward=(0, 0, -1), island="hair", mirrored=True)
    near, end = upper[1], upper[2]
    lift = [beyond * 1.1 * unit(r[0] - r[2]) for r in (near, end)]
    thigh.add([near[0] + lift[0], end[0] + lift[1], end[0] - 0.4 * lift[1], near[0] - 0.4 * lift[0]], patch("tuft", [(0, 0), (1, 0), (1, 1), (0, 1)]),
              outward=(0, 0, -1), island="tuft", mirrored=True)
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()

    def roof(ring_):  # as wide as the leg looks: both sheets hang from the upper edge, a little below the middle
        drop = 0.5 * (ring_[2] - ring_.mean(axis=0))
        return np.array([ring_[0], ring_[1] + drop, ring_[2], ring_[3] + drop])
    add_tube(thigh, "upper", [roof(upper[1] + 0.9 * (upper[0].mean(axis=0) - upper[1].mean(axis=0))), roof(upper[2] + 0.05 * (upper[2] - upper[1]))], (0.01, 0.36), UPPER_CORNER, LEG_BREADTH, False, far=True, low=0.65)
    add_tube(shin, "lower", [roof(lower[0]), roof(lower[2]), lower[3]], (0.045, 0.245, 0.42), LOWER_CORNER, LEG_BREADTH, False, far=True, low=0.65)


# A claw: arm and wrist are one piece, the hand with its fixed finger another, the movable finger the third.
ARM_CORNER, ARM_BREADTH, ARM_IN_CORNER = (103, 118), 42, (103, 162)
HAND_PATCH = {("right", "hand_out"): (3, 171, 48), ("right", "hand_in"): (3, 222, 32), ("left", "hand_out"): (173, 118, 46), ("left", "hand_in"): (173, 167, 36)}  # corner and rows


class Shape:
    """The measures of a claw. Sections of the palm: along, upper and lower edge, half thickness; the same for the fingers."""

    def __init__(self, palm, fixed, fixed_tip, moving, moving_tip, pivot, elbow, wrist, along, arm):
        self.palm, self.fixed, self.fixed_tip, self.moving, self.moving_tip, self.pivot = palm, fixed, fixed_tip, moving, moving_tip, pivot
        self.shoulder, self.elbow, self.wrist, self.along, self.arm = (0.245, 0.215, 0.215), elbow, wrist, unit(along), arm
        # The texture unrolls the thickest section of the palm: heights, and how far round the half girth each lies from the top.
        _, top, low, thick = palm[2]
        mid, half = (top + low) / 2, (top - low) / 2
        slope = np.hypot(0.58 * half, thick)
        self.girth = 2 * slope + 0.84 * half
        self.heights, self.shares = (low, mid - 0.42 * half, mid + 0.42 * half, top), (1, 1 - slope / self.girth, slope / self.girth, 0)

    def round(self, b):
        """How far round the hand a height lies: 0 at the upper edge, 1 at the lower."""
        return np.interp(b, self.heights, self.shares)


SHAPES = {
    "right": Shape(palm=[(-0.030, 0.066, -0.062, 0.070), (0.090, 0.142, -0.116, 0.136), (0.260, 0.152, -0.138, 0.150), (0.385, 0.114, -0.136, 0.102)],
                   fixed=[(0.365, 0.002, -0.135, 0.088), (0.520, -0.044, -0.116, 0.060)], fixed_tip=(0.665, -0.028),
                   moving=[(0.335, 0.124, 0.008, 0.082), (0.505, 0.122, 0.024, 0.064)], moving_tip=(0.672, -0.022), pivot=(0.365, 0.062),
                   elbow=(0.515, 0.272, 0.115), wrist=(0.590, 0.266, -0.040), along=(-0.80, -0.17, -0.34), arm=1.14),
    "left": Shape(palm=[(-0.026, 0.050, -0.048, 0.050), (0.090, 0.104, -0.080, 0.086), (0.225, 0.112, -0.096, 0.092), (0.315, 0.086, -0.096, 0.062)],
                  fixed=[(0.300, 0.002, -0.095, 0.054), (0.425, -0.030, -0.080, 0.037)], fixed_tip=(0.545, -0.022),
                  moving=[(0.275, 0.092, 0.008, 0.050), (0.410, 0.086, 0.022, 0.042)], moving_tip=(0.552, -0.016), pivot=(0.298, 0.050),
                  elbow=(0.490, 0.252, 0.130), wrist=(0.545, 0.240, 0.000), along=(-0.76, -0.17, -0.36), arm=0.92)}
HAND_UP = (0, 1, -0.30)


class Claw:
    def __init__(self, side):
        self.side = side
        self.which = "right" if side > 0 else "left"
        self.shape = SHAPES[self.which]
        self.flip = np.array([side, 1, 1])
        self.shoulder, self.elbow, self.wrist = (place(*p) for p in (self.shape.shoulder, self.shape.elbow, self.shape.wrist))
        self.along = self.shape.along
        self.up = unit(np.array(HAND_UP) - self.along * np.dot(HAND_UP, self.along))
        self.out = np.cross(self.up, self.along)  # away from the mouth
        if self.out[2] > 0:
            self.out = -self.out
        self.name = f"claw_{self.which}"

    def at(self, a, b, c):
        """A point of the hand: along it, up, and towards its outer face."""
        return (self.wrist + SIZE * (a * self.along + b * self.up + c * self.out)) * self.flip

    def axes(self):
        """Along the hand and towards the movable finger, in the space of the model."""
        return self.along * self.flip, self.up * self.flip

    def reach(self):
        return (self.wrist - self.shoulder) * self.flip

    def uv(self, island, a, b):
        x, y, rows = HAND_PATCH[self.which, island]
        return x + (a + 0.030) * DENSITY, y + self.shape.round(b) * rows


def hexagon(at, top, low, thick):
    mid, half = (top + low) / 2, (top - low) / 2
    return [(at, top, 0), (at, mid + 0.42 * half, thick), (at, mid - 0.42 * half, thick), (at, low, 0), (at, mid - 0.42 * half, -thick), (at, mid + 0.42 * half, -thick)]


def diamond(at, top, low, thick):
    mid = (top + low) / 2
    return [(at, top, 0), (at, mid, thick), (at, low, 0), (at, mid, -thick)]


def add_claw(model, claw):
    first, shape = claw.side > 0, claw.shape
    arm = model.bone(claw.name, "body", claw.shoulder * claw.flip)
    hand = model.bone(f"{claw.name}_hand", claw.name, claw.wrist * claw.flip)
    finger = model.bone(f"{claw.name}_finger", f"{claw.name}_hand", claw.at(*shape.pivot, 0))
    s = SIZE * shape.arm
    a, b = unit(claw.elbow - claw.shoulder), unit(claw.wrist - claw.elbow)
    up = np.array([0, 1.0, 0])
    knee = unit(a + b)
    rings = [section(claw.shoulder, a, up, 0.066 * s, 0.056 * s), section(claw.elbow - 0.085 * s * a, a, up, 0.092 * s, 0.070 * s),
             section(claw.elbow + 0.050 * s * knee, knee, up, 0.134 * s, 0.112 * s), section(claw.wrist + 0.012 * s * b, b, up, 0.086 * s, 0.078 * s)]
    rings = [r * claw.flip for r in rings]
    spots = (0.0, 0.17, 0.32, 0.48)
    add_tube(arm, "arm", rings, spots, ARM_CORNER, ARM_BREADTH, first, inner=("arm_in", ARM_IN_CORNER))
    # closes the wrist, which shows beside the narrower root of the hand
    arm.add(rings[-1], [(ARM_CORNER[0] + u * DENSITY, ARM_CORNER[1] + v * ARM_BREADTH) for u, v in ((0.36, 0.25), (0.39, 0.40), (0.36, 0.55), (0.33, 0.40))],
            outward=(claw.wrist - claw.elbow) * claw.flip, island="arm", mirrored=True)

    def skin(mesh, rings_, far=False, inner=False):
        for r0, r1 in zip(rings_, rings_[1:]):
            middle = claw.at(*((np.mean(r0, axis=0) + np.mean(r1, axis=0)) / 2))
            for i in range(len(r0)):
                j = (i + 1) % len(r0)
                points = [r0[i], r1[i], r1[j], r0[j]]
                island = "hand_out" if np.mean(points, axis=0)[2] > 0 else "hand_in"
                mesh.add([claw.at(*p) for p in points], [claw.uv(island, p[0], p[1]) for p in points], inside=middle, island=f"{island}_{claw.which}",
                         attrs=[(*p, float(inner)) for p in points], mirrored=far)

    palm = [hexagon(*p) for p in shape.palm]
    skin(hand, palm)
    for half, island in (((0, 1, 2, 3), "hand_out"), ((3, 4, 5, 0), "hand_in")):
        points = [palm[-1][i] for i in half]
        hand.add([claw.at(*p) for p in points], [np.subtract(claw.uv(island, p[0], p[1]), (3, 0)) for p in points], outward=claw.along * claw.flip,
                 island=f"{island}_{claw.which}", mirrored=True)
    skin(hand, [diamond(*p) for p in shape.fixed] + [[(*shape.fixed_tip, 0)] * 4])
    skin(finger, [diamond(*p) for p in shape.moving] + [[(*shape.moving_tip, 0)] * 4], inner=True)

    # from afar
    far_arm = model.far[claw.name] = Mesh()
    add_tube(far_arm, "arm", [rings[0], rings[2], rings[3]], (0.0, 0.32, 0.48), ARM_CORNER, ARM_BREADTH, False, far=True, inner=("arm_in", ARM_IN_CORNER), low=0.55)
    far_hand = model.far[f"{claw.name}_hand"] = Mesh()
    end, wide = shape.palm[-1], shape.palm[2]
    skin(far_hand, [diamond(*p) for p in (shape.palm[0], (0.7 * wide[0], wide[1], wide[2], wide[3]), (end[0], 0.0, end[2], 0.8 * end[3]))] + [[(*shape.fixed_tip, 0)] * 4], far=True)
    far_finger = model.far[f"{claw.name}_finger"] = Mesh()
    for thick in (0.6, -0.6):
        a0, high, low, wide = shape.moving[0]
        points = [(0.72 * a0, high + 0.015, 0), (*shape.moving_tip, 0), (a0, low, wide * thick)]
        island = "hand_out" if thick > 0 else "hand_in"
        far_finger.add([claw.at(*p) for p in points], [claw.uv(island, u, v) for u, v in ((a0, high), shape.moving_tip, (a0 + 0.09, high - 0.035))],  # clear of its teeth
                       outward=claw.out * claw.flip * np.sign(thick), island=f"{island}_{claw.which}", mirrored=True)


SIDES = (("left", -1), ("right", 1))
BODY = place(0, 0.26, 0.385)     # what the body turns about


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

DARK = (40, 30, 29)
SHELL = [(46, 33, 31), (64, 45, 36), (84, 60, 42), (104, 76, 49), (126, 95, 58)]
GOLD = (198, 160, 92)
CREAM = (226, 206, 160)
ORANGE = (202, 116, 52)
HAIR = (186, 146, 82)


def grid(*places, seed):
    """One random number for each texel."""
    return cell_random(*(np.floor(p * DENSITY) for p in places), seed)


def line(x, z, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, z, points)[0])


def net(x, z, seed, size=0.030, width=0.10):
    """Fine winding lines and specks, as the pale colour runs over shell and claws: 0 to 1."""
    wave = noise(x / size, z / size, seed) + 0.5 * (noise(x / size * 2.1 + 9, z / size * 2.1, seed + 1) - 0.5)
    return step(width, 0.35 * width, np.abs(wave - 0.5))


def dots(x, z, spacing, radius, seed, loose=0.30):
    """Round grains in uneven rows: the distance to the nearest one's middle against its radius, 1 in the middle to 0 outside,
    and a random number for each grain."""
    best, which = np.zeros(np.shape(x)), np.zeros(np.shape(x))
    row0 = np.floor(z / spacing)
    for dr in (-1, 0, 1):
        row = row0 + dr
        shift = 0.5 * (row % 2)
        col0 = np.floor(x / spacing - shift)
        for dc in (-1, 0, 1):
            col = col0 + dc
            px = (col + 0.5 + shift + loose * (cell_random(col, row, seed) - 0.5)) * spacing
            pz = (row + 0.5 + loose * (cell_random(col, row, seed + 1) - 0.5)) * spacing
            near = step(radius * 1.25, radius * 0.75, np.hypot(x - px, z - pz))
            which = np.where(near > best, cell_random(col, row, seed + 2), which)
            best = np.maximum(best, near)
    return best, which


def outline():
    return [(RIM[n][0], RIM[n][2]) for n in RIM]


def paint_top(attrs):
    """Olive brown, marbled the same on both sides, with fine gold specks and lines that crowd in front; dark warts and
    pale-tipped spines along the toothed edge."""
    x, y, z = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    side = np.abs(x)
    cloud = 0.65 * noise(side * 8 + 40, z * 8, 11) + 0.35 * noise(side * 19 + 70, z * 19, 12)
    edge, _ = polyline_distance(side, z, outline())
    front = step(0.42, 0.12, z)
    tone = 0.42 + 0.70 * (cloud - 0.5) + 0.12 * step(0.45, 0.70, z)
    swelling = np.maximum(step(0.13, 0.03, np.hypot(side - 0.085, z - 0.22)), step(0.16, 0.04, np.hypot(side - 0.29, 0.8 * (z - 0.38))))
    tone = tone + 0.12 * swelling
    colour = ramp(tone, [0.10, 0.30, 0.48, 0.68, 0.92], SHELL)
    # dark symmetrical blotches: beside the stomach, on the gills and before the heart
    ragged = 0.035 * (noise(side * 26, z * 26, 21) - 0.5)
    for px, pz, wide, long, depth in ((0.200, 0.290, 0.050, 0.060, 0.75), (0.075, 0.375, 0.046, 0.030, 0.60), (0.330, 0.290, 0.040, 0.032, 0.50),
                                      (0.285, 0.500, 0.050, 0.038, 0.45), (0.090, 0.130, 0.045, 0.030, 0.45), (0.120, 0.620, 0.055, 0.030, 0.35)):
        far = np.hypot((side - px) / wide, (z - pz) / long) + ragged * 12
        colour = mix(colour, DARK, depth * step(1.25, 0.70, far))
    # shallow furrows between stomach, gills and heart
    for points, width, depth in (([(0.215, 0.120), (0.180, 0.210), (0.165, 0.310), (0.120, 0.390), (0.050, 0.420), (0, 0.415)], 0.016, 0.45),
                                 ([(0.120, 0.390), (0.105, 0.480), (0.130, 0.590)], 0.016, 0.40), ([(0, 0.05), (0, 0.23)], 0.011, 0.45)):
        colour = mix(colour, DARK, depth * line(side + ragged * 0.3, z + ragged * 0.3, points, width))
    # gold: lines in front, fading into single specks behind
    pale = net(x, z, 31, 0.034, 0.11) * (0.20 + 0.22 * front) * step(0.22, 0.60, noise(side * 11 + 5, z * 11, 33) + 0.35 * front)
    colour = mix(colour, GOLD, pale)
    speck, kind = dots(x, z, 0.027, 0.0075, 35, 0.9)
    colour = mix(colour, (206, 170, 102), 0.44 * speck * (kind > 0.42 - 0.20 * front))
    # dark warts in rows behind the teeth and the forehead, each with a light rim
    wart, kind = dots(side + 0.02, z, 0.050, 0.0125, 37, 0.5)
    strip = step(0.105, 0.085, edge) * step(0.014, 0.022, edge) * step(0.40, 0.32, z)
    colour = mix(colour, (30, 23, 26), 0.80 * wart * strip * (kind > 0.25))
    # the edge itself, and the pale tips of the teeth
    colour = mix(colour, (120, 88, 52), 0.45 * step(0.014, 0.004, edge) * (z > 0.42))
    for a, tip, b in teeth():
        near = np.hypot(side - tip[0], z - tip[2])
        root = (a + b) / 2
        there = (np.hypot(side - root[0], z - root[2]) < 0.036) & (edge < 0.05)
        colour = mix(colour, (92, 62, 46), 0.6 * there * step(0.050, 0.036, near))
        colour = mix(colour, (222, 184, 142), 0.9 * step(0.030, 0.014, near))
    colour = mix(colour, (216, 178, 112), 0.55 * step(0.012, 0.004, edge) * (side < 0.19) * (grid(x, 0 * z, seed=39) > 0.35))
    colour = mix(colour, (28, 22, 24), 0.78 * step(0.056, 0.030, np.hypot(side - 0.243, z - 0.064)))      # the deep socket
    ring = np.abs(np.hypot(side - 0.243, z - 0.064) - 0.060)
    return mix(colour, GOLD, 0.50 * step(0.012, 0.005, ring) * (z > 0.04))


def paint_below(attrs):
    """Smooth cream breastplate and tail; the wall of the shell above it dark and grained at the rim, hairy and yellowish below."""
    x, y, z = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    colour = mix(np.full((*x.shape, 3), CREAM), (214, 186, 134), noise(x * 12, z * 12, 51))
    flat = y < 0.17
    for i, at in enumerate((0.235, 0.315, 0.400, 0.485, 0.565)):  # plates, one for each pair of limbs
        colour = mix(colour, (168, 128, 86), 0.6 * flat * line(x, z, [(0.05, at + 0.01), (0.22, at - 0.030 + 0.016 * i)], 0.010))
    half = np.interp(z, (0.24, 0.29, 0.44, 0.52, 0.70), (0.012, 0.028, 0.040, 0.064, 0.074))  # the tail points forwards
    tail = (z > 0.235) & (x < half) & (y < 0.22)
    colour = mix(colour, (236, 220, 182), 0.8 * tail)
    colour = mix(colour, (156, 116, 78), 0.75 * (z > 0.230) * (y < 0.22) * step(0.011, 0.004, np.abs(x - half)))
    for at in (0.32, 0.38, 0.44, 0.50, 0.56, 0.62):
        colour = mix(colour, (176, 136, 94), 0.55 * tail * step(0.009, 0.003, np.abs(z - at)))
    level = y + 0.045 * (noise(x * 16, z * 16, 53) - 0.5)
    colour = mix(colour, (166, 122, 70), 0.75 * step(0.215, 0.265, level))
    colour = mix(colour, (72, 52, 38), 0.88 * step(0.265, 0.315, level))
    grain, kind = dots(x, z, 0.028, 0.0075, 55, 0.6)
    colour = mix(colour, GOLD, 0.55 * grain * (level > 0.28) * (kind > 0.3))
    return mix(colour, (120, 88, 54), 0.35 * (grid(x, z, seed=57) > 0.82) * (level < 0.28) * ~flat * (y > 0.19))


def paint_front(attrs):
    """The face: dark cheeks set with yellow grains, the outer jaws like two pale doors with dark stripes, and black hollows under the
    forehead, where the feelers sit."""
    x, y = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = ramp(y + 0.05 * (noise(x * 14, y * 14, 61) - 0.5), [0.20, 0.27, 0.34, 0.40], [(120, 88, 50), (78, 56, 38), (58, 42, 34), (50, 36, 32)])
    grain, kind = dots(x, y, 0.028, 0.0095, 63, 0.75)
    colour = mix(colour, (216, 176, 98), (0.35 + 0.50 * kind) * grain * (kind > 0.15) * (x > 0.10) * step(0.415, 0.39, y))
    low = step(0.225, 0.185, y + 0.30 * np.maximum(0, 0.16 - x) + 0.02 * (noise(x * 20, y * 20, 62) - 0.5))
    colour = mix(colour, CREAM, low)
    # the doors of the mouth
    half = np.interp(y, (0.11, 0.20, 0.285, 0.310), (0.080, 0.108, 0.098, 0.050))
    doors = step(half + 0.004, half - 0.004, x) * step(0.312, 0.304, y)
    stripe = noise(x * 40 + y * 12, y * 20, 64)
    colour = mix(colour, mix(np.full((*x.shape, 3), (200, 168, 104)), (66, 50, 42), 0.70 * step(0.36, 0.56, stripe)), 0.92 * doors)
    colour = mix(colour, (44, 32, 30), 0.75 * step(0.011, 0.004, np.abs(x - half)) * (y < 0.31))
    for points, width, depth in (([(0, 0.11), (0, 0.305)], 0.008, 0.85), ([(0.058, 0.11), (0.066, 0.20), (0.060, 0.290)], 0.007, 0.6), ([(0, 0.232), (0.095, 0.250)], 0.007, 0.6)):
        colour = mix(colour, (44, 32, 30), depth * line(x, y, points, width))
    # above them a pale lip, the hollows of the small feelers and the tubercles between them and the eye
    colour = mix(colour, (188, 142, 74), 0.70 * step(0.011, 0.005, np.abs(y - 0.320)) * step(0.13, 0.11, x))
    colour = mix(colour, (24, 20, 24), 0.85 * step(1.2, 0.8, np.hypot((x - 0.072) / 0.056, (y - 0.356) / 0.019)))
    colour = mix(colour, (150, 160, 148), 0.55 * step(1.2, 0.7, np.hypot(x / 0.018, (y - 0.348) / 0.012)))
    colour = mix(colour, (206, 164, 92), 0.75 * step(1.2, 0.8, np.hypot((x - 0.158) / 0.017, (y - 0.362) / 0.013)))
    return mix(colour, (24, 19, 22), 0.85 * step(0.050, 0.030, np.hypot(x - 0.243, 1.2 * (y - 0.415))))  # the eye's socket


def paint_limb(s, q, seed, joints, tip=None):
    """Brown with yellow marks in cloudy bands, paler below; rows of stiff yellow bristles along both edges; a dark claw.
    q: 0 at the upper edge, 1 at the lower."""
    colour = ramp(q + 0.30 * (noise(s * 20, q * 3, seed) - 0.5), [0.0, 0.35, 0.65, 1.0], [(70, 48, 38), (88, 60, 42), (114, 80, 50), (164, 126, 78)])
    band = noise(s * 13 + 3, q * 1.5, seed + 1)
    colour = mix(colour, (52, 35, 33), 0.55 * step(0.52, 0.72, band))
    spots = net(s, q * LEG_BREADTH / DENSITY, seed + 2, 0.034, 0.12)
    colour = mix(colour, GOLD, 0.42 * spots * step(0.65, 0.40, band))
    column = np.floor(s * DENSITY)
    tuft = cell_random(column, 0 * column, seed + 3)
    end = 1.0 if tip is None else step(tip - 0.03, tip - 0.09, s)
    colour = mix(colour, HAIR, 0.50 * (tuft > 0.60) * np.maximum(q > 0.96 - 0.22 * tuft, q < 0.20 * tuft) * end)
    for at, width, strength in joints:
        colour = mix(colour, (196, 142, 74), strength * step(width, 0.3 * width, np.abs(s - at)))
    if tip is not None:
        colour = mix(colour, (188, 142, 76), 0.45 * step(0.030, 0.010, np.abs(s - tip + 0.070)))
        colour = mix(colour, (44, 32, 30), 0.92 * step(tip - 0.045, tip - 0.022, s))
    return colour


def claw_skin(x, z, seed, thick):
    """Brown to nearly black, all over with the fine pale net. `thick`: how much of it shows."""
    cloud = noise(x * 9, z * 9, seed)
    colour = ramp(cloud, [0.15, 0.5, 0.85], [(54, 38, 38), (76, 52, 42), (100, 70, 48)])
    return mix(colour, (202, 170, 112), thick * net(x, z, seed + 1, 0.028, 0.13))


def paint_arm(attrs, inner):
    """Outside like the shell, with a row of dark warts at the top; the side towards the mouth orange, with the blue-grey skin of the
    joints, which shows when the crab spreads its claws."""
    s, q = attrs[..., 0], attrs[..., 1]
    z = q * 0.38       # half the girth at the elbow
    colour = claw_skin(s, z, 91, 0.50)
    wart, kind = dots(s, z, 0.044, 0.0110, 93, 0.4)
    colour = mix(colour, (32, 24, 28), 0.75 * wart * (q < 0.5) * (kind > 0.25))
    colour = mix(colour, (218, 186, 128), 0.80 * step(0.62, 0.86, q + 0.16 * (noise(s * 14, q * 4, 95) - 0.5)))
    if inner:
        warm = ramp(q + 0.2 * (noise(s * 12, q * 3, 97) - 0.5), [0.0, 0.40, 0.75, 1.0], [(120, 58, 40), (182, 92, 46), (212, 140, 70), CREAM])
        colour = mix(colour, warm, step(0.06, 0.20, q))
        for at in (0.195, 0.455):
            colour = mix(colour, (142, 160, 160), 0.80 * step(1.15, 0.80, np.hypot((s - at) / 0.036, (q - 0.52) / 0.27)))
        return mix(colour, (112, 52, 38), 0.55 * step(0.012, 0.004, np.abs(s - 0.250)))
    return mix(colour, (52, 34, 32), 0.5 * step(0.014, 0.004, np.abs(s - 0.215)))


def paint_hand(attrs, which, outer):
    """The large hand smooth and covered by the pale net, the small one with rows of dark warts; both dark above and orange to cream
    below, with purplish black fingers. The inner face is orange and cream."""
    shape, small = SHAPES[which], which == "left"
    a, b, moving = attrs[..., 0], attrs[..., 1], attrs[..., 3] > 0.5
    at, top, low, _ = np.transpose(shape.palm)
    height = (b - np.interp(a, at, low)) / (np.interp(a, at, top) - np.interp(a, at, low))
    cloud = 0.6 * noise(a * 11, b * 11, 71 + small) + 0.4 * noise(a * 26, b * 26, 73)
    lie = shape.round(b) * shape.girth
    colour = claw_skin(a, lie, 81 + 4 * small, 0.52 if outer else 0.30)
    share = height + 0.26 * (cloud - 0.5) - (0.0 if outer else 0.46)
    colour = mix(colour, ORANGE, 0.75 * step(0.40, 0.24, share))
    colour = mix(colour, (230, 208, 158), 0.95 * step(0.24, 0.08, share))
    if small:
        wart, kind = dots(a, lie, 0.046, 0.0140, 75, 0.40)
        light, _ = dots(a, lie + 0.006, 0.046, 0.0055, 75, 0.40)
        there = step(0.18, 0.34, share) * (a > 0.02)
        colour = mix(colour, (32, 24, 28), 0.88 * wart * there)
        colour = mix(colour, (120, 100, 92), 0.45 * light * there)
    else:
        wart, kind = dots(a, lie, 0.056, 0.0110, 77, 0.6)
        colour = mix(colour, (36, 26, 32), 0.70 * wart * step(0.62, 0.78, share) * (kind > 0.2))
    colour = mix(colour, (208, 146, 74), 0.55 * step(0.012, -0.012, a))
    # where the movable finger is hinged
    (x0, high, deep, _), (p, q) = shape.moving[0], shape.pivot
    colour = mix(colour, (40, 28, 32), 0.65 * ~moving * line(a, b, [(x0 + 0.004, high), (p - 0.014, q), (p, deep)], 0.011))
    # the fingers: dark from their roots, with a dull shine and paler tips
    start = shape.palm[-1][0] + 0.012 + 0.10 * np.where(moving, b - q, -b - q) + 0.012 * (noise(b * 60, a * 4, 79) - 0.5)
    black = mix(np.full((*a.shape, 3), (38, 28, 34)), (78, 58, 66), step(0.48, 0.85, noise(a * 12, b * 40, 78)))
    end = shape.moving_tip[0]
    black = mix(black, (134, 98, 88), 0.70 * step(end - 0.045, end - 0.010, a))
    colour = mix(colour, (74, 40, 42), 0.75 * step(start - 0.050, start - 0.004, a))
    colour = mix(colour, black, step(start - 0.003, start + 0.003, a))
    # blunt teeth along both cutting edges, large ones on the crusher
    xs, _, lows, _ = np.transpose(shape.moving)
    over = np.interp(a, (*xs, end), (*lows, shape.moving_tip[1]))
    xs, highs, _, _ = np.transpose(shape.fixed)
    cut = np.interp(a, (*xs, shape.fixed_tip[0]), (*highs, shape.fixed_tip[1]))
    near = np.where(moving, np.abs(b - over), np.abs(b - cut))
    tooth = np.floor(a * (22 if not small else 34)) % 2 == 0
    return mix(colour, (130, 106, 100), 0.30 * (a > start + 0.01) * (a < end - 0.05) * step(0.013, 0.007, near) * tooth)


UPPER_JOINTS, LOWER_JOINTS = ((0.35, 0.022, 0.55),), ((0.0, 0.020, 0.40), (0.130, 0.012, 0.55))
PAINTERS = {"top": paint_top, "below": paint_below, "front": paint_front, "arm": lambda m: paint_arm(m, False), "arm_in": lambda m: paint_arm(m, True),
            **{f"hand_{face}_{which}": (lambda m, which=which, face=face: paint_hand(m, which, face == "out")) for which in SHAPES for face in ("out", "in")},
            "upper": lambda m: paint_limb(m[..., 0], m[..., 1], 101, UPPER_JOINTS), "lower": lambda m: paint_limb(m[..., 0], m[..., 1], 121, LOWER_JOINTS, 0.42)}


def comb(width, height, seed, longest, period=4):
    """Bristles that rise from the bottom of a patch: mask, and how light each one is."""
    ys, xs = np.mgrid[0:height, 0:width]
    length = np.where(xs % period < (2 if period > 4 else 1), longest * (0.45 + 0.55 * cell_random(xs // period, xs * 0, seed)), 0)
    return height - 1 - ys < length, cell_random(xs // period, xs * 0, seed + 1)


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"eye": ramp(np.linspace(0, 1, 16), [0, 0.20, 0.42, 0.55, 0.60, 0.72, 1], [(150, 84, 50), (118, 58, 38), (84, 40, 30), (58, 30, 26), (200, 166, 88), (208, 180, 104), (120, 104, 70)]),
             "feeler": ramp(np.linspace(0, 1, 16), [0, 1], [(66, 44, 38), (120, 88, 58)])}
    for name, rows in fills.items():
        x, y, w, h = PATCHES[name]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = rows[:, None], True
    x, y, w, h = PATCHES["eye"]
    colour[y + 4:y + 6, x + 9:x + 12] = (186, 126, 94)  # a glint, so that the eye does not look like a hole
    x, y, w, h = PATCHES["hair"]
    for part, flip in ((slice(y, y + h // 2), 1), (slice(y + h // 2, y + h), -1)):
        there, light = comb(w, h // 2, 141 + flip, h / 2)
        there, light = there[::flip], light[::flip]
        colour[part, x:x + w] = mix(np.full((h // 2, w, 3), HAIR), (120, 86, 50), light)
        alpha[part, x:x + w] = there
    x, y, w, h = PATCHES["tuft"]
    there, light = comb(w, h, 145, h - 1)
    colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = mix(np.full((h, w, 3), HAIR), (120, 86, 50), light), there
    x, y, w, h = PATCHES["spines"]                       # six blunt spines with pale tips on each lobe of the forehead
    ys, xs = np.mgrid[0:h, 0:w]
    across = np.abs((xs + 0.5) % (w / 6) - w / 12)
    alpha[y:y + h, x:x + w] = (across < 0.5 + 0.55 * (ys - 0.5)) & ((xs > 0) | (ys > 3))
    colour[y:y + h, x:x + w] = ramp(ys, [0, 2, 5, 7], [(224, 190, 142), (176, 134, 84), (80, 56, 42), (62, 44, 36)])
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
            pose.arms[side] = nudge(side, 4, 4, 3 + 9 * bump(phase, 0.3 + 0.15 * side, 0.6 + 0.15 * side), 15)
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
