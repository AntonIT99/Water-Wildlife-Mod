"""Atlantic blue crab (Callinectes sapidus): model, textures and animations.

    python tools/species/blue_crab.py            writes the asset files
    python tools/species/blue_crab.py --layout   writes textures that show the layout instead

An adult 15 cm wide from the tip of one long lateral spine to the other, 16 units to the block, so 2.4 units. It stands on
the ground, y = 0, with its claws folded in front and its paddles held out behind.

All measures below are shares of that width: x to the side, y up, and z from the front edge backwards; `place` turns them
into units of the model. Outline and limbs after photographs from above: the carapace is 0.45 as long as wide, a claw's
hand 0.48 long, a walking leg 0.68. Every limb is a chain of stiff pieces. The animations say where feet, body and claws
are; `Leg.solve` finds the joints, so that a foot on the ground stays where it is while the body moves over it.

A crab goes sideways, but the game turns every animal so that -Z is the way it goes. While it crawls and swims, the bone
`root` therefore holds the whole crab turned by 90 degrees, its left side ahead.

Both sexes have the same model. The picture of the female has orange-red fingers and the broad round tail of a grown one,
that of the male blue fingers, brighter legs and a tail like an upturned T.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "blue_crab"
WIDTH, HEIGHT = 256, 256
SIZE = 2.4                  # width of the carapace in units
MIDDLE = 0.225              # where the middle of its length lies
DENSITY = 150               # texels to the width of the carapace
SIDES = (("left", -1), ("right", 1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, z):
    return SIZE * np.array([x, y, z - MIDDLE])


# ---------------------------------------------------------------------------------------------
# Body. Points of the right half; the left mirrors them.

RIM = {"front": (0, 0.312, 0.012), "brow": (0.078, 0.312, 0.014), "socket_in": (0.096, 0.313, 0.040), "socket_out": (0.150, 0.311, 0.038),
       "edge_1": (0.232, 0.308, 0.058), "edge_2": (0.303, 0.304, 0.104), "edge_3": (0.356, 0.300, 0.162), "horn_front": (0.384, 0.297, 0.224),
       "horn_back": (0.366, 0.294, 0.280), "side_1": (0.264, 0.286, 0.338), "side_2": (0.176, 0.272, 0.408), "corner": (0.148, 0.265, 0.440), "back": (0, 0.262, 0.450)}
HORN_TIP, HORN_RIDGE = (0.500, 0.294, 0.262), (0.378, 0.316, 0.250)
DOME = {"m0": (0, 0.350, 0.085), "m1": (0.100, 0.348, 0.092), "m2": (0.200, 0.344, 0.118), "m3": (0.272, 0.335, 0.170), "m4": (0.305, 0.329, 0.240),
        "m5": (0.235, 0.334, 0.310), "m6": (0.125, 0.326, 0.385), "m7": (0, 0.326, 0.398),
        "a0": (0, 0.388, 0.170), "a1": (0.130, 0.381, 0.180), "b0": (0, 0.394, 0.275), "b1": (0.140, 0.382, 0.280)}
RIM_TO_DOME = ["m0", "m1", "m1", "m2", "m2", "m3", "m3", "m4", "m4", "m5", "m6", "m6", "m7"]
CROWN = ["m0 m1 a1 a0", "m1 m2 a1", "m2 m3 a1", "m3 m4 b1 a1", "m4 m5 b1", "m5 m6 b1", "m6 m7 b0 b1", "a0 a1 b1 b0"]

# Below: a wall that draws in from the rim, and the breastplate with the tail folded under it.
BELOW = {"u0": (0, 0.240, 0.045), "u1": (0.120, 0.238, 0.052), "u2": (0.232, 0.238, 0.105), "u3": (0.296, 0.242, 0.200), "u4": (0.285, 0.236, 0.285),
         "u5": (0.200, 0.208, 0.360), "u6": (0.120, 0.192, 0.420), "u7": (0, 0.188, 0.430),
         "v0": (0, 0.168, 0.085), "v1": (0.095, 0.168, 0.092), "v2": (0.178, 0.156, 0.170), "v3": (0.170, 0.156, 0.285), "v4": (0.090, 0.166, 0.385),
         "v5": (0, 0.166, 0.395), "w": (0, 0.150, 0.240)}
RIM_TO_BELOW = ["u0", "u1", "u1", "u1", "u2", "u2", "u3", "u3", "u4", "u5", "u6", "u6", "u7"]
BELLY = ["u0 u1 v1 v0", "u1 u2 v2 v1", "u2 u3 v2", "u3 u4 v3 v2", "u4 u5 v3", "u5 u6 v4 v3", "u6 u7 v5 v4", "v0 v1 v2 w", "w v2 v3", "w v3 v4 v5"]
FACING = {"u0 u1 v1 v0"}    # drawn on the texture as seen from the front, like the wall above it
FRONT_WALLS = 5

# The same from afar.
FAR_RIM = [(0, 0.312, 0.004), (0.165, 0.310, 0.022), (0.318, 0.303, 0.100), HORN_TIP, (0.264, 0.286, 0.338), (0.150, 0.266, 0.436), (0, 0.262, 0.450)]
FAR_DOME = [(0, 0.382, 0.140), (0.190, 0.366, 0.155), (0.200, 0.362, 0.295), (0, 0.376, 0.330)]

TOP_CORNER, BELOW_CORNER, FRONT_CORNER = (86, 7), (3, 94), (176, 4)


def along_edge(x):
    """The rim between the eye and the spine, at this distance from the middle."""
    names = ("socket_out", "edge_1", "edge_2", "edge_3", "horn_front")
    points = np.array([RIM[n] for n in names])
    return np.array([np.interp(x, points[:, 0], points[:, i]) for i in range(3)])


def make_teeth():
    """Eight pointed teeth between eye and spine, larger towards the side: tip and the two ends of the base."""
    ends = [0.150, 0.186, 0.220, 0.252, 0.282, 0.310, 0.336, 0.360, 0.384]
    teeth = []
    for i, (a, b) in enumerate(zip(ends, ends[1:])):
        first, last = along_edge(a), along_edge(b)
        way = last - first
        out = unit((way[2], 0, -way[0]))
        teeth.append((first + 0.58 * way + (0.024 + 0.0012 * i) * out - (0, 0.004, 0), first, last))
    return teeth


TEETH = make_teeth()
LOBES = [[(0.008, 0.312, 0.012), (0.044, 0.312, 0.013), (0.030, 0.308, -0.010)], [(0.050, 0.312, 0.013), (0.078, 0.312, 0.014), (0.070, 0.308, -0.004)]]


def body_uv(island, point):
    """A picture from above, below or in front. Steep parts near the edge are drawn a little further out, which keeps their texels square."""
    x, y, z = point
    if island == "top":
        spread = 1 + 1.0 * (0.394 - y)
        return TOP_CORNER[0] + x * spread * DENSITY, TOP_CORNER[1] + (0.23 + (z - 0.23) * spread) * DENSITY
    if island == "below":
        spread = 1 + 1.8 * (y - 0.15)
        return BELOW_CORNER[0] + abs(x) * spread * DENSITY, BELOW_CORNER[1] + (0.24 + (z - 0.24) * spread) * DENSITY
    return FRONT_CORNER[0] + abs(x) * DENSITY, FRONT_CORNER[1] + (0.32 - y) * DENSITY


CENTRE = np.array([0, 0.26, 0.23])


def add_plate(mesh, island, points, far=False, outward=None):
    """A face of the body and its mirror image. The top of the shell has a picture of both sides, the rest one for both."""
    for side in (1, -1):
        there = [np.array(p) * (side, 1, 1) for p in points]
        direction = np.mean(there, axis=0) - CENTRE if outward is None else np.array(outward)
        mesh.add([place(*p) for p in there], [body_uv(island, p) for p in there], outward=direction, island=island,
                 attrs=[tuple(p) for p in there], mirrored=far or (side < 0 and island != "top"))


def add_body(mesh):
    rim = list(RIM.values())
    horn = list(RIM).index("horn_front")
    up = (0, 1, 0)
    for i in range(len(rim) - 1):
        if i == horn:
            add_plate(mesh, "top", [rim[i], HORN_RIDGE, DOME["m4"]], outward=up)
            add_plate(mesh, "top", [HORN_RIDGE, rim[i + 1], DOME["m4"]], outward=up)
            add_plate(mesh, "top", [rim[i], HORN_TIP, HORN_RIDGE], outward=up)
            add_plate(mesh, "top", [HORN_RIDGE, HORN_TIP, rim[i + 1]], outward=up)
            add_plate(mesh, "below", [rim[i], HORN_TIP, rim[i + 1]], outward=(0, -1, 0))
        else:
            add_plate(mesh, "top", [rim[i], rim[i + 1], DOME[RIM_TO_DOME[i + 1]], DOME[RIM_TO_DOME[i]]], outward=up)
        add_plate(mesh, "front" if i < FRONT_WALLS else "below", [rim[i], rim[i + 1], BELOW[RIM_TO_BELOW[i + 1]], BELOW[RIM_TO_BELOW[i]]])
    for names in CROWN:
        add_plate(mesh, "top", [DOME[n] for n in names.split()], outward=up)
    for names in BELLY:
        add_plate(mesh, "front" if names in FACING else "below", [BELOW[n] for n in names.split()])
    for tip, a, b in TEETH:
        add_plate(mesh, "top", [a, tip, b], outward=up)
    for lobe in LOBES:
        add_plate(mesh, "top", lobe, outward=up)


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


PATCHES = {"eye": (234, 36, 12, 9), "stalk": (234, 48, 12, 7), "feeler": (248, 4, 3, 26), "jaw": (214, 36, 12, 16)}  # corner and size


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


EYE_ROOT, EYE_TIP = np.array([0.112, 0.296, 0.040]), np.array([0.140, 0.362, -0.002])


def add_eye(mesh, side, far=False):
    """A small dark egg on a stalk, standing in its socket."""
    flip = (side, 1, 1)
    foot, tip = place(*(EYE_ROOT * flip)), place(*(EYE_TIP * flip))
    along = unit(tip - foot)
    a = unit(np.cross(along, (0, 0, 1)))
    b = np.cross(along, a)
    turns = np.radians([45, 135, 225, 315])

    def ring(share, radius):
        return [foot + share * (tip - foot) + SIZE * radius * (np.cos(t) * a + np.sin(t) * b) for t in turns]
    rings = [ring(0, 0.014), ring(0.52, 0.014), ring(0.78, 0.019)] if not far else [ring(0.1, 0.021)]
    middle = (foot + tip) / 2
    for i in range(4):
        j = (i + 1) % 4
        if not far:
            mesh.add([rings[0][i], rings[0][j], rings[1][j], rings[1][i]], patch("stalk", [(0, 1), (1, 1), (1, 0), (0, 0)]), inside=middle, island="stalk", mirrored=True)
            mesh.add([rings[1][i], rings[1][j], rings[2][j], rings[2][i]], patch("eye", [(0, 1), (1, 1), (1, 0.5), (0, 0.5)]), inside=middle, island="eye", mirrored=True)
        end = tip if not far else tip + 0.3 * (tip - foot)
        mesh.add([rings[-1][i], rings[-1][j], end], patch("eye", [(0, 1 if far else 0.5), (1, 1 if far else 0.5), (0.5, 0)]), inside=middle, island="eye", mirrored=True)


# The two pairs of feelers: root, tip and half breadth; and the outer jaws, which close the mouth like two doors.
ANTENNA = np.array([0.090, 0.300, 0.016]), np.array([0.150, 0.420, -0.110]), 0.0048
ANTENNULE = np.array([0.034, 0.290, 0.016]), np.array([0.052, 0.322, -0.044]), 0.0060
JAW_PIVOT = (0.030, 0.172, 0.085)


def add_feeler(mesh, side, shape, sheets):
    root, tip, half = shape
    along = unit(tip - root)
    first = unit(np.cross(along, (0, 1, 0)))
    for across in (first, np.cross(along, first))[:sheets]:
        points = [root - half * across, root + half * across, tip]
        mesh.add([place(*(p * (side, 1, 1))) for p in points], patch("feeler", [(0, 0), (1, 0), (0.5, 1)]), outward=(0, 1, 0.3), island="feeler", mirrored=True)


def add_jaw(mesh, side):
    low, high = np.array([0, 0.172, 0.066]), np.array([0, 0.262, 0.030])
    inner, outer = 0.002, 0.056
    front = [low + (inner, 0, 0), low + (outer - 0.010, 0, 0), high + (outer, 0, 0), high + (inner, 0, 0)]
    back = [p + (0, 0, 0.030) for p in front]
    marks = [(0, 1), (1, 1), (1, 0), (0, 0)]
    for corners, uvs in ((front, marks), ([front[1], back[1], back[2], front[2]], [(1, 1), (0.7, 1), (0.7, 0), (1, 0)]),
                         ([front[2], back[2], back[3], front[3]], [(1, 0), (1, 0.2), (0, 0.2), (0, 0)])):
        mesh.add([place(*(p * (side, 1, 1))) for p in corners], patch("jaw", uvs), inside=place(*(np.mean(front + back, axis=0) * (side, 1, 1))), island="jaw", mirrored=True)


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
LEGS = {1: ((0.170, 0.198, 0.165), -19, -34, 0.98, 0.276),
        2: ((0.172, 0.196, 0.248), 9, 7, 1.04, 0.280),
        3: ((0.158, 0.194, 0.312), 24, 41, 1.00, 0.272)}
THIGH, SHIN = 0.300, 0.385
UPPER_CORNER, LOWER_CORNER, LEG_BREADTH = ((3, 180), (3, 195)), ((56, 180), (56, 195)), 12
UPPER_SPOTS, LOWER_SPOTS = (0.0, 0.14, 0.30), (0.0, 0.075, 0.215, 0.385)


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
        upper = [section(self.hip + share * (self.knee - self.hip), a, up, s * h, s * w) for share, h, w in ((-0.05, 0.022, 0.018), (0.45, 0.034, 0.021), (0.985, 0.027, 0.019))]
        lower = [section(self.knee - 0.016 * s * a, unit(a + b), out, 0.025 * s, 0.017 * s)]
        lower += [section(self.knee + self.shin * share * b + s * bow * out, unit(b + tilt * out), out, s * h, s * w)
                  for share, bow, tilt, h, w in ((0.200, 0.016, 0.15, 0.033, 0.022), (0.560, 0.018, -0.1, 0.027, 0.017))]
        return upper, lower + [np.repeat([self.foot], 4, axis=0)]


def add_leg(model, leg):
    variant, first = leg.number % 2, leg.side > 0 and leg.number < 3
    upper, lower = leg.rings()
    thigh = model.bone(leg.name, "body", leg.hip)
    shin = model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    add_tube(thigh, f"upper_{variant}", upper, UPPER_SPOTS, UPPER_CORNER[variant], LEG_BREADTH, first)
    add_tube(shin, f"lower_{variant}", lower, LOWER_SPOTS, LOWER_CORNER[variant], LEG_BREADTH, first)
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()
    add_tube(thigh, f"upper_{variant}", [roof(upper[1] + 0.9 * (upper[0].mean(axis=0) - upper[1].mean(axis=0))), roof(upper[2])], (0.0, 0.30), UPPER_CORNER[variant], LEG_BREADTH, False, far=True)
    add_tube(shin, f"lower_{variant}", [roof(lower[0]), roof(lower[2]), lower[3]], (0.0, 0.215, 0.385), LOWER_CORNER[variant], LEG_BREADTH, False, far=True)


# The last pair, which swims: a stout stalk and two flat oval plates.
PADDLE = [(0.120, 0.212, 0.392), (0.292, 0.258, 0.492), (0.428, 0.300, 0.568), (0.484, 0.338, 0.722)]
PADDLE_UP = (-0.12, 1, -0.22)       # where the plates look
STALK_CORNER, STALK_SPOTS = (118, 184), (0.0, 0.10, 0.140, 0.205)
PLATES = {"plate": ((110, 210), [(-0.06, 0.018), (0.28, 0.048), (0.76, 0.055), (1.05, 0.030)], 0.015),
          "blade": ((144, 210), [(-0.08, 0.020), (0.28, 0.050), (0.70, 0.054), (1.0, 0.022)], 0.012)}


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
    rings = [section(hip + share * (knee - hip), a, paddle.up, SIZE * h, SIZE * w) for share, h, w in ((-0.05, 0.020, 0.026), (0.48, 0.024, 0.036), (0.68, 0.019, 0.027), (1.03, 0.024, 0.037))]
    add_tube(stalk, "stub", rings, STALK_SPOTS, STALK_CORNER, 14, first)
    far = model.far[paddle.names[0]] = Mesh()
    add_tube(far, "stub", [roof(rings[0]), roof(rings[3])], (0.0, 0.205), STALK_CORNER, 14, False, far=True)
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
            return corner[0] + 2 + (share + 0.08) * long * DENSITY, corner[1] + (0.056 + sideways) * DENSITY
        ridge = [0.35 * thick, thick, 0.8 * thick, 0.0]
        for face in (1, -1):
            for half in (1, -1):
                for i in range(3):
                    (s0, w0), (s1, w1) = stations[i:i + 2]
                    corners = [(s0, 0, ridge[i]), (s1, 0, ridge[i + 1]), (s1, half * w1, 0), (s0, half * w0, 0)]
                    mesh.add([spot(s, w, face * h) for s, w, h in corners], [uv(s, w) for s, w, _ in corners], outward=face * up, island=name,
                             attrs=[(s, w) for s, w, _ in corners], mirrored=not first or face < 0)
        far = model.far[bone] = Mesh()
        rim = [(stations[0], 1.0), (stations[1], 1.05), (stations[2], 1.05), (stations[3], 1.0)]
        for i in ((0, 2), (2, 3)):
            shape = [(rim[k][0][0], half * rim[k][1] * rim[k][0][1]) for k, half in ((i[0], -1), (i[1], -1), (i[1], 1), (i[0], 1))]
            far.add([spot(s, w, 0) for s, w in shape], [uv(s, 0.94 * w) for s, w in shape], outward=up, island=name, mirrored=True)


# A claw: arm and wrist are one piece, the hand with its fixed finger another, the movable finger the third.
SHOULDER, ELBOW, WRIST = (0.135, 0.205, 0.085), (0.430, 0.226, -0.030), (0.478, 0.218, -0.112)
HAND_ALONG, HAND_UP = unit((-0.74, -0.17, -0.42)), (0, 1, 0.30)
ARM_CORNER, ARM_BREADTH = (104, 146), 26
ARM_SPOTS = (0.0, 0.16, 0.30, 0.365, 0.45)
HAND_CORNERS = {"hand_out": (104, 90), "hand_in": (104, 118)}
FINGER_PIVOT = (0.226, 0.036)
HAND_TOP = 0.086
PALM = [(-0.026, 0.026, -0.026, 0.026), (0.100, 0.061, -0.054, 0.046), (0.236, 0.066, -0.066, 0.036)]     # along, upper and lower edge, half thickness
FIXED = [(0.224, 0.004, -0.066, 0.030), (0.345, -0.022, -0.062, 0.022)]
FIXED_TIP = (0.478, -0.012)
MOVING = [(0.204, 0.066, 0.004, 0.025), (0.340, 0.074, 0.030, 0.021)]
MOVING_TIP = (0.474, 0.006)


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
    rings = [section(claw.shoulder, a, up, 0.030 * s, 0.034 * s), section(claw.shoulder + 0.50 * long, a, up, 0.044 * s, 0.058 * s),
             section(claw.shoulder + 0.90 * long, a, up, 0.038 * s, 0.050 * s), section(claw.elbow + 0.035 * s * knee, knee, up, 0.052 * s, 0.056 * s),
             section(claw.wrist + 0.008 * s * b, b, up, 0.030 * s, 0.032 * s)]
    # the edge that looks forwards is the second or the fourth corner, whichever lies further ahead
    fore = min((1, 3), key=lambda k: rings[1][k][2])
    middle = [ring.mean(axis=0) for ring in rings]
    thorns = []
    for share, size in ((0.62, 0.030), (0.90, 0.034), (1.22, 0.036)):    # along the front edge of the arm
        i = min(int(share), 1)
        at, on = (rings[i][fore] + (share - i) * (rings[i + 1][fore] - rings[i][fore]) for share in (share, share + 0.24))
        thorns.append([at, on, (at + on) / 2 + s * size * unit(unit(at - middle[1]) * (0, 0, 1) + 0.25 * a)])
    at = rings[3][0]
    thorns.append([at + 0.012 * s * a, at - 0.022 * s * a, at + s * np.array([0.030, 0.020, -0.012])])    # on the wrist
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

    def skin(mesh, rings_, far=False, moving=False):
        for r0, r1 in zip(rings_, rings_[1:]):
            inside = claw.at(*((np.mean(r0, axis=0) + np.mean(r1, axis=0)) / 2))
            for i in range(len(r0)):
                j = (i + 1) % len(r0)
                lay(mesh, [r0[i], r1[i], r1[j], r0[j]], far=far, moving=moving, inside=inside)

    palm = [hexagon(*p) for p in PALM]
    skin(hand, palm)
    for half in ((0, 1, 2, 3), (3, 4, 5, 0)):
        points = [palm[-1][i] for i in half]
        lay(hand, points, uvs=[(p[0] - 0.012, p[1], p[2]) for p in points], outward=claw.along * claw.flip)
    skin(hand, [diamond(*p) for p in FIXED] + [[(*FIXED_TIP, 0)] * 4])
    skin(finger, [diamond(*p) for p in MOVING] + [[(*MOVING_TIP, 0)] * 4], moving=True)

    # from afar
    far_arm = model.far[claw.name] = Mesh()
    add_tube(far_arm, "arm", [rings[0], rings[2], rings[4]], (0.0, 0.30, 0.45), ARM_CORNER, ARM_BREADTH, False, far=True)
    far_hand = model.far[f"{claw.name}_hand"] = Mesh()
    skin(far_hand, [diamond(*p) for p in (PALM[0], (0.225, 0.066, -0.066, 0.046))], far=True)
    skin(far_hand, [diamond(*FIXED[0])] + [[(*FIXED_TIP, 0)] * 4], far=True)
    far_finger = model.far[f"{claw.name}_finger"] = Mesh()
    skin(far_finger, [diamond(*p) for p in MOVING] + [[(*MOVING_TIP, 0)] * 4], far=True, moving=True)


PATCHES["thorn"] = (234, 58, 7, 8)
BODY = place(0, 0.26, 0.23)     # what the body turns about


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
# Painting. `male` chooses between the two pictures.

SHELL = [(48, 56, 44), (70, 80, 57), (94, 102, 70), (120, 122, 84), (148, 144, 102)]
IVORY = (228, 222, 202)


def outline():
    """The true edge of the right half, teeth and spine included, as (x, z)."""
    points = [(0, 0.012)]
    for a, b, tip in LOBES:
        points += [(a[0], a[2]), (tip[0], tip[2]), (b[0], b[2])]
    points += [(RIM[n][0], RIM[n][2]) for n in ("socket_in", "socket_out")]
    for tip, _, b in TEETH:
        points += [(tip[0], tip[2]), (b[0], b[2])]
    return points + [(HORN_TIP[0], HORN_TIP[2])] + [(RIM[n][0], RIM[n][2]) for n in ("horn_back", "side_1", "side_2", "corner", "back")]


def line(x, z, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, z, points)[0])


# A beaded keel runs from each spine inwards in a bow; two more cross the stomach.
KEELS = [[(0.455, 0.262), (0.385, 0.250), (0.310, 0.222), (0.240, 0.206), (0.175, 0.208)], [(0.150, 0.182), (0.080, 0.166), (0, 0.162)], [(0.120, 0.128), (0.060, 0.116), (0, 0.114)]]
FURROWS = [([(0.215, 0.120), (0.180, 0.165), (0.160, 0.205), (0.110, 0.240), (0.070, 0.252), (0, 0.256)], 0.018, 0.45),
           ([(0.075, 0.252), (0.066, 0.290), (0.078, 0.325), (0.064, 0.370)], 0.017, 0.48),
           ([(0.160, 0.212), (0.180, 0.260), (0.165, 0.310), (0.120, 0.345)], 0.016, 0.28)]


def paint_top(attrs, male):
    """Olive to grey-green, with pale granules, keels and furrows; the teeth run out in orange, the spines in dark red."""
    x, z = attrs[..., 0], attrs[..., 2]
    side = np.abs(x)
    wobble = 0.012 * (noise(side * 30 + 3, z * 30, 5) - 0.5)
    cloud = 0.65 * noise(side * 9 + 2, z * 9 + 9, 11) + 0.35 * noise(x * 20 + 40, z * 20, 12)
    edge, _ = polyline_distance(side, z, outline())
    swelling = np.maximum.reduce([step(0.13, 0.02, np.hypot(side * 0.8, z - 0.20)), 0.9 * step(0.10, 0.02, np.hypot(side - 0.20, z - 0.275)), 0.7 * step(0.07, 0.01, np.hypot(side, z - 0.31))])
    tone = 0.46 + 0.75 * (cloud - 0.5) + 0.12 * swelling - 0.10 * step(0.08, 0.02, edge)
    colour = ramp(tone, [0.08, 0.28, 0.48, 0.70, 0.92], SHELL)
    colour = mix(colour, (66, 98, 100) if male else (92, 98, 76), (0.34 if male else 0.22) * step(0.40, 0.75, noise(x * 5 + 20, z * 5, 17)))
    for points, width, depth in FURROWS:
        colour = mix(colour, (38, 46, 36), depth * line(side + wobble, z + wobble, points, width))
    # granules: pale single dots, dense in front and on the swellings, few behind
    ix, iz = np.floor(x * DENSITY), np.floor(z * DENSITY)
    bx, bz = np.floor(ix / 2), np.floor(iz / 2)      # one place in each block of four texels
    lone = np.floor(cell_random(bx, bz, 35) * 3.999) == (ix - 2 * bx) + 2 * (iz - 2 * bz)
    share = 0.05 + 0.30 * swelling + 0.20 * step(0.30, 0.15, z) + 0.25 * step(0.45, 0.75, noise(x * 16, z * 16, 33))
    colour = mix(colour, (186, 188, 150), 0.30 * (lone & (cell_random(bx, bz, 31) < share)))
    for points in KEELS:
        beads = 0.55 + 0.45 * (cell_random(np.floor(side * 75), np.floor(z * 75), 41) > 0.35)
        colour = mix(colour, (44, 52, 38), 0.40 * line(side, z - 0.009, points, 0.010))
        colour = mix(colour, (184, 184, 138), 0.60 * beads * line(side, z, points, 0.008))
    # the edge: pale skin behind, dark below the teeth
    behind = step(0.30, 0.38, z)
    colour = mix(colour, (170, 172, 140), 0.6 * behind * step(0.014, 0.006, edge))
    # teeth and spine: how far beyond the rim
    rim = np.array([RIM[n] for n in ("socket_out", "edge_1", "edge_2", "edge_3", "horn_front")])
    beyond = np.where((side > 0.150) & (side < 0.400), np.interp(side, rim[:, 0], rim[:, 2]) - z, -1)
    colour = mix(colour, (176, 128, 78), 0.75 * step(0.000, 0.012, beyond))
    colour = mix(colour, (224, 178, 128) if male else (226, 130, 74), 0.85 * step(0.012, 0.024, beyond))
    colour = mix(colour, (170, 150, 104), 0.8 * step(0.012, 0.004, z) * (side < 0.09))
    horn = step(0.375, 0.485, side)
    colour = mix(colour, (96, 60, 72) if male else (156, 70, 54), 0.90 * horn)
    colour = mix(colour, (58, 34, 46) if male else (196, 84, 56), 0.7 * step(0.455, 0.495, side))
    colour = mix(colour, (44, 46, 36), 0.7 * step(0.030, 0.012, np.hypot(side - 0.124, 0.9 * (z - 0.046))))   # the eye's socket
    return colour + ((cell_random(ix, iz, 37) - 0.5) * 7.0)[..., None]


def tail_half(z, male):
    """Half the breadth of the tail under the breastplate. It is hinged behind and points forwards."""
    if male:    # broad at the hinge, then suddenly narrow, like an upturned T
        return np.interp(z, (0.125, 0.150, 0.200, 0.290, 0.312, 0.345, 0.42), (0.0, 0.013, 0.017, 0.022, 0.060, 0.092, 0.100))
    return np.interp(z, (0.118, 0.130, 0.160, 0.200, 0.260, 0.340, 0.42), (0.0, 0.026, 0.062, 0.092, 0.112, 0.116, 0.104))


def paint_below(attrs, male):
    """White breastplate with its furrows and the tail that tells the sexes apart; blue-green just under the edge."""
    x, y, z = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    colour = mix(np.full((*x.shape, 3), (232.0, 229.0, 214.0)), (206, 208, 200), noise(x * 14, z * 14, 51))
    flat = y < 0.20
    for i, at in enumerate((0.150, 0.195, 0.240, 0.285, 0.330)):  # plates, one for each pair of limbs
        colour = mix(colour, (158, 158, 146), 0.65 * flat * line(x, z, [(0.02, at + 0.006), (0.20, at - 0.028 + 0.014 * i)], 0.009))
    half = tail_half(z, male)
    tail = (z > 0.118) & (x < half) & flat
    colour = mix(colour, (240, 236, 222) if male else (214, 200, 172), 0.85 * tail)
    colour = mix(colour, (124, 118, 104) if male else (134, 106, 78), 0.75 * flat * (z > 0.112) * step(0.010, 0.004, np.abs(x - half)))
    for at in ((0.215, 0.300, 0.330, 0.362) if male else (0.165, 0.205, 0.245, 0.285, 0.325, 0.365)):
        colour = mix(colour, (158, 148, 128), 0.55 * tail * step(0.008, 0.003, np.abs(z - at - 0.10 * x)))
    if not male:
        colour = mix(colour, (150, 128, 92), 0.35 * tail * step(0.5, 0.8, noise(x * 22, z * 22, 58)))
    rim = step(0.248, 0.290, y + 0.03 * (noise(x * 24, z * 24, 53) - 0.5))
    colour = mix(colour, (112, 128, 112), 0.75 * rim)
    colour = mix(colour, (112, 74, 84) if male else (190, 92, 62), 0.85 * step(0.385, 0.47, x))
    return colour + ((cell_random(np.floor(x * DENSITY), np.floor(z * DENSITY), 55) - 0.5) * 7)[..., None]


def paint_front(attrs, male):
    """White cheeks with fine seams, a shadow under the forehead, and green-blue along the edge."""
    x, y = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (234.0, 229.0, 208.0)), (212, 206, 180), noise(x * 18, y * 18, 61))
    for points, width, depth in (([(0.060, 0.168), (0.066, 0.262), (0, 0.268)], 0.012, 0.75), ([(0.086, 0.262), (0.150, 0.284), (0.232, 0.290)], 0.008, 0.55),
                                 ([(0.075, 0.205), (0.130, 0.240), (0.215, 0.250)], 0.008, 0.45)):
        colour = mix(colour, (120, 92, 60), depth * line(x, y, points, width))
    colour = mix(colour, (78, 72, 54), 0.80 * (x < 0.085) * step(0.272, 0.292, y))
    colour = mix(colour, (116, 126, 98), 0.80 * step(0.287, 0.303, y + 0.014 * (noise(x * 40, y * 40, 62) - 0.5)))
    colour = mix(colour, (40, 40, 34), 0.75 * step(0.032, 0.018, np.hypot(x - 0.122, y - 0.304)))  # the eye's socket
    return colour


# Upper edge, flank and lower edge of a leg, by sex.
LEG_TONES = {True: [(58, 104, 128), (58, 136, 182), (96, 168, 208), (182, 206, 210)], False: [(84, 112, 104), (86, 138, 152), (124, 166, 178), (204, 208, 192)]}
JOINT = {True: (214, 104, 62), False: (226, 108, 52)}


def paint_limb(s, q, seed, joints, male, tip=None, hip=None):
    """Blue, darker and greener above, paler below; orange joints, brown-red claws. q: 0 at the upper edge, 1 at the lower."""
    colour = ramp(q + 0.22 * (noise(s * 20, q * 3, seed) - 0.5), [0.0, 0.32, 0.65, 1.0], LEG_TONES[male])
    colour = mix(colour, (70, 88, 74), 0.30 * step(0.62, 0.85, noise(s * 40 + 5, q * 4, seed + 1)) * step(0.7, 0.3, q))
    if hip is not None:
        colour = mix(colour, IVORY, 0.75 * step(hip, 0.02, s))
    for at, width, strength in joints:
        colour = mix(colour, (52, 76, 86), 0.45 * step(1.6 * width, 0.8 * width, np.abs(s - at)))
        colour = mix(colour, JOINT[male], strength * step(width, 0.4 * width, np.abs(s - at)) * step(0.50, 0.28, q))
    if tip is not None:
        colour = mix(colour, (150, 84, 58), 0.80 * step(tip - 0.085, tip - 0.015, s))
        colour = mix(colour, (104, 56, 48), 0.7 * step(tip - 0.035, tip - 0.01, s))
    return colour + ((cell_random(np.floor(s * DENSITY), np.floor(q * LEG_BREADTH), seed + 2) - 0.5) * 8)[..., None]


def paint_arm(attrs, male):
    """Olive above with a wash of blue, blue to white below; white at the shoulder, thorns and joints orange."""
    s, q = attrs[..., 0], attrs[..., 1]
    cloud = noise(s * 20, q * 4, 91)
    olive = ramp(cloud, [0.15, 0.5, 0.85], [(74, 86, 50), (100, 110, 64), (128, 130, 80)])
    blue = (70, 132, 182) if male else (112, 158, 176)
    colour = mix(olive, blue, step(0.24, 0.52, q + 0.25 * (cloud - 0.5) + 0.20 * step(0.20, 0.08, s)))
    colour = mix(colour, (214, 220, 212), 0.85 * step(0.62, 0.88, q))
    colour = mix(colour, IVORY, 0.85 * step(0.085, 0.030, s))
    colour = mix(colour, (52, 62, 58), 0.65 * step(0.012, 0.004, np.abs(s - 0.312)))
    colour = mix(colour, JOINT[male], 0.8 * step(0.014, 0.006, np.hypot(s - 0.300, 0.10 * (q - 0.28))))
    colour = mix(colour, (188, 196, 178), 0.5 * step(0.40, 0.445, s))
    grain = cell_random(np.floor(s * DENSITY), np.floor(q * ARM_BREADTH), 93)
    return colour + ((grain > 0.8) * 12.0 - (grain < 0.15) * 6.0)[..., None]


def paint_hand(attrs, outer, male):
    """Outside olive ridges above, bright blue below; inside white and blue. Fingers blue with red ends, or orange-red all along in the female."""
    a, b, moving = attrs[..., 0], attrs[..., 1], attrs[..., 3] > 0.5
    at, top, low, _ = np.transpose(PALM)
    height = (b - np.interp(a, at, low)) / (np.interp(a, at, top) - np.interp(a, at, low))
    cloud = noise(a * 20, b * 20, 71 if outer else 72)
    blue, deep, white = ((44, 116, 196), (30, 74, 158), (206, 222, 232)) if male else ((86, 146, 190), (62, 112, 164), (228, 228, 218))
    if outer:
        olive = ramp(cloud, [0.15, 0.5, 0.85], [(78, 88, 52), (108, 114, 68), (140, 138, 88)])
        colour = mix(np.full((*a.shape, 3), np.array(blue, float)), olive, step(0.44, 0.60, height + 0.10 * (cloud - 0.5)))
        colour = mix(colour, white, 0.55 * step(0.30, 0.10, height))
        for level in (0.90, 0.58, 0.40):      # ridges along the palm, each with a shadow under it
            colour = mix(colour, (186, 180, 130), 0.55 * step(0.075, 0.02, np.abs(height - level)))
            colour = mix(colour, (46, 58, 52), 0.35 * step(0.075, 0.02, np.abs(height - level + 0.12)))
    else:
        colour = mix(np.full((*a.shape, 3), np.array(white, float)), blue, 0.85 * step(0.58, 0.88, height + 0.22 * (cloud - 0.5)))
        colour = mix(colour, blue, 0.55 * step(0.22, 0.04, height))
    colour = mix(colour, JOINT[male], 0.7 * step(0.022, 0.004, a))
    # fingers: from the palm into the colour of the sex
    along = step(0.205 if male else 0.215, 0.29, a + 0.02 * (cloud - 0.5)) * np.where(moving, 1.0, step(0.225, 0.27, a))
    if male:
        lid = ramp(a, [0.22, 0.32, 0.41, 0.45, 0.475], [blue, (40, 100, 190), deep, (92, 52, 104), (128, 46, 62)])
        lid = mix(lid, white, 0.45 * step(0.30, 0.0, np.abs(height - 0.5)) * step(0.36, 0.26, a) * ~moving)
    else:
        lid = ramp(a, [0.22, 0.30, 0.40, 0.475], [(228, 142, 86), (230, 104, 46), (214, 66, 34), (150, 38, 34)])
    colour = mix(colour, lid, along * (0.95 if male else 1.0))
    # pale teeth along both cutting edges
    cut = np.interp(a, (0.224, 0.345, 0.478), (0.004, -0.022, -0.012))
    over = np.interp(a, (0.204, 0.340, 0.474), (0.004, 0.030, 0.006))
    near = np.where(moving, np.abs(b - over), np.abs(b - cut))
    colour = mix(colour, (238, 226, 220), 0.85 * (a > 0.255) * (a < 0.435) * step(0.010, 0.006, near) * (np.floor(a * 75) % 2 == 0))
    grain = cell_random(np.floor(a * DENSITY), np.floor(b * DENSITY), 77)
    return colour + ((grain - 0.5) * 9.0)[..., None]


def paint_plate(attrs, seed, tip, male):
    """An oval sheet: greenish blue, clearer towards its pale fringed edge, with a faint rib."""
    s, w = attrs[..., 0], attrs[..., 1]
    stations = np.array(PLATES["blade" if tip else "plate"][1])
    rim = np.interp(s, stations[:, 0], stations[:, 1]) - np.abs(w)
    main, light, green = ((66, 142, 184), (124, 184, 208), (86, 134, 122)) if male else ((98, 146, 148), (150, 180, 176), (112, 132, 92))
    colour = mix(np.full((*s.shape, 3), np.array(main, float)), light, 0.75 * step(0.3, 0.75, noise(s * 5 + 3, w * 45, seed)))
    colour = mix(colour, green, 0.65 * step(0.45, 0.95 if tip else 0.0, s) if tip else 0.6 * step(0.45, 0.0, s))
    colour = mix(colour, (54, 92, 104), 0.40 * step(0.008, 0.003, np.abs(w)) * step(0.95, 0.75, s))
    colour = mix(colour, (178, 166, 122), 0.70 * step(0.010, 0.004, rim))
    if tip:
        colour = mix(colour, (178, 166, 122), 0.6 * step(0.94, 1.0, s))
    colour = mix(colour, JOINT[male], 0.85 * step(0.020, 0.010, np.hypot(0.16 * (s - (0.94 if not tip else 9)), w)))
    return colour + ((cell_random(np.floor(s * 24), np.floor(w * DENSITY), seed + 1) - 0.5) * 8)[..., None]


UPPER_JOINTS, LOWER_JOINTS = ((0.292, 0.012, 0.9),), ((0.072, 0.009, 0.8), (0.218, 0.011, 0.9))


def painters(male):
    table = {"top": paint_top, "below": paint_below, "front": paint_front, "arm": paint_arm}
    result = {name: lambda m, f=f: f(m, male) for name, f in table.items()}
    result["hand_out"], result["hand_in"] = (lambda m: paint_hand(m, True, male)), (lambda m: paint_hand(m, False, male))
    for v in (0, 1):
        result[f"upper_{v}"] = lambda m, v=v: paint_limb(m[..., 0], m[..., 1], 101 + 10 * v, UPPER_JOINTS, male, hip=0.12)
        result[f"lower_{v}"] = lambda m, v=v: paint_limb(m[..., 0], m[..., 1], 121 + 10 * v, LOWER_JOINTS, male, tip=0.385)
    result["stub"] = lambda m: paint_limb(m[..., 0], m[..., 1], 141, ((0.140, 0.010, 0.8), (0.200, 0.010, 0.9)), male, hip=0.05)
    result["plate"], result["blade"] = (lambda m: paint_plate(m, 151, False, male)), (lambda m: paint_plate(m, 161, True, male))
    return result


def paint(model, male):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"eye": ([0, 0.3, 0.8, 1], [(118, 112, 92), (70, 64, 52), (40, 36, 32), (104, 102, 78)]),
             "stalk": ([0, 1], [(176, 170, 142), (136, 134, 106)]),
             "feeler": ([0, 0.5, 1], [(176, 150, 104), (160, 132, 88), (188, 166, 122)]),
             "jaw": ([0, 0.18, 0.24, 0.45, 0.50, 1], [(206, 192, 160), (232, 226, 206), (170, 146, 108), (236, 231, 214), (180, 158, 122), (230, 225, 208)]),
             "thorn": ([0, 0.5, 1], [(238, 214, 176), JOINT[male], (128, 118, 74)])}
    for name, (stops, tones) in fills.items():
        x, y, w, h = PATCHES[name]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = ramp(np.linspace(0, 1, h), stops, tones)[:, None], True
    x, y, w, h = PATCHES["jaw"]
    colour[y + 1:y + h, x] = colour[y + 1:y + h, x + w - 1] = (150, 118, 80)
    x, y, w, h = PATCHES["eye"]
    colour[y + 4, x + 5:x + 8] = (120, 116, 100)  # a glint, so that the eye does not look like a hole
    for island, painter in painters(male).items():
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
        self.feet = {}      # by (number, side): how far a foot is from its resting place, in shares of the carapace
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
STRIDE = 0.8 * STRIDE_TIME * ON_GROUND      # at 0.8 carapace widths per second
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
            pose.shift = np.array([0, 0.090 - 0.070 * flat + 0.008 * sine(phase, beats, 40), 0])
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
    clips["flop"] = make_clip(2.4, 96, flop, ((0, 0, 180), (0, 0.396, 0)))
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    crab = build()
    print(f"{len(crab.faces())} faces, {crab.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", crab.json(bounds=(0.6, 0.4, 0.08)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for ending, sex in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{ending}.png", *(layout_picture(crab) if args.layout else paint(crab, sex)))
    check_layout(crab)
