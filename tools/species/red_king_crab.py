"""Red king crab (Paralithodes camtschaticus): model, texture and animations.

    python tools/species/red_king_crab.py            writes the asset files
    python tools/species/red_king_crab.py --layout   writes a texture that shows the layout instead

One with a carapace 16 cm wide at real size, 16 units to the block, so 2.56 units. It stands on the ground, y = 0, on three
pairs of stout, arched legs. It is no true crab but a relative of the hermit crabs: its last pair of legs is tiny and lies
hidden under the shell, so it is left out here.

All measures below are shares of the width of the carapace: x to the side, y up, and z from the tip of the rostrum
backwards; `place` turns them into units of the model. Outline and swellings of the carapace, lengths and breadths of the
limbs are measured on photographs of adults from above. Stretched, the legs span five and a half widths. The larger spines are
small cones, the many others are painted. The right claw is the larger one, as nearly always in this family.

Every limb is a chain of stiff pieces. The animations say where feet, body and claws are; `Leg.solve` finds the joints, so
that a foot on the ground stays where it is while the body moves over it.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "red_king_crab"
WIDTH, HEIGHT = 512, 256
SIZE = 2.56                 # width of the carapace in units
MIDDLE = 0.50               # where the middle of the shell lies, behind the tip of the rostrum
DENSITY = 120               # texels to the width of the carapace


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, z):
    return SIZE * np.array([x, y, z - MIDDLE])


# ---------------------------------------------------------------------------------------------
# Body. Points of the right half; the left mirrors them.

RIM = {"front": (0, 0.520, 0.060), "socket_in": (0.055, 0.512, 0.066), "socket_out": (0.128, 0.495, 0.100), "lobe": (0.208, 0.478, 0.200),
       "shoulder": (0.345, 0.460, 0.265), "corner": (0.435, 0.450, 0.360), "side": (0.485, 0.440, 0.490), "wide": (0.500, 0.430, 0.630),
       "flank": (0.468, 0.420, 0.785), "rear": (0.372, 0.412, 0.905), "tail": (0.215, 0.405, 0.975), "back": (0, 0.402, 0.990)}
# The stomach stands highest, in front; behind it a deep furrow, the small swelling of the heart and the broad gill chambers.
DOME = {"n0": (0, 0.670, 0.135), "n1": (0.108, 0.640, 0.170), "n2": (0.205, 0.585, 0.305), "n3": (0.345, 0.620, 0.385), "n4": (0.415, 0.620, 0.545),
        "n5": (0.402, 0.592, 0.725), "n6": (0.290, 0.555, 0.870), "n7": (0, 0.530, 0.920),
        "g0": (0, 0.785, 0.315), "g1": (0.120, 0.750, 0.325), "h0": (0, 0.660, 0.495), "h1": (0.105, 0.642, 0.500),
        "c0": (0, 0.708, 0.620), "b1": (0.250, 0.740, 0.555), "b2": (0.218, 0.685, 0.755), "e0": (0, 0.625, 0.795)}
RIM_TO_DOME = ["n0", "n0", "n1", "n2", "n3", "n3", "n4", "n4", "n5", "n6", "n6", "n7"]
CROWN = ["n0 n1 g1 g0", "n1 n2 g1", "n2 h1 g1", "g0 g1 h1 h0", "n2 n3 b1", "n2 b1 h1", "n3 n4 b1", "n4 n5 b2 b1", "h1 b1 b2", "h0 h1 b2 c0",
         "c0 b2 e0", "n5 n6 b2", "n6 n7 e0 b2"]

# Below: a wall that draws in from the rim, and the breastplate with the tail folded under it.
BELOW = {"u0": (0, 0.400, 0.110), "u1": (0.165, 0.380, 0.180), "u2": (0.325, 0.350, 0.335), "u3": (0.420, 0.335, 0.530), "u4": (0.390, 0.320, 0.770),
         "u5": (0.200, 0.300, 0.920), "u6": (0, 0.295, 0.945),
         "v0": (0, 0.235, 0.180), "v1": (0.130, 0.225, 0.225), "v2": (0.260, 0.205, 0.460), "v3": (0.215, 0.200, 0.725), "v4": (0, 0.200, 0.840)}
RIM_TO_BELOW = ["u0", "u0", "u1", "u1", "u2", "u2", "u3", "u3", "u4", "u4", "u5", "u6"]
BELLY = ["u0 u1 v1 v0", "u1 u2 v2 v1", "u2 u3 v2", "u3 u4 v3 v2", "u4 u5 v3", "u5 u6 v4 v3", "v0 v1 v2", "v0 v2 v3 v4"]
FACING = {"u0 u1 v1 v0"}    # drawn on the texture as seen from the front, like the wall before the cheeks

TOP_CORNER, BELOW_CORNER, FRONT_CORNER = (2 + 62, 0), (130, 0), (198, 4)
CENTRE = np.array([0, 0.44, 0.50])

# Spines that stand out of the outline: x, z, height, how far they lean outwards. Those with z at the edge stand on the rim.
RIM_SPINES = [("socket_out", 0.0, 0.090), ("lobe", 0.45, 0.066), ("shoulder", 0.40, 0.080), ("corner", 0.45, 0.075), ("side", 0.50, 0.080), ("wide", 0.60, 0.075),
              ("flank", 0.70, 0.068)]
SHELL_SPINES = [(0.068, 0.245, 0.080), (0.078, 0.390, 0.070), (0.285, 0.440, 0.080), (0.205, 0.600, 0.078), (0.335, 0.640, 0.074), (0.185, 0.790, 0.064)]

# The same from afar.
FAR_RIM = [(0, 0.515, 0.030), (0.140, 0.490, 0.095), (0.350, 0.460, 0.255), (0.495, 0.440, 0.480), (0.510, 0.425, 0.690), (0.380, 0.412, 0.905), (0, 0.402, 0.990)]
FAR_DOME = {"n0": (0, 0.670, 0.145), "n2": (0.190, 0.620, 0.260), "g0": (0, 0.790, 0.320), "h0": (0, 0.670, 0.500), "b0": (0.275, 0.740, 0.490), "b2": (0.275, 0.685, 0.750), "e0": (0, 0.660, 0.750)}
FAR_RIM_TO_DOME = ["n0", "n2", "b0", "b0", "b2", "b2", "e0"]
FAR_CROWN = ["n0 n2 g0", "g0 n2 b0 h0", "h0 b0 b2 e0"]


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


PATCHES = {"eye": (440, 4, 12, 9), "stalk": (440, 16, 12, 6), "feeler": (456, 4, 4, 26), "shell_spine": (464, 4, 9, 12), "limb_spine": (476, 4, 9, 12)}  # corner and size


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


def add_spine(mesh, foot, way, height, radius, look, sides=3, turn=90.0, near=None):
    """A cone, its foot a little under the skin. Everything in units of the model."""
    way = unit(way)
    a = unit(np.cross(way, (0.31, 0.17, 0.93) if near is None else near))
    b = np.cross(way, a)
    foot = np.asarray(foot, float) - 0.25 * radius * way
    ring = [foot + radius * (np.cos(t) * a + np.sin(t) * b) for t in np.radians(turn + 360.0 * np.arange(sides) / sides)]
    tip = foot + (height + 0.25 * radius) * way
    for i in range(sides):
        mesh.add([ring[i], ring[(i + 1) % sides], tip], patch(look, [(0, 1), (1, 1), (0.5, 0)]), inside=foot + 0.2 * height * way, island=look, mirrored=True)


def surface(x, z):
    """Height and normal of the shell at a place of its right half."""
    best = (-1.0, None)
    for names in CROWN:
        p = np.array([DOME[n] for n in names.split()])
        for i in range(1, len(p) - 1):
            a, b, c = p[0], p[i], p[i + 1]
            share = np.linalg.solve(np.array([[a[0], b[0], c[0]], [a[2], b[2], c[2]], [1, 1, 1]]), (x, z, 1))
            if share.min() > -1e-6:
                normal = np.cross(b - a, c - a)
                best = max(best, (float(share @ (a[1], b[1], c[1])), tuple(unit(normal * np.sign(normal[1])))))
    return best


def spine_places():
    """Foot, direction and height of the spines on the right half, those on the rim first."""
    names = list(RIM)
    for name, share, height in RIM_SPINES:
        a, b = np.array(RIM[name]), np.array(RIM[names[names.index(name) + 1]])
        foot = a + share * (b - a)
        out = unit((foot - (0, foot[1], 0.52)) * (1, 0, 1)) if name != "socket_out" else np.array([0.30, 0, -1])
        yield foot - 0.006 * out + (0, 0.004, 0), unit(out + (0, 0.45, 0)), height
    for x, z, height in SHELL_SPINES:
        y, normal = surface(x, z)
        yield np.array([x, y, z]), unit(np.array(normal) + (0, 0.5, 0)), height


def add_rostrum(mesh, far=False):
    """The beak: a strong spine forward, and one that stands on its back, with one to either side."""
    add_spine(mesh, place(0, 0.535, 0.085), (0, 0.16, -1), SIZE * 0.130, SIZE * 0.040, "shell_spine", 3 if far else 4, 90, near=(1, 0, 0))
    if not far:
        add_spine(mesh, place(0, 0.600, 0.095), (0, 0.75, -0.75), SIZE * 0.075, SIZE * 0.028, "shell_spine")
        for side in (1, -1):
            add_spine(mesh, place(side * 0.060, 0.560, 0.088), (side * 0.40, 0.55, -0.75), SIZE * 0.070, SIZE * 0.027, "shell_spine")


def add_body(mesh):
    rim = list(RIM.values())
    for i in range(len(rim) - 1):
        add_plate(mesh, "top", [rim[i], rim[i + 1], DOME[RIM_TO_DOME[i + 1]], DOME[RIM_TO_DOME[i]]], outward=(0, 1, 0))
        add_plate(mesh, "front" if i < 4 else "below", [rim[i], rim[i + 1], BELOW[RIM_TO_BELOW[i + 1]], BELOW[RIM_TO_BELOW[i]]])
    for names in CROWN:
        add_plate(mesh, "top", [DOME[n] for n in names.split()], outward=(0, 1, 0))
    for names in BELLY:
        add_plate(mesh, "front" if names in FACING else "below", [BELOW[n] for n in names.split()])
    add_rostrum(mesh)
    for foot, way, height in spine_places():
        for side in (1, -1):
            add_spine(mesh, place(*(foot * (side, 1, 1))), way * (side, 1, 1), SIZE * height, SIZE * 0.36 * height, "shell_spine")
    for side in (1, -1):  # the feelers, the stem of two crossed sheets
        foot, bend = np.array([0.108, 0.455, 0.105]), np.array([0.190, 0.500, -0.120])
        tip = np.array([0.330, 0.590, -0.330])
        wide, high = np.array([0.013, 0, 0.005]), np.array([0, 0.013, 0])
        for across, pieces in ((wide, 2), (high, 1)):
            for a, b, wa, wb, va, vb in ((foot, bend, 1.0, 0.65, 1.0, 0.5), (bend, tip, 0.65, 0.0, 0.5, 0.0))[:pieces]:
                points = [a - wa * across, a + wa * across, b + wb * across, b - wb * across]
                mesh.add([place(*(p * (side, 1, 1))) for p in points], patch("feeler", [(0, va), (1, va), (1, vb), (0, vb)]), outward=(0, 1, 0.4), island="feeler", mirrored=True)


def add_far_body(mesh):
    for i in range(len(FAR_RIM) - 1):
        add_plate(mesh, "top", [FAR_RIM[i], FAR_RIM[i + 1], FAR_DOME[FAR_RIM_TO_DOME[i + 1]], FAR_DOME[FAR_RIM_TO_DOME[i]]], far=True, outward=(0, 1, 0))
    for names in FAR_CROWN:
        add_plate(mesh, "top", [FAR_DOME[n] for n in names.split()], far=True, outward=(0, 1, 0))
    below = [BELOW[n] for n in ("v0", "v2", "v3", "v4")]
    add_plate(mesh, "front", [FAR_RIM[0], FAR_RIM[2], BELOW["v2"], below[0]], far=True)
    for i, end, a, b in ((2, 4, 1, 1), (4, 5, 1, 2), (5, 6, 2, 3)):
        add_plate(mesh, "below", [FAR_RIM[i], FAR_RIM[end], below[b], below[a]], far=True)
    add_plate(mesh, "below", below, far=True)
    add_rostrum(mesh, far=True)
    for i, (foot, way, height) in enumerate(spine_places()):
        if i in (2, 4, 6, 10):  # single triangles, enough to roughen the outline
            for side in (1, -1):
                flip = np.array([side, 1, 1])
                over = 0.6 * height * unit(np.cross(way, (0, 1, 0) if i < 8 else (0, 0, 1)))
                mesh.add([place(*(p * flip)) for p in (foot - over, foot + over, foot + 1.05 * height * way)], patch("shell_spine", [(0, 1), (1, 1), (0.5, 0)]),
                         outward=(0, 1, 0) if i < 8 else (0, 0, -1), island="shell_spine", mirrored=True)


EYE_ROOT, EYE_TIP = np.array([0.070, 0.480, 0.085]), np.array([0.108, 0.492, 0.030])


def add_eye(mesh, side, far=False):
    """A dark egg on a short stalk, under the beak."""
    foot, tip = place(*(EYE_ROOT * (side, 1, 1))), place(*(EYE_TIP * (side, 1, 1)))
    along = unit(tip - foot)
    a = unit(np.cross(along, (0, 1, 0)))
    b = np.cross(along, a)
    turns = np.radians([45, 135, 225, 315])

    def ring(share, radius):
        return [foot + share * (tip - foot) + SIZE * radius * (np.cos(t) * a + np.sin(t) * b) for t in turns]
    rings = [ring(0, 0.024), ring(0.62, 0.034)]
    for i in range(4):
        j = (i + 1) % 4
        middle = (foot + tip) / 2
        if not far:
            mesh.add([rings[0][i], rings[0][j], rings[1][j], rings[1][i]], patch("stalk", [(0, 1), (1, 1), (1, 0), (0, 0)]), inside=middle, island="stalk", mirrored=True)
        if not far or i < 2:
            mesh.add([rings[1][i], rings[1][j], tip], patch("eye", [(0, 1), (1, 1), (0.5, 0)]), inside=middle, island="eye", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Limbs. Corners of the cross-section: share of the height, share of the breadth, and where on the picture, which
# runs from the upper edge (0) to the lower one (1).

ROUND = [(1.0, 0, 0), (0.38, 1, 0.42), (-0.80, 0.62, 0.86), (-0.80, -0.62, 0.86), (0.38, -1, 0.42)]
FOUR = [(1.0, 0, 0), (-0.10, 1, 0.5), (-1.0, 0, 1), (-0.10, -1, 0.5)]


def section(point, along, up, high, wide, shape=FOUR):
    up = unit(up - along * np.dot(up, along))
    side = np.cross(along, up)
    return np.array([point + h * high * up + w * wide * side for h, w, _ in shape])


def add_tube(mesh, island, rings, spots, corner, breadth, first, shape=FOUR):
    """Skin over rings. `spots` says how far along the limb each ring lies on the texture; across, both sides show the same."""
    count = len(shape)
    for i in range(len(rings) - 1):
        middle = (rings[i].mean(axis=0) + rings[i + 1].mean(axis=0)) / 2
        for k in range(count):
            m = (k + 1) % count
            q, r = shape[k][2], shape[m][2]
            if q == r:
                r = 1.0     # the flat underside
            ends = [(i, k, q), (i + 1, k, q), (i + 1, m, r), (i, m, r)]
            mesh.add([rings[a][c] for a, c, _ in ends], [(corner[0] + spots[a] * DENSITY, corner[1] + s * breadth) for a, _, s in ends], inside=middle,
                     island=island, attrs=[(spots[a], s) for a, _, s in ends], mirrored=bool(not first or 2 * k >= count))


def add_roof(mesh, island, rings, spots, corner, breadth):
    """What is left of a limb from afar: two sheets that show the picture of the upper side."""
    for i in range(len(rings) - 1):
        for k in (1, -1):
            points = [rings[i][0], rings[i + 1][0], rings[i + 1][k], rings[i][k]]
            uvs = [(corner[0] + spots[a] * DENSITY, corner[1] + s * breadth) for a, s in ((i, 0), (i + 1, 0), (i + 1, 0.62), (i, 0.62))]
            mesh.add(points, uvs, inside=(rings[i].mean(axis=0) + rings[i + 1].mean(axis=0)) / 2 - (0, 0.2, 0), island=island, mirrored=True)


#        hip              heading of the thigh and of the shin, length, height of the knee, thickness
LEGS = {1: ((0.345, 0.360, 0.360), -37, -18, 0.97, 0.860, 0.98),
        2: ((0.385, 0.350, 0.530), -4, 9, 1.04, 0.900, 1.02),
        3: ((0.345, 0.345, 0.705), 32, 47, 1.00, 0.860, 0.99)}
THIGH, SHIN = 0.98, 1.24
UPPER_CORNER, LOWER_CORNER = {1: (4, 124), 2: (4, 160), 3: (4, 196)}, {1: (136, 124), 2: (136, 154), 3: (136, 184)}
UPPER_BREADTH, LOWER_BREADTH = 32, 26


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

    def axes(self):
        """Along thigh and shin, and to the outer side of the bow."""
        a, b = unit(self.knee - self.hip), unit(self.foot - self.knee)
        out = np.cross(self.hinge, b)
        return a, b, out if out[1] > 0 else -out

    def rings(self):
        """Thigh; then wrist, shin and claw in one, whose narrower beginning stays inside the thigh however the knee bends."""
        s = SIZE * self.thick
        up = np.array([0, 1.0, 0])
        a, b, out = self.axes()
        upper = [section(self.hip + share * (self.knee - self.hip), a, up, s * h, s * w, ROUND) for share, h, w in ((-0.03, 0.076, 0.066), (0.22, 0.108, 0.099), (0.99, 0.096, 0.080))]
        lower = [section(self.knee - 0.030 * s * a, a, up, 0.082 * s, 0.068 * s), section(self.knee + 0.030 * s * unit(a + b), unit(a + 1.6 * b), out, 0.108 * s, 0.100 * s)]
        lower += [section(self.knee + self.shin * share * b + SIZE * self.size * bow * out, unit(b + tilt_ * out), out, s * h, s * w)
                  for share, bow, tilt_, h, w in ((0.285, 0.072, 0.12, 0.100, 0.088), (0.725, 0.066, -0.15, 0.068, 0.057))]
        return upper, lower + [np.repeat([self.foot], 4, axis=0)]


UPPER_SPOTS, LOWER_SPOTS = (0.0, 0.23, 0.98), (0.0, 0.04, 0.37, 0.91, 1.24)
# Spines of a leg: along the piece (share between two of its rings), which edge of the cross-section, height.
THIGH_SPINES, SHIN_SPINES = [(1, 0.45, 0, 0.050), (1, 0.97, 0, 0.070)], [(1, 0.88, 0, 0.066)]


def add_limb_spines(mesh, rings, spines, ahead):
    for i, share, k, height in spines:
        foot = rings[i][k] + share * (rings[i + 1][k] - rings[i][k])
        middle = rings[i].mean(axis=0) + share * (rings[i + 1].mean(axis=0) - rings[i].mean(axis=0))
        way = unit(foot - middle)
        add_spine(mesh, foot - 0.012 * SIZE * way, unit(way + 0.45 * unit(ahead)), SIZE * (height + 0.012), SIZE * 0.024, "limb_spine")


def add_leg(model, leg):
    first, number = leg.side > 0, leg.number
    upper, lower = leg.rings()
    a, b, _ = leg.axes()
    thigh = model.bone(leg.name, "body", leg.hip)
    shin = model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    add_tube(thigh, f"upper_{number}", upper, UPPER_SPOTS, UPPER_CORNER[number], UPPER_BREADTH, first, ROUND)
    add_tube(shin, f"lower_{number}", lower, LOWER_SPOTS, LOWER_CORNER[number], LOWER_BREADTH, first)
    add_limb_spines(thigh, upper, THIGH_SPINES, a)
    add_limb_spines(shin, lower, SHIN_SPINES, b)
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()

    def eaves(ring):
        """They lie lower than the flanks, as nothing closes the roof from below."""
        low = ring[2] if len(ring) == 4 else (ring[2] + ring[3]) / 2
        return np.array([ring[0], ring[1] + 0.62 * (low - ring[0]) / 2, ring[-1] + 0.62 * (low - ring[0]) / 2])
    add_roof(thigh, f"upper_{number}", [eaves(upper[1] + 1.1 * (upper[0].mean(axis=0) - upper[1].mean(axis=0))), eaves(upper[2] + 0.05 * SIZE * a)], (0.0, 0.98), UPPER_CORNER[number], UPPER_BREADTH)
    add_roof(shin, f"lower_{number}", [eaves(lower[1] - 0.10 * SIZE * a), eaves(lower[3]), lower[4][:3]], (0.04, 0.91, 1.24), LOWER_CORNER[number], LOWER_BREADTH)


# A claw: arm and wrist are one piece, the hand with its fixed finger another, the movable finger the third.
class Build:
    """Joints and measures of one claw. Hand and fingers: along, upper and lower edge, half thickness."""

    def __init__(self, look, elbow, wrist, along, thick, palm, fixed, fixed_tip, moving, moving_tip, arm, hands):
        self.look, self.elbow, self.wrist, self.along, self.thick = look, elbow, wrist, unit(along), thick
        self.palm, self.fixed, self.fixed_tip, self.moving, self.moving_tip = palm, fixed, fixed_tip, moving, moving_tip
        self.arm_corner, self.hand_corners = arm, hands
        self.top = max(p[1] for p in (*palm, *moving)) + 0.01
        self.length = fixed_tip[0]


SHOULDER = (0.215, 0.350, 0.235)
HAND_UP = (0.25, 1, -0.45)
ARM_SPOTS, ARM_BREADTH = (0.0, 0.36, 0.52, 0.72), 28
BUILDS = {1: Build("right", (0.500, 0.430, -0.075), (0.455, 0.405, -0.265), (-0.66, -0.34, -0.50), 1.0,
                   [(-0.030, 0.070, -0.070, 0.062), (0.130, 0.120, -0.110, 0.092), (0.275, 0.104, -0.108, 0.076)],
                   [(0.255, -0.004, -0.106, 0.060), (0.410, -0.022, -0.090, 0.042)], (0.545, -0.018),
                   [(0.240, 0.103, 0.006, 0.054), (0.410, 0.094, 0.006, 0.042)], (0.555, 0.000), (308, 124), {"out": (252, 4), "in": (340, 4)}),
          -1: Build("left", (0.470, 0.420, -0.045), (0.435, 0.395, -0.205), (-0.62, -0.36, -0.55), 0.84,
                    [(-0.026, 0.052, -0.052, 0.048), (0.105, 0.084, -0.078, 0.066), (0.215, 0.074, -0.076, 0.055)],
                    [(0.200, -0.004, -0.075, 0.042), (0.345, -0.018, -0.066, 0.030)], (0.475, -0.016),
                    [(0.190, 0.073, 0.004, 0.038), (0.345, 0.066, 0.002, 0.030)], (0.480, 0.000), (308, 156), {"out": (252, 44), "in": (340, 44)})}


class Claw:
    def __init__(self, side):
        self.side, self.build = side, BUILDS[side]
        self.flip = np.array([side, 1, 1])
        self.shoulder, self.elbow, self.wrist = (place(*p) for p in (SHOULDER, self.build.elbow, self.build.wrist))
        self.along = self.build.along
        self.up = unit(np.array(HAND_UP) - self.along * np.dot(HAND_UP, self.along))
        self.out = np.cross(self.up, self.along)  # away from the mouth
        if self.out[2] > 0:
            self.out = -self.out
        self.name = f"claw_{'right' if side > 0 else 'left'}"

    def at(self, a, b, c):
        """A point of the hand: along it, up, and towards its outer face."""
        return (self.wrist + SIZE * (a * self.along + b * self.up + c * self.out)) * self.flip

    def axes(self):
        """Along the hand and towards the movable finger, in the space of the model."""
        return self.along * self.flip, self.up * self.flip

    def reach(self):
        return (self.wrist - self.shoulder) * self.flip


def add_claw(model, claw):
    b_ = claw.build
    names = [claw.name, f"{claw.name}_hand", f"{claw.name}_finger"]
    pivots = (claw.shoulder * claw.flip, claw.wrist * claw.flip, claw.at(b_.moving[0][0] + 0.02, 0.4 * b_.moving[0][1], 0))
    arm, hand, finger = (model.bone(name, parent, pivot) for name, parent, pivot in zip(names, ["body", *names[:2]], pivots))
    t = SIZE * b_.thick
    a, b = unit(claw.elbow - claw.shoulder), unit(claw.wrist - claw.elbow)
    up = np.array([0, 1.0, 0])
    knee = unit(a + b)
    rings = [section(claw.shoulder, a, up, 0.072 * t, 0.062 * t), section(claw.elbow - 0.070 * t * a, a, up, 0.112 * t, 0.092 * t),
             section(claw.elbow + 0.050 * t * knee, knee, up, 0.120 * t, 0.104 * t), section(claw.wrist + 0.012 * SIZE * b, b, up, 0.082 * t, 0.074 * t)]
    rings = [r * claw.flip for r in rings]
    island = f"{b_.look}_arm"
    add_tube(arm, island, rings, ARM_SPOTS, b_.arm_corner, ARM_BREADTH, True)

    def hexagon(at, top, low, thick):
        mid, half = (top + low) / 2, (top - low) / 2
        return [(at, top, 0), (at, mid + 0.42 * half, thick), (at, mid - 0.42 * half, thick), (at, low, 0), (at, mid - 0.42 * half, -thick), (at, mid + 0.42 * half, -thick)]

    def diamond(at, top, low, thick, lean=0.5):
        return [(at, top, 0), (at, low + lean * (top - low), thick), (at, low, 0), (at, low + lean * (top - low), -thick)]

    def seen(points):
        """Where a face of the hand lies on the texture: as seen from the side it is on."""
        look = "out" if np.mean(points, axis=0)[2] > 0 else "in"
        x, y = b_.hand_corners[look]
        return [(x + 5 + p[0] * DENSITY, y + (b_.top - p[1]) * DENSITY) for p in points], f"{b_.look}_hand_{look}"

    def skin(mesh, rings_, far=False, inner=False):
        for r0, r1 in zip(rings_, rings_[1:]):
            middle = claw.at(*((np.mean(r0, axis=0) + np.mean(r1, axis=0)) / 2))
            for i in range(len(r0)):
                j = (i + 1) % len(r0)
                points = [r0[i], r1[i], r1[j], r0[j]]
                uvs, name = seen(points)
                mesh.add([claw.at(*p) for p in points], uvs, inside=middle, island=name, attrs=[(*p, float(inner)) for p in points], mirrored=far)

    palm = [hexagon(*p) for p in b_.palm]
    skin(hand, palm)
    for half in ((0, 1, 2, 3), (3, 4, 5, 0)):
        points = [palm[-1][i] for i in half]
        uvs, name = seen(points)
        hand.add([claw.at(*p) for p in points], [(u - 1.5, v) for u, v in uvs], outward=claw.along * claw.flip, island=name, mirrored=True)
    skin(hand, [diamond(*p) for p in b_.fixed] + [[(*b_.fixed_tip, 0)] * 4])
    skin(finger, [diamond(*p) for p in b_.moving] + [[(*b_.moving_tip, 0)] * 4], inner=True)
    # spines: on the elbow, on the wrist and along the upper edge of the hand
    add_limb_spines(arm, rings, [(1, 0.5, 0, 0.062), (1, 0.6, 1, 0.062), (2, 0.65, 0, 0.052)], b * claw.flip)
    for at, height in ((0.070, 0.055), (0.170, 0.058)) if claw.side > 0 else ((0.085, 0.050),):
        top = np.interp(at, [p[0] for p in b_.palm], [p[1] for p in b_.palm])
        add_spine(hand, claw.at(at, top - 0.012, 0), (claw.up + 0.35 * claw.along) * claw.flip, SIZE * height, SIZE * 0.024, "limb_spine")

    far_arm, far_hand, far_finger = (model.far.setdefault(name, Mesh()) for name in names)
    add_tube(far_arm, island, [rings[0], rings[2], rings[3]], [ARM_SPOTS[i] for i in (0, 2, 3)], b_.arm_corner, ARM_BREADTH, False)
    skin(far_hand, [diamond(*p) for p in (b_.palm[0], b_.palm[1], (b_.palm[2][0], -0.004, b_.palm[2][2], b_.palm[2][3]))] + [[(*b_.fixed_tip, 0)] * 4], far=True)
    for thick in (0.6, -0.6):
        points = [(b_.palm[1][0], b_.palm[1][1], 0), (*b_.moving_tip, 0), (b_.moving[0][0], 0.004, thick * b_.moving[0][3])]
        uvs, name = seen(points)
        far_finger.add([claw.at(*p) for p in points], uvs, outward=claw.out * claw.flip * np.sign(thick), island=name, mirrored=True)


SIDES = (("left", -1), ("right", 1))
BODY = place(0, 0.40, 0.50)     # what the body turns about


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

SHELL = [(76, 32, 40), (98, 42, 50), (118, 55, 62), (138, 74, 80), (158, 98, 102)]
WINE = (70, 26, 34)


def outline():
    """The edge of the right half as (x, z), without the spines."""
    return [(p[0], p[2]) for p in RIM.values()]


def line(x, z, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, z, points)[0])


# Small spines of the shell that are only painted: across, along, radius. After shells seen from above; both sides have them.
SMALL = [(0.000, 0.207, 0.014), (0.131, 0.207, 0.012), (0.000, 0.335, 0.013), (0.145, 0.312, 0.012), (0.045, 0.429, 0.010), (0.000, 0.581, 0.013), (0.055, 0.650, 0.012),
         (0.252, 0.335, 0.012), (0.330, 0.301, 0.013), (0.378, 0.398, 0.014), (0.210, 0.450, 0.012), (0.350, 0.502, 0.014), (0.270, 0.513, 0.012), (0.430, 0.492, 0.012),
         (0.420, 0.592, 0.014), (0.270, 0.681, 0.014), (0.150, 0.681, 0.012), (0.390, 0.697, 0.013), (0.310, 0.760, 0.013), (0.110, 0.781, 0.012), (0.375, 0.791, 0.011),
         (0.255, 0.849, 0.012), (0.130, 0.881, 0.011), (0.000, 0.828, 0.012), (0.055, 0.923, 0.010), (0.200, 0.933, 0.010), (0.300, 0.902, 0.010)]


def spots(colour, x, y, places, dark, light, strength=1.0):
    """Painted spines: a darker foot with a paler point."""
    for px, py, size in places:
        near = np.hypot(x - px, y - py)
        colour = mix(colour, dark, 0.50 * strength * step(2.1 * size, 1.0 * size, near))
        colour = mix(colour, light, 0.72 * strength * step(1.15 * size, 0.45 * size, near))
    return colour


def paint_top(attrs):
    """Dark purplish red, with a violet bloom on the swellings, deep furrows between them and a paler edge."""
    x, z = attrs[..., 0], attrs[..., 2]
    side = np.abs(x)
    wobble = 0.022 * (noise(side * 18 + 3, z * 18, 5) - 0.5)
    tone = 0.45 + 0.60 * (0.6 * noise(x * 6 + 20, z * 6 + 9, 11) + 0.4 * noise(x * 14 + 40, z * 14, 12) - 0.5)
    swelling = np.maximum.reduce([step(0.22, 0.03, np.hypot((side - 0.27) * 0.9, (z - 0.55) * 0.75)), step(0.17, 0.03, np.hypot(side, z - 0.28)), 0.6 * step(0.08, 0.02, np.hypot(side, z - 0.58))])
    edge, _ = polyline_distance(side, z, outline())
    colour = ramp(tone + 0.20 * swelling - 0.10 * step(0.12, 0.05, edge), [0.10, 0.32, 0.54, 0.78, 1.0], SHELL)
    colour = mix(colour, (130, 80, 98), 0.42 * swelling * step(0.35, 0.65, noise(x * 5 + 9, z * 5 + 4, 18)))
    stomach = [(0.212, 0.205), (0.200, 0.305), (0.150, 0.420), (0.105, 0.500), (0, 0.502)]
    gills = [(0.105, 0.500), (0.102, 0.600), (0.070, 0.720), (0.046, 0.840), (0.040, 0.985)]
    for points, width, depth in ((stomach, 0.040, 0.60), (gills, 0.028, 0.40), ([(0.200, 0.305), (0.285, 0.310), (0.345, 0.275)], 0.028, 0.34)):
        colour = mix(colour, WINE, depth * line(side + wobble, z + wobble, points, width))
    colour = mix(colour, (190, 128, 100), 0.24 * line(side + wobble, z + wobble, stomach[2:], 0.016) + 0.24 * line(side + 0.5 * wobble, z, gills, 0.013) * (np.floor(z * 24) % 3 > 0))  # pale seams
    colour = mix(colour, (206, 148, 108), 0.62 * step(0.026, 0.010, np.hypot(side - 0.108, z - 0.500)))   # and the pits where they meet
    colour = spots(colour, side, z, SMALL, (82, 26, 34), (182, 98, 80), 0.9)
    for foot, _, height in spine_places():
        colour = mix(colour, (88, 28, 34), 0.60 * step(0.066, 0.030, np.hypot(side - foot[0], z - foot[2])))
    colour = mix(colour, (166, 92, 74), 0.50 * step(0.020, 0.006, edge))
    grain = cell_random(np.floor(x * DENSITY + 200), np.floor(z * DENSITY), 37)
    return colour + ((grain > 0.86) * 7.0 - (grain < 0.14) * 5.0)[..., None]


def paint_below(attrs):
    """Cream with an orange tinge, the wall under the rim red and spotted; the broad tail folded over the breastplate."""
    x, y, z = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    colour = mix(np.full((*x.shape, 3), (238, 218, 180.0)), (222, 186, 138), noise(x * 10, z * 10, 51))
    flat = step(0.30, 0.25, y)
    for at in (0.36, 0.50, 0.64):  # plates, one for each pair of legs
        colour = mix(colour, (170, 110, 72), 0.55 * (1 - step(0.24, 0.29, y)) * line(x, z, [(0.10, at + 0.03), (0.30, at - 0.03)], 0.014))
    half = np.interp(z, (0.40, 0.44, 0.60, 0.76, 0.88), (0.02, 0.085, 0.165, 0.175, 0.120))
    tail = (z > 0.405) & (x < half) & (y < 0.31)
    colour = mix(colour, (222, 156, 112), 0.60 * tail)
    colour = mix(colour, (142, 78, 58), 0.70 * (z > 0.395) * (y < 0.31) * step(0.014, 0.005, np.abs(x - half)))
    for at in (0.48, 0.56, 0.64, 0.72, 0.80):
        colour = mix(colour, (164, 92, 66), 0.55 * tail * step(0.012, 0.004, np.abs(z - at + 0.12 * x)))
    wall = step(0.355, 0.425, y + 0.05 * (noise(x * 16, z * 16, 53) - 0.5))
    colour = mix(colour, mix(np.full((*x.shape, 3), (170, 88, 72.0)), (128, 58, 58), noise(x * 14, z * 14, 54)), 0.90 * wall)
    colour = mix(colour, (222, 152, 96), 0.45 * step(0.33, 0.36, y) * step(0.40, 0.37, y) * (1 - 0.5 * flat))
    grain = cell_random(np.floor(x * DENSITY), np.floor(z * DENSITY), 55)
    return colour * (1 + 0.05 * (grain - 0.5))[..., None]


def paint_front(attrs):
    """The face: a pair of jointed, reddish jaws, cream cheeks, and the shadow under the beak."""
    x, y = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (226, 178, 124)), (204, 136, 90), noise(x * 14, y * 14, 61))
    low = step(0.430, 0.230, y)     # 0 at the root of the jaws, 1 at their lower end
    jaw = np.abs(x - 0.046) / (0.044 - 0.016 * low)
    jaws = step(1.10, 0.85, jaw) * (y < 0.440)
    colour = mix(colour, (112, 52, 44), 0.60 * step(0.135, 0.095, x) * (y < 0.440))   # the shade they lie in
    colour = mix(colour, ramp(low, [0, 0.45, 1], [(168, 78, 64), (212, 132, 92), (236, 190, 138)]), 0.95 * jaws)
    colour = mix(colour, (138, 62, 52), 0.45 * jaws * step(0.014, 0.005, np.abs(y - 0.335 - 0.25 * x)))
    colour = mix(colour, (150, 88, 62), 0.40 * line(x, y, [(0.140, 0.300), (0.22, 0.360), (0.33, 0.385)], 0.014))
    colour = mix(colour, (234, 204, 152), 0.75 * step(0.275, 0.240, y))
    colour = mix(colour, (124, 54, 54), 0.88 * step(0.415, 0.465, y + 0.04 * (noise(x * 20, y * 20, 62) - 0.5)))
    return mix(colour, (52, 24, 26), 0.75 * step(0.060, 0.030, np.hypot(x - 0.078, y - 0.478)))  # the eye's socket


LEG_COLOURS = [(110, 47, 54), (118, 52, 59), (124, 57, 60), (204, 138, 94), (238, 214, 168)]


def paint_limb(s, q, seed, joints, rows, tip=None):
    """Wine red above and on the flanks, yellowish below; pale at the joints. q: 0 at the upper edge, 1 at the lower."""
    cloud = noise(s * 8 + 5, q * 3, seed)
    colour = ramp(q + 0.12 * (cloud - 0.5), [0.0, 0.25, 0.52, 0.68, 0.84], LEG_COLOURS)
    colour = mix(colour, (84, 34, 43), 0.45 * step(0.52, 0.80, noise(s * 11 + 3, q * 4, seed + 1)) * step(0.60, 0.45, q))
    colour = mix(colour, (138, 86, 100), 0.34 * step(0.50, 0.25, cloud) * step(0.45, 0.30, q))
    for at, width, strength in joints:
        near = np.abs(s - at + 0.02 * (noise(s * 6, q * 6, seed + 4) - 0.5))
        colour = mix(colour, (222, 150, 86), strength * step(width, 0.45 * width, near))
        colour = mix(colour, (86, 34, 38), 0.55 * strength * step(0.012, 0.004, near))
    for row, start, end, gap, size in rows:  # rows of painted spines, those of one row evenly spaced
        for i, at in enumerate(np.arange(start, end, gap)):
            near = np.hypot(s - at - 0.02 * (cell_random(i, int(row * 100), seed) - 0.5), 0.28 * (q - row))
            colour = mix(colour, (76, 28, 36), 0.50 * step(2.2 * size, 1.1 * size, near))
            colour = mix(colour, (216, 146, 104), 0.72 * step(1.25 * size, 0.5 * size, near))
    if tip is not None:
        colour = mix(colour, (188, 92, 62), 0.55 * step(tip - 0.30, tip - 0.16, s))
        colour = mix(colour, (226, 158, 86), 0.65 * step(tip - 0.17, tip - 0.09, s))
        colour = mix(colour, (62, 36, 34), 0.85 * step(tip - 0.07, tip - 0.03, s))
    grain = cell_random(np.floor(s * DENSITY), np.floor(q * 30), seed + 6)
    return colour + ((grain > 0.88) * 7.0 - (grain < 0.12) * 5.0)[..., None]


def paint_hand(attrs, outer, build):
    """Wine red with pale spines above, yellowish below and inside; the fingers cream with dark tips."""
    a, b, moving = attrs[..., 0], attrs[..., 1], attrs[..., 3] > 0.5
    size = build.length
    at, top, low, _ = np.transpose(build.palm)
    top, low = np.interp(a, at, top), np.interp(a, at, low)
    height = np.clip((b - low) / (top - low), 0, 1)
    cloud = noise(a * 12, b * 12, 71 if outer else 72)
    back = ramp(cloud, [0.2, 0.5, 0.8], [(98, 40, 48), (116, 50, 56), (132, 66, 70)])
    front = mix(np.full((*a.shape, 3), (238, 206, 146)), (218, 158, 96), cloud)
    share = height + 0.26 * (cloud - 0.5)
    colour = mix(front, back, step(0.16, 0.34, share) if outer else step(0.26, 0.48, share))
    knuckle = build.palm[2][0]
    if outer:
        gap = 0.075 * size / 0.545
        rows = [(at_, np.interp(at_, build.palm and [p[0] for p in build.palm], [p[2] + row * (p[1] - p[2]) for p in build.palm]), 0.011)
                for row, start in ((0.80, 0.03), (0.56, 0.065), (0.33, 0.03)) for at_ in np.arange(start, knuckle - 0.03, gap)]
        colour = spots(colour, a, b, rows, (76, 28, 36), (224, 158, 112), 0.9)
    pale = step(knuckle - 0.17 * size, knuckle - 0.02 * size, a + 0.05 * size * (cloud - 0.5))
    colour = mix(colour, (240, 212, 160), 0.92 * pale)
    colour = mix(colour, (196, 104, 70), 0.55 * pale * step(0.60, 1.0, height) * moving * step(size, 0.6 * size, a))
    # the gap between the fingers, with blunt teeth along both edges
    cut = np.interp(a, (build.fixed[0][0], build.fixed[1][0], size), (build.fixed[0][1], build.fixed[1][1], build.fixed_tip[1]))
    over = np.interp(a, (build.moving[0][0], build.moving[1][0], build.moving_tip[0]), (build.moving[0][2], build.moving[1][2], build.moving_tip[1]))
    near = np.where(a > knuckle, np.where(moving, np.abs(b - over), np.abs(b - cut)), 1)
    colour = mix(colour, (188, 134, 96), 0.55 * step(0.020, 0.008, near) * (np.floor(a / size * 14) % 2 == 0))
    colour = mix(colour, (70, 44, 40), 0.80 * step(0.955 * size, 0.985 * size, a))
    colour = mix(colour, (228, 160, 96), 0.7 * step(0.025, -0.005, a))
    grain = cell_random(np.floor(a * DENSITY + 9), np.floor(b * DENSITY + 99), 77)
    return colour + ((grain > 0.86) * 7.0)[..., None]


UPPER_JOINTS, LOWER_JOINTS = ((0.0, 0.17, 0.85), (0.98, 0.040, 0.6)), ((0.0, 0.05, 0.35), (0.37, 0.034, 0.65), (0.91, 0.030, 0.55))
UPPER_ROWS = ((0.16, 0.24, 0.92, 0.165, 0.014), (0.50, 0.20, 0.96, 0.125, 0.013))
LOWER_ROWS = ((0.10, 0.12, 0.80, 0.170, 0.012), (0.46, 0.14, 0.90, 0.130, 0.012))


def painters():
    result = {"top": paint_top, "below": paint_below, "front": paint_front}
    for n in LEGS:
        result[f"upper_{n}"] = lambda m, n=n: paint_limb(m[..., 0], m[..., 1], 101 + 10 * n, UPPER_JOINTS, UPPER_ROWS)
        result[f"lower_{n}"] = lambda m, n=n: paint_limb(m[..., 0], m[..., 1], 151 + 10 * n, LOWER_JOINTS, LOWER_ROWS, LOWER_SPOTS[-1])
    for build_ in BUILDS.values():
        result[f"{build_.look}_arm"] = lambda m: paint_limb(m[..., 0], m[..., 1], 91, ((0.0, 0.12, 0.85), (0.42, 0.030, 0.5), (0.72, 0.035, 0.7)),
                                                          ((0.12, 0.16, 0.70, 0.10, 0.012), (0.38, 0.20, 0.70, 0.11, 0.012)))
        for look in ("out", "in"):
            result[f"{build_.look}_hand_{look}"] = lambda m, look=look, b=build_: paint_hand(m, look == "out", b)
    return result


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"eye": ramp(np.linspace(0, 1, 9), [0, 0.35, 0.8, 1], [(110, 84, 66), (76, 56, 48), (46, 34, 34), (96, 54, 46)]),
             "stalk": ramp(np.linspace(0, 1, 6), [0, 1], [(214, 142, 96), (170, 92, 70)]),
             "feeler": ramp(np.linspace(0, 1, 26), [0, 0.6, 1], [(222, 140, 92), (190, 88, 64), (170, 72, 60)]),
             "shell_spine": ramp(np.linspace(0, 1, 12), [0, 0.25, 0.6, 1], [(228, 160, 112), (190, 98, 78), (138, 56, 58), (112, 44, 50)]),
             "limb_spine": ramp(np.linspace(0, 1, 12), [0, 0.35, 0.7, 1], [(246, 214, 156), (228, 160, 100), (166, 84, 68), (126, 52, 58)])}
    for name, rows in fills.items():
        x, y, w, h = PATCHES[name]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = rows[:, None], True
    x, y, w, h = PATCHES["eye"]
    colour[y + 5, x + 4:x + 7] = (124, 112, 104)  # a glint, so that the eye does not look like a hole
    faces = model.faces()
    for island, painter in painters().items():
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
    faces = model.faces()
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


# ---------------------------------------------------------------------------------------------
# Animations. A pose is given in the space of the model: where the body is and how it is turned, where each foot stands,
# and where arms and hands point. `rotations` makes from it what each bone does relative to its parent.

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
    return [Claw(side) for _, side in SIDES]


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
FOLDED = {1: (-34, 38, -80), 2: (-4, 43, -40), 3: (30, 40, 78)}
STRIDE_TIME, ON_GROUND = 1.24, 0.60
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
        pose.shift = np.array([0.012 * sine(phase), 0.010 * sine(phase, 2, 40), 0.008 * sine(phase, 1, 100)])
        pose.turn = tilt(0.8 * sine(phase, 1, 60), 0.7 * sine(phase, 1, 20))
        pick, feel, tap = bump(phase, 0.12, 0.40), bump(phase, 0.55, 0.85), bump(phase, 0.45, 0.62)
        for claw in claws:
            pose.arms[claw.name] = nudge(claw, 2 * pick, 5 * pick, 12 * pick + 2 * feel, 7 * pick) if claw.side > 0 else nudge(claw, 2 * feel, 6 * feel, 13 * feel, 7 * feel)
        early = bump(phase, 0.02, 0.18)
        pose.feet = {"leg_right_2": (0.08 * tap, 0.10 * tap, -0.05 * tap), "leg_left_3": (0, 0.07 * early, 0.05 * early)}
        pose.eyes = {1: tilt(0, 10 * bump(phase, 0.30, 0.42)), -1: tilt(0, -9 * bump(phase, 0.70, 0.80))}
        return pose
    clips["idle"] = make_clip(5.0, 48, idle)

    def walk(way):
        """Sideways, to the left (-1) or right (1). A foot on the ground stays there, so under the body it moves back.
        The outer legs of one side and the middle one of the other take turns with the rest, so that three always carry it."""
        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0.008 * sine(phase, 2, 30), 0.014 * sine(phase, 2, 90), 0])
            pose.turn = tilt(0.8 * sine(phase), way * 1.0 + 0.8 * sine(phase, 1, 90))
            for name, side in SIDES:
                for number in LEGS:
                    at = (phase + 0.5 * ((number + (side > 0)) % 2)) % 1.0
                    if at < ON_GROUND:
                        along, lift = 1 - 2 * at / ON_GROUND, 0.0
                    else:
                        share = (at - ON_GROUND) / (1 - ON_GROUND)
                        along, lift = -np.cos(np.pi * share), np.sin(np.pi * share)
                    pose.feet[f"leg_{name}_{number}"] = (way * along * STRIDE / 2 - side * 0.06, 0.17 * lift, 0)
                pose.eyes[side] = tilt(0, 5 * way)
            for claw in claws:
                swing = 2 * sine(phase, 1, 90 * claw.side)
                pose.arms[claw.name] = nudge(claw, 1 + swing, 1 + swing, 3, 5)
            return pose
        return pose_at
    clips["walk_left"], clips["walk_right"] = (make_clip(STRIDE_TIME, 40, walk(way)) for way in (-1, 1))

    def threat(phase):
        pose = Pose()
        breath = sine(phase)
        pose.shift = np.array([0.012 * sine(phase, 1, 90), 0.090 + 0.010 * breath, 0.05])
        pose.turn = tilt(17 + 1.2 * breath, 0)
        for claw in claws:
            side = claw.side
            wave = sine(phase, 1, 60 + 50 * side)
            first, second = aim(claw, (0.44, 0.34 + 0.03 * wave, -0.83), (0.30, 0.80 + 0.05 * wave, -0.52), (-0.72, 0.60, 0.34))
            pose.arms[claw.name] = first, second, 26 + 4 * wave
        for name, side in SIDES:
            pose.feet[f"leg_{name}_1"] = (side * 0.02, 0, 0.12)
            pose.feet[f"leg_{name}_3"] = (side * 0.04, 0, 0.04)
        return pose
    clips["threat"] = make_clip(3.0, 32, threat)

    def flop(phase):
        pose = Pose()
        pose.shift = np.array([0.006 * sine(phase), -0.185 + 0.004 * sine(phase, 2), 0])
        pose.turn = tilt(0.6 * sine(phase, 1, 60), 0.6 * sine(phase))
        for name, side in SIDES:
            for number in LEGS:
                start = 0.04 + 0.24 * (number - 1) + 0.12 * (side > 0)
                curl = bump(phase, start, start + 0.24)
                out, rise, on = FOLDED[number]
                pose.folded[f"leg_{name}_{number}"] = out, rise + 4 * curl, on + 9 * curl * (1 if number > 2 else -1)
        for claw in claws:
            pose.arms[claw.name] = nudge(claw, -3, -2, 3 + 9 * bump(phase, 0.3 + 0.15 * claw.side, 0.6 + 0.15 * claw.side), 14)
        return pose
    clips["flop"] = make_clip(3.6, 40, flop)
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    crab = build()
    print(f"{len(crab.faces())} faces, {crab.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", crab.json(bounds=(1.0, 0.4, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(crab) if args.layout else paint(crab)))
    check_layout(crab)
