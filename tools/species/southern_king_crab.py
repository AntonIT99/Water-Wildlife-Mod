"""Southern king crab, centolla (Lithodes santolla): model, texture and animations.

    python tools/species/southern_king_crab.py            writes the asset files
    python tools/species/southern_king_crab.py --layout   writes a texture that shows the layout instead

One with a carapace 14 cm wide at real size, 16 units to the block, so 2.24 units. It stands on the ground, y = 0, on three
pairs of long, slender, arched legs. Like all king crabs it is a relative of the hermit crabs: its last pair of legs is tiny
and lies hidden under the shell, so it is left out here.

All measures below are shares of the width of the carapace: x to the side, y up, and z from the front edge backwards; `place`
turns them into units of the model. Outline, limbs and spines are measured on photographs of living and freshly caught
adults. The shell is shaped like a pear, narrow in front and broadest far behind, and covered all over with strong, pointed
spines of about the same size, as are the limbs. The largest are pyramids of two faces, open below, where nobody looks; along
both flanks of the legs stand rows of them cut out of one sheet each; the small ones are painted.

The body plan is that of the red king crab, whose script lends the turning of the limbs and the skin around them.
Every limb is a chain of stiff pieces. The animations say where feet, body and claws are; `Leg.solve` finds the joints, so
that a foot on the ground stays where it is while the body moves over it.
"""
import argparse

import numpy as np

import animkit
import paintkit
import red_king_crab
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step
from red_king_crab import DENSITY, HAND_UP, ROUND, SIDES, Pose, about, add_roof, add_tube, aim, angles, bump, heading, section, tilt, unit

NAME = "southern_king_crab"
WIDTH, HEIGHT = 512, 256
SIZE = 2.24                 # width of the carapace in units
MIDDLE = 0.52               # where the middle of the shell lies, behind its front edge


def place(x, y, z):
    return SIZE * np.array([x, y, z - MIDDLE])


# ---------------------------------------------------------------------------------------------
# Body. Points of the right half; the left mirrors them.

RIM = {"front": (0, 0.530, 0.050), "socket_in": (0.050, 0.522, 0.058), "socket_out": (0.112, 0.505, 0.090), "lobe": (0.184, 0.487, 0.178),
       "shoulder": (0.300, 0.468, 0.268), "corner": (0.405, 0.452, 0.372), "side": (0.474, 0.442, 0.505), "wide": (0.500, 0.432, 0.660),
       "flank": (0.466, 0.422, 0.808), "rear": (0.366, 0.414, 0.925), "tail": (0.208, 0.408, 0.996), "back": (0, 0.405, 1.004)}
# Stomach, heart and the two gill chambers stand out as swellings of their own, with furrows between them.
DOME = {"n0": (0, 0.660, 0.130), "n1": (0.092, 0.635, 0.165), "n2": (0.176, 0.582, 0.305), "n3": (0.312, 0.600, 0.400), "n4": (0.400, 0.608, 0.555),
        "n5": (0.408, 0.590, 0.745), "n6": (0.288, 0.550, 0.885), "n7": (0, 0.518, 0.930),
        "g0": (0, 0.775, 0.325), "g1": (0.108, 0.742, 0.330), "h0": (0, 0.655, 0.510), "h1": (0.098, 0.636, 0.515),
        "c0": (0, 0.706, 0.635), "b1": (0.250, 0.728, 0.590), "b2": (0.238, 0.680, 0.780), "e0": (0, 0.612, 0.805)}
RIM_TO_DOME = ["n0", "n0", "n1", "n2", "n3", "n3", "n4", "n4", "n5", "n6", "n6", "n7"]
CROWN = ["n0 n1 g1 g0", "n1 n2 g1", "n2 h1 g1", "g0 g1 h1 h0", "n2 n3 b1", "n2 b1 h1", "n3 n4 b1", "n4 n5 b2 b1", "h1 b1 b2", "h0 h1 b2 c0",
         "c0 b2 e0", "n5 n6 b2", "n6 n7 e0 b2"]

# Below: a wall that draws in from the rim, and the breastplate with the tail folded under it.
BELOW = {"u0": (0, 0.405, 0.105), "u1": (0.140, 0.385, 0.185), "u2": (0.290, 0.350, 0.350), "u3": (0.415, 0.335, 0.560), "u4": (0.395, 0.320, 0.790),
         "u5": (0.205, 0.300, 0.930), "u6": (0, 0.295, 0.945),
         "v0": (0, 0.235, 0.180), "v1": (0.112, 0.225, 0.230), "v2": (0.250, 0.205, 0.480), "v3": (0.215, 0.200, 0.735), "v4": (0, 0.200, 0.840)}
RIM_TO_BELOW = ["u0", "u0", "u1", "u1", "u2", "u2", "u3", "u3", "u4", "u4", "u5", "u6"]
BELLY = ["u0 u1 v1 v0", "u1 u2 v2 v1", "u2 u3 v2", "u3 u4 v3 v2", "u4 u5 v3", "u5 u6 v4 v3", "v0 v1 v2", "v0 v2 v3 v4"]
FACING = {"u0 u1 v1 v0"}    # drawn on the texture as seen from the front, like the wall before the cheeks

TOP_CORNER, BELOW_CORNER, FRONT_CORNER = (2 + 62, 0), (130, 0), (198, 4)
CENTRE = np.array([0, 0.44, 0.52])

# Spines that stand on the edge: after which of its points, how far on to the next, height.
RIM_SPINES = [("socket_out", 0.0, 0.105), ("lobe", 0.40, 0.085), ("shoulder", 0.90, 0.095), ("side", 0.60, 0.095), ("wide", 0.70, 0.095),
              ("flank", 0.75, 0.090), ("rear", 0.80, 0.090), ("tail", 0.55, 0.085)]
# Those on the back: x, z, height. All of about the same size, unlike those of the red king crab.
SHELL_SPINES = [(0.055, 0.240, 0.095), (0.128, 0.318, 0.090), (0.052, 0.405, 0.090), (0.275, 0.440, 0.095), (0.195, 0.545, 0.095), (0.325, 0.590, 0.100),
                (0.058, 0.645, 0.090), (0.250, 0.715, 0.095), (0.120, 0.800, 0.085), (0.290, 0.845, 0.085)]

# The same from afar.
FAR_RIM = [(0, 0.525, 0.020), (0.125, 0.500, 0.090), (0.312, 0.465, 0.268), (0.482, 0.442, 0.500), (0.512, 0.425, 0.715), (0.372, 0.414, 0.930), (0, 0.405, 1.004)]
FAR_DOME = {"n0": (0, 0.660, 0.140), "n2": (0.165, 0.615, 0.265), "g0": (0, 0.780, 0.330), "h0": (0, 0.665, 0.515), "b0": (0.265, 0.725, 0.520), "b2": (0.285, 0.680, 0.770), "e0": (0, 0.650, 0.765)}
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


# Corner and size on the texture. The combs are rows of spines cut out of one sheet.
PATCHES = {"eye": (440, 4, 12, 9), "stalk": (440, 16, 12, 6), "feeler": (456, 4, 4, 26), "shell_spine": (464, 4, 9, 14), "limb_spine": (476, 4, 9, 14),
           "comb_1": (308, 194, 96, 12), "comb_2": (308, 210, 96, 12), "comb_3": (308, 226, 72, 11), "comb_4": (308, 241, 72, 11)}


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


def add_spine(mesh, foot, way, height, radius, look, hidden=(0, -1, 0)):
    """A pyramid of three edges, its foot a little under the skin, without the side towards `hidden`. In units of the model."""
    way = unit(way)
    a = -np.asarray(hidden, float)
    a = unit(a - way * np.dot(a, way))
    b = np.cross(way, a)
    foot = np.asarray(foot, float) - 0.25 * radius * way
    ring = [foot + radius * (np.cos(t) * a + np.sin(t) * b) for t in np.radians((-120, 0, 120))]
    tip = foot + (height + 0.25 * radius) * way
    for i in range(2):
        mesh.add([ring[i], ring[i + 1], tip], patch(look, [(0, 1), (1, 1), (0.5, 0)]), inside=foot + 0.2 * height * way, island=look, mirrored=True)


def surface(x, z):
    """Height and normal of the shell at a place of its right half."""
    best = (-1.0, None)
    rim = list(RIM.values())
    faces = [[DOME[n] for n in names.split()] for names in CROWN]
    faces += [[rim[i], rim[i + 1], DOME[RIM_TO_DOME[i + 1]], DOME[RIM_TO_DOME[i]]] for i in range(len(rim) - 1)]
    for p in np.array([face + face[-1:] * (4 - len(face)) for face in faces]):
        for a, b, c in ((p[0], p[1], p[2]), (p[0], p[2], p[3])):
            corners = np.array([[a[0], b[0], c[0]], [a[2], b[2], c[2]], [1, 1, 1]])
            if abs(np.linalg.det(corners)) < 1e-9:
                continue
            share = np.linalg.solve(corners, (x, z, 1))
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
        out = unit((foot - (0, foot[1], 0.55)) * (1, 0, 1)) if name != "socket_out" else np.array([0.35, 0, -1])
        yield foot - 0.008 * out + (0, 0.006, 0), unit(out + (0, 0.35, 0)), height
    for x, z, height in SHELL_SPINES:
        y, normal = surface(x, z)
        yield np.array([x, y, z]), unit(np.array(normal) + (0, 0.55, 0)), height


def add_rostrum(mesh):
    """The beak: a strong spine straight ahead, above it the fork of two that part from one another."""
    add_spine(mesh, place(0, 0.538, 0.085), (0, 0.10, -1), SIZE * 0.150, SIZE * 0.040, "shell_spine")
    for side in (1, -1):
        add_spine(mesh, place(side * 0.020, 0.585, 0.095), (side * 0.42, 0.50, -0.85), SIZE * 0.135, SIZE * 0.032, "shell_spine")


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
            hidden = (way[0] * side, -1, way[2])
            add_spine(mesh, place(*(foot * (side, 1, 1))), way * (side, 1, 1), SIZE * height, SIZE * 0.28 * height, "shell_spine", hidden)
    for side in (1, -1):  # the feelers
        foot, bend = np.array([0.092, 0.462, 0.100]), np.array([0.165, 0.500, -0.120])
        tip = np.array([0.310, 0.575, -0.340])
        wide = np.array([0.012, 0.004, 0.005])
        for a, b, wa, wb, va, vb in ((foot, bend, 1.0, 0.65, 1.0, 0.5), (bend, tip, 0.65, 0.0, 0.5, 0.0)):
            points = [a - wa * wide, a + wa * wide, b + wb * wide, b - wb * wide]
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
    for i, (foot, way, height) in enumerate([(np.array([0.045, 0.545, 0.080]), unit((0.25, 0.25, -1)), 0.130), *spine_places()]):
        if i in FAR_SPINES:  # single triangles, enough to roughen the outline
            edge = i < 9
            for side in (1, -1):
                flip = np.array([side, 1, 1])
                over = 0.42 * height * unit(np.cross(way, (0, 1, 0) if edge else (0, 0, 1)))
                mesh.add([place(*(p * flip)) for p in (foot - over, foot + over, foot + 1.10 * height * way)], patch("shell_spine", [(0, 1), (1, 1), (0.5, 0)]),
                         outward=(0, 1, 0) if edge else (0, 0, -1), island="shell_spine", mirrored=True)


FAR_SPINES = (0, 5, 7, 8, 14)
EYE_ROOT, EYE_TIP = np.array([0.060, 0.488, 0.080]), np.array([0.098, 0.498, 0.022])


def add_eye(mesh, side, far=False):
    """A dark egg on a short stalk, under the beak."""
    foot, tip = place(*(EYE_ROOT * (side, 1, 1))), place(*(EYE_TIP * (side, 1, 1)))
    along = unit(tip - foot)
    a = unit(np.cross(along, (0, 1, 0)))
    b = np.cross(along, a)
    turns = np.radians([45, 135, 225, 315])

    def ring(share, radius):
        return [foot + share * (tip - foot) + SIZE * radius * (np.cos(t) * a + np.sin(t) * b) for t in turns]
    rings = [ring(0, 0.024), ring(0.62, 0.037)]
    for i in range(4):
        j = (i + 1) % 4
        middle = (foot + tip) / 2
        if not far:
            mesh.add([rings[0][i], rings[0][j], rings[1][j], rings[1][i]], patch("stalk", [(0, 1), (1, 1), (1, 0), (0, 0)]), inside=middle, island="stalk", mirrored=True)
        if not far or i < 2:
            mesh.add([rings[1][i], rings[1][j], tip], patch("eye", [(0, 1), (1, 1), (0.5, 0)]), inside=middle, island="eye", mirrored=True)
# ---------------------------------------------------------------------------------------------
# Limbs.

#        hip              heading of the thigh and of the shin, length, height of the knee, thickness
LEGS = {1: ((0.300, 0.360, 0.370), -44, -22, 0.97, 0.880, 0.96),
        2: ((0.360, 0.350, 0.550), -10, 5, 1.03, 0.920, 1.00),
        3: ((0.345, 0.345, 0.725), 28, 42, 1.00, 0.880, 0.98)}
THIGH, SHIN = 1.05, 1.36
UPPER_CORNER, LOWER_CORNER = {1: (4, 124), 2: (4, 160), 3: (4, 196)}, {1: (136, 124), 2: (136, 154), 3: (136, 184)}
UPPER_BREADTH, LOWER_BREADTH = 32, 26


class Leg(red_king_crab.Leg):
    """Finds the joints as that of the red king crab does, with the measures of this one."""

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

    def rings(self):
        """Thigh; then wrist, shin and claw in one, whose narrower beginning stays inside the thigh however the knee bends."""
        s = SIZE * self.thick
        up = np.array([0, 1.0, 0])
        a, b, out = self.axes()
        upper = [section(self.hip + share * (self.knee - self.hip), a, up, s * h, s * w, ROUND) for share, h, w in ((-0.03, 0.066, 0.058), (0.22, 0.090, 0.082), (0.99, 0.084, 0.072))]
        lower = [section(self.knee - 0.030 * s * a, a, up, 0.072 * s, 0.060 * s), section(self.knee + 0.030 * s * unit(a + b), unit(a + 1.6 * b), out, 0.096 * s, 0.086 * s)]
        lower += [section(self.knee + self.shin * share * b + SIZE * self.size * bow * out, unit(b + tilt_ * out), out, s * h, s * w)
                  for share, bow, tilt_, h, w in ((0.270, 0.074, 0.12, 0.082, 0.074), (0.730, 0.066, -0.15, 0.056, 0.049))]
        return upper, lower + [np.repeat([self.foot], 4, axis=0)]


UPPER_SPOTS, LOWER_SPOTS = (0.0, 0.23, 1.04), (0.0, 0.04, 0.37, 0.99, 1.34)
# Spines of a leg: along the piece (share between two of its rings), which edge of the cross-section, height.
THIGH_SPINES, SHIN_SPINES = [(1, 0.36, 0, 0.075), (1, 0.95, 0, 0.095)], [(1, 0.85, 0, 0.085), (1, 0.45, 1, 0.080), (1, 0.45, 3, 0.080)]


def add_limb_spines(mesh, rings, spines, ahead):
    for i, share, k, height in spines:
        foot = rings[i][k] + share * (rings[i + 1][k] - rings[i][k])
        middle = rings[i].mean(axis=0) + share * (rings[i + 1].mean(axis=0) - rings[i].mean(axis=0))
        way = unit(foot - middle)
        add_spine(mesh, foot - 0.012 * SIZE * way, unit(way + 0.45 * unit(ahead)), SIZE * (height + 0.012), SIZE * 0.027, "limb_spine", ahead)


def add_comb(mesh, look, start, end, middle, ahead):
    """A row of spines along one flank of a leg. Its teeth lean towards the tip and a little upwards."""
    out = unit((start + end) / 2 - middle)
    way = SIZE * 0.088 * unit(out + (0, 0.30, 0) + 0.35 * unit(ahead))
    foot = 0.12 * way
    mesh.add([start - foot, end - foot, end - foot + way, start - foot + way], patch(look, [(0, 1), (1, 1), (1, 0), (0, 0)]), outward=(0, 1, 0), island=look, mirrored=True)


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
    for k, look in ((1, 1), (-1, 2)):
        add_comb(thigh, f"comb_{look}", upper[1][k], upper[2][k], (upper[1].mean(axis=0) + upper[2].mean(axis=0)) / 2, a)
        add_comb(shin, f"comb_{look + 2}", lower[2][k], lower[3][k], (lower[2].mean(axis=0) + lower[3].mean(axis=0)) / 2, b)
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()

    def eaves(ring):
        """They lie lower than the flanks, as nothing closes the roof from below."""
        low = ring[2] if len(ring) == 4 else (ring[2] + ring[3]) / 2
        return np.array([ring[0], ring[1] + 0.62 * (low - ring[0]) / 2, ring[-1] + 0.62 * (low - ring[0]) / 2])
    add_roof(thigh, f"upper_{number}", [eaves(upper[1] + 1.1 * (upper[0].mean(axis=0) - upper[1].mean(axis=0))), eaves(upper[2] + 0.05 * SIZE * a)], (0.0, 1.04), UPPER_CORNER[number], UPPER_BREADTH)
    add_roof(shin, f"lower_{number}", [eaves(lower[1] - 0.10 * SIZE * a), eaves(lower[3]), lower[4][:3]], (0.04, 0.99, 1.34), LOWER_CORNER[number], LOWER_BREADTH)
    # one comb for each piece is enough to keep the limbs prickly
    add_comb(thigh, "comb_1", upper[1][1], upper[2][1], (upper[1].mean(axis=0) + upper[2].mean(axis=0)) / 2, a)
    add_comb(shin, "comb_4", lower[2][-1], lower[3][-1], (lower[2].mean(axis=0) + lower[3].mean(axis=0)) / 2, b)


# A claw: arm and wrist are one piece, the hand with its fixed finger another, the movable finger the third.
class Build:
    """Joints and measures of one claw. Hand and fingers: along, upper and lower edge, half thickness."""

    def __init__(self, look, elbow, wrist, along, thick, palm, fixed, fixed_tip, moving, moving_tip, arm, hands):
        self.look, self.elbow, self.wrist, self.along, self.thick = look, elbow, wrist, unit(along), thick
        self.palm, self.fixed, self.fixed_tip, self.moving, self.moving_tip = palm, fixed, fixed_tip, moving, moving_tip
        self.arm_corner, self.hand_corners = arm, hands
        self.top = max(p[1] for p in (*palm, *moving)) + 0.01
        self.length = fixed_tip[0]

    def palm_line(self, share):
        """Heights between the lower (0) and the upper edge (1) of the palm, at its rings."""
        return [p[2] + share * (p[1] - p[2]) for p in self.palm]


SHOULDER = (0.190, 0.350, 0.240)
ARM_SPOTS, ARM_BREADTH = (0.0, 0.36, 0.52, 0.72), 28
BUILDS = {1: Build("right", (0.455, 0.455, -0.100), (0.420, 0.420, -0.295), (-0.62, -0.42, -0.50), 0.92,
                   [(-0.028, 0.062, -0.062, 0.056), (0.110, 0.112, -0.102, 0.086), (0.235, 0.098, -0.100, 0.070)],
                   [(0.215, -0.004, -0.098, 0.054), (0.380, -0.026, -0.086, 0.036)], (0.510, -0.024),
                   [(0.205, 0.096, 0.006, 0.050), (0.380, 0.088, 0.002, 0.036)], (0.522, -0.002), (308, 124), {"out": (252, 4), "in": (340, 4)}),
          -1: Build("left", (0.425, 0.445, -0.070), (0.400, 0.410, -0.235), (-0.58, -0.44, -0.55), 0.80,
                    [(-0.024, 0.048, -0.048, 0.044), (0.085, 0.074, -0.068, 0.058), (0.180, 0.066, -0.068, 0.048)],
                    [(0.165, -0.004, -0.067, 0.038), (0.330, -0.020, -0.062, 0.026)], (0.460, -0.020),
                    [(0.155, 0.065, 0.004, 0.034), (0.330, 0.062, 0.000, 0.026)], (0.468, -0.002), (308, 156), {"out": (252, 44), "in": (340, 44)})}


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
    add_limb_spines(arm, rings, [(1, 0.45, 0, 0.080), (1, 0.70, 1, 0.080), (2, 0.60, 0, 0.075)], b * claw.flip)
    for at, height in ((0.045, 0.075), (0.120, 0.080), (0.200, 0.070)) if claw.side > 0 else ((0.045, 0.070), (0.130, 0.070)):
        top = np.interp(at, [p[0] for p in b_.palm], [p[1] for p in b_.palm])
        add_spine(hand, claw.at(at, top - 0.012, 0), (claw.up + 0.35 * claw.along) * claw.flip, SIZE * height, SIZE * 0.026, "limb_spine", claw.along * claw.flip)

    far_arm, far_hand, far_finger = (model.far.setdefault(name, Mesh()) for name in names)
    add_tube(far_arm, island, [rings[0], rings[2], rings[3]], [ARM_SPOTS[i] for i in (0, 2, 3)], b_.arm_corner, ARM_BREADTH, False)
    skin(far_hand, [diamond(*p) for p in (b_.palm[0], b_.palm[1], (b_.palm[2][0], -0.004, b_.palm[2][2], b_.palm[2][3]))] + [[(*b_.fixed_tip, 0)] * 4], far=True)
    for thick in (0.6, -0.6):
        points = [(b_.palm[1][0], b_.palm[1][1], 0), (*b_.moving_tip, 0), (b_.moving[0][0], 0.004, thick * b_.moving[0][3])]
        uvs, name = seen(points)
        far_finger.add([claw.at(*p) for p in points], uvs, outward=claw.out * claw.flip * np.sign(thick), island=name, mirrored=True)


BODY = place(0, 0.40, 0.52)     # what the body turns about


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
# Painting. Living ones are orange-red to crimson, with a rosy bloom between the spines and orange spines with pale points.

SHELL = [(134, 32, 27), (166, 46, 31), (194, 61, 37), (210, 82, 49), (220, 110, 78)]
SPINE = {"foot": (112, 22, 24), "body": (226, 100, 50), "tip": (246, 184, 120)}


def outline():
    """The edge of the right half as (x, z), without the spines."""
    return [(p[0], p[2]) for p in RIM.values()]


def line(x, z, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, z, points)[0])


def small_spines():
    """The spines between the large ones, which are only painted: across, along, radius. Scattered evenly, but not in rows."""
    random = np.random.default_rng(5)
    large = [(foot[0], foot[2]) for foot, _, _ in spine_places()]
    placed = []
    for x, z in random.uniform((0, 0.12), (0.49, 0.97), (1500, 2)):
        x = 0.0 if x < 0.022 else x
        inside = x < np.interp(z, [p[1] for p in outline()][:-1], [p[0] for p in outline()][:-1]) - 0.030
        apart = min(np.hypot(x - px, z - pz) for px, pz in large) > 0.050 and all(np.hypot(x - px, z - pz) > 0.066 for px, pz, _ in placed)
        if inside and apart and (x == 0 or x > 0.034):
            placed.append((x, z, 0.0115 + 0.004 * random.random()))
    return placed


def spots(colour, x, y, places, strength=1.0, rise=None):
    """Painted spines: a dark ring at the foot, an orange cone and a pale point. `rise` is the height above that of each
    place, so that they stay round where the shell is steep."""
    for i, (px, py, size) in enumerate(places):
        near = np.hypot(x - px, y - py) if rise is None else np.sqrt((x - px) ** 2 + (y - py) ** 2 + rise[i] ** 2)
        colour = mix(colour, SPINE["foot"], 0.55 * strength * step(2.4 * size, 1.2 * size, near))
        colour = mix(colour, SPINE["body"], 0.75 * strength * step(1.35 * size, 0.70 * size, near))
        colour = mix(colour, SPINE["tip"], 0.42 * strength * step(0.55 * size, 0.25 * size, near))
    return colour


def paint_top(attrs):
    x, z = attrs[..., 0], attrs[..., 2]
    side = np.abs(x)
    wobble = 0.022 * (noise(side * 18 + 3, z * 18, 205) - 0.5)
    tone = 0.45 + 0.60 * (0.6 * noise(x * 6 + 20, z * 6 + 9, 211) + 0.4 * noise(x * 14 + 40, z * 14, 212) - 0.5)
    swelling = np.maximum.reduce([step(0.22, 0.03, np.hypot((side - 0.26) * 0.9, (z - 0.60) * 0.75)), step(0.16, 0.03, np.hypot(side, z - 0.29)), 0.7 * step(0.08, 0.02, np.hypot(side, z - 0.63))])
    edge, _ = polyline_distance(side, z, outline())
    colour = ramp(tone + 0.22 * swelling - 0.12 * step(0.12, 0.05, edge), [0.10, 0.32, 0.54, 0.78, 1.0], SHELL)
    colour = mix(colour, (212, 112, 104), 0.40 * swelling * step(0.38, 0.68, noise(x * 5 + 9, z * 5 + 4, 218)))    # the rosy bloom
    stomach = [(0.180, 0.205), (0.172, 0.315), (0.140, 0.430), (0.098, 0.515), (0, 0.517)]
    gills = [(0.098, 0.515), (0.108, 0.610), (0.082, 0.730), (0.052, 0.850), (0.045, 0.985)]
    for points, width, depth in ((stomach, 0.042, 0.62), (gills, 0.030, 0.42), ([(0.172, 0.315), (0.235, 0.335), (0.290, 0.300)], 0.030, 0.40)):
        colour = mix(colour, (104, 22, 28), depth * line(side + wobble, z + wobble, points, width))
    colour = mix(colour, (236, 168, 128), 0.34 * line(side + wobble, z + wobble, [(0.290, 0.300), (0.235, 0.335), *stomach[1:4]], 0.013))   # pale seams
    colour = mix(colour, (232, 160, 118), 0.50 * step(0.024, 0.010, np.hypot(side - 0.100, z - 0.515)))
    small = small_spines()
    colour = spots(colour, side, z, small, 0.95, [attrs[..., 1] - surface(px, pz)[0] for px, pz, _ in small])
    for foot, _, _ in spine_places():
        colour = mix(colour, SPINE["foot"], 0.62 * step(0.062, 0.030, np.hypot(side - foot[0], z - foot[2])))
    colour = mix(colour, (222, 112, 70), 0.55 * step(0.018, 0.006, edge))
    grain = cell_random(np.floor(x * DENSITY + 200), np.floor(z * DENSITY), 237)
    return colour + ((grain > 0.86) * 8.0 - (grain < 0.14) * 6.0)[..., None]


def pearls(colour, x, y, area, seed):
    """Pale warts on the wall under the edge of the shell, in a loose grid."""
    gx, gy = x / 0.052, y / 0.052
    ix, iy = np.floor(gx), np.floor(gy)
    near = np.hypot(gx - ix - 0.3 - 0.4 * cell_random(ix, iy, seed), gy - iy - 0.3 - 0.4 * cell_random(ix, iy, seed + 1))
    return mix(colour, (246, 206, 172), 0.80 * area * step(0.30, 0.16, near) * (cell_random(ix, iy, seed + 2) > 0.25))


def paint_below(attrs):
    """Whitish yellow; the wall under the edge red with pale warts; the broad tail folded over the breastplate."""
    x, y, z = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    colour = mix(np.full((*x.shape, 3), (242, 226, 190.0)), (234, 200, 150), noise(x * 10, z * 10, 251))
    flat = step(0.30, 0.25, y)
    for at in (0.38, 0.52, 0.66):  # plates, one for each pair of legs
        colour = mix(colour, (190, 118, 80), 0.50 * (1 - step(0.24, 0.29, y)) * line(x, z, [(0.10, at + 0.03), (0.30, at - 0.03)], 0.014))
    half = np.interp(z, (0.41, 0.46, 0.62, 0.78, 0.89), (0.02, 0.090, 0.160, 0.165, 0.110))
    tail = (z > 0.415) & (x < half) & (y < 0.31)
    colour = mix(colour, (236, 168, 124), 0.62 * tail)
    colour = mix(colour, (168, 80, 56), 0.65 * (z > 0.405) * (y < 0.31) * step(0.014, 0.005, np.abs(x - half)))
    for at in (0.50, 0.58, 0.66, 0.74, 0.82):
        colour = mix(colour, (196, 100, 70), 0.55 * tail * step(0.012, 0.004, np.abs(z - at + 0.12 * x)))
    wall = step(0.350, 0.415, y + 0.05 * (noise(x * 16, z * 16, 253) - 0.5))
    colour = mix(colour, mix(np.full((*x.shape, 3), (206, 92, 60.0)), (170, 52, 40), noise(x * 14, z * 14, 254)), 0.92 * wall)
    colour = pearls(colour, x + z, z - x, step(0.345, 0.365, y) * step(0.430, 0.415, y), 260)
    colour = mix(colour, (236, 166, 112), 0.40 * step(0.32, 0.35, y) * step(0.39, 0.36, y) * (1 - 0.5 * flat))
    grain = cell_random(np.floor(x * DENSITY), np.floor(z * DENSITY), 255)
    return colour * (1 + 0.05 * (grain - 0.5))[..., None]


def paint_front(attrs):
    """The face: a pair of jointed, reddish jaws, pale cheeks with warts, and the shadow under the beak."""
    x, y = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (234, 176, 128)), (218, 130, 88), noise(x * 14, y * 14, 261))
    low = step(0.430, 0.230, y)     # 0 at the root of the jaws, 1 at their lower end
    jaw = np.abs(x - 0.044) / (0.042 - 0.016 * low)
    jaws = step(1.10, 0.85, jaw) * (y < 0.440)
    colour = mix(colour, (138, 44, 36), 0.60 * step(0.130, 0.090, x) * (y < 0.440))   # the shade they lie in
    colour = mix(colour, ramp(low, [0, 0.45, 1], [(196, 72, 50), (226, 124, 78), (242, 196, 144)]), 0.95 * jaws)
    colour = mix(colour, (156, 54, 42), 0.45 * jaws * step(0.014, 0.005, np.abs(y - 0.335 - 0.25 * x)))
    colour = mix(colour, (170, 84, 58), 0.40 * line(x, y, [(0.130, 0.300), (0.20, 0.360), (0.29, 0.385)], 0.014))
    colour = mix(colour, (240, 214, 170), 0.75 * step(0.275, 0.240, y))
    colour = mix(colour, (176, 52, 38), 0.88 * step(0.405, 0.455, y + 0.04 * (noise(x * 20, y * 20, 262) - 0.5)))
    colour = pearls(colour, x, y, step(0.145, 0.165, x) * step(0.375, 0.395, y), 270)
    return mix(colour, (72, 18, 20), 0.75 * step(0.058, 0.030, np.hypot(x - 0.070, y - 0.486)))  # the eye's socket


LEG_COLOURS = [(182, 53, 35), (188, 57, 37), (192, 65, 42), (226, 134, 90), (244, 222, 180)]


def paint_limb(s, q, seed, joints, rows, tip=None):
    """Orange-red above and on the flanks, yellowish below; pale at the joints. q: 0 at the upper edge, 1 at the lower."""
    cloud = noise(s * 8 + 5, q * 3, seed)
    colour = ramp(q + 0.12 * (cloud - 0.5), [0.0, 0.25, 0.54, 0.72, 0.88], LEG_COLOURS)
    colour = mix(colour, (138, 32, 30), 0.45 * step(0.52, 0.80, noise(s * 11 + 3, q * 4, seed + 1)) * step(0.60, 0.45, q))
    colour = mix(colour, (210, 96, 80), 0.34 * step(0.50, 0.25, cloud) * step(0.45, 0.30, q))
    for at, width, strength in joints:
        near = np.abs(s - at + 0.02 * (noise(s * 6, q * 6, seed + 4) - 0.5))
        colour = mix(colour, (238, 164, 112), strength * step(width, 0.45 * width, near))
        colour = mix(colour, (120, 28, 28), 0.55 * strength * step(0.012, 0.004, near))
    for row, start, end, gap, size in rows:  # rows of painted spines, those of one row evenly spaced
        for i, at in enumerate(np.arange(start, end, gap)):
            places = [(at + 0.024 * (cell_random(i, int(row * 100), seed) - 0.5), 0.26 * (row + 0.05 * (cell_random(i, int(row * 100), seed + 9) - 0.5)), size)]
            colour = spots(colour, s, 0.26 * q, places, 0.95)
    if tip is not None:
        colour = mix(colour, (214, 104, 58), 0.55 * step(tip - 0.32, tip - 0.18, s))
        colour = mix(colour, (238, 178, 104), 0.65 * step(tip - 0.18, tip - 0.10, s))
        colour = mix(colour, (70, 34, 28), 0.85 * step(tip - 0.07, tip - 0.03, s))
    grain = cell_random(np.floor(s * DENSITY), np.floor(q * 30), seed + 6)
    return colour + ((grain > 0.88) * 8.0 - (grain < 0.12) * 6.0)[..., None]


def paint_hand(attrs, outer, build):
    """Red with orange spines above, yellowish below and inside; the fingers cream to orange with dark tips."""
    a, b, moving = attrs[..., 0], attrs[..., 1], attrs[..., 3] > 0.5
    size = build.length
    at, top, low, _ = np.transpose(build.palm)
    top, low = np.interp(a, at, top), np.interp(a, at, low)
    height = np.clip((b - low) / (top - low), 0, 1)
    cloud = noise(a * 12, b * 12, 271 if outer else 272)
    back = ramp(cloud, [0.2, 0.5, 0.8], [(152, 38, 32), (176, 50, 38), (198, 76, 54)])
    front = mix(np.full((*a.shape, 3), (244, 212, 160)), (232, 168, 108), cloud)
    share = height + 0.26 * (cloud - 0.5)
    colour = mix(front, back, step(0.12, 0.30, share) if outer else step(0.30, 0.52, share))
    knuckle = build.palm[2][0]
    if outer:
        rows = [(at_, np.interp(at_, at, build.palm_line(row)), 0.013) for row, start in ((0.80, 0.02), (0.54, 0.055), (0.28, 0.02)) for at_ in np.arange(start, knuckle - 0.015, 0.068)]
        colour = spots(colour, a, b, rows, 0.95)
    pale = step(knuckle - 0.09 * size, knuckle + 0.10 * size, a + 0.05 * size * (cloud - 0.5))
    colour = mix(colour, (244, 210, 150), 0.90 * pale)
    colour = mix(colour, (220, 110, 62), 0.65 * pale * step(0.55, 1.0, height) * moving * step(size, 0.55 * size, a))
    # the gap between the fingers, with blunt teeth along both edges
    cut = np.interp(a, (build.fixed[0][0], build.fixed[1][0], size), (build.fixed[0][1], build.fixed[1][1], build.fixed_tip[1]))
    over = np.interp(a, (build.moving[0][0], build.moving[1][0], build.moving_tip[0]), (build.moving[0][2], build.moving[1][2], build.moving_tip[1]))
    near = np.where(a > knuckle, np.where(moving, np.abs(b - over), np.abs(b - cut)), 1)
    colour = mix(colour, (198, 128, 84), 0.55 * step(0.020, 0.008, near) * (np.floor(a / size * 14) % 2 == 0))
    colour = mix(colour, (58, 34, 30), 0.88 * step(0.87 * size, 0.94 * size, a + 0.03 * size * (cloud - 0.5)))
    colour = mix(colour, (238, 168, 108), 0.7 * step(0.025, -0.005, a))
    grain = cell_random(np.floor(a * DENSITY + 9), np.floor(b * DENSITY + 99), 277)
    return colour + ((grain > 0.86) * 8.0)[..., None]


UPPER_JOINTS, LOWER_JOINTS = ((0.0, 0.17, 0.75), (1.04, 0.036, 0.6)), ((0.0, 0.05, 0.35), (0.37, 0.030, 0.60), (0.99, 0.030, 0.50))
UPPER_ROWS = ((0.17, 0.20, 1.00, 0.105, 0.013), (0.36, 0.25, 1.00, 0.105, 0.013), (0.56, 0.19, 1.00, 0.105, 0.012))
LOWER_ROWS = ((0.17, 0.11, 0.95, 0.105, 0.012), (0.37, 0.06, 0.95, 0.105, 0.012), (0.58, 0.11, 0.95, 0.105, 0.011))


def painters():
    result = {"top": paint_top, "below": paint_below, "front": paint_front}
    for n in LEGS:
        result[f"upper_{n}"] = lambda m, n=n: paint_limb(m[..., 0], m[..., 1], 301 + 10 * n, UPPER_JOINTS, UPPER_ROWS)
        result[f"lower_{n}"] = lambda m, n=n: paint_limb(m[..., 0], m[..., 1], 351 + 10 * n, LOWER_JOINTS, LOWER_ROWS, LOWER_SPOTS[-1])
    for build_ in BUILDS.values():
        result[f"{build_.look}_arm"] = lambda m: paint_limb(m[..., 0], m[..., 1], 291, ((0.0, 0.12, 0.80), (0.42, 0.028, 0.5), (0.72, 0.035, 0.7)),
                                                          ((0.17, 0.14, 0.70, 0.095, 0.013), (0.38, 0.19, 0.70, 0.095, 0.013), (0.58, 0.14, 0.70, 0.095, 0.012)))
        for look in ("out", "in"):
            result[f"{build_.look}_hand_{look}"] = lambda m, look=look, b=build_: paint_hand(m, look == "out", b)
    return result


def paint_comb(width, height, seed, gap=11.5):
    """Colour and outline of a row of spines, their points above. Not quite evenly spaced nor equally long."""
    colour, alpha = np.zeros((height, width, 3)), np.zeros((height, width), bool)
    ys, xs = np.mgrid[0:height, 0:width]
    up = (height - 1 - ys) / (height - 1)
    for i in range(int(width / gap)):
        at = (i + 0.5) * gap + 3.0 * (cell_random(i, 1, seed) - 0.5)
        tall = 0.80 + 0.20 * cell_random(i, 2, seed)
        tooth = (np.abs(xs - at) <= np.select([up < 0.30 * tall, up < 0.74 * tall], [2.5, 1.5], 0.5)) & (up <= tall)
        colour[tooth] = ramp(up[tooth] / tall, [0.0, 0.25, 0.65, 0.95], [(150, 38, 32), (196, 66, 38), (228, 116, 58), (252, 218, 166)])
        alpha |= tooth
    return colour, alpha


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"eye": ramp(np.linspace(0, 1, 9), [0, 0.30, 0.48, 0.8, 1], [(26, 18, 20), (34, 24, 24), (140, 108, 78), (168, 134, 98), (120, 74, 54)]),
             "stalk": ramp(np.linspace(0, 1, 6), [0, 1], [(246, 188, 140), (214, 104, 66)]),
             "feeler": ramp(np.linspace(0, 1, 26), [0, 0.6, 1], [(244, 170, 100), (226, 116, 60), (206, 84, 50)]),
             "shell_spine": ramp(np.linspace(0, 1, 14), [0, 0.18, 0.55, 1], [(252, 214, 160), (236, 138, 74), (210, 76, 42), (150, 36, 32)]),
             "limb_spine": ramp(np.linspace(0, 1, 14), [0, 0.22, 0.55, 1], [(254, 226, 178), (238, 148, 80), (212, 82, 46), (160, 42, 34)])}
    for name, rows in fills.items():
        x, y, w, h = PATCHES[name]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = rows[:, None], True
    for number in range(1, 5):
        x, y, w, h = PATCHES[f"comb_{number}"]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = paint_comb(w, h, 400 + number)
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
