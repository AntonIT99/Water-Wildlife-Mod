"""Atlantic horseshoe crab (Limulus polyphemus): model, texture and animations.

    python tools/species/atlantic_horseshoe_crab.py            writes the three asset files
    python tools/species/atlantic_horseshoe_crab.py --layout   writes a texture that shows the layout instead

An adult 45 cm long from the front edge to the tip of the tail spine, 16 units to the block, so 7.2 units. It stands on
the ground, y = 0, and the middle of its shell, without the tail spine, lies over the origin.

All measures below are shares of the whole length: x to the side, y up, and z from the front edge backwards; `place` turns
them into units of the model. The two shields are height fields, `front_height` and `hind_height`, with ridges and furrows
added at the points of the mesh. The texture is unrolled from the same height fields, so that the steep flanks get as many
texels as the crown.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "atlantic_horseshoe_crab"
WIDTH, HEIGHT = 256, 256
SIZE = 7.2
MIDDLE = 0.305              # half the length of the shell
DENSITY = 230               # texels to the whole length
SIDES = (("left", -1), ("right", 1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, z):
    return SIZE * np.array([x, y, z - MIDDLE])


# ---------------------------------------------------------------------------------------------
# The front shield. Points of the right half; the left mirrors them.

CROWN = 0.25                # how far back the shield is widest
HALF = 0.25                 # half its width there


def front_edge(z):
    """Half the width of the shield behind its widest place."""
    return np.interp(z, (CROWN, 0.30, 0.345, 0.40, 0.455), (HALF, 0.249, 0.242, 0.228, 0.210))


def rim_height(x):
    """The edge is arched in front, where the animal pushes through the sand, and lowest at the sides."""
    return np.interp(np.abs(x), (0, 0.12, 0.22, 0.25), (0.042, 0.032, 0.022, 0.022))


def front_share(x, z):
    """0 on the crown, 1 on the edge."""
    x = np.abs(x)
    before = (np.maximum(CROWN - z, 0) / CROWN) ** 2.15
    return np.where(z < CROWN, ((x / HALF) ** 2.15 + before) ** (1 / 2.15), x / front_edge(z))


def front_height(x, z):
    low = rim_height(x)
    top = np.interp(z, (0.0, 0.16, 0.25, 0.36, 0.455), (0.196, 0.196, 0.194, 0.172, 0.150))
    return low + (top - low) * np.maximum(1 - front_share(x, z) ** 2.5, 0) ** 0.85


def on_front(degrees, share):
    """A point of the front half circle, by its direction from the crown."""
    a = np.radians(degrees)
    s, c = np.sin(a), np.cos(a)
    reach = share / (s ** 2.15 + c ** 2.15) ** (1 / 2.15)
    return HALF * reach * s, CROWN * (1 - reach * c)


TURNS = (0, 19, 38, 56, 73, 90)
FRONT = {}                  # name: (x, z, how much higher than the plain dome)
for _i, _turn in enumerate(TURNS):
    FRONT[f"r{_i}"] = (*on_front(_turn, 1.0), 0)
    FRONT[f"q{_i}"] = (*on_front(_turn, 0.86), 0)
    FRONT[f"s{_i}"] = (*on_front(_turn, 0.65), 0)
FRONT |= {"r6": (0.242, 0.345, 0), "r7": (0.210, 0.455, 0), "q6": (0.207, 0.350, 0), "s6": (0.180, 0.362, 0),
          "in": (0.182, 0.408, -0.014),                                              # inner edge of the swept-back corner
          "o0": (0, 0.135, 0.005), "o1": (0.050, 0.140, 0.001), "o2": (0.102, 0.135, 0.005),  # the side ridges start here
          "o3": (0.138, 0.195, 0.011), "o4": (0.148, 0.262, 0.012), "h2": (0.155, 0.374, 0.004),
          "i0": (0, 0.235, 0.005), "i1": (0.046, 0.240, -0.004), "h1": (0.058, 0.364, -0.003), "h0": (0, 0.360, 0.006)}
FRONT_FACES = [f"r{i} r{i + 1} q{i + 1} q{i}" for i in range(6)] + [f"q{i} q{i + 1} s{i + 1} s{i}" for i in range(6)]
FRONT_FACES += ["r6 r7 q6", "q6 r7 s6", "s6 r7 in", "s6 in h2", "s0 s1 o1 o0", "s1 s2 o2 o1", "s2 s3 o3 o2", "s3 s4 o3", "s4 s5 o4 o3", "s5 s6 h2 o4",
                "o0 o1 i1 i0", "o1 o2 i1", "o2 o3 i1", "o3 o4 i1", "o4 h2 h1 i1", "i0 i1 h1 h0"]


def front_point(name):
    x, z, more = FRONT[name]
    return np.array([x, float(front_height(x, z)) + more, z])


# Below: the turned-in edge, the hollow for the legs, and the body with the hips.
UNDER = {f"d{i}": (*on_front(turn, 0.83)[:1], float(rim_height(on_front(turn, 1)[0])) + 0.026, on_front(turn, 0.83)[1]) for i, turn in enumerate(TURNS)}
UNDER |= {"d6": (0.196, 0.050, 0.360),
          "c0": (0, 0.090, 0.095), "c2": (0.100, 0.118, 0.125), "c4": (0.150, 0.124, 0.225), "c5": (0.146, 0.120, 0.330), "c6": (0.140, 0.106, 0.366),
          "b0": (0, 0.074, 0.130), "b1": (0.040, 0.076, 0.150), "b2": (0.046, 0.074, 0.315), "b3": (0.046, 0.086, 0.360), "b4": (0, 0.074, 0.315), "b5": (0, 0.086, 0.360)}
UNDER_FACES = [f"r{i} r{i + 1} d{i + 1} d{i}" for i in range(6)]
UNDER_FACES += ["r6 r7 d6", "r7 in d6", "in h2 c6 d6", "d0 d1 c0", "d1 d2 c2 c0", "d2 d3 c2", "d3 d4 c4 c2", "d4 d5 c4", "d5 d6 c5 c4", "d6 c6 c5",
                "c0 c2 b1 b0", "c2 c4 b1", "c4 c5 b2 b1", "c5 c6 b3 b2", "b0 b1 b2 b4", "b2 b3 b5 b4"]
WALL_FACES = ["h0 h1 b3 b5", "h1 h2 c6 b3"]     # behind, where the hind shield hides them


def under_point(name):
    return np.array(UNDER[name]) if name in UNDER else front_point(name)


# ---------------------------------------------------------------------------------------------
# The hind shield, hinged below the rear edge of the front one.

HINGE, TAIL_ROOT = (0, 0.150, 0.366), (0, 0.072, 0.572)


def hind_edge(z):
    return np.interp(z, (0.345, 0.385, 0.425, 0.485, 0.545, 0.592, 0.614), (0.158, 0.160, 0.165, 0.150, 0.118, 0.078, 0.052))


def hind_height(x, z):
    low = 0.050
    top = np.interp(z, (0.345, 0.42, 0.49, 0.555, 0.585, 0.614), (0.168, 0.163, 0.141, 0.105, 0.080, 0.062))
    return low + (top - low) * np.maximum(1 - (np.abs(x) / hind_edge(z)) ** 2.0, 0) ** 0.75


HIND = {"a0": (0, 0.345, -0.004), "a1": (0.050, 0.345, -0.005), "a2": (0.105, 0.348, 0.006), "a3": (0.146, 0.362, 0.030),
        "b0": (0, 0.420, 0.006), "b1": (0.052, 0.420, -0.008), "b2": (0.112, 0.422, 0.005),
        "c0": (0, 0.490, 0.006), "c1": (0.045, 0.490, -0.008), "c2": (0.094, 0.492, 0.002),
        "d0": (0, 0.556, 0.004), "d1": (0.032, 0.556, -0.005), "d2": (0.060, 0.556, 0.001),
        "e0": (0.160, 0.385, 0), "e1": (0.165, 0.425, 0), "e2": (0.150, 0.485, 0), "e3": (0.118, 0.545, 0), "e4": (0.078, 0.592, 0),
        "e5": (0.050, 0.614, 0.010), "e6": (0.024, 0.586, -0.003), "e7": (0, 0.582, 0.002)}
HIND_FACES = ["a0 a1 b1 b0", "a1 a2 b2 b1", "a2 a3 e0 b2", "e0 e1 b2", "b0 b1 c1 c0", "b1 b2 c2 c1", "b2 e1 e2 c2", "c0 c1 d1 d0", "c1 c2 d2 d1", "c2 e2 e3 d2",
              "d2 e3 e4", "d2 e4 e5", "d1 d2 e5 e6", "d0 d1 e6 e7"]
HIND_UNDER = {"u0": (0, 0.088, 0.346), "u1": (0.118, 0.088, 0.350), "v0": (0, 0.092, 0.450), "v1": (0.106, 0.090, 0.460), "w0": (0, 0.066, 0.562), "w1": (0.052, 0.066, 0.562)}
HIND_UNDER_FACES = ["e0 e1 v1 u1", "e1 e2 v1", "e2 e3 w1 v1", "e3 e4 w1", "e4 e5 w1", "e5 e6 w0 w1", "e6 e7 w0", "u0 u1 v1 v0", "v0 v1 w1 w0"]


def hind_point(name):
    if name in HIND_UNDER:
        return np.array(HIND_UNDER[name])
    x, z, more = HIND[name]
    return np.array([x, float(hind_height(x, z)) + more, z])


# ---------------------------------------------------------------------------------------------
# Texture places.

def unrolled(height, centre, x, z):
    """Where a point of a height field lies on the texture: in its own direction from the middle, as far as the way over the shell."""
    t = np.linspace(0, 1, 33)
    xs, zs = x * t, centre + (z - centre) * t
    way = np.sum(np.sqrt(np.diff(xs) ** 2 + np.diff(zs) ** 2 + np.diff(height(xs, zs)) ** 2))
    flat = np.hypot(x, z - centre)
    return np.array([x, z - centre]) * (way / flat if flat > 1e-9 else 1.0)


ISLANDS = {"front": (78, 75), "hind": (203, 21), "under": (155, 84), "hind_under": (58, 107), "wall": (2, 236)}
PATCHES = {"eye": (222, 162, 12, 8), "spine": (222, 172, 8, 14), "gill": (222, 188, 28, 14), "tail": (2, 162, 106, 24),
           "upper": (112, 162, 26, 18), "lower": (112, 184, 22, 18), "finger": (138, 184, 12, 8), "blade": (138, 194, 6, 10)}  # corner and size


def even(island, point):
    """Coordinates for grain and clouds: along the shell, so that they are as large on the flanks as on the crown."""
    x, _, z = point
    if island == "front":
        return tuple(unrolled(front_height, CROWN, x, z) + (0, CROWN))
    if island == "hind":
        return tuple(unrolled(hind_height, 0.42, x, z) + (0, 0.42))
    return x, z


def shell_uv(island, point):
    x, y, z = point
    left, top = ISLANDS[island]
    if island == "front":
        return tuple(np.array([left, top]) + DENSITY * unrolled(front_height, CROWN, x, z))
    if island == "hind":
        return tuple(np.array([left, top]) + DENSITY * unrolled(hind_height, 0.42, x, z))
    if island == "under":
        return left + abs(x) * DENSITY, top + z * DENSITY
    if island == "hind_under":
        return left + abs(x) * DENSITY, top + 82 + (z - 0.345) * DENSITY
    return left + abs(x) * DENSITY, top + (0.185 - y) * 0.16 * DENSITY


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


def add_shell(mesh, island, points, up, far=False):
    """A face and its mirror image. The tops have a picture of both sides, the rest one for both."""
    whole = island in ("front", "hind")
    for side in (1, -1):
        there = [np.array(p) * (side, 1, 1) for p in points]
        mesh.add([place(*p) for p in there], [shell_uv(island, p) for p in there], outward=up, island=island,
                 attrs=[(*p, *even(island, p)) for p in there], mirrored=far or (side < 0 and not whole))


UP, DOWN, BACK = (0, 1, 0), (0, -1, 0), (0, 0, 1)


def add_front(mesh):
    for names in FRONT_FACES:
        add_shell(mesh, "front", [front_point(n) for n in names.split()], UP)
    for names in UNDER_FACES:
        add_shell(mesh, "under", [under_point(n) for n in names.split()], DOWN)
    for names in WALL_FACES:
        add_shell(mesh, "wall", [under_point(n) for n in names.split()], BACK)
    for _, side in SIDES:
        add_eye(mesh, side)
        # the small first pair of limbs before the mouth
        root, tip = np.array([0.014, 0.076, 0.150]), np.array([0.012, 0.050, 0.122])
        for a, b in ((-0.007, 0), (0, 0.007)):
            points = [root + (a, -0.006 * (a == 0), 0), root + (b, -0.006 * (b == 0), 0), tip]
            mesh.add([place(*(p * (side, 1, 1))) for p in points], patch("finger", [(0, 0.1), (0, 0.9), (1, 0.5)]), outward=(0, -1, -0.3), island="finger", mirrored=True)


EYE = (0.1375, 0.196), (0.1465, 0.238)      # its front and rear end, on the side ridge


def add_eye(mesh, side, far=False):
    """A flat bean on the outer slope of the side ridge, longer than wide."""
    ends = [np.array([x, 0, z]) for x, z in EYE]
    middle = (ends[0] + ends[1]) / 2

    def lifted(p, more):
        q = p.copy()
        # the ridge of the mesh stands this much over the plain dome, and falls away beside it
        q[1] = float(front_height(p[0], p[2])) + more - 0.004 * far
        return q
    across = np.array([0.010, 0, -0.002])
    front, back = lifted(ends[0], 0.010), lifted(ends[1], 0.010)
    outer, inner = lifted(middle + 1.15 * across, 0.001), lifted(middle - across, 0.012)
    top = lifted(middle + 0.25 * across, 0.0205)
    if far:
        faces = [([front, outer, back, top], [(0, 0.5), (0.5, 1), (1, 0.5), (0.5, 0.3)])]
    else:
        faces = [([front, outer, top], [(0, 0.45), (0.5, 1), (0.5, 0.45)]), ([outer, back, top], [(0.5, 1), (1, 0.45), (0.5, 0.45)]),
                 ([back, inner, top], [(1, 0.45), (0.5, 0), (0.5, 0.45)]), ([inner, front, top], [(0.5, 0), (0, 0.45), (0.5, 0.45)])]
    for points, spots in faces:
        mesh.add([place(*(p * (side, 1, 1))) for p in points], patch("eye", spots), outward=(side, 1, 0), island="eye", mirrored=True)


#          where on the edge, length, heading: 0 to the side, 90 backwards
SPINES = [(0.425, 0.050, 38), (0.452, 0.053, 45), (0.479, 0.051, 51), (0.506, 0.046, 57), (0.532, 0.040, 62), (0.557, 0.034, 66)]


def add_spines(mesh, far=False):
    for number, (z, length, turn) in enumerate(SPINES):
        if far and number % 2:
            continue
        way = np.array([np.cos(np.radians(turn)), -0.04, np.sin(np.radians(turn))])
        across = 0.0088 * np.array([-way[2], 0, way[0]]) * (1.6 if far else 1)
        root = np.array([float(hind_edge(z)) - 0.012, 0.061, z - 0.004])
        tip = root + way * (length + 0.012)
        crest = root + (0, 0.009, 0)
        faces = [([root - across, tip, root + across], [(0, 0), (0.5, 1), (1, 0)])] if far else \
            [([root - across, tip, crest], [(0, 0), (0.5, 1), (0.5, 0)]), ([crest, tip, root + across], [(0.5, 0), (0.5, 1), (1, 0)])]
        for _, side in SIDES:
            for points, spots in faces:
                mesh.add([place(*(p * (side, 1, 1))) for p in points], patch("spine", spots), outward=UP, island="spine", mirrored=True)


# The plates that cover the gills, each hung by its front edge and lying over the root of the next.
GILLS = {"gills_1": (0.356, 0.392), "gills_2": (0.428, 0.462), "gills_3": (0.494, 0.524)}


def gill_height(z):
    return float(np.interp(z, (0.346, 0.450, 0.562), (0.088, 0.090, 0.068)))


def add_gills(model):
    for bone, starts in GILLS.items():
        mesh = model.bone(bone, "abdomen", place(0, gill_height(starts[0]), starts[0]))
        for z in starts:
            wide = np.interp(z, (0.35, 0.45, 0.53), (0.100, 0.092, 0.060))
            end = z + 0.046
            for _, side in SIDES:
                points = [(0, gill_height(z) - 0.003, z), (wide, gill_height(z) - 0.001, z + 0.004), (wide * 0.90, gill_height(end) - 0.012, end - 0.010), (0, gill_height(end) - 0.018, end)]
                mesh.add([place(*(np.array(p) * (side, 1, 1))) for p in points], patch("gill", [(0, 0), (1, 0), (0.92, 0.85), (0, 1)]), outward=DOWN, island="gill", mirrored=True)
        model.far[bone] = Mesh()


# The tail spine has three edges, one of them above. How far back, half width, height over and depth under its middle line.
TAIL = [(0.556, 0.021, 0.016, 0.009), (0.632, 0.0135, 0.014, 0.007), (0.800, 0.0085, 0.009, 0.0045), (1.0, 0, 0, 0)]


def tail_line(z):
    return np.interp(z, (0.556, 0.632, 1.0), (0.074, 0.062, 0.020))


def add_tail(mesh, far=False):
    stations = [TAIL[0], TAIL[1], TAIL[3]] if far else TAIL
    rings = [[np.array(p) for p in ((0, tail_line(z) + up, z), (wide, tail_line(z) - down, z), (-wide, tail_line(z) - down, z))] for z, wide, up, down in stations]
    x, y, w, h = PATCHES["tail"]
    for (a, first), (b, second) in zip(zip([s[0] for s in stations], rings), zip([s[0] for s in stations[1:]], rings[1:])):
        for i, j, low, high in ((0, 1, 0, 0.36), (0, 2, 0.70, 0.34), (1, 2, 0.70, 1.0)):
            if (i, j) == (0, 2):
                low, high = 0.36, 0.70
                corners = [(first[j], a, high), (second[j], b, high), (second[i], b, low), (first[i], a, low)]
            else:
                corners = [(first[i], a, low), (second[i], b, low), (second[j], b, high), (first[j], a, high)]
            middle = (np.mean(first, axis=0) + np.mean(second, axis=0)) / 2
            outward = np.mean([c[0] for c in corners], axis=0) - middle
            mesh.add([place(*p) for p, _, _ in corners], [(x + (s - TAIL[0][0]) * (w - 1) / (1 - TAIL[0][0]), y + q * h) for _, s, q in corners],
                     outward=outward, island="tail", attrs=[(s, q) for _, s, q in corners], mirrored=far)


# ---------------------------------------------------------------------------------------------
# Legs: a stiff piece from the hip to the knee, and one from there to the ground. The first four pairs end in pincers;
# the last, which pushes the animal along, ends in a whorl of blades that spread on the sand.

LEGS = {1: ((0.034, 0.084, 0.166), (0.098, 0.090, 0.118), (0.128, 0, 0.088)), 2: ((0.040, 0.084, 0.202), (0.124, 0.095, 0.166), (0.164, 0, 0.142)),
        3: ((0.042, 0.084, 0.238), (0.132, 0.097, 0.232), (0.177, 0, 0.234)), 4: ((0.042, 0.084, 0.272), (0.128, 0.095, 0.296), (0.172, 0, 0.318)),
        5: ((0.040, 0.082, 0.304), (0.118, 0.083, 0.350), (0.158, 0, 0.392))}


def three(point, along, up, high, wide):
    """A section with an edge above and a flat side below."""
    up = unit(up - along * np.dot(up, along))
    side = np.cross(along, up)
    return [point + high * up, point - 0.6 * high * up + wide * side, point - 0.6 * high * up - wide * side]


class Leg:
    def __init__(self, number, side):
        flip = np.array([side, 1, 1])
        self.number, self.side = number, side
        self.hip, self.knee, self.foot = (place(*p) * flip for p in LEGS[number])
        a, b = self.knee - self.hip, self.foot - self.knee
        self.thigh, self.shin = np.linalg.norm(a), np.linalg.norm(b)
        self.hinge = unit(np.cross(a, b))
        self.name = f"leg_{'right' if side > 0 else 'left'}_{number}"

    def solve(self, foot, hip):
        """How both pieces are turned, in the space of the model, when the foot stands there."""
        way = foot - hip
        far = np.linalg.norm(way)
        assert far < 0.9999 * (self.thigh + self.shin), f"{self.name} is too short"
        e = way / far
        rest = self.foot - self.hip
        yaw = np.arctan2(way[2], way[0]) - np.arctan2(rest[2], rest[0])
        n = about((0, -1, 0), np.degrees(yaw)) @ self.hinge
        n = unit(n - e * np.dot(e, n))
        cos = np.clip((self.thigh ** 2 + far ** 2 - self.shin ** 2) / (2 * self.thigh * far), -1, 1)
        knee = self.thigh * (cos * e + np.sqrt(1 - cos ** 2) * np.cross(e, n))
        shin = way - knee
        return frame(knee, n) @ frame(self.knee - self.hip, self.hinge).T, frame(shin, n) @ frame(self.foot - self.knee, self.hinge).T


def add_prism(mesh, name, rings, spots):
    for (first, a), (second, b) in zip(zip(rings, spots), zip(rings[1:], spots[1:])):
        middle = (np.mean(first, axis=0) + np.mean(second, axis=0)) / 2
        for i, (low, high) in enumerate(((0, 0.7), (0.7, 1), (0.7, 0))):
            j = (i + 1) % 3
            mesh.add([first[i], second[i], second[j], first[j]], patch(name, [(a, low), (b, low), (b, high), (a, high)]), inside=middle, island=name, mirrored=True)


def add_leg(model, leg):
    s, t = SIZE, 1.35 * SIZE
    a, b = unit(leg.knee - leg.hip), unit(leg.foot - leg.knee)
    out = np.cross(leg.hinge, b)
    out = out if np.dot(out, a) > 0 else -out
    thigh = model.bone(leg.name, "body", leg.hip)
    shin = model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    high = np.array([0, 1.0, 0])
    add_prism(thigh, "upper", [three(leg.hip - 0.01 * s * a, a, high, 0.013 * t, 0.013 * t), three(leg.hip + 0.55 * (leg.knee - leg.hip), a, high, 0.0135 * t, 0.012 * t),
                               three(leg.knee + 0.004 * s * a, a, high, 0.009 * t, 0.008 * t)], (0, 0.55, 1))
    wrist = leg.knee + (0.70 if leg.number < 5 else 0.78) * (leg.foot - leg.knee)
    add_prism(shin, "lower", [three(leg.knee - 0.007 * s * b, b, out, 0.0085 * t, 0.0075 * t), three(wrist, b, out, 0.0075 * t, 0.007 * t)], (0, 1))
    side = np.cross(b, out)
    if leg.number < 5:
        for way in (1, -1):  # two fingers, one a little longer
            root = wrist - 0.004 * s * b
            tip = leg.foot + (0.0055 * way * side - (0.002 + 0.004 * (way < 0)) * b) * s
            edge, ridge, inner = root + 0.0090 * way * t * side, root + 0.0080 * t * out, root + 0.001 * way * s * side - 0.004 * t * out
            shin.add([edge, ridge, tip], patch("finger", [(0, 0), (0, 0.6), (1, 0.4)]), outward=way * side + out, island="finger", mirrored=True)
            shin.add([edge, inner, tip], patch("finger", [(0, 0), (0, 0.6), (1, 0.4)]), outward=way * side - out, island="finger", mirrored=True)
    else:
        flat = [np.array([np.cos(t), 0, np.sin(t)]) for t in np.radians([-65, 0, 65, 130])]
        for way in flat:
            way = way * (leg.side, 1, 1)
            root = wrist - 0.002 * s * b
            across = np.cross(way, UP) * 0.0065 * s
            tip = leg.foot + 0.017 * s * way + (0, 0.005 * s, 0)  # clear of the ground when the shin leans
            shin.add([root - across, root + across, tip], patch("blade", [(0, 0), (1, 0), (0.5, 1)]), outward=way + (0, 0.5, 0), island="blade", mirrored=True)
    # from afar two sheets
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()
    cross = 0.009 * s * unit(np.cross(a, UP))
    thigh.add([leg.hip - cross, leg.hip + cross, leg.knee + cross, leg.knee - cross], patch("upper", [(0, 0), (0, 0.6), (1, 0.6), (1, 0)]), outward=UP, island="upper", mirrored=True)
    shin.add([leg.knee - cross, leg.knee + cross, leg.foot], patch("lower", [(0, 0), (0, 0.6), (1, 0.3)]), outward=a, island="lower", mirrored=True)


# ---------------------------------------------------------------------------------------------
# The same from afar: fewer points of the same shields.

FAR_FRONT = ["r0 r1 s2 s0", "r1 r2 s2", "r2 r3 s2", "r3 r4 s4 s2", "r4 r5 s4", "r5 r6 h2 s4", "r6 r7 h2", "r7 in h2", "s0 s2 o3 i0", "s2 s4 o3", "s4 h2 o3", "o3 h2 h0 i0"]
FAR_UNDER = ["r0 r1 c2 c0", "r1 r2 c2", "r2 r4 c4 c2", "r4 r5 c4", "r5 r6 c6 c4", "r6 r7 c6", "r7 in c6", "in h2 c6", "c0 c2 c4 b5", "c4 c6 b5"]
FAR_HIND = ["a0 a2 b2 b0", "a2 e0 e1 b2", "b0 b2 c2 c0", "b2 e1 e2 c2", "c0 c2 e4 d0", "c2 e2 e4", "d0 e4 e5", "d0 e5 e7"]
FAR_HIND_UNDER = ["u1 e0 e1 v0", "u0 u1 v0", "e1 e2 v0", "e2 e4 w0 v0", "e4 e5 w0"]


def add_far(model):
    mesh = model.far["body"] = Mesh()
    for names in FAR_FRONT:
        add_shell(mesh, "front", [front_point(n) for n in names.split()], UP, far=True)
    for names in FAR_UNDER:
        add_shell(mesh, "under", [under_point(n) for n in names.split()], DOWN, far=True)
    for _, side in SIDES:
        add_eye(mesh, side, far=True)
    mesh = model.far["abdomen"] = Mesh()
    for names in FAR_HIND:
        add_shell(mesh, "hind", [hind_point(n) for n in names.split()], UP, far=True)
    for names in FAR_HIND_UNDER:
        add_shell(mesh, "hind_under", [hind_point(n) for n in names.split()], DOWN, far=True)
    add_spines(mesh, far=True)
    model.far["tail_spine"] = Mesh()
    add_tail(model.far["tail_spine"], far=True)


BODY = place(0, 0.09, 0.24)     # what the body turns about


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    add_front(model.bone("body", "root", BODY))
    hind = model.bone("abdomen", "body", place(*HINGE))
    for names in HIND_FACES:
        add_shell(hind, "hind", [hind_point(n) for n in names.split()], UP)
    for names in HIND_UNDER_FACES:
        add_shell(hind, "hind_under", [hind_point(n) for n in names.split()], DOWN)
    add_spines(hind)
    add_gills(model)
    add_tail(model.bone("tail_spine", "abdomen", place(*TAIL_ROOT)))
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side))
    add_far(model)
    return model


# ---------------------------------------------------------------------------------------------
# Painting.

SHELL = [(50, 48, 34), (75, 71, 48), (99, 94, 64), (122, 115, 80), (146, 137, 99)]
RIM, DARK, WORN = (164, 138, 82), (43, 38, 28), (166, 155, 116)


def line(x, z, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, z, points)[0])


def ground_tone(x, z, seed):
    """Clouds of three sizes, the same scale on both shields."""
    return 0.50 * noise(x * 13 + 7, z * 13, seed) + 0.30 * noise(x * 34 + 40, z * 34, seed + 1) + 0.20 * noise(x * 80 + 70, z * 80, seed + 2)


def scratches(x, z, seed, count):
    """Fine pale lines, as on every old shell."""
    result = np.zeros(np.shape(x))
    for i in range(count):
        r = cell_random(np.full(4, i), np.arange(4), seed)
        cx, cz, turn, long = (r[0] - 0.5) * 0.42, r[1] * 0.55, np.pi * r[2], 0.012 + 0.03 * r[3]
        dx, dz = long * np.cos(turn), long * np.sin(turn)
        result = np.maximum(result, line(x, z, [(cx - dx, cz - dz), (cx + dx, cz + dz)], 0.0032))
    return result


def finish(colour, x, z, seed):
    grain = cell_random(np.floor(x * DENSITY), np.floor(z * DENSITY), seed)
    colour = colour * (1 + 0.07 * (grain - 0.5))[..., None]
    pits = cell_random(np.floor(x * DENSITY / 2), np.floor(z * DENSITY / 2), seed + 1)
    return mix(colour, DARK, 0.22 * (pits < 0.045))


def rim_line():
    points = [on_front(t, 1.0) for t in range(0, 91, 6)] + [(float(front_edge(z)), z) for z in (0.30, 0.345, 0.40, 0.455)]
    return points


def paint_front(attrs):
    """Olive to grey-brown, darker behind, with pale worn ridges, dark pits beside the middle one and a tan edge."""
    x, z = attrs[..., 0], attrs[..., 2]
    side, u, v = np.abs(x), attrs[..., 3], attrs[..., 4]
    wobble = 0.006 * (noise(x * 60 + 9, z * 60, 5) - 0.5)
    tone = 0.55 + 0.62 * (ground_tone(u, v, 11) - 0.5)
    share = front_share(x, z)
    tone = tone - 0.13 * step(0.72, 0.97, share) - 0.10 * step(0.26, 0.36, z) * step(0.18, 0.12, side)
    tone = tone + 0.06 * step(0.55, 0.2, np.abs(share - 0.42))
    colour = ramp(tone, [0.10, 0.34, 0.56, 0.78, 0.98], SHELL)
    # browner over the middle, greener towards the edge
    colour = mix(colour, colour * (1.07, 0.97, 0.90), step(0.75, 0.35, share + 0.5 * (noise(x * 9 + 3, z * 9, 17) - 0.5)))
    # stains of algae and old mud, in clear patches
    stain = noise(u * 17 + 21, v * 17 + 4, 26) * 0.7 + noise(u * 55, v * 55, 24) * 0.3
    colour = mix(colour, (58, 52, 38), 0.34 * step(0.64, 0.72, stain))
    # furrows on both sides of the middle ridge and inside the side ridges
    for points, width, depth in (([(0.026, 0.110), (0.044, 0.180), (0.046, 0.260), (0.058, 0.362)], 0.020, 0.36), ([(0.112, 0.170), (0.122, 0.260), (0.128, 0.365)], 0.024, 0.20),
                                 ([(0.162, 0.215), (0.166, 0.300), (0.172, 0.372)], 0.022, 0.18)):
        colour = mix(colour, DARK, depth * line(side + wobble, z, points, width))
    # ridges, worn pale, with a small thorn on each
    for points, width, strength in (([(0.0, 0.085), (0.0, 0.355)], 0.0095, 0.34), ([(0.106, 0.130), (0.138, 0.195), (0.148, 0.262), (0.155, 0.370)], 0.010, 0.34)):
        broken = 0.55 + 0.45 * step(0.35, 0.65, noise(x * 30 + 4, z * 45, 29))
        colour = mix(colour, WORN, strength * broken * line(side + wobble, z, points, width))
    for px, pz, long in ((0, 0.100, 0.012), (0, 0.232, 0.013), (0, 0.342, 0.010), (0.1335, 0.186, 0.010)):
        colour = mix(colour, (172, 154, 108), 0.65 * step(1.0, 0.45, np.hypot((side - px) / 0.0060, (z - pz) / long)))
        colour = mix(colour, DARK, 0.30 * step(1.0, 0.5, np.hypot((side - px) / 0.0050, (z - pz - long * 1.25) / (0.55 * long))))
    # the two simple eyes beside the front thorn
    colour = mix(colour, (30, 26, 22), 0.75 * step(0.0056, 0.003, np.hypot(side - 0.0095, z - 0.096)))
    # where muscles hold: rows of dark pits in the furrow
    for px, pz in ((0.045, 0.200), (0.047, 0.235), (0.049, 0.270), (0.052, 0.303), (0.056, 0.334), (0.088, 0.225), (0.092, 0.285), (0.096, 0.335)):
        colour = mix(colour, DARK, 0.42 * step(0.0085, 0.004, np.hypot(side - px + wobble, (z - pz) * 0.8)))
    colour = mix(colour, (30, 27, 22), 0.50 * step(0.021, 0.008, np.hypot((side - 0.146) * 1.3, z - 0.219)))  # shade round the eye
    colour = mix(colour, WORN, 0.20 * scratches(x, z, 31, 26))
    # the edge: a dark groove, then the tan rim; behind, the soft skin of the hinge
    edge = polyline_distance(side, z, rim_line())[0]
    colour = mix(colour, DARK, 0.30 * step(0.024, 0.013, edge) * step(0.004, 0.010, edge))
    colour = mix(colour, RIM, 0.85 * step(0.0125, 0.0075, edge))
    behind = polyline_distance(side, z, [(0, 0.360), (0.056, 0.364), (0.155, 0.374), (0.181, 0.407), (0.210, 0.455)])[0]
    colour = mix(colour, (60, 48, 32), 0.55 * step(0.012, 0.005, behind))
    colour = mix(colour, (168, 138, 80), 0.70 * step(0.022, 0.012, np.hypot((side - 0.150) * 1.2, z - 0.366)))
    return finish(colour, u, v, 37)


def paint_hind(attrs):
    """Darker and browner than the front, with a worn middle ridge and six pits on each side of it."""
    x, z = attrs[..., 0], attrs[..., 2]
    side, u, v = np.abs(x), attrs[..., 3], attrs[..., 4]
    tone = 0.45 + 0.62 * (ground_tone(u, v, 41) - 0.5)
    share = side / hind_edge(z)
    tone = tone + 0.07 * step(0.45, 0.1, np.abs(share - 0.62)) - 0.10 * step(0.75, 0.98, share)
    colour = ramp(tone, [0.10, 0.34, 0.56, 0.78, 0.98], SHELL) * (1.03, 0.96, 0.88)
    stain = noise(u * 19 + 31, v * 19 + 4, 43) * 0.7 + noise(u * 55, v * 55, 44) * 0.3
    colour = mix(colour, (54, 46, 34), 0.36 * step(0.62, 0.71, stain))
    colour = mix(colour, DARK, 0.34 * line(side, z, [(0.053, 0.35), (0.052, 0.42), (0.046, 0.49), (0.031, 0.565)], 0.020))
    colour = mix(colour, WORN, 0.36 * line(side, z, [(0, 0.375), (0, 0.565)], 0.010) * (0.6 + 0.4 * step(0.4, 0.6, noise(x * 30, z * 50, 45))))
    for i, pz in enumerate((0.388, 0.418, 0.448, 0.477, 0.506, 0.534)):
        px = np.interp(pz, (0.38, 0.42, 0.49, 0.556), (0.056, 0.054, 0.047, 0.034))
        colour = mix(colour, (30, 26, 21), 0.70 * step(0.0098, 0.005, np.hypot((side - px) * 0.8, z - pz)))
        colour = mix(colour, WORN, 0.26 * line(side, z, [(px + 0.014, pz + 0.010), (px + 0.045 - 0.004 * i, pz + 0.018)], 0.006))  # faint seams between the grown-together plates
    for pz in (0.402, 0.470, 0.548):
        colour = mix(colour, (172, 152, 106), 0.6 * step(1.0, 0.45, np.hypot(side / 0.0060, (z - pz) / 0.011)))
    colour = mix(colour, WORN, 0.18 * scratches(x, z, 47, 30))
    colour = mix(colour, (40, 33, 25), 0.75 * step(0.384, 0.368, z))   # in the shade of the front shield
    edge = np.minimum(polyline_distance(side, z, [(0.160, 0.385), (0.165, 0.425), (0.150, 0.485), (0.118, 0.545), (0.078, 0.592), (0.050, 0.614), (0.024, 0.586), (0, 0.582)])[0], 1)
    colour = mix(colour, (142, 112, 66), 0.75 * step(0.0115, 0.0065, edge))
    return finish(colour, u, v, 49)


def paint_under(attrs):
    """A smooth brown turned-in edge, the darker hollow, and the pale body with the bristly roots of the legs round the mouth."""
    x, y, z = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2]
    cloud = 0.6 * noise(x * 16, z * 16, 51) + 0.4 * noise(x * 45, z * 45, 52)
    share = front_share(x, z)
    colour = ramp(cloud, [0.2, 0.5, 0.8], [(112, 90, 57), (132, 107, 68), (150, 124, 82)])
    colour = mix(colour, (84, 66, 43), 0.60 * step(0.84, 0.72, share))
    colour = mix(colour, (72, 52, 32), 0.55 * step(0.030, 0.012, np.abs(share - 0.83)))          # the seam of the turned-in edge
    colour = mix(colour, (164, 130, 78), 0.7 * step(0.0125, 0.0075, polyline_distance(x, z, rim_line())[0]))
    body = step(1.05, 0.90, np.maximum(np.hypot(x / 0.060, np.minimum(z - 0.200, 0) / 0.075), x / 0.060)) * (z < 0.352)
    colour = mix(colour, mix(np.full((*x.shape, 3), (140, 112, 76.0)), (116, 90, 58), cloud), 0.85 * body)
    colour = mix(colour, (44, 28, 22), 0.85 * step(1.0, 0.7, np.hypot(x / 0.011, (z - 0.232) / 0.062)))   # the mouth, a long slit
    for at in (0.166, 0.202, 0.238, 0.272, 0.304):
        hip = step(1.0, 0.6, np.hypot((x - 0.031) / 0.022, (z - at) / 0.0165))
        colour = mix(colour, (156, 122, 80), 0.75 * hip * body)
        colour = mix(colour, (76, 52, 34), 0.6 * body * line(x, z, [(0.012, at + 0.018), (0.052, at + 0.018)], 0.006))
        colour = mix(colour, (96, 48, 30), 0.7 * step(0.0085, 0.004, np.hypot(x - 0.013, z - at)))
    return finish(colour, attrs[..., 0], z, 57)


def paint_hind_under(attrs):
    x, z = np.abs(attrs[..., 0]), attrs[..., 2]
    cloud = 0.6 * noise(x * 18 + 5, z * 18, 61) + 0.4 * noise(x * 50, z * 50, 62)
    colour = ramp(cloud, [0.2, 0.5, 0.8], [(92, 70, 44), (113, 87, 54), (132, 104, 66)])
    colour = mix(colour, (66, 50, 34), 0.6 * step(0.72, 0.62, x / hind_edge(z)))
    colour = mix(colour, (150, 118, 70), 0.6 * step(0.92, 0.97, x / hind_edge(z)))
    return finish(colour, attrs[..., 0], z, 67)


def paint_wall(attrs):
    return np.broadcast_to(np.array([58, 45, 31.0]), (*attrs.shape[:-1], 3)) * (0.9 + 0.2 * noise(attrs[..., 0] * 40, attrs[..., 1] * 40, 71))[..., None]


def paint_tail(attrs):
    """Dark brown with a paler, saw-toothed upper edge; q runs over both flanks and then the underside."""
    s, q = attrs[..., 0], attrs[..., 1]
    crest = np.minimum(q, np.abs(q - 0.36))
    colour = ramp(0.5 + 0.9 * (noise(s * 42, q * 9, 81) - 0.5) - 0.20 * step(0.6, 1.0, s), [0.1, 0.5, 0.9], [(58, 42, 28), (88, 65, 42), (116, 90, 58)])
    colour = mix(colour, (150, 122, 80), 0.55 * step(0.09, 0.04, crest) * (0.45 + 0.55 * (np.floor(s * 110) % 2)))
    colour = mix(colour, (76, 54, 36), 0.45 * (q > 0.70))
    colour = mix(colour, (140, 110, 68), 0.45 * step(0.612, 0.585, s))
    grain = cell_random(np.floor(s * DENSITY), np.floor(q * 24), 83)
    return colour * (1 + 0.08 * (grain - 0.5))[..., None]


PAINTERS = {"front": paint_front, "hind": paint_hind, "under": paint_under, "hind_under": paint_hind_under, "wall": paint_wall, "tail": paint_tail}


def paint_patches(colour, alpha):
    def fill(name, picture):
        x, y, w, h = PATCHES[name]
        colour[y - 1:y + h + 1, x - 1:x + w + 1] = np.pad(picture, ((1, 1), (1, 1), (0, 0)), mode="edge")
        alpha[y - 1:y + h + 1, x - 1:x + w + 1] = True

    def grid(name):
        _, _, w, h = PATCHES[name]
        b, a = np.mgrid[0:h, 0:w]
        return a / (w - 1), b / (h - 1), cell_random(a, b, 91)[..., None]

    a, b, grain = grid("eye")
    far = np.hypot((a - 0.5) / 0.44, (b - 0.62) / 0.42)
    eye = mix(np.full((*a.shape, 3), (58, 50, 37.0)), (146, 129, 88), 0.8 * step(0.62, 0.88, far))   # a dark lens in a pale lid
    eye = mix(eye, (86, 74, 50), 0.6 * step(0.45, 0.1, np.hypot((a - 0.42) / 0.5, (b - 0.5) / 0.4)))
    fill("eye", eye)
    a, b, grain = grid("spine")
    fill("spine", ramp(b, [0, 0.45, 1], [(92, 72, 45), (136, 107, 65), (104, 74, 44)]) * (0.96 + 0.08 * grain))
    a, b, grain = grid("gill")
    gill = ramp(b, [0, 0.35, 0.85, 1], [(66, 50, 36), (112, 88, 60), (142, 114, 80), (96, 70, 46)])
    gill = mix(gill, (84, 62, 44), 0.35 * step(0.05, 0.0, np.abs(a - 0.24 - 0.10 * b)) + 0.6 * step(0.05, 0, a))
    fill("gill", gill * (0.95 + 0.10 * grain))
    a, b, grain = grid("upper")
    upper = ramp(b, [0, 0.6, 1], [(80, 58, 38), (102, 74, 47), (66, 45, 31)])
    fill("upper", mix(upper, (60, 42, 30), 0.6 * step(0.07, 0.03, np.minimum(np.abs(a - 0.56), np.abs(a - 1)))) * (0.94 + 0.12 * grain))
    a, b, grain = grid("lower")
    lower = ramp(a, [0, 0.12, 0.6, 1], [(50, 34, 25), (92, 65, 41), (80, 54, 35), (62, 40, 28)])
    fill("lower", lower * (0.94 + 0.12 * grain))
    a, b, grain = grid("finger")
    fill("finger", ramp(a, [0, 0.5, 1], [(92, 62, 40), (74, 46, 32), (46, 30, 24)]) * (0.94 + 0.12 * grain))
    a, b, grain = grid("blade")
    fill("blade", ramp(b, [0, 1], [(88, 64, 42), (132, 102, 66)]) * (0.94 + 0.12 * grain))


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    paint_patches(colour, alpha)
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
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs.tolist()}"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, first at {np.argwhere(count > 1)[0][::-1]}"


# ---------------------------------------------------------------------------------------------
# Animations. A pose says where the body is, how it and the parts behind it are turned, and where each foot stands;
# `rotations` makes from it what each bone does relative to its parent.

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
    """Front up and so what lies behind the pivot down, right side down, turned to the right; degrees."""
    return about((0, -1, 0), yaw) @ about((1, 0, 0), pitch) @ about((0, 0, -1), roll)


class Pose:
    def __init__(self):
        self.shift, self.turn = np.zeros(3), np.eye(3)
        self.feet = {}      # how far each foot is from its resting place, in shares of the length
        self.parts = {}     # turns of abdomen, tail and gills on what they hang on


def rotations(pose, legs):
    result = {"body": pose.turn, "abdomen": np.eye(3), "tail_spine": np.eye(3)} | {name: np.eye(3) for name in GILLS} | pose.parts
    for leg in legs:
        hip = BODY + SIZE * pose.shift + pose.turn @ (leg.hip - BODY)
        thigh, shin = leg.solve(leg.foot + SIZE * np.asarray(pose.feet.get(leg.name, (0, 0, 0)), float), hip)
        result[leg.name], result[f"{leg.name}_lower"] = pose.turn.T @ thigh, thigh.T @ shin
    return result


def make_clip(length, steps, pose_at):
    clip = animkit.Clip(length, steps)
    legs = [Leg(number, side) for _, side in SIDES for number in LEGS]
    cache = {}

    def at(phase):
        if phase not in cache:
            pose = pose_at(phase)
            cache[phase] = pose, rotations(pose, legs)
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


def bump(phase, start, end):
    """Rises from 0 to 1 and falls back between two moments."""
    share = np.clip((phase - start) / (end - start), 0, 1)
    return np.sin(np.pi * share) ** 2


STEP_TIME, STEPS, ON_GROUND = 0.16, 2, 0.58
STRIDE = STEP_TIME * ON_GROUND      # at one length per second
# When each leg sets out: from the hind pair forwards, left and right in turn. The last pair pushes together.
SETS_OUT = {4: 0.0, 3: 0.22, 2: 0.44, 1: 0.66, 5: 0.10}
UNDERNEATH = {1: 0.016, 5: -0.018}   # the outermost pairs step nearer to their hips than they stand


def animations():
    sine = animkit.sine
    clips = {}

    def gills(phase, strength, cycles):
        """The plates beat one after the other; they only open downwards."""
        return {name: tilt(strength * (0.5 + 0.5 * sine(phase, cycles, 55 * i))) for i, name in enumerate(GILLS)}

    def idle(phase):
        pose = Pose()
        pose.shift = np.array([0, 0.0016 * sine(phase, 1, 90), 0])
        pose.turn = tilt(0.35 * sine(phase, 1, 60), 0.25 * sine(phase, 1, 10))
        feel = bump(phase, 0.55, 0.85)
        pose.parts = gills(phase, 7, 2) | {"abdomen": tilt(-0.8 + 0.9 * sine(phase, 1, 130)),
                                           "tail_spine": tilt(-2.2 + 1.6 * sine(phase, 1, 170), 0, 2.6 * sine(phase, 1, 40) + 3.0 * feel)}
        pose.feet = {"leg_right_1": (0.004 * feel, 0.012 * feel, -0.014 * feel), "leg_left_3": (0, 0.010 * bump(phase, 0.15, 0.32), 0.008 * bump(phase, 0.15, 0.32))}
        return pose
    clips["idle"] = make_clip(4.0, 48, idle)

    def walk(phase):
        """A foot on the ground stays there, so under the body it moves back at the speed of the walk."""
        pose = Pose()
        pose.shift = np.array([0.0022 * sine(phase, STEPS, 20), 0.006 + 0.0022 * sine(phase, STEPS, 120), 0])
        pose.turn = tilt(0.9 * sine(phase, STEPS, 60), 1.1 * sine(phase, STEPS, 0), 0.7 * sine(phase, STEPS, 100))
        for name, side in SIDES:
            for number, start in SETS_OUT.items():
                at = (phase * STEPS - start + (0.5 if side > 0 and number < 5 else 0)) % 1.0
                if at < ON_GROUND:
                    along, lift = 2 * at / ON_GROUND - 1, 0.0
                else:
                    share = (at - ON_GROUND) / (1 - ON_GROUND)
                    along, lift = np.cos(np.pi * share), np.sin(np.pi * share)
                pose.feet[f"leg_{name}_{number}"] = (-0.006 * side, 0.013 * lift, along * STRIDE / 2 + UNDERNEATH.get(number, 0))
        pose.parts = gills(phase, 6, 1) | {"abdomen": tilt(-1.5 + 1.2 * sine(phase, STEPS, 150), 0, 1.0 * sine(phase, STEPS, 190)),
                                           "tail_spine": tilt(-2.0 + 1.4 * sine(phase, STEPS, 220), 0, 4.0 * sine(phase, 1, 60))}
        return pose
    clips["walk"] = make_clip(STEP_TIME * STEPS, 64, walk)

    def flop(phase):
        """Held: the hind shield folds under, the tail beats in search of a hold, and the legs grasp at nothing."""
        pose = Pose()
        fold = 0.5 - 0.5 * np.cos(2 * np.pi * phase)
        pose.turn = tilt(2.5 * sine(phase, 1, 60), 2.0 * sine(phase, 1, 10))
        pose.shift = np.array([0, 0.004 * sine(phase, 2), 0])
        for name, side in SIDES:
            for number in LEGS:
                turn = 2 * np.pi * (2 * phase + 0.17 * number + 0.40 * (side > 0))
                pose.feet[f"leg_{name}_{number}"] = (side * (-0.036 + 0.022 * np.cos(turn)), -0.024 + 0.020 * np.sin(turn), 0.026 * np.sin(turn + 0.8) - 0.03 * (number == 5) + 0.02 * (number == 1))
        pose.parts = gills(phase, 16, 2) | {"abdomen": tilt(12 + 30 * fold), "tail_spine": tilt(-8 + 26 * sine(phase, 2, 70), 0, 16 * sine(phase, 1, 30))}
        return pose
    clips["flop"] = make_clip(1.8, 48, flop)
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    crab = build()
    print(f"{len(crab.faces())} faces, {crab.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", crab.json(bounds=(1.3, 0.6, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(crab) if args.layout else paint(crab)))
    check_layout(crab)
