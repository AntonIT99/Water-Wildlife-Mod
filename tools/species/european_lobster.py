"""European lobster (Homarus gammarus): model, texture and animations.

    python tools/species/european_lobster.py            writes the asset files
    python tools/species/european_lobster.py --layout   writes a texture that shows the layout instead

An adult of 40 cm from the tip of the rostrum to the end of the tail fan at real size, 16 units to the block, so 6.4
units. It stands on the ground, y = 0, with its claws held out ahead of it.

All measures below are shares of that length: x to the side, y up, and z from the tip of the rostrum backwards; `place`
turns them into units of the model. They were measured on photographs taken from above. As in the noble crayfish, limbs are
chains of stiff pieces: the animations say where the feet are, and `Leg.solve` finds the joints. The rings of the tail
overlap like roof tiles and are hinged just under the back, so that they stay closed there when the tail curls under the body.

The right claw is the heavy crusher, the left one the slim cutter; in nature either side may hold either. It is known that
males have larger claws and females a broader tail, but how much is an estimate. The usual bones hold the female, those in
`_male` the male. Both share joints, animations and texture.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "european_lobster"
WIDTH, HEIGHT = 512, 256
LENGTH = 6.4
DENSITY = 360               # texels to the length of the animal
SIDES = (("left", -1), ("right", 1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, z):
    return LENGTH * np.array([x, y, z - 0.5])


def flipped(p, side):
    return np.asarray(p, float) * (side, 1, 1)


# ---------------------------------------------------------------------------------------------
# Carapace: a smooth, slim cylinder. Half rings from the middle of the back round to the middle below; the last but one
# point is the lower edge of the shell. The third and fourth lie before and behind the cervical groove.

def shell_ring(back, below, width, top, low, bottom):
    """`back` and `below` say where along the body the ring crosses the back and the lower edge."""
    x = np.array([0, 0.50, 0.86, 1.0, 0.94, 0.66, 0]) * width
    y = top - (top - low) * np.array([0, 0.067, 0.245, 0.52, 0.80, 1, 1])
    y[-1] = bottom
    return np.stack([x, y, back + (below - back) * np.array([0, 0.06, 0.32, 0.68, 1, 1, 1])], axis=1)


SHELL = np.array([
    [(0, 0.218, 0.075), (0.030, 0.213, 0.075), (0.047, 0.190, 0.082), (0.055, 0.160, 0.088), (0.050, 0.130, 0.092), (0.036, 0.106, 0.098), (0, 0.098, 0.105)],
    shell_ring(0.135, 0.135, 0.074, 0.230, 0.078, 0.074),
    shell_ring(0.246, 0.178, 0.089, 0.2415, 0.062, 0.062),
    shell_ring(0.258, 0.192, 0.0945, 0.2475, 0.058, 0.060),
    shell_ring(0.360, 0.355, 0.099, 0.250, 0.055, 0.060),
    shell_ring(0.458, 0.440, 0.091, 0.240, 0.074, 0.078)])
EDGE = 5                    # the point of a ring at the lower edge of the shell
MUZZLE = (0, 0.158, 0.066)  # between the feelers
# Rostrum: its edges to the shoulders of the pointed end, the middle a little hollow, and a keel below. It rises to its tip.
ROSTRUM = {"base": (0.030, 0.213, 0.075), "middle": (0, 0.218, 0.075), "shoulder": (0.0165, 0.215, 0.036), "hollow": (0, 0.211, 0.036),
           "tip": (0, 0.223, 0.0), "keel": (0, 0.198, 0.036), "root": (0, 0.188, 0.075)}
SPINES = [(0.048, 0.034), (0.026, 0.013)]   # from where to where along the rostrum each tooth of its edge stands


def arcs(ring):
    """How far from the middle of the back each point of a half ring lies, along the skin."""
    ring = np.asarray(ring, float)
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1])))])


SHELL_CORNER, FACE_CORNER, KEEL_CORNER = (3, 3), (455, 3), (478, 3)


def shell_uv(z, s):
    return SHELL_CORNER[0] + z * DENSITY, SHELL_CORNER[1] + s * DENSITY


def add_pair(mesh, island, points, uvs, attrs=None, inside=None, outward=None, far=False):
    """A face and its mirror image, which shows the same texels."""
    for side in (1, -1):
        mesh.add([place(*flipped(p, side)) for p in points], uvs, island=island, attrs=attrs, mirrored=far or side < 0,
                 inside=None if inside is None else place(*inside), outward=None if outward is None else flipped(outward, side))


def add_shell(mesh, rings=range(6), points=range(7), far=False):
    rings, points = list(rings), list(points)
    for i, j in zip(rings, rings[1:]):
        for k, m in zip(points, points[1:]):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            attrs = [(SHELL[a][b][2], arcs(SHELL[a])[b], SHELL[a][b][1]) for a, b in corners]
            add_pair(mesh, "shell", [SHELL[a][b] for a, b in corners], [shell_uv(z, s) for z, s, _ in attrs], attrs, inside=(0, 0.155, SHELL[[i, j], :, 2].mean()), far=far)
    r = ROSTRUM
    for names in ([["middle", "base", "tip"]] if far else [["middle", "base", "shoulder", "hollow"], ["hollow", "shoulder", "tip"]]):
        attrs = [(r[n][2], r[n][0], r[n][1]) for n in names]
        add_pair(mesh, "shell", [r[n] for n in names], [shell_uv(z, s) for z, s, _ in attrs], attrs, outward=(0, 1, 0), far=far)
    a = SHELL[0]
    if far:
        faces = [[a[0], a[3], a[6]]]
        keels = [["root", "base", "tip"]]
    else:
        faces = [[a[0], a[1], a[2], MUZZLE], [MUZZLE, a[2], a[3], a[4]], [MUZZLE, a[4], a[5], a[6]]]
        keels = [["root", "base", "shoulder", "keel"], ["keel", "shoulder", "tip"]]
        for start, end in SPINES:  # teeth on the edge of the rostrum
            for side in (1, -1):
                foot, front = (np.array([np.interp(z, (0, 0.036, 0.075), (0, 0.0165, 0.030)), np.interp(z, (0, 0.036, 0.075), (0.223, 0.215, 0.213)), z]) for z in (start, end))
                add_single(mesh, "knob", [foot - (0.002, 0, 0), front - (0.002, 0, 0), front + (0.010, 0.007, -0.006)], [(0, 1), (1, 1), (0.5, 0)], side)
    for names in keels:
        add_pair(mesh, "keel", [r[n] for n in names], [(KEEL_CORNER[0] + r[n][2] * DENSITY, KEEL_CORNER[1] + r[n][0] * DENSITY) for n in names],
                 [(r[n][2], r[n][0]) for n in names], outward=(0.6, -1, 0), far=far)
    for face in faces:
        add_pair(mesh, "face", face, [(FACE_CORNER[0] + p[0] * DENSITY, FACE_CORNER[1] + (0.220 - p[1]) * DENSITY) for p in face], [(p[0], p[1]) for p in face],
                 outward=(0, 0, -1), far=far)


# Small parts of one colour or a simple run of colours: corner and size on the texture.
PATCHES = {"eye": (454, 76, 12, 12), "feeler": (507, 3, 4, 116), "scale": (470, 76, 8, 20), "thread": (482, 76, 4, 40), "jaw": (490, 76, 12, 40), "knob": (454, 94, 8, 10)}


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


EYE_ROOT, EYE_TIP = np.array([0.030, 0.190, 0.088]), np.array([0.061, 0.202, 0.062])


def ring_about(point, along, radius, turns):
    along = unit(along)
    a = unit(np.cross(along, (0, 0, 1) if abs(along[2]) < 0.9 else (0, 1, 0)))
    b = np.cross(along, a)
    return [point + radius * (np.cos(t) * a + np.sin(t) * b) for t in np.radians(turns)]


def add_eye(mesh, side, far=False):
    """A dark ball on a short pale stalk beside the rostrum."""
    foot, tip = place(*flipped(EYE_ROOT, side)), place(*flipped(EYE_TIP, side))
    along, middle, n = tip - foot, (foot + tip) / 2, 4 if far else 6
    turns = 45 + 360 / n * np.arange(n)
    rings = [ring_about(foot + share * along, along, radius * LENGTH, turns) for share, radius in ((0.10, 0.0090), (0.62, 0.0150), (1.00, 0.0095))]
    for i in range(n):
        j = (i + 1) % n
        if far:
            mesh.add([rings[1][i], rings[1][j], tip], patch("eye", [(0, 0.45), (1, 0.45), (0.5, 0)]), inside=foot, island="eye", mirrored=True)
            continue
        mesh.add([rings[0][i], rings[0][j], rings[1][j], rings[1][i]], patch("eye", [(0, 1), (1, 1), (1, 0.45), (0, 0.45)]), inside=middle, island="eye", mirrored=True)
        mesh.add([rings[1][i], rings[1][j], rings[2][j], rings[2][i]], patch("eye", [(0, 0.45), (1, 0.45), (0.8, 0.36), (0.2, 0.36)]), inside=foot, island="eye", mirrored=True)
    if not far:  # the front in two halves, as no face may have six corners
        spots = [(0.5 + 0.3 * np.cos(x), 0.20 - 0.18 * np.sin(x)) for x in np.radians(turns)]
        for half in ((0, 1, 2, 3), (3, 4, 5, 0)):
            mesh.add([rings[2][i] for i in half], patch("eye", [spots[i] for i in half]), outward=along, island="eye", mirrored=True)


FEELER = [np.array(p) for p in ((0.036, 0.150, 0.086), (0.052, 0.156, 0.004), (0.170, 0.262, -0.175), (0.345, 0.312, -0.360), (0.590, 0.258, -0.490))]
FEELER_SPOTS = (0, 0.12, 0.40, 0.70, 1)


def add_feelers(model, side):
    """The long antenna: a stout root and the whip, whose outer half has a bone of its own. Beside the root lies the scale,
    between the two the short forked antennules."""
    name = f"antenna_{'right' if side > 0 else 'left'}"
    points = [place(*flipped(p, side)) for p in FEELER]
    root, tip = model.bone(name, "body", points[0]), model.bone(f"{name}_tip", name, points[2])
    turns, spots = (90, 210, 330), FEELER_SPOTS
    ways = [points[1] - points[0], points[1] - points[0], points[3] - points[1], points[4] - points[2]]
    rings = [ring_about(p, way, r * LENGTH, turns) for p, way, r in zip(points, ways, (0.0145, 0.0105, 0.0060, 0.0042))]
    for i, mesh in ((0, root), (1, root), (2, tip), (3, tip)):
        for k in range(3):
            m = (k + 1) % 3
            ends = [rings[i][k], rings[i][m]] + ([points[4]] if i == 3 else [rings[i + 1][m], rings[i + 1][k]])
            uv = [(0, spots[i]), (1, spots[i])] + ([(0.5, 1)] if i == 3 else [(1, spots[i + 1]), (0, spots[i + 1])])
            mesh.add(ends, patch("feeler", uv), inside=(points[i] + points[i + 1]) / 2, island="feeler", mirrored=True)
    body = model.mesh("body")
    add_single(body, "scale", [(0.040, 0.166, 0.088), (0.066, 0.162, 0.088), (0.066, 0.172, 0.022)], [(0, 1), (1, 1), (0.6, 0)], side)
    for foot, end in (((0.010, 0.180, 0.066), (0.052, 0.232, -0.085)), ((0.010, 0.176, 0.066), (0.026, 0.196, -0.100))):
        foot = np.array(foot)
        add_single(body, "thread", [foot, foot + (0.009, 0.003, 0), end], [(0, 0), (1, 0), (0.5, 1)], side)
    # from afar flat threads, wide enough to be seen
    model.far[name], model.far[f"{name}_tip"] = Mesh(), Mesh()
    for bone, a, b, wide in ((name, 0, 2, (0.012, 0.007)), (f"{name}_tip", 2, 3, (0.007, 0.005)), (f"{name}_tip", 3, 4, (0.005, 0.002))):
        across = unit(np.cross(points[b] - points[a], (0, 1, 0)))
        across = unit(across + (0, 0.6, 0)) * LENGTH
        model.far[bone].add([points[a] - wide[0] * across, points[a] + wide[0] * across, points[b] + wide[1] * across, points[b] - wide[1] * across],
                            patch("feeler", [(0, spots[a]), (1, spots[a]), (1, spots[b]), (0, spots[b])]), outward=(0, 1, 0), island="feeler", mirrored=True)


def add_single(mesh, island, points, spots, side):
    mesh.add([place(*flipped(p, side)) for p in points], patch(island, spots), outward=(0, 1, 0), island=island, mirrored=True)


def add_jaws(mesh):
    """The outermost pair of mouthparts, folded forwards under the head."""
    for _, side in SIDES:
        rows = [[(0.006, 0.094, 0.160), (0.033, 0.094, 0.160), (0.020, 0.064, 0.160)], [(0.006, 0.106, 0.098), (0.032, 0.108, 0.098), (0.019, 0.076, 0.100)]]
        rows = [[place(*flipped(p, side)) for p in row] for row in rows]
        tip = place(*flipped((0.015, 0.112, 0.046), side))
        for k, m in ((1, 2), (2, 0)):
            mesh.add([rows[0][k], rows[0][m], rows[1][m], rows[1][k]], patch("jaw", [(0, 1), (1, 1), (1, 0.4), (0, 0.4)]), outward=((1 if k == 1 else -1) * side, -0.8, 0), island="jaw", mirrored=True)
            mesh.add([rows[1][k], rows[1][m], tip], patch("jaw", [(0, 0.4), (1, 0.4), (0.5, 0)]), outward=((1 if k == 1 else -1) * side, -0.8, 0), island="jaw", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Tail: six rings, three on each bone, and the fan. For each border between two rings where it lies, half its width and
# the height of its back.

RINGS = np.array([(0.456, 0.0880, 0.233), (0.519, 0.0895, 0.231), (0.582, 0.0900, 0.223), (0.645, 0.0885, 0.211), (0.708, 0.0855, 0.196), (0.771, 0.0810, 0.179), (0.834, 0.0720, 0.160)])
OVERLAP, TUCKED = 0.018, 0.94
RING_CORNER, RING_STEP, RING_WIDE, UNDER_CORNER = (174, 3), 28, 25, (174, 84)
PLATE = 0.150               # how far the side plates hang below the back
FEMALE_TAIL = 1.13          # her rings are broader, to shelter the eggs


def ring_points(i, front):
    """Half a ring: the arch from the middle of the back to the side, and the lower edge from which the side plates are cut."""
    z, w, top = RINGS[i]
    if front:
        z, w, top = z - OVERLAP, w * TUCKED, top - 0.006
    low = top - PLATE * (0.95 if front else 1) * (1 if i < 5 else 0.90)
    return np.array([(0, top, z), (0.54 * w, top - 0.013, z), (0.90 * w, top - 0.046, z), (w, top - 0.090, z), (0.99 * w, low, z)])


RING_ARCS = np.array([0.5 * (arcs(ring_points(i, True)) + arcs(ring_points(i + 1, False))) for i in range(6)])


def tail_uv(ring, t, s):
    return RING_CORNER[0] + ring * RING_STEP + t * RING_WIDE, RING_CORNER[1] + s * DENSITY


def add_ring(mesh, first, last, points=range(5), far=False, broad=1.0):
    front, back, points = ring_points(first, True), ring_points(last, False), list(points)
    s = 0.5 * (arcs(front) + arcs(back))  # the picture runs evenly round the ring, so that the borders between its stripes stay level
    middle = (front.mean(axis=0) + back.mean(axis=0)) / 2 * (0, 1, 1)
    for k, m in zip(points, points[1:]):
        attrs = [(first, 0, s[k]), (last - 1, 1, s[k]), (last - 1, 1, s[m]), (first, 0, s[m])]
        add_pair(mesh, "tail", [p * (broad, 1, 1) for p in (front[k], back[k], back[m], front[m])], [tail_uv(*a) for a in attrs], attrs, inside=middle, far=far)


def add_under(mesh, first, last, broad=1.0):
    ends = [RINGS[first], RINGS[last]]
    if first == 0:  # reaches under the shell, so that no gap opens there
        start = [(0.90 * ends[0][1], 0.090, 0.434), (0, 0.082, 0.434)]
    else:
        start = [(0.90 * ends[0][1], ends[0][2] - 0.105, ends[0][0] - 0.01), (0, ends[0][2] - 0.128, ends[0][0] - 0.01)]
    points = [start[1], (0, ends[1][2] - 0.112, ends[1][0]), (0.94 * ends[1][1], ends[1][2] - 0.098, ends[1][0]), start[0]]
    add_pair(mesh, "under", [np.array(p) * (broad, 1, 1) for p in points], [(UNDER_CORNER[0] + (z - 0.434) * DENSITY, UNDER_CORNER[1] + x * DENSITY) for x, _, z in points], [(z, x) for x, _, z in points], outward=(0, -1, 0))


# Plates of the fan, each from its root to its end: corner on the texture, corners of the plate in space, and their
# places in the plane of the plate (along it, across it). The outer ones are bent along the middle.
FAN = {"telson": ((347, 3), [(0, 0.153, 0.818), (0.044, 0.142, 0.818), (0.050, 0.062, 0.988), (0, 0.070, 0.996)]),
       "inner": ((368, 3), [(0.020, 0.130, 0.826), (0.056, 0.126, 0.816), (0.140, 0.046, 0.952), (0.050, 0.054, 1.006)]),
       "outer": ((407, 3), [(0.044, 0.120, 0.824), (0.086, 0.112, 0.806), (0.214, 0.030, 0.892), (0.122, 0.038, 0.986)])}


def add_fan(mesh, far=False):
    for name, (corner, points) in FAN.items():
        points = np.array(points)
        along = unit(points[2] + points[3] - points[0] - points[1])
        across = points[1] - points[0]
        across = unit(across - along * np.dot(across, along))
        flat = np.stack([(points - points[0]) @ across, (points - points[0]) @ along], axis=1)
        uvs = np.array(corner) + (flat - flat.min(axis=0)) * DENSITY
        attrs = np.array([(0, 0), (0, 1), (1, 1), (1, 0)], float)
        quads = [(points, uvs, attrs)]
        if name == "outer" and not far:
            a, b = [np.stack([v[0] + 0.5 * (v[1] - v[0]), v[3] + 0.5 * (v[2] - v[3])]) for v in (points, uvs)]
            a = a + (0, 0.010, 0)
            quads = [(np.stack([points[0], a[0], a[1], points[3]]), np.stack([uvs[0], b[0], b[1], uvs[3]]), np.array([(0, 0), (0, 0.5), (1, 0.5), (1, 0)])),
                     (np.stack([a[0], points[1], points[2], a[1]]), np.stack([b[0], uvs[1], uvs[2], b[1]]), np.array([(0, 0.5), (0, 1), (1, 1), (1, 0.5)]))]
        for p, uv, at in quads:
            add_pair(mesh, name, p, [tuple(c) for c in uv], [tuple(c) for c in at], outward=(0, 1, 0.2), far=far)


# ---------------------------------------------------------------------------------------------
# Limbs.

def section(point, along, up, high, wide):
    up = unit(up - along * np.dot(up, along))
    side = np.cross(along, up)
    return np.array([point + high * up, point + wide * side, point - high * up, point - wide * side])


def add_tube(mesh, island, rings, spots, corner, breadth, first, far=False):
    """Skin over rings of three or four corners, the first of them the upper edge. `spots` says how far along the limb
    each ring lies on the texture; across, the picture runs from the upper edge to the lower one, the same on both sides."""
    n = len(rings[0])
    faces = {4: [(0, 1, 0, 0.5), (1, 2, 0.5, 1), (2, 3, 1, 0.5), (3, 0, 0.5, 0)], 3: [(0, 1, 0, 0.8), (1, 2, 0.8, 1), (2, 0, 0.8, 0)]}[n]
    if far:
        faces = [(0, 1, 0, 0.9), (0, n - 1, 0, 0.9)]
    for i in range(len(rings) - 1):
        middle = (rings[i].mean(axis=0) + rings[i + 1].mean(axis=0)) / 2
        for number, (k, m, q, r) in enumerate(faces):
            ends = [(i, k, q), (i + 1, k, q), (i + 1, m, r), (i, m, r)]
            mesh.add([rings[a][c] for a, c, _ in ends], [(corner[0] + spots[a] * DENSITY, corner[1] + v * breadth) for a, _, v in ends], inside=middle, island=island,
                     attrs=[(spots[a], v) for a, _, v in ends], mirrored=bool(not first or number >= (n + 1) // 2 or far))


#        hip                    knee                   foot
LEGS = {1: ((0.058, 0.074, 0.290), (0.176, 0.148, 0.226), (0.284, 0, 0.146)),
        2: ((0.064, 0.074, 0.340), (0.198, 0.158, 0.300), (0.322, 0, 0.246)),
        3: ((0.064, 0.074, 0.388), (0.196, 0.158, 0.404), (0.316, 0, 0.430)),
        4: ((0.056, 0.078, 0.432), (0.164, 0.148, 0.508), (0.254, 0, 0.606))}
LEG_CORNERS = {1: ((314, 128), (384, 128)), 2: ((314, 142), (384, 142)), 3: ((314, 156), (384, 156)), 4: ((314, 170), (384, 170))}
LEG_BREADTH = 10
UPPER_SPOTS, LOWER_SPOTS = (0.0, 0.160), (0.0, 0.105, 0.210)


class Leg:
    def __init__(self, number, side):
        self.number, self.side = number, side
        self.hip, self.knee, self.foot = (place(*flipped(p, side)) for p in LEGS[number])
        a, b = self.knee - self.hip, self.foot - self.knee
        self.thigh, self.shin = np.linalg.norm(a), np.linalg.norm(b)
        self.hinge = unit(np.cross(a, b))
        self.name = f"leg_{'right' if side > 0 else 'left'}_{number}"

    def solve(self, foot, hip):
        """How thigh and shin are turned, in the space of the model, when the foot stands there."""
        way = foot - hip
        far = min(np.linalg.norm(way), 0.995 * (self.thigh + self.shin))
        e = unit(way)
        rest = self.foot - self.hip
        yaw = np.arctan2(way[2], way[0]) - np.arctan2(rest[2], rest[0])
        n = about((0, -1, 0), np.degrees(yaw)) @ self.hinge
        n = unit(n - e * np.dot(e, n))
        cos = np.clip((self.thigh ** 2 + far ** 2 - self.shin ** 2) / (2 * self.thigh * far), -1, 1)
        knee = self.thigh * (cos * e + np.sqrt(1 - cos ** 2) * np.cross(e, n))
        shin = far * e - knee
        return frame(knee, n) @ frame(self.knee - self.hip, self.hinge).T, frame(shin, n) @ frame(self.foot - self.knee, self.hinge).T


def add_leg(model, leg):
    up, s = np.array([0, 1.0, 0]), LENGTH
    a, b = unit(leg.knee - leg.hip), unit(leg.foot - leg.knee)
    bow = np.cross(leg.hinge, b)
    bow = bow if bow[1] > 0 else -bow

    def wedge(point, along, over, high, wide):
        ring = section(point, along, over, high * s, wide * s)
        return np.array([ring[0], ring[1] + 0.8 * (ring[2] - point), ring[3] + 0.8 * (ring[2] - point)])
    upper = [wedge(leg.hip, a, up, 0.0150, 0.0130), wedge(leg.knee + 0.004 * s * a, a, up, 0.0140, 0.0120)]
    middle = leg.knee + 0.50 * leg.shin * b + 0.010 * s * bow
    lower = [wedge(leg.knee - 0.006 * s * b, unit(a + 1.4 * b), bow, 0.0150, 0.0130), wedge(middle, b, bow, 0.0110, 0.0095)]
    thigh, shin = model.bone(leg.name, "body", leg.hip), model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    corners, own = LEG_CORNERS[leg.number], leg.side > 0
    islands = f"upper_{leg.number}", f"lower_{leg.number}"
    add_tube(thigh, islands[0], upper, UPPER_SPOTS, corners[0], LEG_BREADTH, own)
    tip = np.repeat([leg.foot], 3, axis=0)
    add_tube(shin, islands[1], lower + [tip], LOWER_SPOTS, corners[1], LEG_BREADTH, own)
    if leg.number < 3:  # the second finger of the tiny pincers
        ahead = unit(np.cross(leg.hinge, b) * 0.4 + np.array([0, 0, -1.0]))
        root = leg.foot - 0.046 * s * b
        points = [root, root + 0.032 * s * b + 0.013 * s * ahead, root + 0.014 * s * b]
        shin.add(points, [(corners[1][0] + DENSITY * t, corners[1][1] + 5) for t in (0.165, 0.208, 0.185)], outward=(leg.side, 0.6, 0), island=islands[1], mirrored=True)
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()
    add_tube(thigh, islands[0], upper, UPPER_SPOTS, corners[0], LEG_BREADTH, False, far=True)
    add_tube(shin, islands[1], [lower[0], tip], (0.0, 0.210), corners[1], LEG_BREADTH, False, far=True)


# A claw: the arm with its wrist, the hand with its fixed finger, which lies outside, and the movable finger inside.
SHOULDER, ELBOW, WRIST = (0.068, 0.100, 0.245), (0.186, 0.114, 0.128), (0.236, 0.078, 0.040)
HAND_ALONG, HAND_INNER = unit((-0.22, -0.045, -1)), (-1, 0.36, 0)
ARM_CORNER, ARM_BREADTH, ARM_SPOTS = (162, 218), 32, (0.0, 0.130, 0.178, 0.245, 0.285)
# Of each hand: rows of the palm, the fixed and the movable finger, each row (along, inner edge, outer edge, half thickness);
# the tips; where the finger is hinged; the places of the pale knobs on the inner edge and of the teeth on the fixed finger.
HANDS = {
    "crusher": {"palm": [(-0.008, 0.024, -0.026, 0.022), (0.040, 0.056, -0.054, 0.036), (0.105, 0.068, -0.077, 0.043), (0.172, 0.062, -0.084, 0.039)],
                "fixed": [(0.160, 0.000, -0.084, 0.036), (0.232, -0.016, -0.075, 0.031), (0.305, -0.014, -0.050, 0.021)], "fixed_tip": (0.370, 0.004),
                "moving": [(0.156, 0.066, 0.008, 0.031), (0.222, 0.075, 0.020, 0.028), (0.292, 0.057, 0.016, 0.018)], "moving_tip": (0.348, 0.014),
                "pivot": (0.164, 0.044), "knobs": (0.034, 0.066, 0.100, 0.134), "teeth": ((0.204, 0.010), (0.234, 0.012), (0.263, 0.008))},
    "cutter": {"palm": [(-0.008, 0.021, -0.022, 0.019), (0.040, 0.043, -0.038, 0.028), (0.105, 0.050, -0.053, 0.032), (0.166, 0.045, -0.057, 0.029)],
               "fixed": [(0.154, 0.000, -0.057, 0.027), (0.245, -0.009, -0.049, 0.021), (0.328, -0.006, -0.032, 0.013)], "fixed_tip": (0.396, 0.006),
               "moving": [(0.150, 0.048, 0.005, 0.023), (0.232, 0.052, 0.010, 0.019), (0.316, 0.039, 0.010, 0.012)], "moving_tip": (0.380, 0.013),
               "pivot": (0.158, 0.030), "knobs": (0.034, 0.066, 0.100, 0.134), "teeth": ()}}
HAND_CORNERS = {"crusher_up": (6, 158), "crusher_down": (6, 223), "cutter_up": (162, 146), "cutter_down": (162, 192)}
MALE_HAND, MALE_BREADTH, MALE_ARM = 1.20, 1.08, 1.15     # against the claws of a female


class Claw:
    def __init__(self, side, male=False):
        self.side, self.kind = side, "crusher" if side > 0 else "cutter"
        self.shoulder, self.elbow, self.wrist = (place(*p) for p in (SHOULDER, ELBOW, WRIST))
        self.size, self.broad, self.arm = LENGTH * (MALE_HAND if male else 1), MALE_BREADTH if male else 1, LENGTH * (MALE_ARM if male else 1)
        self.along = HAND_ALONG
        self.inner = unit(np.array(HAND_INNER) - HAND_ALONG * np.dot(HAND_INNER, HAND_ALONG))
        self.over = np.cross(self.inner, self.along)
        self.over = self.over if self.over[1] > 0 else -self.over
        self.name = f"claw_{'right' if side > 0 else 'left'}"

    def at(self, a, b, c):
        """A point of the hand: along it, towards the animal's middle, and up."""
        return flipped(self.wrist + self.size * (a * self.along + self.broad * (b * self.inner + c * self.over)), self.side)

    def axes(self):
        """Along the hand and towards the movable finger, in the space of the model."""
        return flipped(self.along, self.side), flipped(self.inner, self.side)

    def reach(self):
        return flipped(self.wrist - self.shoulder, self.side)


def add_claw(model, side):
    claw = Claw(side)
    arm = model.bone(claw.name, "body", flipped(claw.shoulder, side))
    hand = model.bone(f"{claw.name}_hand", claw.name, flipped(claw.wrist, side))
    finger = model.bone(f"{claw.name}_finger", f"{claw.name}_hand", claw.at(*HANDS[claw.kind]["pivot"], 0))
    far = [model.far.setdefault(f"{claw.name}{part}", Mesh()) for part in ("", "_hand", "_finger")]
    male = [model.male.setdefault(f"{claw.name}{part}", Mesh()) for part in ("", "_hand", "_finger")]
    add_arm(claw, arm, side > 0, far[0])
    add_arm(Claw(side, male=True), male[0], False)
    add_hand(claw, hand, finger, True, *far[1:])
    add_hand(Claw(side, male=True), *male[1:], False)


def add_arm(claw, arm, own, far=None):
    s, side = claw.arm, claw.side
    a, b = unit(claw.elbow - claw.shoulder), unit(claw.wrist - claw.elbow)
    up = np.array([0, 1.0, 0])
    rings = [section(claw.shoulder, a, up, 0.024 * s, 0.021 * s), section(claw.elbow - 0.026 * s * a, a, up, 0.038 * s, 0.029 * s),
             section(claw.elbow + 0.012 * s * unit(a + b), unit(a + b), up, 0.031 * s, 0.032 * s), section(claw.elbow + 0.056 * s * b, b, up, 0.040 * s, 0.041 * s),
             section(claw.wrist + 0.004 * LENGTH * b, b, up, 0.025 * s, 0.026 * s)]
    rings = [np.array([flipped(p, side) for p in r]) for r in rings]
    add_tube(arm, "arm", rings, ARM_SPOTS, ARM_CORNER, ARM_BREADTH, own)
    if far is not None:
        add_tube(far, "arm", [rings[0], rings[3], rings[4]], (0.0, 0.245, 0.285), ARM_CORNER, ARM_BREADTH, False, far=True)


def add_hand(claw, hand, finger, own, far_hand=None, far_finger=None):
    side, shape = claw.side, HANDS[claw.kind]

    def hexagon(at, inner, outer, thick):
        mid, half = (inner + outer) / 2, (inner - outer) / 2
        return [(at, inner, 0), (at, mid + 0.50 * half, thick), (at, mid - 0.45 * half, thick), (at, outer, 0), (at, mid - 0.45 * half, -thick), (at, mid + 0.50 * half, -thick)]

    def diamond(at, inner, outer, thick, lean=0.55):
        middle = outer + lean * (inner - outer)
        return [(at, inner, 0), (at, middle, thick), (at, outer, 0), (at, middle, -thick)]

    def show(points, moving=False):
        island = f"{claw.kind}_{'up' if np.mean(points, axis=0)[2] > 0 else 'down'}"
        x, y = HAND_CORNERS[island]
        return [claw.at(*p) for p in points], [(x + p[0] * DENSITY, y - p[1] * DENSITY - 3 * moving) for p in points], island  # room between the fingers

    def skin(mesh, rows, moving=False, far=False):
        for r0, r1 in zip(rows, rows[1:]):
            middle = claw.at(*((np.mean(r0, axis=0) + np.mean(r1, axis=0)) / 2))
            for i in range(len(r0)):
                j = (i + 1) % len(r0)
                points = [r0[i], r1[i], r1[j], r0[j]]
                space, uvs, island = show(points, moving)
                mesh.add(space, uvs, inside=middle, island=island, attrs=[(p[0], p[1], float(moving)) for p in points], mirrored=far or not own)

    def cone(mesh, foot, way, wide, high):
        """A blunt knob of three faces, in the space of the hand."""
        foot, way = np.array(foot, float), unit(way)
        ring = ring_about(foot, way, wide, (90, 210, 330))
        for k in range(3):
            mesh.add([claw.at(*p) for p in (ring[k], ring[(k + 1) % 3], foot + high * way)], patch("knob", [(0, 1), (1, 1), (0.5, 0)]), inside=claw.at(*(foot - 0.01 * way)), island="knob", mirrored=True)

    if far_hand is not None:
        rows = shape["palm"]
        skin(far_hand, [diamond(*p) for p in (rows[0], rows[2])] + [diamond(*shape["fixed"][0][:1], 0.5 * rows[3][1], *shape["fixed"][0][2:]), diamond(*shape["fixed"][2]), [(*shape["fixed_tip"], 0)] * 4], far=True)
        root, middle, _ = shape["moving"]
        for sign in (1, -1):
            space, uvs, island = show([(root[0] - 0.02, root[1], 0), (middle[0], middle[1], 0), (*shape["moving_tip"], 0), (root[0], root[2], sign * root[3])], True)
            far_finger.add(space, uvs, outward=flipped(claw.over * sign, side), island=island, mirrored=True)
    palm = [hexagon(*p) for p in shape["palm"]]
    skin(hand, palm)
    for half in ((0, 1, 2, 3), (3, 4, 5, 0)):  # the end of the palm between the fingers
        ends = [palm[-1][i] for i in half]
        _, uvs, island = show([(a, b, abs(c)) for a, b, c in ends])  # both dark
        hand.add([claw.at(*p) for p in ends], [(u - 16, v) for u, v in uvs], outward=flipped(claw.along, side), island=island, mirrored=True)
    skin(hand, [diamond(*p) for p in shape["fixed"]] + [[(*shape["fixed_tip"], 0)] * 4])
    skin(finger, [diamond(*p) for p in shape["moving"]] + [[(*shape["moving_tip"], 0)] * 4], moving=True)
    for at in shape["knobs"]:
        cone(hand, (at, np.interp(at, [p[0] for p in shape["palm"]], [p[1] for p in shape["palm"]]) - 0.004, 0.006), (0, 1, 0.55), 0.0090, 0.0135)
    for at, high in shape["teeth"]:
        cone(hand, (at, np.interp(at, [p[0] for p in shape["fixed"]], [p[1] for p in shape["fixed"]]) - 0.003, 0), (0, 1, 0), 0.0135, high)


BODY = place(0, 0.155, 0.36)     # what the body turns about
HINGES = {"tail_1": (0, 0.212, 0.460), "tail_2": (0, 0.190, 0.640), "tail_fan": (0, 0.143, 0.826)}


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", BODY)
    add_shell(body)
    add_jaws(body)
    model.far["body"] = Mesh()
    add_shell(model.far["body"], (0, 2, 4, 5), (0, 2, 4, 6), far=True)
    for bone, parent, first, last in (("tail_1", "body", 0, 3), ("tail_2", "tail_1", 3, 6)):
        mesh, far = model.bone(bone, parent, place(*HINGES[bone])), model.far.setdefault(bone, Mesh())
        for skin, broad in ((mesh, FEMALE_TAIL), (model.male.setdefault(bone, Mesh()), 1.0)):
            for i in range(first, last):
                add_ring(skin, i, i + 1, broad=broad)
            add_under(skin, first, last, broad)
        add_ring(far, first, last, (0, 1, 3, 4), far=True, broad=FEMALE_TAIL)
    add_fan(model.bone("tail_fan", "tail_2", place(*HINGES["tail_fan"])))
    add_fan(model.far.setdefault("tail_fan", Mesh()), far=True)
    for name, side in SIDES:
        add_eye(model.bone(f"eye_{name}", "body", place(*flipped(EYE_ROOT, side))), side)
        add_eye(model.far.setdefault(f"eye_{name}", Mesh()), side, far=True)
        add_feelers(model, side)
    for _, side in SIDES:
        add_claw(model, side)
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side))
    return model


# ---------------------------------------------------------------------------------------------
# Painting.

BLUE = [(14, 16, 25), (20, 24, 38), (28, 34, 54), (40, 49, 75), (66, 80, 108)]
STOPS = [0.05, 0.30, 0.52, 0.76, 0.98]
CREAM, YELLOW, ORANGE, BRIGHT = (222, 206, 168), (214, 172, 104), (204, 128, 62), (34, 66, 122)


def line(x, y, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, y, points)[0])


def grain_of(x, y, seed, scale=1.0):
    return cell_random(np.floor(x * DENSITY * scale), np.floor(y * DENSITY * scale), seed)


def flecks(x, y, seed, share):
    """Marbling: 1 in the pale spots, which cover about this share of the skin and run into one another where it is large."""
    field = 0.50 * noise(x * 78, y * 78, seed) + 0.50 * noise(x * 150 + 9, y * 150, seed + 1)
    limit = np.interp(share, (0, 0.05, 0.25, 0.5, 0.75, 1), (1.0, 0.80, 0.64, 0.50, 0.37, 0.0))
    return step(limit - 0.045, limit + 0.035, field)


GROOVE = [(0.5 * (SHELL[2][k][2] + SHELL[3][k][2]), 0.5 * (arcs(SHELL[2])[k] + arcs(SHELL[3])[k])) for k in range(5)]


def paint_shell(m):
    """Smooth blue-black with few pale dots on the back; down the flanks they grow and merge into a yellowish marbling.
    The groove across, the seam along the back, pale orange breast between the legs."""
    z, s, y = m[..., 0], m[..., 1], m[..., 2]
    cloud = 0.65 * noise(z * 12 + 3, s * 12, 5) + 0.35 * noise(z * 34, s * 34 + 7, 6)
    colour = ramp(0.42 + 0.60 * (cloud - 0.5) + 0.12 * step(0.05, 0.0, s) + 0.10 * step(0.07, 0.13, s), STOPS, BLUE)
    share = 0.030 + 0.05 * step(0.05, 0.10, s) + 0.34 * step(0.165, 0.085, y) + 0.30 * step(0.105, 0.065, y)
    share = share + 0.10 * step(0.14, 0.09, z) * (s > 0.03)
    pale = ramp(y, [0.07, 0.12, 0.18], [ORANGE, YELLOW, CREAM])
    colour = mix(colour, pale, 0.80 * flecks(z, s, 15, share))
    # groove, with a pale brim behind it, and the light patches where the muscles of the jaws are fixed
    colour = mix(colour, (11, 13, 24), 0.80 * line(z, s, GROOVE, 0.0080))
    colour = mix(colour, (96, 110, 138), 0.38 * line(z, s, [(a + 0.008, b) for a, b in GROOVE], 0.005))
    colour = mix(colour, CREAM, 0.55 * step(0.030, 0.012, np.hypot(z - 0.236, s - 0.066)) * (noise(z * 170, s * 170, 16) > 0.62))
    # the seam along the back
    colour = mix(colour, (112, 124, 148), 0.34 * (z > 0.075) * step(0.0040, 0.0015, s))
    colour = mix(colour, (13, 16, 29), 0.45 * (z > 0.075) * step(0.0035, 0.0055, s) * step(0.010, 0.007, s))
    # behind the eye a pale spine, below it the light cheek
    colour = mix(colour, CREAM, 0.85 * line(z, s, [(0.089, 0.047), (0.100, 0.048)], 0.008))
    colour = mix(colour, CREAM, 0.80 * step(0.013, 0.007, np.hypot(z - 0.100, s - 0.088)))
    colour = mix(colour, YELLOW, 0.70 * step(0.011, 0.006, np.hypot(z - 0.118, s - 0.106)))
    # rostrum: dark, its edges a little lighter
    edge = np.interp(z, (0, 0.036, 0.075), (0.0, 0.0165, 0.030))
    ahead = step(0.085, 0.070, z)
    colour = mix(colour, (96, 112, 146), 0.60 * ahead * step(0.0060, 0.0025, np.abs(s - edge)))
    colour = mix(colour, (222, 184, 134), 0.8 * step(0.012, 0.003, z))
    # rim of the shell behind and below, then the breast
    hind = np.interp(s, arcs(SHELL[5]), SHELL[5][:, 2]) - z
    colour = mix(colour, (138, 148, 166), 0.62 * (z > 0.42) * step(0.0065, 0.0035, hind) * step(0.0, 0.0015, hind))
    colour = mix(colour, (13, 16, 29), 0.45 * (z > 0.42) * step(0.013, 0.010, hind) * step(0.0065, 0.008, hind))
    lower = np.interp(z, SHELL[:, EDGE, 2], [arcs(r)[EDGE] for r in SHELL])
    breast = mix(np.full((*z.shape, 3), (214, 170, 116)), (188, 130, 80), noise(z * 24, s * 24, 10))
    breast = mix(breast, (70, 76, 104), 0.55 * flecks(z, s, 19, 0.16))
    for at in (0.250, 0.300, 0.350, 0.398, 0.44):
        breast = mix(breast, (112, 82, 64), 0.6 * step(0.006, 0.0025, np.abs(z - at)))
    colour = mix(colour, breast, step(-0.002, 0.002, s - lower))
    colour = mix(colour, (90, 70, 66), 0.6 * step(0.005, 0.002, np.abs(s - lower)))
    grain = grain_of(z, s, 13)
    return colour + ((grain > 0.88) * 7.0 - (grain < 0.12) * 4.0)[..., None]


def paint_face(m):
    """Between the feelers: white and yellow joints of their roots with dark blue gaps."""
    x, y = m[..., 0], m[..., 1]
    colour = mix(np.full((*x.shape, 3), (34, 44, 76)), (20, 24, 42), noise(x * 60, y * 60, 21))
    colour = mix(colour, CREAM, 0.85 * step(0.012, 0.007, np.hypot(x - 0.036, y - 0.146)))
    colour = mix(colour, CREAM, 0.80 * step(0.008, 0.004, np.hypot(x - 0.013, y - 0.176)))
    colour = mix(colour, YELLOW, 0.80 * line(x, y, [(0.012, 0.128), (0.034, 0.118)], 0.008))
    colour = mix(colour, (12, 13, 24), 0.80 * step(0.192, 0.202, y))
    return mix(colour, (14, 16, 28), 0.75 * line(x, y, [(0.0, 0.10), (0.0, 0.19)], 0.006))


def paint_keel(m):
    return mix(np.full((*m.shape[:-1], 3), (96, 104, 128)), (36, 42, 66), step(0.003, 0.014, m[..., 1]))


def plate_edge(ring, t):
    """How far down the side plate reaches: a triangle with its point behind the middle; that of the first ring is short."""
    deep = RING_ARCS[ring, 4] - 0.002 - np.array([0.006, 0, 0, 0, 0, 0.004])[ring]
    x = np.clip(np.where(t < 0.70, (0.70 - t) / 0.55, (t - 0.70) / 0.33), 0, 1)
    x = np.where((ring == 0) & (t < 0.70), 0.35 * x, x)  # in front the first closes the gap behind the shell
    return deep - 0.044 * x ** 1.35


def paint_tail(m):
    """Each ring smooth and dark, with a thin pale hind edge; flecks run together on the side plates, whose points are orange."""
    ring, t, s = np.rint(m[..., 0]).astype(int), m[..., 1], m[..., 2]
    along = 0.44 + (ring + t) * 0.066
    cloud = 0.65 * noise(along * 22, s * 14, 31) + 0.35 * noise(along * 50, s * 36, 32)
    colour = ramp(0.42 + 0.60 * (cloud - 0.5) + 0.12 * step(0.04, 0.0, s), STOPS, BLUE)
    low = step(0.095, 0.165, s)
    share = 0.030 + 0.04 * step(0.05, 0.08, s) + 0.42 * low
    colour = mix(colour, mix(np.full((*s.shape, 3), CREAM), ORANGE, step(0.11, 0.175, s)), 0.80 * flecks(along, s, 35, share))
    colour = mix(colour, (13, 16, 29), 0.60 * step(0.40, 0.20, t))
    colour = mix(colour, (140, 146, 158), 0.56 * step(0.92, 0.96, t))
    colour = mix(colour, (13, 16, 29), 0.40 * step(0.80, 0.84, t) * (t < 0.89))
    brim = plate_edge(ring, t) - s
    colour = mix(colour, (208, 136, 72), 0.80 * step(0.012, 0.005, brim) * step(0.130, 0.145, s))
    grain = grain_of(along, s, 33)
    return colour + ((grain > 0.88) * 7.0 - (grain < 0.12) * 4.0)[..., None], brim > 0


def paint_under(m):
    """Pale skin with a bar for each ring, and the small swimming legs in two rows."""
    z, x = m[..., 0], m[..., 1]
    colour = mix(np.full((*z.shape, 3), (212, 176, 124)), (184, 138, 90), noise(z * 30, x * 30, 41))
    for at in RINGS[:, 0]:
        colour = mix(colour, (88, 82, 100), 0.65 * step(0.007, 0.003, np.abs(z - at)))
    legs = np.min([paintkit.segment_distance(z, x, (at + 0.020, 0.062), (at + 0.026 + 0.022, 0.028))[0] for at in RINGS[1:5, 0]], axis=0)
    return mix(colour, (190, 98, 56), 0.75 * step(0.010, 0.007, legs))


def paint_fan(name):
    """Bright deep blue plates with a wide pale hem of bristles."""
    def painter(m):
        t, w = m[..., 0], m[..., 1]
        far = w if name == "telson" else np.abs(2 * w - 1)  # the middle plate is painted by halves
        seed = {"telson": 51, "inner": 53, "outer": 55}[name]
        colour = ramp(0.45 + 0.6 * (noise(t * 6, w * 5, seed) - 0.5), STOPS, BLUE)
        colour = mix(colour, BRIGHT, 0.66 * step(0.15, 0.60, t))
        if name != "telson":
            colour = mix(colour, (60, 90, 140), 0.36 * step(0.14, 0.04, far) * step(0.9, 0.6, t))
        colour = mix(colour, CREAM, 0.55 * flecks(t * 0.17, w * 0.09, seed + 2, 0.035) * (t < 0.72))
        rounding = np.clip((t - (0.62 if name == "telson" else 0.50)) / (0.38 if name == "telson" else 0.50), 0, 1)
        limit = np.sqrt(np.clip(1 - rounding ** 2.4, 0, 1)) * np.interp(t, (0, 0.30), (0.74, 1.0))
        inside = limit - far
        near = np.minimum(inside * (0.9 if name == "telson" else 0.55), 1.0 * (1 - t))
        if name == "outer":  # the seam across, set with fine teeth
            seam = np.abs(t - 0.62 + 0.05 * far)
            colour = mix(colour, (13, 16, 30), 0.60 * step(0.060, 0.030, seam))
            colour = mix(colour, (206, 176, 130), 0.75 * step(0.022, 0.010, seam))
        hem = step(0.135, 0.100, near) * step(0.30, 0.48, t)
        rays = 0.5 + 0.5 * np.sin(w * (26 if name == "telson" else 44))
        colour = mix(colour, mix(np.full((*t.shape, 3), (206, 146, 88)), (228, 184, 128), rays), 0.92 * hem)
        colour = mix(colour, (14, 17, 32), 0.45 * step(0.16, 0.04, t))
        return colour, inside > 0
    return painter


def paint_leg(length, upper, seed):
    """Blue, brighter further out, with pale joints and red-orange hints towards the claw."""
    def painter(m):
        s, q = m[..., 0], m[..., 1]
        way = s / length
        run = 0.5 * way if upper else 0.5 + 0.5 * way
        colour = ramp(run + 0.08 * (noise(s * 60, q * 3, seed) - 0.5), [0.0, 0.3, 0.6, 0.82, 0.92, 1.0], [(28, 37, 62), (27, 44, 80), (32, 56, 98), (46, 72, 108), (168, 88, 56), (200, 112, 66)])
        colour = mix(colour, colour * 0.70, 0.75 * step(0.35, 0.0, q) * step(0.9, 0.7, run))
        colour = mix(colour, (166, 150, 134), 0.40 * step(0.6, 1.0, q))
        colour = mix(colour, CREAM, 0.55 * flecks(s, q * 0.03, seed + 40, 0.06))
        for at in ((0.0, 1.0) if upper else (0.0, 0.46)):
            colour = mix(colour, (214, 150, 104), 0.72 * step(0.055, 0.025, np.abs(way - at)))
            colour = mix(colour, (15, 20, 40), 0.45 * step(0.035, 0.012, np.abs(way - at - 0.075)))
        return colour
    return painter


def paint_arm(m):
    """The upper arm bright blue with pale specks, the wrist dark like the hand; white knobs and orange joints between."""
    s, q = m[..., 0], m[..., 1]
    colour = ramp(0.44 + 0.7 * (noise(s * 26, q * 3, 71) - 0.5), STOPS, BLUE)
    colour = mix(colour, (32, 76, 118), 0.58 * step(0.150, 0.120, s))
    colour = mix(colour, (176, 132, 90), 0.70 * step(0.55, 0.90, q))
    colour = mix(colour, CREAM, 0.72 * flecks(s, q * 0.085, 73, 0.07 + 0.14 * step(0.4, 0.8, q)))
    colour = mix(colour, (222, 162, 106), 0.80 * step(0.008, 0.004, np.abs(s - 0.146)))
    colour = mix(colour, (13, 16, 29), 0.65 * step(0.010, 0.005, np.abs(s - 0.160)))
    for at, over in ((0.118, 0.0), (0.136, 0.16), (0.194, 0.0), (0.217, 0.0), (0.241, 0.0), (0.262, 0.16)):
        colour = mix(colour, (238, 224, 194), 0.90 * step(0.0075, 0.0045, np.hypot(s - at, 0.085 * (q - over))))
    return mix(colour, (214, 146, 92), 0.75 * step(0.272, 0.280, s))


def paint_hand(kind, above):
    """Above dark blue, marbled towards the edge, with a pale outer rim; below pale orange with blue clouds. Fingers end in
    orange and a whitish tip. The crusher has a few blunt knobs along its edges, the cutter a fine white saw."""
    shape = HANDS[kind]
    seed = {"crusher": 81, "cutter": 86}[kind] + 20 * (not above)

    def edge(part, column, a):
        rows = [(p[0], p[column]) for p in shape[part]] + ([shape[f"{part}_tip"]] if part != "palm" else [])
        return np.interp(a, [r[0] for r in rows], [r[1] for r in rows])

    def painter(m):
        a, b, moving = m[..., 0], m[..., 1], m[..., 2] > 0.5
        end = np.where(moving, shape["moving_tip"][0], shape["fixed_tip"][0])
        outer = np.where(a < shape["fixed"][0][0], edge("palm", 2, a), edge("fixed", 2, a))
        rim = np.where(moving, edge("moving", 1, a) - b, b - outer)  # distance from the edge that does not cut
        cloud = 0.6 * noise(a * 18, b * 18, seed) + 0.4 * noise(a * 46, b * 46, seed + 1)
        near_tip = step(0.135, 0.02, end - a)
        if above:
            colour = ramp(0.44 + 0.62 * (cloud - 0.5), STOPS, BLUE)
            colour = mix(colour, (92, 74, 66), 0.45 * step(0.10, 0.25, a) + 0.25 * near_tip)       # browner towards the fingers
            share = (0.06 + 0.34 * step(0.050, 0.016, rim) * ~moving + 0.24 * near_tip) * step(0.008, 0.016, rim)  # none on the steep rim, where they would be drawn out
            colour = mix(colour, mix(np.full((*a.shape, 3), YELLOW), CREAM, 0.4), 0.68 * flecks(a, b, seed + 2, share))
            colour = mix(colour, (214, 152, 90), 0.85 * step(0.0125, 0.0055, rim) * ~moving)
        else:
            colour = ramp(cloud, [0.2, 0.5, 0.8], [(196, 136, 82), (212, 164, 108), (222, 188, 138)])
            colour = mix(colour, (64, 70, 100), 0.62 * flecks(a, b, seed + 2, 0.20 * step(0.0, 0.03, rim) + 0.10))
        colour = mix(colour, (212, 134, 72), 0.62 * near_tip)
        colour = mix(colour, (240, 224, 192), 0.92 * step(0.030, 0.014, end - a))
        # cutting edges
        cut = np.abs(b - np.where(moving, edge("moving", 2, a), edge("fixed", 1, a)))
        beyond = a > shape["palm"][-1][0] + 0.004
        if kind == "crusher":
            colour = mix(colour, (206, 132, 84), 0.70 * beyond * step(0.013, 0.006, cut))
            for at, _ in shape["teeth"]:
                colour = mix(colour, (242, 230, 202), 0.90 * step(0.0125, 0.0085, np.hypot(a - at - 0.012 * moving, cut)))
        else:
            colour = mix(colour, (190, 112, 70), 0.55 * beyond * step(0.011, 0.006, cut))
            saw = np.floor(a * DENSITY / 2) % 2 == 0
            colour = mix(colour, (242, 230, 202), (0.55 + 0.35 * saw) * beyond * step(0.0065, 0.0040, cut))
        # pale rings round the knobs of the inner edge, and the hinge of the finger
        for at in shape["knobs"]:
            colour = mix(colour, (232, 206, 164), (0.85 if above else 0.4) * step(0.0100, 0.0065, np.hypot(a - at, b - edge("palm", 1, np.array(at)) + 0.004)) * ~moving)
        hinge = shape["moving"][0][0]
        if above:
            colour = mix(colour, (14, 16, 28), 0.70 * step(0.006, 0.003, np.abs(a - hinge - 0.008)) * (b > shape["moving"][0][2]))
            for over in (0.25, 0.75):
                spot = shape["moving"][0][2] + over * (shape["moving"][0][1] - shape["moving"][0][2])
                colour = mix(colour, (238, 214, 172), 0.88 * step(0.0085, 0.0055, np.hypot(a - hinge + 0.004, b - spot)))
        colour = mix(colour, (214, 146, 92), 0.6 * step(0.004, -0.003, a))
        grain = grain_of(a, b, seed + 4)
        return colour + ((grain > 0.86) * 8.0 - (grain < 0.10) * 5.0)[..., None]
    return painter


PAINTERS = {"shell": paint_shell, "face": paint_face, "keel": paint_keel, "tail": paint_tail, "under": paint_under, "arm": paint_arm,
            **{f"{kind}_{way}": paint_hand(kind, way == "up") for kind in HANDS for way in ("up", "down")},
            **{name: paint_fan(name) for name in FAN},
            **{f"upper_{n}": paint_leg(0.160, True, 90 + n) for n in LEGS}, **{f"lower_{n}": paint_leg(0.210, False, 95 + n) for n in LEGS}}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"eye": ([0, 0.40, 0.55, 0.70, 1], [(34, 34, 44), (18, 18, 25), (22, 22, 30), (196, 180, 146), (150, 132, 104)]),
             "feeler": ([0, 0.04, 0.05, 0.08, 0.09, 0.115, 0.13, 0.5, 1], [(32, 44, 80), (40, 58, 100), (222, 206, 168), (214, 184, 130), (40, 54, 92), (196, 140, 92), (150, 46, 30), (176, 56, 36), (190, 74, 48)]),
             "scale": ([0, 0.3, 1], [(224, 190, 140), (70, 88, 126), (38, 50, 84)]),
             "thread": ([0, 1], [(150, 52, 32), (204, 86, 50)]),
             "jaw": ([0, 0.36, 0.42, 1], [(196, 116, 66), (206, 170, 118), (30, 40, 74), (62, 84, 128)]),
             "knob": ([0, 0.7, 1], [(244, 234, 210), (236, 212, 172), (214, 164, 112)])}
    for name, (stops, colours) in fills.items():
        x, y, w, h = PATCHES[name]
        rows = ramp(np.linspace(0, 1, h), stops, colours)
        if name == "feeler":  # the many short joints of the whip
            rows[15:] *= np.where(np.arange(h - 15) % 3 == 0, 0.86, 1.04)[:, None]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = rows[:, None], True
    x, y, _, _ = PATCHES["eye"]
    colour[y + 2:y + 4, x + 5:x + 7] = (112, 114, 128)  # a glint, so that the eye does not look like a hole
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        painted = painter(attrs[mask])
        painted, kept = painted if isinstance(painted, tuple) else (painted, np.ones(len(painted), bool))
        part = np.zeros((HEIGHT, WIDTH, 4))  # the fourth value spreads the cut-out edge with the colours
        part[mask] = np.column_stack([painted, kept])
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = mask | (wide & ~alpha)
        colour[fresh], alpha[fresh] = part[fresh][:, :3], part[fresh][:, 3] > 0.5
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
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, near {np.argwhere(count > 1)[:3].tolist()}"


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
    """Front up, right side down, turned to the right; degrees. For a part behind its joint, pitch turns it down."""
    return about((0, -1, 0), yaw) @ about((1, 0, 0), pitch) @ about((0, 0, -1), roll)


class Pose:
    def __init__(self):
        self.shift, self.turn = np.zeros(3), np.eye(3)
        self.feet = {}     # how far each foot is from its resting place, in shares of the length
        self.arms = {}     # for each side how arm and hand are turned on the body, and how far the finger is open
        self.eyes = {}
        self.feelers = {}  # for each side how the antenna is turned, and how its end is bent
        self.tail = (0, 0, 0), 0  # how far each joint is bent under the body, and a turn to the side


def rotations(pose, legs, claws):
    """What each bone does relative to its parent, as matrices."""
    result = {"body": pose.turn}
    for leg in legs:
        hip = BODY + LENGTH * pose.shift + pose.turn @ (leg.hip - BODY)
        thigh, shin = leg.solve(leg.foot + LENGTH * np.asarray(pose.feet.get(leg.name, (0, 0, 0)), float), hip)
        result[leg.name], result[f"{leg.name}_lower"] = pose.turn.T @ thigh, thigh.T @ shin
    for claw in claws:
        arm, hand, gape = pose.arms.get(claw.side, (np.eye(3), np.eye(3), 0))
        along, inner = claw.axes()
        result[claw.name], result[f"{claw.name}_hand"] = arm, arm.T @ hand
        result[f"{claw.name}_finger"] = about(np.cross(along, inner), gape)
    for name, side in SIDES:
        result[f"eye_{name}"] = pose.eyes.get(side, np.eye(3))
        result[f"antenna_{name}"], result[f"antenna_{name}_tip"] = pose.feelers.get(side, (np.eye(3), np.eye(3)))
    bends, aside = pose.tail
    for bone, bend in zip(HINGES, bends):
        result[bone] = tilt(bend, 0, aside)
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
    clip.track("body", "position", lambda phase: LENGTH * at(phase)[0].shift * (-1, 1, 1))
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


def aim(claw, arm, hand, inner=(-1, 0, 0)):
    """Turns that point arm and hand in these directions, given for the right side and in the space of the body."""
    along, inward = claw.axes()
    first = frame(flipped(arm, claw.side), (0, 1.0, 0)) @ frame(claw.reach(), (0, 1.0, 0)).T
    second = frame(flipped(hand, claw.side), flipped(inner, claw.side)) @ frame(along, inward).T
    return first, second


def bump(phase, start, end):
    """Rises from 0 to 1 and falls back between two moments."""
    share = np.clip((phase - start) / (end - start), 0, 1)
    return np.sin(np.pi * share) ** 2


ON_GROUND = 0.60
CRAWL_TIME, CRAWL_SPEED = 1.6, 0.15     # seconds for a step, lengths per second
DART_TIME, DART_SPEED = 0.60, 0.5


def animations():
    sine = animkit.sine
    claws = {side: Claw(side) for _, side in SIDES}
    clips = {}

    def nudge(side, arm_out=0.0, arm_up=0.0, hand_in=0.0, hand_up=0.0, gape=0.0):
        """Small movements from the resting place: arm and hand turned, raised, the finger opened."""
        arm = about((0, -side, 0), arm_out) @ about((1, 0, 0), arm_up)
        return arm, about((0, side, 0), hand_in) @ about((1, 0, 0), hand_up) @ about((0, -side, 0), arm_out), gape

    def feel(side, out=0.0, up=0.0, bend=0.0):
        return about((1, 0, 0), up) @ about((0, -side, 0), out), about((0, -side, 0), bend)

    def idle(phase):
        """Awake on the ground: it rocks on its feet, lifts one or another, works its claws and feels about."""
        pose = Pose()
        pose.shift = np.array([0.003 * sine(phase), 0.006 + 0.004 * sine(phase, 2, 90), 0.005 * sine(phase, 1, 40)])
        pose.turn = tilt(1.0 + 0.8 * sine(phase, 2, 30), 0.8 * sine(phase, 1, 120), 0.8 * sine(phase, 1, 200))
        first, second, third = bump(phase, 0.08, 0.24), bump(phase, 0.40, 0.56), bump(phase, 0.72, 0.88)
        pose.feet = {"leg_right_1": (0, 0.045 * first, -0.030 * first), "leg_left_3": (0, 0.040 * second, -0.020 * second), "leg_left_1": (0, 0.045 * third, -0.030 * third)}
        for _, side in SIDES:
            wave = sine(phase, 1, 70 * side)
            pose.arms[side] = nudge(side, 1.5 + 1.5 * wave, 2.5 + 1.5 * wave, 1.5 * wave, 1 + 1.0 * wave, 3.5 + 3.5 * sine(phase, 1, 90 * side + 40))
            pose.feelers[side] = feel(side, 16 * sine(phase, 1, 60 * side), 5 * sine(phase, 2, 90 * side), 12 * sine(phase, 1, 60 * side + 50))
        pose.eyes = {side: tilt(0, 0, 8 * side * bump(phase, 0.30, 0.50)) for _, side in SIDES}
        pose.tail = (0.5 + 0.5 * sine(phase), 1 + 1.2 * sine(phase, 1, 40), 1 + 2.0 * sine(phase, 1, 80)), 0.8 * sine(phase, 1, 20)
        return pose
    clips["idle"] = make_clip(4.0, 48, idle)

    def rest(phase):
        pose = Pose()
        pose.shift = np.array([0, 0.002 * sine(phase, 2), 0])
        tap, other = bump(phase, 0.20, 0.32), bump(phase, 0.66, 0.80)
        pose.feet = {"leg_right_1": (0.01 * tap, 0.045 * tap, -0.035 * tap), "leg_left_2": (0, 0.040 * other, 0.030 * other)}
        pose.arms = {1: nudge(1, gape=9 * bump(phase, 0.40, 0.62)), -1: nudge(-1, hand_in=-3 * bump(phase, 0.05, 0.35), gape=6 * bump(phase, 0.08, 0.30))}
        for _, side in SIDES:
            pose.feelers[side] = feel(side, 6 + 24 * sine(phase, 1, 75 * side), 5 * sine(phase, 2, 60 * side), 15 * sine(phase, 1, 75 * side + 55))
        pose.eyes = {1: tilt(0, 0, 10 * bump(phase, 0.45, 0.60)), -1: tilt(0, 0, -10 * bump(phase, 0.70, 0.85))}
        pose.tail = (0, 0.8 + 0.8 * sine(phase, 1, 40), 0.5 + 1.2 * sine(phase, 1, 80)), 0
        return pose
    clips["rest"] = make_clip(5.0, 60, rest)

    def walk(time, speed, height, lift, reach):
        """Forwards. A foot on the ground stays there, so under the body it moves back; the step runs along each side
        from the last leg to the first, and the two of a pair take turns."""
        stride = time * ON_GROUND * speed

        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0.004 * sine(phase, 1, 90), height + 0.005 * sine(phase, 2, 30), 0])
            pose.turn = tilt(0.8 + 0.6 * sine(phase, 2, 60), 1.2 * sine(phase, 1, 60), 0.8 * sine(phase))
            for name, side in SIDES:
                for number in LEGS:
                    at = (phase + 0.5 * (side > 0) + 0.30 * number) % 1.0
                    if at < ON_GROUND:
                        along, up = 2 * at / ON_GROUND - 1, 0.0
                    else:
                        share = (at - ON_GROUND) / (1 - ON_GROUND)
                        along, up = np.cos(np.pi * share), np.sin(np.pi * share)
                    pose.feet[f"leg_{name}_{number}"] = (-side * 0.020, lift * up, along * stride / 2 + (-0.015 if number == 4 else 0.012 if number == 1 else 0))
                swing = sine(phase, 1, 90 * side)
                pose.arms[side] = nudge(side, reach + 1.5 * swing, 5, 1.0 * swing, 5 + 1.5 * sine(phase, 2, 40), 4)
                pose.feelers[side] = feel(side, 8 * sine(phase, 1, 90 * side), 3 * sine(phase, 2, 50), 7 * sine(phase, 1, 90 * side + 60))
            pose.tail = (-0.5, -1 + 1.0 * sine(phase, 2, 60), -1 + 1.5 * sine(phase, 2, 100)), 1.0 * sine(phase, 1, 30)
            return pose
        return pose_at
    clips["crawl"] = make_clip(CRAWL_TIME, 40, walk(CRAWL_TIME, CRAWL_SPEED, 0.012, 0.045, 0))
    clips["dart"] = make_clip(DART_TIME, 32, walk(DART_TIME, DART_SPEED, 0.016, 0.050, -3))

    def swim(phase):
        pose = Pose()
        pose.shift = np.array([0, 0.125 + 0.008 * sine(phase, 1, 60), 0])
        pose.turn = tilt(3 + 1.5 * sine(phase), 1.0 * sine(phase, 1, 90))
        for name, side in SIDES:
            for number in LEGS:
                lag = -108 * number + 180 * (side > 0)
                pose.feet[f"leg_{name}_{number}"] = (-side * 0.050, 0.066 + 0.022 * sine(phase, 1, lag + 90), 0.050 * sine(phase, 1, lag))
            pose.arms[side] = nudge(side, -4 + 1.5 * sine(phase, 1, 90 * side), 5, 0, 2 + 2 * sine(phase, 1, 60), 3)
            pose.feelers[side] = feel(side, 10 + 8 * sine(phase, 1, 90 * side), 4 * sine(phase, 1, 50), 8 * sine(phase, 1, 90 * side + 60))
        pose.tail = (5 + 1.5 * sine(phase, 1, 20), 7 + 2.5 * sine(phase, 1, 60), 5 + 4 * sine(phase, 1, 100)), 0
        return pose
    clips["swim"] = make_clip(1.6, 40, swim)

    def jet(phase):
        """The abdomen snaps under the body in a third of a beat and stretches again more slowly."""
        beat = phase * 3 % 1

        def curl(late):
            b = (beat - late) % 1
            share = b / 0.36 if b < 0.36 else 1 - (b - 0.36) / 0.64
            return share ** 2 * (3 - 2 * share)
        first, second, third = curl(0), curl(0.05), curl(0.10)
        pose = Pose()
        pose.shift = np.array([0, 0.150 + 0.016 * first, 0])
        pose.turn = tilt(-3 + 9 * second)
        for name, side in SIDES:
            for number in LEGS:
                hip, _, foot = LEGS[number]
                spread, ahead = 0.050 + 0.012 * number, 0.300 - 0.006 * number
                goal = np.array([hip[0] + spread - 0.012 * first, 0.125 - 0.012 * number + 0.020 * second, hip[2] - ahead])
                pose.feet[f"leg_{name}_{number}"] = flipped(goal - foot, side)
            first_, second_ = aim(claws[side], (0.17, -0.10 - 0.03 * second, -1), (-0.06, -0.03 + 0.05 * second, -1), (-1, 0.15, 0))
            pose.arms[side] = first_, second_, 2
            pose.feelers[side] = feel(side, -26 - 4 * second, -4 + 5 * third, -10 + 5 * third)
        pose.tail = (4 + 48 * first, 4 + 50 * second, 2 + 52 * third), 0
        return pose
    clips["jet"] = make_clip(1.0, 48, jet)
    # It flees with its tail ahead, while the game moves it to where its head would point.
    clips["jet"].hold("root", "rotation", (0, 180, 0))
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    lobster = build()
    print(f"{len(lobster.faces())} faces, {lobster.far_faces()} from afar, of a male {sum(len(lobster.male.get(n, b.mesh).faces) for n, b in lobster.bones.items())}")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", lobster.json(bounds=(1.5, 0.9, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    picture = layout_picture(lobster) if args.layout else paint(lobster)
    for look in ("", "_male"):  # no source tells of different colours, but the game looks for a texture of each sex
        paintkit.save(ASSETS / f"textures/entity/{NAME}{look}.png", *picture)
    check_layout(lobster)
