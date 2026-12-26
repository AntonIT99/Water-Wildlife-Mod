"""Norway lobster, langoustine (Nephrops norvegicus): model, texture and animations.

    python tools/species/norway_lobster.py            writes the asset files
    python tools/species/norway_lobster.py --layout   writes a texture that shows the layout instead

An adult of 16 cm from the tip of the rostrum to the end of the tail fan at real size, 16 units to the block, so 2.56
units. It stands on the ground, y = 0, with its long claws held out ahead of it, which come on top of that length.

All measures below are shares of that length: x to the side, y up, and z from the tip of the rostrum backwards; `place`
turns them into units of the model. They were measured on photographs, most of them on one from above beside a scale. Limbs
are chains of stiff pieces: the animations say where the feet are, and `Leg.solve` finds the joints. The rings of the tail
overlap like roof tiles and are hinged just under the back, so that they stay closed there when the tail curls under the body.

The rows of spines on claws and rostrum are narrow sheets with the teeth cut out by the texture. The right claw is the
stouter crusher, the left one the slimmer cutter; in nature either side may hold either. Males have somewhat larger claws,
which hardly shows, so that both sexes share one form.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "norway_lobster"
WIDTH, HEIGHT = 512, 256
LENGTH = 2.56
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
# Carapace: a slim cylinder. Half rings from the middle of the back round to the middle below; the last but one point is
# the lower edge of the shell.

def shell_ring(back, below, width, top, low, bottom):
    """`back` and `below` say where along the body the ring crosses the back and the lower edge."""
    x = np.array([0, 0.52, 0.87, 1.0, 0.93, 0.62, 0]) * width
    y = top - (top - low) * np.array([0, 0.055, 0.235, 0.52, 0.80, 1, 1])
    y[-1] = bottom
    return np.stack([x, y, back + (below - back) * np.array([0, 0.06, 0.32, 0.68, 1, 1, 1])], axis=1)


SHELL = np.array([
    shell_ring(0.120, 0.150, 0.055, 0.231, 0.108, 0.100),
    shell_ring(0.195, 0.195, 0.075, 0.242, 0.082, 0.080),
    shell_ring(0.290, 0.280, 0.088, 0.248, 0.070, 0.072),
    shell_ring(0.385, 0.370, 0.091, 0.246, 0.070, 0.074),
    shell_ring(0.464, 0.440, 0.083, 0.237, 0.086, 0.086)])
EDGE = 5                    # the point of a ring at the lower edge of the shell
MUZZLE = (0, 0.160, 0.085)  # between the feelers
# Rostrum: long and narrow between the eyes, its edges set with spines, a keel below.
ROSTRUM = {"base": tuple(SHELL[0][1]), "middle": tuple(SHELL[0][0]), "shoulder": (0.0165, 0.226, 0.066), "hollow": (0, 0.223, 0.066),
           "tip": (0, 0.232, 0.0), "root": (0, 0.196, 0.110)}


def arcs(ring):
    """How far from the middle of the back each point of a half ring lies, along the skin."""
    ring = np.asarray(ring, float)
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1])))])


SHELL_CORNER, FACE_CORNER, KEEL_CORNER = (3, 3), (455, 3), (180, 106)


def shell_uv(z, s):
    return SHELL_CORNER[0] + z * DENSITY, SHELL_CORNER[1] + s * DENSITY


def add_pair(mesh, island, points, uvs, attrs=None, inside=None, outward=None, far=False):
    """A face and its mirror image, which shows the same texels."""
    for side in (1, -1):
        mesh.add([place(*flipped(p, side)) for p in points], uvs, island=island, attrs=attrs, mirrored=far or side < 0,
                 inside=None if inside is None else place(*inside), outward=None if outward is None else flipped(outward, side))


def add_shell(mesh, rings=range(5), points=range(7), far=False):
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
    faces = [[a[0], a[3], a[6]]] if far else [[a[0], a[1], a[2], MUZZLE], [MUZZLE, a[2], a[3], a[4]], [MUZZLE, a[4], a[5], a[6]]]
    keels = [["root", "base", "tip"]] if far else [["root", "base", "shoulder"], ["root", "shoulder", "tip"]]
    for names in keels:
        add_pair(mesh, "keel", [r[n] for n in names], [(KEEL_CORNER[0] + r[n][2] * DENSITY, KEEL_CORNER[1] + r[n][0] * DENSITY) for n in names],
                 [(r[n][2], r[n][0]) for n in names], outward=(0.6, -1, 0), far=far)
    for face in faces:
        add_pair(mesh, "face", face, [(FACE_CORNER[0] + p[0] * DENSITY, FACE_CORNER[1] + (0.235 - p[1]) * DENSITY) for p in face], [(p[0], p[1]) for p in face],
                 outward=(0, 0, -1), far=far)
    if far:
        return
    for side in (1, -1):
        # the teeth along the rostrum, the two rows of spines that run on from it over the back, and the spine beside the eye
        add_saw(mesh, "saw", [flipped(p, side) for p in ((0.021, 0.2265, 0.088), (0.0015, 0.231, 0.004))], (side, 0.45, 0), 0.013, 0.95, along=place)
        add_saw(mesh, "saw", [flipped(p, side) for p in ((0.026, 0.2385, 0.235), (0.019, 0.2300, 0.118))], (0.8 * side, 1, 0), 0.0105, 0.75, along=place)
        add_single(mesh, "knob", [(0.050, 0.196, 0.142), (0.053, 0.180, 0.142), (0.069, 0.194, 0.082)], [(0, 1), (1, 1), (0.5, 0)], side)


# Small parts of one colour or a simple run of colours: corner and size on the texture.
PATCHES = {"eye": (484, 48, 24, 16), "feeler": (506, 68, 4, 100), "scale": (484, 4, 24, 34), "thread": (501, 68, 3, 40), "jaw": (490, 68, 8, 40), "knob": (328, 74, 8, 12),
           "saw": (349, 126, 64, 8), "beads": (349, 137, 64, 8), "fine": (418, 126, 64, 8)}


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


def add_saw(mesh, island, line, out, high, share=1.0, along=None):
    """A row of spines: a sheet on an edge, given from its hind end forwards. `share` is how much of the picture it shows."""
    along = along or (lambda *p: np.array(p))
    out = high * unit(out)
    a, b = (np.asarray(p, float) for p in line)
    x, y, w, h = PATCHES[island]
    uvs = [(x, y + h), (x + share * w, y + h), (x + share * w, y), (x, y)]
    mesh.add([along(*p) for p in (a - 0.25 * out, b - 0.25 * out, b + out, a + out)], uvs, outward=(0, 1, 0.01), island=island, mirrored=True)


EYE, EYE_ROOT = np.array([0.0410, 0.203, 0.099]), np.array([0.018, 0.196, 0.112])


def add_eye(mesh, side, far=False):
    """Large, black and kidney-shaped, longer than high, bulging to the side and ahead beside the rostrum."""
    look, up = unit((1, 0.22, -0.38)), np.array([0, 1.0, 0])
    back = unit(np.cross(up, look))
    back = back if back[2] > 0 else -back
    up = np.cross(look, back)
    up = up if up[1] > 0 else -up
    n = 4 if far else 6
    turns = np.radians(np.arange(n) * 360 / n + (0 if far else 0))

    def ring(out, size):
        return [EYE + out * look + size * (0.0360 * np.cos(t) * back + (0.0260 * np.sin(t) - 0.004 * np.cos(2 * t)) * up) for t in turns]

    def spots(size):
        return [(0.5 - 0.5 * size * np.cos(t), 0.5 - 0.5 * size * np.sin(t)) for t in turns]
    rings = [ring(0, 1.0), ring(0.0165, 0.58)]
    root = EYE - 0.017 * look
    whole = lambda points: [place(*flipped(p, side)) for p in points]
    for i in range(n):
        j = (i + 1) % n
        if far:
            mesh.add(whole([rings[0][i], rings[0][j], EYE + 0.017 * look]), patch("eye", [spots(1)[i], spots(1)[j], (0.5, 0.5)]), inside=place(*flipped(root, side)), island="eye", mirrored=True)
            continue
        mesh.add(whole([rings[0][i], rings[0][j], rings[1][j], rings[1][i]]), patch("eye", [spots(1)[i], spots(1)[j], spots(0.58)[j], spots(0.58)[i]]), inside=place(*flipped(root, side)), island="eye", mirrored=True)
        mesh.add(whole([rings[0][i], rings[0][j], root]), patch("eye", [spots(1)[i], spots(1)[j], spots(0.9)[i]]), inside=place(*flipped(EYE, side)), island="eye", mirrored=True)
    if not far:  # the front in two halves, as no face may have six corners
        for half in ((0, 1, 2, 3), (3, 4, 5, 0)):
            mesh.add(whole([rings[1][i] for i in half]), patch("eye", [spots(0.58)[i] for i in half]), outward=flipped(look, side), island="eye", mirrored=True)


FEELER = [np.array(p) for p in ((0.032, 0.152, 0.100), (0.047, 0.160, 0.010), (0.150, 0.262, -0.190), (0.340, 0.345, -0.400), (0.620, 0.330, -0.560))]
FEELER_SPOTS = (0, 0.12, 0.40, 0.70, 1)


def ring_about(point, along, radius, turns):
    along = unit(along)
    a = unit(np.cross(along, (0, 0, 1) if abs(along[2]) < 0.9 else (0, 1, 0)))
    b = np.cross(along, a)
    return [point + radius * (np.cos(t) * a + np.sin(t) * b) for t in np.radians(turns)]


def add_feelers(model, side):
    """The long antenna: a stout root and the whip, whose outer half has a bone of its own. Beside the root lies the broad
    pale scale, between the two the short forked antennules."""
    name = f"antenna_{'right' if side > 0 else 'left'}"
    points = [place(*flipped(p, side)) for p in FEELER]
    root, tip = model.bone(name, "body", points[0]), model.bone(f"{name}_tip", name, points[2])
    turns, spots = (90, 210, 330), FEELER_SPOTS
    ways = [points[1] - points[0], points[1] - points[0], points[3] - points[1], points[4] - points[2]]
    rings = [ring_about(p, way, r * LENGTH, turns) for p, way, r in zip(points, ways, (0.0135, 0.0105, 0.0058, 0.0042))]
    for i, mesh in ((0, root), (1, root), (2, tip), (3, tip)):
        for k in range(3):
            m = (k + 1) % 3
            ends = [rings[i][k], rings[i][m]] + ([points[4]] if i == 3 else [rings[i + 1][m], rings[i + 1][k]])
            uv = [(0, spots[i]), (1, spots[i])] + ([(0.5, 1)] if i == 3 else [(1, spots[i + 1]), (0, spots[i + 1])])
            mesh.add(ends, patch("feeler", uv), inside=(points[i] + points[i + 1]) / 2, island="feeler", mirrored=True)
    body = model.mesh("body")
    add_single(body, "scale", SCALE, SCALE_SPOTS, side)
    for foot, end in (((0.008, 0.184, 0.082), (0.060, 0.232, -0.150)), ((0.008, 0.178, 0.082), (0.024, 0.176, -0.170))):
        foot = np.array(foot)
        add_single(body, "thread", [foot, foot + (0.013, 0.003, 0), end], [(0, 0), (1, 0), (0.5, 1)], side)
    # from afar flat threads, wide enough to be seen
    model.far[name], model.far[f"{name}_tip"] = Mesh(), Mesh()
    for bone, a, b, wide in ((name, 0, 2, (0.011, 0.007)), (f"{name}_tip", 2, 3, (0.007, 0.005)), (f"{name}_tip", 3, 4, (0.005, 0.002))):
        across = unit(np.cross(points[b] - points[a], (0, 1, 0)))
        across = unit(across + (0, 0.6, 0)) * LENGTH
        model.far[bone].add([points[a] - wide[0] * across, points[a] + wide[0] * across, points[b] + wide[1] * across, points[b] - wide[1] * across],
                            patch("feeler", [(0, spots[a]), (1, spots[a]), (1, spots[b]), (0, spots[b])]), outward=(0, 1, 0), island="feeler", mirrored=True)


SCALE = [(0.026, 0.176, 0.100), (0.062, 0.168, 0.100), (0.071, 0.184, -0.002), (0.032, 0.188, 0.012)]
SCALE_SPOTS = [(0, 1), (0.9, 1), (1, 0), (0, 0.12)]


def add_single(mesh, island, points, spots, side):
    mesh.add([place(*flipped(p, side)) for p in points], patch(island, spots), outward=(0, 1, 0), island=island, mirrored=True)


def add_jaws(mesh):
    """The outermost pair of mouthparts, long as small legs and held forwards under the head."""
    for _, side in SIDES:
        rows = [[(0.006, 0.104, 0.185), (0.032, 0.104, 0.185), (0.019, 0.078, 0.185)], [(0.008, 0.112, 0.095), (0.030, 0.114, 0.095), (0.019, 0.088, 0.097)]]
        rows = [[place(*flipped(p, side)) for p in row] for row in rows]
        tip = place(*flipped((0.015, 0.082, 0.015), side))
        for k, m in ((1, 2), (2, 0)):
            mesh.add([rows[0][k], rows[0][m], rows[1][m], rows[1][k]], patch("jaw", [(0, 1), (1, 1), (1, 0.4), (0, 0.4)]), outward=((1 if k == 1 else -1) * side, -0.8, 0), island="jaw", mirrored=True)
            mesh.add([rows[1][k], rows[1][m], tip], patch("jaw", [(0, 0.4), (1, 0.4), (0.5, 0)]), outward=((1 if k == 1 else -1) * side, -0.8, 0), island="jaw", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Tail: six rings, three on each bone, and the fan. For each border between two rings where it lies, half its width and
# the height of its back.

RINGS = np.array([(0.460, 0.0800, 0.230), (0.522, 0.0820, 0.231), (0.587, 0.0815, 0.225), (0.650, 0.0790, 0.214), (0.712, 0.0750, 0.200), (0.772, 0.0700, 0.184), (0.838, 0.0600, 0.166)])
OVERLAP, TUCKED = 0.016, 0.94
RING_CORNER, RING_STEP, RING_WIDE, UNDER_CORNER = (176, 3), 28, 25, (176, 70)
PLATE = 0.136               # how far the side plates hang below the back


def ring_points(i, front):
    """Half a ring: the arch from the middle of the back to the side, and the lower edge from which the side plates are cut."""
    z, w, top = RINGS[i]
    if front:
        z, w, top = z - OVERLAP, w * TUCKED, top - 0.006
    low = top - PLATE * (0.95 if front else 1) * (1 if i < 5 else 0.88)
    return np.array([(0, top, z), (0.55 * w, top - 0.012, z), (0.91 * w, top - 0.042, z), (w, top - 0.082, z), (0.98 * w, low, z)])


RING_ARCS = np.array([0.5 * (arcs(ring_points(i, True)) + arcs(ring_points(i + 1, False))) for i in range(6)])


def tail_uv(ring, t, s):
    return RING_CORNER[0] + ring * RING_STEP + t * RING_WIDE, RING_CORNER[1] + s * DENSITY


def add_ring(mesh, first, last, points=range(5), far=False):
    front, back, points = ring_points(first, True), ring_points(last, False), list(points)
    s = 0.5 * (arcs(front) + arcs(back))  # the picture runs evenly round the ring, so that the borders between its stripes stay level
    middle = (front.mean(axis=0) + back.mean(axis=0)) / 2 * (0, 1, 1)
    for k, m in zip(points, points[1:]):
        attrs = [(first, 0, s[k]), (last - 1, 1, s[k]), (last - 1, 1, s[m]), (first, 0, s[m])]
        add_pair(mesh, "tail", [front[k], back[k], back[m], front[m]], [tail_uv(*a) for a in attrs], attrs, inside=middle, far=far)


def add_under(mesh, first, last):
    ends = [RINGS[first], RINGS[last]]
    if first == 0:  # reaches under the shell, so that no gap opens there
        start = [(0.90 * ends[0][1], 0.100, 0.434), (0, 0.092, 0.434)]
    else:
        start = [(0.90 * ends[0][1], ends[0][2] - 0.098, ends[0][0] - 0.01), (0, ends[0][2] - 0.118, ends[0][0] - 0.01)]
    points = [start[1], (0, ends[1][2] - 0.104, ends[1][0]), (0.94 * ends[1][1], ends[1][2] - 0.090, ends[1][0]), start[0]]
    add_pair(mesh, "under", points, [(UNDER_CORNER[0] + (z - 0.434) * DENSITY, UNDER_CORNER[1] + x * DENSITY) for x, _, z in points], [(z, x) for x, _, z in points], outward=(0, -1, 0))


# Plates of the fan, each from its root to its end: corner on the texture, corners of the plate in space, and their
# places in the plane of the plate (along it, across it). The outer ones are bent along the middle.
FAN = {"telson": ((349, 3), [(0, 0.160, 0.822), (0.040, 0.150, 0.822), (0.046, 0.072, 0.984), (0, 0.080, 0.992)]),
       "inner": ((370, 3), [(0.018, 0.138, 0.830), (0.050, 0.134, 0.820), (0.122, 0.052, 0.960), (0.044, 0.060, 1.000)]),
       "outer": ((408, 3), [(0.040, 0.128, 0.828), (0.074, 0.120, 0.812), (0.184, 0.034, 0.910), (0.106, 0.044, 0.986)])}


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
LEGS = {1: ((0.048, 0.082, 0.275), (0.160, 0.160, 0.205), (0.272, 0, 0.125)),
        2: ((0.054, 0.082, 0.325), (0.186, 0.170, 0.290), (0.312, 0, 0.235)),
        3: ((0.054, 0.082, 0.375), (0.184, 0.170, 0.395), (0.304, 0, 0.432)),
        4: ((0.046, 0.086, 0.422), (0.150, 0.156, 0.505), (0.236, 0, 0.620))}
LEG_CORNERS = {1: ((349, 73), (412, 73)), 2: ((349, 86), (412, 86)), 3: ((349, 99), (412, 99)), 4: ((349, 112), (412, 112))}
LEG_BREADTH = 9
UPPER_SPOTS, LOWER_SPOTS = (0.0, 0.155), (0.0, 0.105, 0.205)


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
    upper = [wedge(leg.hip, a, up, 0.0115, 0.0100), wedge(leg.knee + 0.004 * s * a, a, up, 0.0110, 0.0095)]
    middle = leg.knee + 0.50 * leg.shin * b + 0.010 * s * bow
    lower = [wedge(leg.knee - 0.006 * s * b, unit(a + 1.4 * b), bow, 0.0115, 0.0100), wedge(middle, b, bow, 0.0085, 0.0075)]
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


# A claw: the arm with its spiny wrist, the hand with its fixed finger, which lies outside, and the movable finger inside.
SHOULDER, ELBOW, WRIST = (0.036, 0.112, 0.246), (0.212, 0.128, 0.040), (0.258, 0.112, -0.078)
HAND_ALONG, HAND_INNER = unit((-0.15, -0.085, -1)), (-1, 0.30, 0)
ARM_CORNER, ARM_BREADTH, ARM_SPOTS = (6, 229), 24, (0.0, 0.225, 0.262, 0.350, 0.382)
# Of each hand: rows of the palm, the fixed and the movable finger, each row (along, inner edge, outer edge, half thickness);
# the tips; where the finger is hinged.
HANDS = {
    "crusher": {"palm": [(-0.004, 0.022, -0.022, 0.018), (0.050, 0.045, -0.040, 0.029), (0.325, 0.047, -0.047, 0.031)],
                "fixed": [(0.312, 0.000, -0.047, 0.027), (0.445, -0.012, -0.043, 0.020)], "fixed_tip": (0.578, 0.004),
                "moving": [(0.310, 0.047, 0.008, 0.025), (0.445, 0.052, 0.012, 0.018)], "moving_tip": (0.560, 0.016), "pivot": (0.322, 0.030)},
    "cutter": {"palm": [(-0.004, 0.020, -0.020, 0.017), (0.050, 0.037, -0.034, 0.024), (0.330, 0.038, -0.038, 0.025)],
               "fixed": [(0.317, 0.000, -0.038, 0.022), (0.465, -0.009, -0.034, 0.016)], "fixed_tip": (0.612, 0.004),
               "moving": [(0.315, 0.038, 0.007, 0.021), (0.465, 0.040, 0.010, 0.015)], "moving_tip": (0.596, 0.013), "pivot": (0.327, 0.024)}}
HAND_CORNERS = {"crusher_up": (6, 144), "crusher_down": (250, 179), "cutter_up": (6, 203), "cutter_down": (250, 234)}


class Claw:
    def __init__(self, side):
        self.side, self.kind = side, "crusher" if side > 0 else "cutter"
        self.shoulder, self.elbow, self.wrist = (place(*p) for p in (SHOULDER, ELBOW, WRIST))
        self.along = HAND_ALONG
        self.inner = unit(np.array(HAND_INNER) - HAND_ALONG * np.dot(HAND_INNER, HAND_ALONG))
        self.over = np.cross(self.inner, self.along)
        self.over = self.over if self.over[1] > 0 else -self.over
        self.name = f"claw_{'right' if side > 0 else 'left'}"

    def at(self, a, b, c):
        """A point of the hand: along it, towards the animal's middle, and up."""
        return flipped(self.wrist + LENGTH * (a * self.along + b * self.inner + c * self.over), self.side)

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
    add_arm(claw, arm, side > 0, far[0])
    add_hand(claw, hand, finger, *far[1:])


def add_arm(claw, arm, own, far):
    s, side = LENGTH, claw.side
    a, b = unit(claw.elbow - claw.shoulder), unit(claw.wrist - claw.elbow)
    up = np.array([0, 1.0, 0])
    rings = [section(claw.shoulder, a, up, 0.021 * s, 0.018 * s), section(claw.elbow - 0.022 * s * a, a, up, 0.033 * s, 0.027 * s),
             section(claw.elbow + 0.010 * s * unit(a + b), unit(a + b), up, 0.026 * s, 0.026 * s), section(claw.elbow + 0.090 * s * b, b, up, 0.035 * s, 0.036 * s),
             section(claw.wrist + 0.004 * s * b, b, up, 0.021 * s, 0.022 * s)]
    # the spines of the wrist, on its upper edge and on the inner one
    for corner, out in ((0, (-0.8, 1, 0)), (3 if rings[3][3][0] < rings[3][1][0] else 1, (-1, 0.25, -0.3))):
        add_saw(arm, "saw", [flipped(rings[2][corner], side), flipped(rings[3][corner], side)], flipped(out, side), 0.014 * s, 0.5)
    rings = [np.array([flipped(p, side) for p in r]) for r in rings]
    add_tube(arm, "arm", rings, ARM_SPOTS, ARM_CORNER, ARM_BREADTH, own)
    add_tube(far, "arm", [rings[0], rings[1], rings[3], rings[4]], [ARM_SPOTS[i] for i in (0, 1, 3, 4)], ARM_CORNER, ARM_BREADTH, False, far=True)


def add_hand(claw, hand, finger, far_hand, far_finger):
    side, shape = claw.side, HANDS[claw.kind]

    def half(row, above, corners):
        """A row as seen from one side, from the outer edge to the inner: points, how far round each lies, and the way round."""
        at, inner, outer, thick = row
        wide = inner - outer
        thick = thick if above else -thick
        middle = {4: [(at, outer + 0.26 * wide, thick), (at, outer + 0.76 * wide, thick)], 3: [(at, outer + 0.55 * wide, thick)]}[corners]
        points = np.array([(at, outer, 0), *middle, (at, inner, 0)])
        round_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        return points, round_

    def skin(mesh, rows, corners, tip=None, moving=False, far=False):
        for above in (True, False):
            island = f"{claw.kind}_{'up' if above else 'down'}"
            x, y = HAND_CORNERS[island]
            y = y - 10 * moving  # room between the fingers
            parts = [half(row, above, corners) for row in rows]
            if tip is not None:
                parts.append((np.array([(*tip, 0)] * corners, float), np.zeros(corners)))
            for (p, r), (q, s) in zip(parts, parts[1:]):
                middle = claw.at(*((p.mean(axis=0) + q.mean(axis=0)) / 2 * (1, 1, 0)))
                for k in range(corners - 1):
                    ends = [(p[k], r[k], r), (q[k], s[k], s), (q[k + 1], s[k + 1], s), (p[k + 1], r[k + 1], r)]
                    uvs, attrs, first = [], [], p
                    for point, way, whole in ends:
                        row = p if whole is r else q
                        centre = (row[0][1] + row[-1][1]) / 2
                        uvs.append((x + point[0] * DENSITY, y - (centre + way - whole[-1] / 2) * DENSITY))
                        attrs.append((point[0], way, whole[-1] - way, float(moving), k + (0 if point is ends[0][0] or point is ends[1][0] else 1)))
                    mesh.add([claw.at(*e[0]) for e in ends], uvs, inside=middle, island=island, attrs=attrs, mirrored=far)

    palm, fixed, moving = shape["palm"], shape["fixed"], shape["moving"]
    skin(far_hand, [palm[0], palm[1], (fixed[0][0], palm[2][1], *fixed[0][2:])], 3, shape["fixed_tip"], far=True)
    skin(far_finger, [(moving[0][0] - 0.02, *moving[0][1:])], 3, shape["moving_tip"], True, far=True)
    skin(hand, palm, 4)
    skin(hand, fixed, 3, shape["fixed_tip"])
    skin(finger, moving, 3, shape["moving_tip"], True)
    at, inner, outer, thick = palm[2]
    wide = inner - outer
    end = [(at, inner, 0), (at, outer + 0.76 * wide, thick), (at, outer + 0.26 * wide, thick), (at, outer, 0), (at, outer + 0.26 * wide, -thick), (at, outer + 0.76 * wide, -thick)]
    for part in ((0, 1, 2, 3), (3, 4, 5, 0)):  # the end of the palm between the fingers
        hand.add([claw.at(*end[i]) for i in part], patch("scale", [(0.1, 0.5), (0.3, 0.6), (0.6, 0.6), (0.8, 0.5)]), outward=flipped(claw.along, side), island="scale", mirrored=True)
    # The rows of spines: large on the inner edge, fine on the outer one, blunt beads on the ridge above.
    for r, q in zip(palm, palm[1:]):
        share = min(1.0, (q[0] - r[0]) * DENSITY / 90)
        ridge = [(p[0], p[2] + 0.76 * (p[1] - p[2]), p[3]) for p in (r, q)]
        for island, line, out, high in (("saw", [(p[0], p[1], 0) for p in (r, q)], (0, 1, 0.25), 0.0135), ("fine", [(p[0], p[2], 0) for p in (r, q)], (0, -1, 0.15), 0.0095),
                                        ("beads", ridge, (0, 0.9, 1), 0.0095)):
            add_saw(hand, island, line, out, high, share, along=claw.at)
    add_saw(finger, "saw", [(p[0], p[1], 0) for p in moving], (0, 1, 0.3), 0.009, 0.5, along=claw.at)


BODY = place(0, 0.155, 0.36)     # what the body turns about
HINGES = {"tail_1": (0, 0.212, 0.464), "tail_2": (0, 0.194, 0.645), "tail_fan": (0, 0.150, 0.830)}


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", BODY)
    add_shell(body)
    add_jaws(body)
    model.far["body"] = Mesh()
    add_shell(model.far["body"], (0, 2, 4), (0, 2, 4, 6), far=True)
    for bone, parent, first, last in (("tail_1", "body", 0, 3), ("tail_2", "tail_1", 3, 6)):
        mesh, far = model.bone(bone, parent, place(*HINGES[bone])), model.far.setdefault(bone, Mesh())
        for i in range(first, last):
            add_ring(mesh, i, i + 1)
        add_under(mesh, first, last)
        add_ring(far, first, last, (0, 1, 3, 4), far=True)
    add_fan(model.bone("tail_fan", "tail_2", place(*HINGES["tail_fan"])))
    add_fan(model.far.setdefault("tail_fan", Mesh()), far=True)
    for name, side in SIDES:
        add_eye(model.bone(f"eye_{name}", "body", place(*flipped(EYE_ROOT, side))), side)
        add_eye(model.far.setdefault(f"eye_{name}", Mesh()), side, far=True)
        add_feelers(model, side)
        add_single(model.far["body"], "scale", SCALE, SCALE_SPOTS, side)
    for _, side in SIDES:
        add_claw(model, side)
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side))
    return model


# ---------------------------------------------------------------------------------------------
# Painting.

FLESH = [(208, 136, 98), (221, 156, 116), (232, 174, 136), (240, 193, 158), (246, 212, 183)]
STOPS = [0.05, 0.30, 0.52, 0.76, 0.98]
ORANGE, DEEP, WHITE, PALE, SAND = (226, 112, 50), (208, 78, 36), (248, 236, 220), (242, 212, 182), (206, 176, 142)


def line(x, y, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, y, points)[0])


def grain_of(x, y, seed):
    return cell_random(np.floor(x * DENSITY), np.floor(y * DENSITY), seed)


def grained(colour, x, y, seed):
    grain = grain_of(x, y, seed)
    return colour + ((grain > 0.88) * 5.0 - (grain < 0.12) * 5.0)[..., None]


def clouds(x, y, seed):
    return 0.65 * noise(x * 16, y * 16, seed) + 0.35 * noise(x * 44, y * 44 + 7, seed + 1)


GROOVE = [(0.348, 0.0), (0.340, 0.045), (0.305, 0.090), (0.262, 0.125), (0.225, 0.150)]


def paint_shell(m):
    """Pinkish orange, paler down the flanks and white at the lower edge. Ahead of the groove a deeper orange saddle, before it
    the orange crown between white cheeks."""
    z, s, y = m[..., 0], m[..., 1], m[..., 2]
    cloud = clouds(z, s, 5)
    colour = ramp(0.40 + 0.55 * (cloud - 0.5) + 0.52 * step(0.205, 0.100, y), STOPS, FLESH)
    groove = np.interp(s, [p[1] for p in GROOVE], [p[0] for p in GROOVE])
    ahead = groove - z
    # the saddle
    saddle = step(0.0, 0.004, ahead) * step(0.095, 0.070, ahead + 0.012 * (cloud - 0.5)) * step(0.150, 0.095, s)
    colour = mix(colour, ORANGE, 0.72 * saddle)
    # white patch round the front of it, behind the eye and on the cheek
    white = step(0.016, 0.006, np.abs(ahead - 0.092)) * step(0.008, 0.022, s)
    white = np.maximum(white, 0.85 * step(0.040, 0.018, np.hypot(z - 0.185, 0.9 * (s - 0.098))))
    colour = mix(colour, WHITE, 0.72 * white * step(0.165, 0.130, s))
    # the crown, running out into the rostrum
    crown = step(0.047, 0.032, s + 0.10 * np.clip(z - 0.15, 0, 1)) * step(0.250, 0.225, z)
    colour = mix(colour, ORANGE, 0.80 * crown)
    colour = mix(colour, DEEP, 0.55 * line(z, s, [(0.0, 0.003), (0.10, 0.018), (0.24, 0.028)], 0.009))
    colour = mix(colour, WHITE, 0.42 * line(z, s, [(0.175, 0.012), (0.245, 0.014)], 0.007))
    edge = np.interp(z, (0, 0.066, 0.12), (0.0, 0.0165, 0.029))
    colour = mix(colour, WHITE, 0.45 * step(0.085, 0.070, z) * step(0.0055, 0.0020, np.abs(s - edge)))
    # groove, and the seam along the back
    colour = mix(colour, (166, 74, 42), 0.72 * line(z, s, GROOVE, 0.0070))
    colour = mix(colour, WHITE, 0.40 * line(z, s, [(a + 0.008, b) for a, b in GROOVE], 0.005))
    colour = mix(colour, (200, 104, 58), 0.45 * (z > 0.352) * step(0.0042, 0.0015, s))
    # a second, paler furrow down the cheek
    colour = mix(colour, (214, 122, 82), 0.60 * line(z, s, [(0.262, 0.090), (0.236, 0.112), (0.205, 0.140)], 0.007))
    # hind brim, lower brim, breast
    hind = np.interp(s, arcs(SHELL[4]), SHELL[4][:, 2]) - z
    colour = mix(colour, WHITE, 0.62 * (z > 0.42) * step(0.0070, 0.0040, hind))
    colour = mix(colour, (212, 110, 58), 0.50 * (z > 0.42) * step(0.018, 0.013, hind) * step(0.0070, 0.009, hind))
    lower = np.interp(z, SHELL[:, EDGE, 2], [arcs(r)[EDGE] for r in SHELL])
    colour = mix(colour, WHITE, 0.55 * step(0.022, 0.006, lower - s) * (z > 0.15))
    breast = mix(np.full((*z.shape, 3), (238, 206, 178)), (220, 172, 138), noise(z * 24, s * 24, 10))
    for at in (0.245, 0.300, 0.350, 0.398):
        breast = mix(breast, (186, 124, 92), 0.6 * step(0.006, 0.0025, np.abs(z - at)))
    colour = mix(colour, breast, step(-0.002, 0.002, s - lower) * (z > 0.12))
    colour = mix(colour, (176, 112, 82), 0.55 * step(0.0045, 0.002, np.abs(s - lower)) * (z > 0.15))
    return grained(colour, z, s, 13)


def paint_face(m):
    """Between the feelers: whitish joints of their roots with pinkish gaps."""
    x, y = m[..., 0], m[..., 1]
    colour = mix(np.full((*x.shape, 3), (232, 186, 156)), (210, 142, 106), noise(x * 60, y * 60, 21))
    colour = mix(colour, WHITE, 0.80 * step(0.014, 0.008, np.hypot(x - 0.034, y - 0.150)))
    colour = mix(colour, WHITE, 0.70 * step(0.009, 0.004, np.hypot(x - 0.012, y - 0.180)))
    colour = mix(colour, (122, 56, 40), 0.70 * step(0.192, 0.204, y))
    return mix(colour, (150, 84, 60), 0.70 * line(x, y, [(0.0, 0.10), (0.0, 0.17)], 0.006))


def paint_keel(m):
    return mix(np.full((*m.shape[:-1], 3), (246, 222, 198)), (226, 150, 104), step(0.003, 0.016, m[..., 1]))


def plate_edge(ring, t):
    """How far down the side plate reaches: a triangle with its point behind the middle; that of the first ring is short."""
    deep = RING_ARCS[ring, 4] - 0.002 - np.array([0.014, 0, 0, 0, 0, 0.004])[ring]
    x = np.clip(np.where(t < 0.70, (0.70 - t) / 0.55, (t - 0.70) / 0.33), 0, 1)
    x = np.where((ring == 0) & (t < 0.70), 0.35 * x, x)  # in front the first closes the gap behind the shell
    return deep - 0.044 * x ** 1.2


def paint_tail(m):
    """Each ring with two bars of deeper orange and between them a furrow with a felt of short whitish hairs, which leaves the
    middle of the back free; the side plates end in white points."""
    ring, t, s = np.rint(m[..., 0]).astype(int), m[..., 1], m[..., 2]
    along = 0.44 + (ring + t) * 0.066
    colour = ramp(0.36 + 0.5 * (clouds(along, s, 31) - 0.5) + 0.34 * step(0.075, 0.115, s), STOPS, FLESH)
    down = step(0.125, 0.095, s)
    colour = mix(colour, ORANGE, down * 0.80 * step(0.13, 0.20, t) * step(0.47, 0.40, t))
    colour = mix(colour, ORANGE, down * 0.62 * step(0.62, 0.70, t) * step(0.93, 0.88, t))
    felt = step(0.44, 0.49, t) * step(0.65, 0.60, t) * step(0.008, 0.016, s) * step(0.092, 0.078, s) * (ring < 5)
    hairs = 0.72 + 0.28 * (grain_of(along, s * 0.5, 37) > 0.4)
    colour = mix(colour, (232, 214, 188), 0.78 * felt * hairs)
    colour = mix(colour, (182, 88, 48), 0.55 * step(0.12, 0.04, t))
    colour = mix(colour, (252, 226, 196), 0.62 * step(0.92, 0.96, t))
    brim = plate_edge(ring, t) - s
    colour = mix(colour, WHITE, 0.80 * step(0.034, 0.010, brim) * step(0.098, 0.115, s))
    colour = mix(colour, (218, 128, 82), 0.45 * line(t, s * 12, [(0.55, 1.18), (0.64, 1.62)], 0.10))
    return grained(colour, along, s, 33), brim > 0


def paint_under(m):
    """Pale skin with a bar for each ring, and the small swimming legs in two rows."""
    z, x = m[..., 0], m[..., 1]
    colour = mix(np.full((*z.shape, 3), (240, 210, 182)), (224, 178, 142), noise(z * 30, x * 30, 41))
    for at in RINGS[:, 0]:
        colour = mix(colour, (200, 136, 100), 0.60 * step(0.007, 0.003, np.abs(z - at)))
    legs = np.min([paintkit.segment_distance(z, x, (at + 0.020, 0.058), (at + 0.048, 0.026))[0] for at in RINGS[1:5, 0]], axis=0)
    return mix(colour, (232, 146, 104), 0.60 * step(0.010, 0.007, legs))


def paint_fan(name):
    """Orange plates, deeper towards the end, with a pale hem of bristles."""
    def painter(m):
        t, w = m[..., 0], m[..., 1]
        far = w if name == "telson" else np.abs(2 * w - 1)  # the middle plate is painted by halves
        seed = {"telson": 51, "inner": 53, "outer": 55}[name]
        colour = ramp(0.36 + 0.5 * (noise(t * 6, w * 5, seed) - 0.5), STOPS, FLESH)
        colour = mix(colour, ORANGE, 0.62 * step(0.10, 0.60, t))
        if name != "telson":
            colour = mix(colour, PALE, 0.50 * step(0.14, 0.04, far) * step(0.9, 0.6, t))
        rounding = np.clip((t - (0.66 if name == "telson" else 0.52)) / (0.34 if name == "telson" else 0.48), 0, 1)
        limit = np.sqrt(np.clip(1 - rounding ** 2.6, 0, 1)) * np.interp(t, (0, 0.30), (0.74, 1.0))
        inside = limit - far
        near = np.minimum(inside * (0.9 if name == "telson" else 0.55), 1.0 * (1 - t))
        if name == "outer":  # the seam across, set with fine teeth
            seam = np.abs(t - 0.64 + 0.05 * far)
            colour = mix(colour, (176, 78, 42), 0.55 * step(0.055, 0.028, seam))
            colour = mix(colour, WHITE, 0.55 * step(0.022, 0.010, seam))
        colour = mix(colour, DEEP, 0.40 * step(0.20, 0.155, near) * step(0.3, 0.5, t))
        colour = mix(colour, (246, 220, 188), 0.86 * step(0.115, 0.085, near) * step(0.30, 0.48, t))
        colour = mix(colour, (178, 88, 50), 0.45 * step(0.14, 0.04, t))
        return colour, inside > 0
    return painter


def paint_leg(length, upper, seed):
    """Orange above, whitish pink below and towards the foot, with white joints."""
    def painter(m):
        s, q = m[..., 0], m[..., 1]
        way = s / length
        run = 0.5 * way if upper else 0.5 + 0.5 * way
        colour = ramp(run + 0.06 * (noise(s * 60, q * 3, seed) - 0.5), [0.0, 0.30, 0.55, 0.72, 0.85, 1.0], [(238, 190, 156), (232, 152, 102), (230, 140, 90), (238, 184, 146), (246, 224, 202), (248, 236, 222)])
        colour = mix(colour, (222, 116, 62), 0.45 * step(0.5, 0.1, q) * step(0.78, 0.62, run) * step(0.05, 0.15, run))
        colour = mix(colour, WHITE, 0.45 * step(0.6, 1.0, q))
        for at in ((0.0, 1.0) if upper else (0.0, 0.50)):
            colour = mix(colour, WHITE, 0.70 * step(0.055, 0.025, np.abs(way - at)))
            colour = mix(colour, (200, 104, 62), 0.45 * step(0.035, 0.012, np.abs(way - at - 0.075)))
        return colour
    return painter


def paint_arm(m):
    """The upper arm pale with an orange back that deepens outwards and a white end; the wrist bright red-orange."""
    s, q = m[..., 0], m[..., 1]
    colour = ramp(0.50 + 0.5 * (noise(s * 26, q * 3, 71) - 0.5) + 0.35 * step(0.45, 0.9, q), STOPS, FLESH)
    colour = mix(colour, ORANGE, 0.70 * step(0.55, 0.25, q) * step(0.02, 0.16, s))
    colour = mix(colour, WHITE, 0.80 * step(0.198, 0.212, s))
    colour = mix(colour, (184, 92, 60), 0.55 * step(0.007, 0.003, np.abs(s - 0.240)))
    wrist = mix(np.full((*s.shape, 3), (222, 88, 40)), (236, 130, 72), step(0.35, 0.95, q))
    wrist = mix(wrist, (204, 68, 32), 0.7 * step(0.55, 0.75, noise(s * 40, q * 4, 74)))
    colour = mix(colour, wrist, step(0.246, 0.250, s))
    for at, over in ((0.285, 0.36), (0.312, 0.30), (0.335, 0.42), (0.298, 0.66), (0.326, 0.70)):
        colour = mix(colour, (252, 212, 172), 0.85 * step(0.0062, 0.0036, np.hypot(s - at, 0.066 * (q - over))))
    return mix(colour, WHITE, 0.80 * step(0.362, 0.372, s))


def paint_hand(kind, above):
    """Prismatic: a sandy field between orange ridges, the ridge above set with white beads, the outer edge whitish. Fingers
    orange with white tips; below whitish."""
    shape = HANDS[kind]
    seed = {"crusher": 81, "cutter": 86}[kind] + 20 * (not above)

    def painter(m):
        a, out, inn, moving, k = m[..., 0], m[..., 1], m[..., 2], m[..., 3] > 0.5, m[..., 4]
        end = np.where(moving, shape["moving_tip"][0], shape["fixed_tip"][0]) - a
        finger = moving | (a > shape["fixed"][0][0])
        cloud = clouds(a, out + 0.2 * moving, seed)
        ridge = np.abs(k - 2)  # 0 on the ridge above, 1 at the next edge
        if above:
            colour = ramp(0.62 + 0.4 * (cloud - 0.5), STOPS, FLESH)
            colour = mix(colour, SAND, 0.75 * step(0.95, 1.1, k) * step(1.85, 1.6, k) * ~finger * step(0.02, 0.05, a))
            colour = mix(colour, ORANGE, 0.85 * ~finger * step(0.42, 0.20, ridge))
            colour = mix(colour, ORANGE, 0.65 * ~finger * step(0.24, 0.10, np.abs(k - 1)))
            colour = mix(colour, ORANGE, 0.45 * ~finger * (k > 2.4))
            colour = mix(colour, WHITE, 0.70 * ~finger * step(0.62, 0.35, k))
            bead = np.abs((a * DENSITY / 9) % 1 - 0.5) * 9 / DENSITY
            colour = mix(colour, WHITE, 0.92 * ~finger * step(0.0085, 0.0058, np.hypot(bead, 0.018 * (2.05 - k))) * (a > 0.03))
            # fingers: orange, the ridge deeper, white along the outer edge of the fixed one
            blade = mix(np.full((*a.shape, 3), (232, 130, 70)), DEEP, 0.55 * step(0.35, 0.05, np.abs(k - 1)))
            blade = mix(blade, PALE, 0.70 * step(0.55, 0.20, np.where(moving, 2 - k, k)))
            colour = mix(colour, blade, 1.0 * finger * step(0.0, 0.03, a - shape["fixed"][0][0]))
            colour = mix(colour, DEEP, 0.55 * step(0.030, 0.008, np.abs(a - shape["palm"][-1][0])))
            hinge = shape["moving"][0][0]
            colour = mix(colour, WHITE, 0.80 * moving * step(0.0085, 0.0055, np.hypot(a - hinge - 0.012, inn - 0.012)))
        else:
            colour = ramp(0.84 + 0.35 * (cloud - 0.5), STOPS, FLESH)
            colour = mix(colour, (236, 172, 128), 0.45 * step(0.25, 0.08, np.abs(k - 1)))
            colour = mix(colour, WHITE, 0.45 * step(0.5, 0.1, k))
            colour = mix(colour, (234, 156, 106), 0.55 * finger * step(0.0, 0.05, a - shape["fixed"][0][0]))
        colour = mix(colour, WHITE, 0.92 * step(0.105, 0.065, end) * finger)
        cut = np.where(moving, out, inn)                         # small blunt teeth where the fingers meet
        teeth = np.floor(a * DENSITY / 4) % 2 == 0
        colour = mix(colour, WHITE, (0.45 + 0.4 * teeth) * finger * step(0.0090, 0.0050, cut))
        colour = mix(colour, (214, 104, 58), 0.6 * step(0.010, 0.000, a))
        return grained(colour, a, out + 0.2 * moving, seed + 4)
    return painter


PAINTERS = {"shell": paint_shell, "face": paint_face, "keel": paint_keel, "tail": paint_tail, "under": paint_under, "arm": paint_arm,
            **{f"{kind}_{way}": paint_hand(kind, way == "up") for kind in HANDS for way in ("up", "down")},
            **{name: paint_fan(name) for name in FAN},
            **{f"upper_{n}": paint_leg(UPPER_SPOTS[-1], True, 90 + n) for n in LEGS}, **{f"lower_{n}": paint_leg(LOWER_SPOTS[-1], False, 95 + n) for n in LEGS}}


def paint_saw(island):
    """Spines that lean forwards, cut out of the sheet: how far each stands up at every column, and their colours."""
    _, _, w, h = PATCHES[island]
    period = {"saw": 8, "beads": 8, "fine": 5.33}[island]
    xs, ys = np.meshgrid(np.arange(w) + 0.5, h - np.arange(h) - 0.5)
    t = xs / period % 1
    high = {"saw": np.where(t < 0.68, t / 0.68, (1 - t) / 0.32) * (h + 0.4), "beads": np.sqrt(np.clip(1 - ((t - 0.5) / 0.36) ** 2, 0, 1)) * h,
            "fine": np.where(t < 0.6, t / 0.6, (1 - t) / 0.4) * h}[island]
    colour = ramp(ys / h, [0.15, 0.40, 0.70], [(232, 126, 66) if island != "fine" else PALE, (246, 200, 158), (252, 242, 228)])
    return colour, ys < np.maximum(high, 1.6)


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"feeler": ([0, 0.05, 0.10, 0.12, 0.16, 0.5, 1], [(246, 226, 204), (238, 176, 134), (248, 232, 212), (222, 104, 56), (204, 78, 42), (208, 82, 44), (222, 108, 62)]),
             "thread": ([0, 1], [(214, 98, 58), (232, 142, 96)]),
             "jaw": ([0, 0.36, 0.42, 1], [(248, 232, 216), (242, 206, 178), (226, 140, 100), (244, 216, 192)]),
             "knob": ([0, 0.5, 1], [(250, 220, 188), (232, 126, 66), (226, 108, 54)])}
    for name, (stops, colours) in fills.items():
        x, y, w, h = PATCHES[name]
        rows = ramp(np.linspace(0, 1, h), stops, colours)
        if name == "feeler":  # the many short joints of the whip
            rows[13:] *= np.where(np.arange(h - 13) % 3 == 0, 0.88, 1.03)[:, None]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = rows[:, None], True
    x, y, w, h = PATCHES["scale"]  # a glassy, whitish blade, its outer edge and spine orange
    across, along = np.meshgrid(np.linspace(0, 1, w), np.linspace(1, 0, h))
    blade = mix(np.full((h, w, 3), (240, 214, 196)), (228, 178, 150), step(0.35, 0.0, along))
    blade = mix(blade, (252, 238, 222), 0.8 * step(0.10, 0.03, across))
    blade = mix(blade, (228, 116, 60), 0.85 * step(0.80, 0.88, across))
    colour[y:y + h, x:x + w] = blade
    alpha[y:y + h, x:x + w] = (across > 0.86) | (along < 0.88 - 0.25 * np.clip(0.35 - across, 0, 1) - 0.35 * np.clip(across - 0.45, 0, 1))
    x, y, w, h = PATCHES["eye"]
    across, down = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    ball = mix(np.full((h, w, 3), (15, 13, 17)), (44, 27, 27), step(0.55, 1.0, np.hypot(across, down)))
    ball = mix(ball, (92, 42, 34), 0.55 * step(-0.45, -0.85, down))
    colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = ball, True
    colour[y + 4:y + 6, x + 8:x + 11] = (138, 134, 144)  # a glint, so that the eye does not look like a hole
    for island in ("saw", "beads", "fine"):
        x, y, w, h = PATCHES[island]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = paint_saw(island)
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
CRAWL_TIME, CRAWL_SPEED = 1.2, 0.20     # seconds for a step, lengths per second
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
        pose.shift = np.array([0, 0.165 + 0.030 * first, 0])
        pose.turn = tilt(-3 + 9 * second)
        for name, side in SIDES:
            for number in LEGS:
                hip, _, foot = LEGS[number]
                spread, ahead = 0.050 + 0.012 * number, 0.300 - 0.006 * number
                goal = np.array([hip[0] + spread - 0.012 * first, 0.125 - 0.012 * number + 0.020 * second, hip[2] - ahead])
                pose.feet[f"leg_{name}_{number}"] = flipped(goal - foot, side)
            first_, second_ = aim(claws[side], (0.17, -0.10 - 0.03 * second, -1), (-0.06, -0.03 + 0.05 * second, -1), (-1, 0.15, 0))
            pose.arms[side] = first_, second_, 2
            pose.feelers[side] = feel(side, -20 - 4 * second, -4 + 5 * third, -10 + 5 * third)
        pose.tail = (4 + 42 * first, 4 + 48 * second, 2 + 52 * third), 0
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
    print(f"{len(lobster.faces())} faces, {lobster.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", lobster.json(bounds=(0.6, 0.4, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(lobster) if args.layout else paint(lobster)))
    check_layout(lobster)
