"""Spiny squat lobster (Galathea strigosa): model, texture and animations.

    python tools/species/spiny_squat_lobster.py            writes the asset files
    python tools/species/spiny_squat_lobster.py --layout   writes a texture that shows the layout instead

An adult of 8 cm from the tip of the rostrum to the end of the stretched tail at real size, 16 units to the block, so 1.28
units. It stands on the ground, y = 0, its long claws held out ahead of it.

All measures below are shares of that length: x to the side, y up, and z from the tip of the rostrum backwards; `place`
turns them into units of the model. The carapace with the rostrum takes 0.58 of the length. The tail is described stretched
and then folded forward under the body (`FOLD`), which is how the animal carries it and how it is built: at rest only the first
rings are seen behind the shell. The animations of its flight unfold it.

Limbs are chains of stiff pieces: the animations say where the feet are, and `Leg.solve` finds the joints. Rows of spines and
bristles are narrow sheets whose teeth are cut out by the texture. The fourth
pair of walking legs is tiny and lies hidden under the shell, so it is left out. Both sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "spiny_squat_lobster"
WIDTH, HEIGHT = 256, 256
LENGTH = 1.28
DENSITY = 240               # texels to the length of the animal
MIDDLE = 0.375              # of the body as it is seen with the tail folded
SIDES = (("left", -1), ("right", 1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, z):
    return LENGTH * np.array([x, y, z - MIDDLE])


def flipped(p, side):
    return np.asarray(p, float) * (side, 1, 1)


def arcs(ring):
    """How far from the middle of the back each point of a half ring lies, along the skin."""
    ring = np.asarray(ring, float)
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1])))])


# ---------------------------------------------------------------------------------------------
# Carapace: a low vault, broadest behind the middle. Half rings from the middle of the back round to the middle below; point 3
# is the spiny margin, where the back turns into the flank, point 5 the lower edge of the shell.

def shell_ring(back, margin, width, top, edge, low, bottom):
    x = np.array([0, 0.48, 0.83, 1.0, 0.94, 0.66, 0]) * width
    y = [top, top - 0.10 * (top - edge), top - 0.46 * (top - edge), edge, edge - 0.55 * (edge - low), low, bottom]
    return np.stack([x, y, back + (margin - back) * np.array([0, 0.12, 0.6, 1, 1.05, 1.05, 1.05])], axis=1)


SHELL = np.array([
    shell_ring(0.165, 0.205, 0.146, 0.236, 0.163, 0.100, 0.100),
    shell_ring(0.235, 0.260, 0.172, 0.257, 0.160, 0.082, 0.078),
    shell_ring(0.325, 0.340, 0.189, 0.268, 0.157, 0.076, 0.070),
    shell_ring(0.415, 0.420, 0.197, 0.270, 0.153, 0.078, 0.072),
    shell_ring(0.505, 0.500, 0.192, 0.263, 0.149, 0.088, 0.080),
    shell_ring(0.580, 0.560, 0.170, 0.249, 0.147, 0.104, 0.092)])
SIDE, EDGE = 3, 5
MUZZLE = (0, 0.160, 0.140)
SHELL_CORNER, FACE_CORNER, BREAST_CORNER = (2, 2), (2, 206), (44, 206)
# Rostrum: a broad flat triangle, hollow along the middle, with a closed keel below and four spines on each side.
ROSTRUM = {"middle": tuple(SHELL[0][0]), "base": tuple(SHELL[0][1]), "shoulder": (0.030, 0.237, 0.070), "hollow": (0, 0.230, 0.085), "tip": (0, 0.240, 0.0), "root": (0, 0.196, 0.160)}
# Each spine: the two ends of its foot, and its point; for the rostrum and for the margin of the shell.
HORNS = [((0.016, 0.238, 0.036), (0.025, 0.237, 0.058), (0.0285, 0.244, 0.012)), ((0.026, 0.237, 0.060), (0.036, 0.236, 0.082), (0.0420, 0.243, 0.032)),
         ((0.037, 0.236, 0.084), (0.050, 0.234, 0.108), (0.0560, 0.241, 0.056)), ((0.050, 0.234, 0.110), (0.066, 0.231, 0.148), (0.0760, 0.236, 0.084))]


def margin_horns():
    """Along the margin of the shell, the largest at its front corner."""
    z = SHELL[:, SIDE, 2]
    for start, long in ((0.208, 0.050), (0.252, 0.034), (0.292, 0.036), (0.348, 0.036), (0.392, 0.034), (0.438, 0.030), (0.482, 0.024)):
        foot = [np.array([np.interp(at, z, SHELL[:, SIDE, 0]) - 0.004, np.interp(at, z, SHELL[:, SIDE, 1]) + 0.003, at]) for at in (start, start + 0.026)]
        yield foot[0], foot[1], foot[0] + long * np.array([0.52, 0.18, -0.84])


def shell_uv(z, s):
    return SHELL_CORNER[0] + z * DENSITY, SHELL_CORNER[1] + s * DENSITY


def add_pair(mesh, island, points, uvs, attrs=None, inside=None, outward=None, far=False, at=place):
    """A face and its mirror image, which shows the same texels."""
    for side in (1, -1):
        mesh.add([at(*flipped(p, side)) for p in points], uvs, island=island, attrs=attrs, mirrored=far or side < 0,
                 inside=None if inside is None else at(*inside), outward=None if outward is None else flipped(outward, side))


def add_shell(mesh, far=False):
    rings, points = ((0, 2, 4, 5), (0, 2, 3, 5)) if far else (range(6), range(6))
    rings, points = list(rings), list(points)
    for i, j in zip(rings, rings[1:]):
        for k, m in zip(points, points[1:]):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            attrs = [(SHELL[a][b][2], arcs(SHELL[a])[b], arcs(SHELL[a])[SIDE]) for a, b in corners]
            add_pair(mesh, "shell", [SHELL[a][b] for a, b in corners], [shell_uv(z, s) for z, s, _ in attrs], attrs, inside=(0, 0.155, SHELL[[i, j], :, 2].mean()), far=far)
    r = ROSTRUM
    for names in ([["middle", "base", "tip"]] if far else [["middle", "base", "shoulder", "hollow"], ["hollow", "shoulder", "tip"]]):
        attrs = [(r[n][2], r[n][0], 1.0) for n in names]
        add_pair(mesh, "shell", [r[n] for n in names], [shell_uv(z, s) for z, s, _ in attrs], attrs, outward=(0, 1, 0), far=far)
    a = SHELL[0]
    faces = [[a[0], a[3], a[5], MUZZLE]] if far else [[r["root"], a[1], a[2], MUZZLE], [MUZZLE, a[2], a[3], a[4]], [MUZZLE, a[4], a[5], a[6]]]
    for face in faces:
        add_pair(mesh, "face", face, [(FACE_CORNER[0] + p[0] * DENSITY, FACE_CORNER[1] + (0.240 - p[1]) * DENSITY) for p in face], [(p[0], p[1]) for p in face],
                 outward=(0, 0, -1), far=far)
    if far:
        return
    for names, spots in ((("root", "base", "shoulder"), [(1, 0), (1, 1), (0.45, 1)]), (("root", "shoulder", "tip"), [(1, 0), (0.45, 1), (0, 0)])):
        add_pair(mesh, "keel", [r[n] for n in names], patch("keel", spots), outward=(0.6, -1, 0), far=True)
    for i, j in ((0, 3), (3, 5)):   # the breast between the legs
        ends = [SHELL[i][6], SHELL[j][6], SHELL[j][5], SHELL[i][5]]
        add_pair(mesh, "breast", ends, [(BREAST_CORNER[0] + (p[2] - 0.2) * DENSITY, BREAST_CORNER[1] + p[0] * DENSITY) for p in ends], [(p[2], p[0]) for p in ends], outward=(0, -1, 0))
    for horn in (*HORNS, *margin_horns()):
        add_pair(mesh, "spike", horn, SPIKE, outward=(0, 1, 0), far=True)


# Small parts of one colour or a simple run of colours: corner and size on the texture.
PATCHES = {"eye": (217, 38, 24, 16), "stalk": (243, 38, 10, 16), "feeler": (246, 57, 4, 30), "thread": (241, 57, 3, 30), "root": (217, 57, 10, 18), "jaw": (229, 57, 10, 26),
           "keel": (147, 38, 30, 9), "spines": (147, 78, 64, 10), "spike": (180, 38, 9, 10), "hair": (2, 194, 60, 9), "knob": (214, 79, 10, 9)}


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


SPIKE = patch("spike", [(0, 1), (1, 1), (0.5, 0)])


def add_saw(mesh, island, line, out, high, share=1.0, along=None, first=0.0):
    """A row of spines: a sheet on an edge, given from its hind end forwards. It shows `share` of the picture, from `first` on."""
    along = along or (lambda *p: np.array(p))
    out = high * unit(out)
    a, b = (np.asarray(p, float) for p in line)
    x, y, w, h = PATCHES[island]
    left, right = x + first * w, x + min(1.0, first + share) * w
    mesh.add([along(*p) for p in (a - 0.22 * out, b - 0.22 * out, b + out, a + out)], [(left, y + h), (right, y + h), (right, y), (left, y)], outward=(0, 1, 0.01), island=island, mirrored=True)


EYE, EYE_ROOT = np.array([0.0900, 0.208, 0.122]), np.array([0.050, 0.198, 0.165])


def add_eye(mesh, side, far=False):
    """A big ball on a short thick stalk, looking ahead and to the side from beside the rostrum."""
    look = unit((0.74, 0.16, -0.66))
    back = unit(np.cross((0, 1.0, 0), look))
    up = np.cross(look, back)
    n = 6

    def ring(centre, size):
        return [centre + size * (np.cos(t) * back + np.sin(t) * up) for t in np.radians(np.arange(n) * 60)]

    def spots(size):
        return [(0.5 - 0.5 * size * np.cos(t), 0.5 - 0.5 * size * np.sin(t)) for t in np.radians(np.arange(n) * 60)]

    def whole(points):
        return [place(*flipped(p, side)) for p in points]
    rim, front = ring(EYE, 0.0330), ring(EYE + 0.023 * look, 0.0205)
    neck, root = ring(EYE - 0.014 * look, 0.0250), ring(EYE_ROOT, 0.0170)
    more = {"outward": flipped(look, side), "mirrored": True}
    if far:
        for half in ((0, 1, 2, 3), (3, 4, 5, 0)):
            mesh.add(whole([1.12 * (rim[i] - EYE) + EYE + 0.012 * look for i in half]), patch("eye", [spots(1)[i] for i in half]), island="eye", **more)
        mesh.add(whole([neck[1], neck[4], root[4], root[1]]), patch("stalk", [(0, 0.3), (1, 0.3), (1, 1), (0, 1)]), island="stalk", **more)
        return
    for i in range(n):
        j = (i + 1) % n
        middle = place(*flipped(EYE - 0.02 * look, side))
        mesh.add(whole([rim[i], rim[j], front[j], front[i]]), patch("eye", [spots(1)[i], spots(1)[j], spots(0.62)[j], spots(0.62)[i]]), inside=middle, island="eye", mirrored=True)
        mesh.add(whole([rim[i], rim[j], root[j], root[i]]), patch("stalk", [(0, 0), (1, 0), (1, 1), (0, 1)]), inside=place(*flipped((EYE + EYE_ROOT) / 2, side)), island="stalk", mirrored=True)
    for half in ((0, 1, 2, 3), (3, 4, 5, 0)):
        mesh.add(whole([front[i] for i in half]), patch("eye", [spots(0.62)[i] for i in half]), island="eye", **more)


FEELER = [np.array(p) for p in ((0.106, 0.166, 0.190), (0.128, 0.168, 0.100), (0.230, 0.262, -0.090), (0.390, 0.322, -0.270), (0.590, 0.320, -0.420))]
FEELER_SPOTS = (0, 0, 0.35, 0.68, 1)


def ring_about(point, along, radius, turns):
    along = unit(along)
    a = unit(np.cross(along, (0, 0, 1) if abs(along[2]) < 0.9 else (0, 1, 0)))
    b = np.cross(along, a)
    return [point + radius * (np.cos(t) * a + np.sin(t) * b) for t in np.radians(turns)]


def add_feelers(model, side):
    """The long antenna: a stout spiny root and the thin red whip, whose outer half has a bone of its own. Beside the middle the
    two short antennules, bent forwards and down, each with a forked end."""
    name = f"antenna_{'right' if side > 0 else 'left'}"
    points = [place(*flipped(p, side)) for p in FEELER]
    root, tip = model.bone(name, "body", points[0]), model.bone(f"{name}_tip", name, points[2])
    turns = (90, 210, 330)
    ways = [points[1] - points[0], points[1] - points[0], points[3] - points[1], points[4] - points[2]]
    stout = [ring_about(p, ways[0], r * LENGTH, turns) for p, r in zip(points, (0.021, 0.015))]
    rings = [ring_about(p, way, r * LENGTH, turns) for p, way, r in zip(points, ways, (0, 0.0075, 0.0052, 0.0040))]
    for k in range(3):
        m = (k + 1) % 3
        root.add([stout[0][k], stout[0][m], stout[1][m], stout[1][k]], patch("root", [(0, 1), (1, 1), (1, 0), (0, 0)]), inside=(points[0] + points[1]) / 2, island="root", mirrored=True)
    root.add(stout[1], patch("root", [(0, 0), (1, 0), (0.5, 0.2)]), outward=ways[0], island="root", mirrored=True)
    for i, mesh in ((1, root), (2, tip), (3, tip)):
        for k in range(3):
            m = (k + 1) % 3
            ends = [rings[i][k], rings[i][m]] + ([points[4]] if i == 3 else [rings[i + 1][m], rings[i + 1][k]])
            uv = [(0, FEELER_SPOTS[i]), (1, FEELER_SPOTS[i])] + ([(0.5, 1)] if i == 3 else [(1, FEELER_SPOTS[i + 1]), (0, FEELER_SPOTS[i + 1])])
            mesh.add(ends, patch("feeler", uv), inside=(points[i] + points[i + 1]) / 2, island="feeler", mirrored=True)
    body = model.mesh("body")
    foot, bend, end = (np.array(p) for p in ((0.036, 0.176, 0.150), (0.044, 0.150, 0.052), (0.052, 0.160, -0.022)))
    add_single(body, "thread", [foot - (0.006, 0, 0), foot + (0.006, 0, 0), bend + (0.004, 0, 0), bend - (0.004, 0, 0)], [(0, 0), (1, 0), (1, 0.6), (0, 0.6)], side)
    add_single(body, "thread", [bend - (0.004, 0, 0), bend + (0.004, 0, 0), end], [(0, 0.6), (1, 0.6), (0.5, 1)], side)
    add_single(body, "thread", [bend - (0.004, 0, 0), bend + (0.004, 0, 0), end + (0.012, -0.030, 0.006)], [(0, 0.6), (1, 0.6), (0.5, 1)], side)
    # from afar flat threads, wide enough to be seen
    model.far[name], model.far[f"{name}_tip"] = Mesh(), Mesh()
    for bone, a, b, wide in ((name, 0, 2, (0.013, 0.007)), (f"{name}_tip", 2, 4, (0.007, 0.004))):
        across = unit(unit(np.cross(points[b] - points[a], (0, 1, 0))) + (0, 0.6, 0)) * LENGTH
        model.far[bone].add([points[a] - wide[0] * across, points[a] + wide[0] * across, points[b] + wide[1] * across, points[b] - wide[1] * across],
                            patch("feeler", [(0, FEELER_SPOTS[a]), (1, FEELER_SPOTS[a]), (1, FEELER_SPOTS[b]), (0, FEELER_SPOTS[b])]), outward=(0, 1, 0), island="feeler", mirrored=True)


def add_single(mesh, island, points, spots, side):
    mesh.add([place(*flipped(p, side)) for p in points], patch(island, spots), outward=(0, 1, 0), island=island, mirrored=True)


def add_jaws(mesh):
    """The outermost mouthparts: stout, bristly, bent inwards below the face."""
    for _, side in SIDES:
        rows = [[(0.024, 0.128, 0.225), (0.076, 0.128, 0.225), (0.050, 0.070, 0.225)], [(0.040, 0.140, 0.120), (0.076, 0.136, 0.128), (0.060, 0.092, 0.130)]]
        rows = [[place(*flipped(p, side)) for p in row] for row in rows]
        tip = place(*flipped((0.018, 0.094, 0.086), side))
        middle = (rows[0][0] + rows[0][1] + rows[1][0] + rows[1][1] + rows[0][2] + rows[1][2]) / 6
        for k, m in ((0, 1), (1, 2), (2, 0)):
            mesh.add([rows[0][k], rows[0][m], rows[1][m], rows[1][k]], patch("jaw", [(0, 1), (1, 1), (1, 0.45), (0, 0.45)]), inside=middle, island="jaw", mirrored=True)
            mesh.add([rows[1][k], rows[1][m], tip], patch("jaw", [(0, 0.45), (1, 0.45), (0.5, 0)]), inside=place(*flipped((0.052, 0.12, 0.115), side)), island="jaw", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Tail, stretched: six rings, two on each bone, and the fan. For each border between two rings where it lies, half its width and
# the height of its back. `FOLD` says how far each joint is bent in the model.

RINGS = np.array([(0.560, 0.1660, 0.246), (0.622, 0.1700, 0.243), (0.684, 0.1600, 0.232), (0.742, 0.1420, 0.219), (0.796, 0.1220, 0.205), (0.846, 0.1050, 0.192), (0.892, 0.0900, 0.178)])
OVERLAP, TUCKED = 0.016, 0.95
RING_CORNER, RING_STEP, RING_WIDE, UNDER_CORNER = (2, 93), 20, 17, (142, 206)
PLATE = 0.112               # how far the side plates hang below the back
HINGES = {"tail_1": (0, 0.232, 0.552), "tail_2": (0, 0.224, 0.668), "tail_3": (0, 0.199, 0.780), "tail_fan": (0, 0.160, 0.884)}
FOLD = {"tail_1": 10, "tail_2": 58, "tail_3": 74, "tail_fan": 36}


def folded(bone):
    """Turns a point of the stretched tail into its place in the model, in units."""
    chain = list(HINGES)[:list(HINGES).index(bone) + 1]

    def turn(p, joints):
        p = place(*p)
        for joint in reversed(joints):
            angle, hinge = np.radians(FOLD[joint]), place(*HINGES[joint])
            y, z = (p - hinge)[1:]
            p = hinge + np.array([p[0], y * np.cos(angle) - z * np.sin(angle), z * np.cos(angle) + y * np.sin(angle)])
        return p
    return (lambda *p: turn(p, chain)), turn(HINGES[bone], chain[:-1])


def ring_points(i, front):
    """Half a ring: the arch from the middle of the back to the side, and the lower edge from which the side plates are cut."""
    z, w, top = RINGS[i]
    if front:
        z, w, top = z - OVERLAP, w * (0.88 if i in (2, 4) else TUCKED), top - 0.006  # more at a joint, where the edge turns into the ring before
    low = top - PLATE * (1 if i < 4 else 0.85)
    return np.array([(0, top, z), (0.52 * w, top - 0.010, z), (0.86 * w, top - 0.038, z), (w, top - 0.074, z), (0.96 * w, low, z)])


RING_ARCS = np.array([0.5 * (arcs(ring_points(i, True)) + arcs(ring_points(i + 1, False))) for i in range(6)])


def tail_uv(ring, t, s):
    return RING_CORNER[0] + ring * RING_STEP + t * RING_WIDE, RING_CORNER[1] + s * DENSITY


def add_ring(mesh, at, first, last, points=range(5), far=False):
    front, back, points = ring_points(first, True), ring_points(last, False), list(points)
    s = 0.5 * (arcs(front) + arcs(back))  # the picture runs evenly round the ring, so that its stripes stay level
    middle = (front.mean(axis=0) + back.mean(axis=0)) / 2 * (0, 1, 1)
    for k, m in zip(points, points[1:]):
        attrs = [(first, 0, s[k]), (last - 1, 1, s[k]), (last - 1, 1, s[m]), (first, 0, s[m])]
        add_pair(mesh, "tail", [front[k], back[k], back[m], front[m]], [tail_uv(*a) for a in attrs], attrs, inside=middle, far=far, at=at)


def add_under(mesh, at, first, last):
    ends = [RINGS[first], RINGS[last]]
    if first == 0:  # reaches under the shell, so that no gap opens there
        start = [(0.90 * ends[0][1], 0.128, 0.530), (0, 0.118, 0.530)]
    else:
        start = [(0.76 * ends[0][1], ends[0][2] - 0.076, ends[0][0] - 0.024), (0, ends[0][2] - 0.086, ends[0][0] - 0.024)]
    behind = ends[1][0] - (0.040 if last < 6 else 0)  # stops short, so that it does not come out at the back when the tail is folded
    points = [start[1], (0, ends[1][2] - 0.086, behind), (0.80 * ends[1][1], ends[1][2] - 0.076, behind), start[0]]
    add_pair(mesh, "under", points, [(UNDER_CORNER[0] + (z - 0.530) * DENSITY, UNDER_CORNER[1] + x * DENSITY) for x, _, z in points], [(z, x) for x, _, z in points], outward=None, inside=(0, 0.3, 0.7), at=at)


# Plates of the fan, each from its root to its end: corner on the texture, corners of the plate in space, and their
# places in the plane of the plate (along it, across it). The outer ones are bent along the middle.
FAN = {"telson": ((46, 158), [(0, 0.170, 0.872), (0.052, 0.162, 0.872), (0.052, 0.128, 0.988), (0, 0.134, 1.000)]),
       "inner": ((24, 158), [(0.030, 0.156, 0.876), (0.068, 0.152, 0.866), (0.112, 0.114, 0.962), (0.050, 0.120, 0.992)]),
       "outer": ((2, 158), [(0.054, 0.146, 0.874), (0.088, 0.140, 0.858), (0.164, 0.098, 0.922), (0.104, 0.106, 0.976)])}


def add_fan(mesh, at, far=False):
    for name, (corner, points) in FAN.items():
        points = np.array(points)
        along = unit(points[2] + points[3] - points[0] - points[1])
        across = points[1] - points[0]
        across = unit(across - along * np.dot(across, along))
        flat = np.stack([(points - points[0]) @ across, (points - points[0]) @ along], axis=1)
        uvs = np.array(corner) + (flat - flat.min(axis=0)) * DENSITY
        attrs = np.array([(0, 0), (0, 1), (1, 1), (1, 0)], float)
        add_pair(mesh, name, points, [tuple(c) for c in uvs], [tuple(c) for c in attrs], inside=(0, 0.0, 0.93), far=far, at=at)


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
LEGS = {1: ((0.105, 0.108, 0.330), (0.262, 0.182, 0.215), (0.420, 0, 0.060)),
        2: ((0.112, 0.108, 0.410), (0.300, 0.190, 0.375), (0.500, 0, 0.350)),
        3: ((0.108, 0.112, 0.490), (0.272, 0.180, 0.540), (0.440, 0, 0.670))}
UPPER_CORNER, LOWER_CORNER, UPPER_BREADTH, LOWER_BREADTH = (147, 50), (147, 64), 11, 11
UPPER_LONG, LOWER_LONG = 0.215, 0.285   # on the texture; the pairs differ a little in length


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
    """The stout bristly upper leg, and on the other bone the short wrist, the shank and the dark claw it stands on."""
    up, s = np.array([0, 1.0, 0]), LENGTH
    a, b = unit(leg.knee - leg.hip), unit(leg.foot - leg.knee)
    bow = np.cross(leg.hinge, b)
    bow = bow if bow[1] > 0 else -bow

    def wedge(point, along, over, high, wide):
        ring = section(point, along, over, high * s, wide * s)
        return np.array([ring[0], ring[1] + 0.8 * (ring[2] - point), ring[3] + 0.8 * (ring[2] - point)])
    upper = [section(leg.hip, a, up, 0.028 * s, 0.022 * s), section(leg.knee, unit(a + b), up, 0.034 * s, 0.025 * s)]
    upper[1][2] = leg.knee + 0.6 * (upper[1][2] - leg.knee)  # so that no corner stands out in the bend
    wrist, ankle = leg.knee + 0.26 * leg.shin * b + 0.012 * s * bow, leg.knee + 0.74 * leg.shin * b + 0.012 * s * bow
    lower = [wedge(leg.knee - 0.012 * s * unit(a + b), unit(a + b), bow, 0.030, 0.0235), wedge(wrist, b, bow, 0.0225, 0.0200), wedge(ankle, b, bow, 0.0175, 0.0145)]
    thigh, shin = model.bone(leg.name, "body", leg.hip), model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    first = leg.side > 0 and leg.number == 1
    tip = np.repeat([leg.foot], 3, axis=0)
    add_tube(thigh, "upper", upper, (0, UPPER_LONG), UPPER_CORNER, UPPER_BREADTH, first)
    add_tube(shin, "lower", [*lower, tip], tuple(LOWER_LONG * t for t in (0, 0.26, 0.74, 1)), LOWER_CORNER, LOWER_BREADTH, first)
    back = unit((leg.side * 0.15, 1, 0.1))
    add_saw(thigh, "hair", [upper[0][0] + 0.25 * (upper[1][0] - upper[0][0]), upper[1][0]], back, 0.030 * s, 0.62)
    add_saw(shin, "hair", [lower[0][0], lower[1][0]], bow, 0.026 * s, 0.30, first=0.3)
    add_saw(shin, "hair", [lower[1][0], lower[2][0]], bow, 0.018 * s, 0.65, first=0.35)
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()
    add_tube(thigh, "upper", upper, (0, UPPER_LONG), UPPER_CORNER, UPPER_BREADTH, False, far=True)
    add_tube(shin, "lower", [lower[0], tip], (0.0, LOWER_LONG), LOWER_CORNER, LOWER_BREADTH, False, far=True)


# A claw: the stout arm, the short wrist, the flattened hand with its fixed finger, which lies outside, and the movable finger
# inside. Both are alike.
SHOULDER, ELBOW, WRIST = (0.080, 0.104, 0.262), (0.226, 0.150, -0.005), (0.262, 0.128, -0.120)
HAND_ALONG, HAND_INNER = unit((-0.13, -0.120, -1)), (-1, 0.30, 0)
ARM_CORNER, ARM_BREADTH, ARM_SPOTS = (147, 2), 33, (0.0, 0.150, 0.300, 0.330, 0.400, 0.436)
# Of the hand: rows of the palm, the fixed and the movable finger, each row (along, inner edge, outer edge, half thickness); the
# blunt tips; where the finger is hinged.
HAND = {"palm": [(-0.012, 0.032, -0.032, 0.030), (0.070, 0.061, -0.054, 0.042), (0.265, 0.066, -0.064, 0.043)],
        "fixed": [(0.255, 0.002, -0.064, 0.037), (0.380, -0.004, -0.058, 0.029), (0.455, -0.008, -0.040, 0.017)], "fixed_tip": (0.484, -0.012),
        "moving": [(0.255, 0.066, 0.004, 0.037), (0.380, 0.062, 0.004, 0.027), (0.450, 0.040, 0.002, 0.016)], "moving_tip": (0.478, 0.010), "pivot": (0.268, 0.036)}
HAND_CORNERS = {"hand_up": (128, 116), "hand_down": (128, 164)}
APART = 5                   # texels between the fingers


class Claw:
    def __init__(self, side):
        self.side = side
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
    finger = model.bone(f"{claw.name}_finger", f"{claw.name}_hand", claw.at(*HAND["pivot"], 0))
    far = [model.far.setdefault(f"{claw.name}{part}", Mesh()) for part in ("", "_hand", "_finger")]
    add_arm(claw, arm, side > 0, far[0])
    add_hand(claw, hand, finger, *far[1:])


def add_arm(claw, arm, own, far):
    s, side = LENGTH, claw.side
    a, b = unit(claw.elbow - claw.shoulder), unit(claw.wrist - claw.elbow)
    up = np.array([0, 1.0, 0])
    rings = [section(claw.shoulder, a, up, 0.036 * s, 0.036 * s), section(claw.shoulder + 0.52 * (claw.elbow - claw.shoulder), a, up, 0.046 * s, 0.046 * s),
             section(claw.elbow - 0.004 * s * a, a, up, 0.050 * s, 0.052 * s), section(claw.elbow + 0.026 * s * unit(a + b), unit(a + b), up, 0.043 * s, 0.045 * s),
             section(claw.elbow + 0.085 * s * b, b, up, 0.047 * s, 0.050 * s), section(claw.wrist + 0.010 * s * b, b, up, 0.030 * s, 0.032 * s)]
    inner = 3 if rings[2][3][0] < rings[2][1][0] else 1
    for corner, i, j, out, first in ((0, 1, 2, (-0.2, 1, 0), 0), (inner, 1, 2, (-1, 0.45, -0.3), 0.3), (0, 3, 4, (-0.2, 1, 0), 0.4), (inner, 3, 4, (-1, 0.45, -0.3), 0.0)):
        add_saw(arm, "spines", [flipped(rings[i][corner], side), flipped(rings[j][corner], side)], flipped(out, side), 0.036 * s, 0.55 if i == 1 else 0.35, first=first)
    for i, j, share, out in ((1, 2, 0.45, (-0.55, 0.5, -1)), (1, 2, 0.95, (-0.6, 0.6, -1)), (3, 4, 0.75, (-0.75, 0.4, -1))):
        foot = [(1 - at) * rings[i][inner] + at * rings[j][inner] + (0.006 * s, 0, 0) for at in (share, share - 0.24 if i == 1 else share - 0.5)]
        arm.add([flipped(p, side) for p in (*foot, foot[0] + 0.042 * s * unit(out))], SPIKE, outward=(0, 1, 0), island="spike", mirrored=True)
    rings = [np.array([flipped(p, side) for p in r]) for r in rings]
    add_tube(arm, "arm", rings, ARM_SPOTS, ARM_CORNER, ARM_BREADTH, own)
    add_tube(far, "arm", [rings[0], rings[2], rings[5]], [ARM_SPOTS[i] for i in (0, 2, 5)], ARM_CORNER, ARM_BREADTH, False, far=True)


def add_hand(claw, hand, finger, far_hand, far_finger):
    side = claw.side

    def half(row, above, corners):
        """A row as seen from one side, from the outer edge to the inner: points, how far round each lies, and the way round."""
        at, inner, outer, thick = row
        wide = inner - outer
        thick = thick if above else -thick
        middle = {4: [(at, outer + 0.26 * wide, thick), (at, outer + 0.76 * wide, thick)], 3: [(at, outer + 0.52 * wide, thick)]}[corners]
        points = np.array([(at, outer, 0), *middle, (at, inner, 0)])
        round_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        return points, round_

    def skin(mesh, rows, corners, tip=None, moving=False, far=False):
        for above in (True, False):
            island = "hand_up" if above else "hand_down"
            x, y = HAND_CORNERS[island]
            y = y - APART * moving + 2
            parts = [half(row, above, corners) for row in rows]
            if tip is not None:
                parts.append((np.array([(*tip, 0)] * corners, float), np.zeros(corners)))
            for (p, r), (q, s) in zip(parts, parts[1:]):
                middle = claw.at(*((p.mean(axis=0) + q.mean(axis=0)) / 2 * (1, 1, 0)))
                for k in range(corners - 1):
                    ends = [(p[k], r[k], r), (q[k], s[k], s), (q[k + 1], s[k + 1], s), (p[k + 1], r[k + 1], r)]
                    uvs, attrs, first = [], [], p
                    for number, (point, way, whole) in enumerate(ends):
                        row = p if number in (0, 3) else q
                        centre = (row[0][1] + row[-1][1]) / 2
                        uvs.append((x + (point[0] + 0.012) * DENSITY, y - (centre + way - whole[-1] / 2) * DENSITY))
                        attrs.append((point[0], way, whole[-1] - way, float(moving), k + (number > 1)))
                    mesh.add([claw.at(*e[0]) for e in ends], uvs, inside=middle, island=island, attrs=attrs, mirrored=far or side < 0)

    palm, fixed, moving = HAND["palm"], HAND["fixed"], HAND["moving"]
    skin(far_hand, [palm[0], palm[1], (fixed[1][0], 0.02, *fixed[1][2:])], 3, HAND["fixed_tip"], far=True)
    skin(far_finger, [(moving[0][0] - 0.03, *moving[0][1:])], 3, HAND["moving_tip"], True, far=True)
    skin(hand, palm, 4)
    skin(hand, fixed, 3, HAND["fixed_tip"])
    skin(finger, moving, 3, HAND["moving_tip"], True)
    at, inner, outer, thick = palm[2]
    wide = inner - outer
    end = [(at, inner, 0), (at, outer + 0.76 * wide, thick), (at, outer + 0.26 * wide, thick), (at, outer, 0), (at, outer + 0.26 * wide, -thick), (at, outer + 0.76 * wide, -thick)]
    for part in ((0, 1, 2, 3), (3, 4, 5, 0)):  # the end of the palm between the fingers
        hand.add([claw.at(*end[i]) for i in part], patch("knob", [(0, 0), (0.3, 1), (0.7, 1), (1, 0)]), outward=flipped(claw.along, side), island="knob", mirrored=True)

    def ridge(p, share):
        return p[0], p[2] + share * (p[1] - p[2]), p[3]
    for line, out, first, share, high in (([(p[0], p[1], 0) for p in palm[1:]], (0, 1, 0.35), 0.0, 0.75, 0.036), ([(p[0], p[2], 0) for p in palm[1:]], (0, -1, 0.35), 0.25, 0.75, 0.032),
                                          ([ridge(p, 0.76) for p in palm[1:]], (0, 0.5, 1), 0.1, 0.75, 0.030), ([ridge(p, 0.26) for p in palm[1:]], (0, -0.4, 1), 0.2, 0.75, 0.028),
                                          ([(p[0], p[2], 0) for p in fixed[:2]], (0, -1, 0.3), 0.0, 0.48, 0.024)):
        add_saw(hand, "spines", line, out, high, share, along=claw.at, first=first)
    add_saw(finger, "spines", [(p[0], p[1], 0) for p in moving[:2]], (0, 1, 0.3), 0.024, 0.48, along=claw.at, first=0.3)


BODY = place(0, 0.155, 0.36)     # what the body turns about
TAIL = {"tail_1": ("body", 0, 2), "tail_2": ("tail_1", 2, 4), "tail_3": ("tail_2", 4, 6)}


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", BODY)
    add_shell(body)
    add_jaws(body)
    model.far["body"] = Mesh()
    add_shell(model.far["body"], far=True)
    for bone, (parent, first, last) in TAIL.items():
        at, hinge = folded(bone)
        mesh, far = model.bone(bone, parent, hinge), model.far.setdefault(bone, Mesh())
        for i in range(first, last):
            add_ring(mesh, at, i, i + 1)
        add_under(mesh, at, first, last)
        add_ring(far, at, first, last, (0, 2, 4), far=True)
    at, hinge = folded("tail_fan")
    add_fan(model.bone("tail_fan", "tail_3", hinge), at)
    add_fan(model.far.setdefault("tail_fan", Mesh()), at, far=True)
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

SHELL_COLOURS = [(118, 40, 24), (158, 52, 25), (190, 66, 27), (212, 84, 34), (228, 110, 52)]
FUZZ = [(98, 52, 40), (126, 66, 46), (152, 78, 50), (182, 88, 50), (208, 106, 60)]
STOPS = [0.05, 0.30, 0.52, 0.76, 0.98]
BLUE, NAVY, LILAC = (22, 50, 212), (30, 38, 128), (146, 124, 184)
ORANGE, CRIMSON, WHITE, PALE = (226, 104, 46), (148, 26, 26), (250, 234, 214), (240, 178, 124)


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


def ridged(colour, row, s, seed, strength=1.0):
    """Ridges across the back: `row` counts them, and each ends in a dark step with a fringe of short pale hairs;
    in places the furrow is bluish."""
    t = row % 1
    number = np.floor(row)
    broken = noise(s * 22 + number * 5.3, number * 3.7, seed)  # here and there a ridge runs out
    deep = strength * step(0.12, 0.35, broken)
    bluish = step(0.52, 0.68, noise(s * 13 + number * 2.1, number * 1.7, seed + 5))
    furrow = mix(np.full((*s.shape, 3), (96, 34, 30)), (72, 60, 136), bluish)
    colour = mix(colour, furrow, 0.60 * deep * step(0.74, 0.84, t))
    colour = mix(colour, (238, 128, 62), 0.24 * deep * step(0.70, 0.60, t) * step(0.30, 0.42, t))
    hairs = cell_random(np.floor(s * DENSITY), number, seed + 3) > 0.55
    return mix(colour, (186, 132, 96), 0.30 * deep * hairs * step(0.20, 0.12, t))


GROOVE = [(0.352, 0.0), (0.350, 0.030), (0.330, 0.075), (0.322, 0.105), (0.334, 0.150), (0.342, 0.205)]


def paint_shell(m):
    """Orange-red ridges, brilliant blue in the furrows: along the groove across the middle, in a branch from it to the cheek, and
    in broken dashes behind. The flank below the margin has lengthwise lines of lilac."""
    z, s, side = m[..., 0], m[..., 1], m[..., 2]
    cloud = clouds(z, s, 5)
    beak = side > 0.9       # the rostrum, whose sheet runs on in the same picture
    colour = ramp(0.50 + 0.9 * (cloud - 0.5) - 0.16 * step(0.11, 0.18, s) + 0.12 * step(0.10, 0.0, s), STOPS, SHELL_COLOURS)
    bend = np.interp(s, [p[1] for p in GROOVE], [p[0] for p in GROOVE]) - 0.340
    row = (z - bend * np.interp(z, (0.16, 0.34, 0.58), (0.3, 1.0, 0.2)) + 0.004 * np.sin(s * 38 + z * 20)) / 0.0208
    ridges = ridged(colour, row, s, 11)
    # blue lines
    uneven = 0.78 + 0.44 * noise(z * 60, s * 60, 19)
    blue = line(z, s, GROOVE[2:], 0.0125 * uneven)
    for points, width in (([(0.309, 0.112), (0.288, 0.128), (0.268, 0.156)], 0.0095), ([(0.262, 0.160), (0.236, 0.172)], 0.0085), ([(0.302, 0.054), (0.290, 0.074)], 0.0080),
                          ([(0.258, 0.044), (0.254, 0.060)], 0.0060), ([(0.374, 0.056), (0.392, 0.070)], 0.0080), ([(0.446, 0.060), (0.470, 0.082)], 0.0090), ([(0.474, 0.086), (0.482, 0.122), (0.478, 0.150)], 0.0095),
                          ([(0.412, 0.142), (0.416, 0.190)], 0.0085), ([(0.436, 0.108), (0.440, 0.134)], 0.0065), ([(0.530, 0.040), (0.532, 0.075)], 0.0060), ([(0.534, 0.130), (0.530, 0.170)], 0.0070)):
        blue = np.maximum(blue, line(z, s, points, width * uneven))
    colour = mix(ridges, NAVY, 0.55 * step(0.0, 0.35, blue))
    colour = mix(colour, BLUE, 0.96 * step(0.35, 0.62, blue))
    colour = mix(colour, (66, 100, 236), 0.35 * step(0.80, 1.0, blue))
    # flank
    flank = step(-0.002, 0.004, s - side)
    stripes = (s - side + 0.10 * (z - 0.38) ** 2) / 0.0175
    lower = ramp(0.40 + 0.5 * (cloud - 0.5), STOPS, SHELL_COLOURS)
    lower = mix(lower, (104, 40, 34), 0.55 * step(0.62, 0.74, stripes % 1))
    lower = mix(lower, LILAC, 0.62 * step(0.14, 0.0, np.abs(stripes % 1 - 0.18)) * step(0.35, 0.55, noise(z * 9, np.floor(stripes) * 3.1, 17) + 0.25))
    colour = mix(colour, lower, flank)
    colour = mix(colour, (246, 188, 132), 0.40 * step(0.0075, 0.0030, np.abs(s - side + 0.004)))
    hind = np.interp(s, arcs(SHELL[5]), SHELL[5][:, 2]) - z
    colour = mix(colour, (232, 138, 80), 0.55 * step(0.010, 0.006, hind))
    # rostrum: the hollow middle greyish with a little blue, the rest orange
    horn = ramp(z / 0.16 + 0.25 * (cloud - 0.5), [0.0, 0.10, 0.30, 0.7, 1.0], [(196, 40, 28), (222, 92, 46), (236, 140, 76), (222, 108, 50), (204, 82, 36)])
    horn = mix(horn, (150, 120, 138), 0.45 * step(0.013, 0.005, s) * step(0.03, 0.07, z))
    horn = mix(horn, (246, 178, 116), 0.50 * step(0.008, 0.003, np.interp(z, (0, 0.070, 0.165), (0, 0.030, 0.072)) - s))
    colour = np.where(beak[..., None], horn, colour)
    colour = mix(colour, (212, 94, 42), 0.55 * ~beak * step(0.185, 0.165, z) * step(0.05, 0.03, s))
    return grained(colour, z, s, 13)


def paint_face(m):
    """Bright blue round the eyes and the roots of the antennae; below the reddish mouthparts and the pale sides of the cheeks."""
    x, y = m[..., 0], m[..., 1]
    colour = mix(np.full((*x.shape, 3), (176, 66, 38)), (122, 40, 30), noise(x * 50, y * 50, 21))
    blue = step(0.142, 0.156, y + 0.10 * (noise(x * 40, y * 40, 23) - 0.5) - 0.18 * np.abs(x - 0.075)) * step(0.140, 0.128, x)
    colour = mix(colour, BLUE, 0.95 * blue)
    colour = mix(colour, (112, 160, 250), 0.70 * blue * step(0.0075, 0.0030, np.abs(y - 0.172 - 0.25 * (x - 0.06))))
    colour = mix(colour, NAVY, 0.70 * blue * step(0.216, 0.228, y))
    colour = mix(colour, (232, 128, 72), 0.70 * step(0.026, 0.012, np.hypot(x, y - 0.150)))
    return mix(colour, (74, 24, 24), 0.55 * step(0.130, 0.112, y) * step(0.075, 0.05, x))


def paint_breast(m):
    z, x = m[..., 0], m[..., 1]
    colour = mix(np.full((*z.shape, 3), (206, 112, 74)), (178, 84, 54), noise(z * 24, x * 24, 10))
    for at in (0.255, 0.330, 0.410, 0.490):
        colour = mix(colour, (120, 48, 36), 0.6 * step(0.008, 0.003, np.abs(z - at - 0.2 * x)))
    return mix(colour, (120, 48, 36), 0.5 * step(0.007, 0.003, x))


def plate_edge(ring, t):
    """How far down the side plate reaches: rounded, with its point behind the middle."""
    deep = RING_ARCS[ring, 4] - 0.002
    x = np.clip(np.where(t < 0.62, (0.62 - t) / 0.50, (t - 0.62) / 0.42), 0, 1)
    x = np.where((ring == 0) & (t < 0.62), 0.2 * x, x)
    return deep - 0.034 * x ** 1.7


TAIL_BLUE = {0: ([(0.62, 0.030), (0.62, 0.075)], [(0.62, 0.112), (0.66, 0.138)]), 1: ([(0.42, 0.028), (0.42, 0.106)], [(0.76, 0.0), (0.76, 0.014)], [(0.80, 0.134), (0.60, 0.156)]),
             2: ([(0.44, 0.0), (0.44, 0.062)], [(0.44, 0.096), (0.50, 0.128)]), 3: ([(0.44, 0.036), (0.44, 0.100)],), 4: ([(0.44, 0.0), (0.44, 0.040)],), 5: ([(0.5, 0.030), (0.5, 0.06)],)}


def paint_tail(m):
    """Three ridges on each ring; in the furrows between them broken bars of blue."""
    ring, t, s = np.rint(m[..., 0]).astype(int), m[..., 1], m[..., 2]
    along = 0.55 + (ring + t) * 0.066
    colour = ramp(0.50 + 0.6 * (clouds(along, s, 31) - 0.5), STOPS, SHELL_COLOURS)
    colour = ridged(colour, ring * 3 + t * 3 + 0.12, s, 35, 0.9)
    colour = mix(colour, (84, 32, 26), 0.55 * step(0.14, 0.04, t))
    blue = np.zeros(t.shape)
    for number, strokes in TAIL_BLUE.items():
        for points in strokes:
            stroke = line(t * 0.07, s, [(a * 0.07, b) for a, b in points], 0.0110)
            blue = np.maximum(blue, np.where(ring == number, stroke, 0))
    colour = mix(colour, NAVY, 0.50 * step(0.0, 0.35, blue))
    colour = mix(colour, BLUE, 0.96 * step(0.35, 0.62, blue))
    colour = mix(colour, (236, 146, 82), 0.36 * step(0.90, 0.97, t))
    brim = plate_edge(ring, t) - s
    colour = mix(colour, (236, 160, 104), 0.60 * step(0.012, 0.005, brim) * step(0.10, 0.12, s))
    return grained(colour, along, s, 33), brim > 0


def paint_under(m):
    """Pale reddish skin with a bar for each ring."""
    z, x = m[..., 0], m[..., 1]
    colour = mix(np.full((*z.shape, 3), (224, 150, 108)), (200, 116, 80), noise(z * 30, x * 30, 41))
    for at in RINGS[:, 0]:
        colour = mix(colour, (150, 66, 46), 0.60 * step(0.008, 0.003, np.abs(z - at)))
    return colour


def paint_fan(name):
    """Orange plates with a pale fringe of bristles; the middle one with a blue mark at its root."""
    def painter(m):
        t, w = m[..., 0], m[..., 1]
        far = w if name == "telson" else np.abs(2 * w - 1)  # the middle plate is painted by halves
        seed = {"telson": 51, "inner": 53, "outer": 55}[name]
        colour = ramp(0.50 + 0.6 * (noise(t * 6, w * 5, seed) - 0.5), STOPS, SHELL_COLOURS)
        for at in (0.30, 0.55):
            colour = mix(colour, (106, 40, 28), 0.50 * step(0.07, 0.02, np.abs(t - at - 0.10 * far)))
        if name == "telson":
            colour = mix(colour, BLUE, 0.85 * step(0.10, 0.05, np.abs(t - 0.17)) * step(0.72, 0.62, far))
        rounding = np.clip((t - 0.50) / 0.50, 0, 1)
        limit = np.sqrt(np.clip(1 - rounding ** 2.4, 0, 1)) * np.interp(t, (0, 0.30), (0.78, 1.0))
        inside = limit - far
        near = np.minimum(inside * (0.9 if name == "telson" else 0.55), 1 - t)
        colour = mix(colour, (234, 186, 134), 0.80 * step(0.130, 0.090, near) * step(0.30, 0.48, t))
        return colour, inside > 0
    return painter


def speckled(colour, a, b, spots, size=0.0070):
    """Spines seen from above: a dark red foot, and before it a whitish point."""
    for number, (x, y) in enumerate(spots):
        x, y = x + 0.012 * (cell_random(number, 1, 7) - 0.5), y + 0.012 * (cell_random(number, 2, 7) - 0.5)
        own = size * (0.75 + 0.5 * cell_random(number, 3, 7))
        colour = mix(colour, CRIMSON, 0.70 * step(1.5 * own, 0.9 * own, np.hypot(a - x + 0.35 * own, b - y)))
        colour = mix(colour, (250, 216, 182), 0.85 * step(0.85 * own, 0.45 * own, np.hypot(0.75 * (a - x - 0.35 * own), b - y)))
    return colour


def paint_upper(m):
    s, q = m[..., 0], m[..., 1]
    way = s / UPPER_LONG
    colour = ramp(0.42 + 0.7 * (clouds(s, q * 0.05, 91) - 0.5), STOPS, FUZZ)
    colour = mix(colour, ORANGE, 0.75 * step(0.80, 0.94, way))
    colour = mix(colour, ORANGE, 0.45 * step(0.55, 1.0, q))
    colour = mix(colour, PALE, 0.55 * step(0.13, 0.06, np.abs(way - 0.36)))
    return grained(colour, s, q * 0.05, 92)


def paint_lower(m):
    """Bristly wrist, orange shank with a pale band, whitish ring before the red claw."""
    s, q = m[..., 0], m[..., 1]
    way = s / LOWER_LONG
    colour = ramp(way, [0, 0.10, 0.20, 0.27, 0.34, 0.68, 0.76, 0.90, 1.0],
                  [(222, 100, 48), (158, 74, 48), (172, 80, 50), (224, 112, 56), (208, 84, 40), (214, 86, 42), (206, 70, 38), (212, 66, 38), (150, 44, 32)])
    colour = mix(colour, (242, 176, 122), 0.75 * step(0.075, 0.040, np.abs(way - 0.52)))
    colour = mix(colour, (252, 230, 206), 0.88 * step(0.050, 0.028, np.abs(way - 0.80)))
    colour = mix(colour, (110, 44, 34), 0.45 * step(0.025, 0.010, np.abs(way - 0.255)))
    colour = mix(colour, (240, 150, 96), 0.25 * step(0.6, 1.0, q))
    return grained(colour, s, q * 0.05, 96)


def paint_arm(m):
    """Brownish red under grey-brown bristles, with rows of white-tipped spines and orange joints."""
    s, q = m[..., 0], m[..., 1]
    colour = ramp(0.40 + 0.75 * (clouds(s, q * 0.14, 71) - 0.5) + 0.22 * step(0.5, 0.95, q), STOPS, FUZZ)
    colour = mix(colour, ORANGE, 0.60 * step(0.080, 0.02, s))
    colour = mix(colour, (228, 108, 62), 0.80 * step(0.018, 0.008, np.abs(s - 0.306)))
    colour = mix(colour, (112, 40, 34), 0.60 * step(0.006, 0.002, np.abs(s - 0.318)))
    colour = mix(colour, (228, 108, 62), 0.80 * step(0.405, 0.422, s))
    spots = [(0.10, 0.030), (0.135, 0.052), (0.165, 0.026), (0.198, 0.048), (0.228, 0.024), (0.256, 0.050), (0.283, 0.028), (0.352, 0.032), (0.374, 0.056), (0.390, 0.026), (0.145, 0.082), (0.215, 0.080), (0.268, 0.084), (0.366, 0.084)]
    return grained(speckled(colour, s, q * ARM_BREADTH / DENSITY, spots), s, q * 0.14, 73)


def paint_hand(above):
    """As the arm; the fingers bright red with a darker cutting edge, below paler."""
    seed = 81 + 20 * (not above)

    def painter(m):
        a, out, inn, moving, k = m[..., 0], m[..., 1], m[..., 2], m[..., 3] > 0.5, m[..., 4]
        end = np.where(moving, HAND["moving_tip"][0], HAND["fixed_tip"][0]) - a
        cloud = clouds(a, out + 0.2 * moving, seed)
        colour = ramp((0.38 if above else 0.62) + 0.75 * (cloud - 0.5), STOPS, FUZZ)
        colour = mix(colour, (228, 108, 62), 0.75 * step(0.022, 0.004, a))
        start = 0.285 + 0.030 * (cloud - 0.5)
        colour = mix(colour, (226, 92, 50), 0.80 * step(0.040, 0.018, np.abs(a - 0.268)) * (moving | (inn < 0.075)) * above)
        colour = mix(colour, (204, 46, 28), 0.92 * step(0.0, 0.050, a - start))
        colour = mix(colour, (158, 26, 26), 0.60 * step(0.36, 0.42, a) * step(0.35, 0.65, cloud))
        colour = mix(colour, (236, 96, 60), 0.70 * step(0.026, 0.010, end))
        cut = np.where(moving, out, inn)
        colour = mix(colour, (112, 20, 24), 0.60 * step(0.012, 0.004, cut) * step(0.27, 0.29, a))
        if above:
            spots = [(x, y) for i, y in enumerate((0.028, 0.056, 0.084, 0.112)) for x in np.arange(0.055 + 0.022 * (i % 2), 0.262, 0.046)]
            colour = np.where((moving | (a > HAND["fixed"][0][0]))[..., None], colour, speckled(colour, a, out, spots, 0.0066))
            for x in (0.300, 0.335, 0.370, 0.405):
                colour = mix(colour, (250, 190, 150), 0.60 * step(0.0062, 0.0032, np.hypot(a - x, np.where(moving, inn, out) - 0.026)))
        return grained(colour, a, out + 0.2 * moving, seed + 4)
    return painter


PAINTERS = {"shell": paint_shell, "face": paint_face, "breast": paint_breast, "tail": paint_tail, "under": paint_under, "arm": paint_arm, "upper": paint_upper, "lower": paint_lower,
            "hand_up": paint_hand(True), "hand_down": paint_hand(False), **{name: paint_fan(name) for name in FAN}}


def paint_saw(island):
    """Spines that lean forwards, cut out of the sheet, and between them bristles, one texel wide."""
    _, _, w, h = PATCHES[island]
    xs, ys = np.meshgrid(np.arange(w) + 0.5, h - np.arange(h) - 0.5)
    period, lean = {"spines": (10.67, 0.70), "hair": (20, 0.70)}[island]
    t = xs / period % 1
    broad = {"spines": 0.62, "hair": 0.22}[island]  # share of the row a spine takes at its foot
    t = (t - (1 - broad)) / broad
    spine = np.where(t < 0, 0, np.where(t < lean, t / lean, (1 - t) / (1 - lean))) * (h + 0.5)
    column = np.arange(w)
    tall = np.where(column % 2 == 0, 0.35 + 0.45 * cell_random(column, 0, 61), 0.22)[None, :] * h * {"spines": 0.70, "hair": 1.0}[island]
    foot = {"spines": (156, 40, 30), "hair": (190, 78, 44)}[island]
    sharp = ramp(ys / h, [0.15, 0.42, 0.62, 0.95], [foot, (222, 118, 74), (246, 200, 158), (252, 228, 200)])
    bristle = ramp(ys / h, [0.0, 0.25, 0.8], [(136, 74, 48), (158, 104, 66), (196, 158, 108)])
    is_spine = ys < spine
    return np.where(is_spine[..., None], sharp, bristle), is_spine | (ys < np.maximum(tall, 1.4))


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"feeler": ([0, 0.10, 0.5, 1], [(196, 70, 44), (150, 40, 34), (158, 46, 38), (178, 66, 50)]),
             "thread": ([0, 0.35, 0.5, 0.62, 0.8, 1], [(198, 74, 46), (226, 140, 100), (172, 48, 36), (226, 150, 120), (104, 70, 150), (44, 70, 200)]),
             "root": ([0, 0.18, 0.35, 0.60, 0.8, 1], [(246, 196, 150), (214, 88, 46), (240, 170, 120), (196, 66, 40), (112, 40, 90), (40, 66, 206)]),
             "jaw": ([0, 0.2, 0.42, 0.52, 1], [(232, 150, 102), (190, 76, 46), (206, 104, 64), (176, 64, 40), (140, 48, 34)]),
             "spike": ([0, 0.18, 0.4, 0.7, 1], [(196, 48, 34), (250, 196, 150), (250, 214, 170), (234, 134, 78), (208, 82, 38)]),
             "knob": ([0, 1], [(220, 78, 46), (186, 46, 34)])}
    for name, (stops, colours) in fills.items():
        x, y, w, h = PATCHES[name]
        rows = ramp(np.linspace(0, 1, h), stops, colours)
        if name == "feeler":  # the many short joints of the whip
            rows *= np.where(np.arange(h) % 3 == 0, 0.90, 1.03)[:, None]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = rows[:, None], True
    x, y, w, h = PATCHES["keel"]
    colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = ramp(np.linspace(0, 1, w), [0, 0.3, 1], [(196, 48, 30), (230, 132, 72), (170, 70, 60)])[None], True
    x, y, w, h = PATCHES["stalk"]  # blue, with a dark band and a whitish ring behind the eye
    colour[y:y + h, x:x + w] = ramp(np.linspace(0, 1, h), [0, 0.10, 0.20, 0.38, 0.46, 0.62, 0.70, 1], [(196, 176, 214), (176, 186, 240), (44, 84, 232), (36, 70, 226), (58, 26, 54), (58, 26, 54), (40, 76, 228), (30, 62, 214)])[:, None]
    alpha[y:y + h, x:x + w] = True
    x, y, w, h = PATCHES["eye"]
    across, down = np.meshgrid((np.arange(w) + 0.5) / w * 2 - 1, (np.arange(h) + 0.5) / h * 2 - 1)
    away = np.hypot(across, down)
    ball = ramp(away, [0.0, 0.26, 0.38, 0.62, 0.85, 1.0], [(34, 12, 24), (44, 14, 28), (112, 34, 50), (142, 50, 62), (124, 42, 58), (98, 34, 58)])
    colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = ball, True
    colour[y + 4:y + 6, x + 8:x + 11] = (206, 160, 176)  # a glint
    for island in ("spines", "hair"):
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
        self.tail = (0, 0, 0, 0), 0  # how far each joint is bent under the body, and a turn to the side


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
DART_TIME = 0.60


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
        """Awake on the ground: it rocks on its feet, lifts one or another, works its claws and feels about. The tail pulses a little."""
        pose = Pose()
        pose.shift = np.array([0.003 * sine(phase), -0.010 + 0.004 * sine(phase, 2, 90), 0.005 * sine(phase, 1, 40)])
        pose.turn = tilt(1.0 + 0.8 * sine(phase, 2, 30), 0.8 * sine(phase, 1, 120), 0.8 * sine(phase, 1, 200))
        first, second, third = bump(phase, 0.08, 0.24), bump(phase, 0.40, 0.56), bump(phase, 0.72, 0.88)
        pose.feet = {"leg_right_1": (0, 0.050 * first, -0.035 * first), "leg_left_3": (0, 0.045 * second, -0.025 * second), "leg_left_1": (0, 0.050 * third, -0.035 * third)}
        for _, side in SIDES:
            wave = sine(phase, 1, 70 * side)
            pose.arms[side] = nudge(side, 1.5 + 1.5 * wave, -1.0 + 1.2 * wave, 1.5 * wave, 0.5 + 1.0 * wave, 4 + 4 * sine(phase, 1, 90 * side + 40))
            pose.feelers[side] = feel(side, 6 + 18 * sine(phase, 1, 60 * side), 5 * sine(phase, 2, 90 * side), 12 * sine(phase, 1, 60 * side + 50))
        pose.eyes = {side: tilt(0, 0, 8 * side * bump(phase, 0.30, 0.50)) for _, side in SIDES}
        pose.tail = (0.8 * sine(phase, 1, 20), 1.5 * sine(phase, 1, 60), 1.5 * sine(phase, 1, 90), 2 * sine(phase, 1, 120)), 0
        return pose
    clips["idle"] = make_clip(4.0, 48, idle)

    def rest(phase):
        pose = Pose()
        pose.shift = np.array([0, -0.020 + 0.002 * sine(phase, 2), 0])
        pose.turn = tilt(1.0)
        tap, other = bump(phase, 0.20, 0.32), bump(phase, 0.66, 0.80)
        pose.feet = {"leg_right_1": (0.01 * tap, 0.050 * tap, -0.040 * tap), "leg_left_2": (0, 0.045 * other, 0.035 * other)}
        pose.arms = {1: nudge(1, 0, -1.5, gape=9 * bump(phase, 0.40, 0.62)), -1: nudge(-1, 0, -1.5, hand_in=-3 * bump(phase, 0.05, 0.35), gape=6 * bump(phase, 0.08, 0.30))}
        for _, side in SIDES:
            pose.feelers[side] = feel(side, 10 + 24 * sine(phase, 1, 75 * side), 5 * sine(phase, 2, 60 * side), 15 * sine(phase, 1, 75 * side + 55))
        pose.eyes = {1: tilt(0, 0, 10 * bump(phase, 0.45, 0.60)), -1: tilt(0, 0, -10 * bump(phase, 0.70, 0.85))}
        pose.tail = (0, 0.8 * sine(phase, 1, 40), 0.8 * sine(phase, 1, 60), 1.2 * sine(phase, 1, 80)), 0
        return pose
    clips["rest"] = make_clip(5.0, 60, rest)

    def crawl(phase):
        """Forwards. A foot on the ground stays there, so under the body it moves back; the step runs along each side
        from the last leg to the first, and the two of a pair take turns."""
        stride = CRAWL_TIME * ON_GROUND * CRAWL_SPEED
        pose = Pose()
        pose.shift = np.array([0.004 * sine(phase, 1, 90), 0.000 + 0.004 * sine(phase, 2, 30), 0])
        pose.turn = tilt(1.0 + 0.6 * sine(phase, 2, 60), 1.2 * sine(phase, 1, 60), 0.8 * sine(phase))
        for name, side in SIDES:
            for number in LEGS:
                at = (phase + 0.5 * (side > 0) + number / 3) % 1.0
                if at < ON_GROUND:
                    along, up = 2 * at / ON_GROUND - 1, 0.0
                else:
                    share = (at - ON_GROUND) / (1 - ON_GROUND)
                    along, up = np.cos(np.pi * share), np.sin(np.pi * share)
                pose.feet[f"leg_{name}_{number}"] = (-side * 0.020, 0.050 * up, along * stride / 2 + (-0.015 if number == 3 else 0.015 if number == 1 else 0))
            swing = sine(phase, 1, 90 * side)
            pose.arms[side] = nudge(side, 1.5 * swing, 1, 1.0 * swing, 2 + 1.5 * sine(phase, 2, 40), 4)
            pose.feelers[side] = feel(side, 8 * sine(phase, 1, 90 * side), 3 * sine(phase, 2, 50), 7 * sine(phase, 1, 90 * side + 60))
        pose.tail = (0, 1.0 * sine(phase, 2, 60), 1.0 * sine(phase, 2, 80), 1.5 * sine(phase, 2, 100)), 0
        return pose
    clips["crawl"] = make_clip(CRAWL_TIME, 40, crawl)

    def swim(phase):
        pose = Pose()
        pose.shift = np.array([0, 0.115 + 0.008 * sine(phase, 1, 60), 0])
        pose.turn = tilt(3 + 1.5 * sine(phase), 1.0 * sine(phase, 1, 90))
        for name, side in SIDES:
            for number in LEGS:
                lag = -120 * number + 180 * (side > 0)
                pose.feet[f"leg_{name}_{number}"] = (-side * 0.060, 0.070 + 0.022 * sine(phase, 1, lag + 90), 0.050 * sine(phase, 1, lag))
            pose.arms[side] = nudge(side, -4 + 1.5 * sine(phase, 1, 90 * side), 1, 0, 2 + 2 * sine(phase, 1, 60), 3)
            pose.feelers[side] = feel(side, 10 + 8 * sine(phase, 1, 90 * side), 4 * sine(phase, 1, 50), 8 * sine(phase, 1, 90 * side + 60))
        pose.tail = (-2 + 1.5 * sine(phase, 1, 20), -14 + 5 * sine(phase, 1, 60), -14 + 5 * sine(phase, 1, 80), -6 + 5 * sine(phase, 1, 100)), 0
        return pose
    clips["swim"] = make_clip(1.6, 40, swim)

    def beating(beats, reach, height):
        """Backwards by blows of the tail: it stretches, snaps under the body in a third of the beat and stretches again more slowly.
        Claws and legs trail stretched out ahead."""
        def pose_at(phase):
            beat = phase * beats % 1

            def curl(late):
                b = (beat - late) % 1
                share = b / 0.36 if b < 0.36 else 1 - (b - 0.36) / 0.64
                return share ** 2 * (3 - 2 * share)
            first, second, third = curl(0), curl(0.05), curl(0.10)
            pose = Pose()
            pose.shift = np.array([0, height + 0.028 * first, 0])
            pose.turn = tilt(-4 + 9 * second)
            for name, side in SIDES:
                for number in LEGS:
                    hip, _, foot = LEGS[number]
                    goal = np.array([hip[0] + 0.100 + 0.035 * number - 0.015 * first, height + 0.060 - 0.012 * number + 0.025 * second, hip[2] - 0.345 + 0.025 * number])
                    pose.feet[f"leg_{name}_{number}"] = flipped(goal - foot, side)
                arm, hand = aim(claws[side], (0.20, -0.03 - 0.03 * second, -1), (0.02, -0.03 + 0.05 * second, -1), (-1, 0.15, 0))
                pose.arms[side] = arm, hand, 2
                pose.feelers[side] = feel(side, -14 - 4 * second, -4 + 5 * third, -10 + 5 * third)
            pose.tail = tuple(-reach * open_ * (1 - share) for open_, share in zip((12, 58, 76, 42), (first, second, second, third))), 0
            return pose
        return pose_at
    clips["dart"] = make_clip(DART_TIME, 40, beating(2, 0.85, 0.120))
    clips["jet"] = make_clip(1.0, 60, beating(3, 1.0, 0.150))
    # It flees with its tail ahead, while the game moves it to where its head would point.
    clips["jet"].hold("root", "rotation", (0, 180, 0))
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    lobster = build()
    print(f"{len(lobster.faces())} faces, {lobster.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", lobster.json(bounds=(0.4, 0.3, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(lobster) if args.layout else paint(lobster)))
    check_layout(lobster)
