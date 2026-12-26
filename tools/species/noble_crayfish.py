"""Noble crayfish (Astacus astacus): model, texture and animations.

    python tools/species/noble_crayfish.py            writes the three asset files
    python tools/species/noble_crayfish.py --layout   writes a texture that shows the layout instead

An adult of 12 cm from the tip of the rostrum to the end of the tail fan at real size, 16 units to the block, so 1.92
units. It stands on the ground, y = 0, with its claws laid down ahead of it.

All measures below are shares of that length: x to the side, y up, and z from the tip of the rostrum backwards; `place`
turns them into units of the model. As in the shore crab, limbs are chains of stiff pieces: the animations say where the
feet are, and `Leg.solve` finds the joints. The rings of the tail overlap like roof tiles and are hinged just under the
back, so that they stay closed there when the tail curls under the body.

The sexes differ in claws and tail. In the Balkana Lake (Roljić, Nikolić and Savić 2020) the claw measured 42 % of the body in
males and 33 % in females. That the tail of females is broader is known, but how much is an estimate. The usual bones hold the
female, those ending in `_male` the male. Both share joints, animations and texture.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "noble_crayfish"
WIDTH, HEIGHT = 256, 128
LENGTH = 1.92
DENSITY = 200               # texels to the length of the animal
SIDES = (("left", -1), ("right", 1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, z):
    return LENGTH * np.array([x, y, z - 0.5])


def flipped(p, side):
    return np.asarray(p, float) * (side, 1, 1)


# ---------------------------------------------------------------------------------------------
# Carapace. Half rings from the middle of the back over shoulder, side and lower edge to the middle below. The third and
# fourth lie before and behind the cervical groove, which runs forwards down the sides.

SHELL = np.array([
    [(0, 0.200, 0.100), (0.036, 0.197, 0.100), (0.058, 0.160, 0.105), (0.046, 0.112, 0.110), (0, 0.100, 0.115)],
    [(0, 0.225, 0.175), (0.052, 0.213, 0.172), (0.089, 0.160, 0.165), (0.066, 0.092, 0.160), (0, 0.078, 0.160)],
    [(0, 0.243, 0.305), (0.068, 0.227, 0.274), (0.108, 0.160, 0.245), (0.080, 0.078, 0.215), (0, 0.064, 0.215)],
    [(0, 0.252, 0.323), (0.074, 0.235, 0.295), (0.121, 0.160, 0.272), (0.088, 0.072, 0.245), (0, 0.060, 0.240)],
    [(0, 0.256, 0.400), (0.079, 0.236, 0.400), (0.131, 0.158, 0.400), (0.096, 0.070, 0.400), (0, 0.060, 0.400)],
    [(0, 0.238, 0.487), (0.071, 0.221, 0.494), (0.114, 0.155, 0.510), (0.084, 0.085, 0.500), (0, 0.075, 0.490)]])
MUZZLE = (0, 0.150, 0.082)  # between the feelers
# Rostrum: its edges to the shoulders of the pointed end, the middle a little hollow, and a keel below.
ROSTRUM = {"base": (0.036, 0.197, 0.100), "middle": (0, 0.200, 0.100), "shoulder": (0.021, 0.199, 0.038), "hollow": (0, 0.194, 0.038),
           "tip": (0, 0.196, 0.0), "keel": (0, 0.176, 0.038), "root": (0, 0.168, 0.100)}


def arcs(ring):
    """How far from the middle of the back each point of a half ring lies, along the skin."""
    ring = np.asarray(ring, float)
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1])))])


SHELL_CORNER, FACE_CORNER, KEEL_CORNER = (3, 3), (183, 50), (199, 50)


def shell_uv(z, s):
    return SHELL_CORNER[0] + z * DENSITY, SHELL_CORNER[1] + s * DENSITY


def add_pair(mesh, island, points, uvs, attrs=None, inside=None, outward=None, far=False):
    """A face and its mirror image, which shows the same texels."""
    for side in (1, -1):
        mesh.add([place(*flipped(p, side)) for p in points], uvs, island=island, attrs=attrs, mirrored=far or side < 0,
                 inside=None if inside is None else place(*inside), outward=None if outward is None else flipped(outward, side))


def add_shell(mesh, rings=range(6), points=range(5), far=False):
    rings, points = list(rings), list(points)
    for i, j in zip(rings, rings[1:]):
        for k, m in zip(points, points[1:]):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            attrs = [(SHELL[a][b][2], arcs(SHELL[a])[b], SHELL[a][b][1]) for a, b in corners]
            add_pair(mesh, "shell", [SHELL[a][b] for a, b in corners], [shell_uv(z, s) for z, s, _ in attrs], attrs, inside=(0, 0.155, SHELL[[i, j], :, 2].mean()), far=far)
    r = ROSTRUM
    top = [["middle", "base", "tip"]] if far else [["middle", "base", "shoulder", "hollow"], ["hollow", "shoulder", "tip"]]
    for names in top:
        attrs = [(r[n][2], r[n][0], r[n][1]) for n in names]
        add_pair(mesh, "shell", [r[n] for n in names], [shell_uv(z, s) for z, s, _ in attrs], attrs, outward=(0, 1, 0), far=far)
    a = SHELL[0]
    if far:
        faces = [[a[0], a[2], a[4]]]
        names = ["root", "base", "tip"]
        add_pair(mesh, "keel", [r[n] for n in names], [(KEEL_CORNER[0] + r[n][2] * DENSITY, KEEL_CORNER[1] + r[n][0] * DENSITY) for n in names], outward=(0.6, -1, 0), far=True)
    else:
        faces = [[a[0], a[1], a[2], MUZZLE], [MUZZLE, a[2], a[3], a[4]]]
        for names in (["root", "base", "shoulder", "keel"], ["keel", "shoulder", "tip"]):
            add_pair(mesh, "keel", [r[n] for n in names], [(KEEL_CORNER[0] + r[n][2] * DENSITY, KEEL_CORNER[1] + r[n][0] * DENSITY) for n in names],
                     [(r[n][2], r[n][0]) for n in names], outward=(0.6, -1, 0))
    for face in faces:
        add_pair(mesh, "face", face, [(FACE_CORNER[0] + p[0] * DENSITY, FACE_CORNER[1] + (0.205 - p[1]) * DENSITY) for p in face], [(p[0], p[1]) for p in face],
                 outward=(0, 0, -1), far=far)


# Small parts of one colour or a simple run of colours: corner and size on the texture.
PATCHES = {"eye": (222, 50, 10, 10), "feeler": (236, 50, 4, 60), "scale": (244, 50, 8, 16), "thread": (244, 70, 4, 20), "jaw": (222, 64, 10, 24)}


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


EYE_ROOT, EYE_TIP = np.array([0.036, 0.178, 0.106]), np.array([0.076, 0.200, 0.070])


def ring_about(point, along, radius, turns):
    along = unit(along)
    a = unit(np.cross(along, (0, 0, 1) if abs(along[2]) < 0.9 else (0, 1, 0)))
    b = np.cross(along, a)
    return [point + radius * (np.cos(t) * a + np.sin(t) * b) for t in np.radians(turns)]


def add_eye(mesh, side, far=False):
    """A dark ball on a short stalk beside the rostrum."""
    foot, tip = place(*flipped(EYE_ROOT, side)), place(*flipped(EYE_TIP, side))
    along, middle = tip - foot, (foot + tip) / 2
    turns = (45, 135, 225, 315)
    rings = [ring_about(foot + share * along, along, radius * LENGTH, turns) for share, radius in ((0.10, 0.011), (0.60, 0.0185), (0.96, 0.0105))]
    for i in range(4):
        j = (i + 1) % 4
        if not far:
            mesh.add([rings[0][i], rings[0][j], rings[1][j], rings[1][i]], patch("eye", [(0, 1), (1, 1), (1, 0.45), (0, 0.45)]), inside=middle, island="eye", mirrored=True)
            mesh.add([rings[1][i], rings[1][j], rings[2][j], rings[2][i]], patch("eye", [(0, 0.45), (1, 0.45), (0.8, 0.36), (0.2, 0.36)]), inside=foot, island="eye", mirrored=True)
        else:
            mesh.add([rings[1][i], rings[1][j], tip], patch("eye", [(0, 0.45), (1, 0.45), (0.5, 0)]), inside=foot, island="eye", mirrored=True)
    if not far:
        mesh.add(rings[2], patch("eye", [(0.2, 0.05), (0.8, 0.05), (0.8, 0.45), (0.2, 0.45)]), outward=along, island="eye", mirrored=True)


FEELER = [np.array(p) for p in ((0.036, 0.146, 0.088), (0.056, 0.148, 0.018), (0.180, 0.205, -0.170), (0.330, 0.215, -0.330))]


def add_feelers(model, side):
    """The long antenna in two pieces; beside its stout root the scale, and the short forked antennule."""
    name = f"antenna_{'right' if side > 0 else 'left'}"
    points = [place(*flipped(p, side)) for p in FEELER]
    root, tip = model.bone(name, "body", points[0]), model.bone(f"{name}_tip", name, points[2])
    turns, radii = (90, 210, 330), (0.013, 0.0075, 0.0048)
    spots = (0, 0.18, 0.55, 1)
    rings = [ring_about(p, unit(points[min(i + 1, 3)] - points[max(i - 1, 0)]), r * LENGTH, turns) for i, (p, r) in enumerate(zip(points, radii))]
    for i, mesh in ((0, root), (1, root), (2, tip)):
        for k in range(3):
            m = (k + 1) % 3
            ends = [rings[i][k], rings[i][m]] + ([points[3]] if i == 2 else [rings[i + 1][m], rings[i + 1][k]])
            uv = [(0, spots[i]), (1, spots[i])] + ([(0.5, 1)] if i == 2 else [(1, spots[i + 1]), (0, spots[i + 1])])
            mesh.add(ends, patch("feeler", uv), inside=(points[i] + points[i + 1]) / 2, island="feeler", mirrored=True)
    body = model.mesh("body")
    scale = [(0.038, 0.158, 0.092), (0.066, 0.156, 0.092), (0.056, 0.164, 0.022)]
    add_single(body, "scale", scale, [(0, 1), (1, 1), (0.4, 0)], side)
    for foot, end in (((0.012, 0.166, 0.075), (0.034, 0.186, -0.075)), ((0.012, 0.160, 0.075), (0.016, 0.150, -0.060))):
        foot = np.array(foot)
        add_single(body, "thread", [foot, foot + (0.008, 0.002, 0), end], [(0, 0), (1, 0), (0.5, 1)], side)
    # from afar flat threads, wide enough to be seen
    for bone, a, b, wide in ((name, 0, 2, (0.011, 0.007)), (f"{name}_tip", 2, 3, (0.007, 0.003))):
        far = model.far[bone] = Mesh()
        across = unit(np.cross(points[b] - points[a], (0, 1, 0)))
        across = unit(across + (0, 0.6, 0)) * LENGTH
        far.add([points[a] - wide[0] * across, points[a] + wide[0] * across, points[b] + wide[1] * across, points[b] - wide[1] * across],
                patch("feeler", [(0, spots[a]), (1, spots[a]), (1, spots[b]), (0, spots[b])]), outward=(0, 1, 0), island="feeler", mirrored=True)


def add_single(mesh, island, points, spots, side):
    mesh.add([place(*flipped(p, side)) for p in points], patch(island, spots), outward=(0, 1, 0), island=island, mirrored=True)


def add_jaws(mesh):
    """The outermost pair of mouthparts, folded forwards under the head."""
    for _, side in SIDES:
        rows = [[(0.006, 0.098, 0.200), (0.034, 0.098, 0.200), (0.020, 0.066, 0.200)], [(0.006, 0.112, 0.105), (0.030, 0.114, 0.105), (0.018, 0.088, 0.108)]]
        rows = [[place(*flipped(p, side)) for p in row] for row in rows]
        tip = place(*flipped((0.014, 0.118, 0.062), side))
        for k, m in ((1, 2), (2, 0)):
            mesh.add([rows[0][k], rows[0][m], rows[1][m], rows[1][k]], patch("jaw", [(0, 1), (1, 1), (1, 0.4), (0, 0.4)]), outward=((1 if k == 1 else -1) * side, -0.8, 0), island="jaw", mirrored=True)
            mesh.add([rows[1][k], rows[1][m], tip], patch("jaw", [(0, 0.4), (1, 0.4), (0.5, 0)]), outward=((1 if k == 1 else -1) * side, -0.8, 0), island="jaw", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Tail: six rings, three on each bone, and the fan. For each border between two rings where it lies, half its width and
# the height of its back.

RINGS = np.array([(0.487, 0.103, 0.222), (0.547, 0.108, 0.219), (0.604, 0.109, 0.209), (0.660, 0.106, 0.195), (0.715, 0.101, 0.178), (0.768, 0.094, 0.159), (0.824, 0.083, 0.139)])
OVERLAP, TUCKED = 0.020, 0.93
RING_CORNER, RING_STEP, UNDER_CORNER = (108, 3), 15.8, (108, 50)
PLATE = 0.128               # how far the side plates hang below the back
FEMALE_TAIL = 1.13          # her rings are broader, to shelter the eggs


def ring_points(i, front):
    """Half a ring: middle of the back, shoulder, side, and the lower edge from which the rounded side plates are cut."""
    z, w, top = RINGS[i]
    if front:
        z, w, top = z - OVERLAP, w * TUCKED, top - 0.007
    low = top - PLATE * (0.95 if front else 1) * (1 if i < 5 else 0.93)
    return np.array([(0, top, z), (0.62 * w, top - 0.017, z), (w, top - 0.064, z), (1.03 * w, low, z)])


def tail_uv(ring, t, s):
    return RING_CORNER[0] + ring * RING_STEP + t * 13.4, RING_CORNER[1] + s * DENSITY


def add_ring(mesh, first, last, points=(0, 1, 2, 3), far=False, broad=1.0):
    front, back = ring_points(first, True), ring_points(last, False)
    for k, m in zip(points, points[1:]):
        # the picture runs evenly round the ring, so that the borders between its stripes stay level
        s = 0.5 * (arcs(front) + arcs(back))
        attrs = [(first, 0, s[k]), (last - 1, 1, s[k]), (last - 1, 1, s[m]), (first, 0, s[m])]
        middle = (front.mean(axis=0) + back.mean(axis=0)) / 2 * (0, 1, 1)
        add_pair(mesh, "tail", [p * (broad, 1, 1) for p in (front[k], back[k], back[m], front[m])], [tail_uv(*a) for a in attrs], attrs, inside=middle, far=far)


def add_under(mesh, first, last, broad=1.0):
    ends = [RINGS[first], RINGS[last]]
    points = [(0, ends[0][2] - 0.105, ends[0][0] - 0.01), (0, ends[1][2] - 0.095, ends[1][0]), (0.93 * ends[1][1], ends[1][2] - 0.085, ends[1][0]), (0.90 * ends[0][1], ends[0][2] - 0.09, ends[0][0] - 0.01)]
    add_pair(mesh, "under", [np.array(p) * (broad, 1, 1) for p in points], [(UNDER_CORNER[0] + (z - 0.47) * DENSITY, UNDER_CORNER[1] + x * DENSITY) for x, _, z in points], [(z, x) for x, _, z in points], outward=(0, -1, 0))


# Plates of the fan, each from its root to its end: corner on the texture, corners of the plate in space, and their
# places in the plane of the plate (along it, across it). The outer ones are bent along the middle.
FAN = {"telson": ((205, 3), [(0, 0.134, 0.808), (0.043, 0.124, 0.808), (0.047, 0.052, 0.982), (0, 0.060, 0.982)]),
       "inner": ((216.5, 3), [(0.018, 0.112, 0.818), (0.052, 0.110, 0.808), (0.120, 0.040, 0.972), (0.046, 0.044, 1.008)]),
       "outer": ((234.5, 3), [(0.040, 0.106, 0.815), (0.078, 0.100, 0.800), (0.182, 0.026, 0.928), (0.104, 0.032, 0.994)])}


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
LEGS = {1: ((0.066, 0.088, 0.315), (0.176, 0.158, 0.232), (0.268, 0, 0.140)),
        2: ((0.072, 0.088, 0.365), (0.198, 0.166, 0.322), (0.306, 0, 0.262)),
        3: ((0.072, 0.088, 0.415), (0.196, 0.166, 0.428), (0.300, 0, 0.440)),
        4: ((0.062, 0.090, 0.460), (0.166, 0.158, 0.536), (0.244, 0, 0.625))}
LEG_CORNERS = {1: ((3, 111), (40, 111)), 2: ((3, 120), (40, 120)), 3: ((92, 111), (129, 111)), 4: ((92, 120), (129, 120))}
LEG_BREADTH = 7
UPPER_SPOTS, LOWER_SPOTS = (0.0, 0.165), (0.0, 0.105, 0.215)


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
    upper = [wedge(leg.hip, a, up, 0.019, 0.017), wedge(leg.knee + 0.004 * s * a, a, up, 0.0175, 0.0155)]
    middle = leg.knee + 0.50 * leg.shin * b + 0.012 * s * bow
    lower = [wedge(leg.knee - 0.006 * s * b, unit(a + 1.4 * b), bow, 0.018, 0.016), wedge(middle, b, bow, 0.0145, 0.0125)]
    thigh, shin = model.bone(leg.name, "body", leg.hip), model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    corners, own = LEG_CORNERS[leg.number], leg.side > 0
    islands = f"upper_{leg.number}", f"lower_{leg.number}"
    add_tube(thigh, islands[0], upper, UPPER_SPOTS, corners[0], LEG_BREADTH, own)
    tip = np.repeat([leg.foot], 3, axis=0)
    add_tube(shin, islands[1], lower + [tip], LOWER_SPOTS, corners[1], LEG_BREADTH, own)
    if leg.number < 3:  # the second finger of the tiny pincers
        ahead = unit(np.cross(leg.hinge, b) * 0.4 + np.array([0, 0, -1.0]))
        root = leg.foot - 0.050 * s * b
        points = [root, root + 0.034 * s * b + 0.016 * s * ahead, root + 0.016 * s * b]
        shin.add(points, [(corners[1][0] + DENSITY * t, corners[1][1] + 4) for t in (0.165, 0.213, 0.185)], outward=(leg.side, 0.6, 0), island=islands[1], mirrored=True)
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()
    add_tube(thigh, islands[0], upper, UPPER_SPOTS, corners[0], LEG_BREADTH, False, far=True)
    add_tube(shin, islands[1], [lower[0], tip], (0.0, 0.215), corners[1], LEG_BREADTH, False, far=True)


# A claw: the arm with its wrist, the hand with its fixed finger, which lies outside, and the movable finger inside.
SHOULDER, ELBOW, WRIST = (0.074, 0.104, 0.262), (0.158, 0.112, 0.118), (0.180, 0.062, 0.030)
HAND_ALONG, HAND_INNER = unit((-0.13, -0.095, -1)), (-1, 0.22, 0)
ARM_CORNER, ARM_BREADTH, ARM_SPOTS = (176, 98), 24, (0.0, 0.135, 0.185, 0.245, 0.285)
HAND_CORNERS = {"hand_up": (5, 94), "hand_down": (88, 94)}
#        along, inner and outer edge, half thickness
PALM = [(-0.012, 0.028, -0.028, 0.026), (0.050, 0.064, -0.058, 0.040), (0.165, 0.071, -0.076, 0.037)]
FIXED = [(0.155, 0.006, -0.076, 0.034), (0.262, -0.014, -0.066, 0.025)]
FIXED_TIP = (0.362, -0.016)
MOVING = [(0.148, 0.071, 0.014, 0.030), (0.252, 0.063, 0.012, 0.023)]
MOVING_TIP = (0.348, 0.008)
FINGER_PIVOT = (0.158, 0.045)
FEMALE_HAND, MALE_HAND = 0.89, 1.12     # the hand as drawn above is 37 % of the body, between the two


class Claw:
    def __init__(self, side, hand=1.0):
        self.side = side
        self.shoulder, self.elbow, self.wrist = (place(*p) for p in (SHOULDER, ELBOW, WRIST))
        self.size = LENGTH * hand * (1.0 if side > 0 else 0.93)  # one is always a little stronger
        self.along = HAND_ALONG
        self.inner = unit(np.array(HAND_INNER) - HAND_ALONG * np.dot(HAND_INNER, HAND_ALONG))
        self.over = np.cross(self.inner, self.along)
        self.over = self.over if self.over[1] > 0 else -self.over
        self.name = f"claw_{'right' if side > 0 else 'left'}"

    def at(self, a, b, c):
        """A point of the hand: along it, towards the animal's middle, and up."""
        return flipped(self.wrist + self.size * (a * self.along + b * self.inner + c * self.over), self.side)

    def axes(self):
        """Along the hand and towards the movable finger, in the space of the model."""
        return flipped(self.along, self.side), flipped(self.inner, self.side)

    def reach(self):
        return flipped(self.wrist - self.shoulder, self.side)


def add_claw(model, claw):
    own, side, s = claw.side > 0, claw.side, claw.size
    arm = model.bone(claw.name, "body", flipped(claw.shoulder, side))
    hand = model.bone(f"{claw.name}_hand", claw.name, flipped(claw.wrist, side))
    finger = model.bone(f"{claw.name}_finger", f"{claw.name}_hand", claw.at(*FINGER_PIVOT, 0))
    a, b = unit(claw.elbow - claw.shoulder), unit(claw.wrist - claw.elbow)
    up = np.array([0, 1.0, 0])
    rings = [section(claw.shoulder, a, up, 0.026 * s, 0.020 * s), section(claw.elbow - 0.020 * s * a, a, up, 0.043 * s, 0.029 * s),
             section(claw.elbow + 0.018 * s * unit(a + b), unit(a + b), up, 0.034 * s, 0.034 * s), section(claw.elbow + 0.062 * s * b, b, up, 0.042 * s, 0.043 * s),
             section(claw.wrist + 0.006 * s * b, b, up, 0.026 * s, 0.027 * s)]
    rings = [np.array([flipped(p, side) for p in r]) for r in rings]
    add_tube(arm, "arm", rings, ARM_SPOTS, ARM_CORNER, ARM_BREADTH, own)
    add_tube(model.far.setdefault(claw.name, Mesh()), "arm", [rings[0], rings[3], rings[4]], (0.0, 0.245, 0.285), ARM_CORNER, ARM_BREADTH, False, far=True)
    far_hand, far_finger = (model.far.setdefault(f"{claw.name}_{part}", Mesh()) for part in ("hand", "finger"))
    add_hand(Claw(side, FEMALE_HAND), hand, finger, far_hand, far_finger)
    add_hand(Claw(side, MALE_HAND), *(model.male.setdefault(f"{claw.name}_{part}", Mesh()) for part in ("hand", "finger")))


def add_hand(claw, hand, finger, far_hand=None, far_finger=None):
    own, side = claw.side > 0, claw.side

    def hexagon(at, inner, outer, thick):
        mid, half = (inner + outer) / 2, (inner - outer) / 2
        return [(at, inner, 0), (at, mid + 0.45 * half, thick), (at, mid - 0.45 * half, thick), (at, outer, 0), (at, mid - 0.45 * half, -thick), (at, mid + 0.45 * half, -thick)]

    def diamond(at, inner, outer, thick, lean=0.5):
        middle = outer + lean * (inner - outer)
        return [(at, inner, 0), (at, middle, thick), (at, outer, 0), (at, middle, -thick)]

    def show(points):
        island = "hand_up" if np.mean(points, axis=0)[2] > 0 else "hand_down"
        x, y = HAND_CORNERS[island]
        return [claw.at(*p) for p in points], [(x + p[0] * DENSITY, y - p[1] * DENSITY) for p in points], island

    def skin(mesh, rows, moving=False, far=False):
        for r0, r1 in zip(rows, rows[1:]):
            middle = claw.at(*((np.mean(r0, axis=0) + np.mean(r1, axis=0)) / 2))
            for i in range(len(r0)):
                j = (i + 1) % len(r0)
                points = [r0[i], r1[i], r1[j], r0[j]]
                space, uvs, island = show(points)
                uvs = [(u, v - 2.5 * moving) for u, v in uvs]  # room between the fingers
                mesh.add(space, uvs, inside=middle, island=island, attrs=[(p[0], p[1], float(moving)) for p in points], mirrored=far or not own)

    palm = [hexagon(*p) for p in PALM]
    skin(hand, palm)
    for half in ((0, 1, 2, 3), (3, 4, 5, 0)):  # the end of the palm between the fingers
        space, uvs, island = show([palm[-1][i] for i in half])
        _, uvs, island = show([(a, b, abs(c)) for a, b, c in (palm[-1][i] for i in half)])  # both dark
        hand.add(space, [(u - 9, v) for u, v in uvs], outward=flipped(claw.along, side), island=island, mirrored=True)
    skin(hand, [diamond(*p) for p in FIXED] + [[(*FIXED_TIP, 0)] * 4])
    skin(finger, [diamond(*p) for p in MOVING] + [[(*MOVING_TIP, 0)] * 4], moving=True)

    if far_hand is None:
        return
    skin(far_hand, [diamond(*p) for p in (PALM[0], (0.110, 0.070, -0.071, 0.044))] + [diamond(0.175, 0.040, -0.074, 0.036), [(*FIXED_TIP, 0)] * 4], far=True)
    for thick in (0.034, -0.034):
        space, uvs, island = show([(0.10, 0.071, 0), (0.252, 0.063, 0), (*MOVING_TIP, 0), (0.15, 0.014, thick)])
        far_finger.add(space, [(u, v - 2.5 * (i in (1, 2))) for i, (u, v) in enumerate(uvs)], outward=flipped(claw.over * np.sign(thick), side), island=island, mirrored=True)


BODY = place(0, 0.155, 0.36)     # what the body turns about
HINGES = {"tail_1": (0, 0.200, 0.490), "tail_2": (0, 0.173, 0.655), "tail_fan": (0, 0.122, 0.815)}


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", BODY)
    add_shell(body)
    add_jaws(body)
    model.far["body"] = Mesh()
    add_shell(model.far["body"], (0, 2, 4, 5), (0, 1, 2, 4), far=True)
    for bone, parent, first, last in (("tail_1", "body", 0, 3), ("tail_2", "tail_1", 3, 6)):
        mesh, far = model.bone(bone, parent, place(*HINGES[bone])), model.far.setdefault(bone, Mesh())
        for skin, broad in ((mesh, FEMALE_TAIL), (model.male.setdefault(bone, Mesh()), 1.0)):
            for i in range(first, last):
                add_ring(skin, i, i + 1, broad=broad)
            add_under(skin, first, last, broad)
        add_ring(far, first, last, (0, 1, 3), far=True, broad=FEMALE_TAIL)
    add_fan(model.bone("tail_fan", "tail_2", place(*HINGES["tail_fan"])))
    add_fan(model.far.setdefault("tail_fan", Mesh()), far=True)
    for name, side in SIDES:
        add_eye(model.bone(f"eye_{name}", "body", place(*flipped(EYE_ROOT, side))), side)
        add_eye(model.far.setdefault(f"eye_{name}", Mesh()), side, far=True)
        add_feelers(model, side)
    for _, side in SIDES:
        add_claw(model, Claw(side))
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side))
    return model


# ---------------------------------------------------------------------------------------------
# Painting.

BROWN = [(45, 33, 24), (68, 49, 32), (92, 66, 40), (118, 87, 52), (148, 116, 72)]
STOPS = [0.05, 0.30, 0.52, 0.76, 0.98]
BEIGE, RUST, SCARLET, CREAM = (170, 148, 102), (142, 76, 44), (204, 52, 30), (196, 172, 118)


def line(x, y, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, y, points)[0])


def grain_of(x, y, seed, scale=1.0):
    return cell_random(np.floor(x * DENSITY * scale), np.floor(y * DENSITY * scale), seed)


GROOVE = [(SHELL[3][k][2] - 0.007, arcs(SHELL[2])[k]) for k in range(4)]


def paint_shell(m):
    """Dark brown, olive on the sides and beige below; the groove across, pale ridges behind the eyes, fine granules."""
    z, s, y = m[..., 0], m[..., 1], m[..., 2]
    cloud = 0.6 * noise(z * 16 + 3, s * 16, 5) + 0.4 * noise(z * 40, s * 40 + 7, 6)
    tone = 0.44 + 0.75 * (cloud - 0.5)
    tone += 0.10 * step(0.05, 0.0, s) + 0.10 * step(0.09, 0.16, s)
    colour = ramp(tone, STOPS, BROWN)
    colour = mix(colour, colour * (0.97, 1.03, 0.90), step(0.05, 0.16, s))  # more olive down the side
    # dark clouds on the back before and behind the groove
    colour = mix(colour, BROWN[0], 0.35 * step(0.075, 0.02, np.hypot((z - 0.25) * 0.8, s - 0.02)))
    colour = mix(colour, BROWN[0], 0.30 * step(0.05, 0.02, np.abs(s - 0.055)) * step(0.33, 0.37, z) * step(0.49, 0.44, z) * noise(z * 30, s * 30, 8))
    # the lower edge of the shell, then the pale breast between the legs with its plates
    pale = step(0.140, 0.088, y + 0.018 * (noise(z * 30, s * 30, 9) - 0.5))
    colour = mix(colour, mix(np.full((*z.shape, 3), BEIGE), (142, 116, 76), noise(z * 22, s * 22, 10)), 0.85 * pale)
    lower = np.interp(z, SHELL[:, 3, 2], [arcs(r)[3] for r in SHELL])
    colour = mix(colour, (92, 68, 42), 0.7 * step(0.008, 0.003, np.abs(s - lower)))
    for at in (0.265, 0.315, 0.365, 0.415, 0.46):
        colour = mix(colour, (112, 88, 56), 0.6 * (s > lower) * step(0.008, 0.003, np.abs(z - at)))
    # groove, with a pale brim behind it
    wobble = 0.006 * (noise(z * 40, s * 40, 11) - 0.5)
    colour = mix(colour, (30, 23, 17), 0.80 * line(z + wobble, s, GROOVE, 0.0125))
    colour = mix(colour, BROWN[4], 0.55 * line(z + wobble, s, [(a + 0.013, b) for a, b in GROOVE], 0.008))
    # the seam along the back, and the two lines beside it behind the groove
    colour = mix(colour, (34, 26, 19), 0.45 * (z > 0.32) * step(0.005, 0.002, s))
    colour = mix(colour, (40, 31, 22), 0.40 * line(z, s, [(0.325, 0.034), (0.36, 0.019), (0.43, 0.019), (0.485, 0.032)], 0.007))
    # two ridges behind each eye, the first long, the second a blunt knob
    colour = mix(colour, (168, 134, 82), 0.80 * line(z, s, [(0.112, 0.034), (0.150, 0.041)], 0.008))
    colour = mix(colour, (36, 28, 20), 0.55 * line(z, s, [(0.114, 0.043), (0.154, 0.050)], 0.007))
    colour = mix(colour, (160, 128, 80), 0.70 * line(z, s, [(0.180, 0.048), (0.196, 0.050)], 0.008))
    # rostrum: raised pale edges and a low keel in the middle
    edge = np.interp(z, (0, 0.038, 0.100), (0.0, 0.021, 0.036))
    ahead = step(0.120, 0.100, z)
    colour = mix(colour, (152, 120, 74), 0.70 * ahead * step(0.0085, 0.004, np.abs(s - edge)))
    colour = mix(colour, (52, 41, 29), 0.55 * ahead * step(0.004, 0.007, s) * step(edge - 0.007, edge - 0.011, s))
    # the cheek below the eye
    colour = mix(colour, (156, 134, 90), 0.55 * step(0.135, 0.108, z) * step(0.050, 0.066, s))
    # hind edge
    colour = mix(colour, (146, 116, 72), 0.6 * (z > 0.45) * step(0.011, 0.005, np.interp(s, arcs(SHELL[5]), SHELL[5][:, 2]) - z))
    # granules, coarser on the sides
    grain, coarse = grain_of(z, s, 13), grain_of(z, s, 14)
    side = step(0.06, 0.13, s) * step(0.10, 0.13, y)
    return colour + ((grain > 0.86) * (9 + 9 * side) - (coarse < 0.14) * (5 + 5 * side))[..., None]


def paint_face(m):
    """Between the feelers: pale joints of their roots, dark gaps."""
    x, y = m[..., 0], m[..., 1]
    colour = mix(np.full((*x.shape, 3), (140, 116, 74)), (102, 78, 48), noise(x * 60, y * 60, 21))
    colour = mix(colour, (40, 31, 22), 0.8 * step(0.176, 0.188, y))
    colour = mix(colour, (44, 34, 24), 0.75 * line(x, y, [(0.0, 0.11), (0.0, 0.18)], 0.008))
    return mix(colour, (52, 40, 28), 0.7 * line(x, y, [(0.0, 0.138), (0.03, 0.132), (0.055, 0.142)], 0.007))


def paint_keel(m):
    return mix(np.full((*m.shape[:-1], 3), (112, 90, 56)), (74, 57, 38), step(0.004, 0.02, m[..., 1]))


def plate_edge(ring, t):
    """How far down the rounded side plate reaches: blunt, its lowest point behind the middle."""
    deep = np.array([0.128, 0.160, 0.164, 0.163, 0.160, 0.153])[ring]
    x = np.clip(np.where(t < 0.62, (0.62 - t) / 0.62, (t - 0.62) / 0.40), 0, 1)
    return deep - 0.060 * (1 - np.sqrt(np.clip(1 - x ** 2.4, 0, 1)))


def paint_tail(m):
    """Each ring smooth and dark in front where the one before slides over it, with a pale hind edge; plates with a brim."""
    ring, t, s = np.rint(m[..., 0]).astype(int), m[..., 1], m[..., 2]
    along = ring + t
    cloud = 0.6 * noise(along * 1.7, s * 18, 31) + 0.4 * noise(along * 4, s * 45, 32)
    colour = ramp(0.45 + 0.75 * (cloud - 0.5) + 0.08 * step(0.03, 0.0, s), STOPS, BROWN)
    colour = mix(colour, colour * (0.97, 1.02, 0.90), step(0.05, 0.11, s))
    colour = mix(colour, BROWN[0], 0.42 * step(0.030, 0.012, np.hypot((t - 0.55) * 0.05, s - 0.052)))  # a pair of dark clouds on each
    colour = mix(colour, (36, 28, 20), 0.62 * step(0.42, 0.14, t))
    colour = mix(colour, (146, 114, 72), 0.42 * step(0.86, 0.93, t))
    # where the side plate begins
    colour = mix(colour, (42, 32, 22), 0.45 * step(0.007, 0.003, np.abs(s - 0.105)) * (t > 0.25))
    brim = plate_edge(ring, t) - s
    colour = mix(colour, RUST, 0.45 * step(0.105, 0.15, s))
    colour = mix(colour, (178, 142, 92), 0.70 * step(0.013, 0.006, brim) * (s > 0.10))
    grain = grain_of(along * 0.07, s, 33)
    return colour + ((grain > 0.88) * 9.0 - (grain < 0.12) * 6.0)[..., None], brim > 0


def paint_under(m):
    """Olive-beige skin with a bar for each ring, and the small swimming legs in two rows."""
    z, x = m[..., 0], m[..., 1]
    colour = mix(np.full((*z.shape, 3), (158, 136, 92)), (128, 104, 68), noise(z * 30, x * 30, 41))
    for at in RINGS[:, 0]:
        colour = mix(colour, (96, 74, 46), 0.65 * step(0.009, 0.003, np.abs(z - at)))
    legs = np.min([segment_distance_(z, x, at + 0.022) for at in RINGS[1:5, 0]], axis=0)
    return mix(colour, (176, 142, 92), 0.6 * step(0.010, 0.006, legs))


def segment_distance_(z, x, at):
    return paintkit.segment_distance(z, x, (at, 0.066), (at + 0.026, 0.030))[0]


def paint_fan(name):
    def painter(m):
        t, w = m[..., 0], m[..., 1]
        far = w if name == "telson" else np.abs(2 * w - 1)  # the middle plate is painted by halves
        seed = {"telson": 51, "inner": 53, "outer": 55}[name]
        colour = ramp(0.44 + 0.8 * (noise(t * 6, w * 5, seed) - 0.5), STOPS, BROWN)
        ridge = step(0.20, 0.05, far)
        if name != "telson":
            colour = mix(colour, (130, 98, 60), 0.45 * ridge * step(0.95, 0.7, t))
        rounding = np.clip((t - 0.62) / 0.38, 0, 1)
        limit = np.sqrt(np.clip(1 - rounding ** 2.6, 0, 1)) * np.interp(t, (0, 0.25), (0.86, 1.0))
        inside = limit - far
        rays = 0.5 + 0.5 * np.sin(w * (22 if name == "telson" else 34))
        colour = mix(colour, (150, 112, 68), 0.28 * step(0.62, 0.95, t) * rays)       # soft hem of bristles
        colour = mix(colour, (164, 128, 82), 0.60 * step(0.16, 0.06, np.minimum(inside, 1.1 * (1 - t) + 0.02)))
        if name != "inner":  # the seam across
            colour = mix(colour, (34, 26, 19), 0.65 * step(0.045, 0.015, np.abs(t - 0.64 + 0.04 * far)))
        colour = mix(colour, (40, 30, 21), 0.5 * step(0.20, 0.05, t))
        grain = cell_random(np.floor(t * 34), np.floor(w * 14), seed + 1)
        return colour + ((grain > 0.86) * 8.0)[..., None], inside > 0
    return painter


def paint_leg(length, upper, seed):
    """Olive-beige at the body, brown further out, rust-red towards the claw, pale at the joints."""
    def painter(m):
        s, q = m[..., 0], m[..., 1]
        way = s / length
        run = 0.5 * way if upper else 0.5 + 0.5 * way
        colour = ramp(run + 0.10 * (noise(s * 60, q * 3, seed) - 0.5), [0.0, 0.3, 0.6, 0.85, 1.0], [(138, 116, 72), (118, 92, 54), (108, 76, 46), (134, 74, 44), (160, 80, 48)])
        colour = mix(colour, colour * 0.72, 0.75 * step(0.35, 0.0, q) * step(1.0, 0.7, run))
        colour = mix(colour, (168, 140, 92), 0.45 * step(0.6, 1.0, q))
        for at in ((0.0, 1.0) if upper else (0.0, 0.40, 0.76)):
            colour = mix(colour, (184, 146, 92), 0.55 * step(0.060, 0.02, np.abs(way - at)))
            colour = mix(colour, (66, 46, 30), 0.45 * step(0.035, 0.01, np.abs(way - at - 0.07)))
        return colour
    return painter


def paint_arm(m):
    """Pale inside at the root, then brown with dark pits like the hand; orange at the last joint."""
    s, q = m[..., 0], m[..., 1]
    colour = ramp(0.46 + 0.8 * (noise(s * 26, q * 3, 71) - 0.5), STOPS, BROWN)
    colour = mix(colour, (152, 112, 68), 0.75 * step(0.06, 0.0, s))
    colour = mix(colour, (150, 88, 52), 0.75 * step(0.50, 0.85, q))
    pits = cell_random(np.floor(s * DENSITY / 2), np.floor(q * ARM_BREADTH / 2), 72)
    colour = mix(colour, (42, 30, 22), 0.32 * (pits > 0.80) * (s > 0.05))
    colour = mix(colour, (168, 134, 88), 0.55 * step(0.009, 0.003, np.abs(s - 0.152)))
    colour = mix(colour, (36, 27, 20), 0.65 * step(0.010, 0.004, np.abs(s - 0.165)))
    return mix(colour, (208, 112, 40), 0.8 * step(0.018, 0.010, np.hypot(s - 0.268, 0.12 * (q - 0.3))))


def paint_hand(m, above):
    """Above brown to olive, rough with pale grains and dark pits; below brownish red. A scarlet spot where the finger
    is hinged; the fixed finger has a notch between two knobs of its cutting edge."""
    a, b, moving = m[..., 0], m[..., 1], m[..., 2] > 0.5
    cloud = 0.6 * noise(a * 20, b * 20, 81 if above else 82) + 0.4 * noise(a * 48, b * 48, 83)
    if above:
        colour = ramp(0.44 + 0.6 * (cloud - 0.5), STOPS, BROWN)
        colour = mix(colour, colour * (1.08, 0.92, 0.84), step(0.12, 0.30, a))
    else:
        colour = ramp(cloud, [0.2, 0.5, 0.8], [(128, 62, 38), (152, 78, 46), (172, 102, 62)])
        colour = mix(colour, (184, 132, 84), 0.45 * step(0.05, 0.02, np.hypot(a - 0.09, b)))
    edge_in, edge_out = np.interp(a, [p[0] for p in PALM], [p[1] for p in PALM]), np.interp(a, (-0.012, 0.05, 0.165, 0.262, 0.362), (-0.028, -0.058, -0.076, -0.066, -0.016))
    rim = np.where(moving, 1.0, b - edge_out)
    colour = mix(colour, (140, 104, 64) if above else (118, 62, 40), 0.50 * step(0.012, 0.004, rim))
    colour = mix(colour, (148, 110, 66) if above else (118, 62, 40), 0.45 * step(0.012, 0.004, edge_in - b) * (a < 0.15))
    pits, knobs = cell_random(np.floor(a * DENSITY / 2), np.floor(b * DENSITY / 2 + 0.5 * (np.floor(a * DENSITY / 2) % 2)), 84), grain_of(a, b, 85)
    if above:
        colour = mix(colour, (44, 32, 23), 0.30 * (pits > 0.78) * step(0.0, 0.03, a))
    colour = colour + ((knobs > 0.82) * (14.0 if above else 8.0))[..., None]
    # cutting edges, and the knobs on the fixed finger with the notch between
    cut = np.where(moving, np.interp(a, (0.148, 0.252, 0.348), (0.014, 0.012, 0.008)), np.interp(a, (0.155, 0.262, 0.362), (0.006, -0.014, -0.016)))
    near = np.abs(b - cut)
    beyond = a > 0.172
    colour = mix(colour, (176, 116, 68), 0.55 * beyond * step(0.012, 0.004, near))
    if above:
        for at in (0.196, 0.250):
            colour = mix(colour, (222, 150, 70), 0.85 * ~moving * step(0.012, 0.006, np.hypot(a - at, b - cut + 0.004)))
        colour = mix(colour, (44, 26, 20), 0.75 * ~moving * step(0.016, 0.009, np.hypot(a - 0.223, b - cut)))
    # tips
    colour = mix(colour, (178, 92, 50), 0.55 * step(0.325, 0.36, a))
    spot = np.hypot(a - 0.158, b - 0.030)
    colour = mix(colour, SCARLET, (0.95 if above else 0.45) * step(0.017, 0.010, spot))
    return mix(colour, (182, 122, 72), 0.6 * step(0.006, -0.004, a))


PAINTERS = {"shell": paint_shell, "face": paint_face, "keel": paint_keel, "tail": paint_tail, "under": paint_under, "arm": paint_arm,
            "hand_up": lambda m: paint_hand(m, True), "hand_down": lambda m: paint_hand(m, False),
            **{name: paint_fan(name) for name in FAN},
            **{f"upper_{n}": paint_leg(0.165, True, 90 + n) for n in LEGS}, **{f"lower_{n}": paint_leg(0.215, False, 95 + n) for n in LEGS}}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"eye": ([0, 0.35, 0.62, 0.75, 1], [(46, 42, 44), (30, 27, 29), (34, 29, 27), (120, 92, 56), (134, 104, 64)]),
             "feeler": ([0, 0.12, 0.18, 0.24, 1], [(150, 122, 76), (128, 92, 54), (92, 60, 38), (104, 62, 40), (136, 86, 54)]),
             "scale": ([0, 0.3, 1], [(176, 148, 96), (134, 106, 66), (110, 84, 52)]),
             "thread": ([0, 1], [(112, 82, 50), (150, 104, 64)]),
             "jaw": ([0, 0.38, 0.42, 1], [(178, 110, 62), (152, 118, 72), (92, 66, 42), (160, 132, 84)])}
    for name, (stops, colours) in fills.items():
        x, y, w, h = PATCHES[name]
        rows = ramp(np.linspace(0, 1, h), stops, colours)
        if name == "feeler":  # the many short joints of the whip
            rows[12:] *= np.where(np.arange(h - 12) % 3 == 0, 0.84, 1.04)[:, None]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = rows[:, None], True
    x, y, _, _ = PATCHES["eye"]
    colour[y + 2, x + 4:x + 6] = (122, 122, 128)  # a glint, so that the eye does not look like a hole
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
CRAWL_TIME, CRAWL_SPEED = 0.64, 0.6     # seconds for a step, lengths per second
DART_TIME, DART_SPEED = 0.40, 1.0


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
        pose = Pose()
        pose.shift = np.array([0.006 * sine(phase), 0.075 + 0.008 * sine(phase, 1, 90), 0.004 * sine(phase, 1, 40)])
        pose.turn = tilt(2 + 1.5 * sine(phase, 1, 30), 1.2 * sine(phase, 1, 120))
        for name, side in SIDES:
            for number in LEGS:
                lag = 80 * number + 140 * (side > 0)
                pose.feet[f"leg_{name}_{number}"] = (side * (-0.030 + 0.010 * sine(phase, 1, lag)), 0.024 + 0.018 * sine(phase, 1, lag + 60), 0.024 * sine(phase, 1, lag))
            wave = sine(phase, 1, 70 * side)
            pose.arms[side] = nudge(side, 3 + 2 * wave, 4 + 2 * wave, 2 * wave, -3 + 3 * wave, 5 + 4 * wave)
            pose.feelers[side] = feel(side, 14 * sine(phase, 1, 60 * side), 6 * sine(phase, 2, 90 * side), 12 * sine(phase, 1, 60 * side + 50))
        pose.tail = (2 + 1.5 * sine(phase), 3 + 2.5 * sine(phase, 1, 40), 4 + 3 * sine(phase, 1, 80)), 1.0 * sine(phase, 1, 20)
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
        pose.shift = np.array([0, 0.120 + 0.008 * sine(phase, 1, 60), 0])
        pose.turn = tilt(3 + 1.5 * sine(phase), 1.0 * sine(phase, 1, 90))
        for name, side in SIDES:
            for number in LEGS:
                lag = -108 * number + 180 * (side > 0)
                pose.feet[f"leg_{name}_{number}"] = (-side * 0.050, 0.066 + 0.022 * sine(phase, 1, lag + 90), 0.050 * sine(phase, 1, lag))
            pose.arms[side] = nudge(side, -4 + 1.5 * sine(phase, 1, 90 * side), 5, 0, 2 + 2 * sine(phase, 1, 60), 3)
            pose.feelers[side] = feel(side, 10 + 8 * sine(phase, 1, 90 * side), 4 * sine(phase, 1, 50), 8 * sine(phase, 1, 90 * side + 60))
        pose.tail = (10 + 2 * sine(phase, 1, 20), 13 + 3 * sine(phase, 1, 60), 11 + 4 * sine(phase, 1, 100)), 0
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
        pose.shift = np.array([0, 0.110 + 0.016 * first, 0])
        pose.turn = tilt(-3 + 9 * second)
        for name, side in SIDES:
            for number in LEGS:
                hip, _, foot = LEGS[number]
                spread, ahead = 0.050 + 0.012 * number, 0.300 - 0.006 * number
                goal = np.array([hip[0] + spread - 0.012 * first, 0.125 - 0.012 * number + 0.020 * second, hip[2] - ahead])
                pose.feet[f"leg_{name}_{number}"] = flipped(goal - foot, side)
            first_, second_ = aim(claws[side], (0.10, -0.10 - 0.03 * second, -1), (-0.10, -0.03 + 0.05 * second, -1), (-1, 0.15, 0))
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
    crayfish = build()
    print(f"{len(crayfish.faces())} faces, {crayfish.far_faces()} from afar, of a male {sum(len(crayfish.male.get(n, crayfish.far.get(n, b.mesh)).faces) for n, b in crayfish.bones.items())}")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", crayfish.json(bounds=(0.4, 0.3, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    picture = layout_picture(crayfish) if args.layout else paint(crayfish)
    for look in ("", "_male"):  # no source tells of different colours, but the game looks for a texture of each sex
        paintkit.save(ASSETS / f"textures/entity/{NAME}{look}.png", *picture)
    check_layout(crayfish)
