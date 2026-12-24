"""Giant isopod (Bathynomus giganteus): model, texture and animations.

    python tools/species/giant_isopod.py            writes the three asset files
    python tools/species/giant_isopod.py --layout   writes a texture that shows the layout instead

An adult of 28 cm from the head to the spines of the tail at real size, 16 units to the block, so 4.48 units. It stands on
the ground, y = 0.

All measures below are shares of that length: x to the side, y up, and z from the front of the head backwards; `place`
turns them into units of the model. The back is made of seven rings of the pereon and five of the pleon. Each begins a
little below the end of the ring before it, so that the steps between them are real. Side plates hang down from the
pereon and hide the roots of the legs: from the second ring on they are pieces of their own, the coxae. Rings are hinged just
under the back, which therefore stays closed when the animal curls; the plates then slide over each other.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "giant_isopod"
WIDTH, HEIGHT = 256, 256
LENGTH = 4.48
DENSITY = 230               # texels to the length of the animal
SIDES = (("left", -1), ("right", 1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, z):
    return LENGTH * np.array([x, y, z - 0.5])


def flipped(p, side):
    return np.asarray(p, float) * (side, 1, 1)


def arcs(points):
    """How far each point lies from the middle of the back, along the skin."""
    points = np.asarray(points, float)
    return np.hypot(points[0, 0], 0) + np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1])))])


# ---------------------------------------------------------------------------------------------
# The rings of the back. For each border between two rings: where it lies, half the width of the back there and its height.

BORDERS = np.array([
    (0.080, 0.124, 0.191), (0.178, 0.151, 0.222), (0.250, 0.168, 0.243), (0.322, 0.177, 0.256), (0.394, 0.181, 0.262), (0.464, 0.180, 0.261),
    (0.530, 0.175, 0.253), (0.592, 0.168, 0.241), (0.627, 0.160, 0.231), (0.661, 0.157, 0.220), (0.695, 0.153, 0.209), (0.729, 0.148, 0.197), (0.765, 0.140, 0.184)])
RINGS = len(BORDERS) - 1
PEREON = 7
# For each ring the lower edge of its plates: height, how far it stands out beyond the back, how far it leans backwards.
PLATES = np.array([(0.084, 0.026, -0.022), (0.072, 0.038, 0.000), (0.064, 0.040, 0.004), (0.060, 0.041, 0.010), (0.060, 0.041, 0.018), (0.063, 0.040, 0.027),
                   (0.069, 0.037, 0.036), (0.083, 0.030, 0.036), (0.086, 0.031, 0.040), (0.089, 0.031, 0.042), (0.093, 0.029, 0.042), (0.099, 0.024, 0.034)])
OVERLAP, TUCK, RISE = 0.013, 0.010, 0.003   # how far a ring begins under the one before, how much lower, and how its end is raised
HINGED = {2: 0.012, 5: 0.007, 7: 0.005}      # rings behind a hinge lie deeper at the sides, so that they stay below when it bends
RING_CORNER = (3, 78)       # the middle of the back runs along this row of the texture
GUTTER = 2.4


def ring_points(i, end):
    """The right half of a ring at its front (0) or its end (1): beside the middle of the back, shoulder, side, lower edge."""
    z, w, top = BORDERS[i + end]
    low, out, lean = PLATES[i]
    at = np.array([(0.34 * w, top, z), (0.735 * w, top - 0.030, z), (w, top - 0.088, z), (w + out, low, z + lean)])
    if end:
        return at + [(0, RISE, 0), (0.7 * RISE, 0.7 * RISE, 0), (RISE, 0, 0.004), (0, 0, 0)]
    if i == 0:  # embraces the head
        return at + [(0, 0, 0), (0, 0, -0.006), (0, 0, -0.022), (0, 0.004, -0.014)]
    deep = TUCK + HINGED.get(i, 0)
    return at - [(0, TUCK, OVERLAP), (0.7 * TUCK, 0.7 * TUCK, OVERLAP), (deep, 0, OVERLAP), (deep, 0, OVERLAP)]


STARTS = RING_CORNER[0] + np.concatenate([[0.0], np.cumsum([(BORDERS[i + 1, 0] - BORDERS[i, 0] + (OVERLAP if i else 0)) * DENSITY + GUTTER for i in range(RINGS)])])


def ring_uv(i, t, s):
    return STARTS[i] + t * (STARTS[i + 1] - STARTS[i] - GUTTER), RING_CORNER[1] + s * DENSITY


def add_ring(mesh, first, last, points=(0, 1, 2, 3), far=False):
    """The skin from the front of one ring to the end of another, unrolled in one piece from plate to plate."""
    front, back = ring_points(first, 0), ring_points(last, 1)
    s = 0.5 * (arcs(front) + arcs(back))
    line = [(k, -1) for k in reversed(points)] + [(k, 1) for k in points]
    for (k, a), (m, b) in zip(line, line[1:]):
        corners = [(first, 0, front, k, a), (last, 1, back, k, a), (last, 1, back, m, b), (first, 0, front, m, b)]
        attrs = [(i, t, side * s[n], float(n == 3)) for i, t, _, n, side in corners]
        mesh.add([place(*flipped(p[n], side)) for _, _, p, n, side in corners], [ring_uv(i, t, v) for i, t, v, _ in attrs], island="back", attrs=attrs,
                 inside=place(0, 0.10, (front[k, 2] + back[k, 2]) / 2), mirrored=far)


def add_lip(mesh, i):
    """The thickness of a ring at its end."""
    points = ring_points(i, 1)
    inner = points - [(0, 0.011, 0.001), (0.007, 0.010, 0.001), (0.011, 0.002, 0.001), (0.010, 0.004, 0.001)]
    line = [(k, -1) for k in (2, 1, 0)] + [(k, 1) for k in (0, 1, 2)]
    for (k, a), (m, b) in zip(line, line[1:]):
        mesh.add([place(*flipped(p[n], side)) for p, n, side in ((points, k, a), (points, m, b), (inner, m, b), (inner, k, a))],
                 patch("lip", [(0, 0), (1, 0), (1, 1), (0, 1)]), outward=(0, 0.2, 1), island="lip", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Tail: the large shield with its row of spines, and the two flat branches of each uropod.

#          z      top    half width, height at the side
SHIELD = [(0.752, 0.176, 0.142, 0.106), (0.835, 0.175, 0.177, 0.100), (0.925, 0.148, 0.172, 0.090), (1.000, 0.098, 0.132, 0.078)]
SHIELD_CORNER = (3, 204)
SPINES, SPINE_PITCH, SPINE_LONG, SPINE_WIDE = 5, 0.0325, 0.027, 0.0170   # on each side of the one in the middle, so eleven
SHIELD_WIDE, SHIELD_FROM, SHIELD_DEEP = 0.177, 0.838, 0.136


def shield_points(row):
    z, top, w, low = SHIELD[row]
    return np.array([(0.40 * w, top, z), (0.78 * w, top - 0.32 * (top - low), z), (w, low, z)])


def add_shield(mesh, rows=(0, 1, 2, 3), points=(0, 1, 2), far=False):
    for r, q in zip(rows, rows[1:]):
        a, b = shield_points(r), shield_points(q)
        sa, sb = arcs(a), arcs(b)
        line = [(k, -1) for k in reversed(points)] + [(k, 1) for k in points]
        for (k, e), (m, f) in zip(line, line[1:]):
            corners = [(a[k], sa[k], e), (b[k], sb[k], e), (b[m], sb[m], f), (a[m], sa[m], f)]
            mesh.add([place(*flipped(p, side)) for p, _, side in corners],
                     [(SHIELD_CORNER[0] + (p[2] - 0.752) * DENSITY, SHIELD_CORNER[1] + side * s * DENSITY) for p, s, side in corners],
                     [0, 1, 0.3], island="shield", attrs=[(p[2], side * p[0]) for p, _, side in corners], mirrored=far)


def shield_edge():
    """The outline of the shield behind its broadest place, from the middle to the side: points and the way along it."""
    angle = np.linspace(0, np.pi / 2, 181)
    x, z = SHIELD_WIDE * np.sin(angle) ** 0.88, SHIELD_FROM + SHIELD_DEEP * np.cos(angle) ** 0.88
    return x, z, np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))])


def shield_height(x, z):
    r = int(np.clip(np.searchsorted([row[0] for row in SHIELD], z) - 1, 0, len(SHIELD) - 2))
    share = (z - SHIELD[r][0]) / (SHIELD[r + 1][0] - SHIELD[r][0])
    points = (1 - share) * shield_points(r) + share * shield_points(r + 1)
    return np.interp(x, points[:, 0], points[:, 1])


def add_spines(mesh):
    """Short, flat and slightly raised, evenly spaced along the hind edge."""
    ex, ez, way = shield_edge()
    for number in range(-SPINES, SPINES + 1):
        at = abs(number) * SPINE_PITCH
        x, z = np.interp(at, way, ex), np.interp(at, way, ez)
        along = unit((np.interp(at + 0.004, way, ex) - x, 0, np.interp(at + 0.004, way, ez) - z))
        out = unit(np.array([-along[2], 0, along[0]]) + (0, 0, 0.35))      # they point more backwards than the edge does
        root, wide = np.array([x, 0, z]) - 0.007 * out, SPINE_WIDE / 2 * along
        points = [root - wide, root + wide, np.array([x, 0, z]) + SPINE_LONG * out]
        for p, up in zip(points, (0.0005, 0.0005, 0)):
            p[1] = shield_height(p[0], p[2]) + up
        points[2][1] = points[0][1] - 0.004
        side = 1 if number >= 0 else -1
        mesh.add([place(*flipped(p, side)) for p in points], patch("spine", [(0, 0), (1, 0), (0.5, 1)]), outward=(0, 1, 0), island="spine", mirrored=True)


# Each from its root to its end: corner on the texture, and the corners of the plate in space.
UROPODS = {"inner": ((66, 157), [(0.090, 0.112, 0.782), (0.142, 0.106, 0.768), (0.212, 0.056, 0.916), (0.112, 0.064, 0.966)]),
           "outer": ((66, 187), [(0.126, 0.104, 0.772), (0.160, 0.100, 0.754), (0.246, 0.054, 0.862), (0.190, 0.050, 0.940)])}


def add_pair(mesh, island, points, uvs, attrs=None, inside=None, outward=None, far=False):
    """A face and its mirror image, which shows the same texels."""
    for side in (1, -1):
        mesh.add([place(*flipped(p, side)) for p in points], uvs, island=island, attrs=attrs, mirrored=far or side < 0,
                 inside=None if inside is None else place(*inside), outward=None if outward is None else flipped(outward, side))


def add_uropods(mesh, far=False):
    for name, (corner, points) in UROPODS.items():
        points = np.array(points)
        along = unit(points[2] + points[3] - points[0] - points[1])
        across = points[1] - points[0]
        across = unit(across - along * np.dot(across, along))
        flat = np.stack([(points - points[0]) @ along, (points - points[0]) @ across], axis=1)
        uvs = np.array(corner) + (flat - flat.min(axis=0)) * DENSITY
        attrs = np.array([(0, 0), (0, 1), (1, 1), (1, 0)], float)
        quads = [(points, uvs, attrs)]
        if not far:  # a little hollow, with a raised middle
            a, b = [np.stack([v[0] + 0.5 * (v[1] - v[0]), v[3] + 0.5 * (v[2] - v[3])]) for v in (points, uvs)]
            a = a + (0, 0.010, 0)
            quads = [(np.stack([points[0], a[0], a[1], points[3]]), np.stack([uvs[0], b[0], b[1], uvs[3]]), np.array([(0, 0), (0, 0.5), (1, 0.5), (1, 0)])),
                     (np.stack([a[0], points[1], points[2], a[1]]), np.stack([b[0], uvs[1], uvs[2], b[1]]), np.array([(0, 0.5), (0, 1), (1, 1), (1, 0.5)]))]
        for p, uv, at in quads:
            add_pair(mesh, name, p, [tuple(c) for c in uv], [tuple(c) for c in at], outward=(0, 1, 0.2), far=far)


# ---------------------------------------------------------------------------------------------
# Head, sunk into the first ring. Its brim overhangs the eyes, which look forwards and a little down.

H = {"rear": (0, 0.194, 0.104), "rear_1": (0.066, 0.185, 0.102), "rear_2": (0.117, 0.127, 0.088),
     "crown": (0, 0.181, 0.052), "crown_1": (0.061, 0.170, 0.056),
     "brim": (0, 0.124, 0.002), "brim_1": (0.044, 0.125, 0.012), "brim_2": (0.098, 0.118, 0.040), "brim_3": (0.122, 0.106, 0.066),
     "eye": (0.092, 0.082, 0.060), "nose": (0, 0.086, 0.014), "nose_1": (0.030, 0.092, 0.022),
     "mouth": (0, 0.060, 0.040), "mouth_1": (0.040, 0.066, 0.054), "chin": (0, 0.062, 0.130), "chin_1": (0.058, 0.070, 0.130), "jowl": (0.112, 0.086, 0.110)}
CROWN = [("crown", "rear", "rear_1", "crown_1"), ("brim", "crown", "crown_1", "brim_1"), ("crown_1", "rear_1", "rear_2", "brim_2"), ("brim_1", "crown_1", "brim_2"),
         ("brim_2", "rear_2", "brim_3")]
FRONT = [("brim", "brim_1", "nose_1", "nose"), ("nose", "nose_1", "mouth_1", "mouth"), ("brim_1", "eye", "mouth_1", "nose_1")]
CHIN = [("mouth", "mouth_1", "chin_1", "chin"), ("mouth_1", "eye", "jowl", "chin_1")]
EYE = [("brim_1", "brim_2", "eye"), ("brim_2", "brim_3", "eye")]
CROWN_CORNER, FRONT_CORNER, CHIN_CORNER = (112, 157), (146, 157), (146, 175)
EYE_CORNER, EYE_SCALE = (112, 197), 1.5


# The skin of the crown unrolled: from the front backwards and from the middle to the side.
CROWN_FLAT = {"rear": (0.104, 0), "rear_1": (0.102, 0.067), "rear_2": (0.086, 0.143), "crown": (0.052, 0), "crown_1": (0.054, 0.062),
              "brim": (-0.024, 0), "brim_1": (-0.017, 0.046), "brim_2": (0.014, 0.110), "brim_3": (0.044, 0.131)}


def head_corner(island, name):
    """Place on the texture, and what the painter wants to know."""
    x, y, z = H[name]
    if island == "crown":
        a, b = CROWN_FLAT[name]
        return (CROWN_CORNER[0] + DENSITY * (a + 0.024), CROWN_CORNER[1] + DENSITY * b), (a, b)
    if island == "face":
        return (FRONT_CORNER[0] + DENSITY * x, FRONT_CORNER[1] + DENSITY * (0.127 - y)), (x, y)
    return (CHIN_CORNER[0] + DENSITY * x, CHIN_CORNER[1] + DENSITY * (z - 0.038)), (x, z)


def eye_axes():
    a, b, c = (np.array(H[n]) for n in ("brim_1", "brim_3", "eye"))
    along = unit(b - a)
    return a, along, unit((c - a) - along * np.dot(c - a, along))


def add_head(mesh, far=False):
    groups = {"crown": CROWN, "face": FRONT, "chin": CHIN}
    if far:
        groups = {"crown": [("brim", "rear", "rear_1", "brim_1"), ("brim_1", "rear_1", "rear_2", "brim_3")], "face": [("brim", "brim_1", "mouth_1", "mouth")]}
    for island, faces in groups.items():
        for names in faces:
            uvs, attrs = zip(*(head_corner(island, n) for n in names))
            add_pair(mesh, island, [H[n] for n in names], list(uvs), list(attrs), inside=(0, 0.115, 0.085), far=far)
    start, along, down = eye_axes()
    for names in ([("brim_1", "brim_3", "eye")] if far else EYE):
        points = [np.array(H[n]) for n in names]
        flat = [(float((p - start) @ along), float((p - start) @ down)) for p in points]
        add_pair(mesh, "eye", points, [(EYE_CORNER[0] + a * DENSITY * EYE_SCALE, EYE_CORNER[1] + 4 + b * DENSITY * EYE_SCALE) for a, b in flat], flat, inside=(0, 0.12, 0.10), far=far)


# Small parts with a simple run of colours: corner and size on the texture.
PATCHES = {"lip": (246, 157, 6, 3), "feeler": (240, 157, 4, 80), "thread": (246, 163, 4, 16), "spine": (246, 182, 5, 8)}


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


def ring_about(point, along, radius, turns):
    along = unit(along)
    a = unit(np.cross(along, (0, 0, 1) if abs(along[2]) < 0.9 else (0, 1, 0)))
    b = np.cross(along, a)
    return [point + radius * (np.cos(t) * a + np.sin(t) * b) for t in np.radians(turns)]


# The second antenna: two stout pieces of its stalk, then the whip, which hangs on a bone of its own.
FEELER = [np.array(p) for p in ((0.036, 0.102, 0.022), (0.072, 0.116, -0.040), (0.128, 0.108, -0.098), (0.196, 0.076, -0.186), (0.236, 0.026, -0.276))]
FEELER_RADII, FEELER_SPOTS = (0.0115, 0.0095, 0.0065, 0.0042), (0, 0.18, 0.36, 0.68, 1)


def add_feelers(model, side):
    name = f"antenna_{'right' if side > 0 else 'left'}"
    points = [place(*flipped(p, side)) for p in FEELER]
    root, tip = model.bone(name, "front", points[0]), model.bone(f"{name}_tip", name, points[2])
    count = len(points)
    rings = [ring_about(p, unit(points[min(i + 1, count - 1)] - points[max(i - 1, 0)]), r * LENGTH, (90, 210, 330)) for i, (p, r) in enumerate(zip(points, FEELER_RADII))]
    for i in range(count - 1):
        mesh = root if i < 2 else tip
        for k in range(3):
            m = (k + 1) % 3
            ends = [rings[i][k], rings[i][m]] + ([points[-1]] if i == count - 2 else [rings[i + 1][m], rings[i + 1][k]])
            uv = [(0, FEELER_SPOTS[i]), (1, FEELER_SPOTS[i])] + ([(0.5, 1)] if i == count - 2 else [(1, FEELER_SPOTS[i + 1]), (0, FEELER_SPOTS[i + 1])])
            mesh.add(ends, patch("feeler", uv), inside=(points[i] + points[i + 1]) / 2, island="feeler", mirrored=True)
    # from afar flat threads, wide enough to be seen
    for bone, a, b, wide in ((name, 0, 2, (0.010, 0.007)), (f"{name}_tip", 2, 4, (0.007, 0.003))):
        far = model.far[bone] = Mesh()
        level = unit(np.cross(points[b] - points[a], (0, 1, 0)))
        for across, outward in ((level, (0, 1, 0)), (np.cross(level, unit(points[b] - points[a])), (side, 0.3, 0))):
            across = LENGTH * across
            far.add([points[a] - wide[0] * across, points[a] + wide[0] * across, points[b] + wide[1] * across, points[b] - wide[1] * across],
                    patch("feeler", [(0, FEELER_SPOTS[a]), (1, FEELER_SPOTS[a]), (1, FEELER_SPOTS[b]), (0, FEELER_SPOTS[b])]), outward=outward, island="feeler", mirrored=True)
    # the short first antenna beside it
    first = [(0.024, 0.104, 0.016), (0.031, 0.099, 0.020), (0.056, 0.086, -0.030)]
    model.mesh("front").add([place(*flipped(p, side)) for p in first], patch("thread", [(0, 0), (1, 0), (0.5, 1)]), outward=(0, 1, -0.3), island="thread", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Below: the breast between the legs, then the swimming legs, which lie under the pleon and the tail like tiles.

#        from, to, height of the middle at both ends, half the breadth of the flat part
BELLY = {"front": (0.105, 0.250, 0.090, 0.084, 0.088), "body": (0.246, 0.472, 0.083, 0.081, 0.092), "back": (0.456, 0.600, 0.081, 0.084, 0.090),
         "pleon": (0.590, 0.775, 0.076, 0.078, 0.092), "tail_fan": (0.760, 0.925, 0.080, 0.094, 0.092)}
BELLY_CORNER, BELLY_DENSITY = (66, 219), 0.75 * DENSITY


def side_at(z):
    """Where the belly meets the inside of the back: half width and height."""
    if z > 0.765:
        rows = np.array([(r[0], 0.90 * r[2], r[3] + 0.004) for r in SHIELD])
        return np.interp(z, rows[:, 0], rows[:, 1]), np.interp(z, rows[:, 0], rows[:, 2])
    return 0.93 * np.interp(z, BORDERS[:, 0], BORDERS[:, 1]), np.interp(z, BORDERS[:, 0], BORDERS[:, 2]) - 0.098


def add_belly(mesh, bone, far=False):
    z0, z1, y0, y1, flat = BELLY[bone]
    (w0, h0), (w1, h1) = side_at(z0), side_at(z1)
    if bone == "tail_fan":
        w1, h1 = 0.60 * w1, y1 + 0.012
        flat1 = 0.050
    else:
        flat1 = flat

    def uv(z, s):
        return BELLY_CORNER[0] + (z - 0.105) * BELLY_DENSITY, BELLY_CORNER[1] + s * BELLY_DENSITY
    middle = [(-flat, y0, z0), (-flat1, y1, z1), (flat1, y1, z1), (flat, y0, z0)]
    # both halves are painted alike: the picture is folded in the middle
    for side in (1, -1):
        points = [(0, y0, z0), (0, y1, z1), (flat1 * side, y1, z1), (flat * side, y0, z0)] if not far else None
        if points:
            attrs = [(p[2], abs(p[0])) for p in points]
            mesh.add([place(*p) for p in points], [uv(z, s) for z, s in attrs], outward=(0, -1, 0), island="belly", attrs=attrs, mirrored=side < 0)
    if far:
        mesh.add([place(*p) for p in middle], [uv(z, s) for z, s in ((z0, 0.02), (z1, 0.02), (z1, flat), (z0, flat))], outward=(0, -1, 0), island="belly", mirrored=True)
        return
    points = [(flat, y0, z0), (flat1, y1, z1), (w1, h1, z1), (w0, h0, z0)]
    s0, s1 = flat + np.hypot(w0 - flat, h0 - y0), flat1 + np.hypot(w1 - flat1, h1 - y1)
    attrs = [(z0, flat), (z1, flat1), (z1, s1), (z0, s0)]
    add_pair(mesh, "belly", points, [uv(z, s) for z, s in attrs], attrs, outward=(0.4, -1, 0))


# ---------------------------------------------------------------------------------------------
# Legs. The first three are short and turned forwards, to hold food; the other four walk.

#        bone, hip, knee, foot
LEGS = {1: ("front", (0.064, 0.090, 0.130), (0.112, 0.082, 0.062), (0.104, 0, 0.018)),
        2: ("front", (0.080, 0.088, 0.205), (0.148, 0.081, 0.148), (0.158, 0, 0.094)),
        3: ("body", (0.086, 0.086, 0.280), (0.176, 0.082, 0.246), (0.206, 0, 0.190)),
        4: ("body", (0.088, 0.086, 0.355), (0.192, 0.082, 0.356), (0.262, 0, 0.334)),
        5: ("body", (0.088, 0.086, 0.428), (0.194, 0.082, 0.450), (0.274, 0, 0.456)),
        6: ("back", (0.086, 0.086, 0.500), (0.187, 0.084, 0.542), (0.264, 0, 0.576)),
        7: ("back", (0.080, 0.088, 0.565), (0.164, 0.083, 0.624), (0.240, 0, 0.696))}
LEG_CORNER, LEG_STEP, LEG_BREADTH = (176, 156), 9, 7
UPPER_SPOTS, LOWER_SPOTS = (0.0, 0.105), (0.0, 0.060, 0.125)


def leg_corners(number):
    y = LEG_CORNER[1] + (number - 1) * LEG_STEP
    return (LEG_CORNER[0], y), (LEG_CORNER[0] + 29, y)


class Leg:
    def __init__(self, number, side):
        self.number, self.side = number, side
        self.bone = LEGS[number][0]
        self.hip, self.knee, self.foot = (place(*flipped(p, side)) for p in LEGS[number][1:])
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


def add_tube(mesh, island, rings, spots, corner, first, far=False):
    """Skin over rings of three corners, the first of them the upper edge."""
    faces = [(0, 1, 0, 0.8), (0, 2, 0, 0.8)] if far else [(0, 1, 0, 0.8), (1, 2, 0.8, 1), (2, 0, 0.8, 0)]
    for i in range(len(rings) - 1):
        middle = (rings[i].mean(axis=0) + rings[i + 1].mean(axis=0)) / 2
        for number, (k, m, q, r) in enumerate(faces):
            ends = [(i, k, q), (i + 1, k, q), (i + 1, m, r), (i, m, r)]
            mesh.add([rings[a][c] for a, c, _ in ends], [(corner[0] + spots[a] * DENSITY, corner[1] + v * LEG_BREADTH) for a, _, v in ends], inside=middle, island=island,
                     attrs=[(spots[a], v) for a, _, v in ends], mirrored=bool(not first or number == 2 or far))


def add_leg(model, leg):
    up, s, n = np.array([0, 1.0, 0]), LENGTH, leg.number
    a, b = unit(leg.knee - leg.hip), unit(leg.foot - leg.knee)
    bow = np.cross(leg.hinge, b)
    bow = bow if bow[1] > 0 else -bow

    def wedge(point, along, over, high, wide):
        over = unit(over - along * np.dot(over, along))
        side = np.cross(along, over)
        return np.array([point + high * s * over, point + wide * s * side - 0.7 * high * s * over, point - wide * s * side - 0.7 * high * s * over])
    stout = 1.18 if n < 4 else 1.0
    upper = [wedge(leg.hip, a, up, 0.0145, 0.0125), wedge(leg.knee + 0.004 * s * a, a, up, 0.0130, 0.0110)]
    # The first three have a swollen hand against which the long claw folds; the others are straight and slender.
    middle = leg.knee + (0.52 if n < 4 else 0.58) * leg.shin * b + (0.013 if n < 4 else 0.007) * s * bow
    lower = [wedge(leg.knee - 0.005 * s * b, unit(a + 1.4 * b), bow, 0.0130 * stout, 0.0110 * stout), wedge(middle, b, bow, 0.0092 * stout, 0.0080 * stout)]
    thigh, shin = model.bone(leg.name, leg.bone, leg.hip), model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    corners, own = leg_corners(n), leg.side > 0
    add_tube(thigh, f"upper_{n}", upper, UPPER_SPOTS, corners[0], own)
    tip = np.repeat([leg.foot], 3, axis=0)
    add_tube(shin, f"lower_{n}", lower + [tip], LOWER_SPOTS, corners[1], own)
    model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()  # the thigh is hidden under the plates
    add_tube(model.far[f"{leg.name}_lower"], f"lower_{n}", [lower[0], tip], (0.0, 0.125), corners[1], False, far=True)


BODY = place(0, 0.150, 0.36)     # what the body turns about
HINGES = {"front": ("body", (0, 0.205, 0.246)), "back": ("body", (0, 0.222, 0.460)), "pleon": ("back", (0, 0.205, 0.588)), "tail_fan": ("pleon", (0, 0.158, 0.762))}
SECTIONS = {"front": (0, 2), "body": (2, 5), "back": (5, 7), "pleon": (7, 12)}     # their rings
FAR_CUTS = {"front": (0, 1, 2), "body": (2, 3, 5), "back": (5, 7), "pleon": (7, 9, 12)}


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    model.bone("body", "root", BODY)
    for bone, (parent, hinge) in HINGES.items():
        model.bone(bone, parent, place(*hinge))
    for bone, (first, last) in SECTIONS.items():
        mesh, far = model.mesh(bone), model.far.setdefault(bone, Mesh())
        for i in range(first, last):
            add_ring(mesh, i, i)
            add_lip(mesh, i)
        for a, b in zip(FAR_CUTS[bone], FAR_CUTS[bone][1:]):
            add_ring(far, a, b - 1, (0, 2, 3), far=True)
        add_belly(mesh, bone)
        add_belly(far, bone, far=True)
    fan, far = model.mesh("tail_fan"), model.far.setdefault("tail_fan", Mesh())
    add_belly(fan, "tail_fan")
    add_uropods(fan)
    add_shield(fan)
    add_spines(fan)
    add_uropods(far, far=True)
    add_shield(far, (0, 1, 3), (0, 2), far=True)
    add_spines(far)
    add_head(model.mesh("front"))
    add_head(model.far["front"], far=True)
    for _, side in SIDES:
        add_feelers(model, side)
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side))
    return model


# ---------------------------------------------------------------------------------------------
# Painting.

LILAC = [(118, 103, 106), (142, 125, 126), (165, 148, 147), (184, 167, 164), (203, 188, 183)]
STOPS = [0.05, 0.30, 0.52, 0.76, 0.98]
IVORY, SHADE, OCHRE = (229, 219, 200), (92, 72, 82), (176, 146, 108)


def grain_of(x, y, seed, scale=1.0):
    return cell_random(np.floor(x * DENSITY * scale), np.floor(y * DENSITY * scale), seed)


def line(x, y, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, y, points)[0])


SIDE_ARC = np.array([0.5 * (arcs(ring_points(i, 0)) + arcs(ring_points(i, 1))) for i in range(RINGS)])


def plate_reach(i, t):
    """How far down a side plate reaches, 1 at its lowest point: round in front; further back it runs out into a point behind."""
    lowest = np.interp(i, (0, 1, 2, 4, 6, 7, 11), (0.45, 0.60, 0.64, 0.76, 0.88, 0.93, 0.90))
    ahead, behind = np.clip((lowest - t) / lowest, 0, 1), np.clip((t - lowest) / (1.02 - lowest), 0, 1)
    round_ahead = 1 - np.interp(i, (0, 1, 6, 7, 11), (0.45, 0.62, 0.72, 0.85, 0.85)) * (1 - np.sqrt(np.clip(1 - ahead ** 2.3, 0, 1)))
    return round_ahead - np.interp(i, (0, 1, 4, 6, 11), (0.30, 0.42, 0.30, 0.18, 0.15)) * (1 - np.sqrt(np.clip(1 - behind ** 2.5, 0, 1)))


def paint_back(m):
    """Lilac to pinkish grey-brown with a pale hem at the end of each ring and shadow where the next one comes out below it.
    The plates are thinner and paler, almost ivory."""
    i, t, s = np.rint(m[..., 0]).astype(int), m[..., 1], m[..., 2]
    down = np.abs(s)
    length = np.array([STARTS[k + 1] - STARTS[k] - GUTTER for k in range(RINGS)])[i]   # in texels
    behind = (1 - t) * length                        # texels to the hind edge
    ahead = t * length - np.where(i > 0, OVERLAP * DENSITY, 0)   # texels behind the edge of the ring before
    along = STARTS[i] / DENSITY + t * length / DENSITY
    cloud = 0.6 * noise(along * 11, s * 9 + 40, 5) + 0.4 * noise(along * 34, s * 26 + 40, 6)
    side = SIDE_ARC[i, 2]
    tone = 0.58 + 0.42 * (cloud - 0.5) - 0.16 * step(0.35 * side, side, down) - 0.06 * step(6.5, 9.0, i)
    colour = ramp(tone, STOPS, LILAC)
    # rosy on the shoulders, browner on the last rings, a few ochre clouds
    colour = mix(colour, colour * (1.04, 0.965, 0.98), 0.8 * step(0.04, 0.09, down) * step(0.19, 0.12, down))
    colour = mix(colour, colour * (0.98, 0.98, 0.92), 0.7 * step(5.0, 10.0, i))
    colour = mix(colour, OCHRE, 0.38 * step(0.60, 0.82, noise(along * 9 + 3, s * 10 + 60, 8)) * step(0.02, 0.08, along) * step(side, 0.7 * side, down))
    # a pair of faint scars where the muscles hold
    scar = np.hypot((t - 0.52) * length / DENSITY * 0.9, (down - 0.075) * 0.45)
    colour = mix(colour, (150, 122, 130), 0.30 * step(0.016, 0.006, scar) * (i < PEREON))
    # plates
    plate = down > side
    depth = (down - side) / (SIDE_ARC[i, 3] - side)
    pale = ramp(depth + 0.25 * (noise(along * 26, s * 22, 9) - 0.5), [0.0, 0.45, 1.0], [(176, 157, 156), (203, 189, 180), (222, 211, 196)])
    pale = np.where((i < PEREON)[..., None], pale, 0.55 * pale + 0.45 * colour)
    colour = np.where(plate[..., None], pale, mix(colour, pale, 0.4 * step(side - 0.02, side, down)))
    colour = mix(colour, (112, 90, 98), 0.62 * step(1.6, 0.6, np.abs(down - side) * DENSITY) * ((i > 0) & (i < PEREON)) * (behind > 1.2))
    # shadow in front, hem behind
    colour = mix(colour, SHADE, 0.62 * step(2.6, -0.6, ahead) * ((i > 0) & (ahead > -0.4)))
    hem = step(1.9, 0.9, behind)
    colour = mix(colour, (158, 131, 138), 0.35 * step(4.2, 2.4, behind) * ~plate)
    colour = mix(colour, IVORY, 0.68 * hem)
    limit = plate_reach(i, t)
    brim = (limit - depth) * (SIDE_ARC[i, 3] - side) * DENSITY       # texels to the cut edge
    colour = mix(colour, IVORY, 0.70 * plate * step(2.4, 0.8, brim))
    # the front edge of the first ring, against the head
    colour = mix(colour, IVORY, 0.45 * (i == 0) * step(1.8, 0.8, t * length))
    grain = grain_of(along, s + 1, 13)
    return colour + ((grain > 0.88) * 5.0 - (grain < 0.10) * 5.0)[..., None], ~plate | (brim > 0)


def paint_shield(m):
    z, x = m[..., 0], m[..., 1]
    side = np.abs(x)
    ex, ez, _ = shield_edge()
    apart = np.hypot(side[..., None] - ex, z[..., None] - ez)
    inside = (z < SHIELD_FROM) | ((side / SHIELD_WIDE) ** 2.27 + (np.maximum(z - SHIELD_FROM, 0) / SHIELD_DEEP) ** 2.27 < 1)
    edge = apart.min(axis=-1) * np.where(inside, 1, -1)
    colour = ramp(0.45 + 0.42 * (0.6 * noise(z * 12, x * 11 + 20, 21) + 0.4 * noise(z * 36, x * 30 + 20, 22) - 0.5) + 0.10 * step(0.08, 0.0, side), STOPS, LILAC)
    colour = mix(colour, colour * (1.0, 0.96, 0.93), 0.9)
    colour = mix(colour, SHADE, 0.55 * step(0.771, 0.757, z))
    # a low keel, a fine line, and the pale rim, which is broad behind
    colour = mix(colour, (201, 178, 176), 0.45 * step(0.007, 0.002, side) * step(0.775, 0.80, z) * step(0.96, 0.92, z))
    colour = mix(colour, (146, 121, 126), 0.30 * step(0.006, 0.002, np.abs(side - 0.010)) * step(0.775, 0.80, z) * step(0.96, 0.92, z))
    behind = step(0.86, 0.93, z)
    colour = mix(colour, (207, 189, 182), 0.65 * behind * step(0.036, 0.008, edge))
    colour = mix(colour, IVORY, 0.80 * step(0.0085, 0.004, edge))
    grain = grain_of(z, x + 1, 23)
    return colour + ((grain > 0.88) * 5.0 - (grain < 0.10) * 5.0)[..., None], inside


def paint_uropod(name):
    def painter(m):
        t, w = m[..., 0], m[..., 1]
        far = 2 * w - 1
        colour = ramp(0.5 + 0.5 * (noise(t * 5, w * 4, 31 if name == "inner" else 33) - 0.5), STOPS, LILAC)
        colour = mix(colour, (206, 192, 184), 0.55 * step(0.45, 1.0, t))
        if name == "inner":     # cut off straight behind, its outer corner rounded
            limit = 1.04
            corner = np.clip((t - 0.70) / 0.29, 0, 1)
            limit = limit - np.where(far > 0, 0.55, 0.30) * (1 - np.sqrt(np.clip(1 - corner ** 2.6, 0, 1)))
        else:                   # a long oval
            corner = np.clip(np.abs(t - 0.46) / np.where(t > 0.46, 0.54, 0.60), 0, 1)
            limit = 1.04 * np.sqrt(np.clip(1 - corner ** 2.6, 0, 1))
        inside = np.minimum(limit - np.abs(far), 2.4 * (1.02 - t))
        colour = mix(colour, (148, 123, 129), 0.40 * step(0.10, 0.03, np.abs(far)) * step(0.85, 0.6, t))
        colour = mix(colour, (164, 138, 140), 0.40 * step(0.36, 0.28, inside) * step(0.12, 0.2, inside))
        colour = mix(colour, IVORY, 0.80 * step(0.21, 0.11, inside))
        return mix(colour, SHADE, 0.45 * step(0.25, 0.05, t)), inside > 0
    return painter


def paint_crown(m):
    a, b = m[..., 0], m[..., 1]
    colour = ramp(0.60 + 0.45 * (0.6 * noise(a * 20 + 5, b * 18, 41) + 0.4 * noise(a * 46 + 5, b * 46, 42) - 0.5), STOPS, LILAC)
    brim = [CROWN_FLAT[n] for n in ("brim", "brim_1", "brim_2", "brim_3")]
    # a soft fold behind the brim, which is pale
    colour = mix(colour, (150, 128, 132), 0.40 * line(a, b, [(p + 0.021, q - 0.006) for p, q in brim], 0.009))
    return mix(colour, IVORY, 0.72 * line(a, b, brim, 0.012))


def paint_face(m):
    """The shield between the feelers, the lip below it, and the dark mouth between the pale jaws."""
    x, y = m[..., 0], m[..., 1]
    colour = 1.12 * ramp(0.80 + 0.4 * (noise(x * 50, y * 50, 44) - 0.5), STOPS, LILAC)
    colour = mix(colour, IVORY, 0.55 * step(0.118, 0.123, y))
    colour = mix(colour, (106, 84, 92), 0.65 * line(x, y, [(0.029, 0.121), (0.028, 0.094)], 0.007))
    colour = mix(colour, (112, 88, 92), 0.6 * line(x, y, [(0, 0.089), (0.030, 0.093), (0.06, 0.088)], 0.006))
    colour = mix(colour, (214, 196, 178), 0.55 * line(x, y, [(0, 0.082), (0.024, 0.085)], 0.008))
    colour = mix(colour, (70, 48, 50), 0.85 * step(0.017, 0.011, np.hypot(x, 1.15 * (y - 0.067))))
    return mix(colour, (120, 94, 98), 0.45 * step(0.045, 0.075, x))


def paint_chin(m):
    """The jaw-feet, a pair of jointed plates which close the mouth from below."""
    x, z = m[..., 0], m[..., 1]
    colour = 1.10 * ramp(0.70 + 0.5 * (noise(z * 40, x * 40, 46) - 0.5), STOPS, LILAC)
    colour = mix(colour, (74, 52, 56), 0.75 * step(0.0055, 0.002, x) * step(0.115, 0.09, z))
    for at in (0.062, 0.080, 0.100):
        colour = mix(colour, (212, 188, 160), 0.50 * step(0.0045, 0.0015, np.abs(z - at - 0.18 * x)) * (x < 0.045))
    return mix(colour, (104, 80, 88), 0.6 * step(0.006, 0.002, np.abs(x - 0.047)))


def paint_eye(m):
    """Triangular, of countless facets: dark, with a pale silvery glint which runs along its upper part."""
    a, b = m[..., 0], m[..., 1]
    start, along, down = eye_axes()
    corners = [np.array(H[n]) - start for n in ("brim_1", "brim_2", "brim_3", "eye")]
    flat = np.array([(c @ along, c @ down) for c in corners])
    inside = np.full(a.shape, np.inf)
    for p, q in zip(flat, np.roll(flat, -1, axis=0)):
        n = np.array([-(q - p)[1], (q - p)[0]]) / np.linalg.norm(q - p)
        n = n if n @ (flat.mean(axis=0) - p) > 0 else -n
        inside = np.minimum(inside, (a - p[0]) * n[0] + (b - p[1]) * n[1])
    colour = ramp(inside, [0.0035, 0.0065, 0.013], [(226, 212, 200), (104, 90, 102), (72, 61, 74)])
    u, v = np.floor(a * DENSITY * EYE_SCALE), np.floor(b * DENSITY * EYE_SCALE)
    colour = colour + (((u + v) % 2 == 0) * (inside > 0.007) * 7.0)[..., None]
    glint = step(0.011, 0.005, np.abs(b - 0.0125 - 0.05 * np.abs(a - 0.055))) * step(0.026, 0.040, a) * step(0.084, 0.066, a) * (inside > 0.006)
    return mix(colour, (246, 240, 248), 0.80 * glint)


def paint_belly(m):
    """Pale rose skin with a bar for each ring; behind it the swimming legs, brownish mauve plates in two overlapping rows."""
    z, x = m[..., 0], m[..., 1]
    colour = mix(np.full((*z.shape, 3), (198, 174, 164)), (174, 146, 140), noise(z * 26, x * 26, 51))
    for at in BORDERS[1:7, 0]:
        colour = mix(colour, (138, 108, 110), 0.55 * step(0.009, 0.003, np.abs(z - at)))
    colour = mix(colour, (122, 96, 102), 0.50 * step(0.10, 0.13, x))
    legs = ramp(0.5 + 0.7 * (noise(z * 24, x * 20, 53) - 0.5), [0, 0.5, 1], [(112, 78, 80), (136, 98, 98), (158, 120, 116)])
    tile = ((z - 0.600 - 0.9 * x ** 2 / 0.1) / 0.058)
    legs = mix(legs, (196, 166, 154), 0.55 * (tile % 1 > 0.84))
    legs = mix(legs, (78, 52, 58), 0.45 * (tile % 1 < 0.16))
    legs = mix(legs, (66, 44, 50), 0.75 * step(0.006, 0.002, x))
    legs = mix(legs, (186, 164, 160), 0.90 * step(0.085, 0.105, x))
    return np.where((z > 0.598)[..., None], legs, colour)


def paint_leg(number, upper):
    """Whitish lilac, paler at the joints, the claw horn-coloured."""
    length = (UPPER_SPOTS if upper else LOWER_SPOTS)[-1]

    def painter(m):
        s, q = m[..., 0], m[..., 1]
        way = s / length
        colour = mix(np.full((*s.shape, 3), (200, 183, 187)), (178, 156, 164), noise(s * 50, q * 3, (60 if upper else 70) + number))
        colour = mix(colour, colour * 0.80, 0.7 * step(0.30, 0.0, 1 - q))
        colour = mix(colour, (222, 210, 204), 0.45 * step(0.35, 0.0, q))
        joints = (0.02, 0.97) if upper else (0.03, 0.26, 0.48)
        for at in joints:
            colour = mix(colour, (226, 214, 206), 0.45 * step(0.06, 0.02, np.abs(way - at)))
            colour = mix(colour, (150, 126, 134), 0.35 * step(0.045, 0.015, np.abs(way - at - 0.075)))
        if not upper:
            colour = mix(colour, (120, 88, 78), 0.85 * step(0.74, 0.92, way))
        return colour
    return painter


PAINTERS = {"back": paint_back, "shield": paint_shield, "inner": paint_uropod("inner"), "outer": paint_uropod("outer"), "crown": paint_crown, "face": paint_face,
            "chin": paint_chin, "eye": paint_eye, "belly": paint_belly, **{f"upper_{n}": paint_leg(n, True) for n in LEGS}, **{f"lower_{n}": paint_leg(n, False) for n in LEGS}}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"feeler": ([0, 0.10, 0.17, 0.19, 0.30, 0.36, 0.38, 1], [(196, 176, 180), (186, 163, 170), (222, 210, 202), (150, 124, 134), (190, 168, 174), (224, 212, 204), (182, 158, 164), (216, 202, 196)]),
             "thread": ([0, 1], [(178, 150, 148), (208, 186, 172)]), "spine": ([0, 0.3, 1], [(222, 209, 192), (238, 229, 212), (246, 240, 226)]), "lip": ([0, 1], [(196, 180, 170), (134, 112, 118)])}
    for name, (stops, colours) in fills.items():
        x, y, w, h = PATCHES[name]
        rows = ramp(np.linspace(0, 1, h), stops, colours)
        if name == "feeler":  # the many short joints of the whip
            start = int(0.39 * h)
            rows[start:] *= np.where(np.arange(h - start) % 3 == 0, 0.88, 1.03)[:, None]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = rows[:, None], True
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
# Animations. A pose says how the body is moved, how its joints are bent and where each foot stands; `rotations` makes from
# it what each bone does relative to its parent.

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
        self.bends = {}    # for each hinge of the back its turn
        self.feet = {}     # how far each foot is from its resting place, in shares of the length
        self.held = False  # whether the feet hang on the body instead of standing on the ground
        self.feelers = {}  # for each side how the antenna is turned, and how its end is bent


def rotations(pose, legs):
    """What each bone does relative to its parent, as matrices."""
    result, space = {"body": pose.turn}, {"body": (pose.turn, BODY + LENGTH * pose.shift - pose.turn @ BODY)}
    for bone, (parent, hinge) in HINGES.items():
        turn, (above, moved), hinge = pose.bends.get(bone, np.eye(3)), space[parent], place(*hinge)
        result[bone] = turn
        space[bone] = above @ turn, above @ (hinge - turn @ hinge) + moved
    for leg in legs:
        matrix, moved = space[leg.bone]
        foot = leg.foot + LENGTH * np.asarray(pose.feet.get(leg.name, (0, 0, 0)), float)
        thigh, shin = leg.solve(matrix @ foot + moved if pose.held else foot, matrix @ leg.hip + moved)
        result[leg.name], result[f"{leg.name}_lower"] = matrix.T @ thigh, thigh.T @ shin
    for name, side in SIDES:
        result[f"antenna_{name}"], result[f"antenna_{name}_tip"] = pose.feelers.get(side, (np.eye(3), np.eye(3)))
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


def bump(phase, start, end):
    """Rises from 0 to 1 and falls back between two moments."""
    share = np.clip((phase - start) / (end - start), 0, 1)
    return np.sin(np.pi * share) ** 2


ON_GROUND = 0.60
WALK_TIME, WALK_SPEED = 0.28, 1.0       # seconds for a step, lengths per second


def animations():
    sine = animkit.sine
    clips = {}

    def feel(side, out=0.0, up=0.0, bend=0.0, lift=0.0):
        return about((1, 0, 0), up) @ about((0, -side, 0), out), about((1, 0, 0), lift) @ about((0, -side, 0), bend)

    def idle(phase):
        pose = Pose()
        pose.shift = np.array([0, 0.003 * sine(phase, 2), 0])
        pose.turn = tilt(0.4 * sine(phase, 1, 40), 0.5 * sine(phase, 1, 110))
        pose.bends = {"front": tilt(1.2 * sine(phase, 1, 20), 0, 1.5 * sine(phase, 1, 80)), "pleon": tilt(0.8 * sine(phase, 2, 60)), "tail_fan": tilt(1 + 1.5 * sine(phase, 2, 100))}
        tap, other, third = bump(phase, 0.12, 0.26), bump(phase, 0.52, 0.66), bump(phase, 0.74, 0.86)
        pose.feet = {"leg_right_1": (0, 0.035 * tap, 0.020 * tap), "leg_left_2": (0, 0.030 * other, 0.022 * other), "leg_right_6": (0.008 * third, 0.030 * third, 0.018 * third)}
        for _, side in SIDES:
            pose.feelers[side] = feel(side, 4 + 15 * sine(phase, 1, 70 * side), 7 + 5 * sine(phase, 2, 60 * side), 14 * sine(phase, 1, 70 * side + 50), 1 + 4 * sine(phase, 2, 60 * side + 60))
        return pose
    clips["idle"] = make_clip(4.6, 56, idle)

    def walk(phase):
        """Forwards. A foot on the ground stays there, so under the body it moves back; the step runs as a wave along each
        side from the last leg to the first, and the two of a pair take turns."""
        stride = WALK_TIME * ON_GROUND * WALK_SPEED
        pose = Pose()
        pose.shift = np.array([0.003 * sine(phase, 1, 90), 0.006 + 0.002 * sine(phase, 2, 30), 0])
        pose.turn = tilt(0.3 * sine(phase, 2, 60), 0.7 * sine(phase, 1, 60), 0.5 * sine(phase))
        pose.bends = {"front": tilt(0.6 * sine(phase, 2, 20), 0, 0.8 * sine(phase, 1, 40)), "back": tilt(0.4 * sine(phase, 2, 90), 0, 0.7 * sine(phase, 1, 60)),
                      "pleon": tilt(0.5 * sine(phase, 2, 120), 0, 0.7 * sine(phase, 1, 100)), "tail_fan": tilt(-1 + 0.8 * sine(phase, 2, 160))}
        for name, side in SIDES:
            for number in LEGS:
                at = (phase + 0.5 * (side > 0) + 0.14 * number) % 1.0
                if at < ON_GROUND:
                    along, up = 2 * at / ON_GROUND - 1, 0.0
                else:
                    share = (at - ON_GROUND) / (1 - ON_GROUND)
                    along, up = np.cos(np.pi * share), np.sin(np.pi * share)
                middle = {1: 0.045, 2: 0.030, 3: 0.022, 6: -0.006, 7: -0.012}.get(number, 0)
                pose.feet[f"leg_{name}_{number}"] = (side * (0.030 * up - (0.004 if number > 3 else 0.0)), 0.020 * up, along * stride / 2 + middle)
            swing = sine(phase, 1, 90 * side)
            pose.feelers[side] = feel(side, 3 * swing, 3 + 2 * sine(phase, 2, 50), 3 * sine(phase, 1, 90 * side + 60))
        return pose
    clips["walk"] = make_clip(WALK_TIME, 40, walk)

    def flop(phase):
        """Held fast: it curls as far as it can, which is not into a ball, eases a little and curls again; the legs wave."""
        pose, curl = Pose(), 0.84 + 0.16 * sine(phase, 2, 30)
        pose.held = True
        pose.shift = np.array([0.004 * sine(phase, 1), 0.135 + 0.022 * curl, 0])
        pose.turn = tilt(-9 + 1.5 * sine(phase, 1, 40), 3 * sine(phase, 1, 80))
        pose.bends = {"front": tilt(-19 * curl, 0, 2 * sine(phase, 1, 30)), "back": tilt(20 * curl), "pleon": tilt(24 * curl), "tail_fan": tilt(20 * (0.80 + 0.20 * sine(phase, 2, 70)))}
        for name, side in SIDES:
            for number in LEGS:
                lag = -70 * number + 150 * (side > 0)
                wave, lift = sine(phase, 2, lag), sine(phase, 2, lag + 90)
                pose.feet[f"leg_{name}_{number}"] = (side * (0.010 * lift - 0.004), 0.004 + 0.016 * lift, 0.030 * wave - (0.020 if number == 7 else 0))
            pose.feelers[side] = feel(side, 12 + 10 * sine(phase, 2, 80 * side), 18 + 6 * sine(phase, 2, 60 * side), 14 * sine(phase, 2, 80 * side + 60))
        return pose
    clips["flop"] = make_clip(2.4, 48, flop)
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    isopod = build()
    print(f"{len(isopod.faces())} faces, {isopod.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", isopod.json(bounds=(0.6, 0.4, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(isopod) if args.layout else paint(isopod)))
    check_layout(isopod)
