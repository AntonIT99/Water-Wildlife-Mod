"""European spiny lobster (Palinurus elephas): model, texture and animations.

    python tools/species/european_spiny_lobster.py            writes the three asset files
    python tools/species/european_spiny_lobster.py --layout   writes a texture that shows the layout instead

An adult of 36 cm from between the horns over its eyes to the end of the tail fan at real size, 16 units to the block, so
5.76 units. It stands on the ground, y = 0. It has no claws: five pairs of walking legs with simple tips, the first a little
stouter, and in place of claws two heavy, spiny antennae that are longer than the body.

All measures below are shares of that length: x to the side, y up, and z from between the horns backwards, so that horns and
antennae lie at negative z; `place` turns them into units of the model. The build follows the noble crayfish: limbs are chains
of stiff pieces, the animations say where the feet are, and `Leg.solve` finds the joints. The rings of the tail overlap like
roof tiles and are hinged just under the back, so that they stay closed there when the tail curls under the body.

The sexes look alike from above: only the feet of the last pair of legs and the openings beneath differ.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "european_spiny_lobster"
WIDTH, HEIGHT = 512, 256
LENGTH = 5.76
DENSITY = 250               # texels to the length of the animal
SIDES = (("left", -1), ("right", 1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, z):
    return LENGTH * np.array([x, y, z - 0.5])


def flipped(p, side):
    return np.asarray(p, float) * (side, 1, 1)


def add_pair(mesh, island, points, uvs, attrs=None, inside=None, outward=None, far=False):
    """A face and its mirror image, which shows the same texels."""
    for side in (1, -1):
        mesh.add([place(*flipped(p, side)) for p in points], uvs, island=island, attrs=attrs, mirrored=far or side < 0,
                 inside=None if inside is None else place(*inside), outward=None if outward is None else flipped(outward, side))


def arcs(ring):
    """How far from the middle of the back each point of a half ring lies, along the skin."""
    ring = np.asarray(ring, float)
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1])))])


# Small parts of one colour or a simple run of colours: corner and size on the texture.
PATCHES = {"eye": (494, 3, 14, 14), "spike": (484, 3, 7, 14), "feeler": (108, 98, 262, 6), "thread": (376, 98, 100, 5), "jaw": (468, 22, 12, 44), "paddle": (484, 22, 12, 18)}


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


# ---------------------------------------------------------------------------------------------
# Carapace: nearly a cylinder. Half rings from the middle of the back over shoulder and side to the middle below.

AXIS = 0.165                # height of its middle


def shell_ring(z, wide, top, low, lean=0.0):
    """`lean` moves the lower points of a ring backwards."""
    high, deep = top - AXIS, AXIS - low
    return [(0, top, z), (0.52 * wide, AXIS + 0.87 * high, z), (0.90 * wide, AXIS + 0.44 * high, z + 0.2 * lean), (wide, AXIS - 0.12 * deep, z + 0.5 * lean),
            (0.76 * wide, AXIS - 0.80 * deep, z + lean), (0, low, z + lean)]


SHELL = np.array([shell_ring(0.004, 0.071, 0.226, 0.118, 0.020), shell_ring(0.060, 0.096, 0.246, 0.092, 0.012), shell_ring(0.150, 0.109, 0.263, 0.076),
                  shell_ring(0.225, 0.114, 0.267, 0.070), shell_ring(0.310, 0.118, 0.270, 0.070), shell_ring(0.390, 0.108, 0.257, 0.080)])
MUZZLE = (0, 0.172, 0.018)  # between the antennae
SHELL_CORNER, FACE_CORNER = (3, 3), (218, 66)
GROOVE_AT = 0.205           # where the pale groove crosses the back


def shell_uv(z, s):
    return SHELL_CORNER[0] + z * DENSITY, SHELL_CORNER[1] + s * DENSITY


def add_shell(mesh, rings=range(6), points=range(6), far=False):
    rings, points = list(rings), list(points)
    for i, j in zip(rings, rings[1:]):
        for k, m in zip(points, points[1:]):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            attrs = [(SHELL[a][b][2], arcs(SHELL[a])[b], SHELL[a][b][1]) for a, b in corners]
            add_pair(mesh, "shell", [SHELL[a][b] for a, b in corners], [shell_uv(z, s) for z, s, _ in attrs], attrs, inside=(0, AXIS, SHELL[[i, j], :, 2].mean()), far=far)
    a = SHELL[0]
    faces = [[a[0], a[2], a[4], a[5]]] if far else [[a[0], a[1], a[2], MUZZLE], [MUZZLE, a[2], a[3], a[4]], [MUZZLE, a[4], a[5]]]
    for face in faces:
        add_pair(mesh, "face", face, [(FACE_CORNER[0] + p[0] * DENSITY, FACE_CORNER[1] + (0.230 - p[1]) * DENSITY) for p in face], [(p[0], p[1]) for p in face],
                 outward=(0, 0, -1), far=far)


def on_shell(z, k):
    """A point of the carapace, `k` points down its side, and the direction away from the middle there."""
    low = int(min(np.floor(k), 4))
    line_ = SHELL[:, low] + (k - low) * (SHELL[:, low + 1] - SHELL[:, low])
    p = np.array([np.interp(z, line_[:, 2], line_[:, c]) for c in range(3)])
    return p, unit((p[0], p[1] - AXIS, 0))


# The largest spines, which are modelled: behind each horn a row, and one down the cheek. All others are painted.
SPINES = [(0.082, 0.92, 1.15), (0.128, 0.86, 1.05), (0.176, 0.84, 0.9), (0.050, 2.35, 1.0), (0.098, 2.10, 1.05), (0.150, 2.05, 0.9)]


def add_spike(mesh, foot, out, ahead, wide, long, high, side):
    """A thorn that leans forwards: three faces to a point."""
    foot, out, ahead = np.asarray(foot, float), unit(out), unit(ahead)
    across = unit(np.cross(out, ahead))
    left, right, back = foot + wide * across + 0.25 * long * ahead, foot - wide * across + 0.25 * long * ahead, foot - 0.45 * long * ahead
    tip, middle = foot + long * ahead + high * out, foot + 0.2 * long * ahead + 0.2 * high * out
    for a, b in ((left, back), (back, right), (right, left)):
        mesh.add([place(*flipped(p, side)) for p in (a - 0.003 * out, b - 0.003 * out, tip)], patch("spike", [(0, 1), (1, 1), (0.5, 0)]),
                 inside=place(*flipped(middle, side)), island="spike", mirrored=True)


#       inner and outer corner at the root, the corner beneath, and the point
HORN = [(0.026, 0.243, 0.046), (0.082, 0.216, 0.056), (0.058, 0.203, 0.044), (0.070, 0.268, -0.062)]
HORN_PATCH = (376, 108, 28, 15)


def add_horn(mesh, side, far=False):
    """The strong flattened triangle over the eye, its lower edge toothed."""
    inner, outer, under, tip = (np.array(p) for p in HORN)
    x, y, w, h = HORN_PATCH
    spot = {"inner": (x + 0.5, y + 0.5), "outer": (x + 0.5, y + h - 0.5), "tip": (x + w - 0.5, y + 0.62 * h)}
    uv, attrs = [spot[n] for n in ("inner", "outer", "tip")], [(0, 0), (0, 1), (1, 0.62)]
    middle = place(*flipped((inner + outer + under + tip) / 4, side))
    own = side > 0 and not far
    mesh.add([place(*flipped(p, side)) for p in (inner, outer, tip)], uv, attrs=attrs, inside=middle, island="horn", mirrored=not own)
    if far:
        return
    for a, b in ((outer, under), (under, inner)):
        mesh.add([place(*flipped(p, side)) for p in (a, b, tip)], uv, inside=middle, island="horn", mirrored=True)
    for share, size in ((0.20, 0.021), (0.46, 0.018), (0.71, 0.013)):  # teeth
        a, b = outer + (share - 0.10) * (tip - outer), outer + (share + 0.11) * (tip - outer)
        point = (a + b) / 2 + size * unit((0.75, -0.15, -1.0))
        mesh.add([place(*flipped(p, side)) for p in (a, b, point)], patch("spike", [(0, 0.8), (1, 0.8), (0.5, 0)]), outward=(side * 0.3, 1, 0), island="spike", mirrored=True)


EYE_ROOT, EYE_TIP = np.array([0.046, 0.196, 0.020]), np.array([0.100, 0.207, -0.012])


def ring_about(point, along, radius, turns):
    """`turns` in degrees from the upper side towards the right as seen along the limb."""
    along = unit(along)
    up = unit(np.array([0, 1.0, 0]) - along * along[1])
    across = np.cross(along, up)
    return np.array([point + radius * (np.cos(t) * up + np.sin(t) * across) for t in np.radians(turns)])


def add_eye(mesh, side, far=False):
    """A dark ball on a short stalk, under the horn."""
    foot, tip = place(*flipped(EYE_ROOT, side)), place(*flipped(EYE_TIP, side))
    along, middle = tip - foot, (foot + 2 * tip) / 3
    turns = (45, 135, 225, 315) if far else range(0, 360, 60)
    n = len(turns)
    rings = [ring_about(foot + share * along, along, radius * LENGTH, turns) for share, radius in ((0.24, 0.012), (0.68, 0.025), (1.04, 0.014))]
    for i in range(n):
        j = (i + 1) % n
        if not far:
            mesh.add([rings[0][i], rings[0][j], rings[1][j], rings[1][i]], patch("eye", [(0, 1), (1, 1), (1, 0.5), (0, 0.5)]), inside=middle, island="eye", mirrored=True)
        if not far or i in (0, 3):
            mesh.add([rings[1][i], rings[1][j], rings[2][j], rings[2][i]], patch("eye", [(0, 0.5), (1, 0.5), (0.85, 0.3), (0.15, 0.3)]), inside=foot, island="eye", mirrored=True)
    if far:
        mesh.add(rings[2], patch("eye", [(0.05, 0.0), (0.95, 0.0), (0.95, 0.42), (0.05, 0.42)]), outward=along, island="eye", mirrored=True)
    else:
        for four, places in (((0, 1, 2, 3), [(0.5, 0), (1, 0.12), (1, 0.32), (0.5, 0.42)]), ((3, 4, 5, 0), [(0.5, 0.42), (0, 0.32), (0, 0.12), (0.5, 0)])):
            mesh.add([rings[2][k] for k in four], patch("eye", places), outward=along, island="eye", mirrored=True)


# The great antenna: three stout spiny segments, then the whip.
STEM = [np.array(p) for p in ((0.045, 0.160, 0.034), (0.052, 0.168, -0.060), (0.071, 0.186, -0.135), (0.104, 0.206, -0.200))]
STEM_RADII = (0.036, 0.040, 0.036, 0.021)
WHIP = [STEM[3], np.array((0.196, 0.282, -0.420)), np.array((0.345, 0.352, -0.690)), np.array((0.500, 0.385, -0.915)), np.array((0.640, 0.395, -1.090))]
WHIP_RADII = (0.0185, 0.0150, 0.0110, 0.0070)
STEM_CORNER, STEM_BREADTH = (402, 3), 60
STEM_THORNS = [(0.30, 80, 1.0), (0.62, 95, 1.1), (0.90, 75, 0.9), (0.45, 5, 0.85), (0.80, -20, 0.85), (0.70, 180, 0.8)]


def spread(points):
    """How far along a chain of points each lies, from 0 to 1."""
    way = np.concatenate([[0.0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(points, points[1:])])])
    return way / way[-1]


def add_antenna(model, side):
    name = f"antenna_{'right' if side > 0 else 'left'}"
    stem, whip = [place(*flipped(p, side)) for p in STEM], [place(*flipped(p, side)) for p in WHIP]
    root, tip = model.bone(name, "body", stem[0]), model.bone(f"{name}_tip", name, stem[3])
    far_root, far_tip = model.far[name], model.far[f"{name}_tip"] = Mesh(), Mesh()

    def way(points, i):
        return unit(points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)])
    long = sum(np.linalg.norm(b - a) for a, b in zip(STEM, STEM[1:]))
    spots, corner = spread(STEM) * long, STEM_CORNER

    def skin(mesh, turns, chosen, far=False):
        rings = [ring_about(stem[i], way(stem, i), STEM_RADII[i] * LENGTH, turns) for i in chosen]
        n = len(turns)
        for a, b, ring, after in zip(chosen, chosen[1:], rings, rings[1:]):
            for k in range(n):
                m = (k + 1) % n
                ends = [(a, k), (b, k), (b, k + 1), (a, k + 1)]
                mesh.add([ring[k], after[k], after[m], ring[m]], [(corner[0] + spots[i] * DENSITY, corner[1] + q / n * STEM_BREADTH) for i, q in ends], inside=(stem[a] + stem[b]) / 2,
                         island="stem", attrs=[(spots[i] / long, q / n) for i, q in ends], mirrored=far or side < 0)
    turns = side * np.array([-36, 36, 108, 180, 252])
    skin(root, turns, (0, 1, 2, 3))
    skin(far_root, side * np.array([-45, 45, 135, 225]), (0, 2, 3), far=True)
    for share, turn, size in STEM_THORNS:
        at = np.array([np.interp(share, spots / long, [p[c] for p in STEM]) for c in range(3)])
        i = 0 if share < 0.42 else 1 if share < 0.75 else 2
        ahead, radius = unit(STEM[i + 1] - STEM[i]), np.interp(share, spots / long, STEM_RADII)
        foot = ring_about(at, ahead, 0.84 * radius, [turn])[0]
        add_spike(root, foot, foot - at, ahead, 0.008 * size, 0.022 * size, 0.024 * size, side)
    # the whip
    marks = spread(WHIP)
    rings = [ring_about(whip[i], way(whip, i) if i else whip[1] - whip[0], r * LENGTH, (0, 120, 240)) for i, r in enumerate(WHIP_RADII)]
    for i in range(4):
        for k in range(3):
            m = (k + 1) % 3
            if i < 3:
                points, places = [rings[i][k], rings[i + 1][k], rings[i + 1][m], rings[i][m]], [(marks[i], 0), (marks[i + 1], 0), (marks[i + 1], 1), (marks[i], 1)]
            else:
                points, places = [rings[i][k], whip[4], rings[i][m]], [(marks[i], 0), (1, 0.5), (marks[i], 1)]
            tip.add(points, patch("feeler", places), inside=(whip[i] + whip[i + 1]) / 2, island="feeler", mirrored=True)
    for a, b, wide in ((0, 2, (0.016, 0.012)), (2, 4, (0.012, 0.007))):  # from afar flat, and wide enough to be seen
        across = LENGTH * unit(np.cross(whip[b] - whip[a], (0, 1, 0)) / LENGTH + (0, 0.7, 0))
        far_tip.add([whip[a] - wide[0] * across, whip[b] - wide[1] * across, whip[b] + wide[1] * across, whip[a] + wide[0] * across],
                    patch("feeler", [(marks[a], 0), (marks[b], 0), (marks[b], 1), (marks[a], 1)]), outward=(0, 1, 0), island="feeler", mirrored=True)
    add_antennule(model, side)


ANTENNULE = [np.array(p) for p in ((0.014, 0.146, 0.010), (0.022, 0.118, -0.165), (0.060, 0.150, -0.285))]
FORKS = [np.array(p) for p in ((0.096, 0.186, -0.375), (0.106, 0.146, -0.365))]


def add_antennule(model, side):
    """Slender and stiff like a leg, between the great antennae, with two short whips at the end."""
    points = [place(*flipped(p, side)) for p in ANTENNULE]
    body, far = model.mesh("body"), model.far["body"]
    rings = [ring_about(p, d, r * LENGTH, (0, 120, 240)) for p, d, r in zip(points, (points[1] - points[0], points[2] - points[0], points[2] - points[1]), (0.0085, 0.0085, 0.0060))]
    marks = (0, 0.45, 0.78, 1)
    for i in range(2):
        for k in range(3):
            m = (k + 1) % 3
            body.add([rings[i][k], rings[i + 1][k], rings[i + 1][m], rings[i][m]], patch("thread", [(marks[i], 0), (marks[i + 1], 0), (marks[i + 1], 1), (marks[i], 1)]),
                     inside=(points[i] + points[i + 1]) / 2, island="thread", mirrored=True)
    for end in FORKS:
        end = place(*flipped(end, side))
        body.add([rings[2][0], rings[2][1 if side > 0 else 2], end], patch("thread", [(marks[2], 0), (marks[2], 1), (1, 0.5)]), outward=(0, 1, 0), island="thread", mirrored=True)
    half = np.array([0.008 * LENGTH, 0, 0])
    far.add([points[0] - half, points[1] - half, points[1] + half, points[0] + half], patch("thread", [(0, 0), (0.42, 0), (0.42, 1), (0, 1)]), outward=(0, 1, 0), island="thread", mirrored=True)
    far.add([points[1] - half, points[1] + half, place(*flipped(sum(FORKS) / 2, side))], patch("thread", [(0.5, 0), (0.5, 1), (0.74, 0.5)]), outward=(0, 1, 0), island="thread", mirrored=True)


def add_jaws(mesh):
    """The outermost pair of mouthparts: like a short leg, folded forwards under the head."""
    for _, side in SIDES:
        rows = [[(0.008, 0.088, 0.170), (0.040, 0.090, 0.170), (0.026, 0.056, 0.170)], [(0.010, 0.112, 0.036), (0.038, 0.114, 0.036), (0.026, 0.082, 0.032)]]
        rows = [[place(*flipped(p, side)) for p in row] for row in rows]
        tip = place(*flipped((0.020, 0.072, -0.034), side))
        for k, m in ((1, 2), (2, 0)):
            mesh.add([rows[0][k], rows[0][m], rows[1][m], rows[1][k]], patch("jaw", [(0, 1), (1, 1), (1, 0.42), (0, 0.42)]), outward=((1 if k == 1 else -1) * side, -0.8, 0), island="jaw", mirrored=True)
        for k, m in ((0, 1), (1, 2), (2, 0)):
            mesh.add([rows[1][k], rows[1][m], tip], patch("jaw", [(0, 0.4), (1, 0.4), (0.5, 0)]), inside=np.mean([*rows[1], tip], axis=0), island="jaw", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Tail: six rings, three on each bone, and the fan. For each border between two rings where it lies, half its width and
# the height of its back.

RINGS = np.array([(0.390, 0.103, 0.252), (0.458, 0.105, 0.253), (0.524, 0.104, 0.246), (0.589, 0.100, 0.233), (0.652, 0.094, 0.215), (0.714, 0.086, 0.193), (0.784, 0.074, 0.164)])
OVERLAP, TUCKED = 0.018, 0.93
RING_CORNER, RING_STEP, RING_LONG, UNDER_CORNER = (108, 3), 22.5, 19.0, (108, 62)
PLATE = 0.152               # how far the pointed side plates hang below the back


def ring_points(i, front):
    """Half a ring: middle of the back, two points on its round shoulder, side, and the line from which the pointed side plates are cut."""
    z, w, top = RINGS[i]
    if front:
        z, w, top = z - OVERLAP, w * TUCKED, top - 0.007
    low = top - PLATE * (0.95 if front else 1) * np.interp(i, (4, 6), (1, 0.80))
    return np.array([(0, top, z), (0.54 * w, top - 0.013, z), (0.90 * w, top - 0.047, z), (w, top - 0.090, z), (1.06 * w, low, z)])


def add_ring(mesh, first, last, points=(0, 1, 2, 3, 4), far=False):
    front, back = ring_points(first, True), ring_points(last, False)
    if far:  # three rings in one: without the overlap the spots stay evenly spaced
        front = front + (0, 0, OVERLAP)
    for k, m in zip(points, points[1:]):
        # the picture runs evenly round the ring, so that the borders between its stripes stay level
        s = 0.5 * (arcs(front) + arcs(back))
        attrs = [(first, 0, s[k], k), (last - 1, 1, s[k], k), (last - 1, 1, s[m], m), (first, 0, s[m], m)]
        middle = (front.mean(axis=0) + back.mean(axis=0)) / 2 * (0, 1, 1)
        uvs = [(RING_CORNER[0] + ring * RING_STEP + t * RING_LONG, RING_CORNER[1] + v * DENSITY) for ring, t, v, _ in attrs]
        add_pair(mesh, "tail", [front[k], back[k], back[m], front[m]], uvs, attrs, inside=middle, far=far)


def add_under(mesh, first, last):
    ends = [RINGS[first], RINGS[last]]
    points = [(0, ends[0][2] - 0.128, ends[0][0] - 0.01), (0, ends[1][2] - 0.110, ends[1][0]), (0.95 * ends[1][1], ends[1][2] - 0.098, ends[1][0]), (0.92 * ends[0][1], ends[0][2] - 0.112, ends[0][0] - 0.01)]
    add_pair(mesh, "under", points, [(UNDER_CORNER[0] + (z - 0.375) * DENSITY, UNDER_CORNER[1] + x * DENSITY) for x, _, z in points], [(z, x) for x, _, z in points], outward=(0, -1, 0))
    for i in range(first, last):  # a small swimming leg on each side of every ring but the first
        if i:
            z, w, top = RINGS[i] + 0.5 * (RINGS[min(i + 1, 6)] - RINGS[i])
            y = top - 0.116
            add_pair(mesh, "paddle", [(0.34 * w, y, z - 0.012), (0.80 * w, y, z - 0.012), (0.74 * w, y - 0.036, z + 0.032), (0.40 * w, y - 0.034, z + 0.036)], patch("paddle", [(0, 0), (1, 0), (1, 1), (0, 1)]), outward=(0, -1, -0.5), far=True)


# Plates of the fan, each from its root to its end: corner on the texture, corners of the plate in space, and their
# places in the plane of the plate (along it, across it). The outer ones are bent along the middle.
FAN = {"telson": ((246, 3), [(0, 0.156, 0.768), (0.046, 0.146, 0.768), (0.056, 0.046, 0.982), (0, 0.054, 0.990)]),
       "inner": ((266, 3), [(0.018, 0.136, 0.786), (0.060, 0.130, 0.778), (0.134, 0.032, 0.962), (0.050, 0.038, 1.002)]),
       "outer": ((302, 3), [(0.040, 0.126, 0.786), (0.078, 0.116, 0.768), (0.196, 0.022, 0.900), (0.118, 0.026, 0.978)])}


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
        if name != "telson" and not far:
            a, b = [np.stack([v[0] + 0.5 * (v[1] - v[0]), v[3] + 0.5 * (v[2] - v[3])]) for v in (points, uvs)]
            a = a + (0, 0.011, 0)
            quads = [(np.stack([points[0], a[0], a[1], points[3]]), np.stack([uvs[0], b[0], b[1], uvs[3]]), np.array([(0, 0), (0, 0.5), (1, 0.5), (1, 0)])),
                     (np.stack([a[0], points[1], points[2], a[1]]), np.stack([b[0], uvs[1], uvs[2], b[1]]), np.array([(0, 0.5), (0, 1), (1, 1), (1, 0.5)]))]
        for p, uv, at in quads:
            add_pair(mesh, name, p, [tuple(c) for c in uv], [tuple(c) for c in at], outward=(0, 1, 0.2), far=far)


# ---------------------------------------------------------------------------------------------
# Legs.

def add_tube(mesh, island, rings, spots, corner, breadth, first, far=False):
    """Skin over rings of three corners, the first of them the upper edge. `spots` says how far along the limb
    each ring lies on the texture; across, the picture runs from the upper edge to the lower one, the same on both sides."""
    faces = [(0, 1, 0, 0.9), (0, 2, 0, 0.9)] if far else [(0, 1, 0, 0.8), (1, 2, 0.8, 1), (2, 0, 0.8, 0)]
    for i in range(len(rings) - 1):
        middle = (rings[i].mean(axis=0) + rings[i + 1].mean(axis=0)) / 2
        for number, (k, m, q, r) in enumerate(faces):
            ends = [(i, k, q), (i + 1, k, q), (i + 1, m, r), (i, m, r)]
            mesh.add([rings[a][c] for a, c, _ in ends], [(corner[0] + spots[a] * DENSITY, corner[1] + v * breadth) for a, _, v in ends], inside=middle, island=island,
                     attrs=[(spots[a], v) for a, _, v in ends], mirrored=bool(not first or number >= 2 or far))


#        hip                    knee                   foot
LEGS = {1: ((0.056, 0.106, 0.176), (0.138, 0.158, 0.046), (0.182, 0, -0.082)),
        2: ((0.066, 0.104, 0.222), (0.208, 0.184, 0.114), (0.304, 0, 0.020)),
        3: ((0.070, 0.103, 0.268), (0.236, 0.196, 0.226), (0.364, 0, 0.192)),
        4: ((0.068, 0.103, 0.314), (0.228, 0.190, 0.348), (0.350, 0, 0.402)),
        5: ((0.058, 0.106, 0.356), (0.182, 0.178, 0.452), (0.274, 0, 0.572))}
STOUT = {1: 1.38, 2: 1.05, 3: 1.0, 4: 1.0, 5: 0.92}
LEG_BREADTH = 12
UPPER_LONG, LOWER_SPOTS = 0.205, (0.0, 0.050, 0.165, 0.235)
LEG_CORNERS = {n: ((3, 112 + 16 * (n - 1)), (60, 112 + 16 * (n - 1))) for n in LEGS}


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
    stout = STOUT[leg.number]

    def wedge(point, along, over, high, wide):
        over = unit(over - along * np.dot(over, along))
        side = np.cross(along, over)
        high, wide = high * s * stout, wide * s * stout
        return np.array([point + high * over, point + wide * side - 0.8 * high * over, point - wide * side - 0.8 * high * over])
    upper = [wedge(leg.hip, a, up, 0.0150, 0.0135), wedge(leg.knee + 0.003 * s * a, a, up, 0.0165, 0.0140)]
    # the short wrist bends with the shin, which is a little bowed and ends in a plain point
    lower = [wedge(leg.knee - 0.008 * s * b, unit(a + 1.2 * b), bow, 0.0170, 0.0145), wedge(leg.knee + 0.23 * leg.shin * b + 0.008 * s * bow, b, bow, 0.0125, 0.0110),
             wedge(leg.knee + 0.70 * leg.shin * b + 0.008 * s * bow, b, bow, 0.0125, 0.0105)]
    thigh, shin = model.bone(leg.name, "body", leg.hip), model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    corners, own = LEG_CORNERS[leg.number], leg.side > 0
    islands = f"upper_{leg.number}", f"lower_{leg.number}"
    add_tube(thigh, islands[0], upper, (0.0, UPPER_LONG), corners[0], LEG_BREADTH, own)
    tip = np.repeat([leg.foot], 3, axis=0)
    add_tube(shin, islands[1], lower + [tip], LOWER_SPOTS, corners[1], LEG_BREADTH, own)
    thigh, shin = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()
    add_tube(thigh, islands[0], upper, (0.0, UPPER_LONG), corners[0], LEG_BREADTH, False, far=True)
    blunt = leg.foot + 0.35 * (lower[2] - lower[2].mean(axis=0)) + (0, 0.004 * s, 0)  # a point would vanish from afar
    add_tube(shin, islands[1], [lower[0], blunt], (0.0, LOWER_SPOTS[-1]), corners[1], LEG_BREADTH, False, far=True)


BODY = place(0, 0.165, 0.26)     # what the body turns about
HINGES = {"tail_1": (0, 0.222, 0.392), "tail_2": (0, 0.204, 0.584), "tail_fan": (0, 0.146, 0.778)}


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", BODY)
    far = model.far["body"] = Mesh()
    add_shell(body)
    add_jaws(body)
    add_shell(far, (0, 1, 3, 5), (0, 1, 2, 4, 5), far=True)
    for _, side in SIDES:
        add_horn(body, side)
        add_horn(far, side, far=True)
        for z, k, size in SPINES:
            foot, out = on_shell(z, k)
            add_spike(body, foot, out, (0.05, 0.05, -1), 0.009 * size, 0.026 * size, 0.022 * size, side)
    for bone, parent, first, last in (("tail_1", "body", 0, 3), ("tail_2", "tail_1", 3, 6)):
        mesh, far = model.bone(bone, parent, place(*HINGES[bone])), model.far.setdefault(bone, Mesh())
        for i in range(first, last):
            add_ring(mesh, i, i + 1)
        add_under(mesh, first, last)
        add_ring(far, first, last, (0, 1, 2, 4), far=True)
    add_fan(model.bone("tail_fan", "tail_2", place(*HINGES["tail_fan"])))
    add_fan(model.far.setdefault("tail_fan", Mesh()), far=True)
    for name, side in SIDES:
        add_eye(model.bone(f"eye_{name}", "body", place(*flipped(EYE_ROOT, side))), side)
        add_eye(model.far.setdefault(f"eye_{name}", Mesh()), side, far=True)
        add_antenna(model, side)
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side))
    return model


# ---------------------------------------------------------------------------------------------
# Painting.

PLUM = [(48, 20, 28), (74, 28, 38), (100, 38, 48), (126, 52, 56), (154, 80, 72)]
SAND = [(92, 58, 42), (124, 82, 58), (152, 106, 74), (176, 130, 92), (198, 156, 114)]
STOPS = [0.05, 0.30, 0.52, 0.76, 0.98]
YELLOW, CREAM, ORANGE = (232, 196, 116), (238, 218, 172), (206, 116, 44)


def line(x, y, points, width):
    """1 on a stroke, fading to 0 at its edge."""
    return step(width, 0.35 * width, polyline_distance(x, y, points)[0])


def grain_of(x, y, seed, scale=1.0):
    return cell_random(np.floor(x * DENSITY * scale), np.floor(y * DENSITY * scale), seed)


def thorns(z, s, long, wide, seed):
    """Painted spines in staggered rows: for each texel how far along the nearest one it lies, from its pale point in
    front (-1) to its dark root (1), how far to its side, and a random number of that spine."""
    x, y = z * DENSITY / long, s * DENSITY / wide
    row = np.floor(y)
    column = np.floor(x + 0.5 * (row % 2))
    chance = cell_random(column, row, seed)
    middle_x = column + 0.5 - 0.5 * (row % 2) + 0.30 * (cell_random(column, row, seed + 1) - 0.5)
    middle_y = row + 0.5 + 0.30 * (cell_random(column, row, seed + 2) - 0.5)
    return (x - middle_x) * long, (y - middle_y) * wide, chance


def paint_shell(m):
    """Sandy brown and rough behind the groove, plum with yellow marks before it, both set with dark spines that have pale points."""
    z, s, y = m[..., 0], m[..., 1], m[..., 2]
    cloud = 0.6 * noise(z * 16 + 3, s * 16, 5) + 0.4 * noise(z * 40, s * 40 + 7, 6)
    groove = GROOVE_AT - 0.35 * np.clip(s - 0.03, 0, 0.12) + 0.008 * (noise(s * 30, z * 0 + 2, 9) - 0.5)
    front = step(0.010, -0.010, z - groove)
    colour = mix(ramp(0.46 + 0.6 * (cloud - 0.5), STOPS, SAND), ramp(0.50 + 0.8 * (cloud - 0.5), STOPS, PLUM), 0.90 * front)
    # the back is redder than the sides
    colour = mix(colour, (112, 50, 46), 0.34 * (1 - front) * step(0.10, 0.03, s))
    colour = mix(colour, (196, 154, 112), 0.35 * (1 - front) * step(0.10, 0.15, s))
    # cheek: pale streaks below the eye, running back
    for points in ([(0.012, 0.100), (0.060, 0.112), (0.110, 0.122)], [(0.030, 0.134), (0.080, 0.146), (0.150, 0.150)], [(0.085, 0.092), (0.130, 0.086)]):
        colour = mix(colour, CREAM, 0.70 * line(z, s, points, 0.0095))
    colour = mix(colour, YELLOW, 0.55 * front * (noise(z * 34, s * 34, 12) > 0.66) * step(0.01, 0.03, s))
    # the groove
    colour = mix(colour, (70, 34, 32), 0.55 * step(0.012, 0.005, np.abs(z - groove - 0.007)) * step(0.165, 0.14, s))
    colour = mix(colour, (222, 184, 128), 0.75 * step(0.0085, 0.004, np.abs(z - groove)) * step(0.165, 0.14, s))
    # spines: large ones before the groove, close small ones behind it
    side = step(0.17, 0.13, s)
    for long, wide, seed, where, radius in ((11, 9, 21, front, 2.3), (8, 7, 27, 1 - front, 1.75)):
        dx, dy, chance = thorns(z, s, long, wide, seed)
        body = (np.hypot(dx * 0.75, dy) < radius) & (chance > 0.18)
        shade = (np.hypot((dx - 1.4) * 0.70, dy) < radius + 0.4) & (chance > 0.18)
        point = (np.hypot(dx + 0.95 * radius, dy) < 0.62 * radius) & (chance > 0.18)
        colour = mix(colour, (62, 28, 30), 0.42 * where * side * shade)
        colour = mix(colour, (122, 44, 40), 0.72 * where * side * body)
        colour = mix(colour, (226, 184, 126), (0.72 if seed == 21 else 0.55) * where * side * point)
    # below: pale skin between the legs, with a dark plate at each pair
    pale = step(0.108, 0.088, y + 0.012 * (noise(z * 30, s * 30, 9) - 0.5))
    colour = mix(colour, mix(np.full((*z.shape, 3), (208, 164, 118)), (166, 106, 78), noise(z * 22, s * 22, 10)), 0.85 * pale)
    for at in (0.176, 0.222, 0.268, 0.314, 0.356):
        colour = mix(colour, (118, 52, 46), 0.6 * pale * step(0.008, 0.003, np.abs(z - at - 0.022)))
    # hind edge: a smooth dark band with a pale brim
    colour = mix(colour, (96, 40, 44), 0.7 * step(0.366, 0.372, z) * (1 - pale))
    colour = mix(colour, (218, 176, 122), 0.7 * step(0.381, 0.385, z) * (1 - pale))
    # front edge between the horns
    colour = mix(colour, (70, 26, 40), 0.6 * step(0.016, 0.006, z) * step(0.08, 0.05, s))
    grain = grain_of(z, s, 13)
    return colour + ((grain > 0.84) * 9.0 - (grain < 0.14) * 7.0)[..., None]


def paint_face(m):
    """Between the antennae: plum, with the violet plate that carries them."""
    x, y = m[..., 0], m[..., 1]
    colour = mix(np.full((*x.shape, 3), PLUM[1]), PLUM[3], noise(x * 60, y * 60, 21))
    colour = mix(colour, (124, 84, 128), 0.6 * step(0.022, 0.014, np.hypot(x, 0.8 * (y - 0.196))))
    colour = mix(colour, CREAM, 0.6 * (noise(x * 70, y * 70, 23) > 0.68))
    return mix(colour, (178, 122, 90), 0.7 * step(0.140, 0.125, y))


def paint_horn(m):
    """Plum, pale along the edges, and a yellow band before the dark point."""
    t, w = m[..., 0], m[..., 1]
    colour = ramp(0.40 + 0.5 * (noise(t * 6, w * 5, 25) - 0.5) + 0.15 * t, STOPS, PLUM)
    edge = np.minimum(w - 0.62 * t, 1 - 0.38 * t - w)
    colour = mix(colour, (228, 178, 122), 0.70 * step(0.14, 0.05, edge))
    colour = mix(colour, CREAM, 0.80 * step(0.10, 0.04, np.abs(t - 0.74)))
    return mix(colour, PLUM[1], 0.7 * step(0.86, 0.92, t))


def paint_tail(m):
    """Plum and smooth. Across each ring a pale furrow, on it a pair of pale yellow spots; side plates with pale points."""
    ring, t, s, k = np.rint(m[..., 0]).astype(int), m[..., 1], m[..., 2], m[..., 3]
    along = ring + t
    cloud = 0.6 * noise(along * 1.7, s * 18, 31) + 0.4 * noise(along * 4, s * 45, 32)
    colour = ramp(0.50 + 0.7 * (cloud - 0.5) + 0.10 * step(0.05, 0.0, s), STOPS, PLUM)
    colour = mix(colour, (122, 46, 72), 0.30 * step(0.04, 0.09, s))          # more violet down the side
    colour = mix(colour, (40, 16, 24), 0.60 * step(0.30, 0.10, t))              # under the ring before
    # the furrow with its fringe of hairs, and the hind edge
    colour = mix(colour, (58, 22, 32), 0.45 * step(0.09, 0.04, np.abs(t - 0.46)) * step(3.2, 2.7, k))
    colour = mix(colour, (176, 120, 90), 0.52 * step(0.050, 0.025, np.abs(t - 0.54)) * step(3.2, 2.7, k))
    colour = mix(colour, (192, 146, 104), 0.62 * step(0.92, 0.96, t))
    # the pale crest along the middle, broken at every ring
    colour = mix(colour, (178, 112, 88), 0.40 * step(0.008, 0.003, s) * step(0.54, 0.60, t))
    # the spots, and smaller ones where the side plates begin
    long = RING_LONG / DENSITY
    around = k + 0.25 * (cell_random(ring, 0, 36) - 0.5) - 1.42     # no two rings quite the same
    size = 0.92 + 0.22 * cell_random(ring, 1, 37) + 0.24 * (noise(along * 9, s * 90, 38) - 0.5)
    spot = np.hypot(t * long - 0.70 * long + 0.10 * around * 0.048, 0.72 * around * 0.048) / size
    colour = mix(colour, (72, 26, 34), 0.45 * step(0.0160, 0.0110, spot))
    colour = mix(colour, (244, 222, 156), 0.97 * step(0.0110, 0.0088, spot))
    colour = mix(colour, CREAM, 0.85 * step(0.0095, 0.006, np.hypot((t - 0.72) * long, (k - 2.98) * 0.045)))
    # side plates: each a point that leans back
    reach = np.where(t < 0.74, (t - 0.06) / 0.68, (1.02 - t) / 0.28)
    limit = 3.18 + 0.80 * np.clip(reach, 0, 1) ** 1.15
    inside = limit - k
    colour = mix(colour, (222, 158, 104), 0.75 * step(0.24, 0.10, inside) * (k > 3))
    colour = mix(colour, CREAM, 0.9 * step(3.55, 3.75, k))
    grain = grain_of(along * 0.076, s, 33)
    return colour + ((grain > 0.88) * 9.0 - (grain < 0.12) * 6.0)[..., None], inside > 0


def paint_under(m):
    """Reddish skin with a pale bar for each ring."""
    z, x = m[..., 0], m[..., 1]
    colour = mix(np.full((*z.shape, 3), (156, 82, 62)), (124, 56, 48), noise(z * 30, x * 30, 41))
    for at in RINGS[:, 0]:
        colour = mix(colour, (216, 172, 126), 0.75 * step(0.010, 0.004, np.abs(z - at)))
    return colour


def paint_fan(name):
    def painter(m):
        """A hard, spiny root, then soft and red with fine rays, darker towards the end, and a pale yellow fringe."""
        t, w = m[..., 0], m[..., 1]
        far = w if name == "telson" else np.abs(2 * w - 1)  # the middle plate is painted by halves
        seed = {"telson": 51, "inner": 53, "outer": 55}[name]
        cloud = noise(t * 6, w * 5, seed)
        colour = ramp(t + 0.10 * (cloud - 0.5), [0.0, 0.35, 0.60, 0.86, 1.0], [(112, 44, 50), (138, 56, 58), (160, 68, 66), (132, 46, 52), (140, 56, 56)])
        rays = 0.5 + 0.5 * np.sin(w * (24 if name == "telson" else 40))
        colour = mix(colour, (186, 98, 84), 0.28 * step(0.36, 0.50, t) * rays)
        # the hard root
        root = step(0.38, 0.32, t + 0.05 * (cloud - 0.5))
        colour = mix(colour, PLUM[2], 0.75 * root)
        spines = noise(t * 26, w * (6 if name == "telson" else 9), seed + 1)
        colour = mix(colour, (222, 172, 110), 0.80 * root * step(0.62, 0.72, spines) * step(0.06, 0.12, t))
        if name != "telson":
            colour = mix(colour, (218, 150, 92), 0.55 * step(0.16, 0.05, far) * step(0.55, 0.30, t))
        colour = mix(colour, (70, 26, 34), 0.5 * step(0.035, 0.012, np.abs(t - 0.37)))
        rounding = np.clip((t - 0.66) / 0.34, 0, 1)
        limit = np.sqrt(np.clip(1 - rounding ** 2.8, 0, 1)) * np.interp(t, (0, 0.3), (0.84, 1.0))
        inside = limit - far
        rim = np.minimum(0.6 * inside + 0.6 * step(0.75, 0.5, t), 1.02 - t)
        colour = mix(colour, (222, 192, 122), 0.88 * step(0.105, 0.055, rim))
        grain = cell_random(np.floor(t * 50), np.floor(w * 20), seed + 2)
        return colour + ((grain > 0.86) * 8.0)[..., None], inside > 0
    return painter


def paint_leg(number, upper):
    """Yellow-orange with dark red stripes lengthwise, broken at the joints; the first pair darker."""
    long, seed = (UPPER_LONG if upper else LOWER_SPOTS[-1]), 90 + number + 10 * upper

    def painter(m):
        s, q = m[..., 0], m[..., 1]
        way = s / long
        ground = ramp(q + 0.10 * (noise(s * 40, q * 3, seed) - 0.5), [0.0, 0.3, 0.7, 1.0], [(208, 112, 46), (226, 142, 62), (228, 156, 78), (230, 184, 120)])
        red = (104, 32, 30) if number == 1 else (128, 42, 32)
        reach = step(0.04, 0.12, way) * step(0.95, 0.86, way) if upper else step(0.27, 0.33, way) * step(0.90, 0.78, way)
        wobble = 0.05 * (noise(s * 50, q * 0 + 3, seed + 3) - 0.5)
        broad = 0.21 if number == 1 else 0.145
        colour = mix(ground, red, 0.90 * reach * step(broad, broad - 0.07, np.abs(q + wobble - 0.42)))
        colour = mix(colour, (150, 58, 34), 0.55 * reach * step(0.10, 0.04, q))
        if upper:
            colour = mix(colour, red, 0.65 * step(0.055, 0.03, np.abs(way - 0.94)) * (q < 0.6))
            colour = mix(colour, CREAM, 0.5 * step(0.08, 0.0, way))
        else:  # the wrist, its joint, and the reddish point
            colour = mix(colour, red, 0.75 * step(0.075, 0.045, np.abs(way - 0.11)) * step(0.70, 0.55, q))
            colour = mix(colour, (96, 34, 26), 0.55 * step(0.030, 0.012, np.abs(way - 0.235)))
            colour = mix(colour, (188, 74, 34), 0.75 * step(0.80, 0.96, way))
        return colour
    return painter


def paint_stem(m):
    """The stout root of the antenna: plum, thickly set with yellow grains and pale spines; soft joints between its three pieces."""
    t, q = m[..., 0], m[..., 1]
    x, y = t * 0.26, q * STEM_BREADTH / DENSITY
    colour = ramp(0.46 + 0.7 * (noise(x * 24, q * 8, 71) - 0.5), STOPS, PLUM)
    colour = mix(colour, (212, 146, 94), 0.80 * step(0.50, 0.66, noise(x * 40 + 5, q * 11, 72)))
    below = step(0.13, 0.05, np.abs(q - 0.5))
    colour = mix(colour, (198, 128, 82), 0.5 * below)
    dx, dy, chance = thorns(x, y, 7, 6, 73)
    colour = mix(colour, (62, 24, 30), 0.42 * (np.hypot((dx - 1.3) * 0.75, dy) < 1.9) * (chance > 0.30))
    colour = mix(colour, (232, 200, 142), 0.80 * (np.abs(dy) < 1.0) * (np.abs(dx + 0.8) < 1.0 + 0.6 * chance) * (chance > 0.30))
    for at in (0.395, 0.700):
        colour = mix(colour, (60, 24, 32), 0.75 * step(0.040, 0.018, np.abs(t - at - 0.020)))
        colour = mix(colour, (190, 104, 100), 0.80 * step(0.022, 0.010, np.abs(t - at + 0.008)))
    return mix(colour, (168, 66, 38), 0.75 * step(0.92, 0.97, t))


PAINTERS = {"shell": paint_shell, "face": paint_face, "horn": paint_horn, "tail": paint_tail, "under": paint_under, "stem": paint_stem, **{name: paint_fan(name) for name in FAN},
            **{f"upper_{n}": paint_leg(n, True) for n in LEGS}, **{f"lower_{n}": paint_leg(n, False) for n in LEGS}}


def paint_whip(t, q):
    """Red with pale bands, each with a thin red ring in it, and the many short joints as a fine shading."""
    colour = ramp(t, [0, 0.4, 1], [(158, 46, 30), (184, 66, 36), (202, 92, 52)])
    for at, half in ((0.10, 0.017), (0.225, 0.027), (0.365, 0.024), (0.50, 0.030), (0.64, 0.026), (0.78, 0.030), (0.91, 0.026)):
        colour = mix(colour, (240, 214, 156), 0.95 * step(half, half - 0.007, np.abs(t - at)))
        colour = mix(colour, (222, 148, 76), 0.80 * step(0.010, 0.006, np.abs(np.abs(t - at) - half - 0.010)))
    colour = mix(colour, colour * 0.80, np.floor(t * PATCHES["feeler"][2]) % 3 == 0)
    return mix(colour, colour * 1.10, step(0.5, 0.2, np.abs(q - 0.5)))


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"eye": ([0, 0.40, 0.55, 0.70, 0.80, 1], [(30, 24, 28), (40, 32, 36), (74, 58, 56), (52, 38, 38), (178, 128, 92), (150, 78, 66)]),
             "spike": ([0, 0.25, 0.55, 1], [(248, 232, 190), (236, 200, 142), (150, 62, 50), (96, 34, 38)]),
             "jaw": ([0, 0.36, 0.42, 0.7, 1], [(204, 98, 44), (222, 158, 82), (112, 40, 34), (150, 62, 44), (214, 168, 118)]),
             "paddle": ([0, 0.4, 1], [(184, 104, 74), (150, 60, 50), (216, 164, 112)])}
    for name, (stops, colours) in fills.items():
        x, y, w, h = PATCHES[name]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = ramp(np.linspace(0, 1, h), stops, colours)[:, None], True
    x, y, w, h = PATCHES["eye"]
    colour[y + 1:y + 3, x + 5:x + 7] = (134, 130, 140)  # a glint, so that the eye does not look like a hole
    x, y, w, h = PATCHES["feeler"]
    t, q = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = paint_whip(t, q), True
    x, y, w, h = PATCHES["thread"]
    t, q = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    threads = ramp(t, [0, 0.40, 0.44, 0.47, 0.52, 0.74, 0.78, 0.82, 1], [(196, 96, 44), (216, 120, 52), (140, 48, 34), (226, 160, 82), (212, 112, 48), (206, 100, 44), (134, 46, 34), (208, 98, 48), (222, 132, 72)])
    colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = threads, True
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
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, near {np.argwhere(count > 1)[:3].tolist()}"


# ---------------------------------------------------------------------------------------------
# Animations. A pose is given in the space of the model: where the body is and how it is turned, and where each foot
# stands. `rotations` makes from it what each bone does relative to its parent.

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
        self.eyes = {}
        self.feelers = {}  # for each side how the antenna is turned, and how its whip is bent
        self.tail = (0, 0, 0), 0  # how far each joint is bent under the body, and a turn to the side


def rotations(pose, legs):
    """What each bone does relative to its parent, as matrices."""
    result = {"body": pose.turn}
    for leg in legs:
        hip = BODY + LENGTH * pose.shift + pose.turn @ (leg.hip - BODY)
        thigh, shin = leg.solve(leg.foot + LENGTH * np.asarray(pose.feet.get(leg.name, (0, 0, 0)), float), hip)
        result[leg.name], result[f"{leg.name}_lower"] = pose.turn.T @ thigh, thigh.T @ shin
    for name, side in SIDES:
        result[f"eye_{name}"] = pose.eyes.get(side, np.eye(3))
        result[f"antenna_{name}"], result[f"antenna_{name}_tip"] = pose.feelers.get(side, (np.eye(3), np.eye(3)))
    bends, aside = pose.tail
    for bone, bend in zip(HINGES, bends):
        result[bone] = tilt(bend, 0, aside)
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
CRAWL_TIME, CRAWL_SPEED = 1.44, 0.15    # seconds for a step, lengths per second
DART_TIME, DART_SPEED = 0.56, 0.45


def animations():
    sine = animkit.sine
    clips = {}

    def feel(side, out=0.0, up=0.0, bend=0.0, lift=0.0):
        """The antenna turned outwards and up at its root, and once more where the whip begins."""
        return about((0, -side, 0), out) @ about((1, 0, 0), up), about((0, -side, 0), bend) @ about((1, 0, 0), lift)

    def idle(phase):
        """Standing, a little higher on its legs and more awake than at rest."""
        pose = Pose()
        pose.shift = np.array([0.004 * sine(phase), 0.012 + 0.005 * sine(phase, 2, 90), 0.005 * sine(phase, 1, 60)])
        pose.turn = tilt(1.0 + 0.8 * sine(phase, 1, 30), 0.7 * sine(phase, 1, 120), 0.6 * sine(phase, 1, 200))
        lift = bump(phase, 0.55, 0.67)
        pose.feet = {"leg_right_2": (0, 0.030 * lift, -0.020 * lift)}
        for _, side in SIDES:
            pose.feelers[side] = feel(side, 9 * sine(phase, 1, 65 * side), 5 * sine(phase, 2, 90 * side), 11 * sine(phase, 1, 65 * side + 45), 4 * sine(phase, 2, 90 * side + 50))
        pose.eyes = {1: tilt(0, 0, 8 * bump(phase, 0.30, 0.46)), -1: tilt(0, 0, -8 * bump(phase, 0.72, 0.88))}
        pose.tail = (-1.2 + 0.6 * sine(phase, 1, 20), -1.0 + 0.8 * sine(phase, 1, 60), 0.5 + 1.8 * sine(phase, 1, 100)), 0.6 * sine(phase, 1, 20)
        return pose
    clips["idle"] = make_clip(5.0, 60, idle)

    def rest(phase):
        pose = Pose()
        pose.shift = np.array([0, 0.002 * sine(phase, 2), 0])
        tap, other = bump(phase, 0.20, 0.31), bump(phase, 0.66, 0.78)
        pose.feet = {"leg_right_1": (0.01 * tap, 0.040 * tap, -0.030 * tap), "leg_left_3": (0, 0.034 * other, 0.026 * other)}
        for _, side in SIDES:
            pose.feelers[side] = feel(side, 2 + 8 * sine(phase, 1, 80 * side), 4 * sine(phase, 1, 60 * side + 30), 10 * sine(phase, 1, 80 * side + 40), 3 * sine(phase, 2, 60 * side))
        pose.eyes = {1: tilt(0, 0, 8 * bump(phase, 0.45, 0.60)), -1: tilt(0, 0, -8 * bump(phase, 0.70, 0.85))}
        pose.tail = (0, 0.6 + 0.6 * sine(phase, 1, 40), 0.5 + 0.9 * sine(phase, 1, 80)), 0
        return pose
    clips["rest"] = make_clip(7.0, 70, rest)

    def walk(time, speed, height, lift, sway):
        """Forwards. A foot on the ground stays there, so under the body it moves back; the step runs along each side
        from the last leg to the first, and the two of a pair take turns."""
        stride = time * ON_GROUND * speed

        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0.004 * sine(phase, 1, 90), height + 0.004 * sine(phase, 2, 30), 0])
            pose.turn = tilt(0.6 + 0.5 * sine(phase, 2, 60), 0.9 * sine(phase, 1, 60), 0.7 * sine(phase))
            for name, side in SIDES:
                for number in LEGS:
                    at = (phase + 0.5 * (side > 0) + 0.28 * number) % 1.0
                    if at < ON_GROUND:
                        along, up = 2 * at / ON_GROUND - 1, 0.0
                    else:
                        share = (at - ON_GROUND) / (1 - ON_GROUND)
                        along, up = np.cos(np.pi * share), np.sin(np.pi * share)
                    pose.feet[f"leg_{name}_{number}"] = (-side * 0.012, lift * up, along * stride / 2 + {1: 0.018, 5: -0.018}.get(number, 0))
                pose.feelers[side] = feel(side, sway * sine(phase, 1, 90 * side), 0.5 * sway * sine(phase, 2, 50), sway * sine(phase, 1, 90 * side + 60), 0.4 * sway * sine(phase, 2, 110))
            pose.tail = (-0.5, -0.5 + 0.8 * sine(phase, 2, 60), 1.2 * sine(phase, 2, 100)), 0.8 * sine(phase, 1, 30)
            return pose
        return pose_at
    clips["crawl"] = make_clip(CRAWL_TIME, 48, walk(CRAWL_TIME, CRAWL_SPEED, 0.008, 0.040, 4))
    clips["dart"] = make_clip(DART_TIME, 32, walk(DART_TIME, DART_SPEED, 0.012, 0.045, 2.5))

    def swim(phase):
        pose = Pose()
        pose.shift = np.array([0, 0.110 + 0.007 * sine(phase, 1, 60), 0])
        pose.turn = tilt(3 + 1.2 * sine(phase), 0.8 * sine(phase, 1, 90))
        for name, side in SIDES:
            for number in LEGS:
                lag = -108 * number + 180 * (side > 0)
                pose.feet[f"leg_{name}_{number}"] = (-side * 0.050, 0.060 + 0.020 * sine(phase, 1, lag + 90), 0.045 * sine(phase, 1, lag))
            pose.feelers[side] = feel(side, -4 + 4 * sine(phase, 1, 90 * side), 3 * sine(phase, 1, 50), 5 * sine(phase, 1, 90 * side + 60), 3 * sine(phase, 1, 100))
        pose.tail = (8 + 2 * sine(phase, 1, 20), 11 + 3 * sine(phase, 1, 60), 9 + 4 * sine(phase, 1, 100)), 0
        return pose
    clips["swim"] = make_clip(1.8, 40, swim)

    def jet(phase):
        """The abdomen snaps under the body in a third of a beat and stretches again more slowly; the antennae trail ahead, side by side."""
        beat = phase * 3 % 1

        def curl(late):
            b = (beat - late) % 1
            share = b / 0.36 if b < 0.36 else 1 - (b - 0.36) / 0.64
            return share ** 2 * (3 - 2 * share)
        first, second, third = curl(0), curl(0.05), curl(0.10)
        pose = Pose()
        pose.shift = np.array([0, 0.110 + 0.014 * first, 0])
        pose.turn = tilt(-3 + 8 * second)
        for name, side in SIDES:
            for number in LEGS:
                hip, _, foot = LEGS[number]
                spread_, ahead = 0.040 + 0.014 * number, 0.335 - 0.010 * number
                goal = np.array([hip[0] + spread_ - 0.012 * first, 0.140 - 0.013 * number + 0.018 * second, hip[2] - ahead])
                pose.feet[f"leg_{name}_{number}"] = flipped(goal - foot, side)
            pose.feelers[side] = feel(side, -7 - 2 * second, -6 + 4 * third, -17 + 4 * third, -9 + 5 * third)
        pose.tail = (4 + 46 * first, 4 + 50 * second, 2 + 50 * third), 0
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", lobster.json(bounds=(1.4, 0.4, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    picture = layout_picture(lobster) if args.layout else paint(lobster)
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *picture)
    check_layout(lobster)
