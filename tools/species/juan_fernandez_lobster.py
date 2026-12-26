"""Juan Fernandez rock lobster (Jasus frontalis): model, texture and animations.

    python tools/species/juan_fernandez_lobster.py            writes the three asset files
    python tools/species/juan_fernandez_lobster.py --layout   writes a texture that shows the layout instead

An adult of 35 cm from the rostrum to the end of the tail fan at real size, 16 units to the block, so 5.6 units. It stands on
the ground, y = 0. As a spiny lobster it has no claws: five pairs of walking legs, the first the stoutest, and two heavy, thorny
antennae whose thick whips are longer than the body. What sets the rock lobsters of the genus Jasus apart: a small rostrum
between two broad, short horns, a wide shell rough with knobs, scales instead of a furrow on each ring of the tail, and
short whips on the small antennae.

All measures below are shares of that length: x to the side, y up, and z from the rostrum backwards, so that horns and
antennae lie at negative z; `place` turns them into units of the model. The build follows the painted spiny lobster: limbs
are chains of stiff pieces, the animations say where the feet are, and `Leg.solve` finds the joints. The rings of the tail
overlap like roof tiles and are hinged just under the back, so that they stay closed there when the tail curls under the body.

The sexes look alike from above: only the feet of the last pair of legs and the openings beneath differ.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "juan_fernandez_lobster"
WIDTH, HEIGHT = 512, 256
LENGTH = 5.6
DENSITY = 290               # texels to the length of the animal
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
PATCHES = {"eye": (400, 120, 14, 14), "spike": (418, 120, 7, 14), "feeler": (170, 232, 330, 7), "thread": (170, 244, 200, 5), "jaw": (430, 120, 12, 44), "paddle": (446, 120, 12, 18)}


def patch(name, places):
    x, y, w, h = PATCHES[name]
    return [(x + 0.5 + a * (w - 1), y + 0.5 + b * (h - 1)) for a, b in places]


# ---------------------------------------------------------------------------------------------
# Carapace: a broad barrel, widest behind the middle. Half rings from the middle of the back over shoulder and side to the middle below.

AXIS = 0.185                # height of its middle


def shell_ring(z, wide, top, low, lean=0.0):
    """`lean` moves the lower points of a ring backwards."""
    high, deep = top - AXIS, AXIS - low
    return [(0, top, z), (0.52 * wide, AXIS + 0.87 * high, z), (0.90 * wide, AXIS + 0.44 * high, z + 0.2 * lean), (wide, AXIS - 0.12 * deep, z + 0.5 * lean),
            (0.76 * wide, AXIS - 0.80 * deep, z + lean), (0, low, z + lean)]


SHELL = np.array([shell_ring(0.004, 0.084, 0.243, 0.136, 0.020), shell_ring(0.055, 0.112, 0.273, 0.106, 0.012), shell_ring(0.140, 0.130, 0.296, 0.087),
                  shell_ring(0.225, 0.136, 0.303, 0.080), shell_ring(0.310, 0.131, 0.299, 0.082), shell_ring(0.395, 0.113, 0.281, 0.094)])
MUZZLE = (0, 0.190, 0.018)  # between the antennae
SHELL_CORNER, FACE_CORNER = (3, 3), (330, 82)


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
        add_pair(mesh, "face", face, [(FACE_CORNER[0] + p[0] * DENSITY, FACE_CORNER[1] + (0.247 - p[1]) * DENSITY) for p in face], [(p[0], p[1]) for p in face],
                 outward=(0, 0, -1), far=far)


def on_shell(z, k):
    """A point of the carapace, `k` points down its side, and the direction away from the middle there."""
    low = int(min(np.floor(k), 4))
    line_ = SHELL[:, low] + (k - low) * (SHELL[:, low + 1] - SHELL[:, low])
    p = np.array([np.interp(z, line_[:, 2], line_[:, c]) for c in range(3)])
    return p, unit((p[0], p[1] - AXIS, 0))


# The largest spines, which are modelled: a row behind each horn, and one down the side. All other knobs are painted.
SPINES = [(0.112, 0.92, 0.95), (0.172, 0.80, 0.80), (0.250, 0.72, 0.75), (0.030, 2.55, 1.15), (0.098, 2.62, 1.05), (0.172, 2.60, 0.85), (0.262, 2.55, 0.75)]


def add_spike(mesh, foot, out, ahead, wide, long, high, side):
    """A thorn that leans forwards: three faces to a point."""
    foot, out, ahead = np.asarray(foot, float), unit(out), unit(ahead)
    across = unit(np.cross(out, ahead))
    left, right, back = foot + wide * across + 0.25 * long * ahead, foot - wide * across + 0.25 * long * ahead, foot - 0.45 * long * ahead
    tip, middle = foot + long * ahead + high * out, foot + 0.2 * long * ahead + 0.2 * high * out
    for a, b in ((left, back), (back, right), (right, left)):
        mesh.add([place(*flipped(p, side)) for p in (a - 0.003 * out, b - 0.003 * out, tip)], patch("spike", [(0, 1), (1, 1), (0.5, 0)]),
                 inside=place(*flipped(middle, side)), island="spike", mirrored=True)


# The horn over the eye is broad and short: points along its middle, and its half width at the first two.
HORN = [np.array(p) for p in ((0.043, 0.252, 0.062), (0.052, 0.288, 0.006), (0.060, 0.312, -0.038))]
HORN_RADII = (0.0300, 0.0190)
HORN_PATCH = (400, 100, 36, 14)


def add_horn(mesh, side, far=False):
    """A broad bent thorn, three-sided; from afar a single piece."""
    points = [place(*flipped(p, side)) for p in HORN]
    x, y, w, h = HORN_PATCH
    marks, turns = (0, 0.42, 1), side * np.array([0, 120, 240])
    rings = [ring_about(points[i], points[i + 1] - points[i], r * LENGTH, turns) for i, r in enumerate(HORN_RADII)]
    if far:
        rings[0], rings[1] = ring_about(points[0], points[2] - points[0], 0.029 * LENGTH, turns), None

    def add(corners, places, first):
        mesh.add(corners, [(x + 0.5 + t * (w - 1), y + 0.5 + q * (h - 1)) for t, q in places], attrs=places, inside=points[1] if far else (points[0] + points[2]) / 2 - (0, 0.05, 0),
                 island="horn", mirrored=not first)
    for k in range(3):
        m, own = (k + 1) % 3, k == 0 and side > 0 and not far
        if far:
            if k != 1:
                add([rings[0][k], rings[0][m], points[2]], [(0, 0), (0, 1), (1, 0.5)], False)
            continue
        add([rings[0][k], rings[0][m], rings[1][m], rings[1][k]], [(0, 0), (0, 1), (marks[1], 1), (marks[1], 0)], own)
        add([rings[1][k], rings[1][m], points[2]], [(marks[1], 0), (marks[1], 1), (1, 0.5)], own)


EYE_ROOT, EYE_TIP = np.array([0.058, 0.226, 0.022]), np.array([0.104, 0.243, 0.000])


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
    rings = [ring_about(foot + share * along, along, radius * LENGTH, turns) for share, radius in ((0.10, 0.016), (0.62, 0.0245), (1.08, 0.016))]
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
STEM = [np.array(p) for p in ((0.049, 0.176, 0.040), (0.072, 0.181, -0.052), (0.140, 0.196, -0.128), (0.226, 0.218, -0.186))]
STEM_RADII = (0.046, 0.053, 0.047, 0.033)
WHIP = [STEM[3], np.array((0.392, 0.298, -0.352)), np.array((0.588, 0.376, -0.560)), np.array((0.775, 0.420, -0.778)), np.array((0.930, 0.436, -0.985))]
WHIP_RADII = (0.0275, 0.0215, 0.0155, 0.0100)
STEM_CORNER, STEM_BREADTH = (284, 3), 74
# Along the stem, round it in degrees from the upper side outwards, and size; then small knobs without a thorn
STEM_THORNS = [(0.24, 70, 1.0), (0.55, 80, 1.15), (0.90, 78, 1.1), (0.46, 5, 0.95), (0.84, 0, 0.95), (0.62, 275, 1.0), (0.93, 285, 1.0)]
STEM_DOTS = [(0.27, 25, 0.008), (0.70, 45, 0.009), (0.75, 330, 0.008), (0.30, 140, 0.009), (0.55, 150, 0.009), (0.82, 130, 0.010), (0.70, 200, 0.008)]


def spread(points):
    """How far along a chain of points each lies, from 0 to 1."""
    way = np.concatenate([[0.0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(points, points[1:])])])
    return way / way[-1]


STEM_LONG = sum(np.linalg.norm(b - a) for a, b in zip(STEM, STEM[1:]))
STEM_JOINTS = spread(STEM)[1:3]


def add_antenna(model, side):
    name = f"antenna_{'right' if side > 0 else 'left'}"
    stem, whip = [place(*flipped(p, side)) for p in STEM], [place(*flipped(p, side)) for p in WHIP]
    root, tip = model.bone(name, "body", stem[0]), model.bone(f"{name}_tip", name, stem[3])
    far_root, far_tip = model.far[name], model.far[f"{name}_tip"] = Mesh(), Mesh()

    def way(points, i):
        return unit(points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)])
    long, corner = STEM_LONG, STEM_CORNER
    spots = spread(STEM) * long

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
        i = int(np.searchsorted(STEM_JOINTS, share))
        ahead, radius = unit(STEM[i + 1] - STEM[i]), np.interp(share, spots / long, STEM_RADII)
        foot = ring_about(at, ahead, 0.84 * radius, [turn])[0]
        add_spike(root, foot, foot - at, ahead, 0.0095 * size, 0.026 * size, 0.027 * size, side)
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
    for a, b, wide in ((0, 2, (0.024, 0.016)), (2, 4, (0.016, 0.010))):  # from afar flat, and wide enough to be seen
        across = LENGTH * unit(np.cross(whip[b] - whip[a], (0, 1, 0)) / LENGTH + (0, 0.7, 0))
        far_tip.add([whip[a] - wide[0] * across, whip[b] - wide[1] * across, whip[b] + wide[1] * across, whip[a] + wide[0] * across],
                    patch("feeler", [(marks[a], 0), (marks[b], 0), (marks[b], 1), (marks[a], 1)]), outward=(0, 1, 0), island="feeler", mirrored=True)
    add_antennule(model, side)


ANTENNULE = [np.array(p) for p in ((0.018, 0.160, 0.010), (0.034, 0.126, -0.165), (0.080, 0.138, -0.300))]
FORKS = [np.array(p) for p in ((0.128, 0.166, -0.392), (0.096, 0.146, -0.404))]


def add_antennule(model, side):
    """Slender and stiff like a leg, between the great antennae, with two short whips at the end."""
    points = [place(*flipped(p, side)) for p in ANTENNULE]
    body, far = model.mesh("body"), model.far["body"]
    rings = [ring_about(p, d, r * LENGTH, (0, 120, 240)) for p, d, r in zip(points, (points[1] - points[0], points[2] - points[0], points[2] - points[1]), (0.0095, 0.0100, 0.0085))]
    marks = (0, 0.31, 0.54, 1)
    for i in range(2):
        for k in range(3):
            m = (k + 1) % 3
            body.add([rings[i][k], rings[i + 1][k], rings[i + 1][m], rings[i][m]], patch("thread", [(marks[i], 0), (marks[i + 1], 0), (marks[i + 1], 1), (marks[i], 1)]),
                     inside=(points[i] + points[i + 1]) / 2, island="thread", mirrored=True)
    for end in FORKS:
        end = place(*flipped(end, side))
        body.add([rings[2][0], rings[2][1 if side > 0 else 2], end], patch("thread", [(marks[2], 0), (marks[2], 1), (1, 0.5)]), outward=(0, 1, 0), island="thread", mirrored=True)
    half = np.array([0.008 * LENGTH, 0, 0])
    far.add([points[0] - half, points[1] - half, points[1] + half, points[0] + half], patch("thread", [(0, 0), (0.30, 0), (0.30, 1), (0, 1)]), outward=(0, 1, 0), island="thread", mirrored=True)
    far.add([points[1] - half, points[1] + half, place(*flipped(sum(FORKS) / 2, side))], patch("thread", [(0.6, 0), (0.6, 1), (1, 0.5)]), outward=(0, 1, 0), island="thread", mirrored=True)


def add_jaws(mesh):
    """The outermost pair of mouthparts: like a short leg, folded forwards under the head."""
    for _, side in SIDES:
        rows = [[(0.008, 0.108, 0.165), (0.044, 0.116, 0.165), (0.028, 0.096, 0.165)], [(0.010, 0.128, 0.034), (0.042, 0.130, 0.034), (0.028, 0.094, 0.030)]]
        rows = [[place(*flipped(p, side)) for p in row] for row in rows]
        tip = place(*flipped((0.022, 0.082, -0.034), side))
        for k, m in ((1, 2), (2, 0)):
            mesh.add([rows[0][k], rows[0][m], rows[1][m], rows[1][k]], patch("jaw", [(0, 1), (1, 1), (1, 0.42), (0, 0.42)]), outward=((1 if k == 1 else -1) * side, -0.8, 0), island="jaw", mirrored=True)
        for k, m in ((0, 1), (1, 2), (2, 0)):
            mesh.add([rows[1][k], rows[1][m], tip], patch("jaw", [(0, 0.4), (1, 0.4), (0.5, 0)]), inside=np.mean([*rows[1], tip], axis=0), island="jaw", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Tail: six rings, three on each bone, and the fan. For each border between two rings where it lies, half its width and
# the height of its back.

RINGS = np.array([(0.390, 0.110, 0.276), (0.462, 0.116, 0.280), (0.530, 0.113, 0.273), (0.596, 0.107, 0.259), (0.660, 0.099, 0.240), (0.722, 0.090, 0.216), (0.792, 0.078, 0.186)])
OVERLAP, TUCKED = 0.018, 0.93
RING_CORNER, RING_STEP, RING_LONG, UNDER_CORNER = (126, 3), 25.5, 22.0, (126, 100)
PLATE = 0.168               # how far the pointed side plates hang below the back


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
FAN = {"telson": ((384, 3), [(0, 0.178, 0.774), (0.050, 0.168, 0.774), (0.062, 0.070, 0.984), (0, 0.080, 0.994)]),
       "inner": ((406, 3), [(0.020, 0.158, 0.794), (0.068, 0.152, 0.782), (0.172, 0.054, 0.948), (0.058, 0.062, 1.000)]),
       "outer": ((456, 3), [(0.044, 0.148, 0.794), (0.088, 0.137, 0.768), (0.268, 0.038, 0.850), (0.164, 0.046, 0.970)])}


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
LEGS = {1: ((0.062, 0.120, 0.150), (0.158, 0.180, 0.012), (0.205, 0, -0.118)),
        2: ((0.074, 0.118, 0.200), (0.232, 0.206, 0.082), (0.350, 0, -0.040)),
        3: ((0.080, 0.117, 0.252), (0.258, 0.215, 0.202), (0.418, 0, 0.150)),
        4: ((0.077, 0.117, 0.304), (0.247, 0.210, 0.338), (0.395, 0, 0.402)),
        5: ((0.066, 0.120, 0.352), (0.194, 0.188, 0.456), (0.288, 0, 0.592))}
STOUT = {1: 1.75, 2: 1.38, 3: 1.34, 4: 1.30, 5: 1.15}
LEG_BREADTH = 13
UPPER_LONG, LOWER_SPOTS = 0.205, (0.0, 0.053, 0.200, 0.285)
LEG_CORNERS = {n: ((3, 162 + 17 * (n - 1)), (72, 162 + 17 * (n - 1))) for n in LEGS}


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


ROSTRUM = (0, 0.250, 0.036), (0, 1, 0), (0, 0.02, -1), 0.013, 0.040, 0.013  # small, in the middle between the horns
BODY = place(0, 0.185, 0.26)     # what the body turns about
HINGES = {"tail_1": (0, 0.246, 0.394), "tail_2": (0, 0.229, 0.591), "tail_fan": (0, 0.167, 0.786)}


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", BODY)
    far = model.far["body"] = Mesh()
    add_shell(body)
    add_jaws(body)
    add_spike(body, *ROSTRUM, 1)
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
# Painting. The dark spots cover several texels each, so that the pattern does not flicker from afar.

DARK, PLUM = (48, 26, 30), (78, 40, 52)
ORANGE, GOLD, CREAM = (218, 122, 46), (232, 168, 78), (238, 212, 160)
RUST = [(82, 46, 36), (112, 66, 46), (142, 86, 56), (168, 108, 68), (190, 134, 84)]
STOPS = [0.05, 0.30, 0.52, 0.76, 0.98]
SKIN = (112, 104, 128)      # the soft grey-violet skin in the joints of the antennae


def grain_of(x, y, seed, scale=1.0):
    return cell_random(np.floor(x * DENSITY * scale), np.floor(y * DENSITY * scale), seed)


def speckled(colour, grain, strength=6.0):
    return colour + ((grain > 0.86) * strength - (grain < 0.14) * strength)[..., None]


def knobs(x, y, long, wide, seed):
    """Knobs in staggered rows, in texels: for each texel the distance from the middle of its knob (1 at the edge of the
    field), how far it lies behind that middle, and a random number of the knob."""
    x, y = x * DENSITY, y * DENSITY
    column, row = np.floor(x / long), np.floor(y / wide)
    best, behind, chance = np.full(x.shape, np.inf), np.zeros(x.shape), np.zeros(x.shape)
    for dc in (-1, 0, 1):
        for dr in (-1, 0, 1):
            c, r = column + dc, row + dr
            at_x = (c + 0.5 + 0.5 * (r % 2) - 0.25 + 0.40 * (cell_random(c, r, seed) - 0.5)) * long
            at_y = (r + 0.5 + 0.40 * (cell_random(c, r, seed + 1) - 0.5)) * wide
            away = np.hypot((x - at_x) / (0.5 * long), (y - at_y) / (0.5 * wide))
            nearer = away < best
            behind, chance = np.where(nearer, (x - at_x) / (0.5 * long), behind), np.where(nearer, cell_random(c, r, seed + 2), chance)
            best = np.where(nearer, away, best)
    return best, behind, chance


def paint_shell(m):
    """Rust-brown and rough: every knob is pale at its point, which looks forwards, and shaded behind. Some stand in dark plum
    spots. The cheek is plum with pale lines, the front edge and the brim behind are orange."""
    z, s, y = m[..., 0], m[..., 1], m[..., 2]
    cloud = 0.6 * noise(z * 16 + 3, s * 16, 5) + 0.4 * noise(z * 42, s * 42 + 7, 6)
    colour = ramp(0.55 + 0.65 * (cloud - 0.5) + 0.10 * step(0.07, 0.0, s), STOPS, RUST)
    colour = mix(colour, (120, 108, 74), 0.45 * step(0.45, 0.75, noise(z * 11, s * 11, 8)) * step(0.17, 0.08, s))  # olive on the back
    # the knobs: small ones everywhere, and large ones that stand in dark plum spots
    away, behind, chance = knobs(z, s, 7.5, 6.5, 11)
    colour = mix(colour, DARK, 0.34 * step(1.05, 0.70, away) * step(-0.05, 0.45, behind))
    colour = mix(colour, (212, 162, 104), (0.25 + 0.45 * chance) * step(0.62, 0.40, np.hypot(away, 0.7 * np.clip(behind, 0, 1))))
    away, behind, chance = knobs(z, s, 14.5, 12.5, 17)
    size = 0.30 + 0.55 * chance
    colour = mix(colour, (70, 36, 40), 0.68 * step(size + 0.10, size - 0.08, away + 0.40 * (noise(z * 85, s * 85, 12) - 0.5)))
    tip = np.hypot(behind + 0.12, np.sqrt(np.clip(away ** 2 - behind ** 2, 0, None)))
    colour = mix(colour, (222, 136, 66), 0.88 * (chance > 0.25) * step(0.27, 0.17, tip))
    # a shallow groove, bent forwards down the side
    groove = 0.196 - 0.50 * np.clip(s - 0.02, 0, 0.13)
    colour = mix(colour, DARK, 0.40 * step(0.010, 0.004, np.abs(z - groove)) * step(0.17, 0.13, s))
    # cheek: plum fields with pale lines between them
    cheek = step(0.120, 0.085, z + 0.25 * np.abs(s - 0.150) + 0.02 * (noise(z * 40, s * 40, 19) - 0.5)) * step(0.082, 0.100, s)
    field, _, tone = knobs(z, s, 16, 12, 23)
    cheeks = mix(mix(np.full((*z.shape, 3), PLUM), (110, 48, 50), tone), GOLD, 0.75 * step(0.88, 1.06, field))
    colour = mix(colour, cheeks, 0.88 * cheek)
    # the lower edge, and the skin below between the legs
    pale = step(0.116, 0.106, y + 0.010 * (noise(z * 30, s * 30, 9) - 0.5))
    colour = mix(colour, mix(np.full((*z.shape, 3), (214, 150, 86)), (178, 104, 62), noise(z * 24, s * 24, 10)), 0.92 * pale)
    for at in (0.150, 0.200, 0.252, 0.304, 0.352):
        colour = mix(colour, (112, 52, 40), 0.55 * pale * step(0.008, 0.003, np.abs(z - at - 0.024)))
    # hind edge: a furrow, then a smooth orange brim
    colour = mix(colour, DARK, 0.65 * step(0.007, 0.003, np.abs(z - 0.374)) * (1 - pale))
    colour = mix(colour, mix(np.full((*z.shape, 3), ORANGE), GOLD, 0.7 * noise(z * 0, s * 40, 24)), 0.75 * step(0.380, 0.385, z) * (1 - pale))
    # front edge, and the red-brown roof between the horns
    roof = step(0.082, 0.050, z + 0.6 * s)
    colour = mix(colour, (124, 48, 40), 0.70 * roof)
    colour = mix(colour, GOLD, 0.85 * step(0.012, 0.007, z) * step(0.040, 0.052, s) * (1 - pale))
    return speckled(colour, grain_of(z, s, 13))


def paint_face(m):
    """Between the antennae: the pale edge of the shell, under it the grey-violet skin, below it orange with a dark middle."""
    x, y = m[..., 0], m[..., 1]
    cloud = noise(x * 60, y * 60, 21)
    colour = mix(np.full((*x.shape, 3), ORANGE), (146, 60, 40), cloud)
    colour = mix(colour, DARK, 0.75 * step(0.020, 0.008, x) * step(0.205, 0.195, y))
    colour = mix(colour, SKIN, 0.95 * step(0.192, 0.198, y))
    colour = mix(colour, CREAM, step(0.213, 0.217, y + 0.004 * cloud))
    colour = mix(colour, ORANGE, step(0.226, 0.231, y))
    return mix(colour, (120, 46, 38), step(0.236, 0.240, y))


def paint_horn(m):
    """Dark wine-red with a few pale flecks at its root and a yellow point."""
    t, w = m[..., 0], m[..., 1]
    colour = mix(np.full((*t.shape, 3), (128, 42, 42)), (86, 28, 40), noise(t * 6, w * 3, 26))
    colour = mix(colour, ORANGE, 0.75 * step(0.62, 0.72, noise(t * 9 + 4, w * 4, 27)) * step(0.6, 0.4, t))
    return mix(colour, GOLD, step(0.80, 0.90, t))


def paint_tail(m):
    """Dark, with two staggered rows of flat scales on each ring and an orange-yellow hind edge, but without a furrow across.
    The side plates are orange thorns that point backwards."""
    ring, t, s, k = np.rint(m[..., 0]).astype(int), m[..., 1], m[..., 2], m[..., 3]
    along = ring + t
    cloud = 0.6 * noise(along * 1.7, s * 18, 31) + 0.4 * noise(along * 4, s * 45, 32)
    colour = mix(np.full((*t.shape, 3), (66, 36, 40)), (88, 52, 46), cloud)
    # the scales: rounded behind, pale at the edge, a dark pit behind each
    row = np.where(t < 0.44, 0, 1)
    u = (t - np.where(row == 0, 0.12, 0.44)) / 0.32
    across = s * DENSITY / 6.0 + 0.5 * row + 0.25 * ring
    v = 2 * np.abs(across - np.floor(across) - 0.5)
    tone = cell_random(np.floor(across), 2 * ring + row, 36)
    edge = u + 0.55 * v ** 2
    scale = ramp(edge, [0.0, 0.55, 0.85], [(76, 46, 42), (102, 68, 50), (146, 104, 64)])
    scale = scale * (0.90 + 0.20 * tone[..., None])
    colour = mix(colour, scale, step(1.00, 0.88, edge) * step(0.0, 0.10, u))
    colour = mix(colour, DARK, 0.55 * step(0.96, 1.08, edge) * (t < 0.76))
    colour = mix(colour, DARK, 0.70 * step(0.16, 0.08, t))                      # under the ring before
    # the sides are redder
    colour = mix(colour, (138, 58, 40), 0.45 * step(1.9, 2.8, k))
    band = mix(np.full((*t.shape, 3), GOLD), ORANGE, 0.35 + 0.5 * step(0.05, 0.13, s))
    colour = mix(colour, band, 0.95 * step(0.075, 0.045, np.abs(t - 0.885)))
    colour = mix(colour, (92, 40, 36), 0.85 * step(0.945, 0.965, t))
    # the plates: a thorn that leans back
    reach = np.where(t < 0.78, (t - 0.08) / 0.70, (1.05 - t) / 0.27)
    limit = 3.02 + 0.96 * np.clip(reach, 0, 1) ** 1.25
    inside = limit - k
    plate = step(2.86, 3.00, k)
    colour = mix(colour, (112, 42, 40), plate)
    colour = mix(colour, ORANGE, plate * step(0.34, 0.22, inside))
    colour = mix(colour, GOLD, step(3.45, 3.80, k))
    return speckled(colour, grain_of(along * 0.076, s, 33), 5.0), inside > 0


def paint_under(m):
    """Pale orange skin with a dark bar for each ring."""
    z, x = m[..., 0], m[..., 1]
    colour = mix(np.full((*z.shape, 3), (206, 150, 100)), (168, 104, 70), noise(z * 30, x * 30, 41))
    for at in RINGS[:, 0]:
        colour = mix(colour, (112, 50, 42), 0.75 * step(0.012, 0.005, np.abs(z - at)))
    return colour


def paint_fan(name):
    def painter(m):
        """A hard root, dark with orange thorns, then soft and wine-red with fine rays, orange along the sides and dark at the end."""
        t, w = m[..., 0], m[..., 1]
        far = w if name == "telson" else np.abs(2 * w - 1)  # the middle plate is painted by halves
        seed = {"telson": 51, "inner": 53, "outer": 55}[name]
        cloud = noise(t * 6, w * 5, seed)
        rounding = np.clip((t - 0.66) / 0.34, 0, 1)
        limit = np.sqrt(np.clip(1 - rounding ** 2.4, 0, 1)) * np.interp(t, (0, 0.3), (0.86, 1.0))
        inside = limit - far
        colour = ramp(t + 0.08 * (cloud - 0.5), [0.36, 0.60, 0.82, 0.93, 1.0], [(158, 66, 50), (138, 48, 52), (118, 40, 52), (82, 30, 46), (62, 26, 40)])
        rays = 0.5 + 0.5 * np.sin(w * (30 if name == "telson" else 48))
        colour = mix(colour, colour * 0.76, 0.55 * step(0.36, 0.46, t) * rays)
        root = step(0.40, 0.35, t + 0.10 * (far - 0.5) * (name != "telson") + 0.03 * (cloud - 0.5))
        colour = mix(colour, mix(np.full((*t.shape, 3), (92, 50, 44)), (124, 78, 50), cloud), root)
        thorn = noise(t * 15 + 3, w * 5, seed + 1)
        colour = mix(colour, GOLD, 0.80 * root * step(0.66, 0.78, thorn))
        colour = mix(colour, ORANGE, 0.85 * step(0.035, 0.018, np.abs(t + 0.10 * (far - 0.5) * (name != "telson") - 0.385)))
        side = 0.5 * (0.98 - far) if name == "telson" else 0.5 * (limit - far)
        colour = mix(colour, ORANGE, 0.90 * step(0.080, 0.045, side) * step(0.90, 0.74, t))
        colour = mix(colour, (60, 24, 36), 0.80 * step(0.10, 0.05, 0.5 * inside) * step(0.80, 0.92, t))
        return colour, inside > 0
    return painter


def paint_leg(number, upper):
    """Yellow-orange with a dense net of red-brown spots that run together towards the point; joints and point yellowish."""
    long, seed = (UPPER_LONG if upper else LOWER_SPOTS[-1]), 90 + number + 10 * upper

    def painter(m):
        s, q = m[..., 0], m[..., 1]
        way = s / long
        colour = mix(np.full((*s.shape, 3), (232, 152, 66)), (216, 118, 48), noise(s * 40, q * 3, seed))
        away, _, chance = knobs(s, q * LEG_BREADTH / DENSITY, 6.8, 5.2, seed)
        red = 0.0 if upper else 0.75 * step(0.55, 0.88, way)
        spots = step(1.16, 0.90, away + 0.35 * (noise(s * 95, q * 5, seed + 3) - 0.5) + 0.10 * chance)
        colour = mix(colour, mix(np.full((*s.shape, 3), (126, 38, 32)), (160, 50, 30), chance), np.maximum(0.86 * spots, red))
        if upper:
            colour = mix(colour, (238, 184, 104), 0.80 * step(0.945, 0.970, way))
            colour = mix(colour, (228, 160, 88), 0.60 * step(0.08, 0.0, way))
        else:  # the wrist, its joint, and the point
            colour = mix(colour, (240, 190, 108), 0.80 * step(0.030, 0.016, np.abs(way - 0.185)))
            colour = mix(colour, (240, 184, 74), 0.90 * step(0.88, 0.93, way))
            colour = mix(colour, (96, 44, 30), 0.80 * step(0.965, 0.985, way))
        return colour
    return painter


def paint_stem(m):
    """The stout root of the antenna: rust-brown with dark flecks, orange round each thorn; grey-violet skin in the joints."""
    t, q = m[..., 0], m[..., 1]
    x, y = t * STEM_LONG, q * STEM_BREADTH / DENSITY
    colour = ramp(0.55 + 0.6 * (noise(x * 24, q * 7, 71) - 0.5), STOPS, RUST)
    away, _, chance = knobs(x, y, 8.5, 7.5, 72)
    colour = mix(colour, PLUM, 0.80 * step(1.0, 0.76, away + 0.45 * chance))
    colour = mix(colour, GOLD, 0.60 * step(0.90, 1.05, away) * step(0.45, 0.65, noise(x * 30, q * 8, 73)))
    for share, turn, radius in [(share, turn, 0.0150 * size) for share, turn, size in STEM_THORNS] + STEM_DOTS:
        aside = (q - (turn + 36) / 360 + 0.5) % 1 - 0.5
        d = np.hypot((t - share) * STEM_LONG * 0.85, aside * STEM_BREADTH / DENSITY) / radius + 0.40 * (noise(x * 75, y * 75, 74) - 0.5)
        colour = mix(colour, DARK, 0.45 * step(1.45, 1.20, d))
        colour = mix(colour, ORANGE, 0.92 * step(1.05, 0.85, d))
    # the skin of the joints lies open on the upper and inner side
    inner = np.abs((q - (330 + 36) / 360 + 0.5) % 1 - 0.5)
    for at, half in ((0.055, 0.055), (STEM_JOINTS[0], 0.060), (STEM_JOINTS[1], 0.048)):
        d = np.abs(t - at) + 0.20 * np.clip(inner - 0.12, 0, 1)
        colour = mix(colour, GOLD, 0.55 * step(half + 0.022, half + 0.012, d) * step(0.34, 0.28, inner))
        colour = mix(colour, SKIN, 0.95 * step(half + 0.004, half - 0.010, d) * step(0.32, 0.26, inner))
        colour = mix(colour, DARK, 0.55 * step(0.022, 0.010, np.abs(t - at)) * step(0.28, 0.34, inner))
    return mix(colour, GOLD, 0.85 * step(0.955, 0.975, t))


PAINTERS = {"shell": paint_shell, "face": paint_face, "horn": paint_horn, "tail": paint_tail, "under": paint_under, "stem": paint_stem, **{name: paint_fan(name) for name in FAN},
            **{f"upper_{n}": paint_leg(n, True) for n in LEGS}, **{f"lower_{n}": paint_leg(n, False) for n in LEGS}}


def paint_whip(t, q):
    """Crimson; its many short joints show as pale rings, which end where it gets thin."""
    colour = ramp(t, [0, 0.10, 0.5, 1], [(150, 58, 52), (172, 44, 50), (192, 50, 48), (206, 84, 58)])
    colour = mix(colour, (226, 142, 118), 0.62 * step(0.9, 0.5, t) * (np.floor(t * PATCHES["feeler"][2]) % 4 == 0))
    return mix(colour, colour * 0.82, step(0.30, 0.5, np.abs(q - 0.5)))


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    fills = {"eye": ([0, 0.52, 0.60, 0.68, 0.80, 1], [(24, 20, 28), (18, 16, 24), (30, 20, 24), GOLD, ORANGE, (150, 52, 40)]),
             "spike": ([0, 0.25, 0.55, 0.85, 1], [(248, 200, 104), (238, 158, 66), (204, 100, 42), (124, 60, 42), (98, 52, 42)]),
             "jaw": ([0, 0.36, 0.42, 0.7, 1], [(226, 160, 80), ORANGE, (140, 54, 38), (196, 104, 48), (222, 158, 90)]),
             "paddle": ([0, 0.4, 0.8, 0.9, 1], [(134, 52, 44), (120, 44, 48), (134, 50, 46), ORANGE, ORANGE])}
    for name, (stops, colours) in fills.items():
        x, y, w, h = PATCHES[name]
        colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = ramp(np.linspace(0, 1, h), stops, colours)[:, None], True
    x, y, w, h = PATCHES["eye"]
    colour[y + 1:y + 3, x + 8:x + 11] = (116, 122, 142)  # the light of the sky in the black eye
    x, y, w, h = PATCHES["feeler"]
    t, q = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = paint_whip(t, q), True
    x, y, w, h = PATCHES["thread"]
    t, q = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    # dark red with a cream band at each joint; the two short whips end in orange
    threads = ramp(t, [0, 0.30, 0.54, 0.80, 1], [(150, 46, 40), (128, 30, 38), (140, 30, 36), (186, 44, 36), (240, 170, 64)])
    for at, half in ((0.03, 0.03), (0.31, 0.030), (0.54, 0.028)):
        threads = mix(threads, CREAM, step(half, 0.6 * half, np.abs(t - at)))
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
CRAWL_TIME, CRAWL_SPEED = 0.84, 0.40    # seconds for a step, lengths per second
DART_TIME, DART_SPEED = 0.42, 0.85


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
                spread_, ahead = 0.040 + 0.014 * number, 0.390 - 0.010 * number
                goal = np.array([hip[0] + spread_ - 0.012 * first, 0.160 - 0.013 * number + 0.018 * second, hip[2] - ahead])
                pose.feet[f"leg_{name}_{number}"] = flipped(goal - foot, side)
            pose.feelers[side] = feel(side, -14 - 2 * second, -6 + 4 * third, -22 + 4 * third, -8 + 5 * third)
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
