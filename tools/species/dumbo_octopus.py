"""Dumbo octopus (Grimpoteuthis discoveryi): model, texture and animations.

    python tools/species/dumbo_octopus.py            writes the three asset files
    python tools/species/dumbo_octopus.py --layout   writes a texture that shows the layout instead

An animal of 16 cm total length at real size, from the rounded end of the mantle to the tips of the arms: 16 units to the
block, so 2.56 units. It swims with the mantle ahead, so that end looks towards -Z and the web trails behind.

The web is what makes this animal, and what is hard to build of stiff pieces: eight arms that spread like the ribs of an
umbrella, with skin between them that must not tear. So an arm is a bar of three pieces, and the skin between two arms is a
triangle from the crown to the first joint and behind it a strip as far as the second. For every pose these follow
from the arms: they are turned, moved and stretched until their edges lie inside the bars on both sides (`fit`). A triangle
fits exactly however far the arms open; what is missing on the strip is less than the width of a bar.

Arms and web pieces are all modelled at the top of the crown, pointing back, and brought to their place by the rest
rotation of their bones. So the X rotation of an arm opens it (positive) or closes it wherever it is.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import mix, noise, polyline_distance, ramp, step

NAME = "dumbo_octopus"
WIDTH, HEIGHT = 256, 256
DENSITY = 78        # texels per unit: a texel is 0.8 mm of octopus
EYE_DENSITY = 120


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def about_z(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# ---------------------------------------------------------------------------------------------
# Mantle and head: one skin, without a neck. Behind the eyes it ends in a dome, about whose middle the crown turns like
# the ball in a socket, so that nothing opens however the web is held.

AXIS = 0.445                          # height of the middle of the body
#          z      half width, up, down, middle above the axis
BODY = [(-1.280, 0.075, 0.075, 0.075, 0.000),
        (-1.245, 0.190, 0.190, 0.190, 0.000),
        (-1.150, 0.312, 0.314, 0.312, 0.002),
        (-0.985, 0.398, 0.404, 0.398, 0.004),
        (-0.720, 0.420, 0.430, 0.420, 0.005),
        (-0.400, 0.362, 0.374, 0.384, 0.002),
        (-0.140, 0.318, 0.320, 0.334, 0.000),
        (0.052, 0.285, 0.284, 0.287, 0.000),
        (0.100, 0.145, 0.145, 0.145, 0.000)]
SECTORS = 12
SOCKET = np.array([0.0, AXIS, -0.12])  # what mantle and crown turn about
BODY_CORNER = (2, 106)                 # column of the front end, row of the middle of the back


def body_rings():
    turns = np.radians(np.arange(SECTORS + 1) * 360 / SECTORS - 180)  # from the belly up the left side, over the back and down the right
    rings = []
    for z, w, up, down, middle in BODY:
        c = np.cos(turns)
        rings.append(np.stack([w * np.sin(turns), AXIS + middle + np.where(c > 0, up, down) * c, np.full(len(turns), z)], axis=1))
    return rings


def add_body(mesh, far=False):
    rings = body_rings()
    along = np.concatenate([[0.02], 0.02 + np.cumsum([np.linalg.norm(b[3] - a[3]) for a, b in zip(rings, rings[1:])])])
    arcs = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]) for r in rings]
    arcs = [a - a[SECTORS // 2] for a in arcs]

    def corner(i, k):
        x, y, z = rings[i][k]
        return (BODY_CORNER[0] + along[i] * DENSITY, BODY_CORNER[1] + arcs[i][k] * DENSITY), (along[i], arcs[i][k], x, y, z, (k - 6) * 30)
    steps = ((0, 2), (2, 4), (4, 7)) if far else [(i, i + 1) for i in range(len(rings) - 1)]
    points = range(0, SECTORS + 1, 2 if far else 1)
    for i, j in steps:
        for a, b in zip(points, points[1:]):
            corners = [corner(r, k) for r, k in ((i, a), (j, a), (j, b), (i, b))]
            mesh.add([rings[i][a], rings[j][a], rings[j][b], rings[i][b]], [uv for uv, _ in corners], inside=(0, AXIS, (BODY[i][0] + BODY[j][0]) / 2),
                     island="body", attrs=[more for _, more in corners], mirrored=far)
    # The two ends are flat and small. They show a round patch of skin of their own.
    for ring, ahead in ((rings[0], -1),) if far else ((rings[0], -1), (rings[-1], 1)):
        r = 0.075 if ahead < 0 else 0.145
        uvs = [(CAP[0] + 8 + (p[0] / r) * 6, CAP[1] + 8 - ((p[1] - AXIS) / r) * 6) for p in ring]
        for picks in ((0, 1, 2, 3), (3, 4, 5, 6), (6, 7, 8, 9), (9, 10, 11, 0), (0, 3, 6, 9)) if not far else ((0, 2, 4, 6), (6, 8, 10, 0)):
            mesh.add([ring[i] for i in picks], [uvs[i] for i in picks], outward=(0, 0, ahead), island="cap",
                     attrs=[((ring[i][0]) / r, (ring[i][1] - AXIS) / r) for i in picks], mirrored=far or ahead > 0)


CAP = (80, 226)

EYE = {"centre": (0.338, AXIS + 0.050, -0.190), "normal": (0.94, 0.16, -0.10), "radius": 0.066}
EYE_CORNER, LID_CORNER = (104, 228), (220, 130)


def eye_frame():
    normal = unit(EYE["normal"])
    ahead = unit(np.array([0, 0, -1]) - normal * np.dot(normal, (0, 0, -1)))
    return np.array(EYE["centre"]), normal, ahead, np.cross(ahead, normal) * np.sign(np.cross(ahead, normal)[1])


def add_eyes(mesh, far=False):
    """A soft mound, and out of it the dark ball of the eye."""
    centre, normal, ahead, up = eye_frame()
    r = EYE["radius"]
    turns = np.radians(np.arange(8) * 45 + 22.5)
    wheel = [np.cos(t) * ahead + np.sin(t) * up for t in turns]
    rim, foot = [centre + r * w for w in wheel], [centre - 0.070 * normal + 2.05 * r * w for w in wheel]
    top = centre + 0.030 * normal
    middle = (EYE_CORNER[0] + 9.5, EYE_CORNER[1] + 9.5)
    uvs = [(middle[0] - np.cos(t) * r * EYE_DENSITY, middle[1] - np.sin(t) * r * EYE_DENSITY) for t in turns]
    disc = [(np.cos(t), np.sin(t)) for t in turns]
    for side in (1, -1):
        flip, copy = np.array([side, 1, 1]), far or side == -1
        if far:
            big = [centre + 1.1 * r * w for w in wheel]
            mesh.add([big[i] * flip for i in (0, 2, 4, 6)], [uvs[i] for i in (0, 2, 4, 6)], outward=normal * flip, island="eye", mirrored=True)
            continue
        for i in range(8):
            j = (i + 1) % 8
            mesh.add([rim[i] * flip, rim[j] * flip, top * flip], [uvs[i], uvs[j], middle], outward=normal * flip, island="eye",
                     attrs=[disc[i], disc[j], (0, 0)], mirrored=copy)
            u, v = LID_CORNER
            mesh.add([rim[i] * flip, rim[j] * flip, foot[j] * flip, foot[i] * flip], [(u + 4 * i + 1, v + 1), (u + 4 * i + 5, v + 1), (u + 4 * i + 5, v + 9), (u + 4 * i + 1, v + 9)],
                     inside=(centre - 0.3 * normal) * flip, island="lid", attrs=[(i / 8, 0, 0), (i / 8 + 0.125, 0, 0), (i / 8 + 0.125, 1, 0), (i / 8, 1, 0)], mirrored=copy)


FUNNEL_CORNER = (220, 110)


def add_funnel(mesh):
    """Short and wide, close below the head. Its opening looks back."""
    turns = np.radians((-100, -50, 0, 50, 100))
    wide = [np.array([0.105 * np.sin(t), AXIS - 0.262 - 0.105 * np.cos(t), -0.20]) for t in turns]
    slim = [np.array([0.062 * np.sin(t), AXIS - 0.300 - 0.062 * np.cos(t), 0.035]) for t in turns]
    x, y = FUNNEL_CORNER
    for i in range(4):
        uvs = [(x + 1, y + 1 + 3 * i), (x + 19, y + 1 + 3 * i), (x + 19, y + 4 + 3 * i), (x + 1, y + 4 + 3 * i)]
        mesh.add([wide[i], slim[i], slim[i + 1], wide[i + 1]], uvs, inside=(0, AXIS - 0.28, -0.1), island="funnel", attrs=[(0, i / 4), (1, i / 4), (1, (i + 1) / 4), (0, (i + 1) / 4)])
    hole = [p * (0.9, 1, 1) + (0, 0.004, -0.02) for p in (slim[0], slim[1], slim[3], slim[4])]
    mesh.add(hole, [(x + 23, y + 2), (x + 23, y + 8), (x + 30, y + 8), (x + 30, y + 2)], outward=(0, 0, 1), island="hole", mirrored=True)


# ---------------------------------------------------------------------------------------------
# The ears. A paddle, thick along its middle where the cartilage lies, given by its cross-sections along the span.

FIN_ROOT = np.array([0.330, AXIS + 0.170, -0.455])
FIN_LIFT = 10                         # degrees above level at rest
#       span   front   back   thickness  how far it bends up
FIN = [(-0.05, -0.115, 0.110, 0.100, 0.000),
       (0.180, -0.175, 0.170, 0.080, 0.012),
       (0.370, -0.222, 0.238, 0.062, 0.020),
       (0.570, -0.220, 0.272, 0.044, 0.016),
       (0.740, -0.150, 0.240, 0.028, 0.000),
       (0.830, -0.030, 0.130, 0.012, -0.012)]
FIN_JOINT = 2                         # the outer half begins at this cross-section
FIN_CORNER = (4, 221)


def fin_frame():
    c, s = np.cos(np.radians(FIN_LIFT)), np.sin(np.radians(FIN_LIFT))
    return np.array([c, s, 0]), np.array([-s, c, 0])


def fin_point(p, z, up):
    span, normal = fin_frame()
    return FIN_ROOT + p * span + up * normal + (0, 0, z)


def fin_section(i, back=0.0):
    """Its corners. With `back` only the ridges begin earlier: the two edges lie on the axis the ear bends about."""
    p, front, rear, thick, bend = FIN[i]
    ridge = 0.35 * front + 0.05 * rear
    half = 0.5 * thick
    return [fin_point(p - (back if u else 0), z, bend + u) for z, u in ((front, 0), (ridge, half), (rear, 0), (ridge, -half))], (p, front, rear, ridge)


def add_fin(mesh, outer, side, far=False):
    stations = range(FIN_JOINT, len(FIN)) if outer else range(FIN_JOINT + 1)
    if far:
        stations = (2, 4, 5) if outer else (0, 2)
    flip = np.array([side, 1, 1])
    for i, j in zip(stations, list(stations)[1:]):
        # the outer half begins a little inside the inner one, or a slit opens where the ear bends
        a, (p0, front0, rear0, ridge0) = fin_section(i, 0.015 if outer and i == FIN_JOINT else 0.0)
        b, (p1, front1, rear1, ridge1) = fin_section(j)
        place = lambda p, z: (FIN_CORNER[0] + (p + 0.05) * DENSITY, FIN_CORNER[1] + 2 + (z + 0.222) * DENSITY * 0.78)
        if far:
            mesh.add([a[0] * flip, b[0] * flip, b[2] * flip, a[2] * flip], [place(p0, front0), place(p1, front1), place(p1, rear1), place(p0, rear0)],
                     outward=(0, 1, 0), island="fin", mirrored=True)
            continue
        middle = (np.mean(a, axis=0) + np.mean(b, axis=0)) / 2 * flip
        for k, m, z0, z1, z2, z3 in ((0, 1, front0, front1, ridge1, ridge0), (1, 2, ridge0, ridge1, rear1, rear0), (2, 3, rear0, rear1, ridge1, ridge0), (3, 0, ridge0, ridge1, front1, front0)):
            flat = [(p0, z0), (p1, z1), (p1, z2), (p0, z3)]
            mesh.add([a[k] * flip, b[k] * flip, b[m] * flip, a[m] * flip], [place(*q) for q in flat], inside=middle, island="fin", attrs=flat, mirrored=side == -1 or k > 1)


# ---------------------------------------------------------------------------------------------
# The crown: arms and web. Everything here is relative to its middle, with the arms pointing back (+Z) and out from the axis.

CROWN = SOCKET + (0, 0, 0.143)
RADIUS = 0.272                        # from the axis to the first joint of an arm
PIECES = (0.60, 0.46, 0.21)           # length of the three pieces of an arm
AZIMUTHS = [22.5 + 45 * k for k in range(8)]    # of the arms, from the back towards the animal's left; no arm lies on the plane of symmetry
REST = np.array([11.0, 2.0, -9.0])     # how far each piece opens from the axis, in degrees
#           distance  half width  ridge above the middle  edges and inside below it
SECTIONS = np.array([(0.00, 0.128, 0.026, 0.000, 0.020),
                     (0.60, 0.056, 0.040, 0.011, 0.031),
                     (1.06, 0.040, 0.029, 0.011, 0.026),
                     (1.17, 0.030, 0.020, 0.012, 0.016),
                     (1.27, 0.008, 0.004, 0.004, 0.004)])
WEB_HEM = 0.37                        # length of the outer strip in the middle between two arms
SAG = 0.022                           # how far the skin sinks between them
LINING = 0.014                        # the dark inside is a sheet of its own, this far under the outer one


def arm_points(opening, azimuth):
    """Crown, first and second joint and tip of an arm."""
    turn, points = about_z(azimuth), [np.array([0, RADIUS, 0.0])]
    for length, angle in zip(PIECES, np.radians(opening)):
        points.append(points[-1] + length * np.array([0, np.sin(angle), np.cos(angle)]))
    return [turn @ p for p in points]


def web_apex(k):
    """Where the arms k and k + 1 meet at the crown."""
    return about_z(AZIMUTHS[k] + 22.5) @ (0, RADIUS / np.cos(np.radians(22.5)), 0)


def frame_between(start, end, across):
    """Axes of a piece of web: x from the arm on its right to that on its left, z along it."""
    along = unit(end - start)
    across = unit(across - along * np.dot(across, along))
    return np.stack([across, np.cross(along, across), along], axis=1)


def fit(k, one, two):
    """The two pieces of web between the arm k and the next one, for the points of both: rotation, place and the
    lengths that decide their scale. In the frame of a piece the arm k + 1 lies at -X."""
    a, b = two, one
    inner_end = (a[1] + b[1]) / 2
    inner = (frame_between(web_apex(k), inner_end, b[1] - a[1]), web_apex(k), (np.linalg.norm(b[1] - a[1]),), np.linalg.norm(inner_end - web_apex(k)))
    outer_end = (a[2] + b[2]) / 2
    outer = (frame_between(inner_end, outer_end, (b[1] - a[1]) + (b[2] - a[2])), inner_end,
             (np.linalg.norm(b[1] - a[1]), np.linalg.norm(b[2] - a[2])), np.linalg.norm(outer_end - inner_end))
    return inner, outer


AT_REST = [arm_points(REST, azimuth) for azimuth in AZIMUTHS]
WEB_AT_REST = [fit(k, AT_REST[k], AT_REST[(k + 1) % 8]) for k in range(8)]
# The strip is built for the pose halfway between closed and open, where it widens a little towards the hem.
STRIP = (WEB_AT_REST[0][1][2][0] * 0.94, WEB_AT_REST[0][1][2][0] * 1.24)
OVERLAP = 0.012                       # the strip is a little wider than the way between the arms: a gap would be worse than an edge

ARM_CORNER = {0: (137, 2), 1: (137, 56)}        # two painted arms, each with its back above and its inside below
WEB_CORNER = {("out", 0): (134, 110), ("out", 1): (134, 158), ("in", 0): (134, 206)}
WEB_WIDEN = 1.45                      # texels are square when the web is half open


def arm_section(s, shrink=1.0):
    """Half width, and the corners of an arm: the ridge, both edges of its back, and the strip with the suckers, which hangs just
    below the lining of the web. At the free tip it closes with the back."""
    w, over, under, inside = (np.interp(s, SECTIONS[:, 0], column) * shrink for column in SECTIONS[:, 1:].T)
    inner = w * (np.interp(s, (0, 0.6), (0.92, 0.72)) if s < 1.06 else 1.0)
    return w, np.array([(0, over), (w, -under), (-w, -under), (inner, -inside), (-inner, -inside)])


def add_arm(mesh, piece, pivot, variant, first_use, far=False):
    start = sum(PIECES[:piece])
    stations = {0: (0.0, 0.60), 1: (0.60, 1.06), 2: (1.06, 1.17, 1.27)}[piece]
    if far and piece == 2:
        stations = (1.06, 1.27)
    x, y = ARM_CORNER[variant]
    back, inside = y + 14, y + 38
    for s0, s1 in zip(stations, stations[1:]):
        hidden = 0.030 if piece and s0 == stations[0] else 0.0  # each piece begins inside the one before
        (w0, p0), (w1, p1) = arm_section(s0, 0.82 if hidden else 1.0), arm_section(s1)
        ring0 = [pivot + (a, b, s0 - start - hidden) for a, b in p0]
        ring1 = [pivot + (a, b, s1 - start) for a, b in p1]
        middle = (np.mean(ring0, axis=0) + np.mean(ring1, axis=0)) / 2
        place = lambda s, a, row: (x + s * DENSITY, row + a * DENSITY)
        if far and piece == 2:
            mesh.add([ring0[1], ring1[0], ring0[2]], [place(s0, w0, back), place(s1, 0, back), place(s0, -w0, back)], outward=(0, 1, 0), island=f"arm_{variant}", mirrored=True)
            continue
        for m, n, row, e0, e1, kind in ((0, 1, back, 0, 1, 0), (0, 2, back, 0, -1, 0), (3, 4, inside, 1, -1, 1)):
            if far and kind:
                continue
            flat = [(s0, e0 * w0, w0), (s1, e0 * w1, w1), (s1, e1 * w1, w1), (s0, e1 * w0, w0)]
            more = {"outward": (0, -1, 0)} if kind else {"inside": middle}
            mesh.add([ring0[m], ring1[m], ring1[n], ring0[n]], [place(s, a, row) for s, a, _ in flat], island=f"arm_{variant}",
                     attrs=[(*q, kind) for q in flat], mirrored=far or not first_use, **more)


def add_web(mesh, outer, pivot, k, seen, far=False):
    """A piece of web with its lining, creased along the middle."""
    rest = WEB_AT_REST[k][int(outer)]
    length = rest[3]
    for sheet in ("out", "in"):
        variant = k % 2 if sheet == "out" else 0
        x, y = WEB_CORNER[sheet, variant]
        down = LINING if sheet == "in" else 0.0
        middle, first_use = y + 23, (sheet, variant, outer) not in seen
        seen.add((sheet, variant, outer))

        def corner(half, s, depth, width):
            """`half` is -1 at one arm, 1 at the other; `s` is counted from the crown, along the arms."""
            ahead = PIECES[0] if outer else 0.0
            point = pivot + (half * width / 2, -depth, (s - ahead) / (PIECES[1] if outer else PIECES[0]) * length)
            return point, (x + s * DENSITY, middle + half * width / 2 * DENSITY * WEB_WIDEN), (s, half * width / 2, half)
        if outer:
            hem = PIECES[0] + WEB_HEM
            left = [corner(-1, 0.585, down, STRIP[0]), corner(-1, 1.06, down, STRIP[1]), corner(0, hem, SAG + down, 0), corner(0, 0.585, SAG + down, 0)]
            right = [corner(1, 0.585, down, STRIP[0]), corner(1, 1.06, down, STRIP[1]), corner(0, hem, SAG + down, 0), corner(0, 0.585, SAG + down, 0)]
            halves = [left, right]
            if far:
                halves = [[left[0], left[1], right[1], right[0]]]
        else:
            base = rest[2][0]

            def end(half, depth):
                # It reaches a little under the strip, or a slit opens where the web bends far out; and the lining reaches under
                # the arms, or their pale backs show from inside between it and the suckers.
                point, uv, more = corner(half, PIECES[0], depth, base)
                return point + (half * (0.022 if sheet == "in" else 0), 0, 0.010), uv, more
            halves = [[corner(0, 0, down, 0), end(half, down), end(0, SAG + down)] for half in (-1, 1)]
            if far:
                halves = [[corner(0, 0, down, 0), end(-1, down), end(1, down)]]
        for half in halves:
            mesh.add([p for p, _, _ in half], [uv for _, uv, _ in half], outward=(0, 1 if sheet == "out" else -1, 0), island=f"web_{sheet}_{variant}",
                     attrs=[more for _, _, more in half], mirrored=far or not first_use)


MOUTH_CORNER = (226, 226)
MOUTH_RADIUS, MOUTH_DEPTH = 0.284, 0.060


def add_mouth(mesh):
    """Seen from behind, when the web is open: the dark floor of the crown rises to the lips. The clips widen it with the web."""
    rim = [CROWN + about_z(a) @ (0, MOUTH_RADIUS, MOUTH_DEPTH) for a in range(0, 360, 45)]
    tip = CROWN + (0, 0, 0.20)
    x, y = MOUTH_CORNER[0] + 14, MOUTH_CORNER[1] + 14
    uvs = [(x - 13 * np.sin(np.radians(a)), y - 13 * np.cos(np.radians(a))) for a in range(0, 360, 45)]
    for i in range(8):
        mesh.add([rim[i], rim[(i + 1) % 8], tip], [uvs[i], uvs[(i + 1) % 8], (x, y)], outward=(0, 0, 1), island="mouth", mirrored=True)


SIDES = ((1, "right"), (-1, "left"))


def build():
    """The model, and the rest rotation of its bones."""
    model, rest, seen = Model(NAME, WIDTH, HEIGHT), {}, set()
    model.bone("root", None, (0, 0, 0))
    mantle = model.bone("mantle", "root", SOCKET)
    model.far["mantle"] = Mesh()
    for mesh, far in ((mantle, False), (model.far["mantle"], True)):
        add_body(mesh, far)
        add_eyes(mesh, far)
    add_funnel(mantle)
    for side, word in SIDES:
        flip = np.array([side, 1, 1])
        joint = fin_point(FIN[FIN_JOINT][0], 0, FIN[FIN_JOINT][4]) * flip
        for name, parent, pivot, outer in ((f"fin_{word}", "mantle", FIN_ROOT * flip, False), (f"fin_{word}_2", f"fin_{word}", joint, True)):
            add_fin(model.bone(name, parent, pivot), outer, side)
            model.far[name] = Mesh()
            add_fin(model.far[name], outer, side, far=True)
    model.bone("web", "root", SOCKET)
    add_mouth(model.bone("mouth", "web", CROWN))
    model.far["mouth"] = Mesh()
    for k, azimuth in enumerate(AZIMUTHS):
        start = pivot = CROWN + about_z(azimuth) @ (0, RADIUS, 0)
        for piece in range(3):
            name, parent = arm_bone(k, piece), arm_bone(k, piece - 1) if piece else "web"
            pivot = start + (0, 0, sum(PIECES[:piece]))
            add_arm(model.bone(name, parent, pivot), piece, pivot, k % 2, k < 2)
            model.far[name] = Mesh()
            add_arm(model.far[name], piece, pivot, k % 2, False, far=True)
            rest[name] = (REST[0], 0, azimuth) if piece == 0 else (REST[piece] - REST[piece - 1], 0, 0)
        for outer in (False, True):
            turn, place, _, _ = WEB_AT_REST[k][int(outer)]
            name, pivot = web_bone(k, outer), CROWN + place
            add_web(model.bone(name, "web", pivot), outer, pivot, k, seen)
            model.far[name] = Mesh()
            add_web(model.far[name], outer, pivot, k, seen, far=True)
            rest[name] = tuple(angles(turn))
    return model, rest


def arm_bone(k, piece):
    return f"arm_{k + 1}" + (f"_{piece + 1}" if piece else "")


def web_bone(k, outer):
    return f"web_{k + 1}" + ("_2" if outer else "")


# ---------------------------------------------------------------------------------------------
# Painting. Milky skin that light seems to enter: lilac where it is thick, rose where blood shines through, and wine red
# on the web, its edge and its inside.

MILK, LILAC, ROSE = (236, 231, 238), (187, 179, 214), (224, 186, 194)
WINE, DEEP = (146, 86, 110), (92, 46, 68)
NOSE = (232, 217, 226)                # where all of the skin meets at the end of the mantle


def veins(x, y, lines, width=0.011):
    """Faint vessels along the given lines, thinner towards their ends."""
    shown = np.zeros(np.shape(x))
    wander = 0.018 * (noise(x / 0.07, y / 0.07, 91) - 0.5)
    for line in lines:
        distance, along = polyline_distance(x + wander, y - wander, line)
        shown = np.maximum(shown, step(1.0, 0.2, distance / width) * (1 - 0.75 * along))
    return shown


def milky(x, y, seed):
    cloud = 0.6 * noise(x / 0.30, y / 0.30, seed) + 0.4 * noise(x / 0.12, y / 0.12, seed + 1)
    colour = mix(np.full((*np.shape(x), 3), MILK, float), LILAC, 0.75 * step(0.42, 0.80, cloud))
    return mix(colour, ROSE, 0.55 * step(0.50, 0.78, noise(x / 0.38 + 9, y / 0.38 + 4, seed + 2)))


# Along the body and round it, from the middle of the back: from the base of each ear forwards, forking; not alike on both sides.
BODY_VEINS = [[(0.96, 0.44), (0.80, 0.40), (0.66, 0.44), (0.50, 0.36), (0.33, 0.38)], [(0.80, 0.40), (0.70, 0.27), (0.55, 0.20), (0.42, 0.10)],
              [(0.66, 0.44), (0.55, 0.56), (0.44, 0.60)], [(0.55, 0.20), (0.47, 0.25), (0.38, 0.24)],
              [(0.96, -0.45), (0.83, -0.38), (0.68, -0.37), (0.54, -0.45), (0.36, -0.42)], [(0.83, -0.38), (0.74, -0.24), (0.57, -0.17), (0.40, -0.20)],
              [(0.68, -0.37), (0.60, -0.29), (0.46, -0.30)], [(0.98, 0.78), (0.82, 0.84), (0.68, 0.80), (0.50, 0.92)], [(0.98, -0.76), (0.84, -0.85), (0.70, -0.86), (0.54, -0.78)],
              [(0.84, -0.85), (0.74, -1.00), (0.62, -1.08)], [(0.82, 0.84), (0.72, 0.98), (0.58, 1.04)]]
# Between two arms: distance from the crown, and aside.
WEB_VEINS = [[(0.16, 0.0), (0.34, 0.02), (0.52, -0.01), (0.70, 0.02), (0.92, 0.01)], [(0.34, 0.02), (0.50, 0.07), (0.68, 0.08), (0.90, 0.11)],
             [(0.52, -0.01), (0.66, -0.06), (0.80, -0.06), (0.95, -0.10)], [(0.68, 0.08), (0.78, 0.055), (0.90, 0.06)]]


def paint_body(attrs):
    s, arc, x, y, z, turn = (attrs[..., i] for i in range(6))
    back = np.cos(np.radians(turn))
    colour = milky(s, arc, 11)
    colour = mix(colour, LILAC, 0.42 * step(0.1, -0.95, back))                    # thicker shade below
    # the gut and the gill hearts shine through the middle of the mantle as a soft darker cloud
    inside = np.exp(-((z + 0.70) / 0.26) ** 2 - ((back + 0.15) / 0.55) ** 2)
    colour = mix(colour, (166, 146, 186), 0.42 * inside * (0.6 + 0.8 * noise(s / 0.16, arc / 0.16, 17)))
    colour = mix(colour, (170, 134, 172), 0.50 * veins(s, arc, BODY_VEINS))
    colour = mix(colour, NOSE, step(0.26, 0.04, s))
    # the base of the ears: cartilage shines white, with a shadow behind
    root = np.sqrt((np.abs(x) - 0.36) ** 2 + (y - FIN_ROOT[1]) ** 2 + ((z - FIN_ROOT[2]) / 1.4) ** 2)
    colour = mix(colour, (164, 142, 180), 0.50 * step(0.21, 0.10, root))
    # a paler brow, and a rosy lilac shade round the eye
    centre = np.array(EYE["centre"])
    eye = np.sqrt((np.abs(x) - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2)
    colour = mix(colour, (188, 150, 178), 0.55 * step(0.27, 0.12, eye))
    # the opening of the mantle below the head: a soft fold from eye to eye
    edge = z + 0.245 - 0.10 * step(-0.2, 0.4, back)
    fold = step(0.05, -0.30, back)
    colour = mix(colour, (142, 112, 152), 0.62 * fold * step(0.035, 0.012, np.abs(edge)))
    colour = mix(colour, (246, 240, 244), 0.45 * fold * step(0.040, 0.020, np.abs(edge + 0.055)))
    # fine wrinkles across the back of the head, and the first shade of the web
    wrinkle = 0.5 + 0.5 * np.sin(2 * np.pi * (z / 0.050 + 0.8 * noise(arc / 0.22, z / 0.2, 27)))
    colour = colour * (1 - 0.030 * wrinkle * step(-0.36, -0.14, z))[..., None]
    colour = mix(colour, (204, 172, 194), 0.40 * step(-0.12, 0.0, z))
    return mix(colour, NOSE, step(0.0, 0.07, z))


def paint_cap(attrs):
    x, y = attrs[..., 0], attrs[..., 1]
    return np.broadcast_to(np.array(NOSE, float), (*x.shape, 3))


def fin_edges(p):
    table = np.array(FIN)
    return np.interp(p, table[:, 0], table[:, 1]), np.interp(p, table[:, 0], table[:, 2])


def paint_fin(attrs):
    p, z = attrs[..., 0], attrs[..., 1]
    front, rear = fin_edges(p)
    rim = np.minimum(np.minimum(z - front, rear - z), 0.83 - p)
    colour = milky(p + 5, z, 31)
    # the cartilage: a broad white wedge from the base
    wedge = step(0.10, 0.02, np.abs(z + 0.015) - 0.05 * p) * step(0.62, 0.05, p)
    colour = mix(colour, (246, 243, 246), 0.65 * wedge)
    # muscle fibres run out like a fan
    fan = np.arctan2(z + 0.01, p + 0.30)
    fibre = 0.5 + 0.5 * np.sin(fan * 58 + 1.5 * noise(p / 0.2, z / 0.2, 33))
    colour = mix(colour, LILAC, 0.36 * fibre * step(0.10, 0.45, p))
    colour = mix(colour, (228, 178, 192), 0.75 * step(0.085, 0.02, rim) * step(0.05, 0.25, p))
    return mix(colour, (188, 122, 146), 0.70 * step(0.026, 0.010, rim) * step(0.05, 0.25, p))


def sucker_places():
    """One row, largest halfway along the arm, as in this genus, and tiny at the tip."""
    places, s = [], 0.24
    while s < 1.23:
        r = np.interp(s, (0.2, 0.6, 1.0, 1.3), (0.017, 0.026, 0.020, 0.009))
        places.append((s, r))
        s += 2.9 * r
    return places


def paint_arm(attrs, seed):
    s, a, w, kind = (attrs[..., i] for i in range(4))
    share = np.abs(a) / np.maximum(w, 1e-6)
    back = milky(s + 11 * seed, a, seed)
    back = mix(back, (192, 152, 176), 0.55 * step(0.02, 0.55, s))
    back = mix(back, WINE, 0.90 * step(0.35, 1.12, s + 0.05 * noise(s / 0.1, a / 0.05, seed + 3)))
    back = mix(back, (244, 234, 240), 0.55 * step(0.036, 0.010, np.abs(a)) * step(1.15, 0.45, s))   # the arm itself, a pale streak in the skin
    back = mix(back, back * 0.84, 0.8 * step(0.45, 0.95, share) * step(0.1, 0.4, s))
    inside = mix(np.full((*s.shape, 3), (142, 82, 104), float), DEEP, step(0.35, 1.0, np.abs(a) / np.maximum(w, 1e-6)))
    disc, bowl, cirrus = np.zeros(s.shape), np.zeros(s.shape), np.zeros(s.shape)
    places = sucker_places()
    for (at, r), (after, _) in zip(places, places[1:] + [(1.26, 0)]):
        distance = np.hypot(s - at, a)
        disc = np.maximum(disc, step(1.10 * r, 0.80 * r, distance))
        bowl = np.maximum(bowl, step(0.55 * r, 0.30 * r, distance))
        # between two suckers a pair of cirri, fine threads that reach to the side
        cirrus = np.maximum(cirrus, step(0.010, 0.005, np.abs(s - (at + after) / 2)) * (np.abs(a) > 0.4 * r) * (np.abs(a) < np.minimum(0.70 * w, 0.030)))
    inside = mix(inside, (204, 152, 168), 0.65 * cirrus * step(1.15, 0.9, s))
    inside = mix(inside, (240, 216, 216), 0.95 * disc)
    inside = mix(inside, (188, 132, 146), 0.75 * bowl)
    return np.where((kind > 0.5)[..., None], inside, back)


def hem_at(half):
    """How far out the web reaches between two arms; `half` is -1 and 1 at the arms."""
    return PIECES[0] + WEB_HEM - 0.012 + (1.06 - PIECES[0] - WEB_HEM + 0.012) * np.abs(half) ** 1.9


def beyond_hem(island):
    """The texels of a painted web that lie outside its hem, whether a face shows them or not."""
    _, sheet, variant = island.split("_")
    x, y = WEB_CORNER[sheet, int(variant)]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    s, away = (xs - x) / DENSITY, np.abs(ys - y - 23) / DENSITY / WEB_WIDEN
    half = away / np.interp(s, (PIECES[0] - 0.015, 1.06), np.array(STRIP) / 2)
    return (away < 0.3) & (s > hem_at(np.minimum(half, 1))) & (s < 1.15)


def paint_web(attrs, sheet, seed):
    s, a, half = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    hem = hem_at(half)
    rim = hem - s
    if sheet == "out":
        colour = milky(s + 5 * seed, a, seed)
        colour = mix(colour, (188, 158, 192), 0.62 * step(0.05, 0.60, s))
        colour = mix(colour, (178, 122, 148), 0.72 * step(0.42, 0.95, s + 0.07 * noise(s / 0.14, a / 0.07, seed + 4)))
        colour = mix(colour, (136, 88, 126), 0.36 * veins(s, a * (1 if seed == 61 else -1), WEB_VEINS))
        colour = mix(colour, (232, 218, 230), 0.32 * step(0.45, 0.0, np.abs(half)) * step(0.62, 0.25, s))
        colour = mix(colour, WINE, 0.75 * step(0.10, 0.03, rim))
        return mix(colour, (118, 60, 84), 0.80 * step(0.034, 0.012, rim))
    colour = mix(np.full((*s.shape, 3), DEEP, float), (128, 70, 94), step(0.15, 0.85, s))
    colour = mix(colour, (150, 92, 116), 0.45 * step(0.45, 0.75, noise(s / 0.16, a / 0.10, seed)))
    colour = mix(colour, (76, 36, 56), 0.55 * veins(s, a, WEB_VEINS))
    return mix(colour, (172, 108, 128), 0.60 * step(0.045, 0.015, rim))


def paint_eye(attrs):
    """Large and dark, with a violet sheen below and a reflex above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(0.8 * b + 0.25 * a, [-0.9, -0.3, 0.3], [(92, 70, 118), (44, 32, 58), (20, 15, 28)])
    colour = np.where(((np.hypot(a, b) < 0.46))[..., None], (12, 9, 17), colour)
    colour = mix(colour, (128, 96, 140), 0.55 * step(0.86, 0.97, radius))
    colour = np.where((np.hypot(a - 0.32, b - 0.38) < 0.21)[..., None], (248, 248, 252), colour)
    return np.where((np.hypot(a + 0.34, b + 0.36) < 0.13)[..., None], (118, 104, 158), colour)


def paint_lid(attrs):
    v = attrs[..., 1]
    return ramp(v, [0.0, 0.18, 0.45, 1.0], [(150, 106, 142), (206, 178, 206), (232, 222, 234), (204, 180, 204)])


def paint_funnel(attrs):
    v, turn = attrs[..., 0], attrs[..., 1]
    colour = ramp(v, [0.0, 0.7, 1.0], [(176, 154, 192), (226, 212, 226), (206, 160, 180)])
    return colour * (1 - 0.10 * np.abs(2 * turn - 1))[..., None]


PAINTERS = {"body": paint_body, "cap": paint_cap, "fin": paint_fin, "arm_0": lambda m: paint_arm(m, 41), "arm_1": lambda m: paint_arm(m, 53),
            "web_out_0": lambda m: paint_web(m, "out", 61), "web_out_1": lambda m: paint_web(m, "out", 73), "web_in_0": lambda m: paint_web(m, "in", 83),
            "eye": paint_eye, "lid": paint_lid, "funnel": paint_funnel}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = MOUTH_CORNER
    ys, xs = np.mgrid[0:28, 0:28] + 0.5
    away, turn = np.hypot(xs - 14, ys - 14), np.degrees(np.arctan2(xs - 14, 14 - ys)) % 45
    floor = ramp(away, [1.0, 1.8, 2.6, 4.2, 6, 13], [(30, 16, 22), (58, 30, 42), (226, 190, 196), (190, 138, 154), (124, 68, 90), DEEP])
    streak = step(5.0, 2.0, np.abs(turn - 22.5) * away / 14) * step(5.0, 7.0, away)
    colour[y:y + 28, x:x + 28], alpha[y:y + 28, x:x + 28] = mix(floor, (150, 92, 114), 0.6 * streak), True
    x, y = FUNNEL_CORNER
    colour[y:y + 10, x + 22:x + 32], alpha[y:y + 10, x + 22:x + 32] = (70, 44, 62), True
    for island, painter in PAINTERS.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part, cut = np.zeros_like(colour), np.zeros_like(mask)
        part[mask] = painter(attrs[mask])
        if island.startswith("web"):  # the scallops of the hem are cut out of the sheet
            cut = beyond_hem(island)
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = mask | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
        alpha &= ~cut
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
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


# ---------------------------------------------------------------------------------------------
# Animations.

def move_crown(clip, opening, curl=lambda phase, k: 0.0):
    """`opening` gives for a phase and an arm how far its three pieces are open, in degrees from the axis; `curl` how far
    the tip is turned aside. The web follows, and the floor round the mouth keeps touching its lining."""
    def floor(phase):
        angle = np.radians(min(np.mean([opening(phase, k)[0] for k in range(8)]), 50))
        wide = (RADIUS / np.cos(np.radians(22.5)) - 0.003 - LINING / np.cos(angle) + MOUTH_DEPTH * np.tan(angle)) / MOUTH_RADIUS
        return wide, wide, 1
    clip.track("mouth", "scale", floor)
    for k in range(8):
        def turned(phase, piece, k=k):
            now = np.asarray(opening(phase, k), float)
            return now[piece] - REST[piece] - (now[piece - 1] - REST[piece - 1] if piece else 0)
        for piece in range(3):
            clip.rotate(arm_bone(k, piece), lambda phase, piece=piece, k=k, turned=turned: (turned(phase, piece), curl(phase, k) if piece == 2 else 0, 0))

        def piece_of_web(phase, outer, k=k):
            after = (k + 1) % 8
            return fit(k, arm_points(opening(phase, k), AZIMUTHS[k]), arm_points(opening(phase, after), AZIMUTHS[after]))[int(outer)]
        for outer in (False, True):
            rest = WEB_AT_REST[k][int(outer)]
            wide = STRIP if outer else rest[2]

            def rotation(phase, outer=outer, rest=rest, get=piece_of_web):
                value = angles(get(phase, outer)[0]) - angles(rest[0])
                return (value + 180) % 360 - 180

            def position(phase, outer=outer, rest=rest, get=piece_of_web):
                shift = get(phase, outer)[1] - rest[1]
                return -shift[0], shift[1], shift[2]

            def scale(phase, outer=outer, rest=rest, wide=wide, get=piece_of_web):
                _, _, widths, length = get(phase, outer)
                across = (sum(widths) + (2 * OVERLAP if outer else 0)) / sum(wide)
                return across, 1, length / rest[3]
            clip.rotate(web_bone(k, outer), rotation)
            clip.track(web_bone(k, outer), "position", position)
            clip.track(web_bone(k, outer), "scale", scale)


def move_fins(clip, inner, outer, feather=lambda phase: 0.0):
    """Strokes in degrees upwards of the inner half and of the outer one against it; `feather` turns the front edge
    down, of the whole ear: a twist between the halves would open a slit at the joint."""
    for side, word in SIDES:
        late = 0.012 * side  # the ears are never quite in step
        clip.rotate(f"fin_{word}", lambda p, side=side, late=late: (feather(p + late), 0, side * inner(p + late)))
        clip.rotate(f"fin_{word}_2", lambda p, side=side, late=late: (0, 0, side * outer(p + late)))


def animations():
    sine = animkit.sine
    lag = [137.5 * k for k in range(8)]  # degrees; no two arms are in step
    clips = {}

    def common(clip, bob=0.0, nod=0.0, breath=0.012, cycles=1):
        clip.hold("root", "rotation", (0, 0, 0))
        clip.track("root", "position", lambda p: (0, bob * sine(p, 1, 200), 0))
        clip.rotate("mantle", lambda p: (nod * sine(p, 1, 230), 0.4 * nod * sine(p, 1, 80), 0))
        clip.hold("mantle", "position", (0, 0, 0))
        clip.track("mantle", "scale", lambda p: (1 + breath * sine(p, cycles), 1 + breath * sine(p, cycles), 1 - 0.4 * breath * sine(p, cycles)))
        clip.hold("web", "position", (0, 0, 0))

    # Hovering: the web hangs half open like an umbrella, the arms curl at their tips, and the ears hardly stroke.
    idle = animkit.Clip(4.8, 32)
    common(idle, bob=0.03, nod=1.5, cycles=2)
    idle.rotate("web", lambda p: (2.0 * sine(p, 1, 300), 1.5 * sine(p, 1, 40), 0))
    move_fins(idle, lambda p: 6 + 20 * sine(p, 1), lambda p: 4 + 15 * sine(p, 1, 65), lambda p: 7 * sine(p, 1, 90))
    move_crown(idle, lambda p, k: (31 + 4 * sine(p, 1, 20) + 1.5 * sine(p, 1, lag[k]), 44 + 6 * sine(p, 1, 60) + 2.0 * sine(p, 1, lag[k] + 30),
                                   66 + 9 * sine(p, 1, 105) + 8 * sine(p, 1, lag[k] + 60)), lambda p, k: 7 * sine(p, 1, lag[k] + 100))
    clips["idle"] = idle

    # Swimming: large slow strokes of the ears, whose outer half comes after. The web trails and swells a little with each.
    swim = animkit.Clip(2.6, 26)
    common(swim, bob=0.035, nod=2.0)
    swim.rotate("web", lambda p: (3.0 * sine(p, 1, 320), 1.2 * sine(p, 1, 60), 0))
    move_fins(swim, lambda p: 6 + 34 * sine(p, 1), lambda p: 2 + 22 * sine(p, 1, 75), lambda p: 13 * sine(p, 1, 90))
    move_crown(swim, lambda p, k: (11 + 3.5 * sine(p, 1, 30) + 1.0 * sine(p, 1, lag[k]), 3 + 5 * sine(p, 1, 85) + 1.5 * sine(p, 1, lag[k] + 40),
                                   -7 + 7 * sine(p, 1, 140) + 5 * sine(p, 1, lag[k] + 80)), lambda p, k: 4 * sine(p, 1, lag[k]))
    clips["swim"] = swim

    # Fleeing: the web opens and is thrown shut, which shoves the animal ahead. The ears lie back along the head, above the eyes.
    dart = animkit.Clip(1.5, 30)
    common(dart)

    def shut(phase):
        """0 closed, 1 open: opens slowly, closes at once and glides."""
        phase = phase % 1.0
        ease = lambda t: 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))
        return ease(phase / 0.45) if phase < 0.45 else 1 - ease((phase - 0.45) / 0.27)
    dart.track("root", "position", lambda p: (0, 0, 0.10 * shut(p - 0.05) - 0.05))
    dart.track("mantle", "scale", lambda p: (0.96 + 0.04 * shut(p), 0.96 + 0.04 * shut(p), 1.03 - 0.03 * shut(p)))
    dart.hold("web", "rotation", (0, 0, 0))
    span, normal = fin_frame()
    before = np.stack([span, normal, np.cross(span, normal)], axis=1)
    lies = unit((0.34, 0.46, 0.82))
    out = unit(np.array([0.72, 0.66, 0]) - lies * np.dot(lies, (0.72, 0.66, 0)))
    folded = angles(np.stack([lies, out, np.cross(lies, out)], axis=1) @ before.T)
    for side, word in SIDES:
        dart.rotate(f"fin_{word}", lambda p, side=side: (folded[0], side * (folded[1] - 4 * shut(p)), side * folded[2]))
        dart.rotate(f"fin_{word}_2", lambda p, side=side: (0, 0, side * (-6 + 7 * shut(p - 0.08))))
    move_crown(dart, lambda p, k: (9 + 37 * shut(p) + 1.0 * sine(p, 1, lag[k]), 4 + 46 * shut(p - 0.05) + 1.5 * sine(p, 1, lag[k]),
                                   -6 + 65 * shut(p - 0.11) + 3 * sine(p, 1, lag[k])))
    clips["dart"] = dart

    # Out of the water it sinks into itself: the web lies spread on the ground, the mantle over it, and only the breath and the tips still move.
    flop = animkit.Clip(4.0, 24)
    flop.hold("root", "rotation", (0, 0, 0))
    flop.hold("root", "position", (0, 0, 0.30))
    flop.track("mantle", "scale", lambda p: (1.13 + 0.015 * sine(p, 2), 0.70 + 0.030 * sine(p, 2), 1.04))
    flop.rotate("mantle", lambda p: (1, 1.0 * sine(p, 1), 0))
    flop.hold("mantle", "position", (0, -0.095, 0.09))
    flop.hold("web", "rotation", (-90, 0, 0))
    flop.hold("web", "position", (0, -0.085, 0))
    move_fins(flop, lambda p: -30 + 2.5 * sine(p, 1), lambda p: -12 + 4 * sine(p, 1, 60))
    move_crown(flop, lambda p, k: (72 + 0.5 * sine(p, 2, 30), 90.3 + 0.8 * sine(p, 1, lag[k]), 88 + 2 * sine(p, 1, lag[k])),
               lambda p, k: (38 if k % 2 else -30) + 9 * np.sin(2.4 * k) + 8 * sine(p, 1, lag[k]))
    clips["flop"] = flop
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    octopus, resting = build()
    print(f"{len(octopus.faces())} faces, {octopus.far_faces()} from afar, {len(octopus.bones)} bones")
    file = octopus.json(bounds=(0.6, 0.5, 0.03))
    for entry in file["minecraft:geometry"][0]["bones"]:
        if entry["name"] in resting:
            entry["rotation"] = [round(float(v), 3) + 0.0 for v in resting[entry["name"]]]
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", file)
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(octopus) if args.layout else paint(octopus)))
    check_layout(octopus)
