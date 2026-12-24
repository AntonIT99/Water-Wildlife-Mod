"""Builds the common eagle ray (Myliobatis aquila): model, texture and animations.

    python tools/species/common_eagle_ray.py [--layout]

A plain bronze ray with a steep, flat-topped head, a short bill like that of a duck below it, and pointed wings swept backwards. Its
tail is a whip, longer than the disc. It rests on the ground with lowered wings, as it is built here, and flies with them raised.
Every place is (x, d), its distance from the midline and from the tip of the snout. All lengths here are shares of the width W of
the disc, heights too; only `place` turns them into units. Real: 16 units to the metre, W = 70 cm.

The body is a closed loft of rings and stays still. The wings grow out of its flanks: their roots are sunk so deep into it that no
gap opens however they are raised. Each wing is folded so that its tip can bend:

        B1 --------- R1 ------- a, b            leading edge
        | 1      /   |  \\       \\
        |     /  2   |    \\  1_tip R2           B2-R1, B2-R3: seams, hardly bent; the hind part follows the front one a little later
        B2 --------- | 2_tip\\   /              R1-R3, R1-RA: folds, which let the outer wing trail behind the inner one
        | 3      \\   |        \\ c
        B3 --------- R3 ------ RA               trailing edge; 3_tip is the lobe behind B3-R3

1, 2 and 3 turn about one line along the edge of the body, each tip about its fold. `wing_pose` makes the rotations from the angles of the
folds. Narrow tongues reach from one piece into the next and cover what opens between them.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "common_eagle_ray"
WIDTH, HEIGHT = 256, 256
W = 11.2             # units
SNOUT = -0.70        # z of the snout
DENSITY = 20         # texels per unit of the back
HEAD_DENSITY = 24    # of the head, which is unrolled, one half for both sides
UNDER_DENSITY = 19   # of the white side, one half for both sides
TAIL_DENSITY = 12

# ---------------------------------------------------------------------------------------------
# The head: d, half width of the dome, height of the back and of the dome's foot, x and y of the groove below it, x and y of the rim of
# the lobe that runs round the snout and on to the wing, height of the belly

HEAD = [
    (0.000, 0.026, 0.050, 0.046, 0.030, 0.041, 0.028, 0.035, 0.028),
    (0.007, 0.046, 0.055, 0.048, 0.050, 0.042, 0.048, 0.034, 0.022),
    (0.020, 0.061, 0.062, 0.051, 0.069, 0.043, 0.069, 0.034, 0.016),
    (0.034, 0.066, 0.079, 0.055, 0.079, 0.044, 0.084, 0.035, 0.012),
    (0.045, 0.066, 0.117, 0.062, 0.073, 0.047, 0.089, 0.036, 0.010),
    (0.058, 0.072, 0.138, 0.067, 0.075, 0.050, 0.091, 0.038, 0.008),
    (0.072, 0.077, 0.149, 0.070, 0.079, 0.051, 0.093, 0.039, 0.007),
    (0.090, 0.081, 0.153, 0.073, 0.082, 0.053, 0.095, 0.040, 0.005),
    (0.130, 0.089, 0.158, 0.080, 0.091, 0.059, 0.101, 0.045, 0.003),
    (0.175, 0.101, 0.162, 0.085, 0.103, 0.067, 0.101, 0.053, 0.001),
]
# The trunk: d, half width, height of the back, of the widest place and of the belly, half height of the upright flank
TRUNK = [
    (0.240, 0.117, 0.165, 0.072, 0.000, 0.017),
    (0.320, 0.121, 0.160, 0.077, 0.000, 0.017),
    (0.400, 0.110, 0.146, 0.076, 0.004, 0.015),
    (0.475, 0.087, 0.127, 0.074, 0.012, 0.013),
    (0.545, 0.057, 0.108, 0.071, 0.027, 0.010),
    (0.605, 0.036, 0.093, 0.068, 0.043, 0.007),
    (0.655, 0.024, 0.086, 0.069, 0.053, 0.004),
]
BODY = [(d, half, top, high, groove, middle, rim, low, bottom) for d, half, top, high, groove, middle, rim, low, bottom in HEAD]
BODY += [(d, half, top, edge + flank, half * 1.01, edge, half * 0.98, edge - flank, bottom) for d, half, top, edge, bottom, flank in TRUNK]
NECK = 9             # up to this ring the skin is the island "head"; behind it, that of the back and the belly
AT = [ring[0] for ring in BODY]
column = lambda i: [ring[i] for ring in BODY]

# ---------------------------------------------------------------------------------------------
# The wings from above

MID = 0.066          # height of the wing's root
B1, B2, B3 = (0.080, 0.140), (0.082, 0.345), (0.046, 0.580)      # hinges, inside the body
L0, R1, R2, RA, R3, R4 = (0.080, 0.100), (0.288, 0.221), (0.500, 0.440), (0.388, 0.442), (0.250, 0.484), (0.048, 0.612)
LEAD, A, B = (0.165, 0.138), (0.402, 0.309), (0.473, 0.380)
C, BACK, TAILWARD = (0.484, 0.459), (0.162, 0.543), (0.124, 0.585)
OUTLINE = [L0, LEAD, R1, A, B, R2, C, RA, R3, BACK, TAILWARD, R4]


def between(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


M1, S1 = between(B2, R1, 0.48), between(B2, R1, 0.84)
M3 = between(B2, R3, 0.52)
S2, N = between(R1, R3, 0.13), between(R1, R3, 0.50)
S3, P = between(R1, RA, 0.18), between(R1, RA, 0.56)
Q = between(B3, R3, 0.50)
LEAD_IN, A_IN, B_IN, CORE = (0.165, 0.182), (0.390, 0.343), (0.452, 0.401), (0.408, 0.392)

PIECES = {
    "1": [(L0, LEAD, LEAD_IN, B1), (LEAD, R1, S1, LEAD_IN), (B1, LEAD_IN, M1, B2), (LEAD_IN, S1, M1)],
    "1_tip": [(R1, A, A_IN, S3), (A, B, B_IN, A_IN), (B, R2, B_IN), (S3, A_IN, CORE, P), (A_IN, B_IN, C, CORE), (B_IN, R2, C), (P, CORE, C, RA)],
    "2": [(B2, M1, N, M3), (M1, S1, S2, N), (S1, R1, S2), (M3, N, R3)],
    "2_tip": [(R1, S3, S2), (S2, S3, P, N), (N, P, RA, R3)],
    "3": [(B2, M3, Q, B3), (M3, R3, Q)],
    "3_tip": [(Q, R3, BACK, TAILWARD), (B3, Q, TAILWARD, R4)],
}
FAR_PIECES = {
    "1": [(L0, LEAD, M1, B2), (LEAD, R1, M1)],
    "1_tip": [(R1, A, CORE, P), (A, B, R2, CORE), (P, CORE, R2, RA)],
    "2": [(B2, M1, N, M3), (M1, R1, N), (M3, N, R3)],
    "2_tip": [(R1, P, N), (N, P, RA, R3)],
    "3": [(B2, M3, R3, B3)],
    "3_tip": [(B3, R3, BACK, TAILWARD)],
}
PIVOTS = {"1": B2, "2": B2, "3": B2, "1_tip": R1, "2_tip": R1, "3_tip": B3}      # on the fold itself, or its ends would part
# Tongues: the piece they belong to, the line they start from and a place on the side they reach to.
TONGUES = [("2", (B2, M1, S1, R1), B1), ("2", (B2, M3, R3), B3), ("2", (R1, S2, N, R3), RA), ("2_tip", (R1, S3, P, RA), R2), ("3", (B3, Q, R3), BACK)]

# ---------------------------------------------------------------------------------------------
# Tail and small fins

# d, half width, half height, height of the middle; behind the disc it sinks to the ground
TAIL = [(0.600, 0.024, 0.0160, 0.068), (0.660, 0.0245, 0.0170, 0.069), (0.735, 0.0185, 0.0150, 0.065), (0.850, 0.0135, 0.0120, 0.053), (1.080, 0.0104, 0.0100, 0.033),
        (1.420, 0.0080, 0.0080, 0.018), (1.800, 0.0058, 0.0058, 0.010), (2.250, 0.0016, 0.0016, 0.005)]
TAIL_BONES = [("tail_1", 0, 3, 6), ("tail_2", 3, 4, 6), ("tail_3", 4, 5, 4), ("tail_4", 5, 6, 4), ("tail_5", 6, 7, 4)]    # first and last station, corners
TAIL_PIVOT = 0.635
DORSAL = [(0.712, 0.074), (0.728, 0.094), (0.748, 0.107), (0.768, 0.105), (0.780, 0.092), (0.774, 0.066)]      # d and height of its outline
STINGS = [(0.795, 0.100, 0.0055, -1)]                                                            # d of the root, length, half width, angle
PELVIC = [[(0.018, 0.565), (0.022, 0.620), (0.026, 0.655), (0.040, 0.678)],                     # along the tail
          [(0.072, 0.572), (0.138, 0.606), (0.154, 0.650), (0.112, 0.684)]]                     # outer edge

EYE = dict(d=0.080, up=0.004, look=(0.95, 0.18, -0.25), radius=0.0165)
EYE_REACH, EYE_DENSITY = (0.28, 0.44), 30

TOP_FROM, UNDER_FROM = 0.095, 0.095       # d at which the islands of the back and of the white side begin
LAYOUT = {"top": (2, 2), "under": (2, 134), "head": (118, 134), "tail": (236, 2), "pelvic_top": (174, 134), "pelvic_under": (174, 164), "dorsal": (212, 134), "eye": (174, 194), "sting": (174, 226)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(p, y, side=1):
    return np.array([side * p[0], y, p[1] + SNOUT]) * W


def rim_distance(x, d):
    return paintkit.polyline_distance(np.abs(np.asarray(x, float)), np.asarray(d, float), OUTLINE)


def flesh(p):
    """How thick a wing is, as a share of its greatest thickness: rounder in front, thin behind."""
    if p in OUTLINE:
        return 0.0
    front = paintkit.polyline_distance(np.array(p[0]), np.array(p[1]), OUTLINE[:6])[0]
    behind = paintkit.polyline_distance(np.array(p[0]), np.array(p[1]), OUTLINE[5:])[0]
    curve = lambda t: 1 - (1 - np.clip(t, 0, 1)) ** 2
    return float(min(curve(front / 0.11), curve(behind / 0.17)) * np.interp(p[0], [0.12, 0.45], [1.0, 0.62]))


def droop(p):
    """Height of the middle of the wing, which comes down to the ground outside; the rim hangs a little."""
    height = np.interp(p[0], [0.08, 0.16, 0.27, 0.40, 0.50], [MID, 0.053, 0.034, 0.017, 0.007])
    hang = 0.28 * np.clip((p[0] - 0.10) / 0.10, 0, 1) * (1 - min(1.0, 1.4 * flesh(p)))
    return height * (1 - hang)


def top_y(p):
    return droop(p) + (0.034 + 0.016 * np.interp(p[0], [0.09, 0.19], [1, 0]) * np.interp(p[1], [0.12, 0.20], [0, 1])) * flesh(p)


def under_y(p):
    return droop(p) - 0.019 * flesh(p)


def top_uv(p, side):
    return (LAYOUT["top"][0] + (side * p[0] + 0.5) * W * DENSITY, LAYOUT["top"][1] + (p[1] - TOP_FROM) * W * DENSITY)


def under_uv(p):
    return (LAYOUT["under"][0] + p[0] * W * UNDER_DENSITY, LAYOUT["under"][1] + (p[1] - UNDER_FROM) * W * UNDER_DENSITY)


def add(mesh, points, uvs, outward, **more):
    """As Mesh.add, but a face that must be turned round stays folded along the same diagonal, so that both sides of the animal are alike."""
    if np.dot(newell(points), outward) < 0:
        order = [0, *range(len(points) - 1, 0, -1)]
        points, uvs = [points[i] for i in order], [uvs[i] for i in order]
        if more.get("attrs") is not None:
            more["attrs"] = [more["attrs"][i] for i in order]
    return mesh.add(points, uvs, **more)


def add_top(mesh, plan, side, ys, far=False):
    add(mesh, [place(p, y, side) for p, y in zip(plan, ys)], [top_uv(p, side) for p in plan], (0, 1, 0), island="top", mirrored=far)


def add_under(mesh, plan, side, ys, far=False):
    add(mesh, [place(p, y, side) for p, y in zip(plan, ys)], [under_uv(p) for p in plan], (0, -1, 0), island="under", mirrored=far or side < 0)


# ---------------------------------------------------------------------------------------------
# Parts

def forehead(x, d):
    """How far the dome recedes beside the midline: its front is round from above."""
    return np.interp(d, [0.018, 0.033, 0.046, 0.066, 0.096], [0.0, 0.009, 0.014, 0.010, 0.0]) * (x / 0.074) ** 2


def ring(d):
    """Right half of a cross-section of the body, from the back to the belly."""
    half, top, high, groove, middle, rim, low, bottom = (float(np.interp(d, AT, column(i))) for i in range(1, 9))
    slope = np.interp(d, [0.10, 0.24], [0, 1])       # upright cheeks on the head, sloping shoulders that run into the wings behind it
    points = [(0, top), ((0.54 - 0.04 * slope) * half, high + 0.86 * (top - high)), ((0.87 - 0.08 * slope) * half, high + (0.47 + 0.03 * slope) * (top - high)), (half, high), (groove, middle),
              (rim, low), (0.72 * rim, low - 0.76 * (low - bottom)), (0, bottom)]
    return np.array([place((x, d + (forehead(x, d) if 0 < i < 4 else 0)), y) for i, (x, y) in enumerate(points)])


def body_loft():
    return Loft([ring(d) for d in AT], HEAD_DENSITY, anchor=3)


def head_corner(loft):
    low = np.concatenate(loft.flat[:NECK + 1]).min(axis=0)
    return np.array(LAYOUT["head"]) - low


def add_body(mesh, far=False):
    loft = body_loft()
    corner = head_corner(loft)
    rows = [0, 2, 4, 7, NECK, 11, 13, 16] if far else list(range(len(BODY)))
    lines = [0, 2, 3, 5, 7] if far else list(range(8))
    for a, b in zip(rows, rows[1:]):
        for k, m in zip(lines, lines[1:]):
            corners = [(a, k), (b, k), (b, m), (a, m)]
            points = [loft.rings[i][j] for i, j in corners]
            middle = np.array([0, np.mean([loft.rings[i][[0, 7], 1].mean() for i in (a, b)]), np.mean([p[2] for p in points])])
            for side in (1, -1):
                turned = [p * (side, 1, 1) for p in points]
                outward = (np.mean(points, axis=0) - middle) * (side, 1, 1)
                if b <= NECK:
                    add(mesh, turned, [loft.flat[i][j] + corner for i, j in corners], outward, island="head", mirrored=far or side < 0,
                        attrs=[(*loft.rings[i][j] / W, i, loft.girth[i][j]) for i, j in corners])
                    continue
                plan = [(p[0] / W, p[2] / W - SNOUT) for p in points]
                if k < 4:     # the flank shows its dark half above a lowered wing, its white half below a raised one
                    add(mesh, turned, [top_uv(p, side) for p in plan], outward, island="top", mirrored=far)
                else:
                    add(mesh, turned, [under_uv(p) for p in plan], outward, island="under", mirrored=far or side < 0)
    # the blunt end of the snout
    tip = loft.rings[0]
    for k, m in ([(0, 7)] if far else [(0, 2), (2, 4), (4, 6), (6, 7)]):
        lines = [(k, 1), (m, 1), (m, -1), (k, -1)] if not far else [(0, 1), (4, 1), (7, 1), (4, -1)]
        add(mesh, [tip[j] * (side, 1, 1) for j, side in lines], [loft.flat[0][j] + corner + (1.2, 0) for j, _ in lines], (0, 0, -1), island="head", mirrored=True)


def add_wing(model, side, far=False):
    for key, faces in (FAR_PIECES if far else PIECES).items():
        name = f"wing_{'right' if side > 0 else 'left'}_{key}"
        mesh = model.far.setdefault(name, Mesh()) if far else model.mesh(name)
        for plan in faces:
            add_top(mesh, plan, side, [top_y(p) for p in plan], far)
            add_under(mesh, plan, side, [under_y(p) for p in plan], far)
    if far:
        return
    for key, line, towards in TONGUES:
        mesh = model.mesh(f"wing_{'right' if side > 0 else 'left'}_{key}")
        along = unit(np.subtract(line[-1], line[0]))
        across = np.array([-along[1], along[0]])
        across = across * np.sign(across @ np.subtract(towards, line[0]))
        back = lambda share: [between(p, line[i - 1] if i else line[1], share) if p in OUTLINE else p for i, p in enumerate(line)]     # not beyond the rim
        roots = [tuple(np.subtract(p, across * (0.0012 if q in OUTLINE else 0.003))) for p, q in zip(back(0.06), line)]       # begins inside its own piece, or single pixels stay open along the line
        reached = [tuple(np.add(p, across * (0.007 if q in OUTLINE else 0.017))) for p, q in zip(back(0.30), line)]
        for upper, height, adder in ((1, top_y, add_top), (-1, under_y, add_under)):
            sink = lambda p, share: height(p) + share * (droop(p) - height(p))
            for i in range(len(line) - 1):
                plan = [roots[i], roots[i + 1], reached[i + 1], reached[i]]
                adder(mesh, plan, side, [sink(roots[i], 0.02), sink(roots[i + 1], 0.02), sink(reached[i + 1], 0.18), sink(reached[i], 0.18)])


def eye_uv(a, b):
    centre = np.array(LAYOUT["eye"]) + EYE_REACH[1] * EYE_DENSITY + 1
    return centre + EYE_DENSITY * np.array([a, -b])


def add_eye(mesh, side, far=False):
    """A low knob on the flank of the head."""
    count = 4 if far else 6
    d, look = EYE["d"], unit(EYE["look"])
    level = unit(np.cross((0, 1, 0), look))
    level = level if level[2] > 0 else -level
    rise = np.cross(look, level)
    rise = rise if rise[1] > 0 else -rise
    centre = place((np.interp(d, AT, column(1)), d), np.interp(d, AT, column(3)) + EYE["up"])
    angles = np.radians(np.arange(count) * 360 / count + 180 / count)
    circle = lambda size, out: [centre + look * out * W + size * EYE["radius"] * W * (1.15 * np.cos(a) * level + np.sin(a) * rise) for a in angles]
    rings = [[(p * (side, 1, 1), eye_uv(r * np.cos(a), r * np.sin(a)), (r * np.cos(a), r * np.sin(a))) for p, a in zip(points, angles)]
             for points, r in zip((circle(1.0, 0.0050), circle(1.50, -0.0075)), EYE_REACH)]
    faces = [[rings[0][j] for j in (0, 1, 2, 3)]]
    if not far:
        faces.append([rings[0][j] for j in (0, 3, 4, 5)])
        faces += [[rings[1][j], rings[1][(j + 1) % count], rings[0][(j + 1) % count], rings[0][j]] for j in range(count)]
    inside = (centre - look * 0.6) * (side, 1, 1)
    for face in faces:
        points = [p for p, _, _ in face]
        add(mesh, points, [t for _, t, _ in face], np.mean(points, axis=0) - inside, island="eye", attrs=[a for _, _, a in face], mirrored=far or side < 0)


def tail_at(d):
    at, wide, high, middle = zip(*TAIL)
    return np.interp(d, at, wide), np.interp(d, at, high), np.interp(d, at, middle)


def tail_ring(d, corners, shrink=1.0):
    """Right half of a cross-section from its top to its bottom, and the way round it for the texture, in units."""
    wide, high, middle = tail_at(d)
    angles = np.radians([90, 28, -32, -90] if corners == 6 else [90, 0, -90])
    points = np.array([place((shrink * wide * np.cos(a), d), middle + shrink * high * np.sin(a)) for a in angles])
    points[[0, -1], 0] = 0
    return points, np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


def add_tail(model, far=False):
    for name, first, last, corners in TAIL_BONES:
        mesh = model.far.setdefault(name, Mesh()) if far else model.mesh(name)
        corners = 4 if far else corners
        stations = [TAIL[first][0], TAIL[last][0]] if far else [s[0] for s in TAIL[first:last + 1]]
        rings = [(d, *tail_ring(d, corners)) for d in stations]
        if not far and first:  # a sleeve inside the piece before, which fills the gap when the joint bends
            wide = tail_at(stations[0])[0]
            rings.insert(0, (stations[0] - 1.6 * wide, tail_ring(stations[0], corners, 0.72)[0] - (0, 0, 1.6 * wide * W), rings[0][2]))
        for (d0, p0, w0), (d1, p1, w1) in zip(rings, rings[1:]):
            for k in range(len(p0) - 1):
                points = [p0[k], p1[k], p1[k + 1], p0[k + 1]]
                spots = [(d0, w0[k], w0), (d1, w1[k], w1), (d1, w1[k + 1], w1), (d0, w0[k + 1], w0)]
                uvs = [(LAYOUT["tail"][0] + 1 + 14 * w / ring[-1], LAYOUT["tail"][1] + 1 + (d - TAIL[0][0]) * W * TAIL_DENSITY) for d, w, ring in spots]
                middle = np.mean([p0[0], p0[-1], p1[0], p1[-1]], axis=0)
                for side in (1, -1):
                    turned = [p * (side, 1, 1) for p in points]
                    add(mesh, turned, uvs, np.mean(turned, axis=0) - middle, island="tail", attrs=[(d, w / ring[-1]) for d, w, ring in spots], mirrored=far or side < 0)
    mesh = model.far["tail_1"] if far else model.mesh("tail_1")
    spot = lambda p: (LAYOUT["dorsal"][0] + (p[0] - 0.700) * W * DENSITY, LAYOUT["dorsal"][1] + (0.112 - p[1]) * W * DENSITY)
    d = DORSAL
    for face in ([(d[0], d[2], d[3], d[5])] if far else [(d[0], d[1], d[4], d[5]), (d[1], d[2], d[3], d[4])]):
        add(mesh, [place((0, p[0]), p[1]) for p in face], [spot(p) for p in face], (1, 0, 0), island="dorsal", attrs=face, mirrored=far)
    if far:
        return
    for index, (d, length, half, angle) in enumerate(STINGS):
        root = place((0, d), tail_at(d)[2] + tail_at(d)[1] - 0.002)
        way = np.array([0, np.sin(np.radians(angle)), np.cos(np.radians(angle))]) * length * W
        for side in (1, -1):
            out = np.array([side * half * W, -0.03, 0])
            u, v = LAYOUT["sting"]
            add(mesh, [root, root + way, root + way + out * 0.5, root + out], [(u, v), (u + 38, v), (u + 38, v + 5), (u, v + 5)], (side, 1, 0), island="sting",
                attrs=[(0, 0), (1, 0), (1, 1), (0, 1)], mirrored=index > 0 or side < 0)


def add_pelvic(mesh, side, far=False):
    """Rounded lobes that hang a little."""
    inner, outer = PELVIC
    at = (0, 2, 3) if far else range(4)
    for name, up, density in (("pelvic_top", 1, DENSITY), ("pelvic_under", -1, UNDER_DENSITY)):
        spot = lambda p: (LAYOUT[name][0] + (p[0] - 0.012) * W * density, LAYOUT[name][1] + (p[1] - 0.575) * W * density)
        thick = {0: 0.007, 1: 0.005, 2: 0.002, 3: 0.0}
        height = lambda p, i: 0.064 - 0.30 * max(0.0, p[0] - 0.02) - 0.20 * max(0.0, p[1] - 0.60) + up * (thick[i] if p in inner else 0.0)
        for i, j in zip(at, list(at)[1:]):
            corners = [(inner[i], i), (outer[i], i), (outer[j], j), (inner[j], j)]
            add(mesh, [place(p, height(p, k), side) for p, k in corners], [spot(p) for p, _ in corners], (0, up, 0), island=name, attrs=[p for p, _ in corners], mirrored=far or side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, MID * W, 0))
    body = model.bone("body", "root", place((0, 0.32), MID))
    for side, name in ((-1, "left"), (1, "right")):
        for key in ("1", "1_tip", "2", "2_tip", "3", "3_tip"):
            model.bone(f"wing_{name}_{key}", f"wing_{name}_{key[0]}" if key.endswith("tip") else "body", hinge_point(PIVOTS[key], side))
        model.bone(f"pelvic_{name}", "body", place((0.03, 0.595), 0.064, side))
    parent = "body"
    for name, first, *_ in TAIL_BONES:
        d = TAIL[first][0] if first else TAIL_PIVOT
        model.bone(name, parent, place((0, d), tail_at(d)[2]))
        parent = name

    for far in (False, True):
        mesh = model.far.setdefault("body", Mesh()) if far else body
        add_body(mesh, far)
        for side, name in ((-1, "left"), (1, "right")):
            add_wing(model, side, far)
            add_eye(mesh, side, far)
            add_pelvic(model.far.setdefault(f"pelvic_{name}", Mesh()) if far else model.mesh(f"pelvic_{name}"), side, far)
        add_tail(model, far)
    return model


# ---------------------------------------------------------------------------------------------
# Colours

DARK, BROWN, BLACK, SHEEN = (80, 67, 45), (99, 83, 54), (41, 34, 25), (136, 115, 74)
BRONZE, HEM = (168, 130, 66), (184, 168, 138)
WHITE, GREY = (238, 237, 230), (148, 138, 122)


def skin(x, d, form):
    """Plain olive bronze; `form` from -1 to 1 darkens hollows and lightens what bulges, as the game's light leaves the back flat."""
    seam = step(0.0, 0.06, np.abs(d - AT[NECK]) + 1.5 * np.maximum(0, np.abs(x) - 0.10))       # blotches fade where head and back meet, which lie apart on the texture
    broad = 0.55 + (noise(x * 9 + 5, d * 9, 3) - 0.55) * seam
    colour = mix(np.broadcast_to(np.array(DARK, float), (*np.shape(x), 3)), BROWN, 0.20 + 0.60 * step(0.15, 0.90, broad))
    colour = mix(colour, SHEEN, 0.42 * np.clip(form, 0, 1))
    return mix(colour, BLACK, 0.65 * np.clip(-form, 0, 1))


def back_form(ax, d):
    half = np.interp(d, AT, column(1))
    return 0.60 * step(1.0, 0.0, ax / half) - 0.26 * step(0.040, 0.0, np.abs(ax - half * 1.03)) * step(0.62, 0.48, d)


def white(x, d):
    """The belly, not quite clean."""
    return mix(np.broadcast_to(np.array(WHITE, float), (*np.shape(x), 3)), (218, 212, 200), 0.6 * noise(x * 14, d * 14, 13))


def paint_top(px, py):
    size = W * DENSITY
    x, d = px / size - 0.5, py / size + TOP_FROM
    ax = np.abs(x)
    distance, where = rim_distance(x, d)
    # The back is bright along its crest; a furrow lies where the wing leaves the body, and behind it the muscle of the wing.
    form = back_form(ax, d)
    form = form + 0.50 * step(0.085, 0.0, np.abs(ax - 0.210)) * step(0.02, 0.09, distance)
    form = form - 0.45 * step(0.050, 0.0, distance)
    # The rays of the wing show through as faint streaks, which fan out from the body.
    streak = noise(0.33 * 70 + (d - 0.33) / (0.55 + 0.9 * np.clip(0.5 - ax, 0, 1)) * 105, ax * 5, 11) - 0.5
    form = form + 0.40 * streak * step(0.10, 0.16, ax) * step(0.0, 0.03, distance)
    colour = skin(x, d, np.clip(form, -1, 1))
    colour = mix(colour, BLACK, 0.50 * step(0.33, 0.490, ax + 0.03 * noise(x * 20, d * 20, 15)))      # dusky tips
    hem = np.where(where > 5.0 / 11 + 0.02, 0.75 * step(0.0062, 0.0034, distance), 0.28 * step(0.0050, 0.0026, distance) * step(0.12, 0.17, ax))
    return mix(colour, HEM, hem * step(0.052, 0.062, ax))       # pale hem, plainest behind

def paint_head(attrs, px, py):
    """Brown above and white below the rim of the lobe, which has a pale lip."""
    x, y, d, girth = np.abs(attrs[..., 0]), attrs[..., 1], attrs[..., 2] - SNOUT, attrs[..., 4]
    lengths = [np.sum(np.hypot(*np.diff(r[:, :2], axis=0).T)) / W for r in (ring(at) for at in AT)]
    arc = girth * np.interp(d, AT, lengths)
    top, high, groove, rim = (np.interp(d, AT, column(i)) for i in (2, 3, 5, 7))
    height = (y - high) / np.maximum(top - high, 0.004)
    dome = step(0.034, 0.048, d)
    form = dome * (0.65 * step(0.30, 1.0, height) - 0.45 * step(0.35, 0.05, height))
    form = form + (back_form(x, d) - form) * step(0.110, AT[NECK], d)
    form = form - 0.75 * step(0.0085, 0.0, np.abs(y - groove + 0.001)) * step(0.030, 0.045, d)           # the groove above the lobe
    form = form - 0.65 * step(0.012, 0.0, np.abs(d - forehead(x, d) - 0.036)) * step(0.080, 0.060, x)                     # and in front of the forehead
    colour = skin(arc, d, form)
    lobe = np.maximum(step(0.036, 0.028, d), step(groove - 0.002, groove - 0.007, y))
    colour = mix(colour, (120, 98, 64), 0.50 * lobe)
    # Cheeks and the skin about the eye shine like bronze.
    cheek = step(0.055, 0.020, np.abs(y - high + 0.004)) * step(0.040, 0.060, d) * step(0.185, 0.120, d)
    colour = mix(colour, BRONZE, 0.60 * cheek)
    # The white of cheek and throat, with the pale lip above it.
    line = rim + 0.0015 + (groove + 0.003 - rim) * step(0.122, 0.150, d) - 0.005 * step(0.014, 0.004, d)      # higher where a raised wing would bare the dark flank
    colour = mix(colour, GREY, 0.75 * step(0.0060, 0.0020, np.abs(y - line - 0.002)))
    colour = mix(colour, white(x, d), step(line + 0.0012, line - 0.0012, y))
    colour = mix(colour, (150, 134, 110), 0.75 * step(0.125, 0.150, d) * step(rim - 0.008, rim, y) * step(line + 0.003, line - 0.003, y))      # shade where the wing begins
    # Eye socket, and behind it the breathing hole.
    eye = float(np.interp(EYE["d"], AT, column(3))) + EYE["up"]
    socket = np.hypot((d - EYE["d"]) / 0.031, (y - eye) / 0.026)
    colour = mix(colour, BLACK, 0.45 * step(1.0, 0.7, socket))
    hole = np.hypot((d - 0.137) / 0.024, (y - 0.0985 - 0.55 * (d - 0.137)) / 0.0105)
    colour = mix(colour, BRONZE, 0.60 * step(1.45, 1.18, hole))
    colour = mix(colour, (13, 11, 10), step(1.08, 0.88, hole))
    # Below: nostrils with their flap, and the broad straight mouth.
    low = y < rim - 0.006
    lobe_below = np.abs(d - 0.040 - 1.4 * x * x)
    colour = mix(colour, (188, 176, 164), 0.7 * low * step(0.006, 0.002, lobe_below))
    nostril = np.hypot((x - 0.032) / 0.009, (d - 0.070) / 0.005)
    colour = mix(colour, (112, 88, 82), low * step(1.2, 0.8, nostril))
    mouth = np.abs(d - 0.089 + 0.06 * x) + 1.0 * np.maximum(0, x - 0.044)
    colour = mix(colour, (204, 172, 162), 0.7 * low * step(0.009, 0.005, mouth))
    return mix(colour, (92, 66, 62), low * step(0.0038, 0.0020, mouth))


def gills(colour, x, d):
    for i in range(5):
        cx, cd = 0.066 - 0.0045 * i, 0.196 + 0.0230 * i
        slit, _ = paintkit.polyline_distance(x, d, [(cx - 0.012, cd - 0.003), (cx, cd + 0.001), (cx + 0.012, cd - 0.003)])
        colour = mix(colour, (206, 196, 186), 0.8 * step(0.0070, 0.0040, slit))
        colour = mix(colour, (140, 114, 106), step(0.0034, 0.0017, slit))
    return colour


def paint_under(px, py):
    size = W * UNDER_DENSITY
    x, d = np.maximum(0, px / size), py / size + UNDER_FROM
    distance, where = rim_distance(x, d)
    colour = white(x, d)
    half = np.interp(d, AT, column(1))
    colour = mix(colour, (198, 189, 175), 0.55 * step(0.026, 0.0, np.abs(x - half)) * step(0.62, 0.5, d) * step(0.175, 0.22, d))
    colour = mix(colour, (186, 166, 146), 0.45 * step(0.07, 0.01, distance) * step(0.10, 0.18, x))
    dusky = step(0.36, 0.50, x + 0.04 * noise(x * 30, d * 30, 15)) * 0.70
    colour = mix(colour, (122, 102, 84), np.maximum(dusky, 0.70 * step(0.016, 0.006, distance) * step(0.14, 0.26, x)))
    colour = mix(colour, (150, 134, 110), 0.75 * step(0.88, 0.96, x / half) * step(1.12, 1.05, x / half) * step(0.30, 0.22, d))      # shade where the wing begins
    colour = mix(colour, DARK, step(0.74, 0.86, x / half) * step(0.570, 0.595, d) * (x < half + 0.007))      # the root of the tail is brown on its flanks
    vent = np.hypot(x / 0.005, (d - 0.585) / 0.013)
    colour = mix(colour, (176, 146, 138), 0.8 * step(1.2, 0.7, vent))
    return gills(colour, x, d)


def paint_tail(attrs):
    """Nearly black, brown at its root, and white below in its first part."""
    d, girth = attrs[..., 0], attrs[..., 1]
    colour = ramp(d, [0.60, 0.68, 0.80, 1.0, 2.25], [BROWN, BROWN, (62, 50, 34), (38, 32, 26), (28, 25, 23)])
    colour = mix(colour, SHEEN, 0.35 * step(0.30, 0.0, girth))
    return mix(colour, (214, 206, 190), step(0.64, 0.74, girth) * step(1.12, 0.85, d))


def paint_dorsal(attrs):
    d, y = attrs[..., 0], attrs[..., 1]
    colour = mix(np.broadcast_to(np.array(DARK, float), (*d.shape, 3)), BLACK, 0.7 * step(0.075, 0.100, y))
    edge, _ = paintkit.polyline_distance(d, y, DORSAL)
    return mix(colour, HEM, 0.6 * step(0.0050, 0.0025, edge) * (y > 0.085) * (d > 0.745))


def paint_pelvic(attrs, under):
    x, d = attrs[..., 0], attrs[..., 1]
    edge, _ = paintkit.polyline_distance(x, d, PELVIC[1] + [PELVIC[0][3]])
    streak = noise(np.arctan2(x - 0.02, d - 0.54) * 34, np.hypot(x, d - 0.54) * 9, 21) - 0.5       # the rays of the fin
    if under:
        colour = np.broadcast_to(np.array(WHITE, float), (*x.shape, 3))
        return mix(mix(colour, (200, 190, 176), np.clip(0.4 + streak, 0, 1)), (134, 114, 96), 0.7 * step(0.014, 0.004, edge))
    colour = skin(x, d, 0.35 * step(0.05, 0.0, np.abs(x - 0.075)) - 0.5 * step(0.63, 0.59, d) + 0.5 * streak)
    return mix(colour, HEM, 0.7 * step(0.0058, 0.0030, edge))


def paint_eye(attrs):
    a, b = attrs[..., 0], attrs[..., 1]
    r = np.hypot(a, b)
    colour = ramp(r, [0.24, 0.30, 0.44], [(56, 44, 28), (138, 110, 62), (70, 55, 34)])
    colour = np.where((r < 0.235)[..., None], (150, 120, 62), colour)
    colour = np.where((np.hypot(a / 1.15, b) < 0.150)[..., None], (12, 11, 11), colour)
    colour = np.where(((b > 0.135) & (r < 0.26))[..., None], (54, 46, 37), colour)       # the lid
    return np.where((np.maximum(np.abs(a + 0.065), np.abs(b - 0.065)) < 0.034)[..., None], (206, 214, 222), colour)


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    for name, painter in (("top", paint_top), ("under", paint_under)):
        mask = paintkit.coverage([face for face in faces if face.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = painter(xs - LAYOUT[name][0], ys - LAYOUT[name][1])[mask]
        alpha |= mask
    painters = {"head": lambda a: paint_head(a, xs, ys), "tail": paint_tail, "eye": paint_eye, "dorsal": paint_dorsal,
                "pelvic_top": lambda a: paint_pelvic(a, False), "pelvic_under": lambda a: paint_pelvic(a, True),
                "sting": lambda a: ramp(a[..., 1], [0, 0.5, 1], [(206, 200, 184), (178, 170, 152), (128, 120, 108)])}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        if name == "sting":
            mask &= attrs[..., 1] <= np.interp(attrs[..., 0], [0, 0.6, 1.0], [0.95, 0.75, 0.20])
        alpha |= mask
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations

def hinge_point(p, side=1):
    """A place in the middle of the wing's thickness, in space."""
    return place(p, (top_y(p) + under_y(p)) / 2, side)


def turn(axis, angle):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def degrees(matrix):
    """The rotation as Bedrock writes it, for bones turned in the order Z, Y, X with X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def wing_pose(front, hind, fold, tip, lobe):
    """Rotations of the six pieces of the right wing, from five angles in degrees; positive ones raise what lies further out.
    `front` and `hind` turn the inner wing, `fold` the outer wing against it, `tip` the tip against that, `lobe` the hind lobe."""
    front, hind, fold, tip, lobe = np.radians((front, hind, fold, tip, lobe))
    at = {p: hinge_point(p) for p in (B1, B2, B3, R1, R3, RA, R4)}
    raise_by = lambda start, end, angle: turn(at[end] - at[start], angle)       # about an axis that points backwards the right wing rises
    # Both halves turn about one direction, or their outer ends would part: the edge of the body bends too little to matter, deep inside it.
    world = {"1": raise_by(B1, B3, front), "3": raise_by(B1, B3, hind)}
    # 2 lies between the two: the rotation that brings R1 and R3 nearest to where 1 and 3 have them
    rest = np.array([at[R1] - at[B2], at[R3] - at[B2]])
    aim = np.array([world["1"] @ rest[0], world["3"] @ rest[1]])
    u, _, vt = np.linalg.svd(aim.T @ rest)
    world["2"] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    world["2_tip"] = world["2"] @ raise_by(R1, R3, fold)
    world["1_tip"] = world["2_tip"] @ raise_by(R1, RA, tip)
    world["3_tip"] = world["3"] @ raise_by(R3, B3, lobe)
    return {key: degrees(world[key[0]].T @ matrix if key.endswith("tip") else matrix) for key, matrix in world.items()}


def beat(clip, angles):
    """Moves both wings alike; `angles(phase)` gives the five angles of `wing_pose`."""
    poses = {}
    for key in ("1", "1_tip", "2", "2_tip", "3", "3_tip"):
        for name, mirror in (("right", (1, 1, 1)), ("left", (1, -1, -1))):
            def rotation(phase, key=key, mirror=mirror):
                if phase not in poses:
                    poses[phase] = wing_pose(*angles(phase))
                return poses[phase][key] * mirror
            clip.rotate(f"wing_{name}_{key}", rotation)


def stroke(inner, outer, tip):
    """A beat about outspread wings, which are raised from their place on the ground: the hind part follows a little later, the outer
    wing and the tip trail behind. Up and down are not quite alike."""
    wave = lambda phase, lag: animkit.sine(phase, 1, lag) + 0.10 * animkit.sine(phase, 2, 2 * lag + 60)
    return lambda phase: (16 + inner * wave(phase, 0), 15 + inner * 0.97 * wave(phase, 10), -5 + outer * wave(phase, 62), 1 + tip * wave(phase, 98), -0.35 * inner * wave(phase, 16))


def fly(length, steps, angles, bob, pitch, tail, pelvic):
    """What swimming and fleeing have in common: the body sinks as the wings rise, the whip is lifted and follows."""
    clip = animkit.Clip(length, steps)
    beat(clip, angles)
    clip.track("body", "position", lambda phase: (0, bob * animkit.sine(phase, 1, -70), 0))
    clip.rotate("body", lambda phase: (pitch * animkit.sine(phase, 1, 20), 0, 0))
    for index, (lift, share) in enumerate(((2.5, 1.0), (3.0, 1.0), (0.5, 1.3), (-1.5, 1.6), (-1.5, 2.0))):
        clip.rotate(f"tail_{index + 1}", lambda phase, up=lift, a=tail * share, i=index: (up + a * animkit.sine(phase, 1, 60 + 50 * i), 0.5 * a * animkit.sine(phase, 1, 150 + 50 * i), 0))
    for name in ("left", "right"):
        clip.rotate(f"pelvic_{name}", lambda phase: (3 + pelvic * animkit.sine(phase, 1, 110), 0, 0))
    return clip


def animations():
    clips = {}
    # At rest on the ground: the back rises a little with each breath, and a ripple runs through the rim of the lowered wings.
    idle = animkit.Clip(3.6, 36)
    ripple = lambda phase, lag, a: a * (1 + animkit.sine(phase, 1, lag))
    beat(idle, lambda phase: (ripple(phase, 0, 0.5), ripple(phase, 70, 0.7), ripple(phase, 90, 0.5), ripple(phase, 130, 1.2), ripple(phase, 150, 0.6)))
    idle.track("body", "position", lambda phase: (0, 0.025 * (1 - np.cos(2 * np.pi * phase)), 0))
    for index, amplitude in enumerate((0.4, 0.8, 1.4, 2.4, 3.6)):
        idle.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (0, a * animkit.sine(phase, 1, 50 * i), 0))
    clips["idle"] = idle
    clips["swim"] = fly(2.0, 32, stroke(26.0, 14.0, 15.0), 0.30, 2.0, 1.8, 3.0)
    clips["dart"] = fly(0.65, 26, stroke(32.0, 17.0, 17.0), 0.40, 2.8, 2.2, 3.5)
    # On land it lies on its belly, slaps the ground with its wings and strikes with the tail.
    flop = animkit.Clip(1.6, 40)
    slap = lambda phase, lag: max(0.0, animkit.sine(phase, 3, lag)) ** 0.8 * (1.0 - 0.45 * (0.5 - 0.5 * np.cos(2 * np.pi * phase)))
    beat(flop, lambda phase: (13 * slap(phase, 0), 13 * slap(phase, 20), 17 * slap(phase, 25), 24 * slap(phase, 50), 2 * slap(phase, 20)))
    flop.track("body", "position", lambda phase: (0, 0.18 * slap(phase, 30), 0))
    strike = lambda phase, lag: 0.5 - 0.5 * np.cos(2 * np.pi * phase - np.radians(lag))
    for index, (up, sideways) in enumerate(((7, 6), (8, 6), (8, 8), (6, 10), (4, 12))):
        flop.rotate(f"tail_{index + 1}", lambda phase, a=up, c=sideways, i=index: (a * strike(phase, 25 * i), c * animkit.sine(phase, 2, 40 * i), 0))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    faces = model.faces()
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs.tolist()}"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, at {np.argwhere(count > 1)[:5].tolist()}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    ray = build()
    print(f"{len(ray.faces())} faces, {ray.far_faces()} from afar")
    if not args.layout:
        check_layout(ray)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", ray.json(bounds=(3, 2, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(ray) if args.layout else paint(ray)))
