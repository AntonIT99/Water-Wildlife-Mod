"""Builds the spotted eagle ray (Aetobatus narinari): model, texture and animations.

    python tools/species/spotted_eagle_ray.py [--layout]

A ray that flies: a thick body with a head of its own, and pointed wings that beat up and down as a bird's do. Every place is
(x, d), its distance from the midline and from the tip of the snout. All lengths here are shares of the width W of the disc,
heights too; only `place` turns them into units. Real: 16 units to the metre, W = 140 cm.

The body is a closed loft of rings and stays still. The wings grow out of its flanks: their roots are sunk so deep into it that no
gap opens however they are raised. The bones are those of the stingrays, but each wing is folded along other lines, so that
its tip can bend:

        B1 --------- R1 ------- a, b            leading edge
        | 1      /   |  \\       \\
        |     /  2   |    \\  1_tip R2           B2-R1, B2-R3: seams, hardly bent; the hind part follows the front one a little later
        B2 --------- | 2_tip\\   /              R1-R3, R1-RA: folds, which let the outer wing trail behind the inner one
        | 3      \\   |        \\ c
        B3 --------- R3 ------ RA               trailing edge; 3_tip is the lobe behind B3-R3

1, 2 and 3 turn about the edge of the body, each tip about its fold. `wing_pose` makes the rotations from the angles of the
folds. Narrow tongues reach from one piece into the next and cover what opens between them.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, newell, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "spotted_eagle_ray"
WIDTH, HEIGHT = 512, 512
W = 22.4             # units
SNOUT = -0.70        # z of the snout
DENSITY = 20         # texels per unit of the back
HEAD_DENSITY = 22    # of the head, which is unrolled, one half for both sides
UNDER_DENSITY = 18   # of the white side, one half for both sides
TAIL_DENSITY = 12

# ---------------------------------------------------------------------------------------------
# The body: d, half width, height of the back, of the widest place and of the belly, half height of the upright flank

BODY = [
    (0.000, 0.020, 0.065, 0.059, 0.052, 0.002),
    (0.022, 0.037, 0.071, 0.059, 0.047, 0.004),
    (0.052, 0.044, 0.080, 0.061, 0.038, 0.008),
    (0.075, 0.052, 0.103, 0.065, 0.029, 0.014),
    (0.106, 0.071, 0.133, 0.069, 0.021, 0.020),
    (0.142, 0.081, 0.150, 0.073, 0.014, 0.023),
    (0.190, 0.087, 0.160, 0.076, 0.010, 0.022),
    (0.250, 0.103, 0.166, 0.078, 0.009, 0.020),
    (0.325, 0.114, 0.163, 0.078, 0.011, 0.018),
    (0.405, 0.108, 0.150, 0.078, 0.018, 0.016),
    (0.485, 0.086, 0.130, 0.078, 0.031, 0.013),
    (0.555, 0.059, 0.109, 0.078, 0.047, 0.010),
    (0.605, 0.036, 0.094, 0.078, 0.058, 0.007),
    (0.645, 0.021, 0.088, 0.077, 0.064, 0.004),
]
NECK = 7             # up to this ring the skin is the island "head"; behind it, that of the back and the belly
AT = [ring[0] for ring in BODY]
column = lambda i: [ring[i] for ring in BODY]

# ---------------------------------------------------------------------------------------------
# The wings from above

MID = 0.077          # height of the wing's middle
B1, B2, B3 = (0.076, 0.200), (0.076, 0.385), (0.044, 0.580)      # hinges, inside the body
L0, R1, R2, RA, R3, R4 = (0.070, 0.180), (0.265, 0.258), (0.500, 0.402), (0.362, 0.438), (0.215, 0.536), (0.050, 0.606)
LEAD, A, B = (0.155, 0.209), (0.385, 0.316), (0.456, 0.357)
C, BACK, TAILWARD = (0.434, 0.417), (0.166, 0.580), (0.112, 0.605)
OUTLINE = [L0, LEAD, R1, A, B, R2, C, RA, R3, BACK, TAILWARD, R4]


def between(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


M1, S1 = between(B2, R1, 0.48), between(B2, R1, 0.84)
M3 = between(B2, R3, 0.52)
S2, N = between(R1, R3, 0.13), between(R1, R3, 0.50)
S3, P = between(R1, RA, 0.18), between(R1, RA, 0.56)
Q = between(B3, R3, 0.50)
LEAD_IN, A_IN, B_IN, CORE = (0.160, 0.242), (0.374, 0.346), (0.440, 0.377), (0.394, 0.388)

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
PIVOTS = {"1": B2, "2": B2, "3": B2, "1_tip": R1, "2_tip": between(R1, R3, 0.5), "3_tip": B3}
# Tongues: the piece they belong to, the line they start from and a place on the side they reach to.
TONGUES = [("2", (B2, M1, S1, R1), B1), ("2", (B2, M3, R3), B3), ("2", (R1, S2, N, R3), RA), ("2_tip", (R1, S3, P, RA), R2), ("3", (B3, Q, R3), BACK)]

# ---------------------------------------------------------------------------------------------
# Tail and small fins

# d, half width, half height, height of the middle. The real whip is often longer still.
TAIL = [(0.590, 0.021, 0.0130, 0.077), (0.650, 0.0225, 0.0150, 0.077), (0.720, 0.0165, 0.0135, 0.078), (0.830, 0.0115, 0.0110, 0.079), (1.080, 0.0088, 0.0088, 0.079),
        (1.420, 0.0068, 0.0068, 0.076), (1.830, 0.0048, 0.0048, 0.071), (2.300, 0.0014, 0.0014, 0.066)]
TAIL_BONES = [("tail_1", 0, 3, 6), ("tail_2", 3, 4, 6), ("tail_3", 4, 5, 4), ("tail_4", 5, 6, 4), ("tail_5", 6, 7, 4)]    # first and last station, corners
TAIL_PIVOT = 0.625
DORSAL = [(0.640, 0.086), (0.662, 0.118), (0.686, 0.133), (0.703, 0.124), (0.694, 0.086)]      # d and height of its outline
STINGS = [(0.735, 0.085, 0.0052, 10), (0.752, 0.062, 0.0046, 5)]                                # d of the root, length, half width, angle
PELVIC = [[(0.016, 0.570), (0.020, 0.630), (0.026, 0.680), (0.042, 0.708)],                     # along the tail
          [(0.062, 0.580), (0.088, 0.630), (0.095, 0.672), (0.078, 0.704)]]                     # outer edge

EYE = dict(d=0.137, up=0.011, look=(0.95, 0.20, -0.22), radius=0.0125)
EYE_REACH, EYE_DENSITY = (0.28, 0.44), 30

LAYOUT = {"top": (2, 2), "head": (4, 278), "under": (134, 278), "tail": (2, 470), "pelvic_top": (460, 4), "pelvic_under": (460, 72), "dorsal": (346, 280), "eye": (346, 320), "sting": (346, 356)}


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
    return MID - 0.010 * np.clip((p[0] - 0.1) / 0.4, 0, 1) ** 1.5


def top_y(p):
    return droop(p) + 0.036 * flesh(p)


def under_y(p):
    return droop(p) - 0.024 * flesh(p)


def top_uv(p, side):
    return (LAYOUT["top"][0] + (side * p[0] + 0.5) * W * DENSITY, LAYOUT["top"][1] + p[1] * W * DENSITY)


UNDER_FROM = 0.175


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

def ring(d):
    """Right half of a cross-section of the body, from the back to the belly."""
    half, top, edge, bottom, flank = (float(np.interp(d, AT, column(i))) for i in range(1, 6))
    high, low = edge + flank, edge - flank
    points = [(0, top), (0.50 * half, high + 0.82 * (top - high)), (0.84 * half, high + 0.42 * (top - high)), (half, high), (half * 1.01, edge),
              (half * 0.98, low), (0.70 * half, low - 0.72 * (low - bottom)), (0, bottom)]
    return np.array([place((x, d), y) for x, y in points])


def body_loft():
    return Loft([ring(d) for d in AT], HEAD_DENSITY, anchor=3)


def head_corner(loft):
    low = np.concatenate(loft.flat[:NECK + 1]).min(axis=0)
    return np.array(LAYOUT["head"]) - low


def add_body(mesh, far=False):
    loft = body_loft()
    corner = head_corner(loft)
    rows = [0, 2, 4, 5, NECK, 9, 11, 13] if far else list(range(len(BODY)))
    lines = [0, 2, 3, 4, 5, 7] if far else list(range(8))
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
    for k, m in ([(0, 7)] if far else [(0, 2), (2, 6), (6, 7)]):
        lines = [(k, 1), (m, 1), (m, -1), (k, -1)] if not far else [(0, 1), (4, 1), (7, 1), (4, -1)]
        add(mesh, [tip[j] * (side, 1, 1) for j, side in lines], [loft.flat[0][min(j, 2)] + corner + (1.5 + (j > 3), 0) for j, _ in lines], (0, 0, -1), island="head", mirrored=True)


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
                uvs = [(LAYOUT["tail"][0] + (d - TAIL[0][0]) * W * TAIL_DENSITY, LAYOUT["tail"][1] + 2 + 16 * w / ring[-1]) for d, w, ring in spots]
                middle = np.mean([p0[0], p0[-1], p1[0], p1[-1]], axis=0)
                for side in (1, -1):
                    turned = [p * (side, 1, 1) for p in points]
                    add(mesh, turned, uvs, np.mean(turned, axis=0) - middle, island="tail", attrs=[(d, w / ring[-1]) for d, w, ring in spots], mirrored=far or side < 0)
    mesh = model.far["tail_1"] if far else model.mesh("tail_1")
    spot = lambda p: (LAYOUT["dorsal"][0] + (p[0] - 0.630) * W * DENSITY, LAYOUT["dorsal"][1] + (0.145 - p[1]) * W * DENSITY)
    d = DORSAL
    for face in ([(d[0], d[1], d[3], d[4])] if far else [(d[0], d[1], d[3], d[4]), (d[1], d[2], d[3])]):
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
        spot = lambda p: (LAYOUT[name][0] + (p[0] - 0.012) * W * density, LAYOUT[name][1] + (p[1] - 0.565) * W * density)
        thick = {0: 0.007, 1: 0.005, 2: 0.002, 3: 0.0}
        height = lambda p, i: 0.076 - 0.30 * max(0.0, p[0] - 0.02) - 0.14 * max(0.0, p[1] - 0.60) + up * (thick[i] if p in inner else 0.0)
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
        model.bone(f"pelvic_{name}", "body", place((0.03, 0.590), 0.074, side))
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

DARK, BLUE, BLACK, SHEEN = (37, 41, 53), (50, 57, 73), (22, 24, 32), (72, 82, 102)
SPOT, WHITE, GREY = (228, 233, 238), (238, 240, 240), (150, 160, 170)


def scatter(width, height, spacing, allowed, seed):
    """Places at about the same distance from each other, but in no order: a new one stays only where there is room. Whole texels."""
    order = np.arange(9000)
    xs, ys = np.floor(cell_random(order, 1, seed) * width), np.floor(cell_random(order, 2, seed) * height)
    found = np.empty((0, 2))
    for x, y in zip(xs, ys):
        nearest = np.min((found[:, 0] - x) ** 2 + (found[:, 1] - y) ** 2, initial=np.inf)
        if nearest >= 81 and allowed(x, y) and nearest >= spacing(x, y) ** 2:
            found = np.vstack([found, (x, y)])
    return found


def draw_spots(colour, px, py, spots, kind):
    """`kind(x, y, chance)` gives radius, how much longer than wide, and the radius of the dark centre of a ring or 0."""
    for index, (x, y) in enumerate(spots):
        chance = [float(cell_random(index, i, 77)) for i in range(4)]
        radius, longer, hole = kind(x, y, chance)
        turn = chance[2] * np.pi
        near = (np.abs(px - x) < radius * longer + 2) & (np.abs(py - y) < radius * longer + 2)
        dx, dy = px[near] - x, py[near] - y
        a, b = dx * np.cos(turn) + dy * np.sin(turn), dy * np.cos(turn) - dx * np.sin(turn)
        r = np.hypot(a / longer, b)
        cover = step(radius + 0.5, radius - 0.5, r)
        if hole:
            cover = cover * (0.12 + 0.88 * step(hole - 0.5, hole + 0.5, r))
        colour[near] = mix(colour[near], SPOT, 0.94 * cover)
    return colour


def skin(x, d, form):
    """Blue-black; `form` from -1 to 1 darkens hollows and gives a sheen to what bulges, as the game's light leaves the back flat."""
    broad = noise(x * 11 + 5, d * 11, 3)
    colour = mix(np.broadcast_to(np.array(DARK, float), (*np.shape(x), 3)), BLUE, 0.6 * step(0.30, 0.75, broad))
    colour = mix(colour, SHEEN, 0.42 * np.clip(form, 0, 1))
    return mix(colour, BLACK, 0.65 * np.clip(-form, 0, 1))


def paint_top(px, py):
    size = W * DENSITY
    x, d = px / size - 0.5, py / size
    ax = np.abs(x)
    distance, where = rim_distance(x, d)
    half = np.interp(d, AT, column(1))
    # The back is bright along its crest; a furrow lies where the wing leaves the body, and behind it the muscle of the wing.
    form = 0.75 * step(0.8, 0.0, ax / half) - 0.95 * step(0.030, 0.0, np.abs(ax - half * 1.02)) * step(0.62, 0.5, d)
    form = form + 0.55 * step(0.07, 0.0, np.abs(ax - 0.205)) * step(0.02, 0.09, distance)
    form = form - 0.70 * step(0.045, 0.0, distance)
    colour = skin(x, d, form)
    seam = AT[NECK]
    steep = lambda a, b: abs(abs(a / size - 0.5) - float(np.interp(b / size, AT, column(1))) + 0.008) < 0.013 and b / size < 0.5     # a spot would run down the flank
    allowed = lambda a, b: (abs(a / size - 0.5) > 0.112 or b / size > seam + 0.012) and not steep(a, b) and b / size > 0.17 and inside(a / size - 0.5, b / size)

    def kind(a, b, chance):
        side, back = abs(a / size - 0.5), b / size
        ring = chance[0] < 0.80 * step(0.33, 0.46, back) * step(0.40, 0.30, side)
        longer = 1.0 + 0.55 * chance[1] * (side < 0.13)
        return (4.2 + 0.5 * chance[3], longer, 1.5) if ring else (2.7 + 0.9 * chance[3], longer, 0)

    spacing = lambda a, b: 11.0 + 1.6 * step(0.34, 0.45, b / size) * (abs(a / size - 0.5) < 0.33) - 1.0 * step(0.10, 0.03, rim_distance(a / size - 0.5, b / size)[0])
    spots = scatter(size, 0.62 * size, spacing, allowed, 5)
    colour = draw_spots(colour, px, py, spots, kind)
    behind = (where > 0.5) & (d > 0.40)
    return mix(colour, (120, 130, 146), 0.6 * behind * step(0.0046, 0.0022, distance))     # pale hem of the trailing edge


def inside(x, d, margin=0.006):
    """Whether a place lies on the disc, not too close to its rim."""
    x, within = abs(x), False
    ring_points = [(0.0, 0.17), *OUTLINE, (0.0, 0.64)]
    for (x0, d0), (x1, d1) in zip(ring_points, ring_points[1:] + ring_points[:1]):
        if (d0 > d) != (d1 > d) and x < x0 + (d - d0) * (x1 - x0) / (d1 - d0):
            within = not within
    return within and float(rim_distance(np.array(x), np.array(d))[0]) > margin


def paint_head(attrs, px, py):
    """Dark and spotted above, white below a line that runs from the snout below the eye to the wing. The bill is pale grey."""
    x, y, d, girth = attrs[..., 0], attrs[..., 1], attrs[..., 2] - SNOUT, attrs[..., 4]
    lengths = [np.sum(np.hypot(*np.diff(r[:, :2], axis=0).T)) / W for r in (ring(at) for at in AT)]
    arc = girth * np.interp(d, AT, lengths)
    half, top, edge = (np.interp(d, AT, column(i)) for i in (1, 2, 3))
    height = (y - edge) / np.maximum(top - edge, 0.004)
    form = 0.7 * step(0.55, 1.0, height) - 0.5 * step(0.45, 0.10, height)
    colour = skin(arc, d, form)
    size = W * HEAD_DENSITY
    limit = lambda b: float(np.interp(b / size, AT, [np.sum(np.hypot(*np.diff(ring(at)[:4, :2], axis=0).T)) / W for at in AT]))
    allowed = lambda a, b: (a == 0 or a > 5) and 0.075 < b / size < AT[NECK] - 0.010 and a / size < limit(b) - 0.004 and np.hypot(b / size - 0.150, (a / size - limit(b)) * 0.8) > 0.030
    spots = scatter(0.2 * size, AT[NECK] * size, lambda a, b: 10.5, allowed, 9)
    colour = draw_spots(colour, arc * size, d * size, spots, lambda a, b, chance: (2.5 + 0.8 * chance[3], 1 + 0.4 * chance[1], 0))
    # The bill, with a dark tip and faint blotches.
    bill = mix(np.broadcast_to(np.array(GREY, float), (*d.shape, 3)), (98, 108, 122), step(0.45, 0.75, noise(arc * 90, d * 70, 19)))
    bill = mix(bill, (76, 84, 98), step(0.012, 0.0, d))
    colour = mix(colour, bill, step(0.070, 0.060, d + 0.012 * noise(arc * 70, d * 0, 23)))
    # The white of cheek and throat.
    line = np.interp(d, [0.0, 0.05, 0.09, 0.137, 0.19, 0.25], [0.000, 0.000, 0.004, -0.006, -0.004, 0.000])
    white = mix(np.broadcast_to(np.array(WHITE, float), (*d.shape, 3)), (208, 214, 218), 0.5 * noise(arc * 30, d * 30, 29))
    white = mix(white, (186, 194, 202), 0.6 * step(0.020, 0.0, np.abs(half - np.abs(x)) + 0.02 * (y > edge - 0.024)))
    below = step(line + 0.0016, line - 0.0016, y - edge)
    colour = mix(colour, white, below)
    colour = mix(colour, WHITE, 0.55 * step(0.0045, 0.0015, np.abs(y - edge - line - 0.003)) * step(0.055, 0.075, d) * step(0.12, 0.105, d))   # white lip of that line
    # Eye socket, and behind it the breathing hole.
    socket = np.hypot((d - EYE["d"]) / 0.026, (y - edge - EYE["up"]) / 0.020)
    colour = mix(colour, BLACK, 0.8 * step(1.0, 0.7, socket))
    hole = np.hypot((d - 0.184) / 0.0185, (y - edge - 0.024 - 0.5 * (d - 0.184)) / 0.0105)
    colour = mix(colour, (96, 106, 124), 0.75 * step(1.45, 1.2, hole))
    colour = mix(colour, (9, 9, 13), step(1.08, 0.88, hole))
    # Below: nostrils with their flap, the mouth, the first gill slits.
    low = y < edge - 0.012
    nostril = np.hypot((np.abs(x) - 0.026) / 0.008, (d - 0.066) / 0.005)
    colour = mix(colour, (92, 82, 86), low * step(1.2, 0.8, nostril))
    mouth = np.abs(d - 0.084 - 0.10 * np.abs(x)) + 1.0 * np.maximum(0, np.abs(x) - 0.036)
    colour = mix(colour, (190, 160, 158), 0.7 * low * step(0.009, 0.005, mouth))
    colour = mix(colour, (70, 54, 60), low * step(0.0038, 0.0020, mouth))
    return gills(colour, np.abs(x), d, low)


def gills(colour, x, d, where):
    for i in range(5):
        cx, cd = 0.060 - 0.0040 * i, 0.200 + 0.0235 * i
        slit, _ = paintkit.polyline_distance(x, d, [(cx - 0.011, cd - 0.003), (cx, cd + 0.001), (cx + 0.011, cd - 0.003)])
        colour = mix(colour, (196, 192, 196), 0.8 * where * step(0.0070, 0.0040, slit))
        colour = mix(colour, (116, 104, 112), where * step(0.0032, 0.0016, slit))
    return colour


def paint_under(px, py):
    size = W * UNDER_DENSITY
    x, d = np.maximum(0, px / size), py / size + UNDER_FROM
    distance, where = rim_distance(x, d)
    colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (212, 218, 222), 0.6 * noise(x * 14, d * 14, 13))
    half = np.interp(d, AT, column(1))
    colour = mix(colour, (188, 196, 204), 0.55 * step(0.026, 0.0, np.abs(x - half)) * step(0.62, 0.5, d))
    colour = mix(colour, (170, 180, 190), 0.45 * step(0.06, 0.01, distance))
    dusky = step(0.40, 0.50, x + 0.03 * noise(x * 40, d * 40, 15)) * 0.55
    colour = mix(colour, (112, 122, 138), np.maximum(dusky, 0.75 * step(0.013, 0.005, distance) * step(0.24, 0.32, d)))
    vent = np.hypot(x / 0.005, (d - 0.575) / 0.013)
    colour = mix(colour, (168, 146, 148), 0.8 * step(1.2, 0.7, vent))
    return gills(colour, x, d, np.ones(x.shape))


def paint_tail(attrs):
    """Black, with a white stripe on each side of its first third."""
    d, girth = attrs[..., 0], attrs[..., 1]
    colour = ramp(d, [0.59, 0.75, 1.2, 2.3], [DARK, (30, 33, 42), (26, 28, 35), (30, 31, 37)])
    colour = mix(colour, SHEEN, 0.35 * step(0.30, 0.0, girth))
    wide = np.interp(d, [0.60, 0.66, 0.95, 1.12, 1.30], [0.02, 0.13, 0.12, 0.06, 0.0])
    colour = mix(colour, (216, 222, 228), step(wide, wide - 0.05, np.abs(girth - 0.47)) * (wide > 0.02))
    return mix(colour, (150, 158, 168), step(0.72, 0.80, girth) * step(0.95, 0.75, d))


def paint_dorsal(attrs):
    """Dark with a pale spot and hem; its outline is cut out by the alpha."""
    d, y = attrs[..., 0], attrs[..., 1]
    colour = mix(np.broadcast_to(np.array(DARK, float), (*d.shape, 3)), BLACK, 0.6 * step(0.11, 0.09, y))
    edge, _ = paintkit.polyline_distance(d, y, DORSAL)
    colour = mix(colour, (176, 186, 196), 0.85 * step(0.0045, 0.0020, edge) * (y > 0.100))
    return mix(colour, SPOT, 0.9 * step(0.0072, 0.0050, np.hypot(d - 0.680, y - 0.113)))


def paint_pelvic(attrs, under):
    x, d = attrs[..., 0], attrs[..., 1]
    edge, _ = paintkit.polyline_distance(x, d, PELVIC[1] + [PELVIC[0][3]])
    if under:
        colour = np.broadcast_to(np.array(WHITE, float), (*x.shape, 3))
        return mix(colour, (140, 150, 162), 0.7 * step(0.012, 0.004, edge))
    size = W * DENSITY
    colour = skin(x, d, 0.4 * step(0.05, 0.0, np.abs(x - 0.055)) - 0.5 * step(0.62, 0.58, d))
    spots = [(0.040, 0.612), (0.066, 0.607), (0.052, 0.638), (0.080, 0.634), (0.036, 0.664), (0.064, 0.666), (0.084, 0.660), (0.055, 0.692), (0.077, 0.687)]
    spots = [(round(a * size), round(b * size)) for a, b in spots]
    colour = draw_spots(np.array(colour), x * size, d * size, spots, lambda a, b, chance: (4.0 + 0.6 * chance[3], 1.12, 1.5 if chance[0] < 0.75 else 0))
    return mix(colour, (120, 130, 146), 0.7 * step(0.0048, 0.0024, edge))


def paint_eye(attrs):
    a, b = attrs[..., 0], attrs[..., 1]
    r = np.hypot(a, b)
    colour = ramp(r, [0.24, 0.30, 0.44], [(44, 48, 58), (62, 70, 86), (34, 37, 48)])
    colour = np.where((r < 0.235)[..., None], (122, 116, 98), colour)
    colour = np.where((np.hypot(a / 1.15, b) < 0.150)[..., None], (10, 11, 15), colour)
    colour = np.where(((b > 0.135) & (r < 0.26))[..., None], (38, 42, 54), colour)       # the lid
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
    world = {"1": raise_by(B1, B2, front), "3": raise_by(B2, B3, hind)}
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


def stroke(inner, outer, tip, mean):
    """A beat: the hind part follows a little later, the outer wing and the tip trail behind. Up and down are not quite alike."""
    wave = lambda phase, lag: animkit.sine(phase, 1, lag) + 0.10 * animkit.sine(phase, 2, 2 * lag + 60)
    return lambda phase: (mean + inner * wave(phase, 0), mean + inner * 0.96 * wave(phase, 14), 2 + outer * wave(phase, 62), 2 + tip * wave(phase, 98), -0.35 * inner * wave(phase, 14))


def fly(length, steps, angles, bob, pitch, tail, pelvic):
    """What idling, swimming and fleeing have in common: the body sinks as the wings rise, the whip follows."""
    clip = animkit.Clip(length, steps)
    beat(clip, angles)
    clip.track("body", "position", lambda phase: (0, bob * animkit.sine(phase, 1, -70), 0))
    clip.rotate("body", lambda phase: (pitch * animkit.sine(phase, 1, 20), 0, 0))
    for index, share in enumerate((1.0, 1.0, 1.3, 1.6, 2.0)):
        clip.rotate(f"tail_{index + 1}", lambda phase, a=tail * share, i=index: (a * animkit.sine(phase, 1, 60 + 50 * i), 0.5 * a * animkit.sine(phase, 1, 150 + 50 * i), 0))
    for name in ("left", "right"):
        clip.rotate(f"pelvic_{name}", lambda phase: (-2 + pelvic * animkit.sine(phase, 1, 110), 0, 0))
    return clip


def animations():
    clips = {
        "idle": fly(3.8, 38, stroke(8.5, 5.5, 6.0, 5.0), 0.22, 0.8, 0.9, 1.5),       # nearly gliding
        "swim": fly(1.8, 36, stroke(23.0, 13.0, 14.0, 5.0), 0.55, 2.0, 1.6, 3.0),
        "dart": fly(0.8, 28, stroke(31.0, 17.0, 17.0, 4.0), 0.75, 2.8, 2.0, 3.5),
    }
    # On land it lies on its belly with hanging wings and slaps the ground with their tips.
    flop = animkit.Clip(1.6, 40)
    slap = lambda phase, lag: max(0.0, animkit.sine(phase, 3, lag)) ** 0.8 * (1.0 - 0.45 * (0.5 - 0.5 * np.cos(2 * np.pi * phase)))
    beat(flop, lambda phase: (-4.5 + 10 * slap(phase, 0), -4.5 + 10 * slap(phase, 20), -2 + 18 * slap(phase, 25), 26 * slap(phase, 50), 4))
    flop.track("body", "position", lambda phase: (0, -0.15 + 0.25 * slap(phase, 30), 0))
    for index, (up, sideways) in enumerate(((0.0, 5), (-0.8, 6), (-0.4, 7), (0.4, 9), (0.8, 11))):
        flop.rotate(f"tail_{index + 1}", lambda phase, a=up, c=sideways, i=index: (a, c * animkit.sine(phase, 2, 40 * i), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", ray.json(bounds=(4, 2, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(ray) if args.layout else paint(ray)))
