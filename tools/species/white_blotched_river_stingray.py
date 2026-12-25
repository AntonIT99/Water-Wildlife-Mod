"""Builds the white-blotched river stingray (Potamotrygon leopoldi) of the Xingu: model, texture and animations.

    python tools/species/white_blotched_river_stingray.py [--layout]

A ray whose disc is a plan, seen from above: every place is (x, d), its distance from the midline and from the tip of the snout,
both as shares of the width W of the disc. `top_at` says how high the back stands there. Real: 16 units to the metre, W = 40 cm.

A mesh moves rigidly with its bone, so each wing is cut into six triangles between the points B on the edge of the body and the
points R on the rim, like a folded paper fan. Pieces 1, 2 and 3 hinge on the body, the tips fill the wedges between them, and
tongues that reach from one piece into the next cover the small gaps of a bend (`wing_pose`). An animation is the height of R1 to R4.

Told apart from its relative, the ocellate river stingray, by a rounder and thicker black disc, few large cream blotches and rings, and a
short stout tail. Behind the sting that is flat like an oar, with a low skin fold above, a deeper one below and a blunt end.
"""
import argparse
from functools import lru_cache

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "white_blotched_river_stingray"
WIDTH, HEIGHT = 512, 256
W = 6.4              # width of the disc
SNOUT = -0.70        # z of the snout, as a share of W
DENSITY = 37         # texels per unit of the back
UNDER_DENSITY = 36   # and of the white side, of which only one half is painted
EYE_DENSITY = 56

# ---------------------------------------------------------------------------------------------
# The disc from above, after photos taken from above: nearly a circle, a little longer than wide, with round lobes beside the tail.

F, R1, R2, R3, R4 = (0.150, 0.018), (0.362, 0.150), (0.500, 0.535), (0.388, 0.898), (0.106, 1.008)
B1, B2, B3 = (0.170, 0.300), (0.170, 0.660), (0.076, 0.925)
NOSE = (0.070, 0.004)
RIM = {  # what lies on the rim between those points
    "F-R1": [F, (0.264, 0.074), R1],
    "R1-R2": [R1, (0.440, 0.258), (0.487, 0.392), R2],
    "R2-R3": [R2, (0.490, 0.667), (0.452, 0.795), R3],
    "R3-R4": [R3, (0.300, 0.990), (0.195, 1.037), R4],
}
OUTLINE = [(0.0, 0.0), NOSE, *RIM["F-R1"], *RIM["R1-R2"][1:], *RIM["R2-R3"][1:], *RIM["R3-R4"][1:], B3]
EDGE_1 = [F, (0.160, 0.158), B1]                          # the edge of the body, along which the wings hinge
EDGE_2 = [B1, (0.170, 0.480), B2]
EDGE_3 = [B2, (0.123, 0.7925), B3]
BODY_END = (0.064, 0.965)
BODY_EDGE = [*EDGE_1, *EDGE_2[1:], *EDGE_3[1:], BODY_END]
ACROSS = (0.0, 0.40, 0.74, 1.0)    # lines of the back, as shares of the way from the midline to that edge

UNDER_Y, RIM_Y = 0.030, 0.050
RIDGE = [(0, 0.012), (0.05, 0.052), (0.12, 0.102), (0.20, 0.146), (0.27, 0.168), (0.36, 0.182), (0.48, 0.188), (0.58, 0.180), (0.70, 0.156), (0.82, 0.126), (0.92, 0.104), (1.0, 0.092)]
BUMP = [(0, 0.12), (0.05, 0.14), (0.12, 0.170), (0.27, 0.205), (0.60, 0.210), (0.75, 0.172), (0.90, 0.115), (1.0, 0.088)]   # half width of the thick body

# Pieces of a wing: name, and its spokes from the edge of the body to the rim. PIVOTS says about which point B each one turns.
PIECES = [
    ("1", list(zip(EDGE_1, RIM["F-R1"]))),
    ("1_tip", [(B1, r) for r in RIM["R1-R2"]]),
    ("2", [(b, R2) for b in EDGE_2]),
    ("2_tip", [(B2, r) for r in RIM["R2-R3"]]),
    ("3", [(b, R3) for b in EDGE_3]),
    ("3_tip", [(B3, r) for r in RIM["R3-R4"]]),
]
PIVOTS = {"1": B1, "1_tip": B1, "2": B2, "2_tip": B2, "3": B3, "3_tip": B3}
LEVELS = (0.0, 0.45, 0.90, 1.0)   # along a spoke; the last one is the bevel of the rim
TONGUE = 0.17                            # how far, in units, a piece reaches into the next

# ---------------------------------------------------------------------------------------------
# Tail: d, half width and half height as shares of W, height of its middle in units.
TAIL = [(0.885, 0.042, 0.0280, 0.31), (0.970, 0.064, 0.0400, 0.325), (1.09, 0.059, 0.0410, 0.33), (1.23, 0.044, 0.0330, 0.32), (1.37, 0.028, 0.0230, 0.30),
        (1.60, 0.0120, 0.0120, 0.285), (1.76, 0.0040, 0.0040, 0.285)]
TAIL_BONES = [("tail_1", 0, 3, 6), ("tail_2", 3, 4, 6), ("tail_3", 4, 5, 4), ("tail_4", 5, 6, 4)]  # first and last station, corners; tail_5 is only the end of the oar
TAIL_END = 1.69                       # where that turns
TAIL_PIVOT = 0.950
# The oar behind the sting: one upright sheet for both skin folds, whose outline the texture cuts out. d, height above and depth below the middle, shares of W.
FOLD = [(1.37, 0.0, 0.022), (1.45, 0.018, 0.034), (1.56, 0.024, 0.040), (1.70, 0.024, 0.040), (1.755, 0.021, 0.035), (1.78, 0.010, 0.020)]
FOLD_UP, FOLD_DOWN = 0.025, 0.041
STING = (1.335, 0.200, 0.0115, 4)     # d of the root, length, half width, angle

# A row of low curved thorns on the midline, a sheet whose teeth the texture cuts out: bone, places along it.
CREST = [("tail_1", (0.965, 1.09, 1.235)), ("tail_2", (1.225, 1.345))]
CREST_HEIGHT, CREST_SUNK = 0.135, 0.025
THORN = 0.0296                        # from one thorn to the next, share of W: 7 texels

PELVIC = [[(0.050, 0.890, 0.12), (0.062, 0.980, 0.12), (0.068, 1.060, 0.10), (0.090, 1.135, 0.05)],      # along the tail
          [(0.104, 0.920, 0.045), (0.155, 1.005, 0.045), (0.168, 1.085, 0.045), (0.140, 1.135, 0.045)]]     # outer edge

EYE = dict(at=(0.108, 0.242), look=(0.84, 0.50, -0.20), radius=0.140, rise=0.220)
EYE_REACH = (0.140, 0.26, 0.39)     # of its rings on the texture, in units
SPIRACLE = (0.129, 0.299)
SPIRACLE_SIZE = (0.180, 0.235)       # half width and half length, units

LAYOUT = {"top": (2, 2), "under": (244, 2), "tail": (363, 2), "fold": (405, 2), "crest": (405, 112), "sting": (417, 112), "pelvic_top": (426, 2), "pelvic_under": (464, 2), "eye": (424, 70), "spiracle": (470, 70)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(p, y, side=1):
    return np.array([side * p[0] * W, y, (p[1] + SNOUT) * W])


def rim_distance(x, d):
    """How far a place is from the rim, and where along it the nearest point lies."""
    return paintkit.polyline_distance(np.abs(np.asarray(x, float)), np.asarray(d, float), OUTLINE)


def flesh(distance):
    """Height of a wing's upper side: thin at the rim, thicker towards the body."""
    return RIM_Y + W * 0.080 * (1 - (1 - np.clip(distance / 0.30, 0, 1)) ** 1.5)


def top_at(x, d):
    """Height of the back above the ground: the wing, and on it the low dome of the body."""
    x, d = np.abs(np.asarray(x, float)), np.asarray(d, float)
    wing, middle = flesh(rim_distance(x, d)[0]), flesh(rim_distance(np.zeros_like(x), d)[0])
    share = np.clip(x / np.interp(d, *zip(*BUMP)), 0, 1)
    wing = wing + np.interp(d, [0.88, 1.00, 1.07], [0, 0.03, 0.08]) * step(0.04, 0.08, x)  # where it lies on the pelvic fins
    return wing + (W * np.interp(d, *zip(*RIDGE)) - middle) * (1 - share ** 2) ** 1.3


def rim_height(p):
    """The rim lies on the ground, but its hind corners lie on the pelvic fins."""
    return float(np.interp(p[0], [0.09, 0.185, 0.30], [0.11, 0.08, RIM_Y])) if p[1] > 0.9 else RIM_Y


@lru_cache(maxsize=None)
def on_rim(p):
    return p != B3 and any(np.allclose(p, q) for q in OUTLINE)


@lru_cache(maxsize=None)
def top_y(p):
    return rim_height(p) if on_rim(p) else float(top_at(*p))


def under_y(p):
    if on_rim(p):
        return rim_height(p)
    return float(np.interp(p[1], [F[1], B1[1]], [RIM_Y, UNDER_Y])) if p in EDGE_1 else UNDER_Y  # straight, as the hinge is


def top_uv(p, side):
    return (LAYOUT["top"][0] + (side * p[0] + 0.5) * W * DENSITY, LAYOUT["top"][1] + p[1] * W * DENSITY)


def under_uv(p, side=1):
    return (LAYOUT["under"][0] + p[0] * W * UNDER_DENSITY, LAYOUT["under"][1] + p[1] * W * UNDER_DENSITY)


def add(mesh, points, uvs, outward, **more):
    """As Mesh.add, but a face that must be turned round stays folded along the same diagonal, so that both sides of the animal are alike."""
    if np.dot(newell(points), outward) < 0:
        order = [0, *range(len(points) - 1, 0, -1)]
        points, uvs = [points[i] for i in order], [uvs[i] for i in order]
        if more.get("attrs") is not None:
            more["attrs"] = [more["attrs"][i] for i in order]
    return mesh.add(points, uvs, **more)


def add_top(mesh, plan, side, ys=None, far=False):
    ys = [top_y(p) for p in plan] if ys is None else ys
    add(mesh, [place(p, y, side) for p, y in zip(plan, ys)], [top_uv(p, side) for p in plan], (0, 1, 0), island="top", mirrored=far)


def add_under(mesh, plan, side, ys=None, far=False):
    ys = [under_y(p) for p in plan] if ys is None else ys
    add(mesh, [place(p, y, side) for p, y in zip(plan, ys)], [under_uv(p) for p in plan], (0, -1, 0), island="under", mirrored=far or side < 0)


def between(a, b, t):
    return b if t == 1 else a if t == 0 else (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


# ---------------------------------------------------------------------------------------------
# Parts

def add_wing_piece(mesh, spokes, side, levels, far=False):
    """The upper and the under side between the spokes."""
    for (b0, r0), (b1, r1) in zip(spokes, spokes[1:]):
        for s, t in zip(levels, levels[1:]):
            add_top(mesh, [between(b0, r0, s), between(b0, r0, t), between(b1, r1, t), between(b1, r1, s)], side, far=far)
    flat = [spokes[0], spokes[-1]] if spokes[0][1] == spokes[-1][1] else spokes  # the ground side needs no steps along the body
    for (b0, r0), (b1, r1) in zip(flat, flat[1:]):
        add_under(mesh, [b0, r0, r1, b1], side, far=far)


def add_tongue(mesh, line, reached, side, upper=True):
    """A strip from the border `line` of a piece into its neighbour, sinking below the neighbour's skin. It fills the gap when they bend apart."""
    for i in range(len(line) - 1):
        plan = [line[i], line[i + 1], reached[i + 1], reached[i]]
        if upper:
            sunk = [y - min(0.055, 0.20 * (y - UNDER_Y)) for y in (float(top_at(*p)) for p in plan[2:])]
            add_top(mesh, plan, side, [top_y(plan[0]), top_y(plan[1]), *sunk])
        else:
            sunk = [under_y(q) + min(0.045, 0.14 * (float(top_at(*p)) - UNDER_Y)) for p, q in zip(plan[2:], (line[i + 1], line[i]))]
            add_under(mesh, plan, side, [under_y(plan[0]), under_y(plan[1]), *sunk])


def shifted(p, towards, length=TONGUE):
    way = np.subtract(towards, p)
    return tuple(np.add(p, way / np.linalg.norm(way) * length / W))


def add_wing(model, side):
    name = "wing_right" if side > 0 else "wing_left"
    pieces = dict(PIECES)
    for key, spokes in PIECES:
        add_wing_piece(model.mesh(f"{name}_{key}"), spokes, side, LEVELS)
    # Hinged pieces reach into the body ...
    for key, edge in (("1", EDGE_1), ("2", EDGE_2), ("3", EDGE_3)):
        mesh = model.mesh(f"{name}_{key}")
        inwards = [shifted(p, (0.0, p[1] + 0.03 if key == "1" else p[1]), 0.25) for p in edge]
        add_tongue(mesh, edge, inwards, side)
        add_tongue(mesh, edge, inwards, side, upper=False)
    # ... and the wedges into the hinged pieces on both sides of them.
    for key, borders in (("1_tip", ("1", "2")), ("2_tip", ("2", "3")), ("3_tip", ("3",))):
        mesh = model.mesh(f"{name}_{key}")
        for end, other in zip((0, -1), borders):
            b, r = pieces[key][end]
            neighbour = pieces[other][1 if end else -2]      # the neighbour's next spoke
            aim = (np.array(neighbour[0]) + neighbour[1]) / 2 if neighbour[1] != r else np.array(neighbour[0])
            across = np.array([-(r[1] - b[1]), r[0] - b[0]])
            across = across / np.linalg.norm(across) * np.sign(across @ (aim - b))
            line = [between(b, r, t) for t in LEVELS]
            # Shorter where the wing is thin, or it would show on the other side.
            reached = [tuple(np.add(p, across * reach / W)) for p, reach in zip(line, (0.09, TONGUE, 0.14, 0.12))]
            beside = {("1_tip", 0): RIM["F-R1"][-2], ("1_tip", -1): RIM["R2-R3"][1], ("2_tip", 0): RIM["R1-R2"][-2], ("2_tip", -1): RIM["R3-R4"][1], ("3_tip", 0): RIM["R2-R3"][-2]}
            reached[-1] = shifted(shifted(r, beside[key, end], 0.11), b, 0.02)
            add_tongue(mesh, line, reached, side)
            below = [tuple(np.add(b, across * 0.17 / W)), shifted(shifted(r, beside[key, end], 0.11), b, 0.025)]
            add_tongue(mesh, [b, r], below, side, upper=False)
    # The free hind corner beside the tail.
    mesh, corner = model.mesh(f"{name}_3_tip"), [between(B3, R4, t) for t in LEVELS]
    for p, q in zip(corner, corner[1:]):
        share = lambda c: (c[1] - B3[1]) / (R4[1] - B3[1])
        low = lambda c: UNDER_Y + (under_y(R4) - UNDER_Y) * share(c)
        points = [place(p, top_y(p), side), place(q, top_y(q), side), place(q, low(q), side), place(p, low(p), side)]
        add(mesh, points, [top_uv(c, side) for c in (p, q, q, p)], (-side, 0, 1), island="top", mirrored=True)


def body_rows(edge=BODY_EDGE, across=ACROSS):
    return [[(x * s, d) if s < 1 else (x, d) for s in across] for x, d in edge]


def body_quads(rows):
    """The back between the midline and the edge of the body, right side, as plans of its faces."""
    (_, a, b, f), middle = rows[0], rows[0][0]
    yield [(0.0, 0.0), a, middle]
    yield [(0.0, 0.0), NOSE, b, a]
    yield [NOSE, f, b]
    for row, after in zip(rows, rows[1:]):
        for k in range(len(row) - 1):
            yield [row[k], row[k + 1], after[k + 1], after[k]]


@lru_cache(maxsize=None)
def facets():
    """The triangles of the back: a matrix that turns a place into its weights at the corners, and the heights of those."""
    result = []
    for quad in body_quads(body_rows()):
        for i in range(1, len(quad) - 1):
            corners = [quad[0], quad[i], quad[i + 1]]
            matrix = np.array([[p[0] for p in corners], [p[1] for p in corners], [1, 1, 1]])
            if abs(np.linalg.det(matrix)) > 1e-12:
                result.append((np.linalg.inv(matrix), [top_y(p) for p in corners]))
    return np.array([m for m, _ in result]), np.array([h for _, h in result])


def skin_height(x, d):
    """Height of the facets of the back at a place on the body."""
    matrices, heights = facets()
    weights = matrices @ [abs(x), d, 1]
    best = weights.min(axis=1).argmax()
    assert weights[best].min() > -1e-6, (x, d)
    return float(weights[best] @ heights[best])


def add_body(mesh, far=False):
    if far:
        quads = [[(0.0, 0.0), NOSE, F, (0.0, 0.10)]]
        rows = [[(0.0, 0.10), F], [(0.0, 0.300), (0.090, 0.300), B1], [(0.0, 0.480), (0.090, 0.480), (0.170, 0.480)], [(0.0, 0.660), (0.090, 0.660), B2], [(0.0, 0.925), B3], [(0.0, 0.965), BODY_END]]
        quads += [[rows[0][0], F, rows[1][1], rows[1][0]], [F, B1, rows[1][1]]]
        for row, after in zip(rows[1:3], rows[2:4]):
            quads += [[row[k], row[k + 1], after[k + 1], after[k]] for k in range(2)]
        quads += [[rows[3][0], rows[3][1], rows[4][1], rows[4][0]], [rows[3][1], B2, B3], [rows[4][0], B3, BODY_END, rows[5][0]]]
    else:
        quads = list(body_quads(body_rows()))
    ground = [*EDGE_1, B2, B3, BODY_END]
    for side in (1, -1):
        for quad in quads:
            add_top(mesh, quad, side, far=far)
        add_under(mesh, [(0.0, 0.0), NOSE, F, (0.0, F[1])], side, far=far)
        for p, q in zip(ground, ground[1:]):
            add_under(mesh, [(0.0, p[1]), p, q, (0.0, q[1])], side, ys=[under_y(c) for c in (p, p, q, q)], far=far)
        wall = [(B3, top_y(B3)), (BODY_END, top_y(BODY_END)), (BODY_END, UNDER_Y), (B3, UNDER_Y)]
        add(mesh, [place(p, y, side) for p, y in wall], [top_uv((p[0] * 0.5, p[1]), side) for p, _ in wall], (side, 0, 0), island="top", mirrored=True)
        if not far:
            row = body_rows()[-1]
            for p, q in zip(row, row[1:]):
                ends = [(p, top_y(p)), (q, top_y(q)), (q, UNDER_Y), (p, UNDER_Y)]
                add(mesh, [place(c, y, side) for c, y in ends], [top_uv(c, side) for c, _ in ends], (0, 0, 1), island="top", mirrored=True)


def polar(name, reach, density):
    centre = np.array(LAYOUT[name]) + reach * density + 1
    return lambda a, b: centre + density * np.array([a, -b])


def add_eye(mesh, side, far=False):
    """A knob on the head. Its eye looks outwards and up; the texture is unrolled round the pupil."""
    count = 4 if far else 6
    look, at = unit(EYE["look"]), EYE["at"]
    level = unit(np.cross(look, (0, 1, 0)))
    level = level if level[2] > 0 else -level
    rise = np.cross(level, look)
    rise = rise if rise[1] > 0 else -rise
    uv = polar("eye", EYE_REACH[2], EYE_DENSITY)
    centre = place(at, skin_height(*at) + EYE["rise"] - 0.05) + look * 0.05
    angles = np.radians(np.arange(count) * 360 / count + 180 / count)
    iris = [centre + EYE["radius"] * (np.cos(a) * level * 1.18 + np.sin(a) * rise * 0.92) for a in angles]
    foot, shoulder = [], []
    for a, p in zip(angles, iris):
        behind, inside = np.cos(a), max(0.0, np.sin(a))
        x = at[0] * W - (0.31 * inside if np.sin(a) > 0 else 0.27 * np.sin(a))
        d = at[1] + (0.37 if behind < 0 else 0.27) * behind / W
        foot.append(place((x / W, d), skin_height(x / W, d) - 0.015))
        shoulder.append(p * (0.62, 0.86, 0.62) + foot[-1] * (0.38, 0.14, 0.38) + (0, 0.025 * inside, 0))
    rings = [[(p * (side, 1, 1), uv(reach * np.cos(a), reach * np.sin(a)), (reach * np.cos(a), reach * np.sin(a))) for p, a in zip(points, angles)]
             for points, reach in zip((iris, shoulder, foot), EYE_REACH)]
    faces = [[rings[0][j] for j in (0, 1, 2, 3)]] + ([] if far else [[rings[0][j] for j in (0, 3, 4, 5)]])
    if far:
        rings = [rings[0], rings[2]]
    for near, wide in zip(rings, rings[1:]):
        faces += [[wide[j], wide[(j + 1) % count], near[(j + 1) % count], near[j]] for j in range(count)]
    inside = (centre - (0, 0.22, 0) - look * 0.13) * (side, 1, 1)
    for face in faces:
        points = [p for p, _, _ in face]
        add(mesh, points, [t for _, t, _ in face], np.mean(points, axis=0) - inside, island="eye", attrs=[a for _, _, a in face], mirrored=far or side < 0)


def add_spiracle(mesh, side, far=False):
    """The breathing hole behind the eye: a raised lip, tilted outwards and back. The hole in it is painted."""
    x0, d0 = SPIRACLE
    uv = polar("spiracle", 1.0, 18)
    count = 4 if far else 6
    angles = np.radians(np.arange(count) * 360 / count + 180 / count)
    rings = []
    for ring_at, (scale, reach) in enumerate(((1.30, 1.0), (0.80, 0.66))):
        ring = []
        for a in angles:
            out, back = np.sin(a), np.cos(a)
            p = (x0 + SPIRACLE_SIZE[0] * scale * out / W, d0 + SPIRACLE_SIZE[1] * scale * back / W)
            lip = 0.085 - 0.05 * out - 0.030 * back
            ring.append((place(p, skin_height(*p) + (lip if ring_at else -0.02), side), uv(reach * back, reach * out), (reach * back, reach * out)))
        rings.append(ring)
    floor = [[rings[1][j] for j in (0, 1, 2, 3)]] + ([] if far else [[rings[1][j] for j in (0, 3, 4, 5)]])
    if far:
        rings = []
        floor = [[(p + (p - np.mean([q for q, _, _ in floor[0]], axis=0)) * 0.20, uv, a) for p, uv, a in floor[0]]]
    for ring, wide in zip(rings[1:], rings):
        floor += [[wide[j], wide[(j + 1) % count], ring[(j + 1) % count], ring[j]] for j in range(count)]
    for face in floor:
        add(mesh, [p for p, _, _ in face], [t for _, t, _ in face], (0, 1, 0), island="spiracle", attrs=[a for _, _, a in face], mirrored=far or side < 0)


def add_crest(model):
    """One row of thorns on the midline of the tail; the many small ones beside it are painted."""
    start = CREST[0][1][0]
    for bone, stops in CREST:
        for a, b in zip(stops, stops[1:]):
            spots = [(a, 1), (b, 1), (b, 0), (a, 0)]
            uvs = [(LAYOUT["crest"][0] + 1 + v * 7, LAYOUT["crest"][1] + (d - start) * W * DENSITY) for d, v in spots]
            points = [place((0, d), tail_at(d)[2] + tail_at(d)[1] + (-CREST_SUNK if v else CREST_HEIGHT - CREST_SUNK)) for d, v in spots]
            model.mesh(bone).add(points, uvs, outward=(1, 0, 0), island="crest", attrs=spots)


def tail_at(d):
    """Half width, half height and height of the middle of the tail, all in units."""
    at, wide, high, middle = zip(*TAIL)
    return np.interp(d, at, wide) * W, np.interp(d, at, high) * W, np.interp(d, at, middle)


def tail_ring(d, corners, shrink=1.0):
    """Right half of a cross-section from its top to its bottom, with the way round it for the texture."""
    wide, high, middle = tail_at(d)
    angles = np.radians([90, 50, -20, -90] if corners == 6 else [90, 0, -90])
    points = np.array([place((0, d), middle) + (shrink * wide * np.cos(a), shrink * high * np.sin(a), 0) for a in angles])
    points[[0, -1], 0] = 0
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return points, way


def tail_uv(d, way):
    return LAYOUT["tail"][0] + 1 + way * DENSITY, LAYOUT["tail"][1] + (d - TAIL[0][0]) * W * DENSITY


def add_tail(model, far=False):
    for name, first, last, corners in TAIL_BONES:
        mesh = model.far.setdefault(name, Mesh()) if far else model.mesh(name)
        corners = 4 if far else corners
        stations = [TAIL[first][0], TAIL[last][0]] if far else [s[0] for s in TAIL[first:last + 1]]
        rings = [(d, *tail_ring(d, corners)) for d in stations]
        if not far and 0 < first < 5:  # a sleeve inside the piece before, which fills the gap when the joint bends
            wide = tail_at(stations[0])[0]
            rings.insert(0, (stations[0] - 1.1 * wide / W, tail_ring(stations[0], corners, 0.72)[0] - (0, 0, 1.1 * wide), rings[0][2]))
        for (d0, p0, w0), (d1, p1, w1) in zip(rings, rings[1:]):
            for k in range(len(p0) - 1):
                points = [p0[k], p1[k], p1[k + 1], p0[k + 1]]
                spots = [(d0, w0[k], w0), (d1, w1[k], w1), (d1, w1[k + 1], w1), (d0, w0[k + 1], w0)]
                middle = np.mean([p0[0], p0[-1], p1[0], p1[-1]], axis=0)
                for side in (1, -1):
                    turned = [p * (side, 1, 1) for p in points]
                    add(mesh, turned, [tail_uv(d, w) for d, w, _ in spots], np.mean(turned, axis=0) - middle, island="tail",
                        attrs=[(d, w / ring[-1]) for d, w, ring in spots], mirrored=far or side < 0)
    if far:
        model.far["tail_5"] = Mesh()
    for name, stops in (("tail_3", (1.37, 1.605)), ("tail_4", (1.59, 1.705)), ("tail_5", (1.69, 1.78))):
        spots = [(stops[0], FOLD_UP), (stops[1], FOLD_UP), (stops[1], -FOLD_DOWN), (stops[0], -FOLD_DOWN)]
        points = [place((0, d), tail_at(d)[2] + v * W) for d, v in spots]
        uvs = [(LAYOUT["fold"][0] + 1 + (FOLD_UP - v) * W * DENSITY, LAYOUT["fold"][1] + (d - FOLD[0][0]) * W * DENSITY) for d, v in spots]
        add(model.far[name] if far else model.mesh(name), points, uvs, (1, 0, 0), island="fold", attrs=spots, mirrored=far)
    if far:
        return
    d, length, half, angle = STING
    way = np.array([0, np.sin(np.radians(angle)), np.cos(np.radians(angle))]) * length * W
    root = place((0, d), tail_at(d)[2] + tail_at(d)[1] - 0.005)
    for side in (1, -1):
        out = np.array([side * half * W, -0.030, 0])
        u, v = LAYOUT["sting"]
        points = [root, root + way, root + way + out * 0.55, root + out]
        add(model.mesh("tail_2"), points, [(u, v), (u, v + 48), (u + 5, v + 48), (u + 5, v)], (side, 1, 0), island="sting", attrs=[(0, 0), (1, 0), (1, 1), (0, 1)], mirrored=side < 0)


def add_pelvic(mesh, side, far=False):
    inner, outer = PELVIC
    at = (0, 1, 3) if far else range(4)
    for name, up, density in (("pelvic_top", 1, DENSITY), ("pelvic_under", -1, UNDER_DENSITY)):
        spot = lambda p: (LAYOUT[name][0] + 1 + (p[0] - 0.048) * W * density, LAYOUT[name][1] + 1 + (p[1] - 0.888) * W * density)
        height = lambda p, i: p[2] if up > 0 else min(p[2], 0.028 if i < 3 and p in inner else p[2])
        for i, j in zip(at, list(at)[1:]):
            corners = [(inner[i], i), (outer[i], i), (outer[j], j), (inner[j], j)]
            add(mesh, [place(p, height(p, k), side) for p, k in corners], [spot(p) for p, _ in corners], (0, up, 0), island=name, attrs=[(p[0], p[1]) for p, _ in corners], mirrored=far or side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.12, 0))
    body = model.bone("body", "root", place((0, 0.50), 0.25))
    for side, name in ((-1, "left"), (1, "right")):
        for key, _ in PIECES:
            parent = f"wing_{name}_{key[0]}" if key.endswith("tip") else "body"
            model.bone(f"wing_{name}_{key}", parent, hinge_point(PIVOTS[key], side))
        model.bone(f"pelvic_{name}", "body", place((0.066, 0.92), 0.12, side))
    parent = "body"
    for name, first, *_ in TAIL_BONES:
        d = TAIL[first][0] if first else TAIL_PIVOT
        model.bone(name, parent, place((0, d), tail_at(d)[2]))
        parent = name
    model.bone("tail_5", parent, place((0, TAIL_END), tail_at(TAIL_END)[2]))

    add_body(body)
    for side, name in ((-1, "left"), (1, "right")):
        add_wing(model, side)
        add_eye(body, side)
        add_spiracle(body, side)
        add_pelvic(model.mesh(f"pelvic_{name}"), side)
    add_tail(model)
    add_crest(model)
    add_far(model)
    return model


def add_far(model):
    """The version seen from afar: the same outline and texels with fewer steps, without tongues, thorns and stings."""
    body = model.far["body"] = Mesh()
    add_body(body, far=True)
    coarse = {"1": [(F, F), (B1, R1)], "1_tip": [(B1, r) for r in RIM["R1-R2"]], "2": [(b, R2) for b in EDGE_2],
              "2_tip": [(B2, r) for r in RIM["R2-R3"]], "3": [(B2, R3), (B3, R3)], "3_tip": [(B3, r) for r in (R3, RIM["R3-R4"][2], R4)]}
    for side, name in ((-1, "left"), (1, "right")):
        for key, spokes in coarse.items():
            mesh = model.far[f"wing_{name}_{key}"] = Mesh()
            add_wing_piece(mesh, spokes, side, (0.0, 1.0), far=True)
        add_eye(body, side, far=True)
        add_spiracle(body, side, far=True)
        mesh = model.far[f"pelvic_{name}"] = Mesh()
        add_pelvic(mesh, side, far=True)
    add_tail(model, far=True)


# ---------------------------------------------------------------------------------------------
# Colours

# Black stays readable as a body only if it is not black everywhere: SKIN is the ground, LIGHT lies on what stands high, DEEP in furrows and on flanks.
SKIN, WARM, DEEP, LIGHT = (47, 43, 44), (54, 46, 41), (23, 21, 24), (92, 88, 92)
TAIL_TOP = (66, 62, 64)
CREAM, IVORY, TAN = (240, 220, 176), (250, 240, 214), (190, 150, 96)
WHITE, FRINGE = (232, 227, 220), (74, 70, 74)

# Blotches of the back, placed by hand after the photos: x (either side of the midline), d, radius, length to width, direction in degrees, and
# how much of it the black centre takes (0: none). The sides balance but do not mirror.
BLOTCHES = [
    (0.014, 0.366, 0.023, 1.15, 20, 0.0), (-0.080, 0.436, 0.036, 1.10, 70, 0.62), (0.084, 0.452, 0.029, 1.50, 100, 0.40), (-0.004, 0.560, 0.042, 1.10, 10, 0.64),
    (-0.122, 0.582, 0.030, 1.30, 60, 0.0), (0.112, 0.622, 0.040, 1.10, 120, 0.58), (-0.044, 0.704, 0.028, 1.10, 0, 0.45), (-0.012, 0.726, 0.024, 1.10, 0, 0.42), (0.066, 0.782, 0.028, 1.15, 40, 0.0),
    (-0.096, 0.806, 0.032, 1.30, 110, 0.55), (0.004, 0.868, 0.022, 1.35, 90, 0.0),
    (-0.222, 0.404, 0.037, 1.20, 75, 0.62), (0.232, 0.366, 0.026, 1.10, 110, 0.0), (-0.254, 0.546, 0.029, 1.15, 90, 0.40), (0.250, 0.500, 0.039, 1.25, 85, 0.60),
    (-0.226, 0.676, 0.038, 1.20, 120, 0.56), (0.240, 0.652, 0.029, 1.30, 60, 0.38), (-0.194, 0.822, 0.024, 1.30, 140, 0.0), (0.184, 0.794, 0.034, 1.20, 45, 0.58),
    (-0.206, 0.262, 0.027, 1.15, 50, 0.46), (0.212, 0.242, 0.023, 1.20, 130, 0.0), (-0.092, 0.140, 0.020, 1.20, 30, 0.0), (0.022, 0.112, 0.024, 1.25, 0, 0.44), (0.122, 0.136, 0.019, 1.25, 150, 0.0),
    (-0.020, 0.232, 0.017, 1.2, 60, 0.0), (0.040, 0.300, 0.015, 1.1, 0, 0.0), (-0.052, 0.322, 0.013, 1.2, 90, 0.0), (0.150, 0.880, 0.019, 1.2, 60, 0.0), (-0.142, 0.900, 0.018, 1.2, 120, 0.0),
]
ROWS = [(0.036, 0.0095, 0.076), (0.098, 0.0205, 0.128), (0.066, 0.0055, 0.115)]   # along the rim: way from it, radius, spacing


def resampled(points, spacing):
    """Points at even steps along a line, about `spacing` apart, with a little disorder."""
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    count = max(2, round(way[-1] / spacing))
    at = (np.arange(count) + 0.5 + 0.40 * (paintkit.cell_random(np.arange(count), round(spacing * 1000), 5) - 0.5)) / count * way[-1]
    return np.stack([np.interp(at, way, points[:, i]) for i in (0, 1)], axis=1)


@lru_cache(maxsize=None)
def blotches():
    """All marks of the back. Rows follow the rim, small dots outermost; clusters of fine dots lie round the eyes and between them."""
    chance = lambda i, seed: float(paintkit.cell_random(i, 3, seed))
    marks = list(BLOTCHES)
    room = lambda x, d: min(np.hypot(x - m[0], d - m[1]) - m[2] * m[3] ** 0.5 for m in marks)
    half = np.array(OUTLINE[:-1], float)
    line = np.concatenate([half[::-1], (half * (-1, 1))[1:]])
    dense = np.concatenate([np.linspace(a, b, 24, endpoint=False) for a, b in zip(line, line[1:])] + [line[-1:]])
    centre = np.array([0.0, 0.53])
    for row, (inset, radius, spacing) in enumerate(ROWS):
        # A smaller outline round the same centre, moved in until it is `inset` away from the rim.
        inwards = (centre - dense) / np.linalg.norm(centre - dense, axis=1, keepdims=True)
        track = dense.copy()
        for _ in range(12):
            track += inwards * (inset - rim_distance(track[:, 0], track[:, 1])[0])[:, None]
        for k, (x, d) in enumerate(resampled(track, spacing)):
            i = 100 * row + k
            x, d = x + 0.016 * (chance(i, 2) - 0.5), d + 0.016 * (chance(i, 3) - 0.5)
            r = radius * (0.80 + 0.40 * chance(i, 4))
            if room(x, d) > r + 0.014 and not (abs(x) < 0.10 and d > 0.9):
                marks.append((float(x), float(d), r, 1.0 + 0.4 * chance(i, 5), 180 * chance(i, 6), 0.46 if row == 1 and chance(i, 7) > 0.45 else 0.0))
    for i in range(150):
        side = 1 if i % 2 else -1
        if i < 100:     # round each eye, more on its inner side and in front
            angle, way = 2 * np.pi * chance(i, 11), 0.050 + 0.050 * chance(i, 12) ** 1.5
            x, d = side * (0.106 + way * 0.85 * np.cos(angle) - 0.008), 0.250 + way * 1.15 * np.sin(angle)
        else:           # and a loose scatter on the trunk
            x, d = 0.36 * (chance(i, 11) - 0.5), 0.20 + 0.70 * chance(i, 12)
        r = 0.0036 + 0.0040 * chance(i, 13) ** 2
        if room(x, d) > r + 0.0065:
            marks.append((float(x), float(d), r, 1.0, 0.0, 0.0))
    return marks


def paint_blotches(colour, x, d, marks, unit=1 / (W * DENSITY)):
    """Cream marks with an uneven edge, tan along it, the large ones with a black centre. `unit` is the size of a texel."""
    colour = colour.copy()
    for a, b, radius, ratio, angle, hole in marks:
        near = np.hypot(x - a, d - b) < radius * 1.9 + 3 * unit
        if not near.any():
            continue
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        p, q, skin = (x - a)[near], (d - b)[near], colour[near]
        along, across = (p * c + q * s) / ratio ** 0.5, (q * c - p * s) * ratio ** 0.5
        turn_at = np.arctan2(across, along)
        uneven = (0.09 * np.sin(2 * turn_at + a * 90) + 0.07 * np.sin(3 * turn_at + b * 70)) * (radius > 0.012)
        r = np.hypot(along, across)
        outside = r - radius * (1 + uneven)
        skin = mix(skin, DEEP, 0.55 * step(3.2 * unit, 0.8 * unit, outside) * (radius > 0.012))
        skin = mix(skin, CREAM if radius > 0.005 else (206, 184, 142), step(0.55 * unit, -0.45 * unit, outside))
        if radius > 0.012:
            skin = mix(skin, TAN, 0.42 * step(1.7 * unit, 0.6 * unit, np.abs(outside)) * (outside < 0.2 * unit))
        if hole:
            inside = r - radius * hole * (1 + 0.13 * np.sin(3 * turn_at + b * 190) + 0.10 * np.sin(2 * turn_at + a * 50))
            skin = mix(skin, TAN, 0.35 * step(1.6 * unit, 0.4 * unit, inside))
            skin = mix(skin, (30, 25, 25), step(0.55 * unit, -0.45 * unit, inside))
        elif radius > 0.012:
            skin = mix(skin, IVORY, 0.7 * step(-1.5 * unit, -3.5 * unit, outside))
        colour[near] = skin
    return colour


def paint_top(x, d):
    """Black with cream blotches. The game's light leaves everything that faces up equally bright, so the form is painted: the crest of the
    dome and the muscles of the wings are a soft slate grey, its flanks and the furrow beside the trunk nearly black."""
    distance, where = rim_distance(x, d)
    broad, middle, fine = noise(x * 9 + 7, d * 9, 3), noise(x * 34 + 9, d * 34, 5), noise(x * 95 + 3, d * 95, 7)
    colour = mix(np.broadcast_to(np.array(SKIN, float), (*x.shape, 3)), WARM, step(0.35, 0.75, broad))
    ax = np.abs(x)
    reach = 0.016  # wide, for soft transitions
    slope = np.hypot(top_at(ax + reach, d) - top_at(np.abs(ax - reach), d), top_at(x, d + reach) - top_at(x, d - reach)) / (2 * reach * W)
    colour = mix(colour, DEEP, 0.72 * np.clip(slope / 0.85, 0, 1) ** 1.1)
    colour = mix(colour, LIGHT, 0.52 * step(0.118, 0.186, top_at(x, d) / W) ** 1.2)
    colour = mix(colour, LIGHT, 0.26 * step(0.085, 0.0, np.abs(distance - 0.125)) * step(0.20, 0.28, ax))
    furrow = np.abs(ax - np.interp(d, [0.30, 0.62, 0.95], [0.198, 0.176, 0.085]))
    colour = mix(colour, DEEP, 0.36 * step(0.036, 0.0, furrow) * step(0.30, 0.42, d) * step(1.0, 0.9, d))
    # The rough skin of fine denticles, softly.
    colour = mix(colour, LIGHT, 0.11 * step(0.60, 0.85, fine) * step(0.02, 0.08, distance) + 0.08 * step(0.55, 0.85, middle))
    colour = mix(colour, DEEP, 0.16 * step(0.40, 0.15, middle))
    # Fine rays of cartilage at the rim, and a thin paler seam where the skin is wet and thin.
    ray = 0.5 + 0.5 * np.sin(where * (len(OUTLINE) - 1) * 2 * np.pi * 6)
    colour = mix(colour, DEEP, 0.42 * ray * step(0.085, 0.030, distance))
    colour = mix(colour, DEEP, 0.50 * step(1.0, 0.45, np.hypot((ax - 0.122) / 0.066, (d - 0.275) / 0.086)))
    colour = mix(colour, (74, 70, 74), 0.55 * step(0.013, 0.005, distance) * step(1.03, 0.97, d + ax * 0.1))
    colour = mix(colour, TAIL_TOP, 0.8 * step(0.88, 0.95, d) * step(0.075, 0.045, ax))
    return paint_blotches(colour, x, d, blotches())


def paint_under(x, d):
    """Whitish with a broad dark margin that breaks up into blotches. Nostrils with the flap between them, a small mouth, five pairs of gill slits."""
    distance = paintkit.polyline_distance(x, d, OUTLINE[:-1])[0]     # the edge at the notch of the tail stays pale
    round_about = np.arctan2(x, d - 0.54)
    wide = 0.092 + 0.040 * noise(round_about * 4, round_about * 0, 11) + 0.030 * step(0.3, 0.9, d)
    blotch = noise(x * 24, d * 24, 17)
    colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (212, 203, 194), 0.6 * noise(x * 12, d * 12, 13))
    colour = mix(colour, (168, 160, 156), 0.60 * step(wide + 0.07, wide - 0.01, distance + 0.05 * (blotch - 0.5)))
    colour = mix(colour, FRINGE, 0.92 * step(wide, wide * 0.62, distance + 0.075 * (blotch - 0.5)))
    colour = mix(colour, (122, 116, 116), 0.35 * step(0.60, 0.80, noise(x * 30 + 5, d * 30, 19)) * step(wide, wide * 0.7, distance))
    colour = mix(colour, (44, 41, 44), 0.8 * step(0.022, 0.006, distance))
    # rounded belly: a soft shadow along the edge of the trunk
    colour = mix(colour, (190, 180, 172), 0.5 * step(0.026, 0.0, np.abs(x - np.interp(d, [0.10, 0.30, 0.62, 0.95], [0.12, 0.172, 0.158, 0.062]))) * step(0.08, 0.16, d))
    flap = np.maximum(np.abs(x) - 0.036, np.abs(d - 0.172) - 0.014)
    colour = mix(colour, (222, 206, 196), 0.9 * step(0.003, -0.003, flap))
    colour = mix(colour, (150, 128, 118), 0.8 * (np.abs(d - 0.187) < 0.0035) * (x < 0.036))
    nostril = np.hypot((x - 0.044) / 0.011, (d - 0.162 - (x - 0.044) * 0.7) / 0.0085)
    colour = mix(colour, (76, 58, 54), step(1.25, 0.85, nostril))
    mouth, _ = paintkit.polyline_distance(x, d, [(0.0, 0.202), (0.016, 0.200), (0.036, 0.205), (0.045, 0.213)])
    colour = mix(colour, (208, 174, 160), 0.8 * step(0.016, 0.008, mouth))
    colour = mix(colour, (66, 42, 42), step(0.0075, 0.0045, mouth))
    for i in range(5):
        cx, cd = 0.128 - 0.0100 * i, 0.292 + 0.030 * i
        slit, _ = paintkit.polyline_distance(x, d, [(cx - 0.016, cd - 0.002), (cx + 0.016, cd + 0.002)])
        colour = mix(colour, (198, 178, 168), 0.8 * step(0.011, 0.006, slit))
        colour = mix(colour, (128, 102, 96), step(0.0052, 0.0030, slit))
    vent = np.hypot(x / 0.009, (d - 0.890) / 0.022)
    return mix(colour, (166, 138, 128), 0.8 * step(1.2, 0.7, vent))


# Marks of the tail: d, way round it from the top (0) to the bottom (1), radius. Both sides share the texels.
TAIL_MARKS = [(1.035, 0.40, 0.021), (1.085, 0.62, 0.012), (1.125, 0.34, 0.016), (1.195, 0.50, 0.0135), (1.240, 0.28, 0.0075), (1.310, 0.46, 0.0125), (1.430, 0.46, 0.0095)]


def paint_tail(attrs):
    """Black with a few cream blotches on its sides and rows of small thorns, pale at their points; the underside is dusky at the root."""
    d, girth = attrs[..., 0], attrs[..., 1]
    colour = ramp(girth, [0.0, 0.16, 0.42, 0.62, 1.0], [(78, 74, 77), TAIL_TOP, (46, 42, 43), (28, 25, 28), (32, 29, 31)])
    colour = mix(colour, DEEP, 0.35 * step(1.25, 1.60, d))
    colour = mix(colour, LIGHT, 0.14 * step(0.60, 0.85, noise(d * 95, girth * 14, 21)))
    row = np.minimum(np.abs(girth - 0.16), np.abs(girth - 0.31))
    cell = d / 0.0215 + 0.5 * (girth > 0.235)
    thorn = np.hypot((cell - np.floor(cell) - 0.5) * 0.0215, row * np.interp(d, [1.0, 1.23, 1.45], [0.090, 0.064, 0.030])) / 0.0052
    colour = mix(colour, (150, 141, 132), 0.70 * step(1.2, 0.5, thorn) * step(0.99, 1.04, d) * step(1.42, 1.36, d))
    belly = ramp(d, [0.90, 1.05, 1.20, 1.36], [WHITE, (188, 180, 174), (108, 102, 102), (36, 33, 35)])
    colour = mix(colour, belly, step(0.72, 0.84, girth))
    round_way = np.interp(d, [0.97, 1.09, 1.23, 1.37, 1.47], [0.088, 0.082, 0.062, 0.041, 0.027])
    for at, way, radius in TAIL_MARKS:
        r = np.hypot((d - at) / 1.15, (girth - way) * round_way)
        colour = mix(colour, DEEP, 0.5 * step(radius + 0.010, radius + 0.003, r))
        colour = mix(colour, CREAM, step(radius + 0.002, radius - 0.002, r))
        if radius > 0.018:
            colour = mix(colour, (30, 25, 25), step(radius * 0.45 + 0.002, radius * 0.45 - 0.002, r))
    return colour


def paint_fold(attrs):
    """The oar of the tail: black, a little paler along the middle, with rays, a pale edge and two last marks."""
    d, v = attrs[..., 0], attrs[..., 1]
    at, up, down = zip(*FOLD)
    top, bottom = np.interp(d, at, up), -np.interp(d, at, down)
    colour = ramp(np.abs(v), [0.0, 0.012, 0.040], [(62, 58, 60), (42, 38, 40), (28, 26, 29)])
    colour = mix(colour, DEEP, 0.35 * (0.5 + 0.5 * np.sin((d + 0.8 * np.abs(v)) * 260)) * step(0.008, 0.016, np.abs(v)))
    colour = mix(colour, (88, 82, 82), 0.6 * step(0.0065, 0.002, np.minimum(top - v, v - bottom)))
    for a, b, radius in ((1.530, -0.021, 0.0105), (1.645, -0.017, 0.0095), (1.735, -0.012, 0.0115)):
        colour = mix(colour, CREAM, step(radius + 0.002, radius - 0.002, np.hypot((d - a) / 1.25, v - b)))
    return colour, (v <= top) & (v >= bottom)


def paint_eye(attrs):
    """A dark pupil under the lappet that hangs into it from above, in a dull bronze iris; the knob is black with fine cream dots."""
    a, b = attrs[..., 0] / EYE_REACH[0], attrs[..., 1] / EYE_REACH[0]    # the iris fills the circle of radius 1
    r = np.hypot(a, b)
    colour = ramp(r, [0.95, 1.4, 1.9, 2.8], [(44, 40, 42), (88, 83, 86), (62, 57, 60), (36, 33, 35)])
    for angle, way in ((38, 1.62), (108, 1.70), (158, 1.60), (232, 1.66), (312, 1.60)):    # above the shoulder, or they would run down the knob
        colour = mix(colour, CREAM, step(1.15, 0.75, np.hypot((r - way) / 0.17, ((np.degrees(np.arctan2(b, a)) - angle + 180) % 360 - 180) / 13)))
    colour = np.where((r < 1.08)[..., None], (24, 21, 22), colour)
    colour = np.where((r < 0.90)[..., None], (146, 122, 84), colour)
    colour = np.where((np.hypot(a / 1.15, b + 0.04) < 0.58)[..., None], (12, 11, 14), colour)
    colour = np.where((np.hypot(a / 0.9, b - 0.50) < 0.26)[..., None], (122, 101, 70), colour)
    colour = np.where(((b > 0.62) & (r < 1.08))[..., None], (56, 51, 53), colour)
    return np.where((np.maximum(np.abs(a + 0.34), np.abs(b - 0.14)) < 0.13)[..., None], (214, 220, 222), colour)


def paint_spiracle(attrs):
    """A black hole, in it the greyer valve, in a lip that catches a little light and carries cream dots."""
    a, b = attrs[..., 0], attrs[..., 1]
    r = np.hypot(a, b)
    colour = ramp(r, [0.0, 0.40, 0.48, 0.58, 0.70, 0.85, 1.0], [(8, 7, 9), (10, 9, 11), (30, 27, 29), (96, 91, 94), (84, 79, 82), (54, 50, 52), (36, 33, 35)])
    colour = mix(colour, (66, 60, 62), 0.8 * step(1.0, 0.7, np.hypot((a - 0.18) / 0.16, (b - 0.08) / 0.13)))
    for angle in (40, 85, 135, 200, 275, 330):
        at = 0.76 * np.cos(np.radians(angle)), 0.76 * np.sin(np.radians(angle))
        colour = mix(colour, CREAM, step(0.125, 0.075, np.hypot(a - at[0], b - at[1])))
    return colour


def paint_pelvic(attrs, under):
    x, d = attrs[..., 0], attrs[..., 1]
    edge, where = paintkit.polyline_distance(x, d, [p[:2] for p in PELVIC[1]] + [PELVIC[0][3][:2]])
    ray = 0.5 + 0.5 * np.sin(np.arctan2(x - 0.04, d - 0.85) * 40)
    if under:
        colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (196, 187, 180), 0.4 * ray)
        return mix(colour, FRINGE, 0.9 * step(0.050, 0.018, edge))
    colour = mix(np.broadcast_to(np.array((58, 53, 55), float), (*x.shape, 3)), DEEP, 0.45 * ray)
    colour = mix(colour, DEEP, 0.55 * step(1.075, 1.03, d))   # shadow of the disc above
    colour = mix(colour, (82, 77, 80), 0.5 * step(0.010, 0.003, edge))
    return paint_blotches(colour, x, d, [(0.110, 1.082, 0.0135, 1.3, 60, 0.0), (0.144, 1.098, 0.0070, 1, 0, 0.0), (0.090, 1.040, 0.0070, 1, 0, 0.0)])


def paint_sting(attrs):
    """A pointed blade, its edge saw-toothed by the alpha of the texture."""
    s, v = attrs[..., 0], attrs[..., 1]
    tooth = (s * 48 / 4) % 1.0
    edge = np.interp(s, [0, 0.10, 0.6, 1.0], [0.75, 1.0, 0.82, 0.22]) - 0.20 * tooth * (s > 0.10)
    return ramp(v, [0.0, 0.4, 1.0], [(198, 186, 160), (164, 150, 126), (112, 100, 84)]), v <= edge


def paint_crest(attrs):
    """Curved thorns: broad at the foot, the point swept back."""
    d, v = attrs[..., 0], 1 - attrs[..., 1]     # v: 0 at the foot, 1 at the points
    cell = (d - CREST[0][1][0]) / THORN
    s, index = cell - np.floor(cell), np.floor(cell)
    height = np.interp(d, [0.96, 1.07, 1.25, 1.345], [0.60, 1.0, 0.95, 0.65]) * (0.84 + 0.16 * (index % 2))
    t = np.clip((v - 0.16) / (height - 0.16), 0, 1.01)
    front, back = 0.04 + 0.66 * t ** 1.4, 0.78 + 0.20 * t
    inside = (v < 0.18) | (t <= 1.0) & (s >= front) & (s <= back)
    return ramp(v, [0.0, 0.25, 0.6, 1.0], [(58, 53, 55), (84, 78, 78), (132, 124, 116), (190, 180, 160)]), inside


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    plans = {
        "top": lambda xs, ys: paint_top((xs - LAYOUT["top"][0]) / (W * DENSITY) - 0.5, (ys - LAYOUT["top"][1]) / (W * DENSITY)),
        "under": lambda xs, ys: paint_under(np.maximum(0, (xs - LAYOUT["under"][0]) / (W * UNDER_DENSITY)), (ys - LAYOUT["under"][1]) / (W * UNDER_DENSITY)),
    }
    for name, painter in plans.items():
        mask = paintkit.coverage([face for face in faces if face.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = painter(xs[mask], ys[mask])
        alpha |= mask
    painters = {"tail": paint_tail, "eye": paint_eye, "spiracle": paint_spiracle, "pelvic_top": lambda a: paint_pelvic(a, False), "pelvic_under": lambda a: paint_pelvic(a, True)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for name, painter in (("sting", paint_sting), ("crest", paint_crest), ("fold", paint_fold)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        blade, inside = painter(attrs)
        colour[mask], alpha[mask] = blade[mask], inside[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations

def hinge_point(p, side=1):
    """The points B and R in space, on half the thickness of the disc."""
    return place(p, (top_y(p) + under_y(p)) / 2, side)


def turn(axis, angle):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def degrees(matrix):
    """The rotation as Bedrock writes it, for bones turned in the order Z, Y, X with X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def wing_pose(lift):
    """Rotations of the six pieces of the right wing that raise R1, R2, R3 and R4 by `lift` units."""
    world, moved = {}, {}
    for key, start, end, rim, height in (("1", F, B1, R1, lift[0]), ("2", B1, B2, R2, lift[1]), ("3", B2, B3, R3, lift[2])):
        base, axis, arm = hinge_point(end), hinge_point(start) - hinge_point(end), hinge_point(rim) - hinge_point(end)
        still = unit(axis) * (unit(axis) @ arm)
        level, across = (arm - still)[1], np.cross(unit(axis), arm)[1]  # its height is still + level * cos + across * sin of the angle
        crest = np.arctan2(across, level)
        angle = crest - np.sign(crest) * np.arccos(np.clip((level + height) / np.hypot(level, across), -1, 1))
        world[key] = turn(axis, angle)
        moved[rim] = base + world[key] @ arm
    moved[R4] = hinge_point(R4) + (0, lift[3], 0)
    for key, pivot, a, b in (("1_tip", B1, R1, R2), ("2_tip", B2, R2, R3), ("3_tip", B3, R3, R4)):
        # the rotation that brings both corners on the rim nearest to where the neighbours have them
        rest = np.array([hinge_point(r) - hinge_point(pivot) for r in (a, b)])
        aim = np.array([moved[r] - hinge_point(pivot) for r in (a, b)])
        u, _, vt = np.linalg.svd(aim.T @ rest)
        world[key] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    return {key: degrees(world[key[0]].T @ matrix if key.endswith("tip") else matrix) for key, matrix in world.items()}


def wave(clip, lift):
    """Moves both wings alike; `lift(phase)` gives the heights of R1 to R4 in units above their rest."""
    poses = {}
    for key, _ in PIECES:
        for name, mirror in (("right", (1, 1, 1)), ("left", (1, -1, -1))):
            def rotation(phase, key=key, mirror=mirror):
                if phase not in poses:
                    poses[phase] = wing_pose(lift(phase))
                return poses[phase][key] * mirror
            clip.rotate(f"wing_{name}_{key}", rotation)


def travelling(phase, amplitudes, lag, mean=0.0):
    return [a * (mean + animkit.sine(phase, 1, lag * i)) for i, a in enumerate(amplitudes)]


def animations():
    clips = {}

    # At rest on the ground: the back rises a little with each breath, the rim stays down and ripples.
    idle = animkit.Clip(3.6, 36)
    breath = lambda phase: 0.022 * (1 - np.cos(2 * np.pi * phase))
    idle.track("body", "position", lambda phase: (0, breath(phase), 0))
    wave(idle, lambda phase: [-breath(phase) + a * (1 + animkit.sine(phase, 1, 90 * i)) for i, a in enumerate((0.012, 0.035, 0.040, 0.020))])
    for index, amplitude in enumerate((0.4, 0.7, 1.2, 2.0, 3.0)):
        idle.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (0, a * animkit.sine(phase, 1, 50 * i), 0))
    clips["idle"] = idle

    # Swimming, one wave a second; the tail trails behind.
    swim = animkit.Clip(1.0, 32)
    wave(swim, lambda phase: travelling(phase, (0.36, 0.72, 0.62, 0.20), 78, 0.12))
    swim.track("body", "position", lambda phase: (0, 0.045 * animkit.sine(phase, 1, 230), 0))
    swim.rotate("body", lambda phase: (0.8 * animkit.sine(phase, 1, 150), 0, 0))
    for index, amplitude in enumerate((1.2, 1.4, 1.8, 2.2, 2.6)):
        swim.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (a * animkit.sine(phase, 1, 200 + 45 * i), 0, 0))
    for name in ("left", "right"):
        swim.rotate(f"pelvic_{name}", lambda phase: (-2 + 2 * animkit.sine(phase, 1, 250), 0, 0))
    clips["swim"] = swim

    # Fleeing: nearly three waves a second, higher ones.
    dart = animkit.Clip(0.36, 24)
    wave(dart, lambda phase: travelling(phase, (0.42, 0.82, 0.70, 0.22), 78, 0.12))
    dart.track("body", "position", lambda phase: (0, 0.07 * animkit.sine(phase, 1, 230), 0))
    dart.rotate("body", lambda phase: (1.6 * animkit.sine(phase, 1, 150), 0, 0))
    for index, amplitude in enumerate((2.2, 2.2, 2.8, 3.4, 4.0)):
        dart.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (a * animkit.sine(phase, 1, 200 + 45 * i), 0, 0))
    for name in ("left", "right"):
        dart.hold(f"pelvic_{name}", "rotation", (-2, 0, 0))
    clips["dart"] = dart

    # On land it lies on its belly, slaps the rim on the ground and strikes with the tail over its back.
    flop = animkit.Clip(1.6, 40)
    slap = lambda phase, lag: max(0.0, animkit.sine(phase, 3, lag)) ** 0.8 * (1.0 - 0.45 * (0.5 - 0.5 * np.cos(2 * np.pi * phase)))
    wave(flop, lambda phase: [a * slap(phase, 35 * i) for i, a in enumerate((0.42, 0.95, 0.80, 0.18))])
    flop.track("body", "position", lambda phase: (0, 0.10 * slap(phase, 40), 0))
    strike = lambda phase, lag: 0.5 - 0.5 * np.cos(2 * np.pi * phase - np.radians(lag))
    for index, (low, high, sideways) in enumerate(((8, 20, 7), (12, 26, 6), (18, 34, 8), (16, 30, 10), (12, 24, 12))):
        flop.rotate(f"tail_{index + 1}", lambda phase, a=low, b=high, c=sideways, i=index: (a + (b - a) * strike(phase, 25 * i), c * animkit.sine(phase, 2, 40 * i), 0))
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
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", ray.json(bounds=(1.2, 0.6, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(ray) if args.layout else paint(ray)))
