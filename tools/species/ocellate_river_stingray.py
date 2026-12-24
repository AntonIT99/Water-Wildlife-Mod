"""Builds the ocellate river stingray (Potamotrygon motoro): model, texture and animations.

    python tools/species/ocellate_river_stingray.py [--layout]

A ray whose disc is a plan, seen from above: every place is (x, d), its distance from the midline and from the tip of the snout,
both as shares of the width W of the disc. `top_at` says how high the back stands there. Real: 16 units to the metre, W = 40 cm.

A mesh moves rigidly with its bone, so each wing is cut into six triangles between the points B on the edge of the body and the
points R on the rim, like a folded paper fan. Pieces 1, 2 and 3 hinge on the body, the tips fill the wedges between them, and
tongues that reach from one piece into the next cover the small gaps of a bend (`wing_pose`). An animation is the height of R1 to R4.

Outline, eyes and tail are measured from a photo taken straight from above with a ruler in it, as the mean of both sides.
Its tail has lost the thin end, which is added here: 1.67 W are measured, 1.74 W modelled.
"""
import argparse
from functools import lru_cache

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "ocellate_river_stingray"
WIDTH, HEIGHT = 512, 512
W = 6.4              # width of the disc
SNOUT = -0.70        # z of the snout, as a share of W
DENSITY = 50         # texels per unit of the back
UNDER_DENSITY = 46   # and of the white side, of which only one half is painted
EYE_DENSITY = 62

# ---------------------------------------------------------------------------------------------
# The disc from above, measured from a photo taken straight from above.

F, R1, R2, R3, R4 = (0.150, 0.016), (0.352, 0.140), (0.500, 0.530), (0.392, 0.905), (0.090, 1.072)
B1, B2, B3 = (0.170, 0.300), (0.170, 0.660), (0.072, 0.945)
NOSE = (0.070, 0.003)
RIM = {  # what lies on the rim between those points
    "F-R1": [F, (0.260, 0.070), R1],
    "R1-R2": [R1, (0.432, 0.247), (0.482, 0.385), R2],
    "R2-R3": [R2, (0.492, 0.660), (0.455, 0.793), R3],
    "R3-R4": [R3, (0.300, 1.002), (0.185, 1.066), R4],
}
OUTLINE = [(0.0, 0.0), NOSE, *RIM["F-R1"], *RIM["R1-R2"][1:], *RIM["R2-R3"][1:], *RIM["R3-R4"][1:], B3]
EDGE_1 = [F, (0.160, 0.158), B1]                          # the edge of the body, along which the wings hinge
EDGE_2 = [B1, (0.170, 0.480), B2]
EDGE_3 = [B2, (0.121, 0.8025), B3]
BODY_END = (0.060, 0.975)
BODY_EDGE = [*EDGE_1, *EDGE_2[1:], *EDGE_3[1:], BODY_END]
ACROSS = (0.0, 0.40, 0.74, 1.0)    # lines of the back, as shares of the way from the midline to that edge

UNDER_Y, RIM_Y = 0.030, 0.050
RIDGE = [(0, 0.010), (0.05, 0.047), (0.12, 0.093), (0.20, 0.133), (0.27, 0.152), (0.36, 0.163), (0.46, 0.168), (0.58, 0.160), (0.70, 0.140), (0.82, 0.115), (0.92, 0.096), (1.0, 0.088)]
BUMP = [(0, 0.12), (0.05, 0.14), (0.12, 0.165), (0.27, 0.195), (0.60, 0.200), (0.75, 0.165), (0.90, 0.110), (1.0, 0.085)]   # half width of the thick body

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
TAIL = [(0.890, 0.040, 0.0260, 0.30), (0.975, 0.060, 0.0385, 0.33), (1.08, 0.059, 0.0400, 0.33), (1.22, 0.048, 0.0320, 0.30), (1.35, 0.034, 0.0230, 0.26),
        (1.45, 0.0190, 0.0150, 0.21), (1.56, 0.0125, 0.0095, 0.16), (1.65, 0.0075, 0.0055, 0.115), (1.74, 0.0012, 0.0012, 0.075)]
TAIL_BONES = [("tail_1", 0, 3, 6), ("tail_2", 3, 4, 6), ("tail_3", 4, 6, 4), ("tail_4", 6, 7, 4), ("tail_5", 7, 8, 4)]  # first and last station, corners
TAIL_PIVOT = 0.965
FOLD = [(1.42, 0.0), (1.48, 0.0150), (1.56, 0.0160), (1.65, 0.0120), (1.72, 0.0)]    # d and depth of the skin fold below the tail
STING = (1.395, 0.205, 0.0105, -2)     # d of the root, length, half width, angle

# Rows of curved thorns, each a sheet whose teeth the texture cuts out: bone, places along it.
CREST = [("body", (0.800, 0.945)), ("tail_1", (0.940, 1.05, 1.225)), ("tail_2", (1.215, 1.385))]
CREST_HEIGHT, CREST_SUNK = 0.185, 0.025
THORN = 0.0281                        # from one thorn to the next, share of W: 9 texels

PELVIC = [[(0.048, 0.905, 0.12), (0.056, 0.985, 0.12), (0.060, 1.055, 0.10), (0.078, 1.110, 0.05)],      # along the tail
          [(0.100, 0.930, 0.045), (0.150, 1.010, 0.045), (0.158, 1.070, 0.045), (0.128, 1.108, 0.045)]]     # outer edge

EYE = dict(at=(0.104, 0.236), look=(0.84, 0.50, -0.20), radius=0.150, rise=0.225)
EYE_REACH = (0.150, 0.26, 0.39)     # of its rings on the texture, in units
SPIRACLE = (0.123, 0.291)
SPIRACLE_SIZE = (0.175, 0.225)       # half width and half length, units

LAYOUT = {"top": (2, 2), "under": (328, 2), "tail": (2, 354), "fold": (2, 414), "crest": (2, 428), "pelvic_top": (440, 328), "pelvic_under": (440, 402), "eye": (328, 328), "spiracle": (382, 328), "sting": (280, 414)}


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
    return RIM_Y + W * 0.074 * (1 - (1 - np.clip(distance / 0.30, 0, 1)) ** 1.5)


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
        rows = [[(0.0, 0.10), F], [(0.0, 0.300), (0.090, 0.300), B1], [(0.0, 0.480), (0.090, 0.480), (0.170, 0.480)], [(0.0, 0.660), (0.090, 0.660), B2], [(0.0, 0.945), B3], [(0.0, 0.975), BODY_END]]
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
    """The breathing hole behind the eye: a raised lip round a dark floor. It opens outwards and back."""
    x0, d0 = SPIRACLE
    uv = polar("spiracle", 1.0, 24)
    count = 4 if far else 6
    angles = np.radians(np.arange(count) * 360 / count + 180 / count)
    rings = []
    for scale, reach in ((1.30, 1.0), (0.86, 0.72), (0.62, 0.52)):
        ring = []
        for a in angles:
            out, back = np.sin(a), np.cos(a)
            p = (x0 + SPIRACLE_SIZE[0] * scale * out / W, d0 + SPIRACLE_SIZE[1] * scale * back / W)
            lip = 0.105 - 0.05 * out - 0.035 * back
            ring.append((place(p, skin_height(*p) + {1.0: -0.02, 0.72: lip, 0.52: 0.015}[reach], side), uv(reach * back, reach * out), (reach * back, reach * out)))
        rings.append(ring)
    floor = [[rings[2][j] for j in (0, 1, 2, 3)]] + ([] if far else [[rings[2][j] for j in (0, 3, 4, 5)]])
    if far:
        rings = []
        floor = [[(p + (p - np.mean([q for q, _, _ in floor[0]], axis=0)) * 0.45, uv, a) for p, uv, a in floor[0]]]
    for ring, wide in zip(rings[1:], rings):
        floor += [[wide[j], wide[(j + 1) % count], ring[(j + 1) % count], ring[j]] for j in range(count)]
    for face in floor:
        add(mesh, [p for p, _, _ in face], [t for _, t, _ in face], (0, 1, 0), island="spiracle", attrs=[a for _, _, a in face], mirrored=far or side < 0)


def add_crest(model):
    """A row of thorns on the midline, and on the tail one more to each side, leaning outwards."""
    start = CREST[0][1][0]
    for bone, stops in CREST:
        mesh = model.mesh(bone)
        for a, b in zip(stops, stops[1:]):
            uvs = [(LAYOUT["crest"][0] + (d - start) * W * DENSITY, LAYOUT["crest"][1] + 1 + v * 10) for d, v in ((a, 1), (b, 1), (b, 0), (a, 0))]
            attrs = [(d, v) for d, v in ((a, 1), (b, 1), (b, 0), (a, 0))]
            for lean in ((0,) if bone == "body" else (0, 52, -52)):
                sine, cosine = np.sin(np.radians(lean)), np.cos(np.radians(lean))
                points = []
                for d, v in ((a, 1), (b, 1), (b, 0), (a, 0)):
                    size = -CREST_SUNK if v else (CREST_HEIGHT - CREST_SUNK) * (1.0 if lean == 0 else 0.72)
                    if bone == "body":
                        foot = place((0, d), skin_height(0, d))
                    else:
                        wide, high, middle = tail_at(d)
                        foot = place((0, d), middle) + (wide * sine, high * cosine, 0)
                    points.append(foot + size * np.array([sine, cosine, 0]))
                mesh.add(points, uvs, outward=(1, 0, 0) if lean == 0 else (0, 1, 0), island="crest", attrs=attrs, mirrored=lean != 0)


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
    return LAYOUT["tail"][0] + (d - TAIL[0][0]) * W * DENSITY, LAYOUT["tail"][1] + 1 + way * DENSITY


def add_tail(model, far=False):
    for name, first, last, corners in TAIL_BONES:
        mesh = model.far.setdefault(name, Mesh()) if far else model.mesh(name)
        corners = 4 if far else corners
        stations = [TAIL[first][0], TAIL[last][0]] if far else [s[0] for s in TAIL[first:last + 1]]
        rings = [(d, *tail_ring(d, corners)) for d in stations]
        if not far and first:  # a sleeve inside the piece before, which fills the gap when the joint bends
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
    # the skin fold: one sheet below, cut at the joints
    depth = lambda d: float(np.interp(d, *zip(*FOLD)))
    for name, stops in (("tail_3", (1.42, 1.48, 1.565)), ("tail_4", (1.555, 1.655)), ("tail_5", (1.645, 1.72))):
        mesh = model.far[name] if far else model.mesh(name)
        if far:
            stops = (stops[0], stops[-1])
        for a, b in zip(stops, stops[1:]):
            spots = [(a, 0), (b, 0), (b, 1), (a, 1)]
            points = [place((0, d), tail_at(d)[2] - tail_at(d)[1] + 0.012 - v * depth(d) * W) for d, v in spots]
            uvs = [(LAYOUT["fold"][0] + (d - 1.42) * W * DENSITY, LAYOUT["fold"][1] + 1 + v * 7) for d, v in spots]
            add(mesh, points, uvs, (1, 0, 0), island="fold", attrs=[(d, v) for d, v in spots], mirrored=far)
    if far:
        return
    d, length, half, angle = STING
    way = np.array([0, np.sin(np.radians(angle)), np.cos(np.radians(angle))]) * length * W
    root = place((0, d), tail_at(d)[2] + tail_at(d)[1] - 0.005)
    for side in (1, -1):
        out = np.array([side * half * W, -0.030, 0])
        u, v = LAYOUT["sting"]
        points = [root, root + way, root + way + out * 0.55, root + out]
        add(model.mesh("tail_3"), points, [(u, v), (u + 66, v), (u + 66, v + 6), (u, v + 6)], (side, 1, 0), island="sting", attrs=[(0, 0), (1, 0), (1, 1), (0, 1)], mirrored=side < 0)


def add_pelvic(mesh, side, far=False):
    inner, outer = PELVIC
    at = (0, 1, 3) if far else range(4)
    for name, up, density in (("pelvic_top", 1, DENSITY), ("pelvic_under", -1, UNDER_DENSITY)):
        spot = lambda p: (LAYOUT[name][0] + 1 + (p[0] - 0.045) * W * density, LAYOUT[name][1] + 1 + (p[1] - 0.900) * W * density)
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
        model.bone(f"pelvic_{name}", "body", place((0.060, 0.93), 0.12, side))
    parent = "body"
    for name, first, *_ in TAIL_BONES:
        d = TAIL[first][0] if first else TAIL_PIVOT
        model.bone(name, parent, place((0, d), tail_at(d)[2]))
        parent = name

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
    coarse = {"1": [(F, F), (B1, R1)], "1_tip": [(B1, r) for r in RIM["R1-R2"]], "2": [(B1, R2), (B2, R2)],
              "2_tip": [(B2, r) for r in RIM["R2-R3"]], "3": [(B2, R3), (B3, R3)], "3_tip": [(B3, r) for r in RIM["R3-R4"][::3] + []]}
    coarse["3_tip"] = [(B3, r) for r in (R3, RIM["R3-R4"][2], R4)]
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

BROWN, OLIVE, DEEP, PALE = (124, 104, 76), (115, 101, 68), (70, 58, 44), (156, 136, 98)
CENTRE, CORE, RING, CREAM = (222, 154, 82), (240, 196, 128), (44, 36, 33), (222, 186, 122)
TAIL_ROOT = (108, 91, 64)
WHITE, FRINGE = (234, 228, 218), (122, 108, 94)

# Eyespots inside the rows along the rim: x (either side of the midline), d, radius of the dark ring. The sides balance but do not mirror.
INNER_SPOTS = [(0.012, 0.372, 0.028), (-0.084, 0.425, 0.034), (0.096, 0.452, 0.035), (-0.004, 0.512, 0.035), (-0.112, 0.566, 0.037), (0.090, 0.592, 0.037),
               (-0.020, 0.652, 0.036), (0.112, 0.728, 0.035), (-0.098, 0.712, 0.036), (0.014, 0.778, 0.031), (-0.066, 0.842, 0.028), (0.070, 0.862, 0.026), (-0.004, 0.896, 0.021)]
# Small ones round eyes and spiracles, mostly without a ring: these are mirrored with small shifts.
HEAD_SPOTS = [(0.056, 0.272, 0.013), (0.050, 0.222, 0.012), (0.074, 0.180, 0.014), (0.158, 0.250, 0.014), (0.166, 0.306, 0.016), (0.112, 0.352, 0.017), (0.140, 0.190, 0.016)]
ROWS = [(0.020, 0.0080, 0.031), (0.059, 0.019, 0.074), (0.126, 0.030, 0.106), (0.210, 0.037, 0.136), (0.300, 0.038, 0.150)]   # way from the rim, radius, spacing


def resampled(points, spacing):
    """Points at even steps along a line, about `spacing` apart, with a little disorder."""
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    count = max(2, round(way[-1] / spacing))
    at = (np.arange(count) + 0.5 + 0.30 * (paintkit.cell_random(np.arange(count), round(spacing * 1000), 5) - 0.5)) / count * way[-1]
    return np.stack([np.interp(at, way, points[:, i]) for i in (0, 1)], axis=1)


@lru_cache(maxsize=None)
def eyespots():
    """All spots of the back: x, d, radius. Rows follow the rim, the smallest and densest outermost; one with little room is smaller or left out."""
    spots = list(INNER_SPOTS)
    for i, (x, d, r) in enumerate(HEAD_SPOTS):
        spots += [(x, d, r), (-x - 0.006 * (i % 3 - 1), d + 0.007 * ((i + 1) % 3 - 1), r)]
    half = np.array(OUTLINE[:-1], float)
    line = np.concatenate([half[::-1], (half * (-1, 1))[1:]])
    dense = np.concatenate([np.linspace(a, b, 24, endpoint=False) for a, b in zip(line, line[1:])] + [line[-1:]])
    centre = np.array([0.0, 0.54])
    for row, (inset, radius, spacing) in enumerate(ROWS):
        # A smaller outline round the same centre, moved in until it is `inset` away from the rim.
        inwards = (centre - dense) / np.linalg.norm(centre - dense, axis=1, keepdims=True)
        track = dense.copy()
        for _ in range(12):
            track += inwards * (inset - rim_distance(track[:, 0], track[:, 1])[0])[:, None]
        for k, (x, d) in enumerate(resampled(track, spacing)):
            chance = paintkit.cell_random(k, row, 8)
            r = radius * (0.82 + 0.30 * chance)
            if abs(x) < 0.19 and 0.17 < d < 0.36 or abs(x) < 0.10 and d > 0.9:
                continue
            if row:
                x, d = x + 0.022 * (paintkit.cell_random(k, row, 2) - 0.5), d + 0.022 * (paintkit.cell_random(k, row, 3) - 0.5)
            room = min(np.hypot(x - a, d - b) - c for a, b, c in spots) - 0.006
            if room > 0.62 * radius:
                spots.append((float(x), float(d), float(min(r, room))))
    return spots


def paint_eyespots(colour, x, d, spots):
    """Three tones: a warm centre, lighter in its middle, in a dark ring that frays outwards into the ground."""
    colour = colour.copy()
    for a, b, radius in spots:
        near = np.hypot(x - a, d - b) < radius * 1.5
        if not near.any():
            continue
        r, skin = np.hypot(x - a, d - b)[near] / radius, colour[near]
        if radius < 0.0145:  # too small for a ring: a pale dot in a shade
            skin = mix(skin, DEEP, 0.75 * step(1.35, 0.95, r))
            colour[near] = mix(skin, CREAM if radius < 0.010 else CENTRE, step(0.86, 0.62, r))
            continue
        angle = np.arctan2(d - b, x - a)[near]
        fray = 0.045 * np.sin(angle * 7 + a * 90) + 0.045 * np.sin(angle * 4 + b * 70)
        skin = mix(skin, DEEP, 0.60 * step(1.34, 0.98, r + fray))
        skin = mix(skin, RING, 0.95 * step(1.06, 0.84, r + fray))
        skin = mix(skin, CENTRE, step(0.66, 0.55, r))
        colour[near] = mix(skin, CORE, 0.85 * step(0.42, 0.20, r))
    return colour


def paint_top(x, d):
    """Olive-brown with eyespots. The game's light leaves everything that faces up equally bright, so the dome is painted: its
    flanks are darker, its crest lighter."""
    distance, where = rim_distance(x, d)
    broad, middle, fine = noise(x * 11 + 7, d * 11, 3), noise(x * 40 + 9, d * 40, 5), noise(x * 110 + 3, d * 110, 7)
    colour = mix(np.broadcast_to(np.array(BROWN, float), (*x.shape, 3)), OLIVE, step(0.30, 0.75, broad))
    colour = mix(colour, DEEP, 0.34 * step(0.12, 0.0, distance) ** 1.2)
    reach = 0.016  # wide, for soft transitions
    slope = np.hypot(top_at(np.abs(x) + reach, d) - top_at(np.abs(np.abs(x) - reach), d), top_at(x, d + reach) - top_at(x, d - reach)) / (2 * reach * W)
    colour = colour * (1.10 - 0.34 * np.clip(slope / 0.80, 0, 1))[..., None]
    colour = mix(colour, PALE, 0.34 * step(0.105, 0.165, top_at(x, d) / W))
    # The muscles of the wings stand out against the trunk, with a shallow furrow between them.
    furrow = np.abs(np.abs(x) - np.interp(d, [0.36, 0.62, 0.95], [0.185, 0.160, 0.075]))
    colour = mix(colour, DEEP, 0.18 * step(0.030, 0.0, furrow) * step(0.36, 0.46, d) * step(1.0, 0.9, d))
    # The rough skin of fine denticles, softly.
    colour = mix(colour, PALE, 0.15 * step(0.58, 0.82, fine) * step(0.02, 0.08, distance))
    colour = mix(colour, DEEP, 0.16 * step(0.62, 0.86, middle) + 0.10 * step(0.36, 0.18, fine))
    # Fine rays of cartilage at the rim.
    ray = 0.5 + 0.5 * np.sin(where * (len(OUTLINE) - 1) * 2 * np.pi * 6)
    colour = mix(colour, DEEP, 0.28 * ray * step(0.085, 0.030, distance))
    ax = np.abs(x)
    colour = mix(colour, DEEP, 0.55 * step(1.0, 0.55, np.hypot((ax - 0.118) / 0.062, (d - 0.268) / 0.082)))
    colour = mix(colour, TAIL_ROOT, step(0.90, 0.96, d) * step(0.070, 0.055, ax))
    colour = mix(colour, (60, 50, 42), 0.55 * step(0.014, 0.006, distance) * step(1.06, 1.0, d + ax * 0.2))
    return paint_eyespots(colour, x, d, eyespots())


def paint_under(x, d):
    """White, dusky towards the rim. Nostrils with the flap of skin between them, a small mouth, five pairs of gill slits."""
    distance = paintkit.polyline_distance(x, d, OUTLINE[:-1])[0]     # the edge at the notch of the tail stays white
    round_about = np.arctan2(x, d - 0.54)
    wavy = 0.060 + 0.034 * noise(round_about * 5, round_about * 0, 11) + 0.022 * step(0.3, 0.9, d)
    blotch = noise(x * 26, d * 26, 17)
    colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (214, 202, 188), 0.6 * noise(x * 12, d * 12, 13))
    colour = mix(colour, (190, 174, 156), 0.55 * step(0.17, 0.06, distance))
    colour = mix(colour, FRINGE, 0.85 * step(wavy, wavy * 0.45, distance + 0.022 * (blotch - 0.5)))
    colour = mix(colour, (82, 70, 60), 0.7 * step(0.013, 0.005, distance))
    # rounded belly: a soft shadow along the edge of the trunk
    colour = mix(colour, (196, 182, 168), 0.5 * step(0.026, 0.0, np.abs(x - np.interp(d, [0.10, 0.30, 0.62, 0.95], [0.12, 0.172, 0.158, 0.062]))) * step(0.08, 0.16, d))
    flap = np.maximum(np.abs(x) - 0.036, np.abs(d - 0.172) - 0.014)
    colour = mix(colour, (222, 206, 192), 0.8 * step(0.003, -0.003, flap))
    colour = mix(colour, (160, 134, 118), 0.8 * (np.abs(d - 0.187) < 0.0030) * (x < 0.036))
    nostril = np.hypot((x - 0.044) / 0.011, (d - 0.162 - (x - 0.044) * 0.7) / 0.0085)
    colour = mix(colour, (84, 62, 54), step(1.25, 0.85, nostril))
    mouth, _ = paintkit.polyline_distance(x, d, [(0.0, 0.200), (0.016, 0.198), (0.034, 0.203), (0.042, 0.211)])
    colour = mix(colour, (206, 170, 152), 0.8 * step(0.015, 0.007, mouth))
    colour = mix(colour, (70, 44, 42), step(0.0070, 0.0042, mouth))
    for i in range(5):
        cx, cd = 0.128 - 0.0100 * i, 0.292 + 0.030 * i
        slit, _ = paintkit.polyline_distance(x, d, [(cx - 0.015, cd - 0.003), (cx, cd + 0.002), (cx + 0.015, cd - 0.004)])
        colour = mix(colour, (200, 178, 164), 0.8 * step(0.011, 0.006, slit))
        colour = mix(colour, (138, 108, 98), step(0.0048, 0.0028, slit))
    vent = np.hypot(x / 0.009, (d - 0.905) / 0.022)
    return mix(colour, (168, 138, 124), 0.8 * step(1.2, 0.7, vent))


def paint_tail(attrs):
    """Brown at its root and full of pale flecks, darker behind with pale bands; a row of large cream spots along the side."""
    d, girth = attrs[..., 0], attrs[..., 1]
    colour = ramp(d, [0.92, 1.05, 1.22, 1.38, 1.50, 1.74], [TAIL_ROOT, (96, 80, 57), (78, 64, 48), (58, 48, 40), (46, 39, 36), (38, 33, 32)])
    colour = colour * ramp(girth, [0.0, 0.25, 0.55, 1.0], [[1.12], [1.02], [0.88], [0.88]])
    fleck = noise(d * 78, girth * 15, 21)
    colour = mix(colour, (188, 158, 106), 0.62 * step(0.56, 0.72, fleck) * step(0.98, 1.10, d) * step(1.46, 1.36, d) * step(0.50, 0.44, girth))
    belly = ramp(d, [0.92, 1.15, 1.32, 1.46], [WHITE, (206, 192, 172), (112, 96, 80), (48, 42, 39)])
    colour = mix(colour, belly, step(0.66, 0.76, girth))
    cell = (d - 1.00) / 0.046
    size = np.interp(d, [1.0, 1.2, 1.5], [0.0125, 0.0120, 0.0080])
    girthwise = (girth - 0.50) * np.interp(d, [1.0, 1.22, 1.45, 1.65], [0.165, 0.128, 0.052, 0.020])
    spot = np.hypot((cell - np.floor(cell) - 0.5) * 0.046, girthwise) / size
    along = step(0.97, 1.0, d) * step(1.50, 1.44, d)
    colour = mix(colour, (50, 41, 35), 0.7 * step(1.25, 1.0, spot) * along)
    colour = mix(colour, CREAM, step(0.90, 0.68, spot) * along)
    band = (d - 1.485) / 0.047
    return mix(colour, (192, 164, 116), 0.8 * (np.abs(band - np.floor(band) - 0.5) < 0.17) * step(1.47, 1.49, d) * step(0.75, 0.65, girth))


def paint_eye(attrs):
    """A dark pupil under the lappet that hangs into it from above, in a golden iris, surrounded by the spotted skin of the knob."""
    a, b = attrs[..., 0] / EYE_REACH[0], attrs[..., 1] / EYE_REACH[0]    # the iris fills the circle of radius 1
    r = np.hypot(a, b)
    colour = ramp(r, [0.95, 1.4, 1.9, 2.6], [(74, 61, 44), (124, 105, 72), (106, 90, 60), (74, 61, 45)])
    dots = noise(a * 2.6 + 3, b * 2.6, 31)
    colour = mix(colour, CREAM, 0.55 * step(0.64, 0.76, dots) * step(1.2, 1.35, r) * step(1.75, 1.6, r))
    colour = np.where((r < 1.05)[..., None], (50, 40, 30), colour)
    colour = np.where((r < 0.88)[..., None], (196, 156, 84), colour)
    colour = np.where((np.hypot(a / 1.15, b + 0.04) < 0.56)[..., None], (16, 15, 18), colour)
    colour = np.where((np.hypot(a / 0.9, b - 0.50) < 0.26)[..., None], (178, 140, 76), colour)
    colour = np.where(((b > 0.62) & (r < 1.05))[..., None], (92, 76, 52), colour)
    return np.where((np.maximum(np.abs(a + 0.34), np.abs(b - 0.14)) < 0.115)[..., None], (214, 220, 222), colour)


def paint_spiracle(attrs):
    """A dark hole, in it the paler valve; cream spots on its lip."""
    a, b = attrs[..., 0], attrs[..., 1]
    r = np.hypot(a, b)
    colour = ramp(r, [0.0, 0.50, 0.60, 0.68, 0.74, 0.86, 1.0], [(18, 15, 15), (22, 18, 18), (42, 34, 29), (108, 91, 62), (128, 109, 74), (100, 85, 58), (76, 63, 47)])
    colour = mix(colour, (112, 92, 62), 0.8 * step(1.0, 0.7, np.hypot((a - 0.24) / 0.20, (b - 0.10) / 0.16)))
    for angle in (35, 95, 160, 250, 320):
        at = 0.78 * np.cos(np.radians(angle)), 0.78 * np.sin(np.radians(angle))
        colour = mix(colour, CREAM, step(0.125, 0.085, np.hypot(a - at[0], b - at[1])))
    return colour


def paint_pelvic(attrs, under):
    x, d = attrs[..., 0], attrs[..., 1]
    edge, where = paintkit.polyline_distance(x, d, [p[:2] for p in PELVIC[1]] + [PELVIC[0][3][:2]])
    ray = 0.5 + 0.5 * np.sin(np.arctan2(x - 0.04, d - 0.86) * 40)
    if under:
        colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (204, 190, 174), 0.4 * ray)
        return mix(colour, FRINGE, 0.7 * step(0.022, 0.006, edge))
    colour = mix(np.broadcast_to(np.array((102, 85, 60), float), (*x.shape, 3)), DEEP, 0.30 * ray)
    colour = mix(colour, (60, 50, 40), 0.55 * step(1.075, 1.03, d))   # shadow of the disc above
    colour = mix(colour, (66, 55, 44), 0.6 * step(0.010, 0.003, edge))
    return paint_eyespots(colour, x, d, [(0.088, 1.000, 0.012), (0.076, 1.062, 0.012), (0.106, 1.090, 0.011), (0.137, 1.078, 0.011), (0.122, 1.045, 0.012)])


def paint_sting(attrs):
    """A pointed blade, its edge saw-toothed by the alpha of the texture."""
    s, v = attrs[..., 0], attrs[..., 1]
    tooth = (s * 66 / 5) % 1.0
    edge = np.interp(s, [0, 0.10, 0.6, 1.0], [0.75, 1.0, 0.82, 0.18]) - 0.20 * tooth * (s > 0.10)
    return ramp(v, [0.0, 0.4, 1.0], [(210, 196, 164), (184, 166, 132), (134, 114, 88)]), v <= edge


def paint_crest(attrs):
    """Curved thorns: broad at the foot, the point swept back."""
    d, v = attrs[..., 0], 1 - attrs[..., 1]     # v: 0 at the foot, 1 at the points
    cell = (d - CREST[0][1][0]) / THORN
    s, index = cell - np.floor(cell), np.floor(cell)
    height = np.interp(d, [0.80, 0.93, 1.05, 1.30, 1.385], [0.55, 0.80, 1.0, 0.95, 0.65]) * (0.86 + 0.14 * (index % 2))
    t = np.clip((v - 0.12) / (height - 0.12), 0, 1.01)
    front, back = 0.06 + 0.72 * t ** 1.5, 0.74 + 0.20 * t
    inside = (v < 0.14) | (t <= 1.0) & (s >= front) & (s <= back)
    return ramp(v, [0.0, 0.25, 0.6, 1.0], [(104, 87, 64), (138, 117, 84), (198, 174, 130), (240, 222, 182)]), inside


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
    painters = {"tail": paint_tail, "eye": paint_eye, "spiracle": paint_spiracle, "pelvic_top": lambda a: paint_pelvic(a, False), "pelvic_under": lambda a: paint_pelvic(a, True),
                "fold": lambda a: mix(ramp(a[..., 1], [0, 0.5, 1], [(62, 52, 42), (44, 38, 34), (34, 30, 30)]), CREAM, 0.6 * step(0.66, 0.80, noise(a[..., 0] * 44, a[..., 1] * 1.2, 23)))}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for name, painter in (("sting", paint_sting), ("crest", paint_crest)):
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

    # Swimming, a little over one wave a second; the tail trails behind.
    swim = animkit.Clip(0.9, 32)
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
