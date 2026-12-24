"""Builds the giant freshwater stingray (Urogymnus polylepis): model, texture and animations.

    python tools/species/giant_freshwater_stingray.py [--layout]

A huge thin oval disc, a little longer than wide, that ends in front in a small pointed knob; tiny eyes, large spiracles and a
long round whip of a tail without folds. The disc is a plan seen from above: every place is (x, d), its distance from the midline
and from the tip of the snout. All lengths here are shares of the width W of the disc, heights too; only `place` turns them into
units. Real: 16 units to the metre, W = 150 cm. The outline is measured from a photo taken straight from above.

How the wings can wave without tearing: a mesh moves rigidly with its bone, so each wing is cut into six triangles between
the points B on the edge of the body and the points R on the rim, like a folded paper fan:

        F ---- R1 ------- R2 ------ R3 ---- R4        rim, front to back
         \\ 1  /  \\ 1_tip / \\ 2_tip / \\ 3_tip/
          \\  /    \\     / 2\\      /3 \\    /           wing_right_1, wing_right_1_tip, ...
           B1 ----- (B1) -- B2 ---- (B2) - B3         edge of the body, which stays still

Three points always lie in one plane. So whatever heights the points R take, each triangle can be turned to meet its neighbours:
1, 2 and 3 hinge on the body, the tips fill the wedges between them (`wing_pose`). Only the small shortening in plan of a tilted
triangle is left over, and tongues that reach from one piece into the next cover it. An animation is just the height of R1 to R4.
"""
import argparse
from functools import lru_cache

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "giant_freshwater_stingray"
WIDTH, HEIGHT = 512, 512
W = 24.0             # units
SNOUT = -0.70        # z of the snout
TEXELS = 336         # per width of the disc; of the white side only one half is painted
EYE_DENSITY = 24     # texels per unit
SPIRACLE_TEXELS = 22

# ---------------------------------------------------------------------------------------------
# The disc from above.

TIP = [(0.0, 0.0), (0.019, 0.018), (0.040, 0.043)]        # the knob of the snout, set off by a hollow curve
F, R1, R2, R3, R4 = (0.092, 0.064), (0.366, 0.168), (0.500, 0.500), (0.394, 0.888), (0.098, 1.058)
B1, B2, B3 = (0.170, 0.310), (0.166, 0.650), (0.068, 0.925)
RIM = {  # what lies on the rim between those points
    "F-R1": [F, (0.205, 0.095), (0.302, 0.130), R1],
    "R1-R2": [R1, (0.420, 0.216), (0.460, 0.282), (0.488, 0.378), R2],
    "R2-R3": [R2, (0.496, 0.612), (0.478, 0.710), (0.444, 0.803), R3],
    "R3-R4": [R3, (0.322, 0.973), (0.222, 1.037), R4],
}
OUTLINE = [*TIP, *RIM["F-R1"], *RIM["R1-R2"][1:], *RIM["R2-R3"][1:], *RIM["R3-R4"][1:], B3]
EDGE_1 = [F, (0.118, 0.146), (0.144, 0.228), B1]          # the edge of the body, along which the wings hinge
EDGE_2 = [B1, (0.168, 0.480), B2]
EDGE_3 = [B2, (0.117, 0.7875), B3]
BODY_END = (0.052, 0.965)
BODY_EDGE = [*EDGE_1, *EDGE_2[1:], *EDGE_3[1:], BODY_END]
ACROSS = (0.0, 0.38, 0.74, 1.0)    # lines of the back, as shares of the way from the midline to that edge

UNDER_Y, RIM_Y = 0.005, 0.008
RIDGE = [(0, 0.012), (0.018, 0.019), (0.043, 0.027), (0.064, 0.036), (0.13, 0.066), (0.20, 0.100), (0.28, 0.128), (0.36, 0.140), (0.48, 0.143), (0.60, 0.132), (0.72, 0.112), (0.84, 0.088), (0.94, 0.070), (1.0, 0.062)]
BUMP = [(0, 0.05), (0.064, 0.11), (0.13, 0.145), (0.28, 0.180), (0.60, 0.182), (0.75, 0.150), (0.90, 0.105), (1.0, 0.085)]   # half width of the thick body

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
# Where the rim goes on beyond the first and the last spoke of a wedge.
BESIDE = {("1_tip", 0): RIM["F-R1"][-2], ("1_tip", -1): RIM["R2-R3"][1], ("2_tip", 0): RIM["R1-R2"][-2], ("2_tip", -1): RIM["R3-R4"][1], ("3_tip", 0): RIM["R2-R3"][-2]}
LEVELS = (0.0, 0.28, 0.60, 0.90, 1.0)    # along a spoke; the last one is the bevel of the rim
TONGUE = 0.027                     # how far a piece reaches into the next

# ---------------------------------------------------------------------------------------------
# Tail: d, half width, half height, height of its middle. Round and without folds, it ends 1.6 W behind the middle of the animal.
TAIL = [(0.915, 0.045, 0.0230, 0.044), (0.985, 0.0365, 0.0270, 0.040), (1.08, 0.0265, 0.0225, 0.036), (1.22, 0.0190, 0.0175, 0.034), (1.38, 0.0142, 0.0140, 0.035),
        (1.62, 0.0100, 0.0100, 0.033), (1.95, 0.0066, 0.0066, 0.023), (2.30, 0.0014, 0.0014, 0.009)]
TAIL_BONES = [("tail_1", 0, 3, 6), ("tail_2", 3, 4, 6), ("tail_3", 4, 5, 6), ("tail_4", 5, 6, 4), ("tail_5", 6, 7, 4)]  # first and last station, corners
TAIL_PIVOT = 0.955
STING = (1.285, 0.175, 0.0070, 3)     # d of the root, length, half width, angle

# Pelvic fin: narrow and rounded, it looks out behind between the disc and the tail.
PELVIC = [[(0.034, 0.880, 0.024), (0.038, 0.970, 0.026), (0.040, 1.035, 0.020), (0.054, 1.076, 0.010)],      # along the tail
          [(0.086, 0.900, 0.006), (0.122, 0.990, 0.006), (0.116, 1.044, 0.006), (0.092, 1.074, 0.007)]]     # outer edge

EYE = dict(at=(0.106, 0.280), look=(0.86, 0.48, -0.18), radius=0.0092, rise=0.021)
EYE_FOOT = (0.026, 0.024, 0.034, 0.026)     # how far the knob reaches inwards, outwards, back and forwards
EYE_REACH = (0.23, 0.46, 0.80)              # of its rings on the texture, in units
SPIRACLE = (0.121, 0.374)
SPIRACLE_SIZE = (0.0200, 0.0440)            # half width and half length

LAYOUT = {"top": (2, 2), "under": (342, 2), "tail": (2, 364), "pelvic_top": (2, 418), "pelvic_under": (46, 418), "eye": (92, 418), "spiracle": (138, 418), "sting": (190, 418)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(p, y, side=1):
    """A place on the plan and its height in units of the model."""
    return np.array([side * p[0], y, p[1] + SNOUT]) * W


def rim_distance(x, d):
    """How far a place is from the rim, and where along it the nearest point lies."""
    return paintkit.polyline_distance(np.abs(np.asarray(x, float)), np.asarray(d, float), OUTLINE)


def flesh(distance):
    """Height of a wing's upper side: thin at the rim, thicker towards the body."""
    return RIM_Y + 0.056 * (1 - (1 - np.clip(distance / 0.32, 0, 1)) ** 1.6)


def top_at(x, d):
    """Height of the back above the ground: the wing, and on it the low dome of the body."""
    x, d = np.abs(np.asarray(x, float)), np.asarray(d, float)
    wing, middle = flesh(rim_distance(x, d)[0]), flesh(rim_distance(np.zeros_like(x), d)[0])
    share = np.clip(x / np.interp(d, *zip(*BUMP)), 0, 1)
    wing = wing + np.interp(d, [0.88, 0.99, 1.06], [0, 0.005, 0.012]) * step(0.04, 0.08, x)  # where it lies on the pelvic fins
    return wing + (np.interp(d, *zip(*RIDGE)) - middle) * (1 - share ** 2) ** 1.3


def rim_height(p):
    """The rim lies on the ground, but its hind corners lie on the pelvic fins."""
    return float(np.interp(p[0], [0.098, 0.222, 0.32], [0.020, 0.014, RIM_Y])) if p[1] > 0.9 else RIM_Y


@lru_cache(maxsize=None)
def on_rim(p):
    return p != B3 and any(np.allclose(p, q) for q in OUTLINE)


@lru_cache(maxsize=None)
def top_y(p):
    if p == TIP[0]:
        return RIDGE[0][1]
    return rim_height(p) if on_rim(p) else float(top_at(*p))


def under_y(p):
    if on_rim(p):
        return rim_height(p)
    return float(np.interp(p[1], [F[1], B1[1]], [RIM_Y, UNDER_Y])) if p in EDGE_1 else UNDER_Y  # straight, as the hinge is


def top_uv(p, side):
    return LAYOUT["top"][0] + (side * p[0] + 0.5) * TEXELS, LAYOUT["top"][1] + p[1] * TEXELS


def under_uv(p):
    return LAYOUT["under"][0] + p[0] * TEXELS, LAYOUT["under"][1] + p[1] * TEXELS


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


def add_tongue(mesh, line, reached, side, upper=True, sink=0.008):
    """A strip from the border `line` of a piece into its neighbour, sinking below the neighbour's skin. It fills the gap when they bend apart."""
    for i in range(len(line) - 1):
        plan = [line[i], line[i + 1], reached[i + 1], reached[i]]
        if upper:
            sunk = [y - min(sink, 25 * sink * (y - UNDER_Y)) for y in (float(top_at(*p)) for p in plan[2:])]
            add_top(mesh, plan, side, [top_y(plan[0]), top_y(plan[1]), *sunk])
        else:
            sunk = [under_y(q) + min(0.007, 0.14 * (float(top_at(*p)) - UNDER_Y)) for p, q in zip(plan[2:], (line[i + 1], line[i]))]
            add_under(mesh, plan, side, [under_y(plan[0]), under_y(plan[1]), *sunk])


def shifted(p, towards, length=TONGUE):
    way = np.subtract(towards, p)
    return tuple(np.add(p, way / np.linalg.norm(way) * length))


def add_wing(model, side):
    name = "wing_right" if side > 0 else "wing_left"
    pieces = dict(PIECES)
    for key, spokes in PIECES:
        add_wing_piece(model.mesh(f"{name}_{key}"), spokes, side, LEVELS)
    # Hinged pieces reach into the body ...
    for key, edge in (("1", EDGE_1), ("2", EDGE_2), ("3", EDGE_3)):
        mesh = model.mesh(f"{name}_{key}")
        inwards = [shifted(p, (0.0, p[1] + 0.03 if key == "1" else p[1]), 0.024) for p in edge]
        add_tongue(mesh, edge, inwards, side, sink=0.013)     # deep, or it comes out of the back when the wing sinks
        add_tongue(mesh, [edge[0], edge[-1]], [inwards[0], inwards[-1]], side, upper=False)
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
            reached = [tuple(np.add(p, across * reach)) for p, reach in zip(line, (0.014, TONGUE, TONGUE, 0.020, 0.018))]
            reached[-1] = shifted(shifted(r, BESIDE[key, end], 0.017), b, 0.003)
            add_tongue(mesh, line, reached, side)
            below = [tuple(np.add(b, across * 0.027)), shifted(shifted(r, BESIDE[key, end], 0.017), b, 0.004)]
            add_tongue(mesh, [b, r], below, side, upper=False)
    # The free hind corner beside the tail.
    mesh, corner = model.mesh(f"{name}_3_tip"), [between(B3, R4, t) for t in LEVELS]
    for p, q in zip(corner, corner[1:]):
        low = lambda c: UNDER_Y + (under_y(R4) - UNDER_Y) * (c[1] - B3[1]) / (R4[1] - B3[1])
        foot = lambda c: place(c, low(c), side) + np.array([-side, 0, 0.4]) * 0.9 * W * (top_y(c) - low(c))   # a slope: the game's light leaves upright walls dark
        points = [place(p, top_y(p), side), place(q, top_y(q), side), foot(q), foot(p)]
        add(mesh, points, [top_uv(c, side) for c in (p, q, q, p)], (-side, 0, 1), island="top", mirrored=True)


def add_skirt(mesh, side):
    """The body reaches under the skin of the wings in turn, so that no line opens along the hinges when a wing sinks."""
    edge = [*EDGE_1, *EDGE_2[1:], *EDGE_3[1:]]
    out = [shifted(F, RIM["F-R1"][1], 0.016)]
    for before, p, after in zip(edge, edge[1:], [*edge[2:], None]):
        way = np.subtract(after or p, before)
        out.append(tuple(np.add(p, unit((way[1], -way[0])) * 0.016)))
    add_tongue(mesh, edge, out, side)
    corners = [edge.index(p) for p in (F, B1, B2, B3)]
    add_tongue(mesh, [edge[i] for i in corners], [out[i] for i in corners], side, upper=False)


def body_rows():
    return [[(x * s, d) if s < 1 else (x, d) for s in ACROSS] for x, d in BODY_EDGE]


def tip_quads(middle):
    """The knob of the snout as far as F."""
    (_, _), first, second = TIP
    yield [TIP[0], first, (0.0, first[1])]
    yield [(0.0, first[1]), first, second, (0.0, second[1])]


def body_quads(rows):
    """The back between the midline and the edge of the body, right side, as plans of its faces."""
    (middle, a, b, f), neck = rows[0], (0.0, TIP[2][1])
    yield from tip_quads(middle)
    yield [neck, a, middle]
    yield [neck, TIP[2], b, a]
    yield [TIP[2], f, b]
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
    middle = (0.0, F[1])
    if far:
        rows = [[middle, F], [(0.0, B1[1]), (0.090, B1[1]), B1], [(0.0, B2[1]), (0.090, B2[1]), B2], [(0.0, B3[1]), B3], [(0.0, BODY_END[1]), BODY_END]]
        quads = [[TIP[0], TIP[2], (0.0, TIP[2][1])], [(0.0, TIP[2][1]), TIP[2], F, middle], [middle, F, rows[1][1], rows[1][0]], [F, B1, rows[1][1]]]
        quads += [[rows[1][k], rows[1][k + 1], rows[2][k + 1], rows[2][k]] for k in range(2)]
        quads += [[rows[2][0], rows[2][1], rows[3][1], rows[3][0]], [rows[2][1], B2, B3], [rows[3][0], B3, BODY_END, rows[4][0]]]
        ground = [F, B1, B2, B3, BODY_END]
        front = [[TIP[0], TIP[2], (0.0, TIP[2][1])], [(0.0, TIP[2][1]), TIP[2], F, middle]]
    else:
        quads = list(body_quads(body_rows()))
        ground = [*EDGE_1, B2, B3, BODY_END]
        front = [*tip_quads(middle), [(0.0, TIP[2][1]), TIP[2], F, middle]]
    for side in (1, -1):
        for quad in quads:
            add_top(mesh, quad, side, far=far)
        for quad in front:
            add_under(mesh, quad, side, ys=[RIM_Y if p != TIP[0] else top_y(p) for p in quad], far=far)
        for p, q in zip(ground, ground[1:]):
            add_under(mesh, [(0.0, p[1]), p, q, (0.0, q[1])], side, ys=[under_y(c) for c in (p, p, q, q)], far=far)
        # The end of the trunk slopes down to the pelvic fins: the game's light leaves upright walls dark.
        slope = [(B3, top_y(B3), 0), (BODY_END, top_y(BODY_END), 0), (BODY_END, UNDER_Y, 0.012), (B3, UNDER_Y, 0.012)]
        add(mesh, [place((p[0] + out, p[1] + out * 0.4), y, side) for p, y, out in slope], [top_uv(p, side) for p, *_ in slope], (side, 1, 0), island="top", mirrored=True)
        if not far:
            add_skirt(mesh, side)
            row = body_rows()[-1]
            for p, q in zip(row, row[1:]):
                ends = [(p, top_y(p)), (q, top_y(q)), (q, UNDER_Y), (p, UNDER_Y)]
                add(mesh, [place(c, y, side) for c, y in ends], [top_uv(c, side) for c, _ in ends], (0, 0, 1), island="top", mirrored=True)


def polar(name, reach, density):
    centre = np.array(LAYOUT[name]) + reach * density + 1
    return lambda a, b: centre + density * np.array([a, -b])


def add_eye(mesh, side, far=False):
    """A low knob on the head with a tiny eye, which looks outwards and up; the texture is unrolled round the pupil."""
    count = 4 if far else 6
    look, at = unit(EYE["look"]), EYE["at"]
    level = unit(np.cross(look, (0, 1, 0)))
    level = level if level[2] > 0 else -level
    rise = np.cross(level, look)
    rise = rise if rise[1] > 0 else -rise
    uv = polar("eye", EYE_REACH[2], EYE_DENSITY)
    centre = place(at, skin_height(*at) + EYE["rise"] - 0.006) + look * 0.006 * W
    angles = np.radians(np.arange(count) * 360 / count + 180 / count)
    iris = [centre + EYE["radius"] * W * (np.cos(a) * level * 1.18 + np.sin(a) * rise * 0.92) for a in angles]
    inner, outer, back, front = EYE_FOOT
    foot, shoulder = [], []
    for a, p in zip(angles, iris):
        x = at[0] - np.sin(a) * (inner if np.sin(a) > 0 else outer)
        d = at[1] + np.cos(a) * (back if np.cos(a) > 0 else front)
        foot.append(place((x, d), skin_height(x, d) - 0.002))
        shoulder.append(p * (0.60, 0.84, 0.60) + foot[-1] * (0.40, 0.16, 0.40) + (0, 0.004 * W * max(0.0, np.sin(a)), 0))
    rings = [[(p * (side, 1, 1), uv(reach * np.cos(a), reach * np.sin(a)), (reach * np.cos(a), reach * np.sin(a))) for p, a in zip(points, angles)]
             for points, reach in zip((iris, shoulder, foot), EYE_REACH)]
    faces = [[rings[0][j] for j in (0, 1, 2, 3)]] + ([] if far else [[rings[0][j] for j in (0, 3, 4, 5)]])
    if far:
        rings = [rings[0], rings[2]]
    for near, wide in zip(rings, rings[1:]):
        faces += [[wide[j], wide[(j + 1) % count], near[(j + 1) % count], near[j]] for j in range(count)]
    inside = (centre - (0, 0.030 * W, 0) - look * 0.018 * W) * (side, 1, 1)
    for face in faces:
        points = [p for p, _, _ in face]
        add(mesh, points, [t for _, t, _ in face], np.mean(points, axis=0) - inside, island="eye", attrs=[a for _, _, a in face], mirrored=far or side < 0)


def add_spiracle(mesh, side, far=False):
    """The breathing hole behind the eye, much larger than the eye: a raised lip round a dark floor. It opens outwards."""
    x0, d0 = SPIRACLE
    uv = polar("spiracle", 1.0, SPIRACLE_TEXELS)
    count = 4 if far else 6
    angles = np.radians(np.arange(count) * 360 / count + (0 if count == 6 else 45))
    rings = []
    for scale, reach in ((1.30, 1.0), (0.90, 0.72), (0.66, 0.52)):
        ring = []
        for a in angles:
            out, back = np.sin(a), np.cos(a)
            p = (x0 + SPIRACLE_SIZE[0] * scale * out - 0.008 * back ** 2, d0 + SPIRACLE_SIZE[1] * scale * back)
            lip = 0.0125 - 0.0070 * out - 0.0030 * back
            ring.append((place(p, skin_height(*p) + {1.0: -0.003, 0.72: lip, 0.52: 0.002}[reach], side), uv(reach * back, reach * out), (reach * back, reach * out)))
        rings.append(ring)
    floor = [[rings[2][j] for j in (0, 1, 2, 3)]] + ([] if far else [[rings[2][j] for j in (0, 3, 4, 5)]])
    if far:
        rings = []
        floor = [[(p + (p - np.mean([q for q, _, _ in floor[0]], axis=0)) * 0.45, uv, a) for p, uv, a in floor[0]]]
    for ring, wide in zip(rings[1:], rings):
        floor += [[wide[j], wide[(j + 1) % count], ring[(j + 1) % count], ring[j]] for j in range(count)]
    for face in floor:
        add(mesh, [p for p, _, _ in face], [t for _, t, _ in face], (0, 1, 0), island="spiracle", attrs=[a for _, _, a in face], mirrored=far or side < 0)


def tail_at(d):
    """Half width, half height and height of the middle of the tail."""
    at, wide, high, middle = zip(*TAIL)
    return np.interp(d, at, wide), np.interp(d, at, high), np.interp(d, at, middle)


def tail_ring(d, corners, shrink=1.0):
    """Right half of a cross-section from its top to its bottom, with the way round it for the texture."""
    wide, high, middle = tail_at(d)
    angles = np.radians([90, 32, -32, -90] if corners == 6 else [90, 0, -90])
    points = np.array([place((shrink * wide * np.cos(a), d), middle + shrink * high * np.sin(a)) for a in angles])
    points[[0, -1], 0] = 0
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return points, way


def tail_uv(d, way):
    return LAYOUT["tail"][0] + (d - TAIL[0][0]) * TEXELS, LAYOUT["tail"][1] + 1 + way / W * TEXELS


def add_tail(model, far=False):
    for name, first, last, corners in TAIL_BONES:
        mesh = model.far.setdefault(name, Mesh()) if far else model.mesh(name)
        corners = 4 if far else corners
        stations = [TAIL[first][0], TAIL[last][0]] if far else [s[0] for s in TAIL[first:last + 1]]
        rings = [(d, *tail_ring(d, corners)) for d in stations]
        if not far and first:  # a sleeve inside the piece before, which fills the gap when the joint bends
            wide = tail_at(stations[0])[0]
            rings.insert(0, (stations[0] - 1.3 * wide, tail_ring(stations[0], corners, 0.72)[0] - (0, 0, 1.3 * wide * W), rings[0][2]))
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
        return
    d, length, half, angle = STING
    way = np.array([0, np.sin(np.radians(angle)), np.cos(np.radians(angle))]) * length * W
    root = place((0, d), tail_at(d)[2] + tail_at(d)[1] - 0.001)
    for side in (1, -1):
        out = np.array([side * half, -0.0035, 0]) * W
        u, v = LAYOUT["sting"]
        points = [root, root + way, root + way + out * 0.55, root + out]
        add(model.mesh("tail_2"), points, [(u, v), (u + 59, v), (u + 59, v + 6), (u, v + 6)], (side, 1, 0), island="sting", attrs=[(0, 0), (1, 0), (1, 1), (0, 1)], mirrored=side < 0)


def add_pelvic(mesh, side, far=False):
    inner, outer = PELVIC
    at = (0, 1, 3) if far else range(4)
    for name, up in (("pelvic_top", 1), ("pelvic_under", -1)):
        spot = lambda p: (LAYOUT[name][0] + 1 + (p[0] - 0.030) * TEXELS, LAYOUT[name][1] + 1 + (p[1] - 0.875) * TEXELS)
        height = lambda p, i: p[2] if up > 0 else min(p[2], 0.0045 if i < 3 and p in inner else p[2] - 0.0005)
        for i, j in zip(at, list(at)[1:]):
            corners = [(inner[i], i), (outer[i], i), (outer[j], j), (inner[j], j)]
            add(mesh, [place(p, height(p, k), side) for p, k in corners], [spot(p) for p, _ in corners], (0, up, 0), island=name, attrs=[(p[0], p[1]) for p, _ in corners], mirrored=far or side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.40, 0))
    body = model.bone("body", "root", place((0, 0.50), 0.035))
    for side, name in ((-1, "left"), (1, "right")):
        for key, _ in PIECES:
            parent = f"wing_{name}_{key[0]}" if key.endswith("tip") else "body"
            model.bone(f"wing_{name}_{key}", parent, hinge_point(PIVOTS[key], side))
        model.bone(f"pelvic_{name}", "body", place((0.045, 0.91), 0.016, side))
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
    add_far(model)
    return model


def add_far(model):
    """The version seen from afar: the same outline and texels with fewer steps, without tongues and sting."""
    body = model.far["body"] = Mesh()
    add_body(body, far=True)
    coarse = {"1": [(F, F), (EDGE_1[1], RIM["F-R1"][1]), (B1, R1)], "1_tip": [(B1, r) for r in RIM["R1-R2"]], "2": [(B1, R2), (B2, R2)],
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

BROWN, GREY, DEEP, PALE = (121, 106, 90), (112, 104, 94), (72, 61, 54), (158, 144, 124)
TAIL_ROOT = (109, 95, 81)
RIM_LINE = (140, 128, 114)                      # a fine pale edge, seen in every photo of a wet animal
WHITE, BAND = (236, 230, 220), (76, 62, 56)


def notch_distance(x, d):
    """How far a place is from the edges of the notch between wing and tail, where a pelvic fin comes out from below."""
    return paintkit.polyline_distance(np.abs(x), d, [R4, B3, BODY_END])[0]


def paint_top(x, d):
    """Plain grey-brown. The game's light leaves everything that faces up equally bright, so the dome is painted: its flanks are
    darker, its crest lighter."""
    distance, where = rim_distance(x, d)
    ax = np.abs(x)
    broad, middle, fine = noise(x * 8 + 7, d * 8, 3), noise(x * 30 + 9, d * 30, 5), noise(x * 112 + 3, d * 112, 7)
    colour = mix(np.broadcast_to(np.array(BROWN, float), (*x.shape, 3)), GREY, step(0.30, 0.75, broad))
    colour = mix(colour, DEEP, 0.46 * step(0.22, 0.0, distance) ** 1.3)
    reach = 0.016  # wide, for soft transitions
    slope = np.hypot(top_at(ax + reach, d) - top_at(np.abs(ax - reach), d), top_at(x, d + reach) - top_at(x, d - reach)) / (2 * reach)
    colour = colour * (1.08 - 0.27 * np.clip(slope / 0.75, 0, 1))[..., None]
    colour = mix(colour, PALE, 0.30 * step(0.070, 0.150, top_at(x, d)))
    # The muscles of the wings stand out against the trunk, with a shallow furrow between them.
    furrow = np.abs(ax - np.interp(d, [0.40, 0.62, 0.93], [0.152, 0.140, 0.066]))
    colour = mix(colour, DEEP, 0.20 * step(0.026, 0.0, furrow) * step(0.40, 0.50, d) * step(0.99, 0.90, d))
    colour = mix(colour, PALE, 0.13 * step(0.06, 0.0, np.abs(distance - 0.17)) * step(0.17, 0.24, ax))
    # Soft clouds, and the rough skin of the middle of the back, full of fine denticles.
    colour = mix(colour, DEEP, 0.15 * step(0.58, 0.88, middle))
    rough = step(0.150, 0.070, ax) * step(0.14, 0.46, d)
    colour = mix(colour, PALE, (0.09 + 0.24 * rough) * step(0.56, 0.80, fine))
    colour = mix(colour, DEEP, (0.08 + 0.12 * rough) * step(0.40, 0.18, fine))
    # Fine rays of cartilage shine through the whole outer half of the disc.
    fan = np.arctan2(x, d - 0.56) * 46 / np.pi
    line = 0.5 + 0.5 * np.sin(fan * 2 * np.pi)
    colour = mix(colour, DEEP, 0.17 * line * step(0.24, 0.05, distance) * step(0.008, 0.02, distance))
    # A row of thorns on the shoulders, low and hardly paler than the skin.
    for spot, size in ((0.452, 0.0045), (0.478, 0.0065), (0.505, 0.0075), (0.532, 0.0065), (0.560, 0.0045)):
        near = np.hypot(x, (d - spot) / 1.4)
        colour = mix(colour, DEEP, 0.40 * step(size * 2.0, size * 1.2, near))
        colour = mix(colour, (186, 172, 148), 0.80 * step(size * 1.1, size * 0.6, near))
    colour = mix(colour, DEEP, 0.24 * step(0.011, 0.0, ax) * step(0.38, 0.42, d) * step(0.90, 0.70, d))
    # Head: darker round eyes and spiracles, and a paler patch between the eyes.
    colour = mix(colour, DEEP, 0.50 * step(1.0, 0.45, np.hypot((ax - 0.122) / 0.050, (d - 0.335) / 0.100)))
    colour = mix(colour, PALE, 0.22 * step(1.0, 0.3, np.hypot(x / 0.060, (d - 0.245) / 0.050)))
    colour = mix(colour, DEEP, 0.30 * step(0.022, 0.0, np.abs(np.hypot(x / 0.92, (d - 0.300) * 0.96) - 0.112)) * step(0.25, 0.20, d))
    colour = mix(colour, TAIL_ROOT, step(0.90, 0.955, d) * step(0.060, 0.045, ax))
    colour = mix(colour, RIM_LINE, 0.70 * step(0.0062, 0.0030, distance) * step(0.95, 0.88, d - 0.4 * step(0.12, 0.2, ax)))
    return mix(colour, (84, 72, 62), step(0.045, 0.004, notch_distance(x, d)))


def paint_under(x, d):
    """White with the broad dark band of the species along the hind edge, whose inner border breaks up into round spots. Nostrils with
    the flap of skin between them, a small mouth, five pairs of gill slits."""
    distance = paintkit.polyline_distance(x, d, OUTLINE[:-1])[0]
    colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (216, 202, 188), 0.6 * noise(x * 11, d * 11, 13))
    colour = mix(colour, (206, 176, 164), 0.40 * step(0.60, 0.85, noise(x * 5 + 3, d * 5, 19)) * step(0.05, 0.12, distance))    # skin flushed with blood
    # rounded belly: a soft shadow along the edge of the trunk
    colour = mix(colour, (198, 184, 170), 0.5 * step(0.026, 0.0, np.abs(x - np.interp(d, [0.10, 0.30, 0.64, 0.92], [0.10, 0.166, 0.158, 0.064]))) * step(0.08, 0.16, d))
    flap = np.maximum(np.abs(x) - 0.036, np.abs(d - 0.186) - 0.014)
    colour = mix(colour, (222, 206, 192), 0.8 * step(0.003, -0.003, flap))
    colour = mix(colour, (160, 134, 120), 0.8 * (np.abs(d - 0.201) < 0.0030) * (x < 0.036))
    nostril = np.hypot((x - 0.044) / 0.011, (d - 0.176 - (x - 0.044) * 0.7) / 0.0085)
    colour = mix(colour, (84, 62, 56), step(1.25, 0.85, nostril))
    mouth, _ = paintkit.polyline_distance(x, d, [(0.0, 0.216), (0.018, 0.213), (0.036, 0.218), (0.045, 0.227)])
    colour = mix(colour, (206, 170, 154), 0.8 * step(0.015, 0.007, mouth))
    colour = mix(colour, (70, 44, 42), step(0.0070, 0.0042, mouth))
    for i in range(5):
        cx, cd = 0.130 - 0.0100 * i, 0.310 + 0.031 * i
        slit, _ = paintkit.polyline_distance(x, d, [(cx - 0.015, cd - 0.003), (cx, cd + 0.002), (cx + 0.015, cd - 0.004)])
        colour = mix(colour, (200, 178, 164), 0.8 * step(0.011, 0.006, slit))
        colour = mix(colour, (138, 108, 98), step(0.0048, 0.0028, slit))
    vent = np.hypot(x / 0.009, (d - 0.900) / 0.022)
    colour = mix(colour, (168, 138, 124), 0.8 * step(1.2, 0.7, vent))
    # the band and its spots
    wide = np.interp(d, [0.10, 0.34, 0.50, 0.64, 0.80, 1.0], [0.017, 0.017, 0.030, 0.085, 0.130, 0.145]) * np.maximum(step(0.050, 0.075, x), d < 0.5)
    ragged = 0.030 * (noise(x * 24, d * 24, 17) - 0.5) + 0.012 * (noise(x * 70, d * 70, 23) - 0.5)
    fan = 0.5 + 0.5 * np.sin(np.arctan2(x, d - 0.56) * 92)
    band = mix(np.broadcast_to(np.array(BAND, float), (*x.shape, 3)), (104, 88, 78), 0.45 * fan)
    size = np.minimum(1, wide / 0.06)
    colour = mix(colour, (164, 146, 134), 0.55 * step(1.35, 0.95, (distance + ragged * size) / np.maximum(wide, 1e-6)))
    colour = mix(colour, band, 0.96 * step(1.0, 0.86, (distance + ragged * size) / np.maximum(wide, 1e-6)))
    cell = 0.036
    column, row = np.floor(x / cell), np.floor(d / cell)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            a, b = column + i, row + j
            cx = (a + 0.2 + 0.6 * paintkit.cell_random(a, b, 3)) * cell
            cd = (b + 0.2 + 0.6 * paintkit.cell_random(a, b, 4)) * cell
            inset = paintkit.polyline_distance(cx, cd, OUTLINE[:-1])[0]
            reach = np.interp(cd, [0.44, 0.60, 0.80, 1.0], [0.02, 0.085, 0.130, 0.145])
            beyond = inset - reach
            radius = 0.0125 * (0.5 + 0.7 * paintkit.cell_random(a, b, 5)) * step(0.080, 0.012, beyond) * (paintkit.cell_random(a, b, 6) > 0.30) * (cd > 0.47) * step(0.06, 0.09, cx)
            colour = mix(colour, (92, 76, 68), 0.92 * step(1.15, 0.80, np.hypot(x - cx, d - cd) / np.maximum(radius, 1e-6)) * (radius > 0.004))
    return mix(colour, (96, 80, 70), 0.85 * step(0.014, 0.009, distance))


def paint_tail(attrs):
    """Brown at its root, soon dark, and black behind the sting."""
    d, girth = attrs[..., 0], attrs[..., 1]
    colour = ramp(d, [0.92, 1.05, 1.22, 1.40, 1.70, 2.30], [TAIL_ROOT, (100, 87, 75), (80, 69, 61), (56, 49, 46), (43, 39, 39), (36, 34, 36)])
    colour = colour * ramp(girth, [0.0, 0.30, 0.55, 1.0], [[1.12], [1.02], [0.88], [0.86]]) * (0.94 + 0.06 * step(0.95, 1.10, d))[..., None]
    speck = noise(d * 110, girth * 8, 21)
    colour = mix(colour, PALE, 0.26 * step(0.60, 0.84, speck) * step(1.40, 1.10, d) * step(0.6, 0.5, girth))
    belly = ramp(d, [0.92, 1.06, 1.20, 1.34], [WHITE, (196, 184, 172), (108, 95, 86), (48, 43, 42)])
    return mix(colour, belly, step(0.68, 0.78, girth))


def paint_eye(attrs):
    """A dark round pupil under a lid in a dull iris, surrounded by the skin of the knob."""
    a, b = attrs[..., 0] / EYE_REACH[0], attrs[..., 1] / EYE_REACH[0]    # the iris fills the circle of radius 1
    r = np.hypot(a, b)
    colour = ramp(r, [0.95, 1.4, 2.1, 3.4], [(78, 66, 56), (126, 111, 93), (108, 94, 80), (82, 70, 61)])
    colour = mix(colour, PALE, 0.25 * step(0.60, 0.80, noise(a * 3, b * 3, 31)) * step(1.3, 1.5, r))
    colour = mix(colour, (64, 54, 47), 0.5 * step(-0.2, -1.4, b) * step(2.8, 1.8, r))
    colour = np.where((r < 1.10)[..., None], (50, 41, 35), colour)
    colour = np.where((r < 0.88)[..., None], (150, 128, 90), colour)
    colour = np.where((np.hypot(a / 1.15, b - 0.04) < 0.60)[..., None], (15, 14, 17), colour)
    colour = np.where(((b > 0.62) & (r < 1.10))[..., None], (92, 79, 67), colour)
    return np.where((np.maximum(np.abs(a + 0.30), np.abs(b - 0.26)) < 0.14)[..., None], (208, 214, 218), colour)


def paint_spiracle(attrs):
    """A dark hole that opens outwards; the fold of skin on its inner side closes a part of it."""
    back, out = attrs[..., 0], attrs[..., 1]
    r = np.hypot(back, out)
    colour = ramp(r, [0.0, 0.50, 0.60, 0.70, 0.78, 1.0], [(24, 20, 19), (28, 23, 21), (58, 48, 42), (112, 98, 83), (120, 105, 89), (84, 72, 62)])
    fold = np.hypot(back * 0.75, out + 0.62)
    colour = mix(colour, (96, 82, 70), 0.9 * step(0.46, 0.36, fold) * step(0.66, 0.58, r))
    return mix(colour, (76, 64, 55), 0.35 * step(0.60, 0.95, r) * step(0.0, 0.5, out))


def paint_pelvic(attrs, under):
    x, d = attrs[..., 0], attrs[..., 1]
    edge, _ = paintkit.polyline_distance(x, d, [p[:2] for p in PELVIC[1]] + [PELVIC[0][3][:2]])
    ray = 0.5 + 0.5 * np.sin(np.arctan2(x - 0.03, d - 0.84) * 40)
    if under:
        colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (206, 192, 178), 0.4 * ray)
        band = mix(np.broadcast_to(np.array(BAND, float), (*x.shape, 3)), (104, 88, 78), 0.45 * ray)
        return mix(colour, band, 0.95 * step(0.060, 0.042, edge + 0.014 * (noise(x * 60, d * 60, 43) - 0.5)))
    colour = mix(np.broadcast_to(np.array((100, 87, 75), float), (*x.shape, 3)), DEEP, 0.28 * ray)
    colour = mix(colour, (62, 53, 47), 0.55 * step(1.075, 1.02, d))   # shadow of the disc above
    return mix(colour, (64, 54, 48), 0.6 * step(0.010, 0.003, edge))


def paint_sting(attrs):
    """A pointed blade, its edge saw-toothed by the alpha of the texture."""
    s, v = attrs[..., 0], attrs[..., 1]
    tooth = (s * 59 / 4) % 1.0
    edge = np.interp(s, [0, 0.10, 0.6, 1.0], [0.75, 1.0, 0.82, 0.18]) - 0.20 * tooth * (s > 0.10)
    return ramp(v, [0.0, 0.4, 1.0], [(204, 190, 160), (178, 161, 130), (130, 112, 90)]), v <= edge


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    plans = {
        "top": lambda xs, ys: paint_top((xs - LAYOUT["top"][0]) / TEXELS - 0.5, (ys - LAYOUT["top"][1]) / TEXELS),
        "under": lambda xs, ys: paint_under(np.maximum(0, (xs - LAYOUT["under"][0]) / TEXELS), (ys - LAYOUT["under"][1]) / TEXELS),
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
    mask, attrs = paintkit.bake(faces, "sting", WIDTH, HEIGHT)
    blade, inside = paint_sting(attrs)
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
    """Rotations of the six pieces of the right wing that raise R1, R2, R3 and R4 by `lift`, shares of W."""
    world, moved = {}, {}
    for key, start, end, rim, height in (("1", F, B1, R1, lift[0]), ("2", B1, B2, R2, lift[1]), ("3", B2, B3, R3, lift[2])):
        base, axis, arm = hinge_point(end), hinge_point(start) - hinge_point(end), hinge_point(rim) - hinge_point(end)
        still = unit(axis) * (unit(axis) @ arm)
        level, across = (arm - still)[1], np.cross(unit(axis), arm)[1]  # its height is still + level * cos + across * sin of the angle
        crest = np.arctan2(across, level)
        angle = crest - np.sign(crest) * np.arccos(np.clip((level + height * W) / np.hypot(level, across), -1, 1))
        world[key] = turn(axis, angle)
        moved[rim] = base + world[key] @ arm
    moved[R4] = hinge_point(R4) + (0, lift[3] * W, 0)
    for key, pivot, a, b in (("1_tip", B1, R1, R2), ("2_tip", B2, R2, R3), ("3_tip", B3, R3, R4)):
        # the rotation that brings both corners on the rim nearest to where the neighbours have them
        rest = np.array([hinge_point(r) - hinge_point(pivot) for r in (a, b)])
        aim = np.array([moved[r] - hinge_point(pivot) for r in (a, b)])
        u, _, vt = np.linalg.svd(aim.T @ rest)
        world[key] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    return {key: degrees(world[key[0]].T @ matrix if key.endswith("tip") else matrix) for key, matrix in world.items()}


def wave(clip, lift):
    """Moves both wings alike; `lift(phase)` gives the heights of R1 to R4 in shares of W above their rest."""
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

    # At rest on the ground: the back rises a little with each slow breath, the rim stays down and ripples.
    idle = animkit.Clip(4.8, 48)
    breath = lambda phase: 0.0035 * (1 - np.cos(2 * np.pi * phase))
    idle.track("body", "position", lambda phase: (0, breath(phase) * W, 0))
    wave(idle, lambda phase: [-breath(phase) + a * (1 + animkit.sine(phase, 1, 90 * i)) for i, a in enumerate((0.0020, 0.0055, 0.0062, 0.0032))])
    for index, amplitude in enumerate((0.4, 0.8, 1.4, 2.2, 3.2)):
        idle.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (0, a * animkit.sine(phase, 1, 50 * i), 0))
    clips["idle"] = idle

    # The hind corners never sink below their rest, or the pelvic fins would come through them.
    # Swimming: a slow wave runs back along the rim, two in three seconds; the tail trails behind.
    swim = animkit.Clip(1.5, 36)
    wave(swim, lambda phase: [*travelling(phase, (0.050, 0.108, 0.094), 78, 0.12), 0.010 * (1 + animkit.sine(phase, 1, 234))])
    swim.track("body", "position", lambda phase: (0, 0.007 * W * animkit.sine(phase, 1, 230), 0))
    swim.rotate("body", lambda phase: (0.8 * animkit.sine(phase, 1, 150), 0, 0))
    for index, amplitude in enumerate((1.2, 1.4, 1.8, 2.2, 2.6)):
        swim.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (a * animkit.sine(phase, 1, 200 + 45 * i), 0, 0))
    for name in ("left", "right"):
        swim.rotate(f"pelvic_{name}", lambda phase: (-1 + animkit.sine(phase, 1, 250), 0, 0))
    clips["swim"] = swim

    # Fleeing: more than one and a half waves a second, higher ones.
    dart = animkit.Clip(0.6, 24)
    wave(dart, lambda phase: [*travelling(phase, (0.062, 0.132, 0.112), 78, 0.12), 0.013 * (1 + animkit.sine(phase, 1, 234))])
    dart.track("body", "position", lambda phase: (0, 0.011 * W * animkit.sine(phase, 1, 230), 0))
    dart.rotate("body", lambda phase: (1.4 * animkit.sine(phase, 1, 150), 0, 0))
    for index, amplitude in enumerate((2.0, 2.0, 2.6, 3.2, 3.8)):
        dart.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (a * animkit.sine(phase, 1, 200 + 45 * i), 0, 0))
    for name in ("left", "right"):
        dart.hold(f"pelvic_{name}", "rotation", (-1, 0, 0))
    clips["dart"] = dart

    # On land it lies on its belly, slaps the rim on the ground and strikes with the tail over its back.
    flop = animkit.Clip(2.4, 48)
    slap = lambda phase, lag: max(0.0, animkit.sine(phase, 3, lag)) ** 0.8 * (1.0 - 0.45 * (0.5 - 0.5 * np.cos(2 * np.pi * phase)))
    wave(flop, lambda phase: [a * slap(phase, 35 * i) for i, a in enumerate((0.055, 0.130, 0.110, 0.025))])
    flop.track("body", "position", lambda phase: (0, 0.013 * W * slap(phase, 40), 0))
    strike = lambda phase, lag: 0.5 - 0.5 * np.cos(2 * np.pi * phase - np.radians(lag))
    for index, (low, high, sideways) in enumerate(((8, 18, 7), (12, 26, 6), (18, 36, 8), (18, 34, 10), (14, 28, 12))):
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", ray.json(bounds=(5, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(ray) if args.layout else paint(ray)))
