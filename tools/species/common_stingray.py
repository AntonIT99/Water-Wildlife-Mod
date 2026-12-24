"""Builds the common stingray (Dasyatis pastinaca): model, texture and animations.

    python tools/species/common_stingray.py [--layout]

A plan seen from above: every place is (x, d), its distance from the midline and from the tip of the snout. All measures, heights
too, are shares of the width W of the disc; `place` turns them into units. Real: 16 units to the metre, W = 50 cm.

A mesh moves rigidly with its bone, so each wing is cut into six triangles between the points B on the edge of the body and the
points R on the rim, like a folded paper fan:

        F ---- R1 ------- R2 ------ R3 ---- R4        rim, front to back
         \\ 1  /  \\ 1_tip / \\ 2_tip / \\ 3_tip/
          \\  /    \\     / 2\\      /3 \\    /           wing_right_1, wing_right_1_tip, ...
           B1 ----- (B1) -- B2 ---- (B2) - B3         edge of the body, which stays still

Whatever heights the points R take, each triangle can be turned to meet its neighbours (`wing_pose`), and tongues that reach from
one piece into the next cover what a tilted triangle loses in plan. An animation is just the height of R1 to R4.

Measured from photos taken from above: outline, eyes and pelvic fins from two animals on a beach, length of the tail from five others.
"""
import argparse
from functools import lru_cache

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "common_stingray"
WIDTH, HEIGHT = 512, 512
W = 8.0              # width of the disc
SNOUT = -0.70        # z of the snout
DENSITY = 40         # texels per unit of the back
UNDER_DENSITY = 40   # and of the white side, of which only one half is painted
EYE_DENSITY = 44

# ---------------------------------------------------------------------------------------------
# The disc from above: nearly straight front edges, a snout that hardly projects, round corners.

F, R1, R2, R3, R4 = (0.100, 0.056), (0.285, 0.156), (0.500, 0.410), (0.368, 0.688), (0.112, 0.858)
B1, B2, B3 = (0.165, 0.270), (0.165, 0.560), (0.068, 0.800)
NOSE = (0.036, 0.021)
RIM = {  # what lies on the rim between those points
    "F-R1": [F, (0.162, 0.089), (0.224, 0.122), R1],
    "R1-R2": [R1, (0.385, 0.215), (0.455, 0.274), (0.489, 0.335), R2],
    "R2-R3": [R2, (0.488, 0.494), (0.442, 0.594), R3],
    "R3-R4": [R3, (0.280, 0.772), (0.196, 0.830), R4],
}
OUTLINE = [(0.0, 0.0), NOSE, *RIM["F-R1"], *RIM["R1-R2"][1:], *RIM["R2-R3"][1:], *RIM["R3-R4"][1:], B3]
EDGE_1 = [F, (0.1325, 0.163), B1]       # the edge of the body, along which the wings hinge
EDGE_2 = [B1, (0.165, 0.360), (0.165, 0.455), B2]
EDGE_3 = [B2, (0.1165, 0.680), B3]
BODY_END = (0.0402, 0.872)    # upper corner of the first ring of the tail, which has the same shape
BODY_EDGE = [*EDGE_1, *EDGE_2[1:], *EDGE_3[1:], BODY_END]
ACROSS = (0.0, 0.36, 0.70, 1.0)    # lines of the back, as shares of the way from the midline to that edge

UNDER_Y, RIM_Y = 0.005, 0.008
RIDGE = [(0, 0.008), (0.05, 0.044), (0.12, 0.092), (0.197, 0.124), (0.27, 0.136), (0.36, 0.141), (0.455, 0.136), (0.56, 0.123), (0.68, 0.104), (0.80, 0.086), (0.90, 0.070)]
BUMP = [(0, 0.10), (0.05, 0.11), (0.12, 0.145), (0.27, 0.168), (0.40, 0.158), (0.56, 0.140), (0.68, 0.112), (0.80, 0.080), (0.90, 0.066)]   # half width of the thick body

# Pieces of a wing: name, and its spokes from the edge of the body to the rim. PIVOTS says about which point B each one turns.
PIECES = [
    ("1", list(zip(EDGE_1, (F, (0.1925, 0.106), R1)))),
    ("1_tip", [(B1, r) for r in RIM["R1-R2"]]),
    ("2", [(b, R2) for b in EDGE_2]),
    ("2_tip", [(B2, r) for r in RIM["R2-R3"]]),
    ("3", [(b, R3) for b in EDGE_3]),
    ("3_tip", [(B3, r) for r in RIM["R3-R4"]]),
]
PIVOTS = {"1": B1, "1_tip": B1, "2": B2, "2_tip": B2, "3": B3, "3_tip": B3}
LEVELS = (0.0, 0.32, 0.70, 1.0)     # along a spoke
TONGUE = 0.034                      # how far a piece reaches into the next

# ---------------------------------------------------------------------------------------------
# Tail: d, half width, half height, height of its middle.
TAIL = [(0.872, 0.0455, 0.0335, 0.0400), (0.93, 0.0440, 0.0325, 0.0395), (0.99, 0.0385, 0.0300, 0.0380), (1.09, 0.0315, 0.0260, 0.0370),
        (1.20, 0.0230, 0.0215, 0.0360), (1.38, 0.0135, 0.0140, 0.0320), (1.62, 0.0070, 0.0075, 0.0190), (1.90, 0.0012, 0.0012, 0.0070)]
TAIL_BONES = [("tail_1", 0, 2, 6), ("tail_2", 2, 4, 6), ("tail_3", 4, 5, 6), ("tail_4", 5, 6, 4), ("tail_5", 6, 7, 4)]  # first and last station, corners
FOLD_BELOW = [(1.26, 0.0), (1.32, 0.0150), (1.50, 0.0150), (1.62, 0.0090), (1.72, 0.0)]    # d and depth of the skin folds behind the sting
FOLD_ABOVE = [(1.36, 0.0), (1.42, 0.0085), (1.62, 0.0070), (1.72, 0.0)]
FOLD_CUTS = {"tail_3": (1.26, 1.32, 1.385), "tail_4": (1.375, 1.50, 1.625), "tail_5": (1.615, 1.72)}   # at the joints
STING = (1.205, 0.165, 0.0088, 7)     # d of the root, length, half width, angle

PELVIC = [[(0.030, 0.785, 0.025), (0.036, 0.850, 0.025), (0.042, 0.905, 0.0190), (0.078, 0.956, 0.0080)],      # along the tail
          [(0.095, 0.795, 0.007), (0.144, 0.850, 0.007), (0.155, 0.905, 0.0070), (0.128, 0.947, 0.0070)]]     # outer edge

EYE = dict(at=(0.092, 0.213), look=(0.80, 0.56, -0.22), radius=0.0205, rise=0.021)
EYE_REACH = 0.32                   # of its rim on the texture
SWELLING = [(0.30, 0.84), (0.66, 0.30), (1.0, 0.0)]     # from the eye to the foot of the swelling: way, and share of the height left

LAYOUT = {"top": (2, 2), "under": (330, 2), "tail": (2, 296), "fold": (2, 346), "pelvic_top": (366, 292), "pelvic_under": (414, 292), "eye": (376, 366), "sting": (462, 292)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(p, y, side=1):
    return W * np.array([side * p[0], y, p[1] + SNOUT])


def rim_distance(x, d):
    """How far a place is from the rim, and where along it the nearest point lies."""
    return paintkit.polyline_distance(np.abs(np.asarray(x, float)), np.asarray(d, float), OUTLINE)


def flesh(distance):
    """Height of a wing's upper side: thin at the rim, thicker towards the body."""
    return RIM_Y + 0.066 * (1 - (1 - np.clip(distance / 0.30, 0, 1)) ** 1.5)


def top_at(x, d):
    """Height of the back above the ground: the wing, and on it the low dome of the body."""
    x, d = np.abs(np.asarray(x, float)), np.asarray(d, float)
    wing, middle = flesh(rim_distance(x, d)[0]), flesh(rim_distance(np.zeros_like(x), d)[0])
    share = np.clip(x / np.interp(d, *zip(*BUMP)), 0, 1)
    wing = wing + np.interp(d, [0.74, 0.832, 0.872], [0, 0.0055, 0.014]) * step(0.04, 0.08, x)  # where it lies on the pelvic fins
    return wing + (np.interp(d, *zip(*RIDGE)) - middle) * (1 - share ** 2) ** 1.3


def rim_height(p):
    """The rim lies on the ground, but its hind corners lie on the pelvic fins."""
    return float(np.interp(p[0], [0.112, 0.196, 0.28], [0.0175, 0.0120, RIM_Y])) if p[1] > 0.7 else RIM_Y


@lru_cache(maxsize=None)
def on_rim(p):
    return p != B3 and any(np.allclose(p, q) for q in OUTLINE)


@lru_cache(maxsize=None)
def top_y(p):
    if p[1] == BODY_END[1]:
        _, high, middle = tail_at(p[1])
        return middle + high * (1 - 0.53 * p[0] / BODY_END[0])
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


def add_tongue(mesh, line, reached, side, upper=True, depth=(0.0040, 0.12)):
    """A strip from the border `line` of a piece into its neighbour, sinking below the neighbour's skin. It fills the gap when they bend apart."""
    for i in range(len(line) - 1):
        plan = [line[i], line[i + 1], reached[i + 1], reached[i]]
        if upper:
            sunk = [y - min(depth[0], depth[1] * (y - UNDER_Y)) for y in (float(top_at(*p)) for p in plan[2:])]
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
        inwards = [shifted(p, (0.0, p[1] + 0.03 if key == "1" else p[1]), 0.038) for p in edge]
        add_tongue(mesh, edge, inwards, side, depth=(0.0120, 0.20))   # deeper, as the back is steep here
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
            reached = [tuple(np.add(p, across * reach)) for p, reach in zip(line, (0.026, TONGUE, TONGUE, 0.018))]
            beside = {("1_tip", 0): RIM["F-R1"][-2], ("1_tip", -1): RIM["R2-R3"][1], ("2_tip", 0): RIM["R1-R2"][-2], ("2_tip", -1): RIM["R3-R4"][1], ("3_tip", 0): RIM["R2-R3"][-2]}
            reached[-1] = shifted(shifted(r, beside[key, end], 0.021), b, 0.008)
            add_tongue(mesh, line, reached, side)
            # A tilted wedge draws its thick inner corner away from the body: a flap below the body's skin follows it.
            inner = [shifted(p, r, -0.026) for p in (reached[0], b)]
            low = top_y(b) - 0.004
            add_top(mesh, [b, reached[0], *inner], side, [top_y(b), min(low, float(top_at(*reached[0])) - 0.004), low, low])
            below = [tuple(np.add(b, across * 0.029)), shifted(shifted(r, beside[key, end], 0.021), b, 0.009)]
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
        rows = [[(0.0, 0.10), F], [(0.0, 0.270), (0.080, 0.270), B1], [(0.0, 0.455), (0.090, 0.455), (0.165, 0.455)], [(0.0, 0.560), (0.090, 0.560), B2], [(0.0, 0.800), B3], [(0.0, 0.872), BODY_END]]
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
        add(mesh, [place(p, y, side) for p, y in wall], [top_uv(p, side) for p, _ in wall], (side, 0, 0), island="top", mirrored=True)


def polar(name, reach, density):
    centre = np.array(LAYOUT[name]) + reach * density + 1
    return lambda a, b: centre + density * np.array([a, -b])


def add_eye(mesh, side, far=False):
    """A low swelling of the back that carries the eye. Only the eye has a texture of its own; the swelling shows the skin of the
    back at that place, so that it has no visible border. The spiracle behind it is painted, as it is a hole and not a knob."""
    count = 4 if far else 8
    level, rise, look = eye_axes()
    at = EYE["at"]
    uv = polar("eye", EYE_REACH, EYE_DENSITY)
    centre = eye_centre()
    angles = np.radians(np.arange(count) * 360 / count + 180 / count)
    iris = [centre + W * EYE["radius"] * (np.cos(a) * level * 1.18 + np.sin(a) * rise * 0.92) for a in angles]
    plan = lambda p: (p[0] / W, p[2] / W - SNOUT)
    rings = [iris]
    for way, left in SWELLING[-1:] if far else SWELLING:
        ring = []
        for a, p in zip(angles, iris):
            behind, inside = np.cos(a), np.sin(a)
            foot = (at[0] - (0.062 if inside > 0 else 0.046) * inside, at[1] + (0.058 if behind > 0 else 0.066) * behind)
            spot = between(plan(p), foot, way)
            lift = max(0.001, p[1] / W - skin_height(*plan(p)))
            ring.append(place(spot, skin_height(*spot) + (lift * left if left else -0.002)))
        rings.append(ring)
    reach = [(EYE_REACH * np.cos(a), EYE_REACH * np.sin(a)) for a in angles]
    for fan in [(0, 1, 2, 3)] if far else [(0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)]:
        add(mesh, [iris[j] * (side, 1, 1) for j in fan], [uv(*reach[j]) for j in fan], look * (side, 1, 1), island="eye", attrs=[reach[j] for j in fan], mirrored=far or side < 0)
    for near, wide in zip(rings, rings[1:]):
        for j in range(count):
            k = (j + 1) % count
            points = [wide[j], wide[k], near[k], near[j]]
            add(mesh, [p * (side, 1, 1) for p in points], [top_uv(plan(p), side) for p in points], (0.3 * side, 1, 0), island="top", mirrored=True)


def eye_axes():
    """Of the right eye: backwards along it, up along it, and where it looks."""
    look = unit(EYE["look"])
    level = unit(np.cross(look, (0, 1, 0)))
    level = level if level[2] > 0 else -level
    rise = np.cross(level, look)
    return level, rise if rise[1] > 0 else -rise, look


def eye_centre():
    return place(EYE["at"], skin_height(*EYE["at"]) + EYE["rise"] - 0.007) + eye_axes()[2] * 0.007 * W


def tail_at(d):
    """Half width, half height and height of the middle of the tail."""
    at, wide, high, middle = zip(*TAIL)
    return np.interp(d, at, wide), np.interp(d, at, high), np.interp(d, at, middle)


def tail_ring(d, corners, shrink=1.0):
    """Right half of a cross-section from its top to its bottom, with the way round it for the texture."""
    wide, high, middle = tail_at(d)
    angles = np.radians([90, 28, -32, -90] if corners == 6 else [90, 0, -90])
    points = np.array([place((0, d), middle) + W * shrink * np.array([wide * np.cos(a), high * np.sin(a), 0]) for a in angles])
    points[[0, -1], 0] = 0
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return points, way


def tail_uv(d, way):
    return LAYOUT["tail"][0] + (d - 0.812) * W * DENSITY, LAYOUT["tail"][1] + 1 + way * DENSITY


def add_tail(model, far=False):
    for name, first, last, corners in TAIL_BONES:
        mesh = model.far.setdefault(name, Mesh()) if far else model.mesh(name)
        corners = 4 if far else corners
        stations = [TAIL[first][0], TAIL[last][0]] if far else [s[0] for s in TAIL[first:last + 1]]
        rings = [(d, *tail_ring(d, corners)) for d in stations]
        if not far:  # a sleeve inside the piece before, which fills the gap when the joint bends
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
    # the skin folds: a sheet below and a lower one above, cut at the joints
    for name, stops in FOLD_CUTS.items():
        mesh = model.far[name] if far else model.mesh(name)
        for sign, fold in ((-1, FOLD_BELOW), (1, FOLD_ABOVE)):
            if sign > 0 and (far or name == "tail_3"):
                continue
            cuts = (stops[0], stops[-1]) if far or sign > 0 else stops
            for a, b in zip(cuts, cuts[1:]):
                spots = [(a, 0), (b, 0), (b, 1), (a, 1)]
                points = [place((0, d), tail_at(d)[2] + sign * (tail_at(d)[1] - 0.002 + v * np.interp(d, *zip(*fold)))) for d, v in spots]
                uvs = [(LAYOUT["fold"][0] + (d - 1.26) * W * DENSITY, LAYOUT["fold"][1] + 1 + v * 6) for d, v in spots]
                add(mesh, points, uvs, (1, 0, 0), island="fold", attrs=[(d, v) for d, v in spots], mirrored=far or sign > 0)
    if far:
        return
    d, length, half, angle = STING
    way = np.array([0, np.sin(np.radians(angle)) - 0.128, np.cos(np.radians(angle))]) * length * W    # the tail sinks away below it
    root = place((0, d), tail_at(d)[2] + tail_at(d)[1] - 0.002)
    for side in (1, -1):
        out = W * np.array([side * half, -0.003, 0])
        u, v = LAYOUT["sting"]
        points = [root, root + way, root + way + out * 0.55, root + out]
        add(model.mesh("tail_2"), points, [(u, v), (u + 38, v), (u + 38, v + 7), (u, v + 7)], (side, 1, 0), island="sting", attrs=[(0, 0), (1, 0), (1, 1), (0, 1)], mirrored=side < 0)


def add_pelvic(mesh, side, far=False):
    inner, outer = PELVIC
    at = (0, 1, 3) if far else range(4)
    for name, up, density in (("pelvic_top", 1, DENSITY), ("pelvic_under", -1, UNDER_DENSITY)):
        spot = lambda p: (LAYOUT[name][0] + 1 + (p[0] - 0.025) * W * density, LAYOUT[name][1] + 1 + (p[1] - 0.780) * W * density)
        height = lambda p, i: p[2] if up > 0 else min(p[2], 0.004 if i < 3 and p in inner else p[2])
        for i, j in zip(at, list(at)[1:]):
            corners = [(inner[i], i), (outer[i], i), (outer[j], j), (inner[j], j)]
            add(mesh, [place(p, height(p, k), side) for p, k in corners], [spot(p) for p, _ in corners], (0, up, 0), island=name, attrs=[(p[0], p[1]) for p, _ in corners], mirrored=far or side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, place((0, 0.70), 0.017))
    body = model.bone("body", "root", place((0, 0.42), 0.031))
    for side, name in ((-1, "left"), (1, "right")):
        for key, _ in PIECES:
            parent = f"wing_{name}_{key[0]}" if key.endswith("tip") else "body"
            model.bone(f"wing_{name}_{key}", parent, hinge_point(PIVOTS[key], side))
        model.bone(f"pelvic_{name}", "body", place((0.045, 0.80), 0.017, side))
    parent = "body"
    for name, first, *_ in TAIL_BONES:
        d = TAIL[first][0]
        model.bone(name, parent, place((0, d), tail_at(d)[2]))
        parent = name

    add_body(body)
    for side, name in ((-1, "left"), (1, "right")):
        add_wing(model, side)
        add_eye(body, side)
        add_pelvic(model.mesh(f"pelvic_{name}"), side)
    add_tail(model)
    add_far(model)
    return model


def add_far(model):
    """The version seen from afar: the same outline and texels with fewer steps, without tongues and sting."""
    body = model.far["body"] = Mesh()
    add_body(body, far=True)
    coarse = {"1": [(F, F), (B1, R1)], "1_tip": [(B1, r) for r in (R1, RIM["R1-R2"][2], R2)], "2": [(EDGE_2[0], R2), (EDGE_2[2], R2), (B2, R2)],
              "2_tip": [(B2, r) for r in (R2, RIM["R2-R3"][2], R3)], "3": [(B2, R3), (B3, R3)], "3_tip": [(B3, r) for r in (R3, RIM["R3-R4"][2], R4)]}
    for side, name in ((-1, "left"), (1, "right")):
        for key, spokes in coarse.items():
            mesh = model.far[f"wing_{name}_{key}"] = Mesh()
            add_wing_piece(mesh, spokes, side, (0.0, 0.62, 1.0), far=True)
        add_eye(body, side, far=True)
        mesh = model.far[f"pelvic_{name}"] = Mesh()
        add_pelvic(mesh, side, far=True)
    add_tail(model, far=True)


# ---------------------------------------------------------------------------------------------
# Colours

SAND, OLIVE, DEEP, PALE = (167, 158, 129), (153, 145, 103), (108, 98, 74), (198, 189, 162)
YELLOW, OCHRE, ROSE = (172, 146, 76), (150, 123, 68), (190, 159, 126)
TAIL_ROOT = (166, 156, 127)
WHITE, FRINGE = (236, 232, 226), (134, 118, 98)


def paint_top(x, d):
    """Plain and unspotted. The game's light leaves everything that faces up equally bright, so the dome is painted: its flanks are
    darker, its crest lighter. Rays of the wings, a rosy yellowish border and the yellow round the eyes keep the rest alive."""
    distance, _ = rim_distance(x, d)
    ax = np.abs(x)
    broad, middle, fine = noise(x * 9 + 7, d * 9, 3), noise(x * 34 + 9, d * 34, 5), noise(x * 120 + 3, d * 120, 7)
    colour = mix(np.broadcast_to(np.array(SAND, float), (*x.shape, 3)), OLIVE, 0.65 * step(0.25, 0.80, broad))
    # The border: a wide rosy glow inside the rim, strongest at the corners and behind.
    colour = mix(colour, ROSE, 0.70 * step(0.150, 0.045, distance) * step(0.10, 0.30, ax) * (0.55 + 0.45 * step(0.3, 0.7, middle)))
    reach = 0.016  # wide, for soft transitions
    slope = np.hypot(top_at(ax + reach, d) - top_at(np.abs(ax - reach), d), top_at(x, d + reach) - top_at(x, d - reach)) / (2 * reach)
    colour = colour * (1.06 - 0.34 * step(-0.10, 0.25, d) * np.clip(slope / 0.80, 0, 1))[..., None]
    colour = mix(colour, PALE, 0.45 * step(0.085, 0.138, top_at(x, d)))
    # The muscles of the wings swell beside the trunk, with a shallow furrow between them.
    furrow = np.abs(ax - np.interp(d, [0.34, 0.60, 0.80], [0.150, 0.118, 0.070]))
    colour = mix(colour, DEEP, 0.42 * step(0.030, 0.0, furrow) * step(0.32, 0.44, d) * step(0.86, 0.76, d))
    colour = mix(colour, PALE, 0.26 * step(0.055, 0.0, np.abs(distance - 0.150)) * step(0.19, 0.25, ax))
    # Rays of cartilage fan out from the trunk to the rim.
    angle = np.arctan2(d - 0.46, ax - 0.05)
    ray = 0.5 + 0.5 * np.sin(angle * 58)
    colour = mix(colour, DEEP, 0.17 * ray * step(0.19, 0.26, ax) * step(0.17, 0.08, distance))
    colour = mix(colour, PALE, 0.10 * step(0.62, 0.82, fine) + 0.10 * step(0.60, 0.85, middle))
    colour = mix(colour, DEEP, 0.10 * step(0.36, 0.18, fine))
    # Head: paler snout, soft hollows round the eyes and spiracles.
    colour = mix(colour, PALE, 0.30 * step(1.0, 0.2, np.hypot(x / 0.07, (d - 0.075) / 0.065)))
    colour = mix(colour, DEEP, 0.34 * step(1.0, 0.2, np.hypot((ax - 0.102) / 0.060, (d - 0.250) / 0.080)))
    # A ragged ochre cloud round the front and the outer side of the eye and spiracle, fading out everywhere.
    ragged = 0.80 * (noise(ax * 38 + 21, d * 38, 17) - 0.5) + 0.60 * (noise(ax * 90 + 4, d * 90, 19) - 0.5)
    before = np.hypot((ax - 0.102) / 0.050, (d - 0.180) / 0.036)
    outside = np.hypot((ax - 0.128) / 0.026, (d - 0.232) / 0.056)
    cloud = np.minimum(before, outside) + ragged
    stain = mix(np.broadcast_to(np.array(YELLOW, float), colour.shape), OCHRE, 0.7 * step(0.40, 0.80, middle))
    lid = np.hypot((ax - 0.084) / 0.030, (d - 0.216) / 0.042)      # stays free of it: olive skin
    colour = mix(colour, stain, 0.80 * step(1.15, 0.35, cloud) * step(0.75, 1.15, lid))
    colour = mix(colour, (118, 109, 76), 0.55 * step(1.25, 0.55, lid))
    # The game darkens the steep outer foot of the swelling; paint evens that out.
    colour = colour * (1 + 0.10 * step(1.0, 0.3, np.hypot((ax - 0.112) / 0.028, (d - 0.178) / 0.026)))[..., None]
    # The spiracle: a slanting oval hole with a soft edge, its hind wall a little lighter.
    across, along = (ax - 0.108) * 0.90 - (d - 0.266) * 0.44, (ax - 0.108) * 0.44 + (d - 0.266) * 0.90
    hole = np.hypot(across / 0.0165, along / 0.0290)
    colour = mix(colour, (60, 52, 40), 0.55 * step(1.55, 0.95, hole))
    colour = mix(colour, mix(np.broadcast_to(np.array((26, 23, 21), float), colour.shape), (74, 67, 54), step(0.004, 0.020, along)), step(1.05, 0.70, hole))
    # A few low tubercles on the midline over the shoulders.
    for spot in (0.402, 0.424, 0.455, 0.499):
        colour = mix(colour, (214, 204, 176), 0.55 * step(1.3, 0.5, np.hypot(x / 0.005, (d - spot) / 0.006)))
    colour = mix(colour, TAIL_ROOT, step(0.815, 0.865, d) * step(0.060, 0.045, ax))
    # The very rim: a dusky line and outside of it the pale edge.
    colour = mix(colour, DEEP, 0.30 * step(0.024, 0.014, distance) * step(0.86, 0.80, d))
    return mix(colour, (212, 196, 162), 0.75 * step(0.011, 0.006, distance) * step(0.070, 0.100, np.where(d > 0.6, ax, 1)))


def paint_under(x, d):
    """White with a dusky edge. Nostrils with the flap of skin between them, a small mouth, five pairs of gill slits."""
    distance, where = rim_distance(x, d)
    wavy = 0.034 + 0.018 * noise(where * 60, where * 0, 11) + 0.012 * step(0.2, 0.5, d)
    colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (218, 208, 196), 0.6 * noise(x * 14, d * 14, 13))
    colour = mix(colour, (212, 196, 178), 0.45 * step(0.13, 0.04, distance))
    colour = mix(colour, FRINGE, 0.80 * step(wavy, wavy * 0.45, distance) * step(0.88, 0.82, d))
    # rounded belly: a soft shadow along the edge of the trunk
    colour = mix(colour, (198, 186, 174), 0.5 * step(0.024, 0.0, np.abs(x - np.interp(d, [0.10, 0.27, 0.55, 0.80], [0.10, 0.158, 0.140, 0.055]))) * step(0.06, 0.12, d))
    flap = np.maximum(np.abs(x) - 0.036, np.abs(d - 0.150) - 0.013)
    colour = mix(colour, (224, 210, 200), 0.8 * step(0.002, -0.003, flap))
    colour = mix(colour, (164, 138, 126), 0.8 * (np.abs(d - 0.164) < 0.0025) * (x < 0.036))
    nostril = np.hypot((x - 0.043) / 0.010, (d - 0.140 - (x - 0.043) * 0.7) / 0.0075)
    colour = mix(colour, (84, 62, 58), step(1.25, 0.85, nostril))
    mouth, _ = paintkit.polyline_distance(x, d, [(0.0, 0.180), (0.015, 0.177), (0.030, 0.180), (0.040, 0.187)])
    colour = mix(colour, (206, 172, 160), 0.8 * step(0.013, 0.006, mouth))
    colour = mix(colour, (70, 44, 44), step(0.0060, 0.0036, mouth))
    for i in range(5):
        cx, cd = 0.120 - 0.0095 * i + (0.004 if i == 0 else 0), 0.250 + 0.028 * i
        slit, _ = paintkit.polyline_distance(x, d, [(cx - 0.013, cd - 0.003), (cx, cd + 0.002), (cx + 0.013, cd - 0.004)])
        colour = mix(colour, (200, 180, 170), 0.8 * step(0.010, 0.005, slit))
        colour = mix(colour, (140, 112, 106), step(0.0040, 0.0022, slit))
    vent = np.hypot(x / 0.008, (d - 0.800) / 0.020)
    return mix(colour, (170, 140, 130), 0.8 * step(1.2, 0.7, vent))


def paint_tail(attrs):
    """Pale and greyish at the root, dark from the sting on, black at the end."""
    d, girth = attrs[..., 0], attrs[..., 1]
    speck = noise(d * 110, girth * 8, 21)
    colour = ramp(d, [0.80, 0.90, 1.05, 1.20, 1.36, 1.55, 1.90], [TAIL_ROOT, (162, 153, 127), (140, 134, 116), (104, 100, 91), (66, 63, 60), (46, 44, 44), (36, 34, 36)])
    colour = mix(colour, PALE, 0.18 * step(0.62, 0.85, speck) * step(1.4, 1.1, d))
    # a dark line on the back and paler flanks
    colour = mix(colour, colour * ramp(girth, [0.0, 0.14, 0.30, 0.55, 1.0], [[0.86], [0.94], [1.10], [0.92], [0.90]]), step(0.88, 1.02, d))
    belly = ramp(d, [0.80, 1.1, 1.3, 1.45], [WHITE, (220, 214, 204), (140, 132, 122), (54, 51, 50)])
    return mix(colour, belly, step(0.62, 0.76, girth))


def paint_eye(attrs):
    """A small golden iris with a dark pupil under a heavy lid, set into the skin of the back at that place."""
    a, b = attrs[..., 0], attrs[..., 1]
    level, rise, _ = eye_axes()
    spot = eye_centre() / W + EYE["radius"] / EYE_REACH * (a[..., None] * 1.18 * level + b[..., None] * 0.92 * rise)
    colour = paint_top(spot[..., 0], spot[..., 2] - SNOUT)
    ball = np.hypot(a / 1.15, b + 0.02)
    colour = mix(colour, (80, 70, 48), 0.6 * step(0.32, 0.22, ball))
    colour = np.where((ball < 0.225)[..., None], (122, 105, 62), colour)
    colour = np.where((np.hypot(a / 1.35, b + 0.01) < 0.150)[..., None], (16, 15, 18), colour)
    lid = b - 0.085 + 0.9 * a ** 2
    colour = mix(colour, (52, 44, 34), 0.8 * step(-0.050, -0.010, lid) * (ball < 0.25))       # shadow under the lid
    skin = paint_top(spot[..., 0], spot[..., 2] - SNOUT)
    colour = np.where((lid > 0)[..., None], skin * 0.96, colour)
    return np.where((np.maximum(np.abs(a + 0.065), np.abs(b - 0.015)) < 0.022)[..., None], (190, 196, 198), colour)


def paint_pelvic(attrs, under):
    x, d = attrs[..., 0], attrs[..., 1]
    edge, where = paintkit.polyline_distance(x, d, [p[:2] for p in PELVIC[1]] + [PELVIC[0][3][:2]])
    ray = 0.5 + 0.5 * np.sin(np.arctan2(x - 0.03, d - 0.76) * 46)
    if under:
        colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (206, 194, 184), 0.4 * ray)
        return mix(colour, FRINGE, 0.7 * step(0.013, 0.004, edge))
    colour = mix(np.broadcast_to(np.array(SAND, float), (*x.shape, 3)), DEEP, 0.22 * ray)
    colour = mix(colour, PALE, 0.22 * step(0.65, 0.85, noise(x * 125, d * 125, 41)))
    colour = mix(colour, (92, 80, 58), 0.45 * step(0.890, 0.850, d))   # shadow of the disc above
    return mix(colour, (196, 178, 146), 0.6 * step(0.011, 0.003, edge))


def paint_sting(attrs):
    """A pointed blade, its edge saw-toothed by the alpha of the texture."""
    s, v = attrs[..., 0], attrs[..., 1]
    tooth = (s * 38 / 4) % 1.0
    edge = np.interp(s, [0, 0.12, 0.6, 1.0], [0.75, 0.95, 0.80, 0.16]) - 0.20 * tooth * (s > 0.10)
    return ramp(v, [0.0, 0.4, 1.0], [(214, 202, 172), (190, 174, 142), (140, 122, 96)]), v <= edge


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    plans = {
        "top": lambda: paint_top((xs - LAYOUT["top"][0]) / (W * DENSITY) - 0.5, (ys - LAYOUT["top"][1]) / (W * DENSITY)),
        "under": lambda: paint_under(np.maximum(0, (xs - LAYOUT["under"][0]) / (W * UNDER_DENSITY)), (ys - LAYOUT["under"][1]) / (W * UNDER_DENSITY)),
    }
    for name, painter in plans.items():
        mask = paintkit.coverage([face for face in faces if face.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = painter()[mask]
        alpha |= mask
    painters = {"tail": paint_tail, "eye": paint_eye, "pelvic_top": lambda a: paint_pelvic(a, False), "pelvic_under": lambda a: paint_pelvic(a, True),
                "fold": lambda a: ramp(a[..., 1], [0, 0.5, 1], [(66, 58, 52), (46, 42, 42), (34, 32, 34)])}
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
    """Moves both wings alike; `lift(phase)` gives the heights of R1 to R4 above their rest."""
    poses = {}
    for key, _ in PIECES:
        for name, mirror in (("right", (1, 1, 1)), ("left", (1, -1, -1))):
            def rotation(phase, key=key, mirror=mirror):
                if phase not in poses:
                    poses[phase] = wing_pose([W * height for height in lift(phase)])
                return poses[phase][key] * mirror
            clip.rotate(f"wing_{name}_{key}", rotation)


def travelling(phase, amplitudes, lag, mean=0.0):
    return [a * (mean + animkit.sine(phase, 1, lag * i)) for i, a in enumerate(amplitudes)]


def animations():
    clips = {}

    # At rest on the ground: the back rises a little with each breath, the rim stays down and ripples.
    idle = animkit.Clip(3.6, 36)
    breath = lambda phase: 0.0035 * (1 - np.cos(2 * np.pi * phase))
    idle.track("body", "position", lambda phase: (0, W * breath(phase), 0))
    wave(idle, lambda phase: [-breath(phase) + a * (1 + animkit.sine(phase, 1, 90 * i)) for i, a in enumerate((0.002, 0.006, 0.007, 0.0035))])
    for index, amplitude in enumerate((0.4, 0.8, 1.4, 2.4, 3.6)):
        idle.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (0, a * animkit.sine(phase, 1, 50 * i), 0))
    clips["idle"] = idle

    # Swimming, one wave a second; the tail trails behind.
    swim = animkit.Clip(1.0, 32)
    wave(swim, lambda phase: travelling(phase, (0.048, 0.112, 0.088, 0.030), 68, 0.12))
    swim.track("body", "position", lambda phase: (0, 0.007 * W * animkit.sine(phase, 1, 230), 0))
    swim.rotate("body", lambda phase: (0.8 * animkit.sine(phase, 1, 150), 0, 0))
    for index, amplitude in enumerate((1.4, 1.4, 1.8, 2.2, 2.6)):
        swim.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (a * animkit.sine(phase, 1, 200 + 45 * i), 0, 0))
    for name in ("left", "right"):
        swim.rotate(f"pelvic_{name}", lambda phase: (-2 + 2 * animkit.sine(phase, 1, 250), 0, 0))
    clips["swim"] = swim

    # Fleeing: two and a half waves a second, higher ones.
    dart = animkit.Clip(0.4, 24)
    wave(dart, lambda phase: travelling(phase, (0.062, 0.140, 0.108, 0.038), 68, 0.12))
    dart.track("body", "position", lambda phase: (0, 0.011 * W * animkit.sine(phase, 1, 230), 0))
    dart.rotate("body", lambda phase: (1.6 * animkit.sine(phase, 1, 150), 0, 0))
    for index, amplitude in enumerate((2.2, 2.2, 2.8, 3.4, 4.0)):
        dart.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (a * animkit.sine(phase, 1, 200 + 45 * i), 0, 0))
    for name in ("left", "right"):
        dart.hold(f"pelvic_{name}", "rotation", (-2, 0, 0))
    clips["dart"] = dart

    # On land it lies on its belly, slaps the rim on the ground and strikes with the tail over its back.
    flop = animkit.Clip(1.6, 40)
    slap = lambda phase, lag: max(0.0, animkit.sine(phase, 3, lag)) ** 0.8 * (1.0 - 0.45 * (0.5 - 0.5 * np.cos(2 * np.pi * phase)))
    wave(flop, lambda phase: [a * slap(phase, 35 * i) for i, a in enumerate((0.056, 0.130, 0.102, 0.027))])
    flop.track("body", "position", lambda phase: (0, 0.015 * W * slap(phase, 40), 0))
    strike = lambda phase, lag: 0.5 - 0.5 * np.cos(2 * np.pi * phase - np.radians(lag))
    for index, (low, high, sideways) in enumerate(((10, 24, 7), (16, 34, 6), (24, 48, 8), (24, 46, 10), (16, 34, 12))):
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", ray.json(bounds=(1.5, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(ray) if args.layout else paint(ray)))
