"""Builds the undulate ray (Raja undulata): model, texture and animations.

    python tools/species/undulate_ray.py [--layout]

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

Measured from photos taken from above and from the side, all of living animals; the underside from one washed ashore.
A skate like the thornback, but its wings are rounded, its snout is blunter, its tail more slender, and it has no bucklers.
Its mark are long dark wavy bands with a row of small white dots along both edges.
"""
import argparse
from functools import lru_cache

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "undulate_ray"
WIDTH, HEIGHT = 512, 256
W = 8.0              # width of the disc
SNOUT = -0.70        # z of the snout
DENSITY = 33.6       # texels per unit of the back
UNDER_DENSITY = 33.6 # and of the white side, of which only one half is painted
EYE_DENSITY = 44

# ---------------------------------------------------------------------------------------------
# The disc from above: a diamond with a blunt snout, swelling front edges, widely rounded wing tips and a rounded hind edge.

F, R1, R2, R3, R4 = (0.090, 0.056), (0.290, 0.172), (0.500, 0.430), (0.370, 0.655), (0.115, 0.736)
B1, B2, B3 = (0.150, 0.235), (0.150, 0.480), (0.075, 0.680)
NOSE = (0.022, 0.010)
RIM = {  # what lies on the rim between those points
    "F-R1": [F, (0.190, 0.111), R1],
    "R1-R2": [R1, (0.382, 0.234), (0.442, 0.286), (0.477, 0.332), (0.494, 0.380), R2],
    "R2-R3": [R2, (0.496, 0.490), (0.476, 0.548), (0.434, 0.604), R3],
    "R3-R4": [R3, (0.285, 0.710), (0.200, 0.739), R4],
}
OUTLINE = [(0.0, 0.0), NOSE, *RIM["F-R1"], *RIM["R1-R2"][1:], *RIM["R2-R3"][1:], *RIM["R3-R4"][1:], B3]
EDGE_1 = [F, (0.120, 0.1455), B1]      # the edge of the body, along which the wings hinge
EDGE_2 = [B1, (0.150, 0.315), (0.150, 0.395), B2]
EDGE_3 = [B2, (0.1125, 0.580), B3]
BODY_END = (0.0424, 0.750)    # upper corner of the first ring of the tail, which has the same shape
BODY_EDGE = [*EDGE_1, *EDGE_2[1:], *EDGE_3[1:], BODY_END]
ACROSS = (0.0, 0.36, 0.70, 1.0)    # lines of the back, as shares of the way from the midline to that edge

UNDER_Y, RIM_Y = 0.005, 0.008
RIDGE = [(0, 0.008), (0.05, 0.027), (0.10, 0.049), (0.16, 0.077), (0.22, 0.096), (0.30, 0.105), (0.38, 0.104), (0.48, 0.094), (0.58, 0.081), (0.68, 0.069), (0.78, 0.061)]
BUMP = [(0, 0.09), (0.05, 0.10), (0.10, 0.120), (0.22, 0.145), (0.34, 0.145), (0.48, 0.122), (0.58, 0.098), (0.68, 0.076), (0.78, 0.062)]   # half width of the thick body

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
LEVELS = (0.0, 0.32, 0.70, 1.0)     # along a spoke
TONGUE = 0.034                      # how far a piece reaches into the next

# ---------------------------------------------------------------------------------------------
# Tail: d, half width, half height, height of its middle. Slender, a little flattened, somewhat longer than the disc.
TAIL = [(0.750, 0.0480, 0.0290, 0.0340), (0.820, 0.0410, 0.0265, 0.0320), (0.930, 0.0340, 0.0230, 0.0290), (1.080, 0.0275, 0.0190, 0.0250),
        (1.230, 0.0220, 0.0155, 0.0210), (1.400, 0.0140, 0.0105, 0.0155), (1.560, 0.0022, 0.0028, 0.0080)]
TAIL_BONES = [("tail_1", 0, 2, 6), ("tail_2", 2, 3, 6), ("tail_3", 3, 4, 6), ("tail_4", 4, 5, 6), ("tail_5", 5, 6, 4)]  # first and last station, corners
TAIL_START = 0.675            # the d at which its texture begins: the sleeve of the first piece

# The row of thorns on the midline and the two dorsal fins are one upright sheet, cut out by the alpha of the texture.
CREST_START, CREST_HIGH, CREST_SUNK = 0.310, 0.050, 0.005
CREST_DENSITY = 31.5
THORNS = [(0.334, 11), (0.366, 13), (0.392, 10), (0.470, 11), (0.512, 13), (0.548, 11), (0.590, 14), (0.624, 12), (0.664, 14), (0.698, 12), (0.733, 15), (0.768, 14),
          (0.806, 16), (0.842, 14), (0.880, 16), (0.917, 14), (0.955, 16), (0.992, 13), (1.030, 15), (1.068, 14), (1.105, 15), (1.142, 12), (1.180, 14), (1.216, 12),
          (1.250, 11), (1.376, 11), (1.392, 9)]   # d of the point, height in thousandths; one or two stand between the fins
DORSALS = [((1.274, 0.0), (1.300, 0.032), (1.323, 0.046), (1.347, 0.045), (1.357, 0.031), (1.350, 0.0)),
           ((1.412, 0.0), (1.437, 0.030), (1.459, 0.043), (1.481, 0.042), (1.490, 0.028), (1.483, 0.0))]     # their outlines: d and height
CREST_LEAN = 0.30            # hardly to be seen, but the game's light leaves upright sheets dark
SIDE_WIDTH = 0.016           # of the fold of skin along each side of the tail

PELVIC = [[(0.030, 0.665, 0.021), (0.036, 0.735, 0.021), (0.040, 0.800, 0.0160), (0.062, 0.872, 0.0080)],      # along the tail
          [(0.090, 0.675, 0.007), (0.148, 0.748, 0.007), (0.156, 0.815, 0.0070), (0.118, 0.868, 0.0070)]]     # outer edge

EYE = dict(at=(0.064, 0.205), look=(0.80, 0.56, -0.22), radius=0.0215, rise=0.025)
EYE_REACH = 0.32                   # of its rim on the texture
SWELLING = [(0.30, 0.84), (0.66, 0.30), (1.0, 0.0)]     # from the eye to the foot of the swelling: way, and share of the height left

LAYOUT = {"top": (2, 2), "under": (274, 2), "tail": (2, 207), "crest": (190, 225), "side": (216, 244), "pelvic_top": (414, 2), "pelvic_under": (460, 2), "eye": (414, 68)}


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
    return RIM_Y + 0.056 * (1 - (1 - np.clip(distance / 0.30, 0, 1)) ** 1.5)


def top_at(x, d):
    """Height of the back above the ground: the wing, and on it the low dome of the body."""
    x, d = np.abs(np.asarray(x, float)), np.asarray(d, float)
    wing, middle = flesh(rim_distance(x, d)[0]), flesh(rim_distance(np.zeros_like(x), d)[0])
    share = np.clip(x / np.interp(d, *zip(*BUMP)), 0, 1)
    wing = wing + np.interp(d, [0.61, 0.690, 0.750], [0, 0.0050, 0.013]) * step(0.04, 0.08, x)  # where it lies on the pelvic fins
    return wing + (np.interp(d, *zip(*RIDGE)) - middle) * (1 - share ** 2) ** 1.3


def rim_height(p):
    """The rim lies on the ground, but its hind corners lie on the pelvic fins."""
    return float(np.interp(p[0], [0.115, 0.200, 0.285], [0.0165, 0.0115, RIM_Y])) if p[1] > 0.62 else RIM_Y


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
            # Shorter where the wing is thin, or it would show on the other side. R3 bends most and needs more.
            thin, last = (0.034, 0.021) if r == R3 else (0.030, 0.020)
            reached = [tuple(np.add(p, across * reach)) for p, reach in zip(line, (0.048, 0.044, thin, last) if r == R3 else (0.026, TONGUE, thin, last))]
            beside = {("1_tip", 0): RIM["F-R1"][-2], ("1_tip", -1): RIM["R2-R3"][1], ("2_tip", 0): RIM["R1-R2"][-2], ("2_tip", -1): RIM["R3-R4"][1], ("3_tip", 0): RIM["R2-R3"][-2]}
            reached[-1] = shifted(shifted(r, beside[key, end], last), b, 0.008)
            add_tongue(mesh, line, reached, side)
            # A tilted wedge draws its thick inner corner away from the body: a flap below the body's skin follows it.
            inner = [shifted(p, r, -0.026) for p in (reached[0], b)]
            low = top_y(b) - 0.004
            heights = [min(low, float(top_at(*reached[0])) - 0.004), low, low]
            if b == B3:  # the back is thin here and rises steeply: the flap follows it, or it would come out of the belly
                heights = [skin_height(*p) - 0.006 for p in (reached[0], *inner)]
            add_top(mesh, [b, reached[0], *inner], side, [top_y(b), *heights])
            below = [tuple(np.add(b, across * 0.034)), shifted(shifted(r, beside[key, end], last + 0.004), b, 0.007)]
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
        rows = [[(0.0, 0.10), F], [(0.0, 0.235), (0.075, 0.235), B1], [(0.0, 0.395), (0.080, 0.395), (0.150, 0.395)], [(0.0, 0.480), (0.080, 0.480), B2], [(0.0, 0.680), B3], [(0.0, 0.750), BODY_END]]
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
        if not far:  # a slope before the upright wall, which the light leaves dark
            slope = [(B3, top_y(B3), 0), (BODY_END, top_y(BODY_END), 0), (BODY_END, 0.017, 0.013), (B3, 0.017, 0.010)]
            add(mesh, [place((p[0] + out, p[1]), y, side) for p, y, out in slope], [top_uv(p, side) for p, *_ in slope], (side, 1, 0), island="top", mirrored=True)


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
    return LAYOUT["tail"][0] + (d - TAIL_START) * W * DENSITY, LAYOUT["tail"][1] + 1 + way * DENSITY


def add_tail(model, far=False):
    for name, first, last, corners in TAIL_BONES:
        mesh = model.far.setdefault(name, Mesh()) if far else model.mesh(name)
        corners = 4 if far else corners
        stations = [TAIL[first][0], TAIL[last][0]] if far else [s[0] for s in TAIL[first:last + 1]]
        rings = [(d, *tail_ring(d, corners)) for d in stations]
        if not far:  # a sleeve inside the piece before, which fills the gap when the joint bends
            wide = tail_at(stations[0])[0]
            rings.insert(0, (stations[0] - 1.3 * wide, tail_ring(stations[0], corners, 0.45 if first == 0 else 0.72)[0] - (0, 0, 1.3 * wide * W), rings[0][2]))
        for (d0, p0, w0), (d1, p1, w1) in zip(rings, rings[1:]):
            for k in range(len(p0) - 1):
                points = [p0[k], p1[k], p1[k + 1], p0[k + 1]]
                spots = [(d0, w0[k], w0), (d1, w1[k], w1), (d1, w1[k + 1], w1), (d0, w0[k + 1], w0)]
                middle = np.mean([p0[0], p0[-1], p1[0], p1[-1]], axis=0)
                for side in (1, -1):
                    turned = [p * (side, 1, 1) for p in points]
                    add(mesh, turned, [tail_uv(d, w) for d, w, _ in spots], np.mean(turned, axis=0) - middle, island="tail",
                        attrs=[(d, w / ring[-1]) for d, w, ring in spots], mirrored=far or side < 0)


def add_strip(mesh, spots, island, points, outward, **more):
    """A face of an upright or level sheet: `spots` are (d, height) on the texture, `points` their places."""
    left, top = LAYOUT[island]
    density = CREST_DENSITY if island == "crest" else DENSITY
    start = CREST_START if island == "crest" else TAIL[0][0]
    uvs = [(left + (d - start) * W * density, top + (CREST_HIGH - h if island == "crest" else h) * W * density) for d, h in spots]
    add(mesh, points, uvs, outward, island=island, attrs=spots, **more)


def add_crest(model, far=False):
    """The thorns of the midline, on the back and on the tail, and the dorsal fins."""
    pick = lambda name: model.far[name] if far else model.mesh(name)
    stations = [CREST_START] + [d for _, d in BODY_EDGE if d > CREST_START + 0.01]
    runs = [] if far else [("body", a, b, 0.023) for a, b in zip(stations, stations[1:])]
    for name, first, last, _ in TAIL_BONES:
        if not far or name in ("tail_4", "tail_5"):
            runs.append((name, TAIL[first][0], TAIL[last][0], CREST_HIGH if name in ("tail_4", "tail_5") else 0.023))
    for name, a, b, high in runs:
        foot = lambda d: skin_height(0, d) if name == "body" else tail_at(d)[2] + tail_at(d)[1]
        spots = [(a, -CREST_SUNK), (b, -CREST_SUNK), (b, high), (a, high)]
        add_strip(pick(name), spots, "crest", [place((0.004 - CREST_LEAN * h, d), foot(d) + h) for d, h in spots], (1, 1, 0), mirrored=far)


def add_sides(model):
    """The low fold along each side of the tail, pale and smooth."""
    for name, first, last, _ in TAIL_BONES:
        a, b = TAIL[first][0], TAIL[last][0]
        for side in (1, -1):
            spots = [(a, 0), (b, 0), (b, SIDE_WIDTH), (a, SIDE_WIDTH)]
            points = [place((tail_at(d)[0] * 0.86 + h, d), tail_at(d)[2] + tail_at(d)[1] * 0.10, side) for d, h in spots]
            add_strip(model.mesh(name), spots, "side", points, (0, 1, 0), mirrored=side < 0)


def add_pelvic(mesh, side, far=False):
    inner, outer = PELVIC
    at = (0, 1, 3) if far else range(4)
    for name, up, density in (("pelvic_top", 1, DENSITY), ("pelvic_under", -1, UNDER_DENSITY)):
        spot = lambda p: (LAYOUT[name][0] + 1 + (p[0] - 0.028) * W * density, LAYOUT[name][1] + 1 + (p[1] - 0.662) * W * density)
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
        model.bone(f"pelvic_{name}", "body", place((0.045, 0.68), 0.015, side))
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
    add_crest(model)
    add_sides(model)
    add_far(model)
    return model


def add_far(model):
    """The version seen from afar: the same outline and texels with fewer steps, without tongues and thorns."""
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
    add_crest(model, far=True)


# ---------------------------------------------------------------------------------------------
# Colours

BASE, OLIVE, GREY = (170, 148, 112), (156, 141, 104), (146, 135, 116)
DEEP, PALE, SNOUT_SKIN = (100, 86, 60), (194, 178, 138), (188, 184, 172)
BAND, DOT, LARGE = (66, 52, 36), (240, 236, 220), (232, 226, 204)
WHITE, FRINGE = (238, 235, 229), (150, 142, 132)

# The dark bands of one side, places (x, d) along each and its half width in thousandths. Those of the other side are bent a little differently.
BANDS = [
    ([(0.165, 0.160), (0.225, 0.186), (0.285, 0.230), (0.345, 0.262), (0.395, 0.318), (0.425, 0.385)], 8),     # along the front edge
    ([(0.108, 0.292), (0.150, 0.300), (0.182, 0.262), (0.232, 0.270), (0.278, 0.312), (0.335, 0.330), (0.366, 0.386), (0.412, 0.440), (0.420, 0.510)], 10),
    ([(0.278, 0.312), (0.292, 0.362), (0.326, 0.408)], 8),
    ([(0.046, 0.318), (0.086, 0.345), (0.108, 0.392), (0.156, 0.398), (0.186, 0.358), (0.236, 0.356)], 12),    # the thick one on the shoulder
    ([(0.108, 0.392), (0.114, 0.440), (0.090, 0.480)], 9),
    ([(0.150, 0.452), (0.156, 0.512), (0.196, 0.556), (0.250, 0.552), (0.292, 0.508), (0.338, 0.498), (0.372, 0.540), (0.376, 0.600)], 10),  # round the eye-spot
    ([(0.082, 0.540), (0.112, 0.590), (0.160, 0.612), (0.208, 0.640), (0.262, 0.622), (0.306, 0.640)], 9),
    ([(0.036, 0.440), (0.052, 0.492), (0.040, 0.548), (0.058, 0.604), (0.050, 0.668)], 7),
    ([(0.095, 0.196), (0.128, 0.200), (0.150, 0.232)], 7),      # from the eye outwards
]
BLOTCHES = [(0.448, 0.360, 0.016), (0.462, 0.452, 0.017), (0.440, 0.548, 0.016), (0.320, 0.585, 0.013), (0.128, 0.668, 0.014), (0.212, 0.690, 0.015), (0.120, 0.106, 0.015), (0.205, 0.142, 0.012)]
EYE_SPOT = (0.226, 0.462)


def bent(points, side, seed):
    """The places of a band, moved a little by chance, joined by a smooth curve of short steps."""
    points = [np.array([px + 0.034 * (paintkit.cell_random(i, side + 2, seed) - 0.5), pd + 0.034 * (paintkit.cell_random(i, side + 2, seed + 1) - 0.5)]) for i, (px, pd) in enumerate(points)]
    ends = [2 * points[0] - points[1], *points, 2 * points[-1] - points[-2]]
    curve = []
    for a, b, c, e in zip(ends, ends[1:], ends[2:], ends[3:]):
        for t in np.arange(6) / 6:
            curve.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3))
    return np.array([*curve, points[-1]])


@lru_cache(maxsize=None)
def bands(side):
    """The curves of one side with their half widths."""
    return [(bent(points, side, 90 + 2 * k), wide / 1000) for k, (points, wide) in enumerate(BANDS)]


def dots(side):
    """The small white dots: a row along each edge of every band, where no other band lies."""
    result = []
    for k, (curve, wide) in enumerate(bands(side)):
        way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
        for edge in (1, -1):
            for i, s in enumerate(np.arange(0.006 if edge > 0 else 0.014, way[-1], 0.0175)):
                here, ahead = [np.array([np.interp(q, way, curve[:, 0]), np.interp(q, way, curve[:, 1])]) for q in (s - 0.004, s + 0.004)]
                along = unit(ahead - here)
                off = wide * band_width(s / way[-1]) + 0.0058 + 0.003 * paintkit.cell_random(i, k * 2 + edge, 120 + side)
                spot = (here + ahead) / 2 + edge * off * np.array([-along[1], along[0]])
                near = min(paintkit.polyline_distance(spot[0], spot[1], [tuple(p) for p in other])[0] - w for j, (other, w) in enumerate(bands(side)) if j != k)
                if near > 0.004 and spot[0] > 0.012 and all(np.hypot(*(spot - q)) > 0.011 for q in result):
                    result.append(spot)
    return result


def band_width(share):
    """Bands swell in the middle and run out thin."""
    return 0.45 + 0.75 * np.sin(np.pi * np.clip(share, 0, 1)) ** 0.7


def large_spots(side):
    """Larger white spots, scattered between the bands: place and radius."""
    result = []
    for i in range(420):
        a, b, c = [float(paintkit.cell_random(i, side + 2, 140 + k)) for k in range(3)]
        x, d, radius = 0.02 + 0.46 * a, 0.27 + 0.45 * b, 0.0066 + 0.0048 * c
        if rim_distance(x, d)[0] < 0.028 or np.hypot(x - EYE_SPOT[0], d - EYE_SPOT[1]) < 0.062 or (x < 0.05 and d > 0.62):
            continue
        if min(paintkit.polyline_distance(x, d, [tuple(p) for p in curve])[0] - wide for curve, wide in bands(side)) < radius + 0.010:
            continue
        if all(np.hypot(x - px, d - pd) > 0.050 for px, pd, _ in result):
            result.append((x, d, radius))
    return result + [(0.215, 0.215, 0.0085), (0.128, 0.150, 0.0065), (0.172, 0.222, 0.0075), (0.020, 0.262, 0.0060)]


def paint_top(x, d):
    """Yellowish to grey-brown with the dark bands, their dots and larger spots. The game's light leaves everything that faces up
    equally bright, so the dome is painted: its flanks are darker, its crest lighter."""
    distance, _ = rim_distance(x, d)
    ax = np.abs(x)
    broad, middle, fine = noise(x * 8 + 17, d * 8, 3), noise(x * 24 + 5, d * 24, 5), noise(x * 100 + 3, d * 100, 7)
    colour = mix(np.broadcast_to(np.array(BASE, float), (*x.shape, 3)), GREY, 0.75 * step(0.30, 0.80, broad))
    colour = mix(colour, OLIVE, 0.6 * step(0.50, 0.20, broad))
    colour = mix(colour, PALE, 0.32 * step(0.50, 0.80, middle))
    colour = mix(colour, DEEP, 0.18 * step(0.46, 0.18, middle))
    reach = 0.014  # wide, for soft transitions
    slope = np.hypot(top_at(ax + reach, d) - top_at(np.abs(ax - reach), d), top_at(x, d + reach) - top_at(x, d - reach)) / (2 * reach)
    colour = colour * (1.06 - 0.28 * step(-0.10, 0.22, d) * np.clip(slope / 0.80, 0, 1))[..., None]
    colour = mix(colour, PALE, 0.22 * step(0.068, 0.105, top_at(x, d)))
    # The muscles of the wings swell beside the trunk, with a shallow furrow between them.
    furrow = np.abs(ax - np.interp(d, [0.30, 0.50, 0.68], [0.136, 0.108, 0.068]))
    colour = mix(colour, DEEP, 0.26 * step(0.024, 0.0, furrow) * step(0.29, 0.40, d) * step(0.74, 0.64, d))
    # Rays of cartilage show through the thin skin near the rim, most of all behind.
    ray = 0.5 + 0.5 * np.sin(np.arctan2(d - 0.38, ax - 0.05) * 62)
    colour = mix(colour, DEEP, 0.24 * ray * step(0.085, 0.030, distance) * step(0.25, 0.50, d))
    colour = mix(colour, PALE, 0.10 * step(0.60, 0.85, fine))
    # The snout is pale grey and a little translucent on both sides of its stiff middle, along which a dark stripe runs from each eye.
    snout = step(0.200, 0.110, d + 0.22 * ax) * step(0.24, 0.12, ax)
    colour = mix(colour, SNOUT_SKIN, 0.75 * snout * step(0.012, 0.034, ax))
    stripe, _ = paintkit.polyline_distance(ax, d, [(0.050, 0.172), (0.034, 0.110), (0.018, 0.045)])
    colour = mix(colour, BAND, 0.60 * step(0.014, 0.004, stripe) * step(0.02, 0.06, d))
    ragged = 0.0045 * (noise(x * 60 + 11, d * 60, 63) - 0.5)
    for i, (px, pd, size) in enumerate(BLOTCHES):
        for side in (1, -1):
            a, b = [0.024 * (paintkit.cell_random(i, side + 2, 160 + k) - 0.5) for k in range(2)]
            away = np.hypot((ax - px - a) * 1.25, d - pd - b) + 1.5 * ragged
            colour = mix(colour, BAND, 0.46 * step(size * 1.25, size * 0.45, away) * (x * side > 0))
    for side in (1, -1):
        here = x * side > 0
        across = ax if side > 0 else -x
        # The eye-spot of the wing: a large pale oval in a dusky ring.
        away = np.hypot((across - EYE_SPOT[0]) / 0.027, (d - EYE_SPOT[1]) / 0.035) + 14 * ragged
        colour = mix(colour, DEEP, 0.55 * step(1.75, 1.35, away) * here)
        colour = mix(colour, (214, 204, 174), 0.90 * step(1.20, 0.95, away) * here)
        for curve, wide in bands(side):
            line, where = paintkit.polyline_distance(across, d, [tuple(p) for p in curve])
            share = where / np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()
            half = wide * band_width(share)
            colour = mix(colour, DEEP, 0.40 * step(half + 0.010, half, line + ragged) * here)      # a dusky seam
            colour = mix(colour, BAND, (0.66 + 0.24 * step(0.25, 0.65, noise(x * 22 + 31, d * 22, 65))) * step(half + 0.0022, half - 0.0015, line + ragged) * here)
        for px, pd, radius in large_spots(side):
            away = np.hypot(across - px, d - pd) / radius
            colour = mix(colour, DEEP, 0.35 * step(2.0, 1.4, away) * here)
            colour = mix(colour, LARGE, 0.92 * step(1.25, 0.85, away) * here)
        for px, pd in dots(side):
            colour = mix(colour, DOT, 0.90 * step(0.0056, 0.0030, np.hypot(across - px, d - pd)) * here)
    # The thorns along the midline stand on small pale bases.
    colour = mix(colour, DEEP, 0.30 * step(0.018, 0.008, ax) * step(0.29, 0.32, d))
    for at, size in THORNS:
        colour = mix(colour, (206, 190, 152), 0.80 * step(1.15, 0.75, np.hypot(x / 0.0065, (d - at + 0.004) / 0.0085)))
    # Head: soft hollows round the eyes, and small thorns before and behind them.
    ex, ed = EYE["at"]
    colour = mix(colour, DEEP, 0.32 * step(1.0, 0.2, np.hypot((ax - ex - 0.010) / 0.048, (d - ed - 0.024) / 0.062)))
    colour = mix(colour, (186, 172, 134), 0.60 * step(1.25, 0.60, np.hypot((ax - ex + 0.006) / 0.026, (d - ed - 0.002) / 0.036)))
    for px, pd in ((0.048, 0.164), (0.038, 0.240)):
        colour = mix(colour, DOT, 0.75 * step(1.2, 0.7, np.hypot(ax - px, d - pd) / 0.0060))
    # The spiracle: a slanting oval hole close behind the eye, its hind wall whitish.
    cx, cd = ax - ex - 0.014, d - ed - 0.050
    across, along = cx * 0.92 - cd * 0.39, cx * 0.39 + cd * 0.92
    colour = mix(colour, (210, 200, 176), 0.65 * step(1.65, 1.05, np.hypot(across / 0.0145, (along - 0.006) / 0.0215)))
    hole = np.hypot(across / 0.0100, along / 0.0160)
    colour = mix(colour, mix(np.broadcast_to(np.array((52, 44, 36), float), colour.shape), (120, 108, 88), step(0.004, 0.018, along)), step(1.05, 0.70, hole))
    colour = mix(colour, tail_skin(d, 0.45 * ax / 0.05), step(0.630, 0.740, d) * step(0.085, 0.045, ax))
    # The very rim is a clean white line.
    return mix(colour, (232, 228, 214), 0.92 * step(0.0090, 0.0050, distance) * step(0.070, 0.100, np.where(d > 0.6, ax, 1)))


def paint_under(x, d):
    """White with a dusky edge. Nostrils with the flap of skin between them, a small mouth, five pairs of gill slits."""
    distance, where = rim_distance(x, d)
    wavy = 0.026 + 0.016 * noise(where * 60, where * 0, 11) + 0.014 * step(0.2, 0.5, d)
    colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (222, 214, 204), 0.6 * noise(x * 14, d * 14, 13))
    colour = mix(colour, (216, 200, 186), 0.45 * step(0.11, 0.03, distance))
    colour = mix(colour, FRINGE, 0.70 * step(wavy, wavy * 0.45, distance) * step(0.76, 0.70, d))
    # the snout is translucent and greyish beside its stiff middle
    colour = mix(colour, (204, 192, 182), 0.55 * step(0.120, 0.050, d + 0.3 * x) * step(0.010, 0.026, x))
    # rounded belly: a soft shadow along the edge of the trunk
    colour = mix(colour, (200, 189, 177), 0.5 * step(0.024, 0.0, np.abs(x - np.interp(d, [0.08, 0.23, 0.48, 0.68], [0.09, 0.143, 0.128, 0.058]))) * step(0.05, 0.10, d))
    flap = np.maximum(np.abs(x) - 0.038, np.abs(d - 0.157) - 0.012)
    colour = mix(colour, (226, 212, 202), 0.8 * step(0.002, -0.003, flap))
    colour = mix(colour, (168, 142, 130), 0.8 * (np.abs(d - 0.1705) < 0.0028) * (x < 0.038))
    nostril = np.hypot((x - 0.046) / 0.011, (d - 0.145 - (x - 0.046) * 0.7) / 0.0080)
    colour = mix(colour, (86, 64, 60), step(1.25, 0.85, nostril))
    mouth, _ = paintkit.polyline_distance(x, d, [(0.0, 0.188), (0.018, 0.186), (0.036, 0.189), (0.048, 0.197)])
    colour = mix(colour, (208, 174, 162), 0.8 * step(0.014, 0.007, mouth))
    colour = mix(colour, (72, 46, 46), step(0.0066, 0.0040, mouth))
    for i in range(5):
        cx, cd = 0.116 - 0.0080 * i, 0.262 + 0.026 * i
        slit, _ = paintkit.polyline_distance(x, d, [(cx - 0.011, cd - 0.003), (cx, cd + 0.002), (cx + 0.011, cd - 0.004)])
        colour = mix(colour, (204, 184, 174), 0.8 * step(0.010, 0.005, slit))
        colour = mix(colour, (142, 114, 108), step(0.0046, 0.0026, slit))
    vent = np.hypot(x / 0.008, (d - 0.680) / 0.018)
    colour = mix(colour, (170, 140, 130), 0.8 * step(1.2, 0.7, vent))
    return mix(colour, WHITE, step(0.690, 0.740, d) * step(0.075, 0.055, x))    # as the tail that follows


def tail_skin(d, girth):
    """The colour of the back with dark saddles, irregular, and white dots on both sides of the midline."""
    d, girth = np.broadcast_arrays(np.asarray(d, float), np.asarray(girth, float))
    colour = ramp(d, [0.75, 1.0, 1.25, 1.56], [(158, 142, 106), (156, 140, 106), (148, 134, 104), (128, 116, 92)])
    colour = mix(colour, PALE, 0.30 * noise(d * 60, girth * 4, 23))
    way = (d - 0.70) / 0.105 + 0.8 * (noise(d * 20, girth * 2.0, 25) - 0.5)
    band = np.abs((way % 1.0) - 0.5)
    colour = mix(colour, BAND, 0.62 * step(0.26, 0.13, band) * step(0.74, 0.80, d))
    for i in range(22):
        at = 0.778 + 0.0335 * i + 0.012 * paintkit.cell_random(i, 1, 171)
        high = 0.20 + 0.20 * paintkit.cell_random(i, 2, 172)
        colour = mix(colour, DOT, 0.85 * step(1.2, 0.8, np.hypot((d - at) / 0.0060, (girth - high) / (0.0045 / (0.012 + 0.10 * np.clip((1.56 - d) / 0.81, 0, 1))))))
    return colour


def paint_tail(attrs):
    """Marked above and at the sides, white below, the row of thorns on the midline."""
    d, girth = attrs[..., 0], attrs[..., 1]
    colour = tail_skin(d, girth)
    colour = colour * ramp(girth, [0.0, 0.16, 0.34, 0.58, 1.0], [[0.96], [1.0], [1.16], [1.20], [1.0]])
    for at, size in THORNS:
        colour = mix(colour, (206, 190, 152), 0.80 * step(1.15, 0.75, np.hypot(girth / 0.065, (d - at + 0.004) / 0.0085)))
    return mix(colour, ramp(d, [0.80, 1.2, 1.56], [WHITE, (228, 222, 212), (196, 188, 174)]), step(0.60, 0.72, girth))


def paint_eye(attrs):
    """A pale golden iris with a dark pupil under a heavy lid, set into the skin of the back at that place."""
    a, b = attrs[..., 0], attrs[..., 1]
    level, rise, _ = eye_axes()
    spot = eye_centre() / W + EYE["radius"] / EYE_REACH * (a[..., None] * 1.18 * level + b[..., None] * 0.92 * rise)
    skin = paint_top(spot[..., 0], spot[..., 2] - SNOUT)
    ball = np.hypot(a / 1.15, b + 0.02)
    colour = mix(skin, (74, 62, 44), 0.7 * step(0.32, 0.22, ball))
    colour = np.where((ball < 0.225)[..., None], (178, 150, 84), colour)
    colour = np.where((np.hypot(a / 1.45, b + 0.01) < 0.140)[..., None], (16, 15, 18), colour)
    lid = b - 0.085 + 0.9 * a ** 2
    colour = mix(colour, (52, 44, 34), 0.8 * step(-0.050, -0.010, lid) * (ball < 0.25))       # shadow under the lid
    colour = np.where((lid > 0)[..., None], skin * 0.98, colour)
    return np.where((np.maximum(np.abs(a + 0.065), np.abs(b - 0.015)) < 0.022)[..., None], (196, 200, 200), colour)


def paint_pelvic(attrs, under):
    """Two lobes: a narrow one in front and a broad rounded one behind, with a shallow notch between them."""
    x, d = attrs[..., 0], attrs[..., 1]
    edge, where = paintkit.polyline_distance(x, d, [p[:2] for p in PELVIC[1]] + [PELVIC[0][3][:2]])
    ray = 0.5 + 0.5 * np.sin(np.arctan2(x - 0.03, d - 0.64) * 40)
    notch, _ = paintkit.polyline_distance(x, d, [(0.160, 0.766), (0.128, 0.760)])
    if under:
        colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (208, 196, 186), 0.4 * ray)
        colour = mix(colour, FRINGE, 0.6 * step(0.013, 0.004, edge))
    else:
        colour = mix(np.broadcast_to(np.mean([BASE, OLIVE, GREY], axis=0), (*x.shape, 3)), DEEP, 0.20 * ray)
        colour = mix(colour, BAND, 0.55 * step(0.018, 0.008, np.abs(x - 0.108 - 0.25 * (d - 0.79))) * step(0.020, 0.010, np.abs(d - 0.812)))
        for px, pd in ((0.075, 0.780), (0.125, 0.790), (0.088, 0.838), (0.134, 0.838), (0.112, 0.752), (0.066, 0.815)):
            colour = mix(colour, DOT, 0.85 * step(1.2, 0.8, np.hypot(x - px, d - pd) / 0.0062))
        colour = mix(colour, (84, 70, 50), 0.45 * step(0.750, 0.715, d))   # shadow of the disc above
        colour = mix(colour, (226, 220, 204), 0.85 * step(0.0085, 0.004, edge))
    colour = mix(colour, DEEP, 0.45 * step(0.012, 0.006, notch))
    return colour, notch > 0.0025 + 0.16 * np.clip(x - 0.128, 0, 1)


def thorn_height(d):
    """The saw of the midline: every thorn rises slowly and falls steeply behind its point, on a low ridge."""
    high = np.zeros(np.shape(d))
    for at, size in THORNS:
        high = np.maximum(high, size / 1000 * np.minimum(step(at - 0.021, at, d), step(at + 0.008, at, d) ** 0.7))
    return high


def paint_crest(attrs):
    d, h = attrs[..., 0], attrs[..., 1]
    colour = mix(np.broadcast_to(np.array((226, 210, 176), float), (*d.shape, 3)), (176, 156, 118), step(0.008, 0.0, h))
    inside = h <= thorn_height(d)
    for i, outline in enumerate(DORSALS):
        rays = np.sin((d - 0.45 * h) * 520)
        edge, _ = paintkit.polyline_distance(d, h, outline[1:5])
        fin = mix(np.broadcast_to(np.array((170, 152, 116), float), colour.shape), DEEP, 0.16 + 0.12 * rays)
        fin = mix(fin, BAND, 0.50 * step(0.014, 0.007, np.abs(d - outline[0][0] - 0.036 - 0.5 * h)))
        fin = mix(fin, (232, 226, 208), 0.8 * step(0.0050, 0.0020, edge))
        within = np.ones(d.shape, bool)
        for (d0, h0), (d1, h1) in zip(outline, outline[1:]):
            within &= (d1 - d0) * (h - h0) - (h1 - h0) * (d - d0) <= 0
        within |= (h <= 0) & (d > outline[0][0]) & (d < outline[-1][0])
        colour, inside = np.where(within[..., None], fin, colour), inside | within
    return colour, inside


def paint_side(attrs):
    """A narrow whitish fold of skin."""
    d, h = attrs[..., 0], attrs[..., 1]
    colour = mix(np.broadcast_to(np.array((222, 214, 194), float), (*d.shape, 3)), tail_skin(d, 0.45), step(0.007, 0.002, h))
    return colour, h <= 0.0125 * step(1.56, 1.42, d) * step(0.74, 0.82, d)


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
    for name, painter in {"tail": paint_tail, "eye": paint_eye}.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    # Sheets whose outline is cut out by the alpha.
    cut = {"crest": paint_crest, "side": paint_side, "pelvic_top": lambda a: paint_pelvic(a, False), "pelvic_under": lambda a: paint_pelvic(a, True)}
    for name, painter in cut.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        shown, inside = painter(attrs)
        colour[mask], alpha[mask] = shown[mask], inside[mask]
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
    idle = animkit.Clip(3.2, 32)
    breath = lambda phase: 0.0035 * (1 - np.cos(2 * np.pi * phase))
    idle.track("body", "position", lambda phase: (0, W * breath(phase), 0))
    wave(idle, lambda phase: [-breath(phase) + a * (1 + animkit.sine(phase, 1, 90 * i)) for i, a in enumerate((0.002, 0.006, 0.007, 0.0035))])
    for index, amplitude in enumerate((0.4, 0.8, 1.4, 2.4, 3.6)):
        idle.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (0, a * animkit.sine(phase, 1, 50 * i), 0))
    clips["idle"] = idle

    # Swimming, about one wave a second; the tail trails behind.
    swim = animkit.Clip(1.1, 32)
    wave(swim, lambda phase: travelling(phase, (0.040, 0.108, 0.096, 0.030), 72, 0.12))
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
    for index, (low, high, sideways) in enumerate(((8, 18, 6), (12, 26, 6), (18, 36, 8), (18, 36, 9), (12, 26, 10))):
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", ray.json(bounds=(1.4, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(ray) if args.layout else paint(ray)))
