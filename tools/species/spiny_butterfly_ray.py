"""Builds the spiny butterfly ray (Gymnura altavela): model, texture and animations.

    python tools/species/spiny_butterfly_ray.py [--layout]

Hardly more than two wings: the disc is much wider than long, and the tail short and thin. The disc is a plan, seen from above: every
place is (x, d), its distance from the midline and from the tip of the snout, both as shares of the width W of the disc. `top_at` says
how high the back stands there. Heights are in units of the model. Real: 16 units to the metre, W = 140 cm.

How the wings wave without tearing: a mesh moves rigidly with its bone, so each wing is cut into six triangles between the points B on
the edge of the body and the points R on the rim, like a folded paper fan:

        F ---- R1 ------- R2 ------ R3 ---- R4        rim, front to back; R2 is the tip of the wing
         \\ 1  /  \\ 1_tip / \\ 2_tip / \\ 3_tip/
          \\  /    \\     / 2\\      /3 \\    /           wing_right_1, wing_right_1_tip, ...
           B1 ----- (B1) -- B2 ---- (B2) - B3         edge of the body, which stays still

Whatever heights the points R take, each triangle can be turned to meet its neighbours: 1, 2 and 3 hinge on the body, the tips fill the
wedges between them (`wing_pose`). Tongues that reach from one piece into the next cover the small rest. An animation is just the
height of R1 to R4.
"""
import argparse
from functools import lru_cache

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "spiny_butterfly_ray"
WIDTH, HEIGHT = 512, 256
W = 22.4             # width of the disc
SNOUT = -0.586       # z of the snout, as a share of W: the middle of the disc lies where that of the southern stingray does
DENSITY = 15         # texels per unit of the back
UNDER_DENSITY = 15   # and of the white side, of which only one half is painted
TAIL_DENSITY = 22
EYE_DENSITY = 22

# ---------------------------------------------------------------------------------------------
# The disc from above, measured from photos of swimming and resting rays and set right for the slanting view.

F, R1, R2, R3, R4 = (0.100, 0.051), (0.300, 0.206), (0.500, 0.356), (0.335, 0.525), (0.078, 0.604)
B1, B2, B3 = (0.150, 0.215), (0.150, 0.425), (0.050, 0.555)
NOSE = (0.022, 0.0165)
RIM = {  # what lies on the rim between those points
    "F-R1": [F, (0.165, 0.098), (0.232, 0.151), R1],
    "R1-R2": [R1, (0.390, 0.266), (0.455, 0.303), (0.488, 0.327), R2],
    "R2-R3": [R2, (0.484, 0.402), (0.425, 0.463), R3],
    "R3-R4": [R3, (0.235, 0.580), (0.150, 0.603), R4],
}
OUTLINE = [(0.0, 0.0), NOSE, *RIM["F-R1"], *RIM["R1-R2"][1:], *RIM["R2-R3"][1:], *RIM["R3-R4"][1:], B3]
EDGE_1 = [F, (0.117, 0.108), (0.134, 0.162), B1]          # the edge of the body, along which the wings hinge
EDGE_2 = [B1, (0.150, 0.285), (0.150, 0.355), B2]
EDGE_3 = [B2, (0.100, 0.490), B3]
BODY_END = (0.026, 0.602)
BODY_EDGE = [*EDGE_1, *EDGE_2[1:], *EDGE_3[1:], BODY_END]
ACROSS = (0.0, 0.36, 0.70, 1.0)    # lines of the back, as shares of the way from the midline to that edge

UNDER_Y, RIM_Y = 0.08, 0.14
RIDGE = [(0, 0.0075), (0.03, 0.026), (0.08, 0.054), (0.13, 0.073), (0.20, 0.090), (0.28, 0.097), (0.36, 0.092), (0.44, 0.079), (0.52, 0.061), (0.58, 0.046), (0.61, 0.040)]
BUMP = [(0, 0.09), (0.03, 0.10), (0.08, 0.120), (0.20, 0.160), (0.42, 0.160), (0.50, 0.120), (0.56, 0.065), (0.61, 0.036)]   # half width of the thick body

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
LEVELS = (0.0, 0.30, 0.62, 0.92, 1.0)   # along a spoke; the last one is the bevel of the rim
REACH = {R1: (0.31, 0.38, 0.35, 0.42), R2: (0.31, 0.40, 0.22, 0.14), R3: (0.31, 0.42, 0.22, 0.30)}   # how far, in units, a wedge reaches into its neighbour, from the body to the rim: more pokes through, less leaves gaps

# ---------------------------------------------------------------------------------------------
# Tail: d, half width and half height as shares of W, height of its middle in units.
TAIL = [(0.580, 0.020, 0.0150, 0.56), (0.622, 0.0175, 0.0165, 0.54), (0.675, 0.0125, 0.0130, 0.46), (0.735, 0.0088, 0.0095, 0.36), (0.800, 0.0060, 0.0065, 0.25), (0.885, 0.0012, 0.0014, 0.12)]
TAIL_BONES = [("tail_1", 0, 2, 6), ("tail_2", 2, 3, 6), ("tail_3", 3, 5, 4)]  # first and last station, corners
TAIL_PIVOT = 0.606
STINGS = [(0.672, 0.055, 0.0044, 13), (0.655, 0.036, 0.0040, 10)]     # d of the root, length, half width, angle

PELVIC = [[(0.012, 0.545, 0.42), (0.013, 0.595, 0.42), (0.015, 0.630, 0.34), (0.034, 0.648, 0.17)],      # along the tail
          [(0.056, 0.552, 0.14), (0.080, 0.600, 0.14), (0.082, 0.622, 0.14), (0.064, 0.644, 0.14)]]     # outer edge

EYE = dict(at=(0.056, 0.095), look=(0.80, 0.56, -0.22), radius=0.22, rise=0.33)
EYE_SCALE = EYE["radius"] / 0.30
EYE_REACH = (0.32, 0.56, 0.86)     # of its rings on the texture, from the pupil outwards
SPIRACLE = (0.066, 0.123)
SPIRACLE_SIZE = (0.19, 0.31)       # half width and half length, units
SPIRACLE_SLANT = np.radians(24)    # its front end lies further out, below the eye
SPIRACLE_DENSITY = 16
TENTACLE = [(0.0590, 0.1335), (0.0670, 0.1365), (0.0560, 0.1500)]      # its foot, inner and outer end, and its tip

LAYOUT = {"top": (2, 3), "under": (341, 3), "eye": (2, 212), "spiracle": (46, 216), "tail": (90, 216), "pelvic_top": (246, 214), "pelvic_under": (276, 214), "sting": (306, 216), "tentacle": (350, 216)}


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
    return RIM_Y + W * 0.050 * (1 - (1 - np.clip(distance / 0.30, 0, 1)) ** 1.5)


def top_at(x, d):
    """Height of the back above the ground: the wing, and on it the low dome of the body."""
    x, d = np.abs(np.asarray(x, float)), np.asarray(d, float)
    wing, middle = flesh(rim_distance(x, d)[0]), flesh(rim_distance(np.zeros_like(x), d)[0])
    share = np.clip(x / np.interp(d, *zip(*BUMP)), 0, 1)
    wing = wing + np.interp(d, [0.51, 0.575, 0.604], [0, 0.09, 0.22]) * step(0.03, 0.06, x)  # where it lies on the pelvic fins
    return wing + (W * np.interp(d, *zip(*RIDGE)) - middle) * (1 - share ** 2) ** 1.3


def rim_height(p):
    """The rim lies on the ground, but its hind corners lie on the pelvic fins."""
    return float(np.interp(p[0], [0.078, 0.150, 0.235], [0.30, 0.21, RIM_Y])) if p[1] > 0.54 else RIM_Y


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
    """A strip from the border `line` of a piece into its neighbour, sinking below the neighbour's skin. It fills the gap when they bend apart.
    Always lay one above and one below on the same plan: where bending pushes them out of the thin wing, brown then lies above and white below."""
    # It starts a little inside its own piece, just below the skin: ending on the same line would leave single pixels open.
    roots = [shifted(p, line[i - 1], 0.02) if on_rim(p) and i else shifted(p, q, -0.05) for i, (p, q) in enumerate(zip(line, reached))]
    top_far = [y - min(0.18, 0.20 * (y - UNDER_Y)) for y in (float(top_at(*p)) for p in reached)]
    if upper:
        far = top_far
        near = [top_y(p) - min(0.015, 0.10 * (top_y(p) - under_y(p))) for p in line]
    else:
        near = [under_y(p) + min(0.010, 0.10 * (top_y(p) - under_y(p))) for p in line]
        far = [under_y(p) + min(0.15, 0.14 * max(0.0, float(top_at(*q)) - RIM_Y)) for p, q in zip(line, reached)]
        far = [min(y, above - 0.006) for y, above in zip(far, top_far)]     # the two may not cross at the thin rim
    for i in range(len(line) - 1):
        (add_top if upper else add_under)(mesh, [roots[i], roots[i + 1], reached[i + 1], reached[i]], side, [near[i], near[i + 1], far[i + 1], far[i]])


def shifted(p, towards, length):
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
        inwards = [shifted(p, (0.0, p[1] + 0.02 if key == "1" else p[1]), 0.65) for p in edge]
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
            line = [between(b, r, t) for t in LEVELS[:-1:2] + LEVELS[-2:]]
            # Short at the rim, where the tongues of two wedges meet and would push through each other.
            root, middle, thin, last = REACH[r]
            reached = [tuple(np.add(p, across * reach / W)) for p, reach in zip(line, (root, middle, thin, last))]
            beside = {("1_tip", 0): RIM["F-R1"][-2], ("1_tip", -1): RIM["R2-R3"][1], ("2_tip", 0): RIM["R1-R2"][-2], ("2_tip", -1): RIM["R3-R4"][1], ("3_tip", 0): RIM["R2-R3"][-2]}
            if r == R1:     # the rim runs slantwise here: go along it, not beyond it
                reached[-2] = shifted(line[-2], np.add(line[-2], np.subtract(beside[key, end], r)), thin)
            reached[-1] = shifted(shifted(r, beside[key, end], last), b, 0.07)
            add_tongue(mesh, line, reached, side)
            add_tongue(mesh, line, reached, side, upper=False)
    # The free hind corner beside the tail.
    mesh, corner = model.mesh(f"{name}_3_tip"), [between(B3, R4, t) for t in LEVELS]
    for p, q in zip(corner, corner[1:]):
        share = lambda c: (c[1] - B3[1]) / (R4[1] - B3[1])
        low = lambda c: UNDER_Y + (under_y(R4) - UNDER_Y) * share(c)
        foot = lambda c: place(c, low(c), side) + np.array([-side, 0, 1]) * 0.9 * (top_y(c) - low(c))   # a slope: the game's light leaves upright walls dark
        points = [place(p, top_y(p), side), place(q, top_y(q), side), foot(q), foot(p)]
        add(mesh, points, [top_uv(c, side) for c in (p, q, q, p)], (-side, 0, 1), island="top", mirrored=True)


def add_skirt(mesh, side):
    """The body reaches under the skin of the wings in turn, so that no line opens along the hinges and no hole where three pieces meet."""
    edge = [*EDGE_1, *EDGE_2[1:], *EDGE_3[1:]]
    out = [shifted(F, RIM["F-R1"][1], 0.34)]
    for before, p, after in zip(edge, edge[1:], [*edge[2:], None]):
        way = np.subtract(after or p, before)
        out.append(tuple(np.add(p, unit((way[1], -way[0])) * 0.34 / W)))
    add_tongue(mesh, edge, out, side)
    corners = [edge.index(p) for p in (F, B1, B2, B3)]
    add_tongue(mesh, [edge[i] for i in corners], [out[i] for i in corners], side, upper=False)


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
        quads = [[NOSE, F, (0.0, 0.080), (0.0, 0.0)]]
        rows = [[(0.0, 0.080), F], [(0.0, 0.215), (0.080, 0.215), B1], [(0.0, 0.355), (0.085, 0.355), (0.150, 0.355)], [(0.0, 0.425), (0.085, 0.425), B2], [(0.0, 0.555), B3], [(0.0, 0.602), BODY_END]]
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
        add_under(mesh, [NOSE, F, (0.0, F[1]), (0.0, 0.0)], side, far=far)    # the outline is hollow beside the point of the snout
        for p, q in zip(ground, ground[1:]):
            add_under(mesh, [(0.0, p[1]), p, q, (0.0, q[1])], side, ys=[under_y(c) for c in (p, p, q, q)], far=far)
        wall = [(B3, top_y(B3)), (BODY_END, top_y(BODY_END)), (BODY_END, UNDER_Y), (B3, UNDER_Y)]
        add(mesh, [place(p, y, side) for p, y in wall], [top_uv(p, side) for p, _ in wall], (side, 0, 0), island="top", mirrored=True)
        slope = [(B3, top_y(B3), 0), (BODY_END, top_y(BODY_END), 0), (BODY_END, 0.34, 0.45), (B3, 0.34, 0.45)]    # before the upright wall, which the light leaves dark
        add(mesh, [place(p, y, side) + (side * out, 0, 0) for p, y, out in slope], [top_uv(p, side) for p, *_ in slope], (side, 1, 0), island="top", mirrored=True)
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
    """A knob on the head. Its eye looks outwards and up; the texture is unrolled round the pupil."""
    count = 4 if far else 6
    look, at = unit(EYE["look"]), EYE["at"]
    level = unit(np.cross(look, (0, 1, 0)))
    level = level if level[2] > 0 else -level
    rise = np.cross(level, look)
    rise = rise if rise[1] > 0 else -rise
    uv = polar("eye", EYE_REACH[2], EYE_DENSITY)
    centre = place(at, skin_height(*at) + EYE["rise"] - 0.07) + look * 0.07
    angles = np.radians(np.arange(count) * 360 / count + 180 / count)
    iris = [centre + EYE["radius"] * (np.cos(a) * level * 1.18 + np.sin(a) * rise * 0.92) for a in angles]
    foot, shoulder = [], []
    for a, p in zip(angles, iris):
        behind, inside = np.cos(a), max(0.0, np.sin(a))
        x = at[0] * W - EYE_SCALE * (0.70 * inside if np.sin(a) > 0 else 0.62 * np.sin(a))
        d = at[1] + EYE_SCALE * (0.88 if behind < 0 else 0.66) * behind / W
        foot.append(place((x / W, d), skin_height(x / W, d) - 0.03))
        shoulder.append(p * (0.62, 0.86, 0.62) + foot[-1] * (0.38, 0.14, 0.38) + (0, 0.05 * inside, 0))
    rings = [[(p * (side, 1, 1), uv(reach * np.cos(a), reach * np.sin(a)), (reach * np.cos(a), reach * np.sin(a))) for p, a in zip(points, angles)]
             for points, reach in zip((iris, shoulder, foot), EYE_REACH)]
    faces = [[rings[0][j] for j in (0, 1, 2, 3)]] + ([] if far else [[rings[0][j] for j in (0, 3, 4, 5)]])
    if far:
        rings = [rings[0], rings[2]]
    for near, wide in zip(rings, rings[1:]):
        faces += [[wide[j], wide[(j + 1) % count], near[(j + 1) % count], near[j]] for j in range(count)]
    inside = (centre - (0, 0.5, 0) - look * 0.3) * (side, 1, 1)
    for face in faces:
        points = [p for p, _, _ in face]
        add(mesh, points, [t for _, t, _ in face], np.mean(points, axis=0) - inside, island="eye", attrs=[a for _, _, a in face], mirrored=far or side < 0)


def add_spiracle(mesh, side, far=False):
    """The breathing hole at the foot of the eye: a low lip round an oblique oval. Its fold is painted, so that only a crescent looks dark."""
    x0, d0 = SPIRACLE
    uv = polar("spiracle", 1.0, SPIRACLE_DENSITY)
    count = 4 if far else 6
    angles = np.radians(np.arange(count) * 360 / count + 180 / count)
    rings = []
    for scale, reach in ((1.30, 1.0), (0.86, 0.72), (0.62, 0.52)):
        ring = []
        for a in angles:
            out, back = np.sin(a), np.cos(a)
            wide, long = SPIRACLE_SIZE[0] * scale * out, SPIRACLE_SIZE[1] * scale * back
            c, s = np.cos(SPIRACLE_SLANT), np.sin(SPIRACLE_SLANT)
            p = (x0 + (wide * c - long * s) / W, d0 + (wide * s + long * c) / W)
            lip = 0.10 - 0.03 * out - 0.02 * back
            ring.append((place(p, skin_height(*p) + {1.0: -0.04, 0.72: lip, 0.52: 0.03}[reach], side), uv(reach * back, reach * out), (reach * back, reach * out)))
        rings.append(ring)
    floor = [[rings[2][j] for j in (0, 1, 2, 3)]] + ([] if far else [[rings[2][j] for j in (0, 3, 4, 5)]])
    if far:
        rings = []
        floor = [[(p + (p - np.mean([q for q, _, _ in floor[0]], axis=0)) * 0.45, uv, a) for p, uv, a in floor[0]]]
    for ring, wide in zip(rings[1:], rings):
        floor += [[wide[j], wide[(j + 1) % count], ring[(j + 1) % count], ring[j]] for j in range(count)]
    for face in floor:
        add(mesh, [p for p, _, _ in face], [t for _, t, _ in face], (0, 1, 0), island="spiracle", attrs=[a for _, _, a in face], mirrored=far or side < 0)


def add_tentacle(mesh, side):
    """The little pointed flap of skin at the hind edge of the spiracle, a mark of the species: three narrow sides."""
    inner, outer, tip = (place(p, skin_height(*p) + rise, side) for p, rise in zip(TENTACLE, (-0.03, -0.03, 0.17)))
    crest = place(np.mean(TENTACLE[:2], axis=0), skin_height(*np.mean(TENTACLE[:2], axis=0)) + 0.19, side)
    u, v = LAYOUT["tentacle"]
    uvs = [(u, v), (u + 5, v), (u + 2.5, v + 10)]
    for index, (points, outward) in enumerate((([inner, crest, tip], (-side, 1, 0)), ([outer, crest, tip], (side, 1, 0)), ([inner, outer, crest], (0, 0.3, -1)))):
        add(mesh, points, uvs, outward, island="tentacle", attrs=[(0.0,), (0.2,), (1.0,)], mirrored=index > 0 or side < 0)


def tail_at(d):
    """Half width, half height and height of the middle of the tail, all in units."""
    at, wide, high, middle = zip(*TAIL)
    return np.interp(d, at, wide) * W, np.interp(d, at, high) * W, np.interp(d, at, middle)


def tail_ring(d, corners, shrink=1.0):
    """Right half of a cross-section from its top to its bottom, with the way round it for the texture."""
    wide, high, middle = tail_at(d)
    angles = np.radians([90, 28, -32, -90] if corners == 6 else [90, 0, -90])
    points = np.array([place((0, d), middle) + (shrink * wide * np.cos(a), shrink * high * np.sin(a), 0) for a in angles])
    points[[0, -1], 0] = 0
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return points, way


def tail_uv(d, way):
    return LAYOUT["tail"][0] + (d - TAIL[0][0]) * W * TAIL_DENSITY, LAYOUT["tail"][1] + 1 + way * TAIL_DENSITY


def add_tail(model, far=False):
    for name, first, last, corners in TAIL_BONES:
        mesh = model.far.setdefault(name, Mesh()) if far else model.mesh(name)
        corners = 4 if far else corners
        stations = [TAIL[first][0], TAIL[last][0]] if far else [s[0] for s in TAIL[first:last + 1]]
        rings = [(d, *tail_ring(d, corners)) for d in stations]
        if not far and first:  # a sleeve inside the piece before, which fills the gap when the joint bends
            wide = tail_at(stations[0])[0]
            rings.insert(0, (stations[0] - 1.3 * wide / W, tail_ring(stations[0], corners, 0.72)[0] - (0, 0, 1.3 * wide), rings[0][2]))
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
    for index, (d, length, half, angle) in enumerate(STINGS):
        y = tail_at(d)[2] + tail_at(d)[1] - 0.03
        way = np.array([0, np.sin(np.radians(angle)), np.cos(np.radians(angle))]) * length * W
        root = place((0, d), y)
        for side in (1, -1):
            out = np.array([side * half * W, -0.050, 0])
            u, v = LAYOUT["sting"]
            points = [root, root + way, root + way + out * 0.55, root + out]
            add(model.mesh("tail_1"), points, [(u, v), (u + 38, v), (u + 38, v + 7), (u, v + 7)], (side, 1, 0), island="sting", attrs=[(0, 0), (1, 0), (1, 1), (0, 1)], mirrored=index > 0 or side < 0)


def add_pelvic(mesh, side, far=False):
    inner, outer = PELVIC
    at = (0, 1, 3) if far else range(4)
    for name, up, density in (("pelvic_top", 1, DENSITY), ("pelvic_under", -1, UNDER_DENSITY)):
        spot = lambda p: (LAYOUT[name][0] + 1 + (p[0] - 0.012) * W * density, LAYOUT[name][1] + 1 + (p[1] - 0.545) * W * density)
        height = lambda p, i: p[2] if up > 0 else min(p[2], 0.065 if i < (3 if p in inner else 2) else p[2])     # the front lies on the white side of the disc
        for i, j in zip(at, list(at)[1:]):
            corners = [(inner[i], i), (outer[i], i), (outer[j], j), (inner[j], j)]
            add(mesh, [place(p, height(p, k), side) for p, k in corners], [spot(p) for p, _ in corners], (0, up, 0), island=name, attrs=[(p[0], p[1]) for p, _ in corners], mirrored=far or side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.25, 0))
    body = model.bone("body", "root", place((0, 0.31), 0.6))
    for side, name in ((-1, "left"), (1, "right")):
        for key, _ in PIECES:
            parent = f"wing_{name}_{key[0]}" if key.endswith("tip") else "body"
            model.bone(f"wing_{name}_{key}", parent, hinge_point(PIVOTS[key], side))
        model.bone(f"pelvic_{name}", "body", place((0.030, 0.560), 0.30, side))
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
        add_tentacle(body, side)
        add_pelvic(model.mesh(f"pelvic_{name}"), side)
    add_tail(model)
    add_far(model)
    return model


def add_far(model):
    """The version seen from afar: the same outline and texels with fewer steps, without tongues, tentacles and spines."""
    body = model.far["body"] = Mesh()
    add_body(body, far=True)
    coarse = {"1": [(F, F), (EDGE_1[1], RIM["F-R1"][1]), (B1, R1)], "1_tip": [(B1, r) for r in (R1, RIM["R1-R2"][2], R2)], "2": [(EDGE_2[0], R2), (EDGE_2[2], R2), (B2, R2)],
              "2_tip": [(B2, r) for r in (R2, RIM["R2-R3"][2], R3)], "3": [(B2, R3), (B3, R3)], "3_tip": [(B3, r) for r in (R3, RIM["R3-R4"][2], R4)]}
    for side, name in ((-1, "left"), (1, "right")):
        for key, spokes in coarse.items():
            mesh = model.far[f"wing_{name}_{key}"] = Mesh()
            add_wing_piece(mesh, spokes, side, (0.0, 0.62, 1.0), far=True)
        add_eye(body, side, far=True)
        add_spiracle(body, side, far=True)
        mesh = model.far[f"pelvic_{name}"] = Mesh()
        add_pelvic(mesh, side, far=True)
    add_tail(model, far=True)


# ---------------------------------------------------------------------------------------------
# Colours

SAND, GREY, UMBER, DEEP, PALE = (150, 129, 98), (139, 124, 102), (100, 80, 55), (68, 54, 40), (194, 178, 148)
WHITE, FRINGE = (238, 233, 224), (150, 128, 98)

# Dark blotches of one side, in loose rows as on the photos: x, d and radius. The other side differs a little.
BLOTCHES = [(0.078, 0.200, 0.0110), (0.104, 0.292, 0.0135), (0.112, 0.408, 0.0140), (0.082, 0.500, 0.0125), (0.186, 0.196, 0.0105), (0.214, 0.288, 0.0145), (0.196, 0.372, 0.0110), (0.226, 0.470, 0.0145),
            (0.300, 0.262, 0.0110), (0.318, 0.352, 0.0135), (0.322, 0.446, 0.0125), (0.392, 0.316, 0.0105), (0.408, 0.396, 0.0150), (0.458, 0.350, 0.0110), (0.160, 0.545, 0.0110)]


def scattered(x, d, cell, smallest, largest, seed):
    """Irregular round spots, one to a cell of a jittered grid: the distance from the nearest one, in shares of its radius."""
    best = np.full(np.shape(x), np.inf)
    ix, iy = np.floor(x / cell), np.floor(d / cell)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            cx, cy = ix + a, iy + b
            random = [paintkit.cell_random(cx, cy, seed + i) for i in range(4)]
            radius = smallest + (largest - smallest) * random[2]
            long = 0.85 + 0.35 * random[3]
            best = np.minimum(best, np.hypot((x - (cx + 0.12 + 0.76 * random[0]) * cell) * long, (d - (cy + 0.12 + 0.76 * random[1]) * cell) / long) / radius)
    return best


def marbled(x, d):
    """The pattern of the skin: pale round cells, large and small, in a fine brown net that is darker in some places than in others."""
    broad, middle = noise(x * 8 + 7, d * 8, 3), noise(x * 21 + 9, d * 21, 5)
    colour = mix(np.broadcast_to(np.array(SAND, float), (*np.shape(x), 3)), GREY, 0.9 * step(0.25, 0.75, broad))
    large, small = scattered(x, d, 0.040, 0.0080, 0.0160, 31), scattered(0.85 * x + 0.53 * d, 0.85 * d - 0.53 * x, 0.0180, 0.0048, 0.0078, 37)
    crowd = step(0.28, 0.72, middle)
    net = step(0.80, 1.35, np.minimum(large, small))
    colour = mix(colour, UMBER, net * (0.40 + 0.45 * crowd))
    colour = mix(colour, DEEP, 0.40 * step(1.3, 1.9, np.minimum(large, small)) * crowd)
    colour = mix(colour, PALE, 0.42 * step(1.10, 0.70, small) * (1 - 0.6 * crowd))
    return mix(colour, PALE, 0.72 * step(1.05, 0.72, large) * (1 - 0.35 * crowd))


def paint_top(x, d):
    """Sandy grey-brown, finely marbled, with rows of dark blotches. The game's light leaves everything that faces up equally bright,
    so the dome is painted: its flanks are darker, its crest lighter."""
    distance, where = rim_distance(x, d)
    ax = np.abs(x)
    colour = marbled(x, d)
    reach = 0.014  # wide, for soft transitions
    slope = np.hypot(top_at(ax + reach, d) - top_at(np.abs(ax - reach), d), top_at(x, d + reach) - top_at(x, d - reach)) / (2 * reach * W)
    colour = colour * (1.06 - 0.34 * np.clip(slope / 0.75, 0, 1))[..., None]
    colour = mix(colour, PALE, 0.20 * step(0.066, 0.096, top_at(x, d) / W))
    # The muscles of the wings stand out against the trunk; between them a shallow furrow, and a low ridge that runs on into the tail.
    furrow = np.abs(ax - np.interp(d, [0.20, 0.42, 0.56], [0.120, 0.085, 0.040]))
    colour = mix(colour, DEEP, 0.26 * step(0.020, 0.0, furrow) * step(0.20, 0.28, d) * step(0.59, 0.54, d))
    colour = mix(colour, PALE, 0.30 * step(0.016, 0.004, ax) * step(0.20, 0.32, d))
    # Rays of cartilage fan out to the rim.
    ray = 0.5 + 0.5 * np.sin(np.arctan2(d - 0.30, ax - 0.04) * 60)
    colour = mix(colour, DEEP, 0.10 * ray * step(0.17, 0.26, ax) * step(0.14, 0.04, distance))
    # Blotches made of brown flecks, with a soft dark heart.
    ragged = noise(x * 95 + 11, d * 95, 63) - 0.5
    for i, (px, pd, size) in enumerate(BLOTCHES):
        for side in (1, -1):
            a, b, c = [paintkit.cell_random(i, side + 2, 50 + k) for k in range(3)]
            away = np.hypot(x - side * (px + 0.026 * (a - 0.5)), (d - pd - 0.026 * (b - 0.5)) * 1.1) / (1.2 * size * (0.80 + 0.45 * c)) + 0.75 * ragged
            colour = mix(colour, DEEP, 0.80 * step(1.20, 0.60, away))
    # Small dark marks along the hind rim, and the thin pale edge itself.
    mark = np.hypot(((where * 60) % 1.0 - 0.5) / 0.26, (distance - 0.017) / 0.0075)
    colour = mix(colour, DEEP, 0.50 * step(1.15, 0.6, mark) * step(0.36, 0.40, d) * step(0.07, 0.10, ax))
    colour = mix(colour, UMBER, 0.45 * step(0.013, 0.007, distance) * step(0.59, 0.57, np.where(ax < 0.09, d, 0)))
    colour = mix(colour, (206, 192, 164), (0.30 + 0.45 * step(0.03, 0.09, d)) * step(0.0062, 0.0030, distance) * ((ax > 0.075) | (d < 0.3)))
    # Head: a paler snout, and a dark hollow round eyes and spiracles.
    colour = mix(colour, PALE, 0.35 * step(1.0, 0.2, np.hypot(x / 0.055, (d - 0.030) / 0.040)))
    colour = mix(colour, DEEP, 0.50 * step(1.0, 0.45, np.hypot((ax - 0.062) / 0.036, (d - 0.110) / 0.048)))
    colour = mix(colour, tail_skin(d, np.minimum(ax / 0.05, 1) * 0.45), step(0.560, 0.600, d) * step(0.032, 0.022, ax))
    # Where disc, pelvic fin and tail meet
    return mix(colour, UMBER, 0.6 * step(0.022, 0.003, paintkit.polyline_distance(ax, d, [R4, B3, BODY_END])[0]))


def paint_under(x, d):
    """White, creamy towards the rim, with a brown hem that is broad and freckled behind. Nostrils with the flap of skin between them,
    a wide mouth, five pairs of gill slits."""
    distance, where = rim_distance(x, d)
    behind = step(0.33, 0.45, d)
    colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (218, 210, 196), 0.6 * noise(x * 14, d * 14, 13))
    colour = mix(colour, (216, 198, 164), (0.25 + 0.45 * behind) * step(0.11, 0.03, distance))
    freckles = step(0.50, 0.78, noise(x * 130, d * 130, 11))
    colour = mix(colour, FRINGE, 0.55 * freckles * step(0.030 + 0.045 * behind, 0.010, distance))
    colour = mix(colour, FRINGE, 0.85 * step(0.011, 0.005, distance) * step(0.605, 0.59, np.where(x < 0.09, d, 0)))
    # rounded belly: a soft shadow along the edge of the trunk
    colour = mix(colour, (202, 192, 178), 0.5 * step(0.022, 0.0, np.abs(x - np.interp(d, [0.08, 0.22, 0.42, 0.55], [0.09, 0.135, 0.125, 0.045]))) * step(0.05, 0.10, d))
    flap = np.maximum(np.abs(x) - 0.034, np.abs(d - 0.079) - 0.009)
    colour = mix(colour, (222, 206, 192), 0.8 * step(0.002, -0.003, flap))
    nostril = np.hypot((x - 0.040) / 0.0085, (d - 0.073 - (x - 0.040) * 0.7) / 0.0060)
    colour = mix(colour, (96, 74, 64), step(1.25, 0.85, nostril))
    mouth, _ = paintkit.polyline_distance(x, d, [(0.0, 0.095), (0.022, 0.094), (0.040, 0.099)])
    colour = mix(colour, (208, 178, 162), 0.8 * step(0.011, 0.005, mouth))
    colour = mix(colour, (78, 52, 48), step(0.0048, 0.0026, mouth))
    for i in range(5):
        cx, cd = 0.086 - 0.0065 * i, 0.142 + 0.018 * i
        slit, _ = paintkit.polyline_distance(x, d, [(cx - 0.010, cd - 0.001), (cx, cd + 0.002), (cx + 0.010, cd - 0.002)])
        colour = mix(colour, (208, 190, 176), 0.7 * step(0.008, 0.004, slit))
        colour = mix(colour, (146, 120, 108), step(0.0036, 0.0018, slit))
    vent = np.hypot(x / 0.007, (d - 0.560) / 0.014)
    return mix(colour, (176, 148, 134), 0.8 * step(1.2, 0.7, vent))


def tail_skin(d, girth):
    """Pale with dark rings, which are open below."""
    speck = noise(d * 150, girth * 9, 21)
    colour = mix(np.broadcast_to(np.array((172, 154, 122), float), (*np.shape(d), 3)), (142, 122, 92), step(0.35, 0.75, speck))
    ring = np.sin((d - 0.600) * 2 * np.pi / 0.034 + 1.2 * (noise(d * 30, girth * 3, 23) - 0.5))
    colour = mix(colour, (72, 57, 43), 0.80 * step(0.05, 0.55, ring) * step(0.605, 0.640, d))
    return colour * ramp(girth, [0.0, 0.30, 0.55, 1.0], [[1.08], [1.0], [0.88], [0.88]])


def paint_tail(attrs):
    d, girth = attrs[..., 0], attrs[..., 1]
    return mix(tail_skin(d, girth), ramp(d, [0.60, 0.80, 0.88], [WHITE, (212, 200, 180), (150, 132, 106)]), step(0.68, 0.78, girth))


def paint_eye(attrs):
    """Slit pupil under a lid in a dull golden iris, surrounded by the skin of the knob."""
    a, b = attrs[..., 0], attrs[..., 1]
    r = np.hypot(a, b)
    colour = ramp(r, [0.28, 0.42, 0.60, 0.86], [(84, 70, 53), (152, 133, 103), (134, 116, 88), (106, 89, 65)])
    colour = mix(colour, PALE, 0.35 * step(0.62, 0.80, noise(a * 14, b * 14, 31)) * step(0.36, 0.42, r))
    colour = mix(colour, (82, 67, 49), 0.35 * step(0.0, -0.3, b) * step(0.60, 0.40, r))
    colour = np.where((np.hypot(a / 1.12, b) < 0.285)[..., None], (54, 45, 36), colour)
    colour = np.where((np.hypot(a / 1.12, b + 0.01) < 0.245)[..., None], (142, 120, 80), colour)
    colour = np.where((np.hypot(a / 1.35, b - 0.03) < 0.165)[..., None], (14, 14, 18), colour)
    colour = np.where((b > 0.17)[..., None] & (r < 0.29)[..., None], (112, 95, 71), colour)
    return np.where((np.maximum(np.abs(a + 0.075), np.abs(b - 0.085)) < 0.031)[..., None], (206, 214, 220), colour)


def paint_spiracle(attrs):
    """A fold of skin closes the side towards the eye; what stays open is a crescent, dark grey-brown and not black."""
    back, out = attrs[..., 0], attrs[..., 1]
    r = np.hypot(back, out)
    colour = ramp(r, [0.0, 0.60, 0.70, 0.80, 1.0], [(58, 49, 42), (50, 43, 37), (120, 105, 80), (122, 105, 79), (100, 83, 61)])
    fold = np.hypot(back * 0.80, out + 0.36)
    colour = mix(colour, (102, 88, 67), step(0.42, 0.34, fold) * step(0.70, 0.62, r))
    return mix(colour, (134, 119, 92), 0.6 * step(0.07, 0.02, np.abs(fold - 0.37)) * step(0.66, 0.58, r))


def paint_pelvic(attrs, under):
    x, d = attrs[..., 0], attrs[..., 1]
    edge, _ = paintkit.polyline_distance(x, d, [p[:2] for p in PELVIC[1]] + [PELVIC[0][3][:2]])
    ray = 0.5 + 0.5 * np.sin(np.arctan2(x - 0.01, d - 0.52) * 34)
    if under:
        colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (208, 198, 184), 0.4 * ray)
        return mix(colour, FRINGE, 0.7 * step(0.012, 0.004, edge))
    colour = mix(marbled(x, d), UMBER, 0.28 * ray)
    colour = mix(colour, UMBER, 0.55 * step(0.606, 0.590, d))      # in the shade of the disc
    return mix(colour, (200, 186, 158), 0.7 * step(0.0060, 0.0030, edge))


def paint_sting(attrs):
    """A pointed blade, its edge saw-toothed by the alpha of the texture."""
    s, v = attrs[..., 0], attrs[..., 1]
    tooth = (s * 38 / 4) % 1.0
    edge = np.interp(s, [0, 0.12, 0.6, 1.0], [0.75, 0.95, 0.80, 0.16]) - 0.20 * tooth * (s > 0.10)
    return ramp(v, [0.0, 0.4, 1.0], [(196, 183, 152), (174, 158, 127), (130, 113, 88)]), v <= edge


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
    painters = {"tail": paint_tail, "eye": paint_eye, "spiracle": paint_spiracle, "pelvic_top": lambda a: paint_pelvic(a, False), "pelvic_under": lambda a: paint_pelvic(a, True),
                "tentacle": lambda a: ramp(a[..., 0], [0, 0.4, 1], [(150, 130, 102), (188, 172, 144), (216, 204, 180)])}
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
    idle = animkit.Clip(4.0, 36)
    breath = lambda phase: 0.06 * (1 - np.cos(2 * np.pi * phase))
    idle.track("body", "position", lambda phase: (0, breath(phase), 0))
    wave(idle, lambda phase: [-breath(phase) + a * (1 + animkit.sine(phase, 1, 90 * i)) for i, a in enumerate((0.04, 0.12, 0.13, 0.06))])
    for index, amplitude in enumerate((0.8, 1.6, 2.8)):
        idle.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (0, a * animkit.sine(phase, 1, 50 * i), 0))
    clips["idle"] = idle

    # Swimming: big slow beats that run from the front of the wings to the back; the body sinks while they rise.
    swim = animkit.Clip(1.6, 40)
    wave(swim, lambda phase: travelling(phase, (1.45, 3.30, 2.30, 0.45), 48, 0.12))
    swim.track("body", "position", lambda phase: (0, 0.40 * animkit.sine(phase, 1, 225), 0))
    swim.rotate("body", lambda phase: (1.4 * animkit.sine(phase, 1, 140), 0, 0))
    for index, amplitude in enumerate((1.8, 2.2, 3.0)):
        swim.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (a * animkit.sine(phase, 1, 200 + 45 * i), 0, 0))
    for name in ("left", "right"):
        swim.rotate(f"pelvic_{name}", lambda phase: (-2 + 2 * animkit.sine(phase, 1, 250), 0, 0))
    clips["swim"] = swim

    # Fleeing: two beats a second, higher ones.
    dart = animkit.Clip(0.5, 28)
    wave(dart, lambda phase: travelling(phase, (1.80, 4.00, 2.75, 0.55), 50, 0.12))
    dart.track("body", "position", lambda phase: (0, 0.50 * animkit.sine(phase, 1, 225), 0))
    dart.rotate("body", lambda phase: (2.2 * animkit.sine(phase, 1, 140), 0, 0))
    for index, amplitude in enumerate((2.6, 3.2, 4.4)):
        dart.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (a * animkit.sine(phase, 1, 200 + 45 * i), 0, 0))
    for name in ("left", "right"):
        dart.hold(f"pelvic_{name}", "rotation", (-2, 0, 0))
    clips["dart"] = dart

    # On land it lies on its belly, slaps the rim on the ground and lifts its short tail.
    flop = animkit.Clip(1.6, 40)
    slap = lambda phase, lag: max(0.0, animkit.sine(phase, 3, lag)) ** 0.8 * (1.0 - 0.45 * (0.5 - 0.5 * np.cos(2 * np.pi * phase)))
    wave(flop, lambda phase: [a * slap(phase, 35 * i) for i, a in enumerate((1.4, 3.3, 2.5, 0.5))])
    flop.track("body", "position", lambda phase: (0, 0.30 * slap(phase, 40), 0))
    strike = lambda phase, lag: 0.5 - 0.5 * np.cos(2 * np.pi * phase - np.radians(lag))
    for index, (low, high, sideways) in enumerate(((8, 20, 8), (12, 28, 9), (14, 34, 12))):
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", ray.json(bounds=(3, 2, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(ray) if args.layout else paint(ray)))
