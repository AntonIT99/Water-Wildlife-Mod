"""Builds the southern stingray (Hypanus americanus): model, texture and animations.

    python tools/species/southern_stingray.py [--layout]

The first ray. Its disc is not a loft along the body but a plan, seen from above: every place is (x, d), its distance from the
midline and from the tip of the snout, both as shares of the width W of the disc. `top_at` says how high the back stands there.
Heights are in units of the model. Real: about 16 units to the metre, W = 90 cm.

How the wings can wave without tearing: a mesh moves rigidly with its bone, so each wing is cut into six triangles between
the points B on the edge of the body and the points R on the rim, like a folded paper fan:

        F ---- R1 ------- R2 ------ R3 ---- R4        rim, front to back
         \\ 1  /  \\ 1_tip / \\ 2_tip / \\ 3_tip/
          \\  /    \\     / 2\\      /3 \\    /           wing_right_1, wing_right_1_tip, ...
           B1 ----- (B1) -- B2 ---- (B2) - B3         edge of the body, which stays still

Three points always lie in one plane. So whatever heights the points R take, each triangle can be turned to meet its neighbours:
1, 2 and 3 hinge on the body, the tips fill the wedges between them (`wing_pose`). Only the small shortening in plan of a tilted
triangle is left over, and tongues that reach from one piece into the next cover it. An animation is just the height of R1 to R4.

For another ray: change OUTLINE and the points B and R, RIDGE, BUMP and the tail, then the colours.
"""
import argparse
from functools import lru_cache

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "southern_stingray"
WIDTH, HEIGHT = 512, 512
W = 14.4             # width of the disc
SNOUT = -0.70        # z of the snout, as a share of W
DENSITY = 24         # texels per unit of the back
UNDER_DENSITY = 22   # and of the white side, of which only one half is painted
EYE_DENSITY = 34

# ---------------------------------------------------------------------------------------------
# The disc from above, measured from a photo taken straight from above.

F, R1, R2, R3, R4 = (0.100, 0.050), (0.280, 0.178), (0.500, 0.372), (0.376, 0.656), (0.100, 0.868)
B1, B2, B3 = (0.165, 0.270), (0.165, 0.560), (0.065, 0.800)
NOSE = (0.045, 0.018)
RIM = {  # what lies on the rim between those points
    "F-R1": [F, (0.160, 0.092), (0.220, 0.134), R1],
    "R1-R2": [R1, (0.375, 0.243), (0.462, 0.312), (0.491, 0.343), R2],
    "R2-R3": [R2, (0.481, 0.450), (0.437, 0.555), R3],
    "R3-R4": [R3, (0.292, 0.766), (0.198, 0.832), R4],
}
OUTLINE = [(0.0, 0.0), NOSE, *RIM["F-R1"], *RIM["R1-R2"][1:], *RIM["R2-R3"][1:], *RIM["R3-R4"][1:], B3]
EDGE_1 = [F, (0.1215, 0.1228), (0.143, 0.1955), B1]       # the edge of the body, along which the wings hinge
EDGE_2 = [B1, (0.165, 0.360), (0.165, 0.455), B2]
EDGE_3 = [B2, (0.115, 0.680), B3]
BODY_END = (0.047, 0.872)
BODY_EDGE = [*EDGE_1, *EDGE_2[1:], *EDGE_3[1:], BODY_END]
ACROSS = (0.0, 0.36, 0.70, 1.0)    # lines of the back, as shares of the way from the midline to that edge

UNDER_Y, RIM_Y = 0.07, 0.10
RIDGE = [(0, 0.007), (0.05, 0.043), (0.12, 0.084), (0.197, 0.118), (0.27, 0.138), (0.36, 0.143), (0.455, 0.135), (0.56, 0.119), (0.68, 0.097), (0.80, 0.079), (0.90, 0.066)]
BUMP = [(0, 0.10), (0.05, 0.11), (0.12, 0.145), (0.27, 0.175), (0.56, 0.180), (0.68, 0.150), (0.80, 0.115), (0.90, 0.10)]   # half width of the thick body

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
TONGUE = 0.36                            # how far, in units, a piece reaches into the next

# ---------------------------------------------------------------------------------------------
# Tail: d, half width and half height as shares of W, height of its middle in units.
TAIL = [(0.835, 0.027, 0.0190, 0.57), (0.88, 0.0355, 0.0300, 0.54), (0.97, 0.0275, 0.0245, 0.52), (1.05, 0.0225, 0.0205, 0.51), (1.15, 0.0180, 0.0175, 0.51),
        (1.25, 0.0140, 0.0140, 0.51), (1.45, 0.0085, 0.0095, 0.46), (1.65, 0.0045, 0.0050, 0.25), (1.85, 0.0010, 0.0010, 0.10)]
TAIL_BONES = [("tail_1", 0, 3, 6), ("tail_2", 3, 5, 6), ("tail_3", 5, 6, 4), ("tail_4", 6, 7, 4), ("tail_5", 7, 8, 4)]  # first and last station, corners
TAIL_PIVOT = 0.862
FOLD = [(1.21, 0.0), (1.28, 0.0165), (1.45, 0.0170), (1.56, 0.0110), (1.65, 0.0060), (1.72, 0.0)]    # d and depth of the skin fold below the tail
STINGS = [(1.165, 0.092, 0.0082, 11), (1.125, 0.058, 0.0070, 9)]     # d of the root, length, half width, angle

# Row of thorns on the midline: d and size in units, both irregular. They are low and hardly paler than the skin.
THORNS = [(0.420, 0.08), (0.443, 0.12), (0.480, 0.10), (0.506, 0.14), (0.529, 0.11), (0.571, 0.13), (0.597, 0.09), (0.640, 0.12), (0.688, 0.08), (0.719, 0.11), (0.778, 0.09)]
TAIL_THORNS = [(0.905, 0.10), (0.938, 0.07), (1.004, 0.09)]

PELVIC = [[(0.028, 0.785, 0.36), (0.034, 0.850, 0.36), (0.038, 0.895, 0.28), (0.056, 0.922, 0.11)],      # along the tail
          [(0.088, 0.800, 0.10), (0.127, 0.855, 0.10), (0.125, 0.892, 0.10), (0.098, 0.918, 0.10)]]     # outer edge

EYE = dict(at=(0.103, 0.262), look=(0.80, 0.56, -0.22), radius=0.30, rise=0.42)
EYE_REACH = (0.32, 0.56, 0.86)     # of its rings on the texture, in units
SPIRACLE = (0.126, 0.313)
SPIRACLE_SIZE = (0.23, 0.44)       # half width and half length, units
SPIRACLE_SLANT = np.radians(28)    # its front end lies further out, below the eye

LAYOUT = {"top": (2, 2), "under": (352, 2), "tail": (2, 310), "fold": (2, 356), "pelvic_top": (370, 296), "pelvic_under": (412, 296), "eye": (376, 366), "spiracle": (440, 366), "sting": (456, 296)}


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
    return RIM_Y + W * 0.060 * (1 - (1 - np.clip(distance / 0.30, 0, 1)) ** 1.5)


def top_at(x, d):
    """Height of the back above the ground: the wing, and on it the low dome of the body."""
    x, d = np.abs(np.asarray(x, float)), np.asarray(d, float)
    wing, middle = flesh(rim_distance(x, d)[0]), flesh(rim_distance(np.zeros_like(x), d)[0])
    share = np.clip(x / np.interp(d, *zip(*BUMP)), 0, 1)
    wing = wing + np.interp(d, [0.74, 0.832, 0.868], [0, 0.08, 0.20]) * step(0.04, 0.08, x)  # where it lies on the pelvic fins
    return wing + (W * np.interp(d, *zip(*RIDGE)) - middle) * (1 - share ** 2) ** 1.3


def rim_height(p):
    """The rim lies on the ground, but its hind corners lie on the pelvic fins."""
    return float(np.interp(p[0], [0.10, 0.198, 0.29], [0.25, 0.15, RIM_Y])) if p[1] > 0.7 else RIM_Y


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
    top_far = [y - min(0.12, 0.20 * (y - UNDER_Y)) for y in (float(top_at(*p)) for p in reached)]
    if upper:
        far = top_far
        near = [top_y(p) - min(0.015, 0.10 * (top_y(p) - under_y(p))) for p in line]
    else:
        near = [under_y(p) + min(0.010, 0.10 * (top_y(p) - under_y(p))) for p in line]
        far = [under_y(p) + min(0.10, 0.14 * max(0.0, float(top_at(*q)) - RIM_Y)) for p, q in zip(line, reached)]
        far = [min(y, above - 0.006) for y, above in zip(far, top_far)]     # the two may not cross at the thin rim
    for i in range(len(line) - 1):
        (add_top if upper else add_under)(mesh, [roots[i], roots[i + 1], reached[i + 1], reached[i]], side, [near[i], near[i + 1], far[i + 1], far[i]])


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
        inwards = [shifted(p, (0.0, p[1] + 0.03 if key == "1" else p[1]), 0.42) for p in edge]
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
            # Short at the rim, where the tongues of two wedges meet and would push through each other. R3 bends most and needs more.
            thin, last = (0.28, 0.25) if r == R3 else (0.22, 0.17)
            reached = [tuple(np.add(p, across * reach / W)) for p, reach in zip(line, (0.20, TONGUE, thin, last))]
            beside = {("1_tip", 0): RIM["F-R1"][-2], ("1_tip", -1): RIM["R2-R3"][1], ("2_tip", 0): RIM["R1-R2"][-2], ("2_tip", -1): RIM["R3-R4"][1], ("3_tip", 0): RIM["R2-R3"][-2]}
            reached[-1] = shifted(shifted(r, beside[key, end], last), b, 0.03)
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
    out = [shifted(F, RIM["F-R1"][1], 0.22)]
    for before, p, after in zip(edge, edge[1:], [*edge[2:], None]):
        way = np.subtract(after or p, before)
        out.append(tuple(np.add(p, unit((way[1], -way[0])) * 0.22 / W)))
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
        if not far:
            add_skirt(mesh, side)
            slope = [(B3, top_y(B3), 0), (BODY_END, top_y(BODY_END), 0), (BODY_END, 0.25, 0.55), (B3, 0.25, 0.55)]    # before the upright wall, which the light leaves dark
            add(mesh, [place(p, y, side) + (side * out, 0, 0) for p, y, out in slope], [top_uv(p, side) for p, *_ in slope], (side, 1, 0), island="top", mirrored=True)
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
    centre = place(at, skin_height(*at) + EYE["rise"] - 0.10) + look * 0.10
    angles = np.radians(np.arange(count) * 360 / count + 180 / count)
    iris = [centre + EYE["radius"] * (np.cos(a) * level * 1.18 + np.sin(a) * rise * 0.92) for a in angles]
    foot, shoulder = [], []
    for a, p in zip(angles, iris):
        behind, inside = np.cos(a), max(0.0, np.sin(a))
        x = at[0] * W - (0.70 * inside if np.sin(a) > 0 else 0.62 * np.sin(a))
        d = at[1] + (0.88 if behind < 0 else 0.66) * behind / W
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
    uv = polar("spiracle", 1.0, 26)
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
            lip = 0.13 - 0.04 * out - 0.03 * back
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


def add_thorns(model):
    """Little roofs on the midline whose points lean back. Their patch of texture lies below that of the sting."""
    u, v = LAYOUT["sting"]
    uvs = [(u + 2, v + 20), (u + 8, v + 20), (u + 5, v + 26)]
    spots = [("body", d, size, skin_height(0, d)) for d, size in THORNS]
    spots += [("tail_1", d, size, tail_at(d)[2] + tail_at(d)[1]) for d, size in TAIL_THORNS]
    for bone, d, size, y in spots:
        peak = place((0, d), y + 0.50 * size) + (0, 0, 0.75 * size)
        front = place((0, d), y - 0.01) - (0, 0, 0.7 * size)
        for side in (1, -1):
            foot = place((0, d), y - 0.02) + (side * 0.55 * size, 0, 0.55 * size)
            add(model.mesh(bone), [front, foot, peak], uvs, (side, 0.3, 0), island="thorn", attrs=[(0.0,), (0.4,), (1.0,)], mirrored=side < 0 or d != THORNS[0][0])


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
    return LAYOUT["tail"][0] + (d - TAIL[0][0]) * W * DENSITY, LAYOUT["tail"][1] + 1 + way * DENSITY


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
    # the skin fold: one sheet below, cut at the joints
    depth = lambda d: float(np.interp(d, *zip(*FOLD)))
    for name, stops in (("tail_2", (1.21, 1.26)), ("tail_3", (1.24, 1.28, 1.455)), ("tail_4", (1.44, 1.56, 1.655)), ("tail_5", (1.64, 1.72))):
        mesh = model.far[name] if far else model.mesh(name)
        if far:
            stops = (stops[0], stops[-1])
        for a, b in zip(stops, stops[1:]):
            spots = [(a, 0), (b, 0), (b, 1), (a, 1)]
            points = [place((0, d), tail_at(d)[2] - tail_at(d)[1] + 0.03 - v * depth(d) * W) for d, v in spots]
            uvs = [(LAYOUT["fold"][0] + (d - 1.21) * W * DENSITY, LAYOUT["fold"][1] + 1 + v * 7) for d, v in spots]
            add(mesh, points, uvs, (1, 0, 0), island="fold", attrs=[(d, v) for d, v in spots], mirrored=far)
    if far:
        return
    for index, (d, length, half, angle) in enumerate(STINGS):
        y = tail_at(d)[2] + tail_at(d)[1] - 0.03
        way = np.array([0, np.sin(np.radians(angle)), np.cos(np.radians(angle))]) * length * W
        root = place((0, d), y)
        for side in (1, -1):
            out = np.array([side * half * W, -0.045, 0])
            u, v = LAYOUT["sting"]
            points = [root, root + way, root + way + out * 0.55, root + out]
            add(model.mesh("tail_2"), points, [(u, v), (u + 38, v), (u + 38, v + 7), (u, v + 7)], (side, 1, 0), island="sting", attrs=[(0, 0), (1, 0), (1, 1), (0, 1)], mirrored=index > 0 or side < 0)


def add_pelvic(mesh, side, far=False):
    inner, outer = PELVIC
    at = (0, 1, 3) if far else range(4)
    for name, up, density in (("pelvic_top", 1, DENSITY), ("pelvic_under", -1, UNDER_DENSITY)):
        spot = lambda p: (LAYOUT[name][0] + 1 + (p[0] - 0.025) * W * density, LAYOUT[name][1] + 1 + (p[1] - 0.780) * W * density)
        height = lambda p, i: p[2] if up > 0 else min(p[2], 0.055 if i < 3 and p in inner else p[2])
        for i, j in zip(at, list(at)[1:]):
            corners = [(inner[i], i), (outer[i], i), (outer[j], j), (inner[j], j)]
            add(mesh, [place(p, height(p, k), side) for p, k in corners], [spot(p) for p, _ in corners], (0, up, 0), island=name, attrs=[(p[0], p[1]) for p, _ in corners], mirrored=far or side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.25, 0))
    body = model.bone("body", "root", place((0, 0.42), 0.45))
    for side, name in ((-1, "left"), (1, "right")):
        for key, _ in PIECES:
            parent = f"wing_{name}_{key[0]}" if key.endswith("tip") else "body"
            model.bone(f"wing_{name}_{key}", parent, hinge_point(PIVOTS[key], side))
        model.bone(f"pelvic_{name}", "body", place((0.045, 0.80), 0.25, side))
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
    add_thorns(model)
    add_far(model)
    return model


def add_far(model):
    """The version seen from afar: the same outline and texels with fewer steps, without tongues, thorns and stings."""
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

BROWN, OLIVE, DEEP, PALE = (124, 108, 80), (112, 100, 68), (74, 64, 52), (166, 150, 118)
TAIL_ROOT = (122, 106, 79)
NOTCH, RIM_LINE = (106, 92, 69), (74, 65, 56)     # where disc, pelvic fin and tail meet; the rim, the same above and below
WHITE, FRINGE = (236, 232, 226), (116, 102, 87)


def notch_distance(x, d):
    """How far a place is from the edges of the notch between wing and tail, where a pelvic fin comes out from below."""
    return paintkit.polyline_distance(np.abs(x), d, [R4, B3, BODY_END])[0]


def paint_top(x, d):
    """Plain grey-brown, softly speckled, darker towards the rim. The game's light leaves everything that faces up equally bright,
    so the dome is painted: its flanks are darker, its crest lighter."""
    distance, where = rim_distance(x, d)
    broad, middle, fine = noise(x * 13 + 7, d * 13, 3), noise(x * 46 + 9, d * 46, 5), noise(x * 125 + 3, d * 125, 7)
    colour = mix(np.broadcast_to(np.array(BROWN, float), (*x.shape, 3)), OLIVE, step(0.30, 0.75, broad))
    colour = mix(colour, DEEP, 0.55 * step(0.17, 0.0, distance) ** 1.2)
    reach = 0.016  # wide, for soft transitions
    slope = np.hypot(top_at(np.abs(x) + reach, d) - top_at(np.abs(np.abs(x) - reach), d), top_at(x, d + reach) - top_at(x, d - reach)) / (2 * reach * W)
    height = top_at(x, d) / W
    colour = colour * (1.10 - 0.40 * np.clip(slope / 0.75, 0, 1))[..., None]
    colour = mix(colour, PALE, 0.30 * step(0.085, 0.142, height))
    # The muscles of the wings stand out against the trunk, with a shallow furrow between them.
    furrow = np.abs(np.abs(x) - np.interp(d, [0.36, 0.60, 0.80], [0.150, 0.125, 0.070]))
    colour = mix(colour, DEEP, 0.26 * step(0.022, 0.0, furrow) * step(0.36, 0.46, d) * step(0.84, 0.74, d))
    colour = mix(colour, PALE, 0.14 * step(0.06, 0.0, np.abs(distance - 0.13)) * step(0.17, 0.24, np.abs(x)))
    # Speckles: many small pale ones, fewer dark.
    colour = mix(colour, PALE, 0.18 * step(0.60, 0.82, fine) * step(0.02, 0.08, distance))
    colour = mix(colour, DEEP, 0.22 * step(0.66, 0.86, middle) + 0.12 * step(0.36, 0.18, fine))
    # Fine rays of cartilage at the rim, best seen behind.
    ray = 0.5 + 0.5 * np.sin(where * (len(OUTLINE) - 1) * 2 * np.pi * 7)
    colour = mix(colour, (58, 52, 48), 0.24 * ray * step(0.055, 0.012, distance) * step(0.30, 0.50, d))
    # Head: a pale spot before the eyes and a paler snout, dark round eyes and spiracles.
    colour = mix(colour, PALE, 0.62 * step(1.0, 0.35, np.hypot(x / 0.034, (d - 0.188) / 0.040)))
    colour = mix(colour, PALE, 0.26 * step(1.0, 0.2, np.hypot(x / 0.06, (d - 0.045) / 0.045)))
    ax = np.abs(x)
    colour = mix(colour, (58, 50, 42), 0.55 * step(1.0, 0.55, np.hypot((ax - 0.118) / 0.060, (d - 0.284) / 0.078)))
    colour = mix(colour, DEEP, 0.30 * step(0.010, 0.0, np.abs(x)) * step(0.38, 0.42, d))  # skin between the thorns
    colour = mix(colour, TAIL_ROOT, step(0.815, 0.865, d) * step(0.060, 0.045, np.abs(x)))
    colour = mix(colour, RIM_LINE, 0.85 * step(0.013, 0.005, distance) * step(0.85, 0.79, d))
    return mix(colour, NOTCH, step(0.050, 0.004, notch_distance(x, d)))


def paint_under(x, d):
    """White with a grey-brown edge. Nostrils with the flap of skin between them, a small mouth, five pairs of gill slits."""
    distance, where = rim_distance(x, d)
    wavy = 0.026 + 0.014 * noise(where * 60, where * 0, 11) + 0.010 * step(0.2, 0.5, d)
    colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (214, 204, 194), 0.6 * noise(x * 14, d * 14, 13))
    colour = mix(colour, (206, 192, 180), 0.45 * step(0.12, 0.04, distance))
    colour = mix(colour, FRINGE, 0.90 * step(wavy, wavy * 0.55, distance) * step(0.88, 0.82, d))
    colour = mix(colour, RIM_LINE, 0.85 * step(0.010, 0.004, distance) * step(0.88, 0.82, d))
    # rounded belly: a soft shadow along the edge of the trunk
    colour = mix(colour, (196, 184, 174), 0.5 * step(0.024, 0.0, np.abs(x - np.interp(d, [0.10, 0.27, 0.55, 0.80], [0.10, 0.158, 0.140, 0.055]))) * step(0.06, 0.12, d))
    flap = np.maximum(np.abs(x) - 0.036, np.abs(d - 0.154) - 0.013)
    colour = mix(colour, (224, 210, 200), 0.8 * step(0.002, -0.003, flap))
    colour = mix(colour, (164, 138, 126), 0.8 * (np.abs(d - 0.168) < 0.0025) * (x < 0.036))
    nostril = np.hypot((x - 0.043) / 0.010, (d - 0.144 - (x - 0.043) * 0.7) / 0.0075)
    colour = mix(colour, (84, 62, 58), step(1.25, 0.85, nostril))
    mouth, _ = paintkit.polyline_distance(x, d, [(0.0, 0.180), (0.016, 0.178), (0.032, 0.183), (0.040, 0.190)])
    colour = mix(colour, (206, 172, 160), 0.8 * step(0.013, 0.006, mouth))
    colour = mix(colour, (70, 44, 44), step(0.0060, 0.0036, mouth))
    for i in range(5):
        cx, cd = 0.122 - 0.0095 * i + (0.004 if i == 0 else 0), 0.252 + 0.029 * i
        slit, _ = paintkit.polyline_distance(x, d, [(cx - 0.014, cd - 0.003), (cx, cd + 0.002), (cx + 0.014, cd - 0.004)])
        colour = mix(colour, (200, 180, 170), 0.8 * step(0.010, 0.005, slit))
        colour = mix(colour, (140, 112, 106), step(0.0040, 0.0022, slit))
    vent = np.hypot(x / 0.008, (d - 0.800) / 0.020)
    return mix(colour, (170, 140, 130), 0.8 * step(1.2, 0.7, vent))


def paint_tail(attrs):
    d, girth = attrs[..., 0], attrs[..., 1]
    speck = noise(d * 120, girth * 9, 21)
    colour = ramp(d, [0.80, 0.90, 1.05, 1.25, 1.45, 1.85], [TAIL_ROOT, (116, 101, 76), (98, 86, 68), (74, 66, 56), (52, 47, 44), (40, 37, 36)])
    colour = mix(colour, PALE, 0.22 * step(0.62, 0.85, speck) * step(1.4, 1.1, d))
    colour = colour * ramp(girth, [0.0, 0.30, 0.55, 1.0], [[1.10], [1.0], [0.86], [0.86]])
    belly = ramp(d, [0.80, 1.1, 1.3, 1.45], [WHITE, (214, 206, 198), (120, 110, 102), (54, 50, 47)])
    return mix(colour, belly, step(0.66, 0.76, girth))


def paint_eye(attrs):
    """Slit pupil under a lid in a dull golden iris, surrounded by the skin of the knob."""
    a, b = attrs[..., 0], attrs[..., 1]
    r = np.hypot(a, b)
    colour = ramp(r, [0.28, 0.42, 0.60, 0.86], [(82, 70, 54), (128, 112, 82), (112, 97, 70), (74, 64, 51)])
    colour = mix(colour, PALE, 0.35 * step(0.62, 0.80, noise(a * 14, b * 14, 31)) * step(0.36, 0.42, r))
    colour = mix(colour, (66, 56, 44), 0.6 * step(0.0, -0.3, b) * step(0.60, 0.40, r))
    colour = np.where((np.hypot(a / 1.12, b) < 0.285)[..., None], (54, 45, 36), colour)
    colour = np.where((np.hypot(a / 1.12, b + 0.01) < 0.245)[..., None], (142, 120, 80), colour)
    colour = np.where((np.hypot(a / 1.35, b - 0.03) < 0.165)[..., None], (14, 14, 18), colour)
    colour = np.where((b > 0.17)[..., None] & (r < 0.29)[..., None], (92, 78, 58), colour)
    return np.where((np.maximum(np.abs(a + 0.075), np.abs(b - 0.085)) < 0.031)[..., None], (206, 214, 220), colour)


def paint_spiracle(attrs):
    """A fold of skin closes the side towards the eye; what stays open is a crescent, dark grey-brown and not black."""
    back, out = attrs[..., 0], attrs[..., 1]
    r = np.hypot(back, out)
    colour = ramp(r, [0.0, 0.60, 0.70, 0.80, 1.0], [(58, 49, 42), (50, 43, 37), (120, 105, 80), (112, 97, 73), (84, 73, 57)])
    fold = np.hypot(back * 0.80, out + 0.36)
    colour = mix(colour, (102, 88, 67), step(0.42, 0.34, fold) * step(0.70, 0.62, r))
    return mix(colour, (134, 119, 92), 0.6 * step(0.07, 0.02, np.abs(fold - 0.37)) * step(0.66, 0.58, r))


def paint_pelvic(attrs, under):
    x, d = attrs[..., 0], attrs[..., 1]
    edge, where = paintkit.polyline_distance(x, d, [p[:2] for p in PELVIC[1]] + [PELVIC[0][3][:2]])
    ray = 0.5 + 0.5 * np.sin(np.arctan2(x - 0.03, d - 0.76) * 46)
    if under:
        colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (206, 194, 184), 0.4 * ray)
        return mix(colour, FRINGE, 0.7 * step(0.013, 0.004, edge))
    colour = mix(np.broadcast_to(np.array((118, 103, 77), float), (*x.shape, 3)), DEEP, 0.22 * ray)
    colour = mix(colour, PALE, 0.22 * step(0.65, 0.85, noise(x * 125, d * 125, 41)))
    colour = mix(colour, (72, 62, 54), 0.7 * step(0.011, 0.003, edge))
    return mix(colour, NOTCH, step(0.050, 0.004, notch_distance(x, d)))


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
                "fold": lambda a: ramp(a[..., 1], [0, 0.5, 1], [(66, 58, 52), (46, 42, 42), (34, 32, 34)]),
                "thorn": lambda a: ramp(a[..., 0], [0, 0.4, 1], [(130, 115, 87), (138, 123, 95), (156, 141, 112)])}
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
    idle = animkit.Clip(3.6, 36)
    breath = lambda phase: 0.05 * (1 - np.cos(2 * np.pi * phase))
    idle.track("body", "position", lambda phase: (0, breath(phase), 0))
    wave(idle, lambda phase: [-breath(phase) + a * (1 + animkit.sine(phase, 1, 90 * i)) for i, a in enumerate((0.03, 0.09, 0.10, 0.05))])
    for index, amplitude in enumerate((0.4, 0.8, 1.4, 2.4, 3.6)):
        idle.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (0, a * animkit.sine(phase, 1, 50 * i), 0))
    clips["idle"] = idle

    # Swimming, one wave a second; the tail trails behind.
    swim = animkit.Clip(1.0, 32)
    wave(swim, lambda phase: travelling(phase, (0.75, 1.65, 1.40, 0.45), 68, 0.12))
    swim.track("body", "position", lambda phase: (0, 0.10 * animkit.sine(phase, 1, 230), 0))
    swim.rotate("body", lambda phase: (0.8 * animkit.sine(phase, 1, 150), 0, 0))
    for index, amplitude in enumerate((1.4, 1.4, 1.8, 2.2, 2.6)):
        swim.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (a * animkit.sine(phase, 1, 200 + 45 * i), 0, 0))
    for name in ("left", "right"):
        swim.rotate(f"pelvic_{name}", lambda phase: (-2 + 2 * animkit.sine(phase, 1, 250), 0, 0))
    clips["swim"] = swim

    # Fleeing: two and a half waves a second, higher ones.
    dart = animkit.Clip(0.4, 24)
    wave(dart, lambda phase: travelling(phase, (1.05, 2.25, 1.85, 0.60), 68, 0.12))
    dart.track("body", "position", lambda phase: (0, 0.16 * animkit.sine(phase, 1, 230), 0))
    dart.rotate("body", lambda phase: (1.6 * animkit.sine(phase, 1, 150), 0, 0))
    for index, amplitude in enumerate((2.2, 2.2, 2.8, 3.4, 4.0)):
        dart.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (a * animkit.sine(phase, 1, 200 + 45 * i), 0, 0))
    for name in ("left", "right"):
        dart.hold(f"pelvic_{name}", "rotation", (-2, 0, 0))
    clips["dart"] = dart

    # On land it lies on its belly, slaps the rim on the ground and strikes with the tail over its back.
    flop = animkit.Clip(1.6, 40)
    slap = lambda phase, lag: max(0.0, animkit.sine(phase, 3, lag)) ** 0.8 * (1.0 - 0.45 * (0.5 - 0.5 * np.cos(2 * np.pi * phase)))
    wave(flop, lambda phase: [a * slap(phase, 35 * i) for i, a in enumerate((0.9, 2.1, 1.7, 0.4))])
    flop.track("body", "position", lambda phase: (0, 0.22 * slap(phase, 40), 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", ray.json(bounds=(2, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(ray) if args.layout else paint(ray)))
