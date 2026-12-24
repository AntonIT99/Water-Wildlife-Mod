"""Builds the bluespotted ribbontail ray (Taeniura lymma): model, texture and animations.

    python tools/species/bluespotted_ribbontail_ray.py [--layout]

A small ray with an oval disc, longer than wide, and a stout tail with a deep fold of skin below. The disc is a plan seen from
above: every place is (x, d), its distance from the midline and from the tip of the snout. All lengths here are shares of the
width W of the disc, heights too; only `place` turns them into units. Real: 16 units to the metre, W = 25 cm.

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

NAME = "bluespotted_ribbontail_ray"
WIDTH, HEIGHT = 384, 384
W = 4.0              # units
SNOUT = -0.75        # z of the snout
TEXELS = 256         # of the back, per width of the disc: about one to the millimetre
UNDER_TEXELS = 192   # and of the white side, of which only one half is painted
EYE_TEXELS = 368

# ---------------------------------------------------------------------------------------------
# The disc from above, measured from photos: 1.2 times as long as wide, widest just before its middle.

F, R1, R2, R3, R4 = (0.110, 0.022), (0.380, 0.222), (0.500, 0.560), (0.408, 0.952), (0.125, 1.200)
B1, B2, B3 = (0.165, 0.360), (0.165, 0.700), (0.070, 1.060)
NOSE = (0.050, 0.005)
RIM = {  # what lies on the rim between those points
    "F-R1": [F, (0.260, 0.106), R1],
    "R1-R2": [R1, (0.433, 0.295), (0.470, 0.375), (0.493, 0.463), R2],
    "R2-R3": [R2, (0.496, 0.660), (0.480, 0.765), (0.450, 0.862), R3],
    "R3-R4": [R3, (0.352, 1.044), (0.282, 1.122), (0.205, 1.176), R4],
}
OUTLINE = [(0.0, 0.0), NOSE, *RIM["F-R1"], *RIM["R1-R2"][1:], *RIM["R2-R3"][1:], *RIM["R3-R4"][1:], B3]
EDGE_1 = [F, (0.1375, 0.191), B1]       # the edge of the body, along which the wings hinge
EDGE_2 = [B1, (0.165, 0.530), B2]
EDGE_3 = [B2, (0.1175, 0.880), B3]
BODY_END = (0.064, 1.120)
BODY_EDGE = [*EDGE_1, *EDGE_2[1:], *EDGE_3[1:], BODY_END]
ACROSS = (0.0, 0.36, 0.70, 1.0)    # lines of the back, as shares of the way from the midline to that edge

UNDER_Y, RIM_Y = 0.005, 0.0075
RIDGE = [(0, 0.008), (0.05, 0.040), (0.12, 0.080), (0.20, 0.114), (0.285, 0.138), (0.38, 0.150), (0.50, 0.146), (0.64, 0.128), (0.80, 0.104), (0.95, 0.083), (1.06, 0.070), (1.15, 0.062)]
BUMP = [(0, 0.10), (0.05, 0.12), (0.12, 0.155), (0.285, 0.185), (0.64, 0.185), (0.80, 0.155), (0.95, 0.128), (1.06, 0.118), (1.15, 0.110)]   # half width of the thick body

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
LEVELS = (0.0, 0.48, 1.0)   # along a spoke
TONGUE = 0.036              # how far a piece reaches into the next

# ---------------------------------------------------------------------------------------------
# Tail: d, half width, half height, height of its middle. Its root is flattened, and it ends at 2.4 times the width of the disc.
TAIL = [(1.085, 0.045, 0.0140, 0.038), (1.13, 0.060, 0.0260, 0.038), (1.24, 0.047, 0.0245, 0.038), (1.38, 0.035, 0.0215, 0.038), (1.54, 0.026, 0.0180, 0.040),
        (1.72, 0.0190, 0.0145, 0.044), (1.92, 0.0130, 0.0110, 0.048), (2.14, 0.0075, 0.0075, 0.044), (2.35, 0.0015, 0.0020, 0.030)]
TAIL_BONES = [("tail_1", 0, 3, 6), ("tail_2", 3, 5, 6), ("tail_3", 5, 6, 6), ("tail_4", 6, 7, 4), ("tail_5", 7, 8, 4)]  # first and last station, corners
TAIL_PIVOT = 1.115
FOLD = [(1.68, 0.0), (1.80, 0.024), (1.95, 0.032), (2.14, 0.030), (2.28, 0.020), (2.36, 0.005)]    # d and depth of the skin fold below the tail, the ribbon
STINGS = [(1.735, 0.180, 0.0110, 8), (1.775, 0.125, 0.0110, 15)]     # d of the root, length, half width, angle

# Pelvic fin: angular, its outer corner just looks out from under the disc.
PELVIC = [[(0.045, 1.035, 0.028), (0.052, 1.130, 0.026), (0.066, 1.205, 0.016)],
          [(0.130, 1.060, 0.008), (0.185, 1.150, 0.008), (0.205, 1.228, 0.008)]]

# The eye sits in a low dome of skin: half an ellipsoid (half its width, height and length) whose middle lies below the skin of the head.
EYE = dict(at=(0.098, 0.288), look=(0.84, 0.44, -0.32), radii=(0.049, 0.055, 0.056), sunk=0.014, iris=29)
EYE_REACH = (0.022, 0.044, 0.068)     # of the iris, the dome half way down and its foot on the texture
SPIRACLE = (0.117, 0.353)
SPIRACLE_SIZE = (0.022, 0.036)        # half width and half length
SPIRACLE_TURN = 44                    # its length slants from behind the eye outwards and forwards

LAYOUT = {"top": (2, 2), "under": (262, 2), "tail": (2, 314), "fold": (2, 362), "pelvic_top": (262, 238), "pelvic_under": (308, 238), "eye": (330, 318), "spiracle": (344, 238), "sting": (312, 292)}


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
    return RIM_Y + 0.066 * (1 - (1 - np.clip(distance / 0.32, 0, 1)) ** 1.5)


def top_at(x, d):
    """Height of the back above the ground: the wing, and on it the dome of the body."""
    x, d = np.abs(np.asarray(x, float)), np.asarray(d, float)
    wing, middle = flesh(rim_distance(x, d)[0]), flesh(rim_distance(np.zeros_like(x), d)[0])
    share = np.clip(x / np.interp(d, *zip(*BUMP)), 0, 1)
    wing = wing + np.interp(d, [1.0, 1.12, 1.20], [0, 0.008, 0.014]) * step(0.04, 0.09, x)  # where it lies on the pelvic fins
    return wing + (np.interp(d, *zip(*RIDGE)) - middle) * (1 - share ** 2) ** 1.3


def rim_height(p):
    """The rim lies on the ground, but its hind corners lie on the pelvic fins."""
    return float(np.interp(p[0], [0.125, 0.205, 0.300], [0.030, 0.021, RIM_Y])) if p[1] > 1.0 else RIM_Y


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
    return LAYOUT["top"][0] + (side * p[0] + 0.5) * TEXELS, LAYOUT["top"][1] + p[1] * TEXELS


def under_uv(p):
    return LAYOUT["under"][0] + p[0] * UNDER_TEXELS, LAYOUT["under"][1] + p[1] * UNDER_TEXELS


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
            sunk = [y - min(0.008, 0.20 * (y - UNDER_Y)) for y in (float(top_at(*p)) for p in plan[2:])]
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
        add_tongue(mesh, edge, inwards, side)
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
            reached = [tuple(np.add(p, across * reach)) for p, reach in zip(line, (0.020, TONGUE, 0.020))]
            reached[-1] = shifted(shifted(r, BESIDE[key, end], 0.026), b, 0.003)
            add_tongue(mesh, line, reached, side)
            below = [tuple(np.add(b, across * 0.029)), shifted(shifted(r, BESIDE[key, end], 0.026), b, 0.0035)]
            add_tongue(mesh, [b, r], below, side, upper=False)
    # The free hind corner beside the tail.
    mesh, corner = model.mesh(f"{name}_3_tip"), [between(B3, R4, t) for t in LEVELS]
    for p, q in zip(corner, corner[1:]):
        low = lambda c: UNDER_Y + (under_y(R4) - UNDER_Y) * (c[1] - B3[1]) / (R4[1] - B3[1])
        points = [place(p, top_y(p), side), place(q, top_y(q), side), place(q, low(q), side), place(p, low(p), side)]
        add(mesh, points, [top_uv(c, side) for c in (p, q, q, p)], (-side, 0, 1), island="top", mirrored=True)


def body_rows():
    return [[(x * s, d) if s < 1 else (x, d) for s in ACROSS] for x, d in BODY_EDGE]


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
    assert weights[best].min() > -0.08, (x, d)  # the foot of the eye may reach a little over the edge
    return float(weights[best] @ heights[best])


def add_body(mesh, far=False):
    if far:
        rows = [[(0.0, 0.135), F], [(0.0, 0.360), (0.090, 0.360), B1], [(0.0, 0.700), (0.090, 0.700), B2], [(0.0, 1.060), B3], [(0.0, 1.120), BODY_END]]
        quads = [[(0.0, 0.0), NOSE, F, rows[0][0]], [rows[0][0], F, rows[1][1], rows[1][0]], [F, B1, rows[1][1]]]
        quads += [[rows[1][k], rows[1][k + 1], rows[2][k + 1], rows[2][k]] for k in range(2)]
        quads += [[rows[2][0], rows[2][1], rows[3][1], rows[3][0]], [rows[2][1], B2, B3], [rows[3][0], B3, BODY_END, rows[4][0]]]
    else:
        quads = list(body_quads(body_rows()))
    ground = [F, B1, B2, B3, BODY_END]
    for side in (1, -1):
        for quad in quads:
            add_top(mesh, quad, side, far=far)
        add_under(mesh, [(0.0, 0.0), NOSE, F, (0.0, F[1])], side, far=far)
        for p, q in zip(ground, ground[1:]):
            add_under(mesh, [(0.0, p[1]), p, q, (0.0, q[1])], side, ys=[under_y(c) for c in (p, p, q, q)], far=far)
        if far:
            continue
        wall = [(B3, top_y(B3)), (BODY_END, top_y(BODY_END)), (BODY_END, UNDER_Y), (B3, UNDER_Y)]
        add(mesh, [place(p, y, side) for p, y in wall], [top_uv(p, side) for p, _ in wall], (side, 0, 0), island="top", mirrored=True)
        row = body_rows()[-1]
        for p, q in zip(row, row[1:]):
            ends = [(p, top_y(p)), (q, top_y(q)), (q, UNDER_Y), (p, UNDER_Y)]
            add(mesh, [place(c, y, side) for c, y in ends], [top_uv(c, side) for c, _ in ends], (0, 0, 1), island="top", mirrored=True)


def polar(name, reach, texels):
    centre = np.array(LAYOUT[name]) + reach * texels + 1
    return lambda a, b: centre + texels * np.array([a, -b])


def add_eye(mesh, side, far=False):
    """A low dome on the head. Its eye looks outwards; the texture is unrolled round the pupil. The foot lies in the skin of the
    head and carries its colours, so each corner also knows its place on the plan and its height above that skin."""
    count = 4 if far else 8
    look, at = unit(EYE["look"]), EYE["at"]
    level = unit(np.cross(look, (0, 1, 0)))
    level = level if level[2] > 0 else -level
    rise = np.cross(level, look)
    rise = rise if rise[1] > 0 else -rise
    uv = polar("eye", EYE_REACH[2], EYE_TEXELS)
    centre = np.array([at[0], skin_height(*at) - EYE["sunk"], at[1]])
    angles = np.radians(np.arange(count) * 360 / count + 180 / count)
    whole = lambda p: (p + (0, 0, SNOUT)) * W * (side, 1, 1)
    above = lambda p: p[1] - skin_height(p[0], p[2])

    def corner(a, bend, reach):
        """A corner of the dome, `bend` degrees away from where the eye looks."""
        t = np.radians(bend)
        p = centre + (np.cos(t) * look + np.sin(t) * (np.cos(a) * level + np.sin(a) * rise)) * EYE["radii"]
        if reach == EYE_REACH[2]:
            p = centre + (p - centre) * (1.05, 1, 1.05)      # the foot runs out into the head
            p[1] = skin_height(p[0], p[2]) - 0.0015
        spot = (reach * np.cos(a), reach * np.sin(a))
        return whole(p), uv(*spot), (*spot, p[0], p[2], max(0.0, above(p)))

    def ground(a):
        """How far the dome bends before it dips into the head."""
        for bend in range(EYE["iris"] + 4, 180):
            t = np.radians(bend)
            if above(centre + (np.cos(t) * look + np.sin(t) * (np.cos(a) * level + np.sin(a) * rise)) * EYE["radii"]) < 0:
                return bend
        raise AssertionError("the dome does not reach the head")

    first, middle, last = EYE_REACH
    lines = []      # from the iris down to the foot; those over the crown have a step more, which rounds it
    for a in angles:
        end = ground(a)
        steps = [] if far else [0.36, 0.70] if np.sin(a) > 0 else [0.50]
        lines.append([corner(a, EYE["iris"], first), *(corner(a, EYE["iris"] + (end - EYE["iris"]) * s, first + (last - first) * s) for s in steps), corner(a, end, last)])
    iris = [line[0] for line in lines]
    faces = [[iris[j] for j in quad] for quad in ([(0, 1, 2, 3)] if far else [(0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)])]
    for a, b in zip(lines, lines[1:] + lines[:1]):
        if len(a) == len(b):
            faces += [[a[k], b[k], b[k + 1], a[k + 1]] for k in range(len(a) - 1)]
        else:
            few, many = (a, b) if len(a) < len(b) else (b, a)
            faces += [[few[0], many[0], many[1], few[1]], [few[1], many[1], many[2]], [few[1], many[2], many[3], few[2]]]
    inside = whole(centre - (0, 0.02, 0))
    for face in faces:
        points = [p for p, _, _ in face]
        add(mesh, points, [t for _, t, _ in face], np.mean(points, axis=0) - inside, island="eye", attrs=[a for _, _, a in face], mirrored=far or side < 0)


def add_spiracle(mesh, side, far=False):
    """The large breathing hole: a slanting dark hollow right behind the eye, whose dome covers its front part.
    It cannot be sunk into the head, so its border swells a little out of the skin instead."""
    uv = polar("spiracle", 1.0, 18)
    count = 4 if far else 6
    slant = np.radians(SPIRACLE_TURN)
    angles = np.radians(np.arange(count) * 360 / count + 180 / count)
    rings = []
    for scale, reach in ((1.45, 1.0), (0.98, 0.66), (0.80, 0.32)):
        ring = []
        for a in angles:
            across, along = SPIRACLE_SIZE[0] * scale * np.sin(a), SPIRACLE_SIZE[1] * scale * np.cos(a)
            p = (SPIRACLE[0] + across * np.cos(slant) - along * np.sin(slant), SPIRACLE[1] + across * np.sin(slant) + along * np.cos(slant))
            height = skin_height(*p) + {1.0: -0.0015, 0.66: 0.0105, 0.32: 0.0060}[reach]
            spot = (reach * np.cos(a), reach * np.sin(a))
            ring.append((place(p, height, side), uv(*spot), (*spot, *p)))
        rings.append(ring)
    if far:
        middle = np.mean([p for p, _, _ in rings[2]], axis=0)
        faces = [[(p + (p - middle) * 0.25 + (0, 0.008 * W, 0), t, a) for p, t, a in rings[2]]]
    else:
        faces = [[rings[2][j] for j in (0, 1, 2, 3)], [rings[2][j] for j in (0, 3, 4, 5)]]
        for ring, wide in zip(rings[1:], rings):
            faces += [[wide[j], wide[(j + 1) % count], ring[(j + 1) % count], ring[j]] for j in range(count)]
    for face in faces:
        add(mesh, [p for p, _, _ in face], [t for _, t, _ in face], (0, 1, 0), island="spiracle", attrs=[a for _, _, a in face], mirrored=far or side < 0)


def tail_at(d):
    """Half width, half height and height of the middle of the tail."""
    at, wide, high, middle = zip(*TAIL)
    return np.interp(d, at, wide), np.interp(d, at, high), np.interp(d, at, middle)


def tail_ring(d, corners, shrink=1.0):
    """Right half of a cross-section from its top to its bottom: (x, y), and the share of the way round."""
    wide, high, middle = tail_at(d)
    ring = lambda angles: np.array([(shrink * wide * np.cos(a), middle + shrink * high * np.sin(a)) for a in np.radians(angles)]) * [[0], *[[1]] * (len(angles) - 2), [0]] ** np.array([1, 0])
    points = ring([90, 40, -20, -90] if corners == 6 else [90, 0, -90])
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return points, way / way[-1]


@lru_cache(maxsize=None)
def tail_girth(d):
    points, _ = tail_ring(d, 6)
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def tail_uv(d, share):
    return LAYOUT["tail"][0] + (d - TAIL[0][0]) * TEXELS, LAYOUT["tail"][1] + 1 + share * tail_girth(d) * TEXELS


def add_tail(model, far=False):
    for name, first, last, corners in TAIL_BONES:
        mesh = model.far.setdefault(name, Mesh()) if far else model.mesh(name)
        corners = 4 if far else corners
        stations = [TAIL[first][0], TAIL[last][0]] if far else [s[0] for s in TAIL[first:last + 1]]
        rings = [(d, d, *tail_ring(d, corners)) for d in stations]     # place on the texture, place in space, points, shares
        if not far and first:  # a sleeve inside the piece before, which fills the gap when the joint bends
            wide = tail_at(stations[0])[0]
            rings.insert(0, (stations[0] - 1.3 * wide, stations[0] - 1.3 * wide, tail_ring(stations[0], corners, 0.72)[0], rings[0][3]))
        for (d0, z0, p0, w0), (d1, z1, p1, w1) in zip(rings, rings[1:]):
            for k in range(len(p0) - 1):
                spots = [(d0, w0[k]), (d1, w1[k]), (d1, w1[k + 1]), (d0, w0[k + 1])]
                corners_at = [(p0[k], z0), (p1[k], z1), (p1[k + 1], z1), (p0[k + 1], z0)]
                middle = place((0, (z0 + z1) / 2), (p0[0][1] + p0[-1][1] + p1[0][1] + p1[-1][1]) / 4)
                for side in (1, -1):
                    turned = [place((p[0], z), p[1], side) for p, z in corners_at]
                    add(mesh, turned, [tail_uv(*s) for s in spots], np.mean(turned, axis=0) - middle, island="tail", attrs=spots, mirrored=far or side < 0)
    # The skin fold: one sheet below, cut at the joints. Each piece starts a little inside the one before.
    depth = lambda d: float(np.interp(d, *zip(*FOLD)))
    for name, stops in (("tail_3", (1.70, 1.80, 1.925)), ("tail_4", (1.905, 2.145)), ("tail_5", (2.125, 2.28, 2.355))):
        mesh = model.far[name] if far else model.mesh(name)
        stops = (stops[0], stops[-1]) if far and name == "tail_3" else stops
        for a, b in zip(stops, stops[1:]):
            spots = [(a, 0), (b, 0), (b, 1), (a, 1)]
            points = [place((0, d), tail_at(d)[2] - tail_at(d)[1] + 0.002 - v * depth(d)) for d, v in spots]
            uvs = [(LAYOUT["fold"][0] + (d - 1.70) * TEXELS, LAYOUT["fold"][1] + 1 + v * 8) for d, v in spots]
            add(mesh, points, uvs, (1, 0, 0), island="fold", attrs=spots, mirrored=far)
    if far:
        return
    for index, (d, length, half, angle) in enumerate(STINGS):
        way = np.array([0, np.sin(np.radians(angle)), np.cos(np.radians(angle))]) * length * W
        root = place((0, d), tail_at(d)[2] + tail_at(d)[1] - 0.002)
        for side in (1, -1):
            out = np.array([side * half, -0.004, 0]) * W
            u, v = LAYOUT["sting"]
            points = [root, root + way, root + way + out * 0.55, root + out]
            add(model.mesh("tail_3"), points, [(u, v), (u + 48, v), (u + 48, v + 6), (u, v + 6)], (side, 1, 0), island="sting", attrs=[(0, 0), (1, 0), (1, 1), (0, 1)], mirrored=index > 0 or side < 0)


def add_pelvic(mesh, side, far=False):
    inner, outer = PELVIC
    at = (0, 2) if far else range(3)
    for name, up, texels in (("pelvic_top", 1, TEXELS), ("pelvic_under", -1, UNDER_TEXELS)):
        spot = lambda p: (LAYOUT[name][0] + 1 + (p[0] - 0.045) * texels, LAYOUT[name][1] + 1 + (p[1] - 1.035) * texels)
        height = lambda p: p[2] if up > 0 else min(p[2], 0.006)
        for i, j in zip(at, list(at)[1:]):
            corners = [inner[i], outer[i], outer[j], inner[j]]
            add(mesh, [place(p, height(p), side) for p in corners], [spot(p) for p in corners], (0, up, 0), island=name, attrs=[p[:2] for p in corners], mirrored=far or side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.07, 0))
    body = model.bone("body", "root", place((0, 0.50), 0.035))
    for side, name in ((-1, "left"), (1, "right")):
        for key, _ in PIECES:
            parent = f"wing_{name}_{key[0]}" if key.endswith("tip") else "body"
            model.bone(f"wing_{name}_{key}", parent, hinge_point(PIVOTS[key], side))
        model.bone(f"pelvic_{name}", "body", place((0.055, 1.05), 0.017, side))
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
    """The version seen from afar: the same outline and texels with fewer steps, without tongues and stings.
    Instead the wedges are a little too wide: they show the same texels as the neighbours they overlap, and leave no gap when these bend."""
    body = model.far["body"] = Mesh()
    add_body(body, far=True)
    coarse = {"1": [(F, F), (B1, RIM["F-R1"][1]), (B1, R1)], "1_tip": [(B1, r) for r in (R1, RIM["R1-R2"][2], R2)], "2": [(B1, R2), (B2, R2)],
              "2_tip": [(B2, r) for r in (R2, RIM["R2-R3"][2], R3)], "3": [(B2, R3), (B3, R3)], "3_tip": [(B3, r) for r in (R3, RIM["R3-R4"][2], R4)]}
    for (key, end), rim in BESIDE.items():
        b, r = coarse[key][end]
        coarse[key][end] = (shifted(b, rim, 0.014), shifted(r, rim, 0.030))
    for side, name in ((-1, "left"), (1, "right")):
        for key, spokes in coarse.items():
            mesh = model.far[f"wing_{name}_{key}"] = Mesh()
            add_wing_piece(mesh, spokes, side, LEVELS, far=True)
        add_eye(body, side, far=True)
        add_spiracle(body, side, far=True)
        mesh = model.far[f"pelvic_{name}"] = Mesh()
        add_pelvic(mesh, side, far=True)
    add_tail(model, far=True)


# ---------------------------------------------------------------------------------------------
# Colours

GROUND, OLIVE, SHADE, PALE = (176, 142, 74), (146, 126, 68), (100, 82, 46), (212, 184, 122)
RIM_TAN, EDGE = (196, 160, 106), (232, 214, 178)
BLUE, BLUE_EDGE = (34, 134, 248), (30, 98, 196)
KNOB = (206, 152, 58)
TAIL_ROOT = (152, 128, 70)
WHITE, FRINGE = (238, 235, 228), (196, 172, 136)


@lru_cache(maxsize=None)
def spots():
    """Round blue spots (x, d, radius, turn): large on the shoulders, small towards the rim, none on the rim itself nor along the hind
    part of the midline. The left side repeats the right one loosely."""
    draw = lambda i, k: float(paintkit.cell_random(i, k, 77))
    found = []

    def fits(x, d, r, gap):
        ax = abs(x)
        if any(np.hypot(x - a, d - b) <= r + s + gap for a, b, s, _ in found):
            return False
        if float(rim_distance(x, d)[0]) < np.interp(d, [0, 0.25, 0.6, 1.1], [0.055, 0.075, 0.080, 0.050]) + r or d > 1.13:
            return False
        if np.hypot((ax - 0.100) / 0.066, (d - 0.302) / 0.108) < 1 + r / 0.07:    # eyes and spiracles
            return False
        if ax < np.interp(d, [0.40, 0.56, 0.72, 1.0], [0.0, 0.040, 0.092, 0.100]) + r:
            return False
        return True

    def size(x, d, chance):
        distance = float(rim_distance(x, d)[0])
        return float(np.interp(distance, [0.06, 0.14, 0.26], [0.0104, 0.0130, 0.0164])) * (0.84 + 0.36 * chance)

    for i in range(1600):
        x, d = 0.5 * draw(i, 1), 1.13 * draw(i, 2)
        r = size(x, d, draw(i, 3))
        gap = 0.011 + 0.014 * draw(i, 4)
        if x < 0.012:
            continue
        if fits(x, d, r, gap):
            found.append((x, d, r, draw(i, 5)))
            twin = (-x + 0.022 * (draw(i, 6) - 0.5), d + 0.022 * (draw(i, 7) - 0.5))
            if draw(i, 8) > 0.10 and fits(*twin, r, 0.010):
                found.append((*twin, size(*twin, draw(i, 9)), draw(i, 10)))
    return found


def add_spots(colour, x, d, places, texel):
    """Not quite round, with a slightly darker border and an edge one texel soft, so that they stay crisp but do not flicker."""
    colour = colour.copy()
    for cx, cd, r, turn_ in places:
        here = np.nonzero(np.maximum(np.abs(x - cx), np.abs(d - cd)) < 1.3 * r + 2 * texel)
        near = np.hypot(x[here] - cx, d[here] - cd)
        angle = np.arctan2(d[here] - cd, x[here] - cx)
        size = r * (1 + 0.10 * np.sin(2 * angle + 6.3 * turn_) + 0.06 * np.sin(3 * angle + 17 * turn_))
        inside = step(0.6 * texel, -0.6 * texel, near - size)
        skin = mix(np.broadcast_to(np.array(BLUE, float), (len(near), 3)), BLUE_EDGE, 0.45 * step(-2.2 * texel, -0.4 * texel, near - size))
        colour[here] = mix(colour[here], skin, inside)
    return colour


def paint_top(x, d):
    """Olive to yellowish brown with a paler, tan rim. The game's light leaves everything that faces up equally bright,
    so the dome is painted: its flanks are darker, its crest lighter."""
    distance, where = rim_distance(x, d)
    ax = np.abs(x)
    broad, middle = noise(x * 9 + 7, d * 9, 3), noise(x * 34 + 9, d * 34, 5)
    colour = mix(np.broadcast_to(np.array(GROUND, float), (*x.shape, 3)), OLIVE, 0.35 + 0.45 * step(0.25, 0.75, broad))
    colour = mix(colour, RIM_TAN, 0.85 * step(0.115, 0.030, distance))
    reach = 0.02  # wide, for soft transitions
    slope = np.hypot(top_at(ax + reach, d) - top_at(np.abs(ax - reach), d), top_at(x, d + reach) - top_at(x, d - reach)) / (2 * reach)
    colour = colour * (1.10 - 0.36 * np.clip(slope / 0.75, 0, 1))[..., None]
    colour = mix(colour, PALE, 0.26 * step(0.095, 0.150, top_at(x, d)))
    colour = mix(colour, SHADE, 0.12 * step(0.62, 0.86, middle))
    colour = mix(colour, PALE, 0.10 * step(0.38, 0.16, middle))
    # The muscles of the wings stand out against the trunk, with a shallow furrow between them.
    furrow = np.abs(ax - np.interp(d, [0.46, 0.75, 1.04], [0.165, 0.130, 0.076]))
    colour = mix(colour, SHADE, 0.34 * step(0.026, 0.0, furrow) * step(0.44, 0.60, d) * step(1.12, 1.02, d))
    # The gill arches show as soft folds beside and behind the spiracles.
    arches = 0.5 + 0.5 * np.sin((d - 0.35 * (ax - 0.13)) * 2 * np.pi / 0.036)
    colour = mix(colour, SHADE, 0.22 * arches * step(0.036, 0.012, np.abs(ax - 0.145)) * step(0.385, 0.41, d) * step(0.55, 0.51, d))
    # Fine rays of cartilage, which fan out over the wings behind.
    ray = 0.5 + 0.5 * np.sin(np.arctan2(d - 0.42, ax + 0.10) * 74)
    colour = mix(colour, SHADE, 0.13 * ray * step(0.19, 0.26, ax) * step(0.50, 0.62, d))
    # Skin round the knobs of the eyes, and their shadow.
    colour = mix(colour, KNOB, 0.62 * step(1.25, 0.75, np.hypot((ax - 0.095) / 0.070, (d - 0.285) / 0.085)))
    colour = mix(colour, SHADE, 0.40 * step(1.0, 0.65, np.hypot((ax - 0.125) / 0.058, (d - 0.340) / 0.080)))
    # A few tiny thorns in a row on the midline.
    thorn = step(0.006, 0.003, ax) * step(0.42, 0.45, d) * step(1.02, 0.96, d)
    colour = mix(colour, PALE, 0.24 * thorn * step(0.35, 0.65, noise(d * 60, d * 0, 61)))
    colour = mix(colour, TAIL_ROOT, step(1.06, 1.12, d) * step(0.075, 0.060, ax))
    colour = add_spots(colour, x, d, spots(), 1 / TEXELS)
    return mix(colour, EDGE, 0.75 * step(0.0095, 0.004, distance) * step(1.19, 1.12, d + 0.3 * step(0.09, 0.06, ax)))


def paint_under(x, d):
    """White with a thin tan edge. Nostrils with the flap of skin between them, a small mouth, five pairs of gill slits."""
    distance, where = rim_distance(x, d)
    wavy = 0.028 + 0.012 * noise(where * 40, where * 0, 11)
    colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (220, 212, 202), 0.6 * noise(x * 10, d * 10, 13))
    colour = mix(colour, (222, 208, 190), 0.5 * step(0.12, 0.04, distance))
    colour = mix(colour, FRINGE, 0.80 * step(wavy, wavy * 0.4, distance) * step(1.20, 1.14, d))
    # rounded belly: a soft shadow along the edge of the trunk
    colour = mix(colour, (204, 194, 182), 0.5 * step(0.028, 0.0, np.abs(x - np.interp(d, [0.12, 0.36, 0.70, 1.04], [0.105, 0.160, 0.150, 0.062]))) * step(0.07, 0.14, d))
    flap = np.maximum(np.abs(x) - 0.040, np.abs(d - 0.152) - 0.014)
    colour = mix(colour, (226, 212, 200), 0.8 * step(0.003, -0.003, flap))
    colour = mix(colour, (168, 142, 128), 0.8 * (np.abs(d - 0.168) < 0.0030) * (x < 0.040))
    nostril = np.hypot((x - 0.047) / 0.012, (d - 0.142 - (x - 0.047) * 0.7) / 0.0090)
    colour = mix(colour, (92, 68, 62), step(1.25, 0.85, nostril))
    mouth, _ = paintkit.polyline_distance(x, d, [(0.0, 0.184), (0.018, 0.182), (0.036, 0.187), (0.046, 0.195)])
    colour = mix(colour, (212, 178, 164), 0.8 * step(0.015, 0.007, mouth))
    colour = mix(colour, (78, 50, 48), step(0.0075, 0.0040, mouth))
    for i in range(5):
        cx, cd = 0.128 - 0.0095 * i + (0.004 if i == 0 else 0), 0.285 + 0.034 * i
        slit, _ = paintkit.polyline_distance(x, d, [(cx - 0.016, cd - 0.003), (cx, cd + 0.002), (cx + 0.016, cd - 0.004)])
        colour = mix(colour, (208, 190, 178), 0.8 * step(0.012, 0.006, slit))
        colour = mix(colour, (142, 114, 106), step(0.0055, 0.0028, slit))
    vent = np.hypot(x / 0.010, (d - 1.060) / 0.024)
    return mix(colour, (178, 150, 138), 0.8 * step(1.2, 0.7, vent))


def paint_tail(attrs):
    """Olive above, a bright blue stripe along each side, whitish below; all of it fades to bluish white at the tip."""
    d, girth = attrs[..., 0], attrs[..., 1]
    speck = noise(d * 60, girth * 6, 21)
    colour = ramp(d, [1.08, 1.30, 1.70, 1.95, 2.15], [TAIL_ROOT, (150, 128, 76), (136, 124, 88), (128, 132, 118), (150, 172, 186)])
    colour = mix(colour, SHADE, 0.16 * step(0.55, 0.85, speck) * step(1.9, 1.6, d))
    colour = colour * ramp(girth, [0.0, 0.25, 0.45], [[1.08], [1.0], [0.94]])
    belly = ramp(d, [1.08, 1.5, 1.9, 2.15], [WHITE, (222, 218, 210), (176, 196, 214), (190, 208, 222)])
    colour = mix(colour, belly, step(0.56, 0.66, girth))
    middle = np.interp(d, [1.08, 1.20, 1.45, 1.75], [0.385, 0.38, 0.38, 0.42])
    half = np.interp(d, [1.13, 1.20, 1.40, 1.75, 2.0], [-0.030, 0.075, 0.095, 0.135, 0.200])
    stripe = step(half + 0.030, half - 0.030, np.abs(girth - middle))
    colour = mix(colour, ramp(d, [1.1, 1.8, 2.05, 2.2], [BLUE, (44, 134, 240), (92, 162, 232), (170, 200, 226)]), stripe)
    return mix(colour, (226, 234, 240), step(2.12, 2.26, d))


def paint_fold(attrs):
    """The ribbon: blue at first, with a darker border, bluish white at the end."""
    d, v = attrs[..., 0], attrs[..., 1]
    colour = ramp(d, [1.70, 1.95, 2.10, 2.24], [(58, 122, 212), (66, 136, 226), (128, 178, 228), (226, 234, 240)])
    colour = mix(colour, (190, 212, 230), 0.35 * step(0.35, 0.0, v))
    return mix(colour, (34, 74, 156), 0.6 * step(0.62, 0.90, v) * step(2.18, 2.02, d))


def paint_eye(attrs):
    """A golden iris under a heavy lid, with a narrow pupil whose ends droop, in a dome with the colours of the head."""
    a, b = attrs[..., 0] / 0.0694, attrs[..., 1] / 0.0694
    r = np.hypot(a, b)
    lid = mix(paint_top(attrs[..., 2], attrs[..., 3]), KNOB, 0.45 * step(0.004, 0.026, attrs[..., 4]))
    lid = lid * ramp(b, [-0.45, -0.10, 0.45], [[1.42], [1.24], [1.0]])   # the game darkens the steep flanks, which would show every facet
    colour = mix(lid, (232, 208, 156), 0.62 * step(0.05, -0.12, b - 0.5 * np.maximum(a, 0)) * step(0.315, 0.335, r) * step(0.45, 0.39, r))   # a thin pale edge below and behind
    open_ = (r < 0.288) & (b < 0.150 - 0.7 * a ** 2)
    within = (r < 0.248) & (b < 0.108 - 0.7 * a ** 2)
    colour = np.where(open_[..., None], (92, 58, 22), colour)
    gold = ramp(b, [-0.24, 0.0, 0.09], [(252, 196, 52), (244, 174, 34), (206, 134, 28)])
    colour = np.where(within[..., None], gold, colour)
    pupil = np.abs(b + 0.010 + 1.5 * a ** 2 + 0.16 * a) < 0.050 * np.sqrt(np.clip(1 - (a / 0.185) ** 2, 0, 1))
    return np.where(pupil[..., None], (18, 15, 16), colour)


def paint_spiracle(attrs):
    """Dark within; its border has the colour of the head, a little paler towards the eye."""
    r = np.hypot(attrs[..., 0], attrs[..., 1])
    skin = paint_top(attrs[..., 2], attrs[..., 3])
    skin = mix(skin, (222, 194, 140), 0.40 * step(0.95, 0.70, r) * step(0.2, -0.5, attrs[..., 1]))
    dark = ramp(r, [0.0, 0.30, 0.50], [(62, 46, 30), (34, 26, 18), (24, 18, 14)])
    return mix(skin, dark, step(0.62, 0.52, r))


def paint_pelvic(attrs, under):
    x, d = attrs[..., 0], attrs[..., 1]
    edge, _ = paintkit.polyline_distance(x, d, [p[:2] for p in PELVIC[1]] + [PELVIC[0][2][:2]])
    ray = 0.5 + 0.5 * np.sin(np.arctan2(x - 0.02, d - 0.98) * 40)
    if under:
        colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (212, 202, 190), 0.4 * ray)
        return mix(colour, FRINGE, 0.7 * step(0.016, 0.004, edge))
    colour = mix(np.broadcast_to(np.array((178, 144, 82), float), (*x.shape, 3)), SHADE, 0.18 * ray)
    colour = mix(colour, SHADE, 0.35 * step(1.20, 1.14, d))   # shadow of the disc above
    colour = add_spots(colour, x, d, [(0.168, 1.198, 0.0110, 0.2), (0.128, 1.212, 0.0100, 0.7), (0.150, 1.150, 0.0100, 0.4)], 1 / TEXELS)
    return mix(colour, EDGE, 0.6 * step(0.010, 0.003, edge))


def paint_sting(attrs):
    """A pointed blade in its bluish skin, the end bare; its edge is saw-toothed by the alpha of the texture."""
    s, v = attrs[..., 0], attrs[..., 1]
    tooth = (s * 48 / 4) % 1.0
    edge = np.interp(s, [0, 0.12, 0.6, 1.0], [0.75, 0.95, 0.80, 0.18]) - 0.18 * tooth * (s > 0.35)
    colour = ramp(s, [0.0, 0.45, 0.75, 1.0], [(66, 122, 200), (88, 132, 196), (170, 178, 190), (222, 214, 196)])
    return mix(colour, (52, 72, 118), 0.45 * step(0.35, 0.9, v)), v <= edge


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    plans = {
        "top": lambda: paint_top((xs - LAYOUT["top"][0]) / TEXELS - 0.5, (ys - LAYOUT["top"][1]) / TEXELS),
        "under": lambda: paint_under(np.maximum(0, (xs - LAYOUT["under"][0]) / UNDER_TEXELS), (ys - LAYOUT["under"][1]) / UNDER_TEXELS),
    }
    for name, painter in plans.items():
        mask = paintkit.coverage([face for face in faces if face.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = painter()[mask]
        alpha |= mask
    painters = {"tail": paint_tail, "fold": paint_fold, "eye": paint_eye, "spiracle": paint_spiracle,
                "pelvic_top": lambda a: paint_pelvic(a, False), "pelvic_under": lambda a: paint_pelvic(a, True)}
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
    """Rotations of the six pieces of the right wing that raise R1, R2, R3 and R4 by `lift`, in shares of the width of the disc."""
    lift = np.asarray(lift, float) * W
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
                    poses[phase] = wing_pose(lift(phase))
                return poses[phase][key] * mirror
            clip.rotate(f"wing_{name}_{key}", rotation)


def travelling(phase, amplitudes, lag, mean=0.0):
    return [a * (mean + animkit.sine(phase, 1, lag * i)) for i, a in enumerate(amplitudes)]


def animations():
    clips = {}

    # At rest on the ground: the back rises a little with each breath, the rim stays down and ripples.
    idle = animkit.Clip(3.2, 36)
    breath = lambda phase: 0.0035 * (1 - np.cos(2 * np.pi * phase))
    idle.track("body", "position", lambda phase: (0, breath(phase) * W, 0))
    wave(idle, lambda phase: [-breath(phase) + a * (1 + animkit.sine(phase, 1, 90 * i)) for i, a in enumerate((0.002, 0.006, 0.007, 0.003))])
    for index, amplitude in enumerate((0.4, 0.8, 1.4, 2.4, 3.6)):
        idle.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (0, a * animkit.sine(phase, 1, 50 * i), 0))
    clips["idle"] = idle

    # Swimming: waves run back along the rim of the oval disc, the tail trails behind.
    swim = animkit.Clip(0.8, 32)
    wave(swim, lambda phase: travelling(phase, (0.050, 0.098, 0.082, 0.012), 85, 0.12))
    swim.track("body", "position", lambda phase: (0, 0.007 * W * animkit.sine(phase, 1, 230), 0))
    swim.rotate("body", lambda phase: (0.8 * animkit.sine(phase, 1, 150), 0, 0))
    for index, amplitude in enumerate((1.4, 1.4, 1.8, 2.2, 2.6)):
        swim.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (a * animkit.sine(phase, 1, 200 + 45 * i), 0, 0))
    for name in ("left", "right"):
        swim.rotate(f"pelvic_{name}", lambda phase: (-9 + 2 * animkit.sine(phase, 1, 250), 0, 0))
    clips["swim"] = swim

    # Fleeing: nearly three waves a second, higher ones.
    dart = animkit.Clip(0.36, 24)
    wave(dart, lambda phase: travelling(phase, (0.062, 0.122, 0.100, 0.014), 80, 0.12))
    dart.track("body", "position", lambda phase: (0, 0.011 * W * animkit.sine(phase, 1, 230), 0))
    dart.rotate("body", lambda phase: (1.6 * animkit.sine(phase, 1, 150), 0, 0))
    for index, amplitude in enumerate((2.2, 2.2, 2.8, 3.4, 4.0)):
        dart.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (a * animkit.sine(phase, 1, 200 + 45 * i), 0, 0))
    for name in ("left", "right"):
        dart.hold(f"pelvic_{name}", "rotation", (-11, 0, 0))
    clips["dart"] = dart

    # On land it lies on its belly, slaps the rim on the ground and strikes with the tail over its back.
    flop = animkit.Clip(1.6, 40)
    slap = lambda phase, lag: max(0.0, animkit.sine(phase, 3, lag)) ** 0.8 * (1.0 - 0.45 * (0.5 - 0.5 * np.cos(2 * np.pi * phase)))
    wave(flop, lambda phase: [a * slap(phase, 35 * i) for i, a in enumerate((0.060, 0.130, 0.115, 0.028))])
    flop.track("body", "position", lambda phase: (0, 0.015 * W * slap(phase, 40), 0))
    strike = lambda phase, lag: 0.5 - 0.5 * np.cos(2 * np.pi * phase - np.radians(lag))
    for index, (low, high, sideways) in enumerate(((7, 18, 7), (12, 26, 6), (14, 30, 8), (14, 30, 10), (10, 24, 12))):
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", ray.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(ray) if args.layout else paint(ray)))
