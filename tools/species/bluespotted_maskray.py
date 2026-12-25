"""Builds the bluespotted maskray (Neotrygon caeruleopunctata): model, texture and animations.

    python tools/species/bluespotted_maskray.py [--layout]

A small stingray with an angular disc, 1.2 times as wide as long, a dark mask across its raised eyes and a slender tail that is
banded black and white behind the sting. The disc is a plan seen from above: every place is (x, d), its distance from the midline
and from the tip of the snout. All lengths here are shares of the width W of the disc, heights too; only `place` turns them into
units. Real: 16 units to the metre, W = 35 cm.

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

NAME = "bluespotted_maskray"
WIDTH, HEIGHT = 384, 256
W = 5.6              # units
SNOUT = -0.70        # z of the snout
TEXELS = 256         # of the back, per width of the disc
UNDER_TEXELS = 192   # and of the white side, of which only one half is painted
EYE_TEXELS = 368

# ---------------------------------------------------------------------------------------------
# The disc from above, measured from a photo taken straight from above, as the mean of both sides.

F, R1, R2, R3, R4 = (0.107, 0.070), (0.285, 0.216), (0.500, 0.378), (0.343, 0.624), (0.159, 0.838)
B1, B2, B3 = (0.150, 0.262), (0.150, 0.530), (0.074, 0.765)
NOSE = (0.046, 0.021)
RIM = {  # what lies on the rim between those points
    "F-R1": [F, (0.196, 0.143), R1],
    "R1-R2": [R1, (0.400, 0.285), (0.480, 0.340), R2],
    "R2-R3": [R2, (0.489, 0.417), (0.432, 0.500), R3],
    "R3-R4": [R3, (0.272, 0.740), (0.208, 0.806), R4],
}
OUTLINE = [(0.0, 0.0), NOSE, *RIM["F-R1"], *RIM["R1-R2"][1:], *RIM["R2-R3"][1:], *RIM["R3-R4"][1:], B3]
EDGE_1 = [F, (0.1285, 0.166), B1]       # the edge of the body, along which the wings hinge
EDGE_2 = [B1, (0.150, 0.396), B2]
EDGE_3 = [B2, (0.112, 0.6475), B3]
BODY_END = (0.052, 0.815)
BODY_EDGE = [*EDGE_1, *EDGE_2[1:], *EDGE_3[1:], BODY_END]
ACROSS = (0.0, 0.36, 0.70, 1.0)    # lines of the back, as shares of the way from the midline to that edge

UNDER_Y, RIM_Y = 0.005, 0.0075
RIDGE = [(0, 0.008), (0.04, 0.034), (0.09, 0.068), (0.15, 0.112), (0.22, 0.134), (0.30, 0.137), (0.40, 0.130), (0.53, 0.116), (0.65, 0.092), (0.765, 0.069), (0.86, 0.054)]
BUMP = [(0, 0.10), (0.05, 0.11), (0.12, 0.140), (0.26, 0.165), (0.53, 0.165), (0.65, 0.135), (0.765, 0.110), (0.86, 0.100)]   # half width of the thick body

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

# ---------------------------------------------------------------------------------------------
# Tail: d, half width, half height, height of its middle. Slender, it ends at 2.15 times the width of the disc.
TAIL = [(0.775, 0.036, 0.0140, 0.034), (0.83, 0.045, 0.0255, 0.037), (0.92, 0.037, 0.0240, 0.037), (1.04, 0.028, 0.0205, 0.037), (1.20, 0.0205, 0.0165, 0.037),
        (1.40, 0.0145, 0.0125, 0.040), (1.62, 0.0098, 0.0092, 0.042), (1.87, 0.0064, 0.0064, 0.038), (2.15, 0.0020, 0.0024, 0.026)]
TAIL_BONES = [("tail_1", 0, 3, 6), ("tail_2", 3, 5, 6), ("tail_3", 5, 6, 4), ("tail_4", 6, 7, 4), ("tail_5", 7, 8, 4)]  # first and last station, corners
TAIL_PIVOT = 0.812
# The low folds of skin: d and depth, and where they are cut at the joints of the tail.
FOLDS = {"fold": (-1, [(1.27, 0.0), (1.38, 0.0105), (1.62, 0.0115), (1.87, 0.0060), (1.98, 0.0)], (("tail_2", 1.27, 1.415), ("tail_3", 1.385, 1.635), ("tail_4", 1.605, 1.98))),
         "crest": (1, [(1.43, 0.0), (1.50, 0.0070), (1.62, 0.0075), (1.80, 0.0)], (("tail_3", 1.43, 1.635), ("tail_4", 1.605, 1.80)))}
STINGS = [(1.225, 0.185, 0.0085, 8)]     # d of the root, length, half width, angle

# Pelvic fin: its rounded outer corner looks out from under the disc.
PELVIC = [[(0.030, 0.755, 0.026), (0.034, 0.825, 0.026), (0.047, 0.882, 0.014)],
          [(0.120, 0.775, 0.008), (0.172, 0.838, 0.008), (0.148, 0.902, 0.008)]]

# The eye sits in a high knob of skin: half an ellipsoid (half its width, height and length) whose middle lies near the skin of the head.
EYE = dict(at=(0.083, 0.187), look=(0.86, 0.40, -0.30), radii=(0.042, 0.064, 0.048), sunk=-0.003, iris=33)
EYE_REACH = (0.024, 0.046, 0.068)     # of the iris, the knob half way down and its foot on the texture
SPIRACLE = (0.105, 0.248)
SPIRACLE_SIZE = (0.021, 0.034)        # half width and half length
SPIRACLE_TURN = 40                    # its length slants from behind the eye outwards and forwards

LAYOUT = {"top": (2, 2), "under": (262, 2), "tail": (2, 220), "fold": (2, 247), "crest": (190, 247), "pelvic_top": (262, 168), "pelvic_under": (228, 186),
          "eye": (328, 166), "spiracle": (342, 126), "sting": (2, 210)}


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
    wing = wing + np.interp(d, [0.70, 0.80, 0.84], [0, 0.007, 0.012]) * step(0.04, 0.09, x)  # where it lies on the pelvic fins
    return wing + (np.interp(d, *zip(*RIDGE)) - middle) * (1 - share ** 2) ** 1.3


def rim_height(p):
    """The rim lies on the ground, but its hind corners lie on the pelvic fins."""
    return float(np.interp(p[0], [0.159, 0.208, 0.272], [0.027, 0.018, RIM_Y])) if p[1] > 0.7 else RIM_Y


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


def shifted(p, towards, length):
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
            # Shorter where the wing is thin, and always covered from below by the white one, or it would show on the other side.
            reached = [tuple(np.add(p, across * reach)) for p, reach in zip(line, (0.020, 0.028, 0.018))]
            reached[-1] = shifted(shifted(r, BESIDE[key, end], 0.020), b, 0.003)
            add_tongue(mesh, line, reached, side)
            below = [tuple(np.add(b, across * 0.032)), shifted(shifted(r, BESIDE[key, end], 0.026), b, 0.0035)]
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
        rows = [[(0.0, 0.110), F], [(0.0, 0.262), (0.090, 0.262), B1], [(0.0, 0.530), (0.085, 0.530), B2], [(0.0, 0.765), B3], [(0.0, 0.815), BODY_END]]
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
    # The folds of skin: single sheets on the midline. Each piece starts a little inside the one before.
    for island, (up, depths, pieces) in FOLDS.items():
        depth = lambda d: float(np.interp(d, *zip(*depths)))
        first, last = depths[0][0], depths[-1][0]
        for name, a, b in pieces:
            if far and up > 0:
                continue
            stops = sorted({a, b, *(d for d, _ in depths if a < d < b and (d - a) > 0.05 and (b - d) > 0.05 and not far)})
            for a, b in zip(stops, stops[1:]):
                spots = [(a, 0), (b, 0), (b, 1), (a, 1)]
                points = [place((0, d), tail_at(d)[2] + up * (tail_at(d)[1] - 0.002 + v * depth(d))) for d, v in spots]
                uvs = [(LAYOUT[island][0] + (d - first) * TEXELS, LAYOUT[island][1] + 1 + v * 6) for d, v in spots]
                add(model.far[name] if far else model.mesh(name), points, uvs, (1, 0, 0), island=island, attrs=spots, mirrored=far)
    if far:
        return
    for index, (d, length, half, angle) in enumerate(STINGS):
        way = np.array([0, np.sin(np.radians(angle)), np.cos(np.radians(angle))]) * length * W
        root = place((0, d), tail_at(d)[2] + tail_at(d)[1] - 0.002)
        for side in (1, -1):
            out = np.array([side * half, -0.004, 0]) * W
            u, v = LAYOUT["sting"]
            points = [root, root + way, root + way + out * 0.55, root + out]
            add(model.mesh("tail_2"), points, [(u, v), (u + 48, v), (u + 48, v + 6), (u, v + 6)], (side, 1, 0), island="sting", attrs=[(0, 0), (1, 0), (1, 1), (0, 1)], mirrored=index > 0 or side < 0)


def add_pelvic(mesh, side, far=False):
    inner, outer = PELVIC
    at = (0, 2) if far else range(3)
    for name, up, texels in (("pelvic_top", 1, TEXELS), ("pelvic_under", -1, UNDER_TEXELS)):
        spot = lambda p: (LAYOUT[name][0] + 1 + (p[0] - 0.030) * texels, LAYOUT[name][1] + 1 + (p[1] - 0.755) * texels)
        height = lambda p: p[2] if up > 0 else min(p[2], 0.006)
        for i, j in zip(at, list(at)[1:]):
            corners = [inner[i], outer[i], outer[j], inner[j]]
            add(mesh, [place(p, height(p), side) for p in corners], [spot(p) for p in corners], (0, up, 0), island=name, attrs=[p[:2] for p in corners], mirrored=far or side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.07, 0))
    body = model.bone("body", "root", place((0, 0.42), 0.035))
    for side, name in ((-1, "left"), (1, "right")):
        for key, _ in PIECES:
            parent = f"wing_{name}_{key[0]}" if key.endswith("tip") else "body"
            model.bone(f"wing_{name}_{key}", parent, hinge_point(PIVOTS[key], side))
        model.bone(f"pelvic_{name}", "body", place((0.048, 0.775), 0.017, side))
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
              "2_tip": [(B2, r) for r in (R2, RIM["R2-R3"][1], R3)], "3": [(B2, R3), (B3, R3)], "3_tip": [(B3, r) for r in (R3, RIM["R3-R4"][2], R4)]}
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

GROUND, OLIVE, RUST, SHADE, PALE = (134, 114, 86), (118, 108, 78), (156, 116, 84), (76, 64, 50), (172, 156, 126)
MASK, MASK_DARK, OCHRE = (70, 50, 34), (42, 31, 24), (150, 108, 52)
EDGE = (186, 204, 222)                                                        # the thin bluish white line round disc and pelvic fins
BLUE, BLUE_HEART, HALO = (74, 136, 226), (158, 204, 250), (84, 76, 76)
CREAM = (224, 216, 196)
TAIL_ROOT = (136, 122, 94)
WHITE, FRINGE = (238, 234, 228), (128, 108, 92)


@lru_cache(maxsize=None)
def spots():
    """Blue spots (x, d, radius, turn), scattered over the inner half of the wings from beside the eyes to the hind corner: a few large
    ones, some in pairs, and small ones between them. Each side has its own; the trunk and the outer parts of the wings stay plain."""
    draw = lambda i, k: float(paintkit.cell_random(i, k, 91))
    found = []
    for side in (1, -1):
        mine = []
        for i in range(900):
            j = i if side > 0 else i + 5000
            d = 0.22 + 0.56 * draw(j, 1)
            middle = np.interp(d, [0.22, 0.36, 0.52, 0.66, 0.78], [0.200, 0.245, 0.235, 0.195, 0.150])
            x = middle + 0.115 * (draw(j, 2) + draw(j, 3) - 1)
            r = (0.0150, 0.0132, 0.0118, 0.0104, 0.0092, 0.0078, 0.0068)[min(6, len(mine) // 3)] * (0.94 + 0.12 * draw(j, 4))
            r *= np.interp(abs(x - middle), [0.04, 0.10], [1.0, 0.75])
            gap = 0.004 if draw(j, 5) < 0.3 else 0.022
            if x < np.interp(d, [0.30, 0.54, 0.78], [0.165, 0.158, 0.098]) or float(rim_distance(x, d)[0]) < 0.045 + r:
                continue
            if any(np.hypot(x - a, d - b) <= r + s + gap for a, b, s, _ in mine):
                continue
            mine.append((x, d, r, draw(j, 6)))
            if len(mine) == 25:
                break
        found += [(side * x, d, r, t) for x, d, r, t in mine]
    return found


def add_spots(colour, x, d, places, texel):
    """A pale heart in a blue spot, which a faint dark rim sets off from the skin. The edges are one texel soft, so that they do not flicker."""
    colour = colour.copy()
    for cx, cd, r, turn_ in places:
        here = np.nonzero(np.maximum(np.abs(x - cx), np.abs(d - cd)) < 1.3 * r + 3 * texel)
        near = np.hypot(x[here] - cx, d[here] - cd)
        angle = np.arctan2(d[here] - cd, x[here] - cx)
        size = r * (1 + 0.09 * np.sin(2 * angle + 6.3 * turn_))
        skin = mix(colour[here], HALO, 0.55 * step(2.1 * texel, 0.4 * texel, near - size))
        skin = mix(skin, BLUE, step(0.6 * texel, -0.6 * texel, near - size))
        colour[here] = mix(skin, BLUE_HEART, 0.85 * step(0.75, 0.25, near / size))
    return colour


def dots(x, d, count, seed, inside):
    """How dark each place is from small black dots, one or two texels wide, where `inside` allows them."""
    dark, texel = np.zeros(np.shape(x)), 1 / TEXELS
    for i in range(count):
        cx, cd = 0.26 * (2 * float(paintkit.cell_random(i, 1, seed)) - 1), 0.72 * float(paintkit.cell_random(i, 2, seed)) + 0.10
        if float(paintkit.cell_random(i, 3, seed)) < inside(abs(cx), cd):
            dark = np.maximum(dark, step(1.3 * texel, 0.5 * texel, np.hypot(x - cx, d - cd)))
    return dark


def mask_at(x, d):
    """How much of the mask lies on a place: a band across the eyes with frayed edges, which widens backwards outside them."""
    ax = np.abs(x)
    front = np.interp(ax, [0, 0.05, 0.09, 0.13, 0.17], [0.138, 0.132, 0.136, 0.158, 0.205])
    back = np.interp(ax, [0, 0.05, 0.09, 0.13, 0.17], [0.206, 0.214, 0.262, 0.290, 0.268])
    frayed = 0.016 * (noise(x * 55 + 5, d * 55, 17) - 0.5) + 0.012 * (noise(x * 120 + 5, d * 120, 19) - 0.5)
    return step(-0.006, 0.006, np.minimum(np.minimum(d - front, back - d), 0.158 - ax) + frayed)


def paint_top(x, d):
    """Smooth olive-brown, more reddish on the wings. The game's light leaves everything that faces up equally bright,
    so the dome is painted: its flanks are darker, its crest lighter."""
    distance, where = rim_distance(x, d)
    ax = np.abs(x)
    broad, middle = noise(x * 8 + 7, d * 8, 3), noise(x * 34 + 9, d * 34, 5)
    colour = mix(np.broadcast_to(np.array(GROUND, float), (*x.shape, 3)), OLIVE, 0.75 * step(0.25, 0.75, broad))
    colour = mix(colour, RUST, 0.55 * step(0.17, 0.27, ax) * step(0.02, 0.10, distance))
    colour = mix(colour, SHADE, 0.30 * step(0.075, 0.010, distance))
    reach = 0.02  # wide, for soft transitions
    slope = np.hypot(top_at(ax + reach, d) - top_at(np.abs(ax - reach), d), top_at(x, d + reach) - top_at(x, d - reach)) / (2 * reach)
    colour = colour * (1.10 - 0.36 * np.clip(slope / 0.75, 0, 1))[..., None]
    colour = mix(colour, PALE, 0.30 * step(0.085, 0.140, top_at(x, d)))
    colour = mix(colour, SHADE, 0.10 * step(0.62, 0.86, middle))
    colour = mix(colour, PALE, 0.10 * step(0.38, 0.16, middle))
    # The muscles of the wings stand out against the trunk, with a shallow furrow between them.
    furrow = np.abs(ax - np.interp(d, [0.34, 0.56, 0.75], [0.148, 0.118, 0.074]))
    colour = mix(colour, SHADE, 0.36 * step(0.024, 0.0, furrow) * step(0.32, 0.44, d) * step(0.82, 0.74, d))
    # The gill arches show as soft folds behind the spiracles.
    arches = 0.5 + 0.5 * np.sin((d - 0.35 * (ax - 0.12)) * 2 * np.pi / 0.034)
    colour = mix(colour, SHADE, 0.20 * arches * step(0.032, 0.010, np.abs(ax - 0.128)) * step(0.300, 0.325, d) * step(0.44, 0.40, d))
    # Fine rays of cartilage, which fan out over the wings.
    ray = 0.5 + 0.5 * np.sin(np.arctan2(d - 0.36, ax + 0.06) * 78)
    colour = mix(colour, SHADE, 0.13 * ray * step(0.19, 0.28, ax))
    # Two dusky smudges on the shoulders, and the pale skin in front of the mask and behind it.
    colour = mix(colour, MASK, 0.34 * step(1.0, 0.3, np.hypot((ax - 0.040 - 0.25 * (d - 0.30)) / 0.030, (d - 0.315) / 0.055)))
    colour = mix(colour, PALE, 0.22 * step(0.035, 0.0, np.abs(d - 0.105 - 0.5 * ax ** 1.3)) * step(0.15, 0.09, ax))
    # The mask, speckled with ochre; between the eyes it leaves a pale spot free.
    speckle = noise(x * 95 + 3, d * 95, 23)
    masked = mix(np.broadcast_to(np.array(MASK, float), (*x.shape, 3)), MASK_DARK, 0.75 * step(0.45, 0.80, noise(x * 40, d * 40, 27)))
    masked = mix(masked, OCHRE, 0.32 * step(0.66, 0.92, speckle))
    colour = mix(colour, masked, 0.93 * mask_at(x, d))
    colour = mix(colour, PALE, 0.75 * step(1.15, 0.75, np.hypot(x / 0.024, (d - 0.158) / 0.014)))
    colour = mix(colour, CREAM, 0.80 * step(1.2, 0.7, np.hypot((ax - 0.058) / 0.014, (d - 0.232) / 0.022)))
    colour = mix(colour, (36, 28, 24), 0.62 * dots(x, d, 150, 93, lambda a, b: np.interp(np.hypot(a / 0.17, (b - 0.24) / 0.30), [0.5, 1.2], [0.75, 0.0])))
    colour = mix(colour, TAIL_ROOT, step(0.70, 0.80, d) * step(0.070, 0.046, ax))
    colour = add_spots(colour, x, d, spots(), 1 / TEXELS)
    return mix(colour, EDGE, 0.85 * step(0.0078, 0.0036, distance) * step(0.0, 0.03, ax - 0.075 + step(0.7, 0.6, d)))


def paint_under(x, d):
    """White with a brown margin. Nostrils with the flap of skin between them, a small mouth, five pairs of gill slits."""
    distance, where = rim_distance(x, d)
    wavy = 0.046 + 0.016 * noise(where * 40, where * 0, 11)
    colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (220, 211, 202), 0.6 * noise(x * 10, d * 10, 13))
    colour = mix(colour, (214, 200, 186), 0.5 * step(0.13, 0.05, distance))
    colour = mix(colour, FRINGE, 0.85 * step(wavy, wavy * 0.45, distance) * step(0.88, 0.82, d) * step(0.02, 0.10, d))
    colour = mix(colour, EDGE, 0.80 * step(0.0095, 0.0045, distance) * step(0.86, 0.82, d))
    # rounded belly: a soft shadow along the edge of the trunk
    colour = mix(colour, (204, 193, 182), 0.5 * step(0.026, 0.0, np.abs(x - np.interp(d, [0.10, 0.26, 0.53, 0.76], [0.100, 0.148, 0.135, 0.060]))) * step(0.06, 0.12, d))
    flap = np.maximum(np.abs(x) - 0.036, np.abs(d - 0.132) - 0.013)
    colour = mix(colour, (226, 211, 200), 0.8 * step(0.003, -0.003, flap))
    colour = mix(colour, (168, 141, 128), 0.8 * (np.abs(d - 0.147) < 0.0030) * (x < 0.036))
    nostril = np.hypot((x - 0.043) / 0.011, (d - 0.122 - (x - 0.043) * 0.7) / 0.0085)
    colour = mix(colour, (92, 68, 62), step(1.25, 0.85, nostril))
    mouth, _ = paintkit.polyline_distance(x, d, [(0.0, 0.162), (0.016, 0.160), (0.032, 0.165), (0.040, 0.172)])
    colour = mix(colour, (212, 177, 164), 0.8 * step(0.014, 0.007, mouth))
    colour = mix(colour, (78, 50, 48), step(0.0075, 0.0040, mouth))
    for i in range(5):
        cx, cd = 0.114 - 0.0085 * i + (0.004 if i == 0 else 0), 0.236 + 0.029 * i
        slit, _ = paintkit.polyline_distance(x, d, [(cx - 0.014, cd - 0.003), (cx, cd + 0.002), (cx + 0.014, cd - 0.004)])
        colour = mix(colour, (208, 189, 178), 0.8 * step(0.011, 0.006, slit))
        colour = mix(colour, (142, 114, 106), step(0.0055, 0.0028, slit))
    vent = np.hypot(x / 0.009, (d - 0.750) / 0.020)
    return mix(colour, (178, 150, 138), 0.8 * step(1.2, 0.7, vent))


# Behind the sting the tail is ringed: d where each colour begins, white and black in turn, and a white tip.
RINGS = [1.500, 1.535, 1.650, 1.760, 1.835, 1.935, 2.000, 2.075]
RING_WHITE, RING_BLACK = (234, 236, 238), (38, 34, 36)


def add_rings(colour, d):
    """Bands of black and white over the end of the tail, all the way round."""
    colour = mix(colour, (72, 70, 78), 0.80 * step(1.36, 1.49, d))
    soft = 0.6 / TEXELS
    for i, start in enumerate(RINGS):
        end_white = i % 2 == 0 and start < 2.0 or start > 2.05
        colour = mix(colour, RING_WHITE if end_white else RING_BLACK, step(start - soft, start + soft, d))
    return colour


def paint_tail(attrs):
    """Grey-brown at the root, then bluish grey and whitish below up to the sting; black and white rings behind it."""
    d, girth = attrs[..., 0], attrs[..., 1]
    speck = noise(d * 60, girth * 6, 21)
    colour = ramp(d, [0.77, 0.90, 1.05, 1.25, 1.42], [TAIL_ROOT, (130, 119, 97), (120, 118, 114), (112, 120, 136), (92, 96, 112)])
    colour = mix(colour, SHADE, 0.18 * step(0.55, 0.85, speck))
    colour = colour * ramp(girth, [0.0, 0.25, 0.45], [[1.10], [1.0], [0.92]])
    belly = ramp(d, [0.77, 1.1, 1.3, 1.45], [WHITE, (216, 210, 206), (160, 160, 168), (92, 94, 106)])
    return add_rings(mix(colour, belly, step(0.62, 0.72, girth)), d)


def paint_fold(attrs):
    """The low folds: dusky, and ringed as the tail they stand on."""
    d, v = attrs[..., 0], attrs[..., 1]
    colour = ramp(d, [1.27, 1.45], [(104, 108, 120), (74, 72, 80)])
    return add_rings(mix(colour, (58, 56, 64), 0.5 * step(0.4, 0.9, v)), d)


def paint_eye(attrs):
    """A dull golden iris with a dark pupil under a heavy lid. The knob wears the brown of the mask; behind, at the top, it is cream."""
    a, b = attrs[..., 0] / 0.0694, attrs[..., 1] / 0.0694
    r = np.hypot(a, b)
    height = attrs[..., 4]
    lid = mix(paint_top(attrs[..., 2], attrs[..., 3]), MASK, 0.80 * step(0.002, 0.018, height))
    lid = mix(lid, OCHRE, 0.40 * step(0.62, 0.85, noise(a * 13, b * 13, 31)) * step(0.004, 0.02, height))
    lid = mix(lid, CREAM, 0.88 * step(1.15, 0.80, np.hypot((a - 0.42) / 0.26, (b - 0.50) / 0.30)))
    lid = lid * ramp(b, [-0.45, -0.10, 0.45], [[1.35], [1.20], [1.0]])   # the game darkens the steep flanks, which would show every facet
    colour = mix(lid, (150, 126, 92), 0.45 * step(0.05, -0.12, b - 0.5 * np.maximum(a, 0)) * step(0.335, 0.355, r) * step(0.46, 0.40, r))   # a thin pale edge below and behind
    open_ = (r < 0.318) & (b < 0.155 - 0.7 * a ** 2)
    within = (r < 0.272) & (b < 0.118 - 0.7 * a ** 2)
    colour = np.where(open_[..., None], (56, 41, 30), colour)
    colour = np.where(within[..., None], ramp(b, [-0.26, 0.0, 0.12], [(178, 152, 104), (148, 118, 72), (104, 80, 50)]), colour)
    pupil = np.hypot(a / 0.185, (b + 0.025 + 0.9 * a ** 2) / 0.115) < 1
    colour = np.where(pupil[..., None], (16, 15, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.055), np.abs(b - 0.015)) < 0.024)[..., None], (206, 214, 222), colour)


def paint_spiracle(attrs):
    """Dark within; its border wears the mask, with a cream edge towards the midline."""
    r = np.hypot(attrs[..., 0], attrs[..., 1])
    skin = paint_top(attrs[..., 2], attrs[..., 3])
    skin = mix(skin, CREAM, 0.65 * step(0.95, 0.72, r) * step(-0.1, -0.5, attrs[..., 1]))
    dark = ramp(r, [0.0, 0.30, 0.50], [(52, 40, 34), (28, 22, 20), (20, 16, 16)])
    return mix(skin, dark, step(0.62, 0.52, r))


def paint_pelvic(attrs, under):
    x, d = attrs[..., 0], attrs[..., 1]
    edge, _ = paintkit.polyline_distance(x, d, [p[:2] for p in PELVIC[1]] + [PELVIC[0][2][:2]])
    ray = 0.5 + 0.5 * np.sin(np.arctan2(x - 0.01, d - 0.70) * 44)
    if under:
        colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (212, 202, 190), 0.4 * ray)
        colour = mix(colour, FRINGE, 0.75 * step(0.024, 0.008, edge))
    else:
        colour = mix(np.broadcast_to(np.array((140, 116, 88), float), (*x.shape, 3)), SHADE, 0.24 * ray)
        colour = mix(colour, SHADE, 0.45 * step(0.862, 0.826, d))   # shadow of the disc above
    return mix(colour, EDGE, 0.80 * step(0.0090, 0.0040, edge))


def paint_sting(attrs):
    """A pointed blade, dark in its skin and pale at the end; its edge is saw-toothed by the alpha of the texture."""
    s, v = attrs[..., 0], attrs[..., 1]
    tooth = (s * 48 / 4) % 1.0
    edge = np.interp(s, [0, 0.12, 0.6, 1.0], [0.75, 0.95, 0.80, 0.18]) - 0.18 * tooth * (s > 0.35)
    colour = ramp(s, [0.0, 0.45, 0.75, 1.0], [(92, 88, 92), (120, 112, 106), (178, 166, 146), (214, 204, 184)])
    return mix(colour, SHADE, 0.35 * step(0.35, 0.9, v)), v <= edge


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
    painters = {"tail": paint_tail, "fold": paint_fold, "crest": paint_fold, "eye": paint_eye, "spiracle": paint_spiracle,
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
    idle = animkit.Clip(3.3, 36)
    breath = lambda phase: 0.0035 * (1 - np.cos(2 * np.pi * phase))
    idle.track("body", "position", lambda phase: (0, breath(phase) * W, 0))
    wave(idle, lambda phase: [-breath(phase) + a * (1 + animkit.sine(phase, 1, 90 * i)) for i, a in enumerate((0.002, 0.006, 0.007, 0.003))])
    for index, amplitude in enumerate((0.4, 0.8, 1.4, 2.4, 3.6)):
        idle.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (0, a * animkit.sine(phase, 1, 50 * i), 0))
    clips["idle"] = idle

    # Swimming: waves run back along the wings and are highest at their tips, the tail trails behind.
    swim = animkit.Clip(0.88, 32)
    wave(swim, lambda phase: travelling(phase, (0.050, 0.115, 0.090, 0.022), 70, 0.12))
    swim.track("body", "position", lambda phase: (0, 0.007 * W * animkit.sine(phase, 1, 230), 0))
    swim.rotate("body", lambda phase: (0.8 * animkit.sine(phase, 1, 150), 0, 0))
    for index, amplitude in enumerate((1.4, 1.4, 1.8, 2.2, 2.6)):
        swim.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (a * animkit.sine(phase, 1, 200 + 45 * i), 0, 0))
    for name in ("left", "right"):
        swim.rotate(f"pelvic_{name}", lambda phase: (-9 + 2 * animkit.sine(phase, 1, 250), 0, 0))
    clips["swim"] = swim

    # Fleeing: nearly three waves a second, higher ones.
    dart = animkit.Clip(0.38, 24)
    wave(dart, lambda phase: travelling(phase, (0.068, 0.152, 0.120, 0.028), 70, 0.12))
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
