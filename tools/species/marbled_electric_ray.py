"""Builds the marbled electric ray (Torpedo marmorata): model, texture and animations.

    python tools/species/marbled_electric_ray.py [--layout]

A plan seen from above: every place is (x, d), its distance from the midline and from the front edge. All measures, heights too, are
shares of the width W of the disc; `place` turns them into units. Real: 16 units to the metre, W = 32 cm.

An electric ray does not fly: its disc is a thick soft cushion, and only the rim ripples. A mesh moves rigidly with its bone, so the
fin round the trunk is cut into six triangles a side, between the points B on the edge of the trunk and the points R on the rim, as in
thornback_ray.py. Whatever heights the points R take, each triangle can be turned to meet its neighbours (`wing_pose`), and tongues that
reach from one piece into the next cover what a tilted triangle loses in plan. It swims with its short stout tail.

Outline, eyes, pelvic fins and tail are measured from two animals photographed straight from above, the fins of the tail and the marbling
from one seen from the side. The height follows from the published weights: at 32 cm of width about 1.9 kg, so the disc is 0.08 W thick
on average.
"""
import argparse
from functools import lru_cache

import numpy as np

import animkit
import paintkit
from animkit import sine
from meshkit import ASSETS, Mesh, Model, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "marbled_electric_ray"
WIDTH, HEIGHT = 256, 256
W = 5.12             # width of the disc
SNOUT = -0.70        # z of the front edge
DENSITY = 32         # texels per unit
KNOB_DENSITY = 64    # of the eyes and spiracles

# ---------------------------------------------------------------------------------------------
# The disc from above: a circle whose front is cut off almost straight.

F, R1, R2, R3, R4 = (0.170, 0.010), (0.385, 0.140), (0.500, 0.410), (0.428, 0.680), (0.205, 0.835)
B1, B2, B3 = (0.300, 0.230), (0.290, 0.520), (0.165, 0.790)
RIM = {  # what lies on the rim between those points
    "F-R1": [F, (0.250, 0.036), (0.325, 0.083), R1],
    "R1-R2": [R1, (0.432, 0.205), (0.480, 0.300), R2],
    "R2-R3": [R2, (0.496, 0.500), (0.472, 0.595), R3],
    "R3-R4": [R3, (0.365, 0.755), (0.287, 0.812), R4],
}
OUTLINE = [(0.0, 0.0), *RIM["F-R1"], *RIM["R1-R2"][1:], *RIM["R2-R3"][1:], *RIM["R3-R4"][1:]]
EDGE_1 = [F, (0.1907, 0.045), (0.2421, 0.132), B1]       # the edge of the trunk, along which the fin hinges
EDGE_2 = [B1, (0.2952, 0.370), B2]
EDGE_3 = [B2, (0.2275, 0.655), B3]
TRUNK_END = 0.930             # where the tail bends for the first time
BODY_EDGE = [*EDGE_1, *EDGE_2[1:], *EDGE_3[1:], (0.110, 0.860), (0.0600, TRUNK_END)]
ACROSS = (0.0, 0.36, 0.70, 1.0)    # lines of the back, as shares of the way from the midline to that edge

UNDER_Y, RIM_Y = 0.004, 0.024
RIDGE = [(0, 0.024), (0.045, 0.070), (0.13, 0.106), (0.23, 0.130), (0.36, 0.145), (0.46, 0.148), (0.55, 0.145), (0.655, 0.134), (0.79, 0.112)]
BUMP = [(0.045, 0.30), (0.13, 0.32), (0.23, 0.36), (0.36, 0.37), (0.52, 0.35), (0.655, 0.27), (0.79, 0.19)]   # half width of the thick trunk
ORGAN = [(0.215, 0.130), (0.250, 0.220), (0.258, 0.320), (0.235, 0.440)]      # middle line of the electric organ, a kidney beside the head

# Pieces of the fin: name, and its spokes from the edge of the trunk to the rim. PIVOTS says about which point B each one turns.
PIECES = [
    ("1", list(zip(EDGE_1, RIM["F-R1"]))),
    ("1_tip", [(B1, r) for r in RIM["R1-R2"]]),
    ("2", [(b, R2) for b in EDGE_2]),
    ("2_tip", [(B2, r) for r in RIM["R2-R3"]]),
    ("3", [(b, R3) for b in EDGE_3]),
    ("3_tip", [(B3, r) for r in (R3, RIM["R3-R4"][1], RIM["R3-R4"][2], R4)]),
]
PIVOTS = {"1": B1, "1_tip": B1, "2": B2, "2_tip": B2, "3": B3, "3_tip": B3}
LEVELS = (0.0, 0.50, 0.84, 1.0)     # along a spoke: close together at the rim, which is round

# ---------------------------------------------------------------------------------------------
# Tail: d, half width, half height, height of its middle. Stout and fleshy up to the tail fin; its underside lies near the ground.
TAIL = [(0.930, 0.1000, 0.0460, 0.0510), (1.060, 0.0740, 0.0410, 0.0490), (1.210, 0.0520, 0.0350, 0.0500), (1.360, 0.0320, 0.0290, 0.0660), (1.470, 0.0040, 0.0060, 0.0710)]
TAIL_BONES = [("tail_1", 0, 1), ("tail_2", 1, 2), ("tail_3", 2, 3), ("caudal_fin", 3, 4)]     # first and last station
TAIL_START = 0.850            # the d at which its texture begins: the sleeve of the first piece
SECTION = [(0, 1), (0.60, 0.78), (1, -0.45), (0, -1)]     # corners of a cross-section: flat below; the sides lean, as the light leaves upright ones dark

# Upright fins: start of the base on the tail, outline (d behind that start, height). They lean a little to one side, as soft fins do.
DORSAL = [(0.000, -0.030), (0.000, 0.000), (0.020, 0.052), (0.050, 0.104), (0.084, 0.138), (0.122, 0.146), (0.150, 0.126), (0.158, 0.090), (0.146, 0.050), (0.118, 0.018), (0.104, -0.030)]
CAUDAL = [(0.000, 0.016), (0.070, 0.074), (0.135, 0.124), (0.180, 0.146), (0.208, 0.136), (0.221, 0.088), (0.223, 0.020), (0.208, -0.042), (0.178, -0.074), (0.146, -0.085), (0.112, -0.079),
          (0.068, -0.052), (0.000, -0.016)]
SHEETS = {"dorsal_fin_1": (1.075, DORSAL, 1.0), "dorsal_fin_2": (1.228, DORSAL, 0.83), "caudal_fin": (1.358, CAUDAL, 1.0)}
LEAN = 0.27

# Behind the disc the trunk slopes out softly onto the pelvic fins. Rows from front to back, each from the edge of the back to the foot, which
# is sunk into the pelvic fin. The first row is the hind edge of the disc itself, from B3 to R4, so that no step is left there; FLANK_TOE closes
# the slope below R4. Heights only where they are not those of the back.
FLANK = [[B3, ((B3[0] + R4[0]) / 2, (B3[1] + R4[1]) / 2), R4],
         [BODY_EDGE[-2], (0.146, 0.880, 0.0480), (0.185, 0.903, 0.0170)],
         [BODY_EDGE[-1], (0.094, 0.948, 0.0460), (0.146, 0.990, 0.0170)]]
FLANK_TOE = (0.225, 0.822, 0.0150)     # hidden under the disc

PELVIC = [[(0.100, 0.765, 0.020), (0.085, 0.870, 0.040), (0.062, 0.960, 0.045), (0.044, 1.060, 0.045), (0.038, 1.100, 0.046)],      # inside the tail
          [(0.190, 0.765, 0.014), (0.246, 0.868, 0.010), (0.254, 0.955, 0.010), (0.212, 1.060, 0.010), (0.118, 1.142, 0.012)]]     # outer edge

# Knobs on the back: rings of (radius, height above the skin, shift outwards). The first ring shows the skin of the back.
EYE = dict(at=(0.057, 0.158), rings=[(0.034, -0.003, 0.0), (0.0200, 0.013, 0.002), (0.0120, 0.0235, 0.004)])
SPIRACLE = dict(at=(0.058, 0.228), rings=[(0.034, -0.003, 0.0), (0.0210, 0.0095, 0.0)])

LAYOUT = {"top": (2, 2), "under": (170, 2), "tail_right": (2, 160), "tail_left": (2, 219), "flank_right": (185, 212), "flank_left": (221, 212), "pelvic_top": (109, 158), "pelvic_under": (146, 158), "caudal_fin": (184, 160), "eye": (228, 160),
          "spiracle": (228, 184), "dorsal_fin_1": (2, 222), "dorsal_fin_2": (40, 222)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(p, y, side=1):
    return W * np.array([side * p[0], y, p[1] + SNOUT])


def rim_distance(x, d):
    """How far a place is from the rim, and where along it the nearest point lies."""
    return paintkit.polyline_distance(np.abs(np.asarray(x, float)), np.asarray(d, float), OUTLINE)


def flesh(distance):
    """Height of the upper side: it rises steeply from a round rim, like a cushion."""
    return RIM_Y + 0.074 * (1 - (1 - np.clip(distance / 0.24, 0, 1)) ** 2.5)


def organ(x, d):
    """1 on the electric organ, 0 away from it."""
    return step(1.0, 0.25, paintkit.polyline_distance(x, d, ORGAN)[0] / 0.075)


def tail_at(d):
    """Half width, half height and height of the middle of the tail."""
    at, wide, high, middle = zip(*TAIL)
    return np.interp(d, at, wide), np.interp(d, at, high), np.interp(d, at, middle)


def top_at(x, d):
    """Height of the back above the ground."""
    x, d = np.abs(np.asarray(x, float)), np.asarray(d, float)
    # Behind the disc the trunk turns into the first ring of the tail.
    behind = step(B3[1], TRUNK_END, d)
    share_across = x / np.interp(d, *zip(*[(p[1], p[0]) for p in BODY_EDGE[-3:]]))
    plan_x, plan_d = np.where(behind > 0, share_across * B3[0], x), np.minimum(d, B3[1])
    wing, middle = flesh(rim_distance(plan_x, plan_d)[0]), flesh(rim_distance(np.zeros_like(x), plan_d)[0])
    share = np.clip(plan_x / np.interp(plan_d, *zip(*BUMP)), 0, 1)
    high = wing + (np.interp(plan_d, *zip(*RIDGE)) - middle) * (1 - share ** 2) ** 1.2 + 0.008 * organ(plan_x, plan_d)
    _, half, centre = tail_at(TRUNK_END)
    return high * (1 - behind) + behind * (centre + half * (1 - 0.22 * np.minimum(share_across, 1.1)))


def rim_height(p):
    """The rim lies on the ground, but its hind corners lie on the pelvic fins."""
    return float(np.interp(p[0], [0.205, 0.300, 0.400], [0.036, 0.030, RIM_Y])) if p[1] > 0.70 else RIM_Y


@lru_cache(maxsize=None)
def on_rim(p):
    return any(np.allclose(p, q) for q in OUTLINE) or p[1] < 0.011


@lru_cache(maxsize=None)
def top_y(p):
    return rim_height(p) if on_rim(p) else float(top_at(*p))


def under_y(p):
    if on_rim(p):
        return rim_height(p)
    return float(np.interp(p[1], [F[1], B1[1]], [RIM_Y, UNDER_Y])) if p in EDGE_1 else UNDER_Y  # straight, as the hinge is


def top_uv(p, side):
    return LAYOUT["top"][0] + (side * p[0] + 0.5) * W * DENSITY, LAYOUT["top"][1] + p[1] * W * DENSITY


def under_uv(p, side=1):
    return LAYOUT["under"][0] + p[0] * W * DENSITY, LAYOUT["under"][1] + p[1] * W * DENSITY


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
    flat = [spokes[0], spokes[-1]] if spokes[0][1] == spokes[-1][1] else spokes  # the ground side needs no steps along the trunk
    for (b0, r0), (b1, r1) in zip(flat, flat[1:]):
        add_under(mesh, [b0, r0, r1, b1], side, far=far)


def add_tongue(mesh, line, reached, side, upper=True, depth=(0.0050, 0.12)):
    """A strip from the border `line` of a piece into its neighbour, sinking below the neighbour's skin. It fills the gap when they bend apart."""
    for i in range(len(line) - 1):
        plan = [line[i], line[i + 1], reached[i + 1], reached[i]]
        if upper:
            sunk = [y - min(depth[0], depth[1] * (y - UNDER_Y)) for y in (float(top_at(*p)) for p in plan[2:])]
            add_top(mesh, plan, side, [top_y(plan[0]), top_y(plan[1]), *sunk])
        else:
            sunk = [under_y(q) + min(0.008, 0.14 * (float(top_at(*p)) - UNDER_Y)) for p, q in zip(plan[2:], (line[i + 1], line[i]))]
            add_under(mesh, plan, side, [under_y(plan[0]), under_y(plan[1]), *sunk])


def shifted(p, towards, length):
    way = np.subtract(towards, p)
    return tuple(np.add(p, way / np.linalg.norm(way) * length))


def add_wing(model, side):
    name = "wing_right" if side > 0 else "wing_left"
    pieces = dict(PIECES)
    for key, spokes in PIECES:
        add_wing_piece(model.mesh(f"{name}_{key}"), spokes, side, LEVELS)
    # Hinged pieces reach into the trunk ...
    for key, edge in (("1", EDGE_1), ("2", EDGE_2), ("3", EDGE_3)):
        mesh = model.mesh(f"{name}_{key}")
        inwards = [shifted(p, (0.0, p[1] + (0.04 if key == "1" else 0)), 0.045) for p in edge]
        add_tongue(mesh, edge, inwards, side, depth=(0.0140, 0.20))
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
            reached = [tuple(np.add(p, across * reach)) for p, reach in zip(line, (0.030, 0.030, 0.024, 0.014))]
            beside = {("1_tip", 0): RIM["F-R1"][-2], ("1_tip", -1): RIM["R2-R3"][1], ("2_tip", 0): RIM["R1-R2"][-2], ("2_tip", -1): RIM["R3-R4"][1], ("3_tip", 0): RIM["R2-R3"][-2]}
            reached[-1] = shifted(shifted(r, beside[key, end], 0.012), b, 0.017)
            add_tongue(mesh, line, reached, side)
            # A tilted wedge draws its thick inner corner away from the trunk: a flap below the trunk's skin follows it.
            inner = [shifted(p, r, -0.030) for p in (reached[0], b)]
            low = top_y(b) - 0.006
            add_top(mesh, [b, reached[0], *inner], side, [top_y(b), min(low, float(top_at(*reached[0])) - 0.005), low, low])
            below = [tuple(np.add(b, across * 0.034)), shifted(shifted(r, beside[key, end], 0.014), b, 0.017)]
            add_tongue(mesh, [b, r], below, side, upper=False)
    # The free hind corner beside the tail.
    points = [place(B3, top_y(B3), side), place(R4, top_y(R4), side), place(B3, UNDER_Y, side)]
    add(model.mesh(f"{name}_3_tip"), points, [top_uv(c, side) for c in (B3, R4, B3)], (-side, 0, 1), island="top", mirrored=True)


def body_rows(edge=BODY_EDGE, across=ACROSS):
    """Points across the back, row behind row. The front row lies on the rim, so it follows it."""
    return [[(x * s, d if s == 1 or d != F[1] else d * s) if s else (0.0, 0.0 if d == F[1] else d) for s in across] for x, d in edge]


def body_quads(rows):
    """The back between the midline and the edge of the trunk, right side, as plans of its faces."""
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
    """Height of the facets of the back at a place on the trunk."""
    matrices, heights = facets()
    weights = matrices @ [abs(x), d, 1]
    best = weights.min(axis=1).argmax()
    assert weights[best].min() > -1e-6, (x, d)
    return float(weights[best] @ heights[best])


def add_body(mesh, far=False):
    if far:
        rows = body_rows([F, EDGE_1[2], B1, B2, B3, BODY_EDGE[-1]], (0.0, 0.62, 1.0))
    else:
        rows = body_rows()
    wide, half, middle = tail_at(TRUNK_END)
    # The lower edge of the trunk: place and height. Behind the disc the pelvic fins hide it.
    ground = [(F, RIM_Y), (EDGE_1[1], under_y(EDGE_1[1])), (B1, UNDER_Y), (B2, UNDER_Y), (B3, UNDER_Y), ((wide * SECTION[2][0], TRUNK_END), middle + half * SECTION[2][1])]
    for side in (1, -1):
        for quad in body_quads(rows):
            add_top(mesh, quad, side, far=far)
        for (p, y), (q, z) in zip(ground, ground[1:]):
            start = (0.0, 0.0 if p == F else p[1])
            end = middle - half if q[1] == TRUNK_END else z
            add_under(mesh, [start, p, q, (0.0, q[1])], side, ys=[y, y, z, end], far=far)
        add_flank(mesh, side, far)


def add_flank(mesh, side, far=False):
    name = "flank_right" if side > 0 else "flank_left"
    rows = []
    for index, row in enumerate(FLANK):
        points = [p if len(p) == 3 else (*p, top_y(p)) for p in row]
        if index == 0:
            points.append(FLANK_TOE)
        across = np.concatenate([[0], np.cumsum([np.hypot(q[0] - p[0], q[2] - p[2]) for p, q in zip(points, points[1:])])])
        rows.append([(place(p, p[2], side), (row[0][0] + way, p[1], way / across[2])) for p, way in zip(points, across)])   # unrolled, so that the marbling keeps its scale
    if far:
        rows = [[row[0], row[2]] for row in (rows[0], rows[-1])]
    for row, after in zip(rows, rows[1:]):
        for k in range(len(row) - 1):
            points, attrs = zip(row[k], row[k + 1], *after[k:k + 2][::-1])      # a triangle at the toe
            add(mesh, points, [(LAYOUT[name][0] + (u - 0.058) * W * DENSITY, LAYOUT[name][1] + (d - 0.785) * W * DENSITY) for u, d, _ in attrs], (side, 1, 0),
                island=name, attrs=[(side * u, d, share) for u, d, share in attrs], mirrored=far)


def knob_ring(knob, index, count=6):
    """Corners of a ring of an eye or a spiracle, right side."""
    radius, height, out = knob["rings"][index]
    at = knob["at"]
    result = []
    for a in np.radians(np.arange(count) * 360 / count + 180 / count):
        p = (at[0] + out + radius * np.cos(a), at[1] + 1.12 * radius * np.sin(a))
        ground = skin_height(*p) if index == 0 else skin_height(*at)
        # The eyes look up and a little outwards.
        result.append((p, ground + height - (0.35 * radius * np.cos(a) if index == 2 else 0)))
    return result


def add_knob(mesh, name, knob, side, far=False):
    count = 4 if far else 6
    rings = [knob_ring(knob, i, count) for i in range(len(knob["rings"]))]
    reach = knob["rings"][1][0]
    corner = np.array(LAYOUT[name]) + 1
    at = knob["at"]

    def spot(p):  # places on the picture of the knob, which shows it from above; also the corners' values for the painter
        return (p[0] - at[0]) / reach, (p[1] - at[1]) / reach / 1.12

    def uv(p):
        a, b = spot(p)
        return tuple(corner + (np.array([a, b]) * 1.0 + 1.12) * reach * W * KNOB_DENSITY)
    if far:
        rings = [rings[0], rings[-1]]
    for i, (wide, near) in enumerate(zip(rings, rings[1:])):
        for j in range(count):
            corners = [wide[j], wide[(j + 1) % count], near[(j + 1) % count], near[j]]
            points = [place(p, y, side) for p, y in corners]
            outward = np.mean(points, axis=0) - place(at, 0.02, side)
            if i == 0:
                add(mesh, points, [top_uv(p, side) for p, _ in corners], outward, island="top", mirrored=True)
            else:
                add(mesh, points, [uv(p) for p, _ in corners], outward, island=name, attrs=[spot(p) for p, _ in corners], mirrored=far or side < 0)
    last = rings[-1]
    for fan in [(0, 1, 2, 3)] if far else [(0, 1, 2, 3), (0, 3, 4, 5)]:
        add(mesh, [place(*last[j], side) for j in fan], [uv(last[j][0]) for j in fan], (0, 1, 0), island=name, attrs=[spot(last[j][0]) for j in fan], mirrored=far or side < 0)


def tail_ring(d, shrink=1.0, section=SECTION):
    """Right half of a cross-section from its top to its bottom, with the way round it for the texture."""
    wide, high, middle = tail_at(d)
    points = np.array([place((0, d), middle) + W * shrink * np.array([wide * a, high * b, 0]) for a, b in section])
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return points, way


def tail_uv(d, way, side):
    """Each side has its own texels, so that the marbling of the trunk runs on. The left one lies head to tail beside the right one, as both taper."""
    if side > 0:
        return LAYOUT["tail_right"][0] + (d - TAIL_START) * W * DENSITY, LAYOUT["tail_right"][1] + 1 + way * DENSITY
    return LAYOUT["tail_left"][0] + (TAIL[-1][0] - d) * W * DENSITY, LAYOUT["tail_left"][1] - 1 - way * DENSITY


def add_tail(model, far=False):
    for name, first, last in TAIL_BONES:
        mesh = model.far.setdefault(name, Mesh()) if far else model.mesh(name)
        section = [(0, 1), (0.94, 0), (0, -1)] if far else SECTION
        rings = [(d, *tail_ring(d, section=section)) for d in (TAIL[first][0], TAIL[last][0])]
        if far and first == 0:  # begins a little inside the trunk, whose end has more corners
            rings[0][1][:, 2] -= 0.03 * W
        if not far:  # a sleeve inside the piece before, which fills the gap when the joint bends
            start = TAIL[first][0]
            wide = tail_at(start)[0]
            reach = min(0.8 * wide, 0.07)
            rings.insert(0, (start - reach, tail_ring(start, 0.80)[0] + W * np.array([0, 0.008 if first == 0 else 0, -reach]), rings[0][2]))
        for (d0, p0, w0), (d1, p1, w1) in zip(rings, rings[1:]):
            for k in range(len(p0) - 1):
                points = [p0[k], p1[k], p1[k + 1], p0[k + 1]]
                spots = [(d0, w0[k], w0), (d1, w1[k], w1), (d1, w1[k + 1], w1), (d0, w0[k + 1], w0)]
                middle = np.mean([p0[0], p0[-1], p1[0], p1[-1]], axis=0)
                for side in (1, -1):
                    turned = [p * (side, 1, 1) for p in points]
                    add(mesh, turned, [tail_uv(d, w, side) for d, w, _ in spots], np.mean(turned, axis=0) - middle, island="tail_right" if side > 0 else "tail_left",
                        attrs=[(d, w / ring[-1], side * w / W) for d, w, ring in spots], mirrored=far)


def rounded(outline, times=2):
    """Cuts the corners of an outline, which leaves a smooth one."""
    points = np.asarray(outline, float)
    for _ in range(times):
        after = np.roll(points, -1, axis=0)
        points = np.stack([0.75 * points + 0.25 * after, 0.25 * points + 0.75 * after], axis=1).reshape(-1, 2)
    return points


def sheet_foot(name, along):
    """Height on the tail from which a fin is measured: the skin under a dorsal fin, the axis of the tail for the tail fin."""
    start = SHEETS[name][0]
    if name == "caudal_fin":
        return 0.0700
    size = 0.104 * SHEETS[name][2]
    a, b = (tail_at(d)[2] + tail_at(d)[1] for d in (start, start + size))
    return a + (b - a) * along / size


def add_sheet(mesh, name, far=False):
    """A flat fin, a frame of two faces, cut out by the alpha of the texture."""
    start, outline, size = SHEETS[name]
    points = rounded(np.asarray(outline) * size)
    margin = 0.004
    (d0, h0), (d1, h1) = points.min(axis=0) - margin, points.max(axis=0) + margin
    if name == "caudal_fin":  # wide behind, narrow at its root
        frames = [[(d0, 0.0), (d1, 0.0), (d1, h1), (0.130, h1), (d0, 0.030)], [(d0, 0.0), (d1, 0.0), (d1, h0), (0.085, h0), (d0, -0.030)]]
        frames = [part for f in frames for part in ([f[0], f[1], f[2], f[3]], [f[0], f[3], f[4]])]
    else:
        slope = 0.050 * size
        frames = [[(d0, h0), (d1, h0), (d1, h1), (slope, h1)], [(d0, h0), (slope, h1), (d0 - 0.002, 0.02 * size)]]
    left, top = LAYOUT[name]
    for frame in frames:
        spots = [((d - d0) * W * DENSITY + left + 1, (h1 - h) * W * DENSITY + top + 1) for d, h in frame]
        places = [place((-LEAN * h, start + d), sheet_foot(name, d) + h * np.sqrt(1 - LEAN ** 2)) for d, h in frame]
        add(mesh, places, spots, (1, 0.3, 0), island=name, attrs=frame, mirrored=far)


def add_pelvic(mesh, side, far=False):
    inner, outer = PELVIC
    at = (0, 1, 3, 4) if far else range(5)
    for name, up in (("pelvic_top", 1), ("pelvic_under", -1)):
        spot = lambda p: (LAYOUT[name][0] + 1 + (p[0] - 0.036) * W * DENSITY, LAYOUT[name][1] + 1 + (p[1] - 0.763) * W * DENSITY)
        for i, j in zip(at, list(at)[1:]):
            corners = [inner[i], outer[i], outer[j], inner[j]]
            add(mesh, [place(p, p[2] if up > 0 or p in outer else min(p[2], 0.016), side) for p in corners], [spot(p) for p in corners], (0, up, 0), island=name,
                attrs=[(p[0], p[1]) for p in corners], mirrored=far or side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, place((0, 0.70), 0.02))
    body = model.bone("body", "root", place((0, 0.80), 0.02))
    for side, name in ((-1, "left"), (1, "right")):
        for key, _ in PIECES:
            parent = f"wing_{name}_{key[0]}" if key.endswith("tip") else "body"
            model.bone(f"wing_{name}_{key}", parent, hinge_point(PIVOTS[key], side))
        model.bone(f"pelvic_{name}", "body", place((0.115, 0.86), 0.030, side))
    parent = "body"
    for name, first, _ in TAIL_BONES:
        d = TAIL[first][0]
        model.bone(name, parent, place((0, d), tail_at(d)[2]))
        parent = name
    for name, parent in (("dorsal_fin_1", "tail_2"), ("dorsal_fin_2", "tail_3")):
        start = SHEETS[name][0]
        model.bone(name, parent, place((0, start + 0.012), sheet_foot(name, 0) - 0.010))
        add_sheet(model.mesh(name), name)

    add_body(body)
    for side, name in ((-1, "left"), (1, "right")):
        add_wing(model, side)
        add_knob(body, "eye", EYE, side)
        add_knob(body, "spiracle", SPIRACLE, side)
        add_pelvic(model.mesh(f"pelvic_{name}"), side)
    add_tail(model)
    add_sheet(model.mesh("caudal_fin"), "caudal_fin")
    add_far(model)
    return model


def add_far(model):
    """The version seen from afar: the same outline and texels with fewer steps, without tongues and spiracles."""
    body = model.far["body"] = Mesh()
    add_body(body, far=True)
    coarse = {"1": [(F, F), (EDGE_1[2], RIM["F-R1"][2]), (B1, R1)], "1_tip": [(B1, r) for r in (R1, RIM["R1-R2"][2], R2)], "2": [(B1, R2), (B2, R2)],
              "2_tip": [(B2, r) for r in (R2, RIM["R2-R3"][2], R3)], "3": [(B2, R3), (B3, R3)], "3_tip": [(B3, r) for r in (R3, RIM["R3-R4"][2], R4)]}
    for side, name in ((-1, "left"), (1, "right")):
        for key, spokes in coarse.items():
            mesh = model.far[f"wing_{name}_{key}"] = Mesh()
            add_wing_piece(mesh, spokes, side, (0.0, 0.80, 1.0), far=True)
        add_knob(body, "eye", EYE, side, far=True)
        mesh = model.far[f"pelvic_{name}"] = Mesh()
        add_pelvic(mesh, side, far=True)
    add_tail(model, far=True)
    add_sheet(model.far["caudal_fin"], "caudal_fin", far=True)


# ---------------------------------------------------------------------------------------------
# Colours

GROUND, PALE, BLOTCH, DEEP = (180, 142, 110), (210, 176, 142), (96, 64, 48), (118, 84, 64)
FRINGE, WHITE, MARGIN = (216, 192, 168), (238, 232, 222), (160, 134, 116)
FIELD = 256                   # texels of the square, endless piece of marbling


@lru_cache(maxsize=None)
def marbling(period, seed):
    """An endless net of irregular blotches of about one size, -1 to 1: noise from which only waves of about one length are kept. Sharpened
    twice, dots join to short worms, as in real skin; more often, and they would become the stripes of a zebra."""
    ys, xs = np.mgrid[0:FIELD, 0:FIELD]
    field = paintkit.cell_random(xs, ys, seed) - 0.5
    wave = np.hypot(np.fft.fftfreq(FIELD)[:, None], np.fft.fftfreq(FIELD)[None, :]) * period
    keep = np.exp(-((wave - 1) / 0.50) ** 2)
    for _ in range(2):
        field = np.fft.ifft2(np.fft.fft2(field) * keep).real
        field = np.tanh(1.7 * field / field.std() - 0.80)    # the shift leaves more pale skin than dark
    return np.round(field, 6)


def marble(u, v, period, seed):
    """The net at a place given in shares of W."""
    field = marbling(period, seed)
    s, t = np.asarray(u) * W * DENSITY, np.asarray(v) * W * DENSITY
    i, j = np.floor(s).astype(int), np.floor(t).astype(int)
    a, b = s - i, t - j
    at = lambda di, dj: field[(j + dj) % FIELD, (i + di) % FIELD]
    return (at(0, 0) * (1 - a) + at(1, 0) * a) * (1 - b) + (at(0, 1) * (1 - a) + at(1, 1) * a) * b


def marbled(x, d, coarse, strength=1.0):
    """Brown skin with dark blotches. `coarse` is 1 where they are large, as on the middle of the back, and 0 where they are small, as near the rim."""
    x, d, coarse = np.broadcast_arrays(np.asarray(x, float), np.asarray(d, float), np.asarray(coarse, float))
    broad, middle = noise(x * 7 + 7, d * 7, 3), noise(x * 17 + 9, d * 17, 5)
    colour = mix(np.broadcast_to(np.array(GROUND, float), (*x.shape, 3)), PALE, 0.50 * step(0.45, 0.80, broad))
    colour = mix(colour, DEEP, 0.34 * step(0.46, 0.16, middle))
    large, small = marble(x + 0.9, d + 0.3, 7.8, 21), marble(x + 0.4, d + 0.8, 5.8, 22)
    net = large * coarse + small * (1 - coarse) + 0.55 * (noise(x * 13 + 5, d * 13, 11) - 0.5)    # crowded in some places, scattered in others
    # Pale centres between the blotches, then the blotches, darker in some places than in others.
    colour = mix(colour, PALE, 0.45 * strength * step(-0.70, -1.05, net))
    dark = 0.66 + 0.26 * step(0.70, 0.30, noise(x * 11 + 3, d * 11, 8))
    return mix(colour, BLOTCH, np.clip(dark * strength * (0.72 + 0.28 * coarse), 0, 1) * step(-0.25, 0.50, net))


def paint_top(x, d):
    """The game's light leaves everything that faces up equally bright, so the dome is painted: its flanks are darker, its crest lighter."""
    distance, _ = rim_distance(x, d)
    distance = np.where((d > B3[1]) & (np.abs(x) < 0.185), 0.2, distance)
    ax = np.abs(x)
    # The outermost fin is paler and plainer; the small blotches begin there and grow towards the middle of the back.
    colour = marbled(x, d, step(0.08, 0.26, distance), 0.50 + 0.50 * step(0.015, 0.075, distance))
    reach = 0.014  # wide, for soft transitions
    slope = np.hypot(top_at(ax + reach, d) - top_at(np.abs(ax - reach), d), top_at(x, np.minimum(d + reach, TRUNK_END)) - top_at(x, d - reach)) / (2 * reach)
    colour = colour * (1.06 - 0.26 * np.clip(slope / 1.0, 0, 1))[..., None]
    colour = mix(colour, PALE, 0.16 * step(0.115, 0.146, top_at(x, d)))
    # The electric organs: slightly raised kidneys, set off by a soft furrow.
    raised = paintkit.polyline_distance(ax, d, ORGAN)[0]
    colour = mix(colour, PALE, 0.20 * step(0.070, 0.020, raised))
    colour = mix(colour, DEEP, 0.38 * step(0.017, 0.0, np.abs(raised - 0.083)))
    # The edge of the trunk against the soft fin, plainest behind.
    seam = paintkit.polyline_distance(ax, d, [(0.325, 0.330), (0.300, 0.480), (0.235, 0.680), (0.168, 0.800)])[0]
    colour = mix(colour, DEEP, 0.42 * step(0.024, 0.0, seam))
    # Midline of the nape and the mucous pores behind the spiracles.
    colour = mix(colour, DEEP, 0.22 * step(0.022, 0.004, ax) * step(0.27, 0.34, d) * step(0.80, 0.70, d))
    for i in range(3):
        colour = mix(colour, (222, 194, 162), 0.45 * step(1.3, 0.7, np.hypot(ax - 0.030 * i, d - 0.292 + 0.004 * i) / 0.0055))
    # Hollows round the eyes and the spiracles.
    for knob in (EYE, SPIRACLE):
        away = np.hypot(ax - knob["at"][0], d - knob["at"][1])
        colour = mix(colour, DEEP, 0.28 * step(0.050, 0.032, away) * step(0.016, 0.026, away))
        colour = mix(colour, PALE, 0.35 * step(0.026, 0.016, away))
    # The spiracles again as plain holes: hidden by the raised ones, but seen from afar, where those are left out.
    colour = mix(colour, (66, 48, 40), step(0.018, 0.012, np.hypot(ax - SPIRACLE["at"][0], d - SPIRACLE["at"][1])))
    # The rim: a dusky line, and outside of it the pale edge.
    colour = mix(colour, DEEP, 0.22 * step(0.034, 0.020, distance))
    return mix(colour, FRINGE, 0.68 * step(0.015, 0.0060, distance))


def paint_under(x, d):
    """Off-white with a darker margin. A curtain of skin between the nostrils, a small arched mouth, five pairs of gill slits."""
    distance, where = rim_distance(x, d)
    distance = np.where((d > B3[1]) & (np.abs(x) < 0.185), 0.2, distance)
    colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (222, 208, 192), 0.6 * noise(x * 14, d * 14, 13))
    colour = mix(colour, (214, 196, 180), 0.5 * step(0.12, 0.04, distance))
    wavy = 0.040 + 0.018 * noise(where * 60, where * 0, 11)
    colour = mix(colour, MARGIN, 0.75 * step(wavy, wavy * 0.35, distance))
    organs = paintkit.polyline_distance(x, d, ORGAN)[0]
    colour = mix(colour, (212, 194, 184), 0.55 * step(0.016, 0.0, np.abs(organs - 0.078)))
    curtain = np.maximum(np.abs(x) - 0.040, np.abs(d - 0.118) - 0.014)
    colour = mix(colour, (222, 202, 188), 0.8 * step(0.003, -0.003, curtain))
    colour = mix(colour, (112, 84, 76), step(1.25, 0.80, np.hypot((x - 0.046) / 0.011, (d - 0.108) / 0.010)))
    mouth, _ = paintkit.polyline_distance(x, d, [(0.0, 0.146), (0.022, 0.148), (0.040, 0.158)])
    colour = mix(colour, (206, 172, 160), 0.8 * step(0.018, 0.009, mouth))
    colour = mix(colour, (92, 60, 58), step(0.0080, 0.0040, mouth))
    for i in range(5):
        cx, cd = 0.112 - 0.007 * i, 0.240 + 0.034 * i
        slit, _ = paintkit.polyline_distance(x, d, [(cx - 0.012, cd - 0.003), (cx, cd + 0.002), (cx + 0.012, cd - 0.003)])
        colour = mix(colour, (164, 132, 122), step(0.0075, 0.0035, slit))
    vent = np.hypot(x / 0.010, (d - 0.860) / 0.020)
    return mix(colour, (178, 146, 134), 0.8 * step(1.2, 0.7, vent))


def paint_tail(attrs):
    """Marbled above and at the sides, pale below, with a pale fold of skin along each side."""
    d, girth, x = attrs[..., 0], attrs[..., 1], attrs[..., 2]     # x is unrolled, and so continues that of the back
    colour = marbled(x, d, 0.75 * step(1.40, 1.05, d), ramp(d, [0.9, 1.2, 1.5], [[1.0], [0.85], [0.55]])[..., 0])
    colour = colour * ramp(girth, [0.0, 0.28, 0.36, 0.54, 1.0], [[1.0], [1.0], [1.14], [1.18], [1.0]]) ** step(0.92, 1.10, d)[..., None]     # the light leaves the sides dark
    colour = mix(colour, FRINGE, 0.20 * step(1.0, 1.15, d) * step(0.045, 0.015, np.abs(girth - 0.56)))
    return mix(colour, ramp(d, [0.9, 1.5], [WHITE, (214, 196, 178)]), step(0.62, 0.70, girth))


def paint_flank(attrs):
    """The marbling of the back runs on; towards the foot it becomes that of the pelvic fin."""
    x, d, share = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    colour = marbled(x, d, 0.75 - 0.45 * share, 1.0 - 0.15 * share) * 0.94
    return mix(colour, DEEP, 0.12 * step(0.75, 1.0, share))


def paint_pelvic(attrs, under):
    x, d = attrs[..., 0], attrs[..., 1]
    edge, _ = paintkit.polyline_distance(x, d, [p[:2] for p in PELVIC[1]])
    ray = 0.5 + 0.5 * np.sin(np.arctan2(x - 0.02, d - 0.72) * 46)
    if under:
        colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), (214, 198, 184), 0.4 * ray)
        return mix(colour, MARGIN, 0.7 * step(0.034, 0.012, edge))
    colour = marbled(x, d, 0.3, 0.45 + 0.45 * step(0.02, 0.09, edge))
    colour = mix(colour, DEEP, 0.12 * ray)
    colour = mix(colour, DEEP, 0.30 * step(0.850, 0.805, d) + 0.15 * step(0.032, 0.0, x - np.interp(d, *zip(*[(p[1], p[0]) for p in PELVIC[0]]))))   # shadow of the disc and the tail
    return mix(colour, FRINGE, 0.80 * step(0.014, 0.005, edge))


def paint_knob(name, attrs):
    """The eye, a dark pupil in a pale golden ring on a knob of skin; the spiracle, a hole nearly closed by fingers of skin on its rim."""
    a, b = attrs[..., 0], attrs[..., 1]
    away, angle = np.hypot(a, b), np.arctan2(b, a)
    if name == "eye":
        colour = np.broadcast_to(np.array((172, 134, 102), float), (*a.shape, 3))
        colour = mix(colour, (116, 84, 62), 0.6 * step(0.95, 0.70, away))
        ball = np.hypot(a - 0.24, b)
        colour = np.where((ball < 0.60)[..., None], (206, 176, 112), colour)
        return np.where((np.hypot((a - 0.24) / 0.9, b) < 0.36)[..., None], (22, 18, 18), colour)
    colour = np.broadcast_to(np.array((210, 176, 144), float), (*a.shape, 3))
    finger = 0.5 + 0.5 * np.cos(angle * 6)
    hole = away < 0.80 - 0.24 * step(0.50, 0.70, finger)
    return np.where(hole[..., None], (66, 48, 40), colour)


def within(outline, x, y):
    inside = np.zeros(x.shape, bool)
    for (x0, y0), (x1, y1) in zip(outline, np.roll(outline, -1, axis=0)):
        if y0 != y1:
            inside ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return inside


def paint_sheet(name, attrs):
    """Soft fins with fine rays, paler towards a pale edge, with few small blotches. Bright, as the light leaves what stands upright dark."""
    d, h = attrs[..., 0], attrs[..., 1]
    start, outline, size = SHEETS[name]
    points = rounded(np.asarray(outline) * size)
    edge, _ = paintkit.polyline_distance(d, h, [tuple(p) for p in points if name == "caudal_fin" or p[1] > 0])
    outer = step(0.02, 0.20, d) if name == "caudal_fin" else step(0.0, 0.12 * size, h)
    colour = marbled(d + 0.3, h + start, 0.35, 0.72)
    colour = mix(colour, (214, 178, 146), 0.15 + 0.42 * outer)
    fan = np.arctan2(h, d + 0.05) if name == "caudal_fin" else np.arctan2(d + 0.02, h + 0.05)
    colour = mix(colour, DEEP, 0.16 * (0.5 + 0.5 * np.sin(fan * 44)))
    colour = mix(colour * 1.24, (244, 222, 200), 0.85 * step(0.011, 0.004, edge))
    return colour, within(points, d, h)


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    plans = {
        "top": lambda: paint_top((xs - LAYOUT["top"][0]) / (W * DENSITY) - 0.5, (ys - LAYOUT["top"][1]) / (W * DENSITY)),
        "under": lambda: paint_under(np.maximum(0, (xs - LAYOUT["under"][0]) / (W * DENSITY)), (ys - LAYOUT["under"][1]) / (W * DENSITY)),
    }
    for name, painter in plans.items():
        mask = paintkit.coverage([face for face in faces if face.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = painter()[mask]
        alpha |= mask
    solid = {"tail_right": paint_tail, "tail_left": paint_tail, "flank_right": paint_flank, "flank_left": paint_flank, "eye": lambda a: paint_knob("eye", a), "spiracle": lambda a: paint_knob("spiracle", a), "pelvic_top": lambda a: paint_pelvic(a, False),
             "pelvic_under": lambda a: paint_pelvic(a, True)}
    for name, painter in solid.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for name in SHEETS:     # their outline is cut out by the alpha
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        shown, inside = paint_sheet(name, attrs)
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
    """Rotations of the six pieces of the right fin that raise R1, R2, R3 and R4 by `lift` units."""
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
    """Moves both sides alike; `lift(phase)` gives the heights of R1 to R4 above their rest."""
    poses = {}
    for key, _ in PIECES:
        for name, mirror in (("right", (1, 1, 1)), ("left", (1, -1, -1))):
            def rotation(phase, key=key, mirror=mirror):
                if phase not in poses:
                    poses[phase] = wing_pose([W * height for height in lift(phase)])
                return poses[phase][key] * mirror
            clip.rotate(f"wing_{name}_{key}", rotation)


def ripple(phase, amplitudes, lag, mean=0.0, cycles=1):
    return [a * (mean + sine(phase, cycles, lag * i)) for i, a in enumerate(amplitudes)]


def beat(clip, amplitudes, lags, bend=0.0):
    """The tail beats from side to side, more and later towards the fin at its end."""
    for (name, *_), amplitude, lag in zip(TAIL_BONES, amplitudes, lags):
        clip.rotate(name, lambda phase, a=amplitude, l=lag: (bend, a * sine(phase, 1, l), 0))


LAID = 11     # degrees by which the tail fin lies over on the ground, as its lower lobe is longer than the tail is high


def animations():
    clips = {}

    # At rest on the ground it breathes in through the spiracles: the back rises a little, the rim stays down and stirs.
    idle = animkit.Clip(4.0, 40)
    breath = lambda phase: 0.0040 * (1 - np.cos(2 * np.pi * phase))
    idle.track("body", "position", lambda phase: (0, W * breath(phase), 0))
    wave(idle, lambda phase: [-breath(phase) + a * (1 + sine(phase, 1, 90 * i)) for i, a in enumerate((0.002, 0.004, 0.005, 0.002))])
    beat(idle, (0.5, 0.9, 1.4, 2.2), (0, 45, 90, 135))
    idle.rotate("caudal_fin", lambda phase: (0, 2.2 * sine(phase, 1, 135), LAID))
    clips["idle"] = idle

    # Swimming as a slow fish: the tail drives it, the disc stays stiff and only its rim ripples.
    swim = animkit.Clip(0.9, 36)
    swim.rotate("root", lambda phase: (0, 2.2 * sine(phase, 1, 160), 0))
    beat(swim, (11, 14, 15, 17), (0, 40, 80, 125))
    wave(swim, lambda phase: ripple(phase, (0.007, 0.018, 0.022, 0.008), 75, 0.3))
    swim.track("body", "position", lambda phase: (0, 0.004 * W * sine(phase, 2, 60), 0))
    for name, sign in (("left", -1), ("right", 1)):
        swim.rotate(f"pelvic_{name}", lambda phase, s=sign: (0, 0, s * 3 * sine(phase, 1, 200)))
    for name, lag in (("dorsal_fin_1", 70), ("dorsal_fin_2", 105)):
        swim.rotate(name, lambda phase, l=lag: (6, 0, 5 * sine(phase, 1, l)))
    clips["swim"] = swim

    # Fleeing: the same, three times as fast, with the fins laid back.
    dart = animkit.Clip(0.34, 24)
    dart.rotate("root", lambda phase: (0, 3.6 * sine(phase, 1, 160), 0))
    beat(dart, (15, 18, 19, 20), (0, 40, 80, 125))
    wave(dart, lambda phase: ripple(phase, (0.010, 0.024, 0.032, 0.012), 75, 0.4))
    for name, sign in (("left", -1), ("right", 1)):
        dart.hold(f"pelvic_{name}", "rotation", (0, sign * 8, 0))
    for name in ("dorsal_fin_1", "dorsal_fin_2"):
        dart.hold(name, "rotation", (-24, 0, 0))
    clips["dart"] = dart

    # On land it lies on its belly, slaps the rim on the ground and throws the tail about.
    flop = animkit.Clip(1.6, 40)
    slap = lambda phase, lag: max(0.0, sine(phase, 3, lag)) ** 0.8 * (1.0 - 0.45 * (0.5 - 0.5 * np.cos(2 * np.pi * phase)))
    wave(flop, lambda phase: [a * slap(phase, 35 * i) for i, a in enumerate((0.030, 0.070, 0.070, 0.022))])
    flop.track("body", "position", lambda phase: (0, 0.012 * W * slap(phase, 40), 0))
    flop.rotate("body", lambda phase: (-2.5 * slap(phase, 20), 0, 0))
    strike = lambda phase, lag: 0.5 - 0.5 * np.cos(2 * np.pi * phase - np.radians(lag))
    for index, ((name, *_), low, high, sideways) in enumerate(zip(TAIL_BONES, (2, 2, 1, 0), (12, 12, 9, 6), (12, 14, 14, 16))):
        flop.rotate(name, lambda phase, a=low, b=high, c=sideways, i=index: (a + (b - a) * strike(phase, 25 * i), c * sine(phase, 2, 40 * i), 0))
    clips["flop"] = flop

    # The strike, which the game blends over the others for a few ticks: the front rears up on the hind edge of the disc and the rim folds
    # down on both sides, so that the disc arches over the prey. When it ends, the ray drops on it.
    gape = animkit.Clip(1.0, 4)
    gape.hold("body", "rotation", (-24, 0, 0))
    gape.hold("body", "position", (0, 0.012 * W, 0))
    pose = wing_pose([W * height for height in (-0.052, -0.100, -0.045, 0.0)])
    for key, _ in PIECES:
        gape.hold(f"wing_right_{key}", "rotation", pose[key])
        gape.hold(f"wing_left_{key}", "rotation", pose[key] * (1, -1, -1))
    for name, angle in (("tail_1", 18), ("tail_2", 11), ("pelvic_left", 16), ("pelvic_right", 16)):
        gape.hold(name, "rotation", (angle, 0, 0))
    clips["gape"] = gape

    # By day in the sand, whose surface is y = 0: eyes, spiracles, a faint dome and the tips of the fins look out. Only the breath moves it.
    buried = animkit.Clip(5.0, 40)
    buried.track("body", "position", lambda phase: (0, W * (-0.149 + 0.0035 * sine(phase, 1)), 0))
    buried.hold("body", "rotation", (-5, 0, 0))
    for name, angle in (("tail_1", 2), ("tail_2", 4), ("tail_3", 3)):
        buried.hold(name, "rotation", (angle, 0, 0))
    for name in ("dorsal_fin_1", "dorsal_fin_2"):
        buried.hold(name, "rotation", (-8, 0, 0))
    clips["buried"] = buried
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", ray.json(bounds=(1.0, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(ray) if args.layout else paint(ray)))
