"""Banded coral shrimp (Stenopus hispidus): model, texture and animations.

    python tools/species/banded_coral_shrimp.py            writes the three asset files
    python tools/species/banded_coral_shrimp.py --layout   writes a texture that shows the layout instead

A grown one, 5 cm from the tip of the rostrum to the end of the tail fan at real size, 16 units to the block, so 0.8 units.
It stands on the ground, y = 0, on the second, fourth and fifth pair of legs; the third carries the great claws.

All measures below are shares of this length: x to the side, y up, and s from the tip of the rostrum backwards; `place` turns
them into units of the model. The bands are painted by the place on the animal, on the claws by the way along the whole limb,
so they run on from one bone to the next. The animations say where feet are and where claws and feelers point.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "banded_coral_shrimp"
WIDTH, HEIGHT = 256, 160
SIZE = 0.8
DENSITY = 200           # texels to the length of the animal
SIDES = (("left", -1), ("right", 1))
UP = np.array([0, 1.0, 0])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, s):
    return SIZE * np.array([x, y, s - 0.5])


def flipped(p, side):
    return np.asarray(p, float) * (side, 1, 1)


# ---------------------------------------------------------------------------------------------
# Where the parts lie on the texture: width and height in texels, packed in rows with a gap between them.

BOXES = {"body": (160, 64), "palm": (82, 28), "fringe_palm": (82, 6), "fringe_out": (82, 6), "carpus": (50, 18), "eye": (8, 16), "arm": (108, 15), "belly": (160, 28), "fringe_arm": (62, 6), "fringe_carpus": (50, 6),
         "finger": (42, 9), "rostrum": (32, 14), "scale": (40, 13), "uropod": (40, 14), "telson": (40, 7), "coxa": (26, 9), "maxilliped": (34, 9), "pleopod": (20, 12),
         "pincer": (14, 8), "leg_upper": (68, 3), "leg_lower": (80, 3), "thread": (96, 2), "fringe_body": (152, 6)}
#         left upper corner
CORNER = {"body": (2, 2), "palm": (168, 2), "fringe_palm": (168, 34), "fringe_out": (168, 44), "carpus": (168, 54), "eye": (222, 54), "maxilliped": (168, 81), "coxa": (206, 81),
          "belly": (2, 70), "finger": (168, 94), "rostrum": (214, 94), "arm": (2, 102), "fringe_arm": (114, 102), "fringe_carpus": (180, 107), "scale": (114, 112), "uropod": (158, 116), "telson": (202, 116),
          "pleopod": (232, 74), "pincer": (234, 54), "fringe_body": (2, 128), "leg_upper": (2, 138), "leg_lower": (74, 138), "thread": (2, 145)}


def spot(island, u, v):
    """Texels from the left upper corner of a part; both in shares of the animal's length."""
    x, y = CORNER[island]
    return x + u * DENSITY, y + v * DENSITY


# ---------------------------------------------------------------------------------------------
# Body. Each ring is the right half of a section: middle of the back, shoulder, flank, lower edge.

#            s      top    bottom  half width
HEAD = [(0.062, 0.392, 0.305, 0.028), (0.150, 0.436, 0.256, 0.066), (0.260, 0.462, 0.220, 0.092), (0.378, 0.456, 0.224, 0.095)]
TAIL_1 = [(0.372, 0.447, 0.234, 0.090), (0.475, 0.458, 0.250, 0.088), (0.580, 0.436, 0.268, 0.070)]
TAIL_2 = [(0.572, 0.430, 0.274, 0.066), (0.700, 0.383, 0.268, 0.050), (0.842, 0.333, 0.256, 0.036)]
PIVOTS = {"body": (0, 0.320, 0.300), "tail_1": (0, 0.360, 0.376), "tail_2": (0, 0.375, 0.576), "tail_fan": (0, 0.297, 0.832)}
FLANK = 0.330   # the height that lies on a level line of the texture
FRONT, LEVEL = 0.052, 0.168     # which s lies on the left edge of the picture of the body, and how far down the flank lies


def ring(s, top, bottom, half):
    high = top - bottom
    return [(0, top, s), (0.68 * half, top - 0.16 * high, s), (half, top - 0.54 * high, s), (0.62 * half, bottom, s)]


def lay(points):
    """The ring on the texture: along the body as from the side, around it unrolled. Also how far round each point is, 0 to 1."""
    points = np.array(points)
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))])
    v = 0.35 * (FLANK - points[2, 1]) + arc - arc[2]
    return [spot("body", s - FRONT, LEVEL + a) for (_, _, s), a in zip(points, v)], arc / arc[-1]


def add_skin(mesh, stations, far=False):
    rings = [ring(*station) for station in stations]
    picked = (0, 2, 3) if far else (0, 1, 2, 3)
    for r0, r1 in zip(rings, rings[1:]):
        (uv0, q0), (uv1, q1) = lay(r0), lay(r1)
        middle = np.mean([place(*r0[0]), place(*r1[0]), place(0, *r0[3][1:]), place(0, *r1[3][1:])], axis=0)
        for k, m in zip(picked, picked[1:]):
            for side in (1, -1):
                mesh.add([place(*p) * (side, 1, 1) for p in (r0[k], r1[k], r1[m], r0[m])], [uv0[k], uv1[k], uv1[m], uv0[m]], inside=middle, island="body",
                         attrs=[(r0[k][2], q0[k]), (r1[k][2], q1[k]), (r1[m][2], q1[m]), (r0[m][2], q0[m])], mirrored=far or side < 0)
        (x0, y0, s0), (x1, y1, s1) = r0[3], r1[3]
        flat = [(x0, s0), (x1, s1), (-x1, s1), (-x0, s0)]
        mesh.add([place(x, y, s) for (x, s), y in zip(flat, (y0, y1, y1, y0))], [spot("belly", s - FRONT, 0.07 + x) for x, s in flat],
                 inside=middle, island="belly", attrs=flat, mirrored=far)


def add_collar(mesh, station, pivot, reach, sink):
    """The front of a tail piece, which stays hidden inside the piece before it until the tail is snapped under the body."""
    s = station[0]
    back = ring(*station)
    front = [(0.88 * x, y - sink, s - reach) for x, y, _ in back]
    uv_back = lay(back)[0]
    uv_front = [(u + reach * DENSITY, v) for u, v in uv_back]     # the colours behind it, so that no piece of the band before shows
    for k in (0, 1):
        for side in (1, -1):
            mesh.add([place(*p) * (side, 1, 1) for p in (front[k], back[k], back[k + 1], front[k + 1])], [uv_front[k], uv_back[k], uv_back[k + 1], uv_front[k + 1]],
                     inside=place(*pivot), island="body", mirrored=True)


FRINGE = 0.026      # height of the sheets that carry the spines
SUNK = 0.004        # how deep they stand in the skin


def add_back_spines(mesh, stations):
    for (s0, top0, *_), (s1, top1, *_) in zip(stations, stations[1:]):
        corners = [(s0, top0 + FRINGE, 0), (s1, top1 + FRINGE, 0), (s1, top1 - SUNK, 1), (s0, top0 - SUNK, 1)]
        mesh.add([place(0, y, s) for s, y, _ in corners], [spot("fringe_body", s - 0.09, v * (FRINGE + SUNK)) for s, _, v in corners], outward=(1, 0, 0), island="fringe_body",
                 attrs=[(s, FRINGE - v * (FRINGE + SUNK)) for s, _, v in corners])


def add_rostrum(mesh, far=False):
    """A short spike between the eyes, a little turned up at its end."""
    corners = [(0.0, 0.434), (0.150, 0.458), (0.150, 0.425), (0.0, 0.401)]
    mesh.add([place(0, y, s) for s, y in corners], [spot("rostrum", s, 0.440 - y + 0.1 * s) for s, y in corners], outward=(1, 0, 0), island="rostrum", attrs=corners, mirrored=far)


def add_leaf(mesh, name, foot, along, across, length, low, high, mirrored, far=False, outward=(0, 1, 0)):
    """A sheet of a leaf's shape, cut out by the texture: from `foot`, `length` long, from `low` to `high` across."""
    foot, along, across = np.array(foot), unit(along), np.array(across, float)
    across = unit(across - along * np.dot(across, along))
    corners = [(0, low), (length, low), (length, high), (0, high)]
    mesh.add([SIZE * (foot - (0, 0, 0.5) + p * along + q * across) for p, q in corners], [spot(name, p, high - q) for p, q in corners], outward=outward,
             island=name, attrs=corners, mirrored=mirrored or far)


EYE_ROOT, EYE = np.array([0.030, 0.380, 0.112]), np.array([0.066, 0.396, 0.094])


def add_eye(mesh, side, far=False):
    """A small ball on a short stalk, standing out sideways: a widening stalk, and before it the front of the eye, cut out round."""
    axis = unit(EYE - EYE_ROOT)
    a = unit(np.cross(axis, UP))
    b = np.cross(a, axis)
    turns = np.radians(np.arange(4) * 90 + 45)
    x, y = CORNER["eye"]

    def circle(along, radius):
        return [place(*((EYE + along * axis + radius * (np.cos(t) * a + np.sin(t) * b)) * (side, 1, 1))) for t in turns]
    root, back, front = circle(-0.034, 0.012), circle(0.002, 0.0215), circle(0.006, 0.0285)
    middle = place(*((EYE - 0.012 * axis) * (side, 1, 1)))
    if not far:
        for i in (0, 1, 3):     # nobody sees the fourth side, which looks down on the cheek
            j = (i + 1) % 4
            mesh.add([root[i], root[j], back[j], back[i]], [(x, y), (x + 6, y), (x + 6, y + 6), (x, y + 6)], inside=middle, island="eye", mirrored=True)
    mesh.add(front, [(x, y + 8), (x + 8, y + 8), (x + 8, y + 16), (x, y + 16)], outward=axis * (side, 1, 1), island="eye", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Feelers: six white threads that stand out like a star, two pairs of antennules and one, the longest, of antennae.

FEELERS = {"antenna": [(0.034, 0.330, 0.080), (0.170, 0.435, -0.060), (0.400, 0.535, -0.110), (0.680, 0.590, 0.040), (0.880, 0.560, 0.340)],
           "antennule_outer": [(0.020, 0.362, 0.070), (0.110, 0.475, -0.110), (0.300, 0.615, -0.360), (0.560, 0.690, -0.620)],
           "antennule_inner": [(0.012, 0.370, 0.070), (0.042, 0.535, -0.090), (0.105, 0.735, -0.310), (0.190, 0.880, -0.590)]}
FEELER_WIDTHS = (0.0160, 0.0150, 0.0145, 0.0140, 0.0125)
LEANS = {"antenna": 20, "antennule_outer": 40, "antennule_inner": 65}
ANTENNA_BEND = 2


def add_thread(mesh, points, widths, lean, root=True):
    """A strip along points, turned about its own length by `lean` degrees out of the upright and more and more towards its end,
    so that it never vanishes whole for anybody who sees it edge on."""
    points = [np.array(p, float) for p in points]
    x, y = CORNER["thread"]
    edges = []
    for i, (p, width) in enumerate(zip(points, widths)):
        along = unit(points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)])
        across = about(along, lean + np.sign(lean) * 28 * (i + (0 if root else 2))) @ unit(UP - along * along[1])
        edges.append((p + 0.5 * width * across, p - 0.5 * width * across))
    for i in range(len(points) - 1):
        start = 0 if root and i == 0 else 8     # the first texels are darker, for the foot
        end = min(start + np.linalg.norm(points[i + 1] - points[i]) * DENSITY, 96)
        mesh.add([place(*p) for p in (edges[i][0], edges[i + 1][0], edges[i + 1][1], edges[i][1])], [(x + start, y), (x + end, y), (x + end, y + 2), (x + start, y + 2)],
                 outward=(0, 1, 0), island="thread", mirrored=True)


def add_feelers(model, word, side):
    for name, path in FEELERS.items():
        path, lean = [flipped(p, side) for p in path], side * LEANS[name]
        bone = f"{name}_{word}"
        base, far = model.bone(bone, "body", place(*path[0])), model.far.setdefault(bone, Mesh())
        if name == "antenna":
            tip = model.bone(f"{bone}_tip", bone, place(*path[ANTENNA_BEND]))
            tip_far = model.far[f"{bone}_tip"] = Mesh()
            add_thread(base, path[:ANTENNA_BEND + 1], FEELER_WIDTHS, lean)
            add_thread(tip, path[ANTENNA_BEND:], FEELER_WIDTHS[2:], lean, root=False)
            add_thread(far, [path[0], path[ANTENNA_BEND]], (0.016, 0.016), lean)
            add_thread(tip_far, path[ANTENNA_BEND:], (0.016, 0.015, 0.012), lean, root=False)
        else:
            add_thread(base, path, FEELER_WIDTHS[:3] + FEELER_WIDTHS[4:], lean)
            add_thread(far, [path[0], path[2], path[3]], (0.016, 0.016, 0.012), lean)


# ---------------------------------------------------------------------------------------------
# The thin legs. A piece is a roof of two narrow sheets, visible from every side. The third pair are the claws.

#        hip                    knee                   foot
LEGS = {1: ((0.026, 0.226, 0.190), (0.120, 0.285, 0.070), (0.090, 0.110, -0.040)),
        2: ((0.034, 0.222, 0.222), (0.205, 0.312, 0.080), (0.250, 0.000, 0.000)),
        4: ((0.044, 0.224, 0.318), (0.335, 0.345, 0.300), (0.430, 0.000, 0.270)),
        5: ((0.040, 0.226, 0.350), (0.275, 0.345, 0.530), (0.350, 0.000, 0.660))}
WALKING = (2, 4, 5)
#          thickness at both ends
PIECES = {"leg_upper": (0.0165, 0.0135), "leg_lower": (0.0160, 0.0095)}
LEG_ROWS = 3


def add_roof(mesh, name, a, b, over, slim=1.0, mirrored=True, far=False):
    """One piece of a leg from a to b, points in shares; the texture runs from the ridge down either side."""
    x, y = CORNER[name]
    thick, thin = (slim * t for t in PIECES[name])
    along = unit(b - a)
    over = unit(over - along * np.dot(over, along))
    side = np.cross(along, over)
    length = np.linalg.norm(b - a)
    flat = [(0, 0), (length, 0), (length, 1), (0, 1)]
    uvs = [(x + p * DENSITY, y + q * LEG_ROWS) for p, q in flat]
    if far:  # one sheet, turned so that it is broad for whoever looks at the flank, from level or from above
        tilted = unit(over + 0.5 * side) if name.endswith("upper") else unit(side + 0.2 * over)
        thick, thin = 0.55 * thick, 0.65 * thin
        mesh.add([place(*p) for p in (a + thick * tilted, b + thin * tilted, b - thin * tilted, a - thick * tilted)], uvs, outward=(0, 1, 0), island=name, mirrored=True)
        return
    for way in (1, -1):
        def edge(p, size):
            return p + 0.6 * size * over, p - 0.6 * size * over + way * 0.62 * size * side
        (ra, la), (rb, lb) = edge(a, thick), edge(b, thin)
        mesh.add([place(*p) for p in (ra, rb, lb, la)], uvs, outward=way * side + 0.4 * over, island=name, attrs=flat, mirrored=mirrored or way < 0)


class Leg:
    def __init__(self, number, side):
        self.number, self.side = number, side
        self.points = [flipped(p, side) for p in LEGS[number]]
        self.hip, self.knee, self.foot = (place(*p) for p in self.points)
        a, b = self.knee - self.hip, self.foot - self.knee
        self.thigh, self.shin = np.linalg.norm(a), np.linalg.norm(b)
        self.hinge = unit(np.cross(a, b))
        self.name = f"leg_{'right' if side > 0 else 'left'}_{number}"

    def solve(self, foot, hip):
        """How thigh and shin are turned, in the space of the model, when the foot stands there."""
        way = foot - hip
        far = min(np.linalg.norm(way), 0.999 * (self.thigh + self.shin))
        e = unit(way)
        rest = self.foot - self.hip
        yaw = np.arctan2(way[2], way[0]) - np.arctan2(rest[2], rest[0])
        n = about((0, -1, 0), np.degrees(yaw)) @ self.hinge
        n = unit(n - e * np.dot(e, n))
        cos = np.clip((self.thigh ** 2 + far ** 2 - self.shin ** 2) / (2 * self.thigh * far), -1, 1)
        knee = self.thigh * (cos * e + np.sqrt(1 - cos ** 2) * np.cross(e, n))
        return self.turned(knee, far * e - knee, n)

    def turned(self, thigh, shin, hinge):
        return frame(thigh, hinge) @ frame(self.knee - self.hip, self.hinge).T, frame(shin, hinge) @ frame(self.foot - self.knee, self.hinge).T

    def point(self, thigh, shin):
        """The same when both pieces point in these directions, given for the right side."""
        thigh, shin = flipped(thigh, self.side), flipped(shin, self.side)
        return self.turned(thigh, shin, np.cross(thigh, shin))


def add_leg(model, leg):
    hip, knee, foot = leg.points
    slim = {1: 0.75, 2: 0.88}.get(leg.number, 1.0)
    first = leg.side > 0 and leg.number == 5    # the longest, so its picture serves all of them
    upper = model.bone(leg.name, "body", leg.hip)
    lower = model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    far_upper, far_lower = (model.far.setdefault(name, Mesh()) for name in (leg.name, f"{leg.name}_lower"))
    outer = unit(np.array([leg.side * 0.9, 0.45, 0.0]))
    for mesh, far, name, a, b, over in ((upper, far_upper, "leg_upper", hip, knee, UP), (lower, far_lower, "leg_lower", knee, foot, outer)):
        reach = a - 0.004 * unit(b - a)
        if mesh is lower and leg.number in (1, 2):
            b = b - 0.045 * unit(b - a)     # the rest is the pincer
        add_roof(mesh, name, reach, b, over, slim, mirrored=not first, far=leg.number == 1 and mesh is upper)
        add_roof(far, name, reach, b, over, slim, far=True)
    if leg.number in (1, 2):  # the small pincers; they end where the foot is
        along = unit(foot - knee)
        add_leaf(lower, "pincer", foot - 0.066 * along, along, (0, -0.5, -1.0), 0.066, -0.018, 0.018, not (leg.side > 0 and leg.number == 1), outward=(leg.side, 0, 0))


# ---------------------------------------------------------------------------------------------
# The great claws. `p` runs along the whole limb, from the body to the tips of the fingers.

SHOULDER, ELBOW, WRIST, KNUCKLE = (np.array(p) for p in ((0.046, 0.228, 0.270), (0.450, 0.400, 0.060), (0.580, 0.375, -0.105), (0.545, 0.305, -0.440)))
INNER = np.array([-0.62, 0.78, 0.0])        # where the moving finger sits, and the rows of longest spines
P_ELBOW = np.linalg.norm(ELBOW - SHOULDER)
P_WRIST = P_ELBOW + np.linalg.norm(WRIST - ELBOW)
P_KNUCKLE = P_WRIST + np.linalg.norm(KNUCKLE - WRIST)
FINGER = 0.185
P_END = P_KNUCKLE + FINGER
#         (p, half height towards the inner edge, towards the outer edge, half thickness)
ARM = [(0.0, 0.017, 0.017, 0.015), (0.225, 0.020, 0.018, 0.017), (P_ELBOW + 0.006, 0.040, 0.034, 0.032)]
CARPUS = [(P_ELBOW - 0.022, 0.026, 0.026, 0.024), (P_ELBOW + 0.110, 0.045, 0.040, 0.037), (P_WRIST + 0.006, 0.036, 0.034, 0.030)]
PALM = [(P_WRIST - 0.022, 0.026, 0.026, 0.023), (P_WRIST + 0.095, 0.056, 0.050, 0.038), (P_KNUCKLE, 0.050, 0.044, 0.033)]
#          along beyond the knuckle, inner and outer edge, half thickness
MOVING = [(-0.012, 0.050, 0.006, 0.026), (0.095, 0.050, 0.020, 0.015), (FINGER - 0.006, 0.026, 0.026, 0.0)]
FIXED = [(-0.012, -0.002, -0.045, 0.026), (0.095, -0.013, -0.042, 0.015), (FINGER, -0.016, -0.016, 0.0)]


class Piece:
    """The straight stretch of a claw between two joints."""

    def __init__(self, start, end, p, side):
        self.side, self.p, self.start = side, p, start
        self.along = unit(end - start)
        self.across = unit(INNER - self.along * np.dot(INNER, self.along))
        self.over = np.cross(self.along, self.across)
        self.over *= np.sign(self.over[1]) or 1

    def at(self, p, a, c):
        return place(*flipped(self.start + (p - self.p) * self.along + a * self.across + c * self.over, self.side))

    @property
    def axis(self):
        return flipped(self.along, self.side)


def claw_pieces(side):
    return {"arm": Piece(SHOULDER, ELBOW, 0.0, side), "carpus": Piece(ELBOW, WRIST, P_ELBOW, side), "palm": Piece(WRIST, KNUCKLE, P_WRIST, side)}


def add_limb(mesh, piece, island, stations, points, far=False):
    """Skin over stations. `points` are half a section, from the inner edge to the outer: share of the half height, of the thickness."""
    rows = []
    for p, inner, outer, thick in stations:
        rows.append([(p, a * (inner if a > 0 else outer), c * thick) for a, c in points])
    wide = max(np.sum(np.hypot(*np.diff(np.array(row)[:, 1:], axis=0).T)) for row in rows)
    start = stations[0][0]
    for r0, r1 in zip(rows, rows[1:]):
        middle = np.mean([piece.at(p, a, 0) for p, a, _ in (r0[0], r0[-1], r1[0], r1[-1])], axis=0)
        for way in (1, -1):
            for k in range(len(points) - 1):
                corners, flat = [r0[k], r1[k], r1[k + 1], r0[k + 1]], []
                for (p, _, _), row, i in zip(corners, (r0, r1, r1, r0), (k, k, k + 1, k + 1)):
                    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.array(row)[:, 1:], axis=0).T))])
                    flat.append((p, arc[i] - arc[-1] / 2, arc[i] / arc[-1]))
                mesh.add([piece.at(p, a, way * c) for p, a, c in corners], [spot(island, p - start, wide / 2 + v) for p, v, _ in flat], inside=middle, island=island,
                         attrs=[(p, t) for p, _, t in flat], mirrored=far or way < 0 or piece.side < 0)


def add_spines(mesh, piece, island, first, last, way):
    """A row of spines along one edge, cut out of a sheet. `first` and `last` are p and height of the edge."""
    corners = [(first[0], first[1] + FRINGE, FRINGE), (last[0], last[1] + FRINGE, FRINGE), (last[0], last[1] - SUNK, -SUNK), (first[0], first[1] - SUNK, -SUNK)]
    mesh.add([piece.at(p, way * a, 0) for p, a, _ in corners], [spot(island, p - first[0], FRINGE - h) for p, _, h in corners], outward=flipped(piece.over, piece.side), island=island,
             attrs=[(p, h) for p, _, h in corners], mirrored=piece.side < 0)


DIAMOND = [(1, 0), (0, 1), (-1, 0)]
HEXAGON = [(1, 0), (0.45, 1), (-0.45, 1), (-1, 0)]


def add_finger(mesh, piece, stations, own, far=False):
    """Three sides that taper into a point: a broad one towards the other finger, and two that meet in a ridge behind it."""
    rows = []
    for d, inner, outer, thick in stations:
        ridge, broad = (inner, outer) if stations is MOVING else (outer, inner)
        rows.append([(P_KNUCKLE + d, broad, thick), (P_KNUCKLE + d, ridge, 0), (P_KNUCKLE + d, broad, -thick)])
    if far:
        rows = [rows[0], rows[-1]]
    for r0, r1 in zip(rows, rows[1:]):
        middle = np.mean([piece.at(*p) for p in (*r0, *r1)], axis=0)
        for i, (v0, v1) in enumerate(((0, 0.6), (0.6, 0), (0.6, 1))[:2 if far else 3]):
            j = (i + 1) % 3
            corners = [(r0[i], v0), (r1[i], v0), (r1[j], v1), (r0[j], v1)]
            mesh.add([piece.at(*p) for p, _ in corners], [spot("finger", p[0] - P_KNUCKLE + 0.012, v * 0.045) for p, v in corners], inside=middle, island="finger",
                     attrs=[(p[0], v) for p, v in corners], mirrored=far or not own or i == 1)


FINGER_PIVOT = (P_KNUCKLE - 0.004, 0.028)


def add_claw(model, word, side):
    pieces = claw_pieces(side)
    arm, carpus, palm = pieces.values()
    names = [f"claw_{word}", f"claw_{word}_carpus", f"claw_{word}_hand", f"claw_{word}_finger"]
    pivots = place(*flipped(SHOULDER, side)), place(*flipped(ELBOW, side)), place(*flipped(WRIST, side)), palm.at(*FINGER_PIVOT, 0)
    meshes, far = [], []
    for name, parent, pivot in zip(names, ("body", *names), pivots):
        meshes.append(model.bone(name, parent, pivot))
        far.append(model.far.setdefault(name, Mesh()))
    for i, (island, piece, stations, points) in enumerate((("arm", arm, ARM, DIAMOND), ("carpus", carpus, CARPUS, DIAMOND), ("palm", palm, PALM, HEXAGON))):
        add_limb(meshes[i], piece, island, stations, points)
    add_spines(meshes[0], arm, "fringe_arm", (0.225, 0.020), (P_ELBOW, 0.0395), 1)
    add_spines(meshes[1], carpus, "fringe_carpus", (P_ELBOW + 0.03, 0.036), (P_WRIST, 0.040), 1)
    add_spines(meshes[2], palm, "fringe_palm", (P_WRIST + 0.045, 0.043), (P_KNUCKLE, 0.053), 1)
    add_spines(meshes[2], palm, "fringe_out", (P_WRIST + 0.045, 0.039), (P_KNUCKLE, 0.047), -1)
    end = [(P_KNUCKLE, 0.050, 0), (P_KNUCKLE, 0.0, 0.033), (P_KNUCKLE, -0.044, 0), (P_KNUCKLE, 0.0, -0.033)]
    x, y = spot("palm", P_KNUCKLE - PALM[0][0], 0.05)
    meshes[2].add([palm.at(*p) for p in end], [(x - 5, y), (x - 1, y - 4), (x - 1, y), (x - 1, y + 4)], outward=palm.axis, island="palm", mirrored=True)
    add_finger(meshes[2], palm, FIXED, side > 0)
    add_finger(meshes[3], palm, MOVING, False)
    # from afar: flat sides only
    add_flat(far[0], arm, "arm", ARM)
    add_flat(far[1], carpus, "carpus", (CARPUS[0], CARPUS[1], CARPUS[2])[::2], broad=1.35)
    add_flat(far[2], palm, "palm", (PALM[0], PALM[2]), broad=1.25)
    add_finger(far[2], palm, FIXED, False, far=True)
    add_finger(far[3], palm, MOVING, False, far=True)


def add_flat(mesh, piece, island, stations, broad=1.1):
    """A roof of two sheets in place of a limb with a full section."""
    start = stations[0][0]
    rows = CORNER[island][1] + BOXES[island][1] / 2 - 0.5
    for (p0, i0, o0, t0), (p1, i1, o1, t1) in zip(stations, stations[1:]):
        for way in (1, -1):
            corners = [(p0, way * broad * (i0 if way > 0 else o0), -0.4 * t0), (p1, way * broad * (i1 if way > 0 else o1), -0.4 * t1), (p1, 0, t1), (p0, 0, t0)]
            mesh.add([piece.at(*p) for p in corners], [(spot(island, p - start, 0)[0], rows - 0.45 * a * DENSITY) for p, a, _ in corners],
                     outward=flipped(piece.over + 0.5 * way * piece.across, piece.side), island=island, mirrored=True)


# ---------------------------------------------------------------------------------------------

PLEOPODS = {1: ("tail_1", 0.415, 0.250), 2: ("tail_1", 0.478, 0.256), 3: ("tail_1", 0.540, 0.268), 4: ("tail_2", 0.610, 0.278), 5: ("tail_2", 0.680, 0.274)}


def add_tail_fan(mesh, far=False):
    x0, x1 = 0.020, 0.010
    for side in (1, -1):  # telson: a narrow roof over the blades
        if far and side < 0:
            continue
        corners = [(0.822, 0.0, 0.343), (0.990, 0.0, 0.283), (0.990, x1, 0.277), (0.822, x0, 0.326)] if not far else [(0.822, -x0, 0.34), (0.990, -x1, 0.283), (0.990, x1, 0.283), (0.822, x0, 0.34)]
        mesh.add([place(side * x, y, s) for s, x, y in corners], [spot("telson", s - 0.80, abs(x) * 1.3) for s, x, y in corners], outward=(side * 0.5, 1, 0), island="telson",
                 attrs=[(s, x) for s, x, _ in corners], mirrored=far or side < 0)
    for side in (1, -1):
        for number, (turn, drop) in enumerate(((0.16, 0.000), (0.42, -0.008))):
            if far and number == 0:
                continue
            add_leaf(mesh, "uropod", (side * 0.014, 0.302 + drop, 0.822), (side * turn, -0.22, 1.0), (side * 1.0, -0.42, 0), 0.182, -0.032, 0.032, side < 0 or number > 0, far)


def add_coxae(mesh, side):
    """The thick violet joints from which the legs spring."""
    top, low = [(0.058, 0.243, 0.175), (0.066, 0.240, 0.365)], [(0.036, 0.200, 0.195), (0.044, 0.200, 0.350)]
    uv = [(0, 0), (0.115, 0), (0.115, 0.042), (0, 0.042)]
    mesh.add([place(side * x, y, s) for x, y, s in (top[0], top[1], low[1], low[0])], [spot("coxa", *p) for p in uv], outward=(side, -0.3, 0), island="coxa", attrs=uv, mirrored=side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", place(*PIVOTS["body"]))
    tail_1 = model.bone("tail_1", "body", place(*PIVOTS["tail_1"]))
    tail_2 = model.bone("tail_2", "tail_1", place(*PIVOTS["tail_2"]))
    fan = model.bone("tail_fan", "tail_2", place(*PIVOTS["tail_fan"]))
    for name in ("body", "tail_1", "tail_2", "tail_fan"):
        model.far[name] = Mesh()
    add_skin(body, HEAD)
    snout = ring(*HEAD[0])
    corners = [snout[1], snout[3], flipped(snout[3], -1), flipped(snout[1], -1)]
    for mesh in (body, model.far["body"]):
        mesh.add([place(*p) for p in corners], [spot("body", 0.012 + 0.012 * (i in (1, 2)), LEVEL + 0.01 * (i > 1)) for i in range(4)], outward=(0, 0, -1), island="body", mirrored=True)
    add_skin(tail_1, TAIL_1)
    add_skin(tail_2, TAIL_2)
    add_collar(tail_1, TAIL_1[0], PIVOTS["tail_1"], 0.030, 0.014)
    add_collar(tail_2, TAIL_2[0], PIVOTS["tail_2"], 0.034, 0.016)
    add_back_spines(body, HEAD[1:])
    add_back_spines(tail_1, TAIL_1)
    add_back_spines(tail_2, TAIL_2)
    add_tail_fan(fan)
    add_skin(model.far["body"], [HEAD[0], HEAD[2], HEAD[3]], far=True)
    add_skin(model.far["tail_1"], [TAIL_1[0], TAIL_1[2]], far=True)
    add_skin(model.far["tail_2"], [TAIL_2[0], TAIL_2[2]], far=True)
    add_tail_fan(model.far["tail_fan"], far=True)
    for far in (False, True):
        mesh = model.far["body"] if far else body
        add_rostrum(mesh, far)
        for _, side in SIDES:
            add_leaf(mesh, "scale", (side * 0.026, 0.350, 0.085), (side * 0.13, 0.22, -1.0), (side * 1.0, 0.75, 0), 0.190, -0.028, 0.028, side < 0, far)
            add_eye(mesh, side, far)
            if not far:
                add_leaf(mesh, "maxilliped", (side * 0.018, 0.262, 0.165), (side * 0.12, -0.42, -1.0), (side * 0.7, 1.0, 0), 0.160, -0.020, 0.020, side < 0, outward=(side, 0, 0))
                add_coxae(mesh, side)
    for word, side in SIDES:
        add_feelers(model, word, side)
        for number in LEGS:
            add_leg(model, Leg(number, side))
        add_claw(model, word, side)
    for number, (parent, s, y) in PLEOPODS.items():
        mesh = model.bone(f"pleopods_{number}", parent, place(0, y, s))
        for _, side in SIDES:
            add_leaf(mesh, "pleopod", (side * 0.040, y + 0.012, s), (side * 0.10, -1.0, 0.75), (side * 0.6, 0, 1.0), 0.090, -0.026, 0.026, side < 0 or number > 1, outward=(side, 0, 0))
        far = model.far[f"pleopods_{number}"] = Mesh()
        if number % 2:
            add_leaf(far, "pleopod", (0, y + 0.012, s), (0, -1.0, 0.75), (0, 0, 1.0), 0.090, -0.026, 0.026, True, outward=(1, 0, 0))
    return model


# ---------------------------------------------------------------------------------------------
# Painting. Positions on the body are (s, q): q runs from the middle of the back (0) to the lower edge (1).

RED, DEEP, EDGE, ORANGE = (184, 34, 30), (142, 20, 28), (108, 14, 26), (222, 84, 34)
WHITE, SHADE, CREAM, CLEAR = (242, 240, 234), (206, 206, 212), (236, 222, 190), (212, 194, 170)
VIOLET, NIGHT = (70, 62, 186), (44, 38, 128)
TEXEL = 1 / DENSITY
#             from   to
BODY_BANDS = [(0.080, 0.205), (0.425, 0.560), (0.690, 0.860)]
CLAW_BANDS = [(0.285, 0.400), (0.545, 0.648), (0.775, 0.880), (0.955, P_KNUCKLE + 0.022)]


def banded(colour, p, across, bands, girth, seed, jag=1.0):
    """Red bands with a slightly darker, uneven edge."""
    uneven = 0.010 * jag * (noise(across * girth * 55, p * 22, seed) - 0.5) + 0.005 * jag * (cell_random(np.floor(across * girth * DENSITY / 2), np.floor(p * 9), seed) - 0.5)
    for first, last in bands:
        inside = np.minimum(p - first, last - p) + uneven
        red = mix(np.full((*p.shape, 3), np.array(RED, float)), DEEP, 0.75 * noise(p * 38, across * girth * 38, seed + 1))
        red = mix(red, EDGE, 0.62 * step(3.2 * TEXEL, 1.0 * TEXEL, inside))
        colour = np.where((inside > 0)[..., None], red, colour)
    return colour


def in_bands(p, bands):
    return np.any([(p > a) & (p < b) for a, b in bands], axis=0)


def dots(p, v, pitch, back):
    """One texel in each cell of `pitch` texels, at a place of its own; `back` texels behind it."""
    column, row = np.floor(p * DENSITY).astype(int) - back, np.floor(v * DENSITY).astype(int)
    i, j = column // pitch, row // pitch
    return (column % pitch == np.floor(cell_random(i, j, 61) * (pitch - 1))) & (row % pitch == np.floor(cell_random(i, j, 62) * (pitch - 1)))


GIRTH = 0.27


def paint_body(attrs):
    s, q = attrs[..., 0], attrs[..., 1]
    cloud = noise(s * 26, q * 6, 3)
    colour = ramp(s, [0.07, 0.20, 0.33, 0.40, 0.56, 0.60, 0.70], [WHITE, WHITE, CREAM, CLEAR, CLEAR, WHITE, WHITE])
    colour = mix(colour, (250, 246, 236), 0.7 * step(0.075, 0.02, np.hypot((s - 0.245) * 0.9, (q - 0.42) * GIRTH)))
    colour = mix(colour, (226, 172, 112), 0.35 * step(0.07, 0.01, np.hypot((s - 0.325) * 0.8, (q - 0.30) * GIRTH)))
    colour = mix(colour, (188, 172, 158), 0.30 * cloud * step(0.30, 0.36, s) * step(0.60, 0.55, s))
    colour = mix(colour, SHADE, 0.45 * step(0.62, 1.0, q))
    # the red patch above the legs, soft, as if it shone through
    u, v = s - 0.322, (q - 0.86) * GIRTH
    patch = np.hypot((u + 0.45 * v) / 0.044, v / 0.060) + 0.55 * (noise(s * 45, q * 12, 8) - 0.5)
    colour = mix(colour, (184, 62, 60), 0.78 * step(1.05, 0.70, patch))
    # the first band does not reach the throat, where the cheeks are white
    head = banded(colour, s + 0.055 * step(0.62, 0.95, q), q, BODY_BANDS[:1], GIRTH, 5)
    colour = banded(head, s, q, BODY_BANDS[1:], GIRTH, 5)
    # a soft shadow where each ring of the tail slips under the one before
    for at in (0.378, 0.438, 0.505, 0.578, 0.640, 0.708):
        bow = at + 0.014 * np.sin(np.pi * q)
        colour = colour * (1 - 0.16 * step(0.016, 0.0, s - bow) * (s >= bow))[..., None]
    # the spines: a dark foot on red, a grey one on white, each with a light tip behind it
    grid, grid_tip = (dots(s, q * GIRTH, 6, back) & (s > 0.10) & (q < 0.86) for back in (0, 1))
    red = in_bands(s, BODY_BANDS)
    colour = np.where((grid & red)[..., None], mix(colour, EDGE, 0.7), np.where((grid & ~red)[..., None], colour * 0.88, colour))
    colour = np.where((grid_tip & red)[..., None], mix(colour, ORANGE, 0.45), colour)
    # violet where the legs spring
    return mix(colour, VIOLET, 0.92 * step(0.865, 0.92, q + 0.05 * (noise(s * 50, q * 3, 12) - 0.5)) * (s > 0.165) * (s < 0.378))


def paint_belly(attrs):
    x, s = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (222, 212, 198.0)), (194, 182, 172), noise(x * 40, s * 40, 31))
    colour = banded(colour, s, x, BODY_BANDS[1:], 1, 5)
    for at in (0.438, 0.505, 0.578, 0.640, 0.708):
        colour = colour * (1 - 0.18 * step(1.6, 0.5, np.abs(s - at) * DENSITY))[..., None]
    legs = step(0.165, 0.18, s) * step(0.385, 0.370, s)
    return mix(colour, mix(np.full((*x.shape, 3), np.array(VIOLET, float)), NIGHT, noise(x * 60, s * 50, 33)), 0.95 * legs)


def paint_coxa(attrs):
    u, v = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*u.shape, 3), np.array(VIOLET, float)), (104, 100, 214), 0.6 * step(0.018, 0.0, v))
    return mix(colour, NIGHT, 0.75 * (np.floor(u * DENSITY) % 5 == 4))      # one joint beside the other


def spikes(p, h, pitch, tall, lean):
    """Whether a texel belongs to a row of pointed spines `pitch` apart, every other one shorter."""
    number = np.floor(p / pitch)
    top = tall * (0.62 + 0.38 * (cell_random(number, 0 * number, 17) > 0.45))
    centre = (number + 0.5) * pitch + lean * h
    half = 0.0062 * np.clip(1 - h / top, 0, 1) + 0.0022
    return (h < 0.002) | ((np.abs(p - centre) < half) & (h < top))


def paint_back_fringe(attrs):
    s, h = attrs[..., 0], attrs[..., 1]
    colour = np.where(in_bands(s, BODY_BANDS)[..., None], mix(np.full((*s.shape, 3), np.array(DEEP, float)), RED, step(0.006, 0.018, h)), np.array(ramp(s, [0.3, 0.38, 0.6], [WHITE, CLEAR, WHITE])))
    return colour, spikes(s, h, 0.0250, 0.019, -0.45) & (s < 0.80)


def paint_claw_fringe(attrs):
    p, h = attrs[..., 0], attrs[..., 1]
    tone = ramp(p, [0.90, 1.0], [RED, ORANGE])
    colour = np.where(in_bands(p, CLAW_BANDS)[..., None], mix(np.array(tone), DEEP, 0.7 * step(0.012, 0.0, h)), np.array(WHITE, float))
    return colour, spikes(p, h, 0.0200, 0.024, 0.35) & (p < P_KNUCKLE - 0.004)


def paint_claw(attrs, girth=0.10):
    p, t = attrs[..., 0], attrs[..., 1]
    colour = ramp(p, [0.0, 0.03, 0.06, 0.19, 0.25, 0.40], [VIOLET, (128, 112, 186), CLEAR, CLEAR, (232, 228, 232), WHITE])
    colour = mix(colour, SHADE, 0.55 * step(0.60, 1.0, t))
    colour = mix(colour, (176, 118, 84), 0.55 * (np.abs(t - 0.45) * girth * DENSITY < 1.0) * (p > 0.05) * (p < 0.20))   # the sinew that shows through
    colour = banded(colour, p, t, CLAW_BANDS, girth, 11, 0.8)
    red = in_bands(p, CLAW_BANDS)
    colour = np.where(red[..., None], mix(colour, ORANGE, 0.75 * step(0.985, P_KNUCKLE + 0.01, p + 0.02 * (noise(p * 40, t * 5, 13) - 0.5))), colour)
    grid = dots(p, t * girth, 5, 0) & (p > 0.25) & (p < P_KNUCKLE - 0.01)
    colour = np.where(grid[..., None], np.where(red[..., None], mix(colour, EDGE, 0.55), colour * 0.88), colour)
    return colour


def paint_finger(attrs):
    p, t = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*p.shape, 3), np.array(WHITE, float)), (212, 214, 224), 0.6 * step(0.5, 1.0, t))
    edge = P_KNUCKLE + 0.030 + 0.014 * noise(t * 5, p * 3, 14)
    return np.where((p < edge)[..., None], mix(np.full((*p.shape, 3), np.array(ORANGE, float)), (240, 150, 96), step(edge - 0.012, edge, p)), colour)


def leaf(p, q, length, half, blunt=2.6, foot=0.35):
    """Inside a leaf with a rounded end."""
    share = np.clip(p / length, 0, 1)
    return np.abs(q) < half * np.minimum(1, foot + 3.2 * share) * (1 - share ** (blunt * 2)) ** (1 / blunt)


def paint_rostrum(attrs):
    s, y = attrs[..., 0], attrs[..., 1]
    over = y - np.interp(s, (0, 0.05, 0.10, 0.15), (0.424, 0.417, 0.427, 0.436))
    shape = np.abs(over) < np.interp(s, (0, 0.02, 0.08, 0.15), (0.0025, 0.005, 0.011, 0.014))
    shape |= (over > 0) & (over < 0.019) & (np.floor(s * DENSITY) % 5 == 3) & (s > 0.035)     # its teeth
    colour = np.where((s < 0.062)[..., None], np.array(WHITE, float), mix(np.full((*s.shape, 3), np.array(RED, float)), EDGE, 0.6 * step(0.004, 0.012, over)))
    return colour, shape


def paint_scale(attrs):
    """The long blades beside the feelers, clear with brown ribs."""
    p, q = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*p.shape, 3), np.array(WHITE, float)), (216, 200, 184), step(0.02, 0.07, p))
    for at in (-0.013, -0.001, 0.011):
        colour = mix(colour, (150, 104, 84), 0.55 * step(1.0, 0.5, np.abs(q - at) * DENSITY) * step(0.03, 0.06, p))
    return colour, leaf(p, q, 0.188, 0.0245, 1.9, 0.55)


def paint_uropod(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    colour = ramp(p + 0.010 * np.abs(q) / 0.03, [0.0, 0.050, 0.068, 0.090, 0.110], [DEEP, RED, ORANGE, (240, 206, 176), WHITE])
    colour = mix(colour, (228, 140, 92), 0.45 * step(1.1, 0.5, np.abs(q) * DENSITY) * (p > 0.05))
    return colour * (1 - 0.10 * (np.floor(q * DENSITY) % 3 == 0) * (p > 0.12))[..., None], leaf(p, q, 0.180, 0.0305, 1.9, 0.45)


def paint_telson(attrs):
    s, x = attrs[..., 0], attrs[..., 1]
    colour = ramp(s, [0.82, 0.862, 0.885], [DEEP, RED, WHITE])
    return mix(colour, SHADE, 0.6 * step(0.004, 0.012, x) * (s > 0.88))


def paint_pleopod(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    blade = np.hypot((p - 0.055) / 0.034, (q - 0.004) / 0.020) < 1
    colour = mix(np.full((*p.shape, 3), (232, 224, 216.0)), (196, 178, 166), 0.7 * step(1.0, 0.4, np.abs(q - 0.004) * DENSITY))
    return colour, blade | ((np.abs(q) < 0.010) & (p < 0.05))


def paint_maxilliped(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    bow = 0.010 * np.sin(np.pi * p / 0.16)
    shape = np.abs(q - bow) < np.interp(p, (0, 0.12, 0.16), (0.0085, 0.0070, 0.0030))
    shape |= (np.floor(p * DENSITY) % 3 == 0) & (q - bow > -0.017) & (q < bow) & (p > 0.06) & (p < 0.150)  # its hairs
    return ramp(p, [0.0, 0.03, 0.055, 0.16], [NIGHT, VIOLET, (196, 172, 158), (224, 212, 200)]), shape


def paint_pincer(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    gap = np.interp(p, (0.030, 0.048, 0.066), (0.0, 0.0085, 0.0075))
    width = np.interp(p, (0, 0.012, 0.030, 0.052, 0.066), (0.005, 0.010, 0.0105, 0.0055, 0.0025))
    shape = np.where(p < 0.030, np.abs(q) < width, np.abs(np.abs(q) - gap) < width * 0.75)
    return mix(np.full((*p.shape, 3), np.array(WHITE, float)), (196, 206, 226), step(0.03, 0.0, p)), shape


def paint_leg(attrs, upper):
    p, q = attrs[..., 0], attrs[..., 1]
    if upper:
        colour = ramp(p, [0, 0.025, 0.055, 0.25, 0.31], [VIOLET, VIOLET, (214, 194, 176), (208, 186, 168), (236, 228, 224)])
        return colour * (1 - 0.10 * (q > 0.6))[..., None]
    colour = mix(ramp(p, [0, 0.03, 0.12, 0.37], [(240, 236, 232), (222, 224, 234), (230, 234, 244), (246, 246, 246)]), (180, 190, 214), 0.45 * (q > 0.6))
    return colour * (1 - 0.13 * ((np.floor(p * DENSITY) % 7 == 0) & (p > 0.1)))[..., None]


SOLID = {"body": paint_body, "belly": paint_belly, "coxa": paint_coxa, "arm": lambda m: paint_claw(m, 0.07), "carpus": lambda m: paint_claw(m, 0.085), "palm": lambda m: paint_claw(m, 0.125),
         "finger": paint_finger, "telson": paint_telson, "leg_upper": lambda m: paint_leg(m, True), "leg_lower": lambda m: paint_leg(m, False)}
CUT = {"rostrum": paint_rostrum, "scale": paint_scale, "uropod": paint_uropod, "pleopod": paint_pleopod, "maxilliped": paint_maxilliped, "pincer": paint_pincer,
       "fringe_body": paint_back_fringe, "fringe_arm": paint_claw_fringe, "fringe_carpus": paint_claw_fringe, "fringe_palm": paint_claw_fringe, "fringe_out": paint_claw_fringe}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = CORNER["eye"]    # a red stalk that turns coppery, and the round front of the eye with its dark middle
    colour[y - 1:y + 7, x - 1:x + 7] = ramp(np.arange(-1, 7), (0, 3, 6), [DEEP, EDGE, (158, 92, 66)])[:, None]
    alpha[y - 1:y + 7, x - 1:x + 7] = True
    rows, columns = np.mgrid[0:8, 0:8]
    away = np.hypot(rows - 3.5, columns - 3.5)
    colour[y + 8:y + 16, x:x + 8] = ramp(away, (0.8, 1.7, 2.3, 3.0, 4.0), [(28, 18, 24), (92, 44, 38), (226, 180, 138), (206, 146, 108), (150, 84, 62)])
    alpha[y + 8:y + 16, x:x + 8] = away < 4.0
    x, y = CORNER["thread"]
    along = np.arange(98)
    row = ramp(along, (0, 3, 8, 97), [(226, 204, 184), (232, 222, 212), (246, 246, 246), (246, 246, 246)]) * np.where(along % 5 == 4, 0.90, 1.0)[:, None]
    for i, shade in enumerate((1.0, 1.0, 0.93, 0.93)):
        colour[y - 1 + i, x - 1:x + 97] = row * shade
    alpha[y - 1:y + 3, x - 1:x + 97] = True
    for island, painter in (SOLID | CUT).items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part, shape = np.zeros_like(colour), mask.copy()
        if island in CUT:
            part[mask], shape[mask] = painter(attrs[mask])
            fresh = shape
        else:
            part[mask] = painter(attrs[mask])
            part, shape = paintkit.bleed(part, mask, 1)
            fresh = mask | (shape & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= shape
    return colour, alpha


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * k) % 200 + 55 for k in (67, 131, 197)]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    boxes = {}
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        low, high = boxes.get(face.island, (uvs.min(axis=0), uvs.max(axis=0)))
        boxes[face.island] = np.minimum(low, uvs.min(axis=0)), np.maximum(high, uvs.max(axis=0))
    for name, (low, high) in boxes.items():
        assert low.min() >= 0 and high[0] <= WIDTH and high[1] <= HEIGHT, f"{name} leaves the texture: {low} {high}"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    if count.max() > 1:
        ys, xs = np.nonzero(count > 1)
        raise AssertionError(f"{len(ys)} texels are claimed by two parts, x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()}; " + ", ".join(f"{n} {np.round(a)}-{np.round(b)}" for n, (a, b) in boxes.items()))


# ---------------------------------------------------------------------------------------------
# Animations. A pose is given in the space of the model: how the body is turned, where feet stand, where limbs point.

def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def frame(along, up):
    along = unit(along)
    up = unit(up - along * np.dot(up, along))
    return np.stack([along, up, np.cross(along, up)], axis=1)


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def bend(degrees):
    """What lies behind the pivot goes down, what lies before it goes up."""
    return about((1, 0, 0), degrees)


def between(start, end):
    """The shortest turn from one direction into another."""
    start, end = unit(start), unit(end)
    axis = np.cross(start, end)
    if np.linalg.norm(axis) < 1e-9:
        return np.eye(3)
    return about(axis, np.degrees(np.arctan2(np.linalg.norm(axis), np.dot(start, end))))


def bump(phase, start, end):
    """Rises from 0 to 1 and falls back between two moments."""
    return np.sin(np.pi * np.clip((phase - start) / (end - start), 0, 1)) ** 2


class Pose:
    def __init__(self):
        self.shift, self.turn = np.zeros(3), np.eye(3)
        self.tail = (0, 0, 0)       # how far tail_1, tail_2 and the fan are bent down, in degrees
        self.feet, self.legs = {}, {}   # by (number, side): how far a foot is from its resting place, or where thigh and shin point
        self.claws = {}             # by side: turns of arm, carpus and hand against the piece before, and how far the finger is open
        self.feelers = {}           # by (name, side): matrix
        self.pleopods = [0] * 5     # how far each pair is swung forwards


CLAW_PARTS = ("", "_carpus", "_hand")


def claw_turns(side, *aims):
    """Turns of the three pieces that make them point in these directions, given for the right side in the space of the body."""
    result, before = [], np.eye(3)
    for piece, aim in zip(claw_pieces(side).values(), aims):
        whole = between(piece.axis, flipped(aim, side))
        result.append(before.T @ whole)
        before = whole
    return result


def rotations(pose, legs):
    result = {"body": pose.turn}
    for name, degrees in zip(("tail_1", "tail_2", "tail_fan"), pose.tail):
        result[name] = bend(degrees)
    pivot = place(*PIVOTS["body"])
    for leg in legs:
        key = leg.number, leg.side
        if key in pose.legs:
            thigh, shin = leg.point(*pose.legs[key])
            result[leg.name] = thigh            # these are given in the space of the body
        else:
            hip = pivot + SIZE * pose.shift + pose.turn @ (leg.hip - pivot)
            thigh, shin = leg.solve(leg.foot + SIZE * np.asarray(pose.feet.get(key, (0, 0, 0)), float), hip)
            result[leg.name] = pose.turn.T @ thigh
        result[f"{leg.name}_lower"] = thigh.T @ shin
    for word, side in SIDES:
        *turns, open_by = pose.claws.get(side, (np.eye(3), np.eye(3), np.eye(3), 0))
        for part, turn in zip(CLAW_PARTS, turns):
            result[f"claw_{word}{part}"] = turn
        palm = claw_pieces(side)["palm"]
        result[f"claw_{word}_finger"] = about(np.cross(palm.axis, flipped(palm.across, side)), open_by)
        for name in (*FEELERS, "antenna_tip"):
            bone = f"antenna_{word}_tip" if name == "antenna_tip" else f"{name}_{word}"
            result[bone] = pose.feelers.get((name, side), np.eye(3))
    for number, degrees in enumerate(pose.pleopods, 1):
        result[f"pleopods_{number}"] = bend(-degrees)
    return result


def make_clip(length, steps, pose_at, root=((0, 0, 0), (0, 0, 0))):
    clip = animkit.Clip(length, steps)
    legs = [Leg(number, side) for _, side in SIDES for number in LEGS]
    cache = {}

    def at(phase):
        if phase not in cache:
            pose = pose_at(phase)
            cache[phase] = pose, rotations(pose, legs)
        return cache[phase]
    clip.hold("root", "rotation", root[0])
    clip.hold("root", "position", [SIZE * v for v in root[1]])
    clip.track("body", "position", lambda phase: SIZE * at(phase)[0].shift * (-1, 1, 1))
    for bone in at(0.0)[1]:
        before = []

        def steady(phase, bone=bone, before=before):
            """Keeps an angle from jumping between -180 and 180 from one keyframe to the next."""
            value = angles(at(phase)[1][bone])
            if before:
                value = value - 360 * np.round((value - before[0]) / 360)
            before[:] = [value]
            return value
        clip.rotate(bone, steady)
    return clip


def sway(side, out, lift):
    """A small turn of a feeler or claw: outwards and up, in degrees."""
    return about((0, -side, 0), out) @ about((1, 0, 0), lift)


REST_AIM = {name: unit(np.subtract(path[2], path[0])) for name, path in FEELERS.items()}


TIP_AIM = unit(np.subtract(FEELERS["antenna"][-1], FEELERS["antenna"][ANTENNA_BEND]))


def trail(pose, side, root, tip, *more):
    """Points both pieces of an antenna somewhere, given for the right side."""
    turn = pose.feelers["antenna", side] = stream("antenna", side, root, *more)
    pose.feelers["antenna_tip", side] = turn.T @ stream("tip", side, tip, *more)


def stream(name, side, aim, out=0.0, lift=0.0):
    """Lets a feeler point somewhere, `aim` given for the right side."""
    return sway(side, out, lift) @ between(flipped(TIP_AIM if name == "tip" else REST_AIM[name], side), flipped(aim, side))


STRIDE_TIME, ON_GROUND = 0.56, 0.62
STRIDE = 0.5 * STRIDE_TIME * ON_GROUND      # at 0.5 body lengths per second


def animations():
    sine = animkit.sine
    clips = {}

    def beat(phase, cycles, reach, forward=0.0):
        """The swimming legs strike one after the other, the last pair first; quick stroke back, slower return."""
        swing = []
        for number in range(5):
            at = 2 * np.pi * (cycles * phase + 0.17 * number)
            swing.append(forward + reach * np.sin(at + 0.45 * np.sin(at)))
        return swing

    def signal(pose, phase, size):
        """The six white feelers wave slowly, each in its own time: the sign to fish that a cleaner is at home."""
        for _, side in SIDES:
            for i, (name, out, lift, cycles) in enumerate((("antenna", 9, 8, 1), ("antennule_outer", 10, 9, 2), ("antennule_inner", 9, 11, 1))):
                lag = 75 * i + 100 * (side > 0)
                pose.feelers[name, side] = sway(side, size * out * sine(phase, cycles, lag), size * lift * sine(phase, cycles, lag + 80))
            pose.feelers["antenna_tip", side] = sway(side, size * 9 * sine(phase, 1, 60 + 100 * (side > 0)), size * 9 * sine(phase, 1, 150 + 100 * (side > 0)))

    def idle(phase):
        """Stands and rocks a little from side to side with the claws spread."""
        pose = Pose()
        pose.shift = np.array([0.012 * sine(phase, 1), 0.006 * sine(phase, 2, 40), 0])
        pose.turn = bend(3 + 1.2 * sine(phase, 1, 60)) @ about((0, 0, 1), 2.0 * sine(phase, 1, 30))
        pose.tail = 1.5 * sine(phase, 1, 90), 2 + 2 * sine(phase, 1, 120), 2 * sine(phase, 1, 150)
        signal(pose, phase, 1.0)
        for _, side in SIDES:
            lag = 70 + 120 * (side > 0)
            pose.claws[side] = sway(side, 2 * sine(phase, 1, lag), 3 + 3 * sine(phase, 1, lag + 60)), sway(side, 3 * sine(phase, 1, lag + 40), 2 * sine(phase, 1, lag)), \
                sway(side, 4 * sine(phase, 1, lag + 80), 3 * sine(phase, 1, lag + 40)), 6 + 6 * sine(phase, 2, lag)
            other = sine(phase, 3, 180 * (side > 0))
            pose.feet[1, side] = 0, 0.02 * other, 0.012 * sine(phase, 3, 90 + 180 * (side > 0))
        pose.pleopods = [-12 + 4 * sine(phase, 2, 40 * n) for n in range(5)]
        return pose
    clips["idle"] = make_clip(4.0, 80, idle)

    def rest(phase):
        """Quieter; the small pincers pick from the ground in turn and carry it to the mouth."""
        pose = Pose()
        pose.shift = np.array([0.003 * sine(phase, 1), -0.020 + 0.004 * sine(phase, 2, 40), 0])
        pose.turn = bend(0.8 * sine(phase, 1, 60))
        pose.tail = 2 + 0.8 * sine(phase, 1, 90), 4 + 1.2 * sine(phase, 1, 120), 2 + 1.5 * sine(phase, 1, 150)
        signal(pose, phase, 0.7)
        for _, side in SIDES:
            down = bump(phase, *((0.04, 0.34) if side > 0 else (0.52, 0.82)))
            mouth = bump(phase, *((0.30, 0.50) if side > 0 else (0.78, 0.98)))
            pose.feet[1, side] = side * (0.030 * down - 0.055 * mouth), -0.095 * down + 0.085 * mouth, -0.020 * down + 0.110 * mouth
            lag = 60 + 150 * (side > 0)
            pose.claws[side] = sway(side, 1.5 * sine(phase, 1, lag), -5 + 1.5 * sine(phase, 1, lag + 60)), sway(side, -4 + 2 * sine(phase, 1, lag + 40), 0), \
                sway(side, -5 + 2 * sine(phase, 1, lag + 80), 2 + 2 * sine(phase, 1, lag + 40)), 3 + 9 * bump(phase, *((0.56, 0.72) if side > 0 else (0.16, 0.32)))
        lift = bump(phase, 0.40, 0.50)
        pose.feet[4, 1] = (0.012 * lift, 0.045 * lift, 0)
        pose.pleopods = [-14 + 2 * sine(phase, 1, 40 * n) for n in range(5)]
        return pose
    clips["rest"] = make_clip(5.0, 100, rest)

    def crawl(phase):
        """A foot on the ground stays there, so under the body it moves back. Neighbouring legs take turns."""
        pose = Pose()
        pose.shift = np.array([0.004 * sine(phase, 1), 0.004 + 0.005 * sine(phase, 2, 90), 0])
        pose.turn = bend(1.5 + 0.8 * sine(phase, 2, 30))
        pose.tail = 0.8 * sine(phase, 1), 1 + 1.0 * sine(phase, 1, 40), 1.2 * sine(phase, 1, 80)
        for _, side in SIDES:
            for order, number in enumerate(WALKING):
                at = (phase + 0.5 * ((order + (side > 0)) % 2) + 0.05 * order) % 1.0
                if at < ON_GROUND:
                    along, lift = 2 * at / ON_GROUND - 1, 0.0
                else:
                    share = (at - ON_GROUND) / (1 - ON_GROUND)
                    along, lift = np.cos(np.pi * share), np.sin(np.pi * share)
                pose.feet[number, side] = (0, 0.060 * lift, along * STRIDE / 2 + {2: 0.0, 4: 0.0, 5: -0.03}[number])
            lag = 90 * side
            pose.feet[1, side] = 0, 0.012 * sine(phase, 1, lag), 0.012 * sine(phase, 1, lag + 60)
            pose.claws[side] = sway(side, -4 + 1.5 * sine(phase, 1, lag), 4 + 2 * sine(phase, 1, lag + 60)), sway(side, -5 + 1.5 * sine(phase, 1, lag + 40), 0), \
                sway(side, 2 * sine(phase, 1, lag + 80), 2 * sine(phase, 1, lag + 40)), 4
            for i, name in enumerate(FEELERS):
                pose.feelers[name, side] = sway(side, 2.5 * sine(phase, 1, lag + 60 * i), 2.5 * sine(phase, 1, lag + 60 * i + 80))
            pose.feelers["antenna_tip", side] = sway(side, 3 * sine(phase, 1, lag + 70), 3 * sine(phase, 1, lag + 150))
        pose.pleopods = [-14 + 3 * sine(phase, 1, 50 * n) for n in range(5)]
        return pose
    clips["crawl"] = make_clip(STRIDE_TIME, 56, crawl)

    def folded(pose, phase, tight):
        """In the water: the thin legs lie back under the tail, the first two pairs and the claws stretch ahead."""
        for _, side in SIDES:
            for number in LEGS:
                drift = 0.04 * sine(phase, 1, 50 * number + 90 * (side > 0))
                if number < 3:
                    pose.legs[number, side] = (0.22, 0.02 + drift, -1.0), (0.02, -0.50 + 0.2 * tight + drift, -0.6)
                else:
                    pose.legs[number, side] = (0.42 - 0.16 * tight, -0.10 + drift, 0.75 + 0.1 * (number - 4)), (0.04, -0.34 + 0.12 * tight + drift, 1.0)
            wag = 0.03 * sine(phase, 1, 100 * (side > 0))
            pose.claws[side] = *claw_turns(side, (0.62 - 0.22 * tight, -0.06 + wag, -1.0), (0.10, -0.05 + wag, -1.0), (-0.20 + 0.06 * tight, -0.02 + wag, -1.0)), 0

    def swim(strokes, reach, tight, size):
        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0, 0.06 + 0.006 * sine(phase, 1), 0])
            pose.turn = bend(1.0 + 1.2 * sine(phase, 1, 60))
            pose.tail = -3 + 1.0 * sine(phase, 1, 60), -9 + 1.5 * sine(phase, 1, 90), 3 + 2 * sine(phase, 1, 120)
            folded(pose, phase, tight)
            pose.pleopods = beat(phase, strokes, reach, 2)
            for _, side in SIDES:
                lag = 60 + 70 * (side > 0)
                wave = size * sine(phase, 1, lag), size * sine(phase, 1, lag + 80)
                trail(pose, side, (0.75 - 0.2 * tight, 0.10, 0.45), (0.16, 0.02, 1.0), *wave)
                pose.feelers["antennule_outer", side] = stream("antennule_outer", side, (0.55, 0.24, 0.70 + 0.2 * tight), *wave[::-1])
                pose.feelers["antennule_inner", side] = stream("antennule_inner", side, (0.30, 0.46, 0.85 + 0.2 * tight), *wave)
            return pose
        return pose_at
    clips["swim"] = make_clip(1.0, 60, swim(4, 32, 0.4, 2.5))
    clips["dart"] = make_clip(0.6, 48, swim(4, 38, 1.0, 1.5))

    def snap(phase, beats):
        """The abdomen: closes within a third of a beat, opens again in the rest."""
        share = np.interp(phase * beats % 1, (0, 0.36, 1), (0, 1, 0))
        return share ** 2 * (3 - 2 * share)

    def jet(phase):
        pose = Pose()
        curl = snap(phase, 2)
        late = snap((phase - 0.05) % 1, 2)
        pose.shift = np.array([0, 0.06 + 0.10 * curl, 0.03 * curl])
        pose.turn = bend(-4 + 12 * curl)
        pose.tail = -4 + 34 * curl, -8 + 70 * curl, -4 + 44 * late
        for _, side in SIDES:
            for number in LEGS:
                drift = 0.05 * sine(phase, 2, 60 * number)
                pose.legs[number, side] = (0.14 + 0.05 * number, -0.10 + drift, -1.0), (0.04, -0.20 - 0.02 * number + drift, -1.0)
            pose.claws[side] = *claw_turns(side, (0.40, 0.02 + 0.05 * late, -1.0), (0.04, 0.02, -1.0), (-0.12, 0.0 - 0.04 * late, -1.0)), 0
            trail(pose, side, (0.42, 0.24, -1.0), (0.10, 0.10, -1.0), 2 * late, 3 * late)
            pose.feelers["antennule_outer", side] = stream("antennule_outer", side, (0.32, 0.30, -1.0), 0, 4 * late)
            pose.feelers["antennule_inner", side] = stream("antennule_inner", side, (0.12, 0.38, -1.0), 0, 5 * late)
        pose.pleopods = [-38 - 6 * curl] * 5
        return pose
    clips["jet"] = make_clip(0.5, 40, jet, ((0, 180, 0), (0, 0, 0)))

    def flop(phase):
        """On its side, the right one below; now and then the tail snaps and throws the animal up a little."""
        pose = Pose()
        curl = max(bump(phase, 0.10, 0.24), bump(phase, 0.24, 0.38), 0.7 * bump(phase, 0.70, 0.84))
        hop = max(bump(phase, 0.12, 0.30), bump(phase, 0.26, 0.44), 0.7 * bump(phase, 0.72, 0.90))
        pose.shift = np.array([-0.045 * hop, 0, 0])
        pose.turn = bend(8 * curl)
        pose.tail = 4 + 32 * curl, 12 + 54 * curl, 4 + 34 * curl
        for _, side in SIDES:
            below = side > 0
            for number in LEGS:
                kick = 0.10 * sine(phase, 3, 70 * number + 40 * side)
                back = max(number - 2, 0) * 0.42
                pose.legs[number, side] = (0.02 if below else 0.16, -0.72, -0.9 + back + kick), (0.03 if below else -0.12, -0.75, -0.35 + back - kick)
            stir = 0.05 * sine(phase, 2, 90 * side)
            aims = ((0.06, -0.45 + stir, -1.0), (0.0, -0.75, -0.8), (-0.03, -1.0, -0.25 + stir)) if below else ((0.10, 0.12 + stir, -1.0), (-0.16, -0.10, -1.0), (-0.22, -0.40, -1.0 + stir))
            pose.claws[side] = *claw_turns(side, *aims), 5 + 5 * sine(phase, 3, 90 * side)
            wave = 2 * sine(phase, 1, 60 * side)
            if below:
                trail(pose, side, (0.02, 0.75, -0.6), (-0.02, 0.9, 0.3), 0, wave)
            else:
                trail(pose, side, (0.16, 0.45, -0.7), (-0.32, 0.80, 0.1), 0, wave)
            for name, aim in (("antennule_outer", (0.0, 0.30, -1.0)), ("antennule_inner", (0.03, 0.75, -1.0))):
                pose.feelers[name, side] = stream(name, side, aim if below else (0.0, aim[1] - 0.35, aim[2]), 0, wave)
        pose.pleopods = [-20 + 10 * sine(phase, 3, 60 * n) for n in range(5)]
        return pose
    clips["flop"] = make_clip(2.4, 72, flop, ((0, 0, -90), (0.330, 0.105, 0)))
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    shrimp = build()
    print(f"{len(shrimp.faces())} faces, {shrimp.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shrimp.json(bounds=(0.2, 0.1, 0.03)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shrimp) if args.layout else paint(shrimp)))
    check_layout(shrimp)
