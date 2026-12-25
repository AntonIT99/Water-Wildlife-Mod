"""Cherry shrimp (Neocaridina davidi): model, textures and animations.

    python tools/species/cherry_shrimp.py            writes the three asset files and the texture of the rare red one
    python tools/species/cherry_shrimp.py --layout   writes a texture that shows the layout instead

A dwarf shrimp, 2.5 cm from the tip of the rostrum to the end of the tail fan at real size, 16 units to the block, so 0.4 units.
It stands on the ground, y = 0, on its last three pairs of legs.

All measures below are shares of this length: x to the side, y up, and s from the tip of the rostrum backwards; `place` turns
them into units of the model. Against a prawn it is stocky: the back rises in one even bow up to the third ring of the tail, the side
plates hang down deep and round, the rostrum is short and straight, and the claws are two pairs of little brushes. The body is
glassy, which a texture that is cut out cannot show: paler lower sides and the dark stomach and ovary painted in stand for it.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "cherry_shrimp"
WIDTH, HEIGHT = 256, 128
SIZE = 0.4
DENSITY = 160           # texels to the length of the animal
SIDES = (("left", -1), ("right", 1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, s):
    return SIZE * np.array([x, y, s - 0.5])


# ---------------------------------------------------------------------------------------------
# Body. Each ring is the right half of a section: middle of the back, shoulder, flank, lower edge.

#            s      top    bottom  half width
HEAD = [(0.062, 0.224, 0.166, 0.016), (0.125, 0.241, 0.122, 0.044), (0.190, 0.254, 0.092, 0.066), (0.275, 0.264, 0.079, 0.079), (0.368, 0.268, 0.084, 0.080)]
TAIL_1 = [(0.364, 0.263, 0.088, 0.076), (0.445, 0.288, 0.086, 0.081), (0.530, 0.296, 0.090, 0.077)]
TAIL_2 = [(0.524, 0.292, 0.095, 0.074), (0.600, 0.272, 0.100, 0.062), (0.680, 0.217, 0.103, 0.043), (0.805, 0.150, 0.094, 0.023)]
PIVOTS = {"body": (0, 0.165, 0.270), "tail_1": (0, 0.205, 0.366), "tail_2": (0, 0.225, 0.527), "tail_fan": (0, 0.124, 0.795)}
FLANK = 0.160   # the height that lies on a level line of the texture
CORNERS = {"body": (2 - 0.062 * DENSITY, 30), "belly": (2 - 0.062 * DENSITY, 60)}


def ring(s, top, bottom, half):
    high = top - bottom
    return [(0, top, s), (0.64 * half, top - 0.15 * high, s), (half, top - 0.60 * high, s), (0.80 * half, bottom, s)]


def lay(points):
    """The ring on the texture: along the body as from the side, around it unrolled. Also how far round each point is, 0 to 1."""
    points = np.array(points)
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))])
    v = FLANK - points[2, 1] + arc - arc[2]
    return [(CORNERS["body"][0] + s * DENSITY, CORNERS["body"][1] + a * DENSITY) for (_, _, s), a in zip(points, v)], arc / arc[-1]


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
        mesh.add([place(x, y, s) for (x, s), y in zip(flat, (y0, y1, y1, y0))], [(CORNERS["belly"][0] + s * DENSITY, CORNERS["belly"][1] + x * DENSITY) for x, s in flat],
                 inside=middle, island="belly", attrs=flat, mirrored=far)


def add_collar(mesh, station, pivot, reach, sink):
    """The front of a tail piece, which stays hidden inside the piece before it until the tail is snapped under the body."""
    s, top, bottom, half = station
    back = ring(*station)
    front = [(0.90 * x, y - sink, s - reach) for x, y, _ in back]
    uv_back, uv_front = lay(back)[0], [(u - reach * DENSITY, v) for u, v in lay(back)[0]]
    for k in (0, 1):
        for side in (1, -1):
            mesh.add([place(*p) * (side, 1, 1) for p in (front[k], back[k], back[k + 1], front[k + 1])], [uv_front[k], uv_back[k], uv_back[k + 1], uv_front[k + 1]],
                     inside=place(*pivot), island="body", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Flat parts. Some are cut out of their sheet by the texture; `SHEETS` says where the picture lies and where it begins.

#               corner      first values shown there
SHEETS = {"rostrum": ((126, 2), (-0.004, 0.262)), "ridge": ((160, 2), (0.0, 0.0)), "scale": ((190, 2), (0, 0.026)), "uropod_0": ((126, 14), (0, 0.027)), "uropod_1": ((126, 26), (0, 0.027)),
          "telson": ((160, 8), (0, 0.0)), "pleopod": ((166, 26), (0, 0.024)), "maxilliped": ((190, 14), (0, 0.011)), "plates": ((126, 38), (0.36, 0.0)), "brush": ((190, 22), (0, 0.014))}


def spot(name, p, q):
    (x, y), (p0, q0) = SHEETS[name]
    return x + (p - p0) * DENSITY, y + (q0 - q) * DENSITY


ROSTRUM_AT, ROSTRUM_Y = (0.0, 0.10, 0.20), (0.236, 0.242, 0.254)


def rostrum_y(s):
    return np.interp(s, ROSTRUM_AT, ROSTRUM_Y)


def add_rostrum(mesh, far=False):
    """A short straight blade, hardly longer than the eyes."""
    corners = [(-0.002, 0.248), (0.170, 0.263), (0.170, 0.232), (-0.002, 0.224)]
    mesh.add([place(0, y, s) for s, y in corners], [spot("rostrum", s, y) for s, y in corners], outward=(1, 0, 0), island="rostrum", attrs=corners, mirrored=far)
    if not far:  # the ridge along either side of it, which makes it visible from above
        for side in (1, -1):
            corners = [(0.004, 0, 0.238), (0.150, 0, 0.248), (0.150, 0.016, 0.240), (0.070, 0.008, 0.238)]
            mesh.add([place(side * x, y, s) for s, x, y in corners], [spot("ridge", s, -x) for s, x, y in corners], outward=(0, 1, 0), island="ridge",
                     attrs=[(s, x) for s, x, _ in corners], mirrored=side < 0)


PLATE_ROWS = 0.056


def add_plates(mesh, stations):
    """The side plates: a sheet hanging down off the flank, its lower edge cut into round lobes."""
    for (s0, _, b0, h0), (s1, _, b1, h1) in zip(stations, stations[1:]):
        for side in (1, -1):
            corners = [(0.94 * h0, b0 + 0.030, s0, 0), (0.94 * h1, b1 + 0.030, s1, 0), (0.88 * h1, b1 + 0.030 - PLATE_ROWS, s1, PLATE_ROWS), (0.88 * h0, b0 + 0.030 - PLATE_ROWS, s0, PLATE_ROWS)]
            mesh.add([place(side * x, y, s) for x, y, s, _ in corners], [spot("plates", s, -d) for _, _, s, d in corners], outward=(side, 0, 0), island="plates",
                     attrs=[(s, d) for _, _, s, d in corners], mirrored=side < 0)


def add_leaf(mesh, name, foot, along, across, length, low, high, mirrored, far=False, outward=(0, 1, 0)):
    """A sheet of a leaf's shape: from `foot`, `length` long, from `low` to `high` across."""
    foot, along, across = np.array(foot), unit(along), np.array(across, float)
    across = unit(across - along * np.dot(across, along))
    corners = [(0, low), (length, low), (length, high), (0, high)]
    mesh.add([SIZE * (foot - (0, 0, 0.5) + p * along + q * across) for p, q in corners], [spot(name, p, q) for p, q in corners], outward=outward,
             island=name, attrs=corners, mirrored=mirrored or far)


# Threads: strips with a fixed number of rows on the texture, so that they never get thinner than a texel.
THREADS = {"antenna": (2, 74, 2), "antennule_0": (2, 80, 2), "antennule_1": (60, 80, 2), "antennule_2": (118, 80, 3)}  # corner, rows


def add_thread(mesh, name, points, widths, lean, mirrored, start=0.0, far=False):
    """A strip along points. It stands nearly on edge and leans by some degrees, so that it shows from all sides and still a
    little from above; only an eye high over one side would see it vanish."""
    points = [np.array(p, float) for p in points]
    x, y, rows = THREADS[name]
    at, edges = [start], []
    for a, b in zip(points, points[1:]):
        at.append(at[-1] + np.linalg.norm(b - a))
    for i, (p, width) in enumerate(zip(points, widths)):
        along = unit(points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)])
        across = about(along, lean) @ unit(np.array([0, 1.0, 0]) - along * along[1])
        edges.append((p + 0.5 * width * across, p - 0.5 * width * across))
    for i in range(len(points) - 1):
        space = [edges[i][0], edges[i + 1][0], edges[i + 1][1], edges[i][1]]
        flat = [(at[i], 0), (at[i + 1], 0), (at[i + 1], 1), (at[i], 1)]
        mesh.add([place(*p) for p in space], [(x + min(a * DENSITY, 250 - x), y + b * rows) for a, b in flat], outward=(0, 1, 0), island=name, attrs=flat, mirrored=mirrored or far)
    return at[-1]


ANTENNA = [(0.026, 0.184, 0.075), (0.052, 0.200, -0.005), (0.105, 0.236, -0.070), (0.200, 0.282, -0.055), (0.298, 0.312, 0.085), (0.352, 0.322, 0.300), (0.374, 0.302, 0.565)]
ANTENNA_BEND = 2
ANTENNULES = [[(0.014, 0.205, -0.024), (0.046, 0.246, -0.125), (0.105, 0.305, -0.225)], [(0.015, 0.203, -0.024), (0.056, 0.196, -0.135), (0.118, 0.172, -0.255)],
              [(0.012, 0.204, 0.075), (0.015, 0.206, -0.030)]]


def flipped(points, side):
    return [(side * x, y, s) for x, y, s in points]


EYE_ROOT, EYE = np.array([0.018, 0.216, 0.106]), np.array([0.047, 0.226, 0.098])
EYE_CORNER, STALK_CORNER = (214, 14), (226, 14)


def add_eye(mesh, side, far=False):
    """A big dark ball on a short stalk, standing out sideways."""
    axis = unit(EYE - EYE_ROOT)
    a = unit(np.cross(axis, (0, 1, 0)))
    b = np.cross(a, axis)
    turns = np.radians(np.arange(6) * 60 + 30 if not far else np.arange(4) * 90 + 45)

    def circle(along, radius):
        return [place(*((EYE + along * axis + radius * (np.cos(t) * a + np.sin(t) * b)) * (side, 1, 1))) for t in turns]
    middle = place(*(EYE * (side, 1, 1)))
    rings = [circle(-0.016, 0.011), circle(0.0, 0.0225), circle(0.016, 0.012)] if not far else [circle(-0.012, 0.017), circle(0.011, 0.023)]
    x, y = EYE_CORNER
    rows = (0, 5, 9) if not far else (2, 9)
    for (r0, v0), (r1, v1) in zip(zip(rings, rows), zip(rings[1:], rows[1:])):
        for i in range(len(turns)):
            j = (i + 1) % len(turns)
            if far and i in (0, 2):
                continue
            mesh.add([r0[i], r0[j], r1[j], r1[i]], [(x, y + v0), (x + 6, y + v0), (x + 6, y + v1), (x, y + v1)], inside=middle, island="eye", mirrored=True)
    for i in (0, 3) if not far else (0,):
        mesh.add([rings[-1][(i + k) % len(turns)] for k in range(4)], [(x, y + 9), (x + 6, y + 9), (x + 6, y + 14), (x, y + 14)], outward=axis * (side, 1, 1), island="eye", mirrored=True)
    if not far:
        x, y = STALK_CORNER
        foot = [place(*((EYE_ROOT + 0.012 * (np.cos(t) * a + np.sin(t) * b)) * (side, 1, 1))) for t in turns]
        for i in (0, 1, 3, 4):
            mesh.add([foot[i], foot[i + 1], rings[0][i + 1], rings[0][i]], [(x, y), (x + 5, y), (x + 5, y + 5), (x, y + 5)],
                     inside=place(*((EYE + EYE_ROOT) / 2 * (side, 1, 1))), island="stalk", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Legs. A piece is a roof of two narrow sheets, visible from every side.

#        hip                    knee                   foot
LEGS = {1: ((0.022, 0.094, 0.165), (0.040, 0.080, 0.118), (0.028, 0.044, 0.088)),
        2: ((0.028, 0.090, 0.190), (0.062, 0.094, 0.128), (0.056, 0.034, 0.082)),
        3: ((0.036, 0.090, 0.220), (0.102, 0.116, 0.172), (0.142, 0.000, 0.108)),
        4: ((0.038, 0.088, 0.252), (0.120, 0.116, 0.250), (0.172, 0.000, 0.242)),
        5: ((0.036, 0.088, 0.286), (0.102, 0.116, 0.350), (0.142, 0.000, 0.418))}
WALKING = (3, 4, 5)
#                          corner      thickness at both ends
PIECES = {"leg_upper": ((2, 88), 0.0115, 0.0095), "leg_lower": ((40, 88), 0.0100, 0.0062), "claw_upper": ((78, 88), 0.0105, 0.0100), "claw_lower": ((112, 88), 0.0100, 0.0095)}
LEG_ROWS = 3


def add_roof(mesh, name, a, b, over, span=(0.0, 1.0), sizes=None, mirrored=True, far=False):
    """One piece of a leg from a to b, points in shares; the texture runs from the ridge down either side."""
    (x, y), thick, thin = PIECES[name]
    if sizes:
        thick, thin = sizes
    along = unit(b - a)
    over = unit(over - along * np.dot(over, along))
    side = np.cross(along, over)
    length = np.linalg.norm(b - a)
    flat = [(span[0], 0), (span[0] + length, 0), (span[0] + length, 1), (span[0], 1)]
    uvs = [(x + p * DENSITY, y + q * LEG_ROWS) for p, q in flat]
    if far:  # one sheet, turned so that it is broad for whoever looks at the flank, from level or from above
        tilted = unit(over + 0.5 * side) if name.endswith("upper") else unit(side + 0.2 * over)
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
        self.points = [np.array(p) * (side, 1, 1) for p in LEGS[number]]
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
        thigh, shin = np.array(thigh, float) * (self.side, 1, 1), np.array(shin, float) * (self.side, 1, 1)
        return self.turned(thigh, shin, np.cross(thigh, shin))


def add_leg(model, leg):
    kind = "leg" if leg.number in WALKING else "claw"
    up, forward = np.array([0, 1.0, 0]), np.array([0, 0.35, -1.0])
    hip, knee, foot = leg.points
    single = leg.number == 1     # the first pair is small and moves as one piece
    first = leg.side > 0 and leg.number in (2, 5)
    slim = 0.8 if single else 1.0
    upper = model.bone(leg.name, "body", leg.hip)
    lower = upper if single else model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    outer = unit(np.array([leg.side * 0.9, 0.45, 0.0]))
    far_upper = model.far[leg.name] = Mesh()
    far_lower = far_upper if single else model.far.setdefault(f"{leg.name}_lower", Mesh())
    for mesh, name, a, b, over in ((upper, f"{kind}_upper", hip, knee, up), (lower, f"{kind}_lower", knee, foot, outer)):
        sizes = tuple(slim * t for t in PIECES[name][1:])
        reach = a - 0.004 * unit(b - a)
        add_roof(mesh, name, reach, b, over, sizes=sizes, mirrored=not first)
        add_roof(far_upper if mesh is upper else far_lower, name, reach, b, over, sizes=tuple(0.85 * t for t in sizes), far=True)
    if kind == "claw":  # the short claw ends in a brush of hairs, with which it sweeps up what grows on the ground
        add_leaf(lower, "brush", foot - 0.006 * unit(foot - knee), foot - knee, (0, 0.25, 1.0), 0.040, -0.013, 0.013, leg.side < 0 or single, outward=(leg.side, 0, 0))


PLEOPODS = {1: ("tail_1", 0.392, 0.098), 2: ("tail_1", 0.442, 0.096), 3: ("tail_1", 0.496, 0.098), 4: ("tail_2", 0.552, 0.104), 5: ("tail_2", 0.608, 0.108)}


def add_tail_fan(mesh, far=False):
    if not far:
        for side in (1, -1):  # telson: a narrow roof over the blades
            corners = [(0.785, 0.0, 0.158), (0.955, 0.0, 0.092), (0.955, 0.0060, 0.088), (0.785, 0.0175, 0.143)]
            mesh.add([place(side * x, y, s) for s, x, y in corners], [spot("telson", s - 0.785, -x * 1.4) for s, x, y in corners], outward=(side * 0.5, 1, 0), island="telson",
                     attrs=[(s, x) for s, x, _ in corners], mirrored=side < 0)
    for side in (1, -1):
        for number, (turn, drop) in enumerate(((0.13, 0.000), (0.42, -0.005))):
            if far and number == 0:
                continue
            along = (side * turn, -0.26, 1.0)
            add_leaf(mesh, f"uropod_{number}", (side * 0.009, 0.126 + drop, 0.785), along, (side * 1.0, -0.36, 0), 0.222, -0.026, 0.026, side < 0, far)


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
    s, top, bottom, half = HEAD[0]
    snout = ring(*HEAD[0])
    corners = [snout[1], snout[3], (-snout[3][0], *snout[3][1:]), (-snout[1][0], *snout[1][1:])]
    body.add([place(*p) for p in corners], [(CORNERS["body"][0] + (s + 0.002 + 0.02 * (i in (1, 2))) * DENSITY, CORNERS["body"][1] + 0.01 * DENSITY * (i > 1)) for i in range(4)],
             outward=(0, 0, -1), island="body", mirrored=True)
    add_skin(tail_1, TAIL_1)
    add_skin(tail_2, TAIL_2)
    add_collar(tail_1, TAIL_1[0], PIVOTS["tail_1"], 0.036, 0.012)
    add_collar(tail_2, TAIL_2[0], PIVOTS["tail_2"], 0.040, 0.016)
    add_plates(tail_1, TAIL_1)
    add_plates(tail_2, TAIL_2[:3])
    add_tail_fan(fan)
    add_skin(model.far["body"], [HEAD[0], HEAD[2], HEAD[4]], far=True)
    add_skin(model.far["tail_1"], [TAIL_1[0], TAIL_1[2]], far=True)
    add_skin(model.far["tail_2"], [TAIL_2[0], TAIL_2[2], TAIL_2[3]], far=True)
    add_tail_fan(model.far["tail_fan"], far=True)
    for far in (False, True):
        mesh = model.far["body"] if far else body
        add_rostrum(mesh, far)
        for _, side in SIDES:
            add_leaf(mesh, "scale", (side * 0.026, 0.196, 0.088), (side * 0.10, 0.06, -1.0), (side * 1.0, -0.62, 0), 0.122, -0.015, 0.024, side < 0, far)
            add_eye(mesh, side, far)
            if not far:
                add_leaf(mesh, "maxilliped", (side * 0.014, 0.118, 0.140), (side * 0.12, -0.14, -1.0), (side * 0.5, 1.0, 0), 0.105, -0.010, 0.010, side < 0, outward=(side, 0, 0))
    for word, side in SIDES:
        path, bend = flipped(ANTENNA, side), ANTENNA_BEND
        lean = side * 18
        base = model.bone(f"antenna_{word}", "body", place(*path[0]))
        tip = model.bone(f"antenna_{word}_tip", f"antenna_{word}", place(*path[bend]))
        done = add_thread(base, "antenna", path[:bend + 1], (0.0130, 0.0115, 0.0105), lean, side < 0)
        add_thread(tip, "antenna", path[bend:], (0.0105, 0.0100, 0.0092, 0.0085, 0.0075), lean, side < 0, start=done)
        base_far, tip_far = model.far[f"antenna_{word}"], model.far[f"antenna_{word}_tip"] = Mesh(), Mesh()
        add_thread(base_far, "antenna", [path[0], path[bend]], (0.015, 0.015), lean, True, far=True)
        add_thread(tip_far, "antenna", [path[bend], path[4], path[6]], (0.015, 0.014, 0.013), lean, True, start=done, far=True)
        small = model.bone(f"antennules_{word}", "body", place(*flipped(ANTENNULES[2], side)[0]))
        small_far = model.far[f"antennules_{word}"] = Mesh()
        for i, points in enumerate(ANTENNULES):
            points = flipped(points, side)
            add_thread(small, f"antennule_{i}", points, (0.0100, 0.0090, 0.0075) if i < 2 else (0.0210, 0.0165), lean, side < 0)
            if i > 0:
                add_thread(small_far, f"antennule_{i}", [points[0], points[-1]], (0.015, 0.012) if i < 2 else (0.022, 0.018), lean, True, far=True)
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side))
    for number, (parent, s, y) in PLEOPODS.items():
        mesh = model.bone(f"pleopods_{number}", parent, place(0, y, s))
        for _, side in SIDES:
            add_leaf(mesh, "pleopod", (side * 0.030, y, s), (side * 0.10, -1.0, 0.55), (side * 0.8, 0, 1.0), 0.060, -0.018, 0.022, side < 0 or number > 1, outward=(side, 0, 0))
        far = model.far[f"pleopods_{number}"] = Mesh()
        add_leaf(far, "pleopod", (0, y, s), (0, -1.0, 0.55), (0, 0, 1.0), 0.072, -0.018, 0.022, True, outward=(1, 0, 0))
    return model


# ---------------------------------------------------------------------------------------------
# Painting. Positions on the body are (s, q): q runs from the middle of the back (0) to the lower edge (1).

WILD = {"back": (112, 100, 62), "shoulder": (134, 124, 80), "flank": (164, 156, 112), "low": (206, 199, 160), "stripe": (206, 192, 144), "inside": (66, 58, 38), "speck": (64, 48, 32),
        "fleck": (228, 222, 196), "bar": (72, 56, 36), "belly": (184, 176, 142), "leg": (172, 162, 116), "band": (104, 86, 52), "thread": (150, 112, 62), "thread_end": (182, 150, 98), "patch": (138, 134, 82)}
RED = {"back": (158, 30, 28), "shoulder": (180, 44, 38), "flank": (196, 78, 62), "low": (232, 166, 140), "stripe": (206, 104, 84), "inside": (104, 20, 24), "speck": (128, 16, 20),
       "fleck": (246, 212, 202), "bar": (122, 18, 22), "belly": (220, 158, 134), "leg": (222, 160, 136), "band": (178, 44, 38), "thread": (186, 66, 50), "thread_end": (214, 128, 98), "patch": (228, 150, 124)}
RINGS = (0.366, 0.408, 0.470, 0.545, 0.612, 0.676, 0.800)     # where each ring of the tail slips under the one before
GIRTH = 0.25


def specks(u, v, cell, share, small, large, seed):
    """Irregular spots, one or none in each cell of a jittered grid; all measures in texels. 1 inside a spot."""
    iu, iv, inside = np.floor(u / cell), np.floor(v / cell), np.zeros(np.shape(u))
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            cu, cv = iu + du, iv + dv
            there = cell_random(cu, cv, seed) < share
            mu, mv = (cu + 0.15 + 0.7 * cell_random(cu, cv, seed + 1)) * cell, (cv + 0.15 + 0.7 * cell_random(cu, cv, seed + 2)) * cell
            radius = small + (large - small) * cell_random(cu, cv, seed + 3) ** 2
            inside = np.maximum(inside, there * step(radius + 0.35, radius - 0.35, np.hypot(u - mu, v - mv)))
    return inside


def paint_body(attrs, p):
    s, q = attrs[..., 0], attrs[..., 1]
    u, v = s * DENSITY, q * GIRTH * DENSITY
    cloud, broad = noise(s * 40, q * 9, 3), noise(s * 16 + 3, q * 4, 5)
    colour = ramp(q + 0.16 * (cloud - 0.5) + 0.22 * (broad - 0.5), [0.0, 0.25, 0.58, 1.0], [p["back"], p["shoulder"], p["flank"], p["low"]])
    # clearer places low on the sides, where the light goes through
    colour = mix(colour, p["patch"], 0.75 * step(0.50, 0.66, broad) * step(0.25, 0.45, q))
    # what shines through: stomach and ovary behind the head, and the gut along the back of the tail
    saddle = step(0.085, 0.030, np.hypot((s - 0.245) * 0.72, (q - 0.27) * GIRTH) + 0.030 * (cloud - 0.5))
    colour = mix(colour, p["inside"], 0.62 * saddle)
    colour = mix(colour, p["inside"], 0.30 * (s > 0.36) * step(0.16, 0.06, np.abs(q - 0.16)) * step(0.80, 0.70, s))
    # rings of the tail: a soft shadow behind each edge and an irregular dark bar before it, strongest high on the side
    for i, at in enumerate(RINGS):
        edge = at + 0.012 * np.sin(np.pi * q) + 0.004 * (cloud - 0.5)
        colour = mix(colour, p["bar"], 0.34 * step(0.016, 0.0, s - edge) * (s >= edge))
        if i > 1:
            strength = 0.75 if i == 3 else 0.48
            colour = mix(colour, p["bar"], strength * step(1.7, 0.7, np.abs(s - edge + 0.009) * DENSITY) * step(0.30, 0.52, noise(q * 6, np.full_like(q, i * 5.0), 9)) * step(1.0, 0.8, q))
            colour = mix(colour, p["low"], 0.30 * step(1.0, 0.4, np.abs(s - edge + 0.002) * DENSITY))
    # carapace: the groove under the eye and the rounded hind edge of the cheek
    for points, strength in (([(0.075, 0.62), (0.125, 0.52), (0.190, 0.60), (0.235, 0.74)], 0.38), ([(0.350, 0.10), (0.362, 0.40), (0.348, 0.72), (0.318, 0.95)], 0.42)):
        away, _ = polyline_distance(s, q * GIRTH, [(a, b * GIRTH) for a, b in points])
        colour = mix(colour, p["bar"], strength * step(1.5, 0.4, away * DENSITY))
    # specks, denser on the back, and a few larger blotches
    dense = specks(u, v, 3.3, 0.62, 0.35, 0.95, 21)
    colour = mix(colour, p["speck"], np.interp(q, (0, 0.5, 1), (0.62, 0.55, 0.42)) * dense)
    colour = mix(colour, p["speck"], 0.50 * specks(u + 7, v, 9.0, 0.45, 0.9, 2.2, 31))
    # the pale stripe along the ridge of the back, uneven at its edges
    stripe = step(0.085, 0.045, q / np.interp(s, (0.58, 0.80), (1, 2.6)) + 0.035 * (noise(s * 60, s * 0, 13) - 0.5)) * step(0.10, 0.17, s) * step(0.80, 0.76, s)
    colour = mix(colour, p["stripe"], 0.82 * stripe * (0.78 + 0.3 * noise(s * 45, q, 17)))
    # whitish flecks
    return mix(colour, p["fleck"], 0.72 * specks(u, v + 5, 8.0, 0.42, 0.45, 0.95, 47) * (q > 0.10))


def paint_belly(attrs, p):
    x, s = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), np.array(p["belly"], float)), p["flank"], 0.8 * noise(x * 40, s * 40, 31))
    for at in (0.165, 0.190, 0.220, 0.252, 0.286, 0.392, 0.442, 0.496, 0.552, 0.608):
        colour = mix(colour, p["band"], 0.45 * step(1.3, 0.5, np.abs(s - at) * DENSITY))
    return colour


#          middle, half length and depth of each side plate; the second is the largest and lies over its neighbours
PLATES = ((0.376, 0.028, 0.044), (0.490, 0.036, 0.050), (0.556, 0.036, 0.050), (0.620, 0.034, 0.046), (0.668, 0.024, 0.036), (0.434, 0.045, 0.055))


def paint_plates(attrs, p):
    s, d = attrs[..., 0], attrs[..., 1]
    colour, shape = np.zeros((*s.shape, 3)), np.zeros(s.shape, bool)
    base = ramp(d / PLATE_ROWS + 0.4 * (noise(s * 40, d * 40, 61) - 0.5), [0, 0.6, 1], [p["flank"], mix(np.array(p["flank"], float), p["low"], 0.7), p["low"]])
    base = mix(base, p["speck"], 0.50 * specks(s * DENSITY, d * DENSITY, 3.4, 0.55, 0.35, 0.95, 63))
    base = mix(base, p["fleck"], 0.7 * specks(s * DENSITY, d * DENSITY, 8.0, 0.4, 0.4, 0.9, 67))
    for middle, half, deep in PLATES:
        round_ = np.sqrt(np.clip(1 - (np.abs(s - middle) / half) ** 2.6, 0, 1))
        inside = (np.abs(s - middle) < half) & (d <= deep * round_)
        rim = step(1.6, 0.5, (deep * round_ - d) * DENSITY)
        colour[inside] = mix(base, p["bar"], 0.60 * rim)[inside]
        shape |= inside
    return colour, shape


def paint_rostrum(attrs, p):
    s, y = attrs[..., 0], attrs[..., 1]
    over = y - rostrum_y(s)
    top, low = np.interp(s, (0, 0.03, 0.09, 0.17), (0.0025, 0.0065, 0.0085, 0.005)), np.interp(s, (0, 0.03, 0.10, 0.17), (0.0035, 0.0070, 0.0100, 0.016))
    shape = (over < top) & (over > -low) & (s >= 0)
    colour = mix(np.full((*s.shape, 3), np.array(p["flank"], float)), p["low"], step(0.0, -0.008, over))
    teeth = np.floor(s * DENSITY) % 2 == 0      # the fine saw of its upper edge
    colour = mix(colour, p["bar"], np.where(teeth, 0.60, 0.10) * (over > top - 0.0065) * (s < 0.15))
    return mix(colour, p["bar"], 0.35 * step(0.03, 0.0, s)), shape


def leaf(p, q, length, half, blunt=2.6, foot=0.35):
    """Inside a leaf with a rounded end."""
    share = np.clip(p / length, 0, 1)
    return np.abs(q) < half * np.minimum(1, foot + 3.2 * share) * (1 - share ** (blunt * 2)) ** (1 / blunt)


def paint_scale(attrs, p):
    a, b = attrs[..., 0], attrs[..., 1]
    shape = leaf(a, b - 0.004, 0.121, 0.0185, 1.9, 0.45)
    colour = mix(np.full((*a.shape, 3), np.array(p["low"], float)), p["flank"], step(0.05, 0.0, a))
    colour = mix(colour, p["bar"], 0.55 * step(1.0, 0.4, np.abs(b - 0.016 * (1 - 0.25 * (a / 0.12) ** 2)) * DENSITY))
    return mix(colour, p["speck"], 0.45 * specks(a * DENSITY, b * DENSITY, 3.6, 0.5, 0.35, 0.8, 71)), shape


def paint_uropod(attrs, p, outer):
    a, b = attrs[..., 0], attrs[..., 1]
    half = 0.0245 if outer else 0.0215
    shape = leaf(a, b, 0.219 if outer else 0.206, half, 1.9, 0.34)
    colour = ramp(a, (0, 0.05, 0.15, 0.21), [p["shoulder"], p["flank"], mix(np.array(p["flank"], float), p["low"], 0.6), p["low"]])
    colour = mix(colour, p["bar"], 0.50 * step(1.1, 0.4, np.abs(b - 0.05 * half) * DENSITY) * (a > 0.02) * (a < 0.17))
    colour = mix(colour, p["speck"], 0.55 * specks(a * DENSITY, b * DENSITY, 3.2, 0.62, 0.35, 0.9, 73 + outer) * (a < 0.19))
    if outer:   # the seam across the outer blade
        colour = mix(colour, p["bar"], 0.45 * step(1.1, 0.4, np.abs(a - 0.155) * DENSITY))
    return mix(colour, p["fleck"], 0.35 * step(0.196, 0.212, a)), shape


def paint_pleopod(attrs, p):
    a, b = attrs[..., 0], attrs[..., 1]
    stem = (a < 0.030) & (np.abs(b) < 0.0100)
    outer = np.abs(b - 0.0075) < 0.0110 * np.sqrt(np.clip(1 - ((a - 0.044) / 0.0270) ** 2, 0, 1))
    inner = np.abs(b + 0.0085) < 0.0070 * np.sqrt(np.clip(1 - ((a - 0.040) / 0.0220) ** 2, 0, 1))
    colour = mix(np.full((*a.shape, 3), np.array(p["low"], float)), p["leg"], step(0.03, 0.01, a))
    return mix(colour, p["band"], 0.5 * step(1.3, 0.6, np.abs(a - 0.018) * DENSITY)), stem | outer | inner


def paint_maxilliped(attrs, p):
    a, b = attrs[..., 0], attrs[..., 1]
    shape = np.abs(b - 0.003 * np.sin(np.pi * a / 0.105)) < np.interp(a, (0, 0.08, 0.105), (0.0068, 0.0060, 0.0030))
    return mix(np.full((*a.shape, 3), np.array(p["leg"], float)), p["band"], 0.6 * (np.floor(a * DENSITY / 2) % 3 == 0)), shape


def paint_brush(attrs, p):
    """Two short stout fingers and the tuft of hairs at their ends."""
    a, b = attrs[..., 0], attrs[..., 1]
    fingers = (np.abs(b) < 0.0085) & (a < 0.024)
    hairs = (a >= 0.020) & (a < 0.039) & (np.abs(b) < 0.0125) & ((np.floor((b + 0.05) * DENSITY) % 2 == 0) | (a < 0.027))
    return mix(np.full((*a.shape, 3), np.array(p["leg"], float)), p["band"], np.where(hairs & ~fingers, 0.55, 0.15)), fingers | hairs


def paint_ridge(attrs, p):
    s, x = attrs[..., 0], attrs[..., 1]
    return mix(mix(np.full((*x.shape, 3), np.array(p["flank"], float)), p["stripe"], step(0.007, 0.002, x)), p["bar"], 0.4 * step(0.03, 0.0, s))


def paint_telson(attrs, p):
    s, x = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*s.shape, 3), np.array(p["shoulder"], float)), p["stripe"], 0.6 * step(0.007, 0.002, x))
    return mix(mix(colour, p["bar"], 0.4 * step(0.012, 0.016, x)), p["low"], 0.6 * step(0.93, 0.95, s))


def paint_leg(attrs, p, joints):
    """Glassy, with narrow darker bands and dots of the same colour as those of the body."""
    a, b = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*a.shape, 3), np.array(p["leg"], float)), p["low"], 0.5 * b)
    colour = mix(colour, p["band"], 0.30 * (cell_random(np.floor(a * DENSITY), np.floor(b * 3), 83) > 0.72))
    for at in joints:
        colour = mix(colour, p["band"], 0.75 * step(1.7, 0.9, np.abs(a - at) * DENSITY))
    return colour


def paint_thread(attrs, p, end):
    """Faintly ringed; darker at the root."""
    a = attrs[..., 0]
    colour = ramp(a, (0, 0.10, 0.5 * end, end), [p["bar"], p["thread"], p["thread_end"], p["thread_end"]])
    return colour * np.where(np.floor(a * DENSITY / 2) % 2 == 0, 1.06, 0.93)[..., None]


def paint_peduncle(attrs, p):
    """The three thick joints the small feelers stand on, dark at each joint."""
    a, b = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*a.shape, 3), np.array(p["flank"], float)), p["low"], 0.7 * b)
    for at in (0.052, 0.080, 0.105):
        colour = mix(colour, p["bar"], 0.7 * step(1.6, 0.7, np.abs(a - at) * DENSITY))
    return colour


SOLID = {"body": paint_body, "belly": paint_belly, "ridge": paint_ridge, "telson": paint_telson, "leg_upper": lambda m, p: paint_leg(m, p, (0.040, 0.088)),
         "leg_lower": lambda m, p: paint_leg(m, p, (0.0, 0.060, 0.100, 0.137)), "claw_upper": lambda m, p: paint_leg(m, p, (0.035, 0.070)), "claw_lower": lambda m, p: paint_leg(m, p, (0.0, 0.040)),
         "antenna": lambda m, p: paint_thread(m, p, 1.0), "antennule_0": lambda m, p: paint_thread(m, p, 0.3), "antennule_1": lambda m, p: paint_thread(m, p, 0.3), "antennule_2": paint_peduncle}
CUT = {"rostrum": paint_rostrum, "scale": paint_scale, "uropod_0": lambda m, p: paint_uropod(m, p, False), "uropod_1": lambda m, p: paint_uropod(m, p, True),
       "pleopod": paint_pleopod, "maxilliped": paint_maxilliped, "plates": paint_plates, "brush": paint_brush}


def paint(model, tones):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = EYE_CORNER
    rows = ramp(np.arange(14), (0, 3, 6, 9, 14), [(92, 78, 60), (52, 46, 42), (32, 32, 36), (26, 28, 34), (36, 36, 44)])
    colour[y - 1:y + 15, x - 1:x + 7] = rows[[0, *range(14), 13]][:, None]
    colour[y + 6, x + 2:x + 4] = (74, 76, 84)  # a glint, so that the eye does not look like a hole
    alpha[y - 1:y + 15, x - 1:x + 7] = True
    x, y = STALK_CORNER
    colour[y - 1:y + 6, x - 1:x + 6] = np.array([tones[key] for key in ("low", "low", "flank", "bar", "flank", "shoulder", "shoulder")], float)[:, None]
    alpha[y - 1:y + 6, x - 1:x + 6] = True
    for island, painter in (SOLID | CUT).items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part, shape = np.zeros_like(colour), mask.copy()
        if island in CUT:
            part[mask], shape[mask] = painter(attrs[mask], tones)
            fresh = shape
        else:
            part[mask] = painter(attrs[mask], tones)
            part, shape = paintkit.bleed(part, mask, 1 if island in THREADS or island in PIECES else 2)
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
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


# ---------------------------------------------------------------------------------------------
# Animations. A pose is given in the space of the model: how the body is turned, where feet stand or legs point.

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


def bump(phase, start, end):
    """Rises from 0 to 1 and falls back between two moments."""
    return np.sin(np.pi * np.clip((phase - start) / (end - start), 0, 1)) ** 2


class Pose:
    def __init__(self):
        self.shift, self.turn = np.zeros(3), np.eye(3)
        self.tail = (0, 0, 0)       # how far tail_1, tail_2 and the fan are bent down, in degrees
        self.feet, self.legs = {}, {}   # by (number, side): how far a foot is from its resting place, or where thigh and shin point
        self.antennae = {}          # by side: matrices of root and tip
        self.antennules = {}
        self.pleopods = [0] * 5     # how far each pair is swung forwards


def rotations(pose, legs):
    result = {"body": pose.turn}
    for name, degrees in zip(("tail_1", "tail_2", "tail_fan"), pose.tail):
        result[name] = bend(degrees)
    pivot = place(*PIVOTS["body"])
    for leg in legs:
        key = leg.number, leg.side
        if key in pose.legs:
            thigh, shin = leg.point(*pose.legs[key])
            if leg.number == 1:     # one piece: only the way from the hip to the claw counts
                way, rest = leg.foot - leg.hip, None
                aim = np.array(pose.legs[key][0], float) * (leg.side, 1, 1)
                thigh = frame(aim, (0, 1, 0.001)) @ frame(way, (0, 1, 0.001)).T
            result[leg.name] = thigh            # these are given in the space of the body
        else:
            hip = pivot + SIZE * pose.shift + pose.turn @ (leg.hip - pivot)
            thigh, shin = leg.solve(leg.foot + SIZE * np.asarray(pose.feet.get(key, (0, 0, 0)), float), hip)
            result[leg.name] = pose.turn.T @ thigh
        if leg.number > 1:
            result[f"{leg.name}_lower"] = thigh.T @ shin
    for word, side in SIDES:
        result[f"antenna_{word}"], result[f"antenna_{word}_tip"] = pose.antennae.get(side, (np.eye(3), np.eye(3)))
        result[f"antennules_{word}"] = pose.antennules.get(side, np.eye(3))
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


def feel(side, inwards=0.0, lift=0.0, tip_inwards=0.0, tip_lift=0.0):
    """Turns of a long feeler: towards the middle line behind, and up."""
    def turn(yaw, up):
        return about((0, -side, 0), yaw) @ about((0, 0, side), up)
    return turn(inwards, lift), turn(tip_inwards, tip_lift)


STRIDE_TIME, ON_GROUND = 0.24, 0.60     # short legs: quicker, shorter steps than a prawn's
STRIDE = 0.8 * STRIDE_TIME * ON_GROUND      # at 0.8 body lengths per second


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

    def hang(phase, fold, cycles=1):
        """Legs in the water; `fold` 0 lets them hang loosely, 1 lays them along the belly."""
        legs = {}
        for _, side in SIDES:
            for number in LEGS:
                sway = 0.05 * (1 - 0.6 * fold) * sine(phase, cycles, 50 * number + 90 * (side > 0))
                if number == 1:
                    legs[number, side] = (0.12, -0.42 + 0.25 * fold + sway, -1.0), (0.12, -0.42 + 0.25 * fold + sway + 0.01, -1.0)
                elif number == 2:
                    legs[number, side] = (0.38 - 0.18 * fold, -0.42 + 0.22 * fold + sway, -0.9), (0.05, -0.62 + 0.52 * fold + sway, -0.75)
                else:
                    back = (number - 3) * 0.28
                    legs[number, side] = (0.55 - 0.33 * fold, -0.42 + 0.20 * fold + sway, -0.62 + back * (1 - 0.7 * fold)), (0.14 - 0.10 * fold, -0.62 + 0.52 * fold + sway, 0.62 + 0.32 * fold)
        return legs

    def idle(phase):
        pose = Pose()
        pose.shift = np.array([0, 0.026 + 0.012 * sine(phase, 1), 0.004 * sine(phase, 1, 90)])
        pose.turn = bend(9 + 1.5 * sine(phase, 1, 60))
        pose.tail = 3 + 1.5 * sine(phase, 1, 90), 5 + 2 * sine(phase, 1, 120), -4 + 2 * sine(phase, 1, 150)
        pose.legs = hang(phase, 0.62)
        pose.pleopods = beat(phase, 4, 20, 4)
        for _, side in SIDES:
            pose.antennae[side] = feel(side, 4 * sine(phase, 1, 60 * side), 3 * sine(phase, 1, 40 + 70 * side), 5 * sine(phase, 1, 70 + 60 * side), 4 * sine(phase, 1, 100 + 70 * side))
            pose.antennules[side] = bend(4 * sine(phase, 2, 70 * side))
        return pose
    clips["idle"] = make_clip(2.5, 60, idle)

    def pick(phase, start, side):
        """A claw goes down to the ground, plucks twice and comes up to the mouth."""
        down = bump(phase, start, start + 0.36)
        return down, 0.012 * down * np.sin(2 * np.pi * (phase - start) / 0.09)

    def rest(phase):
        pose = Pose()
        pose.shift = np.array([0.004 * sine(phase, 1), 0.004 * sine(phase, 2, 40), 0.004 * sine(phase, 1, 100)])
        pose.turn = bend(1.0 + 0.8 * sine(phase, 1, 60))
        pose.tail = 0.8 * sine(phase, 1, 90), 1 + 1.2 * sine(phase, 1, 120), 1.5 * sine(phase, 1, 150)
        for _, side in SIDES:
            down, pluck = pick(phase, 0.06 if side > 0 else 0.52, side)
            to_mouth = bump(phase, *((0.36, 0.56) if side > 0 else (0.82, 0.99)))
            pose.feet[2, side] = (side * (0.008 * down - 0.030 * to_mouth), 0.006 - 0.020 * down + 0.6 * abs(pluck) + 0.045 * to_mouth, -0.012 * down + 0.020 * to_mouth)
            other = 0.5 + 0.5 * sine(phase, 5, 90 + 180 * (side > 0))
            pose.legs[1, side] = (0.10, -0.62 - 0.14 * other, -1.0), (0.10, -0.61 - 0.14 * other, -1.0)
            pose.antennae[side] = feel(side, 6 * sine(phase, 1, 70 * side), 5 * sine(phase, 1, 20 + 80 * side), 7 * sine(phase, 1, 60 + 70 * side), 6 * sine(phase, 2, 90 * side))
            pose.antennules[side] = bend(5 * sine(phase, 3, 80 * side))
        lift = bump(phase, 0.40, 0.50)
        pose.feet[4, 1] = (0.004 * lift, 0.024 * lift, 0)
        pose.pleopods = [-14 + 2 * sine(phase, 1, 40 * n) for n in range(5)]
        return pose
    clips["rest"] = make_clip(4.0, 96, rest)

    def crawl(phase):
        """A foot on the ground stays there, so under the body it moves back. Neighbouring legs take turns."""
        pose = Pose()
        pose.shift = np.array([0.003 * sine(phase, 1), 0.004 + 0.004 * sine(phase, 2, 90), 0])
        pose.turn = bend(1.0 + 0.8 * sine(phase, 2, 30))
        pose.tail = 0.8 * sine(phase, 1), 1.0 * sine(phase, 1, 40), 1.2 * sine(phase, 1, 80)
        for _, side in SIDES:
            for number in WALKING:
                at = (phase + 0.5 * ((number + (side > 0)) % 2) + 0.05 * number) % 1.0
                if at < ON_GROUND:
                    along, lift = 2 * at / ON_GROUND - 1, 0.0
                else:
                    share = (at - ON_GROUND) / (1 - ON_GROUND)
                    along, lift = np.cos(np.pi * share), np.sin(np.pi * share)
                centre = {3: 0.022, 4: 0.0, 5: -0.022}[number]
                pose.feet[number, side] = (side * 0.004, 0.026 * lift, along * STRIDE / 2 + centre)
            pose.feet[2, side] = (0, 0.010 + 0.007 * sine(phase, 1, 90 * side), -0.006 + 0.012 * sine(phase, 1, 90 * side + 60))
            pose.legs[1, side] = (0.10, -0.52 + 0.05 * sine(phase, 1, 90 * side), -1.0), (0.10, -0.51 + 0.05 * sine(phase, 1, 90 * side), -1.0)
            pose.antennae[side] = feel(side, 3 + 2 * sine(phase, 1, 90 * side), 2 * sine(phase, 1), 4 + 2 * sine(phase, 1, 60 + 90 * side), 2 * sine(phase, 1, 60))
            pose.antennules[side] = bend(2.5 * sine(phase, 1, 90 * side))
        pose.pleopods = [-14 + 3 * sine(phase, 1, 50 * n) for n in range(5)]
        return pose
    clips["crawl"] = make_clip(STRIDE_TIME, 24, crawl)

    def swim(strokes, reach, inwards):
        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0, 0.005 * sine(phase, 1), 0])
            pose.turn = bend(1.5 + 1.0 * sine(phase, 1, 60))
            pose.tail = -5 + 1.0 * sine(phase, 1, 60), -11 + 1.5 * sine(phase, 1, 90), 3 + 2 * sine(phase, 1, 120)
            pose.legs = hang(phase, 1.0)
            pose.pleopods = beat(phase, strokes, reach, 2)
            for _, side in SIDES:
                pose.antennae[side] = feel(side, inwards, -3 + 1.5 * sine(phase, 1, 60 * side), inwards + 2 * sine(phase, 1, 90 + 40 * side), -8 + 3 * sine(phase, 1, 100 + 60 * side))
                pose.antennules[side] = bend(-4 + 2 * sine(phase, 1, 70 * side)) @ about((0, side, 0), 0)
            return pose
        return pose_at
    clips["swim"] = make_clip(1.0, 60, swim(5, 32, 9))
    clips["dart"] = make_clip(0.6, 48, swim(5, 38, 13))

    def snap(phase, beats):
        """The abdomen: closes within a third of a beat, opens again in the rest."""
        share = np.interp(phase * beats % 1, (0, 0.36, 1), (0, 1, 0))
        return share ** 2 * (3 - 2 * share)

    def jet(phase):
        pose = Pose()
        curl = snap(phase, 2)
        late = snap((phase - 0.05) % 1, 2)
        pose.shift = np.array([0, 0.07 * curl, 0.03 * curl])
        pose.turn = bend(-4 + 12 * curl)
        pose.tail = -5 + 38 * curl, -9 + 74 * curl, -4 + 46 * late
        for _, side in SIDES:
            for number in LEGS:
                sway = 0.05 * sine(phase, 2, 60 * number)
                spread = 0.10 + 0.05 * number
                pose.legs[number, side] = (spread, -0.34 + sway, -1.0), (0.05, -0.16 - 0.02 * number + sway, -1.0)
            pose.antennae[side] = feel(side, 0, -10 + 3 * late, 128 - 5 * late, 4 * late)
            pose.antennules[side] = bend(-6 + 5 * late)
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
        pose.tail = 4 + 32 * curl, 12 + 58 * curl, 4 + 36 * curl
        for _, side in SIDES:
            for number in LEGS:
                kick = 0.10 * sine(phase, 3, 70 * number + 40 * side)
                out = 0.02 if side > 0 else 0.10
                back = max(number - 2, 0) * 0.45
                pose.legs[number, side] = (out, -0.72, -0.9 + back + kick), (0.0, -0.75, -0.35 + back - kick)
            pose.antennae[side] = feel(side, 0, (66 if side > 0 else 40) + 2 * sine(phase, 1, 60 * side), 0, (6 if side > 0 else 14) + 2 * sine(phase, 1, 90))
            pose.antennules[side] = about((0, 0, side), 85 if side > 0 else 40)
        pose.pleopods = [-20 + 10 * sine(phase, 3, 60 * n) for n in range(5)]
        return pose
    clips["flop"] = make_clip(2.4, 72, flop, ((0, 0, -90), (0.172, 0.113, 0)))
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    shrimp = build()
    print(f"{len(shrimp.faces())} faces, {shrimp.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shrimp.json(bounds=(0.15, 0.1, 0.02)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shrimp) if args.layout else paint(shrimp, WILD)))
    paintkit.save(ASSETS / f"textures/entity/{NAME}_red.png", *paint(shrimp, RED))
    check_layout(shrimp)
