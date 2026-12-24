"""Common prawn (Palaemon serratus): model, texture and animations.

    python tools/species/common_prawn.py            writes the three asset files
    python tools/species/common_prawn.py --layout   writes a texture that shows the layout instead

A grown one, 8 cm from the tip of the rostrum to the end of the tail fan at real size, 16 units to the block, so 1.28 units.
It stands on the ground, y = 0, on its last three pairs of legs.

All measures below are shares of this length: x to the side, y up, and s from the tip of the rostrum backwards; `place` turns
them into units of the model. The body is glassy, which a texture that is cut out cannot show: a pale tone with the dark
stomach painted in stands for it. The animations say where the feet are; `Leg.solve` finds the joints.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "common_prawn"
WIDTH, HEIGHT = 256, 128
SIZE = 1.28
DENSITY = 204           # texels to the length of the animal
SIDES = (("left", -1), ("right", 1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, s):
    return SIZE * np.array([x, y, s - 0.5])


# ---------------------------------------------------------------------------------------------
# Body. Each ring is the right half of a section: middle of the back, shoulder, flank, lower edge.

#            s      top    bottom  half width
HEAD = [(0.105, 0.249, 0.224, 0.013), (0.190, 0.262, 0.166, 0.031), (0.250, 0.273, 0.137, 0.049), (0.330, 0.281, 0.121, 0.061), (0.422, 0.281, 0.123, 0.0625)]
TAIL_1 = [(0.420, 0.275, 0.127, 0.0585), (0.490, 0.294, 0.128, 0.062), (0.578, 0.300, 0.136, 0.060)]
TAIL_2 = [(0.572, 0.296, 0.142, 0.057), (0.640, 0.282, 0.150, 0.049), (0.705, 0.253, 0.166, 0.034), (0.825, 0.206, 0.158, 0.019)]
PIVOTS = {"body": (0, 0.200, 0.330), "tail_1": (0, 0.232, 0.422), "tail_2": (0, 0.250, 0.575), "tail_fan": (0, 0.186, 0.815)}
FLANK = 0.200   # the height that lies on a level line of the texture
CORNERS = {"body": (2 - 0.105 * DENSITY, 34), "belly": (2 - 0.105 * DENSITY, 106)}


def ring(s, top, bottom, half):
    high = top - bottom
    return [(0, top, s), (0.64 * half, top - 0.15 * high, s), (half, top - 0.52 * high, s), (0.70 * half, bottom, s)]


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
SHEETS = {"rostrum": ((152, 2), (-0.004, 0.328)), "scale": ((214, 2), (0, 0.026)), "ridge": ((152, 58), (0.0, 0.0)), "pleopod": ((214, 16), (0, 0.022)),
          "uropod_0": ((152, 24), (0, 0.022)), "uropod_1": ((152, 36), (0, 0.022)), "telson": ((152, 48), (0, 0.0)), "maxilliped": ((214, 28), (0, 0.011))}


def spot(name, p, q):
    (x, y), (p0, q0) = SHEETS[name]
    return x + (p - p0) * DENSITY, y + (q0 - q) * DENSITY


ROSTRUM_AT, ROSTRUM_Y = (0.0, 0.045, 0.10, 0.15, 0.20, 0.28), (0.309, 0.284, 0.267, 0.262, 0.264, 0.272)


def rostrum_y(s):
    return np.interp(s, ROSTRUM_AT, ROSTRUM_Y)


def add_rostrum(mesh, far=False):
    cuts = (-0.002, 0.05, 0.13, 0.27) if not far else (-0.002, 0.07, 0.25)
    for a, b in zip(cuts, cuts[1:]):
        corners = [(a, rostrum_y(a) + 0.017), (b, rostrum_y(b) + 0.019), (b, rostrum_y(b) - 0.021), (a, rostrum_y(a) - 0.018)]
        mesh.add([place(0, y, s) for s, y in corners], [spot("rostrum", s, y) for s, y in corners], outward=(1, 0, 0), island="rostrum", attrs=corners, mirrored=far)
    if not far:  # the ridge along either side of it, which makes it visible from above
        for side in (1, -1):
            corners = [(0.055, 0, 0.2765), (0.215, 0, 0.258), (0.215, 0.017, 0.252), (0.12, 0.0075, 0.256)]
            mesh.add([place(side * x, y, s) for s, x, y in corners], [spot("ridge", s - 0.03, -x) for s, x, y in corners], outward=(0, 1, 0), island="ridge",
                     attrs=[(s, x) for s, x, _ in corners], mirrored=side < 0)


def add_leaf(mesh, name, foot, along, across, length, low, high, mirrored, far=False, outward=(0, 1, 0)):
    """A sheet of a leaf's shape: from `foot`, `length` long, from `low` to `high` across."""
    foot, along, across = np.array(foot), unit(along), np.array(across, float)
    across = unit(across - along * np.dot(across, along))
    corners = [(0, low), (length, low), (length, high), (0, high)]
    mesh.add([SIZE * (foot - (0, 0, 0.5) + p * along + q * across) for p, q in corners], [spot(name, p, q) for p, q in corners], outward=outward,
             island=name, attrs=corners, mirrored=mirrored or far)


# Threads: strips with a fixed number of rows on the texture, so that they never get thinner than a texel.
THREADS = {"antenna": (2, 72, 2), "antennule_0": (2, 78, 2), "antennule_1": (90, 78, 2), "antennule_2": (180, 78, 2)}  # corner, rows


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


ANTENNA = [(0.030, 0.196, 0.178), (0.062, 0.222, 0.085), (0.120, 0.265, 0.035), (0.200, 0.315, 0.062), (0.282, 0.352, 0.225), (0.335, 0.368, 0.470), (0.362, 0.345, 0.780)]
ANTENNA_BEND = 2
ANTENNULES = [[(0.009, 0.238, 0.112), (0.050, 0.272, -0.035), (0.125, 0.365, -0.175)], [(0.010, 0.232, 0.112), (0.058, 0.226, -0.080), (0.135, 0.195, -0.250)],
              [(0.008, 0.238, 0.112), (0.030, 0.252, -0.010)]]


def flipped(points, side):
    return [(side * x, y, s) for x, y, s in points]


EYE_ROOT, EYE = np.array([0.018, 0.240, 0.206]), np.array([0.053, 0.251, 0.196])
EYE_CORNER, STALK_CORNER = (214, 38), (226, 38)


def add_eye(mesh, side, far=False):
    """A big dark ball on a short stalk, standing out sideways."""
    axis = unit(EYE - EYE_ROOT)
    a = unit(np.cross(axis, (0, 1, 0)))
    b = np.cross(a, axis)
    turns = np.radians(np.arange(6) * 60 + 30 if not far else np.arange(4) * 90 + 45)

    def circle(along, radius):
        return [place(*((EYE + along * axis + radius * (np.cos(t) * a + np.sin(t) * b)) * (side, 1, 1))) for t in turns]
    middle = place(*(EYE * (side, 1, 1)))
    rings = [circle(-0.017, 0.011), circle(0.0, 0.0245), circle(0.018, 0.013)] if not far else [circle(-0.012, 0.018), circle(0.012, 0.024)]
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
LEGS = {1: ((0.022, 0.150, 0.258), (0.050, 0.137, 0.170), (0.030, 0.062, 0.115)),
        2: ((0.029, 0.145, 0.286), (0.082, 0.172, 0.190), (0.088, 0.040, 0.085)),
        3: ((0.034, 0.142, 0.316), (0.122, 0.188, 0.250), (0.180, 0.000, 0.170)),
        4: ((0.034, 0.140, 0.347), (0.142, 0.188, 0.352), (0.220, 0.000, 0.350)),
        5: ((0.032, 0.138, 0.380), (0.122, 0.190, 0.468), (0.180, 0.000, 0.548))}
WALKING = (3, 4, 5)
#                          corner      thickness at both ends
PIECES = {"leg_upper": ((2, 86), 0.0125, 0.0105), "leg_lower": ((40, 86), 0.0115, 0.0062), "claw_upper": ((92, 86), 0.0115, 0.0110), "claw_lower": ((130, 86), 0.0115, 0.0100)}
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
    if not single and kind == "claw":  # the slim pincers, slightly open
        along = unit(foot - knee)
        for way in (1, -1):
            across = way * unit(np.cross(along, (leg.side, 0, 0)))
            corner = foot - 0.004 * along
            tip = foot + 0.042 * along + 0.009 * across
            points = [corner + 0.0065 * across, tip + 0.001 * across, tip - 0.0035 * across, corner - 0.0005 * across]
            x, y = PIECES["claw_lower"][0]
            at = np.linalg.norm(foot - knee)
            flat = [(at, 0), (at + 0.044, 0), (at + 0.044, 1), (at, 1)]
            lower.add([place(*p) for p in points], [(x + p * DENSITY, y + q * LEG_ROWS) for p, q in flat], outward=(leg.side, 0, 0), island="claw_lower", attrs=flat,
                      mirrored=not first or way < 0)


PLEOPODS = {1: ("tail_1", 0.448, 0.138), 2: ("tail_1", 0.496, 0.138), 3: ("tail_1", 0.544, 0.142), 4: ("tail_2", 0.598, 0.152), 5: ("tail_2", 0.650, 0.162)}


def add_tail_fan(mesh, far=False):
    if not far:
        for side in (1, -1):  # telson: a narrow roof over the blades
            corners = [(0.800, 0.0, 0.213), (0.950, 0.0, 0.168), (0.950, 0.0045, 0.164), (0.800, 0.0145, 0.196)]
            mesh.add([place(side * x, y, s) for s, x, y in corners], [spot("telson", s - 0.80, -x * 1.4) for s, x, y in corners], outward=(side * 0.5, 1, 0), island="telson",
                     attrs=[(s, x) for s, x, _ in corners], mirrored=side < 0)
    for side in (1, -1):
        for number, (turn, drop) in enumerate(((0.115, 0.000), (0.335, -0.006))):
            if far and number == 0:
                continue
            along = (side * turn, -0.24, 1.0)
            add_leaf(mesh, f"uropod_{number}", (side * 0.008, 0.190 + drop, 0.808), along, (side * 1.0, -0.42, 0), 0.190, -0.021 if not far else -0.020, 0.021, side < 0, far)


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
    add_collar(tail_1, TAIL_1[0], PIVOTS["tail_1"], 0.030, 0.012)
    add_collar(tail_2, TAIL_2[0], PIVOTS["tail_2"], 0.034, 0.014)
    add_tail_fan(fan)
    add_skin(model.far["body"], [HEAD[0], HEAD[2], HEAD[4]], far=True)
    add_skin(model.far["tail_1"], [TAIL_1[0], TAIL_1[2]], far=True)
    add_skin(model.far["tail_2"], [TAIL_2[0], TAIL_2[2], TAIL_2[3]], far=True)
    add_tail_fan(model.far["tail_fan"], far=True)
    for far in (False, True):
        mesh = model.far["body"] if far else body
        add_rostrum(mesh, far)
        for _, side in SIDES:
            add_leaf(mesh, "scale", (side * 0.022, 0.214, 0.188), (side * 0.10, 0.09, -1.0), (side * 1.0, -0.62, 0), 0.165, -0.015, 0.025, side < 0, far)
            add_eye(mesh, side, far)
            if not far:
                add_leaf(mesh, "maxilliped", (side * 0.013, 0.152, 0.232), (side * 0.10, -0.16, -1.0), (side * 0.5, 1.0, 0), 0.130, -0.010, 0.010, side < 0, outward=(side, 0, 0))
    for word, side in SIDES:
        path, bend = flipped(ANTENNA, side), ANTENNA_BEND
        lean = side * 18
        base = model.bone(f"antenna_{word}", "body", place(*path[0]))
        tip = model.bone(f"antenna_{word}_tip", f"antenna_{word}", place(*path[bend]))
        done = add_thread(base, "antenna", path[:bend + 1], (0.0135, 0.0125, 0.0115), lean, side < 0)
        add_thread(tip, "antenna", path[bend:], (0.0115, 0.0110, 0.0105, 0.0095, 0.0080), lean, side < 0, start=done)
        base_far, tip_far = model.far[f"antenna_{word}"], model.far[f"antenna_{word}_tip"] = Mesh(), Mesh()
        add_thread(base_far, "antenna", [path[0], path[bend]], (0.015, 0.015), lean, True, far=True)
        add_thread(tip_far, "antenna", [path[bend], path[4], path[6]], (0.015, 0.014, 0.013), lean, True, start=done, far=True)
        small = model.bone(f"antennules_{word}", "body", place(*flipped(ANTENNULES[0], side)[0]))
        small_far = model.far[f"antennules_{word}"] = Mesh()
        for i, points in enumerate(ANTENNULES):
            points = flipped(points, side)
            add_thread(small, f"antennule_{i}", points, (0.0100, 0.0095, 0.0080) if i < 2 else (0.0105, 0.0090), lean, side < 0)
            if i < 2:
                add_thread(small_far, f"antennule_{i}", [points[0], points[-1]], (0.015, 0.012), lean, True, far=True)
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side))
    for number, (parent, s, y) in PLEOPODS.items():
        mesh = model.bone(f"pleopods_{number}", parent, place(0, y, s))
        for _, side in SIDES:
            add_leaf(mesh, "pleopod", (side * 0.026, y, s), (side * 0.10, -1.0, 0.55), (side * 0.8, 0, 1.0), 0.082, -0.018, 0.020, side < 0 or number > 1, outward=(side, 0, 0))
        far = model.far[f"pleopods_{number}"] = Mesh()
        add_leaf(far, "pleopod", (0, y, s), (0, -1.0, 0.55), (0, 0, 1.0), 0.082, -0.018, 0.020, True, outward=(1, 0, 0))
    return model


# ---------------------------------------------------------------------------------------------
# Painting. Positions on the body are (s, q): q runs from the middle of the back (0) to the lower edge (1).

LINE, DOT, GLASS = (92, 42, 30), (240, 226, 158), (206, 195, 158)
TEXEL = 1 / DENSITY
#             s at the back, at the flank, at the lower edge; strength, width in texels
STRIPES = [(0.440, 0.438, 0.446, 0.9, 1.1), (0.462, 0.460, 0.470, 0.55, 0.8), (0.486, 0.487, 0.499, 1.0, 1.5), (0.508, 0.508, 0.520, 0.55, 0.8),
           (0.530, 0.530, 0.540, 0.6, 0.8), (0.556, 0.553, 0.560, 1.0, 1.5), (0.583, 0.580, 0.586, 0.6, 0.8), (0.606, 0.603, 0.612, 0.6, 0.9),
           (0.632, 0.628, 0.634, 1.0, 1.5), (0.660, 0.656, 0.664, 0.6, 0.9), (0.692, 0.688, 0.692, 1.0, 1.4)]
#               lines of the carapace, (s, q) from front to back
CARAPACE = [([(0.200, 0.30), (0.250, 0.26), (0.300, 0.20), (0.345, 0.10)], 1.0), ([(0.215, 0.42), (0.265, 0.40), (0.315, 0.34), (0.350, 0.24), (0.385, 0.20)], 1.0),
            ([(0.215, 0.60), (0.262, 0.56), (0.300, 0.62), (0.330, 0.74), (0.352, 0.90)], 1.0), ([(0.318, 0.48), (0.350, 0.58), (0.375, 0.74), (0.385, 0.90)], 1.0),
            ([(0.355, 0.36), (0.382, 0.48), (0.402, 0.66), (0.406, 0.88)], 1.0), ([(0.368, 0.02), (0.392, 0.12), (0.400, 0.28), (0.412, 0.42)], 0.9),
            ([(0.225, 0.78), (0.262, 0.80), (0.292, 0.94)], 0.8), ([(0.115, 0.40), (0.150, 0.46), (0.195, 0.46)], 0.8), ([(0.105, 0.75), (0.150, 0.80), (0.195, 0.72)], 0.6)]
GIRTH = 0.21


def paint_body(attrs):
    s, q = attrs[..., 0], attrs[..., 1]
    cloud = noise(s * 34, q * 7, 3)
    colour = ramp(q + 0.10 * (cloud - 0.5), [0.0, 0.22, 0.55, 1.0], [(174, 160, 120), (194, 181, 141), GLASS, (230, 224, 200)])
    # what shines through: stomach and liver behind the head, and the gut along the back of the tail
    inside = step(0.060, 0.018, np.hypot((s - 0.292) * 0.75, (q - 0.34) * GIRTH))
    colour = mix(colour, (104, 94, 66), 0.72 * inside * (0.75 + 0.5 * (cloud - 0.5)))
    colour = mix(colour, (150, 132, 96), 0.35 * step(0.075, 0.03, np.hypot((s - 0.335) * 0.7, (q - 0.50) * GIRTH)))
    colour = mix(colour, (136, 116, 82), 0.40 * (s > 0.41) * step(0.10, 0.03, np.abs(q - 0.10)))
    colour = mix(colour, (178, 166, 134), 0.5 * step(0.26, 0.18, s))
    # a soft shadow where each ring of the tail slips under the one before
    for at in (0.425, 0.488, 0.558, 0.634, 0.694, 0.812):
        colour = mix(colour, (150, 134, 100), 0.38 * step(0.016, 0.0, s - at) * (s >= at))
    # fine dots everywhere, as from close by
    chance = cell_random(np.floor(s * DENSITY), np.floor(q * GIRTH * DENSITY), 21)
    colour = mix(colour, (128, 92, 66), 0.26 * (chance > 0.86))
    # lines
    wobble = 0.0050 * (noise(q * 9, s * 14, 7) - 0.5)
    for back, flank, edge, strength, width in STRIPES:
        at = np.interp(q, (0, 0.55, 1), (back, flank, edge)) + wobble
        broken = 1.0 if width > 1 else step(0.30, 0.42, noise(q * 6, np.full_like(q, back * 90), 9))
        fade = np.interp(q, (0, 0.85, 1), (1, 1, 0.75))
        colour = mix(colour, LINE, strength * broken * fade * step(width * 0.5 + 0.55, width * 0.5 - 0.15, np.abs(s - at) * DENSITY))
    for points, strength in CARAPACE:
        away, _ = polyline_distance(s + wobble, q * GIRTH, [(a, b * GIRTH) for a, b in points])
        colour = mix(colour, LINE, strength * step(1.15, 0.45, away * DENSITY))
    # the last ring has a few lengthwise strokes and a yellow mark at the joint of the fan
    for level in (0.10, 0.55):
        colour = mix(colour, LINE, 0.65 * (s > 0.715) * (s < 0.80) * step(1.0, 0.4, np.abs(q - level) * 0.10 * DENSITY))
    colour = mix(colour, (222, 158, 52), 0.85 * (s > 0.803) * (q < 0.55))
    # pale yellow dots beside the strong lines
    for i, (back, flank, edge, _, width) in enumerate(STRIPES):
        if width > 1:
            for level in (0.30, 0.62, 0.90):
                at = np.interp(level, (0, 0.55, 1), (back, flank, edge)) + 0.0085
                colour = mix(colour, DOT, 0.9 * (np.hypot(s - at, (q - level) * GIRTH) * DENSITY < 0.95))
    for at, level in ((0.262, 0.48), (0.335, 0.52), (0.365, 0.30), (0.395, 0.80), (0.300, 0.80)):
        colour = mix(colour, DOT, 0.9 * (np.hypot(s - at, (q - level) * GIRTH) * DENSITY < 0.95))
    return colour


def paint_belly(attrs):
    x, s = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (206, 199, 172.0)), (182, 170, 138), noise(x * 40, s * 40, 31))
    for at in (0.258, 0.286, 0.316, 0.347, 0.380, 0.448, 0.496, 0.544, 0.598, 0.650):
        colour = mix(colour, (140, 118, 92), 0.55 * step(1.3, 0.5, np.abs(s - at) * DENSITY))
    return mix(colour, (170, 158, 128), 0.5 * step(0.006, 0.0, x))


TEETH_ABOVE, TEETH_BELOW = (0.258, 0.236, 0.213, 0.190, 0.166, 0.142, 0.022), (0.152, 0.126, 0.100, 0.075)


def saw(s, teeth, length=0.017):
    """Height 0 to 1 of teeth that lean forwards: steep in front, sloping behind."""
    height = np.zeros_like(s)
    for at in teeth:
        height = np.maximum(height, np.where((s >= at) & (s < at + length), 1 - (s - at) / length, 0))
    return height


def paint_rostrum(attrs):
    s, y = attrs[..., 0], attrs[..., 1]
    over = y - rostrum_y(s)
    top = np.interp(s, (0, 0.02, 0.08, 0.20, 0.28), (0.002, 0.005, 0.0080, 0.0080, 0.003))
    low = np.interp(s, (0, 0.02, 0.09, 0.16, 0.28), (0.003, 0.0055, 0.0115, 0.0125, 0.010))
    shape = (over < top + 0.0095 * saw(s, TEETH_ABOVE)) & (over > -low - 0.0075 * saw(s, TEETH_BELOW)) & (s >= 0)
    colour = mix(np.full((*s.shape, 3), (238, 226, 188.0)), (222, 206, 164), step(-0.012, 0.004, over))
    colour = mix(colour, (150, 92, 62), 0.7 * step(1.1, 0.5, np.abs(over + 0.0005) * DENSITY))
    colour = mix(colour, (116, 58, 40), 0.85 * (over > top))
    colour = mix(colour, (134, 58, 38), 0.5 * step(0.035, 0.0, s))
    return colour, shape


def leaf(p, q, length, half, blunt=2.6, foot=0.35):
    """Inside a leaf with a rounded end."""
    share = np.clip(p / length, 0, 1)
    return np.abs(q) < half * np.minimum(1, foot + 3.2 * share) * (1 - share ** (blunt * 2)) ** (1 / blunt)


def paint_scale(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    shape = leaf(p, q - 0.005, 0.164, 0.019, 1.9, 0.45)
    colour = mix(np.full((*p.shape, 3), (212, 204, 172.0)), (188, 176, 140), step(0.05, 0.0, p))
    for at, strength in ((0.018, 0.85), (0.004, 0.55), (-0.009, 0.4)):
        colour = mix(colour, LINE, strength * step(1.0, 0.4, np.abs(q - at * (1 - 0.25 * (p / 0.163) ** 2)) * DENSITY) * (p < 0.150))
    return colour, shape


def paint_uropod(attrs, outer):
    p, q = attrs[..., 0], attrs[..., 1]
    half = 0.0195 if outer else 0.0175
    shape = leaf(p, q, 0.188 if outer else 0.176, half, 2.0, 0.40)
    colour = mix(np.full((*p.shape, 3), (208, 198, 162.0)), (186, 172, 132), step(0.06, 0.0, p))
    for at in (-0.55, 0.05, 0.62):
        colour = mix(colour, LINE, (0.8 if at < 0.5 else 0.6) * step(1.0, 0.4, np.abs(q - at * half * np.minimum(1, 0.4 + p * 12)) * DENSITY) * (p > 0.02) * (p < 0.150))
    colour = mix(colour, (138, 66, 44), 0.72 * step(0.146, 0.158, p + 0.012 * (np.abs(q) / half)))
    colour = mix(colour, (242, 232, 190), 0.9 * (np.hypot(p - 0.146, q - 0.2 * half) * DENSITY < 1.5))
    colour = mix(colour, (222, 158, 52), 0.8 * (p < 0.020))
    return colour, shape


def paint_pleopod(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    stem = (p < 0.034) & (np.abs(q) < 0.0085)
    outer = np.abs(q - 0.0065) < 0.0098 * np.sqrt(np.clip(1 - ((p - 0.053) / 0.0285) ** 2, 0, 1))
    inner = np.abs(q + 0.0085) < 0.0062 * np.sqrt(np.clip(1 - ((p - 0.047) / 0.0230) ** 2, 0, 1))
    blades = outer | inner
    colour = mix(np.full((*p.shape, 3), (224, 218, 194.0)), (176, 160, 126), 0.8 * step(1.0, 0.4, np.abs(q - 0.0065) * DENSITY) + 0.6 * step(1.0, 0.4, np.abs(q + 0.0035) * DENSITY))
    colour = mix(colour, (110, 58, 42), 0.75 * step(1.6, 0.7, np.abs(p - 0.012) * DENSITY))
    colour = mix(colour, (232, 176, 70), 0.85 * step(1.4, 0.6, np.abs(p - 0.026) * DENSITY))
    return colour, stem | blades


def paint_maxilliped(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    bow = 0.004 * np.sin(np.pi * p / 0.13)
    shape = (np.abs(q - bow) < np.interp(p, (0, 0.10, 0.13), (0.0062, 0.0056, 0.0026)))
    shape |= (np.floor(p * DENSITY) % 3 == 0) & (np.abs(q - bow) < 0.0095) & (p > 0.05) & (p < 0.118)  # its hairs
    colour = mix(np.full((*p.shape, 3), (200, 188, 156.0)), (122, 66, 46), 0.7 * step(1.0, 0.4, np.abs(q - bow) * DENSITY))
    return mix(colour, (226, 160, 62), 0.7 * step(2.0, 1.0, np.abs(p - 0.055) * DENSITY)), shape


def paint_ridge(attrs):
    x = attrs[..., 1]
    return mix(np.full((*x.shape, 3), (196, 182, 142.0)), (112, 58, 40), 0.75 * step(0.0045, 0.002, np.abs(x - 0.008)))


def paint_telson(attrs):
    s, x = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*s.shape, 3), (204, 192, 154.0)), LINE, 0.8 * step(1.0, 0.4, np.abs(x - 0.0075) * 1.4 * DENSITY) * (s > 0.83))
    colour = mix(colour, (222, 158, 52), 0.8 * (s < 0.815))
    return mix(colour, (134, 56, 36), 0.7 * step(0.925, 0.94, s))


BLUE, DARK, ORANGE, YELLOW = (146, 166, 184), (74, 30, 28), (232, 142, 40), (240, 196, 84)


def paint_leg(attrs, bands, end):
    """Bluish glass; at the joints a band of orange or yellow between dark ones."""
    p, q = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*p.shape, 3), np.array(BLUE, float)), (186, 194, 190), 0.6 * q)
    colour = mix(colour, (104, 122, 150), 0.45 * step(0.35, 0.7, noise(p * 60, q * 2, 41)))
    for at, tone, texels in bands:
        colour = mix(colour, DARK, 0.92 * (np.abs(p - at) * DENSITY < texels / 2 + 1.8))
    for at, tone, texels in bands:
        colour = mix(colour, tone, 0.95 * (np.abs(p - at) * DENSITY < texels / 2))
    if end:
        colour = mix(colour, DARK, 0.85 * (p > end - 0.022))
        colour = mix(colour, YELLOW, 0.9 * (p > end - 0.009))
    return colour


def length_of(number, piece):
    hip, knee, foot = (np.array(p) for p in LEGS[number])
    return np.linalg.norm(knee - hip if piece == 0 else foot - knee) + 0.004


def paint_thread(attrs, dark, light, tip):
    """Ringed; darker and redder at the root."""
    p, q = attrs[..., 0], attrs[..., 1]
    colour = ramp(p, (0, 0.12, 0.45, tip), [(112, 46, 32), dark, light, light])
    return colour * np.where(np.floor(p * DENSITY / 2) % 2 == 0, 1.06, 0.92)[..., None]


SOLID = {"body": paint_body, "belly": paint_belly, "ridge": paint_ridge, "telson": paint_telson,
         "leg_upper": lambda m: paint_leg(m, ((0.050, ORANGE, 2), (0.140, ORANGE, 3)), 0), "leg_lower": lambda m: paint_leg(m, ((0.0, ORANGE, 3), (0.078, YELLOW, 3), (0.150, ORANGE, 3)), length_of(5, 1)),
         "claw_upper": lambda m: paint_leg(m, ((0.045, ORANGE, 2), (0.112, ORANGE, 3)), 0),
         "claw_lower": lambda m: paint_leg(m, ((0.0, ORANGE, 3), (0.080, YELLOW, 3), (0.158, ORANGE, 4)), length_of(2, 1) + 0.038),
         "antenna": lambda m: paint_thread(m, (146, 82, 46), (172, 124, 74), 1.2), "antennule_0": lambda m: paint_thread(m, (138, 58, 40), (166, 96, 62), 0.4),
         "antennule_1": lambda m: paint_thread(m, (138, 58, 40), (166, 96, 62), 0.4), "antennule_2": lambda m: paint_thread(m, (128, 54, 38), (150, 80, 54), 0.2)}
CUT = {"rostrum": paint_rostrum, "scale": paint_scale, "uropod_0": lambda m: paint_uropod(m, False), "uropod_1": lambda m: paint_uropod(m, True),
       "pleopod": paint_pleopod, "maxilliped": paint_maxilliped}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = EYE_CORNER
    rows = ramp(np.arange(14), (0, 3, 6, 9, 14), [(104, 84, 62), (58, 46, 46), (36, 32, 42), (30, 28, 38), (40, 36, 48)])
    colour[y - 1:y + 15, x - 1:x + 7] = rows[[0, *range(14), 13]][:, None]
    colour[y + 6, x + 2:x + 4] = (104, 100, 116)  # a glint, so that the eye does not look like a hole
    alpha[y - 1:y + 15, x - 1:x + 7] = True
    x, y = STALK_CORNER
    colour[y - 1:y + 6, x - 1:x + 6] = np.array([(190, 174, 132), (190, 174, 132), (150, 96, 66), (112, 58, 42), (176, 156, 116), (150, 128, 96), (150, 128, 96)])[:, None]
    alpha[y - 1:y + 6, x - 1:x + 6] = True
    for island, painter in (SOLID | CUT).items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part, shape = np.zeros_like(colour), mask.copy()
        if island in CUT:
            part[mask], shape[mask] = painter(attrs[mask])
            fresh = shape
        else:
            part[mask] = painter(attrs[mask])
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


STRIDE_TIME, ON_GROUND = 0.32, 0.60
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
        pose.shift = np.array([0, 0.040 + 0.012 * sine(phase, 1), 0.004 * sine(phase, 1, 90)])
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
            pose.feet[2, side] = (side * (0.012 * down - 0.055 * to_mouth), 0.012 - 0.030 * down * (1 - 0.0) + abs(pluck) + 0.070 * to_mouth, -0.020 * down + 0.030 * to_mouth)
            other = 0.5 + 0.5 * sine(phase, 5, 90 + 180 * (side > 0))
            pose.legs[1, side] = (0.10, -0.62 - 0.14 * other, -1.0), (0.10, -0.61 - 0.14 * other, -1.0)
            pose.antennae[side] = feel(side, 6 * sine(phase, 1, 70 * side), 5 * sine(phase, 1, 20 + 80 * side), 7 * sine(phase, 1, 60 + 70 * side), 6 * sine(phase, 2, 90 * side))
            pose.antennules[side] = bend(5 * sine(phase, 3, 80 * side))
        lift = bump(phase, 0.40, 0.50)
        pose.feet[4, 1] = (0.01 * lift, 0.035 * lift, 0)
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
                centre = {3: 0.010, 4: 0.0, 5: -0.015}[number]
                pose.feet[number, side] = (side * 0.012, 0.040 * lift, along * STRIDE / 2 + centre)
            pose.feet[2, side] = (0, 0.014 + 0.010 * sine(phase, 1, 90 * side), -0.010 + 0.018 * sine(phase, 1, 90 * side + 60))
            pose.legs[1, side] = (0.10, -0.52 + 0.05 * sine(phase, 1, 90 * side), -1.0), (0.10, -0.51 + 0.05 * sine(phase, 1, 90 * side), -1.0)
            pose.antennae[side] = feel(side, 3 + 2 * sine(phase, 1, 90 * side), 2 * sine(phase, 1), 4 + 2 * sine(phase, 1, 60 + 90 * side), 2 * sine(phase, 1, 60))
            pose.antennules[side] = bend(2.5 * sine(phase, 1, 90 * side))
        pose.pleopods = [-14 + 3 * sine(phase, 1, 50 * n) for n in range(5)]
        return pose
    clips["crawl"] = make_clip(STRIDE_TIME, 32, crawl)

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
    clips["flop"] = make_clip(2.4, 72, flop, ((0, 0, -90), (0.200, 0.078, 0)))
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    prawn = build()
    print(f"{len(prawn.faces())} faces, {prawn.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", prawn.json(bounds=(0.3, 0.2, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(prawn) if args.layout else paint(prawn)))
    check_layout(prawn)
