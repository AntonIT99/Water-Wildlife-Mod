"""Skunk cleaner shrimp (Lysmata amboinensis): model, texture and animations.

    python tools/species/skunk_cleaner_shrimp.py            writes the three asset files
    python tools/species/skunk_cleaner_shrimp.py --layout   writes a texture that shows the layout instead

5 cm from the tip of the rostrum to the end of the tail fan at real size, 16 units to the block, so 0.8 units.
It stands on the ground, y = 0, high on its last three pairs of legs.

All measures below are shares of this length: x to the side, y up, and s from the tip of the rostrum backwards; `place` turns
them into units of the model. The body is unrolled from the middle of the back, which is a straight line on the texture, so
that the edges of the white stripe follow the rows of texels. The animations say where the feet are; `Leg.solve` finds the joints.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "skunk_cleaner_shrimp"
WIDTH, HEIGHT = 256, 128
SIZE = 0.8
DENSITY = 204           # texels to the length of the animal
SIDES = (("left", -1), ("right", 1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def place(x, y, s):
    return SIZE * np.array([x, y, s - 0.5])


# ---------------------------------------------------------------------------------------------
# Body. Each ring is the right half of a section: middle of the back, shoulder, flank, lower edge.

#            s      top    bottom  half width
HEAD = [(0.098, 0.300, 0.262, 0.016), (0.165, 0.314, 0.222, 0.034), (0.235, 0.327, 0.189, 0.052), (0.335, 0.336, 0.170, 0.064), (0.452, 0.335, 0.170, 0.065)]
TAIL_1 = [(0.450, 0.330, 0.174, 0.061), (0.530, 0.353, 0.172, 0.065), (0.625, 0.355, 0.182, 0.062)]
TAIL_2 = [(0.619, 0.350, 0.189, 0.054), (0.690, 0.330, 0.198, 0.050), (0.750, 0.294, 0.204, 0.034), (0.838, 0.240, 0.188, 0.020)]
PIVOTS = {"body": (0, 0.250, 0.340), "tail_1": (0, 0.286, 0.452), "tail_2": (0, 0.303, 0.622), "tail_fan": (0, 0.217, 0.826)}
CORNERS = {"body": (4 - 0.098 * DENSITY, 3), "belly": (4 - 0.098 * DENSITY, 67)}


def ring(s, top, bottom, half):
    high = top - bottom
    return [(0, top, s), (0.64 * half, top - 0.14 * high, s), (half, top - 0.64 * high, s), (0.86 * half, bottom, s)]


def lay(points):
    """The ring on the texture: along the body as from the side, around it unrolled. Also how far round each point is, 0 to 1."""
    points = np.array(points)
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))])
    return [(CORNERS["body"][0] + s * DENSITY, CORNERS["body"][1] + a * DENSITY) for (_, _, s), a in zip(points, arc)], arc / arc[-1]


def add_skin(mesh, stations, far=False):
    rings = [ring(*station) for station in stations]
    picked = (0, 2, 3) if far else (0, 1, 2, 3)
    for r0, r1 in zip(rings, rings[1:]):
        (uv0, q0), (uv1, q1) = lay(r0), lay(r1)
        middle = np.mean([place(*r0[0]), place(*r1[0]), place(0, *r0[3][1:]), place(0, *r1[3][1:])], axis=0)
        for k, m in zip(picked, picked[1:]):
            for side in (1, -1):
                mesh.add([place(*p) * (side, 1, 1) for p in (r0[k], r1[k], r1[m], r0[m])], [uv0[k], uv1[k], uv1[m], uv0[m]], inside=middle, island="body",
                         attrs=[(r[i][2], q[i], (uv[i][1] - CORNERS["body"][1]) / DENSITY) for r, q, uv, i in ((r0, q0, uv0, k), (r1, q1, uv1, k), (r1, q1, uv1, m), (r0, q0, uv0, m))],
                         mirrored=far or side < 0)
        (x0, y0, s0), (x1, y1, s1) = r0[3], r1[3]
        flat = [(x0, s0), (x1, s1), (-x1, s1), (-x0, s0)]
        mesh.add([place(x, y, s) for (x, s), y in zip(flat, (y0, y1, y1, y0))], [(CORNERS["belly"][0] + s * DENSITY, CORNERS["belly"][1] + x * DENSITY) for x, s in flat],
                 inside=middle, island="belly", attrs=flat, mirrored=far)


def add_collar(mesh, station, pivot, reach, sink):
    """The front of a tail piece, which stays hidden inside the piece before it until the tail bends."""
    s, top, bottom, half = station
    back = ring(*station)
    middle = (top + bottom) / 2
    front = [(0.74 * x, middle + 0.80 * (y - middle) - sink * (y > middle), s - (reach if y > middle else 0.6 * reach)) for x, y, _ in back]
    uv_back, uv_front = lay(back)[0], [(u - (s - p[2]) * DENSITY, v) for (u, v), p in zip(lay(back)[0], front)]
    for k in (0, 1, 2):
        for side in (1, -1):
            mesh.add([place(*p) * (side, 1, 1) for p in (front[k], back[k], back[k + 1], front[k + 1])], [uv_front[k], uv_back[k], uv_back[k + 1], uv_front[k + 1]],
                     inside=place(*pivot), island="body", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Flat parts. Some are cut out of their sheet by the texture; `SHEETS` says where the picture lies and where it begins.

#               corner      first values shown there
SHEETS = {"rostrum": ((164, 3), (0.0, 0.014)), "ridge": ((164, 14), (0.0, 0.0)), "scale": ((164, 24), (0, 0.026)), "uropod_0": ((208, 3), (0, 0.022)),
          "uropod_1": ((208, 15), (0, 0.022)), "telson": ((208, 27), (0, 0.0)), "pleopod": ((208, 37), (0, 0.022))}


def spot(name, p, q):
    (x, y), (p0, q0) = SHEETS[name]
    return x + (p - p0) * DENSITY, y + (q0 - q) * DENSITY


def ridge_y(s):
    """The upper edge of the rostrum: nearly straight, its tip bent up a little."""
    return np.interp(s, (0.0, 0.05, 0.10, 0.19), (0.293, 0.296, 0.304, 0.321))


def add_rostrum(mesh, far=False):
    """A narrow roof, which carries the white stripe to the tip, and below and above it a blade with the teeth."""
    for side in (1, -1):
        rows = [(0.0, 0.0, 0.0), (0.19, 0.0, 0.0), (0.19, 0.027, 0.010), (0.0, 0.005, 0.004)]
        mesh.add([place(side * x, ridge_y(s) - drop, s) for s, x, drop in rows], [spot("ridge", s, -np.hypot(x, drop)) for s, x, drop in rows], outward=(side * 0.4, 1, 0), island="ridge",
                 attrs=[(s, np.hypot(x, drop)) for s, x, drop in rows], mirrored=far or side < 0)
    for a, b in ((0.0, 0.10), (0.10, 0.18)) if not far else ():
        corners = [(a, 0.012), (b, 0.012), (b, -0.026), (a, -0.026)]
        mesh.add([place(0, ridge_y(s) + over, s) for s, over in corners], [spot("rostrum", s, over) for s, over in corners], outward=(1, 0, 0), island="rostrum", attrs=corners)


def add_leaf(mesh, name, foot, along, across, length, low, high, mirrored, far=False, outward=(0, 1, 0)):
    """A sheet of a leaf's shape: from `foot`, `length` long, from `low` to `high` across."""
    foot, along, across = np.array(foot), unit(along), np.array(across, float)
    across = unit(across - along * np.dot(across, along))
    corners = [(0, low), (length, low), (length, high), (0, high)]
    mesh.add([SIZE * (foot - (0, 0, 0.5) + p * along + q * across) for p, q in corners], [spot(name, p, q) for p, q in corners], outward=outward,
             island=name, attrs=corners, mirrored=mirrored or far)


# Threads: strips with a fixed number of rows on the texture, so that they never get thinner than a texel.
THREADS = {"antenna": (2, 106, 2), "antennule": (2, 113, 2)}  # corner, rows
GLANCES = [(np.cos(np.radians(p)) * np.sin(np.radians(y)), np.sin(np.radians(p)), np.cos(np.radians(p)) * np.cos(np.radians(y))) for p in (0, 20, 45, 75) for y in range(0, 360, 15)]


def steady_edge(points):
    """How far a thread's strip is turned about its own line, so that it is seen on edge from as few sides as possible."""
    def shown(lean):
        total = 0.0
        for a, b in zip(points, points[1:]):
            along = unit(b - a)
            normal = np.cross(along, about(along, lean) @ unit(np.array([0, 1.0, 0]) - along * along[1]))
            for glance in GLANCES:
                across = np.sqrt(max(1 - np.dot(along, glance) ** 2, 0.04))
                total += np.linalg.norm(b - a) * min(abs(np.dot(normal, glance)) / across, 0.45)
        return round(total, 6)
    return max(range(0, 180, 3), key=shown)


def add_thread(mesh, name, points, widths, lean, mirrored, start=0.0, far=False):
    """A strip along points, turned about its line by `lean` degrees."""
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


# The antennae stand up and out in a wide V, the two threads of each antennule between and below them.
ANTENNA = [(0.034, 0.240, 0.165), (0.080, 0.280, 0.075), (0.210, 0.430, -0.050), (0.390, 0.600, -0.160), (0.580, 0.710, -0.220), (0.770, 0.755, -0.200)]
ANTENNA_BEND = 1
PEDUNCLE = [(0.013, 0.262, 0.125), (0.027, 0.277, -0.032)]
ANTENNULES = [[(0.027, 0.281, -0.026), (0.055, 0.400, -0.150), (0.100, 0.540, -0.260), (0.170, 0.670, -0.330)],
              [(0.029, 0.275, -0.026), (0.110, 0.315, -0.150), (0.240, 0.350, -0.260), (0.400, 0.365, -0.330)]]


def flipped(points, side):
    return [(side * x, y, s) for x, y, s in points]


EYE_ROOT, EYE = np.array([0.018, 0.284, 0.172]), np.array([0.049, 0.298, 0.160])
EYE_CORNER = (240, 38)


def add_eye(mesh, side, far=False):
    """A dark ball that tapers into its short stalk."""
    axis = unit(EYE - EYE_ROOT)
    a = unit(np.cross(axis, (0, 1, 0)))
    b = np.cross(a, axis)
    count = 6 if not far else 4
    turns = np.radians(np.arange(count) * 360 / count + 180 / count)

    def circle(along, radius):
        return [place(*((EYE + along * axis + radius * (np.cos(t) * a + np.sin(t) * b)) * (side, 1, 1))) for t in turns]
    middle = place(*(EYE * (side, 1, 1)))
    rings = [circle(-0.022, 0.012), circle(0.002, 0.0235), circle(0.016, 0.0125)] if not far else [circle(-0.012, 0.018), circle(0.010, 0.022)]
    x, y = EYE_CORNER
    rows = (0, 6, 9) if not far else (3, 9)
    for (r0, v0), (r1, v1) in zip(zip(rings, rows), zip(rings[1:], rows[1:])):
        for i in range(count):
            j = (i + 1) % count
            if far and i in (0, 2):
                continue
            mesh.add([r0[i], r0[j], r1[j], r1[i]], [(x, y + v0), (x + 6, y + v0), (x + 6, y + v1), (x, y + v1)], inside=middle, island="eye", mirrored=True)
    for i in (0, 3) if not far else (0,):
        mesh.add([rings[-1][(i + k) % count] for k in range(4)], [(x, y + 9), (x + 6, y + 9), (x + 6, y + 14), (x, y + 14)], outward=axis * (side, 1, 1), island="eye", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Legs. A piece is a roof of two narrow sheets, visible from every side.

#        hip                    knee                   foot
LEGS = {1: ((0.022, 0.190, 0.252), (0.050, 0.150, 0.170), (0.036, 0.092, 0.085)),
        2: ((0.030, 0.186, 0.285), (0.105, 0.222, 0.180), (0.118, 0.075, 0.045)),
        3: ((0.036, 0.184, 0.316), (0.150, 0.246, 0.232), (0.245, 0.000, 0.130)),
        4: ((0.036, 0.182, 0.350), (0.172, 0.250, 0.352), (0.285, 0.000, 0.345)),
        5: ((0.034, 0.182, 0.388), (0.148, 0.252, 0.492), (0.240, 0.000, 0.595))}
WALKING = (3, 4, 5)
#                          corner      thickness at both ends
PIECES = {"leg_upper": ((4, 84), 0.0125, 0.0105), "leg_lower": ((50, 84), 0.0110, 0.0065), "claw_upper": ((122, 84), 0.0110, 0.0100), "claw_lower": ((164, 84), 0.0100, 0.0095),
          "first_upper": ((4, 93), 0.0115, 0.0110), "first_lower": ((50, 93), 0.0110, 0.0085), "maxilliped": ((122, 93), 0.0125, 0.0080), "peduncle": ((164, 93), 0.0200, 0.0140)}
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
        tilted = unit(over + 0.5 * side) if name.endswith("upper") or name == "maxilliped" else unit(side + 0.2 * over)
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
    kind = "leg" if leg.number in WALKING else "claw" if leg.number == 2 else "first"
    up = np.array([0, 1.0, 0])
    hip, knee, foot = leg.points
    single = leg.number == 1     # the first pair is small and moves as one piece
    first = leg.side > 0 and leg.number in (1, 2, 5)
    upper = model.bone(leg.name, "body", leg.hip)
    lower = upper if single else model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    outer = unit(np.array([leg.side * 0.9, 0.45, 0.0]))
    far_upper = model.far[leg.name] = Mesh()
    far_lower = far_upper if single else model.far.setdefault(f"{leg.name}_lower", Mesh())
    for mesh, name, a, b, over in ((upper, f"{kind}_upper", hip, knee, up), (lower, f"{kind}_lower", knee, foot, outer)):
        sizes = PIECES[name][1:]
        reach = a - 0.004 * unit(b - a)
        add_roof(mesh, name, reach, b, over, sizes=sizes, mirrored=not first)
        add_roof(far_upper if mesh is upper else far_lower, name, reach, b, over, sizes=tuple(1.05 * t for t in sizes), far=True)
    if kind == "claw":  # the slim pincers, slightly open
        along = unit(foot - knee)
        for way in (1, -1):
            across = way * unit(np.cross(along, (leg.side, 0, 0)))
            corner = foot - 0.004 * along
            tip = foot + 0.034 * along + 0.007 * across
            points = [corner + 0.0065 * across, tip + 0.001 * across, tip - 0.0035 * across, corner - 0.0005 * across]
            x, y = PIECES["claw_lower"][0]
            at = np.linalg.norm(foot - knee)
            flat = [(at, 0), (at + 0.036, 0), (at + 0.036, 1), (at, 1)]
            lower.add([place(*p) for p in points], [(x + p * DENSITY, y + q * LEG_ROWS) for p, q in flat], outward=(leg.side, 0, 0), island="claw_lower", attrs=flat,
                      mirrored=not first or way < 0)

PLEOPODS = {1: ("tail_1", 0.480, 0.186), 2: ("tail_1", 0.530, 0.184), 3: ("tail_1", 0.582, 0.188), 4: ("tail_2", 0.640, 0.198), 5: ("tail_2", 0.692, 0.206)}


def add_tail_fan(mesh, far=False):
    if not far:
        for side in (1, -1):  # telson: a narrow roof over the blades
            corners = [(0.815, 0.0, 0.247), (0.970, 0.0, 0.196), (0.970, 0.0050, 0.191), (0.815, 0.0160, 0.230)]
            mesh.add([place(side * x, y, s) for s, x, y in corners], [spot("telson", s - 0.815, -x * 1.4) for s, x, y in corners], outward=(side * 0.5, 1, 0), island="telson",
                     attrs=[(s, x) for s, x, _ in corners], mirrored=side < 0)
    for side in (1, -1):
        for number, (turn, drop) in enumerate(((0.125, 0.000), (0.36, -0.006))):
            if far and number == 0:
                continue
            along = (side * turn, -0.26, 1.0)
            add_leaf(mesh, f"uropod_{number}", (side * 0.008, 0.222 + drop, 0.818), along, (side * 1.0, -0.42, 0), 0.186, -0.021, 0.021, side < 0, far)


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
    s = HEAD[0][0]
    snout = ring(*HEAD[0])
    corners = [snout[1], snout[3], (-snout[3][0], *snout[3][1:]), (-snout[1][0], *snout[1][1:])]
    body.add([place(*p) for p in corners], [(CORNERS["body"][0] + (s + 0.002 + 0.02 * (i in (1, 2))) * DENSITY, CORNERS["body"][1] + (0.030 + 0.01 * (i > 1)) * DENSITY) for i in range(4)],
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
            if not far:
                add_leaf(mesh, "scale", (side * 0.028, 0.247, 0.190), (side * 0.13, 0.08, -1.0), (side * 1.0, -0.62, 0), 0.175, -0.015, 0.025, side < 0)
            add_eye(mesh, side, far)
            root, tip = (np.array(p) * (side, 1, 1) for p in ((0.014, 0.196, 0.228), (0.034, 0.128, 0.052)))
            add_roof(mesh, "maxilliped", root, tip, np.array([side * 0.8, 0.6, 0.0]), mirrored=side < 0, far=far)
    for word, side in SIDES:
        path, bend = flipped(ANTENNA, side), ANTENNA_BEND
        lean = side * steady_edge(np.array(ANTENNA))
        base = model.bone(f"antenna_{word}", "body", place(*path[0]))
        tip = model.bone(f"antenna_{word}_tip", f"antenna_{word}", place(*path[bend]))
        done = add_thread(base, "antenna", path[:bend + 1], (0.0165, 0.0140), lean, side < 0)
        add_thread(tip, "antenna", path[bend:], (0.0140, 0.0130, 0.0120, 0.0110, 0.0095), lean, side < 0, start=done)
        base_far, tip_far = model.far[f"antenna_{word}"], model.far[f"antenna_{word}_tip"] = Mesh(), Mesh()
        add_thread(base_far, "antenna", [path[0], path[bend]], (0.022, 0.021), lean, True, far=True)
        add_thread(tip_far, "antenna", [path[bend], path[3], path[5]], (0.021, 0.020, 0.018), lean, True, start=done, far=True)
        root, end = (np.array(p) for p in flipped(PEDUNCLE, side))
        small = model.bone(f"antennules_{word}", "body", place(*root))
        small_far = model.far[f"antennules_{word}"] = Mesh()
        add_roof(small, "peduncle", root, end, np.array([0, 1.0, 0]), mirrored=side < 0)
        add_roof(small_far, "peduncle", root, end, np.array([0, 1.0, 0]), far=True)
        for number, points in enumerate(ANTENNULES):
            lean = side * steady_edge(np.array(points))
            points = flipped(points, side)
            add_thread(small, "antennule", points, (0.0120, 0.0115, 0.0105, 0.0090), lean, side < 0 or number == 1)
            add_thread(small_far, "antennule", [points[0], points[2], points[3]], (0.019, 0.018, 0.016), lean, True, far=True)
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
# Painting. Positions on the body are (s, q, a): q runs from the middle of the back (0) to the lower edge (1), a is the same way as a length.

RED, DEEP, WHITE = (206, 24, 32), (150, 12, 26), (250, 247, 240)
AMBER, YELLOW, PALE, OCHRE = (250, 168, 46), (255, 204, 84), (255, 226, 140), (214, 128, 34)
JOINTS = (0.452, 0.512, 0.566, 0.622, 0.690, 0.748)


def paint_body(attrs):
    s, q, a = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    cloud = noise(s * 30, q * 6, 3)
    # flanks: amber and slightly see-through, the abdomen more yellow and paler
    flank = ramp(s, (0.10, 0.30, 0.46, 0.60, 0.78), [(255, 166, 56), (255, 178, 58), (255, 190, 64), YELLOW, (255, 184, 66)])
    colour = mix(flank, PALE, 0.75 * step(0.50, 0.85, q))
    colour = mix(colour, (232, 150, 40), 0.40 * step(0.55, 0.85, cloud))
    # the gills shine through as a few soft bows above the legs
    gills = (s > 0.265) * (s < 0.435) * step(0.52, 0.62, q) * step(0.98, 0.88, q)
    colour = mix(colour, OCHRE, 0.40 * gills * step(0.35, 0.8, np.sin(2 * np.pi * (s + 0.05 * (q - 0.7) ** 2 + 0.03 * q) / 0.030)))
    # a soft shadow behind each ring of the tail
    for at in JOINTS:
        lag = at + 0.012 * np.sin(np.pi * np.clip(q, 0, 1))
        colour = mix(colour, OCHRE, 0.45 * step(0.013, 0.0, s - lag) * (s >= lag))
    # the scarlet band along either side of the back; the last ring of the tail is red all round
    reach = np.interp(s, (0.098, 0.165, 0.24, 0.34, 0.45, 0.60, 0.69, 0.745, 0.785), (0.92, 0.56, 0.47, 0.46, 0.46, 0.45, 0.50, 0.66, 1.10))
    edge = reach + 0.035 * (noise(s * 42, np.zeros_like(s), 5) - 0.5)
    band = q < edge
    red = mix(np.full((*s.shape, 3), np.array(RED, float)), DEEP, 0.55 * step(0.16, 0.0, edge - q) + 0.18 * cloud)
    for at in JOINTS:
        lag = at + 0.012 * np.sin(np.pi * np.clip(q, 0, 1))
        red = mix(red, DEEP, 0.60 * step(0.011, 0.0, s - lag) * (s >= lag))
    colour = mix(colour, (238, 110, 36), 0.65 * step(0.07, 0.0, q - edge) * (q >= edge))
    colour = np.where(band[..., None], red, colour)
    # the white stripe, whole texels wide, with a dark seam; it ends in a crossbar before the tail fan
    row = np.floor(a * DENSITY + 1e-6)
    wide = np.where(s < 0.19, 2, np.where(s < 0.692, 3, 2))
    colour = mix(colour, DEEP, 0.45 * (row == wide))
    bar = (s > 0.806) & (s < 0.826) & (q < 0.62)
    colour = np.where(((row < wide) & (s < 0.826) | bar)[..., None], np.array(WHITE, float), colour)
    for at in JOINTS:  # thin breaks at the joints
        colour = mix(colour, (232, 176, 170), 0.55 * (row < wide) * (np.abs(s - at - 0.002) * DENSITY < 0.6))
    # white behind and below the eye
    colour = mix(colour, (246, 226, 196), 0.85 * (np.hypot((s - 0.182) * 1.0, (q - 0.60) * 0.12) < 0.0085))
    return colour


def paint_belly(attrs):
    x, s = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), np.array(PALE, float)), AMBER, 0.3 + 0.4 * noise(x * 40, s * 40, 31))
    for at in (0.252, 0.285, 0.316, 0.350, 0.388, *JOINTS):
        colour = mix(colour, OCHRE, 0.5 * step(1.4, 0.5, np.abs(s - at) * DENSITY))
    return mix(colour, RED, step(0.765, 0.790, s))


def paint_ridge(attrs):
    s, away = attrs[..., 0], attrs[..., 1]
    row = np.floor(away * DENSITY + 1e-6)
    colour = mix(np.full((*s.shape, 3), np.array(RED, float)), DEEP, 0.6 * (row == 2))
    return np.where((row < 2)[..., None], np.array(WHITE, float), colour)


TEETH_ABOVE, TEETH_BELOW = (0.150, 0.122, 0.096, 0.070, 0.044), (0.064, 0.038)


def paint_rostrum(attrs):
    s, over = attrs[..., 0], attrs[..., 1]
    saw = np.zeros_like(s)
    for at in TEETH_ABOVE:  # they lean forwards: steep in front, sloping behind
        saw = np.maximum(saw, np.where((s >= at) & (s < at + 0.020), 1 - (s - at) / 0.020, 0))
    under = np.interp(s, (0, 0.03, 0.10, 0.18), (0.005, 0.011, 0.019, 0.026))
    for at in TEETH_BELOW:
        under = under + np.where((s >= at) & (s < at + 0.014), 0.007 * (1 - (s - at) / 0.014), 0)
    shape = (over < 0.0105 * saw) & (over > -under)
    colour = mix(np.full((*s.shape, 3), np.array(RED, float)), DEEP, step(-0.008, -0.020, over))
    return np.where((over > -0.004)[..., None], np.array(WHITE, float), colour), shape


def leaf(p, q, length, half, blunt=2.6, foot=0.35):
    """Inside a leaf with a rounded end."""
    share = np.clip(p / length, 0, 1)
    return np.abs(q) < half * np.minimum(1, foot + 3.2 * share) * (1 - share ** (blunt * 2)) ** (1 / blunt)


def paint_scale(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    shape = leaf(p, q - 0.005, 0.174, 0.019, 1.9, 0.45)
    colour = mix(np.full((*p.shape, 3), (240, 196, 112.0)), AMBER, step(0.10, 0.0, p))
    colour = mix(colour, (252, 240, 214), 0.95 * (q > 0.0145))
    return mix(colour, OCHRE, 0.4 * step(1.0, 0.4, np.abs(q - 0.002) * DENSITY) * (p < 0.13)), shape


def paint_uropod(attrs, outer):
    """Red with a white spot at the root and white towards the end."""
    p, q = attrs[..., 0], attrs[..., 1]
    half = 0.0200 if outer else 0.0175
    length = 0.184 if outer else 0.176
    shape = leaf(p, q, length, half, 2.0, 0.40)
    colour = mix(np.full((*p.shape, 3), np.array(RED, float)), DEEP, 0.7 * step(1.2, 0.4, np.abs(q) * DENSITY) + 0.35 * step(0.05, 0.0, p))
    colour = np.where((np.hypot((p - 0.036) * 0.8, q - 0.003) < 0.0100)[..., None], np.array(WHITE, float), colour)
    tip = p > length - 0.034 + 0.35 * np.abs(q) + (0.0 if outer else 0.012)
    return np.where(tip[..., None], np.array(WHITE, float), colour), shape


def paint_telson(attrs):
    s, x = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*s.shape, 3), np.array(RED, float)), DEEP, 0.5 * step(0.004, 0.010, x))
    return np.where(((s > 0.950) | (s < 0.826))[..., None], np.array(WHITE, float), colour)


def paint_pleopod(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    stem = (p < 0.034) & (np.abs(q) < 0.0085)
    outer = np.abs(q - 0.0065) < 0.0098 * np.sqrt(np.clip(1 - ((p - 0.050) / 0.0285) ** 2, 0, 1))
    inner = np.abs(q + 0.0085) < 0.0062 * np.sqrt(np.clip(1 - ((p - 0.044) / 0.0230) ** 2, 0, 1))
    colour = mix(np.full((*p.shape, 3), (240, 206, 128.0)), AMBER, 0.8 * step(1.0, 0.4, np.abs(q - 0.0065) * DENSITY) + 0.7 * step(0.03, 0.0, p))
    return colour, stem | outer | inner


def paint_leg(attrs, joint=None, white=None):
    """Amber glass, deeper at the joints; `white` is where the white of the first pair begins."""
    p, q = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*p.shape, 3), (232, 156, 50.0)), (240, 188, 92), 0.7 * q)
    colour = mix(colour, (208, 126, 38), 0.5 * step(0.4, 0.75, noise(p * 45, q * 2, 41)))
    for at in joint or ():
        colour = mix(colour, (196, 84, 30), 0.7 * step(2.6, 1.0, np.abs(p - at) * DENSITY))
    if white is not None:
        colour = mix(colour, mix(np.full_like(colour, 250.0), (222, 226, 226), 0.7 * q), step(white, white + 0.012, p))
    return colour


def length_of(number, piece):
    hip, knee, foot = (np.array(p) for p in LEGS[number])
    return np.linalg.norm(knee - hip if piece == 0 else foot - knee) + 0.004


def paint_peduncle(attrs):
    """Red with a white streak along its ridge."""
    p, q = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*p.shape, 3), np.array(RED, float)), DEEP, 0.5 * step(0.5, 0.9, q))
    return np.where((q < 0.34)[..., None], np.array(WHITE, float), colour)


def paint_thread(attrs, red):
    """White, reddish only at the root, with faint rings."""
    p = attrs[..., 0]
    colour = ramp(p, (0, 0.6 * red, red, 1.2), [(168, 26, 30), (196, 74, 54), WHITE, WHITE]) if red else np.full((*p.shape, 3), np.array(WHITE, float))
    return colour * np.where(np.floor(p * DENSITY / 3) % 3 == 0, 0.94, 1.0)[..., None]


SOLID = {"body": paint_body, "belly": paint_belly, "ridge": paint_ridge, "telson": paint_telson, "peduncle": paint_peduncle,
         "leg_upper": lambda m: paint_leg(m, (0.0, length_of(5, 0))), "leg_lower": lambda m: paint_leg(m, (0.0, 0.205, length_of(5, 1))),
         "claw_upper": lambda m: paint_leg(m, (0.0, length_of(2, 0))), "claw_lower": lambda m: paint_leg(m, (0.0, length_of(2, 1) - 0.004)),
         "first_upper": lambda m: paint_leg(m, (0.0,), 0.050), "first_lower": lambda m: paint_leg(m, None, -0.02), "maxilliped": lambda m: paint_leg(m, None, 0.022),
         "antenna": lambda m: paint_thread(m, 0.13), "antennule": lambda m: paint_thread(m, 0)}
CUT = {"rostrum": paint_rostrum, "scale": paint_scale, "uropod_0": lambda m: paint_uropod(m, False), "uropod_1": lambda m: paint_uropod(m, True), "pleopod": paint_pleopod}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = EYE_CORNER
    rows = ramp(np.arange(14), (0, 1, 3, 4, 7, 9, 14), [(236, 206, 164), (226, 190, 150), (120, 104, 100), (74, 66, 72), (48, 42, 52), (28, 24, 32), (24, 20, 28)])
    colour[y - 1:y + 15, x - 1:x + 7] = rows[[0, *range(14), 13]][:, None]
    colour[y + 7, x + 2:x + 4] = (122, 118, 130)  # a glint, so that the eye does not look like a hole
    alpha[y - 1:y + 15, x - 1:x + 7] = True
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
# Animations. A pose is given in the space of the model: how the body is turned, where feet stand or legs point.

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


def feel(out=0.0, up=0.0, tip_out=0.0, tip_up=0.0):
    """How a feeler that points forward is turned, given for the right one: outwards and up, at the root and beyond it."""
    def turn(side, yaw, lift):
        return about((0, -side, 0), yaw) @ bend(lift)
    return lambda side: (turn(side, out, up), turn(side, tip_out, tip_up))


def aimed(points, target):
    """The shortest turn that brings a feeler with these points into a direction, given for the right one."""
    start, end = unit(np.array(points[-1]) - points[0]), unit(target)

    def turn(side):
        a, b = start * (side, 1, 1), end * (side, 1, 1)
        return about(np.cross(a, b), np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1))))
    return turn


STRIDE_TIME, ON_GROUND = 0.40, 0.60
STRIDE = 0.6 * STRIDE_TIME * ON_GROUND      # at 0.6 body lengths per second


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
            pose.antennae[side] = feel(7 * sine(phase, 1, 60 * side), 6 * sine(phase, 1, 40 + 70 * side), 5 * sine(phase, 1, 70 + 60 * side), 5 * sine(phase, 1, 100 + 70 * side))(side)
            pose.antennules[side] = feel(5 * sine(phase, 1, 90 * side), 6 * sine(phase, 2, 70 * side))(side)[0]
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
            pose.feet[2, side] = (side * (0.012 * down - 0.055 * to_mouth), 0.012 - 0.050 * down + abs(pluck) + 0.060 * to_mouth, -0.020 * down + 0.030 * to_mouth)
            other = 0.5 + 0.5 * sine(phase, 5, 90 + 180 * (side > 0))
            pose.legs[1, side] = (0.10, -0.62 - 0.14 * other, -1.0), (0.10, -0.61 - 0.14 * other, -1.0)
            pose.antennae[side] = feel(9 * sine(phase, 1, 70 * side), 8 * sine(phase, 2, 20 + 80 * side), 7 * sine(phase, 1, 60 + 70 * side), 6 * sine(phase, 2, 90 * side))(side)
            pose.antennules[side] = feel(6 * sine(phase, 2, 90 * side), 7 * sine(phase, 3, 80 * side))(side)[0]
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
            pose.antennae[side] = feel(2 + 2.5 * sine(phase, 1, 90 * side), 2 * sine(phase, 1), 2 * sine(phase, 1, 60 + 90 * side), 2 * sine(phase, 1, 60))(side)
            pose.antennules[side] = bend(2.5 * sine(phase, 1, 90 * side))
        pose.pleopods = [-14 + 3 * sine(phase, 1, 50 * n) for n in range(5)]
        return pose
    clips["crawl"] = make_clip(STRIDE_TIME, 32, crawl)

    def swim(strokes, reach, back):
        trail = aimed(ANTENNA, back)     # the antennae stream along the body

        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0, 0.005 * sine(phase, 1), 0])
            pose.turn = bend(1.5 + 1.0 * sine(phase, 1, 60))
            pose.tail = -4 + 1.0 * sine(phase, 1, 60), -7 + 1.5 * sine(phase, 1, 90), 3 + 2 * sine(phase, 1, 120)
            pose.legs = hang(phase, 1.0)
            pose.pleopods = beat(phase, strokes, reach, 2)
            for _, side in SIDES:
                pose.antennae[side] = trail(side), feel(2 * sine(phase, 1, 90 + 40 * side), 3 * sine(phase, 1, 100 + 60 * side))(side)[0]
                pose.antennules[side] = feel(3 * sine(phase, 1, 90 * side), -12 + 3 * sine(phase, 1, 70 * side))(side)[0]
            return pose
        return pose_at
    clips["swim"] = make_clip(1.0, 60, swim(5, 32, (0.50, 0.32, 0.80)))
    clips["dart"] = make_clip(0.6, 48, swim(5, 38, (0.34, 0.20, 0.92)))

    def snap(phase, beats):
        """The abdomen: closes within a third of a beat, opens again in the rest."""
        share = np.interp(phase * beats % 1, (0, 0.36, 1), (0, 1, 0))
        return share ** 2 * (3 - 2 * share)

    forward = aimed(ANTENNA, (0.22, 0.12, -0.97))    # it flees tail first, so everything streams towards the head

    def jet(phase):
        pose = Pose()
        curl = snap(phase, 2)
        late = snap((phase - 0.05) % 1, 2)
        pose.shift = np.array([0, 0.07 * curl, 0.03 * curl])
        pose.turn = bend(-4 + 12 * curl)
        pose.tail = -4 + 46 * curl, -6 + 56 * curl, -4 + 46 * late
        for _, side in SIDES:
            for number in LEGS:
                sway = 0.05 * sine(phase, 2, 60 * number)
                spread = 0.10 + 0.05 * number
                pose.legs[number, side] = (spread, -0.34 + sway, -1.0), (0.05, -0.16 - 0.02 * number + sway, -1.0)
            pose.antennae[side] = forward(side), feel(0, -4 + 6 * late, 0, 0)(side)[0]
            pose.antennules[side] = bend(-22 + 6 * late)
        pose.pleopods = [-38 - 6 * curl] * 5
        return pose
    clips["jet"] = make_clip(0.5, 40, jet, ((0, 180, 0), (0, 0, 0)))

    # out of water the feelers sink to the ground, which lies on the animal's right
    limp = {1: aimed(ANTENNA, (0.0, 0.55, -0.83)), -1: aimed(ANTENNA, (0.12, 0.85, -0.45))}
    limp_small = {1: aimed(ANTENNULES[1], (0.0, 0.25, -0.97)), -1: aimed(ANTENNULES[1], (0.42, 0.10, -0.90))}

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
            pose.antennae[side] = limp[side](side), about((0, 1, 0), 2 * sine(phase, 1, 60 * side))
            pose.antennules[side] = limp_small[side](side)
        pose.pleopods = [-20 + 10 * sine(phase, 3, 60 * n) for n in range(5)]
        return pose
    clips["flop"] = make_clip(2.4, 72, flop, ((0, 0, -90), (0.250, 0.080, 0)))
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    shrimp = build()
    print(f"{len(shrimp.faces())} faces, {shrimp.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", shrimp.json(bounds=(0.2, 0.15, 0.03)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(shrimp) if args.layout else paint(shrimp)))
    check_layout(shrimp)
