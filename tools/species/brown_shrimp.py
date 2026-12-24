"""Brown shrimp (Crangon crangon): model, texture and animations.

    python tools/species/brown_shrimp.py            writes the three asset files
    python tools/species/brown_shrimp.py --layout   writes a texture that shows the layout instead

A female of 5 cm from the front of the antennal scales to the end of the tail fan at real size, 16 units to the block, so 0.8 units.
It stands low on the ground, y = 0, on its last three pairs of legs.

All measures below are shares of this length: x to the side, y up, and s from the front of the head backwards; `place` turns them
into units of the model. They were taken from photos from above and from the side: the body is broad and low, widest at the end of
the carapace, and has no rostrum worth mentioning. The animations say where the feet are; `Leg.solve` finds the joints.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "brown_shrimp"
WIDTH, HEIGHT = 256, 128
SIZE = 0.8
DENSITY = 200           # texels to the length of the animal
SIDES = (("left", -1), ("right", 1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, s):
    return SIZE * np.array([x, y, s - 0.5])


# ---------------------------------------------------------------------------------------------
# Body. Each ring is the right half of a section: middle of the back, shoulder, flank, lower edge.

#            s      top    bottom  half width
HEAD = [(0.050, 0.096, 0.066, 0.021), (0.130, 0.121, 0.050, 0.046), (0.195, 0.136, 0.038, 0.066), (0.290, 0.146, 0.031, 0.0745), (0.376, 0.149, 0.031, 0.0755)]
TAIL_1 = [(0.374, 0.144, 0.035, 0.0715), (0.450, 0.153, 0.034, 0.0735), (0.526, 0.150, 0.036, 0.0675)]
TAIL_2 = [(0.521, 0.145, 0.039, 0.0645), (0.605, 0.129, 0.041, 0.0495), (0.695, 0.099, 0.042, 0.0315), (0.830, 0.068, 0.036, 0.0195)]
PIVOTS = {"body": (0, 0.090, 0.300), "tail_1": (0, 0.105, 0.376), "tail_2": (0, 0.108, 0.523), "tail_fan": (0, 0.054, 0.822)}
FLANK = 0.085   # the height that lies on a level line of the texture
# The two sides have pictures of their own, so that the grains of sand on the back do not repeat as in a mirror.
CORNERS = {"body": (3 - 0.050 * DENSITY, 23), "left": (3 - 0.050 * DENSITY, 62), "belly": (3 - 0.050 * DENSITY, 94)}


def ring(s, top, bottom, half):
    high = top - bottom
    return [(0, top, s), (0.60 * half, top - 0.13 * high, s), (half, top - 0.62 * high, s), (0.76 * half, bottom, s)]


def lay(points, side=1):
    """The ring on the texture: along the body as from the side, around it unrolled. Also how far round each point is, 0 to 1."""
    points = np.array(points)
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))])
    v = FLANK - points[2, 1] + arc - arc[2]
    x, y = CORNERS["body" if side > 0 else "left"]
    return [(x + s * DENSITY, y + a * DENSITY) for (_, _, s), a in zip(points, v)], arc / arc[-1]


def add_skin(mesh, stations, far=False):
    rings = [ring(*station) for station in stations]
    for r0, r1 in zip(rings, rings[1:]):
        middle = np.mean([place(*r0[0]), place(*r1[0]), place(0, *r0[3][1:]), place(0, *r1[3][1:])], axis=0)
        for side in (1, -1):
            (uv0, q0), (uv1, q1) = lay(r0, side), lay(r1, side)
            for k, m in ((0, 1), (1, 2), (2, 3)):
                mesh.add([place(*p) * (side, 1, 1) for p in (r0[k], r1[k], r1[m], r0[m])], [uv0[k], uv1[k], uv1[m], uv0[m]], inside=middle,
                         island="body" if side > 0 else "left", attrs=[(r0[k][2], q0[k]), (r1[k][2], q1[k]), (r1[m][2], q1[m]), (r0[m][2], q0[m])], mirrored=far)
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
# Flat parts, cut out of their sheet by the texture; `SHEETS` says where the picture lies and where it begins.

#                corner      first values shown there
SHEETS = {"scale": ((170, 3), (0, 0.021)), "uropod_0": ((170, 16), (0, 0.020)), "uropod_1": ((170, 28), (0, 0.020)), "telson": ((170, 40), (0, 0.0)),
          "maxilliped": ((170, 48), (0, 0.011)), "pleopod": ((214, 3), (0, 0.019)), "palm": ((214, 16), (0, 0.016))}


def spot(name, p, q):
    (x, y), (p0, q0) = SHEETS[name]
    return x + (p - p0) * DENSITY, y + (q0 - q) * DENSITY


def add_leaf(mesh, name, foot, along, across, length, low, high, mirrored, far=False, outward=(0, 1, 0)):
    """A sheet of a leaf's shape: from `foot`, `length` long, from `low` to `high` across."""
    foot, along, across = np.array(foot), unit(along), np.array(across, float)
    across = unit(across - along * np.dot(across, along))
    corners = [(0, low), (length, low), (length, high), (0, high)]
    mesh.add([SIZE * (foot - (0, 0, 0.5) + p * along + q * across) for p, q in corners], [spot(name, p, q) for p, q in corners], outward=outward,
             island=name, attrs=corners, mirrored=mirrored or far)


#               s    inner edge      ridge           outer edge, each x and y
SCALE = [(0.150, (0.012, 0.103), (0.033, 0.108), (0.054, 0.084)), (0.000, (0.009, 0.071), (0.028, 0.075), (0.048, 0.064))]


def add_scale(mesh, side, far=False):
    """The broad scale beside the head: a plate bent along its middle. Both together are the blunt front of the animal."""
    (s0, *root), (s1, *tip) = SCALE
    across = (-0.020, 0.0, 0.021)
    for k, m in ((0, 1), (1, 2)) if not far else ((0, 2),):
        flat = [(0, across[k]), (s0 - s1, across[k]), (s0 - s1, across[m]), (0, across[m])]
        space = [(*root[k], s0), (*tip[k], s1), (*tip[m], s1), (*root[m], s0)]
        mesh.add([place(side * x, y, s) for x, y, s in space], [spot("scale", p, q) for p, q in flat], outward=(0, 1, 0), island="scale", attrs=flat, mirrored=far or side < 0)


# Threads: strips with a fixed number of rows on the texture, so that they never get thinner than a texel.
THREADS = {"antenna": (2, 113, 2), "antennule_0": (170, 60, 2), "antennule_1": (170, 66, 2)}  # corner, rows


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


ANTENNA = [(0.043, 0.080, 0.100), (0.072, 0.092, 0.050), (0.122, 0.118, 0.052), (0.205, 0.150, 0.135), (0.275, 0.172, 0.310), (0.318, 0.172, 0.550), (0.330, 0.140, 0.850)]
ANTENNA_BEND = 2
ANTENNULES = [[(0.007, 0.092, 0.062), (0.017, 0.104, -0.005), (0.034, 0.124, -0.060)], [(0.006, 0.086, 0.062), (0.010, 0.082, -0.010), (0.022, 0.072, -0.062)]]


def flipped(points, side):
    return [(side * x, y, s) for x, y, s in points]


EYE_ROOT, EYE = np.array([0.026, 0.120, 0.168]), np.array([0.033, 0.1440, 0.163])
EYE_CORNER, CAP_CORNER = (214, 30), (226, 30)
EYE_RADIUS, CAP = 0.0175, 7


def add_eye(mesh, side, far=False):
    """A small ball on a short stalk, on top of the head, that looks upwards and a little to the side."""
    axis = unit(EYE - EYE_ROOT)
    a = unit(np.cross(axis, (0, 0, 1)))
    b = np.cross(a, axis)
    count = 6 if not far else 4
    turns = np.radians(np.arange(count) * 360 / count + (30 if not far else 45))

    def circle(along, radius):
        return [place(*((EYE + along * axis + radius * (np.cos(t) * a + np.sin(t) * b)) * (side, 1, 1))) for t in turns]
    middle = place(*(EYE * (side, 1, 1)))
    rings = [circle(-0.020, 0.0110), circle(0.001, EYE_RADIUS), circle(0.0125, 0.0112)] if not far else [circle(-0.020, 0.0140), circle(0.012, 0.0150)]
    x, y = EYE_CORNER
    rows = (0, 5, 9) if not far else (2, 9)
    for (r0, v0), (r1, v1) in zip(zip(rings, rows), zip(rings[1:], rows[1:])):
        for i in range(count):
            j = (i + 1) % count
            if far and i == 1:      # the hidden side towards the other eye
                continue
            mesh.add([r0[i], r0[j], r1[j], r1[i]], [(x, y + v0), (x + 5, y + v0), (x + 5, y + v1), (x, y + v1)], inside=middle, island="eye", mirrored=True)
    x, y = CAP_CORNER
    disc = [(x + CAP * (0.5 + 0.5 * np.cos(t)), y + CAP * (0.5 + 0.5 * np.sin(t))) for t in turns]
    for i in (0, 3) if not far else (0,):
        picked = [(i + k) % count for k in range(4)]
        mesh.add([rings[-1][k] for k in picked], [disc[k] for k in picked], outward=axis * (side, 1, 1), island="eye", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Legs. A piece is a roof of two narrow sheets, visible from every side. The first pair carries the big hooked hands, the second is
# small and stays under the body.

#        hip                    knee                   foot
LEGS = {1: ((0.036, 0.046, 0.232), (0.082, 0.053, 0.186), (0.064, 0.043, 0.078)),
        2: ((0.020, 0.040, 0.225), (0.030, 0.034, 0.165), (0.026, 0.022, 0.105)),
        3: ((0.042, 0.048, 0.262), (0.115, 0.092, 0.210), (0.158, 0.000, 0.140)),
        4: ((0.046, 0.048, 0.298), (0.136, 0.086, 0.272), (0.205, 0.000, 0.228)),
        5: ((0.046, 0.048, 0.334), (0.130, 0.088, 0.376), (0.196, 0.000, 0.440))}
WALKING = (3, 4, 5)
SINGLE = 2
SLIM = {1: 1.15, 2: 0.7, 3: 0.72, 4: 1.0, 5: 1.0}
#                          corner      thickness at both ends
PIECES = {"leg_upper": ((2, 119), 0.0135, 0.0120), "leg_lower": ((40, 119), 0.0120, 0.0062)}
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


def add_hand(mesh, leg, far=False, mirrored=True):
    """The hand of the first pair: a stout, flattened piece that widens towards its oblique end, over which the finger folds as a hook."""
    side = leg.side
    _, knee, foot = leg.points
    along = unit(foot - knee)
    out = unit(np.cross(along, (0, 1, 0))) * -side
    out = out if out[0] * side > 0 else -out
    over = np.cross(out, along)
    over = over if over[1] > 0 else -over
    length = np.linalg.norm(foot - knee)

    def corner(p, q, h):
        return knee + p * along + q * out + h * over
    outline = [(-0.004, -0.0065), (0.70 * length, -0.0150), (length, 0.0130), (-0.004, 0.0065)]    # from the inner edge round to the outer
    top, low = [corner(p, q, 0.0075) for p, q in outline], [corner(p, q, -0.0075) for p, q in outline]
    flat = [spot("palm", p + 0.004, q) for p, q in outline]
    attrs = [(p + 0.004, q) for p, q in outline]
    middle = place(*np.mean([*top, *low], axis=0))
    mesh.add([place(*p) for p in top], flat, outward=over, island="palm", attrs=attrs, mirrored=mirrored or far)
    if far:
        return
    mesh.add([place(*p) for p in low], flat, outward=-over, island="palm", mirrored=True)
    for i, j in ((0, 1), (1, 2), (2, 3)):
        inner = [(u, v + 0.7 * (1 if outline[k][1] < 0 else -1) * 3) for (u, v), k in ((flat[i], i), (flat[j], j))]
        mesh.add([place(*p) for p in (top[i], top[j], low[j], low[i])], [flat[i], flat[j], inner[1], inner[0]], inside=middle, island="palm", mirrored=True)
    # the finger: hinged at the outer corner, its tip rests on the spine at the inner one
    finger = [corner(length - 0.006, 0.0125, 0.004), corner(length + 0.013, 0.0095, 0.002), corner(0.72 * length + 0.004, -0.0200, 0.001), corner(0.70 * length, -0.0150, 0.004)]
    hook = [spot("palm", p, q) for p, q in ((length - 0.004, 0.012), (length + 0.003, 0.012), (length + 0.003, 0.004), (length - 0.004, 0.004))]
    mesh.add([place(*p) for p in finger], hook, outward=over, island="palm", mirrored=True)


def add_leg(model, leg):
    up = np.array([0, 1.0, 0])
    hip, knee, foot = leg.points
    single = leg.number == SINGLE
    first = leg.side > 0 and leg.number == 5
    upper = model.bone(leg.name, "body", leg.hip)
    lower = upper if single else model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    outer = unit(np.array([leg.side * 0.9, 0.45, 0.0]))
    far_upper = model.far[leg.name] = Mesh()
    far_lower = far_upper if single else model.far.setdefault(f"{leg.name}_lower", Mesh())
    for mesh, name, a, b, over in ((upper, "leg_upper", hip, knee, up), (lower, "leg_lower", knee, foot, outer)):
        if leg.number == 1 and mesh is lower:
            add_hand(lower, leg, mirrored=leg.side < 0)
            add_hand(far_lower, leg, far=True)
            continue
        sizes = tuple(SLIM[leg.number] * t for t in PIECES[name][1:])
        reach = a - 0.007 * unit(b - a)
        add_roof(mesh, name, reach, b, over, sizes=sizes, mirrored=not first)
        if not single:
            add_roof(far_upper if mesh is upper else far_lower, name, reach, b, over, sizes=tuple(0.95 * t for t in sizes), far=True)


PLEOPODS = {1: ("tail_1", 0.400, 0.040), 2: ("tail_1", 0.446, 0.040), 3: ("tail_1", 0.492, 0.041), 4: ("tail_2", 0.546, 0.045), 5: ("tail_2", 0.596, 0.047)}
PLEOPOD = 0.070     # length


def add_tail_fan(mesh, far=False):
    if not far:
        for side in (1, -1):  # telson: a narrow, pointed roof between the blades
            corners = [(0.812, 0.0, 0.073), (0.975, 0.0, 0.047), (0.973, 0.0030, 0.045), (0.812, 0.0145, 0.062)]
            mesh.add([place(side * x, y, s) for s, x, y in corners], [spot("telson", s - 0.812, -x * 1.4) for s, x, y in corners], outward=(side * 0.5, 1, 0), island="telson",
                     attrs=[(s, x) for s, x, _ in corners], mirrored=side < 0)
    for side in (1, -1):
        for number, (turn, drop) in enumerate(((0.150, 0.000), (0.400, -0.005))):
            add_leaf(mesh, f"uropod_{number}", (side * 0.008, 0.055 + drop, 0.818), (side * turn, -0.11, 1.0), (side * 1.0, -0.28, 0), 0.187 if number == 0 else 0.196, -0.019, 0.019, side < 0, far)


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
    add_collar(tail_1, TAIL_1[0], PIVOTS["tail_1"], 0.026, 0.008)
    add_collar(tail_2, TAIL_2[0], PIVOTS["tail_2"], 0.028, 0.008)
    add_tail_fan(fan)
    add_skin(model.far["body"], [HEAD[0], HEAD[2], HEAD[4]], far=True)
    add_skin(model.far["tail_1"], [TAIL_1[0], TAIL_1[2]], far=True)
    add_skin(model.far["tail_2"], [TAIL_2[0], TAIL_2[2], TAIL_2[3]], far=True)
    add_tail_fan(model.far["tail_fan"], far=True)
    for word, side in SIDES:
        add_scale(body, side)
        add_scale(model.far["body"], side, far=True)
        add_leaf(body, "maxilliped", (side * 0.020, 0.050, 0.170), (side * 0.06, -0.02, -1.0), (side * 0.7, 0.7, 0), 0.140, -0.010, 0.010, side < 0, outward=(side, 0, 0))
        add_eye(model.bone(f"eye_{word}", "body", place(*(EYE_ROOT * (side, 1, 1)))), side)
        add_eye(model.far.setdefault(f"eye_{word}", Mesh()), side, far=True)
    for word, side in SIDES:
        path, bend = flipped(ANTENNA, side), ANTENNA_BEND
        lean = side * 42
        base = model.bone(f"antenna_{word}", "body", place(*path[0]))
        tip = model.bone(f"antenna_{word}_tip", f"antenna_{word}", place(*path[bend]))
        done = add_thread(base, "antenna", path[:bend + 1], (0.0190, 0.0170, 0.0120), lean, side < 0)
        base_far, tip_far = model.far[f"antenna_{word}"], model.far[f"antenna_{word}_tip"] = Mesh(), Mesh()
        add_thread(base_far, "antenna", [path[0], path[bend]], (0.017, 0.015), lean, True, far=True)
        for turned in (0, 90):  # two crossed strips, or the feeler would vanish for whoever looks along one
            add_thread(tip, "antenna", path[bend:], (0.0120, 0.0110, 0.0100, 0.0090, 0.0070), lean - side * turned, side < 0 or turned > 0, start=done)
            add_thread(tip_far, "antenna", [path[bend], path[4], path[6]], (0.015, 0.014, 0.012), lean - side * turned, True, start=done, far=True)
        small = model.bone(f"antennules_{word}", "body", place(*flipped(ANTENNULES[0], side)[0]))
        model.far[f"antennules_{word}"] = Mesh()
        for i, points in enumerate(ANTENNULES):
            add_thread(small, f"antennule_{i}", flipped(points, side), (0.0120, 0.0100, 0.0070), lean, side < 0)
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side))
    for number, (parent, s, y) in PLEOPODS.items():
        mesh = model.bone(f"pleopods_{number}", parent, place(0, y, s))
        for _, side in SIDES:
            add_leaf(mesh, "pleopod", (side * 0.030, y, s), (side * 0.14, -0.36, 1.0), (side * 0.75, -0.6, -0.1), PLEOPOD, -0.017, 0.017, side < 0 or number > 1, outward=(side, 0, 0))
        far = model.far[f"pleopods_{number}"] = Mesh()
        if number % 2:
            add_leaf(far, "pleopod", (0, y, s), (0, -0.36, 1.0), (0, 1.0, 0.3), PLEOPOD, -0.017, 0.017, True, outward=(1, 0, 0))
    return model


# ---------------------------------------------------------------------------------------------
# Painting. Positions on the body are (s, q): q runs from the middle of the back (0) to the lower edge (1).

PEPPER, PALE, DARK = (88, 66, 50), (226, 214, 184), (70, 55, 46)
GIRTH = 0.160


def dots(u, v, cell, seed, share, small, large):
    """Round spots scattered like grains of sand, 0 to 1: u and v in texels, one spot at most in each square of `cell` texels."""
    best = np.zeros(np.shape(u))
    iu, iv = np.floor(u / cell), np.floor(v / cell)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            a, b = iu + du, iv + dv
            x, y = (a + 0.2 + 0.6 * cell_random(a, b, seed)) * cell, (b + 0.2 + 0.6 * cell_random(a, b, seed + 1)) * cell
            radius = small + (large - small) * cell_random(a, b, seed + 2)
            there = cell_random(a, b, seed + 3) < share
            best = np.maximum(best, there * step(radius + 0.5, radius - 0.5, np.hypot(u - x, v - y)))
    return best


def pepper(colour, u, v, strength=1.0):
    """Dark star-shaped colour cells, large and small, and a few pale ones."""
    colour = mix(colour, PEPPER, strength * 0.34 * dots(u, v, 3.0, 11, 0.62, 0.45, 0.80))
    colour = mix(colour, PEPPER, strength * 0.62 * dots(u, v, 6.0, 23, 0.66, 0.80, 1.40))
    return mix(colour, PALE, strength * 0.50 * dots(u, v, 7.5, 37, 0.50, 0.55, 0.90))


def paint_body(attrs, side):
    s, q = attrs[..., 0], attrs[..., 1]
    u, v = s * DENSITY, side * q * GIRTH * DENSITY
    cloud = noise(s * 26, side * q * 5, 3)
    colour = ramp(q + 0.16 * (cloud - 0.5), [0.0, 0.30, 0.62, 1.0], [(150, 134, 109), (166, 150, 123), (184, 170, 144), (206, 196, 173)])
    # cool grey where the flesh is clear as glass, most of all along the flanks of the tail
    glass = step(0.35, 0.75, noise(s * 15 + 9, side * q * 3 + 5, 17)) * np.interp(q, (0, 0.35, 0.8, 1), (0.25, 0.8, 1, 0.6))
    colour = mix(colour, (164, 166, 160), 0.62 * glass)
    # what shines through: the greenish stomach and liver in the carapace, and the gut along the back of the tail
    inside = step(0.070, 0.022, np.hypot((s - 0.262) * 0.85, (q - 0.30) * GIRTH))
    colour = mix(colour, (104, 98, 70), 0.55 * inside * (0.8 + 0.4 * cloud))
    colour = mix(colour, (122, 102, 78), 0.30 * (s > 0.376) * step(0.12, 0.03, q))
    colour = mix(colour, (140, 120, 96), 0.45 * step(0.16, 0.10, s))
    # the groove from the eye backwards that sets off the gills, and a pale line above it
    away, _ = polyline_distance(s, q * GIRTH, [(0.165, 0.50 * GIRTH), (0.235, 0.56 * GIRTH), (0.300, 0.50 * GIRTH), (0.365, 0.52 * GIRTH)])
    colour = mix(colour, (124, 104, 80), 0.35 * step(1.5, 0.4, away * DENSITY))
    colour = pepper(colour, u, v, np.interp(q, (0, 0.6, 1), (1.0, 1.0, 0.55)))
    # rings of the tail: a pale hem at the end of each, and a soft shadow where the next slips out below it
    for at in (0.374, 0.418, 0.470, 0.523, 0.612, 0.692):
        colour = mix(colour, PALE, 0.55 * (s < at) * step(0.012, 0.004, at - s))
        colour = mix(colour, (112, 92, 72), 0.50 * step(0.014, 0.0, s - at) * (s >= at))
    # the dark band on the third ring, open in the middle of the back, and a weaker one on the last but one
    band = step(0.017, 0.009, np.abs(s - 0.503 + 0.004 * q)) * np.interp(q, (0.0, 0.10, 0.22, 0.75, 0.95), (0.35, 0.45, 1, 0.9, 0))
    colour = mix(colour, DARK, 0.70 * band * (0.75 + 0.35 * cloud))
    colour = mix(colour, DARK, 0.34 * step(0.014, 0.004, np.abs(s - 0.672)) * step(0.95, 0.6, q))
    colour = mix(colour, (112, 92, 72), 0.35 * step(0.79, 0.83, s))
    return colour


def paint_belly(attrs):
    x, s = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (204, 194, 170.0)), (184, 171, 144), noise(x * 40, s * 40, 31))
    for at in (0.225, 0.262, 0.298, 0.334, 0.400, 0.446, 0.492, 0.546, 0.596):
        colour = mix(colour, (142, 122, 98), 0.45 * step(1.4, 0.5, np.abs(s - at) * DENSITY))
    return mix(colour, (166, 150, 122), 0.5 * step(0.006, 0.0, x))


def paint_scale(attrs):
    """A blunt plate with a straight outer edge that ends in a small tooth."""
    p, q = attrs[..., 0], attrs[..., 1]
    end = np.interp(q, (-0.020, -0.012, 0.004, 0.0135, 0.0155, 0.021), (0.112, 0.138, 0.147, 0.134, 0.142, 0.134))
    shape = p < end
    colour = mix(np.full((*p.shape, 3), (178, 162, 132.0)), (150, 132, 104), step(0.06, 0.0, p))
    colour = mix(colour, (120, 100, 78), 0.50 * step(1.1, 0.4, np.abs(q - 0.001) * DENSITY))
    colour = mix(colour, (206, 194, 166), 0.50 * step(0.016, 0.004, end - p))
    colour = pepper(colour, p * DENSITY + 300, q * DENSITY + 60, 0.75)
    return mix(colour, (120, 100, 78), 0.40 * step(1.6, 0.8, (0.021 - q) * DENSITY)), shape


def paint_uropod(attrs, outer):
    """Sandy at the root, dark towards the end, with a pale fringe of hairs."""
    p, q = attrs[..., 0], attrs[..., 1]
    long = 0.186 if outer else 0.178
    half = np.interp(p, (0, 0.02, 0.07, 0.13, 0.160, long), (0.0060, 0.0100, 0.0165, 0.0190, 0.0185, 0.0110))
    shape = (np.abs(q) < half) & (p < long)
    colour = ramp(p, (0, 0.05, 0.105, 0.145), [(172, 154, 124), (164, 145, 116), (98, 80, 68), (72, 58, 54)])
    colour = mix(colour, (188, 172, 142), 0.42 * step(1.3, 0.5, np.abs(q) * DENSITY))
    colour = pepper(colour, p * DENSITY + 70 * outer, q * DENSITY + 200, 0.55 * step(0.13, 0.08, p))
    colour = mix(colour, (196, 182, 154), 0.80 * step(long - 0.013, long - 0.007, p))
    return mix(colour, (184, 168, 140), 0.45 * step(1.5, 0.6, (half - np.abs(q)) * DENSITY)), shape


def paint_telson(attrs):
    s, x = attrs[..., 0], attrs[..., 1]
    colour = ramp(s, (0.812, 0.87, 0.94), [(150, 131, 104), (138, 118, 94), (84, 68, 60)])
    return mix(colour, (184, 168, 138), 0.35 * step(1.0, 0.4, np.abs(x - 0.0060) * 1.4 * DENSITY))


def paint_pleopod(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    stem = (p < 0.024) & (np.abs(q) < 0.0080)
    outer = np.abs(q - 0.0060) < 0.0090 * np.sqrt(np.clip(1 - ((p - 0.044) / 0.0245) ** 2, 0, 1))
    inner = np.abs(q + 0.0080) < 0.0058 * np.sqrt(np.clip(1 - ((p - 0.038) / 0.0200) ** 2, 0, 1))
    colour = mix(np.full((*p.shape, 3), (208, 198, 174.0)), (166, 150, 122), 0.7 * step(1.0, 0.4, np.abs(q - 0.0060) * DENSITY) + 0.5 * step(1.0, 0.4, np.abs(q + 0.0035) * DENSITY))
    return mix(colour, (128, 106, 84), 0.45 * step(1.8, 0.8, np.abs(p - 0.020) * DENSITY)), stem | outer | inner


def paint_maxilliped(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    shape = np.abs(q) < np.interp(p, (0, 0.10, 0.14), (0.0070, 0.0065, 0.0030))
    shape |= (np.floor(p * DENSITY) % 3 == 0) & (np.abs(q) < 0.0098) & (p > 0.05) & (p < 0.13)     # its hairs
    colour = mix(np.full((*p.shape, 3), (190, 175, 146.0)), (134, 114, 90), 0.6 * step(1.8, 0.8, np.abs(p - 0.062) * DENSITY))
    return mix(colour, (150, 131, 104), 0.4 * step(1.0, 0.4, np.abs(q) * DENSITY)), shape


def paint_palm(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*p.shape, 3), (194, 180, 152.0)), (164, 147, 120), step(0.02, 0.0, p))
    colour = pepper(colour, p * DENSITY + 500, q * DENSITY + 90, 0.85)
    colour = mix(colour, (134, 114, 90), 0.45 * step(1.6, 0.6, (0.0165 - np.abs(q)) * DENSITY))
    slant = np.interp(q, (-0.015, 0.013), (0.080, 0.112))
    return mix(colour, (116, 92, 70), 0.65 * step(slant - 0.006, slant - 0.002, p))


def paint_leg(attrs):
    """Glassy sand, with a few darker rings."""
    p, q = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*p.shape, 3), (190, 176, 148.0)), (212, 202, 180), 0.6 * q)
    rings = step(1.9, 0.9, np.abs((p * DENSITY + 1.5) % 8.0 - 4.0))
    return mix(colour, (124, 101, 78), 0.40 * rings)


def paint_thread(attrs):
    """Finely ringed; darker at the root."""
    p = attrs[..., 0]
    colour = ramp(p, (0, 0.10, 0.45, 1.0), [(140, 120, 94), (158, 138, 110), (182, 166, 138), (204, 192, 166)])
    return colour * np.where(np.floor(p * DENSITY / 3) % 2 == 0, 1.05, 0.86)[..., None]


SOLID = {"body": lambda m: paint_body(m, 1), "left": lambda m: paint_body(m, -1), "belly": paint_belly, "telson": paint_telson, "palm": paint_palm, "leg_upper": paint_leg, "leg_lower": paint_leg,
         "antenna": paint_thread, "antennule_0": paint_thread, "antennule_1": paint_thread}
CUT = {"scale": paint_scale, "uropod_0": lambda m: paint_uropod(m, False), "uropod_1": lambda m: paint_uropod(m, True), "pleopod": paint_pleopod, "maxilliped": paint_maxilliped}


def paint_eye(colour, alpha):
    """The ball from its stalk up, and its top as seen from above: a dark middle in a silvery ring."""
    x, y = EYE_CORNER
    rows = ramp(np.arange(9), (0, 3, 5, 6, 8), [(160, 143, 116), (178, 164, 139), (198, 187, 166), (142, 125, 108), (104, 87, 76)])
    colour[y - 1:y + 10, x - 1:x + 6] = rows[[0, *range(9), 8]][:, None]
    alpha[y - 1:y + 10, x - 1:x + 6] = True
    x, y = CAP_CORNER
    v, u = np.mgrid[-1:CAP + 1, -1:CAP + 1]
    away = np.hypot(u + 0.5 - CAP / 2, v + 0.5 - CAP / 2)
    colour[y - 1:y + CAP + 1, x - 1:x + CAP + 1] = ramp(away, (0, 1.5, 2.6, 4), [(46, 36, 35), (60, 46, 42), (178, 166, 146), (196, 186, 167)])
    alpha[y - 1:y + CAP + 1, x - 1:x + CAP + 1] = True


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    paint_eye(colour, alpha)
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
        self.antennules, self.eyes = {}, {}
        self.pleopods = [0] * 5     # how far each pair is swung forwards


def rotations(pose, legs):
    result = {"body": pose.turn}
    for name, degrees in zip(("tail_1", "tail_2", "tail_fan"), pose.tail):
        result[name] = bend(degrees)
    pivot = place(*PIVOTS["body"])
    for leg in legs:
        key = leg.number, leg.side
        if key in pose.legs:
            if leg.number == SINGLE:     # one piece: only the way from the hip to the claw counts
                aim = np.array(pose.legs[key][0], float) * (leg.side, 1, 1)
                thigh = frame(aim, (0, 1, 0.001)) @ frame(leg.foot - leg.hip, (0, 1, 0.001)).T
            else:
                thigh, shin = leg.point(*pose.legs[key])
            result[leg.name] = thigh            # these are given in the space of the body
        else:
            hip = pivot + SIZE * pose.shift + pose.turn @ (leg.hip - pivot)
            foot = leg.foot + SIZE * np.asarray(pose.feet.get(key, (0, 0, 0)), float)
            assert np.linalg.norm(foot - hip) < 0.998 * (leg.thigh + leg.shin), f"{leg.name} cannot reach its place"
            thigh, shin = leg.solve(foot, hip)
            result[leg.name] = pose.turn.T @ thigh
        if leg.number != SINGLE:
            result[f"{leg.name}_lower"] = thigh.T @ shin
    for word, side in SIDES:
        result[f"antenna_{word}"], result[f"antenna_{word}_tip"] = pose.antennae.get(side, (np.eye(3), np.eye(3)))
        result[f"antennules_{word}"] = pose.antennules.get(side, np.eye(3))
        result[f"eye_{word}"] = pose.eyes.get(side, np.eye(3))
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
STRIDE = 0.6 * STRIDE_TIME * ON_GROUND      # at 0.6 body lengths per second
BURIED = 0.123      # how deep the animal sinks: the sand then reaches up to three quarters of its height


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
        """Legs in the water; `fold` 0 lets them hang loosely, 1 lays them along the belly. The hands stay below the head."""
        legs = {}
        for _, side in SIDES:
            for number in LEGS:
                sway = 0.05 * (1 - 0.6 * fold) * sine(phase, cycles, 50 * number + 90 * (side > 0))
                if number == 1:
                    legs[number, side] = (0.62 - 0.10 * fold, -0.06 + sway, -0.80), (-0.16, -0.14 + sway, -1.0)
                elif number == SINGLE:
                    legs[number, side] = (0.08, -0.12 + sway, -1.0), (0.08, -0.12 + sway, -1.0)
                else:
                    back = (number - 3) * 0.28
                    legs[number, side] = (0.60 - 0.30 * fold, -0.34 + 0.18 * fold + sway, -0.62 + back * (1 - 0.7 * fold)), (0.14 - 0.06 * fold, -0.55 + 0.45 * fold + sway, 0.62 + 0.32 * fold)
        return legs

    def look(phase, side, reach):
        """The eyes turn a little, each for itself."""
        return about((0, 0, 1), reach * sine(phase, 1, 80 * side)) @ bend(reach * sine(phase, 2, 40 + 60 * side))

    def idle(phase):
        pose = Pose()
        pose.shift = np.array([0, 0.050 + 0.010 * sine(phase, 1), 0.004 * sine(phase, 1, 90)])
        pose.turn = bend(3 + 1.2 * sine(phase, 1, 60))
        pose.tail = 1 + 1.2 * sine(phase, 1, 90), 1 + 1.6 * sine(phase, 1, 120), -3 + 2 * sine(phase, 1, 150)
        pose.legs = hang(phase, 0.55)
        pose.pleopods = beat(phase, 4, 22, 24)
        for _, side in SIDES:
            pose.antennae[side] = feel(side, 4 * sine(phase, 1, 60 * side), 3 * sine(phase, 1, 40 + 70 * side), 5 * sine(phase, 1, 70 + 60 * side), 4 * sine(phase, 1, 100 + 70 * side))
            pose.antennules[side] = bend(4 * sine(phase, 2, 70 * side))
            pose.eyes[side] = look(phase, side, 4)
        return pose
    clips["idle"] = make_clip(2.5, 60, idle)

    def rest(phase):
        pose = Pose()
        pose.shift = np.array([0.003 * sine(phase, 1), 0.0025 * sine(phase, 2, 40), 0.003 * sine(phase, 1, 100)])
        pose.turn = bend(0.8 * sine(phase, 1, 60))
        pose.tail = 0.6 * sine(phase, 1, 90), 0.8 * sine(phase, 1, 120), 1.0 * sine(phase, 1, 150)
        for _, side in SIDES:
            # now and then a hand reaches down and back to the mouth
            down = bump(phase, *((0.08, 0.34) if side > 0 else (0.55, 0.81)))
            mouth = bump(phase, *((0.34, 0.54) if side > 0 else (0.80, 0.99)))
            pose.feet[1, side] = (side * (0.004 * down - 0.026 * mouth), -0.026 * down + 0.004 * mouth, -0.008 * down + 0.012 * mouth)
            nibble = 0.05 * sine(phase, 5, 90 + 180 * (side > 0))
            pose.legs[SINGLE, side] = (0.05, -0.15 + nibble, -1.0), (0.05, -0.15 + nibble, -1.0)
            pose.antennae[side] = feel(side, 6 * sine(phase, 1, 70 * side), 4 + 4 * sine(phase, 1, 20 + 80 * side), 7 * sine(phase, 1, 60 + 70 * side), 5 * sine(phase, 2, 90 * side))
            pose.antennules[side] = bend(5 * sine(phase, 3, 80 * side))
            pose.eyes[side] = look(phase, side, 5)
        lift = bump(phase, 0.40, 0.50)
        pose.feet[4, 1] = (0.008 * lift, 0.022 * lift, 0)
        pose.pleopods = [2 * sine(phase, 1, 40 * n) for n in range(5)]
        return pose
    clips["rest"] = make_clip(4.0, 96, rest)

    def buried(phase):
        """As at rest, but in the sand: the back shows, the eyes look out and the feelers lie above the ground."""
        pose = Pose()
        pose.shift = np.array([0, -BURIED + 0.0015 * sine(phase, 2, 40), 0])
        pose.legs = hang(phase, 1.0)
        pose.tail = 0, 1.0, 0.5 * sine(phase, 1)
        for _, side in SIDES:
            pose.antennae[side] = feel(side, 4 * sine(phase, 1, 70 * side), 25 + 3 * sine(phase, 1, 20 + 80 * side), 5 * sine(phase, 1, 60 + 70 * side), -14 + 3 * sine(phase, 2, 90 * side))
            pose.antennules[side] = bend(24 + 4 * sine(phase, 3, 80 * side))
            pose.eyes[side] = look(phase, side, 7)
        return pose
    clips["buried"] = make_clip(4.0, 96, buried)

    def crawl(phase):
        """A foot on the ground stays there, so under the body it moves back. Neighbouring legs take turns."""
        pose = Pose()
        pose.shift = np.array([0.002 * sine(phase, 1), 0.002 + 0.002 * sine(phase, 2, 90), 0])
        pose.turn = bend(0.6 * sine(phase, 2, 30))
        pose.tail = 0.6 * sine(phase, 1), 0.8 * sine(phase, 1, 40), 0.8 * sine(phase, 1, 80)
        for _, side in SIDES:
            for number in WALKING:
                at = (phase + 0.5 * ((number + (side > 0)) % 2) + 0.05 * number) % 1.0
                if at < ON_GROUND:
                    along, lift = 2 * at / ON_GROUND - 1, 0.0
                else:
                    share = (at - ON_GROUND) / (1 - ON_GROUND)
                    along, lift = np.cos(np.pi * share), np.sin(np.pi * share)
                centre = {3: 0.012, 4: 0.004, 5: -0.012}[number]
                pose.feet[number, side] = (0, 0.026 * lift, along * STRIDE / 2 + centre)
            pose.feet[1, side] = (0, 0.004 + 0.004 * sine(phase, 1, 90 * side), 0.006 * sine(phase, 1, 90 * side + 60))
            pose.legs[SINGLE, side] = (0.08, -0.12 + 0.03 * sine(phase, 1, 90 * side), -1.0), (0.08, -0.12, -1.0)
            pose.antennae[side] = feel(side, 3 + 2 * sine(phase, 1, 90 * side), 2 * sine(phase, 1), 4 + 2 * sine(phase, 1, 60 + 90 * side), 2 * sine(phase, 1, 60))
            pose.antennules[side] = bend(2.5 * sine(phase, 1, 90 * side))
        pose.pleopods = [3 * sine(phase, 1, 50 * n) for n in range(5)]
        return pose
    clips["crawl"] = make_clip(STRIDE_TIME, 32, crawl)

    def swim(strokes, reach, inwards):
        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0, 0.004 * sine(phase, 1), 0])
            pose.turn = bend(1.0 * sine(phase, 1, 60))
            pose.tail = -3 + 1.0 * sine(phase, 1, 60), -6 + 1.5 * sine(phase, 1, 90), 2 * sine(phase, 1, 120)
            pose.legs = hang(phase, 1.0)
            pose.pleopods = beat(phase, strokes, reach, 30)
            for _, side in SIDES:
                pose.antennae[side] = feel(side, inwards, -3 + 1.5 * sine(phase, 1, 60 * side), inwards + 2 * sine(phase, 1, 90 + 40 * side), -4 + 3 * sine(phase, 1, 100 + 60 * side))
                pose.antennules[side] = bend(-4 + 2 * sine(phase, 1, 70 * side))
            return pose
        return pose_at
    clips["swim"] = make_clip(1.0, 60, swim(5, 32, 7))
    clips["dart"] = make_clip(0.6, 48, swim(5, 38, 9))

    def snap(phase, beats):
        """The abdomen: closes within a third of a beat, opens again in the rest."""
        share = np.interp(phase * beats % 1, (0, 0.36, 1), (0, 1, 0))
        return share ** 2 * (3 - 2 * share)

    def jet(phase):
        pose = Pose()
        curl = snap(phase, 2)
        late = snap((phase - 0.05) % 1, 2)
        pose.shift = np.array([0, 0.05 * curl, 0.03 * curl])
        pose.turn = bend(-4 + 12 * curl)
        pose.tail = -4 + 36 * curl, -7 + 74 * curl, -4 + 46 * late
        for _, side in SIDES:
            for number in LEGS:
                sway = 0.05 * sine(phase, 2, 60 * number)
                spread = 0.12 + 0.06 * number
                if number == 1:
                    pose.legs[number, side] = (0.50, -0.06 + sway, -0.9), (-0.10, -0.08 + sway, -1.0)
                else:
                    pose.legs[number, side] = (spread, -0.20 + sway, -1.0), (0.05, -0.10 - 0.02 * number + sway, -1.0)
            pose.antennae[side] = feel(side, 0, -4 + 3 * late, 118 - 5 * late, 4 * late)
            pose.antennules[side] = bend(-6 + 5 * late)
        pose.pleopods = [4 - 6 * curl] * 5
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
                out = 0.0 if side > 0 else 0.25
                back = max(number - 2, 0) * 0.45
                pose.legs[number, side] = (out, -0.62, -0.9 + back + kick), (0.0, -0.65, -0.35 + back - kick)
            pose.antennae[side] = feel(side, 0, (70 if side > 0 else 30) + 2 * sine(phase, 1, 60 * side), 0, (8 if side > 0 else 14) + 2 * sine(phase, 1, 90))
            pose.antennules[side] = about((0, 0, side), 60 if side > 0 else 30)
        pose.pleopods = [20 + 10 * sine(phase, 3, 60 * n) for n in range(5)]
        return pose
    clips["flop"] = make_clip(2.4, 72, flop, ((0, 0, -90), (0.090, 0.083, 0)))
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
