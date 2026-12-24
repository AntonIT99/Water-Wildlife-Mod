"""Giant tiger prawn (Penaeus monodon): model, texture and animations.

    python tools/species/giant_tiger_prawn.py            writes the three asset files
    python tools/species/giant_tiger_prawn.py --layout   writes a texture that shows the layout instead

A grown one, 24 cm from the tip of the rostrum to the end of the tail fan at real size, 16 units to the block, so 3.84 units.
It stands on the ground, y = 0, on its last three pairs of legs.

A penaeid, measured on side views of whole animals: a long, straight back without a hump, a body higher than wide, every plate of
the abdomen lying over the next one behind it, small claws on the first three pairs of legs, short antennules and big swimming legs.

All measures below are shares of this length: x to the side, y up, and s from the tip of the rostrum backwards; `place` turns
them into units of the model. The animations say where the feet are; `Leg.solve` finds the joints.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "giant_tiger_prawn"
WIDTH, HEIGHT = 512, 128
SIZE = 3.84
DENSITY = 360           # texels to the length of the animal
SIDES = (("left", -1), ("right", 1))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(x, y, s):
    return SIZE * np.array([x, y, s - 0.5])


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


# ---------------------------------------------------------------------------------------------
# Body. Each ring is the right half of a section: middle of the back, shoulder, flank, lower flank, lower edge.

#             s      top    bottom  half width, sharpness of the back
CARAPACE = [(0.128, 0.246, 0.186, 0.020, 0.3), (0.170, 0.249, 0.158, 0.038, 0.4), (0.232, 0.245, 0.126, 0.050, 0.3), (0.305, 0.237, 0.101, 0.056, 0.1), (0.386, 0.230, 0.089, 0.0555, 0.0)]
# Plates of the abdomen. The front of each lies inside the one before it, its hind edge stands out over the next.
PLATES = [[(0.379, 0.2265, 0.094, 0.0505, 0.0), (0.454, 0.239, 0.088, 0.0560, 0.0)],
          [(0.448, 0.233, 0.092, 0.0510, 0.0), (0.525, 0.244, 0.088, 0.0555, 0.0)],
          [(0.519, 0.238, 0.092, 0.0505, 0.0), (0.602, 0.242, 0.090, 0.0530, 0.1)],
          [(0.596, 0.236, 0.094, 0.0480, 0.2), (0.668, 0.231, 0.095, 0.0480, 0.4)],
          [(0.662, 0.225, 0.100, 0.0425, 0.5), (0.726, 0.217, 0.103, 0.0415, 0.7)],
          [(0.720, 0.211, 0.110, 0.0360, 0.8), (0.775, 0.202, 0.113, 0.0310, 1.0), (0.836, 0.183, 0.121, 0.0225, 1.0)]]
OWNERS = ("tail_1", "tail_1", "tail_2", "tail_2", "tail_3", "tail_3")
PIVOTS = {"body": (0, 0.165, 0.330), "tail_1": (0, 0.190, 0.385), "tail_2": (0, 0.200, 0.524), "tail_3": (0, 0.190, 0.667), "tail_fan": (0, 0.154, 0.828)}
FLANK = 0.180   # the height that lies on a level line of the texture
CORNERS = {"body": (3 - 0.128 * DENSITY, 34), "belly": (3 - 0.128 * DENSITY, 108)}
SKIRT = 3       # from this point down the sides of a plate hang free over the root of the swimming legs


def ring(s, top, bottom, half, keel):
    high = top - bottom
    return [(0, top, s), ((0.66 - 0.24 * keel) * half, top - (0.095 + 0.05 * keel) * high, s), (half, top - 0.42 * high, s),
            (0.93 * half, bottom + 0.17 * high, s), (0.76 * half, bottom, s)]


def lay(points):
    """The ring on the texture: along the body as from the side, around it unrolled. Also how far round each point is, 0 to 1."""
    points = np.array(points)
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))])
    v = FLANK - points[2, 1] + arc - arc[2]
    return [(CORNERS["body"][0] + s * DENSITY, CORNERS["body"][1] + a * DENSITY) for (_, _, s), a in zip(points, v)], arc / arc[-1]


def add_skin(mesh, stations, skirt=False, far=False):
    rings = [ring(*station) for station in stations]
    picked = (0, 2, 4) if far else (0, 1, 2, 3, 4)
    floor = SKIRT if skirt and not far else 4
    for r0, r1 in zip(rings, rings[1:]):
        (uv0, q0), (uv1, q1) = lay(r0), lay(r1)
        middle = np.mean([place(*r0[0]), place(*r1[0]), place(0, *r0[4][1:]), place(0, *r1[4][1:])], axis=0)
        for k, m in zip(picked, picked[1:]):
            hang = [float(skirt and j == 4) for j in (k, k, m, m)]
            for side in (1, -1):
                mesh.add([place(*p) * (side, 1, 1) for p in (r0[k], r1[k], r1[m], r0[m])], [uv0[k], uv1[k], uv1[m], uv0[m]], inside=middle, island="body",
                         attrs=[(r0[k][2], q0[k], hang[0]), (r1[k][2], q1[k], hang[1]), (r1[m][2], q1[m], hang[2]), (r0[m][2], q0[m], hang[3])], mirrored=far or side < 0)
        (x0, y0, s0), (x1, y1, s1) = r0[floor], r1[floor]
        flat = [(x0, s0), (x1, s1), (-x1, s1), (-x0, s0)]
        mesh.add([place(x, y, s) for (x, s), y in zip(flat, (y0, y1, y1, y0))], [(CORNERS["belly"][0] + s * DENSITY, CORNERS["belly"][1] + x * DENSITY) for x, s in flat],
                 outward=(0, -1, 0), island="belly", attrs=flat, mirrored=far)


def add_collar(mesh, station, pivot, reach, sink):
    """The front of a tail piece, which stays hidden inside the piece before it until the tail is snapped under the body."""
    back = ring(*station)
    front = [(0.90 * x, y - sink, s - reach) for x, y, s in back]
    uv_back = lay(back)[0]
    uv_front = [(u - reach * DENSITY, v) for u, v in uv_back]
    for k in (0, 1, 2):
        for side in (1, -1):
            mesh.add([place(*p) * (side, 1, 1) for p in (front[k], back[k], back[k + 1], front[k + 1])], [uv_front[k], uv_back[k], uv_back[k + 1], uv_front[k + 1]],
                     inside=place(*pivot), island="body", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Flat parts, most of them cut out of their sheet by the texture. `SHEETS` says where the picture lies and where it begins.

#                corner     first values shown there
SHEETS = {"rostrum": ((262, 2), (-0.004, 0.283)), "ridge": ((364, 2), (0.045, 0.0)), "scale": ((442, 2), (0, 0.0)),
          "uropod_0": ((262, 31), (0, 0.024)), "uropod_1": ((328, 31), (0, 0.026)), "telson": ((396, 31), (0.815, 0.0)),
          "blade_0": ((262, 53), (0, 0.016)), "blade_1": ((298, 53), (0, 0.012)), "basis": ((328, 53), (0, 0.0)), "maxilliped": ((350, 53), (0, 0.015)),
          "peduncle": ((396, 42), (0, 0.0))}


def spot(name, p, q):
    (x, y), (p0, q0) = SHEETS[name]
    return x + (p - p0) * DENSITY, y + (q0 - q) * DENSITY


#                        tip, bent slightly up      low        crest over the eyes    keel that fades on the carapace
ROSTRUM_AT, ROSTRUM_Y = (0.0, 0.030, 0.070, 0.120, 0.170, 0.270), (0.263, 0.2515, 0.2480, 0.2535, 0.2530, 0.240)


def rostrum_y(s):
    return np.interp(s, ROSTRUM_AT, ROSTRUM_Y)


def add_rostrum(mesh, far=False):
    cuts = (-0.002, 0.045, 0.125, 0.262) if not far else (-0.002, 0.09, 0.24)
    for a, b in zip(cuts, cuts[1:]):
        corners = [(a, rostrum_y(a) + 0.012), (b, rostrum_y(b) + 0.017), (b, rostrum_y(b) - 0.021), (a, rostrum_y(a) - 0.012)]
        mesh.add([place(0, y, s) for s, y in corners], [spot("rostrum", s, y) for s, y in corners], outward=(1, 0, 0), island="rostrum", attrs=corners, mirrored=far)
    if not far:  # the ledge along either side of it, which gives it breadth from above and in front
        for side in (1, -1):
            for lower in (False, True):
                corners = [(0.050, 0, 0.2515), (0.235, 0, 0.2475), (0.165, 0.0155, 0.2455), (0.090, 0.0075, 0.2480)]
                if lower:
                    corners = [(0.050, 0, 0.2490), (0.140, 0, 0.2280), (0.140, 0.0120, 0.2460), (0.090, 0.0075, 0.2480)]
                mesh.add([place(side * x, y, s) for s, x, y in corners], [spot("ridge", s, -x) for s, x, y in corners], outward=(0, -1 if lower else 1, 0), island="ridge",
                         attrs=[(s, x) for s, x, _ in corners], mirrored=side < 0 or lower)


def add_sheet(mesh, name, rows, mirrored, outward, side=1):
    """A sheet of quads through rows of points, folded along its length. A corner is (point, (p, q) on the picture)."""
    for r0, r1 in zip(rows, rows[1:]):
        for k in range(len(r0) - 1):
            corners = [r0[k], r1[k], r1[k + 1], r0[k + 1]]
            mesh.add([place(*p) * (side, 1, 1) for p, _ in corners], [spot(name, *f) for _, f in corners], outward=np.array(outward) * (side, 1, 1), island=name,
                     attrs=[f for _, f in corners], mirrored=mirrored)


#                  from above and outside: inner edge, fold, lower edge at the root, the middle and the tip of the antennal scale
SCALE = [(0.015, ((0.005, 0.219, 0.145), (0.024, 0.214, 0.145), (0.028, 0.190, 0.145))),
         (0.090, ((0.007, 0.236, 0.070), (0.034, 0.229, 0.070), (0.035, 0.205, 0.070))),
         (0.160, ((0.006, 0.250, 0.000), (0.021, 0.245, 0.000), (0.020, 0.228, 0.000)))]


def add_scale(mesh, side, far=False):
    rows = [[(point, (p, q)) for point, q in zip(points, (0, -0.025, -0.050))] for p, points in SCALE]
    if far:
        rows = [[row[0], row[2]] for row in (rows[0], rows[2])]
    add_sheet(mesh, "scale", rows, side < 0 or far, (0.6, 1, 0), side)


def add_leaf(mesh, name, foot, along, across, length, low, high, mirrored, fold=0.0, outward=(0, 1, 0), droop=0.0):
    """A sheet of a leaf's shape: from `foot`, `length` long, from `low` to `high` across. With `fold` its middle line stands out."""
    foot, along, across = np.array(foot), unit(along), np.array(across, float)
    across = unit(across - along * np.dot(across, along))
    normal = np.cross(along, across)
    normal = normal * np.sign(np.dot(normal, outward) or 1)
    middle = [((low + high) / 2, fold)] if fold else []
    lines = [(low, 0.0), *middle, (high, 0.0)]
    rows = [[(foot + p * along + q * across + (up - droop * (p / length) ** 2) * normal, (p, q)) for q, up in lines] for p in ((0, length) if not droop else (0, 0.55 * length, length))]
    add_sheet(mesh, name, rows, mirrored, outward)


# Threads: strips with a fixed number of rows on the texture, so that they never get thinner than a texel.
THREADS = {"antenna": (262, 118, 2, 0.5), "antennule_0": (262, 124, 2, 1.0), "antennule_1": (330, 124, 2, 1.0)}  # corner, rows, share of the density


def add_thread(mesh, name, points, widths, lean, mirrored, start=0.0, far=False):
    """A strip along points. It stands nearly on edge and leans by some degrees, so that it shows from all sides and still a
    little from above; only an eye high over one side would see it vanish."""
    points = [np.array(p, float) for p in points]
    x, y, rows, dense = THREADS[name]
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
        mesh.add([place(*p) for p in space], [(min(x + a * DENSITY * dense, 511), y + b * rows) for a, b in flat], outward=(0, 1, 0), island=name, attrs=flat, mirrored=mirrored or far)
    return at[-1]


ANTENNA = [(0.034, 0.190, 0.100), (0.062, 0.202, 0.062), (0.092, 0.234, 0.052), (0.122, 0.272, 0.090), (0.150, 0.309, 0.240), (0.168, 0.326, 0.480), (0.172, 0.312, 0.780), (0.160, 0.270, 1.080)]
ANTENNA_BEND = 3
ANTENNULES = [[(0.011, 0.236, 0.060), (0.013, 0.244, 0.000), (0.030, 0.262, -0.072)], [(0.010, 0.232, 0.060), (0.013, 0.236, 0.000), (0.024, 0.228, -0.066)]]


def flipped(points, side):
    return [(side * x, y, s) for x, y, s in points]


EYE_ROOT, EYE = np.array([0.014, 0.233, 0.128]), np.array([0.047, 0.2445, 0.103])
EYE_CORNER, STALK_CORNER, EYE_GLINT = (448, 32), (472, 32), 12       # the last is how far beside it the eye with a glint lies


def add_eye(mesh, side, far=False):
    """A big dark ball on a stalk that points outwards and ahead."""
    axis = unit(EYE - EYE_ROOT)
    a = unit(np.cross(axis, (0, 1, 0)))
    b = np.cross(a, axis)
    turns = np.radians(np.arange(6) * 60 + 30 if not far else np.arange(4) * 90 + 45)

    def circle(along, radius):
        return [place(*((EYE + along * axis + radius * (np.cos(t) * a + np.sin(t) * b)) * (side, 1, 1))) for t in turns]
    middle = place(*(EYE * (side, 1, 1)))
    rings = [circle(-0.013, 0.0115), circle(0.001, 0.0190), circle(0.014, 0.0105)] if not far else [circle(-0.010, 0.016), circle(0.010, 0.019)]
    x, y = EYE_CORNER
    rows = (0, 5, 9) if not far else (2, 9)
    lit = max(range(len(turns)), key=lambda i: round(sum(rings[1][j % len(turns)][1] for j in (i, i + 1)), 6))      # only the face on top shows a glint
    for (r0, v0), (r1, v1) in zip(zip(rings, rows), zip(rings[1:], rows[1:])):
        for i in range(len(turns)):
            j = (i + 1) % len(turns)
            if far and i == 2:
                continue
            u = x + (EYE_GLINT if i == lit else 0)
            mesh.add([r0[i], r0[j], r1[j], r1[i]], [(u, y + v0), (u + 6, y + v0), (u + 6, y + v1), (u, y + v1)], inside=middle, island="eye", mirrored=True)
    for i in (0, 3) if not far else (0,):
        mesh.add([rings[-1][(i + k) % len(turns)] for k in range(4)], [(x, y + 9), (x + 6, y + 9), (x + 6, y + 14), (x, y + 14)], outward=axis * (side, 1, 1), island="eye", mirrored=True)
    if not far:
        x, y = STALK_CORNER
        foot = [place(*((EYE_ROOT + 0.0085 * (np.cos(t) * a + np.sin(t) * b)) * (side, 1, 1))) for t in turns]
        for i in range(6):
            j = (i + 1) % 6
            mesh.add([foot[i], foot[j], rings[0][j], rings[0][i]], [(x, y), (x + 5, y), (x + 5, y + 9), (x, y + 9)],
                     inside=place(*((EYE + EYE_ROOT) / 2 * (side, 1, 1))), island="stalk", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Legs. A piece is a roof of two narrow sheets, visible from every side.

#        hip                    knee                   foot
LEGS = {1: ((0.020, 0.122, 0.228), (0.046, 0.110, 0.160), (0.036, 0.058, 0.112)),
        2: ((0.026, 0.114, 0.258), (0.066, 0.112, 0.178), (0.060, 0.036, 0.130)),
        3: ((0.030, 0.108, 0.290), (0.090, 0.132, 0.200), (0.132, 0.000, 0.152)),
        4: ((0.032, 0.105, 0.322), (0.112, 0.140, 0.296), (0.166, 0.000, 0.272)),
        5: ((0.032, 0.104, 0.352), (0.112, 0.136, 0.392), (0.162, 0.000, 0.446))}
WALKING, CLAWED = (3, 4, 5), (1, 2, 3)
#                          corner      thickness at both ends
PIECES = {"leg_upper": ((262, 74), 0.0135, 0.0110), "leg_lower": ((322, 74), 0.0110, 0.0052), "claw_upper": ((262, 82), 0.0125, 0.0105), "claw_lower": ((322, 82), 0.0110, 0.0085)}
LEG_ROWS = 4


def add_roof(mesh, corner, a, b, over, sizes, rows, island, mirrored=True, far=False):
    """One piece of a leg from a to b, points in shares; the texture runs from the ridge down either side."""
    (x, y), (thick, thin) = corner, sizes
    along = unit(b - a)
    over = unit(over - along * np.dot(over, along))
    side = np.cross(along, over)
    length = np.linalg.norm(b - a)
    flat = [(0, 0), (length, 0), (length, 1), (0, 1)]
    uvs = [(x + p * DENSITY, y + q * rows) for p, q in flat]
    if far:  # one sheet, turned so that it is broad for whoever looks at the flank, from level or from above
        tilted = unit(over + 0.5 * side) if island.endswith("upper") else unit(side + 0.2 * over)
        mesh.add([place(*p) for p in (a + thick * tilted, b + thin * tilted, b - thin * tilted, a - thick * tilted)], uvs, outward=(0, 1, 0), island=island, mirrored=True)
        return
    for way in (1, -1):
        def edge(p, size):
            return p + 0.6 * size * over, p - 0.6 * size * over + way * 0.62 * size * side
        (ra, la), (rb, lb) = edge(a, thick), edge(b, thin)
        mesh.add([place(*p) for p in (ra, rb, lb, la)], uvs, outward=way * side + 0.4 * over, island=island, attrs=flat, mirrored=mirrored or way < 0)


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
        far = np.linalg.norm(way)
        longest = 0.999 * (self.thigh + self.shin)
        assert far < longest or self.number not in WALKING, f"{self.name} is too short for this step: it would slide"
        far = min(far, longest)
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
    kind = "claw" if leg.number < 3 else "leg"
    hip, knee, foot = leg.points
    first = leg.side > 0 and leg.number in (2, 5)
    slim = 0.85 if leg.number == 1 else 1.0
    upper, lower = model.bone(leg.name, "body", leg.hip), model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    far_upper, far_lower = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()
    outer = unit(np.array([leg.side * 0.9, 0.45, 0.0]))
    for mesh, simple, name, a, b, over in ((upper, far_upper, f"{kind}_upper", hip, knee, np.array([0, 1.0, 0])), (lower, far_lower, f"{kind}_lower", knee, foot, outer)):
        corner, *sizes = PIECES[name]
        sizes = [slim * t for t in sizes]
        reach = a - 0.004 * unit(b - a)
        end = b - 0.024 * unit(b - a) if leg.number == 3 and mesh is lower else b      # its claw stands on the ground
        add_roof(mesh, corner, reach, end, over, sizes, LEG_ROWS, name, mirrored=not first)
        add_roof(simple, corner, reach, b, over, [0.85 * t for t in sizes], LEG_ROWS, name, far=True)
    if leg.number in CLAWED:  # small slim pincers, slightly open
        along = unit(foot - knee)
        root = foot - (0.028 if leg.number == 3 else 0.004) * along
        reach = 0.028 if leg.number == 3 else 0.034
        (x, y), _, thick = PIECES[f"{kind}_lower"]
        for way in (1, -1):
            across = way * unit(np.cross(along, (leg.side, 0, 0)))
            tip = root + reach * along + 0.0050 * across
            points = [root + 0.62 * thick * across, tip + 0.0008 * across, tip - 0.0026 * across, root - 0.0005 * across]
            at = np.linalg.norm(root - knee)
            flat = [(at, 0), (at + reach, 0), (at + reach, 1), (at, 1)]
            lower.add([place(*p) for p in points], [(x + p * DENSITY, y + q * LEG_ROWS) for p, q in flat], outward=(leg.side, 0, 0), island=f"{kind}_lower", attrs=flat,
                      mirrored=not first or way < 0)


#               bone      root: s, y, x
PLEOPODS = {1: ("tail_1", 0.418, 0.107, 0.037), 2: ("tail_1", 0.488, 0.107, 0.037), 3: ("tail_2", 0.560, 0.107, 0.035), 4: ("tail_2", 0.630, 0.110, 0.032), 5: ("tail_3", 0.692, 0.116, 0.028)}
STEM = 0.044


def add_pleopod(mesh, number, side, far=False):
    """A stout root with two long feathery blades, slanting backwards."""
    _, s, y, x = PLEOPODS[number]
    size = (1.0, 1.0, 0.98, 0.92, 0.84)[number - 1]
    root, along = np.array([side * x, y, s]), unit((side * 0.22, -1.0, 0.62))
    back = unit(np.array([0, 0.62, 1.0]))
    knee = root + size * STEM * along
    first = number == 1 and side > 0
    down = unit(along + (side * 0.05, 0, 0.30))
    if far:
        add_leaf(mesh, "blade_0", root + 0.026 * along, along, back, size * 0.084, -0.011, 0.015, True, outward=(side, 0, 0))
        return
    add_roof(mesh, SHEETS["basis"][0], root, knee, np.array([side, 0, 0.0]), (0.0175 * size, 0.0125 * size), 6, "basis", mirrored=not first)
    add_leaf(mesh, "blade_0", knee - 0.004 * along, down, back, size * 0.082, -0.010, 0.014, not first, fold=0.004, outward=(side, 0, 0))
    add_leaf(mesh, "blade_1", knee - 0.004 * along - (side * 0.008, 0, 0), along - (side * 0.12, 0, 0.12), back, size * 0.066, -0.010, 0.010, not first, outward=(side, 0, 0))


def add_tail_fan(mesh, far=False):
    if not far:
        for side in (1, -1):  # telson: a pointed roof over the blades
            corners = [(0.822, 0.0, 0.178), (0.945, 0.0, 0.136), (0.945, 0.0028, 0.133), (0.822, 0.0160, 0.160)]
            mesh.add([place(side * x, y, s) for s, x, y in corners], [spot("telson", s, -x * 1.35) for s, x, y in corners], outward=(side * 0.5, 1, 0), island="telson",
                     attrs=[(s, x) for s, x, _ in corners], mirrored=side < 0)
    for side in (1, -1):
        for number, (turn, drop, length) in enumerate(((0.13, 0.0, 0.158), (0.36, -0.007, 0.172))):
            along = (side * turn, -0.24, 1.0)
            half = 0.022 if number == 0 else 0.024
            add_leaf(mesh, f"uropod_{number}", (side * 0.010, 0.156 + drop, 0.826), along, (side * 1.0, -0.45, 0), length, -half, half, side < 0 or far,
                     fold=0.0 if far else 0.005, outward=(side * 0.4, 1, 0))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", place(*PIVOTS["body"]))
    for name, parent in (("tail_1", "body"), ("tail_2", "tail_1"), ("tail_3", "tail_2"), ("tail_fan", "tail_3")):
        model.bone(name, parent, place(*PIVOTS[name]))
    for name in PIVOTS:
        model.far[name] = Mesh()
    add_skin(body, CARAPACE)
    snout = ring(*CARAPACE[0])
    x, y = CORNERS["body"][0] + (CARAPACE[0][0] + 0.002) * DENSITY, CORNERS["body"][1] - 14
    for upper, lower in ((0, 1), (1, 3), (3, 4)):     # closes the front
        corners = [snout[upper], snout[lower], (-snout[lower][0], *snout[lower][1:]), (-snout[upper][0], *snout[upper][1:])]
        body.add([place(*p) for p in corners], [(x + 5 * (i in (1, 2)), y + 5 * (i > 1)) for i in range(4)], outward=(0, 0, -1), island="body", mirrored=True)
    # the stout first segments of the antennules, which fill the trough between the antennal scales
    add_roof(body, SHEETS["peduncle"][0], np.array([0, 0.216, 0.140]), np.array([0, 0.234, 0.040]), np.array([0, 1.0, 0]), (0.034, 0.016), 6, "peduncle")
    for number, (owner, plate) in enumerate(zip(OWNERS, PLATES)):
        add_skin(model.mesh(owner), plate, skirt=number < 5)
        if number in (0, 2, 4):
            add_collar(model.mesh(owner), plate[0], PIVOTS[owner], 0.036, 0.012)
    add_tail_fan(model.mesh("tail_fan"))
    add_skin(model.far["body"], [CARAPACE[0], CARAPACE[2], CARAPACE[4]], far=True)
    add_skin(model.far["tail_1"], [PLATES[0][0], PLATES[1][1]], far=True)
    add_skin(model.far["tail_2"], [PLATES[2][0], PLATES[3][1]], far=True)
    add_skin(model.far["tail_3"], [PLATES[4][0], PLATES[5][2]], far=True)
    add_tail_fan(model.far["tail_fan"], far=True)
    for far in (False, True):
        mesh = model.far["body"] if far else body
        add_rostrum(mesh, far)
        for _, side in SIDES:
            add_scale(mesh, side, far)
            if not far:
                root = np.array([side * 0.018, 0.190, 0.142])
                add_roof(mesh, SHEETS["peduncle"][0], root, np.array([side * 0.036, 0.190, 0.095]), np.array([0, 1.0, 0]), (0.026, 0.013), 6, "peduncle", mirrored=side < 0)
                for across in ((side * 0.4, 1.0, 0), (side * 1.0, -0.4, 0)):
                    add_leaf(mesh, "maxilliped", (side * 0.013, 0.142, 0.218), (side * 0.06, -0.22, -1.0), across, 0.150, -0.012, 0.012, side < 0 or across[1] < 0, outward=(side, 0.1, 0))
    for word, side in SIDES:
        eye = model.bone(f"eye_{word}", "body", place(*(EYE_ROOT * (side, 1, 1))))
        add_eye(eye, side)
        add_eye(model.far.setdefault(f"eye_{word}", Mesh()), side, far=True)
        path, bend = flipped(ANTENNA, side), ANTENNA_BEND
        lean = side * 18
        base = model.bone(f"antenna_{word}", "body", place(*path[0]))
        tip = model.bone(f"antenna_{word}_tip", f"antenna_{word}", place(*path[bend]))
        widths = (0.0100, 0.0092, 0.0086, 0.0080, 0.0074, 0.0066, 0.0058, 0.0046)
        done = add_thread(base, "antenna", path[:bend + 1], widths[:bend + 1], lean, side < 0)
        add_thread(tip, "antenna", path[bend:], widths[bend:], lean, side < 0, start=done)
        base_far, tip_far = model.far[f"antenna_{word}"], model.far[f"antenna_{word}_tip"] = Mesh(), Mesh()
        add_thread(base_far, "antenna", [path[0], path[2], path[bend]], (0.012, 0.012, 0.012), lean, True, far=True)
        add_thread(tip_far, "antenna", [path[bend], path[4], path[6], path[7]], (0.012, 0.011, 0.010, 0.009), lean, True, start=done, far=True)
        small = model.bone(f"antennules_{word}", "body", place(*flipped(ANTENNULES[0], side)[0]))
        small_far = model.far[f"antennules_{word}"] = Mesh()
        for i, points in enumerate(ANTENNULES):
            points = flipped(points, side)
            add_thread(small, f"antennule_{i}", points, (0.0095, 0.0075, 0.0050), lean, side < 0)
        add_thread(small_far, "antennule_0", [points[0], points[-1]], (0.010, 0.008), lean, True, far=True)
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side))
    for number, (parent, s, y, _) in PLEOPODS.items():
        for far in (False, True):
            name = f"pleopods_{number}"
            mesh = model.far.setdefault(name, Mesh()) if far else model.bone(name, parent, place(0, y, s))
            for _, side in SIDES:
                add_pleopod(mesh, number, side, far)
    return model


# ---------------------------------------------------------------------------------------------
# Painting. Positions on the body are (s, q): q runs from the middle of the back (0) to the lower edge (1).

BLACK, PALE, RED, RUST = (38, 35, 34), (226, 206, 152), (158, 50, 38), (112, 56, 46)
#        pale band at s on the back, half its width, how far down it stays whole, strength
BANDS = [(0.176, 0.0045, 0.30, 0.55), (0.282, 0.0060, 0.42, 0.80), (0.372, 0.0085, 0.72, 1.0), (0.482, 0.0065, 0.62, 1.0), (0.556, 0.0070, 0.62, 1.0), (0.630, 0.0065, 0.62, 1.0),
         (0.692, 0.0065, 0.62, 1.0), (0.797, 0.0095, 0.80, 1.0)]
#        nearly black bands, the same
SHADES = [(0.330, 0.018, 0.45, 0.35), (0.410, 0.016, 0.55, 0.60), (0.448, 0.007, 0.80, 0.55), (0.512, 0.014, 0.75, 0.85), (0.588, 0.015, 0.75, 0.85), (0.656, 0.013, 0.75, 0.85), (0.715, 0.012, 0.80, 0.85),
          (0.762, 0.015, 0.80, 0.75), (0.826, 0.010, 0.90, 0.80)]
#          furrows of the carapace, (s, q) from front to back
FURROWS = [([(0.135, 0.50), (0.170, 0.44), (0.205, 0.47), (0.232, 0.40), (0.250, 0.30)], 0.65), ([(0.165, 0.62), (0.205, 0.58), (0.240, 0.62), (0.285, 0.60)], 0.55), ([(0.150, 0.28), (0.200, 0.24), (0.262, 0.20)], 0.4)]
GIRTH = 0.18
HEMS = [plate[-1][0] for plate in PLATES]


def scallop(s):
    """How far down, 0 to 1, the free sides of the plates hang: each ends in a rounded lobe."""
    reach = np.ones_like(s)
    for plate in PLATES[:5]:
        a, b = plate[0][0] + 0.003, plate[-1][0]
        here = (s >= a - 0.003) & (s <= b)
        share = np.clip((s - a) / (b - a), 0, 1)
        reach = np.where(here, np.sqrt(np.clip(1 - np.abs(2 * share - 1) ** 2.6, 0, 1)), reach)
    return reach


def paint_body(attrs):
    s, q, hang = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    cloud = noise(s * 42, q * 7, 3)
    fine = noise(s * 130, q * 22, 5)
    colour = ramp(q + 0.12 * (cloud - 0.5), [0.0, 0.25, 0.55, 0.85, 1.0], [(74, 70, 57), (88, 88, 73), (108, 114, 96), (124, 126, 108), (136, 130, 112)])
    colour = mix(colour, (74, 88, 88), 0.45 * step(0.45, 0.75, noise(s * 26 + 9, q * 5, 11)))
    colour = mix(colour, (140, 136, 106), 0.30 * step(0.55, 0.85, fine))
    colour = mix(colour, (50, 48, 42), 0.28 * step(0.45, 0.15, fine))
    # the stomach region is darker and greener, the gill cover smooth and lighter
    colour = mix(colour, (66, 72, 50), 0.45 * step(0.075, 0.02, np.hypot((s - 0.235) * 0.7, (q - 0.38) * GIRTH)))
    wave = 0.006 * (noise(q * 4, s * 9, 7) - 0.5)
    for bands, tone in ((SHADES, BLACK), (BANDS, PALE)):
        for at, half, whole, strength in bands:
            lean = 0.010 * q ** 2 if at > 0.39 else -0.006 * q
            away = np.abs(s + wave - at - lean)
            depth = step(whole + 0.28, whole - 0.05, q + 0.5 * (noise(s * 90, q * 14, 13) - 0.5))
            narrow = half * (1 - 0.35 * step(0.3, 0.9, q))
            colour = mix(colour, tone, strength * depth * step(narrow + 0.0022, narrow - 0.0008, away))
    # each plate ends in a thin dark hem with a paler line before it, and throws a soft shadow on the next
    for hem in (0.386, *HEMS):
        colour = mix(colour, (38, 34, 32), 0.55 * step(0.0034, 0.0012, np.abs(s - hem + 0.001)))
        colour = mix(colour, (42, 42, 38), 0.40 * step(0.014, 0.0, s - hem) * (s > hem))
    for points, strength in FURROWS:
        away, _ = polyline_distance(s, q * GIRTH, [(a, b * GIRTH) for a, b in points])
        colour = mix(colour, (44, 44, 36), strength * step(1.9, 0.5, away * DENSITY))
        light, _ = polyline_distance(s, q * GIRTH, [(a + 0.003, b * GIRTH + 0.0065) for a, b in points])
        colour = mix(colour, (164, 160, 126), 0.40 * strength * step(1.6, 0.4, light * DENSITY))
    # pale blots low on the plates, where the swimming legs are hinged
    for plate in PLATES[:5]:
        at = 0.45 * plate[0][0] + 0.55 * plate[-1][0]
        colour = mix(colour, (206, 194, 158), 0.60 * step(1.0, 0.45, np.hypot((s - at) / 0.017, (q - 0.80) / 0.085)))
    colour = mix(colour, (150, 92, 70), 0.55 * step(0.93, 0.98, q) * (s < 0.386))    # lower edge of the gill cover
    colour = mix(colour, (132, 72, 56), 0.45 * step(0.55, 1.0, hang))
    reach = scallop(s)
    return colour, (hang <= 0.02) | (hang < 0.12 + 0.88 * reach)


def paint_belly(attrs):
    x, s = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (156, 146, 122.0)), (122, 110, 92), noise(x * 60, s * 60, 31))
    for at in (0.228, 0.258, 0.290, 0.322, 0.352, 0.418, 0.488, 0.560, 0.630, 0.692):
        colour = mix(colour, (96, 60, 50), 0.55 * step(2.2, 0.8, np.abs(s - at) * DENSITY))
    return mix(colour, (104, 90, 76), 0.5 * step(0.007, 0.0, x))


TEETH_ABOVE, TEETH_BELOW = (0.226, 0.194, 0.165, 0.138, 0.112, 0.087, 0.062), (0.082, 0.058, 0.036)


def saw(s, teeth, length):
    """Height 0 to 1 of teeth that lean forwards: steep in front, sloping behind."""
    height = np.zeros_like(s)
    for at in teeth:
        height = np.maximum(height, np.where((s >= at) & (s < at + length), 1 - (s - at) / length, 0))
    return height


def paint_rostrum(attrs):
    s, y = attrs[..., 0], attrs[..., 1]
    over = y - rostrum_y(s)
    top = np.interp(s, (0, 0.02, 0.07, 0.17, 0.27), (0.0015, 0.0035, 0.0060, 0.0065, 0.001))
    low = np.interp(s, (0, 0.02, 0.07, 0.13, 0.27), (0.0020, 0.0045, 0.0085, 0.0130, 0.016))
    shape = (over < top + 0.0085 * saw(s, TEETH_ABOVE, 0.024)) & (over > -low - 0.0055 * saw(s, TEETH_BELOW, 0.017)) & (s >= 0)
    colour = ramp(over, (-0.014, -0.004, 0.001, 0.008), [(170, 150, 112), (134, 112, 84), (92, 68, 54), (70, 52, 44)])
    colour = mix(colour, RED, 0.55 * step(1.3, 0.5, np.abs(over + 0.0015) * DENSITY))
    colour = mix(colour, (44, 38, 36), 0.75 * (over > top))
    return mix(colour, (188, 164, 122), 0.6 * step(0.045, 0.0, s)), shape


def paint_ridge(attrs):
    s, x = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (84, 68, 54.0)), (104, 96, 72), step(0.002, 0.010, x) * step(0.10, 0.15, s))
    return mix(colour, (58, 48, 42), 0.6 * step(1.2, 0.4, np.abs(x - 0.0065) * DENSITY))


def paint_scale(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    share = np.clip(p / 0.159, 0, 1)
    shape = (np.abs(q + 0.024) < 0.0265 * (1 - np.clip((share - 0.62) / 0.40, 0, 1) ** 2.4)) & (p < 0.1585)
    colour = ramp(-q + 0.006 * (noise(p * 60, q * 90, 51) - 0.5), (0, 0.010, 0.022, 0.034, 0.050), [(120, 104, 78), (148, 130, 96), (104, 78, 62), (176, 146, 108), (142, 104, 80)])
    colour = mix(colour, (56, 46, 42), 0.75 * step(1.3, 0.5, np.abs(q + 0.0255) * DENSITY))
    colour = mix(colour, (70, 60, 50), 0.8 * step(0.050, 0.012, p))
    colour = mix(colour, (74, 58, 50), 0.6 * step(0.012, 0.004, np.abs(p - 0.075 - 0.3 * q)))
    return mix(colour, (196, 132, 82), 0.7 * step(0.128, 0.156, p)), shape


def leaf(p, q, length, half, blunt=2.6, foot=0.35):
    """Inside a leaf with a rounded end."""
    share = np.clip(p / length, 0, 1)
    return np.abs(q) < half * np.minimum(1, foot + 2.4 * share) * (1 - share ** (blunt * 2)) ** (1 / blunt)


def paint_uropod(attrs, outer):
    """Dark, with a yellow band across and a red fringe; the stiff outer edge is yellow at its root."""
    p, q = attrs[..., 0], attrs[..., 1]
    length, half = (0.170, 0.0235) if outer else (0.156, 0.0215)
    shape = leaf(p, q, length, half, 1.9, 0.36)
    ragged = 0.012 * (noise(q * 260, p * 20, 61) - 0.5)
    colour = mix(np.full((*p.shape, 3), (62, 56, 54.0)), (40, 38, 42), step(0.03, 0.09, p))
    colour = mix(colour, (100, 84, 62), 0.6 * step(1.1, 0.4, np.abs(q) * DENSITY))
    colour = mix(colour, PALE, 0.95 * step(0.0150, 0.0115, np.abs(p + ragged - 0.62 * length + 0.10 * np.abs(q))))
    if outer:
        colour = mix(colour, (208, 176, 104), 0.9 * step(-0.55, -0.72, -q / (half * np.minimum(1, 0.36 + 2.4 * p / length))) * (p < 0.60 * length))
    colour = mix(colour, (78, 34, 38), 0.75 * step(0.74 * length, 0.80 * length, p))
    edge = ~leaf(p + 0.0055, q, length, half - 0.0032, 1.9, 0.36)
    colour = mix(colour, RED, 0.85 * edge * (p > 0.55 * length))
    return mix(colour, (190, 160, 104), 0.7 * (p < 0.014)), shape


def paint_telson(attrs):
    s, x = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*s.shape, 3), (72, 64, 56.0)), (44, 40, 40), step(0.004, 0.0, np.abs(x - 0.005)))
    colour = mix(colour, PALE, 0.80 * step(0.0125, 0.0095, np.abs(s - 0.880) + 0.7 * np.abs(x)))
    return mix(colour, (120, 48, 40), 0.7 * step(0.918, 0.940, s))


def paint_blade(attrs, length, half, middle):
    p, q = attrs[..., 0], attrs[..., 1] - middle
    shape = leaf(p, q, length, half, 1.7, 0.45)
    colour = ramp(p / length, (0, 0.3, 0.7, 1), [(170, 120, 92), (122, 62, 52), (110, 44, 42), (142, 48, 40)])
    colour = mix(colour, (72, 36, 38), 0.7 * step(1.1, 0.4, np.abs(q) * DENSITY) * (p < 0.85 * length))
    hairs = np.floor(p * DENSITY) % 2 == 0
    rim = np.abs(q) > half * 0.62
    return mix(colour, (178, 74, 54), 0.55 * rim * np.where(hairs, 1.0, 0.45)), shape


def paint_basis(attrs):
    """Yellow above, a blue spot below it, then a pale joint."""
    p, q = attrs[..., 0], attrs[..., 1]
    colour = ramp(p, (0, 0.022, 0.0245, 0.026, 0.032, 0.035, 0.040, 0.044), [(214, 182, 100), (218, 186, 104), (120, 110, 92), (56, 92, 132), (58, 90, 126), (92, 62, 58), (150, 104, 82), (200, 164, 118)])
    return colour * (1.04 - 0.16 * q)[..., None]


def paint_maxilliped(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    shape = np.abs(q) < np.interp(p, (0, 0.10, 0.150), (0.0070, 0.0062, 0.0022))
    shape |= (np.floor(p * DENSITY) % 3 == 0) & (np.abs(q) < 0.0100) & (p > 0.05) & (p < 0.135)  # its hairs
    colour = mix(np.full((*p.shape, 3), (116, 88, 72.0)), (66, 48, 44), 0.8 * step(1.1, 0.4, np.abs(q) * DENSITY))
    for at in (0.052, 0.100):
        colour = mix(colour, (190, 156, 112), 0.7 * step(2.0, 1.0, np.abs(p - at) * DENSITY))
    return mix(colour, (140, 84, 58), 0.6 * (np.abs(q) > 0.0062)), shape


def paint_peduncle(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    colour = ramp(p, (0, 0.020, 0.024, 0.030, 0.075), [(90, 84, 66), (120, 112, 88), (56, 48, 44), (150, 130, 98), (104, 82, 64)])
    return colour * (1.04 - 0.18 * q)[..., None]


def paint_leg(attrs, joints, end):
    """Brownish red with pale joints and orange toes."""
    p, q = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*p.shape, 3), np.array(RUST, float)), (146, 92, 74), 0.55 * (1 - q))
    colour = mix(colour, (84, 52, 52), 0.5 * step(0.40, 0.75, noise(p * 60, q * 2, 41)))
    if end:
        colour = mix(colour, (198, 122, 66), 0.85 * step(end - 0.060, end - 0.018, p))
    for at in joints:
        colour = mix(colour, (70, 40, 38), 0.55 * step(4.2, 2.6, np.abs(p - at) * DENSITY))
        colour = mix(colour, (208, 172, 124), 0.85 * step(2.2, 1.2, np.abs(p - at) * DENSITY))
    return colour


def paint_thread(attrs, root, middle, tip, length):
    """Softly ringed, dark and red at the root."""
    p, q = attrs[..., 0], attrs[..., 1]
    colour = ramp(p / length, (0, 0.12, 0.5, 1), [root, root, middle, tip])
    return colour * np.where(np.floor(p * DENSITY / 6) % 3 == 0, 1.22, 0.96)[..., None]


SOLID = {"belly": paint_belly, "ridge": paint_ridge, "telson": paint_telson, "basis": paint_basis, "peduncle": paint_peduncle,
         "leg_upper": lambda m: paint_leg(m, (0.028,), 0), "leg_lower": lambda m: paint_leg(m, (0.0, 0.048), 0.158),
         "claw_upper": lambda m: paint_leg(m, (0.028,), 0), "claw_lower": lambda m: paint_leg(m, (0.0, 0.040), 0.124),
         "antenna": lambda m: paint_thread(m, (112, 60, 46), (128, 84, 60), (146, 110, 80), 1.35),
         "antennule_0": lambda m: paint_thread(m, (112, 74, 58), (138, 100, 74), (160, 124, 92), 0.14), "antennule_1": lambda m: paint_thread(m, (112, 74, 58), (138, 100, 74), (160, 124, 92), 0.14)}
CUT = {"rostrum": paint_rostrum, "scale": paint_scale, "uropod_0": lambda m: paint_uropod(m, False), "uropod_1": lambda m: paint_uropod(m, True),
       "blade_0": lambda m: paint_blade(m, 0.080, 0.0112, 0.002), "blade_1": lambda m: paint_blade(m, 0.064, 0.0088, 0.0), "maxilliped": paint_maxilliped}


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = EYE_CORNER
    rows = ramp(np.arange(14), (0, 3, 6, 9, 14), [(112, 92, 70), (88, 74, 62), (58, 50, 48), (40, 36, 40), (52, 46, 48)])
    for u in (x, x + EYE_GLINT):
        colour[y - 1:y + 15, u - 1:u + 7] = rows[[0, *range(14), 13]][:, None]
        alpha[y - 1:y + 15, u - 1:u + 7] = True
    colour[y + 5:y + 7, x + EYE_GLINT + 2:x + EYE_GLINT + 4] = (128, 116, 106)  # so that the eye does not look like a hole
    x, y = STALK_CORNER
    colour[y - 1:y + 10, x - 1:x + 6] = ramp(np.arange(11), (0, 3, 6, 10), [(84, 70, 56), (124, 104, 76), (176, 146, 102), (92, 70, 56)])[:, None]
    alpha[y - 1:y + 10, x - 1:x + 6] = True
    mask, attrs = paintkit.bake(model.faces(), "body", WIDTH, HEIGHT)
    part, shape = np.zeros_like(colour), np.zeros_like(mask)
    part[mask], shape[mask] = paint_body(attrs[mask])
    part, wide = paintkit.bleed(part, mask, 2)
    gaps = mask & ~shape
    shape = wide & ~gaps & ~(paintkit.grow(gaps, 2) & ~mask)     # nothing is spread across the notches between two plates
    colour[shape], alpha = part[shape], alpha | shape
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

class Pose:
    def __init__(self):
        self.shift, self.turn = np.zeros(3), np.eye(3)
        self.tail = (0, 0, 0, 0)        # how far tail_1, tail_2, tail_3 and the fan are bent down, in degrees
        self.feet, self.legs = {}, {}   # by (number, side): how far a foot is from its resting place, or where thigh and shin point
        self.antennae = {}              # by side: matrices of root and tip
        self.antennules, self.eyes = {}, {}
        self.pleopods = [0] * 5         # how far each pair is swung forwards


def rotations(pose, legs):
    result = {"body": pose.turn}
    for name, degrees in zip(("tail_1", "tail_2", "tail_3", "tail_fan"), pose.tail):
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


SPEED = 0.3                                 # body lengths per second when it walks
STRIDE_TIME, ON_GROUND = 0.7, 0.62
STRIDE = SPEED * STRIDE_TIME * ON_GROUND
SUNK = 0.24                                 # how deep it digs in: its back is then level with the ground, and eyes, beak and feelers look out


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
                if number < 3:
                    legs[number, side] = (0.34 - 0.16 * fold, -0.36 + 0.10 * fold + sway, -0.9), (0.05, -0.62 + 0.40 * fold + sway, -0.75)
                else:
                    back = (number - 3) * 0.28
                    legs[number, side] = (0.55 - 0.33 * fold, -0.30 + 0.20 * fold + sway, -0.62 + back * (1 - 0.7 * fold)), (0.14 - 0.10 * fold, -0.62 + 0.46 * fold + sway, 0.62 + 0.32 * fold)
        return legs

    def idle(phase):
        pose = Pose()
        pose.shift = np.array([0, 0.050 + 0.010 * sine(phase, 1), 0.004 * sine(phase, 1, 90)])
        pose.turn = bend(6 + 1.2 * sine(phase, 1, 60))
        pose.tail = 2 + sine(phase, 1, 90), 3 + 1.2 * sine(phase, 1, 110), 3 + 1.4 * sine(phase, 1, 130), -4 + 2 * sine(phase, 1, 150)
        pose.legs = hang(phase, 0.55)
        pose.pleopods = beat(phase, 4, 20, 8)
        for _, side in SIDES:
            pose.antennae[side] = feel(side, 4 * sine(phase, 1, 60 * side), 3 * sine(phase, 1, 40 + 70 * side), 5 * sine(phase, 1, 70 + 60 * side), 3 * sine(phase, 1, 100 + 70 * side))
            pose.antennules[side] = bend(5 * sine(phase, 2, 70 * side))
        return pose
    clips["idle"] = make_clip(3.0, 72, idle)

    def rest(phase):
        """Stands, and now and then a claw goes down to the ground and up to the mouth."""
        pose = Pose()
        pose.shift = np.array([0.002 * sine(phase, 1), 0.002 * sine(phase, 2, 40), 0.002 * sine(phase, 1, 100)])
        pose.turn = bend(0.5 * sine(phase, 1, 60))
        pose.tail = 0.6 * sine(phase, 1, 90), 0.7 * sine(phase, 1, 110), 0.8 * sine(phase, 1, 130), 1.5 * sine(phase, 1, 150)
        for _, side in SIDES:
            for number, start in ((2, 0.06 if side > 0 else 0.52), (1, 0.30 if side > 0 else 0.76)):
                down, to_mouth = bump(phase, start, start + 0.20), bump((phase - start) % 1, 0.18, 0.40)
                pose.feet[number, side] = (side * (0.008 * down - 0.026 * to_mouth), -0.016 * down + 0.040 * to_mouth, -0.012 * down + 0.030 * to_mouth)
            pose.antennae[side] = feel(side, 6 * sine(phase, 1, 70 * side), 3 * sine(phase, 1, 20 + 80 * side), 6 * sine(phase, 1, 60 + 70 * side), 3 * sine(phase, 2, 90 * side))
            pose.antennules[side] = bend(6 * sine(phase, 3, 80 * side))
            pose.eyes[side] = about((0, side, 0), 5 * sine(phase, 1, 50 * side))
        lift = bump(phase, 0.42, 0.52)
        pose.feet[4, 1] = (0.01 * lift, 0.030 * lift, 0)
        pose.pleopods = [2.5 * sine(phase, 1, 40 * n) for n in range(5)]
        return pose
    clips["rest"] = make_clip(4.0, 96, rest)

    def buried(phase):
        """Dug into the sand over its back. Only eyes and feelers move; what lies in the sand is still."""
        pose = Pose()
        pose.tail = 2, 3, 5, 6
        for _, side in SIDES:
            pose.antennae[side] = feel(side, 5 * sine(phase, 1, 70 * side), 5 + 3 * sine(phase, 1, 20 + 80 * side), 5 * sine(phase, 1, 60 + 70 * side), 2 * sine(phase, 2, 90 * side))
            pose.antennules[side] = bend(4 + 5 * sine(phase, 2, 80 * side))
            pose.eyes[side] = about((0, side, 0), 7 * sine(phase, 1, 60 * side)) @ about((0, 0, side), 4 + 4 * sine(phase, 1, 120))
        return pose
    clips["buried"] = make_clip(4.0, 72, buried, ((0, 0, 0), (0, -SUNK, 0)))

    def crawl(phase):
        """A foot on the ground stays there, so under the body it moves back. Neighbouring legs take turns."""
        pose = Pose()
        pose.shift = np.array([0.002 * sine(phase, 1), 0.002 * sine(phase, 2, 90), 0])
        pose.turn = bend(0.5 * sine(phase, 2, 30))
        pose.tail = 0.6 * sine(phase, 1), 0.7 * sine(phase, 1, 30), 0.8 * sine(phase, 1, 60), 1.2 * sine(phase, 1, 90)
        for _, side in SIDES:
            for number in WALKING:
                at = (phase + 0.5 * ((number + (side > 0)) % 2) + 0.05 * number) % 1.0
                if at < ON_GROUND:
                    along, lift = 2 * at / ON_GROUND - 1, 0.0
                else:
                    share = (at - ON_GROUND) / (1 - ON_GROUND)
                    along, lift = np.cos(np.pi * share), np.sin(np.pi * share)
                centre = {3: 0.022, 4: 0.010, 5: -0.012}[number]
                pose.feet[number, side] = (0, 0.028 * lift, along * STRIDE / 2 + centre)
            for number in (1, 2):
                pose.feet[number, side] = (0, 0.006 + 0.006 * sine(phase, 1, 90 * side + 60 * number), 0.010 * sine(phase, 1, 90 * side + 60 + 60 * number))
            pose.antennae[side] = feel(side, 2 * sine(phase, 1, 90 * side), 1.5 * sine(phase, 1), 2 * sine(phase, 1, 60 + 90 * side), 1.5 * sine(phase, 1, 60))
            pose.antennules[side] = bend(2.5 * sine(phase, 1, 90 * side))
        pose.pleopods = [3 * sine(phase, 1, 50 * n) for n in range(5)]
        return pose
    clips["crawl"] = make_clip(STRIDE_TIME, 50, crawl)

    def swim(strokes, reach, inwards):
        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0, 0.004 * sine(phase, 1), 0])
            pose.turn = bend(-1 + 0.8 * sine(phase, 1, 60))
            pose.tail = -1 + 0.8 * sine(phase, 1, 60), -3 + 1.0 * sine(phase, 1, 80), -4 + 1.2 * sine(phase, 1, 100), -3 + 2 * sine(phase, 1, 120)
            pose.legs = hang(phase, 1.0)
            pose.pleopods = beat(phase, strokes, reach, 10)
            for _, side in SIDES:
                pose.antennae[side] = feel(side, inwards, -3 + 1.5 * sine(phase, 1, 60 * side), inwards + 2 * sine(phase, 1, 90 + 40 * side), -4 + 2 * sine(phase, 1, 100 + 60 * side))
                pose.antennules[side] = bend(-4 + 2 * sine(phase, 1, 70 * side))
            return pose
        return pose_at
    clips["swim"] = make_clip(1.2, 72, swim(4, 32, 3))
    clips["dart"] = make_clip(0.6, 48, swim(4, 38, 4))

    def snap(phase, beats):
        """The abdomen: closes within a third of a beat, opens again in the rest."""
        share = np.interp(phase * beats % 1, (0, 0.36, 1), (0, 1, 0))
        return share ** 2 * (3 - 2 * share)

    def jet(phase):
        pose = Pose()
        curl = snap(phase, 2)
        late = snap((phase - 0.05) % 1, 2)
        pose.shift = np.array([0, 0.05 * curl, 0.03 * curl])
        pose.turn = bend(-3 + 12 * curl)
        pose.tail = -2 + 30 * curl, -4 + 44 * curl, -4 + 46 * curl, -4 + 42 * late
        for _, side in SIDES:
            for number in LEGS:
                sway = 0.05 * sine(phase, 2, 60 * number)
                spread = 0.10 + 0.05 * number
                pose.legs[number, side] = (spread, -0.26 + sway, -1.0), (0.05, -0.16 - 0.02 * number + sway, -1.0)
            pose.antennae[side] = feel(side, 0, -10 + 3 * late, -158 + 5 * late, 4 * late)
            pose.antennules[side] = bend(-6 + 5 * late)
        pose.pleopods = [-22 - 6 * curl] * 5
        return pose
    clips["jet"] = make_clip(0.5, 40, jet, ((0, 180, 0), (0, 0, 0)))

    def flop(phase):
        """On its side, the right one below; now and then the tail snaps and throws the animal up a little."""
        pose = Pose()
        curl = max(bump(phase, 0.10, 0.24), bump(phase, 0.24, 0.38), 0.7 * bump(phase, 0.70, 0.84))
        hop = max(bump(phase, 0.12, 0.30), bump(phase, 0.26, 0.44), 0.7 * bump(phase, 0.72, 0.90))
        pose.shift = np.array([-0.045 * hop, 0, 0])
        pose.turn = bend(8 * curl)
        pose.tail = 5 + 24 * curl, 7 + 34 * curl, 8 + 34 * curl, 4 + 30 * curl
        for _, side in SIDES:
            for number in LEGS:
                kick = 0.10 * sine(phase, 3, 70 * number + 40 * side)
                out = 0.02 if side > 0 else 0.10
                back = max(number - 2, 0) * 0.45
                pose.legs[number, side] = (out, -0.72, -0.9 + back + kick), (0.0, -0.75, -0.35 + back - kick)
            pose.antennae[side] = feel(side, 0, (62 if side > 0 else 30) + 2 * sine(phase, 1, 60 * side), 0, (8 if side > 0 else 10) + 2 * sine(phase, 1, 90))
            pose.antennules[side] = about((0, 0, side), 40)
        pose.pleopods = [-10 + 10 * sine(phase, 3, 60 * n) for n in range(5)]
        return pose
    clips["flop"] = make_clip(2.4, 72, flop, ((0, 0, -90), (0.165, 0.070, 0)))
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    prawn = build()
    print(f"{len(prawn.faces())} faces, {prawn.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", prawn.json(bounds=(0.8, 0.5, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(prawn) if args.layout else paint(prawn)))
    check_layout(prawn)
