"""Giant river prawn (Macrobrachium rosenbergii in the broad sense): model, texture and animations.

    python tools/species/giant_river_prawn.py            writes the four asset files
    python tools/species/giant_river_prawn.py --layout   writes a texture that shows the layout instead

A grown one, 22 cm from the tip of the rostrum to the end of the tail fan at real size, 16 units to the block, so 3.52 units.
Feelers and claws reach out ahead of that. It stands on the ground, y = 0, on its last three pairs of legs.

A caridean and no penaeid: a stout round carapace, the second side plate of the abdomen lying over its neighbours on both sides,
the first pair of legs thin and the second the great arms. The usual bones hold females and small males, whose arms measure 0.62 of
the body; those ending in `_male` the arms of a large male, 1.33 of the body. As its joints lie elsewhere, it has bones of its own
from the elbow on, `great_...`, which are empty in a female. Its shoulder and all else are shared.

All measures below are shares of the length: x to the side, y up, and s from the tip of the rostrum backwards; `place` turns
them into units of the model. The animations say where the feet are; `Leg.solve` finds the joints.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "giant_river_prawn"
WIDTH, HEIGHT = 512, 256
SIZE = 3.52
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
    """Turns what lies behind a joint down, or the front of the body up."""
    return about((1, 0, 0), degrees)


def bump(phase, start, end):
    """Rises from 0 to 1 and falls back between two moments."""
    return np.sin(np.pi * np.clip((phase - start) / (end - start), 0, 1)) ** 2


def flipped(p, side):
    return np.asarray(p, float) * (side, 1, 1)


# ---------------------------------------------------------------------------------------------
# Body. Each ring is the right half of a section: middle of the back, two points of the shoulder, flank, lower flank, lower edge.

#             s      top    bottom  half width, sharpness of the back
CARAPACE = [(0.165, 0.262, 0.200, 0.026, 0.5), (0.200, 0.267, 0.166, 0.046, 0.5), (0.265, 0.271, 0.128, 0.068, 0.3), (0.360, 0.269, 0.103, 0.080, 0.1),
            (0.465, 0.262, 0.096, 0.081, 0.0), (0.530, 0.252, 0.118, 0.073, 0.0)]
# Plates of the abdomen. The front of each lies inside the one before it, its hind edge stands out over the next.
PLATES = [[(0.518, 0.247, 0.112, 0.0655, 0.0), (0.574, 0.257, 0.108, 0.0700, 0.0)],
          [(0.568, 0.252, 0.112, 0.0665, 0.0), (0.640, 0.259, 0.108, 0.0700, 0.0)],
          [(0.634, 0.254, 0.098, 0.0650, 0.0), (0.712, 0.249, 0.094, 0.0645, 0.0)],
          [(0.706, 0.243, 0.100, 0.0595, 0.0), (0.768, 0.226, 0.096, 0.0565, 0.1)],
          [(0.762, 0.220, 0.100, 0.0510, 0.1), (0.818, 0.200, 0.092, 0.0480, 0.2)],
          [(0.812, 0.194, 0.104, 0.0420, 0.2), (0.846, 0.180, 0.096, 0.0385, 0.3), (0.880, 0.161, 0.090, 0.0330, 0.3)]]
OWNERS = ("tail_1", "tail_1", "tail_2", "tail_2", "tail_3", "tail_3")
LOBED = (0, 2, 3, 4)    # their sides hang free in lobes; those of the second plate are sheets of their own
PIVOTS = {"body": (0, 0.165, 0.390), "tail_1": (0, 0.205, 0.524), "tail_2": (0, 0.212, 0.637), "tail_3": (0, 0.180, 0.765), "tail_fan": (0, 0.130, 0.872)}
FLANK = 0.180   # the height that lies on a level line of the texture
CORNERS = {"body": (3 - 0.165 * DENSITY, 50), "belly": (3 - 0.165 * DENSITY, 127)}
SKIRT, LAST = 4, 5      # from the first on the sides of a plate hang free over the root of the swimming legs


def ring(s, top, bottom, half, keel):
    high = top - bottom
    return [(0, top, s), ((0.44 - 0.14 * keel) * half, top - (0.040 + 0.03 * keel) * high, s), ((0.79 - 0.12 * keel) * half, top - (0.165 + 0.04 * keel) * high, s),
            (half, top - 0.50 * high, s), (0.96 * half, bottom + 0.16 * high, s), (0.72 * half, bottom, s)]


def lay(points):
    """The ring on the texture: along the body as from the side, around it unrolled. Also how far round each point is, 0 to 1."""
    points = np.array(points)
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points[:, :2], axis=0).T))])
    v = FLANK - points[3, 1] + arc - arc[3]
    return [(CORNERS["body"][0] + s * DENSITY, CORNERS["body"][1] + a * DENSITY) for (_, _, s), a in zip(points, v)], arc / arc[-1]


def add_skin(mesh, stations, skirt=False, far=False):
    rings = [ring(*station) for station in stations]
    picked = (0, 2, 3, 5) if far else range(6)
    floor = SKIRT if skirt and not far else LAST
    for r0, r1 in zip(rings, rings[1:]):
        (uv0, q0), (uv1, q1) = lay(r0), lay(r1)
        middle = np.mean([place(*r0[0]), place(*r1[0]), place(0, *r0[LAST][1:]), place(0, *r1[LAST][1:])], axis=0)
        for k, m in zip(picked, list(picked)[1:]):
            hang = [float(skirt and j == LAST) for j in (k, k, m, m)]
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
    for a, b in ((0, 2), (2, 3), (3, 4)):
        for side in (1, -1):
            mesh.add([place(*p) * (side, 1, 1) for p in (front[a], back[a], back[b], front[b])], [uv_front[a], uv_back[a], uv_back[b], uv_front[b]],
                     inside=place(*pivot), island="body", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Flat parts, most of them cut out of their sheet by the texture. `SHEETS` says where the picture lies and where it begins.

#                corner     first values shown there
SHEETS = {"rostrum": ((268, 2), (-0.004, 0.324)), "ridge": ((384, 2), (0.045, 0.0)), "scale": ((456, 2), (0, 0.0)),
          "uropod_0": ((268, 34), (0, 0.030)), "uropod_1": ((324, 34), (0, 0.035)), "telson": ((380, 34), (0.860, 0.0)), "flap": ((440, 34), (0.540, 0.180)),
          "blade_0": ((268, 74), (0, 0.022)), "blade_1": ((302, 74), (0, 0.018)), "basis": ((332, 74), (0, 0.0)), "peduncle": ((352, 74), (0, 0.0)),
          "maxilliped": ((388, 74), (0, 0.013))}


def spot(name, p, q):
    (x, y), (p0, q0) = SHEETS[name]
    return x + (p - p0) * DENSITY, y + (q0 - q) * DENSITY


#                        tip, bent up               low    crest over the eyes, then a keel that fades on the carapace
ROSTRUM_AT, ROSTRUM_Y = (0.0, 0.035, 0.080, 0.130, 0.190, 0.300), (0.300, 0.283, 0.270, 0.266, 0.267, 0.263)


def rostrum_y(s):
    return np.interp(s, ROSTRUM_AT, ROSTRUM_Y)


def add_rostrum(mesh, far=False):
    cuts = (-0.002, 0.040, 0.100, 0.180, 0.300) if not far else (-0.002, 0.080, 0.260)
    for a, b in zip(cuts, cuts[1:]):
        corners = [(a, rostrum_y(a) + 0.013), (b, rostrum_y(b) + 0.017), (b, rostrum_y(b) - 0.021), (a, rostrum_y(a) - 0.012)]
        mesh.add([place(0, y, s) for s, y in corners], [spot("rostrum", s, y) for s, y in corners], outward=(1, 0, 0), island="rostrum", attrs=corners, mirrored=far)
    if not far:  # the ledge along either side of it, which gives it breadth from above and in front
        for side in (1, -1):
            for lower in (False, True):
                corners = [(0.050, 0, 0.2785), (0.235, 0, 0.2690), (0.170, 0.0230, 0.2600), (0.095, 0.0085, 0.2665)]
                if lower:
                    corners = [(0.050, 0, 0.2760), (0.150, 0, 0.2470), (0.165, 0.0215, 0.2590), (0.095, 0.0085, 0.2660)]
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
SCALE = [(0.015, ((0.008, 0.222, 0.180), (0.032, 0.215, 0.180), (0.037, 0.190, 0.180))),
         (0.085, ((0.010, 0.232, 0.110), (0.044, 0.225, 0.110), (0.046, 0.198, 0.110))),
         (0.150, ((0.009, 0.242, 0.045), (0.029, 0.236, 0.045), (0.029, 0.216, 0.045)))]


def add_scale(mesh, side, far=False):
    rows = [[(point, (p, q)) for point, q in zip(points, (0, -0.027, -0.054))] for p, points in SCALE]
    if far:
        rows = [[row[0], row[2]] for row in (rows[0], rows[2])]
    add_sheet(mesh, "scale", rows, side < 0 or far, (0.6, 1, 0), side)


def add_flap(mesh, side, far=False):
    """The broad round side of the second plate, which lies over the one before it and the one behind."""
    a, b = 0.540, 0.668
    rows = [[((x, y, s), (s, y)) for x, y in ((0.0716, 0.184), (0.0712, 0.130), (0.0600, 0.082))] for s in (a, b)]
    if far:
        rows = [[row[0], row[2]] for row in rows]
    add_sheet(mesh, "flap", rows, side < 0 or far, (1, 0, 0), side)


def add_leaf(mesh, name, foot, along, across, length, low, high, mirrored, fold=0.0, outward=(0, 1, 0)):
    """A sheet of a leaf's shape: from `foot`, `length` long, from `low` to `high` across. With `fold` its middle line stands out."""
    foot, along, across = np.array(foot), unit(along), np.array(across, float)
    across = unit(across - along * np.dot(across, along))
    normal = np.cross(along, across)
    normal = normal * np.sign(np.dot(normal, outward) or 1)
    middle = [((low + high) / 2, fold)] if fold else []
    lines = [(low, 0.0), *middle, (high, 0.0)]
    rows = [[(foot + p * along + q * across + up * normal, (p, q)) for q, up in lines] for p in (0, length)]
    add_sheet(mesh, name, rows, mirrored, outward)


# Threads: strips with a fixed number of rows on the texture, so that they never get thinner than a texel.
THREADS = {"antenna": (268, 110, 2, 0.5), "antennule_0": (268, 116, 2, 0.5), "antennule_1": (380, 116, 2, 0.5)}  # corner, rows, share of the density


def add_thread(mesh, name, points, widths, lean, mirrored, start=0.0, far=False):
    """A strip along points. It stands nearly on edge and leans by some degrees, so that it shows from all sides."""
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
        mesh.add([place(*p) for p in space], [(x + a * DENSITY * dense, y + b * rows) for a, b in flat], outward=(0, 1, 0), island=name, attrs=flat, mirrored=mirrored or far)
    return at[-1]


ANTENNA = [(0.036, 0.200, 0.120), (0.056, 0.204, 0.062), (0.110, 0.232, -0.020), (0.215, 0.280, -0.060), (0.345, 0.322, 0.010), (0.445, 0.335, 0.180), (0.495, 0.312, 0.420)]
ANTENNA_BEND = 2
ANTENNULES = [[(0.013, 0.246, 0.105), (0.020, 0.262, 0.010), (0.040, 0.296, -0.120), (0.075, 0.318, -0.290)], [(0.013, 0.240, 0.105), (0.024, 0.244, 0.010), (0.062, 0.250, -0.100), (0.125, 0.238, -0.220)]]

EYE_ROOT, EYE = np.array([0.018, 0.246, 0.172]), np.array([0.0545, 0.2570, 0.150])
EYE_CORNER, STALK_CORNER, EYE_GLINT = (452, 76), (478, 76), 12       # the last is how far beside it the eye with a glint lies


def add_eye(mesh, side, far=False):
    """A big dark ball on a stalk that points outwards and ahead."""
    axis = unit(EYE - EYE_ROOT)
    a = unit(np.cross(axis, (0, 1, 0)))
    b = np.cross(a, axis)
    turns = np.radians(np.arange(6) * 60 + 30 if not far else np.arange(4) * 90 + 45)

    def circle(along, radius):
        return [place(*((EYE + along * axis + radius * (np.cos(t) * a + np.sin(t) * b)) * (side, 1, 1))) for t in turns]
    middle = place(*(EYE * (side, 1, 1)))
    rings = [circle(-0.012, 0.0110), circle(0.001, 0.0175), circle(0.013, 0.0095)] if not far else [circle(-0.010, 0.016), circle(0.010, 0.018)]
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
# Limbs. A tube has rings of three, four or six corners, the first of them the upper edge.

#            corner, rows from the upper edge to the lower one
TUBES = {"leg_upper": (268, 98, 6), "leg_lower": (326, 98, 6), "claw_upper": (397, 98, 6), "claw_lower": (450, 98, 6),
         "male_merus": (3, 158, 18), "male_carpus": (150, 158, 18), "male_palm": (3, 182, 22), "male_finger": (3, 208, 16), "male_thumb": (3, 230, 16),
         "merus": (290, 158, 12), "carpus": (374, 158, 12), "palm": (290, 182, 14), "finger": (290, 208, 10), "thumb": (290, 230, 10)}


def section(point, along, over, high, wide, corners=6):
    over = unit(over - along * np.dot(over, along))
    side = np.cross(along, over)
    if corners == 3:
        shape = [(1, 0), (-0.7, 1), (-0.7, -1)]
    elif corners == 4:
        shape = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    else:
        shape = [(1, 0), (0.55, 0.92), (-0.55, 0.92), (-1, 0), (-0.55, -0.92), (0.55, -0.92)]
    return np.array([point + h * high * over + w * wide * side for h, w in shape])


def add_tube(mesh, island, rings, spots, own, far=False):
    """Skin over rings. `spots` says how far along the limb each lies on the texture; across, the picture runs from the
    upper edge to the lower one, the same on both sides."""
    x, y, rows = TUBES[island]
    n = len(rings[0])
    share = {3: (0, 1, 1), 4: (0, 0.5, 1, 0.5), 6: (0, 0.33, 0.67, 1, 0.67, 0.33)}[n]
    for i in range(len(rings) - 1):
        middle = (rings[i].mean(axis=0) + rings[i + 1].mean(axis=0)) / 2
        for k in range(n):
            m = (k + 1) % n
            q, r = share[k], share[m]
            if q == r == 1:       # the sole of a leg shows the lower rows
                q, r = 0.6, 1.0
            ends = [(i, k, q), (i + 1, k, q), (i + 1, m, r), (i, m, r)]
            mesh.add([place(*rings[a][c]) for a, c, _ in ends], [(x + spots[a] * DENSITY, y + v * rows) for a, _, v in ends], inside=place(*middle), island=island,
                     attrs=[(spots[a], v) for a, _, v in ends], mirrored=bool(not own or far or k >= max(1, n // 2)))


#        hip                    knee                   foot
LEGS = {1: ((0.030, 0.112, 0.300), (0.078, 0.122, 0.190), (0.052, 0.058, 0.085)),
        3: ((0.044, 0.106, 0.375), (0.148, 0.168, 0.305), (0.212, 0.000, 0.245)),
        4: ((0.047, 0.105, 0.418), (0.160, 0.172, 0.420), (0.232, 0.000, 0.430)),
        5: ((0.044, 0.106, 0.460), (0.146, 0.168, 0.545), (0.212, 0.000, 0.625))}
WALKING = (3, 4, 5)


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
        thigh, shin = flipped(thigh, self.side), flipped(shin, self.side)
        return self.turned(thigh, shin, np.cross(thigh, shin))


def add_leg(model, leg):
    kind = "claw" if leg.number == 1 else "leg"
    hip, knee, foot = leg.points
    own = leg.side > 0 and leg.number in (1, 4)
    thick = 0.0066 if leg.number == 1 else 0.0088
    upper, lower = model.bone(leg.name, "body", leg.hip), model.bone(f"{leg.name}_lower", leg.name, leg.knee)
    far_upper, far_lower = model.far[leg.name], model.far[f"{leg.name}_lower"] = Mesh(), Mesh()
    a, b = unit(knee - hip), unit(foot - knee)
    up, outer = np.array([0, 1.0, 0]), np.array([leg.side * 0.9, 0.45, 0.0])
    long, short = np.linalg.norm(foot - knee), np.linalg.norm(knee - hip)
    add_tube(upper, f"{kind}_upper", [section(hip, a, up, 1.15 * thick, 1.1 * thick, 3), section(knee + 0.006 * a, a, up, thick, thick, 3)], (0, short), own)
    middle = knee + 0.62 * long * b + 0.010 * unit(outer - b * np.dot(outer, b))
    if leg.number == 1:
        rings, spots = [section(knee - 0.006 * b, b, outer, thick, thick, 3), section(foot - 0.004 * b, b, outer, 0.95 * thick, 0.9 * thick, 3)], (0, long - 0.004)
    else:
        rings = [section(knee - 0.007 * b, b, outer, 1.05 * thick, 1.05 * thick, 3), section(middle, b, outer, 0.78 * thick, 0.72 * thick, 3), np.repeat([foot], 3, axis=0)]
        spots = (0, 0.62 * long, long)
    add_tube(lower, f"{kind}_lower", rings, spots, own)
    for mesh, name, p, q, over, size in ((far_upper, f"{kind}_upper", hip, knee, up, 1.0), (far_lower, f"{kind}_lower", knee, foot, outer, 0.8)):
        # one sheet, turned so that it is broad for whoever looks at the flank, from level or from above
        along = unit(q - p)
        over = unit(over - along * np.dot(over, along))
        side = np.cross(along, over)
        tilted = unit(over + 0.5 * side) if mesh is far_upper else unit(side + 0.2 * over)
        x, y, rows = TUBES[name]
        length = np.linalg.norm(q - p)
        mesh.add([place(*c) for c in (p + thick * tilted, q + size * thick * tilted, q - size * thick * tilted, p - thick * tilted)],
                 [(x + u * DENSITY, y + v * rows) for u, v in ((0, 0), (length, 0), (length, 1), (0, 1))], outward=(0, 1, 0), island=name, mirrored=True)
    if leg.number == 1:  # tiny slim pincers, slightly open
        x, y, rows = TUBES["claw_lower"]
        for way in (1, -1):
            across = way * unit(np.cross(b, (leg.side, 0, 0)))
            root, tip = foot - 0.004 * b, foot + 0.034 * b + 0.0045 * across
            points = [root + 0.0070 * across, tip + 0.0010 * across, tip - 0.0020 * across, root - 0.0005 * across]
            flat = [(long, 0), (long + 0.034, 0), (long + 0.034, 1), (long, 1)]
            lower.add([place(*p) for p in points], [(x + p * DENSITY, y + q * rows) for p, q in flat], outward=(leg.side, 0, 0), island="claw_lower", attrs=flat, mirrored=not own or way < 0)


# The great arms, for the right side: shoulder, elbow and wrist, where the hand points, and the half thickness of each piece. The
# hand is given in its own plane: along it, towards the animal's middle, half its breadth and half its height.
SHOULDER = (0.046, 0.108, 0.335)
ARMS = {"": {"elbow": (0.152, 0.150, 0.172), "wrist": (0.190, 0.088, 0.024), "hand": (-0.26, -0.15, -1),
             "merus": ((0, 0.0100), (0.3, 0.0105), (1, 0.0115)), "carpus": ((0, 0.0085), (0.90, 0.0125), (1, 0.0090)),
             "palm": ((0, 0, 0.0085, 0.0090), (0.025, 0, 0.0130, 0.0125), (0.142, 0, 0.0145, 0.0130)),
             "finger": ((0.140, -0.0070, 0.0075, 0.0105), (0.195, -0.0085, 0.0060, 0.0075), (0.250, -0.0010, 0, 0)),
             "thumb": ((0.140, 0.0075, 0.0070, 0.0100), (0.195, 0.0100, 0.0055, 0.0070), (0.246, 0.0025, 0, 0)), "hinge": (0.140, 0.008)},
        "male_": {"elbow": (0.302, 0.188, 0.062), "wrist": (0.396, 0.122, -0.268), "hand": (-0.30, -0.10, -1),
                  "merus": ((0, 0.0120), (0.3, 0.0165), (1, 0.0195)), "carpus": ((0, 0.0170), (1, 0.0225)),
                  "palm": ((0, 0, 0.0195, 0.0190), (0.342, 0, 0.0265, 0.0230)),
                  "finger": ((0.338, -0.0125, 0.0130, 0.0185), (0.470, -0.0155, 0.0105, 0.0135), (0.590, -0.0005, 0, 0)),
                  "thumb": ((0.338, 0.0130, 0.0125, 0.0180), (0.470, 0.0185, 0.0100, 0.0130), (0.582, 0.0040, 0, 0)), "hinge": (0.338, 0.014)}}


class Arm:
    """One of the great arms; `kind` is "" for a female and "male_" for a large male."""

    def __init__(self, kind, side):
        self.kind, self.side, self.shape = kind, side, ARMS[kind]
        self.shoulder, self.elbow, self.wrist = (np.array(p) for p in (SHOULDER, self.shape["elbow"], self.shape["wrist"]))
        self.along = unit(self.shape["hand"])
        self.inner = unit(np.array([-1.0, 0.1, 0]) - self.along * np.dot((-1.0, 0.1, 0), self.along))
        self.over = np.cross(self.inner, self.along)
        self.over = self.over if self.over[1] > 0 else -self.over
        word = "right" if side > 0 else "left"
        self.root = f"claw_{word}"
        self.names = [f"{'great' if kind else 'claw'}_{word}_{part}" for part in ("elbow", "hand", "finger")]

    def at(self, a, b, c=0.0):
        """A point of the hand: along it, towards the animal's middle, and up."""
        return self.wrist + a * self.along + b * self.inner + c * self.over

    def pieces(self):
        """Where merus, carpus and hand point, in the space of the model."""
        return [flipped(v, self.side) for v in (self.elbow - self.shoulder, self.wrist - self.elbow, self.along)]


def add_arm(model, kind, side):
    arm, own, shape = Arm(kind, side), side > 0, ARMS[kind]
    up = np.array([0, 1.0, 0])
    if not kind:
        model.bone(arm.root, "body", place(*flipped(arm.shoulder, side)))
    elbow, hand, finger = arm.names
    for name, parent, pivot in ((elbow, arm.root, arm.elbow), (hand, elbow, arm.wrist), (finger, hand, arm.at(*shape["hinge"]))):
        model.bone(name, parent, place(*flipped(pivot, side)))
        # a female lacks the bones of a large male, and the other way round
        (model.far if kind else model.male)[name] = Mesh()
    if kind:
        meshes = [model.male.setdefault(name, Mesh()) for name in (arm.root, elbow, hand, finger)]
    else:
        meshes = [model.mesh(name) for name in (arm.root, elbow, hand, finger)]

    def mirror(rings):
        return [np.array([flipped(p, side) for p in r]) for r in rings]

    def limb(mesh, island, a, b, sizes, corners, far=False):
        length, along = np.linalg.norm(b - a), unit(b - a)
        # both ends reach a little into the joint, which leaves no gap when it bends
        over = [(-0.45 * size if share == 0 else 0.45 * size if share == 1 else 0) for share, size in sizes]
        rings = [section(a + (share * length + more) * along, along, up, 1.05 * size, size, corners) for (share, size), more in zip(sizes, over)]
        add_tube(mesh, kind + island, mirror(rings), [share * length for share, _ in sizes], own, far)

    def tube(mesh, island, rows, corners, far=False):
        def outline(a, b, wide, high):
            shape_ = section(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), high, wide, corners)
            return [arm.at(a, b - p[1], p[2]) for p in shape_]
        start = 0 if island == "palm" else rows[0][0]
        add_tube(mesh, kind + island, mirror([outline(*row) for row in rows]), [row[0] - start for row in rows], own, far)
    corners = 6 if kind else 4
    merus = shape["merus"] if not kind else shape["merus"][::2]
    limb(meshes[0], "merus", arm.shoulder, arm.elbow, merus, corners)
    limb(meshes[1], "carpus", arm.elbow, arm.wrist, shape["carpus"], corners)
    tube(meshes[2], "palm", shape["palm"], corners)
    tube(meshes[2], "finger", shape["finger"], 4)
    tube(meshes[3], "thumb", shape["thumb"], 4)
    a, _, wide, high = shape["palm"][-1]      # closes the palm between the fingers
    x, y, rows = TUBES[f"{kind}palm"]
    meshes[2].add([place(*flipped(arm.at(a, b, c), side)) for b, c in ((-wide, 0), (0, high), (wide, 0), (0, -high))],
                  [(x + (a - 0.012 * (i % 2)) * DENSITY, y + v * rows) for i, v in enumerate((0.4, 0.5, 0.4, 0.5))], outward=flipped(arm.along, side), island=f"{kind}palm", mirrored=True)
    if kind:
        add_spines(arm, meshes)
        return
    for name in (arm.root, *arm.names):
        model.far[name] = Mesh()
    limb(model.far[arm.root], "merus", arm.shoulder, arm.elbow, shape["merus"][::2], 3, far=True)
    limb(model.far[elbow], "carpus", arm.elbow, arm.wrist, ((0, 0.010), (1, 0.012)), 3, far=True)
    tube(model.far[hand], "palm", ((0, 0, 0.0120, 0.0115), shape["palm"][2]), 3, far=True)
    tube(model.far[hand], "finger", (shape["finger"][0], shape["finger"][2]), 3, far=True)
    tube(model.far[finger], "thumb", (shape["thumb"][0], shape["thumb"][2]), 3, far=True)


SPINES = (3, 250, 5)     # corner and rows


def add_spines(arm, meshes):
    """Rows of small spines along both edges of each piece, cut out of narrow strips."""
    up, side = np.array([0, 1.0, 0]), arm.side
    x, y, rows = SPINES
    lines = []
    for mesh, name, a, b in ((meshes[0], "merus", arm.shoulder, arm.elbow), (meshes[1], "carpus", arm.elbow, arm.wrist)):
        along = unit(b - a)
        across = unit(np.cross(along, up))
        sizes = arm.shape[name][::2] if name == "merus" else arm.shape[name]
        for way in (1, -1):
            lines.append((mesh, [(a + share * (b - a), size) for share, size in sizes], way * across, along))
    for way in (1, -1):
        lines.append((meshes[2], [(arm.at(p, c), wide) for p, c, wide, _ in arm.shape["palm"]], way * arm.inner, arm.along))
    for number, (mesh, ends, across, along) in enumerate(lines):
        (a, thick), (b, thicker) = ends
        length = np.linalg.norm(b - a)
        points = [a + 0.85 * thick * across, b + 0.85 * thicker * across, b + (0.85 * thicker + rows / DENSITY) * across, a + (0.85 * thick + rows / DENSITY) * across]
        flat = [(0, 0), (length, 0), (length, 1), (0, 1)]
        mesh.add([place(*flipped(p, side)) for p in points], [(x + p * DENSITY, y + q * rows) for p, q in flat], outward=(0, 1, 0), island="spines", attrs=flat,
                 mirrored=side < 0 or number != 0)


#               bone      root: s, y, x
PLEOPODS = {1: ("tail_1", 0.550, 0.118, 0.044), 2: ("tail_1", 0.606, 0.116, 0.046), 3: ("tail_2", 0.672, 0.112, 0.044), 4: ("tail_2", 0.736, 0.112, 0.039), 5: ("tail_3", 0.790, 0.112, 0.032)}
STEM = 0.036


def add_pleopod(mesh, number, side, far=False):
    """A stout root with two broad leaves, slanting backwards."""
    _, s, y, x = PLEOPODS[number]
    size = (0.92, 1.0, 1.0, 0.94, 0.84)[number - 1]
    root, along = np.array([side * x, y, s]), unit((side * 0.18, -1.0, 0.62))
    back = unit(np.array([0, 0.62, 1.0]))
    knee = root + size * STEM * along
    own = number == 2 and side > 0
    down = unit(along + (side * 0.05, 0, 0.45))
    if far:
        add_leaf(mesh, "blade_0", root + 0.018 * along, along, back, size * 0.092, -0.014, 0.021, True, outward=(side, 0, 0))
        return
    x, y = SHEETS["basis"][0]
    wide = 0.0095 * size
    mesh.add([place(*p) for p in (root - wide * back, knee - 0.8 * wide * back, knee + 0.8 * wide * back, root + wide * back)], [(x, y), (x + 14, y), (x + 14, y + 6), (x, y + 6)],
             outward=(side, 0, 0), island="basis", attrs=[(0, 0), (1, 0), (1, 1), (0, 1)], mirrored=not own)
    add_leaf(mesh, "blade_0", knee - 0.004 * along, down, back, size * 0.086, -0.014, 0.021, not own, fold=0.005, outward=(side, 0, 0))
    add_leaf(mesh, "blade_1", knee - 0.004 * along - (side * 0.008, 0, 0), along - (side * 0.12, 0, 0.12), back, size * 0.070, -0.014, 0.017, not own, outward=(side, 0, 0))


FAN_AT = 0.872


def add_tail_fan(mesh, far=False):
    if not far:
        for side in (1, -1):  # telson: a pointed roof over the blades
            corners = [(0.866, 0.0, 0.166), (0.988, 0.0, 0.098), (0.988, 0.0045, 0.094), (0.866, 0.0215, 0.143)]
            mesh.add([place(side * x, y, s) for s, x, y in corners], [spot("telson", s, -x * 1.35) for s, x, y in corners], outward=(side * 0.5, 1, 0), island="telson",
                     attrs=[(s, x) for s, x, _ in corners], mirrored=side < 0)
    for side in (1, -1):
        for number, (turn, drop, length) in enumerate(((0.26, 0.0, FAN[0]), (0.66, -0.006, FAN[1]))):
            along = (side * turn, -0.46, 1.0)
            half = 0.028 if number == 0 else 0.033
            add_leaf(mesh, f"uropod_{number}", (side * 0.012, 0.133 + drop, FAN_AT), along, (side * 1.0, -0.35, 0), length, -half, half, side < 0 or far,
                     fold=0.0 if far else 0.006, outward=(side * 0.4, 1, 0))


FAN = 0.143, 0.152      # so that the painted tips of the inner blades end the animal at 1.0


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
    for upper, lower in ((0, 2), (2, 4), (4, 5)):     # closes the front
        corners = [snout[upper], snout[lower], (-snout[lower][0], *snout[lower][1:]), (-snout[upper][0], *snout[upper][1:])]
        body.add([place(*p) for p in corners], [(x + 5 * (i in (1, 2)), y + 5 * (i > 1)) for i in range(4)], outward=(0, 0, -1), island="body", mirrored=True)
    # the stout first segments of the antennules, which fill the trough between the antennal scales
    x, y = SHEETS["peduncle"][0]

    def stalk(a, b, wide, thin):
        """A roof of two narrow sheets, visible from every side."""
        for way in (1, -1):
            corners = [a + (0, 0.5 * wide, 0), b + (0, 0.5 * thin, 0), b + (way * 0.6 * thin, -0.4 * thin, 0), a + (way * 0.6 * wide, -0.4 * wide, 0)]
            body.add([place(*p) for p in corners], [(x + p, y + q) for p, q in ((0, 0), (32, 0), (32, 7), (0, 7))], outward=(way, 0.4, 0), island="peduncle",
                     attrs=[(0, 0), (1, 0), (1, 1), (0, 1)], mirrored=way < 0 or a[0] != 0)
    stalk(np.array([0, 0.224, 0.175]), np.array([0, 0.242, 0.080]), 0.044, 0.022)
    for number, (owner, plate) in enumerate(zip(OWNERS, PLATES)):
        add_skin(model.mesh(owner), plate, skirt=number in LOBED)
        if number in (0, 2, 4):
            add_collar(model.mesh(owner), plate[0], PIVOTS[owner], 0.036, 0.010)
    add_tail_fan(model.mesh("tail_fan"))
    add_skin(model.far["body"], [CARAPACE[0], CARAPACE[2], CARAPACE[4], CARAPACE[5]], far=True)
    add_skin(model.far["tail_1"], [PLATES[0][0], PLATES[1][1]], far=True)
    add_skin(model.far["tail_2"], [PLATES[2][0], PLATES[3][1]], far=True)
    add_skin(model.far["tail_3"], [PLATES[4][0], PLATES[5][2]], far=True)
    add_tail_fan(model.far["tail_fan"], far=True)
    for far in (False, True):
        mesh = model.far["body"] if far else body
        add_rostrum(mesh, far)
        for _, side in SIDES:
            add_scale(mesh, side, far)
            add_flap(model.far["tail_1"] if far else model.mesh("tail_1"), side, far)
            if not far:
                stalk(np.array([side * 0.024, 0.194, 0.185]), np.array([side * 0.040, 0.200, 0.108]), 0.034, 0.018)
                add_leaf(mesh, "maxilliped", (side * 0.016, 0.138, 0.262), (side * 0.10, -0.08, -1.0), (side * 0.7, 0.7, 0), 0.150, -0.012, 0.012, side < 0, fold=0.004, outward=(side, 0.1, 0))
    for word, side in SIDES:
        eye = model.bone(f"eye_{word}", "body", place(*(EYE_ROOT * (side, 1, 1))))
        add_eye(eye, side)
        add_eye(model.far.setdefault(f"eye_{word}", Mesh()), side, far=True)
        path, cut = [flipped(p, side) for p in ANTENNA], ANTENNA_BEND
        lean = side * 25
        base = model.bone(f"antenna_{word}", "body", place(*path[0]))
        tip = model.bone(f"antenna_{word}_tip", f"antenna_{word}", place(*path[cut]))
        widths = (0.0120, 0.0105, 0.0088, 0.0080, 0.0072, 0.0064, 0.0050)
        done = add_thread(base, "antenna", path[:cut + 1], widths[:cut + 1], lean, side < 0)
        add_thread(tip, "antenna", path[cut:], widths[cut:], lean, side < 0, start=done)
        base_far, tip_far = model.far[f"antenna_{word}"], model.far[f"antenna_{word}_tip"] = Mesh(), Mesh()
        add_thread(base_far, "antenna", [path[0], path[cut]], (0.012, 0.012), lean, True, far=True)
        add_thread(tip_far, "antenna", [path[cut], path[4], path[6]], (0.012, 0.011, 0.009), lean, True, start=done, far=True)
        small = model.bone(f"antennules_{word}", "body", place(*flipped(ANTENNULES[0][0], side)))
        small_far = model.far[f"antennules_{word}"] = Mesh()
        for i, points in enumerate(ANTENNULES):
            points = [flipped(p, side) for p in points]
            add_thread(small, f"antennule_{i}", points, (0.0095, 0.0080, 0.0065, 0.0050), lean, side < 0)
            add_thread(small_far, f"antennule_{i}", [points[0], points[3]], (0.010, 0.008), lean, True, far=True)
    for _, side in SIDES:
        for number in LEGS:
            add_leg(model, Leg(number, side))
    for kind in ARMS:
        for _, side in SIDES:
            add_arm(model, kind, side)
    for number, (parent, s, y, _) in PLEOPODS.items():
        for far in (False, True):
            name = f"pleopods_{number}"
            mesh = model.far.setdefault(name, Mesh()) if far else model.bone(name, parent, place(0, y, s))
            for _, side in SIDES:
                add_pleopod(mesh, number, side, far)
    return model


# ---------------------------------------------------------------------------------------------
# Painting. Positions on the body are (s, q): q runs from the middle of the back (0) to the lower edge (1). `male` stands for the
# colours of a large male, which has the same markings on a darker body.

GIRTH = 0.21
HIND_EDGE = CARAPACE[-1][0]
HEMS = [plate[-1][0] for plate in PLATES]
SKIN = {False: [(88, 90, 62), (110, 113, 80), (146, 148, 114), (176, 172, 140), (190, 180, 150)], True: [(58, 64, 60), (76, 84, 78), (102, 114, 106), (130, 140, 132), (152, 154, 142)]}
DARK = {False: (56, 58, 46), True: (30, 38, 50)}
WARM = {False: (152, 122, 78), True: (112, 100, 82)}
ORANGE = (226, 132, 48)
#          grooves of the carapace, (s, q) from front to back: over the stomach, below it, and the long one above the gills
GROOVES = [([(0.178, 0.36), (0.225, 0.33), (0.275, 0.36), (0.315, 0.31)], 0.55), ([(0.178, 0.52), (0.230, 0.50), (0.285, 0.55), (0.330, 0.50)], 0.55), ([(0.300, 0.62), (0.380, 0.66), (0.470, 0.64), (0.515, 0.56)], 0.32)]


def scallop(s):
    """How far down, 0 to 1, the free sides of the plates hang: each ends in a rounded lobe."""
    reach = np.ones_like(s)
    for number in LOBED:
        plate = PLATES[number]
        a, b = plate[0][0] + 0.003, plate[-1][0]
        here = (s >= a - 0.003) & (s <= b)
        share = np.clip((s - a) / (b - a), 0, 1)
        reach = np.where(here, np.sqrt(np.clip(1 - np.abs(2 * share - 1) ** 2.6, 0, 1)), reach)
    return reach


def band(s, at, width):
    """1 at a place along the body, fading to 0 at this distance."""
    return step(width, 0.3 * width, np.abs(s - at))


def paint_body(attrs, male):
    s, q, hang = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    dark, warm = DARK[male], WARM[male]
    cloud, fine = noise(s * 34, q * 6, 3), noise(s * 120, q * 24, 5)
    colour = ramp(q + 0.16 * (cloud - 0.5), [0.0, 0.25, 0.55, 0.85, 1.0], SKIN[male])
    colour = mix(colour, warm, 0.45 * step(0.45, 0.8, noise(s * 13 + 4, q * 4, 11)) * step(0.75, 0.45, q))
    colour = mix(colour, (96, 122, 132) if not male else (62, 88, 118), 0.32 * step(0.40, 0.75, noise(s * 15 + 9, q * 4 + 3, 12)))
    colour = mix(colour, dark, 0.22 * step(0.40, 0.12, fine))
    shell = s < HIND_EDGE + 0.001
    # irregular streaks along the carapace, dark and pale side by side, breaking up behind
    drift = q + 0.05 * (noise(s * 14, q * 3, 15) - 0.5) + 0.10 * (s - 0.35) * (q - 0.3)
    streak = noise(s * 6 + 20, drift * 19, 17)
    whole = step(0.30, 0.55, noise(s * 24, drift * 19 + 5, 18)) * step(0.90, 0.70, q)
    colour = mix(colour, dark, 0.55 * shell * whole * step(0.60, 0.74, streak))
    colour = mix(colour, SKIN[male][4], 0.50 * shell * whole * step(0.36, 0.24, streak))
    colour = mix(colour, dark, 0.50 * shell * step(0.055, 0.0, q) * step(0.44, 0.24, s))     # the keel behind the rostrum
    colour = mix(colour, SKIN[male][4], 0.35 * shell * step(0.80, 0.95, q))
    for points, strength in GROOVES:
        away, _ = polyline_distance(s, q * GIRTH, [(a, b * GIRTH) for a, b in points])
        colour = mix(colour, dark, strength * step(1.9, 0.5, away * DENSITY))
        light, _ = polyline_distance(s, q * GIRTH, [(a + 0.003, b * GIRTH + 0.0065) for a, b in points])
        colour = mix(colour, SKIN[male][4], 0.40 * strength * step(1.7, 0.4, light * DENSITY))
    # the abdomen: each plate pale in front and dark towards its hem, more so further back
    along = np.zeros_like(s)
    for plate in PLATES:
        a, b = plate[0][0], plate[-1][0]
        along = np.where((s > a + 0.006) & (s <= b), (s - a) / (b - a), along)
    tail = ~shell
    deep = step(0.50, 0.88, s)
    colour = mix(colour, dark, tail * (0.20 + 0.34 * deep) * step(0.45, 0.90, along + 0.16 * (noise(q * 9, s * 30, 21) - 0.5)) * step(1.0, 0.65, q))
    colour = mix(colour, SKIN[male][3], tail * 0.26 * band(along, 0.34, 0.26) * step(0.85, 0.6, q))
    colour = mix(colour, (36, 52, 66), step(0.79, 0.90, s) * (0.62 if male else 0.50))
    # each plate ends in a thin dark hem with a paler line before it, and throws a soft shadow on the next
    for hem in (HIND_EDGE, *HEMS):
        colour = mix(colour, SKIN[male][4], 0.40 * step(0.0036, 0.0014, np.abs(s - hem + 0.0058)))
        colour = mix(colour, dark, 0.70 * step(0.0034, 0.0012, np.abs(s - hem + 0.001)))
        colour = mix(colour, dark, 0.42 * step(0.016, 0.0, s - hem) * (s > hem))
    # orange dots where the plates are hinged on each other
    for hem in HEMS[:5]:
        spot_ = np.hypot(s - hem + 0.008, (q - 0.50) * GIRTH)
        colour = mix(colour, ORANGE, 0.90 * step(0.0085, 0.0045, spot_))
        second = np.hypot(s - hem + 0.007, (q - 0.20) * GIRTH)
        colour = mix(colour, ORANGE, 0.55 * step(0.0060, 0.0030, second))
    colour = mix(colour, SKIN[male][4], 0.40 * step(0.4, 1.0, hang))
    reach = scallop(s)
    return colour, (hang <= 0.02) | (hang < 0.12 + 0.88 * reach)


def paint_flap(attrs, male):
    s, y = attrs[..., 0], attrs[..., 1]
    a, b, low = 0.541, 0.667, 0.083
    share = np.clip((s - a) / (b - a), 0, 1)
    around = np.abs(2 * share - 1)
    # narrow above, where it grows out of the plate, broadest below its middle
    reach = low + 0.036 * (1 - np.sqrt(np.clip(1 - around ** 2.6, 0, 1)))
    neck = np.interp(y, (0.110, 0.150, 0.178), (1.0, 0.92, 0.60))
    shape = (y > reach) & (around < neck) & (y < 0.1805)
    colour = ramp((0.184 - y) / 0.10 + 0.2 * (noise(s * 34, y * 40, 23) - 0.5), (0, 0.4, 1), [SKIN[male][1], SKIN[male][2], SKIN[male][3]])
    colour = mix(colour, DARK[male], 0.24 * step(0.55, 0.8, noise(s * 60, y * 60, 24)))
    rim = np.minimum((y - reach) * DENSITY, (neck - around) * 0.5 * (b - a) * DENSITY)
    colour = mix(colour, DARK[male], 0.55 * step(1.7, 0.6, rim) * step(0.172, 0.150, y))
    colour = mix(colour, SKIN[male][4], 0.45 * band(rim, 2.8, 1.4) * step(0.165, 0.140, y))
    return mix(colour, SKIN[male][1], 0.8 * step(0.170, 0.180, y)), shape


def paint_belly(attrs, male):
    x, s = np.abs(attrs[..., 0]), attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (178, 166, 138.0)), (146, 138, 116), noise(x * 60, s * 60, 31))
    for at in (0.262, 0.300, 0.340, 0.378, 0.418, 0.460, 0.550, 0.606, 0.672, 0.736, 0.790):
        colour = mix(colour, (112, 98, 80), 0.50 * step(2.2, 0.8, np.abs(s - at) * DENSITY))
    colour = mix(colour, (120, 108, 88), 0.5 * step(0.007, 0.0, x))
    return colour * (0.86 if male else 1.0)


TEETH_ABOVE = (0.262, 0.238, 0.216, 0.196, 0.177, 0.159, 0.141, 0.123, 0.104, 0.084, 0.060, 0.030)
TEETH_BELOW = (0.128, 0.112, 0.097, 0.083, 0.069, 0.055, 0.041, 0.027)


def saw(s, teeth, length):
    """Height 0 to 1 of teeth that lean forwards: steep in front, sloping behind."""
    height = np.zeros_like(s)
    for at in teeth:
        height = np.maximum(height, np.where((s >= at) & (s < at + length), 1 - (s - at) / length, 0))
    return height


def paint_rostrum(attrs, male):
    s, y = attrs[..., 0], attrs[..., 1]
    over = y - rostrum_y(s)
    top = np.interp(s, (0, 0.03, 0.09, 0.19, 0.30), (0.0012, 0.0040, 0.0060, 0.0075, 0.001))
    low = np.interp(s, (0, 0.03, 0.09, 0.15, 0.30), (0.0018, 0.0050, 0.0095, 0.0130, 0.016))
    shape = (over < top + 0.0085 * saw(s, TEETH_ABOVE, 0.017)) & (over > -low - 0.0060 * saw(s, TEETH_BELOW, 0.012)) & (s >= 0)
    colour = ramp(over, (-0.016, -0.004, 0.002, 0.009), [(206, 188, 142), (174, 156, 116), (140, 124, 92), (108, 98, 76)])
    colour = mix(colour, (54, 48, 40), 0.6 * step(1.3, 0.5, np.abs(over + 0.0010) * DENSITY))
    colour = mix(colour, (74, 68, 56), 0.7 * (over > top))
    colour = mix(colour, (166, 104, 58), 0.45 * step(0.060, 0.0, s))
    return mix(colour, (34, 38, 48), 0.55) if male else colour, shape


def paint_ridge(attrs, male):
    s, x = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*x.shape, 3), (92, 84, 62.0)), SKIN[False][2], step(0.004, 0.016, x) * step(0.10, 0.17, s))
    colour = mix(colour, (52, 48, 40), 0.6 * step(1.2, 0.4, np.abs(x - 0.0068) * DENSITY))
    return mix(colour, (34, 38, 48), 0.45) if male else colour


def paint_scale(attrs, male):
    p, q = attrs[..., 0], attrs[..., 1]
    share = np.clip(p / 0.150, 0, 1)
    shape = (np.abs(q + 0.027) < 0.0280 * (1 - np.clip((share - 0.62) / 0.40, 0, 1) ** 2.4)) & (p < 0.1495)
    colour = ramp(-q + 0.006 * (noise(p * 60, q * 90, 51) - 0.5), (0, 0.010, 0.024, 0.038, 0.054), [(142, 138, 108), (166, 158, 122), (128, 122, 96), (182, 172, 134), (148, 138, 108)])
    colour = mix(colour, (84, 78, 62), 0.70 * step(1.3, 0.5, np.abs(q + 0.028) * DENSITY))
    colour = mix(colour, (96, 88, 68), 0.7 * step(0.050, 0.012, p))
    colour = mix(colour, (216, 176, 104), 0.6 * step(0.115, 0.148, p))
    return mix(colour, (62, 74, 84), 0.45) if male else colour, shape


def leaf(p, q, length, half, blunt=2.6, foot=0.35):
    """Inside a leaf with a rounded end."""
    share = np.clip(p / length, 0, 1)
    return np.abs(q) < half * np.minimum(1, foot + 2.0 * share) * (1 - share ** (blunt * 2)) ** (1 / blunt)


def paint_uropod(attrs, outer, male):
    """Blue-black, lighter and bluer towards the rounded end, with fine rays and a thin pale rim; orange at the hinge."""
    p, q = attrs[..., 0], attrs[..., 1]
    length, half = (FAN[outer] - 0.0015, 0.0325 if outer else 0.0275)
    shape = leaf(p, q, length, half, 2.3, 0.40)
    colour = ramp(p / length + 0.12 * (noise(p * 50, q * 60, 61) - 0.5), (0, 0.3, 0.7, 1), [(74, 82, 74), (50, 66, 78), (56, 82, 104), (72, 100, 122)] if not male else [(44, 52, 64), (30, 42, 72), (36, 56, 104), (48, 74, 128)])
    colour = mix(colour, (30, 40, 52), 0.30 * (np.floor((q / half + 1) * 7) % 2 == 0) * step(0.35, 0.6, p / length))
    colour = mix(colour, (118, 122, 106), 0.55 * step(1.3, 0.5, np.abs(q) * DENSITY) * step(1.0, 0.7, p / length))
    if outer:   # the seam across the outer blade
        colour = mix(colour, (26, 34, 44), 0.6 * step(1.3, 0.5, np.abs(p - 0.76 * length + 0.25 * np.abs(q)) * DENSITY))
    edge = ~leaf(p + 0.0045, q, length, half - 0.0030, 2.3, 0.40)
    colour = mix(colour, (126, 140, 146), 0.35 * edge * (p > 0.4 * length))
    return mix(colour, ORANGE, 0.75 * step(0.016, 0.008, p)), shape


def paint_telson(attrs, male):
    s, x = attrs[..., 0], attrs[..., 1]
    colour = ramp(s, (0.866, 0.90, 0.95, 0.988), [(88, 96, 82), (52, 64, 72), (44, 58, 76), (76, 86, 92)])
    colour = mix(colour, (108, 112, 98), 0.45 * step(0.004, 0.0, np.abs(x - 0.007)))
    colour = mix(colour, ORANGE, 0.75 * step(0.008, 0.004, np.hypot(s - 0.874, x - 0.014)))
    return mix(colour, (28, 38, 62), 0.40) if male else colour


def paint_blade(attrs, length, half, middle):
    p, q = attrs[..., 0], attrs[..., 1] - middle
    shape = leaf(p, q, length, half, 1.9, 0.45)
    colour = ramp(p / length, (0, 0.3, 0.7, 1), [(176, 158, 118), (150, 138, 108), (128, 124, 106), (150, 144, 120)])
    colour = mix(colour, (98, 92, 78), 0.6 * step(1.1, 0.4, np.abs(q) * DENSITY) * (p < 0.85 * length))
    hairs = np.floor(p * DENSITY) % 2 == 0
    return mix(colour, (186, 168, 128), 0.45 * (np.abs(q) > half * 0.62) * np.where(hairs, 1.0, 0.4)), shape


def paint_basis(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    colour = ramp(p, (0, 0.5, 0.75, 0.9, 1), [(176, 160, 122), (160, 146, 112), (112, 124, 128), (208, 134, 66), (190, 164, 118)])
    return colour * (1.04 - 0.16 * q)[..., None]


def paint_peduncle(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    colour = ramp(p, (0, 0.40, 0.46, 0.54, 0.80, 0.86, 1), [(104, 100, 74), (138, 130, 96), (72, 68, 54), (156, 142, 104), (134, 122, 90), (74, 68, 54), (160, 128, 80)])
    return colour * (1.04 - 0.18 * q)[..., None]


def paint_maxilliped(attrs):
    p, q = attrs[..., 0], attrs[..., 1]
    shape = np.abs(q) < np.interp(p, (0, 0.10, 0.150), (0.0085, 0.0070, 0.0025))
    shape |= (np.floor(p * DENSITY) % 3 == 0) & (np.abs(q) < 0.0105) & (p > 0.05) & (p < 0.135)  # its hairs
    colour = mix(np.full((*p.shape, 3), (150, 138, 104.0)), (102, 94, 74), 0.7 * step(1.1, 0.4, np.abs(q) * DENSITY))
    for at in (0.052, 0.100):
        colour = mix(colour, (196, 150, 92), 0.7 * step(2.0, 1.0, np.abs(p - at) * DENSITY))
    return colour, shape


def paint_leg(attrs, joints, end, male):
    """Grey-green to bluish with pale and orange joints, the last piece brownish."""
    p, q = attrs[..., 0], attrs[..., 1]
    colour = mix(np.full((*p.shape, 3), (128, 134, 122.0)), (86, 104, 122), step(0.0, 0.10, p) if not end else 0.8)
    colour = colour * (1.10 - 0.30 * q)[..., None]
    colour = mix(colour, (74, 82, 86), 0.35 * step(0.45, 0.75, noise(p * 60, q * 2, 41)))
    if end:
        colour = mix(colour, (164, 120, 78), 0.75 * step(end - 0.070, end - 0.020, p))
    if male:
        colour = mix(colour, (44, 60, 104), 0.48)
    for at in joints:
        colour = mix(colour, (60, 64, 66), 0.45 * step(4.4, 2.8, np.abs(p - at) * DENSITY))
        colour = mix(colour, (204, 150, 96), 0.62 * step(2.3, 1.2, np.abs(p - at) * DENSITY))
    return colour


def paint_arm(attrs, piece, great, male):
    """The great arms. A female's are bluish grey with orange joints and brownish fingers. A large male's are cobalt blue, rough with
    small spines, with pale joints; the movable finger is covered in brown felt."""
    p, q = attrs[..., 0], attrs[..., 1]
    shape = ARMS["male_" if great else ""]
    ends = {"merus": np.linalg.norm(np.subtract(shape["elbow"], SHOULDER)), "carpus": np.linalg.norm(np.subtract(shape["wrist"], shape["elbow"])), "palm": shape["palm"][-1][0],
            "finger": shape["finger"][-1][0] - shape["finger"][0][0], "thumb": shape["thumb"][-1][0] - shape["thumb"][0][0]}
    length = ends[piece]
    way = p / length
    cloud = noise(p * 40, q * 4, 71)
    if male:
        tones = {"merus": [(72, 100, 172), (48, 76, 156), (36, 56, 122)], "carpus": [(54, 82, 160), (38, 62, 142), (28, 44, 106)]}.get(piece, [(44, 64, 118), (32, 48, 98), (24, 34, 70)])
    else:
        tones = {"merus": [(136, 150, 152), (112, 130, 142), (92, 106, 118)], "carpus": [(118, 140, 154), (92, 116, 140), (74, 92, 112)]}.get(piece, [(108, 128, 142), (84, 104, 124), (70, 82, 96)])
    colour = ramp(q + 0.25 * (cloud - 0.5), (0, 0.45, 1), tones)
    colour = mix(colour, np.array(tones[0]) * 1.12, 0.40 * step(0.16, 0.03, q))
    # roughness: dark pits in rows, each with a light grain ahead of it
    rows = np.floor(q * (6 if great else 4))
    beat = np.floor(p * DENSITY + 3 * (rows % 2) + 2 * cell_random(np.floor(p * DENSITY / 6), rows, 75)) % 6
    rough = (0.40 if great else 0.16) * (step(0.04, 0.12, way) if piece == "merus" else 1)
    colour = mix(colour, np.array(tones[2]) * 0.62, rough * (beat == 0))
    colour = mix(colour, np.array(tones[0]) * 1.22, 0.7 * rough * (beat == 1))
    if piece == "merus":    # pale where it comes out from under the body
        colour = mix(colour, (176, 170, 146) if not male else (146, 156, 176), 0.75 * step(0.24, 0.04, way))
        colour = mix(colour, (222, 160, 96) if not male else (190, 202, 220), 0.55 * band(way, 0.30, 0.030))
    if piece == "thumb":
        colour = mix(colour, (112, 92, 66) if male else (150, 122, 86), 0.78 * step(0.04, 0.14, way))
        colour = mix(colour, (78, 62, 46), 0.35 * (cell_random(np.floor(p * DENSITY / 2), np.floor(q * 8), 73) > 0.6))
    if piece == "finger":
        colour = mix(colour, (164, 118, 74) if not male else (34, 40, 66), 0.6 * step(0.30, 0.9, way))
    if piece in ("finger", "thumb"):
        colour = mix(colour, (212, 150, 92) if not male else (92, 78, 66), 0.55 * step(0.90, 0.98, way))
    joint = (232, 148, 66) if not male else (176, 196, 226)
    distance = np.minimum(p, length - p) * DENSITY if piece in ("carpus", "palm") else (length - p) * DENSITY if piece == "merus" else p * DENSITY + 1.5
    if piece == "palm":
        distance = np.where(p > length / 2, distance + 1.5, distance)
    wide = 5.0 if great else 3.4
    colour = mix(colour, np.array(tones[2]) * 0.55, 0.55 * step(wide + 2.6, wide + 0.8, distance))
    return mix(colour, joint, 0.85 * step(wide, wide - 1.6, distance + 1.2 * (noise(q * 6, p * 90, 74) - 0.5)))


def paint_spines(attrs, male):
    p, q = attrs[..., 0], attrs[..., 1]
    at = np.mod(p * DENSITY, 6.0)
    shape = (at >= 1 + 0.8 * 3 * q) & (at < 4.6 - 0.6 * q) & (p < 0.40)
    base = (54, 80, 150) if male else (112, 128, 140)
    return mix(np.full((*p.shape, 3), np.array(base, float)), (20, 26, 50) if male else (70, 82, 92), step(0.2, 0.8, q)), shape


def paint_thread(attrs, root, middle, tip, length):
    """Softly ringed."""
    p = attrs[..., 0]
    colour = ramp(p / length, (0, 0.12, 0.5, 1), [root, root, middle, tip])
    return colour * np.where(np.floor(p * DENSITY / 6) % 3 == 0, 1.09, 0.98)[..., None]


def painters(male):
    solid = {"belly": lambda m: paint_belly(m, male), "ridge": lambda m: paint_ridge(m, male), "telson": lambda m: paint_telson(m, male), "basis": paint_basis, "peduncle": paint_peduncle,
             "leg_upper": lambda m: paint_leg(m, (0.040, 0.129), 0, male), "leg_lower": lambda m: paint_leg(m, (0.116,), 0.187, male),
             "claw_upper": lambda m: paint_leg(m, (0.030, 0.120), 0, male), "claw_lower": lambda m: paint_leg(m, (0.085,), 0.160, male),
             # the long feelers are orange-brown, the small ones dark and bluish
             "antenna": lambda m: paint_thread(m, (176, 116, 62), (196, 128, 66), (206, 150, 92), 0.95), "antennule_0": lambda m: paint_thread(m, (92, 88, 80), (66, 78, 96), (78, 92, 112), 0.42),
             "antennule_1": lambda m: paint_thread(m, (92, 88, 80), (66, 78, 96), (78, 92, 112), 0.42)}
    for kind in ARMS:
        for piece in ("merus", "carpus", "palm", "finger", "thumb"):
            solid[kind + piece] = lambda m, piece=piece, great=bool(kind): paint_arm(m, piece, great, male)
    cut = {"rostrum": lambda m: paint_rostrum(m, male), "scale": lambda m: paint_scale(m, male), "uropod_0": lambda m: paint_uropod(m, 0, male), "uropod_1": lambda m: paint_uropod(m, 1, male),
           "blade_0": lambda m: paint_blade(m, 0.084, 0.0170, 0.0035), "blade_1": lambda m: paint_blade(m, 0.068, 0.0150, 0.0015), "maxilliped": paint_maxilliped,
           "flap": lambda m: paint_flap(m, male), "spines": lambda m: paint_spines(m, male)}
    return solid, cut


def paint(model, male=False):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = EYE_CORNER
    rows = ramp(np.arange(14), (0, 3, 6, 9, 14), [(108, 98, 76), (74, 66, 76), (48, 42, 60), (32, 30, 40), (44, 42, 54)])
    for u in (x, x + EYE_GLINT):
        colour[y - 1:y + 15, u - 1:u + 7] = rows[[0, *range(14), 13]][:, None]
        alpha[y - 1:y + 15, u - 1:u + 7] = True
    colour[y + 5:y + 7, x + EYE_GLINT + 2:x + EYE_GLINT + 4] = (134, 130, 146)  # so that the eye does not look like a hole
    x, y = STALK_CORNER
    colour[y - 1:y + 10, x - 1:x + 6] = ramp(np.arange(11), (0, 3, 6, 10), [(96, 92, 70), (134, 126, 94), (168, 154, 116), (88, 80, 70)])[:, None]
    alpha[y - 1:y + 10, x - 1:x + 6] = True
    mask, attrs = paintkit.bake(model.faces(), "body", WIDTH, HEIGHT)
    part, shape = np.zeros_like(colour), np.zeros_like(mask)
    part[mask], shape[mask] = paint_body(attrs[mask], male)
    part, wide = paintkit.bleed(part, mask, 2)
    gaps = mask & ~shape
    shape = wide & ~gaps & ~(paintkit.grow(gaps, 2) & ~mask)     # nothing is spread across the notches between two plates
    colour[shape], alpha = part[shape], alpha | shape
    solid, cut = painters(male)
    faces = model.faces() + [face for mesh in model.male.values() for face in mesh.faces]
    for island, painter in (solid | cut).items():
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        part, shape = np.zeros_like(colour), mask.copy()
        if island in cut:
            part[mask], shape[mask] = painter(attrs[mask])
            fresh = shape
        else:
            part[mask] = painter(attrs[mask])
            part, shape = paintkit.bleed(part, mask, 1 if island in THREADS else 2)
            fresh = mask | (shape & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= shape
    return colour, alpha


def every_face(model):
    return model.faces() + [face for mesh in model.male.values() for face in mesh.faces]


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = every_face(model)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * k) % 200 + 55 for k in (67, 131, 197)]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    faces = every_face(model)
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, near {np.argwhere(count > 1)[:3].tolist()}"


# ---------------------------------------------------------------------------------------------
# Animations. A pose is given in the space of the model: how the body is turned, where feet stand or legs and arms point.

class Pose:
    def __init__(self):
        self.shift, self.turn = np.zeros(3), np.eye(3)
        self.tail = (0, 0, 0, 0)        # how far tail_1, tail_2, tail_3 and the fan are bent down, in degrees
        self.feet, self.legs = {}, {}   # by (number, side): how far a foot is from its resting place, or where thigh and shin point
        self.arms = {}                  # by side: how merus, carpus and hand are turned on the body, for each kind of arm, and how far the finger is open
        self.antennae = {}              # by side: matrices of root and tip
        self.antennules, self.eyes = {}, {}
        self.pleopods = [0] * 5         # how far each pair is swung forwards


def rotations(pose, legs, arms):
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
    for arm in arms:
        merus, (carpus, hand), gape = pose.arms[arm.side][arm.kind]
        result[arm.root] = merus    # the same for both kinds
        elbow, wrist, finger = arm.names
        result[elbow], result[wrist] = merus.T @ carpus, carpus.T @ hand
        result[finger] = about(np.cross(flipped(arm.along, arm.side), flipped(arm.inner, arm.side)), gape)
    for word, side in SIDES:
        result[f"antenna_{word}"], result[f"antenna_{word}_tip"] = pose.antennae.get(side, (np.eye(3), np.eye(3)))
        result[f"antennules_{word}"] = pose.antennules.get(side, np.eye(3))
        result[f"eye_{word}"] = pose.eyes.get(side, np.eye(3))
    for number, degrees in enumerate(pose.pleopods, 1):
        result[f"pleopods_{number}"] = bend(-degrees)
    return result


def make_clip(length, steps, pose_at, root=None):
    clip = animkit.Clip(length, steps)
    legs, arms = [Leg(number, side) for _, side in SIDES for number in LEGS], [Arm(kind, side) for kind in ARMS for _, side in SIDES]
    cache = {}

    def at(phase):
        if phase not in cache:
            pose = pose_at(phase)
            cache[phase] = pose, rotations(pose, legs, arms)
        return cache[phase]
    if root:
        clip.hold("root", "rotation", root)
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


def nudge(side, out=0.0, up=0.0, elbow=0.0, wrist=0.0, hand_up=0.0, gape=0.0):
    """Small movements of an arm from its resting place: the whole arm outwards and up, elbow and wrist inwards, the finger opened.
    A large male's are half as wide, because its arms are twice as long."""
    result = {}
    for kind in ARMS:
        k = 0.55 if kind else 1.0
        merus = about((0, -side, 0), out * 0.7) @ bend(up * 0.7)
        carpus = about((0, side, 0), k * elbow) @ merus
        result[kind] = merus, (carpus, about((0, side, 0), k * wrist) @ bend(k * hand_up) @ carpus), gape * (0.8 if kind else 1.0)
    return result


def aim(side, merus, carpus, hand, gape=0.0):
    """Arms that point in these directions, given for the right side and in the space of the body."""
    result, up = {}, np.array([0, 1.0, 0])
    first = None
    for kind in ARMS:
        a, b, c = Arm(kind, side).pieces()

        def turned(goal, rest):
            return frame(flipped(goal, side), up) @ frame(rest, up).T
        first = turned(merus, a) if first is None else first
        result[kind] = first, (turned(carpus, b), turned(hand, c)), gape
    return result


CRAWL_TIME, CRAWL_SPEED = 0.70, 0.3         # seconds for a step, lengths per second
DART_TIME, DART_SPEED = 0.40, 1.0
ON_GROUND = 0.62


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

    def idle(phase):
        """Hovers a little over the ground, legs hanging loosely, held up by its swimming legs."""
        pose = Pose()
        pose.shift = np.array([0.003 * sine(phase), 0.050 + 0.008 * sine(phase, 1, 90), 0.004 * sine(phase, 1, 40)])
        pose.turn = bend(3 + 1.2 * sine(phase, 1, 30))
        pose.tail = 1 + sine(phase, 1, 60), 1.5 + 1.2 * sine(phase, 1, 80), 2 + 1.4 * sine(phase, 1, 100), 2 * sine(phase, 1, 130)
        pose.pleopods = beat(phase, 5, 20, 6)
        for _, side in SIDES:
            for number in WALKING:
                lag = 80 * number + 140 * (side > 0)
                pose.feet[number, side] = (side * (-0.026 + 0.008 * sine(phase, 1, lag)), 0.022 + 0.014 * sine(phase, 1, lag + 60), 0.018 * sine(phase, 1, lag))
            pose.feet[1, side] = (0, 0.050 + 0.004 * sine(phase, 1, 60 * side), -0.004 + 0.006 * sine(phase, 1, 60 * side + 50))
            wave = sine(phase, 1, 70 * side)
            pose.arms[side] = nudge(side, 1.5 * wave, 1 + 1.5 * wave, 2 * wave, 3 * sine(phase, 1, 40 + 70 * side), -1 + 1.5 * wave, 4 + 4 * sine(phase, 1, 90 * side))
            pose.antennae[side] = feel(side, 4 * sine(phase, 1, 60 * side), 3 * sine(phase, 1, 40 + 70 * side), 6 * sine(phase, 1, 70 + 60 * side), 3 * sine(phase, 1, 100 + 70 * side))
            pose.antennules[side] = bend(5 * sine(phase, 2, 70 * side))
        return pose
    clips["idle"] = make_clip(4.0, 100, idle)

    def rest(phase):
        """Stands; its thin first legs pick up something from the ground and bring it to the mouth, a pincer opens and closes."""
        pose = Pose()
        pose.shift = np.array([0, 0.002 * sine(phase, 2), 0])
        pose.tail = 0.6 * sine(phase, 1, 40), 0.7 * sine(phase, 1, 60), 0.8 * sine(phase, 1, 80), 1.5 * sine(phase, 1, 110)
        for _, side in SIDES:
            start = 0.06 if side > 0 else 0.52
            down, to_mouth = bump(phase, start, start + 0.20), bump((phase - start) % 1, 0.18, 0.40)
            pose.feet[1, side] = (side * (0.008 * down - 0.034 * to_mouth), -0.036 * down + 0.036 * to_mouth, -0.006 * down + 0.050 * to_mouth)
            pose.antennae[side] = feel(side, 7 * sine(phase, 1, 70 * side), 3 * sine(phase, 1, 20 + 80 * side), 9 * sine(phase, 1, 60 + 70 * side), 3 * sine(phase, 2, 90 * side))
            pose.antennules[side] = bend(6 * sine(phase, 3, 80 * side))
        pose.arms = {1: nudge(1, wrist=3 * bump(phase, 0.35, 0.65), gape=9 * bump(phase, 0.40, 0.62)), -1: nudge(-1, elbow=-3 * bump(phase, 0.05, 0.40), gape=7 * bump(phase, 0.08, 0.30))}
        pose.eyes = {1: about((0, -1, 0), 10 * bump(phase, 0.45, 0.60)), -1: about((0, 1, 0), 10 * bump(phase, 0.70, 0.85))}
        lift = bump(phase, 0.42, 0.52)
        pose.feet[4, 1] = (0.01 * lift, 0.030 * lift, 0)
        pose.pleopods = [2.5 * sine(phase, 1, 40 * n) for n in range(5)]
        return pose
    clips["rest"] = make_clip(5.0, 100, rest)

    def walk(time, speed, height, lift, reach):
        """Forwards. A foot on the ground stays there, so under the body it moves back; the step runs along each side
        from the last leg to the first, and the two of a pair take turns."""
        stride = time * ON_GROUND * speed

        def pose_at(phase):
            pose = Pose()
            pose.shift = np.array([0.002 * sine(phase, 1, 90), height + 0.003 * sine(phase, 2, 30), 0])
            pose.turn = bend(0.5 * sine(phase, 2, 60))
            pose.tail = 0.6 * sine(phase, 2), 0.7 * sine(phase, 2, 30), 0.8 * sine(phase, 2, 60), 1.2 * sine(phase, 2, 90)
            for _, side in SIDES:
                for number in WALKING:
                    at = (phase + 0.5 * (side > 0) + 0.36 * number) % 1.0
                    if at < ON_GROUND:
                        along, up = 2 * at / ON_GROUND - 1, 0.0
                    else:
                        share = (at - ON_GROUND) / (1 - ON_GROUND)
                        along, up = np.cos(np.pi * share), np.sin(np.pi * share)
                    centre = {3: 0.018, 4: 0.0, 5: -0.022}[number]
                    pose.feet[number, side] = (-side * 0.012, lift * up, along * stride / 2 + centre)
                swing = sine(phase, 1, 90 * side)
                pose.feet[1, side] = (0, 0.020 + 0.005 * swing, 0.010 * sine(phase, 1, 90 * side + 60))
                pose.arms[side] = nudge(side, reach + 0.8 * swing, 2, swing, -swing, 1.0 * sine(phase, 2, 40), 3)
                pose.antennae[side] = feel(side, reach + 2.5 * swing, 1.5 * sine(phase, 2, 50), -2 * reach + 3 * sine(phase, 1, 90 * side + 60), 1.5 * sine(phase, 1, 60))
                pose.antennules[side] = bend(2.5 * swing)
            pose.pleopods = [3 * sine(phase, 1, 50 * n) for n in range(5)]
            return pose
        return pose_at
    clips["crawl"] = make_clip(CRAWL_TIME, 50, walk(CRAWL_TIME, CRAWL_SPEED, 0.002, 0.032, 0))
    clips["dart"] = make_clip(DART_TIME, 32, walk(DART_TIME, DART_SPEED, -0.004, 0.045, -4))

    def swim(phase):
        """Glides through the water on its beating swimming legs, walking legs folded, arms held ahead."""
        pose = Pose()
        pose.shift = np.array([0, 0.080 + 0.006 * sine(phase, 1, 60), 0])
        pose.turn = bend(1 + 0.8 * sine(phase, 1, 60))
        pose.tail = -2 + 0.8 * sine(phase, 1, 60), -5 + 1.0 * sine(phase, 1, 80), -7 + 1.2 * sine(phase, 1, 100), -6 + 2 * sine(phase, 1, 120)
        pose.pleopods = beat(phase, 5, 32, 8)
        for _, side in SIDES:
            for number in LEGS:
                sway = 0.04 * sine(phase, 1, 50 * number + 90 * (side > 0))
                if number == 1:
                    pose.legs[number, side] = (0.22, -0.10 + sway, -0.9), (0.0, -0.20 + sway, -0.9)
                else:
                    back = (number - 3) * 0.14
                    pose.legs[number, side] = (0.50, -0.05 + sway, -0.42 + 2 * back), (0.12, -0.34 + sway, 0.75)
            pose.arms[side] = aim(side, (0.30, -0.02 + 0.02 * sine(phase, 1, 90 * side), -1), (0.10, -0.06, -1), (-0.16, -0.03 + 0.02 * sine(phase, 1, 60), -1), 2)
            pose.antennae[side] = feel(side, 10 + 2 * sine(phase, 1, 60 * side), -2 + 1.5 * sine(phase, 1, 60 * side), 26 + 3 * sine(phase, 1, 90 + 40 * side), -6 + 2 * sine(phase, 1, 100 + 60 * side))
            pose.antennules[side] = bend(-3 + 2 * sine(phase, 1, 70 * side))
        return pose
    clips["swim"] = make_clip(1.6, 90, swim)

    def jet(phase):
        """Flees with the tail ahead, which is why the model is turned round: the abdomen snaps under the body in a third of a
        beat and stretches again more slowly, and arms, legs and feelers trail behind."""
        def curl_at(late):
            b = (phase * 3 - late) % 1
            share = b / 0.36 if b < 0.36 else 1 - (b - 0.36) / 0.64
            return share ** 2 * (3 - 2 * share)
        first, second, third = curl_at(0), curl_at(0.05), curl_at(0.10)
        pose = Pose()
        pose.shift = np.array([0, 0.080 + 0.030 * first, 0.02 * first])
        pose.turn = bend(-3 + 11 * second)
        pose.tail = -2 + 28 * first, -3 + 42 * first, -4 + 44 * second, -4 + 40 * third
        pose.pleopods = [-22 - 6 * first] * 5
        for _, side in SIDES:
            for number in LEGS:
                sway = 0.05 * sine(phase, 3, 60 * number)
                pose.legs[number, side] = (0.14 + 0.06 * number, -0.20 + sway, -1.0), (0.05, -0.14 - 0.02 * number + sway, -1.0)
            pose.arms[side] = aim(side, (0.16, -0.10 - 0.04 * second, -1), (0.02, -0.04 - 0.04 * second, -1), (-0.06, 0.02 - 0.05 * second, -1), 1)
            pose.antennae[side] = feel(side, -12, -8 + 3 * third, -112 + 5 * third, 4 * third)
            pose.antennules[side] = bend(-4 + 5 * third)
        return pose
    clips["jet"] = make_clip(1.0, 60, jet, (0, 180, 0))
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    prawn = build()

    def of_male(simple):
        return sum(len(prawn.male.get(n, simple.get(n, b.mesh)).faces) for n, b in prawn.bones.items())
    print(f"{len(prawn.faces())} faces, {prawn.far_faces()} from afar; of a large male {of_male({})} and {of_male(prawn.far)}")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", prawn.json(bounds=(1.0, 0.5, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for look, male in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{look}.png", *(layout_picture(prawn) if args.layout else paint(prawn, male)))
    check_layout(prawn)
