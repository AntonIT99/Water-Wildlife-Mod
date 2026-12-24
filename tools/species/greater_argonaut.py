"""Greater argonaut or paper nautilus (Argonauta argo): model, both textures and animations.

    python tools/species/greater_argonaut.py            writes the four asset files
    python tools/species/greater_argonaut.py --layout   writes textures that show the layout instead

A female with a shell of 15 cm at real size: 16 units to the block, so 2.4 units from the rear of the last whorl to the lip. She lies along Z, the
head towards -Z, with the middle of shell and arms at z = 0 and the lowest knobs at y = 0.

The shell hangs as photographs of living ones show it: keel below, coil behind and above, the opening up and ahead, so that the funnel points out over
the lip. Its side is drawn as it grew. The outline of the keel is a spiral, given by its distance from the middle of the coil at some angles, and
from each of its points the edge of the opening of that time runs back to the middle. These old edges are the lines of the mesh, the course of the painted
ribs, and the last of them is the edge of the opening. The knobs are cut out of the sides, which reach a little beyond the keel.

The octopus sits in the opening. Her first pair of arms arches back over the head and spreads a web over the rear half of each side.

The male is another animal, a dwarf of 2 cm without shell and webs. He hangs on bones of his own, `dwarf` and `dwarf_arm_...`, which carry
nothing on a female, because he turns and settles about another point than she does. All of hers carry nothing on a male.
"""
import argparse
import functools

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "greater_argonaut"
WIDTH, HEIGHT = 512, 256
DENSITY = 72             # texels per unit: a texel is about 0.9 mm of argonaut
EYE_DENSITY = 100
SIDES = ((1, "right"), (-1, "left"))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def table(rows):
    """Linear between rows, the first column being the place: gives a function that returns the other columns."""
    rows = np.asarray(rows, float)
    return lambda at: np.array([np.interp(at, rows[:, 0], rows[:, i]) for i in range(1, rows.shape[1])])


# ---------------------------------------------------------------------------------------------
# The plane of symmetry. A place in it is (ahead, up) from the middle of the coil. The shell is described with its opening level, as it lies on a
# photograph, and then tilted by as much as it is in the water.

TILT = np.radians(22)
MIDDLE = (0.77, 1.327)       # how far ahead of the middle of the coil z = 0 lies, and how high that is above y = 0


def tilted(ahead, up):
    return ahead * np.cos(TILT) + up * np.sin(TILT), up * np.cos(TILT) - ahead * np.sin(TILT)


def space(x, ahead, up):
    return np.array([x, up + MIDDLE[1], MIDDLE[0] - ahead])


# ---------------------------------------------------------------------------------------------
# Shell. `k` is the angle at which a rib reaches the keel, in degrees from the front over the top, the rear and below: the coil begins at 0,
# the lip is at LIP. `t` runs along the rib, 0 in the middle of the coil and 1 at the keel.

LIP = 367.0
KEEL = table([(0, .10), (30, .125), (59, .172), (92, .285), (115, .345), (138, .415), (169, .520), (202, .655), (223, .790), (247, .910), (267, .995), (288, 1.105),
              (304, 1.225), (320, 1.350), (337, 1.500), (350, 1.608), (360, 1.675), (LIP, 1.706)])
SWEEP = table([(0, 15), (90, 25), (200, 34), (290, 50), (340, 66), (LIP, 76)])      # by how much a rib is bent towards the opening on its way inwards
FULL = table([(200, 0), (270, .035), (330, .100), (LIP, .135)])      # by how much a rib is bowed outwards: the opening ends in a full curve, not in a straight cut
HALF = table([(0, .06), (60, .085), (95, .115), (170, .185), (225, .235), (290, .300), (340, .355), (LIP, .385)])  # widest half width
KEEL_HALF = table([(0, .022), (95, .034), (225, .048), (LIP, .062)])
BULGE = table([(0, .86), (.10, .92), (.26, 1.0), (.60, .80), (.82, .46), (1, 0)])       # of the side, from the coil to the keel
OVER = 8.0                   # the mesh goes on beyond the lip by so many degrees, and the texture cuts out the even curve of the opening
COIL_AT = (0, 50, 95)
WALL_AT = (95, 135, 170, 200, 225, 249, 272, 293, 313, 331, 349, LIP, LIP + OVER)
WALL_ROWS, COIL_ROWS = (0.02, 0.26, 0.62, 1.0), (0.02, 0.55, 1.0)
KNOB = 0.080                 # how far the knobs stand out
BRIM = 0.105                 # how far the sheet for them reaches beyond the straight edges of the mesh
KNOBS = 36                   # and as many ribs
PITCH, TOOTH = 12, 9         # texels for a knob along the keel and in height: whole ones, so that all come out alike


@functools.cache
def keel_way():
    """How long the keel is up to each angle, as a share of the whole."""
    at = np.linspace(0, LIP, 735)
    r, a = KEEL(at)[0], np.radians(at)
    points = np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return at, way / way[-1], way[-1]


def bowed(k, t):
    """How far out on its rib a point lies, as a share of the distance of the keel."""
    return t + FULL(k)[0] * (4 * t * (1 - t)) ** 0.85


def flat_shell(k, t, beyond=0.0):
    """Where a point of the shell lies in the plane of symmetry before it is tilted. The angles turn from the front over the top, as up is positive."""
    r = KEEL(k)[0] * bowed(k, t) + beyond
    turn = np.radians(k + SWEEP(k)[0] * (1 - t))
    return r * np.cos(turn), r * np.sin(turn)


def shell_point(k, t, beyond=0.0):
    ahead, up = flat_shell(k, t, beyond)
    x = KEEL_HALF(k)[0] + (HALF(k)[0] - KEEL_HALF(k)[0]) * BULGE(t)[0] + 0.12 * beyond
    return space(x, *tilted(ahead, up))


def side_uv(ahead, up):
    """The sides are shown as they are seen from beside, head to the left."""
    return -ahead * DENSITY, -up * DENSITY


def add_side(mesh, island, columns, rows, far=False):
    for a, b in zip(columns, columns[1:]):
        inside = space(0, *tilted(*flat_shell((a + b) / 2, 0.6)))
        middle = far and b > LIP
        for s, t in zip(rows, rows[1:]):
            corners = [(a, s), (b, s), (b, t), (a, t)]
            brim = [BRIM + 0.025 if far and v == 1 else 0.0 for _, v in corners]     # from afar the knobs have no faces of their own
            flat = [flat_shell(k, v, beyond) for (k, v), beyond in zip(corners, brim)]
            points = [shell_point(k, v, beyond) for (k, v), beyond in zip(corners, brim)]
            cells = [(points, flat)]
            if middle and s < 0.1:      # the curve of the lip needs a point more, which the next column does not have
                bend, spot = (LIP + OVER, 0.30), 0.35
                cells = [(points[:2] + [shell_point(*bend), points[2]], flat[:2] + [flat_shell(*bend), flat[2]]), ([points[0], points[2], points[3]], [flat[0], flat[2], flat[3]])]
            for shape, spots in cells:
                for side in (1, -1):
                    mesh.add([p * (side, 1, 1) for p in shape], [side_uv(*p) for p in spots], inside=inside * (side, 1, 1), island=island, attrs=spots, mirrored=far or side == -1)


def add_knobs(mesh, columns):
    """The two rows of knobs: sheets that stand on the edges of the keel."""
    at, share, _ = keel_way()
    for a, b in zip(columns, columns[1:]):
        corners = [(a, 0), (b, 0), (b, 1), (a, 1)]
        spots = [(np.interp(k, at, share) * KNOBS, v) for k, v in corners]
        for side in (1, -1):
            mesh.add([shell_point(k, 1, v * KNOB) * (side, 1, 1) for k, v in corners], [(n * PITCH, -v * TOOTH) for n, v in spots], outward=(side, 0, 0), island="knobs",
                     attrs=[(k, n, v) for (k, v), (n, _) in zip(corners, spots)], mirrored=side == -1)


def painted_brim():
    """Not part of the model: where the sides go on beyond the keel on the texture, for the knobs of the far version."""
    mesh = Mesh()
    for island, columns in (("coil", COIL_AT), ("wall", WALL_AT[:-1])):
        for a, b in zip(columns, columns[1:]):
            corners = [(a, 1, 0.0), (b, 1, 0.0), (b, 1, BRIM), (a, 1, BRIM)]
            flat = [flat_shell(*corner) for corner in corners]
            mesh.add([shell_point(*corner) for corner in corners], [side_uv(*p) for p in flat], outward=(1, 0, 0), island=island, attrs=flat)
    return mesh.faces


def add_shell(mesh, far=False):
    coil, wall = ((0, 95), (95, 140, 180, 215, 249, 281, 313, 341, LIP + OVER)) if far else (COIL_AT, WALL_AT)
    add_side(mesh, "coil", coil, (0.02, 1.0) if far else COIL_ROWS, far)
    add_side(mesh, "wall", wall, (0.02, 0.62, 1.0) if far else WALL_ROWS, far)
    if not far:
        add_knobs(mesh, (*COIL_AT, *WALL_AT[1:-1]))
    at, share, length = keel_way()
    for a, b in zip((*coil, *wall[1:]), (*coil[1:], *wall[1:])):
        b = min(b, LIP)
        if b <= a:
            continue
        way = [np.interp(k, at, share) * length for k in (a, b)]
        island = "keel_1" if way[1] <= length / 2 + 0.3 else "keel_2"      # too long for one row of the texture
        ends = [(a, way[0], 1), (b, way[1], 1), (b, way[1], -1), (a, way[0], -1)]
        mesh.add([shell_point(k, 1) * (side, 1, 1) for k, _, side in ends], [(w * DENSITY, side * KEEL_HALF(k)[0] * DENSITY) for k, w, side in ends],
                 inside=space(0, *tilted(*flat_shell((a + b) / 2, 0.6))), island=island, attrs=[(k, w / length, side * KEEL_HALF(k)[0]) for k, w, side in ends], mirrored=far)


# ---------------------------------------------------------------------------------------------
# Body: rings across a line that rises out of the shell. Place ahead and up, half width, half height, slope of the line in degrees.

MANTLE = ((0.22, -0.34, 0.12, 0.14, 38), (0.40, -0.18, 0.235, 0.28, 38), (0.68, 0.06, 0.265, 0.34, 36), (0.98, 0.29, 0.262, 0.325, 30), (1.12, 0.38, 0.215, 0.27, 26))
HEAD = ((1.02, 0.34, 0.200, 0.26, 26), (1.20, 0.455, 0.262, 0.30, 18), (1.42, 0.520, 0.255, 0.285, 8), (1.62, 0.530, 0.215, 0.235, 0), (1.77, 0.515, 0.145, 0.155, -4))
TURNS = (0, 38, 74, 110, 146, 180)
EYE, EYE_AXIS = space(0.232, 1.335, 0.525), unit((1, 0.05, -0.16))
DOME = ((0.0, 0.215, 0.205), (0.105, 0.158, 0.152))      # out along the axis, radius along the head and upright
SWELL = 0.140
FUNNEL = ((1.24, 0.17, 0.115, 0.075), (1.58, 0.115, 0.085, 0.065), (1.86, 0.105, 0.058, 0.048))


def cross_ring(row, turns):
    ahead, up, w, h, slope = row
    c, s = np.cos(np.radians(slope)), np.sin(np.radians(slope))
    t = np.radians(turns)
    return np.array([space(w * np.sin(a) ** 0.9 if 0 < a < 3.1 else 0.0, ahead - s * h * np.cos(a), up + c * h * np.cos(a)) for a in t])


def way_along(rows):
    return np.concatenate([[0], np.cumsum([np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(rows, rows[1:])])])


def add_body(mesh, island, rows, far=False):
    turns = TURNS if not far else (0, 74, 146, 180) if island == "head" else (0, 90, 180)
    if far:
        rows = (rows[0], *rows[2:]) if island == "head" else (rows[1], rows[2], rows[4])
    rings = [cross_ring(row, turns) for row in rows]
    along = way_along(rows)
    if far:
        along = np.interp([row[0] for row in rows], [row[0] for row in (HEAD if island == "head" else MANTLE)], way_along(HEAD if island == "head" else MANTLE))
    arcs = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]) for ring in rings]
    middle = [np.interp(80, turns, arc) for arc in arcs]     # the middle of the side lies level on the texture
    for i in range(len(rings) - 1):
        inside = np.concatenate([rings[i][[0, -1]], rings[i + 1][[0, -1]]]).mean(axis=0)
        for j in range(len(turns) - 1):
            corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            for side in (1, -1):
                mesh.add([rings[a][b] * (side, 1, 1) for a, b in corners], [(along[a] * DENSITY, (arcs[a][b] - middle[a]) * DENSITY) for a, b in corners], inside=inside,
                         island=island, attrs=[(along[a], arcs[a][b] - middle[a], turns[b] / 180, along[-1]) for a, b in corners], mirrored=far or side == -1)
    return rings


def add_mantle(mesh, far=False):
    add_body(mesh, "mantle", MANTLE, far)


def add_head(mesh, far=False):
    rings = add_body(mesh, "head", HEAD, far)
    if not far:      # the mouth between the arms
        ring, centre = rings[-1], space(0, HEAD[-1][0] - 0.01, HEAD[-1][1])
        for side in (1, -1):
            for j in (0, 2):
                points = [centre, ring[j], ring[j + 1], ring[j + 2]]
                mesh.add([p * (side, 1, 1) for p in points], [(p[0] * DENSITY, -p[1] * DENSITY) for p in points], outward=(0, 0, -1), island="mouth",
                         attrs=[(p[0], p[1] - centre[1]) for p in points], mirrored=side == -1)
            p = [centre, ring[4], ring[5]]
            mesh.add([q * (side, 1, 1) for q in p], [(q[0] * DENSITY, -q[1] * DENSITY) for q in p], outward=(0, 0, -1), island="mouth",
                     attrs=[(q[0], q[1] - centre[1]) for q in p], mirrored=side == -1)
    for side, _ in SIDES:
        add_eye(mesh, side, EYE, EYE_AXIS, DOME, SWELL, far)


def add_eye(mesh, side, eye, axis, dome, swell, far=False, count=8):
    ahead = unit(np.array([0, 0, -1.0]) + axis * axis[2])
    up = np.cross(ahead, axis)
    up *= np.sign(up[1])
    turns = np.radians((np.arange(count) + 0.5) * 360 / count)
    if far:      # the flat disc lies on the head
        dome, swell = (dome[0], (0.045, *dome[1][1:])), 0.07
    rings = [[eye + out * axis + a * np.cos(t) * ahead + b * np.sin(t) * up for t in turns] for out, a, b in dome]
    reach = (dome[0][1] + 0.035, dome[1][1])     # on the texture the slope lies flat around the eye
    flip = np.array([side, 1, 1])
    spot = lambda r, k: (reach[r] * np.cos(turns[k]), reach[r] * np.sin(turns[k]))
    if not far:
        for k in range(count):
            m = (k + 1) % count
            corners = [(0, k), (0, m), (1, m), (1, k)]
            mesh.add([rings[i][j] * flip for i, j in corners], [(-spot(i, j)[0] * DENSITY, -spot(i, j)[1] * DENSITY) for i, j in corners],
                     inside=(eye - 0.1 * axis) * flip, island="lid", attrs=[(*spot(i, j), reach[1], reach[0]) for i, j in corners], mirrored=side == -1)
    _, a, b = dome[1]
    centre = eye + swell * axis
    for k in range(0, count, 2):
        picks = [(k + j) % count for j in range(3)]
        spots = [(0, 0)] + [(np.cos(turns[j]), np.sin(turns[j])) for j in picks]
        mesh.add([p * flip for p in [centre] + [rings[1][j] for j in picks]], [(-c * a * EYE_DENSITY, -s * b * EYE_DENSITY) for c, s in spots],
                 outward=axis * flip, island="eye", attrs=spots, mirrored=far or side == -1)


def add_funnel(mesh, far=False):
    turns = np.radians(np.linspace(-90, 270, 4 if far else 6))
    rows = FUNNEL[::2] if far else FUNNEL
    rings = [np.array([space(a * np.cos(t), ahead, up + b * np.sin(t)) for t in turns]) for ahead, up, a, b in rows]
    for i in range(len(rings) - 1):
        inside = np.concatenate([rings[i], rings[i + 1]]).mean(axis=0)
        for k in range(len(turns) - 1):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            mesh.add([rings[a][b] for a, b in corners], [(rows[a][0] * DENSITY, turns[b] / 2 / np.pi * 30) for a, b in corners], inside=inside, island="funnel",
                     attrs=[(rows[a][0], turns[b] / 2 / np.pi) for a, b in corners], mirrored=far)
    if not far:
        ring = rings[-1] + (0, 0, 0.02)
        mesh.add(ring[:4], [(0, 0), (4, 0), (4, 4), (0, 4)], outward=(0, 0, -1), island="hole", mirrored=True)
        mesh.add([ring[3], ring[4], ring[0]], [(0, 0), (4, 0), (4, 4)], outward=(0, 0, -1), island="hole", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Arms: a line of points (to the side, ahead, up) with the half width at each. The skin on the outside has three sides; the side with the suckers is a sheet that
# is wider than the arm, out of whose edges the suckers are cut. It looks away from the head, as the arms bend back from the mouth.

ARMS = {
    1: (((0.070, 1.66, 0.600), (0.130, 1.60, 0.775), (0.215, 1.26, 0.880), (0.300, 0.84, 0.720), (0.405, 0.40, 0.450), (0.405, 0.06, 0.210), (0.300, -0.24, 0.060)),
        (0.080, 0.084, 0.086, 0.094, 0.098, 0.082, 0.040)),
    2: (((0.105, 1.66, 0.600), (0.215, 1.96, 0.715), (0.285, 2.23, 0.640), (0.300, 2.38, 0.400), (0.265, 2.34, 0.150)), (0.078, 0.072, 0.058, 0.040, 0.012)),
    3: (((0.115, 1.66, 0.480), (0.245, 1.93, 0.400), (0.320, 2.12, 0.200), (0.335, 2.14, -0.060), (0.300, 2.02, -0.280)), (0.076, 0.070, 0.056, 0.038, 0.012)),
    4: (((0.055, 1.68, 0.400), (0.105, 1.92, 0.210), (0.135, 2.02, -0.040), (0.140, 1.99, -0.300), (0.115, 1.86, -0.500)), (0.074, 0.068, 0.054, 0.037, 0.012)),
}
HUB = np.array(space(0, 1.30, 0.42))      # what the suckers look away from
JOINT = 2                                 # the point at which the tip begins
SETBACK = 0.07                            # it reaches back into the base by this much, which closes the joint when it bends


@functools.cache
def arm_line(arm):
    """Points, the directions along, to the side and to the suckers, half widths and the way to each point."""
    places, widths = ARMS[arm]
    points = np.array([space(*p) for p in places])
    along = np.array([unit(points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)]) for i in range(len(points))])
    suckers = []
    for p, a in zip(points, along):
        out = p - HUB + (0.25 * p[0], 0, 0)
        suckers.append(unit(out - a * (out @ a)))
    suckers = np.array(suckers)
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return points, along, np.cross(along, suckers), suckers, np.array(widths), way


SECTION = ((-1, 0), (-0.62, -1.0), (0.62, -1.0), (1, 0))     # to the side, to the suckers, in half widths
REACH = 1.65


def reach_of(s):
    """Half width of the sheet with the suckers, in half widths of the arm. At the root it is as wide as the arm, or its corners would stand out of the head."""
    return np.interp(s, (0.0, 0.1), (0.95, REACH))


def arm_ring(point, side, suckers, w, reach):
    ring = [point + w * (a * side + b * suckers) for a, b in SECTION]
    return ring + [point - w * reach * side, point + w * reach * side]


def add_arm_part(mesh, arm, side, first, last, back=0.0, far=False):
    points, along, across, suckers, widths, way = arm_line(arm)
    stations = [first, last] if far else list(range(first, last + 1))
    rings = [(way[i], widths[i], arm_ring(points[i], across[i], suckers[i], widths[i], reach_of(way[i]))) for i in stations]
    if back:
        i = stations[0]
        w = widths[i] * 0.90
        rings[0] = (way[i] - back, w, arm_ring(points[i] - back * along[i], across[i], suckers[i], w, REACH))
    flip = np.array([side, 1, 1])
    slope = np.hypot(0.38, 1.0)
    arcs = np.array([-0.62 - slope, -0.62, 0.62, 0.62 + slope])
    for (s0, w0, r0), (s1, w1, r1) in zip(rings, rings[1:]):
        inside = np.mean(r0[:4] + r1[:4], axis=0)
        strips = [(0, 1), (1, 2), (2, 3)] if not far else [(0, 3)]
        for a, b in strips:
            ends = [(s0, w0, a), (s1, w1, a), (s1, w1, b), (s0, w0, b)]
            shape = [r0[a], r1[a], r1[b], r0[b]]
            if far:   # one bent sheet instead of three sides: its middle line is the back of the arm
                shape = [r0[1] * 0.5 + r0[2] * 0.5 + 1.2 * (r0[0] - r0[3]) / 2, r1[1] * 0.5 + r1[2] * 0.5 + 1.2 * (r1[0] - r1[3]) / 2, r1[1] * 0.5 + r1[2] * 0.5 - 1.2 * (r1[0] - r1[3]) / 2,
                         r0[1] * 0.5 + r0[2] * 0.5 - 1.2 * (r0[0] - r0[3]) / 2]
            mesh.add([p * flip for p in shape], [(s * DENSITY, arcs[k] * w * DENSITY) for s, w, k in ends], inside=inside * flip, island=f"arm_{arm}",
                     attrs=[(s, arcs[k] * w, w, way[-1]) for s, w, k in ends], mirrored=far or side == -1)
        ends = [(s0, w0, -reach_of(s0)), (s1, w1, -reach_of(s1)), (s1, w1, reach_of(s1)), (s0, w0, reach_of(s0))]
        shape = [r0[4], r1[4], r1[5], r0[5]]
        mesh.add([p * flip for p in shape], [(s * DENSITY, a * w * DENSITY) for s, w, a in ends], outward=(suckers[stations[0]] + suckers[stations[-1]]) * flip,
                 island=f"suckers_{arm}", attrs=[(s, a * w, w, way[-1]) for s, w, a in ends], mirrored=far or side == -1)


# ---------------------------------------------------------------------------------------------
# Webs: sheets a little outside the shell, on the same lines as its mesh. The texture cuts out their edge.

WEB_AT = (135, 170, 200, 225, 249, 272, 293, 313, 331)
WEB_ROWS = (0.05, 0.60, 0.955)
WEB_OUT = (0.050, 0.055, 0.030)       # how far outside
WEB_HUB = (0.405, 0.16, 0.30)


def web_point(k, row):
    point = shell_point(k, WEB_ROWS[row]) + (WEB_OUT[row] + 0.016 * (row == 1) * np.sin(k / 11.0), 0, 0)
    if row == 0:  # at the coil it hangs from the arm, which passes outside the wide edge of the opening
        point[0] = max(point[0], np.interp(k, (135, 200, 331), (0.36, 0.36, 0.40)))
    return point


def add_web(mesh, side, far=False):
    columns = (140, 215, 281, 331) if far else WEB_AT
    lift = np.array((0.06, 0.05, 0.07)) * far       # so few faces would dip into the shell
    flip = (side, 1, 1)
    rows = ((0, 1), (1, 2))
    for a, b in zip(columns, columns[1:]):
        for r, q in rows:
            corners = [(a, r), (b, r), (b, q), (a, q)]
            flat = [flat_shell(k, WEB_ROWS[v]) for k, v in corners]
            mesh.add([(web_point(*c) + (lift[c[1]], 0, 0)) * flip for c in corners], [side_uv(*p) for p in flat], outward=flip * np.array((1, 0, 0)), island="web", attrs=flat, mirrored=far or side == -1)


# ---------------------------------------------------------------------------------------------
# The male, at the same length: from the end of the mantle at z = 1.2 to the tips of the arms at -1.2.

HIS_Y = 1.12              # he swims at the height of her middle
HIS_DENSITY = 80
#              z      half width, up, down, height of the middle
HIS_BODY = ((1.20, 0.0, 0.0, 0.0, 0.0), (1.12, 0.235, 0.215, 0.225, 0.0), (0.84, 0.430, 0.400, 0.415, 0.0), (0.50, 0.440, 0.405, 0.430, 0.0), (0.22, 0.310, 0.295, 0.330, 0.01),
            (0.00, 0.330, 0.310, 0.290, 0.03), (-0.25, 0.200, 0.195, 0.180, 0.03))
HIS_TURNS = (0, 45, 90, 135, 180)
HIS_EYE, HIS_EYE_AXIS = np.array([0.255, HIS_Y + 0.075, -0.005]), unit((1, 0.10, -0.20))
HIS_DOME = ((0.0, 0.215, 0.205), (0.125, 0.150, 0.145))
POUCH = (np.array([-0.275, HIS_Y - 0.225, 0.03]), 0.205)
# azimuth around the mouth in degrees from above, then the line of the arm: how far it stands off the axis at some places, and up
HIS_ARMS = {"right_1": (24, 1.00, 26), "left_1": (-26, 0.94, -30), "right_2": (68, 0.92, -24), "left_2": (-70, 0.99, 26), "right_3": (113, 0.95, 22), "right_4": (156, 0.86, -26),
            "left_4": (-152, 0.90, 24)}
HIS_FUNNEL = ((0.10, -0.27, 0.115), (-0.27, -0.255, 0.060))      # z, height from the axis, half width


def his_ring(row):
    z, w, up, down, mid = row
    t = np.radians(HIS_TURNS)
    c = np.cos(t)
    return np.stack([w * np.sin(t), HIS_Y + mid + np.where(c > 0, up, down) * c, np.full(len(t), z)], axis=1)


def add_his_body(mesh):
    rings = [his_ring(row) for row in HIS_BODY]
    way = np.concatenate([[0], np.cumsum([np.linalg.norm(b - a, axis=1).mean() for a, b in zip(rings, rings[1:])])])
    arcs = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]) for ring in rings]
    for i in range(len(rings) - 1):
        inside = np.array([0, HIS_Y, rings[i][0, 2] / 2 + rings[i + 1][0, 2] / 2])
        for j in range(4):
            corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            for side in (1, -1):
                mesh.add([rings[a][b] * (side, 1, 1) for a, b in corners], [(way[a] * HIS_DENSITY, (arcs[a][b] - arcs[a][2]) * HIS_DENSITY) for a, b in corners], inside=inside,
                         island="his_body", attrs=[(rings[a][b][2], arcs[a][b] - arcs[a][2], HIS_TURNS[b] / 180, way[a]) for a, b in corners], mirrored=side == -1)
    for side, _ in SIDES:
        add_eye(mesh, side, HIS_EYE, HIS_EYE_AXIS, HIS_DOME, 0.165, count=6)
    ring = lambda place: [np.array([a * place[2], HIS_Y + place[1] + b * place[2], place[0]]) for a, b in ((-1, 0.3), (-0.6, -0.8), (0.6, -0.8), (1, 0.3), (-1, 0.3))]
    rear, front = (ring(place) for place in HIS_FUNNEL)
    for k in range(4):
        ends = [(0, k), (1, k), (1, k + 1), (0, k + 1)]
        mesh.add([(rear, front)[a][b] for a, b in ends], [(a * 0.37 * HIS_DENSITY, b * 9) for a, b in ends], inside=np.mean(rear + front, axis=0), island="his_funnel",
                 attrs=[(a, b / 4) for a, b in ends])
    # the bag in which the third left arm lies rolled up
    centre, radius = POUCH
    axis = unit((-0.80, -0.55, -0.15))
    one = unit(np.cross(axis, (0, 0, 1)))
    two = np.cross(axis, one)
    turns = np.radians(np.arange(6) * 60)
    base = [centre + radius * (0.98 * (np.cos(t) * one + np.sin(t) * two)) for t in turns]
    top = [centre + radius * (0.62 * axis + 0.70 * (np.cos(t) * one + np.sin(t) * two)) for t in turns]
    spot = lambda r, k: np.array([np.cos(turns[k]), np.sin(turns[k])]) * (1.0 if r == 0 else 0.62)
    for k in range(6):
        m = (k + 1) % 6
        corners = [(0, k), (0, m), (1, m), (1, k)]
        mesh.add([(base, top)[r][j] for r, j in corners], [spot(r, j) * radius * 1.3 * HIS_DENSITY for r, j in corners], inside=centre, island="pouch", attrs=[tuple(spot(r, j)) for r, j in corners])
    tip = centre + radius * 1.0 * axis
    for k in (0, 2, 4):
        picks = [k, k + 1, (k + 2) % 6]
        mesh.add([tip] + [top[j] for j in picks], [(0, 0)] + [spot(1, j) * radius * 1.3 * HIS_DENSITY for j in picks], outward=axis, island="pouch", attrs=[(0, 0)] + [tuple(spot(1, j)) for j in picks])


def his_arm_line(name):
    """Root, middle and tip of an arm, which leaves the crown and bends back in again."""
    turn, length, curl = HIS_ARMS[name]
    t = np.radians(turn)
    out = np.array([np.sin(t), np.cos(t), 0.0])
    aside = np.array([np.cos(t), -np.sin(t), 0.0])
    base = np.array([0, HIS_Y + 0.03, -0.20])
    bend = np.sin(np.radians(curl))
    return [base + 0.105 * out, base + 0.290 * out + (0, 0, -0.50 * length) - 0.08 * bend * aside,
            base + 0.225 * out + (0, 0, -length) + 0.46 * bend * aside], out, aside


def add_his_arm(mesh, name, first):
    points, out, aside = his_arm_line(name)
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    widths = (0.082, 0.066, 0.0)
    around = ((0, 0.9), (1.0, -0.62), (-1.0, -0.62))        # a ridge outside, the flat side with the suckers inside
    rings = [[p + w * (a * aside + b * out) for a, b in around] for p, w in zip(points, widths)]
    for i in range(2):
        inside = np.mean(rings[i] + rings[i + 1], axis=0)
        for a, b, low, high in ((0, 1, 0.0, 1.0), (1, 2, 1.0, 2.0), (2, 0, 0.0, 1.0)):
            back = a == 2
            ends = [(i, a, high if back else low), (i + 1, a, high if back else low), (i + 1, b, low if back else high), (i, b, low if back else high)]
            mesh.add([rings[r][k] for r, k, _ in ends], [(way[r] * HIS_DENSITY, v * 13 + (0.5 - v % 1 if v < 0 else 0)) for r, _, v in ends], inside=inside, island="his_arm",
                     attrs=[(way[r], v, widths[r]) for r, _, v in ends], mirrored=not first or back)


# ---------------------------------------------------------------------------------------------
# Putting it together.

BODY_PIVOT = space(0, 0.55, -0.45)
HEAD_PIVOT = space(0, 1.05, 0.36)
FUNNEL_PIVOT = space(0, 1.28, 0.18)
CORNER = {"wall": (3, 3), "coil": (212, 3), "keel_1": (3, 152), "keel_2": (3, 163), "knobs": (3, 234), "web": (200, 42), "mantle": (356, 3), "head": (448, 3), "lid": (356, 88), "eye": (396, 88),
          "mouth": (434, 88), "funnel": (458, 88), "arm_1": (3, 174), "suckers_1": (3, 206), "arm_2": (180, 174), "suckers_2": (180, 206), "arm_3": (282, 174), "suckers_3": (282, 206),
          "arm_4": (384, 174), "suckers_4": (384, 206)}
HOLE = (500, 240)
HIS_CORNER = {"his_body": (3, 3), "lid": (240, 3), "eye": (290, 3), "pouch": (340, 3), "his_arm": (240, 60), "his_funnel": (400, 3)}


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    far = model.far

    def both(name, parent, pivot, add, *args, far_args=None):
        """A bone with what is seen from near and from afar."""
        far[name] = Mesh()
        mesh = model.bone(name, parent, pivot)
        add(mesh, *args)
        add(far[name], *args, far=True)
        return mesh

    body = both("body", "root", BODY_PIVOT, add_shell)
    add_mantle(body)
    add_mantle(far["body"], True)
    both("funnel", "body", FUNNEL_PIVOT, add_funnel)
    both("head", "body", HEAD_PIVOT, add_head)
    for side, word in SIDES:
        flip = (side, 1, 1)
        web = both(f"web_{word}", "body", space(*WEB_HUB) * flip, add_web, side)
        add_arm_part(web, 1, side, 0, 6)
        add_arm_part(far[f"web_{word}"], 1, side, 1, 3, far=True)
        add_arm_part(far[f"web_{word}"], 1, side, 3, 5, far=True)
        for arm in (2, 3, 4):
            points = arm_line(arm)[0]
            both(f"arm_{word}_{arm}", "head", points[0] * flip, add_arm_part, arm, side, 0, JOINT)
            both(f"arm_{word}_{arm}_tip", f"arm_{word}_{arm}", points[JOINT] * flip, add_arm_part, arm, side, JOINT, 4, SETBACK)
    # him
    for name in model.bones:
        if name != "root":
            model.male[name] = Mesh()
    model.bone("dwarf", "root", (0, HIS_Y, 0.1))
    model.male["dwarf"] = Mesh()
    add_his_body(model.male["dwarf"])
    for index, name in enumerate(HIS_ARMS):
        model.bone(f"dwarf_arm_{name}", "dwarf", his_arm_line(name)[0][0])
        model.male[f"dwarf_arm_{name}"] = Mesh()
        add_his_arm(model.male[f"dwarf_arm_{name}"], name, index == 0)
    model.brim = painted_brim()
    near = model.faces() + model.brim
    place(near, near + [face for mesh in far.values() for face in mesh.faces], CORNER)
    his = his_faces(model)
    place(his, his, HIS_CORNER)
    return model


def his_faces(model):
    return [face for mesh in model.male.values() for face in mesh.faces]


def place(own, every, corners):
    """Moves every part to its corner of the texture; until now each has texture coordinates of its own."""
    low = {}
    for face in own:
        low[face.island] = np.minimum(low.get(face.island, np.inf), np.min(face.uvs, axis=0))
    for face in every:
        shift = np.floor(np.subtract(corners.get(face.island, HOLE), low[face.island]))
        face.uvs = [tuple(np.array(uv) + shift) for uv in face.uvs]


# ---------------------------------------------------------------------------------------------
# Painting the female.

def ribs_of(ahead, up, first, last):
    """On which rib a point of the side lies and how far along: solves `flat_shell` for k and t."""
    r = np.hypot(ahead, up)
    turn = np.degrees(np.arctan2(up, ahead)) % 360
    turn = np.where((turn < 94) & (last > 200), turn + 360, turn)
    along = np.linspace(0, 1, 101)
    best, rib, place = np.full(r.shape, np.inf), np.zeros(r.shape), np.zeros(r.shape)
    for k in np.arange(first - 4, last + OVER + 4, 0.5):
        keel = KEEL(k)[0]
        t = np.interp(r / keel, np.maximum.accumulate(bowed(k, along)), along) + np.maximum(r / keel - 1, 0)
        off = np.abs(k + SWEEP(k)[0] * (1 - t) - turn)
        closer = off < best
        best, rib, place = np.where(closer, off, best), np.where(closer, k, rib), np.where(closer, t, place)
    return rib, place, r - np.interp(rib, *KEEL_TABLE)


KEEL_TABLE = (np.linspace(0, LIP, 735), KEEL(np.linspace(0, LIP, 735))[0])


def tooth(k):
    """Place within one knob, 0..1, its middle being 0.5; and its number."""
    at, share, _ = keel_way()
    n = np.interp(k, at, share) * KNOBS
    return n % 1, np.floor(n).astype(int)


def shell_colour(k, t, beyond):
    """Creamy white. The ribs stand out by the soft shade between them only, and the sides lose so much light in the game that all the rest is nearly white."""
    phase, number = tooth(k)
    colour = np.broadcast_to(np.array((255, 254, 249.0)), (*k.shape, 3))
    colour = mix(colour, (253, 243, 222), 0.7 * step(290, 150, k) + 0.3 * step(0.30, 0.05, t) * step(330, 290, k))      # warmer towards the coil
    # every rib ends in a tooth; every second one fades out on its way inwards, or they would crowd at the coil
    wavy = number + phase + 0.10 * np.sin(t * 15 + k / 16) * step(1.0, 0.85, t)
    valley = 0.5 + 0.5 * np.cos(2 * np.pi * wavy)
    wide = 0.5 - 0.5 * np.cos(np.pi * (wavy - 0.5))             # the middle of a short rib is the valley between two long ones
    short = step(0.55, 0.30, t)
    shade = valley ** 2.2 * (1 - short) + wide ** 2.6 * short
    shade = shade * step(0.05, 0.22, t) * step(1.04, 0.98, t)
    colour = mix(colour, mix(np.broadcast_to(np.array((192, 182, 172.0)), colour.shape), (196, 168, 136), step(250, 130, k)), 0.60 * shade)
    # smoky brown to black along the oldest part of the keel, and the teeth longer than that
    smoke = step(265, 150, k) * step(0.62 + 0.10 * np.cos(2 * np.pi * phase), 1.02, t)
    colour = mix(colour, ramp(smoke, [0, 0.5, 1], [(214, 186, 148), (122, 88, 66), (44, 34, 34)]), np.clip(smoke * 1.5, 0, 0.95))
    tip = step(0.0, 0.5, beyond / KNOB) * step(300, 215, k)
    return mix(colour, (74, 58, 54), 0.85 * tip)


def knob(k):
    """Outline of the teeth: even triangles with a narrow gap between them."""
    phase, _ = tooth(k)
    return KNOB * np.clip(1.15 - 1.15 * np.abs(2 * phase - 1) / 0.86, 0, 1)


def shell_alpha(ahead, up, k, beyond):
    seen = (beyond <= knob(k)) & (k <= LIP)
    # the edge of the opening is cut in between its corner and the coil
    turn = np.degrees(np.arctan2(up, ahead)) % 360
    r = np.hypot(ahead, up)
    return seen & ~((k > 330) & (r < 0.40) & (turn < 90) & (turn > np.interp(r, (0.10, 0.20, 0.32, 0.41), (0, 20, 50, 74))))


def paint_wall(attrs, first=95, last=LIP):
    k, t, beyond = ribs_of(attrs[..., 0], attrs[..., 1], first, last)
    return shell_colour(k, t, beyond), shell_alpha(attrs[..., 0], attrs[..., 1], k, beyond)


def paint_coil(attrs):
    k, t, beyond = ribs_of(attrs[..., 0], attrs[..., 1], 0, 95)
    return shell_colour(k, t, beyond), beyond <= 0.8 * knob(k)


def paint_knobs(attrs):
    k, n, v = (attrs[..., i] for i in range(3))
    beside = np.abs((np.floor(n % 1 * PITCH) + 0.5) / PITCH - 0.5) * 2           # by whole texels, or the two flanks would differ
    colour = shell_colour(k, np.ones(k.shape), v * KNOB)
    return mix(colour, (214, 202, 186), 0.45 * step(0.35, 0.0, v) * step(0.2, 0.9, beside) * step(230, 290, k)), v <= 1.12 - 1.12 * beside


def paint_keel(attrs):
    k, x = attrs[..., 0], attrs[..., 2]
    phase, _ = tooth(k)
    colour = mix(np.broadcast_to(np.array((255, 252, 244.0)), (*k.shape, 3)), (206, 196, 184), 0.6 * step(0.1, 0.8, np.abs(2 * phase - 1)))
    dark = mix(np.broadcast_to(np.array((50, 38, 37.0)), colour.shape), (104, 80, 64), 0.6 * step(0.3, 0.9, 1 - np.abs(2 * phase - 1)))
    return mix(colour, dark, step(275, 190, k))


DOT = np.array((138, 44, 46.0))
VIOLET = np.array((104, 58, 122.0))
PEARL = np.array((240, 236, 240.0))


def specks(x, y, size, share, seed, radius=0.24):
    """Scattered small dots, 0..1."""
    x, y = x / size, y / size
    ix, iy = np.floor(x), np.floor(y)
    near = np.hypot(x - ix - 0.3 - 0.4 * cell_random(ix, iy, seed), y - iy - 0.3 - 0.4 * cell_random(ix, iy, seed + 1))
    radius = radius * (0.65 + 0.75 * cell_random(ix, iy, seed + 3))
    return (cell_random(ix, iy, seed + 2) < share) * step(radius + 0.10, radius - 0.06, near)


def dots(a, b, seed):
    """The colour cells."""
    turned = (0.8 * a + 0.6 * b, 0.8 * b - 0.6 * a)  # or the grid they are made on would show
    return np.maximum(0.65 * specks(*turned, 0.045, 0.80, seed, 0.30), 0.90 * specks(*turned, 0.066, 0.50, seed + 5, 0.27))


def skin(a, b, red, seed):
    """Pearly white with a bluish and violet gleam; `red` 0..1 says how much of it the open colour cells cover."""
    colour = mix(np.broadcast_to(PEARL, (*a.shape, 3)), (196, 212, 240), 0.55 * step(0.45, 0.80, noise(a * 5, b * 5, seed)))
    colour = mix(colour, (214, 196, 232), 0.45 * step(0.5, 0.8, noise(a * 4 + 9, b * 6, seed + 1)))
    red = np.clip(red + 0.35 * (noise(a * 6 + 3, b * 6, seed + 2) - 0.5), 0, 1)
    colour = mix(colour, (216, 146, 128), 0.62 * red)
    return mix(colour, mix(np.broadcast_to(DOT, colour.shape), VIOLET, step(0.45, 0.65, noise(a * 3, b * 3 + 5, seed + 3))), dots(a, b, seed) * (0.45 + 0.30 * red))


def paint_mantle(attrs):
    s, arc, down = (attrs[..., i] for i in range(3))
    colour = skin(s, arc, 0.62 * step(0.75, 0.2, down) + 0.10, 21)
    return mix(colour, (112, 62, 66), 0.65 * step(0.45, 0.0, s))        # in the shade of the shell


def paint_head(attrs):
    s, arc, down = (attrs[..., i] for i in range(3))
    colour = skin(s, arc, 0.55 * step(0.45, 0.1, down) * step(0.75, 0.45, s) + 0.10, 41)
    colour = mix(colour, (186, 200, 232), 0.4 * step(0.5, 0.75, down))
    return mix(colour, (150, 92, 104), 0.35 * step(0.16, 0.04, s))


def paint_lid(attrs):
    a, b, inner, outer = (attrs[..., i] for i in range(4))
    radius = np.hypot(a, b)
    colour = skin(a, b, 0.30 + 1.6 * np.clip(b, 0, 1), 61)
    colour = mix(colour, (206, 212, 230), 0.45 * step(outer, inner + 0.02, radius))
    return mix(colour, (92, 82, 122), 0.55 * step(inner + 0.022, inner + 0.004, radius))


def paint_eye(attrs):
    """Silvery blue with a round dark pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, turn = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(radius, [0.38, 0.55, 0.78, 1.0], [(206, 224, 242), (166, 196, 228), (214, 226, 238), (142, 164, 204)])
    colour = mix(colour, (242, 247, 250), 0.45 * (np.sin(turn * 9 + 1) > 0.35) * step(0.45, 0.55, radius) * step(0.95, 0.85, radius))
    colour = mix(colour, (66, 70, 100), step(0.44, 0.38, radius))
    colour = mix(colour, (14, 13, 22), step(0.38, 0.32, radius))
    colour = mix(colour, (170, 190, 210), 0.75 * step(0.15, 0.08, np.hypot(a - 0.14, b - 0.17)))
    return mix(colour, (86, 78, 116), 0.75 * step(0.88, 0.96, radius))


def paint_funnel(attrs):
    s, turn = attrs[..., 0], attrs[..., 1]
    return mix(skin(s, turn, np.full(s.shape, 0.05), 75), (190, 180, 206), 0.6 * step(1.79, 1.84, s))


def paint_mouth(attrs):
    radius = np.hypot(attrs[..., 0], attrs[..., 1])
    colour = skin(attrs[..., 0], attrs[..., 1], np.full(radius.shape, 0.05), 51)
    colour = mix(colour, (170, 146, 172), 0.55 * step(0.03, 0.12, radius))      # in the shade between the arms
    return mix(colour, (88, 62, 68), 0.8 * step(0.028, 0.012, radius))


def paint_arm(attrs, arm):
    s, v, half, length = (attrs[..., i] for i in range(4))
    red = {1: 0.45, 2: 0.42, 3: 0.25, 4: 0.12}[arm] * step(0.75, 0.25, np.abs(v) / half / 1.7) * step(1.0, 0.35, s / length)
    colour = skin(s, v + arm, red, 100 + 10 * arm)
    return mix(colour, (232, 230, 240), 0.4 * step(0.8, 1.6, np.abs(v) / half))


def paint_suckers(attrs, arm):
    """Two rows of suckers, those of one row opposite the gaps of the other. They touch one another, so that the edge of the arm runs in even scallops."""
    s, v, half, length = (attrs[..., i] for i in range(4))
    place = (s / 0.105 + (v > 0) * 0.5) % 1 - 0.5
    bow = np.sqrt(np.clip(1 - (2 * place) ** 2, 0, 1))
    edge = half * (1.02 + 0.50 * bow * step(0.10, 0.18, s))
    near = np.hypot(place * 2, (np.abs(v) / half - 1.0) / 0.50)
    colour = skin(s, v, np.full(s.shape, 0.05), 160 + arm)
    colour = mix(colour, (216, 200, 218), 0.45)
    colour = mix(colour, (244, 238, 244), 0.85 * step(1.05, 0.75, near))
    colour = mix(colour, (222, 208, 224), 0.60 * step(0.45, 0.20, near))
    return colour, np.abs(v) <= edge


def paint_web(attrs):
    """A thin skin: the ribs of the shell show through it, under a breath of pink and fine mauve dots."""
    ahead, up = attrs[..., 0], attrs[..., 1]
    k, t, _ = ribs_of(ahead, up, 120, 340)
    front = 296 + 26 * step(0.0, 0.45, t) + 3.5 * np.sin(t * 15 + 0.6) + 2.5 * np.sin(t * 31) - 30 * step(0.60, 0.95, t) ** 1.5
    top = 0.925 + 0.020 * np.sin(k / 3.4) - 0.10 * step(270, 300, k)
    colour = mix(shell_colour(k, np.minimum(t, 0.97), np.zeros(k.shape)), (255, 232, 240), 0.38 + 0.17 * step(290, 165, k) * step(1.0, 0.45, t))
    colour = mix(colour, (242, 234, 254), 0.45 * step(0.45, 0.8, noise(ahead * 4, up * 4, 83)))
    colour = mix(colour, mix(np.broadcast_to(np.array((220, 150, 162.0)), colour.shape), (186, 150, 206), step(0.42, 0.62, noise(ahead * 3, up * 3 + 5, 84))), 0.62 * dots(ahead, up, 81))
    edge = np.minimum((front - k) * np.pi / 180 * np.maximum(t * KEEL(k)[0], 0.05), (top - t) * KEEL(k)[0])
    colour = mix(colour, (222, 206, 240), 0.40 * step(0.08, 0.03, edge))
    colour = mix(colour, (255, 252, 254), 0.6 * step(0.030, 0.012, edge))
    return colour, (edge > 0) & (k > 137)


PAINTERS = {"wall": paint_wall, "coil": paint_coil, "knobs": paint_knobs, "keel_1": paint_keel, "keel_2": paint_keel, "web": paint_web, "mantle": paint_mantle, "head": paint_head, "lid": paint_lid,
            "eye": paint_eye, "funnel": paint_funnel, "mouth": paint_mouth, **{f"arm_{arm}": functools.partial(paint_arm, arm=arm) for arm in ARMS},
            **{f"suckers_{arm}": functools.partial(paint_suckers, arm=arm) for arm in ARMS}}


# --- the male

def his_skin(a, b, seed, share=0.62):
    """Whitish and glassy, with colour cells that are large for so small an animal."""
    colour = mix(np.broadcast_to(np.array((236, 230, 226.0)), (*a.shape, 3)), (206, 214, 226), 0.5 * step(0.4, 0.8, noise(a * 5, b * 5, seed)))
    colour = mix(colour, (240, 212, 196), 0.4 * step(0.5, 0.8, noise(a * 4 + 7, b * 4, seed + 1)))
    turned = (0.8 * a + 0.6 * b, 0.8 * b - 0.6 * a)
    large, middling, small = specks(*turned, 0.190, share * 0.75, seed + 2, 0.24), specks(*turned, 0.120, share, seed + 11, 0.24), specks(*turned, 0.070, 0.45, seed + 7, 0.25)
    colour = mix(colour, (204, 132, 102), 0.60 * small)
    colour = mix(colour, (178, 88, 64), 0.72 * middling)
    return mix(colour, (142, 58, 44), 0.80 * large)


def paint_his_body(attrs):
    z, arc, down = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    colour = his_skin(z, arc, 301)
    colour = mix(colour, (226, 196, 184), step(1.10, 1.17, z))      # at the very end dots would be drawn out
    colour = mix(colour, (206, 160, 140), 0.30 * step(0.30, 0.05, down))                    # the gut shines through on the back
    colour = mix(colour, (246, 243, 240), 0.35 * step(0.70, 0.95, down))
    return mix(colour, (150, 112, 112), 0.45 * step(0.045, 0.0, np.abs(z - 0.10)) * step(0.35, 0.6, down))    # the edge of the mantle


def paint_his_lid(attrs):
    a, b, inner, outer = (attrs[..., i] for i in range(4))
    radius = np.hypot(a, b)
    return mix(his_skin(a, b, 331, 0.45), (170, 186, 204), 0.75 * step(inner + 0.045, inner, radius))


def paint_his_eye(attrs):
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.5, 0.75, 1.0], [(196, 214, 230), (158, 186, 212), (126, 144, 176)])
    colour = mix(colour, (20, 17, 26), step(0.56, 0.48, radius))
    return mix(colour, (176, 194, 210), 0.8 * step(0.18, 0.09, np.hypot(a - 0.20, b - 0.22)))


def paint_pouch(attrs):
    """White, and the rolled up arm shows through as a spiral with its row of suckers."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, turn = np.hypot(a, b), np.arctan2(b, a) / (2 * np.pi)
    colour = ramp(radius, [0, 0.7, 1.0], [(252, 250, 246), (246, 242, 238), (222, 212, 212)])
    coil = np.abs((radius / 0.34 - turn) % 1 - 0.5)
    return mix(colour, (204, 176, 172), 0.65 * step(0.34, 0.46, coil) * step(0.98, 0.85, radius))


def paint_his_arm(attrs):
    s, v, half = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    colour = his_skin(s, 0.16 * v, 351, 0.75)
    sucker = np.hypot((s / 0.115) % 1 - 0.5, (v - 1.5) * 1.6)
    under = mix(np.broadcast_to(np.array((232, 220, 218.0)), colour.shape), (178, 146, 150), 0.6 * step(0.42, 0.52, sucker) * step(0.9, 0.6, s))
    under = mix(under, (253, 251, 248), 0.9 * step(0.42, 0.30, sucker))
    return np.where((v > 1)[..., None], under, colour)


def paint_his_funnel(attrs):
    s, turn = attrs[..., 0], attrs[..., 1]
    return mix(his_skin(s * 0.4, turn, 361, 0.2), (120, 84, 90), 0.7 * step(0.90, 0.97, s))


HIS_PAINTERS = {"his_funnel": paint_his_funnel, "his_body": paint_his_body, "lid": paint_his_lid, "eye": paint_his_eye, "pouch": paint_pouch, "his_arm": paint_his_arm}


def paint(faces, painters, hole=False):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    if hole:
        x, y = HOLE
        colour[y - 1:y + 6, x - 1:x + 6], alpha[y - 1:y + 6, x - 1:x + 6] = (52, 34, 48), True
    for island, painter in painters.items():
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        painted = painter(attrs[mask])
        cut = isinstance(painted, tuple)
        part = np.zeros_like(colour)
        part[mask] = painted[0] if cut else painted
        part, wide = paintkit.bleed(part, mask, 1)
        if cut:       # the outline is cut out; beyond the straight edges of the mesh the painted neighbour stays
            seen = np.zeros_like(mask)
            seen[mask] = painted[1]
            wide = np.where(mask, seen, wide & paintkit.grow(seen, 1))
        fresh = (mask & wide) | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
    return colour, alpha


def layout_picture(faces, painters):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(painters):
        mask = paintkit.coverage([face for face in faces if face.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * k) % 200 + 55 for k in (67, 131, 197)]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(faces, painters):
    faces = [face for face in faces if face.island != "hole"]
    for name in painters:
        uvs = np.concatenate([face.uvs for face in faces if face.island == name])
        assert uvs.min() >= 0 and (uvs.max(axis=0) <= (WIDTH, HEIGHT)).all(), f"{name} leaves the texture: {uvs.min(axis=0)} {uvs.max(axis=0)}"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    clash = [name for name in painters if (paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) & (count > 1)).any()]
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts: {clash}"


# ---------------------------------------------------------------------------------------------
# Animations. Turns are worked out as matrices in the space of the model.

UP = np.array([0.0, 1.0, 0.0])


def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def move_arms(clip, pose):
    """`pose(phase, arm, side)` gives how far an arm is curled further back from the mouth and how far it is turned outwards, in degrees, and the same for its tip."""
    for side, word in SIDES:
        for arm in (2, 3, 4):
            _, along, across, suckers, _, _ = arm_line(arm)
            for part, (ending, at) in enumerate((("", 0), ("_tip", JOINT))):
                flip = np.array([side, 1, 1])
                curl = np.cross(along[at] * flip, -suckers[at] * flip)     # turns the end away from the side with the suckers
                aside = np.cross(along[at] * flip, (side, 0, 0))

                def turn(phase, part=part, arm=arm, side=side, curl=curl, aside=aside):
                    back, out = pose(phase, arm, side)[part]
                    return angles(about(aside, out) @ about(curl, back))
                clip.rotate(f"arm_{word}_{arm}{ending}", turn)


def move_his_arms(clip, pose):
    """The same for him: `pose(phase, index)` gives how far an arm is spread from the others and how far it is turned around the crown."""
    for index, name in enumerate(HIS_ARMS):
        _, out, aside = his_arm_line(name)

        def turn(phase, index=index, out=out, aside=aside):
            spread, around = pose(phase, index)
            return angles(about(np.cross((0, 0, -1), aside), around) @ about(np.cross((0, 0, -1), out), spread))
        clip.rotate(f"dwarf_arm_{name}", turn)


def pulse(phase, count):
    """The mantle presses the water out at once and fills more slowly: 0..1."""
    beat = np.interp(phase * count % 1, (0, 0.30, 1), (0, 1, 0))
    return beat ** 2 * (3 - 2 * beat)


def animations():
    sine = animkit.sine
    late = lambda arm, side: 95 * arm + (0 if side == 1 else 140)       # no two arms are in step
    clips = {}

    def clip(length, steps, *, root=(0, 0, 0), lift=(0, 0, 0), beats, press, bob, pitch, web, arms, his_arms, his_turn=(0, 0, 0), his_place=(0, 0, 0), head=(0, 0, 0)):
        """What all have in common. The shell is stiff: only the funnel, the head, the webs and the arms show a beat, and the whole animal moves with it."""
        c = animkit.Clip(length, steps)
        c.hold("root", "rotation", root)
        c.hold("root", "position", lift)
        c.track("body", "position", lambda p: (0, bob * sine(p, 1), -0.9 * press * pulse(p, beats)))
        c.rotate("body", lambda p: (pitch * sine(p, 1, 70), 0, 0))
        c.rotate("head", lambda p: (head[0] - 0.7 * pitch * sine(p, 1, 40) + 14 * press * pulse(p, beats), head[1], head[2]))
        c.rotate("funnel", lambda p: (5 * sine(p, 1, 60), 0, 0))
        c.track("funnel", "scale", lambda p: (1.06 - 2.2 * press * pulse(p, beats), 1.06 - 2.2 * press * pulse(p, beats), 1 + 1.2 * press * pulse(p, beats)))
        for side, word in SIDES:
            c.track(f"web_{word}", "position", lambda p, side=side: (-side * web * (0.5 + 0.5 * sine(p, 1, 90 + 50 * side)), 0, 0))
        move_arms(c, arms)
        # his mantle is not held by a shell
        c.track("dwarf", "position", lambda p: np.add(his_place, (0, 1.5 * bob * sine(p, 1, 30), -1.5 * press * pulse(p, beats))))
        c.rotate("dwarf", lambda p: np.add(his_turn, (1.6 * pitch * sine(p, 1, 80), 0, 0)))
        c.track("dwarf", "scale", lambda p: (1.02 - 0.9 * press * pulse(p, beats), 1.02 - 0.9 * press * pulse(p, beats), 1 + 0.4 * press * pulse(p, beats)))
        move_his_arms(c, his_arms)
        return c

    clips["idle"] = clip(4.0, 32, beats=3, press=0.05, bob=0.030, pitch=2.0, web=0.022,
                         arms=lambda p, arm, side: ((3 * sine(p, 1, late(arm, side)), 3 + 3 * sine(p, 1, late(arm, side) + 60)),
                                                    (4 + 10 * sine(p, 1, late(arm, side) + 70), 4 * sine(p, 1, late(arm, side) + 150))),
                         his_arms=lambda p, i: (8 + 6 * sine(p, 1, 77 * i), 4 * sine(p, 1, 77 * i + 80)))
    clips["swim"] = clip(2.4, 24, beats=2, press=0.07, bob=0.020, pitch=1.6, web=0.012,
                         arms=lambda p, arm, side: ((5 + 2 * sine(p, 1, late(arm, side)), 1 + 2 * sine(p, 1, late(arm, side) + 60)),
                                                    (-1 + 6 * sine(p, 1, late(arm, side) + 70), 3 * sine(p, 1, late(arm, side) + 150))),
                         his_arms=lambda p, i: (3 + 4 * sine(p, 1, 77 * i), 3 * sine(p, 1, 77 * i + 80)))
    clips["dart"] = clip(1.2, 24, beats=2, press=0.10, bob=0.012, pitch=1.4, web=0.006,
                         arms=lambda p, arm, side: ((6 + 1.5 * sine(p, 1, late(arm, side)), -2), (-4 + 5 * sine(p, 1, late(arm, side) + 70), -2 + 2 * sine(p, 1, late(arm, side)))),
                         his_arms=lambda p, i: (-3 + 3 * sine(p, 1, 77 * i), 2 * sine(p, 1, 77 * i + 80)))
    # Fleeing, the shell ahead: the arms trail behind.
    trail = {2: (-14, -34), 3: (-24, -40), 4: (-34, -40)}
    clips["jet"] = clip(1.0, 36, root=(0, 180, 0), beats=3, press=0.13, bob=0.010, pitch=1.2, web=0.0,
                        arms=lambda p, arm, side: ((trail[arm][0] + 3 * pulse(p + 0.1, 3), -4), (trail[arm][1] + 6 * pulse(p + 0.2, 3) + 2 * sine(p, 1, late(arm, side)), -4 + 2 * sine(p, 1, late(arm, side)))),
                        his_arms=lambda p, i: (-7 + 6 * pulse(p + 0.15, 3), 2 * sine(p, 1, 77 * i)))
    # Out of water she lies on her left side. The arms sink to the ground and only they still curl.
    clips["flop"] = clip(3.2, 32, root=(0, 0, 90), lift=(-1.15, 0.532, 0), beats=2, press=0.03, bob=0.0, pitch=0.0, web=0.0, head=(0, 6, 0),
                         arms=lambda p, arm, side: ((-4 + 3 * sine(p, 1, late(arm, side)), -20 if side == 1 else 4), (-8 + 9 * sine(p, 1, late(arm, side) + 70), -22 if side == 1 else 8)),
                         his_arms=lambda p, i: (14 + 5 * sine(p, 1, 77 * i), 5 * sine(p, 1, 77 * i + 80)), his_turn=(0, 0, -90), his_place=(0.08, 0, 0))
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    argonaut = build()
    hers, his = argonaut.faces(), his_faces(argonaut)
    print(f"{len(hers)} faces, {argonaut.far_faces()} from afar, male {len(his)}")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", argonaut.json(bounds=(1, 0.6, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    hers = hers + argonaut.brim
    for file, faces, painters, hole in ((NAME, hers, PAINTERS, True), (f"{NAME}_male", his, HIS_PAINTERS, False)):
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(faces, painters) if args.layout else paint(faces, painters, hole)))
    check_layout(hers, PAINTERS)
    check_layout(his, HIS_PAINTERS)
