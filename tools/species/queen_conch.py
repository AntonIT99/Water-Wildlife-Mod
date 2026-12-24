"""Queen conch (Aliger gigas): model, texture and animations.

    python tools/species/queen_conch.py            writes the three asset files
    python tools/species/queen_conch.py --layout   writes a texture that shows the layout instead

An adult with a full lip at real size, 16 units to the block: the shell is 22 cm long, 3.52 units, from the apex to the end of the
canal. It is wound to the right, so the lip is on the animal's right (+X).

The shell is described in shares of its length: h from the apex down along the axis, x to the animal's right, y up from the axis.
Whorls are a spiral, each one the next one shrunk by the same share. The last three tenths of the last whorl are left out: there
the lip departs from the whorl, a plate of its own thickness with the aperture below it.

Every part lies on a patch of the texture of its own; `pack` finds the places.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, newell, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "queen_conch"
WIDTH, HEIGHT = 256, 256
LENGTH = 3.52
SHELL_DENSITY, ANIMAL_DENSITY, FOOT_DENSITY, FAR_DENSITY = 33, 50, 28, 13     # texels to the unit


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


class Patch:
    """Faces that lie together on the texture. Their places are given in texels from anywhere; `pack` moves the patch."""
    every = []

    def __init__(self, island):
        self.island, self.faces = island, []
        Patch.every.append(self)

    def add(self, mesh, points, flat, **more):
        face = mesh.add(points, flat, island=self.island, **more)
        if face and not face.mirrored:
            self.faces.append(face)

    def bounds(self):
        uvs = np.concatenate([face.uvs for face in self.faces])
        return uvs.min(axis=0), uvs.max(axis=0)


def pack(patches, gap=2):
    """The highest patch first, each at the highest free place, found on a map of what is taken."""
    taken = np.zeros((HEIGHT, WIDTH), bool)
    bottom = 0
    for patch in sorted(patches, key=lambda p: -(p.bounds()[1] - p.bounds()[0])[1]):
        low, high = patch.bounds()
        w, h = np.ceil(high - low).astype(int) + gap
        sums = np.pad(taken.astype(int).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        used = sums[h:, w:] - sums[:-h, w:] - sums[h:, :-w] + sums[:-h, :-w]
        free = np.argwhere(used == 0)
        assert len(free), f"no room for {patch.island}, {w} x {h}"
        top, left = free[0]
        taken[top:top + h, left:left + w] = True
        bottom = max(bottom, top + h)
        for face in patch.faces:
            face.uvs = [tuple(np.array(uv) - low + (left + 1, top + 1)) for uv in face.uvs]
    return bottom


# ---------------------------------------------------------------------------------------------
# The shell.

SHRINK = 0.64                       # from one whorl to the one above it
SHOULDER = (0.235, 0.500)           # of the last whorl where it would meet the edge of the lip: from the axis, from the apex
SUTURE = (0.62, 0.80)               # in shares of the shoulder
END = 0.056                         # half the thickness of the front end
SEAM, PILLAR = 0.10, 0.80           # where the lip departs from the last whorl, and where the aperture begins below
DROP = (-0.176, 0.182)              # the ground when the shell lies on lip, belly and canal: y at h = 0.36, and its slope
LIFT = 3.8                          # the creeping animal carries the front end higher, degrees


def ground(h):
    return DROP[0] + DROP[1] * (h - 0.36)


PITCH = np.degrees(np.arctan(DROP[1])) - LIFT


def place(h, x, y):
    """From the shell's own measures to the model, without the height above the ground."""
    a = np.radians(PITCH)
    y, z = LENGTH * y, LENGTH * (0.5 - h)
    return np.array([LENGTH * x, y * np.cos(a) + z * np.sin(a), z * np.cos(a) - y * np.sin(a)])


def turned(turn, r):
    """Counts whorls back from the edge of the lip: over the back, down the left side, along the belly."""
    a = np.radians(90 - 360 * turn)
    return r * np.sin(a), r * np.cos(a)


def whorl(turn, r=1.0, h=1.0):
    """A point of the spiral, `r` and `h` in shares of the shoulder there."""
    size = SHRINK ** turn
    return np.array([SHOULDER[1] * h * size, *turned(turn, SHOULDER[0] * r * size)])


BODY = [None, 0.0, 0.24, 0.54, 0.86, 1.0]      # suture, shoulder, then in shares of the way to the front end


def body(turn, row):
    if row == 0:
        point = whorl(turn, *SUTURE)
    else:
        f = BODY[row]
        size = SHRINK ** turn
        start = SHOULDER[1] * size
        r = END + (SHOULDER[0] * size - END) * (1 - f ** 1.35)
        r *= 0.62 if row == 5 else 1       # rounded off in front
        point = np.array([start + f * (1 - start), *turned(turn, r)])
    point[2] = max(point[2], ground(point[0]) + 0.004)      # flat below, where it rests
    return point


class Shell:
    """Collects the faces of the shell, near or far, in shares, and lays them on the texture."""

    def __init__(self, mesh, density, far):
        self.mesh, self.density, self.name = mesh, density, "_far" if far else ""

    def attrs(self, point, extra):
        return (*point, *extra)

    def strip(self, island, rows, extras, outward=None, inside=None):
        """Quads between two rows of points, one below the other on the texture."""
        a, b = (np.array([place(*p) for p in row]) for row in rows)
        wide = np.linalg.norm(a - b, axis=1) * self.density / 2
        middle = (a + b) / 2
        deep = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))]) * self.density
        patch = Patch(island + self.name)
        for j in range(len(a) - 1):
            points = [a[j], a[j + 1], b[j + 1], b[j]]
            aim = {"inside": place(*inside)} if inside is not None else {"outward": outward} if outward is not None else {}
            if inside is None and outward is None:      # away from the axis
                m = np.mean([rows[0][j], rows[1][j], rows[0][j + 1], rows[1][j + 1]], axis=0)
                aim = {"outward": place(*m) - place(m[0] + 0.02, 0, 0)}
            patch.add(self.mesh, points, [(-wide[j], deep[j]), (-wide[j + 1], deep[j + 1]), (wide[j + 1], deep[j + 1]), (wide[j], deep[j])],
                      attrs=[(*rows[i][m], *extras[i][m]) for i, m in ((0, j), (0, j + 1), (1, j + 1), (1, j))], **aim)

    def single(self, island, points, extras, inside):
        """A face with a patch of its own, seen straight on."""
        real = np.array([place(*p) for p in points])
        normal = unit(newell(real))
        along = unit(real[1] - real[0])
        across = np.cross(normal, along)
        flat = [((p - real[0]) @ along * self.density, (p - real[0]) @ across * self.density) for p in real]
        Patch(island + self.name).add(self.mesh, list(real), flat, inside=place(*inside), attrs=[(*p, *e) for p, e in zip(points, extras)])

    def between(self, patch, first, second, flat, outward):
        """Fills the space between two lines with their own number of points; each point is (at, place, extra), `at` running alike on both."""
        i = j = 0
        while i < len(first) - 1 or j < len(second) - 1:
            nexts = first[i + 1][0] if i < len(first) - 1 else np.inf, second[j + 1][0] if j < len(second) - 1 else np.inf
            if abs(nexts[0] - nexts[1]) < 0.35:
                corners, i, j = [first[i], first[i + 1], second[j + 1], second[j]], i + 1, j + 1
            elif nexts[0] < nexts[1]:
                corners, i = [first[i], first[i + 1], second[j]], i + 1
            else:
                corners, j = [first[i], second[j + 1], second[j]], j + 1
            patch.add(self.mesh, [place(*c[1]) for c in corners], [flat(c[1]) for c in corners], outward=outward,
                      attrs=[(*c[1], *c[2]) for c in corners])


# Extra values for the painter: what it is (0 whorl, 1 lip, 2 spine), and how far along: turns, share from seam to edge, share to the tip.

def add_whorls(shell, start, end, pieces, knob=0.0, rows=3, callus=0):
    """The spire. Every second edge is drawn out into a spine by `knob`. The first pieces, behind the aperture, are glazed with `callus`."""
    turns = np.linspace(start, end, pieces + 1)

    def column(i, turn):
        out = 1 if i <= callus > 0 else 1 + (knob if i % 2 else -0.03 * (knob > 0))
        shape = [SUTURE, (out, 1.0 - 0.10 * knob * (i % 2)), (0.94, 1.32 if i > callus or not callus else 1.16)]
        return [whorl(turn, *s) for s in (shape if rows == 3 else shape[1:])]
    for i in range(pieces):
        pair = [column(i, turns[i]), column(i + 1, turns[i + 1])]
        if i < callus:
            shell.strip("lip", pair, [[(4, share, 0) for share in ((0.9, 0.7, 0.45) if rows == 3 else (0.7, 0.45))]] * 2)
        else:
            shell.strip("shell", pair, [[(0, turns[k], r) for r in ((0, 0.45, 1) if rows == 3 else (0.45, 1))] for k in (i, i + 1)])


def add_apex(shell, start, pieces):
    ring = [whorl(start + k / pieces, 0.99, 1.02) for k in range(pieces)]
    top = np.array([0.0, 0, 0])
    for k in range(pieces):
        shell.single("shell", [ring[k], ring[(k + 1) % pieces], top], [(0, start, 0.5)] * 3, (ring[0][0] + 0.01, 0, 0))


def add_spine(shell, turn, length, half=0.050, blunt=0.0, lean=-0.012):
    """A strong hollow thorn on the shoulder, its front side running out down the whorl as a rib."""
    base = [body(turn - half, 1), body(turn, 0) * 0.55 + body(turn, 1) * 0.45, body(turn + half, 1), body(turn, 2) * 0.75 + body(turn, 3) * 0.25]
    base = [np.array([p[0], 0.92 * p[1], 0.92 * p[2]]) for p in base]
    size = SHRINK ** turn
    top = np.array([SHOULDER[1] * size + lean, *turned(turn, SHOULDER[0] * size + length)])
    centre = np.mean(base, axis=0)
    tips = [top + blunt * (b - centre) for b in base]
    for k in range(4):
        m = (k + 1) % 4
        points = [base[k], base[m], tips[m], tips[k]] if blunt else [base[k], base[m], top]
        shell.single("shell", points, [(2, turn, 0), (2, turn, 0), (2, turn, 1), (2, turn, 1)][:len(points)], centre * (1, 0.8, 0.8))
    if blunt:
        shell.single("shell", tips, [(2, turn, 1.1)] * 4, centre)


# The lip, from behind over the side to the front. x, h, height above the ground of its upper and of its lower side.
EDGE = [(0.075, 0.262, 0.215, 0.180), (0.190, 0.178, 0.105, 0.070), (0.330, 0.160, 0.058, 0.020), (0.455, 0.225, 0.034, 0.000), (0.522, 0.350, 0.036, 0.004),
        (0.532, 0.500, 0.032, 0.000), (0.512, 0.650, 0.038, 0.006), (0.468, 0.795, 0.032, 0.000), (0.392, 0.915, 0.034, 0.002), (0.290, 0.968, 0.040, 0.008),
        (0.212, 0.892, 0.088, 0.060), (0.140, 0.950, 0.070, 0.046), (0.062, 1.000, 0.050, 0.010)]
#  at (which point of the edge it belongs to), x, h, height: where the slope of the body whorl runs out into the wing
SLOPE = [(0.3, 0.150, 0.285, 0.215), (2.0, 0.285, 0.300, 0.142), (4.0, 0.335, 0.430, 0.108), (6.0, 0.325, 0.610, 0.098), (8.0, 0.265, 0.780, 0.088), (9.4, 0.170, 0.865, 0.120), (11.6, 0.078, 0.965, 0.082)]
SEAMS = (0.0, 2.0, 4.0, 6.6, 10.6, 12.0)         # the same for the rows of the last whorl
# inside: where the porcelain begins to climb into the shell, and the deepest line one can look at
INNER = [(0.0, 0.100, 0.330, 0.120), (3.0, 0.265, 0.345, 0.070), (5.0, 0.280, 0.520, 0.052), (7.0, 0.245, 0.710, 0.046), (9.0, 0.185, 0.850, 0.050), (10.0, 0.165, 0.890, 0.056)]
DEEP = [(1.0, 0.085, 0.350, 0.175), (4.0, 0.115, 0.500, 0.165), (6.6, 0.100, 0.700, 0.120), (10.0, 0.068, 0.895, 0.072), (12.0, 0.040, 0.990, 0.040)]


def above(x, h, high):
    return np.array([h, x, ground(h) + high])


def add_lip(shell, some=range(13), slope=SLOPE, inner=INNER, deep=DEEP, rows=range(6), rim=True):
    seam = [(SEAMS[k], body(SEAM, k), (1, 0.0, BODY[k] or 0)) for k in rows]
    middle = [(at, above(x, h, high), (1, 0.45, 0)) for at, x, h, high in slope]
    top = [(i, above(*EDGE[i][:3]), (1, 1.0, 0)) for i in some]
    low = [(i, above(EDGE[i][0] - 0.006 * (rim and i < 9), EDGE[i][1], EDGE[i][3]), (3, 1.0, 0)) for i in some]
    c, s = np.cos(np.radians(32)), np.sin(np.radians(32))

    def over(p):        # seen along the slope of the wing
        q = place(*p) * shell.density
        return q[2], q[0] * c - q[1] * s

    def under(p):
        q = place(*p) * shell.density
        return q[2], q[0]
    wing = Patch("shell" + shell.name)
    shell.between(wing, seam, middle, over, (0.5, 1, 0))
    shell.between(wing, middle, top, over, (0.3, 1, 0))
    for corner in ((seam[0], middle[0], top[0]), (seam[-1], middle[-1], top[-1])):
        wing.add(shell.mesh, [place(*p) for _, p, _ in corner], [over(p) for _, p, _ in corner], outward=(0.3, 1, 0), attrs=[(*p, *e) for _, p, e in corner])
    # the thick edge
    if rim:
        shell.strip("rim", [[p for _, p, _ in low], [p for _, p, _ in top]], [[(3, 0, 0)] * len(low), [(3, 1, 0)] * len(low)], inside=(0.55, 0.15, ground(0.55) + 0.05))
    # porcelain, then the dark inside
    wall = [(at, above(x, h, high), (3, 0.42, 0)) for at, x, h, high in inner]
    dark = [(at, above(x, h, high), (3, 0.0, 0)) for at, x, h, high in deep]
    porcelain = Patch("lip" + shell.name)
    shell.between(porcelain, low, wall, under, (0, -1, 0))
    shell.between(porcelain, wall, dark, under, (0.1, -1, 0))
    # the wall of the pillar opposite
    pillar = [body(PILLAR, k) for k in rows if k]
    if len(dark) == len(pillar):
        shell.strip("lip", [pillar, [p for _, p, _ in dark]], [[(4, 0.55, 0)] * len(pillar), [(4, 0.0, 0)] * len(dark)], outward=(1, -0.6, 0))
    return dark


def add_front(shell, turns, row, corner):
    """Closes the front end."""
    ring = [body(t, row) for t in turns] + [corner]
    n = len(ring)
    for a in range(0, n // 2 - 0, 1):
        quad = [a, a + 1, n - 2 - a, n - 1 - a]
        quad = [k for i, k in enumerate(quad) if k not in quad[:i]]
        if len(quad) < 3 or quad[1] > quad[2]:
            break
        shell.single("shell", [ring[k] for k in quad], [(0, 0.5, 1)] * len(quad), (0.9, 0, 0))


SPINES = [(0.165, 0.080, 0.055), (0.300, 0.120, 0.064), (0.445, 0.100, 0.060), (0.585, 0.055, 0.052)]      # turn, length, half breadth in turns


def add_shell(mesh):
    shell = Shell(mesh, SHELL_DENSITY, False)
    turns = np.linspace(SEAM, PILLAR, 10)
    for a, b in zip(turns, turns[1:]):
        shell.strip("shell", [[body(t, k) for k in range(6)] for t in (a, b)], [[(0, t, 0.45 + (BODY[k] or 0) * 1.0 - 0.45 * (k == 0)) for k in range(6)] for t in (a, b)])
    add_front(shell, turns, 5, above(*EDGE[12][:3]))
    for turn, length, half in SPINES:
        add_spine(shell, turn, length, half, 0.22 if length > 0.09 else 0.0)
    add_whorls(shell, PILLAR, 1.8, 14, 0.42, callus=3)
    add_whorls(shell, 1.8, 2.8, 12, 0.34)
    add_whorls(shell, 2.8, 3.8, 10, 0.22)
    add_whorls(shell, 3.8, 4.8, 5, rows=2)
    add_apex(shell, 3.8, 5)
    add_lip(shell)


def add_far_shell(mesh):
    shell = Shell(mesh, FAR_DENSITY, True)
    turns, rows = np.linspace(SEAM, PILLAR, 6), (0, 1, 3, 5)
    for a, b in zip(turns, turns[1:]):
        shell.strip("shell", [[body(t, k) for k in rows] for t in (a, b)], [[(0, t, 0.45 + (BODY[k] or 0) - 0.45 * (k == 0)) for k in rows] for t in (a, b)])
    for turn, length, half in SPINES[:3]:
        add_spine(shell, turn, length, half * 1.2)
    add_front(shell, turns, 5, above(*EDGE[12][:3]))
    add_whorls(shell, PILLAR, 1.8, 8, 0.36, callus=2)
    add_whorls(shell, 1.8, 2.8, 6, 0.26, rows=2)
    add_apex(shell, 1.8, 6)
    add_lip(shell, (0, 2, 4, 6, 8, 10, 12), [SLOPE[i] for i in (1, 3, 5, 6)], [INNER[i] for i in (0, 2, 4)], [DEEP[i] for i in (0, 2, 4)], rows, rim=False)


# ---------------------------------------------------------------------------------------------
# The animal, in shares of the shell's length: x to its right, y above the ground, z back from the middle of the shell.

def at(x, y, z):
    return LENGTH * np.array([x, y, z])


def add_tube(mesh, island, rings, closed=True, mirror=None, around=None, far=False, sole=False):
    """Skin over rings of as many points; the last may be a single one. The picture is unrolled: length down, girth across."""
    density = FAR_DENSITY * 1.6 if far else FOOT_DENSITY if island == "foot" else ANIMAL_DENSITY
    patch = Patch(island + ("_far" if far else ""))
    rings = [np.asarray(r, float) for r in rings]
    n = max(len(r) for r in rings)
    rings = [np.repeat(r, n, axis=0) if len(r) == 1 else r for r in rings]
    length = np.concatenate([[0], np.cumsum([np.linalg.norm(b.mean(axis=0) - a.mean(axis=0)) for a, b in zip(rings, rings[1:])])])

    def across(ring):
        sides = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)
        arc = np.concatenate([[0], np.cumsum(sides)])
        return arc - arc[-1] / 2
    arcs = [across(r) for r in rings]
    for i in range(len(rings) - 1):
        middle = (rings[i].mean(axis=0) + rings[i + 1].mean(axis=0)) / 2
        for k in range(n if closed else n - 1):
            m = (k + 1) % n
            corners = [(i, k, k), (i, m, k + 1), (i + 1, m, k + 1), (i + 1, k, k)]
            patch.add(mesh, [rings[r][c] for r, c, _ in corners], [(arcs[r][u] * density, length[r] * density) for r, _, u in corners], inside=middle,
                      attrs=[(length[r] / LENGTH, u / n, *(rings[r][c] / LENGTH)) for r, c, u in corners])


def loop(centre, along, up, high, wide, n, start=0.0):
    along = unit(along)
    up = unit(np.asarray(up, float) - along * np.dot(up, along))
    side = np.cross(along, up)
    return [at(*(np.asarray(centre) + high * np.cos(a) * up + wide * np.sin(a) * side)) for a in 2 * np.pi * (np.arange(n) + start) / n]


#        x, half width, lower side, upper side, z: narrow and strong. It holds the ground in front and behind; the shell is between.
FOOT = [(0.082, 0.040, 0.0, 0.030, -0.580), (0.086, 0.062, 0.0, 0.080, -0.520), (0.092, 0.060, 0.0, 0.110, -0.390), (0.090, 0.050, 0.065, 0.135, -0.250)]
REAR = [(0.085, 0.045, 0.070, 0.140, 0.010), (0.055, 0.047, 0.020, 0.120, 0.170), (0.020, 0.043, 0.0, 0.080, 0.300), (0.005, 0.026, 0.0, 0.050, 0.385)]


def foot_ring(x, wide, low, high, z):
    return [at(x + a * wide, low + b * (high - low), z) for a, b in ((-1, 0), (-0.95, 0.45), (-0.45, 1), (0.45, 1), (0.95, 0.45), (1, 0))]


def far_ring(x, wide, low, high, z):
    return [at(x + a * wide, low + b * (high - low), z) for a, b in ((-1, 0), (0, 1.05), (1, 0))]


HEAD = np.array([0.090, 0.082, -0.430])
SNOUT = [((0.088, 0.088, -0.420), 0.044, 0.046), ((0.088, 0.086, -0.545), 0.039, 0.042), ((0.088, 0.058, -0.640), 0.034, 0.038), ((0.088, 0.030, -0.690), 0.031, 0.037)]
#            root                    bend                    eye
STALKS = {1: ((0.125, 0.085, -0.430), (0.182, 0.098, -0.480), (0.228, 0.112, -0.560)), -1: ((0.050, 0.085, -0.450), (0.004, 0.088, -0.545), (-0.042, 0.100, -0.622))}
NAMES = {1: "right", -1: "left"}


def add_snout(mesh, far=False):
    rings = []
    points = [np.array(c) for c, _, _ in SNOUT]
    for i, (c, high, wide) in enumerate(SNOUT):
        along = points[min(i + 1, 3)] - points[max(i - 1, 0)]
        rings.append(loop(c, along, (0, 1, 0), high, wide, 4 if far else 6, 0.5))
    if far:
        rings = [rings[0], rings[1], rings[3]]
    add_tube(mesh, "snout", rings, far=far)
    end = rings[-1]     # the mouth, a slit across the blunt end
    if not far:
        middle = np.mean(end, axis=0)
        patch = Patch("mouth")
        for quad in ((0, 1, 2, 3), (3, 4, 5, 0)):
            points = [end[i] for i in quad]
            patch.add(mesh, points, [((p - middle)[0] * ANIMAL_DENSITY, -(p - middle)[1] * ANIMAL_DENSITY * 1.3) for p in points], outward=points[0] - end[0] + at(0, -0.3, -1),
                      attrs=[tuple((p - middle) / LENGTH) for p in points])


def add_stalk(mesh, side, far=False):
    a, b, c = (np.array(p) for p in STALKS[side])
    n = 4 if far else 6
    way = unit(c - b)
    rings = [loop(a, b - a, (0, 1, 0), 0.024, 0.024, n, 0.5), loop(b, c - a, (0, 1, 0), 0.023, 0.023, n, 0.5), loop(c, way, (0, 1, 0), 0.030, 0.030, n, 0.5)]
    if far:
        rings = [rings[0], rings[2]]
    add_tube(mesh, f"stalk_{NAMES[side]}", rings, far=far)
    end = rings[-1]
    middle = np.mean(end, axis=0)
    right = unit(np.cross(way, (0, 1, 0)))
    up = np.cross(right, way)
    patch = Patch("eye" + ("_far" if far else ""))
    density = FAR_DENSITY * 1.6 if far else 72
    if far:
        quads = [(0, 1, 2, 3)]
    else:
        # the eye stands out of the stalk like a button
        front = [middle + 0.74 * (p - middle) + LENGTH * 0.013 * way for p in end]
        for k in range(6):
            m = (k + 1) % 6
            points = [end[k], end[m], front[m], front[k]]
            patch.add(mesh, points, [((p - middle) @ right * density * (1.12 if i < 2 else 1), -(p - middle) @ up * density * (1.12 if i < 2 else 1)) for i, p in enumerate(points)],
                      inside=middle - 0.1 * way, attrs=[((p - middle) @ right / LENGTH, (p - middle) @ up / LENGTH) for p in points])
        end, quads = front, [(0, 1, 2, 3), (3, 4, 5, 0)]
    for quad in quads:
        points = [end[i] for i in quad]
        patch.add(mesh, points, [((p - middle) @ right * density, -(p - middle) @ up * density) for p in points], outward=way,
                  attrs=[((p - middle) @ right / LENGTH, (p - middle) @ up / LENGTH) for p in points])
    if not far:         # the thin tentacle branches off just below the eye, on its outer side
        root = c - 0.022 * way + np.array([side * 0.012, -0.012, 0])
        tip = root + np.array([side * 0.052, -0.030, -0.062])
        add_tube(mesh, f"feeler_{NAMES[side]}", [loop(root, tip - root, (0, 1, 0), 0.013, 0.013, 3), [at(*tip)]])


# the claw-like operculum: along its back, half height, half width
CLAW = [((0.022, 0.092, 0.255), 0.016, 0.028), ((0.004, 0.084, 0.365), 0.018, 0.033), ((-0.008, 0.052, 0.455), 0.014, 0.022), ((-0.010, 0.006, 0.505), 0, 0)]


def add_operculum(mesh, far=False):
    points = [np.array(c) for c, _, _ in CLAW]
    rings = [[at(*c)] if not high else loop(c, points[min(i + 1, 3)] - points[max(i - 1, 0)], (0, 1, 0), high, wide, 4) for i, (c, high, wide) in enumerate(CLAW)]
    if far:
        rings = [[rings[0][0], rings[0][1], rings[0][3]], [rings[2][0], rings[2][1], rings[2][3]], rings[3]]
    add_tube(mesh, "operculum", rings, far=far)


PIVOTS = {"foot": at(0.09, 0, -0.10), "foot_rear": at(0.088, 0.03, -0.08), "operculum": at(0.02, 0.085, 0.27), "head": at(*HEAD), "snout": at(*SNOUT[1][0])}


def build():
    Patch.every.clear()
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    model.bone("body", "root", (0, 0, 0))
    add_shell(model.bone("shell", "body", (0, 0, 0)))
    add_far_shell(model.far.setdefault("shell", Mesh()))
    # Down to the ground: it touches it with the hind edge of the lip.
    shells = [model.mesh("shell"), model.far["shell"]]
    low = min(p[1] for f in shells[0].faces for p in f.points)
    ends = place(0, 0, 0)[2], place(1, 0, 0)[2]
    shift = np.array([0, 0.012 * LENGTH - low, -np.mean(ends)])
    for mesh in shells:
        for face in mesh.faces:
            face.points = [tuple(np.array(p) + shift) for p in face.points]
    model.bones["shell"].pivot = tuple(place(0.42, 0, 0) + shift)
    for far in (False, True):
        def mesh(name, parent=None):
            if far:
                return model.far.setdefault(name, Mesh())
            return model.bone(name, parent, PIVOTS.get(name, at(0, 0, 0)))
        ring = far_ring if far else foot_ring
        foot = [ring(*r) for r in (FOOT if not far else (FOOT[0], FOOT[1], FOOT[3]))]
        add_tube(mesh("foot", "body"), "foot", foot + [[at(0.09, 0.13, -0.17)]], far=far)
        if not far:     # its blunt front
            patch, ends_ = Patch("foot"), foot[0]
            for quad in ((0, 1, 4, 5), (1, 2, 3, 4)):
                points = [ends_[i] for i in quad]
                patch.add(model.mesh("foot"), points, [(p[0] * FOOT_DENSITY, -p[1] * FOOT_DENSITY) for p in points], outward=(0, 0, -1), attrs=[(0, 0.4, *(p / LENGTH)) for p in points])
        rear = [ring(*r) for r in (REAR if not far else (REAR[0], REAR[2]))]
        add_tube(mesh("foot_rear", "foot"), "foot", [[at(0.09, 0.13, -0.06)]] + rear + [[at(0.0, 0.012, 0.415)]], far=far)
        add_operculum(mesh("operculum", "foot_rear"), far)
        mesh("head", "body")
        add_snout(mesh("snout", "head"), far)
        for side in (1, -1):
            PIVOTS[f"tentacle_{NAMES[side]}"] = at(*STALKS[side][0])
            add_stalk(mesh(f"tentacle_{NAMES[side]}", "head"), side, far)
    used = pack([p for p in Patch.every if p.faces])
    return model, used


# ---------------------------------------------------------------------------------------------
# Painting.

BUFF = [(128, 86, 58), (170, 120, 80), (202, 162, 118), (222, 194, 154), (236, 218, 188)]
ALGAE = [(98, 98, 70), (134, 130, 92)]


def paint_shell(m, fine=True):
    """Cream to buff with orange-brown flames across the whorls and pale cords along them; algae and sand above."""
    h, x, y, kind, along, down = (m[..., i] for i in range(6))
    r, a = np.hypot(x, y), np.arctan2(x, y)
    lip, spine = np.abs(kind - 1) < 0.3, np.abs(kind - 2) < 0.3
    share = np.where(lip, along, 0)
    # flames follow the growth lines: along the axis on the whorls, parallel to the edge on the lip
    grow_ = np.where(lip, 1.6 + 3.2 * share, a / (2 * np.pi) * 13)
    wander = 0.9 * noise(h * 22 + 5, x * 9 + y * 7 + 30, 3)
    flame = np.cos(2 * np.pi * (grow_ + wander))
    cloud = 0.6 * noise(h * 11 + 3, 9 * x + 6 * y + 20, 4) + 0.4 * noise(h * 26 + 9, 22 * x + 17 * y + 40, 5)
    tone = 0.56 + 0.85 * (cloud - 0.5) + 0.13 * flame * np.where(lip, 0.55, 1)
    if fine:
        cords = np.where(lip, (h * 40 + 9 * x), h * 58)
        tone = tone + 0.085 * np.where(np.floor(cords) % 2 == 0, 1, -0.8) * (0.4 + 0.6 * noise(h * 30, a * 9 + 20 * x + 40, 7)) * ~spine * step(0.10, 0.24, h)
    # worn and pale on spines, spire and shoulders; dark in the seams between the whorls
    tone = tone + 0.20 * spine * step(0.25, 1.0, down)
    seam = step(0.22, 0.03, down) * (np.abs(kind) < 0.3)
    tone = tone - 0.30 * seam + 0.13 * step(0.30, 0.44, down) * step(0.60, 0.46, down) * (np.abs(kind) < 0.3)
    tone = tone - 0.16 * lip * step(0.25, 0.0, share) * step(0.95, 0.75, h)
    colour = ramp(tone, [0.12, 0.34, 0.54, 0.74, 0.95], BUFF)
    warm = step(0.42, 0.72, noise(h * 7 + 11, 6 * x - 5 * y + 12, 8))
    colour = mix(colour, colour * (1.04, 0.90, 0.74), 0.40 * warm)
    grain = noise(h * 95, 80 * x + 63 * y + 50, 10)
    high = step(-0.10, 0.20, y)
    green = step(0.46, 0.72, 0.62 * noise(h * 8 + 30, 15 * x + 12 * y + 31, 11) + 0.22 * grain + 0.24 * high + 0.14 * step(0.40, 0.15, h) - 0.10 * lip)
    colour = mix(colour, ramp(grain, [0.2, 0.8], ALGAE), 0.72 * green)
    # the glaze that runs round from the aperture on to the belly
    colour = mix(colour, (232, 156, 126), 0.75 * step(0.68, 0.78, along) * (np.abs(kind) < 0.3) * (along < 0.805))
    # sand and crust towards the edge of the lip
    colour = mix(colour, ramp(grain, [0.2, 0.8], [(188, 164, 126), (222, 204, 168)]), 0.55 * lip * step(0.55, 1.0, share))
    colour = mix(colour, (236, 196, 150), 0.45 * step(0.90, 1.0, h) * ~lip)
    texel = cell_random(np.floor(h * 140), np.floor((x - 0.7 * y) * 140), 13)
    return colour * (1 + 0.05 * (texel - 0.5))[..., None]


def paint_rim(m):
    h, x, share = m[..., 0], m[..., 1], m[..., 4]
    layer = noise(h * 60 + 60 * x, share * 2.2, 21)
    colour = ramp(share + 0.35 * (layer - 0.5), [0.0, 0.3, 0.65, 1.0], [(246, 206, 158), (232, 190, 142), (196, 160, 118), (206, 184, 146)])
    return mix(colour, (142, 112, 82), 0.35 * (layer < 0.32))


def paint_lip(m, fine=True):
    """Glossy porcelain: cream to peach at the edge, pink towards the aperture, dark inside."""
    h, x, y, share = m[..., 0], m[..., 1], m[..., 2], m[..., 4]
    wobble = 0.12 * (noise(h * 12 + 4, x * 12 + 9, 31) - 0.5)
    t = share + wobble * step(0.05, 0.3, share)
    colour = ramp(t, [0.0, 0.07, 0.17, 0.30, 0.46, 0.68, 0.88, 1.0],
                  [(66, 30, 34), (104, 44, 48), (178, 78, 86), (222, 116, 122), (238, 146, 140), (246, 176, 146), (248, 204, 156), (246, 220, 176)])
    colour = mix(colour, (252, 214, 204), 0.40 * step(0.62, 0.80, noise(h * 6 + 20, x * 22 + 3, 32)) * step(0.25, 0.5, share) * step(0.95, 0.75, share))
    # faint folds that run out to the edge
    if fine:
        colour = colour * (1 - 0.045 * (np.cos(2 * np.pi * h * 17) > 0.3) * step(0.62, 0.95, share))[..., None]
    return mix(colour, (232, 140, 128), 0.5 * step(0.88, 1.0, h) * step(0.2, 0.4, share))


def paint_foot(m):
    """Brown, finely mottled, darker above, paler and yellowish towards the sole."""
    s, q, x, y, z = (m[..., i] for i in range(5))
    grain = 0.55 * noise(z * 60 + 80, x * 90 + y * 90 + 20, 41) + 0.45 * noise(z * 130 + 90, x * 170 + y * 170 + 30, 42)
    colour = ramp(grain, [0.25, 0.45, 0.62, 0.8], [(98, 70, 44), (140, 102, 62), (174, 134, 84), (200, 164, 110)])
    colour = mix(colour, (74, 60, 44), 0.45 * step(0.045, 0.10, y))
    colour = mix(colour, (206, 170, 118), 0.55 * step(0.018, 0.0, y))
    dots = (noise(z * 95 + 90, x * 30 + y * 90 + 50, 43) > 0.74) & (y > 0.006) & (y < 0.055)
    return mix(colour, (52, 40, 32), 0.75 * dots)


def skin(u, v, seed):
    """Dark green-grey with pale yellowish marbling, as on snout and stalks."""
    grain = 0.6 * noise(u, v, seed) + 0.4 * noise(2.1 * u + 9, 2.1 * v + 5, seed + 1)
    return ramp(grain, [0.30, 0.46, 0.54, 0.72], [(34, 40, 34), (62, 70, 54), (142, 146, 104), (194, 192, 146)])


def paint_snout(m):
    s, q, x, y, z = (m[..., i] for i in range(5))
    colour = skin(s * 62 + 10, q * 16 + 20, 51)
    colour = mix(colour, (44, 52, 42), 0.35 * step(0.02, 0.07, y - np.interp(z, (-0.69, -0.64, -0.54), (0.03, 0.055, 0.085)) + 0.03))
    return mix(colour, (150, 128, 88), 0.55 * step(0.245, 0.285, s))


def paint_mouth(m):
    x, y = m[..., 0], m[..., 1]
    colour = ramp(noise(x * 90 + 9, y * 90 + 9, 55), [0.2, 0.8], [(128, 108, 76), (176, 152, 108)])
    return mix(colour, (44, 26, 24), 0.9 * (np.abs(x) < 0.007) * (np.abs(y) < 0.026))


def paint_stalk(m, seed):
    s, q = m[..., 0], m[..., 1]
    colour = skin(s * 80 + 10, q * 13 + 40, seed)
    return mix(colour, (214, 212, 170), 0.6 * step(0.022, 0.008, np.abs(s - s.max())))


def paint_eye(m):
    """Rings: a dark pupil in a gold one, a black one, a yellow one, and the pale lid."""
    r = np.hypot(m[..., 0], m[..., 1])
    colour = np.full((*r.shape, 3), (206, 202, 158), float)
    for limit, tone in ((0.0245, (36, 36, 28)), (0.0200, (232, 206, 86)), (0.0158, (24, 22, 24)), (0.0120, (240, 216, 104)), (0.0082, (18, 20, 34))):
        colour[r < limit] = tone
    return colour


def paint_feeler(m):
    s = m[..., 0]
    colour = ramp(s, [0.0, 0.05, 0.085], [(70, 78, 54), (118, 124, 70), (176, 178, 98)])
    return mix(colour, (34, 38, 30), 0.7 * (np.floor(s * 75) % 3 == 0))


def paint_operculum(m):
    s, q, x, y, z = (m[..., i] for i in range(5))
    colour = ramp(s, [0.0, 0.10, 0.20, 0.27], [(96, 60, 36), (78, 46, 28), (56, 34, 24), (38, 25, 20)])
    colour = mix(colour, (128, 84, 50), 0.28 * (np.floor(s * 90 + 2 * np.abs(x)) % 4 == 0))
    return mix(colour, (138, 96, 60), 0.35 * (np.abs(q - 0.0) < 0.06))


PAINTERS = {"shell": paint_shell, "rim": paint_rim, "lip": paint_lip, "foot": paint_foot, "snout": paint_snout, "mouth": paint_mouth, "operculum": paint_operculum, "eye": paint_eye,
            "stalk_right": lambda m: paint_stalk(m, 61), "stalk_left": lambda m: paint_stalk(m, 65), "feeler_right": paint_feeler, "feeler_left": paint_feeler}


def every_face(model):
    return [face for mesh in [b.mesh for b in model.bones.values()] + list(model.far.values()) for face in mesh.faces]


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    faces = every_face(model)
    for island in sorted({face.island for face in faces}):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        name, far = island.removesuffix("_far"), island.endswith("_far")
        part = np.zeros_like(colour)
        part[mask] = PAINTERS[name](attrs[mask], False) if far and name in ("shell", "lip") else PAINTERS[name](attrs[mask])
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = mask | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
    return colour, alpha


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 4) + (ys // 4)) % 2)
    faces = every_face(model)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * k) % 200 + 55 for k in (67, 131, 197)]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    faces = every_face(model)
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


# ---------------------------------------------------------------------------------------------
# Animations.

def bump(phase, start, end):
    """Rises from 0 to 1 and falls back between two moments."""
    return np.sin(np.pi * np.clip((phase - start) / (end - start), 0, 1)) ** 2


def lowest(model, front_down, left_down=0.0):
    """How far below its pivot the shell reaches when it is turned like this."""
    points = np.array([p for f in model.mesh("shell").faces for p in f.points]) - model.bones["shell"].pivot
    turn = about((0, 0, 1), left_down) @ about((1, 0, 0), -front_down)
    return (points @ turn.T)[:, 1].min()


def animations(model):
    sine, high = animkit.sine, model.bones["shell"].pivot[1]

    def leap(p):        # one gentle heave: up and ahead, then down
        return bump(p, 0.46, 0.70)

    def ahead(p):       # shell and animal part a little until the next heave brings them together
        slow = np.interp(p, [0, 0.48, 0.66, 1], [0.415, 1.0, 0.0, 0.415])
        return LENGTH * 0.022 * (slow - 0.5)

    def shell_turn(p):
        return -2.4 * leap(p) + 0.35 * sine(p, 1, 40), 0.0, 0.9 * sine(p) + 0.8 * bump(p, 0.5, 0.75)

    def shell_shift(p):
        x, _, z = shell_turn(p)
        down = lowest(model, x, z)
        wanted = LENGTH * (0.006 + 0.020 * leap(p))
        return 0, wanted - (high + down), ahead(p)

    idle = animkit.Clip(8.0, 96)
    idle.rotate("shell", shell_turn).track("shell", "position", shell_shift)
    # the foot stretches and draws together from front to back; its pivot is on the ground, so the sole stays there
    idle.track("foot", "scale", lambda p: (1 + 0.020 * sine(p, 2), 1 + 0.03 * sine(p, 2, 90), 1 + 0.018 * sine(p, 2, 40)))
    idle.rotate("foot_rear", lambda p: (0, 2.5 * sine(p, 1, 60), 0))
    idle.track("foot_rear", "scale", lambda p: (1, 1, 1 + 0.03 * sine(p, 2, 160) - 0.05 * leap(p)))
    # the claw is raised and set down again just before the heave, for which it is the hold
    idle.rotate("operculum", lambda p: (0.5 + 0.5 * sine(p, 1, 90) + 8 * bump(p, 0.24, 0.48), 0, 0))
    idle.rotate("head", lambda p: (0, 3 * sine(p, 1, 20), 0))
    idle.rotate("snout", lambda p: (-3 + 3.0 * sine(p, 2, 50), 8 * sine(p, 1, 60), 0))
    idle.rotate("tentacle_right", lambda p: (3 * sine(p, 2, 20), 5 * sine(p, 1, 100), 0))
    idle.rotate("tentacle_left", lambda p: (3.5 * sine(p, 2, 150), 7 * sine(p, 1, 200), 0))

    # Drawn back: the front end comes down, so that the shell lies on lip, belly and canal; the animal is inside, too small to stick out.
    hide = animkit.Clip(4.0, 24)
    flat = LIFT

    def rest(p):
        return flat, 0, 0.25 * sine(p)
    hide.rotate("shell", rest)
    hide.track("shell", "position", lambda p: (0, 0.004 - (high + lowest(model, flat, 0.25 * sine(p))), 0))
    inside = np.array(at(0.06, 0.19, -0.02))
    for bone in ("foot", "head"):
        pivot = np.array(model.bones[bone].pivot)
        hide.hold(bone, "scale", (0.02, 0.02, 0.02))
        hide.hold(bone, "position", (inside - pivot) * (-1, 1, 1))
    return {"idle": idle, "hide": hide}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    animal, rows = build()
    every = np.array([p for f in animal.faces() for p in f.points])
    print(f"{len(animal.faces())} faces, {animal.far_faces()} from afar; {rows} rows of the texture used")
    print({name: (len(b.mesh.faces), len(animal.far.get(name, b.mesh).faces)) for name, b in animal.bones.items()})
    for title, points in (("all", every), ("shell", np.array([p for f in animal.mesh("shell").faces for p in f.points]))):
        print(title, "from", np.round(points.min(axis=0) / LENGTH, 3), "to", np.round(points.max(axis=0) / LENGTH, 3), "shell lengths")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", animal.json(bounds=(0.4, 0.2, 0.06)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations(animal))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(animal) if args.layout else paint(animal)))
    check_layout(animal)
