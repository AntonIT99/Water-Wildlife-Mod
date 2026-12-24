"""Crown-of-thorns starfish (Acanthaster planci): model, texture and animation.

    python tools/species/crown_of_thorns_starfish.py            writes the three asset files
    python tools/species/crown_of_thorns_starfish.py --layout   writes a texture that shows the layout instead

An adult 30 cm from arm tip to the farthest other arm tip, thorns not counted, 16 units to the block, so 4.8 units. It lies
on the ground, y = 0, with the middle of its disc at x = 0, z = 0 and its first arm towards -Z.

The disc takes more than half of the span. Every arm begins on it as a ridge that carries the blue band; between two ridges
a furrow runs outwards and falls steeply to the ground where the arms part. The inner half of the free arm belongs to the
body, the outer half is a bone, whose narrower end begins inside the inner one.

A thorn is a single quad, folded along the ridge that looks outwards: two triangles that meet in the point. So it has a
width from every side. The two thorns low on both flanks of an arm share a quad as well, whose fold lies inside the arm.
"""
import argparse

import numpy as np

import animkit
import paintkit
from animkit import sine
from meshkit import ASSETS, Mesh, Model, newell, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "crown_of_thorns_starfish"
WIDTH, HEIGHT = 256, 256
SPAN = 4.8                  # between the two arm tips that are farthest apart
DENSITY = 46                # texels to the unit
COUNT = 15

#        turned from its even place, bend of the free arm (degrees), size, how far the tip turns up
ARMS = [(0, 9, 1.00, 0.02), (4, -10, 0.92, 0.10), (-2, 13, 1.04, 0.00), (3, 18, 0.88, 0.05), (5, -5, 1.05, 0.02),
        (-1, -17, 0.97, 0.13), (-4, 6, 1.02, 0.00), (0, 16, 0.84, 0.06), (3, -11, 1.03, 0.03), (-3, -4, 0.98, 0.00),
        (-2, 15, 1.05, 0.09), (4, 7, 0.88, 0.02), (1, -14, 1.00, 0.00), (-3, -9, 1.06, 0.07), (-1, -15, 0.93, 0.03)]

PEAK = 0.82                 # height of the middle of the disc
CROWN = 0.60, 0.785         # radius and height at which the ridges begin
EDGE = 1.30                 # radius at which the arms part
BAY, FOOT = (1.17, 0.50), (1.34, 0.0)   # radius and height of the end of a furrow above and on the ground
#            along the free arm, half the width of the back and of the sole, height, the sole's lead over the back
STATIONS = [(0.00, 0.130, 0.270, 0.655, 0.00),
            (0.53, 0.138, 0.205, 0.525, 0.02),
            (0.93, 0.082, 0.098, 0.265, 0.13)]
SLEEVE, NARROWER = 0.085, 0.965

DISC_TOP, DISC_BELOW = (62, 62), (190, 63)      # where the middle of the disc lies in the two pictures of it
STRIPS, STRIP_WIDTH, STRIP_LINE = 4, 64, 168    # the backs of the arms: how many, how far apart, the row of their middle line
SOLE = (4, 233)                                 # beginning and middle line of the picture of an arm's sole
WALL = (70, 214)                                # top left corner of the bay between two arms
THORNS = [(94 + 11 * i, 214) for i in range(5)]     # top left corners, 9 x 26 texels
PAIRS = [(152 + 9 * i, 214) for i in range(3)]      # 7 x 34 texels, half of a pair


def heading(degrees):
    """0 is ahead (-Z), 90 the animal's right (+X)."""
    return np.array([np.sin(np.radians(degrees)), 0, -np.cos(np.radians(degrees))])


def course_of(i):
    """The direction of an arm where it leaves the disc; beyond both ends of the list it goes on round the circle."""
    return 360 / COUNT * i + ARMS[i % COUNT][0]


def between(i, place):
    """The point of the furrow between arm i and the next one at a radius and height."""
    radius, y = place
    return radius * heading((course_of(i) + course_of(i + 1)) / 2) + (0, y, 0)


class Arm:
    def __init__(self, i, stretch):
        self.i, self.name, self.strip = i, f"arm_{i + 1}", (i * 3 + i // 4) % STRIPS
        _, self.bend, size, self.rise = ARMS[i]
        self.size = size * stretch
        self.rings = [self.ring(k) for k in range(len(STATIONS))]
        self.rings[0][0], self.rings[0][3] = between(i - 1, FOOT), between(i, FOOT)
        self.start = (between(i - 1, CROWN) + between(i, CROWN)) / 2

    def ahead(self, s):
        return heading(course_of(self.i) + self.bend * min(1.0, max(0.0, s) / 0.93) * 1.5)

    def right(self, s):
        ahead = self.ahead(s)
        return np.array([-ahead[2], 0, ahead[0]])

    def at(self, s):
        """The middle line on the ground."""
        steps = np.linspace(0, s, 13)
        return EDGE * heading(course_of(self.i)) + self.size * sum(self.ahead((a + b) / 2) * (b - a) for a, b in zip(steps, steps[1:]))

    def lift(self, s):
        return self.rise * max(0.0, (s - 0.53) / 0.4)

    def ring(self, k):
        """Four corners: left foot, left and right edge of the back, right foot; left as seen along the arm."""
        s, back, sole, high, lead = STATIONS[k]
        middle, foot, right, up = self.at(s), self.at(s + lead), self.right(s), np.array([0, 1.0, 0])
        return np.array([foot - sole * right + self.lift(s) * up, middle - back * right + (high + self.lift(s)) * up,
                         middle + back * right + (high + self.lift(s)) * up, foot + sole * right + self.lift(s) * up])

    def sleeve(self):
        """Where the outer half begins, inside the inner one, on the line of its own sides."""
        here, following = self.rings[1], self.rings[2]
        line = here - (following - here) * SLEEVE / (STATIONS[2][0] - STATIONS[1][0])
        inner = here + (self.rings[0] - here) * SLEEVE / STATIONS[1][0]
        ring = (line + inner) / 2
        middle = ring.mean(axis=0)
        ring = middle + NARROWER * (ring - middle)
        ring[[0, 3]] += (0, 0.022, 0)   # so that it stays above the ground when the tip rises
        return ring

    def uv(self, k, c, back=0.0):
        """The strip has the measures of an arm of size 1, whatever this arm's are, so that several can share it."""
        s, top, sole, high, lead = STATIONS[k]
        side = top + (np.hypot(sole - top, high) if c in (0, 3) else 0)
        along = s - back + (lead if c in (0, 3) else 0)
        return self.strip * STRIP_WIDTH + 2 + along * DENSITY, STRIP_LINE + (-side if c < 2 else side) * DENSITY

    def surface(self, s, side):
        """A point of the skin at a place along the free arm: side 0 is the middle of the back, 1 its edge, 2 the foot."""
        at = [station[0] for station in STATIONS]
        k = 0 if s < at[1] else 1
        share = (s - at[k]) / (at[k + 1] - at[k])
        ring = self.rings[k] + share * (self.rings[k + 1] - self.rings[k])
        inner, outer = (ring[1], ring[0]) if side < 0 else (ring[2], ring[3])
        side = abs(side)
        middle = (ring[1] + ring[2]) / 2
        return middle + side * (inner - middle) if side < 1 else inner + (side - 1) * (outer - inner)

    def add_skin(self, mesh, k, rings, owner, back=0.0, soles=True):
        """The back and both flanks between two rings, and the sole below them."""
        a, b = rings
        inside = (a.mean(axis=0) + b.mean(axis=0)) / 2
        for c in range(3):
            ends = ((0, c), (1, c), (1, c + 1), (0, c + 1))
            mesh.add([rings[r][j] for r, j in ends], [self.uv(k + r, j, back * (r == 0)) for r, j in ends], inside=inside, island=f"back_{self.strip}",
                     attrs=[self.attrs(k + r, j, back * (r == 0)) for r, j in ends], mirrored=not owner)
        if soles:
            corners = [(k, a[0], -1), (k + 1, b[0], -1), (k + 1, b[3], 1), (k, a[3], 1)]
            place = [((STATIONS[r][0] + STATIONS[r][4]), side * STATIONS[r][2]) for r, _, side in corners]
            mesh.add([p for _, p, _ in corners], [(SOLE[0] + s * DENSITY, SOLE[1] + q * DENSITY) for s, q in place], outward=(0, -1, 0), island="sole",
                     attrs=place, mirrored=self.i > 0)

    @staticmethod
    def attrs(k, c, back):
        s, top, sole, high, lead = STATIONS[k]
        return s - back + (lead if c in (0, 3) else 0), (-1 if c < 2 else 1) * (top + (np.hypot(sole - top, high) if c in (0, 3) else 0)), top

    def add_end(self, mesh, owner):
        ring = self.rings[2]
        begin, top = self.uv(2, 1)[0], STATIONS[2][1]
        mesh.add([ring[1], ring[2], ring[3], ring[0]], [(begin, STRIP_LINE - top * DENSITY), (begin, STRIP_LINE + top * DENSITY),
                                                         (begin + 16, STRIP_LINE + 0.12 * DENSITY), (begin + 16, STRIP_LINE - 0.12 * DENSITY)],
                 outward=self.ahead(1.0), island=f"back_{self.strip}", attrs=[(0.93, -top, top), (0.93, top, top), (1.28, 0.12, top), (1.28, -0.12, top)], mirrored=not owner)


# ---------------------------------------------------------------------------------------------
# Thorns

def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def add_folded(mesh, corners, uvs):
    """A quad that is bent along the line from its first to its third corner, where the game divides it. Turned over, if it
    has to be, so that it looks up and gets light, but never so that it would be divided along the other line."""
    if newell(corners)[1] < 0:
        corners, uvs = [corners[i] for i in (0, 3, 2, 1)], [uvs[i] for i in (0, 3, 2, 1)]
    mesh.add(corners, uvs, island="thorns", mirrored=True)


def add_thorn(mesh, base, way, length, look, wide=0.092, kind=0):
    """A thorn that stands on `base` and points along `way`; the fold is turned towards `look`."""
    way = unit(way)
    look = unit(np.asarray(look, float) - np.dot(look, way) * way)
    side = np.cross(way, look)
    base = base - 0.05 * way
    corners = [base + (length + 0.05) * way, base - wide / 2 * side - 0.3 * wide * look, base + 0.55 * wide * look, base + wide / 2 * side - 0.3 * wide * look]
    x, y = THORNS[kind % len(THORNS)]
    add_folded(mesh, corners, [(x + 4.5, y + 0.5), (x + 0.5, y + 25.5), (x + 4.5, y + 25.5), (x + 8.5, y + 25.5)])


def add_pair(mesh, middle, along, tips, wide=0.13, kind=0, tilt=-0.60):
    """Two thorns that leave an arm on both flanks. They are one quad, folded where they meet inside the arm, and tilted
    outwards, so that somebody who looks down on that side of the animal sees their full width."""
    edge = unit(np.asarray(along, float) * (1, 0, 1)) * 0.80 + np.array([0, tilt, 0])
    x, y = PAIRS[kind % len(PAIRS)]
    foot = [(x + 0.5, y + 33.5), (x + 6.5, y + 33.5)]
    point = (x + 3.5, y + 0.5)
    add_folded(mesh, [middle - wide / 2 * edge, tips[0], middle + wide / 2 * edge, tips[1]], [foot[0], point, foot[1], point])


def arm_thorns(arm, inner, outer, far=False):
    """Two rows along the edges of the back, raised and leaning out, a row on each flank, and a bunch round the tip."""
    up = np.array([0, 1.0, 0])

    def chance(n):
        return 2 * float(cell_random(arm.i, n, 41)) - 1

    def edge(mesh, s, side, length, n, wide=0.092):
        ahead, right = arm.ahead(s), arm.right(s) * np.sign(side)
        way = right * (0.62 + 0.14 * chance(n)) + up * (0.95 - 0.35 * s) + ahead * (0.10 + 0.45 * s + 0.16 * chance(n + 20))
        add_thorn(mesh, arm.surface(s, side), way, length * (1 + 0.10 * chance(n + 40)), 0.7 * right + 0.5 * ahead + 0.4 * up, wide, n + arm.i)

    def pair(mesh, s, side, length, raised, forward, n, wide=0.13, tilt=-0.60):
        ahead, tips = arm.ahead(s), []
        for sign in (-1, 1):
            way = unit(sign * arm.right(s) + (raised + 0.10 * chance(n + sign)) * up + (forward + 0.10 * chance(n + 5 * sign)) * ahead)
            tip = arm.surface(s, sign * side) + length * (1 + 0.08 * chance(n + 9 * sign)) * way
            tips.append(np.maximum(tip, (-9, 0.03, -9)))
        middle = (arm.surface(s, side) + arm.surface(s, -side)) / 2 - (0.11 if tilt > 0 else 0.04) * up
        add_pair(mesh, middle, ahead, tips, wide, n + arm.i, tilt)

    if far:
        pair(outer, 0.30, 1.25, 0.46, 0.55, 0.12, 60, 0.19)
        pair(outer, 0.62, 1.05, 0.48, 0.85, 0.30, 70, 0.21, 0.60)   # seen from the other side
        pair(outer, 0.90, 1.20, 0.44, 0.30, 0.95, 80, 0.17)
        return
    edge(inner, 0.10, -1, 0.47, 1)
    edge(inner, 0.17, 1, 0.47, 2)
    edge(inner, 0.40, -1, 0.50, 3)
    edge(inner, 0.46, 1, 0.50, 4)
    edge(outer, 0.72, -1, 0.50, 5)
    edge(outer, 0.76, 1, 0.50, 6)
    pair(inner, 0.27, 1.42, 0.40, 0.42, 0.08, 60)
    pair(inner, 0.48, 1.50, 0.42, 0.22, 0.12, 65)
    pair(outer, 0.63, 1.50, 0.43, 0.16, 0.20, 70)
    pair(outer, 0.79, 1.28, 0.45, 0.38, 0.42, 72)
    pair(outer, 0.91, 1.30, 0.43, 0.20, 0.85, 75)
    add_thorn(outer, (arm.rings[2][1] + arm.rings[2][2]) / 2 * 0.65 + (arm.rings[2][0] + arm.rings[2][3]) / 2 * 0.35, arm.ahead(1) + (0, 0.38 + 0.15 * chance(7), 0) + 0.15 * chance(8) * arm.right(1), 0.42, up, 0.092, arm.i)


CLUSTERS = [(0.42, 200), (0.42, 320), (0.42, 80)]   # the thorns of the disc lean in three groups: radius and direction of their middle


def disc_height(radius):
    return np.interp(radius, [0, CROWN[0], EDGE], [PEAK, CROWN[1], STATIONS[0][3]])


def disc_places():
    """As evenly as seeds in a sunflower, from the middle to where the rows of the arms begin."""
    count = 40
    for n in range(count):
        radius = 0.10 + 1.09 * np.sqrt((n + 0.4) / count)
        yield n, radius, 137.508 * n + 14 * (float(cell_random(n, 3, 5)) - 0.5)


def disc_thorns(meshes, far=False):
    for n, radius, turn in disc_places():
        if far and n % 3 != 1:
            continue
        ahead = heading(turn)
        if radius > 0.8:   # on the ridges, not in the furrows between them
            nearest = min((course_of(i) for i in range(-1, COUNT + 1)), key=lambda c: abs((c - turn + 180) % 360 - 180))
            off = (turn - nearest + 180) % 360 - 180
            ahead = heading(nearest + 0.62 * off)
        base = radius * ahead + (0, disc_height(radius) - (0.02 if radius > 0.8 else 0), 0)
        lean = 0.12 + 0.42 * radius
        way = np.array([0, 1.0, 0]) + lean * ahead + 0.14 * (cell_random(n, 7, 2) - 0.5) * heading(turn + 90)
        group = min(range(3), key=lambda g: np.linalg.norm(base * (1, 0, 1) - 0.75 * heading(CLUSTERS[g][1])))
        add_thorn(meshes[group], base, way, 0.36 + 0.07 * radius + 0.05 * float(cell_random(n, 9, 2)), ahead, 0.15 if far else 0.088, n)


# ---------------------------------------------------------------------------------------------
# Body

def top_uv(p):
    return DISC_TOP[0] + p[0] * DENSITY, DISC_TOP[1] + p[2] * DENSITY


def add_disc(mesh, arms, far=False):
    def face(points, **more):
        mesh.add(points, [top_uv(p) for p in points], outward=(0, 1, 0), island="disc_top", attrs=[tuple(p) for p in points], **more)

    centre = np.array([0, PEAK, 0])
    if far:
        rim = [between(i, (1.30, 0.50)) for i in range(COUNT)]
        for i in range(COUNT):
            face([centre, rim[i - 1], rim[i]], mirrored=True)
        return
    crown = [between(i, CROWN) for i in range(COUNT)]
    for i in range(0, COUNT, 2):    # the last one is a triangle
        face([centre, crown[i], crown[(i + 1) % COUNT], crown[(i + 2) % COUNT]] if i < COUNT - 1 else [centre, crown[i], crown[0]])
    for i, arm in enumerate(arms):
        following, bay = arms[(i + 1) % COUNT], between(i, BAY)
        face([arm.start, arm.rings[0][1], arm.rings[0][2]])
        face([arm.start, arm.rings[0][2], bay, crown[i]])
        face([following.start, crown[i], bay, following.rings[0][1]])
        x, y = WALL
        mesh.add([bay, arm.rings[0][2], between(i, FOOT), following.rings[0][1]], [(x + 9, y + 6), (x + 1, y + 1), (x + 9, y + 37), (x + 17, y + 1)],
                 outward=heading((course_of(i) + course_of(i + 1)) / 2), island="wall", mirrored=True)
    rim = [between(i, FOOT) for i in range(COUNT)]
    mouth = np.array([0, 0.05, 0])
    for i in range(0, COUNT, 2):
        points = [mouth, rim[i], rim[(i + 1) % COUNT], rim[(i + 2) % COUNT]] if i < COUNT - 1 else [mouth, rim[i], rim[0]]
        mesh.add(points, [(DISC_BELOW[0] + p[0] * DENSITY, DISC_BELOW[1] + p[2] * DENSITY) for p in points], outward=(0, -1, 0), island="disc_below",
                 attrs=[tuple(p) for p in points])


def far_arm(arm, mesh):
    """From afar the free arm is one piece, which begins inside the disc and leaves no hole in the bay beside it."""
    a, b = arm.rings[0].copy(), arm.rings[2].copy()
    a[1:3] += -0.25 * arm.ahead(0) + (0, 0.02, 0)
    a[0], a[3] = between(arm.i - 1, (1.31, 0.04)), between(arm.i, (1.31, 0.04))
    b[0], b[3] = b[0] - 0.05 * arm.right(1), b[3] + 0.05 * arm.right(1)
    inside = (a.mean(axis=0) + b.mean(axis=0)) / 2
    for c in range(3):
        ends = ((0, c), (2, c), (2, c + 1), (0, c + 1))
        mesh.add([(a if r == 0 else b)[j] for r, j in ends], [arm.uv(r, j) for r, j in ends], inside=inside, island=f"back_{arm.strip}", mirrored=True)


def build():
    stretch = 1.0
    for _ in range(8):  # until the span is right
        arms = [Arm(i, stretch) for i in range(COUNT)]
        ends = np.array([arm.rings[2][[0, 3]].mean(axis=0) for arm in arms])
        stretch += (SPAN - np.linalg.norm(ends[:, None] - ends[None], axis=2).max()) / 2.1
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, 0.35, 0))
    add_disc(body, arms)
    far = model.far["body"] = Mesh()
    add_disc(far, arms, far=True)
    owners = set()
    for arm in arms:
        owner = arm.strip not in owners
        owners.add(arm.strip)
        outer = model.bone(arm.name, "body", arm.rings[1].mean(axis=0) * (1, 0, 1) + (0, 0.26, 0))
        arm.add_skin(body, 0, arm.rings[:2], owner)
        arm.add_skin(outer, 1, [arm.sleeve(), arm.rings[2]], owner, SLEEVE)
        arm.add_end(outer, owner)
        arm_thorns(arm, body, outer)
        outer = model.far[arm.name] = Mesh()
        far_arm(arm, outer)
        arm_thorns(arm, outer, outer, far=True)
    groups = []
    for g, (_, turn) in enumerate(CLUSTERS):
        groups.append(model.bone(f"thorns_{g + 1}", "body", 0.70 * heading(turn) + (0, 0.76, 0)))
        model.far[f"thorns_{g + 1}"] = Mesh()
    disc_thorns(groups)
    disc_thorns([far] * 3, far=True)
    return model, arms


# ---------------------------------------------------------------------------------------------
# Texture

FLESH = [(40, 23, 44), (60, 31, 54), (86, 38, 58), (116, 48, 62)]
BLUE = [(62, 50, 160), (90, 84, 210), (124, 126, 236)]


def grid():
    return np.mgrid[0:HEIGHT, 0:WIDTH]


def flesh(tone):
    """Dark skin, rough with small gills and short spines."""
    ys, xs = grid()
    grain = 0.42 * (noise(xs / 2.6, ys / 2.6, 3) - 0.5) + 0.30 * (noise(xs / 9, ys / 9, 5) - 0.5) + 0.12 * (cell_random(xs, ys, 4) - 0.5)
    return ramp(tone + grain, [0.0, 0.35, 0.7, 1.0], FLESH)


def band(tone):
    """The blue of the bands, with the fine dark net that shows on it from near."""
    ys, xs = grid()
    colour = ramp(tone + 0.25 * (noise(xs / 5, ys / 5, 8) - 0.5), [0.0, 0.5, 1.0], BLUE)
    return mix(colour, (62, 48, 150), 0.22 * (cell_random(xs // 1, ys // 1, 9) > 0.80))


def short_spines(colour, mask, spots):
    """The shorter thorns, painted: a dark foot and a red point two or three texels further on."""
    for x, y, dx, dy in spots:
        for n, (shade, share) in enumerate([((36, 16, 32), 0.6), ((104, 30, 42), 0.7), ((158, 50, 46), 0.7)]):
            u, v = int(round(x + n * dx)), int(round(y + n * dy))
            if 0 <= u < WIDTH and 0 <= v < HEIGHT and mask[v, u]:
                colour[v, u] = mix(colour[v, u], shade, share)
    return colour


def paint_top(attrs, mask):
    x, _, z = np.moveaxis(attrs, -1, 0)
    ys, xs = grid()
    radius, turn = np.hypot(x, z), np.degrees(np.arctan2(x, -z))
    off = np.full(x.shape, 99.0)
    for i in range(COUNT):
        way = heading(course_of(i))
        across, along = -x * way[2] + z * way[0], x * way[0] + z * way[2]
        off = np.where(along > 0, np.minimum(off, np.abs(across)), off)
    furrow = np.min([np.abs((turn - (course_of(i) + course_of(i + 1)) / 2 + 180) % 360 - 180) for i in range(COUNT)], axis=0) * np.pi / 180 * radius
    colour = flesh(0.55 - 0.42 * step(0.13, 0.02, furrow) * step(0.62, 1.05, radius))
    wide = np.interp(radius, [0.42, 0.62, 0.95, 1.3], [0.0, 0.020, 0.042, 0.062]) + 0.070 * (noise(xs / 4, ys / 4, 12) - 0.5)
    amount = step(wide + 0.012, wide - 0.012, off) * (radius > 0.42)
    colour = mix(colour, band(1.0 - 0.28 * step(0.7, 1.3, radius)), 0.92 * amount)
    # the bands dissolve in a net of blue flecks in the middle
    fleck = (noise(xs / 2.2, ys / 2.2, 21) > 0.60) & (radius < 0.80)
    colour = mix(colour, (104, 92, 196), 0.62 * fleck * step(0.82, 0.55, radius))
    spots = []
    for n in range(190):
        r, t = 1.24 * np.sqrt((n + 0.5) / 190), 222.49 * n
        way = heading(t)
        spots.append((DISC_TOP[0] + r * way[0] * DENSITY, DISC_TOP[1] + r * way[2] * DENSITY, way[0], way[2]))
    return short_spines(colour, mask, spots)


def paint_back(attrs, mask, strip):
    s, q, top = np.moveaxis(attrs, -1, 0)
    ys, xs = grid()
    side = np.abs(q)
    colour = flesh(0.60 - 0.42 * step(0.30, 0.78, side) + 0.06 * step(0.3, 0.9, s))
    middle = 0.045 * (noise(xs / 9, np.full(xs.shape, strip * 7.0), 31) - 0.5) * 2 * step(0, 0.2, s)
    wide = np.interp(s, [0, 0.3, 0.6, 0.93, 1.12, 1.2], [0.062, 0.080, 0.082, 0.062, 0.045, 0.0]) + 0.085 * (noise(xs / 3.5, ys / 3.5, 33) - 0.5) * step(1.12, 1.0, s)
    amount = step(wide + 0.012, wide - 0.012, np.abs(q - middle)) * (s < 1.13)
    colour = mix(colour, band(0.72 - 0.56 * step(0.0, 1.0, s)), 0.94 * amount)
    colour = mix(colour, (226, 176, 116), 0.85 * ((s > 1.12) & (s < 1.165) & (side < 0.024)))   # the pale last foot with its eye
    spots, x0 = [], strip * STRIP_WIDTH + 2
    for n in range(46):
        a, b = float(cell_random(n, strip, 51)) * 1.05, float(cell_random(n, strip, 52))
        sign = 1 if n % 2 else -1
        spots.append((x0 + a * DENSITY, STRIP_LINE + sign * (0.17 + 0.55 * b) * DENSITY, 0.5, 0.85 * sign))
    return short_spines(colour, mask, spots)


def sole(side, end):
    """Pale, with the furrow, the feet beside it and the spines at the margin."""
    ys, xs = grid()
    colour = mix(np.full((HEIGHT, WIDTH, 3), (178, 140, 122.0)), (104, 56, 66), step(3.0, 9.0, side))
    colour = mix(colour, (112, 66, 62), 0.75 * step(1.2, 0.4, side))
    colour = mix(colour, (222, 196, 160), 0.6 * ((side > 1.0) & (side < 3.0) & ((xs + ys) % 2 == 0)))
    return mix(colour, (72, 34, 50), 0.7 * end) * (1 + 0.08 * (cell_random(xs, ys, 61) - 0.5))[..., None]


def paint_below(attrs):
    x, _, z = np.moveaxis(attrs, -1, 0)
    side, radius = np.full(x.shape, 99.0), np.hypot(x, z)
    for i in range(COUNT):
        way = heading(course_of(i))
        side = np.where(x * way[0] + z * way[2] > 0, np.minimum(side, np.abs(-x * way[2] + z * way[0]) * DENSITY), side)
    colour = sole(np.where(radius < 0.35, 5.0, side), np.zeros(x.shape))
    colour = mix(colour, (196, 150, 128), 0.7 * step(0.34, 0.24, radius))
    return mix(colour, (70, 30, 40), step(0.17, 0.11, radius))


def paint_thorns(colour, painted):
    """Wine red with a dark foot and an orange point, one of the two sides of the fold lighter."""
    for number, (x, y) in enumerate(THORNS + PAIRS):
        wide, high = (9, 26) if number < len(THORNS) else (7, 34)
        ys, xs = np.mgrid[0:high, 0:wide]
        t = 1 - ys / (high - 1) + 0.03 * (number % 3 - 1)
        tone = ramp(t, [0.0, 0.30, 0.62, 0.84, 1.0], [(52, 18, 30), (92, 24, 36), (146, 36, 38), (214, 84, 46), (244, 156, 96)])
        tone = tone * np.where(xs < wide // 2, 1.12, np.where(xs == wide // 2, 1.0, 0.80))[..., None]
        colour[y:y + high, x:x + wide], painted[y:y + high, x:x + wide] = tone, True


def paint(model):
    faces = model.faces()
    colour, painted = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    painters = {"disc_top": paint_top, "disc_below": lambda a, m: paint_below(a), "sole": lambda a, m: sole(np.abs(a[..., 1]) * DENSITY, step(0.8, 1.05, a[..., 0]))}
    for strip in range(STRIPS):
        painters[f"back_{strip}"] = lambda a, m, n=strip: paint_back(a, m, n)
    for island, painter in painters.items():
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs, mask)[mask]
        painted |= mask
    x, y = WALL
    ys, _ = grid()
    colour[y:y + 38, x:x + 18] = flesh(0.30 - 0.3 * (ys - y) / 38)[y:y + 38, x:x + 18]
    painted[y:y + 38, x:x + 18] = True
    colour, painted = paintkit.bleed(colour, painted, 1)
    paint_thorns(colour, painted)
    return paintkit.bleed(colour, painted, 1)


def layout_picture(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    colour = np.zeros((HEIGHT, WIDTH, 3))
    colour[count == 1], colour[count > 1] = (90, 170, 120), (230, 40, 40)
    return colour, count > 0


# ---------------------------------------------------------------------------------------------
# Animation

def turned(ahead, lift, yaw):
    """A bone that lies towards `ahead`, its end raised and turned to the arm's right, in the angles of an animation file."""
    axis, a, y = np.cross(ahead, (0, 1, 0)), np.radians(lift), np.radians(-yaw)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    raised = np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k
    m = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]) @ raised
    return -np.degrees(np.arctan2(m[2, 1], m[2, 2])), np.degrees(np.arcsin(m[2, 0])), np.degrees(np.arctan2(m[1, 0], m[0, 0]))


def animations(arms):
    """The ends of the arms feel about, each in its own time, and the thorns of the disc lean to and fro."""
    clip = animkit.Clip(6.0, 24)
    for arm in arms:
        lag = 360 * float(cell_random(arm.i, 1, 71))
        clip.rotate(arm.name, lambda p, w=arm.ahead(0.53), g=lag: turned(w, 5.0 + 4.5 * sine(p, 1, g + 80), 6.0 * sine(p, 1, g)))
    for g in range(3):
        clip.rotate(f"thorns_{g + 1}", lambda p, n=g: (2.6 * sine(p, 1, 120 * n), 0, 2.6 * sine(p, 1, 120 * n + 90)))
    return {"idle": clip}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    starfish, limbs = build()
    print(f"{len(starfish.faces())} faces, {starfish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", starfish.json(bounds=(0.5, 0.2, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations(limbs))
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(starfish) if args.layout else paint(starfish)))
    clash = int((paintkit.coverage(starfish.faces(), WIDTH, HEIGHT) > 1).sum())
    if clash:
        print(f"{clash} texels are claimed twice")
