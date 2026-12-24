"""Antarctic sea urchin (Sterechinus neumayeri): model, texture and animation.

    python tools/species/antarctic_sea_urchin.py            writes the three asset files
    python tools/species/antarctic_sea_urchin.py --layout   writes a texture that shows the layout instead

An adult with a shell 4 cm wide, 16 units to the block, so 0.64 units, and with its spines about 7.3 cm across. It stands on
its lower spines, y = 0, with the middle of the shell at x = 0, z = 0.

The coat has three layers: long spines, each a slim pyramid without a base; between them cards with a tuft of short spines cut
out of them, turned in all directions; and the shell itself, on which the shortest are painted. Spines and tufts stand in
staggered rows of ten round the shell, two to each of its five sectors. A sector leans as one, in an upper and a lower group;
the spines it stands on are part of the body and keep still.

As in nature it hides under what it found: a forked blade of red algae, another scrap, a pebble and a limpet's shell.
"""
import argparse

import numpy as np

import animkit
import paintkit
from animkit import sine
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, segment_distance, step

NAME = "antarctic_sea_urchin"
WIDTH, HEIGHT = 256, 128
DENSITY = 105               # texels to the unit

# Outline of the shell from the middle of its underside to its top: distance from the axis, height.
SHELL = [(0.0, 0.112), (0.235, 0.140), (0.32, 0.255), (0.290, 0.372), (0.180, 0.454), (0.0, 0.482)]
WIDEST = 2
SECTORS = 10
#        distance and height of the foot, elevation, length, heading of the first one; the first row stands on the ground
SPINES = [(0.225, 0.150, -52, None, 0), (0.305, 0.225, -17, 0.255, 18), (0.312, 0.295, 12, 0.270, 0), (0.255, 0.392, 39, 0.265, 18),
          (0.140, 0.452, 66, 0.235, 0)]
CROWN = (0.050, 0.468, 82, 0.215, 18)   # five more round the top
THICK = 0.036               # width of a spine at its foot
#        distance, height, elevation, length, heading of the first, how many
TUFTS = [(0.285, 0.200, -30, 0.165, 18, 10), (0.312, 0.265, -3, 0.190, 0, 10), (0.288, 0.350, 26, 0.195, 0, 10), (0.205, 0.426, 53, 0.185, 0, 10),
         (0.100, 0.462, 74, 0.150, 36, 5)]
LEAN = 36                   # degrees by which a tuft leans over, so that it is seen from straight ahead too
SUNK = 0.030                # how deep feet reach into the shell

ABOVE, BELOW = (48, 48), (140, 48)      # the middle of the two pictures of the shell
STRIP, STRIPS, STRIP_HIGH = 7, 9, 30    # one spine's flank on the texture: width with its margin, how many, height
STRIPS_AT, TUFTS_AT, FANS_AT = (190, 1), (184, 34), (188, 72)
TUFT, TUFT_KINDS, FINE = (0.090, 0.205, 0.210), 2, 1.6      # width at the foot and at the tips, height; finer texels, for sharp points
FAN, FAN_KINDS = (0.110, 0.300, 0.300), 2       # the long spines from afar, several on a card
BLADE, BLADE_AT, SCRAP, SCRAP_AT = (0.60, 0.24), (2, 100), (0.32, 0.18), (70, 100)     # length, width
STONE_AT, LIMPET_AT = (122, 112), (152, 112)


def direction(heading, elevation):
    """Heading 0 is ahead (-Z), 90 the animal's right (+X)."""
    h, e = np.radians(heading), np.radians(elevation)
    return np.array([np.cos(e) * np.sin(h), np.sin(e), -np.cos(e) * np.cos(h)])


def chance(*seed):
    """-1..1, always the same for the same numbers."""
    return 2 * float(cell_random(seed[0], seed[1], seed[2] if len(seed) > 2 else 0)) - 1


def frame(ahead, roll=0.0):
    """Two unit vectors across a direction; at roll 0 the first is level."""
    level = np.cross((0, 1, 0), ahead)
    level /= np.linalg.norm(level)
    rise, r = np.cross(ahead, level), np.radians(roll)
    return np.cos(r) * level + np.sin(r) * rise, np.cos(r) * rise - np.sin(r) * level


class Spine:
    def __init__(self, row, k, foot, elevation, length, heading, count):
        heading = heading + k * 360 / count
        self.sector = int(heading % 360 // 72)
        turn = heading + 5 * chance(row, k, 1)
        self.foot = direction(turn, 0) * foot[0] + (0, foot[1], 0)
        self.ahead = direction(turn + 4 * chance(row, k, 2), elevation + (5 * chance(row, k, 3) if row else 0))
        if length is None:      # it stands on the ground
            length = -self.foot[1] / self.ahead[1]
        else:
            length *= 1 + 0.10 * chance(row, k, 4)
        self.tip = self.foot + self.ahead * length
        self.row, self.k = row, k

    @property
    def bone(self):
        return "body" if self.row == 0 else f"{'side' if self.row < 3 else 'top'}_{self.sector + 1}"


def spines():
    rows = [Spine(row, k, (r, y), elevation, length, heading, SECTORS) for row, (r, y, elevation, length, heading) in enumerate(SPINES) for k in range(SECTORS)]
    r, y, elevation, length, heading = CROWN
    return rows + [Spine(len(SPINES), k, (r, y), elevation, length, heading, 5) for k in range(5)]


def add_spine(mesh, spine, thick=THICK, mirrored=False):
    across, up = frame(spine.ahead, 40 * chance(spine.row, spine.k, 5))
    foot = spine.foot - spine.ahead * SUNK
    ring = [foot + thick / np.sqrt(3) * (np.cos(a) * across + np.sin(a) * up) for a in np.radians((90, 210, 330))]
    kind = 3 * int(3 * cell_random(spine.row, spine.k, 6) * 0.999)
    for side in range(3):
        x, y = STRIPS_AT[0] + STRIP * (kind + side), STRIPS_AT[1]
        mesh.add([ring[side], ring[(side + 1) % 3], spine.tip], [(x + 1, y + STRIP_HIGH), (x + 6, y + STRIP_HIGH), (x + 3.5, y)],
                 inside=(foot + spine.tip) / 2, island="spines", mirrored=mirrored)


def card(mesh, foot, ahead, across, length, shape, corner, kind, island, fine=1.0, flip=1, mirrored=False):
    """A flat trapezium that stands on the shell, wider at its outer end, as spines spread."""
    narrow, wide, high = shape
    up = np.cross(ahead, across)
    scale = length / (high - SUNK)
    low, top = foot - ahead * SUNK, foot + ahead * length
    x, y = corner[0] + (int(wide * fine * DENSITY) + 2) * kind + wide * fine * DENSITY / 2, corner[1]
    mesh.add([low - across * narrow / 2 * scale, low + across * narrow / 2 * scale, top + across * wide / 2 * scale, top - across * wide / 2 * scale],
             [(x + flip * s * w / 2 * fine * DENSITY, y + h * fine * DENSITY) for s, w, h in ((-1, narrow, high), (1, narrow, high), (1, wide, 0), (-1, wide, 0))],
             outward=up * (1 if up[1] > 0 else -1), island=island, mirrored=mirrored)


def add_tufts(model):
    for row, (r, y, elevation, length, first, count) in enumerate(TUFTS):
        for k in range(count):
            heading = first + k * 360 / count
            sector, turn = int((heading + 0.1) % 360 // 72) + 1, heading + 4 * chance(row, k, 11)
            foot, ahead = direction(turn, 0) * r + (0, y, 0), direction(turn, elevation)
            roll = (45 if (k + row) % 2 else -45) + 25 * chance(row, k, 12) + 180 * (k // 2 % 2)
            across, up = frame(ahead, roll)
            ahead = np.cos(np.radians(LEAN)) * ahead + np.sin(np.radians(LEAN)) * up
            bone = "body" if row == 0 else f"{'side' if row == 1 else 'top'}_{sector}"
            card(model.mesh(bone), foot, ahead, across, length * (1 + 0.12 * chance(row, k, 13)), TUFT, TUFTS_AT, (k + row) % TUFT_KINDS, "tufts", FINE, -1 if k % 4 > 1 else 1)


def rings():
    """The shell's rings of corners, and how far along the outline from the middle of the nearer picture each lies."""
    corners = [np.array([direction(a, 0) * r + (0, y, 0) for a in np.arange(SECTORS) * 36.0]) for r, y in SHELL]
    steps = [np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(SHELL, SHELL[1:])]
    way = [sum(steps[:i]) if i <= WIDEST else sum(steps[i:]) for i in range(len(SHELL))]
    return corners, way


def add_shell(mesh, kept, mirrored=False):
    corners, way = rings()

    def place(i, k, above):
        distance = sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(SHELL[WIDEST:], SHELL[WIDEST + 1:])) if above and i == WIDEST else way[i]
        ahead, middle = direction(36.0 * k, 0), ABOVE if above else BELOW
        return middle[0] + ahead[0] * distance * DENSITY, middle[1] + ahead[2] * distance * DENSITY

    def add(ends, above):
        points = [corners[i][k % SECTORS] for i, k in ends]
        mesh.add(points, [place(i, k, above) for i, k in ends], inside=(0, 0.28, 0), island="above" if above else "below", attrs=[(0,)] * len(ends), mirrored=mirrored)

    for a, b in zip(kept, kept[1:]):
        for k in range(SECTORS):
            add([(a, k), (a, k + 1), (b, k + 1), (b, k)], b > WIDEST)
    for k in range(0, SECTORS, 2):
        add([(len(SHELL) - 1, 0), (kept[-1], k), (kept[-1], k + 1), (kept[-1], k + 2)], True)
    for k in range(1, SECTORS - 1, 2):
        add([(kept[0], 0), (kept[0], k), (kept[0], k + 1), (kept[0], k + 2)], False)


def drape(x, z, sink=0.0):
    """A point on the coat of spines, a little below their tips."""
    r = min(0.999, np.hypot(x, z) / 0.60)
    return np.array([x, 0.34 + (0.335 - sink) * np.sqrt(1 - r * r), z])


def add_leaf(mesh, path, size, corner, island, sinks, mirrored=False):
    """A blade of algae laid over the spines along `path`, points on the ground plan."""
    path = np.asarray(path, float)
    away = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    edges = []
    for i, (point, sink) in enumerate(zip(path, sinks)):
        ahead = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
        aside = np.array([-ahead[1], ahead[0]]) / np.linalg.norm(ahead) * size[1] / 2
        u = corner[0] + away[i] / away[-1] * size[0] * DENSITY
        edges.append([(drape(*(point + s * aside), sink + 0.012 * s * (-1) ** i), (u, corner[1] + (1 - s) / 2 * size[1] * DENSITY)) for s in (1, -1)])
    for (a, b), (d, c) in zip(edges, edges[1:]):
        mesh.add([p for p, _ in (a, b, c, d)], [uv for _, uv in (a, b, c, d)], outward=(0, 1, 0), island=island, mirrored=mirrored)


def add_stone(mesh, x, z, size, mirrored=False):
    middle = drape(x, z, 0.125)
    belt = [middle + np.array(p) * size for p in ((-1.0, 0.1, -0.35), (-0.1, -0.12, -0.85), (1.05, 0.08, -0.2), (0.25, -0.05, 0.9))]
    ends = middle + np.array((-0.1, 0.62, 0.05)) * size, middle + np.array((0.05, -0.65, 0)) * size
    for end, high in zip(ends, (True, False)):
        if mirrored and not high:
            continue
        for a, b in zip(belt, belt[1:] + belt[:1]):
            mesh.add([end, a, b], [(STONE_AT[0] + (p - middle)[0] / size * 12, STONE_AT[1] + (p - middle)[2] / size * 12) for p in (end, a, b)],
                     inside=middle, island="stone", mirrored=mirrored or not high)


def add_limpet(mesh, x, z, size, mirrored=False):
    """An empty shell, a low cone, tilted as the slope of the spines is."""
    middle = drape(x, z, 0.115)
    up = np.array([x * 1.1, 0.55, z * 1.1])
    up /= np.linalg.norm(up)
    right, ahead = frame(up)
    count = 4 if mirrored else 6
    rim = [(np.cos(a) * 1.0, np.sin(a) * 0.80) for a in np.arange(count) * 2 * np.pi / count]
    points = [middle + (right * p + ahead * q) * size for p, q in rim]
    top = (0.22, 0.0)
    peak = middle + up * size * 0.68 + right * size * top[0]
    for i in range(count):
        ends = [top, rim[i], rim[(i + 1) % count]]
        mesh.add([peak, points[i], points[(i + 1) % count]], [(LIMPET_AT[0] + p * 13, LIMPET_AT[1] + q * 13) for p, q in ends], outward=up, island="limpet", mirrored=mirrored)


BLADE_PATH, BLADE_SINKS = [(-0.40, 0.20), (-0.20, 0.10), (0.00, 0.13), (0.17, 0.26)], (0.10, 0.05, 0.035, 0.08)
SCRAP_PATH, SCRAP_SINKS = [(0.02, -0.14), (-0.12, -0.22), (-0.22, -0.36)], (0.05, 0.04, 0.09)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", (0, 0.28, 0))
    pivots = {}
    for name, foot, y in (("side", 0.25, 0.26), ("top", 0.15, 0.38)):
        for i in range(5):
            pivots[f"{name}_{i + 1}"] = direction(36 + 72 * i, 0) * foot + (0, y, 0)
            model.bone(f"{name}_{i + 1}", "body", pivots[f"{name}_{i + 1}"])
    cover = model.bone("cover", "body", (0, 0.45, 0))

    add_shell(body, range(1, len(SHELL) - 1))
    for spine in spines():
        add_spine(model.mesh(spine.bone), spine)
    add_tufts(model)
    add_leaf(cover, BLADE_PATH, BLADE, BLADE_AT, "blade", BLADE_SINKS)
    add_leaf(cover, SCRAP_PATH, SCRAP, SCRAP_AT, "scrap", SCRAP_SINKS)
    add_stone(cover, 0.17, -0.17, 0.080)
    add_limpet(cover, 0.25, 0.07, 0.090)

    far = model.far
    for name in ("body", "cover", *pivots):
        far[name] = Mesh()
    add_shell(far["body"], (1, WIDEST, 3), mirrored=True)
    for spine in spines():      # every second one of the upper long spines, thicker, and cards with several between them
        if spine.row == 3 and spine.k % 2 == 0 or spine.row == 4 and spine.k % 2:
            add_spine(far[spine.bone], spine, 1.35 * THICK, mirrored=True)
    for row, (r, y, elevation, length, first, step_, roll) in enumerate(((0.24, 0.16, -40, 0.245, 0, 72, 0), (0.31, 0.27, 2, 0.265, 18, 36, 0), (0.24, 0.40, 45, 0.255, 0, 72, 90))):
        for k in range(360 // step_):
            heading = first + k * step_
            bone = "body" if row == 0 else f"{('', 'side', 'top')[row]}_{int(heading % 360 // 72) + 1}"
            ahead = direction(heading, elevation + (14 * (-1) ** k if row == 1 else 0))
            card(far[bone], direction(heading, 0) * r + (0, y, 0), ahead, frame(ahead, roll)[0], length, FAN, FANS_AT, k % FAN_KINDS, "fans", mirrored=True)
    add_leaf(far["cover"], [BLADE_PATH[0], BLADE_PATH[2], BLADE_PATH[3]], BLADE, BLADE_AT, "blade", BLADE_SINKS[1:], mirrored=True)
    add_stone(far["cover"], 0.17, -0.17, 0.080, mirrored=True)
    add_limpet(far["cover"], 0.25, 0.07, 0.090, mirrored=True)
    return model


# ---------------------------------------------------------------------------------------------
# Texture

DEPTH, COAT = [(70, 14, 30), (92, 18, 34), (116, 24, 40)], [(122, 26, 40), (182, 48, 58), (212, 112, 108)]
#        foot, middle, outer part, tip of a spine: red, pinkish red, dull violet
HUES = [[(108, 18, 32), (184, 42, 50), (216, 108, 106), (248, 230, 220)],
        [(116, 24, 40), (200, 64, 72), (228, 138, 134), (252, 236, 226)],
        [(92, 22, 44), (152, 48, 74), (194, 122, 142), (242, 224, 224)]]


class Canvas:
    def __init__(self):
        self.colour, self.alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
        self.ys, self.xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    def put(self, mask, colour):
        self.colour[mask], self.alpha[mask] = colour[mask], True


def paint_shell(canvas, faces, island, middle):
    """Dark skin with rows of short spines, whose ends are lighter; the double rows of feet run down it in five paler bands."""
    mask, _ = paintkit.bake(faces, island, WIDTH, HEIGHT)
    xs, ys = canvas.xs, canvas.ys
    x, z = xs + 0.5 - middle[0], ys + 0.5 - middle[1]
    r, heading = np.hypot(x, z), np.degrees(np.arctan2(x, -z)) % 360
    colour = ramp(0.5 + 0.7 * (noise(xs / 4, ys / 4, 3) - 0.5), [0.2, 0.5, 0.8], DEPTH)
    off = np.abs((heading + 36) % 72 - 36)      # from the middle of the nearest band of feet
    band = step(11, 7, off) * step(4, 9, r)
    colour = mix(colour, (196, 92, 92), 0.38 * band)
    amount, tone = np.zeros(r.shape), np.zeros(r.shape)
    for row in range(40):
        inner = 5.5 + 2.9 * row
        if inner > 50:
            break
        count = int(round(2 * np.pi * inner / 4.0 / 5) * 5)
        for n in range(count):
            a = 2 * np.pi * (n + 0.5 * (row % 2)) / count + 1.3 * chance(row, n, 21) / inner
            foot = np.array([np.sin(a), -np.cos(a)]) * (inner + 0.9 * chance(row, n, 24))
            lean = a + 0.75 * chance(row, n, 25)
            away, t = segment_distance(x, z, foot, foot + np.array([np.sin(lean), -np.cos(lean)]) * (3.0 + 1.0 * chance(row, n, 22)))
            hit = step(1.05, 0.45, away)
            better = hit > amount
            amount = np.where(better, hit, amount)
            tone = np.where(better, 0.10 + 0.85 * t + 0.15 * chance(row, n, 23), tone)
    colour = mix(colour, ramp(tone, [0, 0.5, 1], COAT), 0.90 * amount)
    if island == "above":       # the small bare field round the anus
        colour = mix(colour, (178, 62, 62), 0.8 * step(5.5, 4.0, r))
        colour = mix(colour, (222, 132, 118), step(3.2, 2.2, r))
        colour = mix(colour, (112, 28, 38), step(1.3, 0.8, r))
    else:                       # the skin round the mouth, and the five teeth
        colour = mix(colour, (156, 62, 62), step(12.5, 10.5, r))
        colour = mix(colour, (192, 104, 92), step(10, 6, r) * (0.6 + 0.4 * (noise(xs / 2, ys / 2, 8) > 0.5)))
        colour = mix(colour, (84, 20, 30), step(5.2, 4.2, r))
        colour = mix(colour, (244, 232, 210), step(4.2, 3.4, r) * (off < 22))
        colour = mix(colour, (120, 40, 44), step(1.4, 0.8, r))
    canvas.put(mask, colour)


def spine_colour(t, hue, light=0.0):
    """`t` from the foot, 0, to the tip, 1."""
    return np.clip(ramp(t, [0.05, 0.34, 0.62, 0.86], HUES[hue]) + light * 255, 0, 255)


def paint_spines(canvas):
    for n in range(STRIPS):
        x, y = STRIPS_AT[0] + STRIP * n, STRIPS_AT[1]
        mask = (canvas.xs >= x) & (canvas.xs < x + STRIP) & (canvas.ys >= y - 1) & (canvas.ys <= y + STRIP_HIGH + 1)
        t = 1 - (canvas.ys + 0.5 - y) / STRIP_HIGH
        rib = 0.05 * ((canvas.xs - x) == 3) - 0.04 * ((canvas.xs - x) <= 1)
        canvas.put(mask, spine_colour(t, n // 3, rib[..., None] + (n % 3 - 1) * 0.03))


def paint_cards(canvas, shape, corner, kinds, count, foot, whites, seed, fine=1.0):
    """Spines that spread from the foot of a card, tapering to one texel; no two next to each other are of the same length."""
    narrow, wide, high = (s * fine * DENSITY for s in shape)
    for kind in range(kinds):
        middle = corner[0] + (int(wide) + 2) * kind + wide / 2
        best = np.full(canvas.xs.shape, 9.0)
        for n in range(count):
            side = (n + 0.5) / count * 2 - 1
            length = 1 - (0.30 * cell_random(n, kind, seed) if n % 2 else 0.16 + 0.34 * cell_random(n, kind, seed))
            low = np.array([middle + side * (narrow / 2 - 1), corner[1] + high])
            tip = low + (np.array([middle + side * (wide / 2 - 1.2), corner[1] + 0.6]) - low) * length
            away, t = segment_distance(canvas.xs + 0.5, canvas.ys + 0.5, low, tip)
            hit = (away < foot + (0.50 - foot) * t) & (away < best)
            best[hit] = away[hit]
            canvas.put(hit, spine_colour(0.10 + t * whites, (n + kind) % 3))


def paint_leaf(canvas, size, corner, seed, forked):
    """A ragged blade with a pale midrib; `forked` splits its far end into lobes."""
    p, q = (canvas.xs + 0.5 - corner[0]) / DENSITY / size[0], (canvas.ys + 0.5 - corner[1]) / DENSITY / size[1]
    lines = [((0.02, 0.50), (0.45, 0.48)), ((0.40, 0.48), (0.93, 0.18)), ((0.42, 0.50), (0.95, 0.80)), ((0.24, 0.5), (0.52, 0.86))] if forked \
        else [((0.05, 0.62), (0.55, 0.45)), ((0.5, 0.45), (0.93, 0.62)), ((0.35, 0.5), (0.62, 0.16))]
    ratio = size[0] / size[1]
    away = np.min([segment_distance(p * ratio, q, (a[0] * ratio, a[1]), (b[0] * ratio, b[1]))[0] for a, b in lines], axis=0)
    edge = (0.155 if forked else 0.24) + 0.10 * (noise(p * 14, q * 7, seed) - 0.5)
    edge *= (0.30 + 0.70 * step(1.0, 0.74, p)) * (0.45 + 0.55 * step(0, 0.16, p))      # it ends in ragged points
    inside = (away < edge) & (p > 0) & (p < 1) & (q > 0) & (q < 1)
    colour = ramp(noise(p * 9, q * 5, seed + 1), [0.2, 0.5, 0.8], [(58, 20, 26), (80, 27, 30), (104, 40, 36)])
    colour = mix(colour, (142, 74, 54), 0.5 * step(0.045, 0.015, away))
    canvas.put(inside, mix(colour, (40, 12, 20), 0.45 * step(0.05, 0.01, edge - away)))


def paint_finds(canvas):
    xs, ys = canvas.xs, canvas.ys
    x, z = xs + 0.5 - STONE_AT[0], ys + 0.5 - STONE_AT[1]
    colour = ramp(noise(xs / 3, ys / 3, 41) + 0.25 * (cell_random(xs, ys, 42) - 0.5), [0.2, 0.5, 0.8], [(84, 82, 84), (112, 108, 106), (142, 136, 130)])
    canvas.put(np.hypot(x, z) < 14.5, mix(colour, (178, 170, 158), 0.7 * (np.abs(x * 0.5 + z - 1) < 0.9)))
    x, z = xs + 0.5 - LIMPET_AT[0] - 2.9, ys + 0.5 - LIMPET_AT[1]
    r = np.hypot(x, z)
    colour = ramp(np.sin(r * 1.55 + noise(xs / 3, ys / 3, 43)) * 0.5 + 0.5, [0, 1], [(178, 158, 138), (222, 208, 186)])
    colour = mix(colour, (138, 104, 90), 0.35 * (np.cos(np.arctan2(z, x) * 9) > 0.4) * step(2, 6, r))
    canvas.put(np.hypot(x + 2.9, z) < 14.8, mix(colour, (244, 238, 224), step(3.2, 1.5, r)))


def paint(model):
    canvas, faces = Canvas(), model.faces()
    paint_shell(canvas, faces, "above", ABOVE)
    paint_shell(canvas, faces, "below", BELOW)
    colour, alpha = paintkit.bleed(canvas.colour, canvas.alpha, 2)
    canvas.colour, canvas.alpha = colour, alpha
    paint_spines(canvas)
    paint_cards(canvas, TUFT, TUFTS_AT, TUFT_KINDS, 5, 1.75, 0.82, 31, FINE)
    paint_cards(canvas, FAN, FANS_AT, FAN_KINDS, 4, 1.7, 0.90, 33)
    paint_leaf(canvas, BLADE, BLADE_AT, 51, True)
    paint_leaf(canvas, SCRAP, SCRAP_AT, 61, False)
    paint_finds(canvas)
    colour, _ = paintkit.bleed(canvas.colour, canvas.alpha, 2)
    return colour, canvas.alpha


def layout_picture(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    colour = np.zeros((HEIGHT, WIDTH, 3))
    colour[count == 1], colour[count > 1] = (90, 170, 120), (230, 40, 40)
    return colour, count > 0


# ---------------------------------------------------------------------------------------------
# Animation

def turned(vector):
    """A turn about `vector`, as many degrees as it is long, in the angles of an animation file."""
    angle = np.linalg.norm(vector)
    if angle < 1e-9:
        return 0, 0, 0
    axis, a = np.asarray(vector) / angle, np.radians(angle)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    m = np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k
    return -np.degrees(np.arctan2(m[2, 1], m[2, 2])), np.degrees(np.arcsin(m[2, 0])), np.degrees(np.arctan2(m[1, 0], m[0, 0]))


def animations():
    """It creeps too slowly to be seen. Its spines never keep quite still: a slow wave runs round it, and their ends draw small ellipses."""
    clip = animkit.Clip(8.0, 32)

    def lean(p, i, raised, swing, lag):
        ahead = direction(36 + 72 * i, 0 if not raised else 50)
        across, up = frame(ahead)
        return across * swing * sine(p, 1, 72 * i + lag) + up * 0.7 * swing * sine(p, 1, 144 * i + lag + 90)

    for i in range(5):
        clip.rotate(f"side_{i + 1}", lambda p, i=i: turned(lean(p, i, False, 4.0, 60)))
        clip.rotate(f"top_{i + 1}", lambda p, i=i: turned(lean(p, i, True, 5.0, 0)))
    clip.rotate("cover", lambda p: turned(np.array([2.0 * sine(p, 1, 40), 1.5 * sine(p, 1, 0), 2.0 * sine(p, 1, 130)])))
    return {"idle": clip}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    urchin = build()
    points = np.array([p for face in urchin.faces() for p in face.points])
    print(f"{len(urchin.faces())} faces, {urchin.far_faces()} from afar; from {points.min(axis=0).round(3)} to {points.max(axis=0).round(3)}")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", urchin.json(bounds=(0.2, 0.1, 0.02)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(urchin) if args.layout else paint(urchin)))
    clash = int((paintkit.coverage(urchin.faces(), WIDTH, HEIGHT) > 1).sum())
    if clash:
        print(f"{clash} texels are claimed twice")
