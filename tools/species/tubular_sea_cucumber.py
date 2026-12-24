"""Tubular sea cucumber (Holothuria tubulosa): model, texture and animation.

    python tools/species/tubular_sea_cucumber.py            writes the three asset files
    python tools/species/tubular_sea_cucumber.py --layout   writes a texture that shows the layout instead

An adult 24 cm long, 16 units to the block, so 3.84 units without the tentacles. It lies on the ground, y = 0, its
middle at x = 0, z = 0 and its mouth towards -Z.

The body is a tube of eight sides over a gently bent line, flat below, its rings uneven as in anything soft. Four
stiff pieces move against each other; the outer ones end a little narrower inside `body` and `hind`, so that no gap
opens, and the joints lie in creases. The warts are cones standing on that skin. The texture has the back unrolled
to both lower edges, the sole below it, and beside them a few cones and one tentacle that all of them share.
"""
import argparse

import numpy as np

import animkit
import paintkit
from animkit import sine
from meshkit import ASSETS, Mesh, Model, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "tubular_sea_cucumber"
WIDTH, HEIGHT = 256, 128
LENGTH = 3.84
DENSITY = 49                # texels to the unit

#            z, half width, height, lowest point, how far the top leans ahead of the bottom
STATIONS = [(-1.80, 0.150, 0.235, 0.085, 0.150),
            (-1.755, 0.243, 0.395, 0.020, 0.210),
            (-1.60, 0.302, 0.505, 0.000, 0.150),
            (-1.33, 0.326, 0.552, 0.000, 0.050),
            (-1.00, 0.312, 0.520, 0.000, 0.000),
            (-0.72, 0.352, 0.590, 0.000, 0.020),
            (-0.40, 0.343, 0.560, 0.000, -0.020),
            (-0.10, 0.345, 0.555, 0.000, 0.000),
            (0.17, 0.386, 0.632, 0.000, 0.020),
            (0.50, 0.392, 0.622, 0.000, -0.015),
            (0.80, 0.369, 0.590, 0.000, 0.000),
            (1.05, 0.384, 0.602, 0.000, -0.020),
            (1.35, 0.356, 0.556, 0.000, -0.030),
            (1.63, 0.300, 0.470, 0.008, -0.060),
            (1.81, 0.218, 0.345, 0.038, -0.060),
            (1.89, 0.120, 0.195, 0.100, -0.020)]
#         the bone's parent, first and last ring; which end lies hidden in the neighbour
PIECES = {"front": ("body", 0, 4, "last"), "body": ("root", 4, 7, None), "hind": ("body", 7, 10, "first"), "tail": ("hind", 10, 15, "first")}
SLEEVE, NARROWER = 0.060, 0.972

# Corners of a cross-section from the lower left edge over the back to the lower right one: shares of the half width and height
SECTION = np.array([(-0.76, 0), (-1, 0.25), (-0.87, 0.70), (-0.36, 1), (0.36, 1), (0.87, 0.70), (1, 0.25), (0.76, 0)])
BACK_ROW, SOLE_ROW, LEFT = 46.5, 111.0, 4.0   # where the middle of the back, that of the sole and the mouth end lie on the texture
FAR_RINGS = {"front": (0, 1, 4), "body": (4, 5, 7), "hind": (7, 9, 10), "tail": (10, 12, 14, 15)}
FAR_CORNERS = (0, 1, 3, 4, 6, 7)

#        ring (with fraction), corner (with fraction), height, radius: the large ones, mostly in rows along flanks and shoulders
WARTS = [(1.60, 1.35, .100, .066), (2.65, 1.10, .115, .074), (3.55, 1.45, .095, .066), (5.00, 1.05, .115, .074), (6.35, 1.40, .100, .068),
         (7.80, 1.10, .118, .076), (9.20, 1.45, .100, .072), (10.55, 1.05, .120, .078), (11.80, 1.35, .110, .074), (13.20, 1.20, .150, .076),
         (2.05, 5.60, .115, .072), (3.25, 5.90, .100, .068), (4.55, 5.55, .105, .070), (5.60, 5.95, .115, .074), (7.10, 5.60, .100, .070),
         (8.40, 5.95, .120, .078), (9.75, 5.55, .105, .072), (11.15, 5.90, .120, .078), (12.40, 5.55, .110, .072), (13.55, 5.80, .145, .072),
         (1.30, 2.60, .105, .066), (3.05, 2.45, .095, .068), (5.65, 2.60, .105, .072), (8.60, 2.50, .100, .074), (11.25, 2.65, .110, .074), (12.80, 2.45, .138, .074),
         (2.45, 4.25, .105, .068), (4.70, 4.50, .095, .068), (7.45, 4.30, .105, .074), (10.20, 4.55, .105, .074), (12.10, 4.25, .115, .074), (13.60, 3.50, .150, .074)]
FAR_WARTS = (1, 5, 9, 13, 17, 31)
CONES = 6                   # different pictures of a wart
CONE_AT, CONE_ROW, CONE_WIDE, CONE_HIGH = (214, 2), 11, 28, 8
STALK_AT, SHIELD_AT = (214, 70), (214, 82)

TENTACLES = [(-108, 0.88), (-78, 0.98), (-49, 1.06), (-17, 0.94), (14, 1.07), (45, 0.96), (77, 1.04), (109, 0.90)]  # heading, size
GROUPS = 3                  # bones that carry them; each moves every third one


def heading(degrees):
    """0 is ahead (-Z), 90 the animal's right (+X)."""
    return np.array([np.sin(np.radians(degrees)), 0, -np.cos(np.radians(degrees))])


def course(z):
    """The bent middle line, seen from above."""
    return 0.115 * np.sin(1.95 * z + 0.45) - 0.010


class Body:
    def __init__(self):
        table = np.array(STATIONS)
        self.table = table
        self.rings = np.stack([self.ring(i) for i in range(len(table))])
        low, high = self.rings[..., 2].min(), self.rings[..., 2].max()
        self.rings[..., 2] = (self.rings[..., 2] - low) / (high - low) * LENGTH - LENGTH / 2
        self.middles = self.rings.mean(axis=1)
        strides = np.linalg.norm(np.diff(self.rings, axis=0), axis=2).mean(axis=1)
        self.u = LEFT + np.concatenate([[0], np.cumsum(strides)]) * DENSITY
        self.across = [self.unroll(ring) for ring in self.rings]

    def ring(self, i):
        z, wide, high, lowest, lean = self.table[i]
        slope = (course(z + 0.01) - course(z - 0.01)) / 0.02
        ahead = -np.array([slope, 0, 1]) / np.hypot(slope, 1)
        right = np.array([-ahead[2], 0, ahead[0]])
        corners = []
        for k, (a, b) in enumerate(SECTION):
            uneven = 1 + 0.055 * (cell_random(i, k, 5) - 0.5)       # soft: no two corners bulge alike
            tall = 1 + 0.050 * (cell_random(i, k, 6) - 0.5)
            slide = 0.05 * (cell_random(i, k, 7) - 0.5) * (1 < i < len(STATIONS) - 2) * (b > 0)
            corners.append(np.array([course(z), lowest, z]) + a * wide * uneven * right + (0, b * high * tall, 0) + (lean * (b - 0.5) + slide) * ahead)
        return np.array(corners)

    @staticmethod
    def unroll(ring):
        """Texels from the middle of the back to each corner."""
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))])
        return (arc - (arc[3] + arc[4]) / 2) * DENSITY

    def uv(self, i, k, shift=0.0):
        return self.u[i] + shift * DENSITY, BACK_ROW + self.across[i][k]

    def sole_uv(self, i, k, shift=0.0):
        half = np.linalg.norm(self.rings[i][7] - self.rings[i][0]) / 2 * DENSITY
        return self.u[i] + shift * DENSITY, SOLE_ROW + (half if k == 7 else -half)

    def attrs(self, i, k):
        return self.u[i], (self.across[i][k]) / self.across[i][7], SECTION[k][1]

    def sleeve(self, i, onward):
        """Ring i moved on by SLEEVE into the neighbour and made narrower, so that the joint may bend."""
        step_on = self.middles[i + onward] - self.middles[i]
        step_on = step_on / np.linalg.norm(step_on) * SLEEVE * (1, 0, 1)
        middle = self.middles[i]
        return middle + (self.rings[i] - middle) * NARROWER + step_on

    def add_piece(self, mesh, name, kept=None, corners=range(8), far=False):
        _, first, last, hidden = PIECES[name]
        kept = list(range(first, last + 1)) if kept is None else list(kept)
        points = {i: self.rings[i] for i in kept}
        shift = dict.fromkeys(kept, 0.0)
        if hidden == "first":
            points[first], shift[first] = self.sleeve(first, -1), -SLEEVE
        elif hidden == "last":
            points[last], shift[last] = self.sleeve(last, 1), SLEEVE
        corners = list(corners)
        for i, j in zip(kept, kept[1:]):
            inside = (self.middles[i] + self.middles[j]) / 2
            for k, m in zip(corners, corners[1:]):
                ends = ((i, k), (j, k), (j, m), (i, m))
                mesh.add([points[a][b] for a, b in ends], [self.uv(a, b, shift[a]) for a, b in ends], inside=inside, island="back",
                         attrs=[self.attrs(a, b) for a, b in ends], mirrored=far)
            ends = ((i, 0), (j, 0), (j, 7), (i, 7))
            mesh.add([points[a][b] for a, b in ends], [self.sole_uv(a, b, shift[a]) for a, b in ends], inside=inside, island="sole",
                     attrs=[(self.u[a], -1 if b == 0 else 1) for a, b in ends], mirrored=far)

    def cap_uv(self, i, k):
        """The ends seen from ahead and from behind."""
        x, y, _ = self.rings[i][k] - self.middles[i]
        at = (245, 106) if i == 0 else (224, 106)
        return at[0] + x * DENSITY, at[1] - y * DENSITY

    def add_cap(self, mesh, i, far=False):
        outward = self.middles[i] - self.middles[1 if i == 0 else i - 1]
        for ks in ((0, 1, 6, 7), (1, 3, 4, 6)) if far else ((0, 1, 6, 7), (1, 2, 5, 6), (2, 3, 4, 5)):
            mesh.add([self.rings[i][k] for k in ks], [self.cap_uv(i, k) for k in ks], outward=outward, island="mouth" if i == 0 else "vent",
                     attrs=[tuple(self.rings[i][k] - self.middles[i]) for k in ks], mirrored=far)

    def surface(self, i, k):
        """Place, outward direction, the direction along the body and place on the texture of a point of the skin."""
        a, b = int(i), int(k)
        s, t = i - a, k - b
        quad = self.rings[a][b], self.rings[a + 1][b], self.rings[a + 1][b + 1], self.rings[a][b + 1]
        weights = (1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t
        flat = [self.uv(*c) for c in ((a, b), (a + 1, b), (a + 1, b + 1), (a, b + 1))]
        along = (quad[1] - quad[0]) * (1 - t) + (quad[2] - quad[3]) * t
        over = (quad[3] - quad[0]) * (1 - s) + (quad[2] - quad[1]) * s
        normal = np.cross(along, over)
        normal /= np.linalg.norm(normal)
        point = sum(w * p for w, p in zip(weights, quad))
        middle = self.middles[a] * (1 - s) + self.middles[a + 1] * s
        if normal @ (point - middle) < 0:
            normal = -normal
        return point, normal, along / np.linalg.norm(along), sum(w * np.array(f) for w, f in zip(weights, flat))


def add_wart(mesh, body, number, far=False):
    """A cone of four sides, of three if it is small or far away, leaning a little towards the nearer end of the body."""
    i, k, high, radius = WARTS[number]
    point, normal, along, _ = body.surface(i, k)
    sides = 3 if far or high < 0.116 else 4
    high *= 0.88 if sides == 3 and not far else 1.0
    lean = 0.75 * np.clip((i - 7) / 7, -1, 1) ** 3
    axis = normal + lean * along + 0.22 * (cell_random(number, 1, 31) - 0.5) * along + (0, 0.12, 0)
    axis /= np.linalg.norm(axis)
    across = np.cross(normal, along)
    grown = 1.15 if far else 1.0
    turn = 2 * np.pi * cell_random(number, 2, 31)
    ring = [point - 0.022 * normal + grown * radius * (np.cos(a) * along * 1.12 + np.sin(a) * across) for a in turn + 2 * np.pi * np.arange(sides) / sides]
    tip = point + high * grown * axis
    column, row = CONE_AT[0], CONE_AT[1] + number % CONES * CONE_ROW
    wide = CONE_WIDE / 4
    for s in range(sides):
        a, b = ring[s], ring[(s + 1) % sides]
        left = column + s * wide
        mesh.add([tip, a, b], [(left + wide / 2, row), (left + 0.1, row + CONE_HIGH), (left + wide - 0.1, row + CONE_HIGH)], inside=point - 0.05 * normal,
                 island="cones", attrs=[(0, s), (1, s), (1, s)], mirrored=far)


def piece_of(ring):
    return next(name for name, (_, first, last, _) in PIECES.items() if ring < last or name == "tail")


class Mouth:
    """The ring of tentacles round the mouth, which bends down to the ground."""

    def __init__(self, body):
        self.centre = body.middles[0] + (0, -0.030, 0.035)

    def add(self, mesh, number):
        way, size = TENTACLES[number]
        ahead = heading(way)
        side = np.array([-ahead[2], 0, ahead[0]])
        base = self.centre + 0.070 * ahead
        knee = self.centre + 0.215 * size * ahead
        knee[1] = 0.062
        # the stalk: three sides, wider towards the shield
        corners = [(0.0, 1.0), (-0.9, -0.6), (0.9, -0.6)]
        rings = [[at + radius * (a * side + b * np.array([0, 1, 0]) + 0.5 * b * ahead) for a, b in corners] for at, radius in ((base, 0.018), (knee, 0.030))]
        u, v = STALK_AT
        for s in range(3):
            a, b = s, (s + 1) % 3
            mesh.add([rings[0][a], rings[1][a], rings[1][b], rings[0][b]], [(u, v + 3 * s), (u + 9, v + 3 * s), (u + 9, v + 3 * s + 3), (u, v + 3 * s + 3)],
                     inside=(base + knee) / 2, island="stalk", attrs=[(0, s), (1, s), (1, s), (0, s)], mirrored=number > 0)
        # the shield at its end, folded over the middle so that it has a form from every side
        long, wide = 0.150 * size, 0.078 * size
        back, front = knee - 0.045 * ahead + (0, 0.030, 0), knee + (long - 0.045) * ahead
        front[1] = 0.022
        u, v = SHIELD_AT
        u += 13 * (number % 2)
        for turn in (-1, 1):
            low_back, low_front = back + turn * wide * side, front + turn * wide * side - 0.02 * ahead
            low_back[1], low_front[1] = 0.034, 0.003
            middle = v + 6
            mesh.add([back, front, low_front, low_back], [(u, middle), (u + 10, middle), (u + 10, middle + turn * 6), (u, middle + turn * 6)],
                     outward=(0, 1, 0), island="shield", attrs=[(0, 0), (1, 0), (1, turn), (0, turn)], mirrored=number > 1)

    def add_far(self, mesh):
        """From afar the shields run together in one narrow bow round the mouth."""
        ways = [(heading(way), 1.03) for way in (-112, -40, 40, 112)]
        u, v = SHIELD_AT
        inner, outer = ([self.centre * (1, 0, 1) + radius * size * way + (0, height, 0) for way, size in ways] for radius, height in ((0.20, 0.075), (0.325, 0.006)))
        for i in range(3):
            mesh.add([inner[i], outer[i], outer[i + 1], inner[i + 1]], [(u + 3, v + 4), (u + 8, v + 4), (u + 8, v + 8), (u + 3, v + 8)],
                     outward=(0, 1, 0), island="shield", mirrored=True)


def build():
    body = Body()
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    for name in ("body", "front", "hind", "tail"):
        parent, first, last, hidden = PIECES[name]
        joint = {"first": first, "last": last}.get(hidden)
        pivot = (0, 0, 0) if joint is None else body.middles[joint] * (1, 0, 1)   # on the ground, so that the belly stays there
        body.add_piece(model.bone(name, parent, pivot), name)
        model.far[name] = Mesh()
        body.add_piece(model.far[name], name, FAR_RINGS[name], FAR_CORNERS, far=True)
    for which, end in (("front", 0), ("tail", len(STATIONS) - 1)):
        body.add_cap(model.mesh(which), end)
        body.add_cap(model.far[which], end, far=True)
    for number, wart in enumerate(WARTS):
        add_wart(model.mesh(piece_of(wart[0])), body, number)
        if number in FAR_WARTS:
            add_wart(model.far[piece_of(wart[0])], body, number, far=True)
    mouth = Mouth(body)
    for group in range(GROUPS):
        name = f"tentacles_{group + 1}"
        mesh = model.bone(name, "front", mouth.centre)
        model.far[name] = Mesh()
        for number in range(group, len(TENTACLES), GROUPS):
            mouth.add(mesh, number)
        if group == 1:
            mouth.add_far(model.far[name])
    return model, body


# ---------------------------------------------------------------------------------------------
# Texture

SKIN = [(66, 38, 42), (88, 50, 48), (112, 64, 54), (138, 82, 62)]   # brown-violet to red-brown
WART, TIP = (54, 30, 36), (170, 118, 88)
FILM, SAND = (134, 122, 112), (188, 172, 142)
SOLE, FOOT = (164, 106, 82), (214, 172, 138)


def spread(seed, distance, chosen):
    """Places that lie as evenly as seeds, never in rows: of many random ones each that is far enough from all others."""
    taken, places = ~chosen, []
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    for at in np.argsort(cell_random(xs, ys, seed).ravel(), kind="stable"):
        y, x = divmod(int(at), WIDTH)
        if not taken[y, x]:
            taken |= np.hypot(xs - x, ys - y) < distance * (0.8 + 0.5 * cell_random(x, y, seed + 1))
            places.append((x, y))
    return places


def paint_back(mask, attrs, body):
    u, q, b = np.moveaxis(attrs, -1, 0)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    low = step(0.55, 1.0, np.abs(q))
    # red-brown towards the ground, darker over the back, in large soft clouds
    tone = 0.34 + 0.40 * low + 0.42 * (noise(xs / 15, ys / 11, 3) - 0.5) + 0.20 * (noise(xs / 5, ys / 4, 4) - 0.5) + 0.05 * (cell_random(xs, ys, 5) - 0.5)
    # wrinkles run across the body, wander a little and end somewhere
    wander = xs + 5.0 * (noise(xs / 30, ys / 13, 11) - 0.5) + 1.2 * np.sin(ys / 9.0)
    fold = noise(wander / 2.7, ys / 19, 12)
    tone = tone - 0.34 * step(0.55, 0.80, fold) + 0.15 * step(0.42, 0.15, fold)
    colour = ramp(tone, [0.0, 0.33, 0.66, 1.0], SKIN)
    # a thin grey film lies on what faces up, thinner in the wrinkles; a few grains of sand stick in it
    silt = step(0.68, 0.30, np.abs(q)) * step(0.25, 0.80, 0.55 * noise(xs / 14 + 7, ys / 10, 21) + 0.45 * noise(xs / 4.5, ys / 3.5, 22))
    colour = mix(colour, FILM, (0.50 - 0.25 * step(0.5, 0.8, fold)) * silt)
    grains = cell_random(xs, ys, 23)
    colour = mix(colour, SAND, 0.30 * (grains > 0.988 - 0.045 * silt) * step(0.90, 0.6, np.abs(q)))
    # dark courts round the modelled warts, small painted ones between them
    large = [body.surface(i, k)[3] for i, k, _, _ in WARTS]
    court = np.min([np.hypot((xs + 0.5 - x), (ys + 0.5 - y)) for x, y in large], axis=0)
    colour = mix(colour, WART, 0.70 * step(6.0, 3.4, court))
    for n, (x, y) in enumerate(spread(41, 7.0, mask & (court > 7.0) & (np.abs(q) < 0.88))):
        size = 1.5 + 0.9 * cell_random(n, 0, 44)
        colour = mix(colour, WART, 0.60 * step(size + 0.6, size - 0.6, np.hypot((xs - x - 0.4) * 0.9, ys - y - 0.3)))
        colour = mix(colour, TIP, 0.38 * ((xs == x) & (ys == y)))
    colour = mix(colour, (150, 94, 72), 0.40 * step(0.84, 0.92, np.abs(q)))
    # the outermost feet show as a pale fringe along the lower edge
    edge = (1 - np.abs(q)) * 45
    foot = cell_random(xs // 2, q > 0, 43)
    colour = mix(colour, FOOT, 0.72 * (edge < 1.2 + 1.8 * foot) * (xs % 2 == 0) * (edge >= 0))
    ends = step(LEFT + 9, LEFT, u) + step(body.u[-1] - 9, body.u[-1], u)
    return mix(colour, WART, 0.35 * ends)


def paint_sole(attrs, body):
    u, q = np.moveaxis(attrs, -1, 0)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = np.full((HEIGHT, WIDTH, 3), SOLE, float) * (1 + 0.16 * (noise(xs / 8, ys / 6, 51) - 0.5) + 0.05 * (cell_random(xs, ys, 52) - 0.5))[..., None]
    fold = noise((xs + np.sin(ys / 5)) / 2.8, ys / 14, 53)
    colour = mix(colour, (126, 74, 62), 0.35 * step(0.6, 0.85, fold))
    # three broad bands of feet with bare skin between them
    band = np.maximum.reduce([step(0.20, 0.14, np.abs(q)), step(0.42, 0.50, np.abs(q)) * step(1.0, 0.94, np.abs(q))])
    foot = ((xs + 2 * ys + (cell_random(xs // 4, ys, 55) * 2.2).astype(int)) % 4 == 0) & (cell_random(xs, ys, 54) < 0.85)
    colour = mix(colour, FOOT, 0.80 * foot * band)
    colour = mix(colour, (132, 80, 66), 0.45 * (np.roll(foot, 1, axis=0) & ~foot) * band)
    return mix(colour, (120, 70, 58), 0.6 * step(LEFT + 12, LEFT, u) + 0.6 * step(body.u[-1] - 12, body.u[-1], u))


def paint_cones(attrs):
    down, side = np.moveaxis(attrs, -1, 0)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(down, [0.0, 0.22, 0.50, 1.0], [(176, 128, 98), (142, 94, 76), (88, 50, 48), WART])
    return colour * (1 + 0.16 * (cell_random(xs, ys, 61) - 0.5))[..., None]


def paint_end(attrs, mouth):
    x, y, _ = np.moveaxis(attrs, -1, 0)
    away = np.hypot(x, y)
    if mouth:
        return mix(np.full((HEIGHT, WIDTH, 3), (116, 70, 60.0)), (40, 22, 26), step(0.085, 0.05, away))
    return mix(np.full((HEIGHT, WIDTH, 3), (78, 44, 44.0)), (30, 16, 22), step(0.05, 0.03, away))


STALK, TUFT, TUFT_DARK = (132, 88, 68), (188, 148, 112), (112, 72, 58)


def paint_shield(colour, alpha):
    """Two shields, each a tuft of lobes; between them the outline is notched."""
    for number in (0, 1):
        u, v = SHIELD_AT[0] + 13 * number, SHIELD_AT[1]
        for y in range(-1, 13):
            for x in range(-1, 11):
                px, py = (x + 0.5) / 10, (y + 0.5 - 6) / 6
                dx, dy = (px - 0.44) / 0.56, py
                angle, away = np.arctan2(dy, dx), np.hypot(dx, dy)
                lobe = 0.5 + 0.5 * np.cos(angle * 7 + number * 2.2)
                inside = away < 0.76 + 0.26 * lobe
                shade = 0.55 * lobe * step(0.25, 0.8, away) + 0.45 * step(0.2, 0.95, away)
                tone = mix(np.array(TUFT_DARK, float), np.array(TUFT, float), shade)
                colour[v + y, u + x] = tone * (1 + 0.10 * (cell_random(u + x, v + y, 71) - 0.5))
                alpha[v + y, u + x] = inside


def paint(model, body):
    faces = model.faces()
    colour, painted = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    painters = {"back": None, "sole": lambda a: paint_sole(a, body), "cones": paint_cones, "mouth": lambda a: paint_end(a, True), "vent": lambda a: paint_end(a, False),
                "stalk": lambda a: ramp(a[..., 0], [0, 1], [(92, 54, 50), STALK])}
    for island, painter in painters.items():
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = (paint_back(mask, attrs, body) if island == "back" else painter(attrs))[mask]
        painted |= mask
    colour, painted = paintkit.bleed(colour, painted, 2)
    paint_shield(colour, painted)
    return colour, painted


def layout_picture(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    colour = np.zeros((HEIGHT, WIDTH, 3))
    colour[count == 1], colour[count > 1] = (90, 170, 120), (230, 40, 40)
    return colour, count > 0


# ---------------------------------------------------------------------------------------------
# Animation

def animations():
    """A slow wave of contraction runs from the tail to the mouth: where it passes, the body is shorter and thicker.
    Its bends deepen and ease a little, and the tentacles dab at the ground in turn."""
    clip = animkit.Clip(10.0, 60)
    lag = {"tail": 0, "hind": 45, "body": 90, "front": 135}

    def thick(name, p):
        return 1 + 0.022 * sine(p, 1, lag[name])

    def swell(name, parent=None):
        """A bone inherits the size of its parent, which has to be taken out again."""
        def scale(p):
            t, o = thick(name, p), thick(parent, p) if parent else 1.0
            return t / o, t / o, (o / t) ** 1.5
        return scale
    clip.track("body", "scale", swell("body"))
    for name, parent in (("front", "body"), ("hind", "body"), ("tail", "hind")):
        clip.track(name, "scale", swell(name, parent))
    clip.rotate("body", lambda p: (0, 1.0 * sine(p, 1, 60), 0))
    clip.rotate("front", lambda p: (0, 3.6 * sine(p, 1, 150) + 1.0 * sine(p, 2, 40), 0))
    clip.rotate("hind", lambda p: (0, 2.4 * sine(p, 1, 20), 0))
    clip.rotate("tail", lambda p: (0, 3.2 * sine(p, 1, -40), 0))
    for group in range(GROUPS):
        def dab(p, g=group):
            """Lifted, then put down again, and at rest on the ground for a while."""
            return max(0.0, sine(p, 2, 360 * g / GROUPS)) ** 1.5
        name = f"tentacles_{group + 1}"
        clip.track(name, "position", lambda p, d=dab: (0, 0.055 * d(p), -0.015 * d(p)))
        clip.rotate(name, lambda p, d=dab, g=group: (-4 * d(p), 5 * sine(p, 2, 360 * g / GROUPS + 60), 0))
    return {"idle": clip}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    cucumber, shape = build()
    print(f"{len(cucumber.faces())} faces, {cucumber.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", cucumber.json(bounds=(0.5, 0.2, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(cucumber) if args.layout else paint(cucumber, shape)))
    clash = int((paintkit.coverage(cucumber.faces(), WIDTH, HEIGHT) > 1).sum())
    if clash:
        print(f"{clash} texels are claimed twice")
