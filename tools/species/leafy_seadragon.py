"""Leafy seadragon (Phycodurus eques): model, texture and animations.

    python tools/species/leafy_seadragon.py            writes the three asset files

An adult of 28 cm at real size from the mouth to the hindmost bend of the tail: 16 units to the block, so 4.48 units. The
leaves reach further back than that.

Everything is authored in the picture coordinates of a side view. Head and trunk are given by the lines across the body
where its bony rings are, the tail is a tube along a line given by its heading. The leaves are sheets along bent stalks,
cut out by the texture; each group of them has a bone of its own, so that they sway one after the other.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Mesh, Model, write_json
from paintkit import FinMap, mix, noise, ramp, step
from raster import fan, triangle

NAME = "leafy_seadragon"
WIDTH, HEIGHT = 512, 256
LENGTH = 4.48
TEXELS = 0.82        # to a picture point, on body, leaves and fins alike


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def about(axis, degrees):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(np.radians(degrees)) * cross + (1 - np.cos(np.radians(degrees))) * cross @ cross


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


# ---------------------------------------------------------------------------------------------
# Head and trunk in picture points: lines across the body, from the back to the belly, and half widths.
# The snout points down, so that its upper side is the one in front.

HEAD = [((99, 423), (108, 438), 6.5),
        ((108, 413), (137, 434), 9.5),
        ((119, 403), (143, 418), 8.0),
        ((138, 374), (161, 384), 8.5),
        ((149, 347), (172, 357), 10.5),
        ((150, 316), (187, 342), 17.0),
        ((156, 288), (204, 328), 20.0),
        ((165, 256), (216, 315), 21.0),
        ((194, 266), (224, 309), 21.5),
        ((210, 269), (222, 304), 15.0)]
HEAD_EDGES = ((0.0, 0.0), (0.60, 0.16), (1.0, 0.52), (0.72, 0.87), (0.0, 1.0))  # share of the half width, share of the way down
CROWN = {6: 0.42, 7: 0.30}  # these rings are narrow above: the skull rises to a pointed crown

TRUNK = [((200, 268), (214, 303), 13.0),  # hidden in the head
         ((219, 257), (230, 307), 16.5),
         ((247, 250), (237, 313), 17.0),
         ((265, 270), (243, 323), 17.0),
         ((275, 291), (252, 339), 19.0),
         ((292, 304), (270, 355), 21.5),
         ((313, 305), (300, 352), 21.5),
         ((330, 296), (328, 350), 23.0),
         ((346, 274), (354, 360), 26.0),
         ((366, 254), (380, 364), 28.0),
         ((390, 249), (402, 350), 27.0),
         ((418, 260), (424, 321), 23.0),
         ((444, 268), (446, 312), 20.5),
         ((464, 265), (466, 313), 20.5),
         ((484, 258), (488, 302), 19.0),
         ((504, 258), (502, 297), 16.0)]
TRUNK_EDGES = ((0.0, 0.0), (0.46, 0.08), (0.90, 0.33), (1.0, 0.60), (0.70, 0.88), (0.0, 1.0))

# The tail: heading of its middle line in degrees below level, by distance from the trunk, and half height and width.
TAIL = 425.0
TAIL_START = (497, 277.5)
HEADING = ((0, 28, 65, 105, 145, 185, 225, 275, 325, 375, TAIL), (2, 14, 34, 34, 12, 4, 20, 40, 62, 88, 112))
HALF = ((0, 40, 80, 115, 150, 200, 250, 300, 345, 390, TAIL), (20.0, 16.5, 14, 11.5, 9.0, 8.4, 8.0, 7.4, 6.4, 4.6, 2.2), (17, 15.5, 13.5, 11.5, 9.5, 8.6, 7.9, 7.0, 5.8, 4.0, 1.6))
TAIL_EDGES = ((0.0, -1.0), (0.80, -0.86), (0.95, 0.62), (0.0, 1.0))  # share of the half width, share of the half height
JOINT = 158.0        # where the bone tail begins
REAR_AT = (0, 34, 72, 112, JOINT)
TAIL_AT = (JOINT, 205, 250, 292, 332, 368, 400, TAIL)

FINE = np.linspace(0, TAIL, 500)
COURSE = np.radians(np.interp(FINE, *HEADING))
LINE = np.array(TAIL_START) + np.stack([np.cumsum(np.cos(COURSE)), np.cumsum(np.sin(COURSE))], axis=1) * FINE[1]

FRONT, BACK = 99.0, (LINE[:, 0] + np.interp(FINE, *HALF[:2]) * np.sin(COURSE)).max()
SCALE = (BACK - FRONT) / LENGTH                      # picture points to the unit
DENSITY = TEXELS * SCALE                             # texels to the unit
GROUND = 564.0                                       # height of the lowest leaf in the picture


def place(px, py, x=0.0):
    """A point of the side view in space; `x` in picture points as well."""
    return np.array([x / SCALE, (GROUND - py) / SCALE, (px - (FRONT + BACK) / 2) / SCALE])


def tail_point(s, out=0.0, x=0.0):
    """A point of the side view beside the middle line of the tail, `out` towards the back."""
    a = np.interp(s, FINE, COURSE)
    return np.array([np.interp(s, FINE, LINE[:, 0]) + out * np.sin(a), np.interp(s, FINE, LINE[:, 1]) - out * np.cos(a), x])


class Atlas:
    """Gives every part its place, once the outlines of all are known. Parts are fitted together by their real shapes."""

    def __init__(self):
        self.shapes, self.places = {}, {}

    def ask(self, name, width, height, polygons=None):
        """`polygons`: the faces of the part in texels from its corner; without them it fills its whole box."""
        w, h = int(np.ceil(width)) + 5, int(np.ceil(height)) + 5
        mask = np.zeros((h, w), bool)
        for points in polygons or [[(0, 0), (width, 0), (width, height), (0, height)]]:
            for corners in fan(len(points)):
                hit = triangle(np.array([points[i] for i in corners], float) + 2, w, h)
                if hit is not None:
                    mask[hit[0], hit[1]] = True
        self.shapes[name] = paintkit.grow(mask, 2)

    def pack(self):
        """Each part goes into the first gap that takes it, large ones first; the order is shuffled a little until all fit."""
        size = (2 * HEIGHT, 2 * WIDTH)
        turned = {name: np.conj(np.fft.rfft2(mask, size)) for name, mask in self.shapes.items()}
        chance = np.random.default_rng(1)
        for attempt in range(1, 400):
            taken, self.places = np.zeros((HEIGHT, WIDTH), bool), {}
            rank = {name: (max(mask.shape) if attempt % 2 else mask.shape[0]) * chance.uniform(0.6, 1.4) for name, mask in self.shapes.items()}
            for name in sorted(rank, key=lambda name: -rank[name]):
                mask = self.shapes[name]
                h, w = mask.shape
                # how much of the part would lie on others, for all places at once
                touch = np.fft.irfft2(np.fft.rfft2(taken, size) * turned[name], size)[:HEIGHT - h + 1, :WIDTH - w + 1] > 0.5
                if touch.all():
                    break
                y, x = np.argwhere(~touch)[0] if attempt % 4 < 2 else np.argwhere(~touch.T)[0][::-1]
                self.places[name] = (int(x) + 2, int(y) + 2)
                taken[y:y + h, x:x + w] |= mask
            else:
                return
        raise AssertionError(f"the parts need {sum(mask.sum() for mask in self.shapes.values()) / taken.size:.0%} of the texture and do not fit")


ATLAS = Atlas()


class Skin:
    """Half rings in picture points (px, py, x), unrolled along the middle line and around the girth."""

    def __init__(self, name, rings, along, anchor):
        self.name, self.rings, self.along = name, np.asarray(rings, float), np.asarray(along, float)
        steps = np.linalg.norm(np.diff(self.rings, axis=1), axis=2)
        self.arc = np.concatenate([np.zeros((len(rings), 1)), np.cumsum(steps, axis=1)], axis=1)
        self.v = self.arc - self.arc[:, anchor:anchor + 1]
        self.v -= self.v.min()
        self.points = np.array([[place(*p) for p in ring] for ring in self.rings])
        flat = np.stack([np.broadcast_to((self.along - self.along.min())[:, None], self.v.shape), self.v], axis=2) * TEXELS
        ATLAS.ask(name, *flat.max(axis=(0, 1)), [[flat[i, k], flat[i + 1, k], flat[i + 1, k + 1], flat[i, k + 1]] for i in range(len(flat) - 1) for k in range(flat.shape[1] - 1)])

    def uv(self, i, k):
        x, y = ATLAS.places[self.name]
        return x + (self.along[i] - self.along.min()) * TEXELS, y + self.v[i, k] * TEXELS

    def add_to(self, mesh, segments, points=None, far=False):
        """`segments` are pairs of rings, `points` those of a ring that are used."""
        points = range(self.rings.shape[1]) if points is None else points
        for i, j in segments:
            inside = (self.points[i].mean(axis=0) + self.points[j].mean(axis=0)) / 2 * (0, 1, 1)
            for k, m in zip(points, points[1:]):
                ends = [(i, k), (j, k), (j, m), (i, m)]
                attrs = [(*self.rings[a, b], self.along[a], self.arc[a, b], self.arc[a, -1] - self.arc[a, b]) for a, b in ends]
                for side in (1, -1):
                    mesh.add([self.points[a, b] * (side, 1, 1) for a, b in ends], [self.uv(a, b) for a, b in ends], inside=inside,
                             island=self.name, attrs=attrs, mirrored=far or side < 0)


def across(lines, edges):
    rings = []
    for back, belly, width in lines:
        a, b = np.array(back, float), np.array(belly, float)
        rings.append([(*(a + t * (b - a)), x * width) for x, t in edges])
    return rings


def distance_along(rings):
    middle = np.asarray(rings)[:, :, :2].mean(axis=1)
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))])


def tail_rings(stations, sleeve=0.0):
    """With a sleeve, a narrower ring first, which stays hidden in the part before when the joint bends."""
    def ring(s, shrink=1.0, back=0.0):
        high, wide = np.interp(s, *HALF[:2]) * shrink, np.interp(s, HALF[0], HALF[2]) * shrink
        square = np.interp(s, (0, 40), (0.62, 1))  # the tail is square, but begins as round as the trunk ends
        return [tail_point(s, -t * high, x * wide * (square if t < 0 else 0.4 + 0.6 * square)) - (back * np.cos(np.interp(s, FINE, COURSE)), back * np.sin(np.interp(s, FINE, COURSE)), 0) for x, t in TAIL_EDGES]
    return [ring(stations[0], 0.66, sleeve), *[ring(s) for s in stations]]


# ---------------------------------------------------------------------------------------------
# Leaves. Each kind is drawn once, along its stalk (a) and to the side where its lobes grow (b), in picture points: strokes
# with a radius at every point, and dark blotches. First stands where the sheet is bent, and how far it reaches to both sides there.

LEAVES = {
    # on the nape and, larger, on the hump: a long stalk with hanging lobes, each ending in a finger
    "leaf_nape": (((0, -9, 14), (46, -8, 47), (100, -8, 58), (172, -11, 32)), [
        [(0, 0, 6.5), (30, 0, 4.2), (90, 1, 3.4), (134, 0, 4), (156, 1, 9), (163, 2, 7)],
        [(144, 3, 7), (150, 17, 8), (158, 27, 4)],
        [(30, 2, 4), (38, 14, 8), (44, 28, 11), (42, 37, 8)],
        [(74, 3, 7), (88, 16, 14), (92, 31, 14), (85, 45, 7), (82, 52, 4.4)]],
        [(40, 13, 5, 7), (87, 13, 7, 9), (92, 33, 5, 6), (148, 5, 7, 5)]),
    "leaf_hump": (((0, -11, 16), (50, -9, 77), (112, -8, 80), (196, -12, 42)), [
        [(0, 0, 8), (30, 0, 5.4), (90, 1, 4.4), (150, 0, 4.4), (176, 1, 10), (186, 2, 8)],
        [(164, 4, 8), (174, 20, 9), (185, 32, 4.4)],
        [(24, 3, 5), (36, 14, 10), (46, 30, 13), (46, 46, 10), (44, 58, 4.6), (45, 67, 5.6)],
        [(72, 3, 9), (86, 16, 16), (98, 34, 16), (98, 52, 11), (105, 65, 4.6), (111, 72, 5.6)],
        [(122, 2, 7), (136, 14, 13), (147, 28, 13), (147, 42, 7), (152, 51, 4.4)]],
        [(37, 13, 6, 8), (46, 38, 5, 7), (85, 13, 8, 10), (98, 42, 7, 9), (134, 11, 7, 8), (172, 4, 8, 6)]),
    # below: hangs from a thick stalk, two broad lobes and a broad end
    "leaf_belly": (((0, -10, 14), (54, -8, 65), (112, -8, 67), (172, -11, 26)), [
        [(0, 0, 7), (30, 0, 5.2), (80, 0, 5), (118, 1, 7), (146, 3, 11), (161, 4, 9)],
        [(28, 2, 5), (40, 14, 11), (50, 28, 12), (54, 41, 8), (57, 51, 4.6), (59, 57, 5)],
        [(62, 2, 9), (80, 15, 16), (94, 30, 16), (103, 44, 10), (108, 56, 5)],
        [(110, 5, 9), (127, 18, 12), (141, 29, 8), (149, 34, 4.4)]],
        [(40, 11, 6, 8), (78, 11, 8, 10), (97, 35, 7, 8), (146, 3, 9, 7)]),
    # on the tail: short stalk, long fingers side by side
    "leaf_tail": (((0, -15, 46), (68, -15, 46), (150, -15, 46)), [
        [(0, 0, 4.6), (28, 0, 3.6), (50, 0, 6), (76, -2, 12), (108, -4, 10), (134, -5, 6.5), (144, -5, 4.4)],
        [(44, 2, 6), (66, 12, 12), (94, 18, 10), (118, 21, 6.5), (134, 23, 4)],
        [(36, 2, 4), (52, 15, 9), (72, 28, 10), (92, 36, 6), (104, 38, 4)]],
        [(54, 4, 9, 7), (95, 2, 9, 7), (80, 28, 6, 5)]),
    # a tongue on the edge of the back before the hump
    "leaf_small": (((0, -9, 13), (46, -9, 13)), [[(0, 0, 7), (14, 0, 7), (30, 0, 6), (41, 1, 3.6)], [(12, 3, 5), (24, 8, 3.6)]], [(16, 1, 8, 5)]),
    # on the crown: forked twigs with small spoons at their ends
    "leaf_crown": (((0, -9, 9), (44, -35, 39), (98, -26, 36)), [
        [(0, 0, 3.4), (26, 1, 2.0), (56, 4, 1.5), (84, 2, 1.5), (92, 1, 3.4)],
        [(22, 1, 1.8), (42, -13, 1.5), (62, -20, 1.4), (76, -24, 3.6)], [(44, -14, 1.4), (50, -26, 1.4), (55, -30, 3)],
        [(30, 1, 1.7), (44, 16, 1.5), (64, 25, 1.4), (76, 31, 4)], [(46, 17, 1.4), (45, 28, 1.4), (44, 34, 3.6)],
        [(58, 4, 1.4), (68, 13, 1.4), (76, 15, 3.4)], [(62, 4, 1.4), (72, -7, 1.4), (80, -10, 3)]],
        []),
    # under the snout: a small forked leaf with round fingers
    "leaf_chin": (((0, -9, 9), (32, -24, 25), (74, -24, 26)), [
        [(0, 0, 2.4), (20, 0, 2.0), (44, 0, 2.2), (60, 1, 3.6), (68, 2, 4)],
        [(16, 0, 1.8), (28, -11, 2.4), (40, -16, 4.6)], [(28, -10, 1.8), (28, -18, 3.4)],
        [(24, 0, 1.8), (34, 11, 2.6), (44, 19, 4.6)], [(36, 12, 2), (52, 12, 4)],
        [(42, 0, 2), (52, -10, 2.4), (60, -15, 4.2)]],
        []),
}


def leaf(mesh, far, name, start, side, size, way, lobes=-1, near=None, deep=0.0):
    """`way`: for each piece of the sheet its angle above level and out from the plane of symmetry, and how far it is rolled
    about its stalk. The lobes grow downwards and back from a rising leaf, with `lobes` 1 upwards and back from a hanging one.
    `near`: which of the cuts are kept from afar; there the stalk begins `deep` inside the body, which has no knobs then."""
    cuts = LEAVES[name][0]
    points, tangents, broads = [np.asarray(start, float)], [], []
    for (a, *_), (b, *_), (rise, out, roll) in zip(cuts, cuts[1:], way):
        r, o, w = np.radians((rise, out, roll))
        points.append(points[-1] + size * (b - a) * np.array([np.cos(o) * np.cos(r), -np.cos(o) * np.sin(r), side * np.sin(o)]))
        tangent = np.array([side * np.sin(o), np.cos(o) * np.sin(r), np.cos(o) * np.cos(r)])
        fall = lobes * np.array([0, np.cos(r), -np.sin(r)])
        across = np.cross(fall, tangent)
        tangents.append(tangent)
        broads.append(np.cos(w) * fall + np.sin(w) * unit(across) * np.sign(across[0]) * side)
    ends = []
    for i, point in enumerate(points):
        along = unit(tangents[max(0, i - 1)] + tangents[min(i, len(way) - 1)])
        broad = broads[max(0, i - 1)] + broads[min(i, len(way) - 1)]
        ends.append((place(*point), unit(broad - along * np.dot(broad, along)) * size / SCALE))
    sunk = [(ends[0][0] - deep / SCALE * unit(tangents[0]), ends[0][1]), *ends[1:]]
    x, y = ATLAS.places[name]
    least = min(low for _, low, _ in cuts)
    fresh = name not in DRAWN
    DRAWN.add(name)
    for target, picks in ((mesh, range(len(cuts))), (far, near or (0, len(cuts) - 1)))[:1 if far is None else 2]:
        for i, j in zip(picks, picks[1:]):
            corners = [(i, cuts[i][1]), (j, cuts[j][1]), (j, cuts[j][2]), (i, cuts[i][2])]
            at = sunk if target is far else ends
            target.add([at[e][0] + b * at[e][1] for e, b in corners], [(x + cuts[e][0] * TEXELS, y + (b - least) * TEXELS) for e, b in corners],
                       outward=(0, 1, 0.01), island=name, attrs=[(cuts[e][0], b) for e, b in corners], mirrored=not fresh or target is far)


DRAWN = set()


def cone(mesh, foot, tip, long, wide, island="knob", sides=3, turn=90):
    """A pointed knob; places in picture points, `long` its radius along the body and `wide` across."""
    foot, tip = np.asarray(foot, float), np.asarray(tip, float)
    axis = unit(tip - foot)
    a = unit(np.array([1.0, 0, 0]) - axis * axis[0])
    b = np.cross(axis, a)
    ring = [foot + long * np.cos(t) * a + wide * np.sin(t) * b for t in np.radians(turn + np.arange(sides) * 360 / sides)]
    x, y = ATLAS.places[island]
    for i in range(sides):
        mesh.add([place(*ring[i]), place(*ring[(i + 1) % sides]), place(*tip)], [(x + 1, y + 20), (x + 15, y + 20), (x + 8, y + 1)], inside=place(*foot), island=island, mirrored=True)


# ---------------------------------------------------------------------------------------------
# Fins, eyes, and the rows of narrow spines.

DORSAL_FROM, DORSAL_TO = 8, 112  # stations of the tail
SPINES, THORNS = 42.0, 22.0      # length of the rows below the body and on the base of the tail


def dorsal_rays(count=27):
    share = np.linspace(0, 1, count)
    base = np.stack([share * (DORSAL_TO - DORSAL_FROM) / SCALE, np.zeros(count)], axis=1)
    lean = np.radians(np.interp(share, (0, 0.5, 1), (8, 20, 36)))
    long = np.interp(share, (0, 0.12, 0.5, 0.85, 1), (20, 32, 38, 30, 18)) / SCALE
    return np.stack([base, base + np.stack([np.sin(lean), np.cos(lean)], axis=1) * long[:, None]], axis=1)


def pectoral_rays(count=9):
    share = np.linspace(0, 1, count)
    base = np.stack([share * 14 / SCALE, np.zeros(count)], axis=1)
    lean = np.radians(np.interp(share, (0, 1), (-24, 30)))
    long = np.interp(share, (0, 0.5, 1), (17, 21, 16)) / SCALE
    return np.stack([base, base + np.stack([np.sin(lean), np.cos(lean)], axis=1) * long[:, None]], axis=1)


FINS = {"dorsal": Fin(dorsal_rays(), (0, 9, 18, 26), pad=0.012, embed=0.05), "pectoral": Fin(pectoral_rays(), (0, 4, 8), pad=0.01, embed=0.02)}


def top_of_tail(s, more=0.0):
    return tail_point(s, np.interp(s, *HALF[:2]) + more)


def fringe(mesh, name, skin, rings, point, side, out, long, up=False, far=False):
    """A sheet along one edge of a skin, on which a row of spines is drawn."""
    x, y = ATLAS.places[name]
    first = skin.along[RANGE[name][0]]
    def end(i, share):
        ring = skin.rings[i]
        way = unit(ring[-1, :2] - ring[0, :2]) * (-1 if up else 1)
        foot = ring[point] * (1, 1, side) - np.array([*way * 4, 0])
        reach = share * (long + 4)
        return place(*(foot + reach * np.array([*way * np.cos(np.radians(out)), side * np.sin(np.radians(out))]))), (x + (skin.along[i] - first) * TEXELS, y + reach * TEXELS), (skin.along[i], reach - 4)
    for i, j in zip(rings, rings[1:]):
        ends = [end(i, 0), end(j, 0), end(j, 1), end(i, 1)]
        mesh.add([e[0] for e in ends], [e[1] for e in ends], outward=(0, 1, 0), island=name, attrs=[e[2] for e in ends], mirrored=far or side < 0)


RANGE = {"spines": (3, 13), "thorns": (0, 4)}

EYE, EYE_RADIUS = (161, 330), 8.6


def add_eye(mesh, right, far=False):
    """A low turret of six sides and on it the round eye."""
    flip = np.array([1 if right else -1, 1, 1])
    turns = np.radians(np.arange(6) * 60 + 30)
    x, y = ATLAS.places["eye"]
    r = EYE_RADIUS
    disc = [place(EYE[0] + r * np.cos(t), EYE[1] - r * np.sin(t), 18.6 - 2.0 * np.sin(t) + 2.6 * np.cos(t)) for t in turns]
    uv = [(x + 11 + 10.5 * np.cos(t) / np.cos(np.pi / 6), y + 11 - 10.5 * np.sin(t) / np.cos(np.pi / 6)) for t in turns]
    for picks in ((0, 1, 2, 3), (3, 4, 5, 0)):
        mesh.add([disc[i] * flip for i in picks], [uv[i] for i in picks], outward=flip * (1, 0, 0), island="eye",
                 attrs=[(np.cos(turns[i]), np.sin(turns[i])) for i in picks], mirrored=not right or far)
    if far:
        return
    foot = [place(EYE[0] + 1 + 1.4 * r * np.cos(t), EYE[1] - 1.35 * r * np.sin(t), 9.5 - 3.5 * np.sin(t) + 4.5 * np.cos(t)) for t in turns]
    u, v = ATLAS.places["socket"]
    for i in range(6):
        j = (i + 1) % 6
        mesh.add([disc[i] * flip, disc[j] * flip, foot[j] * flip, foot[i] * flip], [(u + 2, v + 2), (u + 7, v + 2), (u + 8, v + 8), (u + 1, v + 8)],
                 inside=place(EYE[0], EYE[1], 5) * flip, island="socket", mirrored=True)


def add_beak(mesh, far=False):
    """The bony plate that stands out before the eyes, above the root of the snout."""
    side = [(154, 315, 9.0), (131, 322, 4.0), (127, 350, 2.4), (150, 340, 7.0)]
    x, y = ATLAS.places["beak"]
    flat = lambda p: (x + (p[0] - 126) * TEXELS, y + (p[1] - 312) * TEXELS)
    middle = place(142, 333)
    for sign in (1, -1):
        mesh.add([place(*p) * (sign, 1, 1) for p in side], [flat(p) for p in side], outward=(sign, 0, 0), island="beak", attrs=[p[:2] for p in side], mirrored=sign < 0 or far)
    for a, b in ((0, 1), (1, 2), (2, 3))[:2 if far else 3]:
        corners = [place(*side[a]), place(*side[b]), place(*side[b]) * (-1, 1, 1), place(*side[a]) * (-1, 1, 1)]
        edge = [flat(side[a]), flat(side[b])]
        inner = [np.add(np.multiply(p, 0.8), np.multiply(flat((142, 333)), 0.2)) for p in edge]
        mesh.add(corners, [edge[0], edge[1], inner[1], inner[0]], inside=middle, island="beak", mirrored=True)


def add_crest(mesh):
    """The lobed bony crest on the nape, on whose hind end the leaf stands."""
    edge = [(212, 268, 10.0), (222, 243, 3.4), (237, 246, 3.0), (252, 234, 3.4), (266, 245, 3.6), (266, 274, 10.0)]
    foot = (240, 268, 15.0)
    x, y = ATLAS.places["crest"]
    flat = lambda p: (x + 1 + (p[0] - 212) / 4, y + 1 + (p[1] - 230) / 2.4)
    for side in (1, -1):
        for corners in ((edge[0], edge[1], edge[2], foot), (foot, edge[2], edge[3], edge[4]), (foot, edge[4], edge[5])):
            mesh.add([place(*p) * (side, 1, 1) for p in corners], [flat(p) for p in corners], outward=(side, 0, 0), island="crest", mirrored=True)
    for a, b in zip(edge, edge[1:]):
        mesh.add([place(*a), place(*b), place(*b) * (-1, 1, 1), place(*a) * (-1, 1, 1)], [flat(a), flat(b), np.add(flat(b), (0, 1)), np.add(flat(a), (0, 1))],
                 inside=place(*foot[:2]), island="crest", mirrored=True)


# ---------------------------------------------------------------------------------------------

PIVOTS = {"leaves_head": ("body", (170, 266)), "leaves_chin": ("body", (166, 372)), "leaves_neck": ("body", (258, 246)), "leaves_back": ("body", (382, 252)),
          "leaves_breast": ("body", (270, 360)), "leaves_belly": ("body", (376, 370)), "leaves_vent": ("body", (465, 319)),
          "leaves_tail_1": ("rear", tuple(top_of_tail(122)[:2])), "leaves_tail_2": ("tail", tuple(top_of_tail(212)[:2])),
          "leaves_tail_3": ("tail", tuple(top_of_tail(282)[:2])), "leaves_tail_4": ("tail", tuple(top_of_tail(368)[:2]))}


def leaves(model):
    # The upper side of every sheet counts as its outside, so that none is black: in life the light shines through them.
    near = {name: model.bone(name, parent, place(*at)) for name, (parent, at) in PIVOTS.items()}
    far = model.far
    for name in PIVOTS:
        far[name] = Mesh()

    def grow(bone, kind, *args, **more):
        leaf(near[bone], far[bone], kind, *args, deep=22 if bone in ("leaves_breast", "leaves_belly", "leaves_vent") else 6, **more)

    # The crown carries two forked twigs.
    grow("leaves_head", "leaf_crown", (168, 270, 2), 1, 1.0, [(104, 12, 30), (122, 24, 40)])
    grow("leaves_head", "leaf_crown", (172, 268, -2), -1, 0.9, [(78, 12, 25), (92, 26, 40)])
    # Under the snout a pair.
    for side in (1, -1):
        grow("leaves_chin", "leaf_chin", (164, 374, 5 * side), side, 0.9, [(-40 - 5 * side, 24, 25), (-55 - 5 * side, 20, 25)], lobes=1)
    leaf(model.mesh("body"), None, "leaf_chin", (133, 430, 0), 1, 0.34, [(-75, 0, 10), (-60, 0, 10)], lobes=1)  # barbels at the chin
    # The one on the nape stands on the middle line; it leans over to one side, its lobes to the other.
    grow("leaves_neck", "leaf_nape", (256, 240, 0), 1, 1.04, [(52, 4, 30), (44, 10, 42), (34, 16, 30)], near=(0, 2, 3))
    # The pair on the hump, the longest of all. Every sheet is twisted, and those of a pair differently: whoever looks at one
    # edge-on sees the face of the other.
    twist = {1: (15, 40, 70), -1: (75, 50, 20)}
    for side, more in ((1, 0), (-1, -9)):
        a, b, c = twist[side]
        grow("leaves_back", "leaf_hump", (380 - more / 2, 246, 9 * side), side, 1.04, [(62 + more, 18, a), (55 + more, 26, b), (44 + more, 18, c)], near=(0, 2, 3))
    # Below hang three pairs: on the breast, the belly and before the vent.
    for side, more in ((1, 0), (-1, 8)):
        a, b, c = twist[side]
        grow("leaves_breast", "leaf_belly", (270, 359, 14 * side), side, 0.94, [(-98 + more, 22, c), (-88 + more, 26, b), (-72 + more, 14, a)], lobes=1, near=(0, 2, 3))
        grow("leaves_belly", "leaf_belly", (376, 369, 16 * side), side, 1.10, [(-86 + more, 24, a), (-76 + more, 26, b), (-66 + more, 14, c)], lobes=1, near=(0, 2, 3))
        grow("leaves_vent", "leaf_belly", (465, 318, 12 * side), side, 1.18, [(-82 + more, 22, c), (-68 + more, 24, b), (-52 + more, 12, a)], lobes=1, near=(0, 2, 3))
        for start, size, rise in (((331, 298, 5 * side), 1.05, 100), ((306, 307, 5 * side), 0.72, 88)):
            leaf(model.mesh("body"), None, "leaf_small", start, side, size, [(rise - more, 18, 30 + 3 * more)])
    # Along the tail pairs too, which spread like a fan where it bends.
    for bone, s, size, rise, out in (("leaves_tail_1", 122, 0.90, 56, 20), ("leaves_tail_2", 212, 1.08, 40, 22), ("leaves_tail_3", 282, 1.12, 8, 20),
                                     ("leaves_tail_4", 345, 0.90, -26, 18), ("leaves_tail_4", 392, 0.62, -50, 20)):
        high, wide = np.interp(s, *HALF[:2]), np.interp(s, HALF[0], HALF[2])
        for side, more in ((1, 0), (-1, 11)):
            grow(bone, "leaf_tail", tail_point(s, high * 0.5, side * wide * 0.4), side, size, [(rise + more, out, -10 if side > 0 else 82), (rise + more - 9, out * 0.6, 42 if side > 0 else 48)])
    # The last leaves stand at the very tip.
    for side in (1, -1):
        grow("leaves_tail_4", "leaf_tail", tail_point(TAIL - 6, 0, side), side, 0.42, [(-104 + 30 * side, 14, 40)] * 2)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", place(390, 300))
    rear = model.bone("rear", "body", place(*TAIL_START))
    tail = model.bone("tail", "rear", place(*tail_point(JOINT)))

    rings = across(HEAD, HEAD_EDGES)
    for i, wide in CROWN.items():
        rings[i][1] = (*rings[i][1][:2], wide * HEAD[i][2])
    head = Skin("head", rings, distance_along(rings), 2)
    rings = across(TRUNK, TRUNK_EDGES)
    trunk = Skin("trunk", rings, distance_along(rings), 3)
    upper = Skin("rear", tail_rings(REAR_AT, 14), (-14, *REAR_AT), 1)
    lower = Skin("tail", tail_rings(TAIL_AT, 10), (JOINT - 10, *TAIL_AT), 1)
    for name, (cuts, *_) in LEAVES.items():
        a, low, high = np.array(cuts, float).T
        low, high = (low - low.min()) * TEXELS, (high - low.min()) * TEXELS
        a = a * TEXELS
        ATLAS.ask(name, a[-1], high.max(), [[(a[i], low[i]), (a[i + 1], low[i + 1]), (a[i + 1], high[i + 1]), (a[i], high[i])] for i in range(len(a) - 1)])
    for name, shape in FINS.items():
        ATLAS.ask(name, *shape.size(DENSITY))
    ATLAS.ask("spines", np.ptp(trunk.along[list(RANGE["spines"])]) * TEXELS, (SPINES + 4) * TEXELS)
    ATLAS.ask("thorns", np.ptp(upper.along[list(RANGE["thorns"])]) * TEXELS, (THORNS + 4) * TEXELS)
    ATLAS.ask("eye", 22, 22), ATLAS.ask("socket", 10, 10), ATLAS.ask("mouth", 10, 10), ATLAS.ask("knob", 16, 21), ATLAS.ask("crest", 16, 21), ATLAS.ask("beak", 28 * TEXELS, 40 * TEXELS)
    ATLAS.pack()

    pairs = lambda picks: list(zip(picks, picks[1:]))
    head.add_to(body, pairs(range(len(HEAD))))
    trunk.add_to(body, pairs(range(len(TRUNK))))
    upper.add_to(rear, pairs(range(6)))
    lower.add_to(tail, pairs(range(9)))

    # The mouth at the end of the tube.
    x, y = ATLAS.places["mouth"]
    ring, flip = head.points[0], np.array([-1, 1, 1])
    for corners in ([ring[0], ring[1], ring[1] * flip], [ring[1], ring[2], ring[2] * flip, ring[1] * flip], [ring[2], ring[3], ring[3] * flip, ring[2] * flip],
                    [ring[3], ring[4], ring[3] * flip]):
        body.add(corners, [(x + 2, y + 2), (x + 2, y + 8), (x + 8, y + 8), (x + 8, y + 2)][:len(corners)], outward=(0, 0, -1), island="mouth", mirrored=True)
    for right in (True, False):
        add_eye(body, right)
    add_beak(body)

    # Knobs from which the leaves grow: a crest on the nape, a pair on the hump and three pairs below; lobes under the tail.
    add_crest(body)
    for side in (1, -1):
        cone(body, (374, 262, 9 * side), (386, 228, 14 * side), 17, 9, "crest")
        cone(body, (276, 342, 12 * side), (268, 386, 18 * side), 14, 9)
        cone(body, (377, 346, 14 * side), (376, 398, 20 * side), 15, 10)
        cone(body, (464, 300, 10 * side), (467, 346, 16 * side), 12, 8)
    for s, deep in ((52, 12), (106, 13)):
        cone(rear, tail_point(s, -0.6 * np.interp(s, *HALF[:2])), tail_point(s + 5, -np.interp(s, *HALF[:2]) - deep), 13, 9)

    # Rows of spines: below the neck and trunk, and on the edges of the back before and beside the dorsal fin.
    for side in (1, -1):
        fringe(body, "spines", trunk, range(3, 14, 2), 4, side, 24, SPINES)
        fringe(rear, "thorns", upper, (0, 2, 4), 1, side, 26, THORNS, up=True)

    foot, end = place(*top_of_tail(DORSAL_FROM, -3)), place(*top_of_tail(DORSAL_TO, -3))
    p_axis = unit(end - foot)
    q_axis = np.array([0, p_axis[2], -p_axis[1]])
    dorsal = model.bone("dorsal_fin_2", "rear", (foot + end) / 2)
    FINS["dorsal"].add_to(dorsal, foot, p_axis, q_axis, DENSITY, ATLAS.places["dorsal"], "dorsal", (1, 0, 0))
    # The pectorals are small, clear fans on the neck behind the gill cover.
    root = place(224, 276, 16.5)
    for name, mirror in (("pectoral_right", False), ("pectoral_left", True)):
        fan = model.bone(name, "body", root * (-1 if mirror else 1, 1, 1))
        FINS["pectoral"].add_to(fan, root, (0, -1, 0.05), (0.60, 0.05, 0.80), DENSITY, ATLAS.places["pectoral"], "pectoral", (1, 0, -0.6), mirror=mirror, mirrored=mirror)

    # From afar: fewer rings and edges with the same places on the texture.
    for name in ("body", "rear", "tail"):
        model.far[name] = Mesh()
    head.add_to(model.far["body"], pairs((0, 1, 4, 5, 7, 9)), (0, 2, 4), far=True)
    trunk.add_to(model.far["body"], pairs((0, 2, 4, 6, 9, 12, 15)), (0, 2, 3, 5), far=True)
    upper.add_to(model.far["rear"], pairs((1, 3, 5)), (0, 2, 3), far=True)
    lower.add_to(model.far["tail"], pairs((1, 3, 5, 8)), (0, 2, 3), far=True)
    add_beak(model.far["body"], far=True)
    for side in (1, -1):
        add_eye(model.far["body"], side > 0, far=True)
        fringe(model.far["body"], "spines", trunk, (3, 7, 13), 4, side, 24, SPINES, far=True)
    cone(model.far["body"], (240, 262, 0), (252, 231, 0), 24, 10, "crest")
    leaves(model)
    return model


# ---------------------------------------------------------------------------------------------
# Painting. `m` holds for each texel px, py and x in the side view, the distance along, and that from back and belly.

OLIVE, GOLD, AMBER, ORANGE, YELLOW = (150, 122, 44), (222, 170, 48), (232, 146, 36), (224, 122, 32), (238, 196, 66)
PALE, LINE_DARK = (252, 226, 206), (142, 48, 34)
RINGS = 18           # bony rings of the trunk, each with a line


def clouds(m, size, seed):
    return 0.6 * noise(m[:, 3] / size + 7, m[:, 4] / size + 3, seed) + 0.4 * noise(m[:, 3] / size * 2.3, m[:, 4] / size * 2.3, seed + 5)


def near_line(px, py, points):
    return paintkit.polyline_distance(px, py, [np.array(p, float) for p in points])


def paint_head(m, mask):
    px, py, x, s, back, belly = m.T
    share = back / (back + belly)
    colour = ramp(share, [0, 0.2, 0.5, 0.8, 1], [OLIVE, (182, 146, 48), (222, 156, 44), (226, 146, 42), (218, 152, 54)])
    colour = mix(colour, colour * 0.88, 0.8 * step(0.45, 0.75, clouds(m, 22, 3)))
    # the tube is yellow, greenish above, its end paler
    tube = step(346, 362, py)
    colour = mix(colour, ramp(share, [0, 0.35, 0.75, 1], [(176, 154, 54), (206, 178, 58), (222, 184, 64), (206, 158, 54)]), tube)
    colour = mix(colour, colour * 0.86, tube * 0.7 * step(0.55, 0.75, clouds(m, 13, 9)))
    colour = mix(colour, (240, 216, 104), 0.85 * step(414, 428, py))
    # the cheek is a warm bulge under an olive crown, framed by thin pale lines
    cheek = np.hypot((px - 191) / 20, (py - 299) / 19)
    colour = mix(colour, (236, 150, 42), 0.75 * step(1.05, 0.6, cheek))
    colour = mix(colour, (164, 86, 36), 0.30 * step(0.12, 0.03, np.abs(cheek - 1.08)))
    for points in ([(172, 288), (190, 276), (206, 281), (212, 298)], [(176, 268), (184, 282)]):
        colour = mix(colour, (246, 214, 138), 0.6 * step(1.5, 0.7, near_line(px, py, points)[0]))
    # a dark mask through the eye; behind it a white streak, below it a white patch down the root of the snout
    colour = mix(colour, (112, 44, 30), 0.85 * step(1.0, 0.7, np.hypot((px - 162) / 17, (py - 331) / 13)))
    rough = 2.2 * (noise(px / 4, py / 4, 13) - 0.5)
    d, t = near_line(px, py, [(171, 322), (186, 314), (204, 306)])
    d = d + rough
    colour = mix(colour, (126, 58, 38), 0.8 * step(4.6, 3.6, d + 1.6 * t))
    colour = mix(colour, (255, 246, 246), step(3.2, 2.3, d + 1.4 * t))
    d, t = near_line(px, py, [(176, 341), (166, 352), (161, 364), (154, 378)])
    d = d + 1.6 * rough - 1.5 * np.exp(-((t - 0.55) / 0.2) ** 2)
    colour = mix(colour, (120, 62, 40), 0.75 * step(6.6, 5.4, d + 2.6 * t))
    return mix(colour, (250, 240, 250), step(5.0, 4.0, d + 2.6 * t))


def rings_of(m):
    """Position along the trunk counted in bony rings, and whether there are any."""
    s = m[:, 3]
    first, last = SPAN
    return (s - first) / (last - first) * RINGS, step(first - 3, first, s) * step(last + 5, last, s)


def paint_trunk(m, mask):
    px, py, x, s, back, belly = m.T
    share = back / (back + belly)
    colour = ramp(share, [0, 0.10, 0.28, 0.55, 0.8, 1], [(176, 134, 44), (208, 150, 44), (238, 158, 44), (246, 154, 44), (254, 178, 62), (246, 206, 84)])
    colour = mix(colour, colour * 0.90, 0.8 * step(0.48, 0.72, clouds(m, 30, 31)))
    # nape and hump are olive
    olive = np.maximum(step(262, 236, px) * step(0.55, 0.25, share), step(26, 12, np.hypot((px - 374) / 1.5, (py - 246))))
    colour = mix(colour, (168, 134, 46), 0.85 * olive)
    # each ring swells a little between the lines, and each line is pale with a dark red edge behind it
    n, there = rings_of(m)
    off = n - np.round(n)
    width = (SPAN[1] - SPAN[0]) / RINGS
    colour = mix(colour, mix(colour, (250, 190, 76), 0.45), there * step(0.30, 0.48, np.abs(off)) * step(0.1, 0.3, share))
    kink = 0.9 * np.sin(np.clip((share - 0.1) / 0.75, 0, 1) * np.pi * 2)
    d = off * width - kink
    shown = there * step(0.12, 0.17, share) * step(0.90, 0.84, share)
    colour = mix(colour, LINE_DARK, 0.80 * shown * step(2.7, 2.1, np.abs(d - 0.8)))
    colour = mix(colour, PALE, 0.95 * shown * step(1.25, 0.75, np.abs(d)))
    # pale line down the back of the neck
    return mix(colour, (246, 220, 140), 0.55 * step(4.0, 2.0, back) * step(262, 272, px) * step(332, 318, px))


def paint_tail(m, mask):
    px, py, x, s, back, belly = m.T
    share = back / (back + belly)
    cloud = clouds(m, 20, 61)
    colour = ramp(share, [0, 0.25, 0.6, 1], [(188, 138, 48), (230, 158, 46), (248, 164, 52), (244, 164, 62)])
    colour = mix(colour, colour * 0.88, 0.8 * step(0.45, 0.7, cloud))
    ring = s / 12.5 - np.round(s / 12.5)
    colour = mix(colour, colour * 0.84, 0.9 * step(0.15, 0.06, np.abs(ring)))
    # the last pale lines run on to the base of the tail
    d = np.abs(s - np.array([4.0, 15.5, 27.0])[:, None]).min(axis=0)
    colour = mix(colour, LINE_DARK, 0.7 * step(2.4, 1.8, d) * step(0.15, 0.2, share) * step(0.8, 0.72, share))
    colour = mix(colour, PALE, 0.9 * step(1.2, 0.7, d) * step(0.15, 0.2, share) * step(0.8, 0.72, share))
    # dark spots along the back and towards the tip a browner olive
    colour = mix(colour, (112, 72, 34), 0.8 * step(4.0, 2.5, back) * step(0.32, 0.2, np.abs(ring)))
    return mix(colour, ramp(share, [0, 1], [(178, 134, 52), (224, 162, 66)]), 0.75 * step(170, 330, s))


def paint_eye(m, mask):
    x, y = m.T
    r = np.hypot(x, y)
    colour = ramp(r, [0.40, 0.50, 0.70, 0.9, 1], [(252, 206, 92), (240, 160, 52), (218, 112, 40), (150, 60, 32), (104, 40, 28)])
    colour = mix(colour, (120, 40, 26), 0.7 * step(0.16, 0.08, np.abs(y - 0.05)) * step(0.4, 0.5, r))
    colour = mix(colour, (16, 14, 20), step(0.44, 0.38, r))
    return mix(colour, (220, 226, 232), 0.9 * (np.hypot(x + 0.13, y - 0.19) < 0.11))


def paint_leaf(m, name, mask):
    """Olive blades with a thin yellow edge and dark blotches; the stalk is as golden as the body at its foot."""
    a, b = m.T
    cuts, strokes, blotches = LEAVES[name]
    long = cuts[-1][0]
    small = name in ("leaf_crown", "leaf_chin")
    inside = np.full(len(a), -np.inf)
    wave = 0 if small else 2.0 * (noise(a / 9, b / 9, 17) - 0.5)
    for stroke in strokes:
        for (ax, ay, ar), (bx, by, br) in zip(stroke, stroke[1:]):
            d, t = paintkit.segment_distance(a, b, (ax, ay), (bx, by))
            r = ar + t * (br - ar)
            inside = np.maximum(inside, r - d + wave * step(4, 8, r))
    shown = inside > (0.0 if not small else -0.35)
    cloud = noise(a / 17, b / 13, 91)
    blade = mix(np.broadcast_to((172, 155, 58), (len(a), 3)), (152, 147, 62), step(0.3, 0.7, cloud))
    blade = mix(blade, (194, 176, 80), 0.6 * step(5, 10, inside))
    blade = mix(blade, (176, 134, 48), 0.9 * step(0.42, 0.10, a / long) * step(9, 5, np.abs(b)))
    for x, y, along, wide in blotches:
        d = np.hypot((a - x) / along, (b - y) / wide) + 0.9 * (noise(a / 6, b / 6, 23) - 0.5)
        blade = mix(blade, (84, 64, 34), 0.85 * step(1.35, 0.55, d))
    if small:
        colour = mix(blade, (190, 174, 74), 0.8 * step(1.6, 2.6, inside))
        return mix(colour, (150, 104, 48), 0.9 * step(0.45, 0.1, a / long)), shown
    return mix(blade, (230, 216, 112), 0.92 * step(1.55, 1.0, inside)), shown


def paint_row(m, name, long):
    """Narrow pointed spines side by side."""
    s, out = m.T
    if name == "spines":
        gap = (SPAN[1] - SPAN[0]) / RINGS
        n = (s - SPAN[0]) / gap
        size, wide = 0.62, 2.9
    else:
        gap = 17.0
        n = (s - 3) / gap
        size, wide = 0.6, 3.4
    k = np.round(n)
    reach = long * (size + (0.97 - size) * paintkit.cell_random(k, k * 0, 7))
    share = out / reach
    d = np.abs((n - k) * gap - 1.6 * np.sin(2.2 * share))
    half = wide * np.interp(share, [0, 0.25, 0.7, 1], [0.75, 1, 0.72, 0.30])
    shown = (d < half) & (share < 1)
    colour = ramp(share, [0, 0.3, 0.75, 1], [(222, 140, 44), (190, 114, 46), (158, 100, 52), (196, 160, 90)])
    return mix(colour, colour * 1.14 + 8, step(0.55, 0.2, d / half)), shown


def paint_fin(name, colour, alpha):
    shape = FINS[name]
    w, h = shape.size(DENSITY)
    x, y = ATLAS.places[name]
    ys, xs = np.mgrid[0:h, 0:w]
    p = shape.low[0] + (xs + 0.5) / DENSITY
    q = shape.high[1] - (ys + 0.5) / DENSITY
    lie = FinMap(p, q, shape.rays)
    near = np.minimum(lie.across, 1 - lie.across) * lie.gap * DENSITY  # texels from the nearest ray
    # The membrane is clear as glass in life: only the rays are drawn.
    ray = near < 0.62
    tint = ramp(lie.along, [0, 0.25, 1], [(196, 140, 48), (232, 196, 110), (244, 226, 164)])
    shown = lie.inside & (lie.along < 1.0) & (ray | (lie.along < (0.10 if name == "dorsal" else 0.35)))
    foot = (q < 0.006) & (p > shape.rays[0, 0, 0]) & (p < shape.rays[-1, 0, 0])
    tint[foot] = (176, 126, 48)
    shown |= foot
    box = (slice(y, y + h), slice(x, x + w))
    part, _ = paintkit.bleed(tint * shown[..., None], shown, 1)
    colour[box], alpha[box] = part, shown


SPAN = (0, 1)        # where on the trunk the lines begin and end; set from its rings


def paint(model):
    global SPAN
    along = distance_along(across(TRUNK, TRUNK_EDGES))
    SPAN = (along[3] + 4, along[-1] - 4)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    faces = model.faces()
    for name, painter in (("head", paint_head), ("trunk", paint_trunk), ("rear", paint_tail), ("tail", paint_tail), ("eye", paint_eye)):
        mask, m = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(m[mask], mask)
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = wide & ~alpha
        colour[fresh], alpha[fresh] = part[fresh], True
    cut = [(name, lambda m, mask, name=name: paint_leaf(m, name, mask)) for name in LEAVES]
    cut += [("spines", lambda m, mask: paint_row(m, "spines", SPINES)), ("thorns", lambda m, mask: paint_row(m, "thorns", THORNS))]
    for name, painter in cut:
        mask, m = paintkit.bake(faces, name, WIDTH, HEIGHT)
        tint, shown = painter(m[mask], mask)
        colour[mask], alpha[mask] = tint, shown
    for name in FINS:
        paint_fin(name, colour, alpha)
    # the plate before the eye: whitish with a dark bar above and an olive edge
    x, y = ATLAS.places["beak"]
    ys, xs = np.mgrid[0:36, 0:26]
    px, py = 126 + (xs + 0.5) / TEXELS, 312 + (ys + 0.5) / TEXELS
    rim = np.minimum(px - np.interp(py, (322, 350), (131, 127)), np.interp(px, (127, 150), (350, 340)) - py)
    part = mix(np.broadcast_to((250, 232, 166), (*px.shape, 3)), (196, 168, 66), step(4.0, 2.0, rim + 2 * (noise(px / 5, py / 5, 3) - 0.5)))
    part = mix(part, (190, 158, 54), step(1.0, -1.0, py - np.interp(px, (131, 154), (327, 322))))
    part = mix(part, (112, 56, 34), 0.9 * step(3.4, 2.2, np.hypot((px - 151) * 0.28, py - 327.5)))
    colour[y:y + 36, x:x + 26], alpha[y:y + 36, x:x + 26] = part, True
    for name, size, stops in (("socket", 11, ((226, 150, 48), (150, 74, 36))), ("mouth", 11, ((214, 178, 84), (150, 96, 60))),
                              ("knob", 22, ((206, 162, 60), (236, 160, 52), (246, 158, 50))), ("crest", 22, ((196, 168, 66), (214, 166, 56), (236, 164, 50)))):
        x, y = ATLAS.places[name]
        wide = 17 if size == 22 else 11
        colour[y:y + size, x:x + wide], alpha[y:y + size, x:x + wide] = ramp(np.linspace(0, 1, size), np.linspace(0, 1, len(stops)), stops)[:, None], True
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The armour hardly bends: the fins drive the animal, and the leaves sway like weed in the swell.

BONES = ("root", "body", "rear", "tail", "dorsal_fin_2", "pectoral_left", "pectoral_right", *PIVOTS)


def animations():
    sine = animkit.sine
    fin_axis = unit(place(*top_of_tail(DORSAL_TO)) - place(*top_of_tail(DORSAL_FROM)))
    clips = {}

    def flutter(clip, rate, size, wide, fold=0.0):
        """`rate` in beats per second, a whole number of them to the clip."""
        cycles = round(rate * clip.length)
        beat = lambda phase, lag=0: np.cos(2 * np.pi * cycles * phase - np.radians(lag))
        clip.rotate("dorsal_fin_2", lambda phase: angles(about(fin_axis, size * beat(phase))))
        for name, sign in (("pectoral_left", 1), ("pectoral_right", -1)):
            clip.rotate(name, lambda phase, sign=sign: (0, sign * (wide * beat(phase) - fold), 0))

    def sway(clip, size, trail=0.0, cycles=1):
        """The leaves from head to tail, each group a little later. `trail`: how far they lie back in the current."""
        for i, name in enumerate(PIVOTS):
            lag = 38 * i
            hang = name in ("leaves_breast", "leaves_belly", "leaves_vent", "leaves_chin")
            much = size * (0.7 if name in ("leaves_head", "leaves_chin") else 1.0)
            back = trail * (0 if name.startswith("leaves_tail") else 1 if hang else -1)
            clip.rotate(name, lambda phase, lag=lag, much=much, back=back: (
                back + much * sine(phase, cycles, lag), 0.5 * much * sine(phase, cycles, lag + 60), 0.75 * much * sine(phase, cycles, lag + 100)))

    def finish(name, clip):
        for bone in BONES:
            if "rotation" not in clip.bones.get(bone, {}):
                clip.hold(bone, "rotation", (0, 0, 0))
        for bone in ("root", "body"):
            if "position" not in clip.bones[bone]:
                clip.hold(bone, "position", (0, 0, 0))
        clips[name] = clip

    # Hovering: it rocks a little in the swell.
    idle = animkit.Clip(4.0, 80)
    idle.rotate("body", lambda phase: (1.6 * sine(phase), 0.8 * sine(phase, 1, 60), 2.0 * sine(phase, 1, 100)))
    idle.track("body", "position", lambda phase: (0, 0.035 * sine(phase, 1, 40), 0))
    idle.rotate("rear", lambda phase: (1.2 * sine(phase, 1, 70), 1.6 * sine(phase, 1, 90), 0))
    idle.rotate("tail", lambda phase: (2.4 * sine(phase, 1, 125), 3.0 * sine(phase, 1, 150), 0))
    flutter(idle, 5, 13, 18)
    sway(idle, 6.0)
    finish("idle", idle)

    # Under way: it glides stiffly, the tail stretched a little more and the leaves trailing.
    swim = animkit.Clip(3.0, 60)
    swim.rotate("body", lambda phase: (0.7 * sine(phase), 0.6 * sine(phase), 1.2 * sine(phase, 1, 90)))
    swim.track("body", "position", lambda phase: (0, 0.02 * sine(phase, 1, 60), 0))
    swim.rotate("rear", lambda phase: (2.0 + 0.7 * sine(phase, 1, 60), 1.4 * sine(phase, 1, 70), 0))
    swim.rotate("tail", lambda phase: (6.0 + 1.4 * sine(phase, 1, 110), 2.6 * sine(phase, 1, 140), 0))
    flutter(swim, 10, 16, 20)
    sway(swim, 5.0, 7.0)
    finish("swim", swim)

    # Fleeing: the whole animal stretched, and still no more than its fins can do.
    dart = animkit.Clip(1.0, 20)
    dart.rotate("body", lambda phase: (2.0 + 0.8 * sine(phase, 2), 1.4 * sine(phase, 2), 1.4 * sine(phase, 1)))
    dart.rotate("rear", lambda phase: (6.0, 3.0 * sine(phase, 2, 60), 0))
    dart.rotate("tail", lambda phase: (16.0 + 1.0 * sine(phase, 2, 90), 5.5 * sine(phase, 2, 125), 0))
    flutter(dart, 10, 22, 8, 22)
    sway(dart, 4.0, 17.0, 2)
    finish("dart", dart)

    # Out of the water it lies on its side; only the tail can beat.
    flop = animkit.Clip(1.2, 36)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (-1.5, 0.30 + 0.05 * abs(sine(phase, 1)), 0))
    flop.rotate("body", lambda phase: (2.0 * sine(phase, 1, 40), 3.0 * sine(phase, 2), 0))
    flop.rotate("rear", lambda phase: (3.0 * sine(phase, 1), 6.0 * sine(phase, 2, 50), 0))
    flop.rotate("tail", lambda phase: (5.0 * sine(phase, 1, 40), 11.0 * sine(phase, 2, 105), 0))
    flutter(flop, 5, 8, 8, 10)
    sway(flop, 3.0, 0, 2)
    finish("flop", flop)
    return clips


def check(model):
    for mesh in [*[bone.mesh for bone in model.bones.values()], *model.far.values()]:
        for face in mesh.faces:
            uvs = np.asarray(face.uvs)
            assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    dragon = build()
    points = np.concatenate([f.points for f in dragon.faces()])
    skin = np.concatenate([f.points for f in dragon.faces() if f.island in ("head", "trunk", "rear", "tail")])
    print(f"{len(dragon.faces())} faces, {dragon.far_faces()} from afar; all {np.round(points.min(0), 3)} to {np.round(points.max(0), 3)}, "
          f"body {np.round(skin.min(0), 3)} to {np.round(skin.max(0), 3)}, {SCALE:.1f} points to the unit")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", dragon.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(dragon))
    check(dragon)
