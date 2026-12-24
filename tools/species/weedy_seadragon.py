"""Weedy or common seadragon (Phyllopteryx taeniolatus): model, texture and animations.

    python tools/species/weedy_seadragon.py            writes the three asset files

An adult of 32 cm at real size from the mouth to the tip of the tail: 16 units to the block, so 5.12 units.

A relative of the seahorses that swims level. Head and trunk are given in the picture coordinates of a side view, by the
lines across the body where its bony rings are; the tail is a tube along a line given by its heading, a little less
drooping than in most pictures. The leaves are sheets along bent lines and move with the part they grow on.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Mesh, Model, write_json
from paintkit import FinMap, mix, noise, ramp, step

NAME = "weedy_seadragon"
WIDTH, HEIGHT = 512, 256
DENSITY = 150        # texels per unit
FINE_DENSITY = 190   # of leaves and fins
LENGTH = 5.12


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

HEAD = [((105, 319), (109, 335), 6.0),
        ((120, 323), (124, 337), 5.8),
        ((180, 297), (185, 312), 6.2),
        ((238, 274), (246, 288), 7.5),
        ((258, 257), (264, 284), 12.0),
        ((280, 243), (284, 282), 15.5),
        ((301, 216), (301, 280), 18.0),
        ((322, 226), (324, 275), 18.5),
        ((341, 234), (344, 289), 21.0),
        ((364, 242), (357, 293), 20.5),
        ((374, 249), (366, 288), 15.0)]
HEAD_EDGES = ((0.0, 0.0), (0.56, 0.13), (1.0, 0.52), (0.70, 0.88), (0.0, 1.0))  # share of the half width, share of the way down

TRUNK = [((366, 247), (361, 287), 14.0),  # hidden in the head
         ((394, 261), (388, 292), 15.5),
         ((422, 271), (412, 308), 17.5),
         ((458, 264), (450, 328), 22.0),
         ((497, 251), (488, 348), 27.0),
         ((534, 237), (526, 362), 30.0),
         ((575, 226), (572, 343), 31.0),
         ((612, 231), (606, 353), 30.0),
         ((648, 256), (636, 368), 27.5),
         ((676, 292), (659, 383), 24.0),
         ((694, 316), (672, 378), 21.0)]
TRUNK_EDGES = ((0.0, 0.0), (0.42, 0.075), (0.86, 0.32), (1.0, 0.60), (0.70, 0.87), (0.0, 1.0))

# The tail: heading of its middle line in degrees below level, by distance from the trunk, and half height and width.
TAIL = 385.0
TAIL_START = (683, 347)
HEADING = ((0, 22, 60, 130, 220, 310, 350, TAIL), (20, 33, 37, 31, 20, 9, -4, -22))
HALF = ((0, 30, 65, 110, 200, 265, 325, 362, TAIL), (32.5, 28, 23, 18, 14, 10.5, 7, 5.5, 2.5), (20.5, 19, 17, 14.5, 12, 9, 6, 3.6, 1.0))
TAIL_EDGES = ((0.0, -1.0), (0.80, -0.88), (0.95, 0.62), (0.0, 1.0))  # share of the half width, share of the half height
JOINT = 150.0        # where the bone tail begins
REAR_AT = (0, 24, 60, 104, JOINT)
TAIL_AT = (JOINT, 195, 240, 285, 325, 358, TAIL)

FINE = np.linspace(0, TAIL, 500)
COURSE = np.radians(np.interp(FINE, *HEADING))
LINE = np.array(TAIL_START) + np.stack([np.cumsum(np.cos(COURSE)), np.cumsum(np.sin(COURSE))], axis=1) * FINE[1]

FRONT, BACK = 104.5, LINE[-1, 0]
SCALE = (BACK - FRONT) / LENGTH                      # picture points to the unit
GROUND = (LINE[:, 1] + np.interp(FINE, *HALF[:2])).max() + 0.02 * SCALE


def place(px, py, x=0.0):
    """A point of the side view in space; `x` in picture points as well."""
    return np.array([x / SCALE, (GROUND - py) / SCALE, (px - (FRONT + BACK) / 2) / SCALE])


def tail_point(s, out=0.0, x=0.0):
    """A point of the side view beside the middle line of the tail, `out` towards the back."""
    a = np.interp(s, FINE, COURSE)
    return np.array([np.interp(s, FINE, LINE[:, 0]) + out * np.sin(a), np.interp(s, FINE, LINE[:, 1]) - out * np.cos(a), x])


class Skin:
    """Half rings in picture points (px, py, x), unrolled along the middle line and around the girth."""

    def __init__(self, name, rings, along, anchor):
        self.name, self.rings, self.along = name, np.asarray(rings, float), np.asarray(along, float)
        steps = np.linalg.norm(np.diff(self.rings, axis=1), axis=2)
        self.arc = np.concatenate([np.zeros((len(rings), 1)), np.cumsum(steps, axis=1)], axis=1)
        self.v = self.arc - self.arc[:, anchor:anchor + 1]
        self.v -= self.v.min()
        self.points = np.array([[place(*p) for p in ring] for ring in self.rings])
        ATLAS.ask(name, np.ptp(self.along) / SCALE * DENSITY, self.v.max() / SCALE * DENSITY)

    def uv(self, i, k):
        x, y = ATLAS.places[self.name]
        return x + (self.along[i] - self.along.min()) / SCALE * DENSITY, y + self.v[i, k] / SCALE * DENSITY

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


class Atlas:
    """Gives every part its place, once all sizes are known."""

    def __init__(self):
        self.boxes, self.places = {}, {}

    def ask(self, name, width, height):
        self.boxes[name] = (int(np.ceil(width)) + 5, int(np.ceil(height)) + 5)

    def pack(self):
        """Tall parts first; each goes into the first gap that takes it."""
        taken = np.zeros((HEIGHT, WIDTH), bool)
        for name, (w, h) in sorted(self.boxes.items(), key=lambda item: (-item[1][0] * item[1][1], item[0])):
            self.places[name] = next(((x + 2, y + 2) for y in range(0, HEIGHT - h + 1, 2) for x in range(0, WIDTH - w + 1, 2)
                                      if not (taken[y, x] or taken[y + h - 1, x + w - 1] or taken[y:y + h, x:x + w].any())), None)
            assert self.places[name], f"no room for {name} {w}x{h}"
            x, y = self.places[name]
            taken[y - 2:y - 2 + h, x - 2:x - 2 + w] = True


ATLAS = Atlas()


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
# Leaves: a texture for each kind, and sheets along lines of (px, py, x).

# length and width of the sheet in picture points, share of the stalk, share where the sheet is bent
LEAVES = {"leaf_crown": (92, 21, 0.42, (0, 0.40, 0.72, 1)), "leaf_hump": (124, 27, 0.36, (0, 0.34, 0.66, 1)),
          "leaf_belly": (122, 30, 0.34, (0, 0.34, 0.66, 1)), "leaf_tail": (72, 14, 0.34, (0, 0.45, 1))}


def leaf(mesh, far, name, line, broad, size=1.0):
    """`line`: points of the middle line in the side view; `broad`: direction of the width in space."""
    length, width, _, cuts = LEAVES[name]
    points = np.array([place(*p) for p in line])
    run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    at = lambda share: np.array([np.interp(share * run[-1], run, points[:, i]) for i in range(3)])
    fresh = not any(face.island == name for face in LEAF_FACES)
    for target, picks in ((mesh, cuts), (far, (0, 1) if len(cuts) == 3 else (0, cuts[2], 1))):
        for a, b in zip(picks, picks[1:]):
            half = width / SCALE / 2 * size
            ends = []
            for share in (a, b):
                along = unit(at(min(1, share + 0.05)) - at(max(0, share - 0.05)))
                wide = unit(np.asarray(broad, float) - along * np.dot(broad, along))
                ends.append((at(share), wide))
            corners = [(0, -1), (1, -1), (1, 1), (0, 1)]
            x, y = ATLAS.places[name]
            uvs = [(x + (a, b)[e] * length / SCALE * FINE_DENSITY, y + (k + 1) / 2 * width / SCALE * FINE_DENSITY) for e, k in corners]
            face = target.add([ends[e][0] + k * half * ends[e][1] for e, k in corners], uvs, island=name,
                              attrs=[((a, b)[e], k) for e, k in corners], mirrored=not fresh or target is far)
            if target is mesh:
                LEAF_FACES.append(face)
                if a == 0 and len(cuts) > 3:  # the stalk is crossed by a second sheet, or it would vanish seen edge-on
                    turned = [unit(np.cross(ends[e][1], points[1] - points[0])) for e in (0, 1)]
                    target.add([ends[e][0] + k * half * turned[e] for e, k in corners], uvs, island=name, mirrored=True)


LEAF_FACES = []


def leaves(model):
    body, rear, tail = (model.mesh(name) for name in ("body", "rear", "tail"))
    far = {name: model.far[name] for name in ("body", "rear", "tail")}
    # On the crown and the nape one each, on the middle line, turned a little out of the plane of symmetry.
    leaf(body, far["body"], "leaf_crown", [(301, 222, 0), (314, 191, 2), (334, 163, 6), (351, 142, 12)], (0.50, 0.3, 0.8))
    leaf(body, far["body"], "leaf_crown", [(369, 248, 0), (388, 215, -3), (404, 196, -8), (423, 179, -15)], (-0.50, 0.3, 0.8), 1.05)
    # On the hump and under the chest a pair each. No two leaves of a pair stand quite alike.
    leaf(body, far["body"], "leaf_hump", [(604, 240, 3), (630, 199, 15), (662, 166, 28), (697, 142, 36)], (0.45, 0.7, 0.6))
    leaf(body, far["body"], "leaf_hump", [(610, 240, -3), (642, 214, -17), (682, 195, -31), (724, 186, -42)], (-0.45, 0.8, 0.3))
    for side, drop in ((1, 0), (-1, -9)):
        leaf(body, far["body"], "leaf_belly", [(530, 356, 5 * side), (557, 384 + drop, 15 * side), (590, 413 + drop, 24 * side), (627, 432 + 1.5 * drop, 30 * side)], (0.45 * side, 0.8, 0.3))
    # Pairs along the back of the tail, smaller towards its tip.
    for mesh, name, s, size in ((tail, "tail", 172, 1.0), (tail, "tail", 256, 0.95), (tail, "tail", 318, 0.62)):
        high, wide = np.interp(s, *HALF[:2]), np.interp(s, HALF[0], HALF[2])
        for side, lift in ((1, 1.0), (-1, 0.62)):
            line = [tail_point(s + a * size, high * 0.8 + out * size * lift, side * (wide * 0.35 + x * size)) for a, out, x in ((0, 0, 0), (24, 15, 9), (46, 21, 15), (70, 17, 20))]
            leaf(mesh, far[name], "leaf_tail", line, (0.5 * side, 0.8, 0.2), size)


# ---------------------------------------------------------------------------------------------
# Fins, eyes, spines.

def dorsal_rays(count=22):
    share = np.linspace(0, 1, count)
    base = np.stack([share * 92 / SCALE, np.zeros(count)], axis=1)
    lean = np.radians(np.interp(share, (0, 0.5, 1), (4, 22, 44)))
    long = np.interp(share, (0, 0.12, 0.45, 0.8, 1), (17, 24, 28, 23, 14)) / SCALE
    return np.stack([base, base + np.stack([np.sin(lean), np.cos(lean)], axis=1) * long[:, None]], axis=1)


def pectoral_rays(count=11):
    share = np.linspace(0, 1, count)
    base = np.stack([share * 13 / SCALE, np.zeros(count)], axis=1)
    lean = np.radians(np.interp(share, (0, 1), (-24, 30)))
    long = np.interp(share, (0, 0.5, 1), (17, 22, 16)) / SCALE
    return np.stack([base, base + np.stack([np.sin(lean), np.cos(lean)], axis=1) * long[:, None]], axis=1)


DORSAL_FROM, DORSAL_TO = 24, 118  # stations of the tail
FINS = {"dorsal": Fin(dorsal_rays(), (0, 7, 14, 21), pad=0.012, embed=0.055), "pectoral": Fin(pectoral_rays(), (0, 5, 10), pad=0.01, embed=0.02)}


def top_of_tail(s, more=0.0):
    return tail_point(s, np.interp(s, *HALF[:2]) + more)


EYE, EYE_RADIUS = (268, 265), 9.0


def add_eye(mesh, right, far=False):
    """A low turret of six sides and on it the round eye."""
    flip = np.array([1 if right else -1, 1, 1])
    turns = np.radians(np.arange(6) * 60 + 30)
    x, y = ATLAS.places["eye"]
    r = EYE_RADIUS
    disc = [place(EYE[0] - 1.5 + r * np.cos(t), EYE[1] - r * np.sin(t), 17.4 - 2.2 * np.sin(t) + 1.2 * np.cos(t)) for t in turns]
    uv = [(x + 13 + 12.5 * np.cos(t) / np.cos(np.pi / 6), y + 13 - 12.5 * np.sin(t) / np.cos(np.pi / 6)) for t in turns]
    for picks in ((0, 1, 2, 3), (3, 4, 5, 0)):
        mesh.add([disc[i] * flip for i in picks], [uv[i] for i in picks], outward=flip * (1, 0, 0), island="eye",
                 attrs=[(np.cos(turns[i]), np.sin(turns[i])) for i in picks], mirrored=not right or far)
    if far:
        return
    foot = [place(EYE[0] - 1 + 1.45 * r * np.cos(t), EYE[1] - 1.3 * r * np.sin(t), 10.0 - 4.5 * np.sin(t) + 2.5 * np.cos(t)) for t in turns]
    u, v = ATLAS.places["plain"]
    for i in range(6):
        j = (i + 1) % 6
        mesh.add([disc[i] * flip, disc[j] * flip, foot[j] * flip, foot[i] * flip], [(u + 2, v + 2), (u + 7, v + 2), (u + 8, v + 8), (u + 1, v + 8)],
                 inside=place(EYE[0], EYE[1], 5) * flip, island="plain", mirrored=True)


def spine(mesh, foot, tip, radius, island="spine"):
    """A thorn of three sides; places in picture points."""
    foot, tip = place(*foot), place(*tip)
    axis = unit(tip - foot)
    a = unit(np.cross(axis, (0.3, 0.2, 1)))
    b = np.cross(axis, a)
    base = [foot + radius / SCALE * (np.cos(t) * a + np.sin(t) * b) for t in np.radians((90, 210, 330))]
    x, y = ATLAS.places[island]
    for i in range(3):
        mesh.add([base[i], base[(i + 1) % 3], tip], [(x + 1, y + 9), (x + 8, y + 9), (x + 4.5, y + 1)], inside=foot, island=island, mirrored=True)


# ---------------------------------------------------------------------------------------------

def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0, 0))
    body = model.bone("body", "root", place(560, 300))
    rear = model.bone("rear", "body", place(*TAIL_START))
    tail = model.bone("tail", "rear", place(*tail_point(JOINT)))

    rings = across(HEAD, HEAD_EDGES)
    head = Skin("head", rings, distance_along(rings), 2)
    rings = across(TRUNK, TRUNK_EDGES)
    trunk = Skin("trunk", rings, distance_along(rings), 3)
    upper = Skin("rear", tail_rings(REAR_AT, 14), (-14, *REAR_AT), 1)
    lower = Skin("tail", tail_rings(TAIL_AT, 12), (JOINT - 12, *TAIL_AT), 1)
    for name, (length, width, *_) in LEAVES.items():
        ATLAS.ask(name, length / SCALE * FINE_DENSITY, width / SCALE * FINE_DENSITY)
    for name, shape in FINS.items():
        ATLAS.ask(name, *shape.size(FINE_DENSITY))
    ATLAS.ask("eye", 26, 26), ATLAS.ask("plain", 10, 10), ATLAS.ask("spine", 10, 10), ATLAS.ask("mouth", 10, 10)
    ATLAS.pack()

    pairs = lambda picks: list(zip(picks, picks[1:]))
    head.add_to(body, pairs(range(11)))
    trunk.add_to(body, pairs(range(11)))
    upper.add_to(rear, pairs(range(6)))
    lower.add_to(tail, pairs(range(8)))

    # The mouth at the end of the tube.
    x, y = ATLAS.places["mouth"]
    ring, flip = head.points[0], np.array([-1, 1, 1])
    for corners in ([ring[0], ring[1], ring[1] * flip], [ring[1], ring[2], ring[2] * flip, ring[1] * flip], [ring[2], ring[3], ring[3] * flip, ring[2] * flip],
                    [ring[3], ring[4], ring[3] * flip]):
        body.add(corners, [(x + 2, y + 2), (x + 2, y + 8), (x + 8, y + 8), (x + 8, y + 2)][:len(corners)], outward=(0, 0, -1), island="mouth", mirrored=True)

    for right in (True, False):
        add_eye(body, right)
    for side in (1, -1):
        spine(body, (263, 257, 9 * side), (259, 245, 12 * side), 3.6)       # above the eye
    spine(body, (281, 246, 0), (277, 238, 0), 3.2)                           # before the crest
    for (px, py), (qx, qy) in (((524, 243), (527, 235)), ((571, 229), (574, 220)), ((655, 268), (662, 260))):
        spine(body, (px, py, 0), (qx, qy, 0), 4.0)                           # on the ridge of the back

    # The dorsal fin stands on the first part of the tail.
    foot, end = place(*top_of_tail(DORSAL_FROM, -1)), place(*top_of_tail(DORSAL_TO, -1))
    p_axis = unit(end - foot)
    q_axis = np.array([0, p_axis[2], -p_axis[1]])
    dorsal = model.bone("dorsal_fin_2", "rear", (foot + end) / 2)
    FINS["dorsal"].add_to(dorsal, foot, p_axis, q_axis, FINE_DENSITY, ATLAS.places["dorsal"], "dorsal", (1, 0, 0))
    # The pectorals are small, clear fans behind the head.
    root = place(367, 268, 16.5)
    for name, mirror in (("pectoral_right", False), ("pectoral_left", True)):
        fan = model.bone(name, "body", root * (-1 if mirror else 1, 1, 1))
        FINS["pectoral"].add_to(fan, root, (0, -1, 0.05), (0.60, -0.1, 0.80), FINE_DENSITY, ATLAS.places["pectoral"], "pectoral", (1, 0, -0.6), mirror=mirror, mirrored=mirror)

    # From afar: fewer rings and edges with the same places on the texture.
    for name in ("body", "rear", "tail"):
        model.far[name] = Mesh()
    head.add_to(model.far["body"], pairs((0, 3, 5, 6, 8, 9)), (0, 2, 4), far=True)
    trunk.add_to(model.far["body"], pairs((0, 2, 5, 6, 8, 10)), (0, 2, 3, 5), far=True)
    upper.add_to(model.far["rear"], pairs((0, 1, 3, 5)), (0, 1, 2, 3), far=True)
    lower.add_to(model.far["tail"], pairs((0, 1, 3, 5, 7)), (0, 1, 3), far=True)
    for right in (True, False):
        add_eye(model.far["body"], right, far=True)
    leaves(model)
    return model


# ---------------------------------------------------------------------------------------------
# Painting. `m` holds for each texel px, py and x in the side view, the distance along, and that from back and belly.

MAROON, RUST, AMBER, GOLD = (112, 42, 26), (164, 72, 26), (190, 104, 30), (244, 200, 74)
YELLOW, ORANGE, INK = (250, 210, 34), (218, 98, 28), (44, 24, 34)


def pearls(mask, period, radius, seed, stretch=1.0):
    """Round spots on a shaken honeycomb, in texels: 1 inside a spot, and how far each texel is from the nearest."""
    ys, xs = np.nonzero(mask)
    px, py = xs + 0.5, (ys + 0.5) / stretch
    row = np.floor(py / (0.87 * period))
    best = np.full(len(xs), np.inf)
    for dr in (-1, 0, 1):
        r = row + dr
        shift = 0.5 * (r % 2)
        col = np.floor(px / period - shift)
        for dc in (-1, 0, 1):
            c = col + dc
            cx = (c + shift + 0.5 + 0.34 * (paintkit.cell_random(c, r, seed) - 0.5)) * period
            cy = (r + 0.5 + 0.34 * (paintkit.cell_random(c, r, seed + 1) - 0.5)) * 0.87 * period
            best = np.minimum(best, np.hypot(px - cx, py - cy))
    return step(radius + 0.35, radius - 0.35, best)


def clouds(m, size, seed):
    return 0.6 * noise(m[:, 3] / size + 7, m[:, 4] / size + 3, seed) + 0.4 * noise(m[:, 3] / size * 2.3, m[:, 4] / size * 2.3, seed + 5)


def paint_head(m, mask):
    px, py, x, s, back, belly = m.T
    share = back / (back + belly)
    # the skull is ochre with pale dots, darker on the crest, orange below the cheek
    colour = ramp(share, [0, 0.16, 0.5, 0.8, 1], [(118, 62, 28), (142, 78, 28), (178, 102, 34), (204, 112, 38), (222, 140, 46)])
    colour = mix(colour, colour * 0.86, step(0.45, 0.75, clouds(m, 26, 3)) * 0.8)
    dots = pearls(mask, 4.3, 1.25, 11)
    colour = mix(colour, (248, 216, 120), 0.80 * dots * step(1.0, 0.84, share + 0.10 * (px > 300)))
    # the tube is dark violet, reddish above, with bluish white dots and a yellow mouth
    tube = step(262, 246, px + 0.25 * (py - 280))
    dark = ramp(share, [0, 0.35, 0.6, 1], [(112, 52, 42), (88, 42, 46), (50, 30, 48), (44, 28, 50)])
    big = pearls(mask, 4.8, 1.45, 23)
    dark = mix(dark, mix(np.broadcast_to((222, 214, 196), dark.shape), (222, 232, 244), step(0.2, 0.5, share)), 0.80 * big * step(0.04, 0.12, share))
    colour = mix(colour, dark, tube)
    colour = mix(colour, ramp(share, [0, 0.4, 1], [(136, 92, 44), (186, 142, 44), (222, 186, 48)]), 0.92 * step(124, 116, px))
    # red about the eye
    ring = np.hypot(px - EYE[0], (py - EYE[1]) * 1.05)
    colour = mix(colour, (176, 66, 34), 0.85 * step(21, 14, ring))
    # gill cover: a crease before the shoulder, a yellow blotch and an orange edge behind it
    crease = np.abs(px - (331 + 0.10 * (py - 260)))
    colour = mix(colour, (112, 48, 34), 0.75 * step(3.2, 1.0, crease) * step(242, 254, py))
    blotch = step(336, 339, px) * step(355, 351, px + 0.05 * (py - 270)) * step(251, 257, py)
    colour = mix(colour, mix(np.broadcast_to(YELLOW, colour.shape), (150, 96, 34), 0.6 * pearls(mask, 6.5, 1.0, 5)), 0.95 * blotch)
    colour = mix(colour, (222, 88, 26), 0.92 * step(352, 354, px) * step(250, 258, py))
    return colour


BARS = np.array([(390, 389), (404, 407), (421, 427), (441, 447), (460, 468), (481, 491), (503, 512), (527, 530)], float)  # at half height and at the belly


def paint_trunk(m, mask):
    px, py, x, s, back, belly = m.T
    share = back / (back + belly)
    colour = ramp(share, [0, 0.12, 0.35, 0.7, 1], [RUST, (184, 98, 26), (194, 112, 26), (204, 124, 32), (218, 142, 40)])
    colour = mix(colour, colour * 0.87, 0.8 * step(0.48, 0.72, clouds(m, 34, 31)))
    # lower down the spots run together in upright strokes
    dots = np.where(share < 0.62, pearls(mask, 4.5, 1.55, 41), pearls(mask, 4.5, 1.55, 41, 1.45))
    colour = mix(colour, mix(np.broadcast_to(GOLD, colour.shape), (252, 224, 118), step(0.45, 0.9, share)), 0.84 * dots)
    # bony rings: faint dark lines and a row of dark marks along the middle of the side
    ring = np.abs((px - 390) / 21.5 + 0.10 - 0.012 * (py - 300) - np.round((px - 390) / 21.5 + 0.10 - 0.012 * (py - 300)))
    colour = mix(colour, colour * 0.86, step(0.10, 0.03, ring) * step(500, 540, px))
    middle = np.interp(px, (390, 440, 540, 600, 660), (281, 293, 293, 300, 330))
    # neck and chest: orange with yellowish stripes above
    chest = np.maximum(step(560, 520, px + 0.35 * (py - 293)) * step(-2, 3, py - middle), step(500, 440, px) * step(0.10, 0.16, share))
    warm = ramp(share, [0, 0.5, 1], [(196, 88, 34), (212, 104, 48), (226, 126, 62)])
    where = np.clip((py - middle) / np.maximum(np.interp(px, (390, 450, 526, 545), (292, 328, 362, 360)) - middle, 6), -1.2, 1)
    centre = BARS[:, 0] + np.clip(where, -1.0, 1)[:, None] * (BARS[:, 1] - BARS[:, 0])
    off = np.abs(px[:, None] - centre)
    nearest = off.min(axis=1)
    warm = mix(warm, (236, 184, 92), 0.75 * step(5.0, 2.5, nearest) * step(0, -0.15, where))
    warm = mix(warm, (238, 176, 128), 0.55 * step(8.5, 6.0, nearest) * step(0, 0.2, where))
    colour = mix(colour, warm, chest)
    bars = step(np.interp(where, (0, 0.4, 1), (4.4, 5.6, 6.2)), np.interp(where, (0, 0.4, 1), (3.2, 4.4, 5.0)), nearest) * step(0.02, 0.10, where) * step(1.02, 0.95, where)
    late = step(470, 530, px)
    blue = ramp(where + 0.18 * late, [0.05, 0.4, 0.75, 1.1], [(186, 180, 220), (156, 172, 236), (112, 122, 210), (66, 54, 134)])
    colour = mix(colour, blue, 0.96 * bars)
    colour = mix(colour, (104, 40, 34), 0.8 * step(3.0, 2.0, nearest) * step(0.09, 0.05, np.abs(where + 0.03)) * (px < 545))
    # the ridge of the back is plain maroon with paler saddles
    edge = np.interp(px, (380, 440, 500, 560, 640, 690), (6, 11, 18, 21, 22, 12)) + 3 * (noise(px / 9, px * 0, 51) - 0.5)
    ridge = ramp(back / edge, [0, 0.5, 1], [(98, 36, 26), MAROON, (138, 56, 28)])
    ridge = mix(ridge, (204, 118, 88), 0.55 * step(0.62, 0.8, noise(px / 17, px * 0 + 0.5, 52)))
    colour = mix(colour, ridge, 0.95 * step(edge + 1.5, edge - 1.5, back))
    # yellow keel, the last dark blotch and the yellow vent
    colour = mix(colour, YELLOW, 0.95 * step(6.5, 4.0, belly) * step(395, 420, px))
    blotch = np.hypot((px - 652 - 0.2 * (358 - py)) / 8.5, (py - 359) / 14)
    colour = mix(colour, (66, 44, 104), 0.92 * step(1.05, 0.80, blotch))
    colour = mix(colour, (252, 226, 24), 0.95 * step(658, 662, px) * step(17, 13, belly))
    paler = step(664, 684, px + 0.10 * (py - 340)) * step(edge, edge + 5, back) * step(15, 19, belly)
    return mix(colour, (228, 128, 66), 0.85 * paler)


def paint_tail(m, mask):
    px, py, x, s, back, belly = m.T
    share = back / (back + belly)
    cloud = clouds(m, 24, 61)
    colour = ramp(share, [0, 0.3, 0.62, 0.85, 1], [(196, 80, 26), (222, 98, 26), (240, 146, 34), (232, 116, 28), (206, 74, 28)])
    colour = mix(colour, (252, 188, 48), 0.85 * step(0.50, 0.66, cloud) * step(0.36, 0.50, share) * step(0.96, 0.80, share))
    colour = mix(colour, (230, 134, 74), 0.75 * step(62, 6, s) * step(0.2, 0.5, cloud + 0.3 * step(20, 0, s)))
    ring = s / 15.0 - np.round(s / 15.0)
    colour = mix(colour, colour * 0.86, 0.85 * step(0.13, 0.05, np.abs(ring)))
    colour = mix(colour, (122, 40, 24), 0.8 * (np.hypot(ring * 15 / 2.2, (share - 0.34) * (back + belly) / 2.2) < 1) * (s < 260))
    # the back is dark with fine pale dots
    edge = np.interp(s, (0, 25, 120, 250, 330), (6, 13, 13, 9, 8)) + 2 * (noise(s / 7, s * 0, 71) - 0.5)
    band = step(edge + 1.2, edge - 1.2, back)
    dark = mix(np.broadcast_to((74, 34, 26), colour.shape), (236, 196, 108), 0.72 * pearls(mask, 4.4, 1.15, 81))
    colour = mix(colour, dark, 0.95 * band)
    # a black and white mark where the dorsal fin begins
    mark = np.hypot((s - 20) / 9, back / 11)
    colour = mix(colour, (26, 20, 26), 0.95 * step(1.1, 0.9, mark))
    colour = mix(colour, (238, 236, 226), 0.95 * step(0.42, 0.30, np.hypot((s - 20) / 9, (back - 5.5) / 11)))
    # the tip is nearly black
    tip = step(262, 335, s + 14 * (cloud - 0.5) - 26 * (share - 0.5))
    return mix(colour, mix(np.broadcast_to((58, 30, 28), colour.shape), (112, 62, 44), 0.6 * step(0.12, 0.3, np.abs(ring)) * step(0.4, 0.7, cloud)), tip)


def paint_eye(m, mask):
    x, y = m.T
    r = np.hypot(x, y)
    turn = np.arctan2(y, x)
    colour = ramp(r, [0.34, 0.42, 0.62, 0.85, 1], [(250, 176, 70), (232, 112, 40), (206, 74, 32), (156, 50, 30), (126, 44, 30)])
    colour = mix(colour, (116, 34, 26), 0.75 * (np.cos(8 * turn) > 0.45) * step(0.46, 0.56, r))
    colour = mix(colour, (16, 14, 22), step(0.38, 0.33, r))
    return mix(colour, (210, 220, 230), 0.9 * (np.hypot(x + 0.10, y - 0.17) < 0.09))


def paint_leaf(m, name, mask):
    """Dark edge, dusky red blade paler along its middle, black stalk with white dots."""
    along, side = m.T
    length, width, stalk, _ = LEAVES[name]
    y = side * width / 2
    belly, tail = name == "leaf_belly", name == "leaf_tail"
    wide = np.interp(along, [0, 0.04, stalk - 0.02, stalk + 0.16, stalk + 0.38, 0.93, 1.0], np.array([0.34, 0.27, 0.20, 0.60, 0.94, 0.90, 0.55]) * width / 2)
    wide = np.maximum(wide, 2.3 if not tail else 1.4)
    # the end is notched in the larger leaves
    end = 0.985 - (0 if name in ("leaf_crown", "leaf_tail") else 0.07 * step(0.45, 0.0, np.abs(side - 0.12)))
    shown = (np.abs(y) < wide) & (along < end)
    rim = np.minimum(wide - np.abs(y), (end - along) * length)
    blade = ramp(along, [stalk, stalk + 0.2, 0.8, 1], [(124, 48, 32), (162, 68, 54), (172, 82, 74), (140, 58, 52)])
    if belly or tail:
        blade = blade * (0.80, 0.76, 0.78)
    blade = mix(blade, blade * 1.16 + 6, 0.8 * step(0.34 * width / 2, 0.1 * width / 2, np.abs(y + 0.05 * width)))
    blade = mix(blade, blade * 0.82, 0.7 * step(0.55, 0.75, noise(along * length / 9, y / 5, 91)))
    colour = mix(blade, (46, 20, 24), 0.94 * step(2.6, 1.6, rim))
    foot = step(stalk + 0.03, stalk - 0.03, along)
    beads = np.abs((along * length / 7.0 + 0.12 * y) % 1 - 0.5) < 0.21
    pole = np.broadcast_to((34, 22, 28), colour.shape)
    pole = mix(pole, (236, 224, 178), 0.88 * beads * (not belly))
    colour = mix(colour, pole, foot)
    # a small side leaf at the end of the stalk of the leaves on the hump
    if name == "leaf_hump":
        twig = np.hypot((along - 0.43) * length / 10, (y - 8.0) / 4.2)
        link = (np.abs(along - 0.37) * length < 3.0) & (y > 0) & (y < 8)
        extra = (twig < 1) | link
        colour[extra & ~shown] = mix(np.broadcast_to((150, 62, 48), colour.shape), (46, 20, 24), step(0.5, 0.75, twig))[extra & ~shown]
        shown = shown | extra
    return colour, shown


def paint_fin(name, colour, alpha):
    shape = FINS[name]
    w, h = shape.size(FINE_DENSITY)
    x, y = ATLAS.places[name]
    ys, xs = np.mgrid[0:h, 0:w]
    p = shape.low[0] + (xs + 0.5) / FINE_DENSITY
    q = shape.high[1] - (ys + 0.5) / FINE_DENSITY
    lie = FinMap(p, q, shape.rays)
    near = np.minimum(lie.across, 1 - lie.across) * lie.gap * FINE_DENSITY  # texels from the nearest ray
    # The membrane is clear in life: beyond its foot only the rays are drawn, and the edge that joins them.
    ray = near < 0.80
    if name == "dorsal":
        tint = ramp(lie.along, [0, 0.12, 0.22, 0.5, 1], [(40, 26, 24), (74, 44, 26), (206, 182, 60), (222, 190, 96), (232, 214, 150)])
        shown = lie.inside & (lie.along < 1.0) & (ray | (lie.along < 0.30))
    else:
        tint = ramp(lie.along, [0, 0.4, 1], [(214, 132, 52), (232, 178, 92), (242, 214, 150)])
        tint = mix(tint, tint * 0.80, 0.7 * (near < 0.7))
        shown = lie.inside & (lie.along < 1.0) & (ray | (lie.along < 0.45))
    foot = (q < 0.006) & (p > shape.rays[0, 0, 0]) & (p < shape.rays[-1, 0, 0])
    tint[foot] = (40, 26, 24) if name == "dorsal" else (206, 116, 46)
    shown |= foot
    box = (slice(y, y + h), slice(x, x + w))
    part, _ = paintkit.bleed(tint * shown[..., None], shown, 1)
    colour[box], alpha[box] = part, shown


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    faces = model.faces()
    for name, painter in (("head", paint_head), ("trunk", paint_trunk), ("rear", paint_tail), ("tail", paint_tail), ("eye", paint_eye)):
        mask, m = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(m[mask], mask)
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = wide & ~alpha
        colour[fresh], alpha[fresh] = part[fresh], True
    for name in LEAVES:
        mask, m = paintkit.bake(faces, name, WIDTH, HEIGHT)
        tint, shown = paint_leaf(m[mask], name, mask)
        ys, xs = np.nonzero(mask)
        colour[ys, xs], alpha[ys, xs] = tint, shown
    for name in FINS:
        paint_fin(name, colour, alpha)
    for name, (top, low) in {"plain": ((188, 72, 34), (150, 78, 32)), "spine": ((92, 40, 28), (140, 62, 30)), "mouth": ((96, 62, 40), (70, 40, 36))}.items():
        x, y = ATLAS.places[name]
        colour[y:y + 11, x:x + 11], alpha[y:y + 11, x:x + 11] = ramp(np.linspace(0, 1, 11), [0, 1], [top, low])[:, None], True
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The armour hardly bends: the fins drive the animal, the tail only drifts.

BONES = ("root", "body", "rear", "tail", "dorsal_fin_2", "pectoral_left", "pectoral_right")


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

    def finish(name, clip):
        for bone in BONES:
            if "rotation" not in clip.bones.get(bone, {}):
                clip.hold(bone, "rotation", (0, 0, 0))
        for bone in ("root", "body"):
            if "position" not in clip.bones[bone]:
                clip.hold(bone, "position", (0, 0, 0))
        clips[name] = clip

    # Hovering: it rocks a little in the swell.
    idle = animkit.Clip(3.0, 60)
    idle.rotate("body", lambda phase: (1.6 * sine(phase), 0.8 * sine(phase, 1, 60), 1.8 * sine(phase, 1, 100)))
    idle.track("body", "position", lambda phase: (0, 0.035 * sine(phase, 1, 40), 0))
    idle.rotate("rear", lambda phase: (-1.5 + 1.6 * sine(phase, 1, 70), 2.0 * sine(phase, 1, 90), 0))
    idle.rotate("tail", lambda phase: (-3.0 + 3.2 * sine(phase, 1, 125), 3.6 * sine(phase, 1, 150), 0))
    flutter(idle, 5, 13, 18)
    finish("idle", idle)

    # Under way: stretched a little more, the tail trailing.
    swim = animkit.Clip(2.0, 40)
    swim.rotate("body", lambda phase: (1.0 + 0.8 * sine(phase), 0.8 * sine(phase), 1.0 * sine(phase, 1, 90)))
    swim.track("body", "position", lambda phase: (0, 0.02 * sine(phase, 1, 60), 0))
    swim.rotate("rear", lambda phase: (3.0 + 0.8 * sine(phase, 1, 60), 2.0 * sine(phase, 1, 70), 0))
    swim.rotate("tail", lambda phase: (2.0 + 1.6 * sine(phase, 1, 110), 3.8 * sine(phase, 1, 140), 0))
    flutter(swim, 10, 16, 20)
    finish("swim", swim)

    # Fleeing: the whole animal nearly straight, and still no more than its fins can do.
    dart = animkit.Clip(1.0, 20)
    dart.rotate("body", lambda phase: (3.0 + 0.8 * sine(phase, 2), 1.6 * sine(phase, 2), 1.4 * sine(phase, 1)))
    dart.rotate("rear", lambda phase: (8.0, 3.6 * sine(phase, 2, 60), 0))
    dart.rotate("tail", lambda phase: (2.0 + 1.0 * sine(phase, 2, 90), 6.5 * sine(phase, 2, 125), 0))
    flutter(dart, 10, 22, 8, 22)
    finish("dart", dart)

    # Out of the water it lies on its side; only the tail can beat.
    flop = animkit.Clip(1.2, 36)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (-1.1, 0.20 + 0.05 * abs(sine(phase, 1)), 0))
    flop.rotate("body", lambda phase: (2.0 * sine(phase, 1, 40), 3.5 * sine(phase, 2), 0))
    flop.rotate("rear", lambda phase: (3.0 * sine(phase, 1), 8.0 * sine(phase, 2, 50), 0))
    flop.rotate("tail", lambda phase: (6.0 * sine(phase, 1, 40), 13.0 * sine(phase, 2, 105), 0))
    flutter(flop, 5, 8, 8, 10)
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
