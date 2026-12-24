"""Olm (Proteus anguinus): model, texture and animations.

    python tools/species/olm.py            writes the three asset files
    python tools/species/olm.py --layout   writes a texture that shows the layout instead

A white olm of 24 cm from the snout to the tip of the tail at real size: 16 units to the block, so 3.84 units. Lengths
below are `d`, units behind the snout; heights are `y` above the ground, on which it stands. Proportions follow
photographs of living animals, measured along the curve of the body: gills at 14 % of the length, front legs at 18 %,
hind legs at 69 %, trunk 7 % wide. The head is flat and pear-shaped, with a snout cut off square. It has three toes in
front and two behind, and no eyes: skin has grown over them.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, segment_distance, step

NAME = "olm"
WIDTH, HEIGHT = 512, 128
DENSITY = 130       # texels per unit: a texel is about half a millimetre
FOOT_DENSITY = 230
GILL_DENSITY = 200
LENGTH = 3.84


def z(d):
    return d - LENGTH / 2


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape. A half ring has seven points, from the middle of the back to the middle of the belly; the fourth is the widest,
# and on the head the edge of the upper jaw. Where points coincide the face between them vanishes.

POINTS, LIP = 7, 3
FLESH = 3.75        # here the flesh of the tail ends and only its fin goes on
OUTLINE = Profile(("top", "bot", "w"), [
    (0.18, 0.238, 0.070, 0.098), (0.32, 0.268, 0.057, 0.134), (0.455, 0.284, 0.050, 0.157), (0.56, 0.280, 0.053, 0.118),
    (0.68, 0.291, 0.047, 0.128), (1.00, 0.302, 0.044, 0.136), (1.76, 0.305, 0.044, 0.140), (2.14, 0.302, 0.046, 0.137), (2.50, 0.296, 0.050, 0.125),
    (2.67, 0.291, 0.054, 0.114), (2.84, 0.283, 0.066, 0.092), (3.16, 0.266, 0.090, 0.060), (3.48, 0.238, 0.112, 0.034), (FLESH, 0.196, 0.150, 0.007),
    (LENGTH, 0.174, 0.172, 0.0)])
MOUTH_SHAPE = np.array([(0.55, 0.045), (0.92, 0.30), (1.0, 0.70), (0.80, 0.94), (0.42, 1.0)])
HEAD_SHAPE = np.array([(0.50, 0.045), (0.86, 0.24), (1.0, 0.58), (0.88, 0.83), (0.46, 0.97)])
TRUNK_SHAPE = np.array([(0.41, 0.045), (0.76, 0.18), (1.0, 0.56), (0.88, 0.83), (0.48, 0.97)])
TAIL_SHAPE = np.array([(0, 0), (0.78, 0.24), (1.0, 0.54), (0.82, 0.78), (0, 1)])

# The head before the corner of the mouth: d, top, edge of the upper jaw, half width; and how far the corners lie back.
SNOUT = [(0.0, 0.183, 0.128, 0.074, 0.036), (0.070, 0.206, 0.124, 0.086, 0.012)]
MOUTH = len(SNOUT)      # the ring at the corner of the mouth
# The lower jaw: d, edge, chin, half width, how far the corners lie back.
JAW = [(0.010, 0.1275, 0.101, 0.068, 0.034), (0.074, 0.1225, 0.084, 0.081, 0.012), (0.185, 0.1185, 0.068, 0.094, 0.0)]

# The chain that bends, from the neck to the tip of the tail, and where each bone begins.
CHAIN = ("body", "trunk", "trunk_2", "trunk_3", "trunk_4", "rear", "tail", "tail_2", "tail_tip")
NECK = 0.56
JOINTS = (1.00, 1.38, 1.76, 2.14, 2.50, 2.84, 3.16, 3.48)
NODES = np.array([NECK, *JOINTS, LENGTH])
STRETCH = {"head": (0.18, 0.32, 0.455, NECK), "body": (NECK, 0.68, 1.00), "rear": (2.50, 2.67, 2.84), "tail_tip": (3.48, FLESH),
           **{name: (NODES[i], NODES[i + 1]) for i, name in enumerate(CHAIN) if name.startswith("trunk") or name in ("tail", "tail_2")}}
FAR = {**STRETCH, "head": (0.18, 0.455, NECK), "body": (NECK, 1.00), "rear": (2.50, 2.84)}
PLACES = sorted({d for stations in STRETCH.values() for d in stations})


def middle(d):
    return float(OUTLINE("top", d) + OUTLINE("bot", d)) / 2


BODY_PIVOT = (NECK + JOINTS[0]) / 2
PIVOT = {"root": (0, 0.17, 0), "body": (0, 0.17, z(BODY_PIVOT)), "head": (0, 0.165, z(NECK)), "jaw": (0, 0.118, z(0.18)),
         **{name: (0, middle(d), z(d)) for name, d in zip(CHAIN[1:], JOINTS)}}

# How high the thin fin of the tail stands above and below the flesh.
FOLD = {"fin_top": ([2.58, 2.84, 3.16, 3.48, FLESH, 3.80, 3.825, LENGTH], [0.0, 0.017, 0.036, 0.047, 0.050, 0.040, 0.026, 0.0]),
        "fin_bot": ([2.86, 3.00, 3.16, 3.48, FLESH, 3.80, 3.825, LENGTH], [0.0, 0.014, 0.024, 0.036, 0.044, 0.036, 0.023, 0.0])}
FOLD_ROOM, FOLD_ROOT = 0.054, 0.033

# Legs of the right side: shoulder, elbow, wrist, direction of the foot; thickness there; angles and lengths of the toes
# from the wrist.
LEGS = {"front": dict(joints=[(0.100, 0.135, z(0.685)), (0.232, 0.128, z(0.735)), (0.270, 0.024, z(0.650))], heading=(0.42, 0, -1), radii=(0.031, 0.0245, 0.0180),
                      toes=[(-40, 0.062), (0, 0.082), (36, 0.060)], parent="body"),
        "hind": dict(joints=[(0.082, 0.120, z(2.675)), (0.190, 0.118, z(2.620)), (0.232, 0.022, z(2.690))], heading=(1, 0, -0.50), radii=(0.027, 0.0205, 0.0150),
                     toes=[(-17, 0.066), (19, 0.060)], parent="rear")}
FOOT_BACK, FOOT_LONG, FOOT_WIDE = 0.018, 0.092, 0.050

# The gills of the right side: root, direction, length. Each is two sheets that meet in its stem like an open book.
GILLS = [((0.118, 0.236, z(0.500)), (0.62, 0.74, 0.56), 0.170), ((0.136, 0.200, z(0.505)), (0.78, 0.22, 0.66), 0.185), ((0.126, 0.160, z(0.500)), (0.70, -0.26, 0.70), 0.150)]
GILL_WIDE = 0.060
GILL_ROOT = 0.030

LAYOUT = {"skin": (2, 1), "fin_top": (2, 66), "fin_bot": (2, 80), "jaw": (174, 66), "nose": (204, 66), "mouth": (230, 66),
          "front_upper": (246, 66), "front_lower": (272, 66), "front_foot": (302, 66), "hind_upper": (246, 98), "hind_lower": (272, 98), "hind_foot": (302, 98),
          "gill_0": (336, 66), "gill_1": (384, 66), "gill_2": (432, 66)}


# ---------------------------------------------------------------------------------------------

def section(d):
    top, bot, w = (float(OUTLINE(name, d)) for name in ("top", "bot", "w"))
    shares = [np.interp(d, [0.18, 0.32], [1, 0]), np.interp(d, [0.18, 0.32, 0.455, 0.68], [0, 1, 1, 0]), np.interp(d, [2.50, 3.16], [0, 1])]
    shape = MOUTH_SHAPE * shares[0] + HEAD_SHAPE * shares[1] + TAIL_SHAPE * shares[2] + TRUNK_SHAPE * (1 - sum(shares))
    return np.array([(fx * w, top - fy * (top - bot), z(d)) for fx, fy in [(0, 0), *shape, (0, 1)]])


def snout_ring(d, top, lip, w, back):
    ring = np.array([(fx * w, top - fy * (top - lip), z(d)) for fx, fy in [(0, 0), (0.60, 0.07), (0.95, 0.46), (1.0, 1.0)]]
                    + [(0.66 * w, lip + 0.006, z(d)), (0.33 * w, lip + 0.009, z(d)), (0, lip + 0.010, z(d))])
    ring[:, 2] += back * (ring[:, 0] / w) ** 3     # cut off square, with round corners, when seen from above
    return ring


class Skin:
    """The rings of head, trunk and tail, unrolled into one strip, which both sides show."""

    def __init__(self):
        self.rings = [snout_ring(*ring) for ring in SNOUT] + [section(d) for d in PLACES]
        self.loft = Loft(self.rings, DENSITY, anchor=LIP)
        outer = np.concatenate([flat[:LIP + 1] if i < MOUTH else flat for i, flat in enumerate(self.loft.flat)])
        self.flat = [flat - outer.min(axis=0) + LAYOUT["skin"] for flat in self.loft.flat]
        self.index = {round(float(d), 4): i + MOUTH for i, d in enumerate(PLACES)}
        self.arc = [np.concatenate([[0], np.cumsum(np.hypot(*np.diff(ring[:, :2], axis=0).T))]) for ring in self.rings]
        for i in range(MOUTH):      # as if the mouth were closed, so that the shading runs on
            self.arc[i] = np.concatenate([self.arc[i][:LIP + 1], self.arc[i][LIP] + np.array([0.03, 0.06, 0.10])])

    def at(self, d):
        return self.index[round(float(d), 4)]

    def attrs(self, i, k):
        x, y, depth = self.rings[i][k]
        return depth - z(0), self.arc[i][k], self.arc[i][k] / self.arc[i][-1], y, x

    def add(self, mesh, rows, points, far=False):
        for a, b in zip(rows, rows[1:]):
            centre = (0, np.mean([self.rings[i][[0, -1], 1].mean() for i in (a, b)]), self.rings[a][0, 2] / 2 + self.rings[b][0, 2] / 2)
            for k, m in zip(points, points[1:]):
                corners = [(a, k), (b, k), (b, m), (a, m)]
                for side in (1, -1):
                    mesh.add([self.rings[i][j] * (side, 1, 1) for i, j in corners], [self.flat[i][j] for i, j in corners], inside=centre,
                             island="skin", attrs=[self.attrs(i, j) for i, j in corners], mirrored=far or side < 0)

    def sleeve(self, mesh, d):
        """Moves with the hind part and fills the gap that opens on the outside of a bend. Its front edge lies on a circle
        round the joint, so that it does not stick out on the inside."""
        i = self.at(d)
        ring = self.rings[i]
        centre, w = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]]), ring[LIP, 0]
        reach = min(0.012 + 0.50 * w, 0.95 * w)
        inner = (ring - centre) * (0.90, 0.97, 1) + centre - (0, 0, reach)
        points = (0, 1, 2, 3, 4, 6) if ring[1, 0] > 0 else (0, 2, 4, 6)
        for k, m in zip(points, points[1:]):
            near = [self.flat[i][k], self.flat[i][m]]
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[m], inner[m])], [near[0] + (reach * DENSITY, 0), near[0], near[1], near[1] + (reach * DENSITY, 0)],
                         inside=centre, island="skin", mirrored=True)


def mouth_uv(across, depth):
    x, y = LAYOUT["mouth"]
    return x + 1.5 + across * 9, y + 1.5 + depth * 20


def add_mouth(head, skin):
    """The palate and the back of the mouth."""
    end = skin.rings[MOUTH]
    for a in range(MOUTH):
        for side in (1, -1):
            corners = []
            for i, j in ((a, 6), (a + 1, 6), (a + 1, LIP), (a, LIP)):
                corners.append(skin.rings[i][j] if i < MOUTH or j == LIP else np.array([0, end[LIP, 1] + 0.010, end[0, 2]]))
            head.add([p * (side, 1, 1) for p in corners], [mouth_uv(j, i / MOUTH) for i, j in ((a, 0), (a + 1, 0), (a + 1, 1), (a, 1))], outward=(0, -1, 0), island="mouth")
    head.add([end[LIP], end[LIP] * (-1, 1, 1), end[5] * (-1, 1, 1), end[5]], [mouth_uv(0, 1), mouth_uv(1, 1), mouth_uv(1, 0.92), mouth_uv(0, 0.92)], outward=(0, 0, -1), island="mouth")


def add_nose(head, skin, far=False):
    x, y = LAYOUT["nose"]
    ring = skin.rings[0]
    for side in (1, -1):
        points = [ring[k] * (side, 1, 1) for k in (0, 1, 2, 3)] + [np.array([0, ring[LIP, 1], ring[0, 2]])]
        uvs = [(x + 11 + p[0] * DENSITY, y + 2 + (ring[0, 1] - p[1]) * DENSITY) for p in points]
        attrs = [(p[0], p[1]) for p in points]
        for corners in ((0, 1, 3, 4),) if far else ((0, 1, 4), (1, 2, 3, 4)):
            head.add([points[k] for k in corners], [uvs[k] for k in corners], outward=(0, 0, -1), island="nose", attrs=[attrs[k] for k in corners], mirrored=far)


class JawSkin:
    def __init__(self):
        self.rings = []
        for d, lip, chin, w, back in JAW:
            ring = np.array([(w, lip, z(d)), (0.76 * w, chin + 0.14 * (lip - chin), z(d)), (0, chin, z(d))])
            ring[:, 2] += back * (ring[:, 0] / w) ** 3
            self.rings.append(ring)
        self.loft = Loft(self.rings, DENSITY, anchor=0)
        self.flat = [flat - self.loft.bounds()[0] + LAYOUT["jaw"] for flat in self.loft.flat]

    def add(self, mesh, rows, far=False):
        for a, b in zip(rows, rows[1:]):
            for k in (0, 1):
                corners = [(a, k), (b, k), (b, k + 1), (a, k + 1)]
                for side in (1, -1):
                    mesh.add([self.rings[i][j] * (side, 1, 1) for i, j in corners], [self.flat[i][j] for i, j in corners], outward=(0.4 * side, -1, 0), island="jaw",
                             attrs=[(self.rings[i][j][2] - z(0), self.loft.girth[i][j]) for i, j in corners], mirrored=far or side < 0)
            if not far:     # the floor of the mouth
                mesh.add([self.rings[i][0] * (s, 1, 1) - (0, 0.003, 0) for i, s in ((a, 1), (b, 1), (b, -1), (a, -1))],
                         [mouth_uv(s, 0.1 + 0.9 * i / 2) for i, s in ((a, 0), (b, 0), (b, 1), (a, 1))], outward=(0, 1, 0), island="mouth")
        front = self.rings[0]
        shift = np.array((1.5, 0))
        if far:
            mesh.add([front[0], front[0] * (-1, 1, 1), front[1] * (-1, 1, 1), front[1]], [self.flat[0][k] + shift for k in (0, 0, 1, 1)], outward=(0, 0, -1), island="jaw", mirrored=True)
            return
        for side in (1, -1):
            mesh.add([p * (side, 1, 1) for p in front] + [front[0] * (0, 1, 1) - (0, 0, JAW[0][4])], [self.flat[0][k] + shift for k in (0, 1, 1, 0)], outward=(0, 0, -1), island="jaw", mirrored=True)


class Leg:
    """Two four-sided pieces and a foot, given for the right side."""

    def __init__(self, name):
        self.name, spec = name, LEGS[name]
        self.joints, self.radii, self.toes = np.array(spec["joints"]), spec["radii"], spec["toes"]
        self.heading, self.parent = unit(spec["heading"]), spec["parent"]
        self.across = np.cross(self.heading, (0, 1, 0))
        self.wrist = self.joints[2] * (1, 0, 1)
        self.sole = self.wrist + 0.022 * self.heading       # what stands still while the animal walks

    def ring(self, centre, axis, radius):
        """Above, before, below and behind the bone."""
        ahead = unit(np.cross(axis, (0, 1, 0))) * (1 if np.cross(axis, (0, 1, 0))[2] < 0 else -1)
        above = np.cross(ahead, axis)
        above = above * np.sign(above[1] or 1)
        return np.array([centre + radius * v for v in (above, ahead, -above, -ahead)])

    def tube(self, mesh, piece, rings, side, share, far):
        x, y = LAYOUT[f"{self.name}_{piece}"]
        wide = max(np.linalg.norm(ring[0] - ring[1]) for ring, _ in rings)
        for (a, ta), (b, tb) in zip(rings, rings[1:]):
            for k, m in ((0, 2), (1, 3)) if far else ((0, 1), (1, 2), (2, 3), (3, 4)):
                corners = [(a, ta, k), (b, tb, k), (b, tb, m), (a, ta, m)]
                mesh.add([ring[j % 4] * (side, 1, 1) for ring, _, j in corners], [(x + j * wide * DENSITY, y + t * DENSITY) for _, t, j in corners],
                         inside=(np.mean([a, b], axis=(0, 1)) * (side, 1, 1)), island=f"{self.name}_{piece}", attrs=[(j / 4, share + t) for _, t, j in corners], mirrored=far or side < 0)

    def add(self, upper, lower, side, far=False):
        shoulder, elbow, wrist = self.joints
        r0, r1, r2 = self.radii
        way, down = unit(elbow - shoulder), unit(wrist - elbow)
        long, short = np.linalg.norm(elbow - shoulder), np.linalg.norm(wrist - elbow)
        self.tube(upper, "upper", [(self.ring(shoulder, way, r0), 0), (self.ring(elbow, way, r1 * 0.96), long)], side, 0, far)
        # The elbow is a blunt cone round the joint, which closes the bend from outside.
        knob = [] if far else [(self.ring(elbow - 0.85 * r1 * down, down, 0.35 * r1), 0)]
        self.tube(lower, "lower", knob + [(self.ring(elbow, down, r1), 0.85 * r1), (self.ring(wrist, down, r2), 0.85 * r1 + short)], side, long, far)
        self.foot(lower, side, far)

    def foot(self, mesh, side, far):
        """A sheet with a low ridge along its middle; the texture cuts the toes out of it."""
        x, y = LAYOUT[f"{self.name}_foot"]

        def point(p, q):
            height = 0.0015 + np.interp(p, [-FOOT_BACK, 0.02, FOOT_LONG], [0.022, 0.016, 0.004]) * (1 - abs(q) / FOOT_WIDE * (0.4 if far else 0.95))
            return (self.wrist + p * self.heading + q * self.across + (0, height, 0)) * (side, 1, 1), (x + (p + FOOT_BACK) * FOOT_DENSITY, y + (q + FOOT_WIDE) * FOOT_DENSITY), (p, q)
        for halves in ([(-FOOT_WIDE, FOOT_WIDE)] if far else [(-FOOT_WIDE, 0), (0, FOOT_WIDE)]):
            quad = [point(p, q) for p, q in ((-FOOT_BACK, halves[0]), (FOOT_LONG, halves[0]), (FOOT_LONG, halves[1]), (-FOOT_BACK, halves[1]))]
            mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(0, 1, 0), island=f"{self.name}_foot", attrs=[a for _, _, a in quad], mirrored=far or side < 0)


LIMBS = {name: Leg(name) for name in LEGS}


def add_gills(mesh, side, far=False):
    """The two halves of a tuft stand at an angle, so that it is seen from above as well as from the side."""
    for index, (root, way, long) in enumerate(GILLS):
        if far and index == 2:
            continue
        x, y = LAYOUT[f"gill_{index}"]
        root, way = np.array(root), unit(way)
        level = unit(np.cross(way, (0, 1, 0)))
        level = level * (1 if level[2] < 0 else -1)     # ahead
        high = np.cross(way, level)
        high = high * np.sign(high[1])
        halves = {1: unit(0.95 * high + 0.35 * level), -1: unit(-0.55 * high - 0.85 * level)}
        if far:
            halves = {1: unit(high + level), -1: -unit(high + level)}
        for sign, across in halves.items():
            quad = [(p, q) for p, q in ((-GILL_ROOT, 0), (long, 0), (long, GILL_WIDE), (-GILL_ROOT, GILL_WIDE))]
            mesh.add([(root + p * way + q * across) * (side, 1, 1) for p, q in quad], [(x + (p + GILL_ROOT) * GILL_DENSITY, y + (GILL_WIDE + sign * q) * GILL_DENSITY) for p, q in quad],
                     outward=(0, 1, 0), island=f"gill_{index}", attrs=[(p, sign * q) for p, q in quad], mirrored=far or side < 0)


def add_fold(mesh, island, stations, far=False):
    """The thin fin of the tail; the texture cuts its outline."""
    x, y = LAYOUT[island]
    upper = island == "fin_top"
    start = FOLD[island][0][0]
    for a, b in zip(stations, stations[1:]):
        quad = []
        for d, out in ((a, 0), (b, 0), (b, 1), (a, 1)):
            flesh = float(OUTLINE("top" if upper else "bot", d))
            h = min(FOLD_ROOM, float(np.interp(d, *FOLD[island])) + 0.012 if d < FLESH else FOLD_ROOM) if out else -min(FOLD_ROOT, 0.5 * float(OUTLINE("top", d) - OUTLINE("bot", d)) + (0.010 if d >= FLESH else 0))
            quad.append(((0, flesh + (h if upper else -h), z(d)), (x + 1 + (d - start) * DENSITY, y + 1 + ((FOLD_ROOM - h) if upper else (h + FOLD_ROOT)) * DENSITY), (d, h)))
        mesh.add([q[0] for q in quad], [q[1] for q in quad], outward=(1, 0, 0), island=island, attrs=[q[2] for q in quad], mirrored=far)


FOLDS = {"rear": (("fin_top", (2.58, 2.84)),), "tail": (("fin_top", (2.84, 3.16)), ("fin_bot", (2.86, 3.16))), "tail_2": (("fin_top", (3.16, 3.48)), ("fin_bot", (3.16, 3.48))),
         "tail_tip": (("fin_top", (3.48, FLESH, LENGTH)), ("fin_bot", (3.48, FLESH, LENGTH)))}


def build():
    model, skin, chin = Model(NAME, WIDTH, HEIGHT), Skin(), JawSkin()
    model.bone("root", None, PIVOT["root"])
    parent = "root"
    for name in CHAIN:
        model.bone(name, parent, PIVOT[name])
        parent = name
    model.bone("head", "body", PIVOT["head"])
    model.bone("jaw", "head", PIVOT["jaw"])
    for side, sign in (("right", 1), ("left", -1)):
        model.bone(f"gills_{side}", "head", np.array(GILLS[1][0]) * (sign, 1, 1))
        for limb in LIMBS.values():
            model.bone(f"{limb.name}_leg_{side}", limb.parent, limb.joints[0] * (sign, 1, 1))
            model.bone(f"{limb.name}_leg_{side}_lower", f"{limb.name}_leg_{side}", limb.joints[1] * (sign, 1, 1))
    far = model.far
    for name in model.bones:
        if name != "root":
            far[name] = Mesh()

    skin.add(model.mesh("head"), range(MOUTH + 1), range(LIP + 1))
    skin.add(far["head"], (0, MOUTH), (0, 2, LIP), far=True)
    for name, stations in STRETCH.items():
        skin.add(model.mesh(name), [skin.at(d) for d in stations], range(POINTS))
        skin.add(far[name], [skin.at(d) for d in FAR[name]], (0, 2, 4, 6), far=True)
    for name, joint in zip(("body", *CHAIN[1:]), (NECK, *JOINTS)):
        skin.sleeve(model.mesh(name), joint)
    add_mouth(model.mesh("head"), skin)
    add_nose(model.mesh("head"), skin), add_nose(far["head"], skin, far=True)
    chin.add(model.mesh("jaw"), range(3)), chin.add(far["jaw"], (0, 2), far=True)
    for name, folds in FOLDS.items():
        for island, stations in folds:
            add_fold(model.mesh(name), island, stations)
            if name != "rear":
                add_fold(far[name], island, stations, far=True)
    for side, sign in (("right", 1), ("left", -1)):
        add_gills(model.mesh(f"gills_{side}"), sign), add_gills(far[f"gills_{side}"], sign, far=True)
        for limb in LIMBS.values():
            bone = f"{limb.name}_leg_{side}"
            limb.add(model.mesh(bone), model.mesh(f"{bone}_lower"), sign)
            limb.add(far[bone], far[f"{bone}_lower"], sign, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. `d` runs along the animal, `s` is the way round it from the middle of the back, and `g` the share of that way,
# 0 on the back and 1 on the belly. The game lights flanks and belly weakly, so they are painted bright.

GROOVES = (0.74, 2.62, 26)      # the grooves between the ribs: first, last, how many


def grain(u, v, seed):
    return cell_random(np.floor(u * DENSITY), np.floor(v * DENSITY), seed) - 0.5


def bump(x, centre, width):
    """1 at the centre, 0 further off than the width."""
    return step(width, 0, np.abs(x - centre))


def paint_skin(attrs):
    d, s, g, y, _ = attrs.T
    colour = ramp(g, [0, 0.22, 0.45, 0.62, 0.85, 1.0], [(234, 207, 190), (242, 215, 201), (255, 229, 219), (255, 230, 222), (255, 227, 221), (252, 218, 213)])
    cloud = 0.6 * noise(d / 0.16, s / 0.10, 11) + 0.4 * noise(d / 0.055, s / 0.05, 12)
    # Blood shines through in wide, soft clouds: behind the gills, round the hips and along the flank.
    blood = 0.30 * step(0.42, 0.85, cloud) * step(0.10, 0.35, g)
    blood += 0.42 * bump(d, 0.60, 0.17) * bump(g, 0.50, 0.42)
    blood += 0.34 * bump(d, 2.70, 0.24) * step(0.15, 0.45, g)
    blood += 0.30 * bump(d, 0.40, 0.16) * step(0.62, 0.95, g)
    colour = mix(colour, (236, 158, 152), np.clip(blood, 0, 0.6))
    # The organs, a bluish grey shade in the belly.
    organs = step(0.70, 0.90, g) * step(0.78, 1.05, d) * step(2.50, 2.10, d) * (0.65 + 0.7 * (noise(d / 0.20, 0 * d, 21) - 0.5))
    colour = mix(colour, (190, 146, 154), 0.55 * organs)
    # Grooves between the ribs, slanting back a little, with a lighter swelling before each.
    first, last, count = GROOVES
    turn = (d - first - 0.05 * (0.5 - g)) / (last - first) * count
    near = np.abs(turn - np.rint(turn)) / count * (last - first)
    where = step(-0.5, 1.5, turn) * step(count + 0.5, count - 1.5, turn) * step(0.20, 0.34, g) * step(0.90, 0.76, g)
    colour = mix(colour, (224, 168, 160), 0.46 * where * step(0.0095, 0.0035, near))
    colour = mix(colour, (255, 242, 234), 0.30 * where * bump((turn % 1.0), 0.62, 0.30))
    # The furrow along the middle of the back.
    colour = mix(colour, (222, 184, 162), 0.40 * step(0.016, 0.004, s) * step(0.62, 0.90, d) * step(3.0, 2.6, d))
    # The tail: grey and thin towards its edges, the flesh in its middle light.
    on_tail = step(2.72, 3.15, d)
    colour = mix(colour, (236, 206, 202), 0.60 * on_tail * np.maximum(step(0.30, 0.02, g), step(0.72, 0.98, g)))
    colour = mix(colour, (255, 238, 230), 0.45 * on_tail * bump(g, 0.50, 0.22))
    # The head: a paler snout; between its jaw muscles and the skull the skin sinks in.
    snout = step(0.24, 0.06, d)
    colour = mix(colour, (252, 234, 224), 0.65 * snout)
    colour = mix(colour, (226, 176, 164), 0.36 * step(0.022, 0.006, np.abs(s - np.interp(d, [0.10, 0.45], [0.050, 0.078]))) * step(0.10, 0.18, d) * step(0.50, 0.40, d))
    colour = mix(colour, (206, 148, 146), 0.34 * step(0.03, 0.0, s) * step(0.16, 0.25, d) * step(0.48, 0.34, d))
    # What is left of the eye: a small dark spot deep under the skin.
    eye = np.hypot(d - 0.182, y - 0.202)
    colour = mix(colour, (186, 132, 136), 0.72 * step(0.0115, 0.0035, eye))
    # The upper lip hangs over the lower one.
    lip = np.interp(d, [0, 0.07, 0.18], [0.128, 0.124, 0.120])
    lips = step(0.195, 0.165, d) * step(0.46, 0.40, g + 0 * d)
    colour = mix(colour, (222, 158, 150), 0.60 * step(0.0125, 0.003, y - lip) * step(0.200, 0.180, d))
    colour = mix(colour, (255, 242, 232), 0.35 * bump(y - lip, 0.022, 0.012) * lips)
    # Shade in the fold of the neck, out of which the gills grow, and where the legs leave the body.
    colour = mix(colour, (212, 128, 124), 0.55 * bump(d, 0.545 - 0.03 * (g - 0.4), 0.032) * step(0.20, 0.40, g))
    colour = mix(colour, (214, 140, 134), 0.40 * np.maximum(step(0.060, 0.025, np.hypot(d - 0.69, y - 0.135)), step(0.052, 0.022, np.hypot(d - 2.675, y - 0.12))))
    colour = colour * (1 + 0.030 * grain(d, s, 5) + 0.045 * (cloud - 0.5))[:, None]
    # The slope of the snout looks ahead, where the light is weakest.
    return colour


def paint_nose(attrs):
    x, y = attrs.T
    colour = mix(np.broadcast_to((255, 236, 226.0), (len(x), 3)), (232, 176, 166), 0.8 * step(0.140, 0.129, y))
    return mix(colour, (176, 116, 114), 0.75 * step(0.0085, 0.005, np.hypot(np.abs(x) - 0.047, y - 0.160)))


def paint_jaw(attrs):
    d, g = attrs.T
    colour = ramp(g, [0, 0.16, 0.45, 1.0], [(244, 196, 186), (255, 228, 218), (255, 228, 220), (248, 206, 200)])
    return colour * (1 + 0.03 * grain(d, g * 0.1, 7))[:, None]


def paint_leg(attrs):
    turn, t = attrs.T
    colour = mix(np.broadcast_to((248, 220, 208.0), (len(t), 3)), (255, 232, 224), step(0.05, 0.18, np.abs(turn - 0.05)))
    long = 0.145
    colour = mix(colour, (232, 160, 152), 0.45 * step(0.05, 0.0, t) + 0.40 * step(0.030, 0.0, np.abs(t - long)))
    return colour * (1 + 0.03 * grain(turn * 0.2, t, 9))[:, None]


def paint_foot(attrs, limb):
    p, q = attrs.T
    solid, near_tip, edge = np.hypot((p - 0.004) / 0.025, q / 0.0185) < 1, np.zeros(len(p)), np.full(len(p), 9.0)
    for degrees, long in limb.toes:
        # The toes leave the hand side by side and end in small round pads.
        base = np.array((0.014, 0.012 * np.sin(np.radians(degrees))))
        tip = long * np.array((np.cos(np.radians(degrees)), np.sin(np.radians(degrees))))
        dist, along = segment_distance(p, q, base, tip)
        solid |= dist < np.interp(along, [0, 0.6, 1], [0.0100, 0.0082, 0.0090])
        near_tip = np.where(dist < 0.0100, np.maximum(near_tip, along), near_tip)
        edge = np.minimum(edge, dist)
    colour = mix(np.broadcast_to((240, 188, 178.0), (len(p), 3)), (255, 226, 216), step(0.012, 0.035, p))
    colour = mix(colour, (236, 186, 176), 0.5 * step(0.0045, 0.0085, edge) * step(0.02, 0.03, p))
    return mix(colour, (255, 238, 230), 0.8 * step(0.70, 0.95, near_tip)), solid


def paint_gill(attrs, long, seed):
    """A stem with side branches, grown together near it and free at their ends: from afar a red tuft with a frayed edge."""
    p, q = attrs.T
    share, out = p / long, np.abs(q)
    side = (q > 0).astype(int)
    reach = GILL_WIDE * np.interp(share, [-0.2, 0.05, 0.25, 0.60, 0.85, 1.0], [0.0, 0.14, 0.62, 0.98, 0.72, 0.18])
    # Each branch leaves the stem at an angle; `turn` counts them.
    turn = (p - 0.75 * out) / 0.0200 + 0.37 * side
    branch = np.floor(turn)
    reach = reach * (0.58 + 0.50 * cell_random(branch, branch * 0 + side, seed))
    away = np.abs(turn - branch - 0.5)
    solid = (out < 0.0062) & (share < 0.97) | (out < reach) & (away < np.interp(out / np.maximum(reach, 1e-6), [0, 0.50, 0.62, 1], [0.51, 0.51, 0.36, 0.26])) & (share > 0.02)
    colour = ramp(out / GILL_WIDE, [0, 0.3, 1.0], [(224, 74, 74), (210, 46, 54), (228, 80, 84)])
    colour = mix(colour, (158, 24, 38), 0.6 * step(0.25, 0.48, away) * step(0.004, 0.010, out))
    colour = mix(colour, (240, 128, 120), 0.8 * step(0.0062, 0.003, out) * step(0.9, 0.2, share))
    colour = mix(colour, (238, 168, 158), step(0.04, -0.06, share))
    return colour, solid


def paint_fold(attrs, island):
    d, h = attrs.T
    high = np.interp(d, *FOLD[island])
    colour = ramp(h / FOLD_ROOM, [-0.3, 0.1, 1.0], [(255, 226, 218), (250, 220, 216), (240, 212, 214)])
    ray = np.abs(((d + 0.5 * h) / 0.032) % 1.0 - 0.5)
    colour = mix(colour, (226, 176, 176), 0.28 * step(0.2, 0.05, ray))
    colour = mix(colour, (255, 238, 234), 0.6 * step(0.012, 0.002, high - h))
    return colour * (1 + 0.03 * grain(d, h, 15))[:, None], h < high


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = LAYOUT["mouth"]
    colour[y:y + 23, x:x + 12] = ramp(np.linspace(0, 1, 23), [0, 0.6, 1], [(244, 172, 162), (214, 118, 116), (124, 54, 60)])[:, None]
    alpha[y:y + 23, x:x + 12] = True
    painters = {"skin": paint_skin, "nose": paint_nose, "jaw": paint_jaw}
    for limb in LIMBS.values():
        painters[f"{limb.name}_upper"] = painters[f"{limb.name}_lower"] = paint_leg
        painters[f"{limb.name}_foot"] = lambda a, own=limb: paint_foot(a, own)
    for index, (_, _, long) in enumerate(GILLS):
        painters[f"gill_{index}"] = lambda a, l=long, i=index: paint_gill(a, l, 60 + 7 * i)
    for island in FOLD:
        painters[island] = lambda a, i=island: paint_fold(a, i)
    for island, painter in painters.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        painted = painter(attrs[mask])
        part, solid = np.zeros_like(colour), mask.copy()
        cut = isinstance(painted, tuple)
        if cut:
            painted, solid[mask] = painted
        part[mask] = painted
        # What is cut out keeps its outline; closed skins spill over their edge.
        part, wide = (part, solid) if cut else paintkit.bleed(part, solid, 2)
        fresh = solid | (wide & ~alpha)
        colour[fresh] = part[fresh]
        alpha |= wide
    return colour, alpha


def layout_picture(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 4) + (ys // 4)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * k) % 200 + 55 for k in (67, 131, 197)]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        if uvs.min() < 0 or uvs[:, 0].max() > WIDTH or uvs[:, 1].max() > HEIGHT:
            raise ValueError(f"{face.island} leaves the texture: {uvs.min(axis=0)} to {uvs.max(axis=0)}")
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    if count.max() > 1:
        raise ValueError(f"{int((count > 1).sum())} texels are claimed by two parts, at {np.argwhere(count > 1)[:3, ::-1].tolist()}")


# ---------------------------------------------------------------------------------------------
# Animations. The body is one long wave, so they are made from the curve it follows: `curve(share, phase)` is how far the
# middle line lies to the animal's right, in units, at a share of the length. On the ground each leg is then set so that
# its foot is where it should be in the world.

def matrix_of(rotation):
    x, y, turn = np.radians(rotation) * (-1, -1, 1)
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(turn), np.sin(turn)
    return np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])


def angles(matrix):
    """The rotation as an animation file wants it: about Z, Y and X in this order, X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def between(a, b):
    """The shortest rotation that turns direction a into b."""
    a, b = unit(a), unit(b)
    v, c = np.cross(a, b), float(a @ b)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


class Spine:
    """Lays the chain of bones along the curve, writes that to the clip and tells the legs where it is. `lift(phase)` is
    the height, `pitch` gives for some bones a function of the phase in degrees, and `steady` is how much of the curve the
    head follows."""

    def __init__(self, clip, curve, lift=lambda phase: 0.0, pitch=None, steady=0.5):
        self.curve, self.lift, self.pitch, self.steady = curve, lift, pitch or {}, steady
        clip.track("body", "position", lambda phase: self.shift(phase) * (-1, 1, 1))
        for name in ("head", *CHAIN):
            clip.rotate(name, lambda phase, name=name: self.turn(name, phase))

    def heading(self, a, b, phase):
        """Where the piece between two places points, in degrees; positive turns the hind end to the left."""
        rise = self.curve(b / LENGTH, phase) - self.curve(a / LENGTH, phase)
        return -np.degrees(np.arcsin(np.clip(rise / (b - a), -0.95, 0.95)))

    def shift(self, phase):
        return np.array((float(np.mean([self.curve(d / LENGTH, phase) for d in NODES[:2]])), self.lift(phase), 0.0))

    def turn(self, name, phase):
        ways = [self.heading(a, b, phase) for a, b in zip(NODES, NODES[1:])]
        if name == "head":
            yaw = self.steady * (self.heading(0.05, NECK, phase) - ways[0])
        else:
            i = CHAIN.index(name)
            yaw = ways[i] - (ways[i - 1] if i else 0.0)
        return self.pitch.get(name, lambda p: 0.0)(phase), yaw, 0.0

    def place(self, name, phase):
        """Rotation and shift of a bone in the world."""
        turn, shift = np.eye(3), np.zeros(3)
        for bone in CHAIN[:CHAIN.index(name) + 1]:
            own, pivot = matrix_of(self.turn(bone, phase)), np.array(PIVOT[bone])
            move = pivot - own @ pivot + (self.shift(phase) if bone == "body" else 0)
            turn, shift = turn @ own, turn @ move + shift
        return turn, shift


def reach(limb, side, shoulder, target, lift):
    """World rotations of both pieces of a leg, whose sole is to be at `target`; found step by step. The lower piece is
    tilted as little as the distance allows, and rolls over toes or heel instead of sinking into the ground."""
    flip = np.array((side, 1, 1))
    elbow, sole = limb.joints[1] * flip, limb.sole * flip
    long = np.linalg.norm(limb.joints[1] - limb.joints[0])
    corners = [(limb.wrist + p * limb.heading + q * limb.across) * flip - sole for p, q in ((-0.012, 0), (0.075, 0), (0.045, 0.040), (0.045, -0.040))]
    guess = np.zeros(3)

    def turned(v):
        return matrix_of(np.degrees(v))

    def ground(own):
        return target + (0, lift - min(0.0, *((own @ corner)[1] for corner in corners)), 0)

    def miss(v):
        own = turned(v)
        return np.array([30 * (np.linalg.norm(ground(own) + own @ (elbow - sole) - shoulder) - long), 0.10 * v[0], 0.05 * v[1], 0.10 * v[2]])
    for _ in range(40):
        now = miss(guess)
        slope = np.stack([(miss(guess + step_) - now) / 1e-5 for step_ in np.eye(3) * 1e-5], axis=1)
        guess = guess - 0.5 * np.linalg.lstsq(slope, now, rcond=None)[0]
    own = turned(guess)
    joint = ground(own) + own @ (elbow - sole)
    return between(elbow - limb.joints[0] * flip, joint - shoulder), own, abs(np.linalg.norm(joint - shoulder) - long)


def stand(clip, spine, foot):
    """Sets all legs: `foot(leg, side, phase)` says how far its sole is from its place in the rest pose, and how high."""
    for limb in LIMBS.values():
        for side, sign in (("right", 1), ("left", -1)):
            known = {}

            def solve(phase, limb=limb, side=side, sign=sign, known=known):
                if phase not in known:
                    turn, shift = spine.place(limb.parent, phase)
                    move, lift = foot(limb.name, side, phase)
                    shoulder = turn @ (limb.joints[0] * (sign, 1, 1)) + shift
                    upper, lower, error = reach(limb, sign, shoulder, limb.sole * (sign, 1, 1) + np.asarray(move) * (sign, 1, 1), lift)
                    if error > 0.006:
                        print(f"the {side} {limb.name} foot misses its place by {error:.3f} at {phase:.2f}")
                    known[phase] = angles(turn.T @ upper), angles(upper.T @ lower)
                return known[phase]
            clip.rotate(f"{limb.name}_leg_{side}", lambda phase, solve=solve: solve(phase)[0])
            clip.rotate(f"{limb.name}_leg_{side}_lower", lambda phase, solve=solve: solve(phase)[1])


def point(clip, leg, side, function, trail=None):
    """Turns a leg in the water: `function(phase)` gives the directions of its two pieces on the right side. The lower one
    is then turned about its own length until the foot looks as far towards `trail` as it can."""
    limb, sign = LIMBS[leg], 1 if side == "right" else -1
    shoulder, elbow, wrist = limb.joints

    def turns(phase):
        upper, lower = function(phase)
        first = between(elbow - shoulder, upper)
        # The foot follows the elbow round before the forearm takes its own direction.
        world = between(first @ (wrist - elbow), lower) @ first
        if trail is not None:
            axis = unit(lower)
            now, wanted = (v - axis * (v @ axis) for v in (world @ limb.heading, np.asarray(trail, float)))
            world = between(now, wanted) @ world
        return angles(first) * (1, sign, sign), angles(first.T @ world) * (1, sign, sign)
    clip.rotate(f"{leg}_leg_{side}", lambda phase: turns(phase)[0])
    clip.rotate(f"{leg}_leg_{side}_lower", lambda phase: turns(phase)[1])


def gills(clip, beats, sway, back=0.0):
    """The tufts beat back and forth together, a little up and down; `back` lays them against the neck."""
    for side, sign in (("right", 1), ("left", -1)):
        clip.rotate(f"gills_{side}", lambda phase, s=sign: (0, s * (-back + sway * animkit.sine(phase, beats)), s * 0.6 * sway * animkit.sine(phase, beats, 70)))


def wave(head, tail, length, cycles=1, bend=1.4):
    """A travelling wave whose height grows from `head` to `tail`; all in shares of the length of the animal."""
    return lambda s, phase: LENGTH * (head + (tail - head) * s ** bend) * np.sin(2 * np.pi * (cycles * phase - s / length))


CRAWL_SPEED = 0.2 * LENGTH      # units per second
STRIDE_TIME, ON_GROUND = 0.48, 0.62


def animations():
    sine, clips = animkit.sine, {}

    # Hanging in the water: a slow wave, the legs dangling, the gills beating.
    idle = animkit.Clip(4.0, 32)
    Spine(idle, wave(0.014, 0.048, 0.86), lift=lambda phase: 0.05 + 0.02 * sine(phase, 1, 60), pitch={"head": lambda phase: 2 + 1.5 * sine(phase, 1, 30)})
    for leg, upper, lower in (("front", (1, -0.24, 0.40), (0.60, -0.66, -0.34)), ("hind", (1, -0.24, 0.55), (0.50, -0.56, 0.66))):
        for side, late in (("right", 0), ("left", 80)):
            late += 120 * (leg == "hind")
            point(idle, leg, side, lambda phase, u=upper, w=lower, l=late: (np.add(u, (0, 0.10 * sine(phase, 1, l), 0.08 * sine(phase, 1, l + 60))), np.add(w, (0, 0.10 * sine(phase, 1, l + 50), 0.12 * sine(phase, 1, l)))))
    gills(idle, 3, 9.0)
    clips["idle"] = idle

    # Swimming like an eel, the legs laid back along the body.
    def swim(length, steps, curve, back):
        clip = animkit.Clip(length, steps)
        Spine(clip, curve, steady=0.75)
        for side, late in (("right", 0), ("left", 180)):
            point(clip, "front", side, lambda phase, l=late: ((0.40 + 0.03 * sine(phase, 1, l), -0.22, 1), (0.04 + 0.05 * sine(phase, 1, l + 40), 0.04, 1)), trail=(0.25, -1, 0))
            point(clip, "hind", side, lambda phase, l=late: ((0.30 + 0.03 * sine(phase, 1, l + 60), -0.20, 1), (0.02 + 0.06 * sine(phase, 1, l + 100), 0.08, 1)), trail=(0.25, -1, 0))
        gills(clip, 1, 4.0, back)
        return clip
    clips["swim"] = swim(0.8, 24, wave(0.016, 0.062, 0.72), 26)
    clips["dart"] = swim(0.3, 16, wave(0.020, 0.080, 0.78), 38)

    # Walking: a front foot and the hind foot across from it step together, and the S of the body carries both ahead. While
    # a foot is on the ground it moves back exactly as fast as the animal goes ahead.
    crawl = animkit.Clip(STRIDE_TIME, 32)
    half = CRAWL_SPEED * STRIDE_TIME * ON_GROUND / 2
    late = 0.60     # a foot touches down when its shoulder or hip is furthest ahead

    def ahead(leg, side, phase):
        at = (phase - (0.0 if (leg == "front") == (side == "left") else 0.5)) % 1.0
        if at < ON_GROUND:
            way, lift = 1 - 2 * at / ON_GROUND, 0.0
        else:
            swing = (at - ON_GROUND) / (1 - ON_GROUND)
            way, lift = -np.cos(np.pi * swing), 0.030 * np.sin(np.pi * swing)
        return (-0.012, 0, -half * way + 0.004), lift

    def stride(s, phase):
        # Between shoulders and hips lies half a wave, so that they turn against each other.
        return LENGTH * (0.026 - 0.006 * s) * np.sin(2 * np.pi * (phase + late - s / 1.02))
    spine = Spine(crawl, stride, lift=lambda phase: -0.016 + 0.002 * sine(phase, 2), pitch={"head": lambda phase: 1.5})
    stand(crawl, spine, ahead)
    gills(crawl, 1, 5.0, 8)
    clips["crawl"] = crawl

    # Lying on the ground in a slack curve, the head a little raised, the gills beating.
    rest = animkit.Clip(6.0, 48)

    def slack(s, phase):
        return LENGTH * (0.016 + 0.040 * s) * np.sin(2 * np.pi * (0.16 - s / 0.92) + 0.06 * sine(phase, 1, 90 * s))
    spine = Spine(rest, slack, lift=lambda phase: -0.044, pitch={"head": lambda phase: -5.0 - 1.5 * sine(phase)}, steady=0.3)

    def beside(leg, side, phase):
        # The feet stay where the bent body has put them.
        limb, flip = LIMBS[leg], np.array((1 if side == "right" else -1, 1, 1))
        turn, shift = spine.place(limb.parent, 0.0)
        return (turn @ (limb.sole * flip) + shift - limb.sole * flip) * flip * (1, 0, 1), 0.0
    stand(rest, spine, beside)
    gills(rest, 4, 8.0)
    clips["rest"] = rest

    # Biting, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (24, 0, 0))
    clips["gape"] = gape
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    olm = build()
    print(f"{len(olm.faces())} faces, {olm.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", olm.json(bounds=(0.6, 0.3, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(olm) if args.layout else paint(olm)))
    check_layout(olm)
