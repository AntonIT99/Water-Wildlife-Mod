"""Chinese giant salamander (Andrias davidianus): model, texture and animations.

    python tools/species/chinese_giant_salamander.py            writes the three asset files
    python tools/species/chinese_giant_salamander.py --layout   writes a texture that shows the layout instead

A salamander of 115 cm from the snout to the tip of the tail at real size: 16 units to the block, so 18.4 units. Lengths
below are `d`, units behind the snout; heights are `y` above the ground, on which it stands. Proportions follow
photographs of this species and, for the shape, of the very similar Japanese one: head a fifth of the length, flat and
broader than the trunk; tail over a third, high and strongly compressed; limbs short and thick. The fleshy fold along each
flank, through which the animal takes up most of its oxygen, is a wavy ridge of its own. The sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, newell, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "chinese_giant_salamander"
WIDTH, HEIGHT = 512, 256
DENSITY = 25        # texels per unit: a texel is 2.5 millimetres
FOOT_DENSITY = 34
EYE_DENSITY = 52
LENGTH = 18.4


def z(d):
    return d - LENGTH / 2


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape. A half ring has seven points: middle of the back, edge of the back, upper flank, side, lower flank, edge of the
# belly, middle of the belly. On the head the side is the edge of the upper jaw. The middle of the back lies in a shallow
# furrow between the muscles. Where points coincide the face between them vanishes.

NECK, WAIST, VENT, TAIL_MIDDLE = 4.35, 8.00, 11.75, 14.80     # the joints
CORNER = 2.90                                                 # of the mouth
OUTLINE = Profile(("top", "bot", "w"), [
    (2.90, 1.74, 0.40, 1.40), (3.60, 1.82, 0.42, 1.36), (4.35, 1.77, 0.46, 1.16), (5.30, 1.88, 0.37, 1.10), (6.30, 1.98, 0.30, 1.17), (7.15, 2.03, 0.27, 1.20), (8.00, 2.04, 0.27, 1.20),
    (9.40, 1.97, 0.30, 1.12), (10.60, 1.85, 0.38, 0.94), (11.75, 1.78, 0.43, 0.66), (12.80, 1.90, 0.42, 0.45), (13.80, 2.03, 0.39, 0.34), (14.80, 2.09, 0.37, 0.265),
    (15.90, 2.06, 0.37, 0.20), (17.00, 1.91, 0.42, 0.135), (17.80, 1.68, 0.56, 0.08), (18.22, 1.44, 0.73, 0.045), (18.40, 1.20, 0.95, 0.015)])
TRUNK = np.array([(0.50, 0.0), (0.89, 0.24), (1.0, 0.58), (0.87, 0.89), (0.48, 1.0)])
THROAT = np.array([(0.54, 0.0), (0.90, 0.25), (1.0, 0.62), (0.91, 0.88), (0.52, 1.0)])
TAIL = np.array([(0.36, 0.17), (1.0, 0.55), (1.0, 0.55), (0.70, 0.88), (0.0, 1.0)])
FURROW = Profile(("deep",), [(2.9, 0.07), (4.35, 0.05), (6.6, 0.06), (10.0, 0.05), (11.5, 0.0), (18.4, 0.0)])

# The head before the corner of the mouth: d, top, edge of the upper jaw, half width; how far the sides lie back; furrow.
HEAD = [(0.0, 1.08, 0.80, 0.78, 0.36, 0.0), (0.26, 1.33, 0.80, 1.04, 0.45, 0.0), (0.66, 1.46, 0.81, 1.22, 0.42, 0.01), (1.25, 1.57, 0.84, 1.32, 0.32, 0.03), (2.10, 1.68, 0.88, 1.40, 0.12, 0.06)]
UPPER = np.array([(0.58, 0.02), (0.92, 0.40), (1.0, 1.0)])
MOUTH = len(HEAD)       # the ring at the corner of the mouth
# The lower jaw: d, edge, chin, half width, how far the sides lie back.
JAW = [(0.03, 0.82, 0.60, 0.765, 0.36), (0.29, 0.82, 0.49, 1.025, 0.45), (0.69, 0.83, 0.43, 1.205, 0.42), (1.28, 0.86, 0.41, 1.305, 0.32), (2.96, 0.92, 0.40, 1.385, 0.0)]


def section(d):
    top, bot, w, deep = (*(float(OUTLINE(name, d)) for name in ("top", "bot", "w")), float(FURROW("deep", d)))
    throat, tail = np.interp(d, [CORNER, NECK + 0.6], [1, 0]), np.interp(d, [10.6, 12.8], [0, 1])
    shape = THROAT * throat + TAIL * tail + TRUNK * (1 - throat - tail)
    return np.array([(fx * w, top - fy * (top - bot), z(d)) for fx, fy in [(0, deep / (top - bot)), *shape, (0, 1)]])


def head_ring(d, top, lip, w, back, deep):
    ring = np.array([(0, top - deep, z(d))] + [(fx * w, top - fy * (top - lip), z(d)) for fx, fy in UPPER] + [(f * w, lip + 0.05, z(d)) for f in (0.9, 0.5, 0)])
    ring[:, 2] += back * (ring[:, 0] / w) ** 2     # the snout is round when seen from above
    return ring


STRETCH = {"head": (CORNER, 3.60, NECK), "body": (NECK, 5.30, 6.30, 7.15, WAIST), "rear": (WAIST, 9.40, 10.60, VENT), "tail": (VENT, 12.80, 13.80, TAIL_MIDDLE), "tail_tip": (TAIL_MIDDLE, 15.90, 17.00, 17.80, 18.22, LENGTH)}
FAR = {"head": (CORNER, NECK), "body": (NECK, 6.30, WAIST), "rear": (WAIST, 10.60, VENT), "tail": (VENT, TAIL_MIDDLE), "tail_tip": (TAIL_MIDDLE, 17.00, 18.22, LENGTH)}
PARENT = {"head": "body", "body": "root", "rear": "body", "tail": "rear", "tail_tip": "tail"}
PLACES = sorted({d for stations in STRETCH.values() for d in stations})
PIVOT = {"root": (0, 1.0, 0), "body": (0, 1.05, z(5.6)), "head": (0, 1.05, z(NECK)), "jaw": (0, 0.90, z(2.85)), "rear": (0, 1.05, z(WAIST)),
         "tail": (0, 1.05, z(VENT)), "tail_tip": (0, 1.15, z(TAIL_MIDDLE))}

# The fold along the flank: how far it stands off the body, and the places where its edge goes in and out.
FOLD = Profile(("wide",), [(3.75, 0.0), (4.35, 0.13), (4.95, 0.11), (5.55, 0.25), (7.0, 0.31), (9.6, 0.31), (10.5, 0.20), (11.05, 0.03), (11.6, -0.05)])
FOLD_PLACES = {"head": (3.75, NECK), "body": (NECK, 4.95, 5.30, 5.62, 5.92, 6.18, 6.62, 6.90, 7.12, 7.42, 7.72, WAIST), "rear": (WAIST, 8.30, 8.72, 8.98, 9.26, 9.66, 9.92, 10.18, 10.55, 11.05, 11.60)}
# Its edge at these places: 1 for a lobe that stands out, -1 for a dent; the left side runs through them the other way.
LOBES = {"head": (0, 0), "body": (0, 0.2, 0.9, 0.7, -0.9, 0.6, 1.0, 0.1, -1.0, 0.5, 0.8, -0.4), "rear": (-0.4, 0.9, 0.5, -1.0, 0.4, 0.9, -0.3, -0.8, 0.7, 0.1, 0)}
FOLD_FAR = {"head": (3.75, NECK), "body": (NECK, 5.45, WAIST), "rear": (WAIST, 9.75, 11.60)}

# Legs of the right side: shoulder, elbow, wrist, direction of the foot; thickness there; the palm: length ahead of the
# wrist and half its breadth in front; toes as place across the palm, angle and length.
LEGS = {"front": dict(joints=[(0.78, 0.88, z(4.95)), (1.66, 0.80, z(5.22)), (1.98, 0.25, z(4.86))], heading=(0.62, 0, -1), radii=(0.40, 0.33, 0.25), palm=(0.24, 0.27),
                      toes=[(-0.21, -40, 0.40), (-0.07, -12, 0.50), (0.08, 14, 0.50), (0.21, 44, 0.40)], parent="body"),
        "hind": dict(joints=[(0.62, 0.84, z(10.95)), (1.50, 0.84, z(10.72)), (1.88, 0.26, z(11.12))], heading=(1, 0, -0.50), radii=(0.42, 0.36, 0.27), palm=(0.28, 0.31),
                     toes=[(-0.26, -52, 0.38), (-0.14, -26, 0.50), (0.0, -2, 0.55), (0.14, 22, 0.50), (0.25, 50, 0.38)], parent="rear")}
PALM_BACK = 0.24
# Round a limb: angle about the bone and share of its thickness. Behind, the skin is drawn out into a fold.
LIMB = ((100, 1.0), (28, 1.0), (-48, 1.0), (-122, 0.95), (180, 1.30))
TOE_BASE, TOE_TIP = (0.088, 0.150), (0.055, 0.080)      # half width and height

EYE = dict(ring=2, along=0.55, down=0.50, radius=0.078)      # its place on the face between two rings of the head
EYE_RIM = 1.9
LAYOUT = {"right": (4, 2), "left": (4, 93), "fold_right": (2, 184), "fold_left": (204, 184), "jaw": (408, 184), "nose": (408, 242), "mouth": (480, 225), "eye": (408, 226),
          "front_upper": (2, 216), "front_lower": (84, 216), "hind_upper": (150, 216), "hind_lower": (246, 216),
          "front_palm": (322, 216), "hind_palm": (354, 216), "front_toe": (390, 216), "hind_toe": (390, 236)}


# ---------------------------------------------------------------------------------------------

class Skin:
    """The rings of head and trunk, unrolled into one strip for each side, since the marbling of the two differs."""

    def __init__(self):
        self.rings = [head_ring(*ring) for ring in HEAD] + [section(d) for d in PLACES]
        self.index = {round(d, 4): i + MOUTH for i, d in enumerate(PLACES)}
        self.arc = [np.concatenate([[0], np.cumsum(np.hypot(*np.diff(ring[:, :2], axis=0).T))]) for ring in self.rings]
        # On the head the share of the girth counts as if the mouth were closed, so that the pattern runs on.
        for i in range(MOUTH):
            self.arc[i] = np.concatenate([self.arc[i][:4], self.arc[i][3] + np.array([0.4, 0.8, 1.3])])
        # Each ring lies with its middle on the middle line of the strip, which keeps the strip narrow.
        tallest = max(arc[-1] for arc in self.arc)
        self.flat = [np.stack([(ring[:, 2] - z(0)), arc + (tallest - arc[-1]) / 2], axis=1) * DENSITY for ring, arc in zip(self.rings, self.arc)]
        for i in range(MOUTH):      # but the lips on one straight row, as their dark edge is only a texel wide
            self.flat[i][:, 1] += self.flat[MOUTH][3, 1] - self.flat[i][3, 1]

    def at(self, d):
        return self.index[round(d, 4)]

    def uv(self, i, k, side):
        return self.flat[i][k] + LAYOUT["right" if side > 0 else "left"]

    def attrs(self, i, k, side):
        x, y, depth = self.rings[i][k]
        return depth - z(0), side * self.arc[i][k], self.arc[i][k] / self.arc[i][-1], y, x

    def add(self, mesh, rows, points, far=False):
        for a, b in zip(rows, rows[1:]):
            centre = (0, np.mean([self.rings[i][[0, -1], 1].mean() for i in (a, b)]), (self.rings[a][0, 2] + self.rings[b][0, 2]) / 2)
            for k, m in zip(points, points[1:]):
                corners = [(a, k), (b, k), (b, m), (a, m)]
                for side in (1, -1):
                    mesh.add([self.rings[i][j] * (side, 1, 1) for i, j in corners], [self.uv(i, j, side) for i, j in corners], inside=centre,
                             island="skin", attrs=[self.attrs(i, j, side) for i, j in corners], mirrored=far)

    def sleeve(self, mesh, d, reach):
        """Moves with the hind part and fills the gap that opens on the outside of a bend."""
        i = self.at(d)
        ring = self.rings[i]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.95, 0.96, 1) + centre - (0, 0, reach)
        points = (0, 1, 2, 3, 4, 5, 6) if d < VENT else (0, 1, 2, 3, 4, 6)
        for k, m in zip(points, points[1:]):
            for side in (1, -1):
                near = [self.uv(i, k, side), self.uv(i, m, side)]
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[m], inner[m])], [near[0] + (reach * DENSITY, 0), near[0], near[1], near[1] + (reach * DENSITY, 0)],
                         inside=centre, island="skin", mirrored=True)


def fold_points(d, side, inner=1.0):
    """Upper root, edge and lower root of the fold. The edge goes in and out, on each side in its own way."""
    ring, wide = section(d), float(FOLD("wide", d))
    places, lobes = [np.concatenate([list(table[name]) for name in ("head", "body", "rear")]) for table in (FOLD_PLACES, LOBES)]
    swing = float(np.interp(d, places, lobes if side > 0 else np.interp(places, places + 0.33, lobes)))
    edge = ring[3] + np.array([wide * inner * (1 + 0.27 * swing), (0.040 * swing - 0.10) * wide / 0.3, 0])
    upper, lower = ring[3] + 0.62 * (ring[2] - ring[3]), ring[3] + 0.72 * (ring[4] - ring[3])
    sink = np.array([0.03, 0, 0])
    return [(p * (side, 1, 1)) for p in (upper - sink, edge, lower - sink)]


def add_fold(mesh, stations, start=False, far=False):
    """`start` lets the ridge begin a little earlier inside its neighbour, which closes the gap of a bend."""
    for side in (1, -1):
        rows = [(d, fold_points(d, side)) for d in stations]
        if start:
            rows.insert(0, (stations[0] - 0.42, [p * (0.97, 1, 1) - (0, 0, 0.42) for p in fold_points(stations[0], side, 0.80)]))
        x, y = LAYOUT["fold_right" if side > 0 else "fold_left"]
        for (a, pa), (b, pb) in zip(rows, rows[1:]):
            hidden = far or a < stations[0]
            for k in (0, 1):
                corners = [(a, pa, k), (b, pb, k), (b, pb, k + 1), (a, pa, k + 1)]
                # Laid out as a straight ribbon; the edge is its middle line.
                uvs = [(x + (max(d, 3.7) - 3.7) * DENSITY, y + j * 15.0 + 1) for d, _, j in corners]
                mesh.add([p[j] for _, p, j in corners], uvs, outward=(0.6 * side, 1 if k == 0 else -1, 0), island="fold_right" if side > 0 else "fold_left",
                         attrs=[(d, side, j) for d, _, j in corners], mirrored=hidden)


def mouth_uv(across, depth):
    x, y = LAYOUT["mouth"]
    return x + 1.5 + across * 26, y + 1.5 + depth * 28


def add_mouth(head, skin):
    for a in range(MOUTH):
        for side in (1, -1):
            corners = [(a, 6), (a + 1, 6), (a + 1, 3), (a, 3)]
            points = [skin.rings[i][j] * (side, 1, 1) if i < MOUTH else np.array([0 if j == 6 else side * skin.rings[i][3, 0], skin.rings[i][3, 1] + (0.05 if j == 6 else 0), z(CORNER)]) for i, j in corners]
            head.add(points, [mouth_uv(0.5 + 0.5 * (j == 3), i / MOUTH) for i, j in corners], outward=(0, -1, 0), island="mouth")
    corner = skin.rings[MOUTH]       # the back of the mouth
    head.add([corner[3], corner[3] * (-1, 1, 1), corner[5] * (-1, 1, 1), corner[5]], [mouth_uv(0, 1), mouth_uv(1, 1), mouth_uv(1, 0.9), mouth_uv(0, 0.9)], outward=(0, 0, -1), island="mouth")


def add_nose(head, skin, far=False):
    x, y = LAYOUT["nose"]
    ring = skin.rings[0]
    under = np.array([ring[1, 0], ring[3, 1], ring[1, 2]])
    middle = np.array([0, ring[3, 1], ring[0, 2]])
    for side in (1, -1):
        for corners in ((ring[0], ring[1], under, middle), (ring[1], ring[2], ring[3], under)):
            points = [p * (side, 1, 1) for p in corners]
            head.add(points, [(x + 23 + p[0] * DENSITY, y + 2 + (ring[0, 1] + 0.05 - p[1]) * DENSITY) for p in points], outward=(0.3 * side, 0, -1), island="nose",
                     attrs=[(p[0], p[1], 0) for p in points], mirrored=far)


class JawSkin:
    def __init__(self):
        self.rings = []
        for d, lip, chin, w, back in JAW:
            ring = np.array([(w, lip, z(d)), (0.93 * w, lip - 0.52 * (lip - chin), z(d)), (0.56 * w, chin + 0.02, z(d)), (0, chin, z(d))])
            ring[:, 2] += back * (ring[:, 0] / w) ** 2 + np.array([0, 0.07, 0.16, 0.16]) * (d == JAW[0][0])      # the chin recedes
            self.rings.append(ring)
        self.loft = Loft(self.rings, DENSITY, anchor=0)
        self.flat = [flat - self.loft.bounds()[0] + LAYOUT["jaw"] for flat in self.loft.flat]

    def add(self, mesh, rows, far=False):
        for a, b in zip(rows, rows[1:]):
            for k, m in ((0, 2), (2, 3)) if far else ((0, 1), (1, 2), (2, 3)):
                corners = [(a, k), (b, k), (b, m), (a, m)]
                for side in (1, -1):
                    mesh.add([self.rings[i][j] * (side, 1, 1) for i, j in corners], [self.flat[i][j] for i, j in corners], outward=((1.0, 0.5, 0.05)[k] * side, -0.5, 0), island="jaw",
                             attrs=[(self.rings[i][j][2] - z(0), self.loft.girth[i][j]) for i, j in corners], mirrored=far or side < 0)
            if not far:     # the floor of the mouth
                mesh.add([self.rings[i][0] * (s, 1, 1) - (0, 0.02, 0) for i, s in ((a, 1), (b, 1), (b, -1), (a, -1))],
                         [mouth_uv(s, 0.1 + 0.9 * i / (len(JAW) - 1)) for i, s in ((a, 0), (b, 0), (b, 1), (a, 1))], outward=(0, 1, 0), island="mouth")
        ring = self.rings[0]
        for side in (1, -1):        # the tip of the chin
            points = [ring[0], ring[2], ring[3], np.array([0, ring[0, 1], z(JAW[0][0])])]
            mesh.add([p * (side, 1, 1) for p in points], [self.flat[0][k] + (2.5, 0) for k in (0, 1, 1)] + [self.flat[0][0] + (2.5, 0)], outward=(0, -0.2, -1), island="jaw", mirrored=True)
            if not far:
                mesh.add([ring[k] * (side, 1, 1) for k in (0, 1, 2)], [self.flat[0][0] + (2.5, 0), self.flat[0][1] + (2.5, 0), self.flat[0][1] + (4, 0)], outward=(side, -0.5, -1), island="jaw", mirrored=True)


def add_eye(mesh, skin, side, far=False):
    """A small dome without lids, set into the face of the head between two rings."""
    a, b, (s, t) = skin.rings[EYE["ring"]], skin.rings[EYE["ring"] + 1], (EYE["along"], EYE["down"])
    corners = np.array([a[1], b[1], b[2], a[2]])
    spot = (1 - s) * (1 - t) * corners[0] + s * (1 - t) * corners[1] + s * t * corners[2] + (1 - s) * t * corners[3]
    normal = unit(newell(corners))
    normal = normal * np.sign(normal[0])
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal) * np.sign(np.cross(back, normal)[1])
    corner = np.array(LAYOUT["eye"]) + EYE["radius"] * EYE_RIM * EYE_DENSITY + 1

    def point(share, degrees, height):
        p, q = EYE["radius"] * share * np.cos(np.radians(degrees)), EYE["radius"] * share * np.sin(np.radians(degrees))
        return (spot + p * back + q * up + height * normal) * (side, 1, 1), corner + EYE_DENSITY * np.array([p, -q]), (p / EYE["radius"], q / EYE["radius"])
    if far:
        faces = [[point(1.5, turn, 0.03) for turn in (45, 135, 225, 315)]]
    else:
        turns = np.arange(6) * 60
        outer, inner = [point(EYE_RIM, turn, -0.03) for turn in turns], [point(1.0, turn, 0.065) for turn in turns]
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)] + [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
    for face in faces:
        mesh.add([p for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye", attrs=[v for _, _, v in face], mirrored=far or side < 0)


class Leg:
    """Two five-sided pieces, a palm and toes, given for the right side."""

    def __init__(self, name):
        self.name, spec = name, LEGS[name]
        self.joints, self.radii, self.toes, self.palm = np.array(spec["joints"]), spec["radii"], spec["toes"], spec["palm"]
        self.heading, self.parent = unit(spec["heading"]), spec["parent"]
        self.across = np.cross(self.heading, (0, 1, 0))
        self.wrist = self.joints[2] * (1, 0, 1)
        self.sole = self.wrist + 0.20 * self.heading       # what stands still while the animal walks

    def ring(self, centre, axis, radius, fold=1.0):
        side = np.cross(axis, (0, 1, 0))
        ahead = unit(side) * (1 if side[2] < 0 else -1)
        above = np.cross(ahead, axis)
        above = above * np.sign(above[1] or 1)
        shares = [1 + (share - 1) * fold for _, share in LIMB]
        return np.array([centre + radius * share * (np.sin(np.radians(turn)) * above + np.cos(np.radians(turn)) * ahead) for (turn, _), share in zip(LIMB, shares)])

    def tube(self, mesh, piece, rings, side, share, far):
        x, y = LAYOUT[f"{self.name}_{piece}"]
        wide = max(np.linalg.norm(ring[k] - ring[k - 1]) for ring, _ in rings for k in range(5)) * 0.92
        for (a, ta), (b, tb) in zip(rings, rings[1:]):
            # Unrolled from the fold behind over the upper side to below.
            for k, m in ((0, 2), (2, 3), (3, 5)) if far else ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)):
                corners = [(a, ta, k), (b, tb, k), (b, tb, m), (a, ta, m)]
                mesh.add([ring[(j + 4) % 5] * (side, 1, 1) for ring, _, j in corners], [(x + 1 + j * wide * DENSITY, y + 1 + t * DENSITY) for _, t, j in corners],
                         inside=(np.mean([a, b], axis=(0, 1)) * (side, 1, 1)), island=f"{self.name}_{piece}", attrs=[(share + t, j * wide, j / 5) for _, t, j in corners], mirrored=far or side < 0)

    def add(self, upper, lower, side, far=False):
        shoulder, elbow, wrist = self.joints
        r0, r1, r2 = self.radii
        way, down = unit(elbow - shoulder), unit(wrist - elbow)
        long, short = np.linalg.norm(elbow - shoulder), np.linalg.norm(wrist - elbow)
        self.tube(upper, "upper", [(self.ring(shoulder, way, r0, 0.2), 0), (self.ring(elbow, way, r1 * 0.94, 0.3), long)], side, 0, far)
        # The elbow is a blunt cone round the joint, which closes the bend from outside.
        knob = [] if far else [(self.ring(elbow - 0.85 * r1 * down, down, 0.70 * r1, 0.4), 0)]
        self.tube(lower, "lower", knob + [(self.ring(elbow, down, r1, 0.6), 0.85 * r1), (self.ring(wrist, down, r2, 0.25), 0.85 * r1 + short)], side, long, far)
        self.foot(lower, side, far)

    def place(self, p, q, height, side):
        return (self.wrist + p * self.heading + q * self.across + (0, height, 0)) * (side, 1, 1)

    def foot(self, mesh, side, far):
        x, y = LAYOUT[f"{self.name}_palm"]
        ahead, wide = self.palm
        reach, spread = (ahead + 0.42, wide + 0.20) if far else (ahead, wide)

        def corner(p, q, height, out=0.0):
            return self.place(p, q, height, side), (x + 1 + (p + PALM_BACK) * FOOT_DENSITY, y + 18 + (q + np.sign(q) * out) * FOOT_DENSITY), (p, q, 0)
        top = [corner(-PALM_BACK, -0.18, 0.34), corner(reach, -spread * 0.86, 0.10 if far else 0.15), corner(reach, spread * 0.86, 0.10 if far else 0.15), corner(-PALM_BACK, 0.18, 0.34)]
        quads = [(top, (0, 1, 0))]
        for s in (1, -1):
            a, b = (3, 2) if s > 0 else (0, 1)
            quads.append(([top[a], top[b], corner(reach, s * spread, 0.01, 0 if far else 0.08), corner(-PALM_BACK, s * 0.22, 0.01, 0.12)], self.across * s * (side, 1, 1)))
        if not far:
            sole = [corner(-PALM_BACK, -0.22, 0.01), corner(ahead, -wide, 0.01), corner(ahead, wide, 0.01), corner(-PALM_BACK, 0.22, 0.01)]
            front = [top[1], top[2], sole[2], sole[1]]
            mesh.add([p for p, _, _ in front], [np.array(uv) - (3 * (k > 1), 0) for k, (_, uv, _) in enumerate(front)], outward=self.heading * (side, 1, 1), island=f"{self.name}_palm", mirrored=True)
            heel = [top[0], top[3], sole[3], sole[0]]
            mesh.add([p for p, _, _ in heel], [np.array(uv) + (3 * (k > 1), 0) for k, (_, uv, _) in enumerate(heel)], outward=-self.heading * (side, 1, 1), island=f"{self.name}_palm", mirrored=True)
            mesh.add([p for p, _, _ in sole], [uv for _, uv, _ in sole], outward=(0, -1, 0), island=f"{self.name}_palm", mirrored=True)
        for quad, outward in quads:
            mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=outward, island=f"{self.name}_palm", attrs=[v for _, _, v in quad], mirrored=far or side < 0)
        if not far:
            for index, toe in enumerate(self.toes):
                self.toe(mesh, side, *toe, mirrored=side < 0 or index != 2)

    def toe(self, mesh, side, q, degrees, long, mirrored):
        """A ridge with a blunt end; all toes of a foot show the same texels."""
        x, y = LAYOUT[f"{self.name}_toe"]
        way = np.array((np.cos(np.radians(degrees)), np.sin(np.radians(degrees))))
        out = np.array((-way[1], way[0]))
        start = np.array((self.palm[0] - 0.07 - 0.05 * (abs(q) > 0.15), q))
        end = start + long * way

        def corner(tip, across):
            at, (w, h) = (end, TOE_TIP) if tip else (start, TOE_BASE)
            p, across_ = at + across * w * out, 0.01 if across else h
            return self.place(*p, across_, side), (x + 1 + tip * long * FOOT_DENSITY, y + 8 + across * 6.5 * (0.8 if tip else 1)), (tip * long / 0.55, across, 0)
        for s in (1, -1):
            quad = [corner(0, 0), corner(1, 0), corner(1, s), corner(0, s)]
            facing = (out[0] * self.heading + out[1] * self.across) * s * (side, 1, 1) + (0, 1, 0)
            mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=facing, island=f"{self.name}_toe", attrs=[v for _, _, v in quad], mirrored=mirrored)
        tip = [corner(1, 1), corner(1, 0), corner(1, -1)]
        mesh.add([p for p, _, _ in tip], [np.array(uv) - (1.5, 0) for _, uv, _ in tip], outward=(way[0] * self.heading + way[1] * self.across) * (side, 1, 1), island=f"{self.name}_toe", mirrored=True)


LIMBS = {name: Leg(name) for name in LEGS}


def build():
    model, skin, chin = Model(NAME, WIDTH, HEIGHT), Skin(), JawSkin()
    model.bone("root", None, PIVOT["root"])
    for name in ("body", "head", "jaw", "rear", "tail", "tail_tip"):
        model.bone(name, PARENT.get(name, "head"), PIVOT[name])
    for limb in LIMBS.values():
        for side, sign in (("right", 1), ("left", -1)):
            model.bone(f"{limb.name}_leg_{side}", limb.parent, limb.joints[0] * (sign, 1, 1))
            model.bone(f"{limb.name}_leg_{side}_lower", f"{limb.name}_leg_{side}", limb.joints[1] * (sign, 1, 1))
    far = model.far
    for name in model.bones:
        if name != "root":
            far[name] = Mesh()

    skin.add(model.mesh("head"), range(MOUTH + 1), (0, 1, 2, 3))
    skin.add(far["head"], (0, 1, 3, MOUTH), (0, 1, 3), far=True)
    for name, stations in STRETCH.items():
        skin.add(model.mesh(name), [skin.at(d) for d in stations], range(7))
        skin.add(far[name], [skin.at(d) for d in FAR[name]], (0, 1, 3, 6) if name.startswith("tail") else (0, 1, 3, 5, 6), far=True)
    for name, reach in (("body", 0.45), ("rear", 0.45), ("tail", 0.32), ("tail_tip", 0.18)):
        skin.sleeve(model.mesh(name), STRETCH[name][0], reach)
    for name, stations in FOLD_PLACES.items():
        add_fold(model.mesh(name), stations, start=name != "head")
        add_fold(far[name], FOLD_FAR[name], far=True)
    add_mouth(model.mesh("head"), skin)
    add_nose(model.mesh("head"), skin), add_nose(far["head"], skin, far=True)
    chin.add(model.mesh("jaw"), range(len(JAW))), chin.add(far["jaw"], (0, 2, 4), far=True)
    for side in (1, -1):
        add_eye(model.mesh("head"), skin, side), add_eye(far["head"], skin, side, far=True)
    for limb in LIMBS.values():
        for side, sign in (("right", 1), ("left", -1)):
            bone = f"{limb.name}_leg_{side}"
            limb.add(model.mesh(bone), model.mesh(f"{bone}_lower"), sign)
            limb.add(far[bone], far[f"{bone}_lower"], sign, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. `d` runs along the animal, `s` is the way round it from the middle of the back, positive on the right, and `g`
# the share of that way, 0 on the back and 1 on the belly. The game lights flanks and belly weakly, so they are painted bright.

DARK, BROWN, PALE, RUST, BELLY = (np.array(c, float) for c in ((43, 37, 34), (78, 67, 58), (128, 115, 102), (114, 87, 67), (146, 138, 129)))


SEED = 31       # of the marbling on trunk, tail and folds


def grain(u, v, seed):
    return cell_random(np.floor(u * DENSITY), np.floor(v * DENSITY), seed) - 0.5


def cloud(u, v, seed):
    """Large soft patches with a slightly ragged edge."""
    u, v = u + 0.55 * (noise(u / 0.7, v / 0.7, seed + 1) - 0.5), v + 0.55 * (noise(u / 0.7 + 9, v / 0.7, seed + 2) - 0.5)
    return 0.72 * noise(u / 1.25, v / 0.95, seed) + 0.19 * noise(u / 0.45, v / 0.40, seed + 3) + 0.09 * noise(u / 0.17, v / 0.17, seed + 4)


def folds(u, v, spacing, seed):
    """Wrinkles across the length, at uneven distances; 1 in the depth of one."""
    turn = (u + 0.10 * noise(u, v / 0.35, seed)) / spacing + 1.6 * noise(u / 0.9, 0 * u, seed + 5)
    return step(0.24, 0.06, np.abs(turn % 1.0 - 0.5)) * (0.35 + 0.65 * cell_random(np.floor(turn), np.zeros(len(u)), seed))


def marbled(u, v, seed, light=0.0):
    """Brown with blackish and with washed, paler patches; `light` shifts the balance."""
    patch = cloud(u, v, seed) + light
    colour = np.broadcast_to(BROWN, (len(u), 3)) * (0.93 + 0.14 * noise(u / 0.35, v / 0.35, seed + 6))[:, None]
    colour = mix(colour, mix(np.broadcast_to(PALE, (len(u), 3)), RUST, step(0.52, 0.80, noise(u / 1.6 + 5, v / 1.3, seed + 7)) * 0.55), 0.74 * step(0.51, 0.65, patch))
    # Blackish pepper gathers round the dark patches.
    pepper = step(0.62, 0.72, noise(u / 0.095, v / 0.095, seed + 9)) * step(0.62, 0.50, patch)
    return mix(colour, DARK, np.maximum(0.80 * step(0.48, 0.38, patch), 0.50 * pepper)) * (1 + 0.05 * grain(u, v, seed + 8))[:, None]


def wart_rows():
    """Rows of warts, mostly in pairs, as (d, share of the way from the back to the lip): along the lip, behind and between the eyes."""
    rows = []
    for line, count in (([(0.55, 0.82), (1.6, 0.80), (2.8, 0.76)], 7), ([(1.45, 0.40), (2.2, 0.50), (3.1, 0.56), (3.9, 0.55)], 6), ([(0.55, 0.32), (1.1, 0.26), (2.0, 0.22)], 4)):
        line = np.array(line)
        for i in range(count):
            t = i / (count - 1) * (len(line) - 1)
            rows.append([np.interp(t, range(len(line)), line[:, k]) for k in (0, 1)])
    return np.array(rows)


def warts(d, v, places, scale):
    """Light on top and dark below, for pairs of warts at the places given."""
    top, foot = np.zeros(len(d)), np.zeros(len(d))
    for i, (pd, pv) in enumerate(places):
        for half in ((-0.065, 0.065) if i % 4 != 3 else (0.0,)):
            at_d, at_v = pd + half + 0.10 * (cell_random(i, 1, 5) - 0.5), pv * scale + 0.10 * (cell_random(i, 2, 5) - 0.5) * scale + 0.3 * half
            top = np.maximum(top, step(0.050, 0.030, np.hypot(d - at_d, v - at_v)))
            foot = np.maximum(foot, step(0.055, 0.030, np.hypot(d - at_d, v - at_v - 0.045)))
    return top, foot


def paint_skin(attrs):
    d, s, g, y, x = attrs.T
    on_head, on_tail = step(4.5, 3.7, d), step(11.2, 12.6, d)
    colour = marbled(d, s, SEED, light=-0.01)
    # The head is darker in front, finely speckled with rust; the sides of head and neck are a paler, greyish brown.
    fleck = step(0.50, 0.64, noise(d / 0.085, s / 0.085, 31) * 0.5 + 0.5 * noise(d / 0.55, s / 0.5, 32))
    crown = mix(np.broadcast_to((70, 57, 49.0), (len(d), 3)), (116, 90, 69), 0.50 * fleck)
    crown = mix(crown, DARK, 0.55 * step(0.50, 0.62, noise(d / 0.9, s / 0.8, 33)))
    colour = mix(colour, crown, 0.68 * on_head * step(4.2, 2.9, d + 0.8 * noise(d, s, 34)))
    colour = mix(colour, (122, 105, 92), 0.58 * on_head * step(0.30, 0.46, g + 0.10 * (noise(d / 0.6, s / 0.6, 35) - 0.5)))
    # The furrow of the back, and wrinkles across the flank.
    colour = colour * (1 - 0.22 * step(0.09, 0.02, np.abs(s)) * step(2.0, 2.8, d) * step(11.6, 10.6, d))[:, None]
    wrinkle = folds(d, s, 0.42, 41)
    colour = colour * (1 - 0.17 * wrinkle * step(0.18, 0.30, g) * step(4.6, 5.4, d) * step(12.6, 11.4, d) * (0.4 + 0.6 * noise(d / 0.6, s / 0.5, 42)))[:, None]
    # The fin of the tail is a little darker along its edge, the end of the tail as a whole.
    colour = mix(colour, DARK, 0.45 * on_tail * step(0.16, 0.03, g) + 0.25 * step(16.8, 18.2, d))
    # Belly and throat.
    line = np.interp(d, [2.9, 4.4, 11.0, 12.5, 18.4], [0.68, 0.72, 0.74, 0.90, 0.97]) + 0.05 * (noise(d / 0.5, s / 0.5, 51) - 0.5)
    belly = BELLY * (0.94 + 0.12 * noise(d / 0.8, s / 0.6, 52))[:, None]
    colour = mix(colour * (1 + 0.24 * step(0.12, 0.60, g))[:, None], belly, 0.85 * step(line - 0.06, line + 0.05, g))
    # The mouth runs on as a crease; behind the head the throat is folded.
    lip = np.interp(d, [0, 0.42, 1.25, 2.1, 2.9, 3.35], [0.80, 0.80, 0.84, 0.88, 0.89, 0.80])
    crease = np.maximum(step(0.045, 0.012, np.abs(y - lip)) * step(3.40, 3.15, d), step(0.09, 0.02, np.abs(d - 4.12 + 0.35 * (g - 0.7))) * step(0.42, 0.60, g) * 0.38)
    top, foot = warts(d, np.abs(s) / 1.62, wart_rows(), 1.0)
    colour = mix(colour, (44, 36, 33), 0.26 * foot)
    colour = mix(colour, (150, 131, 114), 0.36 * top)
    return colour * (1 - 0.60 * crease)[:, None]


def paint_fold(attrs):
    d, side, t = attrs.T
    v = side * (1.35 + 0.35 * t)
    colour = mix(marbled(d, v, SEED, light=0.01), (124, 108, 96), 0.22) * 1.12
    colour = mix(colour, BELLY, 0.65 * step(1.15, 1.7, t))
    wrinkle = folds(d, v, 0.38, 43)
    colour = colour * (1 - 0.17 * wrinkle * (0.4 + 0.6 * noise(d / 0.5, v, 44)))[:, None]
    return colour * (1 - 0.20 * step(0.28, 0.0, t) + 0.12 * step(0.25, 0.0, np.abs(t - 0.95)))[:, None]


def paint_nose(attrs):
    x, y, _ = attrs.T
    colour = mix(np.broadcast_to((80, 66, 57.0), (len(x), 3)), (122, 96, 74), 0.5 * step(0.5, 0.65, noise(x / 0.15 + 9, y / 0.13, 61))) * 1.18
    colour = mix(colour, (22, 17, 16), 0.85 * step(0.062, 0.035, np.hypot(np.abs(x) - 0.27, y - 0.965)))
    return colour * (1 - 0.40 * step(0.84, 0.81, y))[:, None]


def paint_jaw(attrs):
    d, g = attrs.T
    round_ = 0.56 + 0.44 * g        # as on the throat behind it, so that the colours meet
    colour = np.broadcast_to((106, 92, 81.0), (len(d), 3)) * 1.24
    colour = mix(colour, (88, 74, 66), 0.6 * step(0.52, 0.66, noise(d / 0.6, g / 0.4, 71)) * step(0.65, 0.35, g) * step(2.9, 2.3, d))
    line = 0.68 + 0.05 * (noise(d / 0.5, g, 51) - 0.5)
    colour = mix(colour, BELLY * (0.94 + 0.12 * noise(d / 0.8, g * 2, 52))[:, None], 0.85 * step(line - 0.06, line + 0.05, round_))
    colour = colour * (1 - 0.30 * step(0.42, 0.15, d))[:, None]      # the tip of the chin looks ahead, into the light
    places = np.array([(0.75, 0.20), (1.2, 0.22), (1.65, 0.21), (2.1, 0.22), (2.55, 0.23), (1.0, 0.42), (1.7, 0.45), (2.4, 0.45)])
    top, foot = warts(d, g * 1.5, places, 1.5)
    colour = mix(mix(colour, (60, 50, 46), 0.28 * foot), (172, 160, 147), 0.45 * top)
    return colour * (1 - 0.38 * step(0.055, 0.02, g))[:, None] * (1 + 0.04 * grain(d, g * 1.5, 72))[:, None]


def paint_eye(attrs):
    a, b = attrs.T
    r = np.hypot(a, b)
    colour = ramp(r, [0.30, 0.62, 0.95], [(84, 84, 84), (122, 123, 120), (146, 141, 132)])
    colour = mix(colour, (14, 13, 14), step(0.56, 0.44, r))
    colour = mix(colour, (204, 206, 204), step(0.20, 0.12, np.hypot(a + 0.26, b - 0.30)))
    colour = mix(colour, (142, 126, 112), step(0.92, 1.0, r))
    return mix(colour, (58, 47, 41), step(1.12, 1.30, r))


def paint_leg(attrs, seed):
    t, v, turn = attrs.T
    colour = mix(marbled(t * 1.25, v * 1.25, seed), (112, 97, 86), 0.18) * 1.12
    below = step(0.62, 0.78, turn) * step(1.0, 0.92, turn)
    wrinkle = folds(t, v, 0.34, 82)
    return mix(colour, BELLY, 0.45 * below) * (1 - 0.12 * wrinkle)[:, None]


def paint_palm(attrs, seed):
    p, q, _ = attrs.T
    return mix(marbled(p * 1.4, q * 1.4, seed, light=0.05), (112, 96, 85), 0.65) * 1.05


def paint_toe(attrs, seed):
    t, across, _ = attrs.T
    colour = mix(np.broadcast_to((138, 119, 104.0), (len(t), 3)), (92, 77, 68), step(0.45, 0.65, noise(t / 0.22, across / 0.8, seed)) * 0.7)
    colour = mix(colour, (62, 51, 46), 0.75 * step(0.62, 0.90, t))
    return colour * (1 - 0.25 * step(0.6, 1.0, np.abs(across)))[:, None]


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = LAYOUT["mouth"]
    colour[y:y + 31, x:x + 29] = ramp(np.linspace(0, 1, 31), [0, 0.5, 1], [(190, 152, 140), (164, 112, 106), (84, 48, 46)])[:, None]
    colour[y:y + 31, x:x + 4], colour[y:y + 31, x + 25:x + 29] = (60, 49, 43), (60, 49, 43)       # the lips
    colour[y:y + 5, x:x + 29] = (60, 49, 43)
    alpha[y:y + 31, x:x + 29] = True
    painters = {"skin": paint_skin, "fold_right": paint_fold, "fold_left": paint_fold, "nose": paint_nose, "jaw": paint_jaw, "eye": paint_eye}
    for index, name in enumerate(LIMBS):
        painters[f"{name}_upper"] = lambda a, i=index: paint_leg(a, 100 + 20 * i)
        painters[f"{name}_lower"] = lambda a, i=index: paint_leg(a, 100 + 20 * i)
        painters[f"{name}_palm"] = lambda a, i=index: paint_palm(a, 104 + 20 * i)
        painters[f"{name}_toe"] = lambda a, i=index: paint_toe(a, 107 + 20 * i)
    for island, painter in painters.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        part = np.zeros_like(colour)
        part[mask] = painter(attrs[mask])
        part, wide = paintkit.bleed(part, mask, 2)
        fresh = mask | (wide & ~alpha)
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
    faces = model.faces()
    for face in faces:
        uvs = np.asarray(face.uvs)
        if uvs.min() < 0 or uvs[:, 0].max() > WIDTH or uvs[:, 1].max() > HEIGHT:
            raise ValueError(f"{face.island} leaves the texture: {uvs.min(axis=0)} to {uvs.max(axis=0)}")
    masks = {name: paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0 for name in {f.island for f in faces}}
    for a in masks:
        for b in masks:
            if a < b and (masks[a] & masks[b]).any():
                raise ValueError(f"{a} and {b} share texels, at {np.argwhere(masks[a] & masks[b])[:3, ::-1].tolist()}")


# ---------------------------------------------------------------------------------------------
# Animations. The trunk is turned first; then each leg is set so that its foot is where it should be in the world.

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


class Trunk:
    """Rotations and height of the trunk over the phase, written to the clip and known to the legs."""

    def __init__(self, clip, height, **turns):
        self.height, self.turns = height, turns
        clip.track("body", "position", lambda phase: (0, height(phase), 0))
        for name, function in turns.items():
            clip.rotate(name, function)

    def place(self, name, phase):
        """Rotation and shift of a bone in the world."""
        turn, shift = np.eye(3), np.zeros(3)
        for bone in {"body": ("body",), "rear": ("body", "rear")}[name]:
            own, pivot = matrix_of(self.turns.get(bone, lambda p: (0, 0, 0))(phase)), np.array(PIVOT[bone])
            move = pivot - own @ pivot + ((0, self.height(phase), 0) if bone == "body" else (0, 0, 0))
            turn, shift = turn @ own, turn @ move + shift
        return turn, shift


def reach(limb, side, shoulder, target, lift):
    """World rotations of both pieces of a leg, whose sole is to be at `target`; found step by step. The lower piece is
    tilted as little as the distance allows, and rolls over toes or heel instead of sinking into the ground."""
    flip = np.array((side, 1, 1))
    elbow, sole = limb.joints[1] * flip, limb.sole * flip
    long = np.linalg.norm(limb.joints[1] - limb.joints[0])
    corners = [(limb.wrist + p * limb.heading + q * limb.across) * flip - sole for p, q in ((-PALM_BACK, 0), (0.70, 0), (0.45, 0.45), (0.45, -0.45))]
    guess = np.zeros(3)

    def turned(v):
        return matrix_of(np.degrees(v))

    def ground(own):
        return target + (0, lift - min(0.0, *((own @ corner)[1] for corner in corners)), 0)

    def miss(v):
        own = turned(v)
        return np.array([2.4 * (np.linalg.norm(ground(own) + own @ (elbow - sole) - shoulder) - long), 0.10 * v[0], 0.05 * v[1], 0.10 * v[2]])
    for _ in range(30):
        now = miss(guess)
        slope = np.stack([(miss(guess + step_) - now) / 1e-5 for step_ in np.eye(3) * 1e-5], axis=1)
        guess = guess - 0.6 * np.linalg.lstsq(slope, now, rcond=None)[0]
    own = turned(guess)
    joint = ground(own) + own @ (elbow - sole)
    return between(elbow - limb.joints[0] * flip, joint - shoulder), own, abs(np.linalg.norm(joint - shoulder) - long)


def stand(clip, trunk, foot):
    """Sets all legs: `foot(leg, side, phase)` says how far its sole is from its place in the rest pose, and how high."""
    for limb in LIMBS.values():
        for side, sign in (("right", 1), ("left", -1)):
            known = {}

            def solve(phase, limb=limb, side=side, sign=sign, known=known):
                if phase not in known:
                    turn, shift = trunk.place(limb.parent, phase)
                    move, lift = foot(limb.name, side, phase)
                    shoulder = turn @ (limb.joints[0] * (sign, 1, 1)) + shift
                    upper, lower, error = reach(limb, sign, shoulder, limb.sole * (sign, 1, 1) + np.asarray(move) * (sign, 1, 1), lift)
                    if error > 0.07:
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


STRIDE_TIME, ON_GROUND, HALF_STEP = 1.6, 0.62, 0.62      # seconds, share of them, units: 1.25 units a second


def animations():
    sine, clips = animkit.sine, {}

    # Hanging in the water, legs loose, the tail barely waving.
    idle = animkit.Clip(5.0, 40)
    idle.track("body", "position", lambda phase: (0, 0.16 + 0.10 * sine(phase), 0))
    animkit.yaw_wave(idle, [("body", 1.0, 0), ("head", 1.2, 200), ("rear", 1.8, 40), ("tail", 4.5, 90), ("tail_tip", 8.0, 150)])
    for leg, upper, lower in (("front", (1, -0.24, 0.25), (0.75, -0.55, -0.25)), ("hind", (1, -0.20, 0.30), (0.75, -0.50, 0.40))):
        for side, late in (("right", 0), ("left", 70)):
            late += 120 * (leg == "hind")
            point(idle, leg, side, lambda phase, u=upper, w=lower, l=late: (np.add(u, (0, 0.07 * sine(phase, 1, l), 0.06 * sine(phase, 1, l + 60))), np.add(w, (0, 0.10 * sine(phase, 1, l + 50), 0.10 * sine(phase, 1, l)))))
    clips["idle"] = idle

    # Swimming: a wave runs down the trunk and grows towards the tip of the tail, the legs lie along the body.
    def swim(length, steps, wide):
        clip = animkit.Clip(length, steps)
        animkit.yaw_wave(clip, [("body", 6.5 * wide, 0), ("head", 5.0 * wide, 170), ("rear", 13.0 * wide, 60), ("tail", 17.0 * wide, 120), ("tail_tip", 18.0 * wide, 180)])
        for side, late in (("right", 0), ("left", 180)):
            point(clip, "front", side, lambda phase, l=late: ((0.62 + 0.03 * sine(phase, 1, l), -0.34, 1), (0.10 + 0.05 * sine(phase, 1, l + 40), 0.02, 1)), trail=(0.35, -1, 0))
            point(clip, "hind", side, lambda phase, l=late: ((0.52 + 0.03 * sine(phase, 1, l + 60), -0.22, 1), (0.04 + 0.05 * sine(phase, 1, l + 100), 0.08, 1)), trail=(0.35, -1, 0))
        return clip
    clips["swim"] = swim(1.5, 24, 1.0)
    clips["dart"] = swim(0.65, 20, 1.25)

    # Walking: a front foot and the hind foot across from it step together, and the trunk bends to carry both ahead. While
    # a foot is on the ground it moves back exactly as fast as the animal goes ahead.
    crawl = animkit.Clip(STRIDE_TIME, 32)

    def ahead(leg, side, phase):
        at = (phase - (0.0 if (leg == "front") == (side == "left") else 0.5)) % 1.0
        if at < ON_GROUND:
            way, lift = 1 - 2 * at / ON_GROUND, 0.0
        else:
            swing = (at - ON_GROUND) / (1 - ON_GROUND)
            way, lift = -np.cos(np.pi * swing), 0.26 * np.sin(np.pi * swing)
        return (-0.10, 0, -HALF_STEP * way + (0.10 if leg == "front" else 0.0)), lift
    bend = 0.02
    trunk = Trunk(crawl, height=lambda phase: -0.12 + 0.03 * sine(phase, 2),
                  body=lambda phase: (0, 7.0 * np.cos(2 * np.pi * (phase - bend)), 1.6 * sine(phase)),
                  rear=lambda phase: (0, -14.0 * np.cos(2 * np.pi * (phase - bend)), 0))
    crawl.rotate("head", lambda phase: (0, -5.5 * np.cos(2 * np.pi * (phase - bend)), 0))
    crawl.rotate("tail", lambda phase: (1.0, 11.0 * np.cos(2 * np.pi * (phase - bend - 0.06)), 0))
    crawl.rotate("tail_tip", lambda phase: (0.5, 11.0 * np.cos(2 * np.pi * (phase - bend - 0.22)), 0))
    stand(crawl, trunk, ahead)
    clips["crawl"] = crawl

    # Lying among the stones, belly on the ground: it rocks slowly from side to side, as these animals do to bring fresh water to
    # their skin, and the throat pulses.
    rest = animkit.Clip(8.0, 48)
    trunk = Trunk(rest, height=lambda phase: -0.27, body=lambda phase: (0, 0, 1.3 * sine(phase)), rear=lambda phase: (0, 0.6 * sine(phase, 1, 60), 0))
    rest.rotate("head", lambda phase: (0.8, 1.0 * sine(phase, 1, 90), -0.6 * sine(phase)))
    animkit.yaw_wave(rest, [("tail", 2.0, 90), ("tail_tip", 3.5, 150)])
    rest.track("jaw", "scale", lambda phase: (1, 1 + 0.045 * sine(phase, 4), 1))
    stand(rest, trunk, lambda leg, side, phase: ((0.10, 0, 0), 0.0))
    clips["rest"] = rest

    # The gulp, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (23, 0, 0))
    clips["gape"] = gape
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    animal = build()
    print(f"{len(animal.faces())} faces, {animal.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", animal.json(bounds=(2.0, 0.6, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(animal) if args.layout else paint(animal)))
    check_layout(animal)
