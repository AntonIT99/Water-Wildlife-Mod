"""Hellbender (Cryptobranchus alleganiensis): model, texture and animations.

    python tools/species/hellbender.py            writes the three asset files
    python tools/species/hellbender.py --layout   writes a texture that shows the layout instead

A salamander of 48 cm from the snout to the tip of the tail at real size: 16 units to the block, so 7.68 units. Lengths
below are `d`, units behind the snout; heights are `y` above the ground, on which it stands. Proportions follow
photographs: head flat, as broad as the trunk and a sixth of the length, trunk broader than high, tail a third of the length
and strongly compressed. The loose fold along each flank, through which the animal takes up most of its oxygen, is a
pleated sheet of its own. The sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, segment_distance, step

NAME = "hellbender"
WIDTH, HEIGHT = 512, 256
DENSITY = 62        # texels per unit: a texel is a millimetre
FOOT_DENSITY = 84
EYE_DENSITY = 110
LENGTH = 7.68


def z(d):
    return d - LENGTH / 2


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape. A half ring has six points: middle of the back, edge of the back, shoulder, lower side, edge of the belly, middle of
# the belly. On the head the lower side is the edge of the upper jaw. The middle of the back lies in a shallow furrow.
# Where points coincide the face between them vanishes.

NECK, WAIST, VENT, TAIL_MIDDLE = 1.20, 3.05, 5.10, 6.30     # the joints
CORNER = 0.80                                               # of the mouth
OUTLINE = Profile(("top", "bot", "w"), [
    (0.80, 0.590, 0.125, 0.465), (1.00, 0.605, 0.125, 0.445), (1.20, 0.590, 0.130, 0.385), (1.62, 0.655, 0.115, 0.425), (2.30, 0.700, 0.100, 0.470), (3.05, 0.710, 0.095, 0.480),
    (3.85, 0.690, 0.100, 0.455), (4.55, 0.655, 0.125, 0.375), (5.10, 0.655, 0.165, 0.245), (5.70, 0.715, 0.150, 0.165), (6.30, 0.745, 0.140, 0.120),
    (6.90, 0.710, 0.165, 0.080), (7.42, 0.590, 0.235, 0.045), (7.68, 0.440, 0.330, 0.014)])
TRUNK = np.array([(0.50, 0.0), (0.92, 0.30), (0.98, 0.66), (0.66, 0.95)])
THROAT = np.array([(0.54, 0.0), (0.94, 0.36), (0.985, 0.763), (0.64, 0.97)])
TAIL = np.array([(0.44, 0.20), (1.0, 0.47), (0.92, 0.76), (0.0, 1.0)])
FURROW = Profile(("deep",), [(0.80, 0.040), (1.2, 0.030), (2.3, 0.022), (4.5, 0.022), (5.1, 0.0), (7.68, 0.0)])

# The head before the corner of the mouth: d, top, edge of the upper jaw, half width; how far the sides lie back; furrow.
HEAD = [(0.0, 0.350, 0.262, 0.245, 0.105, 0.0), (0.150, 0.425, 0.250, 0.372, 0.105, 0.010), (0.420, 0.520, 0.241, 0.440, 0.040, 0.026)]
MOUTH = len(HEAD)       # the ring at the corner of the mouth
# The lower jaw: d, edge, chin, half width, how far the sides lie back.
JAW = [(0.018, 0.270, 0.195, 0.236, 0.105), (0.165, 0.259, 0.148, 0.361, 0.102), (0.430, 0.250, 0.126, 0.429, 0.040), (0.830, 0.243, 0.117, 0.456, 0.0)]


def section(d):
    top, bot, w = (float(OUTLINE(name, d)) for name in ("top", "bot", "w"))
    throat, tail = np.interp(d, [CORNER, NECK, 1.62], [1, 0.6, 0]), np.interp(d, [4.55, 5.70], [0, 1])
    shape = THROAT * throat + TAIL * tail + TRUNK * (1 - throat - tail)
    ring = np.array([(fx * w, top - fy * (top - bot), z(d)) for fx, fy in [(0, 0), *shape, (0, 1)]])
    ring[0, 1] -= float(FURROW("deep", d))
    return ring


def head_ring(d, top, lip, w, back, furrow):
    ring = np.array([(fx * w, top - fy * (top - lip), z(d)) for fx, fy in [(0, 0), (0.55, 0.0), (0.96, 0.50), (1.0, 1.0)]] + [(0.5 * w, lip + 0.02, z(d)), (0, lip + 0.03, z(d))])
    ring[0, 1] -= furrow
    ring[:, 2] += back * (ring[:, 0] / w) ** 2     # the snout is round when seen from above
    if d == 0:
        ring[:4, 2] += 0.07 * (ring[:4, 1] - lip) / (top - lip)     # and slopes back when seen from the side
    return ring


STRETCH = {"head": (CORNER, 1.00, NECK), "body": (NECK, 1.62, 2.30, WAIST), "rear": (WAIST, 3.85, 4.55, VENT), "tail": (VENT, 5.70, TAIL_MIDDLE), "tail_tip": (TAIL_MIDDLE, 6.90, 7.42, LENGTH)}
FAR = {"head": (CORNER, NECK), "body": (NECK, 1.62, WAIST), "rear": (WAIST, 4.55, VENT), "tail": (VENT, TAIL_MIDDLE), "tail_tip": (TAIL_MIDDLE, 7.42, LENGTH)}
PARENT = {"head": "body", "body": "root", "rear": "body", "tail": "rear", "tail_tip": "tail"}
PLACES = sorted({d for stations in STRETCH.values() for d in stations})
PIVOT = {"root": (0, 0.38, 0), "body": (0, 0.38, z(2.0)), "head": (0, 0.36, z(NECK)), "jaw": (0, 0.245, z(0.80)), "rear": (0, 0.38, z(WAIST)),
         "tail": (0, 0.40, z(VENT)), "tail_tip": (0, 0.44, z(TAIL_MIDDLE))}

# The fold along the flank: how far it stands off along the body; its creases, four to a pleat.
FOLD = Profile(("reach",), [(1.78, 0.02), (2.05, 0.125), (2.6, 0.165), (3.7, 0.170), (4.15, 0.140), (4.42, 0.02)])
FOLD_FROM, FOLD_TO, CREASES, FOLD_WIDE = 1.78, 4.42, 29, 0.24

# Legs of the right side: shoulder, elbow, wrist, direction of the foot; thickness there; angles and lengths of the toes from the wrist.
LEGS = {"front": dict(joints=[(0.235, 0.320, z(1.57)), (0.720, 0.330, z(1.80)), (0.865, 0.095, z(1.50))], heading=(0.55, 0, -1), radii=(0.165, 0.140, 0.105),
                      toes=[(-54, 0.200), (-18, 0.248), (16, 0.250), (52, 0.196)], parent="body"),
        "hind": dict(joints=[(0.190, 0.330, z(4.60)), (0.665, 0.345, z(4.36)), (0.830, 0.100, z(4.64))], heading=(1, 0, -0.55), radii=(0.185, 0.150, 0.108),
                     toes=[(-74, 0.190), (-38, 0.238), (-5, 0.265), (28, 0.256), (62, 0.200)], parent="rear")}
FOOT_BACK, FOOT_LONG, FOOT_WIDE = 0.10, 0.315, 0.235

EYE = dict(d=0.440, across=0.38, radius=0.038)      # `across`: its place between the edge of the back and the cheek
EYE_RIM = 1.5
LAYOUT = {"right": (4, 2), "left": (4, 92), "front_upper": (4, 188), "front_lower": (64, 188), "hind_upper": (122, 188), "hind_lower": (190, 188), "front_foot": (246, 188), "hind_foot": (292, 188),
          "jaw": (340, 188), "nose": (406, 188), "mouth": (442, 188), "eye": (460, 188), "fold": (246, 236), "front_flap": (430, 214), "hind_flap": (430, 234)}


# ---------------------------------------------------------------------------------------------

class Skin:
    """The rings of head and trunk, unrolled into one strip for each side, since the blotches of the two differ."""

    def __init__(self):
        self.rings = [head_ring(*ring) for ring in HEAD] + [section(d) for d in PLACES]
        self.loft = Loft(self.rings, DENSITY, anchor=2)
        low = np.concatenate(self.loft.flat).min(axis=0)
        self.flat = [flat - low for flat in self.loft.flat]
        self.index = {round(d, 4): i + MOUTH for i, d in enumerate(PLACES)}
        self.arc = []
        for ring in self.rings:
            self.arc.append(np.concatenate([[0], np.cumsum(np.hypot(*np.diff(ring[:, :2], axis=0).T))]))
        # On the head the share of the girth counts as if the mouth were closed, so that the pattern runs on.
        for i in range(MOUTH):
            self.arc[i] = np.concatenate([self.arc[i][:4], self.arc[i][3] + np.array([0.16, 0.42]) * self.arc[i][3] / self.arc[MOUTH][3]])

    def at(self, d):
        return self.index[round(d, 4)]

    def uv(self, i, k, side):
        return self.flat[i][k] + LAYOUT["right" if side > 0 else "left"]

    def attrs(self, i, k, side):
        x, y, depth = self.rings[i][k]
        return depth - z(0), side * self.arc[i][k], self.arc[i][k] / self.arc[i][-1], y, x

    def add(self, mesh, rows, points, far=False):
        for a, b in zip(rows, rows[1:]):
            centre = (0, np.mean([self.rings[i][[0, -1], 1].mean() for i in (a, b)]), self.rings[a][0, 2] / 2 + self.rings[b][0, 2] / 2)
            for k, m in zip(points, points[1:]):
                corners = [(a, k), (b, k), (b, m), (a, m)]
                for side in (1, -1):
                    mesh.add([self.rings[i][j] * (side, 1, 1) for i, j in corners], [self.uv(i, j, side) for i, j in corners], inside=centre,
                             island="skin", attrs=[self.attrs(i, j, side) for i, j in corners], mirrored=far)

    def sleeve(self, mesh, d, reach, points, wide=0.86, high=0.95):
        """Moves with the hind part and fills the gap that opens on the outside of a bend."""
        i = self.at(d)
        ring = self.rings[i]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (wide, high, 1) + centre - (0, 0, reach)
        for k, m in zip(points, points[1:]):
            for side in (1, -1):
                near = [self.uv(i, k, side), self.uv(i, m, side)]
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[m], inner[m])], [near[0] + (reach * DENSITY, 0), near[0], near[1], near[1] + (reach * DENSITY, 0)],
                         inside=centre, island="skin", mirrored=True)


def mouth_uv(across, depth):
    x, y = LAYOUT["mouth"]
    return x + 1.5 + across * 9, y + 1.5 + depth * 18


def add_mouth(head, skin):
    for a in range(MOUTH):
        for side in (1, -1):
            corners = [(a, 5), (a + 1, 5), (a + 1, 3), (a, 3)]
            points = [skin.rings[i][j] * (side, 1, 1) if i < MOUTH else np.array([0 if j == 5 else side * skin.rings[i][3, 0], skin.rings[i][3, 1] + (0.03 if j == 5 else 0), z(CORNER)]) for i, j in corners]
            head.add(points, [mouth_uv(j == 3, i / MOUTH) for i, j in corners], outward=(0, -1, 0), island="mouth")
    corner = skin.rings[MOUTH]       # the back of the mouth
    head.add([corner[3], corner[3] * (-1, 1, 1), corner[4] * (-1, 1, 1), corner[4]], [mouth_uv(0, 1), mouth_uv(1, 1), mouth_uv(1, 0.92), mouth_uv(0, 0.92)], outward=(0, 0, -1), island="mouth")


def add_nose(head, skin, far=False):
    x, y = LAYOUT["nose"]
    ring = skin.rings[0]
    for side in (1, -1):
        points = [ring[k] * (side, 1, 1) for k in (0, 1, 2, 3)] + [np.array([0, ring[3, 1], ring[5, 2]])]
        uvs = [(x + 17 + p[0] * DENSITY, y + 2 + (ring[0, 1] - p[1]) * DENSITY) for p in points]
        attrs = [(p[0], p[1], 0) for p in points]
        for corners in ((0, 1, 2, 4), (2, 3, 4)):
            head.add([points[k] for k in corners], [uvs[k] for k in corners], outward=(0, 0, -1), island="nose", attrs=[attrs[k] for k in corners], mirrored=far)


class JawSkin:
    def __init__(self):
        self.rings = []
        for d, lip, chin, w, back in JAW:
            ring = np.array([(w, lip, z(d)), (0.66 * w, chin + 0.10 * (lip - chin), z(d)), (0, chin, z(d))])
            ring[:, 2] += back * (ring[:, 0] / w) ** 2
            if not self.rings:
                ring[1:, 2] += 0.05     # the chin lies behind the lip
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
                mesh.add([self.rings[i][0] * (s, 1, 1) - (0, 0.012, 0) for i, s in ((a, 1), (b, 1), (b, -1), (a, -1))],
                         [mouth_uv(0.7 * s, 0.1 + 0.9 * i / 3) for i, s in ((a, 0), (b, 0), (b, 1), (a, 1))], outward=(0, 1, 0), island="mouth")
        for side in (1, -1):
            mesh.add([self.rings[0][k] * (side, 1, 1) for k in (0, 1, 2)] + [self.rings[0][0] * (0, 1, 1) - (0, 0, JAW[0][4])],
                     [self.flat[0][k] + (1.5, 0) for k in (0, 1, 1)] + [self.flat[0][0] + (1.5, 0)], outward=(0, 0, -1), island="jaw", mirrored=True)


def add_eye(mesh, skin, side, far=False):
    """A bead that hardly stands out of the slope between crown and cheek."""
    a, b = skin.rings[MOUTH - 1], skin.rings[MOUTH]
    share = (z(EYE["d"]) - a[1, 2]) / (b[1, 2] - a[1, 2])
    edge, cheek = (a[k] + share * (b[k] - a[k]) for k in (1, 2))
    spot = edge + EYE["across"] * (cheek - edge)
    normal = unit(np.cross(cheek - edge, b[1] - a[1]))
    normal = normal * np.sign(normal[0])
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal) * np.sign(np.cross(back, normal)[1])
    corner = np.array(LAYOUT["eye"]) + EYE["radius"] * EYE_RIM * EYE_DENSITY + 1

    def point(share, degrees, height):
        a, b = EYE["radius"] * share * np.cos(np.radians(degrees)), EYE["radius"] * share * np.sin(np.radians(degrees))
        return (spot + a * back + b * up + height * normal) * (side, 1, 1), corner + EYE_DENSITY * np.array([a, -b]), (a / EYE["radius"], b / EYE["radius"])
    if far:
        faces = [[point(1.2, a, 0.012) for a in (45, 135, 225, 315)]]
    else:
        turns = np.arange(6) * 60
        outer, inner = [point(EYE_RIM, a, -0.012) for a in turns], [point(0.95, a, 0.020) for a in turns]
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)] + [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
    for face in faces:
        mesh.add([p for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye", attrs=[a for _, _, a in face], mirrored=far or side < 0)


def fold_point(i, q, smooth=False):
    """A point of the right fold: at its `i`th crease, on the body (q = 0) or on the free edge (q = 1), which goes up and out for two
    creases and down and in for the next two."""
    d = FOLD_FROM + (FOLD_TO - FOLD_FROM) * (i + (0.30 * (cell_random(i // 2, 9, 4) - 0.5) + (0.12 if i % 2 == 0 else -0.12) if 0 < i < CREASES else 0)) / CREASES
    ring = section(d)
    root = ring[2] + 0.55 * (ring[3] - ring[2]) - (0.035, 0, 0)
    reach, turn = float(FOLD("reach", d)), 0 if smooth else (-1) ** (i // 2) * (0.40 + 0.9 * cell_random(i, 7, 3))
    edge = root + (0.035 + reach * (1 + 0.24 * turn), reach * (-0.30 + 0.40 * turn), 0.0)
    x, y = LAYOUT["fold"]
    return (edge if q else root), (x + (d - FOLD_FROM) * DENSITY, y + q * FOLD_WIDE * DENSITY), (d, q, turn)


def add_fold(mesh, creases, side, inset=0.0, far=False):
    for a, b in zip(creases, creases[1:]):
        quad = [fold_point(i, q, far) for i, q in ((a, 0), (b, 0), (b, 1), (a, 1))]
        points = [p - ((inset * (0.3 + q), inset * 0.4, 0)) for (p, _, (_, q, _)) in quad]
        mesh.add([p * (side, 1, 1) for p in points], [uv for _, uv, _ in quad], outward=(0, 1, 0), island="fold", attrs=[at for _, _, at in quad], mirrored=far or inset > 0 or side < 0)


class Leg:
    """Two four-sided pieces, the fold of skin behind them and a foot, given for the right side."""

    def __init__(self, name):
        self.name, spec = name, LEGS[name]
        self.joints, self.radii, self.toes = np.array(spec["joints"]), spec["radii"], spec["toes"]
        self.heading, self.parent = unit(spec["heading"]), spec["parent"]
        self.across = np.cross(self.heading, (0, 1, 0))
        self.wrist = self.joints[2] * (1, 0, 1)
        self.sole = self.wrist + 0.12 * self.heading       # what stands still while the animal walks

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
            for k, m in ((0, 1), (1, 3), (3, 4)) if far else ((0, 1), (1, 2), (2, 3), (3, 4)):
                corners = [(a, ta, k), (b, tb, k), (b, tb, m), (a, ta, m)]
                mesh.add([ring[j % 4] * (side, 1, 1) for ring, _, j in corners], [(x + j * wide * DENSITY, y + t * DENSITY) for _, t, j in corners],
                         inside=(np.mean([a, b], axis=(0, 1)) * (side, 1, 1)), island=f"{self.name}_{piece}", attrs=[(j * wide, t, j / 4, share + t) for _, t, j in corners], mirrored=far or side < 0)

    def flap(self, mesh, near, far_end, reach, begin, side, sag):
        """Loose skin along the hind edge."""
        x, y = LAYOUT[f"{self.name}_flap"]
        long = np.linalg.norm(far_end[3] - near[3])
        behind = [unit(ring[3] - ring[1]) for ring in (near, far_end)]
        quad = [(near[3] - 0.03 * behind[0], begin, 0), (far_end[3] - 0.03 * behind[1], begin + long, 0), (far_end[3] + reach[1] * behind[1] - (0, sag, 0), begin + long, 1), (near[3] + reach[0] * behind[0] + (0, sag, 0), begin, 1)]
        mesh.add([p * (side, 1, 1) for p, _, _ in quad], [(x + t * DENSITY, y + q * 8) for _, t, q in quad], outward=(0, 1, 0), island=f"{self.name}_flap", attrs=[(t, q) for _, t, q in quad], mirrored=side < 0)

    def add(self, upper, lower, side, far=False):
        shoulder, elbow, wrist = self.joints
        r0, r1, r2 = self.radii
        way, down = unit(elbow - shoulder), unit(wrist - elbow)
        long, short = np.linalg.norm(elbow - shoulder), np.linalg.norm(wrist - elbow)
        top, bend, end = self.ring(shoulder, way, r0), self.ring(elbow, way, r1 * 0.96), self.ring(wrist, down, r2)
        self.tube(upper, "upper", [(top, 0), (bend, long)], side, 0, far)
        # The elbow is a blunt cone round the joint, which closes the bend from outside.
        knob = [] if far else [(self.ring(elbow - 0.85 * r1 * down, down, 0.40 * r1), 0)]
        self.tube(lower, "lower", knob + [(self.ring(elbow, down, r1), 0.85 * r1), (end, 0.85 * r1 + short)], side, long, far)
        if not far:
            self.flap(upper, top, bend, (0.02, 0.085), 0, side, 0.02)
            self.flap(lower, self.ring(elbow, down, r1), end, (0.085, 0.03), long, side, -0.02)
        self.foot(lower, side, far)

    def foot(self, mesh, side, far):
        """A vaulted sheet, high at the wrist; the texture cuts the toes out of it."""
        x, y = LAYOUT[f"{self.name}_foot"]

        def point(p, q):
            height = 0.006 + np.interp(p, [-FOOT_BACK, 0.10, FOOT_LONG], [0.105, 0.075, 0.008]) * (1 - abs(q) / FOOT_WIDE * (0.4 if far else 0.92))
            return (self.wrist + p * self.heading + q * self.across + (0, height, 0)) * (side, 1, 1), (x + (p + FOOT_BACK) * FOOT_DENSITY, y + (q + FOOT_WIDE) * FOOT_DENSITY), (p, q)
        parts = [(-FOOT_BACK, FOOT_LONG)] if far else [(-FOOT_BACK, 0.10), (0.10, FOOT_LONG)]
        for halves in ([(-FOOT_WIDE, FOOT_WIDE)] if far else [(-FOOT_WIDE, 0), (0, FOOT_WIDE)]):
            for near, tip in parts:
                quad = [point(p, q) for p, q in ((near, halves[0]), (tip, halves[0]), (tip, halves[1]), (near, halves[1]))]
                mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(0, 1, 0), island=f"{self.name}_foot", attrs=[a for _, _, a in quad], mirrored=far or side < 0)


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
    skin.add(far["head"], (0, 1, MOUTH), (0, 1, 2, 3), far=True)
    for name, stations in STRETCH.items():
        skin.add(model.mesh(name), [skin.at(d) for d in stations], (0, 1, 2, 3, 4, 5))
        skin.add(far[name], [skin.at(d) for d in FAR[name]], (0, 1, 2, 3, 5) if name in ("head", "body", "rear") else (0, 2, 3, 5), far=True)
    skin.sleeve(model.mesh("body"), NECK, 0.20, (0, 1, 2, 4, 5), high=0.88)
    skin.sleeve(model.mesh("rear"), WAIST, 0.26, (0, 1, 2, 4, 5))
    skin.sleeve(model.mesh("tail"), VENT, 0.16, (0, 1, 2, 3, 5))
    skin.sleeve(model.mesh("tail_tip"), TAIL_MIDDLE, 0.10, (0, 1, 2, 3, 5))
    add_mouth(model.mesh("head"), skin)
    add_nose(model.mesh("head"), skin), add_nose(far["head"], skin, far=True)
    chin.add(model.mesh("jaw"), range(4)), chin.add(far["jaw"], (0, 1, 3), far=True)
    middle = round((WAIST - FOLD_FROM) / (FOLD_TO - FOLD_FROM) * CREASES)
    for side in (1, -1):
        add_eye(model.mesh("head"), skin, side), add_eye(far["head"], skin, side, far=True)
        # The hind part's fold begins three creases early, below the other, so that no gap opens when the back bends.
        add_fold(model.mesh("body"), range(middle + 1), side)
        add_fold(model.mesh("rear"), range(middle - 3, middle + 1), side, inset=0.02)
        add_fold(model.mesh("rear"), range(middle, CREASES + 1), side)
        add_fold(far["body"], (0, 3, 8, middle), side, far=True), add_fold(far["rear"], (middle, CREASES - 7, CREASES - 3, CREASES), side, far=True)
    for limb in LIMBS.values():
        for side, sign in (("right", 1), ("left", -1)):
            bone = f"{limb.name}_leg_{side}"
            limb.add(model.mesh(bone), model.mesh(f"{bone}_lower"), sign)
            limb.add(far[bone], far[f"{bone}_lower"], sign, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. `d` runs along the animal, `s` is the way round it from the middle of the back, positive on the right, and `g`
# the share of that way, 0 on the back and 1 on the belly. The game lights flanks and belly weakly, so they are painted bright.

OLIVE, UMBER, RUST = np.array((124, 112, 66.0)), np.array((104, 88, 54.0)), np.array((166, 108, 52.0))
DARK, BELLY = np.array((50, 42, 32.0)), np.array((168, 146, 100.0))


def grain(u, v, seed, density=DENSITY):
    return cell_random(np.floor(u * density), np.floor(v * density), seed) - 0.5


def pores(u, v, size, seed, share=1.0, radius=0.30):
    """1 in the middle of small round spots strewn irregularly, one to a square of `size`, 0 outside."""
    u, v = u / size, v / size
    best = np.zeros(np.shape(u))
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            cu, cv = np.floor(u) + i, np.floor(v) + j
            du, dv = u - cu - 0.5 - 0.7 * (cell_random(cu, cv, seed) - 0.5), v - cv - 0.5 - 0.7 * (cell_random(cu, cv, seed + 1) - 0.5)
            r = radius * (0.55 + 0.45 * cell_random(cu, cv, seed + 2))
            best = np.maximum(best, step(r + 0.10, r - 0.10, np.hypot(du, dv)) * (cell_random(cu, cv, seed + 3) < share))
    return best


def blotches(u, v, seed, size=0.30, share=0.7):
    """Irregular dark patches with soft, ragged edges, mostly apart from each other: spots in a bent grid, large and small."""
    bent_u = u + size * (0.70 * (noise(u / (0.5 * size), v / (0.5 * size), seed + 5) - 0.5) + 0.22 * (noise(u / (0.2 * size), v / (0.2 * size), seed + 6) - 0.5))
    bent_v = v + size * (0.70 * (noise(u / (0.5 * size), v / (0.5 * size), seed + 7) - 0.5) + 0.22 * (noise(u / (0.2 * size), v / (0.2 * size), seed + 8) - 0.5))
    large = pores(bent_u / 1.25, bent_v, size, seed, share, 0.45)
    return np.maximum(large, 0.85 * pores(bent_u, bent_v, 0.45 * size, seed + 9, 0.6 * share, 0.36))


def hide(u, v, seed, rust=1.0):
    """The ground colour: olive that passes into umber and, in places, into rust."""
    colour = mix(np.broadcast_to(OLIVE, (len(u), 3)), UMBER, step(0.35, 0.70, noise(u / 0.62, v / 0.45, seed)))
    colour = mix(colour, RUST, 0.55 * rust * step(0.52, 0.80, 0.7 * noise(u / 0.50, v / 0.34, seed + 1) + 0.3 * noise(u / 0.14, v / 0.14, seed + 2)))
    return colour * (1 + 0.09 * (noise(u / 0.06, v / 0.06, seed + 3) - 0.5) + 0.05 * grain(u, v, seed + 4))[:, None]


def paint_skin(attrs):
    d, s, g, y, x = attrs.T
    on_tail, on_head = step(4.7, 5.5, d), step(1.35, 1.05, d)
    trunk = step(1.45, 1.8, d) * step(4.75, 4.4, d)
    colour = hide(d, s, 11, 1 - 0.75 * on_head)
    colour = mix(colour, RUST, 0.30 * on_tail * step(0.2, 0.7, g))
    # The flanks lie in the shade, so they are painted lighter.
    flank = step(0.34, 0.56, g)
    colour = colour * (1 + 0.42 * flank + 0.14 * step(0.52, 0.60, g))[:, None]
    # The belly is paler, without a clear border.
    under = np.interp(d, [0, 1.0, 1.6, 4.4, 5.4, 7.7], [0.80, 0.74, 0.72, 0.72, 0.90, 1.0]) + 0.10 * (noise(d / 0.16, s / 0.10, 31) - 0.5)
    pale = step(under - 0.06, under + 0.09, g)
    colour = mix(colour, BELLY * (1 + 0.05 * grain(d, s, 33))[:, None], pale)
    # Blotches: strong on back and tail, faint on the head, and lost towards the belly.
    dark = blotches(d, s, 41) * (1 - 0.45 * on_head) * (1 - pale)
    colour = mix(colour, DARK, dark * (0.80 - 0.18 * flank * (1 - on_tail)))
    colour = mix(colour, DARK, 0.42 * pores(d, s, 0.095, 51, 0.40, 0.24) * (1 - pale))
    # Skin that is too wide: creases across the flank, closer and deeper towards the fold.
    turn = d / 0.150 + 1.1 * noise(d / 0.40, s / 0.22, 61) + 0.8 * s
    crease = np.abs((turn % 1.0) - 0.5) * 2
    loose = trunk * step(0.26, 0.44, g) * step(0.86, 0.70, g)
    colour = colour * (1 + loose * (0.15 * step(0.55, 0.25, crease) - 0.24 * step(0.72, 0.95, crease)))[:, None]
    colour = colour * (1 - 0.30 * trunk * step(0.07, 0.0, np.abs(g - 0.545)))[:, None]      # where the fold is joined on
    # The furrow of the back.
    colour = colour * (1 - 0.20 * step(0.045, 0.010, np.abs(s)) * step(0.45, 0.8, d) * step(5.2, 4.8, d))[:, None]
    # Edge of the keel: a little lighter, and thin.
    colour = mix(colour, (150, 120, 72), 0.45 * on_tail * step(0.055, 0.015, np.abs(s)) * (1 - 0.6 * dark))
    # The head: warts, pale lips, a shaded hollow round the eye, the folds of the throat behind the cheeks.
    colour = mix(colour, (172, 156, 100), 0.42 * pores(d, s, 0.085, 71, 0.5, 0.26) * on_head * (1 - pale))
    lips = step(0.045, 0.012, y - np.interp(d, [0, 0.15, 0.42, 0.80], [0.262, 0.250, 0.241, 0.235])) * step(0.86, 0.78, d)
    colour = mix(colour, (160, 142, 94), 0.50 * lips)
    colour = colour * (1 - 0.35 * step(0.045, 0.0, np.abs(y - 0.240)) * step(0.79, 0.82, d) * step(0.98, 0.88, d))[:, None]      # the corner of the mouth runs out into a crease
    for place, bent, strong in ((1.17, 0.16, 0.34), (1.36, 0.10, 0.18)):
        colour = colour * (1 - strong * step(0.055, 0.0, np.abs(d - place + bent * (g - 0.6))) * step(0.28, 0.5, g) * (1 - 0.6 * pale))[:, None]
    # The slope of the snout looks ahead, where the light is weakest.
    return colour * (1 + 0.16 * step(0.20, 0.05, d))[:, None]


def paint_nose(attrs):
    x, y, _ = attrs.T
    colour = hide(y + 20, x, 13) * 1.32
    colour = mix(colour, (172, 152, 102), 0.45 * step(0.292, 0.268, y))
    return mix(colour, (26, 22, 18), 0.92 * step(0.030, 0.016, np.hypot(np.abs(x) - 0.125, 1.1 * (y - 0.315))))


def paint_jaw(attrs):
    d, g = attrs.T
    colour = mix(hide(d, 0.8 + 0.4 * g, 11, 0.0) * 1.62, BELLY, step(0.22, 0.50, g)) * (1 + 0.06 * (noise(d / 0.07, g / 0.12, 7) - 0.5) + 0.05 * grain(d, g, 8))[:, None]
    colour = mix(colour, DARK, 0.42 * blotches(d, g * 0.6, 81, 0.18, 0.5) * step(0.45, 0.25, g))
    colour = mix(colour, (176, 156, 106), 0.55 * step(0.12, 0.04, g))
    return mix(colour, (184, 166, 118), 0.4 * pores(d, g * 0.6, 0.07, 83, 0.6) * step(0.4, 0.2, g))


def paint_eye(attrs):
    a, b = attrs.T
    r = np.hypot(a, b)
    colour = ramp(r, [0.35, 0.62, 0.88], [(112, 110, 94), (152, 146, 116), (112, 102, 74)])
    colour = mix(colour, (14, 14, 16), step(0.56, 0.42, r))
    colour = mix(colour, (190, 196, 192), step(0.22, 0.12, np.hypot(a + 0.18, b - 0.24)))
    # No lids: the skin just runs up to the eye, darker where it dips.
    return mix(colour, (108, 96, 60) - 34 * step(1.25, 1.0, r)[:, None] * np.ones(3), step(0.90, 1.02, r))


def leg_colour(u, v, below, seed):
    colour = hide(u + 3.0 * seed, v, 15, 0.45) * 1.12
    colour = mix(colour, DARK, 0.68 * blotches(u + 3.0 * seed, v, 91, 0.24, 0.6))
    return mix(colour, BELLY, 0.75 * below)


def paint_leg(attrs, seed):
    u, t, turn, _ = attrs.T
    colour = leg_colour(u, t, step(0.20, 0.07, np.abs(turn - 0.5)), seed)
    return colour * (1 - 0.10 * step(0.5, 0.9, 2 * np.abs(((t / 0.105 + noise(u / 0.1, t / 0.1, seed)) % 1.0) - 0.5)))[:, None]


def paint_flap(attrs, seed):
    t, q = attrs.T
    return mix(leg_colour(t, q * 0.12, np.zeros(len(t)), seed), (160, 134, 84), 0.40 * step(0.55, 0.95, q)), q < 0.80 + 0.2 * noise(t / 0.11, 0 * t, seed)


def paint_fold(attrs):
    d, q, turn = attrs.T
    colour = hide(d, 9 + q * 0.3, 17) * 1.12
    colour = mix(colour, DARK, 0.62 * blotches(d, 9 + q * FOLD_WIDE, 95, 0.24, 0.55))
    colour = mix(colour, RUST * 1.12, 0.35 * step(0.3, 0.9, q))
    colour = mix(colour, (196, 164, 106), 0.62 * step(0.74, 0.96, q))
    return colour * (0.96 + 0.13 * turn * step(0.0, 0.5, q) - 0.26 * step(0.35, 0.0, q))[:, None]


def paint_foot(attrs, limb):
    p, q = attrs.T
    solid, near_tip, groove = np.hypot((p - 0.015) / 0.120, q / 0.112) < 1, np.zeros(len(p)), np.full(len(p), 9.0)
    for degrees, long in limb.toes:
        # The toes leave the hand side by side; they are short, thick and blunt.
        base = np.array((0.055 * np.cos(np.radians(degrees)), 0.070 * np.sin(np.radians(degrees))))
        tip = long * np.array((np.cos(np.radians(degrees)), np.sin(np.radians(degrees))))
        dist, along = segment_distance(p, q, base, tip)
        solid |= dist < np.interp(along, [0, 0.7, 1], [0.046, 0.041, 0.038])
        near_tip = np.where(dist < 0.05, np.maximum(near_tip, along), near_tip)
        groove = np.minimum(groove, dist)
    colour = leg_colour(p + 7, q, np.zeros(len(p)), 5)
    colour = colour * (1 - 0.22 * step(0.016, 0.034, groove) * step(0.05, 0.12, p))[:, None]
    return mix(colour, (206, 174, 112), step(0.62, 0.95, near_tip) * 0.80), solid


def paint(model):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = LAYOUT["mouth"]
    colour[y:y + 21, x:x + 12] = ramp(np.linspace(0, 1, 21), [0, 0.6, 1], [(226, 186, 158), (198, 138, 118), (104, 62, 54)])[:, None]
    colour[y:y + 21, x + 9:x + 12] = (112, 96, 62)       # the lips, which overlap a little
    alpha[y:y + 21, x:x + 12] = True
    painters = {"skin": paint_skin, "nose": paint_nose, "jaw": paint_jaw, "eye": paint_eye, "fold": paint_fold}
    for index, limb in enumerate(LIMBS.values()):
        painters[f"{limb.name}_upper"] = lambda a, i=index: paint_leg(a, 1 + 2 * i)
        painters[f"{limb.name}_lower"] = lambda a, i=index: paint_leg(a, 2 + 2 * i)
        painters[f"{limb.name}_flap"] = lambda a, i=index: paint_flap(a, 6 + i)
        painters[f"{limb.name}_foot"] = lambda a, own=limb: paint_foot(a, own)
    for island, painter in painters.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        painted = painter(attrs[mask])
        part, solid = np.zeros_like(colour), mask.copy()
        if isinstance(painted, tuple):
            painted, solid[mask] = painted
        part[mask] = painted
        # What is cut out keeps its outline; closed skins spill over their edge.
        part, wide = (part, solid) if island.endswith(("foot", "flap")) else paintkit.bleed(part, solid, 2)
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
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        if uvs.min() < 0 or uvs[:, 0].max() > WIDTH or uvs[:, 1].max() > HEIGHT:
            raise ValueError(f"{face.island} leaves the texture: {uvs.min(axis=0)} to {uvs.max(axis=0)}")
    if count.max() > 1:
        raise ValueError(f"{int((count > 1).sum())} texels are claimed by two parts, at {np.argwhere(count > 1)[:3, ::-1].tolist()}")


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
        for bone in ("body",) if name == "body" else ("body", "rear"):
            own, pivot = matrix_of(self.turns[bone](phase)), np.array(PIVOT[bone])
            move = pivot - own @ pivot + ((0, self.height(phase), 0) if bone == "body" else (0, 0, 0))
            turn, shift = turn @ own, turn @ move + shift
        return turn, shift


def reach(limb, side, shoulder, target, lift):
    """World rotations of both pieces of a leg, whose sole is to be at `target`; found step by step. The lower piece is
    tilted as little as the distance allows, and rolls over toes or heel instead of sinking into the ground."""
    flip = np.array((side, 1, 1))
    elbow, sole = limb.joints[1] * flip, limb.sole * flip
    long = np.linalg.norm(limb.joints[1] - limb.joints[0])
    corners = [(limb.wrist + p * limb.heading + q * limb.across) * flip - sole for p, q in ((-0.06, 0), (0.29, 0), (0.17, 0.18), (0.17, -0.18))]
    guess = np.zeros(3)

    def turned(v):
        return matrix_of(np.degrees(v))

    def ground(own):
        return target + (0, lift - min(0.0, *((own @ corner)[1] for corner in corners)), 0)

    def miss(v):
        own = turned(v)
        return np.array([6 * (np.linalg.norm(ground(own) + own @ (elbow - sole) - shoulder) - long), 0.10 * v[0], 0.05 * v[1], 0.10 * v[2]])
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
                    if error > 0.03:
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


CRAWL_SPEED = 0.12 * 16     # units per second: a quarter of its length
STRIDE_TIME, ON_GROUND = 0.76, 0.60


def animations():
    sine, clips = animkit.sine, {}

    # Hanging in the water: legs loose, the tail sways.
    idle = animkit.Clip(4.0, 32)
    idle.track("body", "position", lambda phase: (0, 0.05 * sine(phase), 0))
    animkit.yaw_wave(idle, [("body", 1.2, 0), ("head", 1.5, 200), ("rear", 3.0, 40), ("tail", 7.0, 90), ("tail_tip", 12.0, 150)])
    for leg, upper, lower in (("front", (1, -0.22, 0.25), (0.62, -0.75, -0.10)), ("hind", (1, -0.20, 0.30), (0.62, -0.68, 0.45))):
        for side, late in (("right", 0), ("left", 70)):
            late += 120 * (leg == "hind")
            point(idle, leg, side, lambda phase, u=upper, w=lower, l=late: (np.add(u, (0, 0.08 * sine(phase, 1, l), 0.07 * sine(phase, 1, l + 60))), np.add(w, (0, 0.11 * sine(phase, 1, l + 50), 0.10 * sine(phase, 1, l)))))
    clips["idle"] = idle

    # Swimming: a wave runs down the trunk and grows towards the tip of the tail, the legs lie along the body.
    def swim(length, steps, wide):
        clip = animkit.Clip(length, steps)
        animkit.yaw_wave(clip, [("body", 6.0 * wide, 0), ("head", 5.0 * wide, 170), ("rear", 13.0 * wide, 60), ("tail", 20.0 * wide, 125), ("tail_tip", 21.0 * wide, 195)])
        for side, late in (("right", 0), ("left", 180)):
            point(clip, "front", side, lambda phase, l=late: ((0.52 + 0.03 * sine(phase, 1, l), -0.42, 1), (0.04 + 0.05 * sine(phase, 1, l + 40), 0.05, 1)), trail=(0.25, -1, 0))
            point(clip, "hind", side, lambda phase, l=late: ((0.30 + 0.03 * sine(phase, 1, l + 60), -0.20, 1), (0.02 + 0.06 * sine(phase, 1, l + 100), 0.18, 1)), trail=(0.25, -1, 0))
        return clip
    clips["swim"] = swim(1.0, 24, 1.0)
    clips["dart"] = swim(0.5, 20, 1.2)

    # Walking: a front foot and the hind foot across from it step together, and the trunk bends to carry both ahead. While
    # a foot is on the ground it moves back exactly as fast as the animal goes ahead.
    crawl = animkit.Clip(STRIDE_TIME, 32)
    half = CRAWL_SPEED * STRIDE_TIME * ON_GROUND / 2

    def ahead(leg, side, phase):
        at = (phase - (0.0 if (leg == "front") == (side == "left") else 0.5)) % 1.0
        if at < ON_GROUND:
            way, lift = 1 - 2 * at / ON_GROUND, 0.0
        else:
            swing = (at - ON_GROUND) / (1 - ON_GROUND)
            way, lift = -np.cos(np.pi * swing), 0.13 * np.sin(np.pi * swing)
        return (-0.05 if leg == "front" else -0.04, 0, -half * way + (0.05 if leg == "front" else 0.0)), lift
    bend = 0.02
    trunk = Trunk(crawl, lambda phase: -0.035 + 0.010 * sine(phase, 2), body=lambda phase: (0, 8.5 * np.cos(2 * np.pi * (phase - bend)), 1.5 * sine(phase)),
                  rear=lambda phase: (0, -18.0 * np.cos(2 * np.pi * (phase - bend)), 0))
    crawl.rotate("head", lambda phase: (0, -7.0 * np.cos(2 * np.pi * (phase - bend)), -1.0 * sine(phase)))
    crawl.rotate("tail", lambda phase: (1.5, 13.0 * np.cos(2 * np.pi * (phase - bend - 0.06)), 0))
    crawl.rotate("tail_tip", lambda phase: (1, 13.0 * np.cos(2 * np.pi * (phase - bend - 0.22)), 0))
    stand(crawl, trunk, ahead)
    clips["crawl"] = crawl

    # Lying flat on the ground. It rocks slowly from side to side, which moves the folds through the water: so it breathes. The
    # head lies still.
    rest = animkit.Clip(4.0, 32)
    roll = 5.0
    trunk = Trunk(rest, lambda phase: -0.080 + 0.018 * abs(sine(phase)), body=lambda phase: (0, 1.2 * sine(phase, 1, 60), roll * sine(phase)), rear=lambda phase: (0, 0.8 * sine(phase, 1, 90), 1.0 * sine(phase, 1, 40)))
    rest.rotate("head", lambda phase: (1.5, -1.2 * sine(phase, 1, 60), -0.85 * roll * sine(phase)))
    rest.rotate("tail", lambda phase: (3.0, 4.0 + 2.0 * sine(phase, 1, 90), -0.7 * roll * sine(phase)))
    rest.rotate("tail_tip", lambda phase: (1.0, 9.0 + 3.0 * sine(phase, 1, 140), -0.2 * roll * sine(phase)))
    stand(rest, trunk, lambda leg, side, phase: ((0.03, 0, 0), 0.0))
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
    animal = build()
    print(f"{len(animal.faces())} faces, {animal.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", animal.json(bounds=(1.0, 0.5, 0.15)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(animal) if args.layout else paint(animal)))
    check_layout(animal)
