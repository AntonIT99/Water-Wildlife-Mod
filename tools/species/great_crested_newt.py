"""Great crested newt (Triturus cristatus): model, textures of both sexes and animations.

    python tools/species/great_crested_newt.py            writes the four asset files
    python tools/species/great_crested_newt.py --layout   writes a texture that shows the layout instead

A newt of 15 cm from the snout to the tip of the tail at real size: 16 units to the block, so 2.4 units. Lengths below
are `d`, units behind the snout; heights are `y` above the ground, on which it stands. Proportions follow photographs:
a broad flat head, a heavy round trunk, and a tall tail a little shorter than head and body.

Both sexes share the geometry and the layout of the texture. Only a breeding male has a crest: the sheet for it is
there on every newt, and clear in the texture of the female. The texture also cuts the spikes out of it, and the gap
at the base of the tail. Bones and animations are those of the alpine newt.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, segment_distance, step

NAME = "great_crested_newt"
WIDTH, HEIGHT = 512, 256
DENSITY = 160       # texels per unit: a texel is a little under four tenths of a millimetre
FOOT_DENSITY = 210
EYE_DENSITY = 240
LENGTH = 2.4


def z(d):
    return d - LENGTH / 2


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape. A half ring has seven points: middle of the back, edge of the back, upper side, side, lower side, edge of the belly,
# middle of the belly. On the head the lower side is the edge of the upper jaw. Where points coincide the face between them vanishes.

CORNER, NECK, WAIST, VENT, TAIL_MIDDLE = 0.265, 0.36, 0.82, 1.28, 1.80     # the corner of the mouth and the joints
OUTLINE = Profile(("top", "bot", "w"), [
    (CORNER, 0.375, 0.185, 0.156), (NECK, 0.362, 0.168, 0.130), (0.48, 0.374, 0.122, 0.148), (0.65, 0.388, 0.090, 0.168),
    (WAIST, 0.390, 0.080, 0.170), (1.02, 0.382, 0.082, 0.158), (1.16, 0.364, 0.096, 0.130), (VENT, 0.348, 0.106, 0.094),
    (1.52, 0.360, 0.098, 0.060), (TAIL_MIDDLE, 0.358, 0.090, 0.042), (2.08, 0.322, 0.098, 0.026), (2.28, 0.252, 0.122, 0.012), (LENGTH, 0.180, 0.150, 0.003)])
TRUNK = np.array([(0.52, 0.055), (0.90, 0.27), (1.0, 0.54), (0.80, 0.84), (0.42, 0.98)])
THROAT = np.array([(0.54, 0.05), (0.93, 0.28), (1.0, 0.45), (0.98, 0.62), (0.62, 0.95)])
TAIL = np.array([(0.30, 0.15), (1.0, 0.42), (1.0, 0.42), (0.86, 0.64), (0.30, 0.86)])

# The head before the corner of the mouth: d, top, edge of the upper jaw, half width; and how far the sides lie back.
HEAD = [(0.012, 0.334, 0.282, 0.088, 0.046), (0.080, 0.364, 0.270, 0.130, 0.018), (0.170, 0.386, 0.262, 0.152, 0.0)]
MOUTH = len(HEAD)       # the ring at the corner of the mouth
LIP, LAST = 4, 6
# The lower jaw: d, edge, chin, half width, how far the sides lie back.
JAW = [(0.020, 0.286, 0.254, 0.081, 0.044), (0.086, 0.274, 0.224, 0.123, 0.018), (0.172, 0.266, 0.200, 0.145, 0.0), (0.270, 0.2595, 0.1825, 0.150, 0.0)]


def section(d):
    top, bot, w = (float(OUTLINE(name, d)) for name in ("top", "bot", "w"))
    throat, tail = np.interp(d, [CORNER, NECK], [1, 0]), np.interp(d, [1.02, TAIL_MIDDLE], [0, 1])
    shape = THROAT * throat + TAIL * tail + TRUNK * (1 - throat - tail)
    return np.array([(fx * w, top - fy * (top - bot), z(d)) for fx, fy in [(0, 0), *shape, (0, 1)]])


def head_ring(d, top, lip, w, back):
    ring = np.array([(fx * w, top - fy * (top - lip), z(d)) for fx, fy in [(0, 0), (0.54, 0.05), (0.90, 0.38), (1.0, 0.74), (0.98, 1.0)]] + [(0.5 * w, lip + 0.010, z(d)), (0, lip + 0.013, z(d))])
    ring[:, 2] += back * (ring[:, 0] / w) ** 2     # the snout is round when seen from above
    return ring


STRETCH = {"head": (CORNER, NECK), "body": (NECK, 0.48, 0.65, WAIST), "rear": (WAIST, 1.02, 1.16, VENT), "tail": (VENT, 1.52, TAIL_MIDDLE), "tail_tip": (TAIL_MIDDLE, 2.08, 2.28, LENGTH)}
FAR = {"head": (CORNER, NECK), "body": (NECK, 0.65, WAIST), "rear": (WAIST, VENT), "tail": (VENT, TAIL_MIDDLE), "tail_tip": (TAIL_MIDDLE, 2.08, LENGTH)}
PARENT = {"head": "body", "body": "root", "rear": "body", "tail": "rear", "tail_tip": "tail"}
PLACES = sorted({d for stations in STRETCH.values() for d in stations})
PIVOT = {"root": (0, 0.22, 0), "body": (0, 0.235, z(0.57)), "head": (0, 0.27, z(NECK)), "jaw": (0, 0.257, z(0.262)), "rear": (0, 0.235, z(WAIST)),
         "tail": (0, 0.235, z(VENT)), "tail_tip": (0, 0.225, z(TAIL_MIDDLE))}

# The male's crest: how high its spikes reach above the back, and the sheet out of which the texture cuts them.
CREST = ((0.17, 0.26, 0.36, 0.55, 0.85, 1.05, 1.18, 1.262), (0.0, 0.045, 0.085, 0.160, 0.195, 0.175, 0.105, 0.0))
TAIL_CREST = ((1.31, 1.42, 1.60, 1.90, 2.15, 2.34), (0.0, 0.055, 0.082, 0.080, 0.050, 0.0))
SHEET = {"head": ((0.18, 0.035), (NECK, 0.115)), "body": ((NECK, 0.115), (0.60, 0.200), (WAIST, 0.205)), "rear": ((WAIST, 0.205), (1.05, 0.200), (VENT, 0.045)),
         "tail": ((VENT, 0.045), (1.52, 0.092), (TAIL_MIDDLE, 0.092)), "tail_tip": ((TAIL_MIDDLE, 0.092), (2.08, 0.074), (2.36, 0.010))}
CREST_ROOT = 0.016

# Legs of the right side: shoulder, elbow, wrist, direction of the foot; thickness there; angles and lengths of the toes from the wrist.
LEGS = {"front": dict(joints=[(0.090, 0.200, z(0.475)), (0.256, 0.182, z(0.545)), (0.304, 0.044, z(0.440))], heading=(0.55, 0, -1), radii=(0.060, 0.045, 0.032),
                      toes=[(-52, 0.082), (-18, 0.110), (13, 0.114), (45, 0.080)], parent="body"),
        "hind": dict(joints=[(0.072, 0.186, z(1.155)), (0.244, 0.194, z(1.065)), (0.304, 0.044, z(1.155))], heading=(1, 0, -0.62), radii=(0.068, 0.051, 0.034),
                     toes=[(-66, 0.070), (-33, 0.100), (-6, 0.118), (20, 0.112), (50, 0.076)], parent="rear")}
FOOT_BACK, FOOT_LONG, FOOT_WIDE = 0.030, 0.128, 0.098

EYE = dict(d=0.132, y=0.3400, x=0.1255, radius=0.0300, normal=unit((1, 0.42, -0.24)))
EYE_RIM = 1.45
LAYOUT = {"right": (3, 2), "left": (3, 96), "crest": (3, 191), "front_upper": (394, 2), "front_lower": (452, 2), "hind_upper": (394, 42), "hind_lower": (460, 42),
          "front_foot": (394, 84), "hind_foot": (432, 84), "eye": (470, 84), "mouth": (470, 110), "jaw": (394, 130), "nose": (442, 134)}


# ---------------------------------------------------------------------------------------------

class Skin:
    """The rings of head and trunk, unrolled into one strip for each side, since the spots of the two differ."""

    def __init__(self):
        self.rings = [head_ring(*ring) for ring in HEAD] + [section(d) for d in PLACES]
        flat_d = [ring[0, 2] for ring in self.rings]
        self.loft = Loft(self.rings, DENSITY, anchor=2)
        low = np.concatenate(self.loft.flat).min(axis=0)
        self.flat = [flat - low for flat in self.loft.flat]
        self.index = {round(d, 4): i + MOUTH for i, d in enumerate(PLACES)}
        self.arc = []
        for ring in self.rings:
            self.arc.append(np.concatenate([[0], np.cumsum(np.hypot(*np.diff(ring[:, :2], axis=0).T))]))
        # On the head the share of the girth counts as if the mouth were closed, so that the pattern runs on.
        for i in range(MOUTH):
            self.arc[i] = np.concatenate([self.arc[i][:LIP + 1], self.arc[i][LIP] + np.array([0.05, 0.10])])
        assert len(flat_d) == len(self.rings)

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

    def sleeve(self, mesh, d, reach, high=0.95):
        """Moves with the hind part and fills the gap that opens on the outside of a bend."""
        i = self.at(d)
        ring = self.rings[i]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.86, high, 1) + centre - (0, 0, reach)
        # Where the bend opens the skin, on the sides, the sleeve must follow every point of the ring.
        points = (0, 1, 3, 4, 6) if d == NECK else (0, 1, 2, 3, 4, 5) if d == WAIST else (1, 2, 3, 4, 5)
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
            corners = [(a, LAST), (a + 1, LAST), (a + 1, LIP), (a, LIP)]
            points = [skin.rings[i][j] * (side, 1, 1) if i < MOUTH else np.array([0 if j == LAST else side * skin.rings[i][LIP, 0], skin.rings[i][LIP, 1] + (0.013 if j == LAST else 0), z(CORNER)]) for i, j in corners]
            head.add(points, [mouth_uv(j == LIP, i / MOUTH) for i, j in corners], outward=(0, -1, 0), island="mouth")
    corner = skin.rings[MOUTH]       # the back of the mouth
    head.add([corner[LIP], corner[LIP] * (-1, 1, 1), corner[LIP + 1] * (-1, 1, 1), corner[LIP + 1]], [mouth_uv(0, 1), mouth_uv(1, 1), mouth_uv(1, 0.92), mouth_uv(0, 0.92)], outward=(0, 0, -1), island="mouth")


def add_nose(head, skin, far=False):
    x, y = LAYOUT["nose"]
    ring = skin.rings[0]
    for side in (1, -1):
        points = [ring[k] * (side, 1, 1) for k in range(LIP + 1)] + [np.array([0, ring[LIP, 1], ring[0, 2]])]
        uvs = [(x + 16 + p[0] * DENSITY, y + 2 + (ring[0, 1] - p[1]) * DENSITY) for p in points]
        attrs = [(p[0], p[1], 0) for p in points]
        for corners in ((0, 1, 2, 5), (2, 3, 4, 5)):
            head.add([points[k] for k in corners], [uvs[k] for k in corners], outward=(0, 0, -1), island="nose", attrs=[attrs[k] for k in corners], mirrored=far)


class JawSkin:
    def __init__(self):
        self.rings = []
        for d, lip, chin, w, back in JAW:
            ring = np.array([(w, lip, z(d)), (0.72 * w, chin + 0.12 * (lip - chin), z(d)), (0, chin, z(d))])
            ring[:, 2] += back * (ring[:, 0] / w) ** 2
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
                mesh.add([self.rings[i][0] * (s, 1, 1) - (0, 0.005, 0) for i, s in ((a, 1), (b, 1), (b, -1), (a, -1))],
                         [mouth_uv(s, 0.1 + 0.9 * i / 3) for i, s in ((a, 0), (b, 0), (b, 1), (a, 1))], outward=(0, 1, 0), island="mouth")
        if not far:
            for side in (1, -1):
                mesh.add([self.rings[0][k] * (side, 1, 1) for k in (0, 1, 2)] + [self.rings[0][0] * (0, 1, 1) - (0, 0, JAW[0][4])],
                         [self.flat[0][k] + (1.5, 0) for k in (0, 1, 1)] + [self.flat[0][0] + (1.5, 0)], outward=(0, 0, -1), island="jaw", mirrored=True)


def add_eye(mesh, side, far=False):
    normal = EYE["normal"]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal) * np.sign(np.cross(back, normal)[1])
    spot, corner = np.array([EYE["x"], EYE["y"], z(EYE["d"])]), np.array(LAYOUT["eye"]) + EYE["radius"] * EYE_RIM * EYE_DENSITY + 1

    def point(share, degrees, height):
        a, b = EYE["radius"] * share * np.cos(np.radians(degrees)), EYE["radius"] * share * np.sin(np.radians(degrees))
        return (spot + a * back + b * up + height * normal) * (side, 1, 1), corner + EYE_DENSITY * np.array([a, -b]), (a / EYE["radius"], b / EYE["radius"])
    if far:
        faces = [[point(1.2, a, 0.007) for a in (45, 135, 225, 315)]]
    else:
        turns = np.arange(6) * 60
        outer, inner = [point(EYE_RIM, a, -0.013) for a in turns], [point(1.0, a, 0.0140) for a in turns]
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)] + [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
    for face in faces:
        mesh.add([p for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye", attrs=[a for _, _, a in face], mirrored=far or side < 0)


class Leg:
    """Two four-sided pieces and a foot, given for the right side."""

    def __init__(self, name):
        self.name, spec = name, LEGS[name]
        self.joints, self.radii, self.toes = np.array(spec["joints"]), spec["radii"], spec["toes"]
        self.heading, self.parent = unit(spec["heading"]), spec["parent"]
        self.across = np.cross(self.heading, (0, 1, 0))
        self.wrist = self.joints[2] * (1, 0, 1)
        self.sole = self.wrist + 0.037 * self.heading       # what stands still while the animal walks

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
            for k, m in ((0, 1), (1, 2), (2, 4)) if far else ((0, 1), (1, 2), (2, 3), (3, 4)):
                corners = [(a, ta, k), (b, tb, k), (b, tb, m), (a, ta, m)]
                mesh.add([ring[j % 4] * (side, 1, 1) for ring, _, j in corners], [(x + j * wide * DENSITY, y + t * DENSITY) for _, t, j in corners],
                         inside=(np.mean([a, b], axis=(0, 1)) * (side, 1, 1)), island=f"{self.name}_{piece}", attrs=[(j * wide, t, j / 4, share + t) for _, t, j in corners], mirrored=far or side < 0)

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
            height = 0.0025 + np.interp(p, [-FOOT_BACK, 0.033, FOOT_LONG], [0.033, 0.022, 0.003]) * (1 - abs(q) / FOOT_WIDE * (0.4 if far else 0.95))
            return (self.wrist + p * self.heading + q * self.across + (0, height, 0)) * (side, 1, 1), (x + (p + FOOT_BACK) * FOOT_DENSITY, y + (q + FOOT_WIDE) * FOOT_DENSITY), (p, q)
        for halves in ([(-FOOT_WIDE, FOOT_WIDE)] if far else [(-FOOT_WIDE, 0), (0, FOOT_WIDE)]):
            quad = [point(p, q) for p, q in ((-FOOT_BACK, halves[0]), (FOOT_LONG, halves[0]), (FOOT_LONG, halves[1]), (-FOOT_BACK, halves[1]))]
            mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(0, 1, 0), island=f"{self.name}_foot", attrs=[a for _, _, a in quad], mirrored=far or side < 0)


LIMBS = {name: Leg(name) for name in LEGS}


def add_crest(mesh, sheet, far=False):
    x, y = LAYOUT["crest"]
    for (a, high), (b, higher) in zip(sheet, sheet[1:]):
        quad = []
        for d, h in ((a, None), (b, None), (b, higher), (a, high)):
            h = -min(CREST_ROOT, 0.4 * float(OUTLINE("top", max(d, CORNER)) - OUTLINE("bot", d))) if h is None else h
            quad.append(((0, back_line(d) + h, z(d)), (x + d * DENSITY, y + 34 - h * DENSITY), (d, h)))
        mesh.add([q[0] for q in quad], [q[1] for q in quad], outward=(1, 0, 0), island="crest", attrs=[q[2] for q in quad], mirrored=far)


def back_line(d):
    """Height of the back, on the head too."""
    return float(np.interp(d, [ring[0] for ring in HEAD] + list(OUTLINE.at), [ring[1] for ring in HEAD] + list(OUTLINE.columns["top"])))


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

    everything = range(LAST + 1)
    skin.add(model.mesh("head"), range(MOUTH + 1), range(LIP + 1))
    skin.add(far["head"], (0, 1, MOUTH), (0, 1, 3, LIP), far=True)
    for name, stations in STRETCH.items():
        rows = [skin.at(d) for d in stations]
        if name == "tail_tip":      # its end is so thin that a wedge is enough
            skin.add(model.mesh(name), rows[-2:], (0, 3, LAST))
            rows = rows[:-1]
        skin.add(model.mesh(name), rows, everything)
        skin.add(far[name], [skin.at(d) for d in FAR[name]], (0, 3, LAST) if name.startswith("tail") else (0, 1, 3, 4, LAST), far=True)
    for name, reach in (("body", 0.056), ("rear", 0.083), ("tail", 0.053), ("tail_tip", 0.033)):
        skin.sleeve(model.mesh(name), STRETCH[name][0], reach, 0.80 if name == "body" else 0.95)
    add_mouth(model.mesh("head"), skin)
    add_nose(model.mesh("head"), skin), add_nose(far["head"], skin, far=True)
    chin.add(model.mesh("jaw"), range(4)), chin.add(far["jaw"], (0, 3), far=True)
    for side in (1, -1):
        add_eye(model.mesh("head"), side), add_eye(far["head"], side, far=True)
    for name, sheet in SHEET.items():
        add_crest(model.mesh(name), sheet)
        add_crest(far[name], sheet if name in ("rear", "tail_tip") else (sheet[0], sheet[-1]), far=True)
    for limb in LIMBS.values():
        for side, sign in (("right", 1), ("left", -1)):
            bone = f"{limb.name}_leg_{side}"
            limb.add(model.mesh(bone), model.mesh(f"{bone}_lower"), sign)
            limb.add(far[bone], far[f"{bone}_lower"], sign, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. `d` runs along the animal, `s` is the way round it from the middle of the back, positive on the right, and `g`
# the share of that way, 0 on the back and 1 on the belly. The game lights flanks and belly weakly, so they are painted bright.

YELLOW, ORANGE = np.array((255, 178, 34)), np.array((255, 146, 24))
BLACK, STIPPLE = np.array((30, 26, 28)), np.array((228, 230, 222))


def spots(u, v, size, seed, radius=0.36, vary=0.35, share=1.0):
    """1 in the middle of round spots strewn irregularly, one to a square of `size`, 0 outside."""
    u, v = u / size, v / size
    best = np.zeros(np.shape(u))
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            cu, cv = np.floor(u) + i, np.floor(v) + j
            du = u - cu - 0.5 - 0.62 * (cell_random(cu, cv, seed) - 0.5) - 0.5 * (cv % 2)
            dv = v - cv - 0.5 - 0.50 * (cell_random(cu, cv, seed + 1) - 0.5)
            r = radius * (1 - vary * cell_random(cu, cv, seed + 2)) * (cell_random(cu, cv, seed + 3) < share)
            best = np.maximum(best, step(r + 0.12, r - 0.12, np.hypot(du, dv)) * (r > 0))
    return best


def warts(u, v, seed):
    """How much lighter or darker the granular skin is: each wart is light above and has its shade below."""
    return 0.24 * spots(u, v, 0.034, seed, 0.36, 0.3) - 0.24 * spots(u, v - 0.013, 0.034, seed, 0.36, 0.3)


def belly_line(d):
    """Where the yellow begins on the flank."""
    return np.interp(d, [0.36, 0.48, 0.65, 0.95, 1.16, 1.28], [0.70, 0.63, 0.60, 0.60, 0.65, 0.76])


def skin_colour(g, male):
    """Dark grey-brown, painted brighter where the light is weaker."""
    dark = [(54, 45, 41), (70, 56, 48), (96, 75, 62), (106, 83, 69), (94, 76, 66)]
    pale = [(74, 68, 58), (92, 83, 69), (122, 109, 90), (134, 121, 101), (120, 109, 94)]
    return ramp(g, [0, 0.2, 0.42, 0.66, 1.0], dark if male else pale)


def paint_skin(attrs, male):
    d, s, g, y, _ = attrs.T
    side = np.abs(s)
    on_head, on_tail = step(0.40, 0.32, d), step(1.24, 1.36, d)
    patch = 0.6 * noise(d / 0.09, s / 0.07, 11) + 0.4 * noise(d / 0.035, s / 0.035, 12)
    base = skin_colour(g, male) * (0.90 + 0.20 * patch)[:, None]
    colour = base
    # Round dark spots on back and flanks, smaller on the head.
    dark = spots(d, s, 0.125, 21, 0.31, 0.45, 0.85) * (1 - on_head) * (1 - on_tail)
    dark = np.maximum(dark, 0.7 * on_head * spots(d, s, 0.070, 25, 0.28, 0.4, 0.6))
    colour = mix(colour, BLACK, (0.86 if male else 0.80) * dark)
    colour = colour * (1 + warts(d, s, 31) * (1 - 0.55 * on_tail))[:, None]

    # The belly: large black blotches on yellow, and bars of the flank that reach into it.
    line = belly_line(d) + 0.030 * (noise(d / 0.035, 0 * d + np.sign(s) * 3, 6) - 0.5)
    yellow = mix(np.broadcast_to(YELLOW, (len(d), 3)), ORANGE, step(0.72, 1.0, g))
    # Bent out of round, so that neighbours run into each other.
    under = np.sign(s) * side * (1 / np.maximum(g, 0.05) - 1)       # the way from the middle of the belly, across which the pattern runs on
    bent, across = d + 0.050 * (noise(d / 0.045, under / 0.045, 42) - 0.5), under + 0.060 * (noise(d / 0.05, under / 0.05, 43) - 0.5)
    blotch = spots(bent, across, 0.106, 41, 0.41, 0.30, 0.97)
    bars = step(0.50, 0.68, noise(bent / 0.055, 0 * d + np.sign(s) * 5, 47)) * step(0.80, 0.74, g + 0.06 * (noise(d / 0.03, s / 0.03, 48) - 0.5))
    belly = mix(yellow, BLACK, 0.95 * step(0.35, 0.65, np.maximum(blotch, bars)))
    on_belly = step(line - 0.010, line + 0.010, g) * step(0.385, 0.397, d + 0.06 * (noise(under / 0.04, d / 0.04, 7) - 0.5)) * step(1.255, 1.225, d)
    colour = mix(colour, belly, on_belly)

    # White stippling: dense on cheeks and throat and along the lower flank, sparse higher up.
    low = step(line - 0.24, line - 0.04, g) * step(line + 0.05, line, g)
    throat = on_head * step(0.42, 0.62, g)
    fine = spots(d, s, 0.031, 51, 0.27, 0.35, 0.85)
    colour = mix(colour, STIPPLE, 0.90 * fine * np.maximum(low * (1 - on_tail) * (1 - on_head), throat) * (cell_random(np.floor(d / 0.031), np.floor(s / 0.031), 55) < 0.9))
    colour = mix(colour, STIPPLE, 0.55 * spots(d, s, 0.052, 57, 0.17, 0.2, 0.55) * step(0.18, 0.34, g) * step(line, line - 0.1, g) * (1 - on_tail))

    tail = tail_colour(d, s, g, male) * (1 + 0.5 * warts(d, s, 31))[:, None]
    colour = mix(colour, tail, on_tail)
    if male:    # the swollen black cloaca
        colour = mix(colour, (44, 36, 38), step(1.17, 1.22, d) * step(1.40, 1.33, d) * step(0.70, 0.78, g))
    else:       # a fine warm line along the back
        colour = mix(colour, (176, 128, 66), 0.50 * step(0.0125, 0.006, side) * step(0.24, 0.36, d) * step(1.30, 1.10, d))
    crease = step(0.020, 0.0, np.abs(d - 0.372 + 0.03 * (g - 0.5))) * step(0.25, 0.5, g)
    # A dark ring round the eye socket gives the brow relief; the slope of the snout looks ahead, where the light is weakest.
    socket = step(0.064, 0.044, np.hypot(d - EYE["d"], y - EYE["y"])) * step(0.10, 0.2, g)
    return colour * (1 - 0.22 * crease - 0.28 * socket)[:, None] * (1 + 0.30 * step(0.09, 0.06, d) * step(0.45, 0.30, g))[:, None]


def side_edge(d):
    """The share of the girth at which the side of the tail turns from the upper to the lower half."""
    edges = []
    for at in (VENT, 1.52, TAIL_MIDDLE, 2.08, 2.28, LENGTH):
        arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(section(at)[:, :2], axis=0).T))])
        edges.append((at, arc[3] / arc[-1]))
    return np.interp(d, *zip(*edges))


def tail_colour(d, s, g, male):
    colour = skin_colour(0.12 + 0.75 * g, male) * (0.86 + 0.26 * noise(d / 0.07, s / 0.05, 13))[:, None]
    flecks = spots(d, s, 0.105, 61, 0.30, 0.4, 0.85)
    if male:
        colour = mix(colour, BLACK, 0.80 * flecks)
        # The silver stripe along the middle, which widens towards the tip.
        half = np.interp(d, [1.32, 1.50, 1.95, 2.30, 2.38], [0.05, 0.125, 0.170, 0.20, 0.10])
        off = np.abs(g - 0.53 + 0.05 * (noise(d / 0.06, 0 * d, 63) - 0.5)) / half
        silver = mix(np.broadcast_to((226, 236, 242.0), (len(d), 3)), (150, 182, 212), step(0.25, 1.0, off))
        # The upper half of the flank gets more light, so it is painted darker: the stripe is one.
        silver = silver * np.where(np.abs(g) < side_edge(d), 0.70, 1.0)[:, None]
        silver = silver * (0.90 + 0.16 * noise(d / 0.05, s / 0.02, 64))[:, None]
        colour = mix(colour, silver, step(1.12, 0.85, off) * step(1.30, 1.44, d))
        return mix(colour, (186, 112, 62), 0.55 * step(0.90, 0.95, g) * step(1.45, 1.6, d))
    colour = mix(colour, BLACK, 0.78 * flecks * step(0.86, 0.78, g))
    colour = mix(colour, (188, 200, 204), 0.45 * step(0.16, 0.04, np.abs(g - 0.62)) * step(1.4, 1.7, d))
    colour = mix(colour, (190, 134, 70), 0.6 * step(0.09, 0.03, g) * step(1.4, 1.8, d))
    return mix(colour, (255, 158, 36), step(0.855, 0.885, g + 0.02 * (noise(d / 0.04, 0 * d, 65) - 0.5)))


def paint_nose(attrs, male):
    x, y, _ = attrs.T
    colour = np.broadcast_to((104, 82, 68.0) if male else (130, 116, 96.0), (len(x), 3)) * (0.88 + 0.24 * noise(x / 0.02 + 9, y / 0.02, 62))[:, None]
    colour = mix(colour, STIPPLE, 0.85 * spots(x + 3, y, 0.024, 61, 0.28, 0.3, 0.8) * step(0.306, 0.300, y))
    return mix(colour, (18, 16, 18), 0.95 * step(0.0105, 0.0065, np.hypot(np.abs(x) - 0.036, y - 0.314)))


def paint_jaw(attrs, male):
    d, g = attrs.T
    colour = np.broadcast_to((94, 76, 66.0) if male else (120, 109, 94.0), (len(d), 3)) * (0.9 + 0.2 * noise(d / 0.03, g / 0.2, 7))[:, None]
    colour = mix(colour, (40, 32, 32), 0.45 * step(0.10, 0.02, g) * step(0.03, 0.06, d))      # the line of the mouth
    return mix(colour, STIPPLE, 0.90 * spots(d, g * 0.17, 0.030, 71, 0.28, 0.3, 0.9) * step(0.02, 0.10, g) * (d > 0.075))      # the front of the chin shows its first texels stretched


def paint_eye(attrs, male):
    a, b = attrs.T
    r = np.hypot(a, b)
    lid = np.array((74, 62, 54.0) if male else (98, 88, 74.0))
    colour = ramp(r, [0.50, 0.62, 0.84], [(255, 214, 96), (236, 176, 56), (150, 98, 34)])
    colour = mix(colour, (12, 11, 13), step(0.56, 0.46, r))
    colour = mix(colour, (236, 240, 240), step(0.18, 0.10, np.hypot(a + 0.18, b - 0.22)))
    colour = mix(colour, (30, 25, 24), step(0.84, 0.94, r))
    return mix(colour, lid, step(1.06, 1.16, r))


def leg_colour(u, v, below, male, seed):
    colour = np.broadcast_to((78, 62, 53.0) if male else (102, 91, 75.0), (len(u), 3)) * (0.86 + 0.28 * noise(u / 0.04, v / 0.04, seed))[:, None]
    colour = mix(colour, BLACK, 0.75 * spots(u, v, 0.070, seed + 3, 0.30, 0.4, 0.7))
    colour = mix(colour, STIPPLE, 0.75 * spots(u, v, 0.040, seed + 5, 0.24, 0.3, 0.7))
    return mix(colour, (236, 150, 44), 0.55 * below)


def paint_leg(attrs, male, seed):
    u, t, turn, _ = attrs.T
    return leg_colour(u, t, step(0.16, 0.06, np.abs(turn - 0.5)), male, seed)


def paint_foot(attrs, male, limb):
    p, q = attrs.T
    solid, on_toe = np.hypot((p - 0.006) / 0.040, q / 0.036) < 1, np.zeros(len(p))
    for degrees, long in limb.toes:
        # The toes leave the hand side by side.
        base = np.array((0.020, 0.024 * np.sin(np.radians(degrees))))
        tip = long * np.array((np.cos(np.radians(degrees)), np.sin(np.radians(degrees))))
        dist, along = segment_distance(p, q, base, tip)
        solid |= dist < np.interp(along, [0, 0.75, 1], [0.0135, 0.0110, 0.0085])
        on_toe = np.where(dist < 0.0135, np.maximum(on_toe, along), on_toe)
    colour = leg_colour(p, q, np.zeros(len(p)), male, 91)
    # Yellow and black rings, the tips yellow.
    ring = np.where((on_toe > 0.80) | ((on_toe > 0.36) & (on_toe < 0.58)), 1.0, 0.0)
    colour = mix(colour, (34, 28, 28), 0.85 * (on_toe > 0.25))
    return mix(colour, (250, 186, 58), ring), solid


# The spikes of the male's crest: where each stands, how high it is as a share of the crest there, and half its width.
SPIKES = [(0.250, 0.8, 0.045), (0.325, 1.0, 0.050), (0.405, 0.78, 0.045), (0.495, 1.0, 0.058), (0.590, 0.74, 0.048), (0.690, 1.0, 0.062), (0.785, 0.80, 0.048),
          (0.880, 1.0, 0.060), (0.965, 0.76, 0.046), (1.055, 1.0, 0.058), (1.135, 0.82, 0.044), (1.205, 1.0, 0.044)]


def paint_crest(attrs, male):
    d, h = attrs.T
    if not male:
        return np.zeros((len(d), 3)), np.zeros(len(d), bool)
    edge, ridge = np.zeros(len(d)), np.zeros(len(d))
    for at, share, wide in SPIKES:
        high = share * np.interp(at, *CREST)
        # A leaf with a blunt point that leans back a little.
        lean = np.abs(d - at - 0.24 * h)
        here = high * (1 - (lean / wide) ** 1.3)
        ridge = np.where(here > edge, step(0.022, 0.004, lean), ridge)
        edge = np.maximum(edge, here)
    web = 0.34 * np.interp(d, *CREST)       # the skin between the spikes
    trunk = h < np.maximum(edge, web)
    tail_high = np.interp(d, *TAIL_CREST) * (0.93 + 0.07 * np.sin(2 * np.pi * d / 0.115))
    tail = (h < tail_high) & (d > TAIL_CREST[0][0])
    base = np.broadcast_to((92, 72, 61.0), (len(d), 3)) * (0.90 + 0.2 * noise(d / 0.04, h / 0.04, 81))[:, None]
    colour = mix(base, (128, 98, 78), 0.55 * ridge * step(0.01, 0.05, h))
    colour = mix(colour, BLACK, 0.55 * (1 - ridge) * step(0.02, 0.06, h) * (d < 1.28))
    colour = mix(colour, BLACK, 0.70 * spots(d, h, 0.10, 83, 0.28, 0.4, 0.7) * (d > 1.28))
    colour = mix(colour, (52, 42, 42), 0.75 * step(0.018, 0.004, tail_high - h) * (d > 1.28))
    return colour, trunk & (d > 0.18) & (d < CREST[0][-1]) | tail


def paint(model, male):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = LAYOUT["mouth"]
    colour[y:y + 21, x:x + 12] = ramp(np.linspace(0, 1, 21), [0, 0.6, 1], [(222, 150, 124), (190, 104, 92), (96, 44, 44)])[:, None]
    colour[y:y + 21, x + 8:x + 12] = colour[y:y + 21, x:x + 2] = (58, 40, 38)      # dark lips, as a closed mouth shows their edge
    alpha[y:y + 21, x:x + 12] = True
    painters = {"skin": paint_skin, "nose": paint_nose, "jaw": paint_jaw, "eye": paint_eye, "crest": paint_crest}
    for index, limb in enumerate(LIMBS.values()):
        painters[f"{limb.name}_upper"] = lambda a, m, i=index: paint_leg(a, m, 100 + 20 * i)
        painters[f"{limb.name}_lower"] = lambda a, m, i=index: paint_leg(a, m, 110 + 20 * i)
        painters[f"{limb.name}_foot"] = lambda a, m, own=limb: paint_foot(a, m, own)
    for island, painter in painters.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        painted = painter(attrs[mask], male)
        part, solid = np.zeros_like(colour), mask.copy()
        if isinstance(painted, tuple):
            painted, solid[mask] = painted
        part[mask] = painted
        # What is cut out keeps its outline; closed skins spill over their edge.
        part, wide = (part, solid) if island.endswith("foot") or not solid.any() else paintkit.bleed(part, solid, 2)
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
        if uvs.min() < 0 or (uvs.max(axis=0) > (WIDTH, HEIGHT)).any():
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

    def __init__(self, clip, height=None, **turns):
        self.height, self.turns = height or (lambda phase: 0.0), turns
        if height:
            clip.track("body", "position", lambda phase: (0, height(phase), 0))
        for name, function in turns.items():
            clip.rotate(name, function)

    def place(self, name, phase):
        """Rotation and shift of a bone in the world."""
        chain = {"body": ("body",), "rear": ("body", "rear")}[name]
        turn, shift = np.eye(3), np.zeros(3)
        for bone in chain:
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
    corners = [(limb.wrist + p * limb.heading + q * limb.across) * flip - sole for p, q in ((-0.020, 0), (0.105, 0), (0.060, 0.060), (0.060, -0.060))]
    guess = np.zeros(3)

    def turned(v):
        return matrix_of(np.degrees(v))

    def ground(own):
        return target + (0, lift - min(0.0, *((own @ corner)[1] for corner in corners)), 0)

    def miss(v):
        own = turned(v)
        return np.array([18 * (np.linalg.norm(ground(own) + own @ (elbow - sole) - shoulder) - long), 0.10 * v[0], 0.05 * v[1], 0.10 * v[2]])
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
                    if error > 0.010:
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


CRAWL_SPEED = 0.8 * LENGTH      # units per second
STRIDE_TIME, ON_GROUND = 0.32, 0.56


def animations():
    sine, clips = animkit.sine, {}

    # Floating: legs spread, the tip of the tail waves.
    idle = animkit.Clip(4.0, 32)
    idle.track("body", "position", lambda phase: (0, 0.020 * sine(phase), 0))
    animkit.yaw_wave(idle, [("body", 1.2, 0), ("head", 1.5, 200), ("rear", 2.0, 40), ("tail", 6.0, 90), ("tail_tip", 13.0, 150)])
    for leg, upper, lower in (("front", (1, -0.02, 0.10), (0.75, -0.62, -0.45)), ("hind", (1, 0.02, 0.05), (0.80, -0.60, 0.25))):
        for side, late in (("right", 0), ("left", 70)):
            late += 120 * (leg == "hind")
            point(idle, leg, side, lambda phase, u=upper, w=lower, l=late: (np.add(u, (0, 0.10 * sine(phase, 1, l), 0.08 * sine(phase, 1, l + 60))), np.add(w, (0, 0.14 * sine(phase, 1, l + 50), 0.10 * sine(phase, 1, l)))))
    clips["idle"] = idle

    # Swimming: a wave runs down the trunk and grows towards the tip of the tail, the legs lie along the body.
    def swim(length, steps, wide):
        clip = animkit.Clip(length, steps)
        animkit.yaw_wave(clip, [("body", 5.0 * wide, 0), ("head", 4.0 * wide, 170), ("rear", 10.0 * wide, 60), ("tail", 19.0 * wide, 125), ("tail_tip", 23.0 * wide, 195)])
        for side, late in (("right", 0), ("left", 180)):
            point(clip, "front", side, lambda phase, l=late: ((0.44 + 0.03 * sine(phase, 1, l), -0.30, 1), (0.02 + 0.05 * sine(phase, 1, l + 40), 0.10, 1)), trail=(0.25, -1, 0))
            point(clip, "hind", side, lambda phase, l=late: ((0.29 + 0.03 * sine(phase, 1, l + 60), -0.16, 1), (0.02 + 0.06 * sine(phase, 1, l + 100), 0.30, 1)), trail=(0.25, -1, 0))
        return clip
    clips["swim"] = swim(0.5, 16, 1.0)
    clips["dart"] = swim(0.24, 16, 1.2)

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
            way, lift = -np.cos(np.pi * swing), 0.057 * np.sin(np.pi * swing)
        return (-0.036 if leg == "front" else -0.030, 0, -half * way + (0.020 if leg == "front" else 0.0)), lift
    bend = 0.02
    trunk = Trunk(crawl, height=lambda phase: -0.016 + 0.005 * sine(phase, 2),
                  body=lambda phase: (0, 9.0 * np.cos(2 * np.pi * (phase - bend)), 1.5 * sine(phase)),
                  rear=lambda phase: (0, -19.0 * np.cos(2 * np.pi * (phase - bend)), 0))
    crawl.rotate("head", lambda phase: (0, -7.0 * np.cos(2 * np.pi * (phase - bend)), 0))
    crawl.rotate("tail", lambda phase: (1, 13.0 * np.cos(2 * np.pi * (phase - bend - 0.06)), 0))
    crawl.rotate("tail_tip", lambda phase: (1, 14.0 * np.cos(2 * np.pi * (phase - bend - 0.22)), 0))
    stand(crawl, trunk, ahead)
    clips["crawl"] = crawl

    # Standing still: the belly nearly on the ground, now and then the head is lifted.
    rest = animkit.Clip(6.0, 48)

    def look(phase):
        return step(0.45, 0.53, phase) * step(0.80, 0.70, phase)
    trunk = Trunk(rest, height=lambda phase: -0.056 + 0.0025 * sine(phase, 2), body=lambda phase: (-2.5 * look(phase), 0, 0))
    rest.rotate("head", lambda phase: (2 - 13.0 * look(phase), 5.0 * look(phase), 0))
    rest.rotate("rear", lambda phase: (2.5 * look(phase), 1.0 * sine(phase, 1, 0), 0))
    trunk.turns["rear"] = lambda phase: (2.5 * look(phase), 1.0 * sine(phase, 1, 0), 0)
    animkit.yaw_wave(rest, [("tail", 5.0, 50), ("tail_tip", 9.0, 120)])
    stand(rest, trunk, lambda leg, side, phase: ((0, 0, 0), 0.0))
    clips["rest"] = rest

    # Biting, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (26, 0, 0))
    clips["gape"] = gape
    return clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    newt = build()
    print(f"{len(newt.faces())} faces, {newt.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", newt.json(bounds=(0.4, 0.3, 0.08)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for suffix, male in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(newt) if args.layout else paint(newt, male)))
    check_layout(newt)
