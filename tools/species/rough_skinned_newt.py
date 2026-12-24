"""Rough-skinned newt (Taricha granulosa): model, textures of both sexes and animations.

    python tools/species/rough_skinned_newt.py            writes the four asset files
    python tools/species/rough_skinned_newt.py --layout   writes a texture that shows the layout instead

A newt of 16 cm from the snout to the tip of the tail at real size: 16 units to the block, so 2.56 units. Lengths below
are `d`, units behind the snout; heights are `y` above the ground, on which it stands. Proportions follow photographs:
a stocky animal with a broad flat head, a trunk a little broader than the head, sturdy legs, and a tail as long as the rest.

Both sexes share the geometry and the layout of the texture. Only a breeding male has fins above and below the tail: the
sheets for them are there on every newt, and clear in the texture of the female. Neither sex has a crest on the back.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, segment_distance, step

NAME = "rough_skinned_newt"
WIDTH, HEIGHT = 512, 256
DENSITY = 140       # texels per unit: a texel is a little under half a millimetre
FOOT_DENSITY = 180
EYE_DENSITY = 200
LENGTH = 2.56


def z(d):
    return d - LENGTH / 2


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape. A half ring has six points: middle of the back, edge of the back, side, lower side, edge of the belly, middle of
# the belly. On the head the lower side is the edge of the upper jaw. Where points coincide the face between them vanishes.

CORNER, NECK, WAIST, VENT, TAIL_MIDDLE = 0.285, 0.36, 0.86, 1.36, 1.92     # the corner of the mouth, then the joints
OUTLINE = Profile(("top", "bot", "w"), [
    (0.285, 0.394, 0.208, 0.159), (0.36, 0.381, 0.184, 0.138), (0.50, 0.386, 0.130, 0.152), (0.68, 0.396, 0.092, 0.173),
    (0.86, 0.397, 0.080, 0.180), (1.06, 0.386, 0.087, 0.171), (1.24, 0.366, 0.110, 0.137), (1.36, 0.351, 0.116, 0.100),
    (1.62, 0.335, 0.132, 0.060), (1.92, 0.304, 0.116, 0.041), (2.20, 0.258, 0.106, 0.026), (2.42, 0.200, 0.102, 0.013), (2.56, 0.138, 0.110, 0.003)])
TRUNK = np.array([(0.60, 0.075), (0.98, 0.44), (0.94, 0.73), (0.58, 0.96)])
THROAT = np.array([(0.64, 0.05), (1.0, 0.44), (0.97, 0.68), (0.62, 0.95)])
TAIL = np.array([(1.0, 0.44), (1.0, 0.44), (1.0, 0.44), (0.76, 0.76)])

# The head before the corner of the mouth: d, top, edge of the upper jaw, half width; and how far the sides lie back.
HEAD = [(0.0, 0.364, 0.300, 0.100, 0.044), (0.085, 0.390, 0.287, 0.147, 0.018), (0.185, 0.403, 0.277, 0.164, 0.0)]
MOUTH = len(HEAD)       # the ring at the corner of the mouth
# The lower jaw: d, edge, chin, half width, how far the sides lie back.
JAW = [(0.008, 0.3045, 0.280, 0.095, 0.043), (0.092, 0.2915, 0.245, 0.1400, 0.018), (0.187, 0.2815, 0.221, 0.1545, 0.0), (0.290, 0.271, 0.207, 0.1555, 0.0)]


def section(d):
    top, bot, w = (float(OUTLINE(name, d)) for name in ("top", "bot", "w"))
    throat, tail = np.interp(d, [CORNER, 0.40], [1, 0]), np.interp(d, [1.24, 1.62], [0, 1])
    shape = THROAT * throat + TAIL * tail + TRUNK * (1 - throat - tail)
    return np.array([(fx * w, top - fy * (top - bot), z(d)) for fx, fy in [(0, 0), *shape, (0, 1)]])


def head_ring(d, top, lip, w, back):
    ring = np.array([(fx * w, top - fy * (top - lip), z(d)) for fx, fy in [(0, 0), (0.66, 0.07), (1.0, 0.60), (0.97, 1.0)]] + [(0.5 * w, lip + 0.011, z(d)), (0, lip + 0.014, z(d))])
    ring[:, 2] += back * (ring[:, 0] / w) ** 2     # the snout is round when seen from above
    return ring


STRETCH = {"head": (CORNER, NECK), "body": (NECK, 0.50, 0.68, WAIST), "rear": (WAIST, 1.06, 1.24, VENT), "tail": (VENT, 1.62, TAIL_MIDDLE), "tail_tip": (TAIL_MIDDLE, 2.20, 2.42, LENGTH)}
FAR = {"head": (CORNER, NECK), "body": (NECK, 0.68, WAIST), "rear": (WAIST, VENT), "tail": (VENT, TAIL_MIDDLE), "tail_tip": (TAIL_MIDDLE, 2.42, LENGTH)}
PARENT = {"head": "body", "body": "root", "rear": "body", "tail": "rear", "tail_tip": "tail"}
PLACES = sorted({d for stations in STRETCH.values() for d in stations})
PIVOT = {"root": (0, 0.23, 0), "body": (0, 0.24, z(0.60)), "head": (0, 0.285, z(NECK)), "jaw": (0, 0.271, z(0.280)), "rear": (0, 0.24, z(WAIST)),
         "tail": (0, 0.235, z(VENT)), "tail_tip": (0, 0.21, z(TAIL_MIDDLE))}

# How far the fins of the male's tail stand out above and below it.
FINS = {"fin_above": ("top", 1, ((1.36, 1.62, 1.92, 2.20, 2.42, 2.56), (0.0, 0.052, 0.070, 0.066, 0.045, 0.0))),
        "fin_below": ("bot", -1, ((1.36, 1.62, 1.92, 2.20, 2.42, 2.56), (0.0, 0.036, 0.056, 0.056, 0.036, 0.0)))}
FIN_ROOT = 0.018

# Legs of the right side: shoulder, elbow, wrist, direction of the foot; thickness there; angles and lengths of the toes from the wrist.
LEGS = {"front": dict(joints=[(0.092, 0.205, z(0.500)), (0.268, 0.192, z(0.575)), (0.322, 0.050, z(0.462))], heading=(0.55, 0, -1), radii=(0.066, 0.053, 0.039),
                      toes=[(-50, 0.080), (-17, 0.106), (13, 0.110), (44, 0.080)], parent="body"),
        "hind": dict(joints=[(0.074, 0.195, z(1.240)), (0.256, 0.206, z(1.138)), (0.322, 0.050, z(1.236))], heading=(1, 0, -0.62), radii=(0.073, 0.058, 0.040),
                     toes=[(-66, 0.070), (-33, 0.098), (-6, 0.116), (20, 0.112), (50, 0.076)], parent="rear")}
FOOT_BACK, FOOT_LONG, FOOT_WIDE = 0.032, 0.128, 0.100

EYE = dict(d=0.152, y=0.3530, x=0.1340, radius=0.0350, normal=unit((1, 0.46, -0.24)))
EYE_RIM = 1.40
LAYOUT = {"right": (4, 2), "left": (4, 79), "fin_above": (4, 159), "fin_below": (190, 159), "jaw": (4, 177), "nose": (52, 177), "mouth": (92, 177), "eye": (110, 177),
          "front_upper": (4, 215), "front_lower": (64, 215), "front_foot": (120, 215), "front_sole": (154, 215),
          "hind_upper": (188, 215), "hind_lower": (252, 215), "hind_foot": (312, 215), "hind_sole": (346, 215)}


# ---------------------------------------------------------------------------------------------

class Skin:
    """The rings of head and trunk, unrolled into one strip for each side, since the skin of the two differs."""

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
            self.arc[i] = np.concatenate([self.arc[i][:4], self.arc[i][3] + np.array([0.053, 0.107])])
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
        points = (0, 1, 2, 3, 4, 5) if d < 1.5 else (0, 2, 4, 5)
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
            points = [skin.rings[i][j] * (side, 1, 1) if i < MOUTH else np.array([0 if j == 5 else side * skin.rings[i][3, 0], skin.rings[i][3, 1] + (0.014 if j == 5 else 0), z(CORNER)]) for i, j in corners]
            head.add(points, [mouth_uv(j == 3, i / MOUTH) for i, j in corners], outward=(0, -1, 0), island="mouth")
    corner = skin.rings[MOUTH]       # the back of the mouth
    head.add([corner[3], corner[3] * (-1, 1, 1), corner[4] * (-1, 1, 1), corner[4]], [mouth_uv(0, 1), mouth_uv(1, 1), mouth_uv(1, 0.92), mouth_uv(0, 0.92)], outward=(0, 0, -1), island="mouth")


def add_nose(head, skin, far=False):
    x, y = LAYOUT["nose"]
    ring = skin.rings[0]
    for side in (1, -1):
        points = [ring[k] * (side, 1, 1) for k in (0, 1, 2, 3)] + [np.array([0, ring[3, 1], ring[0, 2]])]
        uvs = [(x + 16 + p[0] * DENSITY, y + 2 + (ring[0, 1] - p[1]) * DENSITY) for p in points]
        attrs = [(p[0], p[1], 0) for p in points]
        for corners in ((0, 1, 2, 4), (2, 3, 4)):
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
                mesh.add([self.rings[i][0] * (0.94 * s, 1, 1) - (0, 0.005, 0) for i, s in ((a, 1), (b, 1), (b, -1), (a, -1))],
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
        faces = [[point(1.2, a, 0.010) for a in (45, 135, 225, 315)]]
    else:
        turns = np.arange(6) * 60
        outer, inner = [point(EYE_RIM, a, -0.016) for a in turns], [point(1.0, a, 0.013) for a in turns]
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
        self.sole = self.wrist + 0.039 * self.heading       # what stands still while the animal walks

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
        """A sheet with a low ridge along its middle, and close under it another for the orange sole; the texture cuts the
        toes out of both."""
        def point(p, q, island):
            x, y = LAYOUT[f"{self.name}_{island}"]
            height = (0.001 if island == "sole" else 0.007) + np.interp(p, [-FOOT_BACK, 0.036, FOOT_LONG], [0.044, 0.026, 0.003]) * (1 - abs(q) / FOOT_WIDE * (0.4 if far else 0.95))
            return (self.wrist + p * self.heading + q * self.across + (0, height, 0)) * (side, 1, 1), (x + (p + FOOT_BACK) * FOOT_DENSITY, y + (q + FOOT_WIDE) * FOOT_DENSITY), (p, q)
        halves = ((-FOOT_WIDE, 0), (0, FOOT_WIDE))
        for island, a, b in [("foot", -FOOT_WIDE, FOOT_WIDE)] if far else [(island, *half) for island in ("foot", "sole") for half in halves]:
            quad = [point(p, q, island) for p, q in ((-FOOT_BACK, a), (FOOT_LONG, a), (FOOT_LONG, b), (-FOOT_BACK, b))]
            if island == "sole":    # seen from below it runs the other way round: so both are split along the same diagonal
                quad = quad[1:] + quad[:1]
            mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(0, -1 if island == "sole" else 1, 0), island=f"{self.name}_{island}", attrs=[a for _, _, a in quad], mirrored=far or side < 0)


LIMBS = {name: Leg(name) for name in LEGS}


def add_fin(mesh, island, stations, far=False):
    x, y = LAYOUT[island]
    edge, way, outline = FINS[island]
    for a, b in zip(stations, stations[1:]):
        quad = []
        for d, out in ((a, 0), (b, 0), (b, 1), (a, 1)):
            h = float(np.interp(d, *outline)) if out else -min(FIN_ROOT, 0.4 * float(OUTLINE("top", d) - OUTLINE("bot", d)))
            quad.append(((0, float(OUTLINE(edge, d)) + way * h, z(d)), (x + (d - VENT) * DENSITY, y + 11 - h * DENSITY), (d, h)))
        mesh.add([q[0] for q in quad], [q[1] for q in quad], outward=(1, 0, 0), island=island, attrs=[q[2] for q in quad], mirrored=far)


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

    everything = (0, 1, 2, 3, 4, 5)
    skin.add(model.mesh("head"), range(MOUTH + 1), (0, 1, 2, 3))
    skin.add(far["head"], (0, 2, MOUTH), (0, 1, 2, 3), far=True)
    for name, stations in STRETCH.items():
        skin.add(model.mesh(name), [skin.at(d) for d in stations], everything)
        skin.add(far[name], [skin.at(d) for d in FAR[name]], (0, 1, 2, 5) if name.startswith("tail") else (0, 1, 2, 4, 5), far=True)
    for name, reach in (("body", 0.060), ("rear", 0.090), ("tail", 0.057), ("tail_tip", 0.036)):
        skin.sleeve(model.mesh(name), STRETCH[name][0], reach, 0.80 if name == "body" else 0.95)
    add_mouth(model.mesh("head"), skin)
    add_nose(model.mesh("head"), skin), add_nose(far["head"], skin, far=True)
    chin.add(model.mesh("jaw"), range(4)), chin.add(far["jaw"], (0, 1, 3), far=True)
    for side in (1, -1):
        add_eye(model.mesh("head"), side), add_eye(far["head"], side, far=True)
    for name in ("tail", "tail_tip"):
        for island in FINS:
            add_fin(model.mesh(name), island, STRETCH[name])
            add_fin(far[name], island, FAR[name], far=True)
    for limb in LIMBS.values():
        for side, sign in (("right", 1), ("left", -1)):
            bone = f"{limb.name}_leg_{side}"
            limb.add(model.mesh(bone), model.mesh(f"{bone}_lower"), sign)
            limb.add(far[bone], far[f"{bone}_lower"], sign, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. `d` runs along the animal, `s` is the way round it from the middle of the back, positive on the right, and `g`
# the share of that way, 0 on the back and 1 on the belly. The game lights flanks and belly weakly, so they are painted bright.
# The female wears the grainy skin of the land, which she keeps in the water; the breeding male is smooth and paler.

ORANGE, DEEP_ORANGE = np.array((255, 158, 50)), np.array((246, 128, 34))
BROWN = {False: ((98, 70, 52), (112, 81, 60), (130, 95, 70)), True: ((122, 103, 70), (138, 117, 80), (156, 132, 90))}     # back, side, lower flank


def grain(u, v, seed):
    return cell_random(np.floor(u * DENSITY), np.floor(v * DENSITY), seed) - 0.5


def warts(u, v, seed, size=0.034):
    """1 on the small warts, strewn closely but without order and of different size, 0 between them."""
    u, v = u / size, v / size
    best = np.zeros(np.shape(u))
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            cu, cv = np.floor(u) + i, np.floor(v) + j
            du = u - cu - 0.5 - 0.9 * (cell_random(cu, cv, seed) - 0.5)
            dv = v - cv - 0.5 - 0.9 * (cell_random(cu, cv, seed + 1) - 0.5)
            size_of = cell_random(cu, cv, seed + 2)
            best = np.maximum(best, step(0.24 + 0.24 * size_of, 0.10 + 0.18 * size_of, np.hypot(du, dv)) * (0.35 + 0.65 * cell_random(cu, cv, seed + 3)))
    return best


def upper_skin(u, v, low, male, seed):
    """The plain brown of everything seen from above; `low` is 0 on the back and 1 at the border to the orange."""
    colour = ramp(low, [0, 0.55, 1.0], BROWN[male])
    cloud = noise(u / 0.11, v / 0.09, seed) - 0.5
    if male:
        return colour * (1 + 0.10 * cloud + 0.025 * grain(u, v, seed + 1))[:, None]
    colour = colour * (0.95 + 0.10 * cloud + 0.03 * grain(u, v, seed + 1))[:, None]
    return mix(colour, colour * 1.24 + 4, 0.75 * warts(u, v, seed + 2))


def under_skin(u, v, deep, seed):
    return mix(np.broadcast_to(ORANGE, (len(u), 3)), DEEP_ORANGE, deep) * (1 + 0.04 * grain(u, v, seed) + 0.05 * (noise(u / 0.08, v / 0.08, seed + 1) - 0.5))[:, None]


def belly_line(d):
    """Where the orange begins on the flank: on the edge of the upper lip, high on the side of the neck, low on the trunk."""
    return np.interp(d, [0, 0.06, 0.150, 0.284, 0.286, 0.36, 0.50, 0.70, 1.10, 1.24, 1.40, 1.62, 2.56], [0.585, 0.60, 0.635, 0.625, 0.545, 0.58, 0.66, 0.69, 0.70, 0.71, 0.73, 0.77, 0.80])


def paint_skin(attrs, male):
    d, s, g, y, _ = attrs.T
    line = belly_line(d)
    colour = upper_skin(d, s, g / line, male, 11)
    # The ridge of the spine shows a little, and the grooves between the ribs still less.
    trunk = step(0.40, 0.55, d) * step(1.35, 1.20, d)
    colour = colour * (1 + 0.07 * step(0.014, 0.006, np.abs(s)) * step(0.36, 0.5, d) - (0.03 if male else 0.05) * trunk * step(0.25, 0.4, g / line) * step(0.72, 0.95, np.sin(2 * np.pi * d / 0.068)))[:, None]
    # Shade under the eye, so that the lower lid is dark down to the orange of the lip.
    lid = step(1.75, 1.35, np.hypot(d - EYE["d"], y - EYE["y"] + 0.006) / EYE["radius"]) * step(0.40, 0.50, g)
    colour = mix(colour, np.array(BROWN[male][0]) * 0.82, 0.8 * lid)
    if male:    # the vent swells in the breeding season
        colour = mix(colour, (168, 134, 88), 0.5 * step(0.10, 0.03, np.abs(d - 1.35)) * step(0.45, 0.65, g))
    border = step(line - 0.018, line + 0.018, g + 0.030 * (noise(d / 0.045, s / 0.2, 6) - 0.5))
    colour = mix(colour, under_skin(d, s, step(0.80, 1.0, g), 5), border)
    # The vent itself: a dark slit, on the male in a thick ring.
    vent = 1 - g
    colour = mix(colour, (150, 66, 26), 0.75 * step(0.045, 0.030, np.abs(d - 1.33)) * step(0.05, 0.03, vent))
    if male:
        ring = np.hypot((d - 1.33) / 0.075, vent / 0.22)
        colour = mix(colour, (255, 184, 92), 0.65 * step(1.0, 0.75, ring) * step(0.42, 0.55, ring))
    crease = step(0.022, 0.0, np.abs(d - 0.372 + 0.03 * (g - 0.5))) * step(0.35, 0.6, g)
    return colour * (1 - 0.14 * crease[:, None])


def paint_nose(attrs, male):
    x, y, _ = attrs.T
    colour = upper_skin(x + 3, y, np.full(len(x), 0.6), male, 61) * 1.1
    colour = mix(colour, under_skin(x, y, np.zeros(len(x)), 62), step(0.322, 0.316, y + 0.10 * np.abs(x)))
    return mix(colour, (30, 24, 22), 0.9 * step(0.0125, 0.008, np.hypot(np.abs(x) - 0.042, y - 0.333)))


def paint_jaw(attrs, male):
    d, g = attrs.T
    colour = under_skin(d, g * 0.18, step(0.5, 1, g), 7)
    return mix(colour, (255, 172, 72), 0.5 * step(0.20, 0.10, g))


def paint_eye(attrs, male):
    a, b = attrs.T
    r = np.hypot(a, b)
    lid = np.array(BROWN[male][1]) * 1.1
    colour = ramp(r, [0.45, 0.72, 0.90], [(240, 232, 164), (222, 210, 128), (176, 158, 86)])
    colour = mix(colour, (46, 38, 28), 0.92 * step(0.36, 0.22, np.abs(b)))
    colour = mix(colour, (12, 12, 14), step(0.54, 0.44, np.hypot(a, b)))
    colour = mix(colour, (236, 240, 240), step(0.19, 0.10, np.hypot(a + 0.18, b - 0.22)))
    colour = mix(colour, (40, 32, 26), step(0.88, 0.96, r))
    return mix(colour, lid, step(1.02, 1.10, r))


def paint_leg(attrs, male, seed, inside, first=0.0, last=1.0):
    u, t, turn, _ = attrs.T
    colour = upper_skin(u, t, np.full(len(u), 0.55), male, seed)
    return mix(colour, under_skin(u, t, np.zeros(len(u)), seed + 5), step(0.185, 0.145, np.abs(turn - inside)) * (t >= first) * (t <= last))     # the elbow is brown all round


def paint_foot(attrs, male, limb, sole=False):
    p, q = attrs.T
    solid, near_tip = np.hypot((p - 0.008) / 0.044, q / 0.039) < 1, np.zeros(len(p))
    for degrees, long in limb.toes:
        # The toes leave the hand side by side.
        base = np.array((0.022, 0.026 * np.sin(np.radians(degrees))))
        tip = long * np.array((np.cos(np.radians(degrees)), np.sin(np.radians(degrees))))
        dist, along = segment_distance(p, q, base, tip)
        solid |= dist < np.interp(along, [0, 0.75, 1], [0.0155, 0.0125, 0.0095])
        near_tip = np.where(dist < 0.0155, np.maximum(near_tip, along), near_tip)
    if sole:
        return under_skin(p, q, np.zeros(len(p)), 95), solid
    colour = upper_skin(p, q, np.full(len(p), 0.7), male, 91)
    return mix(colour, (214, 132, 62), step(0.35, 0.95, near_tip) * 0.75), solid


def paint_fin(attrs, male, below):
    d, h = attrs.T
    if not male:
        return np.zeros((len(d), 3)), np.zeros(len(d), bool)
    # Thin skin: paler than the tail and faintly streaked, below with the orange of the tail's lower edge.
    colour = np.broadcast_to((172, 146, 98.0), (len(d), 3)) * (1 + 0.10 * (noise((d + 0.6 * h) / 0.030, h / 0.12, 81) - 0.5) + 0.03 * grain(d, h, 82))[:, None]
    if below:
        colour = mix(colour, (234, 148, 62), 0.8 * step(0.045, 0.0, h))
    else:
        colour = mix(colour, BROWN[True][1], step(0.030, -0.004, h))
    return colour, np.ones(len(d), bool)


def paint(model, male):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = LAYOUT["mouth"]
    colour[y:y + 21, x:x + 12] = ramp(np.linspace(0, 1, 21), [0, 0.6, 1], [(226, 156, 126), (194, 108, 92), (96, 44, 44)])[:, None]
    colour[y:y + 21, x + 8:x + 12] = ORANGE     # inside of the lips, seen past the lower jaw
    alpha[y:y + 21, x:x + 12] = True
    painters = {"skin": paint_skin, "nose": paint_nose, "jaw": paint_jaw, "eye": paint_eye,
                "fin_above": lambda a, m: paint_fin(a, m, False), "fin_below": lambda a, m: paint_fin(a, m, True)}
    for index, limb in enumerate(LIMBS.values()):
        painters[f"{limb.name}_upper"] = lambda a, m, i=index: paint_leg(a, m, 100 + 20 * i, 0.52, last=0.165)
        painters[f"{limb.name}_lower"] = lambda a, m, i=index: paint_leg(a, m, 110 + 20 * i, (0.36, 0.59)[i], first=0.045)
        painters[f"{limb.name}_foot"] = lambda a, m, own=limb: paint_foot(a, m, own)
        painters[f"{limb.name}_sole"] = lambda a, m, own=limb: paint_foot(a, m, own, sole=True)
    for island, painter in painters.items():
        mask, attrs = paintkit.bake(model.faces(), island, WIDTH, HEIGHT)
        painted = painter(attrs[mask], male)
        part, solid = np.zeros_like(colour), mask.copy()
        if isinstance(painted, tuple):
            painted, solid[mask] = painted
        part[mask] = painted
        # What is cut out keeps its outline; closed skins spill over their edge.
        part, wide = (part, solid) if island.endswith(("foot", "sole")) or not solid.any() else paintkit.bleed(part, solid, 2)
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
    corners = [(limb.wrist + p * limb.heading + q * limb.across) * flip - sole for p, q in ((-0.021, 0), (0.107, 0), (0.062, 0.062), (0.062, -0.062))]
    guess = np.zeros(3)

    def turned(v):
        return matrix_of(np.degrees(v))

    def ground(own):
        return target + (0, lift - min(0.0, *((own @ corner)[1] for corner in corners)), 0)

    def miss(v):
        own = turned(v)
        return np.array([17 * (np.linalg.norm(ground(own) + own @ (elbow - sole) - shoulder) - long), 0.10 * v[0], 0.05 * v[1], 0.10 * v[2]])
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


CRAWL_SPEED = 0.6 * LENGTH      # units per second
STRIDE_TIME, ON_GROUND = 0.42, 0.58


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
    clips["swim"] = swim(0.5, 16, 0.95)
    clips["dart"] = swim(0.28, 16, 1.2)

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
            way, lift = -np.cos(np.pi * swing), 0.055 * np.sin(np.pi * swing)
        return (-0.038 if leg == "front" else -0.030, 0, -half * way + (0.020 if leg == "front" else 0.0)), lift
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
    trunk = Trunk(rest, height=lambda phase: -0.046 + 0.0025 * sine(phase, 2), body=lambda phase: (-2.5 * look(phase), 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", newt.json(bounds=(0.5, 0.35, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for suffix, male in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(newt) if args.layout else paint(newt, male)))
    check_layout(newt)
