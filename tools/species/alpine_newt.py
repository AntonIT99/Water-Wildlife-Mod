"""Alpine newt (Ichthyosaura alpestris): model, textures of both sexes and animations.

    python tools/species/alpine_newt.py            writes the four asset files
    python tools/species/alpine_newt.py --layout   writes a texture that shows the layout instead

A newt of 9 cm from the snout to the tip of the tail at real size: 16 units to the block, so 1.44 units. Lengths below
are `d`, units behind the snout; heights are `y` above the ground, on which it stands. Proportions follow photographs:
tail as long as head and body, head a little longer than broad and as broad as the body, tail as high as the trunk.

Both sexes share the geometry and the layout of the texture. Only a breeding male has a crest: the sheet for it is
there on every newt, and clear in the texture of the female.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, segment_distance, step

NAME = "alpine_newt"
WIDTH, HEIGHT = 256, 256
DENSITY = 170       # texels per unit: a texel is a little over a third of a millimetre
FOOT_DENSITY = 230
EYE_DENSITY = 260
LENGTH = 1.44


def z(d):
    return d - LENGTH / 2


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape. A half ring has six points: middle of the back, edge of the back, side, lower side, edge of the belly, middle of
# the belly. On the head the lower side is the edge of the upper jaw. Where points coincide the face between them vanishes.

NECK, WAIST, VENT, TAIL_MIDDLE = 0.205, 0.50, 0.80, 1.12     # the joints
OUTLINE = Profile(("top", "bot", "w"), [
    (0.155, 0.228, 0.116, 0.086), (0.205, 0.221, 0.104, 0.073), (0.285, 0.222, 0.076, 0.079), (0.39, 0.224, 0.057, 0.087),
    (0.50, 0.222, 0.050, 0.089), (0.62, 0.215, 0.053, 0.083), (0.72, 0.205, 0.066, 0.069), (0.80, 0.199, 0.076, 0.050),
    (0.95, 0.203, 0.064, 0.033), (1.12, 0.194, 0.062, 0.023), (1.28, 0.165, 0.068, 0.014), (1.40, 0.123, 0.082, 0.006), (1.44, 0.103, 0.093, 0.002)])
TRUNK = np.array([(0.60, 0.085), (1.0, 0.47), (1.0, 0.47), (0.68, 0.92)])
THROAT = np.array([(0.62, 0.05), (1.0, 0.42), (0.97, 0.68), (0.62, 0.95)])
TAIL = np.array([(1.0, 0.40), (1.0, 0.40), (1.0, 0.40), (0.72, 0.74)])

# The head before the corner of the mouth: d, top, edge of the upper jaw, half width; and how far the sides lie back.
HEAD = [(0.006, 0.204, 0.170, 0.050, 0.026), (0.046, 0.219, 0.163, 0.074, 0.010), (0.098, 0.229, 0.157, 0.084, 0.0)]
MOUTH = len(HEAD)       # the ring at the corner of the mouth
# The lower jaw: d, edge, chin, half width, how far the sides lie back.
JAW = [(0.011, 0.1725, 0.157, 0.046, 0.025), (0.050, 0.1655, 0.139, 0.070, 0.010), (0.100, 0.1595, 0.124, 0.080, 0.0), (0.158, 0.154, 0.1145, 0.082, 0.0)]


def section(d):
    top, bot, w = (float(OUTLINE(name, d)) for name in ("top", "bot", "w"))
    throat, tail = np.interp(d, [0.155, 0.205], [1, 0]), np.interp(d, [0.72, 0.95], [0, 1])
    shape = THROAT * throat + TAIL * tail + TRUNK * (1 - throat - tail)
    return np.array([(fx * w, top - fy * (top - bot), z(d)) for fx, fy in [(0, 0), *shape, (0, 1)]])


def head_ring(d, top, lip, w, back):
    ring = np.array([(fx * w, top - fy * (top - lip), z(d)) for fx, fy in [(0, 0), (0.60, 0.07), (1.0, 0.64), (0.97, 1.0)]] + [(0.5 * w, lip + 0.006, z(d)), (0, lip + 0.008, z(d))])
    ring[:, 2] += back * (ring[:, 0] / w) ** 2     # the snout is round when seen from above
    return ring


STRETCH = {"head": (0.155, NECK), "body": (NECK, 0.285, 0.39, WAIST), "rear": (WAIST, 0.62, 0.72, VENT), "tail": (VENT, 0.95, TAIL_MIDDLE), "tail_tip": (TAIL_MIDDLE, 1.28, 1.40, LENGTH)}
FAR = {"head": (0.155, NECK), "body": (NECK, 0.39, WAIST), "rear": (WAIST, VENT), "tail": (VENT, TAIL_MIDDLE), "tail_tip": (TAIL_MIDDLE, LENGTH)}
PARENT = {"head": "body", "body": "root", "rear": "body", "tail": "rear", "tail_tip": "tail"}
PLACES = sorted({d for stations in STRETCH.values() for d in stations})
PIVOT = {"root": (0, 0.13, 0), "body": (0, 0.14, z(0.34)), "head": (0, 0.165, z(NECK)), "jaw": (0, 0.153, z(0.152)), "rear": (0, 0.14, z(WAIST)),
         "tail": (0, 0.14, z(VENT)), "tail_tip": (0, 0.135, z(TAIL_MIDDLE))}

# Height of the male's crest above the back.
CREST = ((0.16, 0.24, 0.34, 0.50, 0.80, 1.00, 1.12, 1.28, 1.40, 1.44), (0.0, 0.013, 0.021, 0.025, 0.025, 0.026, 0.024, 0.016, 0.006, 0.0))
CREST_ROOT = 0.010

# Legs of the right side: shoulder, elbow, wrist, direction of the foot; thickness there; angles and lengths of the toes from the wrist.
LEGS = {"front": dict(joints=[(0.050, 0.120, z(0.285)), (0.150, 0.108, z(0.325)), (0.180, 0.026, z(0.262))], heading=(0.55, 0, -1), radii=(0.034, 0.0265, 0.0190),
                      toes=[(-50, 0.046), (-17, 0.061), (13, 0.062), (44, 0.045)], parent="body"),
        "hind": dict(joints=[(0.040, 0.112, z(0.725)), (0.142, 0.118, z(0.668)), (0.180, 0.026, z(0.722))], heading=(1, 0, -0.62), radii=(0.038, 0.0295, 0.0195),
                     toes=[(-66, 0.040), (-33, 0.056), (-6, 0.067), (20, 0.064), (50, 0.044)], parent="rear")}
FOOT_BACK, FOOT_LONG, FOOT_WIDE = 0.018, 0.074, 0.056

EYE = dict(d=0.088, y=0.2030, x=0.0715, radius=0.0205, normal=unit((1, 0.42, -0.22)))
EYE_RIM = 1.42
LAYOUT = {"right": (4, 2), "left": (4, 62), "crest": (4, 124), "jaw": (4, 138), "nose": (44, 138), "mouth": (70, 138), "eye": (90, 136),
          "front_upper": (4, 172), "front_lower": (44, 172), "front_foot": (76, 172), "hind_upper": (4, 212), "hind_lower": (44, 212), "hind_foot": (76, 212)}


# ---------------------------------------------------------------------------------------------

class Skin:
    """The rings of head and trunk, unrolled into one strip for each side, since the marbling of the two differs."""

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
            self.arc[i] = np.concatenate([self.arc[i][:4], self.arc[i][3] + np.array([0.03, 0.06])])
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
            centre = (0, np.mean([self.rings[i][[0, -1], 1].mean() for i in (a, b)]) + (0.02 if a < MOUTH else 0), self.rings[a][0, 2] / 2 + self.rings[b][0, 2] / 2)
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
        points = (0, 1, 2, 4, 5) if d < 1 else (0, 2, 4, 5)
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
            points = [skin.rings[i][j] * (side, 1, 1) if i < MOUTH else np.array([0 if j == 5 else side * skin.rings[i][3, 0], skin.rings[i][3, 1] + (0.008 if j == 5 else 0), z(0.155)]) for i, j in corners]
            head.add(points, [mouth_uv(j == 3, i / MOUTH) for i, j in corners], outward=(0, -1, 0), island="mouth")
    corner = skin.rings[MOUTH]       # the back of the mouth
    head.add([corner[3], corner[3] * (-1, 1, 1), corner[4] * (-1, 1, 1), corner[4]], [mouth_uv(0, 1), mouth_uv(1, 1), mouth_uv(1, 0.92), mouth_uv(0, 0.92)], outward=(0, 0, -1), island="mouth")


def add_nose(head, skin, far=False):
    x, y = LAYOUT["nose"]
    ring = skin.rings[0]
    for side in (1, -1):
        points = [ring[k] * (side, 1, 1) for k in (0, 1, 2, 3)] + [np.array([0, ring[3, 1], ring[0, 2]])]
        uvs = [(x + 11 + p[0] * DENSITY, y + 2 + (ring[0, 1] - p[1]) * DENSITY) for p in points]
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
                mesh.add([self.rings[i][0] * (s, 1, 1) - (0, 0.003, 0) for i, s in ((a, 1), (b, 1), (b, -1), (a, -1))],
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
        faces = [[point(1.2, a, 0.004) for a in (45, 135, 225, 315)]]
    else:
        turns = np.arange(6) * 60
        outer, inner = [point(EYE_RIM, a, -0.008) for a in turns], [point(1.0, a, 0.0095) for a in turns]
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
            height = 0.0015 + np.interp(p, [-FOOT_BACK, 0.02, FOOT_LONG], [0.020, 0.013, 0.002]) * (1 - abs(q) / FOOT_WIDE * (0.4 if far else 0.95))
            return (self.wrist + p * self.heading + q * self.across + (0, height, 0)) * (side, 1, 1), (x + (p + FOOT_BACK) * FOOT_DENSITY, y + (q + FOOT_WIDE) * FOOT_DENSITY), (p, q)
        for halves in ([(-FOOT_WIDE, FOOT_WIDE)] if far else [(-FOOT_WIDE, 0), (0, FOOT_WIDE)]):
            quad = [point(p, q) for p, q in ((-FOOT_BACK, halves[0]), (FOOT_LONG, halves[0]), (FOOT_LONG, halves[1]), (-FOOT_BACK, halves[1]))]
            mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(0, 1, 0), island=f"{self.name}_foot", attrs=[a for _, _, a in quad], mirrored=far or side < 0)


LIMBS = {name: Leg(name) for name in LEGS}


def add_crest(mesh, stations, far=False):
    x, y = LAYOUT["crest"]
    first = max(stations[0], CREST[0][0])
    stations = [first, *(d for d in stations if d > first)]
    for a, b in zip(stations, stations[1:]):
        quad = []
        for d, up in ((a, 0), (b, 0), (b, 1), (a, 1)):
            h = float(np.interp(d, *CREST)) if up else -min(CREST_ROOT, 0.4 * float(OUTLINE("top", d) - OUTLINE("bot", d)))
            quad.append(((0, float(OUTLINE("top", d)) + h, z(d)), (x + d * DENSITY, y + 6 - h * DENSITY), (d, h)))
        mesh.add([q[0] for q in quad], [q[1] for q in quad], outward=(1, 0, 0), island="crest", attrs=[q[2] for q in quad], mirrored=far)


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
        skin.add(far[name], [skin.at(d) for d in FAR[name]], (0, 1, 2, 4, 5) if name in ("head", "body") else (0, 2, 5) if name.startswith("tail") else (0, 2, 4, 5), far=True)
    for name, reach in (("body", 0.034), ("rear", 0.050), ("tail", 0.032), ("tail_tip", 0.020)):
        skin.sleeve(model.mesh(name), STRETCH[name][0], reach, 0.80 if name == "body" else 0.95)
    add_mouth(model.mesh("head"), skin)
    add_nose(model.mesh("head"), skin), add_nose(far["head"], skin, far=True)
    chin.add(model.mesh("jaw"), range(4)), chin.add(far["jaw"], (0, 3), far=True)
    for side in (1, -1):
        add_eye(model.mesh("head"), side), add_eye(far["head"], side, far=True)
    for name in ("body", "rear", "tail", "tail_tip"):
        stations = [d for d in STRETCH[name] if d not in (0.62, 0.285)]
        add_crest(model.mesh(name), stations)
        add_crest(far[name], (stations[0], stations[-1]), far=True)
    for limb in LIMBS.values():
        for side, sign in (("right", 1), ("left", -1)):
            bone = f"{limb.name}_leg_{side}"
            limb.add(model.mesh(bone), model.mesh(f"{bone}_lower"), sign)
            limb.add(far[bone], far[f"{bone}_lower"], sign, far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. `d` runs along the animal, `s` is the way round it from the middle of the back, positive on the right, and `g`
# the share of that way, 0 on the back and 1 on the belly. The game lights flanks and belly weakly, so they are painted bright.

ORANGE, DEEP_ORANGE = np.array((250, 128, 34)), np.array((236, 92, 24))
BLACK = np.array((34, 34, 40))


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


def grain(u, v, seed):
    return cell_random(np.floor(u * DENSITY), np.floor(v * DENSITY), seed) - 0.5


def belly_line(d):
    """Where the orange begins on the flank."""
    return np.interp(d, [0, 0.150, 0.157, 0.22, 0.30, 0.50, 0.70, 0.80, 0.95, 1.44], [0.85, 0.85, 0.63, 0.66, 0.68, 0.69, 0.73, 0.80, 0.86, 0.90])


def paint_skin(attrs, male):
    d, s, g, y, _ = attrs.T
    line, rough = belly_line(d), grain(d, s, 5)
    patch = 0.55 * noise(d / 0.034, s / 0.030, 11) + 0.45 * noise(d / 0.015, s / 0.015, 12)
    on_tail, on_head = step(0.76, 0.86, d), step(0.21, 0.15, d)
    orange = mix(np.broadcast_to(ORANGE, (len(d), 3)), DEEP_ORANGE, step(0.80, 1.0, g))
    if male:
        colour = ramp(g / line, [0, 0.35, 0.70, 1.0], [(68, 82, 110), (80, 102, 142), (106, 136, 180), (120, 152, 194)])
        colour = colour * (0.93 + 0.14 * patch[:, None] + 0.05 * rough[:, None])
        colour = mix(colour, (52, 60, 84), 0.45 * spots(d, s, 0.026, 21, 0.20, 0.5, 0.55))
        # The whitish band with its black spots, which begins on the cheeks, and the blue stripe below it.
        upper, lower = np.interp(d, [0.10, 0.20, 0.32, 0.70, 0.80], [0.30, 0.47, 0.485, 0.50, 0.58]), line - np.interp(d, [0.2, 0.32, 0.62, 0.76], [0.0, 0.085, 0.085, 0.0])
        band = step(upper - 0.025, upper + 0.025, g) * step(lower + 0.02, lower - 0.01, g) * (1 - on_tail)
        pale = mix(np.broadcast_to((222, 220, 206.0), (len(d), 3)), (222, 204, 142), on_head)
        dots = spots(d, s, 0.0245, 31, 0.38, 0.35)
        colour = mix(colour, mix(pale, BLACK, 0.92 * dots), band)
        stripe = step(lower - 0.01, lower + 0.015, g) * (1 - on_tail) * step(0.19, 0.26, d)
        colour = mix(colour, (146, 192, 232), stripe)
        # Crown and snout: yellowish with dark marbling.
        crown = on_head * step(0.17, 0.04, d + 0.05 * (noise(d / 0.02, s / 0.02, 8) - 0.5)) * step(upper + 0.05, upper - 0.05, g)
        colour = mix(colour, mix(np.broadcast_to((168, 158, 112.0), (len(d), 3)), (58, 62, 74), step(0.42, 0.58, noise(d / 0.013, s / 0.013, 14))), 0.8 * crown)
        # The tail: bluish white patches on blue, dark spots along both edges.
        tail = mix(np.broadcast_to((78, 98, 142.0), (len(d), 3)), (150, 180, 218), step(0.44, 0.58, 0.55 * noise(d / 0.050, s / 0.05, 41) + 0.45 * noise(d / 0.018, s / 0.022, 42)) * step(0.27, 0.42, g + 0.10 * (noise(d / 0.03, s / 0.03, 45) - 0.5)) * step(0.92, 0.75, g))
        tail = mix(tail, (40, 44, 60), step(0.20, 0.04, g) * 0.8)
        tail = mix(tail, (206, 188, 150), step(0.84, 0.92, g) * step(1.30, 1.0, d))
        along = (1 - g) * 0.16
        tail = mix(tail, BLACK, 0.88 * np.maximum(spots(d, along + 0.006, 0.044, 43, 0.36, 0.3) * step(0.66, 0.72, g), spots(d, s, 0.040, 44, 0.24, 0.5, 0.4) * step(0.15, 0.3, g)))
        tail = mix(tail, (52, 56, 76), step(1.28, 1.42, d) * 0.7)
        colour = mix(colour, tail, on_tail)
    else:
        colour = ramp(g / line, [0, 0.4, 0.75, 1.0], [(112, 110, 92), (126, 126, 106), (150, 152, 134), (172, 172, 156)])
        marble = step(0.47, 0.60, patch)
        colour = mix(colour, ramp(g / line, [0, 0.6, 1.0], [(64, 60, 52), (76, 72, 64), (100, 95, 86)]), 0.88 * marble)
        colour = mix(colour, (150, 154, 146), 0.30 * step(0.40, 0.28, patch))
        colour = colour * (1 + 0.09 * rough[:, None])
        # Fine dots along the flank, light ones and fewer dark ones.
        flank = step(line - 0.24, line - 0.12, g) * step(line + 0.01, line - 0.01, g)
        colour = mix(colour, (206, 208, 196), 0.75 * flank * spots(d, s, 0.021, 51, 0.30, 0.4, 0.8))
        colour = mix(colour, (44, 42, 42), 0.85 * step(line - 0.10, line - 0.06, g) * step(line + 0.02, line - 0.01, g) * spots(d, s, 0.024, 52, 0.31, 0.4, 0.6) * (1 - on_head))
        lips = on_head * step(0.58, 0.72, g)
        colour = mix(colour, mix(np.broadcast_to((200, 190, 158.0), (len(d), 3)), (54, 50, 48), spots(d, s, 0.021, 53, 0.34, 0.3)), 0.8 * lips)
        # The lower edge of the tail is orange, with dark spots reaching into it.
        colour = mix(colour, (232, 146, 60), on_tail * step(0.84, 0.88, g) * step(1.42, 1.36, d))
        colour = mix(colour, (54, 52, 50), 0.8 * on_tail * step(0.80, 0.84, g) * spots(d, (1 - g) * 0.16, 0.050, 54, 0.28, 0.3, 0.8))
    orange = orange * (1 + 0.05 * rough[:, None])
    colour = mix(colour, orange, step(line - 0.012, line + 0.012, g + 0.012 * (noise(d / 0.02, s / 0.1, 6) - 0.5)) * (1 - on_tail))
    # The dark stripe through the eye, and shade in the bend of the throat and behind the cheeks.
    stripe = step(0.013, 0.005, np.abs(y - np.interp(d, [0, 0.086, 0.18], [0.190, 0.207, 0.196]))) * step(0.0, 0.02, d) * step(0.19, 0.14, d) * step(0.2, 0.28, g)
    colour = mix(colour, (46, 42, 40), 0.65 * stripe)
    crease = step(0.014, 0.0, np.abs(d - 0.207 + 0.015 * (g - 0.5))) * step(0.25, 0.5, g)
    # The slope of the snout looks ahead, where the light is weakest.
    return colour * (1 - 0.16 * crease[:, None]) * (1 + 0.38 * step(0.054, 0.040, d) * step(0.40, 0.30, g))[:, None]


def paint_nose(attrs, male):
    x, y, _ = attrs.T
    if male:
        colour = mix(np.broadcast_to((206, 190, 134.0), (len(x), 3)), (56, 56, 62), 0.9 * spots(x + 3, y, 0.019, 61, 0.32, 0.3))
    else:
        colour = mix(np.broadcast_to((112, 108, 92.0), (len(x), 3)), (66, 62, 56), step(0.4, 0.6, noise(x / 0.015 + 9, y / 0.012, 62)))
        colour = mix(colour, (196, 180, 144), 0.7 * step(0.178, 0.173, y))
    return mix(colour, (24, 22, 24), 0.9 * step(0.0065, 0.004, np.hypot(np.abs(x) - 0.021, y - 0.186)))


def paint_jaw(attrs, male):
    d, g = attrs.T
    colour = mix(np.broadcast_to(ORANGE, (len(d), 3)), DEEP_ORANGE, step(0.5, 1, g)) * (1 + 0.05 * grain(d, g * 0.1, 7)[:, None])
    edge = step(0.24, 0.14, g)
    pale = np.broadcast_to((222, 204, 146.0) if male else (212, 186, 136.0), (len(d), 3))
    return mix(colour, mix(pale, BLACK, (0.9 if male else 0.6) * spots(d, g * 0.02, 0.022, 71, 0.38, 0.2)), edge)


def paint_eye(attrs, male):
    a, b = attrs.T
    r = np.hypot(a, b)
    lid = np.array((150, 142, 100.0) if male else (92, 90, 76.0))
    colour = ramp(r, [0.45, 0.72, 0.90], [(246, 218, 112), (232, 190, 80), (186, 142, 58)])
    colour = mix(colour, (70, 50, 28), 0.75 * step(0.20, 0.08, np.abs(b)))
    colour = mix(colour, (12, 12, 14), step(0.50, 0.40, np.hypot(a, b * 1.12)))
    colour = mix(colour, (236, 240, 240), step(0.17, 0.09, np.hypot(a + 0.17, b - 0.20)))
    colour = mix(colour, (44, 38, 32), step(0.86, 0.94, r))
    return mix(colour, lid, step(1.02, 1.10, r))


def leg_colour(u, v, below, male, seed):
    if male:
        colour = mix(np.broadcast_to((200, 192, 150.0), (len(u), 3)), (220, 150, 76), 0.6 * below)
        return mix(colour, BLACK, 0.9 * spots(u, v, 0.026, seed, 0.38, 0.35))
    colour = mix(np.broadcast_to((118, 116, 98.0), (len(u), 3)), (60, 57, 52), 0.85 * step(0.44, 0.58, noise(u / 0.022, v / 0.022, seed)))
    return mix(mix(colour, (202, 200, 184), 0.55 * spots(u, v, 0.024, seed + 5, 0.27, 0.4, 0.7)), (216, 140, 66), 0.55 * below)


def paint_leg(attrs, male, seed):
    u, t, turn, _ = attrs.T
    return leg_colour(u, t, step(0.18, 0.08, np.abs(turn - 0.5)), male, seed)


def paint_foot(attrs, male, limb):
    p, q = attrs.T
    solid, near_tip = np.hypot((p - 0.004) / 0.024, q / 0.021) < 1, np.zeros(len(p))
    for degrees, long in limb.toes:
        # The toes leave the hand side by side.
        base = np.array((0.012, 0.014 * np.sin(np.radians(degrees))))
        tip = long * np.array((np.cos(np.radians(degrees)), np.sin(np.radians(degrees))))
        dist, along = segment_distance(p, q, base, tip)
        solid |= dist < np.interp(along, [0, 0.75, 1], [0.0085, 0.0070, 0.0050])
        near_tip = np.where(dist < 0.0085, np.maximum(near_tip, along), near_tip)
    colour = leg_colour(p, q, np.zeros(len(p)), male, 91)
    if male:
        colour = mix(colour, (206, 186, 112), 0.55 * step(0.2, 0.5, near_tip))
    return mix(colour, (222, 184, 96) if male else (206, 160, 92), step(0.45, 0.85, near_tip) * 0.85), solid


def paint_crest(attrs, male):
    d, h = attrs.T
    if not male:
        return np.zeros((len(d), 3)), np.zeros(len(d), bool)
    # Bars of yellowish white and black, a little irregular; on the tail they fade into a dark edge.
    turn = d / 0.0296 + 0.9 * noise(d / 0.04, 0 * d, 81)
    dark = (turn % 1.0) < 0.52
    colour = np.where(dark[:, None], (36, 36, 42), (224, 208, 150.0))
    colour = mix(colour, (72, 86, 118), step(0.004, -0.002, h) * 0.5)
    colour = mix(colour, (48, 52, 66), step(0.95, 1.30, d) * np.where(dark, 0.3, 0.85))
    return colour, np.ones(len(d), bool)


def paint(model, male):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    x, y = LAYOUT["mouth"]
    colour[y:y + 21, x:x + 12] = ramp(np.linspace(0, 1, 21), [0, 0.6, 1], [(222, 150, 124), (190, 104, 92), (96, 44, 44)])[:, None]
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
        if uvs.min() < 0 or uvs.max() > WIDTH:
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
    corners = [(limb.wrist + p * limb.heading + q * limb.across) * flip - sole for p, q in ((-0.012, 0), (0.060, 0), (0.035, 0.035), (0.035, -0.035))]
    guess = np.zeros(3)

    def turned(v):
        return matrix_of(np.degrees(v))

    def ground(own):
        return target + (0, lift - min(0.0, *((own @ corner)[1] for corner in corners)), 0)

    def miss(v):
        own = turned(v)
        return np.array([30 * (np.linalg.norm(ground(own) + own @ (elbow - sole) - shoulder) - long), 0.10 * v[0], 0.05 * v[1], 0.10 * v[2]])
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


CRAWL_SPEED = 0.8 * LENGTH      # units per second
STRIDE_TIME, ON_GROUND = 0.32, 0.56


def animations():
    sine, clips = animkit.sine, {}

    # Floating: legs spread, the tip of the tail waves.
    idle = animkit.Clip(4.0, 32)
    idle.track("body", "position", lambda phase: (0, 0.012 * sine(phase), 0))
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
    clips["swim"] = swim(0.4, 16, 1.0)
    clips["dart"] = swim(0.22, 16, 1.25)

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
            way, lift = -np.cos(np.pi * swing), 0.034 * np.sin(np.pi * swing)
        return (-0.022 if leg == "front" else -0.018, 0, -half * way + (0.012 if leg == "front" else 0.0)), lift
    bend = 0.02
    trunk = Trunk(crawl, height=lambda phase: -0.010 + 0.003 * sine(phase, 2),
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
    trunk = Trunk(rest, height=lambda phase: -0.036 + 0.0015 * sine(phase, 2), body=lambda phase: (-2.5 * look(phase), 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", newt.json(bounds=(0.3, 0.2, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for suffix, male in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(newt) if args.layout else paint(newt, male)))
    check_layout(newt)
