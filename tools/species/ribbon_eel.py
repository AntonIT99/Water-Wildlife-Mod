"""Ribbon eel (Rhinomuraena quaesita): model, three textures and animations.

    python tools/species/ribbon_eel.py            writes the five asset files
    python tools/species/ribbon_eel.py --layout   writes textures that show the layout instead

An adult of 90 cm total length at real size: 16 units to the block, so 14.4 units from the snout to the tip
of the tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin, with
the belly at 0.2. Proportions are measured from photographs of living fish: gill opening at 8.4 % of the
length, eye at 1.6 %, corner of the mouth at 2.9 %, dorsal fin from 4 %, body without fins 2.2 % deep. The anal
fin begins at a third of the length: 90 of about 278 vertebrae lie before it (Smith 2012). It has neither
pectoral nor pelvic fins, and no scales.

The species changes sex: blue males become yellow females. Both wear the same model.
The young, up to about 65 cm, wear it too: black, with a yellow dorsal fin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "ribbon_eel"
WIDTH, HEIGHT = 512, 512
DENSITY = 140       # texels per unit
EYE_DENSITY = 200
LENGTH = 14.4


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline without the fins from the corner of the mouth on: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.42, 0.484, 0.288, 0.078),
    (0.62, 0.510, 0.240, 0.106),
    (0.78, 0.528, 0.212, 0.126),
    (0.98, 0.540, 0.200, 0.138),
    (1.22, 0.534, 0.206, 0.122),
    (1.45, 0.526, 0.214, 0.108),
    (2.50, 0.520, 0.212, 0.102),
    (5.00, 0.518, 0.210, 0.100),
    (7.50, 0.508, 0.212, 0.092),
    (9.50, 0.484, 0.218, 0.078),
    (11.50, 0.440, 0.238, 0.056),
    (13.00, 0.402, 0.276, 0.034),
    (13.90, 0.366, 0.312, 0.016),
    (14.40, 0.340, 0.338, 0.002),
])
# The chain that bends: a wave of the body spans about eight links, or it would look like a folding rule.
CHAIN = ("body", "trunk", "trunk_2", "trunk_3", "trunk_4", "rear", "rear_2", "rear_3", "rear_4", "tail", "tail_2", "tail_3", "tail_4", "caudal_fin")
JOINTS = tuple(round(float(d), 3) for d in np.linspace(1.45, 13.40, len(CHAIN) - 1))
NECK = 1.20     # the head turns about this point

POINTS = 7      # of a half ring: tip of the dorsal fin, its foot, upper flank, widest, lower flank, foot and tip of the anal fin
WIDEST = 3      # the texture is anchored there
LIP = 4         # the lip on the rings of the upper jaw; the points after it are the palate
MOUTH = 4       # ring at the corner of the mouth

# The upper jaw: d, height of its top and of its lip, half width. Long and slender, a little hollow above.
SNOUT = [(0.030, 0.414, 0.372, 0.025), (0.110, 0.427, 0.368, 0.037), (0.230, 0.452, 0.360, 0.053), (0.330, 0.468, 0.350, 0.066)]
# The lower jaw: d, half width, height of the lip and of the chin.
JAW = [(0.034, 0.020, 0.367, 0.336), (0.130, 0.032, 0.361, 0.320), (0.330, 0.057, 0.345, 0.291), (0.520, 0.078, 0.320, 0.272)]

FIN = {"dorsal": ([0.62, 0.78, 0.98, 1.45, 2.50, 4.40, 6.40, 10.0, 12.5, 13.6, 14.2, 14.4], [0.0, 0.034, 0.068, 0.105, 0.140, 0.180, 0.200, 0.200, 0.165, 0.115, 0.050, 0.004]),
       "anal": ([4.44, 5.43, 7.0, 10.0, 12.5, 13.6, 14.2, 14.4], [0.0, 0.070, 0.092, 0.100, 0.092, 0.070, 0.035, 0.004])}


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def fin_height(fin, d):
    return np.interp(d, *FIN[fin])


def section(d):
    """Half ring of the trunk. The fins are fleshy at the foot, so they are thin wedges and part of the skin."""
    w, high, low = float(half_width(d)), float(top(d)), float(bot(d))
    depth, back, belly = high - low, float(fin_height("dorsal", d)), float(fin_height("anal", d))
    finned = step(0.42, 0.62, d)
    foot = 0.38 * w
    keel = np.clip(belly / 0.05, 0, 1)
    under = (0.44 - 0.26 * keel) * w
    return np.array([(0, high + back, z(d)), (foot, high - 0.03 * depth * (1 - finned), z(d)), (0.76 * w, high - 0.21 * depth, z(d)), (w, high - 0.57 * depth, z(d)),
                     (0.86 * w, high - 0.84 * depth, z(d)), (under, low + 0.03 * depth * (1 - keel), z(d)), (0, low - belly, z(d))])


def snout(d, high, lip, w):
    tall = high - lip
    return np.array([(0, high, z(d)), (0.46 * w, high - 0.05 * tall, z(d)), (0.88 * w, high - 0.28 * tall, z(d)), (w, high - 0.62 * tall, z(d)),
                     (0.92 * w, lip, z(d)), (0.50 * w, lip + 0.10 * tall, z(d)), (0, lip + 0.16 * tall, z(d))])


# Rings behind the mouth, bone by bone. The texture of the fish lies in five strips; the ring where a new one begins is there twice.
EXTRA = {0: (0.42, 0.62, 0.78, 0.98, 1.22), 13: (13.95, 14.40)}
STRIPS = (0, 3, 6, 9, 12)       # the bones they begin with
STRIP_TOP = (2, 98, 208, 314, 412)


def rings():
    """All rings, the first and last one of each bone, and the first ring of each strip."""
    result, stretches, cuts = [snout(*ring) for ring in SNOUT], {}, [0]
    ends = (*JOINTS, None)
    for i, name in enumerate(CHAIN):
        first = len(result) - 1
        if i == 0:
            first = 0
        elif i in STRIPS:
            first = len(result)
            cuts.append(first)
            result.append(section(JOINTS[i - 1]))
        for d in (*EXTRA.get(i, ()), *(() if ends[i] is None else (ends[i],))):
            result.append(section(d))
        stretches[name] = (first, len(result) - 1)
    return result, stretches, [*cuts, len(result)]


EYE = dict(d=0.232, y=0.418, radius=0.038)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2
GILL = (1.20, 0.335)

# The parts beside the last strip: their top left corners.
LAYOUT = {"jaw": (300, 416), "eye": (390, 416), "palate": (420, 416), "floor": (420, 440), "flap": (300, 446), "stalk": (346, 446), "spike": (360, 446)}
GUM = (48, 20)      # the inside of a jaw: from the tip to the throat, from the middle to the lip
FLAP_DENSITY = 200
FLAP_HALF, FLAP_LONG, FLAP_FOOT = 0.092, 0.230, 0.060     # half breadth and length of the leaf, and of the stalk below it
FLAP_ROOT, STALK = np.array([0.019, 0.404, z(0.050)]), np.array([0.034, 0.076, -0.046])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def add_spike(mesh, base, way, radius, uv, side=1):
    """A thin pointed barbel of three faces."""
    base, way = np.array(base, float), np.array(way, float)
    across = unit(np.cross(way, (0.3, 1, 0.2)))
    other = unit(np.cross(way, across))
    foot = [base + radius * (np.cos(a) * across + np.sin(a) * other) for a in np.radians((90, 210, 330))]
    flip, (u, v) = np.array([side, 1, 1]), uv
    for a, b in ((0, 1), (1, 2), (2, 0)):
        mesh.add([p * flip for p in (foot[a], foot[b], base + way)], [(u + 1, v + 11), (u + 5, v + 11), (u + 3, v + 1)], inside=(base + way * 0.3) * flip, island="spike", mirrored=True)


def flap_point(across, along):
    """A place on the leaf of the right front nostril: `across` in -1..1, `along` 0 at the end of the stalk, 1 at the
    tip. The leaf is a shallow scoop that opens forwards and leans outwards at its tip."""
    way, broad = unit((0.42, 0.86, -0.26)), unit((0.62, -0.10, 0.78))
    face = unit(np.cross(broad, way))
    face = face if face[2] < 0 else -face
    return FLAP_ROOT + STALK + way * along * FLAP_LONG + broad * across * FLAP_HALF + face * (0.030 * abs(across) - 0.050 * max(along, 0) ** 2)


def flap_uv(across, along):
    x, y = LAYOUT["flap"]
    return (x + 1 + (across + 1) * FLAP_HALF * FLAP_DENSITY, y + 1 + (1 - along) * FLAP_LONG * FLAP_DENSITY)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.36, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, round(float((top(d) + bot(d)) / 2), 4), round(z(d), 4)))
        parent = name
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", (0, 0.322, z(0.45)))

    every, stretches, cuts = rings()
    loft = Loft(every, DENSITY, anchor=WIDEST)
    for y, first, last in zip(STRIP_TOP, cuts, cuts[1:]):
        low = np.concatenate(loft.flat[first:last]).min(axis=0)
        loft.flat[first:last] = [flat + np.array([2, y]) - low for flat in loft.flat[first:last]]

    def gum(part, d, share):
        """The inside of the mouth at a distance from the tip, and a share of the way from its middle to the lip."""
        x, y = LAYOUT[part]
        return (x + 1.5 + np.clip(d / 0.50, 0, 1) * (GUM[0] - 3), y + 1.5 + share * (GUM[1] - 3))

    owner = {i: name for name, (first, last) in stretches.items() for i in range(first, last)}
    for i, k, side, points, flat, attrs in loft.quads():
        if i not in owner:              # between two strips
            continue
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            share = {4: 1.0, 5: 0.5, 6: 0.0}
            at = [p[2] + LENGTH / 2 if i < MOUTH - 1 else (0.34 if n in (0, 3) else 0.50) for n, p in enumerate(points)]
            body.add(points, [gum("palate", d, share[j]) for d, j in zip(at, (k, k, k + 1, k + 1))], outward=(0, -1, -0.3), island="mouth", mirrored=True)
        else:
            inside = (0, float(np.mean([ring[WIDEST, 1] for ring in every[i:i + 2]])), float(np.mean([p[2] for p in points])))
            model.mesh(owner[i]).add(points, flat, inside=inside, island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the snout, and the single pointed tip it carries.
    tip = every[0]
    for side in (1, -1):
        for ring in ((0, 1, 5, 6), (1, 2, 3, 4), (1, 4, 5)):
            body.add([tip[j] * (side, 1, 1) for j in ring], [(loft.flat[0][2][0] + 4, loft.flat[0][min(j, LIP - 1)][1]) for j in ring], outward=(0, 0, -1), island="skin", mirrored=True)
    add_spike(body, (0, 0.402, z(0.036)), (0, 0.020, -0.036), 0.014, LAYOUT["spike"])

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the outside of a bend.
    # It shows the skin behind the joint once more, with fewer points.
    for name, joint in zip(CHAIN[1:], JOINTS):
        first = stretches[name][0]
        ring, reach = every[first], 0.035 + 0.62 * float(half_width(joint))
        centre = np.array([0, ring[WIDEST, 1], ring[0, 2]])
        inner = (ring - centre) * (0.80, 0.97, 1) + centre - (0, 0, reach)
        for a, b in ((0, 1), (1, 3), (3, 5), (5, 6)):
            uvs = [loft.flat[first][a] + (reach * DENSITY, 0), loft.flat[first][a], loft.flat[first][b], loft.flat[first][b] + (reach * DENSITY, 0)]
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])], uvs, inside=centre, island="skin", mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open.
    chin = Loft([[(0, lip - 0.012, z(d)), (w, lip, z(d)), (0.86 * w, chin + 0.36 * (lip - chin), z(d)), (0, chin, z(d))] for d, w, lip, chin in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, [gum("floor", p[2] + LENGTH / 2, share) for p, share in zip(points, (0, 0, 1, 1))], outward=(0, 1, 0), island="mouth", mirrored=True)
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in range(4)], [chin.flat[0][max(j, 1)] + chin_corner + (2, 0) for j in range(4)], outward=(0, 0, -1), island="jaw", mirrored=True)
        add_spike(jaw, (0.012, 0.346, z(0.045)), (0.038, -0.030, -0.058), 0.009, LAYOUT["spike"], side)
    add_spike(jaw, (0, 0.340, z(0.045)), (0, -0.056, -0.058), 0.009, LAYOUT["spike"])

    # The front nostrils: a tube on each side of the snout that opens into a leaf.
    sx, sy = LAYOUT["stalk"]
    across = unit(np.cross(STALK, (0, 0, 1)))
    other = unit(np.cross(STALK, across))
    spokes = [np.cos(a) * across + np.sin(a) * other for a in np.radians((90, 210, 330))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a, b in ((0, 1), (1, 2), (2, 0)):
            body.add([p * flip for p in (FLAP_ROOT + 0.021 * spokes[a], FLAP_ROOT + 0.021 * spokes[b], FLAP_ROOT + 1.12 * STALK + 0.017 * spokes[b], FLAP_ROOT + 1.12 * STALK + 0.017 * spokes[a])],
                     [(sx + 1, sy + 13), (sx + 9, sy + 13), (sx + 9, sy + 1), (sx + 1, sy + 1)], inside=(FLAP_ROOT + STALK / 2) * flip, island="stalk", mirrored=True)
        for low, high in ((0.0, 0.52), (0.52, 1.0)):
            for a, b in ((-1, 0), (0, 1)):
                corners = [(a, low), (b, low), (b, high), (a, high)]
                body.add([flap_point(*c) * flip for c in corners], [flap_uv(*c) for c in corners], outward=(0, 0, -1), island="flap", attrs=corners, mirrored=side < 0)

    # Eyes: a low eight-sided dome on the side of the snout, looking where that face looks.
    centre, normal, _, _ = frame_of([every[a][b] for a, b in ((1, 2), (3, 2), (3, 3), (1, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] + 0.006 - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.010) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.013) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    model.add_far(loft, np.zeros(2), stretches, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.014)[:2] for a in np.radians([45, 135, 225, 315])],
                  without=("jaw",), tolerance=0.0023)
    # From afar each nostril is a single leaf, down to the snout.
    for side in (1, -1):
        corners = [(-1, -0.42), (1, -0.42), (1, 1), (-1, 1)]
        uvs = [flap_uv(a, max(b, -FLAP_FOOT / FLAP_LONG)) for a, b in corners]
        model.far["body"].add([flap_point(*c) * (side, 1, 1) for c in corners], uvs, outward=(0, 0, -1), island="flap", mirrored=True)
    return model


# ---------------------------------------------------------------------------------------------
# Texture.

# What both adults share.
ADULT = dict(
    wart=(255, 238, 178), lip=(120, 78, 60), crease=(112, 72, 74), socket=(170, 112, 30), jaw_lip=(140, 92, 58), stripe=None,
    iris=((255, 226, 88), (254, 218, 52), (240, 190, 34)), iris_inner=(206, 142, 22), iris_rim=(146, 100, 30), iris_ring=None,
    palate=(214, 194, 206), flesh=((178, 140, 168), (214, 190, 218), (222, 204, 226)), gullet=(92, 40, 52),
    stalk=((244, 214, 92), (248, 204, 44)), barbel=((224, 220, 112), (248, 204, 44)),
    leaf=((248, 204, 44), (255, 224, 92), (248, 232, 136), (236, 234, 170), (228, 232, 184)), vein=(196, 178, 84), leaf_edge=(255, 250, 200))
MALE = dict(
    ADULT, back=(32, 72, 214), flank=(48, 116, 252), low=(78, 158, 255), belly=(140, 204, 255), wrinkle=(16, 38, 140), sheen=(112, 172, 255),
    rear_back=(100, 92, 134), rear=(74, 94, 226), rear_low=(92, 124, 236),
    cheek=(162, 138, 230), throat=(196, 192, 244), snout=(248, 204, 44), brow=(246, 168, 38), corner=(250, 212, 62),
    fin=(250, 206, 40), fin_foot=(214, 158, 26), fin_rear=(222, 188, 44), seam=(124, 104, 88), gill=(255, 214, 96), pore=(22, 34, 100))
FEMALE = dict(
    ADULT, stalk=((244, 214, 92), (250, 200, 40)), barbel=((224, 220, 112), (250, 200, 40)),
    leaf=((250, 200, 40), *ADULT["leaf"][1:]),
    back=(228, 180, 30), flank=(252, 212, 46), low=(255, 224, 70), belly=(255, 236, 124), wrinkle=(168, 120, 14), sheen=(255, 226, 108),
    rear_back=(196, 156, 34), rear=(206, 188, 84), rear_low=(158, 172, 162),
    cheek=(236, 200, 112), throat=(226, 206, 184), snout=(250, 200, 40), brow=(246, 172, 34), corner=(252, 210, 60),
    fin=(252, 208, 46), fin_foot=(220, 160, 24), fin_rear=(232, 190, 48), seam=(206, 146, 22), gill=(255, 214, 92), pore=(120, 84, 16))
# Black velvet is painted as a dark brownish blue with a sheen: with less light on it in the game, true black would hide the
# form of the ribbon. Only the marks are bright: dorsal fin, stripe on the lower jaw, gill opening and tips of the barbels.
YOUNG = dict(
    back=(38, 35, 48), flank=(56, 50, 68), low=(44, 39, 52), belly=(34, 30, 40), wrinkle=(25, 21, 30), sheen=(124, 116, 154),
    rear_back=(38, 35, 48), rear=(54, 49, 66), rear_low=(38, 34, 46),
    cheek=(54, 46, 58), throat=(38, 32, 42), snout=(48, 43, 57), brow=(38, 34, 46), corner=(46, 38, 46),
    fin=(255, 236, 58), fin_foot=(236, 196, 28), fin_rear=(255, 230, 52), seam=(104, 86, 28), gill=(255, 242, 176), pore=(84, 78, 100),
    wart=(168, 168, 196), lip=(30, 25, 34), crease=(24, 19, 26), socket=(26, 23, 32), jaw_lip=(34, 28, 36), stripe=(255, 242, 88),
    iris=((62, 48, 44), (52, 42, 46), (44, 38, 50)), iris_inner=(40, 34, 46), iris_rim=(34, 30, 40), iris_ring=(158, 146, 112),
    palate=(74, 48, 54), flesh=((66, 42, 45), (80, 52, 55), (66, 45, 49)), gullet=(40, 20, 26),
    stalk=((112, 104, 58), (52, 46, 52)), barbel=((255, 236, 60), (58, 50, 46)),
    leaf=((52, 46, 50), (84, 76, 54), (150, 140, 84), (184, 174, 108), (198, 188, 122)), vein=(86, 78, 52), leaf_edge=(226, 216, 140))
EDGE, ANAL = (246, 246, 236), (34, 32, 48)


def wrinkles(d, v):
    """Fine dark lines along the body, -1..1. They waver, run together and end, as folds of soft skin do."""
    bend = 0.030 * (noise(d * 2.2, v * 6, 11) - 0.5) + 0.012 * (noise(d * 7, v * 9, 12) - 0.5)
    row = (v + bend) / 0.0290
    line = np.abs((row % 1.0) - 0.5) * 2
    broken = noise(d * 3.0, np.floor(row) * 3.7, 13)
    return step(0.42, 0.0, line) * step(0.18, 0.45, broken)


def jaw_stripe(d, y):
    """The yellow stripe of the young along the lower jaw, 0..1. It is drawn from the side, so that it runs on from the jaw to the
    corner of the mouth, and it grows broader towards the back."""
    lip, chin = (np.interp(d, *np.array(JAW).T[[0, i]]) for i in (2, 3))
    middle, reach = lip - 0.40 * (lip - chin), np.interp(d, [0.12, 0.22, 0.42, 0.50], [0.003, 0.0085, 0.0125, 0.0105])
    return step(reach + 0.0025, reach - 0.0025, np.abs(y - middle)) * step(0.115, 0.135, d) * step(0.515, 0.490, d)


def paint_skin(attrs, c):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    shape = (*d.shape, 3)
    high, low = np.interp(d, *np.array(SNOUT).T[:2]), bot(d)
    high = np.where(ring < MOUTH, high, top(d))
    share = np.clip((high - y) / np.maximum(high - low, 1e-3), 0, 1)       # 0 at the back, 1 at the belly
    cloud = noise(d * 2.4, share * 3, 3) - 0.5

    # The flank: deep on the back, brightest just above the middle, paler below; it loses its brightness towards the tail.
    rear = step(5.5, 11.5, d)[..., None]
    stops = [0.0, 0.16, 0.42, 0.70, 0.90, 1.0]
    front = ramp(share, stops, [c["back"], c["back"], c["flank"], c["flank"], c["low"], c["belly"]])
    hind = ramp(share, stops, [c["rear_back"], c["rear_back"], c["rear"], c["rear"], c["rear_low"], c["rear_low"]])
    colour = front * (1 - rear) + hind * rear
    colour = mix(colour, c["sheen"], 0.30 * np.exp(-((share - 0.36) / 0.11) ** 2) * (1 - 0.5 * rear[..., 0]))
    colour *= (1 + 0.12 * cloud + 0.035 * (noise(d * 40, y * 40, 5) - 0.5))[..., None]
    # Folds of the skin: strongest on the throat, which swells with every breath, hardly any on the tail.
    # They follow the girth and not the height, or they would close into rings below the throat.
    line = wrinkles(d, np.interp(k, [1, 2, 3, 4, 5, 6], [0.0, 0.08, 0.20, 0.30, 0.39, 0.43])) * (k > 1.05) * step(0.40, 0.62, d)
    colour = mix(colour, c["wrinkle"], line * np.interp(d, [0.5, 0.8, 1.3, 2.2, 5.0, 9.0], [0.25, 0.62, 0.60, 0.46, 0.30, 0.14]))

    # The head: yellow snout, violet cheek, pale throat.
    head = step(0.86, 0.44, d + 0.22 * (0.42 - y) + 0.10 * (noise(d * 9, y * 12, 8) - 0.5))
    colour = mix(colour, c["cheek"], 0.88 * head * step(0.10, 0.45, share + 0.4 * step(0.6, 0.4, d)))
    colour = mix(colour, c["throat"], 0.70 * step(0.98, 0.50, d) * step(0.62, 0.92, share))
    yellow = step(0.40, 0.25, d + 0.45 * (0.44 - y) + 0.04 * (noise(d * 14, y * 14, 9) - 0.5))
    snouty = mix(np.broadcast_to(np.array(c["snout"], float), shape), c["brow"], 0.75 * step(0.07, 0.16, d) * step(0.385, 0.43, y))
    snouty *= np.interp(share, [0.0, 0.25, 0.6, 1.0], [0.97, 1.03, 1.0, 0.95])[..., None]
    colour = mix(colour, snouty, yellow)
    # the yellow corner of the mouth
    colour = mix(colour, c["corner"], 0.85 * step(1.0, 0.45, np.hypot((d - 0.43) / 0.080, (y - 0.334) / 0.034)))
    # the edge of the lip, dark where the mouth closes, with the small warts that sit on it
    lip = np.interp(d, *np.array(SNOUT).T[[0, 2]])
    ahead = ring < MOUTH
    colour = mix(colour, c["wart"], 0.55 * (np.abs(y - lip - 0.0145) < 0.0045) * ((d * DENSITY / 4) % 1 < 0.5) * ahead * (d > 0.05))
    colour = mix(colour, c["lip"], 0.65 * (y < lip + 0.007) * ahead)
    crease = paintkit.polyline_distance(d, y, [(0.33, 0.349), (0.40, 0.336), (0.455, 0.322)])[0]
    colour = mix(colour, c["crease"], 0.70 * step(0.0085, 0.004, crease) * (ring >= MOUTH - 1))
    if c["stripe"]:
        colour = mix(colour, c["stripe"], jaw_stripe(d, y) * (ring >= MOUTH) * step(0.480, 0.455, d))     # just behind the corner, or it forks when the mouth opens
    # pores behind the eye, in a row
    for i in range(6):
        colour = mix(colour, c["pore"], 0.34 * (np.maximum(np.abs(d - 0.66 - 0.060 * i), np.abs(y - 0.462 - 0.004 * i)) < 0.0062))
    # the hollow round the eye
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = mix(colour, c["socket"], 0.55 * step(1.42, 1.12, socket) * ahead)

    # The gill opening: a small slit below a golden lobe that points back and down. No dark hole in it, which would look like an eye.
    along, across = (d - GILL[0]) * 0.94 - (y - GILL[1]) * 0.34, (y - GILL[1]) * 0.94 + (d - GILL[0]) * 0.34
    lobe = np.hypot(along / 0.050, across / np.interp(along, [-0.05, 0.05], [0.014, 0.034]))
    shade = np.hypot((along - 0.020) / 0.052, (across + 0.004) / 0.040)
    colour = mix(colour, c["wrinkle"], 0.75 * step(1.12, 0.92, shade))
    gold = ramp(along, [-0.05, 0.0, 0.05], [c["fin_foot"], c["gill"], c["gill"]])
    colour = mix(colour, gold, step(1.12, 0.92, lobe))

    # The dorsal fin: k runs from its edge (0) to its foot (1).
    back = fin_height("dorsal", d)
    up = np.clip(1 - k, 0, 1)
    fin = ramp(up, [0.0, 0.22, 0.60, 1.0], [c["fin_foot"], c["fin"], c["fin"], c["fin_rear"]])
    fin = mix(fin, c["fin_rear"], 0.7 * rear[..., 0])
    rays = np.abs(((d + 0.10 * up) / 0.050) % 1.0 - 0.5) * 2
    fin = mix(fin, c["fin_foot"], 0.24 * step(0.45, 0.0, rays) * step(1.0, 0.6, up))
    colour = np.where(((k < 1) & (d > FIN["dorsal"][0][0] - 0.02))[..., None], fin, colour)
    if c["stripe"]:
        # On the black young the fin darkens at its very foot, or yellow texels of the far side shine along the back.
        colour = mix(colour, c["seam"], step(0.90, 0.97, k) * (k < 1) * (back > 0.02))
        # Seen from above it begins in a point; a blunt yellow end would stand out against the black.
        colour = mix(colour, c["back"], step(-0.06, 0.06, k - (d - FIN["dorsal"][0][0]) / 0.24) * (k < 1) * (d < 0.90))
    # between fin and back a brownish seam, or single yellow texels would shine there
    colour = mix(colour, c["seam"], step(1.34, 1.12, k) * (k >= 1) * step(0.70, 1.1, d))
    colour = mix(colour, EDGE, 0.96 * (up * back > back - np.minimum(0.029, 0.30 * back)) * (k < 1) * step(0.70, 0.90, d))

    # The anal fin: dark, with a pale edge. k runs from its foot (5) to its edge (6).
    under = fin_height("anal", d)
    down = np.clip(k - 5, 0, 1)
    dark = np.broadcast_to(np.array(ANAL, float), shape) * (1 + 0.20 * step(0.45, 0.0, rays))[..., None]
    grown = step(0.004, 0.030, under)
    colour = np.where(((k > 5) & (under > 0.002))[..., None], mix(colour, dark, grown), colour)
    colour = mix(colour, ANAL, 0.45 * step(4.75, 5.0, k) * (k <= 5) * grown)
    return mix(colour, EDGE, 0.92 * (down * under > under - np.minimum(0.022, 0.30 * under)) * (k > 5) * grown)


def paint_jaw(attrs, c):
    """Yellow, violet towards the cheek, a light lip and faint folds along it; on the young dark, with a yellow stripe."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0], [c["corner"], c["snout"], c["snout"], c["brow"]])
    colour = mix(colour, c["throat"], 0.80 * step(0.26, 0.46, d + 0.05 * (k - 1.5)) * step(1.15, 1.7, k))
    colour = mix(colour, c["brow"], 0.35 * step(0.35, 0.0, np.abs(((k * 3.1) % 1.0) - 0.5) * 2) * (k > 1.3))
    colour = mix(colour, c["cheek"], 0.45 * step(0.40, 0.52, d) * (k > 1.5))
    colour = mix(colour, c["jaw_lip"], 0.55 * (k < 1.16))
    return mix(colour, c["stripe"], jaw_stripe(d, y)) if c["stripe"] else colour


def paint_eye(attrs, c):
    """A bright yellow iris round a black pupil, with one highlight. The young have a dark iris in a thin pale ring."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], c["iris"])
    colour = np.where((radius < 0.56)[..., None], c["iris_inner"], colour)
    colour = np.where((np.hypot(a / 0.40, b / 0.47) < 1)[..., None], (10, 10, 16), colour)
    colour = np.where((radius > 0.88)[..., None], c["iris_rim"], colour)
    if c["iris_ring"]:
        colour = np.where((np.abs(radius - 0.80) < 0.075)[..., None], c["iris_ring"], colour)
    return np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.12)[..., None], (244, 248, 252), colour), radius <= 1.03


def leaf(across, along):
    """The outline of the leaf: how far inside it a place lies. Widest above the middle, with a few small points at its end."""
    breadth = np.interp(along, [-0.30, 0.0, 0.06, 0.25, 0.50, 0.72, 0.88, 1.0], [0.18, 0.22, 0.34, 0.80, 0.97, 0.90, 0.62, 0.10])
    notch = 0.10 * step(0.5, 0.72, along) * np.abs(((across * 2.6 + 0.4) % 1.0) - 0.5) * 2
    return breadth * (1 - notch) - np.abs(across)


def paint(model, c):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs, c)[mask]
        alpha |= mask
    # the inside of the mouth: pale violet flesh, yellow along the front, dark in the throat
    for name, lip in (("palate", c["palate"]), ("floor", c["corner"])):
        px, py = LAYOUT[name]
        vs, us = np.mgrid[0:GUM[1], 0:GUM[0]]
        us, vs = us / (GUM[0] - 1), vs / (GUM[1] - 1)
        flesh = ramp(vs, [0.0, 0.35, 0.75, 1.0], [*c["flesh"], lip])
        flesh = mix(flesh, c["snout"], 0.55 * step(0.22, 0.02, us))
        flesh = mix(flesh, c["gullet"], 0.92 * step(0.66, 0.96, us) * step(1.1, 0.4, vs))
        colour[py:py + GUM[1], px:px + GUM[0]], alpha[py:py + GUM[1], px:px + GUM[0]] = flesh, True
    px, py = LAYOUT["stalk"]
    colour[py:py + 14, px:px + 10] = ramp(np.linspace(0, 1, 14), [0, 1], c["stalk"])[:, None]
    alpha[py:py + 14, px:px + 10] = True
    px, py = LAYOUT["spike"]
    colour[py:py + 12, px:px + 6] = ramp(np.linspace(0, 1, 12), [0, 1], c["barbel"])[:, None]
    alpha[py:py + 12, px:px + 6] = True
    colour, alpha = paintkit.bleed(colour, alpha, 1)

    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs, c)
    colour[mask], alpha[mask] = eye[mask], round_[mask]

    # The leaf, painted with the foot that only the simple version shows: clear skin with veins that spread from a yellow stalk.
    px, py = LAYOUT["flap"]
    wide, tall = int(2 * FLAP_HALF * FLAP_DENSITY) + 2, int((FLAP_LONG + FLAP_FOOT) * FLAP_DENSITY) + 1
    vs, us = np.mgrid[0:tall, 0:wide] + 0.5
    across, along = (us - 1) / (FLAP_HALF * FLAP_DENSITY) - 1, 1 - (vs - 1) / (FLAP_LONG * FLAP_DENSITY)
    room = leaf(across, along)
    skin = ramp(along, [-0.1, 0.12, 0.40, 0.75, 1.0], c["leaf"])
    vein = np.abs(((across / np.maximum(0.25 + along, 0.1)) * 3.2) % 1.0 - 0.5) * 2
    skin = mix(skin, c["vein"], 0.42 * step(0.34, 0.0, vein) * step(0.10, 0.35, along))
    skin = mix(skin, c["leaf_edge"], 0.75 * (room < 0.10) * (along > 0.08))
    colour[py:py + tall, px:px + wide], alpha[py:py + tall, px:px + wide] = skin, room > 0
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Every link gets a heading in space; the turns of the bones follow from it. `Rx`, `Ry` and `Rz` are the
# matrices the game builds, whose file values for X and Y have the opposite sign.

NODES = np.array([0.0, *JOINTS, LENGTH])
PIVOTS = np.array([(0, float(top(d) + bot(d)) / 2, z(d)) for d in (NECK, *JOINTS, LENGTH)])


def turned(pitch=0.0, yaw=0.0, lean=0.0):
    """A heading in degrees: nose up, then turned about the vertical, then leant to the side."""
    a, b, c = np.radians((pitch, yaw, lean))
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def bone_values(headings):
    """What the file says for each bone so that the links point along these headings."""
    values, before = [], np.eye(3)
    for heading in headings:
        q = before.T @ heading
        values.append((-np.degrees(np.arctan2(q[2, 1], q[2, 2])), np.degrees(np.arcsin(np.clip(q[2, 0], -1, 1))), np.degrees(np.arctan2(q[1, 0], q[0, 0]))))
        before = heading
    return values


def places(headings):
    """Where the pivots lie, seen from the first one."""
    spots = [np.zeros(3)]
    for i, heading in enumerate(headings):
        spots.append(spots[-1] + heading @ (PIVOTS[i + 1] - PIVOTS[i]))
    return np.array(spots)


def follow(clip, headings, position=None):
    """`headings(phase)` gives the heading of each link, `position(phase)` that of the root."""
    for i, name in enumerate(CHAIN):
        clip.rotate(name, lambda phase, i=i: bone_values(headings(phase))[i])
    if position is not None:
        clip.track("root", "position", position)
    return clip


def ribbon(head, tail, length, cycles=1, heave=0.0, bend=1.0):
    """Headings of a wave running down the body. `head` and `tail` are its steepest slope there in degrees, `length` the
    wave's length as a share of the fish. `heave` lets the ribbon rise and sink a little as well."""
    middles = np.array([0.055, *((NODES[1:-1] + NODES[2:]) / 2 / LENGTH)])

    def at(phase):
        angle = 2 * np.pi * (cycles * phase - middles / length)
        slope = (head + (tail - head) * middles ** bend) * np.cos(angle)
        rise = heave * np.clip(middles / 0.4, 0.15, 1) * np.cos(angle * 1.0 + 1.1 - 2 * np.pi * middles * 0.35)
        return [turned(p, y, 0) for p, y in zip(rise, slope)]
    return at


# In the burrow: how steep each link stands. Four links stand out of the sand, the hidden part is laid in a bend.
OUT = 4.35      # so much of the fish, from the snout, is above the sand
STAND = (13, 36, 56, 68, 80, 98, 118, 132, 118, 96, 72, 52, 52, 68)
HIDDEN = (88, 90, 94, 104, 124, 148, 160, 140, 112, 84, 56, 32, 26, 46)
HIDDEN_PLACE = (0.0, -2.05, 1.30)      # of the neck


def standing(phase):
    """The part above the sand sways to the sides and back; the link that leaves the sand and all below keep still."""
    result = []
    for i, pitch in enumerate(STAND):
        free = (1.0, 0.86, 0.48)[i] if i < 3 else 0.0
        side = animkit.sine(phase, 1, 28 * (2 - i))
        back = animkit.sine(phase, 2, 60 + 28 * (2 - i))
        if i == 0:      # the head stays nearly level and looks to where it sways
            result.append(turned(pitch + 3.0 * back, 9 * animkit.sine(phase, 1, 85), 7 * side))
        else:
            result.append(turned(pitch + 5.0 * free * back, 0, 20 * free * side))
    return result


def standing_place(phase):
    """The root moves so that the place where the body leaves the sand stays at the origin."""
    headings = standing(phase)
    link = int(np.searchsorted(NODES, OUT) - 1)
    share = (OUT - NODES[link]) / (NODES[link + 1] - NODES[link])
    spots = places(headings)
    spot = PIVOTS[0] + spots[link] * (1 - share) + spots[link + 1] * share
    return spot[0], -spot[1], -spot[2]      # the file's X has the opposite sign


def lowest(headings):
    """How far a fish lying on its side reaches below its neck: the root rises by that, so that it writhes on the
    ground and not in it."""
    roll, spots, low = turned(0, 0, 90), places(headings), []
    for i, heading in enumerate(headings):
        turn = roll @ heading
        for share in (0.0, 0.5, 1.0):
            d = float(np.interp(share, [0, 1], [(NECK, *NODES[1:])[i], NODES[i + 1]]))
            spot = roll @ (spots[i] * (1 - share) + spots[i + 1] * share)
            low.append(spot[1] - np.hypot(turn[1, 0] * half_width(d), turn[1, 1] * ((top(d) - bot(d)) / 2 + fin_height("dorsal", d))))
        if i == 0:
            low += [(turn @ (0, 0, d - NECK))[1] - np.hypot(turn[1, 0] * w, turn[1, 1] * 0.30) for d, w in ((0.0, 0.10), (0.42, 0.09), (0.95, 0.14))]
    return min(low)


def animations():
    clips = {}
    # Hovering: a slow, lazy ribbon, and the mouth that this fish never quite closes, opening and closing as it breathes.
    idle = follow(animkit.Clip(3.0, 36), ribbon(5, 27, 0.60, heave=4))
    idle.rotate("jaw", lambda phase: (14 - 6 * np.cos(2 * np.pi * phase), 0, 0))
    clips["idle"] = idle

    # Cruising, half a length a second: nearly two waves on the body, one beat a second.
    swim = follow(animkit.Clip(1.0, 32), ribbon(12, 42, 0.56, heave=5, bend=0.7))
    swim.hold("jaw", "rotation", (9, 0, 0))
    clips["swim"] = swim

    # Fleeing: two and a half beats a second.
    dart = follow(animkit.Clip(0.4, 24), ribbon(12, 45, 0.62, bend=0.6))
    dart.hold("jaw", "rotation", (3, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its side: it writhes in curves that lie on the ground.
    flop = animkit.Clip(1.2, 48)
    waves = ribbon(22, 44, 0.66, cycles=2, bend=0.7)

    def writhe(phase):
        # lying on its side, a bend in the fish's own up and down is one along the ground
        curl = [29 * np.sin(2 * np.pi * (0.9 * i / len(CHAIN) - phase)) for i in range(len(CHAIN))]
        return [turned(c, 0, 0) @ turned(0, 0.42 * np.degrees(np.arcsin(-h[2, 0])) * (1 if i < 3 else 0.7), 0) for i, (h, c) in enumerate(zip(waves(phase), curl))]
    follow(flop, writhe)
    flop.hold("root", "rotation", (0, 0, 90))
    # the root turns about its own pivot, the neck lies PIVOTS[0] - (0, 0.36, 0) from it
    flop.track("root", "position", lambda phase: (0, 0.02 - lowest(writhe(phase)) - 0.36, 0))
    flop.rotate("jaw", lambda phase: (16 + 10 * animkit.sine(phase, 2, 40), 0, 0))
    clips["flop"] = flop

    # At home: the front stands out of the sand and sways, with the mouth half open.
    burrow = follow(animkit.Clip(6.0, 60), standing, standing_place)
    burrow.rotate("jaw", lambda phase: (25 - 9 * np.cos(2 * np.pi * 2 * phase), 0, 0))
    clips["burrow"] = burrow

    # Gone: the whole fish below the sand. The pose is chosen so that the way there runs through the hole.
    hide = animkit.Clip(2.0, 2)
    follow(hide, lambda phase: [turned(pitch) for pitch in HIDDEN],
           lambda phase: tuple(np.array(HIDDEN_PLACE) - PIVOTS[0]))
    hide.hold("jaw", "rotation", (2, 0, 0))
    clips["hide"] = hide
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 2.5, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for suffix, colours in (("", FEMALE), ("_male", MALE), ("_young", YOUNG)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, colours)))
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            spots = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, spots.min(axis=0), spots.max(axis=0))
    check_layout(fish)
