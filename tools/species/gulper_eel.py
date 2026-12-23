"""Gulper eel or pelican eel (Eurypharynx pelecanoides): model, texture and animations.

    python tools/species/gulper_eel.py            writes the three asset files
    python tools/species/gulper_eel.py --layout   writes a texture that shows the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the snout to the tip of the
tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin, with the belly at
0.2. Proportions are measured along the curved body of a complete specimen in a photograph: jaws 21 % of the
length, end of the trunk at a third, tail 2.8 % deep at 38 % of the length, 1.4 % at 70 %, 0.5 % at 85 %. The
photographs show dead animals with the mouth agape; here it is shut, the throat laid in folds below the jaw.

The mouth. The skin between the two halves of the lower jaw opens into a bag many times the size of the head. Three
bones do that, all driven by the clip `gape`: `jaw` swings down; `throat`, the folded skin seen below the closed
jaw, shrinks into the joint; and `pouch`, the open bag, unfolds. At rest the bag lies pressed flat in the plane of the
mouth, inside the head. Its bone is tilted so that one of its axes stands on that plane, and hangs on the jaw, so a
mere stretch along this axis keeps its rim on the jaw however far the mouth is open.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, frame_of, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "gulper_eel"
WIDTH, HEIGHT = 512, 256
DENSITY = 96        # texels per unit
EYE_DENSITY = 150
LENGTH = 9.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

JOINT = (2.02, 0.335)       # the hinge of the jaws, far behind the skull
LIP_FRONT = 0.560           # height of the mouth at the snout
TILT = float(np.arctan2(LIP_FRONT - JOINT[1], JOINT[0]))

# Outline without the fins: height of back and belly, half width. Ahead of the hinge the lower edge is that of the closed throat.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.02, 0.632, 0.540, 0.040),
    (0.10, 0.690, 0.505, 0.078),
    (0.28, 0.742, 0.470, 0.108),
    (0.50, 0.752, 0.440, 0.112),
    (0.80, 0.744, 0.395, 0.124),
    (1.20, 0.758, 0.318, 0.156),
    (1.60, 0.794, 0.252, 0.194),
    (2.04, 0.838, 0.222, 0.228),
    (2.36, 0.858, 0.206, 0.242),
    (2.70, 0.856, 0.212, 0.232),
    (3.00, 0.840, 0.288, 0.196),
    (3.32, 0.818, 0.418, 0.158),
    (3.70, 0.796, 0.482, 0.136),
    (4.40, 0.766, 0.508, 0.114),
    (5.15, 0.732, 0.522, 0.094),
    (5.90, 0.698, 0.530, 0.074),
    (6.65, 0.666, 0.536, 0.056),
    (7.40, 0.636, 0.542, 0.040),
    (8.10, 0.612, 0.548, 0.027),
    (8.80, 0.596, 0.556, 0.017),
    (9.60, 0.580, 0.572, 0.003),
])
CHAIN = ("body", "rear", "rear_2", "rear_3", "tail", "tail_2", "tail_3", "tail_4", "tail_5", "tail_6", "caudal_fin")
JOINTS = (3.00, 3.60, 4.20, 4.85, 5.50, 6.15, 6.80, 7.45, 8.05, 8.60)
NECK = 2.10     # the head turns about this point

POINTS = 7      # of a half ring
WIDEST = 3      # the texture is anchored there
LIP = 4         # the lip on the rings of the head; the points after it are the palate
SNOUT = (0.02, 0.10, 0.28, 0.62, 1.05, 1.50, 1.88)      # rings of the head
MOUTH = len(SNOUT)                                      # ring at the hinge
EXTRA = {0: (2.04, 2.36, 2.70), 1: (3.32,), 10: (9.60,)}
SECOND_STRIP = 4        # the bone the second strip of the texture begins with

# Of the trunk: share of the half width, share of the depth. The thin tail does with fewer points.
TRUNK = np.array([(0, 0), (0.50, 0.045), (0.88, 0.25), (1, 0.55), (0.86, 0.82), (0.46, 0.965), (0, 1)])
SLIM = np.array([(0, 0), (0.80, 0.18), (0.80, 0.18), (1, 0.55), (0.62, 0.92), (0.62, 0.92), (0, 1)])
THREAD = np.array([(0, 0), (1, 0.5), (1, 0.5), (1, 0.5), (1, 0.5), (1, 0.5), (0, 1)])

# Height of the two unpaired fins: rows of short rays that are free of each other.
FIN = {"dorsal": ([1.96, 2.12, 2.45, 3.20, 5.00, 7.00, 8.40, 8.95], [0.0, 0.090, 0.150, 0.180, 0.170, 0.125, 0.070, 0.02]),
       "anal": ([3.34, 3.50, 3.90, 5.00, 7.00, 8.40, 8.95], [0.0, 0.070, 0.115, 0.125, 0.095, 0.055, 0.015])}
FIN_ROOT = 0.03     # so deep the sheet stands in the body
FIN_CUT = 4         # the link the second strip of a fin begins with

EYE = dict(d=0.150, y=0.652, radius=0.040)
EYE_RIM = 1.12
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2
GILL = (2.62, 0.330)

LAYOUT = {"front": (2, 2), "rear": (2, 98), "dorsal_1": (2, 136), "dorsal_2": (2, 160), "anal_2": (2, 183), "anal_1": (2, 201),
          "jaw": (2, 218), "throat": (2, 231), "pouch": (398, 136), "inside": (398, 196),
          "mouth": (206, 222), "eye": (262, 226), "glow": (262, 204), "pectoral": (290, 226)}
GUM = (48, 26)      # the palate: along, and from the middle to the lip
POUCH_DENSITY = 47
GLOW = (44, 14)
PADDLE = (18, 12)


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def lip_at(d):
    """Height of the closed mouth: a straight line from the snout to the hinge."""
    return LIP_FRONT + (JOINT[1] - LIP_FRONT) * np.asarray(d) / JOINT[0]


def fin_height(fin, d):
    return np.interp(d, *FIN[fin])


def section(d):
    """Half ring of trunk or tail."""
    w, high, low = float(half_width(d)), float(top(d)), float(bot(d))
    shape = TRUNK if d < 4.3 else SLIM if d < 7.3 else THREAD
    ring = np.array([(fx * w, high - fy * (high - low), z(d)) for fx, fy in shape])
    if abs(d - 2.04) < 1e-6:        # at the hinge: the end of the upper jaw stands out
        ring[2] = (0.80 * w, high - 0.30 * (high - low), z(d))
        ring[3] = (0.98 * w, JOINT[1] + 0.085, z(d))
        ring[4] = (1.02 * w, JOINT[1] - 0.005, z(d))
        ring[5] = (0.62 * w, low + 0.022, z(d))
    return ring


def snout(d):
    """Half ring of the head: a skull at the snout, behind it thin skin between the back and the long upper jaw. It is
    sunken there, and the jaw below it stands out as a ridge."""
    w, high, lip = float(half_width(d)), float(top(d)), float(lip_at(d))
    tall, back = high - lip, float(step(0.3, 1.2, d))
    arch = 0.16 * tall * float(step(0.02, 0.4, d))
    return np.array([(0, high, z(d)), ((0.56 - 0.10 * back) * w, high - 0.07 * tall, z(d)), ((0.94 - 0.24 * back) * w, high - (0.34 + 0.06 * back) * tall, z(d)),
                     (w, high - (0.66 + 0.10 * back) * tall, z(d)), (0.98 * w, lip, z(d)), (0.55 * w, lip + 0.7 * arch, z(d)), (0, lip + arch, z(d))])


def rings():
    """All rings, and the first and last one of each bone. The ring where the second strip begins is there twice."""
    result, stretches = [snout(d) for d in SNOUT], {}
    ends = (*JOINTS, None)
    for i, name in enumerate(CHAIN):
        first = 0 if i == 0 else len(result) - 1
        if i == SECOND_STRIP:
            first = len(result)
            result.append(section(JOINTS[i - 1]))
        for d in (*EXTRA.get(i, ()), *(() if ends[i] is None else (ends[i],))):
            result.append(section(d))
        stretches[name] = (first, len(result) - 1)
    return result, stretches


# The rods of the lower jaw: d, half width, how deep the rod is, depth of the folded throat below the lip.
JAW = [(0.050, 0.034, 0.020, 0.030), (0.30, 0.094, 0.030, 0.062), (0.75, 0.112, 0.036, 0.086), (1.20, 0.148, 0.042, 0.118), (1.62, 0.186, 0.050, 0.130), (2.06, 0.216, 0.060, 0.112)]

# The open bag in the frame of the lower jaw: how far along the jaw from the hinge, and how far below it, its keel runs from the
# tip of the jaw to the belly. Then the half width at three places between hinge and keel.
OPEN = 72.0     # degrees
KEEL = np.array([(1.965, 0.03), (1.66, 0.46), (1.18, 0.88), (0.62, 1.10), (0.06, 1.03), (-0.42, 0.78)])
SPREAD = np.array([(0.250, 0.186, 0.124, 0.040), (0.250, 0.300, 0.235, 0.0), (0.250, 0.375, 0.325, 0.0),
                   (0.250, 0.405, 0.360, 0.0), (0.250, 0.360, 0.310, 0.0), (0.235, 0.205, 0.130, 0.0)])
RADII = (0.0, 0.36, 0.72, 1.0)
WIDEN, UNFOLD, JAW_WIDEN = 1.9, 18.0, 1.16      # how much the bag and the jaw stretch in `gape`


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def add_bent(mesh, points, uvs, outward, attrs, **more):
    """Adds a quad that is not flat. The game cuts it between its first and third corner. Where the winding has to be
    turned the first corner stays the first, so that both sides of the animal, and skin and lining, bend along the same line."""
    if np.dot(newell(points), outward) < 0:
        points, uvs, attrs = ([corners[0], *corners[:0:-1]] for corners in (points, uvs, attrs))
    mesh.add(points, uvs, outward=outward, attrs=attrs, **more)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.52, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, round(float((top(d) + bot(d)) / 2), 4), round(z(d), 4)))
        parent = name
    body = model.mesh("body")
    hinge = (0, JOINT[1], z(JOINT[0]))
    jaw, throat, pouch = model.bone("jaw", "body", hinge), model.bone("throat", "jaw", hinge), model.bone("pouch", "jaw", hinge)

    every, stretches = rings()
    loft = Loft(every, DENSITY, anchor=WIDEST)
    # On the head the lip follows a row of texels, or it would be painted in steps; the rest goes on from there.
    level = loft.flat[0][LIP, 1]
    slides = [level - loft.flat[min(i, MOUTH)][LIP, 1] for i in range(len(every))]
    loft.flat = [flat + (0, slide) for flat, slide in zip(loft.flat, slides)]
    cut = stretches[CHAIN[SECOND_STRIP]][0]
    for name, part in (("front", slice(0, cut)), ("rear", slice(cut, None))):
        low = np.concatenate(loft.flat[part]).min(axis=0)
        loft.flat[part] = [flat + np.array(LAYOUT[name]) - low for flat in loft.flat[part]]

    def gum(d, share):
        x, y = LAYOUT["mouth"]
        return (x + 1.5 + np.clip(d / 2.04, 0, 1) * (GUM[0] - 3), y + 1.5 + share * (GUM[1] - 3))

    owner = {i: name for name, (first, last) in stretches.items() for i in range(first, last)}
    for i, k, side, points, flat, attrs in loft.quads():
        if i not in owner:              # between the two strips
            continue
        if i < MOUTH and k >= LIP:      # palate, and the back of the mouth
            share = {4: 1.0, 5: 0.5, 6: 0.0}
            body.add(points, [gum(p[2] + LENGTH / 2, share[j]) for p, j in zip(points, (k, k, k + 1, k + 1))], outward=(0, -1, -0.3), island="mouth", mirrored=True)
        else:
            inside = (0, float(np.mean([(ring[0, 1] + ring[-1, 1]) / 2 for ring in every[i:i + 2]])), float(np.mean([p[2] for p in points])))
            model.mesh(owner[i]).add(points, flat, inside=inside, island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the snout.
    tip = every[0]
    for side in (1, -1):
        for ring in ((0, 1, 5, 6), (1, 2, 3, 4), (1, 4, 5)):
            body.add([tip[j] * (side, 1, 1) for j in ring], [(loft.flat[0][2][0] + 3, loft.flat[0][min(j, LIP - 1)][1]) for j in ring], outward=(0, 0, -1), island="skin", mirrored=True)

    # The end of the upper jaw, a small knob that stands out behind the hinge.
    u, v = loft.flat[MOUTH][4]
    for side in (1, -1):
        root = [np.array(p) for p in ((0.215, 0.405, z(2.00)), (0.236, 0.310, z(1.98)), (0.190, 0.265, z(2.04)))]
        end = np.array((0.232, 0.292, z(2.20)))
        for a, b in ((0, 1), (1, 2), (2, 0)):
            body.add([p * (side, 1, 1) for p in (root[a], root[b], end)], [(u - 5, v - 5), (u - 5, v - 1), (u + 1, v - 3)],
                     inside=np.mean([*root, end], axis=0) * (side, 1, 1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the outside of a bend.
    # Its front edge lies on a circle round the joint, so that it stays under the skin on the inside of the bend. It shows the skin
    # behind the joint once more, on the thin tail with fewer points.
    for name, joint in zip(CHAIN[1:], JOINTS):
        first = stretches[name][0]
        ring, reach = every[first], 0.55 * float(half_width(joint)) + 0.012
        centre = np.array([0, ring[WIDEST, 1], ring[0, 2]])
        inner = (ring - centre) * (0.84, 0.95, 1) + centre - (0, 0, reach)
        for a, b in zip(range(6), range(1, 7)) if joint < 5 else ((0, 1), (1, 3), (3, 5), (5, 6)):
            uvs = [loft.flat[first][a] + (reach * DENSITY, 0), loft.flat[first][a], loft.flat[first][b], loft.flat[first][b] + (reach * DENSITY, 0)]
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])], uvs, inside=centre, island="skin", mirrored=True)

    # The lower jaw: two thin rods that meet at the tip. Each shows an outer and an inner face.
    rods, folds = [], []
    for d, w, rod, depth in JAW:
        lip = float(lip_at(d))
        rods.append([(w, lip + 0.012, z(d)), (0.95 * w, lip - rod, z(d)), (max(w - 0.050, 0.2 * w), lip - 0.6 * rod, z(d))])
        folds.append([(0.90 * w, lip - rod + 0.006, z(d)), (0.66 * w, lip - 0.72 * depth, z(d)), (0, lip - depth, z(d))])
    rods, folds = np.array(rods), np.array(folds)
    x, y = LAYOUT["jaw"]
    for i in range(len(JAW) - 1):
        us = [x + JAW[j][0] * DENSITY for j in (i, i + 1)]
        for side in (1, -1):
            for k in (0, 1):
                corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
                points = [rods[a, b] * (side, 1, 1) for a, b in corners]
                if k == 1:      # the inner face runs from the upper edge
                    points = [rods[a, 0 if b == 1 else 2] * (side, 1, 1) for a, b in corners]
                rows = [y + 1 + 5.5 * k, y + 5 + 5.5 * k]
                jaw.add(points, [(us[0], rows[0]), (us[1], rows[0]), (us[1], rows[1]), (us[0], rows[1])], outward=(side if k == 0 else -side, 0.0, 0), island="jaw",
                        attrs=[(JAW[a][0], b - k + 2 * k) for a, b in corners], mirrored=side < 0)
    jaw.add([rods[0, 0], rods[0, 0] * (-1, 1, 1), rods[0, 1] * (-1, 1, 1), rods[0, 1]], [(x + 6, y + 1), (x + 10, y + 1), (x + 10, y + 5), (x + 6, y + 5)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # The skin between the rods, folded.
    lay = Loft(folds, DENSITY, anchor=0)
    lay.flat = [flat - (0, flat[0, 1]) for flat in lay.flat]
    corner = np.array(LAYOUT["throat"]) - lay.bounds()[0]
    for i, k, side, points, flat, attrs in lay.quads():
        throat.add(points, [uv + corner for uv in flat], outward=(side * 0.5, -1, 0), island="throat", attrs=attrs, mirrored=side < 0)

    # The bag: a fan round the hinge on each side, once as the skin outside and once, a little smaller, as the dark lining.
    # It is written down pressed flat. The bone turns what is -Z here into the line of the mouth and -Y into what is below it.
    shape = np.zeros((len(KEEL), len(RADII), 3))
    for i, (s, t) in enumerate(KEEL):
        for j, r in enumerate(RADII):
            shape[i, j] = SPREAD[i, j], r * t, r * s
    for island, inner in (("pouch", False), ("inside", True)):
        cx, cy = LAYOUT[island]
        for i in range(len(KEEL) - 1):
            for j in range(len(RADII) - 1):
                corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                for side in (1, -1):
                    points, uvs, attrs = [], [], []
                    for a, b in corners:
                        wide, low, along = shape[a, b]
                        if inner:
                            wide, low = 0.90 * wide, low * (0.985 if b == len(RADII) - 1 else 1)
                        points.append((side * wide / (WIDEN * JAW_WIDEN), hinge[1] - low / UNFOLD, hinge[2] - along))
                        uvs.append((cx + 1.5 + (1.95 - along) * POUCH_DENSITY, cy + 1.5 + low * POUCH_DENSITY))
                        attrs.append((RADII[b], a / (len(KEEL) - 1), along, low))
                    add_bent(pouch, points, uvs, np.array((side, -0.2, 0)) * (-1 if inner else 1), attrs, island=island, mirrored=side < 0)

    # The front end of the bag, between the tips of the two rods.
    cx, cy = LAYOUT["inside"]
    front = [(SPREAD[0, -1], *KEEL[0]), (-SPREAD[0, -1], *KEEL[0]), (0, *KEEL[1])]
    pouch.add([(wide / (WIDEN * JAW_WIDEN), hinge[1] - low / UNFOLD, hinge[2] - along) for wide, along, low in front],
              [(cx + 26 + 6 * k, cy + 10 + 5 * (k % 2)) for k in range(3)], outward=(0, -1, -1), island="inside", mirrored=True)

    # Eyes: a low six-sided dome right behind the snout.
    centre, normal, _, _ = frame_of([every[a][b] for a, b in ((1, 1), (2, 1), (2, 3), (1, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] + 0.004 - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(6) * 60 + 30)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.014) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)] + [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    # The pectoral fins: minute paddles, standing off the body.
    px, py = LAYOUT["pectoral"]
    for side in (1, -1):
        foot, way, tall = np.array((0.236, 0.520, z(2.40))), np.array((0.075, -0.015, 0.150)), np.array((0.0, 0.055, 0.010))
        name = "pectoral_left" if side < 0 else "pectoral_right"
        mesh = model.bone(name, "body", foot * (side, 1, 1))
        base = foot - 0.18 * way
        mesh.add([p * (side, 1, 1) for p in (base + 0.7 * tall, base - 0.7 * tall, foot + way - tall, foot + way + tall)],
                 [(px, py + 1), (px, py + PADDLE[1] - 1), (px + PADDLE[0], py + PADDLE[1] - 1), (px + PADDLE[0], py + 1)], outward=(side, 0, 0), island="pectoral", mirrored=side < 0)

    # The rays of dorsal and anal fin: one sheet each, piece by piece with the bones.
    ends = (0, *JOINTS, LENGTH)
    for i, name in enumerate(CHAIN):
        for fin, sign in (("dorsal", 1), ("anal", -1)):
            first, last = FIN[fin][0][0], FIN[fin][0][-1]
            island = f"{fin}_{1 if i <= FIN_CUT else 2}"
            x, y = LAYOUT[island]
            start = first if i <= FIN_CUT else JOINTS[FIN_CUT]
            edge = top if sign > 0 else bot
            inner = {d for d in EXTRA.get(i, ()) if first < d}
            places = sorted({d for d in (max(ends[i], first), min(ends[i + 1], last), *inner) if ends[i] <= d <= ends[i + 1]})
            for a, b in zip(places, places[1:]):
                b = b + 0.03 if b in JOINTS and b != JOINTS[FIN_CUT] else b     # overlap, or the smallest nod would show a slit
                quad = [(a, -FIN_ROOT), (b, -FIN_ROOT), (b, room_of(fin, b)), (a, room_of(fin, a))]
                model.mesh(name).add([(0, float(edge(d)) + sign * h, z(d)) for d, h in quad], [(x + (d - start) * DENSITY, y + (room_of(fin) - h) * DENSITY) for d, h in quad],
                                     outward=(-1, 0, 0), island=island, attrs=[(d, h, 0.0) for d, h in quad])

    # The light at the end of the tail: a leaf-shaped spindle round the thread.
    glow = model.bone("tail_tip_glow", "caudal_fin", (0, round(float(top(8.95) + bot(8.95)) / 2, 4), z(8.95)))
    gx, gy = LAYOUT["glow"]
    line = lambda d: float(top(d) + bot(d)) / 2
    head, end = np.array((0, line(9.06), z(9.06))), np.array((0, line(9.46), z(9.46)))
    belt = [np.array((x, line(9.22) + y, z(9.22))) for x, y in ((0, 0.044), (0.022, 0), (0, -0.044), (-0.022, 0))]
    for a, b, half in ((0, 1, 0), (1, 2, 1), (2, 3, 1), (3, 0, 0)):
        va, vb = ((1, GLOW[1] / 2), (GLOW[1] / 2, GLOW[1] - 1))[half]
        if belt[a][0] != 0:
            va, vb = vb, va
            va, vb = (GLOW[1] / 2, GLOW[1] - 1 if half else 1)
        for point, u in ((head, 1), (end, GLOW[0] - 1)):
            glow.add([belt[a], belt[b], point], [(gx + 18, gy + va), (gx + 18, gy + vb), (gx + u, gy + GLOW[1] / 2)], inside=(0, line(9.22), z(9.22)), island="glow", mirrored=True)

    model.add_far(loft, np.zeros(2), stretches, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.012)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("dorsal_1", "dorsal_2", "anal_1", "anal_2"), without=("jaw", "throat", "pouch", "pectoral_left", "pectoral_right"), tolerance=0.0050)
    return model


def room_of(fin, d=None):
    """Height of the sheet a fin is cut from; without a place, that of its strip on the texture."""
    return (0.195 if fin == "dorsal" else 0.140) if d is None else float(fin_height(fin, d)) + 0.012


# ---------------------------------------------------------------------------------------------
# Texture. The animal is black. What the eye sees of its form is a violet-blue sheen, so that is what is painted.

INK, NIGHT = (17, 16, 22), (25, 23, 33)
VIOLET, SHEEN, GLEAM = (38, 34, 55), (60, 55, 92), (90, 86, 130)
PALE = (128, 124, 138)      # groove, rays and the rim of the jaws


def height_share(d, y, ring):
    low = lip_at(d) + (bot(d) - lip_at(d)) * step(MOUTH - 1, MOUTH, ring)
    return np.clip((top(d) - y) / np.maximum(top(d) - low, 1e-3), 0, 1)


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    share = height_share(d, y, ring)
    tail = step(3.0, 7.0, d)

    # The cylinder: a dark back, a broad sheen on the upper flank, dark below, a little light from the skin of the belly.
    colour = ramp(share, [0.0, 0.10, 0.30, 0.52, 0.78, 0.94, 1.0], [VIOLET, VIOLET, SHEEN, VIOLET, NIGHT, INK, NIGHT])
    cloud = noise(d * 2.1, share * 2.4, 3) - 0.5
    patch = step(0.52, 0.74, noise(d * 3.6 + 1.4 * share, share * 3.1, 9))
    colour = mix(colour, (82, 80, 146), 0.62 * patch * step(0.08, 0.2, share) * step(0.72, 0.45, share) * (1 - 0.7 * tail))
    colour *= (1 + 0.34 * cloud + 0.10 * (noise(d * 30, y * 30, 5) - 0.5))[..., None]

    # The head. Between the back and the ridge of the upper jaw the skin is sunken and finely folded.
    head = step(1.98, 1.7, d) * step(0.35, 0.62, d)
    hollow = head * step(0.24, 0.40, share) * step(0.80, 0.62, share)
    colour = mix(colour, NIGHT, 0.62 * hollow)
    fold = np.abs((((share + 0.05 * noise(d * 3, share * 5, 21)) * 9.0 + d * 0.8) % 1.0) - 0.5) * 2
    colour = mix(colour, SHEEN, 0.65 * hollow * step(0.45, 0.0, fold) * step(0.25, 0.55, noise(d * 4, share * 9, 22)))
    ridge = step(0.74, 0.82, share) * step(0.98, 0.90, share) * (ring < MOUTH + 0.2) * step(0.14, 0.40, d)
    colour = mix(colour, GLEAM, 0.62 * ridge)
    colour = mix(colour, PALE, 0.55 * (y < lip_at(d) + 0.013) * (ring < MOUTH))     # the lip
    # the skull shines through the thin skin of the snout
    skull = step(1.0, 0.35, np.hypot((d - 0.32) / 0.34, (share - 0.18) / 0.34))
    colour = mix(colour, (96, 90, 118), 0.62 * skull)
    colour = mix(colour, (104, 98, 112), 0.55 * step(0.12, 0.03, d))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = mix(colour, INK, 0.75 * step(1.75, 1.2, socket))

    # The trunk: soft skin, in a few slack folds that run down to the belly.
    trunk = step(2.0, 2.2, d) * step(3.35, 3.0, d)
    slack = np.abs((((d + 0.25 * share + 0.06 * noise(d * 3, share * 4, 31)) / 0.17) % 1.0) - 0.5) * 2
    colour = mix(colour, SHEEN, 0.20 * trunk * step(0.42, 0.0, slack) * step(0.48, 0.70, share) * step(1.0, 0.9, share) * step(0.35, 0.65, noise(d * 5, share * 5, 32)))
    # the gill opening: a short slanting slit, low on the side
    slit, upon = paintkit.segment_distance(d, y, (GILL[0] - 0.030, GILL[1] + 0.045), (GILL[0] + 0.030, GILL[1] - 0.040))
    colour = mix(colour, GLEAM, 0.45 * step(0.030, 0.020, slit) * (d > GILL[0] - 0.6 * (y - GILL[1])))
    colour = mix(colour, (9, 9, 13), 0.9 * step(0.015, 0.009, slit))

    # The pale groove beside the dorsal fin, and the small organs of the side line, which stand out from the skin.
    groove = step(1.85, 2.15, d) * step(8.6, 7.0, d)
    at = np.interp(d, [1.9, 2.6, 4.4, 9.6], [0.10, 0.13, 0.14, 0.20])
    wide = np.maximum(0.0070, 0.017 * (top(d) - bot(d)))
    colour = mix(colour, (128, 124, 138), 0.66 * groove * (np.abs(y - (top(d) - at * (top(d) - bot(d)))) < wide))
    colour = mix(colour, (112, 108, 128), 0.50 * (np.abs(share - 0.46) * (top(d) - bot(d)) < 0.0055) * ((d / 0.115) % 1.0 < 0.10) * step(1.9, 2.3, d) * step(7.0, 5.5, d))
    # Towards its end the tail loses its black and turns reddish grey.
    return mix(colour, (92, 66, 82), 0.62 * step(6.4, 9.2, d))


def paint_jaw(attrs):
    """A pale rim and a dark foot; the inner side is darker."""
    d, k = attrs[..., 0], attrs[..., 1]
    outer = ramp(np.clip(k, 0, 1), [0.0, 0.35, 1.0], [PALE, GLEAM, VIOLET])
    inner = ramp(k - 1, [0.0, 0.4, 1.0], [GLEAM, VIOLET, INK])
    colour = np.where((k > 1.0)[..., None], inner, outer)
    colour = mix(colour, PALE, 0.4 * step(0.25, 0.05, d))
    return colour * (1 + 0.14 * (noise(d * 7, k, 41) - 0.5))[..., None]


def paint_throat(attrs):
    """The bag laid in folds: ripples that run along the jaw and meet towards its tip."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    wave = np.abs(((t * 3.4 + 0.20 * noise(d * 3.4, t * 3, 51)) % 1.0) - 0.5) * 2
    colour = ramp(wave, [0.0, 0.4, 1.0], [GLEAM, VIOLET, INK])
    colour = mix(colour, NIGHT, 0.40 * t)
    colour = mix(colour, INK, 0.75 * step(1.55, 2.02, d))
    return colour * (1 + 0.30 * (noise(d * 5, t * 4, 52) - 0.5))[..., None]


def paint_pouch(attrs, inside):
    """Stretched skin: fine creases spread from the hinge. The lining is nearly black, so that the open mouth is a hole."""
    r, q, along, low = (attrs[..., i] for i in range(4))
    crease = np.abs(((q * 13 + 0.7 * noise(q * 9, r * 3, 61)) % 1.0) - 0.5) * 2
    if inside:
        colour = ramp(r, [0.0, 0.4, 1.0], [(20, 18, 26), (15, 14, 20), (11, 11, 15)])
        return mix(colour, (30, 27, 39), 0.5 * step(0.35, 0.0, crease) * step(1.0, 0.3, r))
    colour = ramp(r, [0.0, 0.35, 0.75, 1.0], [VIOLET, SHEEN, VIOLET, NIGHT])
    colour = mix(colour, GLEAM, 0.28 * step(0.40, 0.0, crease) * step(0.05, 0.3, r) * step(1.0, 0.75, r))
    return colour * (1 + 0.30 * (noise(along * 3, low * 3, 62) - 0.5))[..., None]


def paint_fin(attrs, fin):
    """Short pale rays that lean back, each free of the next; only a low seam of black skin joins their feet."""
    d, h = attrs[..., 0], attrs[..., 1]
    high = fin_height(fin, d)
    gap = 0.0833
    place = ((d - 0.62 * np.maximum(h, 0)) / gap) % 1.0
    ray = place * gap * DENSITY < np.where(h < 0.5 * high, 2.1, 1.3)
    uneven = 0.80 + 0.20 * paintkit.cell_random(np.floor((d - 0.62 * np.maximum(h, 0)) / gap), 0, 71)
    share = np.clip(h / np.maximum(high, 1e-3), 0, 1)
    colour = np.where(ray[..., None], ramp(share, [0.0, 0.4, 1.0], [(92, 87, 108), (146, 141, 156), (176, 172, 180)]), np.array(VIOLET, float))
    colour = mix(colour, (112, 84, 98), 0.5 * step(6.0, 8.8, d))
    return colour, (h < 0.24 * high) | (ray & (h < uneven * high))


def paint_eye(attrs):
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.9], [(66, 84, 104), (104, 128, 148)])
    colour = np.where((radius < 0.56)[..., None], (12, 14, 22), colour)
    colour = np.where((radius > 0.92)[..., None], (34, 34, 46), colour)
    return np.where((np.maximum(np.abs(a + 0.16), np.abs(b - 0.20)) < 0.13)[..., None], (206, 222, 232), colour), radius <= 1.06


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("throat", paint_throat), ("pouch", lambda a: paint_pouch(a, False)), ("inside", lambda a: paint_pouch(a, True))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    # the palate and the back of the mouth: black
    px, py = LAYOUT["mouth"]
    vs, us = np.mgrid[0:GUM[1], 0:GUM[0]]
    us, vs = us / (GUM[0] - 1), vs / (GUM[1] - 1)
    flesh = mix(ramp(vs, [0.0, 0.7, 1.0], [(16, 15, 21), (22, 20, 29), (46, 42, 60)]), (12, 12, 16), step(0.55, 1.0, us))
    colour[py:py + GUM[1], px:px + GUM[0]], alpha[py:py + GUM[1], px:px + GUM[0]] = flesh, True
    # the light: dull pink with flashes of blue
    px, py = LAYOUT["glow"]
    vs, us = np.mgrid[0:GLOW[1], 0:GLOW[0]]
    lamp = ramp(np.abs(vs - (GLOW[1] - 1) / 2) / (GLOW[1] / 2), [0, 0.5, 1], [(236, 158, 172), (206, 118, 142), (150, 84, 116)])
    lamp = mix(lamp, (118, 72, 100), 0.6 * step(0.78, 1.0, us / GLOW[0]) + 0.5 * step(0.14, 0.0, us / GLOW[0]))
    lamp = mix(lamp, (112, 172, 246), 0.88 * (paintkit.cell_random(us // 3, vs // 3, 82) > 0.76))
    colour[py:py + GLOW[1], px:px + GLOW[0]], alpha[py:py + GLOW[1], px:px + GLOW[0]] = lamp, True
    colour, alpha = paintkit.bleed(colour, alpha, 1)

    for island in ("dorsal_1", "dorsal_2", "anal_1", "anal_2"):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        fin, seen = paint_fin(attrs, island[:-2])
        colour[mask], alpha[mask] = fin[mask], seen[mask]
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    # the pectoral fin, a paddle of a few rays
    px, py = LAYOUT["pectoral"]
    vs, us = np.mgrid[0:PADDLE[1], 0:PADDLE[0]] + 0.5
    us, vs = us / PADDLE[0], (vs - PADDLE[1] / 2) / (PADDLE[1] / 2)
    fan = np.abs(((vs / np.maximum(0.35 + us, 0.3) * 2.6) % 1.0) - 0.5) * 2
    paddle = mix(ramp(us, [0, 0.3, 1], [NIGHT, VIOLET, SHEEN]), PALE, 0.42 * step(0.4, 0.1, fan) * step(0.2, 0.5, us))
    seen = np.abs(vs) < np.interp(us, [0, 0.25, 0.6, 0.85, 1.0], [0.42, 0.50, 0.88, 0.80, 0.30])
    colour[py:py + PADDLE[1], px:px + PADDLE[0]], alpha[py:py + PADDLE[1], px:px + PADDLE[0]] = paddle, seen
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. Every link gets a heading in space; the turns of the bones follow from it.

NODES = np.array([0.0, *JOINTS, LENGTH])
MIDDLES = np.array([0.15, *((NODES[1:-1] + NODES[2:]) / 2 / LENGTH)])      # of the links, as shares of the length
PIVOTS = np.array([(0, float(top(d) + bot(d)) / 2, z(d)) for d in (NECK, *JOINTS, LENGTH)])


def turned(pitch=0.0, yaw=0.0):
    """A heading in degrees: nose up, then turned about the vertical."""
    a, b = np.radians((pitch, yaw))
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]]) @ rx


def bone_values(headings):
    """What the file says for each bone so that the links point along these headings."""
    values, before = [], np.eye(3)
    for heading in headings:
        q = before.T @ heading
        values.append((-np.degrees(np.arctan2(q[2, 1], q[2, 2])), np.degrees(np.arcsin(np.clip(q[2, 0], -1, 1))), np.degrees(np.arctan2(q[1, 0], q[0, 0]))))
        before = heading
    return values


def follow(clip, headings):
    for i, name in enumerate(CHAIN):
        clip.rotate(name, lambda phase, i=i: bone_values(headings(phase))[i])
    return clip


def ribbon(head, tail, length, cycles=1, heave=0.0, bend=1.0):
    """Headings of a wave running down the body. `head` and `tail` are its steepest slope there in degrees, `length` the
    wave's length as a share of the fish. `heave` lets the tail rise and sink a little as well."""
    grown = np.clip((MIDDLES - 0.15) / 0.85, 0, 1) ** bend

    def at(phase):
        angle = 2 * np.pi * (cycles * phase - MIDDLES / length)
        slope = (head + (tail - head) * grown) * np.cos(angle)
        rise = heave * grown * np.cos(angle * 1.0 + 1.1)
        return [turned(p, y) for p, y in zip(rise, slope)]
    return at


def drifting(phase):
    """Hanging in the water: the trunk is still, the tail lies in a loose curl that slowly winds and unwinds."""
    grown = np.clip((MIDDLES - 0.25) / 0.75, 0, 1)
    turn = 2 * np.pi * phase
    side = 58 * grown ** 1.3 * np.sin(turn - 3.4 * grown) + 2.0 * np.sin(turn)
    rise = 20 * grown * np.sin(turn - 2.6 * grown + 1.4) - 14 * grown
    return [turned(p, y) for p, y in zip(rise, side)]


def lowest(headings):
    """How far the fish, lying on its side, reaches below its neck, so that it writhes on the ground and not in it."""
    roll = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    spot, low = np.zeros(3), []
    for i, heading in enumerate(headings):
        turn = roll @ heading
        reach = PIVOTS[i + 1] - PIVOTS[i]
        for share in (0.0, 0.5, 1.0):
            d = PIVOTS[i][2] + share * reach[2] + LENGTH / 2
            at = roll @ spot + turn @ (share * reach)
            low.append(at[1] - np.hypot(turn[1, 0] * half_width(d), turn[1, 1] * (top(d) - bot(d)) / 2))
        if i == 0:
            low += [(turn @ (0, 0, d - NECK))[1] - half_width(d) for d in (0.1, 1.0, 1.6)]
        spot = spot + heading @ reach
    return min(low)


def animations():
    clips = {}

    def pectorals(clip, cycles, size, rest=0.0):
        for name, side in (("pectoral_left", 1), ("pectoral_right", -1)):
            clip.rotate(name, lambda phase, side=side: (12 * animkit.sine(phase, cycles, 90), side * (rest + size * animkit.sine(phase, cycles)), 0))

    # Drifting, the jaw a crack open.
    idle = follow(animkit.Clip(5.0, 40), drifting)
    idle.rotate("jaw", lambda phase: (1.6 - 1.2 * np.cos(2 * np.pi * phase), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 50), 0))
    pectorals(idle, 4, 16)
    clips["idle"] = idle

    # Cruising: 0.4 lengths a second, 0.7 wide waves a second that begin behind the trunk.
    swim = follow(animkit.Clip(1.43, 32), ribbon(3.0, 46, 0.62, heave=5, bend=0.8))
    swim.hold("jaw", "rotation", (0.6, 0, 0))
    pectorals(swim, 1, 9)
    clips["swim"] = swim

    # Fleeing: it has no strong muscles, so two beats a second is all it can do, but with the whole body.
    dart = follow(animkit.Clip(0.5, 24), ribbon(7, 52, 0.66, bend=0.65))
    dart.hold("jaw", "rotation", (0, 0, 0))
    for name, side in (("pectoral_left", 1), ("pectoral_right", -1)):
        dart.hold(name, "rotation", (0, side * -22, 0))
    clips["dart"] = dart

    # Out of the water, on its side: it writhes in curves that lie on the ground.
    flop = animkit.Clip(1.0, 40)
    waves = ribbon(12, 30, 0.7, cycles=2, bend=0.7)

    def writhe(phase):
        # lying on its side, a bend in the fish's own up and down is one along the ground
        curl = [(8 + 30 * m) * np.sin(2 * np.pi * (1.1 * m - phase)) for m in MIDDLES]
        return [turned(c) @ turned(0, 0.45 * np.degrees(np.arcsin(-h[2, 0]))) for h, c in zip(waves(phase), curl)]
    follow(flop, writhe)
    flop.hold("root", "rotation", (0, 0, 90))
    pivot = 0.52
    neck = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]) @ (PIVOTS[0] - (0, pivot, 0))
    flop.track("root", "position", lambda phase: (0, 0.02 - lowest(writhe(phase)) - pivot - neck[1], 0))
    flop.rotate("jaw", lambda phase: (6 + 5 * animkit.sine(phase, 2, 40), 0, 0))
    clips["flop"] = flop

    # The strike, played on top of the others: the jaw swings down and the bag between its halves opens.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (OPEN, 0, 0))
    gape.hold("jaw", "scale", (JAW_WIDEN, 1, 1))
    gape.hold("throat", "scale", (0.04, 0.04, 0.04))
    gape.hold("pouch", "scale", (WIDEN, UNFOLD, 1))
    clips["gape"] = gape
    return clips


def geometry(model):
    """The model's file. The bone of the bag lies along the closed mouth: positive X turns the front down."""
    result = model.json(bounds=(2, 1.5, 0.05))
    for bone in result["minecraft:geometry"][0]["bones"]:
        if bone["name"] == "pouch":
            bone["rotation"] = [round(-float(np.degrees(TILT)), 3), 0, 0]
    return result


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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", geometry(fish))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish)))
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            spots = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, spots.min(axis=0), spots.max(axis=0))
    check_layout(fish)
