"""Builds the giant manta ray (Mobula birostris): model, texture and animations.

    python tools/species/giant_manta_ray.py [--layout]

The disc is a plan seen from above, as in the southern stingray: a place is (x, d), its distance from the midline and from the
front of the mouth, both as shares of the width W of the disc. Heights are shares of W above the plane of the rim.

Unlike a stingray's, whose rim ripples, its wings beat like a bird's: three panels, one behind the other from the body to the tip,
turn about lines that run from the front edge to the hind edge. The angles add up, so the tip bends most:

        body | wing_right_1 | wing_right_2 | wing_right_3 >

Turning about such a line opens the skin only on the outer side of the bend. A piece of a cylinder round the line, which belongs to
the inner panel and lies hidden in the outer one, fills that wedge (`add_knuckle`).

The mouth: the lower jaw is cut out of the under side of the head. `cheeks` are the folds of skin at its corners, modelled flat and
stretched as it opens. A head fin at rest is rolled up; the free part of its blade (`flap`) lies hidden in the roll and turns out.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Mesh, Model, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "giant_manta_ray"
WIDTH, HEIGHT = 512, 512
W = 72.0             # width of the disc: 450 cm
SNOUT = -0.24        # z of the front of the mouth, as a share of W
DENSITY = 7          # texels per unit

# ---------------------------------------------------------------------------------------------
# The disc from above, measured from an aerial photo.

# Lines across the body: x, front edge, hind edge, height of the front of the head above and below the mouth.
BODY_X = [0.0, 0.030, 0.060, 0.086, 0.116]
FRONT = [0.009, 0.011, 0.015, 0.022, 0.044]
BACK = [0.455, 0.446, 0.424, 0.405, 0.384]
FRONT_UP = [0.0200, 0.0200, 0.0195, 0.0185, 0.0150]
FRONT_LOW = [0.0190, 0.0185, 0.0165, 0.0125, 0.0125]
# Lines across the wing: a place on the front edge and one on the hind edge, thickness above and below.
SPAN = [((0.135, 0.076), (0.127, 0.376), 0.0340, 0.0310),     # hinge of wing_1
        ((0.190, 0.100), (0.178, 0.341), 0.0250, 0.0220),
        ((0.255, 0.131), (0.232, 0.309), 0.0175, 0.0155),     # of wing_2
        ((0.320, 0.166), (0.292, 0.286), 0.0122, 0.0105),
        ((0.385, 0.205), (0.355, 0.274), 0.0085, 0.0070),     # of wing_3
        ((0.440, 0.242), (0.418, 0.274), 0.0052, 0.0040),
        ((0.480, 0.274), (0.466, 0.286), 0.0026, 0.0020),
        ((0.500, 0.300), (0.500, 0.300), 0.0, 0.0)]
CHORD = (0.0, 0.06, 0.14, 0.23, 0.35, 0.49, 0.64, 0.81, 1.0)     # shares of the way from the front to the hind edge
TIP_CHORD = (0.0, 0.14, 0.35, 0.64, 1.0)
AIRFOIL = [(0, 0), (0.06, 0.50), (0.14, 0.78), (0.23, 0.94), (0.35, 1.0), (0.49, 0.92), (0.64, 0.70), (0.81, 0.36), (1.0, 0)]
PANELS = [("1", 0, 2, CHORD), ("2", 2, 4, CHORD), ("3", 4, 7, TIP_CHORD)]
RIDGE = [(0, 0.020), (0.03, 0.028), (0.08, 0.042), (0.14, 0.054), (0.20, 0.060), (0.26, 0.058), (0.33, 0.046), (0.40, 0.029), (0.455, 0.013)]
KEEL = [(0, 0.017), (0.03, 0.025), (0.08, 0.039), (0.14, 0.050), (0.20, 0.053), (0.26, 0.048), (0.33, 0.034), (0.40, 0.017), (0.455, 0.006)]
LEVEL = 0.2 + 0.053 * W      # y of the rim, so that the belly comes to 0.2
OUTLINE = [(0.0, 0.0), (0.086, 0.012), (0.120, 0.040), *(s[0] for s in SPAN), *(s[1] for s in SPAN[-2::-1]), *zip(BODY_X[:0:-1], BACK[:0:-1]), (0.012, 0.455)]

JAW_X, JAW_C = 3, 3          # the jaw ends at this line across the body and this one along it
LIP = [0.0, 0.002, 0.006, 0.013]      # d of the mouth's edge
ARCH = [0.0030, 0.0025, 0.0005, -0.0030]      # and its height
JAW_DOWN = 34
FOLD = 40                    # how much flatter the folds at the corners of the mouth are at rest

# Head fin, rolled up: d, x, y of its middle, half thickness, half height
HEAD_FIN = [(0.036, 0.100, 0.000, 0.0170, 0.0150), (0.004, 0.102, 0.000, 0.0150, 0.0175), (-0.035, 0.104, -0.002, 0.0130, 0.0185),
            (-0.075, 0.103, -0.007, 0.0110, 0.0170), (-0.103, 0.100, -0.012, 0.0075, 0.0115), (-0.115, 0.098, -0.014, 0.0025, 0.0040)]
FLAP = [(1, 0.026), (2, 0.034), (3, 0.031), (4, 0.019)]        # station and width of the rolled part

EYE = dict(at=(0.1245, 0.050), y=0.001, look=(0.90, 0.10, -0.42), radius=0.95)

DORSAL = [(0.398, 0.0), (0.441, 0.030), (0.452, 0.029), (0.449, 0.0)]     # front, tip, back of the tip, back: d and height
TAIL = [(0.430, 0.0110, 0.0090, 0.004), (0.470, 0.0072, 0.0066, 0.003), (0.530, 0.0052, 0.0050, 0.002), (0.610, 0.0042, 0.0040, 0.001),
        (0.700, 0.0033, 0.0031, 0.0), (0.790, 0.0024, 0.0023, -0.001), (0.865, 0.0008, 0.0008, -0.002)]       # d, half width, half height, y
TAIL_BONES = [("tail_1", 0, 2), ("tail_2", 2, 3), ("tail_3", 3, 4), ("tail_4", 4, 5), ("tail_5", 5, 6)]
PELVIC = [[(0.011, 0.418), (0.013, 0.462), (0.021, 0.476)], [(0.040, 0.424), (0.041, 0.455), (0.033, 0.474)]]     # inner and outer edge

LAYOUT = {"top": (4, 2), "under": (4, 238), "tail": (4, 476), "front": (4, 186), "palate": (4, 420), "floor": (50, 420), "head_fin": (392, 176),
          "flap": (392, 414), "eye": (456, 176), "dorsal": (440, 476), "pelvic": (470, 476), "throat": (100, 186)}
WHOLE = 508


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def place(p, y, side=1):
    """`y` is a share of W above the plane of the rim."""
    return np.array([side * p[0] * W, LEVEL + y * W, (p[1] + SNOUT) * W])


def airfoil(c):
    return np.interp(c, *zip(*AIRFOIL))


def rim(x):
    """The rim rises a little towards the tips."""
    return 0.014 * np.clip((np.abs(x) - 0.133) / 0.367, 0, 1) ** 2


def wing_point(s, c, up):
    """Place and height of a point of the wing on line `s` of SPAN."""
    lead, trail, above, below = SPAN[s]
    p = (lead[0] + (trail[0] - lead[0]) * c, lead[1] + (trail[1] - lead[1]) * c)
    return p, float(rim(lead[0]) + airfoil(c) * (above if up > 0 else -below))


def body_point(j, c, up):
    """Likewise for the body; its last line is the hinge of the wing."""
    if j == len(BODY_X):
        return wing_point(0, c, up)
    x, d = BODY_X[j], FRONT[j] + (BACK[j] - FRONT[j]) * c
    head = (FRONT_UP if up > 0 else FRONT_LOW)[j]
    if c == 0:
        return (x, d), up * head
    edge = airfoil(c) * SPAN[0][2 if up > 0 else 3]
    share = (x / 0.133) ** 1.7
    y = share * edge + (1 - share) * np.interp(d, *zip(*(RIDGE if up > 0 else KEEL)))
    y = max(y, head * (1 - c / 0.3))
    if j and c > 0.8:
        y *= 1 - ((c - 0.8) / 0.2) ** 1.5
    return (x, d), up * float(y)


def plan_uv(name, p, side):
    return (LAYOUT[name][0] + (side * p[0] + 0.5) * W * DENSITY, LAYOUT[name][1] + p[1] * W * DENSITY)


def box_uv(name, a, b, density=DENSITY):
    return (LAYOUT[name][0] + 1 + a * density, LAYOUT[name][1] + 1 + b * density)


def add(mesh, points, uvs, outward, **more):
    """As Mesh.add, but a face that must be turned round stays folded along the same diagonal, so that both sides of the animal are alike."""
    if np.dot(newell(points), outward) < 0:
        order = [0, *range(len(points) - 1, 0, -1)]
        points, uvs = [points[i] for i in order], [uvs[i] for i in order]
        if more.get("attrs") is not None:
            more["attrs"] = [more["attrs"][i] for i in order]
    return mesh.add(points, uvs, **more)


def add_skin(mesh, corners, side, up, far=False):
    """A face of the upper (`up` 1) or under side (-1); a corner is a place and its height."""
    name = "top" if up > 0 else "under"
    add(mesh, [place(p, y, side) for p, y in corners], [plan_uv(name, p, side) for p, _ in corners], (0, up, 0), island=name, mirrored=far)


# ---------------------------------------------------------------------------------------------
# Parts

def add_body(model, far=False):
    body = model.far["body"] if far else model.mesh("body")
    lines = [0, 3, 4, 5] if far else range(len(BODY_X) + 1)
    chord = (0.0, 0.23, 0.64, 1.0) if far else CHORD
    for side in (1, -1):
        for a, b in zip(lines, list(lines)[1:]):
            for k, (c, e) in enumerate(zip(chord, chord[1:])):
                for up in (1, -1):
                    in_jaw = not far and up < 0 and b <= JAW_X and k < JAW_C
                    add_skin(model.mesh("jaw") if in_jaw else body, [body_point(a, c, up), body_point(a, e, up), body_point(b, e, up), body_point(b, c, up)], side, up, far)
        # below the root of the tail
        ends = [body_point(0, 1.0, 1), body_point(1, 1.0, 1), body_point(0, 1.0, -1)]
        add(body, [place(p, y, side) for p, y in ends], [plan_uv("top", (p[0], p[1] - 0.004), side) for p, _ in ends], (0, 0, 1), island="top", mirrored=True)
        add_front(model, side, far)
        if not far:
            add_mouth(model, side)


def add_front(model, side, far=False):
    """The blunt front of the head: the upper lip, the lip of the jaw and the cheek that carries head fin and eye."""
    body = model.far["body"] if far else model.mesh("body")
    lines = [0, 3] if far else [0, 1, 2, 3]
    way = lambda j: (BODY_X[j] if j < 4 else 0.120 if j == 4 else 0.160) * W

    def face(mesh, corners):
        points = [place(p, y, side) for _, p, y in corners]
        uvs = [box_uv("front", way(j), (0.021 - y) * W) for j, p, y in corners]
        add(mesh, points, uvs, (0.3 * side, 0, -1), island="front", attrs=[(way(j) / W, y) for j, _, y in corners], mirrored=far or side < 0)
    lip = lambda j: (j, (BODY_X[j], LIP[j]), ARCH[j])
    edge = lambda j, up: (j, *body_point(j, 0.0, up))
    for a, b in zip(lines, lines[1:]):
        face(body, [edge(a, 1), edge(b, 1), lip(b), lip(a)])
        back = lambda j: (j, (BODY_X[j], LIP[j] + (0 if far else 0.004)), ARCH[j] - (0 if far else 0.0006))
        face(body if far else model.mesh("jaw"), [back(a), back(b), edge(b, -1), edge(a, -1)])
    cheek, corner = (4, (0.121, 0.036), 0.0), (5, SPAN[0][0], 0.0)
    for up in (1, -1):
        face(body, [edge(3, up), edge(4, up), cheek, lip(3)])
        face(body, [edge(4, up), corner, cheek])


def add_mouth(model, side):
    """Palate and throat on the head, the floor on the jaw, and the walls of the corners."""
    body, jaw = model.mesh("body"), model.mesh("jaw")
    hinge = [body_point(j, CHORD[JAW_C], -1) for j in range(JAW_X + 1)]
    density = 6

    def inside(mesh, name, corners, outward):
        """A corner is a place, its height, and where it lies in the picture of the mouth: across and into the depth."""
        add(mesh, [place(p, y, side) for p, y, _ in corners], [box_uv(name, a * W, b * W, density) for _, _, (a, b) in corners], outward,
            island=name, attrs=[at for _, _, at in corners], mirrored=side < 0)
    for a, b in ((0, 2), (2, 3)):
        lip = lambda j, y, back: ((BODY_X[j], LIP[j] + back), y, (BODY_X[j], 0.0))
        deep = lambda j, y: ((BODY_X[j], hinge[j][0][1] + 0.002), y, (BODY_X[j], 0.10))
        inside(body, "palate", [lip(a, ARCH[a], 0), lip(b, ARCH[b], 0), deep(b, 0.007), deep(a, 0.012)], (0, -1, 0))
        inside(jaw, "floor", [lip(a, ARCH[a] - 0.0006, 0.004), lip(b, ARCH[b] - 0.0006, 0.004), deep(b, hinge[b][1] + 0.004), deep(a, hinge[a][1] + 0.004)], (0, 1, 0))
        inside(body, "throat", [((BODY_X[j], hinge[j][0][1] + 0.001), y, (BODY_X[j], v)) for j, y, v in ((a, 0.0125, 0), (b, 0.0125, 0), (b, hinge[b][1], 0.03), (a, hinge[a][1], 0.03))], (0, 0, -1))
    # the side of the jaw, the wall of the head beside it, and the fold of skin between them
    x = BODY_X[JAW_X]
    rim_low = [body_point(JAW_X, c, -1) for c in (CHORD[0], CHORD[1], CHORD[JAW_C])]
    wall = [((x, LIP[JAW_X] + 0.004), ARCH[JAW_X] - 0.0006), *rim_low]
    black = [box_uv("front", x * W, 0.02 * W)] * 4
    add(jaw, [place(p, y, side) for p, y in wall], black, (side, 0, 0), island="front", mirrored=True)
    add(body, [place((x + 0.0006, p[1]), y, side) for p, y in wall], black, (-side, 0, 0), island="front", mirrored=True)
    gum = [((x, LIP[JAW_X]), ARCH[JAW_X] + 0.001), (deep(JAW_X, 0.007)[0], 0.008), (hinge[JAW_X][0], hinge[JAW_X][1])]
    add(body, [place(p, y, side) for p, y in gum], black[:3], (-side, 0, 0), island="front", mirrored=True)
    pivot = np.array(place(*jaw_hinge()))
    opened = pivot + turn((1, 0, 0), np.radians(-JAW_DOWN)) @ (place((x, LIP[JAW_X] + 0.006), ARCH[JAW_X] - 0.001) - pivot)
    fold = [place((x, LIP[JAW_X] + 0.004), ARCH[JAW_X] + 0.001), place(hinge[JAW_X][0], hinge[JAW_X][1]), opened]
    fold = [np.array([side * (x - 0.0006) * W, LEVEL + (p[1] - LEVEL) / FOLD, p[2]]) for p in fold]
    add(model.mesh("cheeks"), fold, black[:3], (0, 1, 0), island="front", mirrored=True)


def jaw_hinge():
    p, y = body_point(0, CHORD[JAW_C], -1)
    return (0.0, p[1]), y * 0.96


def add_wing(model, side, far=False):
    name = "wing_right" if side > 0 else "wing_left"
    for key, first, last, chord in PANELS:
        if far:
            mesh = model.far[f"{name}_{key}"] = Mesh()
            chord, lines = (0.0, 0.23, 0.64, 1.0) if key != "3" else (0.0, 0.35, 1.0), [first, last] if key != "3" else [first, 5, last]
        else:
            mesh, lines = model.mesh(f"{name}_{key}"), range(first, last + 1)
        for a, b in zip(lines, list(lines)[1:]):
            for c, e in zip(chord, chord[1:]):
                for up in (1, -1):
                    add_skin(mesh, [wing_point(a, c, up), wing_point(b, c, up), wing_point(b, e, up), wing_point(a, e, up)], side, up, far)
        if not far:
            add_knuckle(model.mesh("body" if first == 0 else f"{name}_{int(key) - 1}"), first, side, chord)


def add_knuckle(mesh, s, side, chord, angle=np.radians(32)):
    """Part of a cylinder round the hinge on line `s`, just below the skin of the outer panel."""
    lead, trail = np.array(SPAN[s][0]), np.array(SPAN[s][1])
    out = unit((trail[1] - lead[1], lead[0] - trail[0]))
    for up in (1, -1):
        rows = []
        for c in chord:
            p, y = wing_point(s, c, up)
            thick = y - rim(lead[0])
            # It starts a little inside its own panel: ending on the same line would leave single pixels open.
            rows.append([(tuple(p - out * 0.0012), y - 0.0015 * thick), (tuple(p + out * abs(thick) * np.sin(angle)), rim(lead[0]) + thick * np.cos(angle))])
        for (a, b), (d, c) in zip(rows, rows[1:]):
            add_skin(mesh, [a, b, c, d], side, up)


def fin_frame(i):
    d, x, y, thick, high = HEAD_FIN[i]
    return np.array(place((x, d), y)), thick * W, high * W


def add_head_fin(model, side, far=False):
    name = "head_fin_right" if side > 0 else "head_fin_left"
    if far:
        mesh = model.far[name] = Mesh()
        model.far[f"{name}_flap"] = Mesh()
    else:
        mesh = model.mesh(name)
    angles = np.radians([90, 0, -90, 180] if far else [90, 35, -35, -90, -145, 145])
    stations = [0, 3, 5] if far else range(len(HEAD_FIN))
    count = len(angles)
    for i, j in zip(stations, list(stations)[1:]):
        for k in range(count):
            corners = []
            for at, m in ((i, k), (j, k), (j, k + 1), (i, k + 1)):
                centre, thick, high = fin_frame(at)
                point = centre + (thick * np.cos(angles[m % count]), high * np.sin(angles[m % count]), 0)
                corners.append((point * (side, 1, 1), at, m / count))
            middle = (fin_frame(i)[0] + fin_frame(j)[0]) / 2 * (side, 1, 1)
            along = lambda at: (HEAD_FIN[0][0] - HEAD_FIN[at][0]) * W
            points = [p for p, _, _ in corners]
            add(mesh, points, [box_uv("head_fin", along(at), 6.8 * share, 5.5) for _, at, share in corners], np.mean(points, axis=0) - middle, island="head_fin",
                attrs=[(along(at) / along(5), share) for _, at, share in corners], mirrored=far or side < 0)
    if far:
        return
    spots = []
    for at, wide in FLAP:
        centre, _, high = fin_frame(at)
        spots.append((centre - (0, 0.96 * high, 0), at, 0.0, wide))
        spots.append((centre - (0, 0.96 * high - wide * W, 0), at, 1.0, wide))
    for i in range(0, len(spots) - 2, 2):
        corners = [spots[i], spots[i + 2], spots[i + 3], spots[i + 1]]
        along = lambda at: (HEAD_FIN[1][0] - HEAD_FIN[at][0]) * W
        add(model.mesh(f"{name}_flap"), [p * (side, 1, 1) for p, *_ in corners], [box_uv("flap", along(at), v * wide * W) for _, at, v, wide in corners], (side, 0, 0),
            island="flap", attrs=[(along(at) / along(4), v) for _, at, v, _ in corners], mirrored=side < 0)


def add_eye(mesh, side, far=False):
    """It bulges from the side of the head, right behind the head fin."""
    look, count = unit(EYE["look"]), 4 if far else 6
    level = unit(np.cross(look, (0, 1, 0)))
    rise = np.cross(level, look)
    centre = place(EYE["at"], EYE["y"])
    angles = np.radians(np.arange(count) * 360 / count + 180 / count)
    rings = []
    for reach, out, shown in ((1.0, 0.62, 1.0), (1.55, 0.18, 1.45), (2.1, -0.75, 1.9)):
        points = [centre + look * out + EYE["radius"] * reach * (np.cos(a) * level + 0.92 * np.sin(a) * rise) for a in angles]
        rings.append([(p, (shown * np.cos(a), shown * np.sin(a))) for p, a in zip(points, angles)])
    faces = [[rings[0][j] for j in (0, 1, 2, 3)]] + ([] if far else [[rings[0][j] for j in (0, 3, 4, 5)]])
    if far:
        rings = [rings[0], rings[2]]
    for near, wide in zip(rings, rings[1:]):
        faces += [[wide[j], wide[(j + 1) % count], near[(j + 1) % count], near[j]] for j in range(count)]
    for face in faces:
        points = [p * (side, 1, 1) for p, _ in face]
        add(mesh, points, [box_uv("eye", 2.0 + a, 2.0 - b, 11) for _, (a, b) in face], np.mean(points, axis=0) - (centre - look) * (side, 1, 1), island="eye",
            attrs=[at for _, at in face], mirrored=far or side < 0)


def add_dorsal(mesh, far=False):
    front, tip, tip_back, back = DORSAL
    foot = lambda d: float(np.interp(d, *zip(*RIDGE))) - 0.004
    point = lambda at, x=0.0: np.array([x, LEVEL + (foot(at[0]) + at[1]) * W, (at[0] + SNOUT) * W])
    middle = (0.432, 0.0)
    spot = lambda at: box_uv("dorsal", (at[0] - 0.398) * W, (0.034 - at[1]) * W)
    for side in (1, -1):
        for corners in ([(front, 0), (tip, 0), (middle, 0.55)], [(middle, 0.55), (tip, 0), (tip_back, 0), (back, 0)]) if not far else ([(front, 0), (tip, 0), (back, 0.1)],):
            add(mesh, [point(at, side * x) for at, x in corners], [spot(at) for at, _ in corners], (side, 0, 0), island="dorsal",
                attrs=[at for at, _ in corners], mirrored=far or side < 0)


def add_pelvic(mesh, side, far=False):
    inner, outer = PELVIC
    height = lambda p: float(np.interp(p[1], [0.418, 0.45, 0.476], [-0.004, -0.004, -0.002]))
    at = (0, 2) if far else (0, 1, 2)
    for i, j in zip(at, at[1:]):
        corners = [inner[i], outer[i], outer[j], inner[j]]
        add(mesh, [place(p, height(p), side) for p in corners], [box_uv("pelvic", (p[0] - 0.011) * W, (p[1] - 0.418) * W) for p in corners], (0, -1, 0), island="pelvic",
            attrs=corners, mirrored=far or side < 0)


def add_tail(model, far=False):
    for name, first, last in TAIL_BONES:
        mesh = model.far.setdefault(name, Mesh()) if far else model.mesh(name)
        stations = [TAIL[first], TAIL[last]] if far else TAIL[first:last + 1]
        if not far and first:  # a sleeve inside the piece before, which fills the gap when the joint bends
            d, wide, high, y = stations[0]
            stations = [(d - 1.3 * wide, 0.7 * wide, 0.7 * high, y), *stations]
        ways = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        if far:
            ways = [(0, 1), (1, -0.6), (-1, -0.6)]
        for s, t in zip(stations, stations[1:]):
            for k in range(len(ways)):
                corners = [(s, ways[k]), (t, ways[k]), (t, ways[(k + 1) % len(ways)]), (s, ways[(k + 1) % len(ways)])]
                points = [place((x * q[1], q[0]), q[3] + y * q[2]) for q, (x, y) in corners]
                middle = (place((0, s[0]), s[3]) + place((0, t[0]), t[3])) / 2
                add(mesh, points, [box_uv("tail", (max(q[0], TAIL[0][0]) - TAIL[0][0]) * W, 1.5 - 1.4 * y) for q, (_, y) in corners], np.mean(points, axis=0) - middle,
                    island="tail", attrs=[(q[0], y) for q, (_, y) in corners], mirrored=far or ways[k][0] < 0 or ways[(k + 1) % len(ways)][0] < 0 or q_inside(corners))


def q_inside(corners):
    return any(all(abs(q[0] - station[0]) > 1e-9 for station in TAIL) for q, _ in corners)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, LEVEL, 0))
    body = model.bone("body", "root", place((0, 0.24), 0))
    model.bone("jaw", "body", place(*jaw_hinge()))
    model.bone("cheeks", "body", place((0, 0.05), 0))
    for side, name in ((-1, "left"), (1, "right")):
        parent = "body"
        for key, first, *_ in PANELS:
            model.bone(f"wing_{name}_{key}", parent, np.mean(hinge_line(first), axis=0) * (side, 1, 1))
            parent = f"wing_{name}_{key}"
        model.bone(f"head_fin_{name}", "body", place((0.102, 0.020), 0, side))
        model.bone(f"head_fin_{name}_flap", f"head_fin_{name}", flap_line()[0] * (side, 1, 1))
        model.bone(f"pelvic_{name}", "body", place((0.020, 0.420), -0.004, side))
    parent = "body"
    for name, first, _ in TAIL_BONES:
        model.bone(name, parent, place((0, TAIL[first][0] + (0.02 if first == 0 else 0)), TAIL[first][3]))
        parent = name
    model.far["body"] = Mesh()
    model.far["jaw"], model.far["cheeks"] = Mesh(), Mesh()
    for far in (False, True):
        mesh = model.far["body"] if far else body
        add_body(model, far)
        add_dorsal(mesh, far)
        for side, name in ((-1, "left"), (1, "right")):
            add_wing(model, side, far)
            add_eye(mesh, side, far)
            add_head_fin(model, side, far)
            if far:
                model.far[f"pelvic_{name}"] = Mesh()
            add_pelvic(model.far[f"pelvic_{name}"] if far else model.mesh(f"pelvic_{name}"), side, far)
        add_tail(model, far)
    return model


# ---------------------------------------------------------------------------------------------
# Colours

BLACK, SOOT, SLATE, ASH = (33, 33, 38), (22, 22, 27), (58, 59, 66), (92, 94, 101)
WHITE, CREAM, SHADE, DUSK = (238, 239, 238), (222, 223, 222), (196, 201, 204), (74, 77, 84)
# The shoulder patch of the right side: straight front edge along the head, hook pointing back.
PATCH = [(0.013, 0.050), (0.060, 0.049), (0.108, 0.060), (0.140, 0.088), (0.172, 0.103), (0.158, 0.119), (0.126, 0.116), (0.100, 0.121), (0.086, 0.138),
         (0.079, 0.164), (0.066, 0.190), (0.048, 0.197), (0.041, 0.176), (0.036, 0.140), (0.026, 0.104), (0.015, 0.078)]


def within(x, d, polygon):
    """Distance from the edge of a polygon, positive inside."""
    edge, _ = paintkit.polyline_distance(x, d, [*polygon, polygon[0]])
    inside = np.zeros(x.shape, bool)
    for (ax, ay), (bx, by) in zip(polygon, [*polygon[1:], polygon[0]]):
        if ay != by:
            inside ^= ((ay > d) != (by > d)) & (x < (bx - ax) * (d - ay) / (by - ay) + ax)
    return np.where(inside, edge, -edge)


def rim_distance(x, d):
    return paintkit.polyline_distance(np.abs(x), d, OUTLINE)[0]


def paint_top(x, d):
    """Black with the white shoulder patches, paler tips and small pale marks before the dorsal fin."""
    ax, distance = np.abs(x), rim_distance(x, d)
    broad, middle, fine = noise(x * 11 + 7, d * 11, 3), noise(x * 34 + 9, d * 34, 5), noise(x * 95 + 3, d * 95, 7)
    colour = mix(np.broadcast_to(np.array(BLACK, float), (*x.shape, 3)), SLATE, 0.42 * step(0.35, 0.80, broad))
    # the dome of the body and the thick front of the wings catch light, the furrow between them does not
    colour = mix(colour, SLATE, 0.50 * step(0.085, 0.0, ax) * step(0.10, 0.20, d) * step(0.42, 0.30, d))
    front = np.interp(ax, [0.133, 0.255, 0.385, 0.5], [0.150, 0.180, 0.230, 0.300])
    colour = mix(colour, SLATE, 0.45 * step(0.050, 0.0, np.abs(d - front)) * step(0.13, 0.20, ax))
    furrow = np.abs(ax - np.interp(d, [0.10, 0.25, 0.40], [0.128, 0.112, 0.040]))
    colour = mix(colour, SOOT, 0.60 * step(0.026, 0.0, furrow) * step(0.13, 0.20, d) * step(0.43, 0.38, d))
    colour = mix(colour, SOOT, 0.55 * step(0.030, 0.004, distance) * step(0.20, 0.26, d))
    colour = mix(colour, SLATE, 0.22 * step(0.60, 0.85, fine))
    # tips
    pale = step(0.400, 0.470, ax + 0.055 * (middle - 0.5) - 0.9 * np.maximum(0, d - np.interp(ax, [0.385, 0.5], [0.232, 0.300])))
    colour = mix(colour, (176, 182, 187), 0.85 * pale)
    # shoulder patches, not quite alike, with frayed edges
    lean = np.where(x > 0, 0.004, -0.002)
    depth = within(ax + lean * step(0.10, 0.18, d), d, PATCH) + 0.009 * (middle - 0.5) + 0.004 * (fine - 0.5)
    colour = mix(colour, (120, 124, 130), 0.8 * step(-0.0050, 0.0002, depth))
    white = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), SHADE, 0.55 * step(0.45, 0.9, middle) + 0.35 * step(0.16, 0.20, d))
    colour = mix(colour, white, step(0.0002, 0.0045, depth))
    # Two pale streaks beside the dorsal fin.
    streak, _ = paintkit.polyline_distance(ax, d, [(0.020, 0.405), (0.034, 0.386)])
    colour = mix(colour, (170, 174, 178), 0.75 * step(0.0062, 0.0025, streak))
    # the pale line of the upper lip, broken in the middle
    return mix(colour, ASH, 0.45 * step(0.006, 0.0, np.abs(d - np.interp(ax, BODY_X, FRONT) - 0.004)) * step(0.10, 0.08, ax))


GILLS = [0.113, 0.139, 0.164, 0.188, 0.211]
BLOTCHES = [(-0.036, 0.262, 0.0150, 0.0085, 0.5), (-0.021, 0.284, 0.0085, 0.0150, 0.3), (0.013, 0.268, 0.0065, 0.0100, -0.3), (0.036, 0.284, 0.0175, 0.0095, -0.7),
            (0.051, 0.264, 0.0080, 0.0130, 0.3), (0.004, 0.305, 0.0125, 0.0075, 0.4), (-0.047, 0.292, 0.0065, 0.0100, -0.2), (-0.010, 0.331, 0.0065, 0.0095, 0.1),
            (0.024, 0.318, 0.0065, 0.0110, 0.5), (0.071, 0.286, 0.0055, 0.0085, 0.1)]


def paint_under(x, d):
    """White, with the charcoal hind margin, the black round the mouth, five pairs of gill slits and the blotches that tell mantas apart."""
    ax, distance = np.abs(x), rim_distance(x, d)
    broad, middle, fine = noise(x * 9 + 2, d * 9, 13), noise(x * 38, d * 38, 15), noise(x * 95, d * 95, 17)
    colour = mix(np.broadcast_to(np.array(WHITE, float), (*x.shape, 3)), SHADE, 0.35 * broad)
    colour = mix(colour, SHADE, 0.65 * step(0.024, 0.0, np.abs(ax - np.interp(d, [0.05, 0.20, 0.42], [0.128, 0.128, 0.050]))) * step(0.06, 0.12, d))
    # hind margin: from the tips to the vent, blackest at its frayed front
    trail = np.interp(ax, [0.0, *(b for b in BODY_X[1:]), *(s[1][0] for s in SPAN)], [0.455, *BACK[1:], *(s[1][1] for s in SPAN)])
    wide = np.interp(ax, [0.0, 0.03, 0.08, 0.16, 0.26, 0.36, 0.42, 0.47], [0.060, 0.082, 0.098, 0.094, 0.076, 0.052, 0.050, 0.060])
    margin = wide - (trail - d) + 0.018 * (middle - 0.5) + 0.010 * (fine - 0.5)
    band = mix(np.broadcast_to(np.array((52, 54, 61), float), (*x.shape, 3)), (112, 116, 123), 0.75 * step(0.030, 0.095, margin))
    band = mix(band, SLATE, 0.3 * step(0.5, 0.9, middle))
    colour = mix(colour, (138, 142, 148), 0.7 * step(-0.012, 0.0, margin))
    colour = mix(colour, band, step(-0.001, 0.007, margin))
    colour = mix(colour, CREAM, 0.7 * step(0.020, 0.010, ax) * step(0.36, 0.385, d))     # the pale root of the tail
    colour = mix(colour, DUSK, 0.85 * step(0.012, 0.004, distance) * step(0.12, 0.16, ax))
    # black lips, running back at the corners of the mouth
    lips = np.interp(ax, [0, 0.045, 0.070, 0.090, 0.112, 0.135], [0.019, 0.021, 0.036, 0.064, 0.080, 0.066]) - d + 0.010 * (middle - 0.5)
    colour = mix(colour, (118, 122, 128), 0.7 * step(-0.010, 0.0, lips))
    colour = mix(colour, BLACK, step(-0.001, 0.005, lips))
    for i, cd in enumerate(GILLS):
        inner, outer = 0.056 - 0.002 * i, 0.121 - 0.005 * i
        slit, _ = paintkit.polyline_distance(ax, d, [(inner, cd + 0.007), ((inner + outer) / 2, cd + 0.001), (outer, cd - 0.004)])
        colour = mix(colour, (176, 182, 187), 0.9 * step(0.0105, 0.0045, slit))
        colour = mix(colour, (70, 73, 80), step(0.0042, 0.0022, slit))
    # the black patch behind the last slit, larger on one side
    for sign, long, deep in ((1, 0.030, 0.019), (-1, 0.022, 0.014)):
        spot = 1 - np.hypot((x - sign * 0.082) / long, np.minimum(d - 0.213, 0) / 0.004 + np.maximum(d - 0.213, 0) / deep) + 0.8 * (middle - 0.5)
        colour = mix(colour, BLACK, step(0.0, 0.22, spot))
    for cx, cd, a, b, turned in BLOTCHES:
        u, v = (x - cx) * np.cos(turned) + (d - cd) * np.sin(turned), (d - cd) * np.cos(turned) - (x - cx) * np.sin(turned)
        colour = mix(colour, (40, 41, 47), step(0.0, 0.20, 1 - np.hypot(u / a, v / b) + 0.7 * (middle - 0.5) + 0.3 * (fine - 0.5)))
    return mix(colour, (150, 136, 134), 0.7 * step(1.2, 0.7, np.hypot(x / 0.006, (d - 0.385) / 0.014)))


def paint_front(attrs):
    """The upper lip and the cheeks are black; below the mouth the white of the belly comes close in the middle."""
    x, y = attrs[..., 0], attrs[..., 1]
    colour = mix(np.broadcast_to(np.array(BLACK, float), (*x.shape, 3)), SLATE, 0.40 * step(0.004, 0.016, y) + 0.25 * noise(x * 60, y * 60, 23))
    lip = y - np.interp(x, BODY_X[:4], ARCH)
    colour = mix(colour, ASH, 0.45 * step(0.0045, 0.0015, np.abs(lip - 0.0045)) * step(0.092, 0.080, x))
    colour = mix(colour, SOOT, step(0.0028, 0.0008, np.abs(lip)) * step(0.094, 0.086, x))
    return mix(colour, SHADE, 0.35 * step(-0.010, -0.015, y) * step(0.060, 0.030, x))


def paint_mouth(attrs, floor=False):
    """Pale behind the lips, darker inwards, with the combs of the gill plates."""
    x, deep = attrs[..., 0], attrs[..., 1]
    colour = ramp(deep, [0.0, 0.008, 0.016, 0.045, 0.10], [(54, 54, 60), (126, 124, 128), (150, 146, 148), (92, 84, 88), (36, 30, 36)])
    comb = (np.floor(x * W * 1.4) % 2 == 0) & (deep > 0.040)
    colour = mix(colour, (116, 104, 106), 0.45 * comb * step(0.10, 0.06, deep))
    return colour * (1.0 if floor else 0.85)


def paint_head_fin(attrs):
    """Black, with a white edge at the tip and a pale streak on the inner side."""
    along, share = attrs[..., 0], attrs[..., 1]
    speck = noise(along * 14, share * 9, 27)
    colour = mix(np.broadcast_to(np.array(BLACK, float), (*along.shape, 3)), SLATE, 0.45 * speck + 0.25 * step(0.30, 0.0, np.minimum(share, 1 - share)))
    inner = step(0.17, 0.10, np.abs(share - 0.74))
    colour = mix(colour, (188, 192, 195), 0.75 * inner * step(0.35, 0.45, along + 0.2 * (speck - 0.5)) * step(0.72, 0.62, along))
    return mix(colour, (204, 208, 210), 0.9 * step(0.915, 0.965, along + 0.05 * (speck - 0.5)))


def paint_flap(attrs):
    along, v = attrs[..., 0], attrs[..., 1]
    colour = mix(np.broadcast_to(np.array((44, 45, 51), float), (*along.shape, 3)), ASH, 0.45 * noise(along * 9, v * 4, 29))
    return mix(colour, (186, 190, 193), 0.85 * step(0.80, 0.93, np.maximum(v, along - 0.02)))


def paint_eye(attrs):
    """A large dark eye with a pale ring in black skin."""
    a, b = attrs[..., 0], attrs[..., 1]
    r = np.hypot(a, b)
    colour = ramp(r, [0.9, 1.15, 1.45, 1.9], [(46, 47, 54), (62, 64, 71), (44, 45, 51), BLACK])
    colour = np.where((r < 1.02)[..., None], (94, 99, 107), colour)
    colour = np.where((r < 0.84)[..., None], (58, 50, 46), colour)
    colour = np.where((np.hypot(a, b * 1.1) < 0.58)[..., None], (10, 10, 14), colour)
    colour = np.where((b > 0.70)[..., None] & (r < 1.0)[..., None], (40, 41, 47), colour)
    return np.where((np.maximum(np.abs(a + 0.26), np.abs(b - 0.30)) < 0.14)[..., None], (214, 222, 228), colour)


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    for name, painter in (("top", paint_top), ("under", paint_under)):
        mask = paintkit.coverage([face for face in faces if face.island == name], WIDTH, HEIGHT) > 0
        seen = painter((xs - LAYOUT[name][0]) / (W * DENSITY) - 0.5, (ys - LAYOUT[name][1]) / (W * DENSITY))
        colour[mask] = seen[mask]
        alpha |= mask
    dark = lambda a, tone: np.broadcast_to(np.array(tone, float), (*a.shape[:2], 3))
    painters = {
        "front": paint_front, "palate": paint_mouth, "floor": lambda a: paint_mouth(a, True), "throat": lambda a: dark(a, (20, 16, 20)), "head_fin": paint_head_fin,
        "flap": paint_flap, "eye": paint_eye,
        "dorsal": lambda a: mix(mix(dark(a, BLACK), SLATE, 0.6 * noise(a[..., 0] * 150, a[..., 1] * 150, 33)), ASH, 0.5 * step(0.024, 0.030, a[..., 1])),
        "pelvic": lambda a: mix(dark(a, CREAM), DUSK, 0.8 * step(0.445, 0.470, a[..., 1])),
        "tail": lambda a: mix(mix(dark(a, BLACK), SLATE, 0.5 * noise(a[..., 0] * 90, a[..., 1] * 2, 35)), ASH, 0.35 * step(0.0, -1.0, a[..., 1]) * step(0.60, 0.45, a[..., 0]))}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    return paintkit.bleed(colour, alpha, 1)


# ---------------------------------------------------------------------------------------------
# Animations

def turn(axis, angle):
    x, y, z = unit(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def degrees(matrix):
    """The rotation as Bedrock writes it, for bones turned in the order Z, Y, X with X and Y negated."""
    return np.degrees([-np.arctan2(matrix[2, 1], matrix[2, 2]), np.arcsin(np.clip(matrix[2, 0], -1, 1)), np.arctan2(matrix[1, 0], matrix[0, 0])])


def hinge_line(s):
    lead, trail, *_ = SPAN[s]
    return place(lead, rim(lead[0])), place(trail, rim(lead[0]))


def flap_line():
    ends = []
    for at in (FLAP[0][0], FLAP[-1][0]):
        centre, _, high = fin_frame(at)
        ends.append(centre - (0, 0.96 * high, 0))
    return ends


def both(clip, bone, rotation):
    """The same movement on both sides; `rotation` is that of the right one."""
    clip.rotate(bone.format("right"), rotation)
    clip.rotate(bone.format("left"), lambda phase: np.asarray(rotation(phase)) * (1, -1, -1))


def beat(clip, angles):
    """`angles(phase)` says by how many degrees each panel is raised against the one before."""
    for index, (key, first, *_) in enumerate(PANELS):
        lead, trail = hinge_line(first)
        both(clip, "wing_{}_" + key, lambda phase, i=index, axis=trail - lead: degrees(turn(axis, np.radians(angles(phase)[i]))))


def stroke(phase, amplitudes, means, lag):
    return [m + a * animkit.sine(phase, 1, lag * i) for i, (a, m) in enumerate(zip(amplitudes, means))]


def trail_tail(clip, amplitudes, lag=40, start=200):
    for index, amplitude in enumerate(amplitudes):
        clip.rotate(f"tail_{index + 1}", lambda phase, a=amplitude, i=index: (a * animkit.sine(phase, 1, start + lag * i), 0.6 * a * animkit.sine(phase, 1, 90 + lag * i), 0))


def animations():
    clips = {}

    # Gliding with small, slow beats; it can never rest.
    idle = animkit.Clip(5.0, 40)
    beat(idle, lambda phase: stroke(phase, (6.0, 7.0, 9.0), (1.0, 2.0, 5.0), 40))
    idle.track("body", "position", lambda phase: (0, 0.7 * animkit.sine(phase, 1, 190), 0))
    idle.rotate("body", lambda phase: (0.7 * animkit.sine(phase, 1, 100), 0, 0))
    trail_tail(idle, (0.8, 0.8, 1.0, 1.4, 1.8))
    both(idle, "head_fin_{}", lambda phase: (1.0 * animkit.sine(phase, 1, 60), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(3.2, 40)
    beat(swim, lambda phase: stroke(phase, (13.0, 14.0, 16.0), (1.5, 3.0, 7.0), 38))
    swim.track("body", "position", lambda phase: (0, 1.8 * animkit.sine(phase, 1, 190), 0))
    swim.rotate("body", lambda phase: (1.6 * animkit.sine(phase, 1, 100), 0, 0))
    trail_tail(swim, (1.6, 1.4, 1.8, 2.2, 2.6))
    both(swim, "head_fin_{}", lambda phase: (1.2 * animkit.sine(phase, 1, 60), 0, 0))
    both(swim, "pelvic_{}", lambda phase: (2 * animkit.sine(phase, 1, 250), 0, 0))
    clips["swim"] = swim

    dart = animkit.Clip(1.0, 32)
    beat(dart, lambda phase: stroke(phase, (18.0, 18.0, 20.0), (1.0, 2.0, 5.0), 42))
    dart.track("body", "position", lambda phase: (0, 2.4 * animkit.sine(phase, 1, 190), 0))
    dart.rotate("body", lambda phase: (2.6 * animkit.sine(phase, 1, 100), 0, 0))
    trail_tail(dart, (2.4, 2.0, 2.4, 3.0, 3.4))
    clips["dart"] = dart

    # On land it lies on its belly. The wings hang to the ground, rise with effort and fall back; the mouth labours.
    flop = animkit.Clip(5.0, 50)

    def heave(phase, late=0.0):
        rise, fall = np.clip((phase - late) / 0.36, 0, 1), np.clip((phase - late - 0.38) / 0.16, 0, 1)
        return rise * rise * (3 - 2 * rise) * (1 - fall * fall * (3 - 2 * fall))
    beat(flop, lambda phase: [-6.5 + 11 * heave(phase, 0.02), -3.5 + 7 * heave(phase, 0.08), 3.0 - 9 * heave(phase, 0.0) + 14 * heave(phase, 0.16)])
    flop.rotate("body", lambda phase: (-0.8 * heave(phase, 0.04), 0, 0))
    flop.rotate("jaw", lambda phase: (2.0 + 5.0 * max(0.0, animkit.sine(phase, 2, 200)), 0, 0))
    for index, (rest, lift) in enumerate(((-7.0, 3.0), (-4.0, 3.0), (2.0, 2.0), (4.0, 1.5), (3.0, 1.5))):
        flop.rotate(f"tail_{index + 1}", lambda phase, r=rest, a=lift, i=index: (r + a * heave(phase, 0.04 + 0.03 * i), 1.5 * animkit.sine(phase, 1, 40 * i), 0))
    clips["flop"] = flop

    # Filtering plankton: the mouth stands wide open and the head fins, unrolled, lead the water to it.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (JAW_DOWN, 0, 0))
    gape.hold("cheeks", "scale", (1, FOLD, 1))
    near, tip = flap_line()
    both(gape, "head_fin_{}", lambda phase: (14, 0, 6))
    both(gape, "head_fin_{}_flap", lambda phase: degrees(turn(near - tip, np.radians(150))))
    clips["gape"] = gape
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    faces = model.faces()
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts, at {np.argwhere(count > 1)[:5].tolist()}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    ray = build()
    print(f"{len(ray.faces())} faces, {ray.far_faces()} from afar")
    if not args.layout:
        check_layout(ray)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", ray.json(bounds=(8, 4, 0.3)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(ray) if args.layout else paint(ray)))
