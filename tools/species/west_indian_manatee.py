"""West Indian manatee (Trichechus manatus): model, texture and animations. The sexes look alike.

    python tools/species/west_indian_manatee.py            writes the three asset files
    python tools/species/west_indian_manatee.py --layout   writes a texture that shows the layout instead

An animal of 300 cm at real size: 16 units to the block, so 48 units from the snout to the rear edge of the paddle.
Proportions are shares of that length, `d` behind the snout and `y` above the ground. They follow swimming animals
photographed from the side, from above and from ahead.

The skin is one loft from the muzzle to the round tail: its cross-section turns from an ellipse into a flat lens. Both
flanks have texels of their own behind the head, since algae and scars never lie alike on both sides; the head is
mirrored and a little finer. The flippers are thick arms with an elbow, not blades.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, step

NAME = "west_indian_manatee"
WIDTH, HEIGHT = 512, 512
DENSITY, HEAD_DENSITY, EYE_DENSITY = 10.0, 13.0, 18.0  # texels per unit
LENGTH = 48.0
JOINTS = (0.145, 0.500, 0.660, 0.775)  # head | body | rear | tail | paddle
GAPE = 24

# The muzzle, ring by ring from the middle of its upper side to the edge of the upper lip: half width, height, place
# behind the snout. The last ring lies in the crease between the muzzle and the cheek and ends at the corner of the mouth.
MUZZLE = [
    [(0, .1410, .0120), (.0125, .1398, .0118), (.0235, .1335, .0108), (.0300, .1215, .0085), (.0345, .1070, .0080), (.0375, .0915, .0100), (.0325, .0775, .0150)],
    [(0, .1500, .0270), (.0140, .1487, .0270), (.0262, .1412, .0270), (.0345, .1268, .0265), (.0402, .1085, .0265), (.0432, .0895, .0275), (.0385, .0735, .0300)],
    [(0, .1552, .0455), (.0158, .1537, .0458), (.0295, .1455, .0465), (.0385, .1300, .0475), (.0432, .1105, .0490), (.0446, .0910, .0505), (.0400, .0755, .0520)],
    [(0, .1592, .0570), (.0172, .1572, .0585), (.0318, .1488, .0615), (.0402, .1335, .0645), (.0428, .1140, .0675), (.0420, .0965, .0695), (.0395, .0850, .0705)]]
THROAT = [(.0250, .0560, .0705), (0, .0505, .0705)]  # below the corner of the mouth
# The front of the muzzle: middle of the snout, middle, notch of the lip; and the bulge of each half of the lip.
SNOUT = [(0, .1285, .0045), (0, .0965, .0008), (0, .0815, .0060)]
LOBE = (.0185, .0980, .0000)
# Behind the head: height of back and underside, half width.
OUTLINE = [
    (0.0880, 0.1700, 0.0460, 0.0520), (0.1150, 0.1810, 0.0405, 0.0610), (0.1450, 0.1910, 0.0335, 0.0700), (0.1800, 0.2030, 0.0240, 0.0850),
    (0.2250, 0.2150, 0.0140, 0.1020), (0.2900, 0.2265, 0.0062, 0.1175), (0.3600, 0.2325, 0.0042, 0.1255), (0.4300, 0.2325, 0.0042, 0.1265),
    (0.5000, 0.2260, 0.0070, 0.1210), (0.5800, 0.2085, 0.0165, 0.1060), (0.6600, 0.1795, 0.0340, 0.0835), (0.7200, 0.1520, 0.0510, 0.0640),
    (0.7750, 0.1255, 0.0640, 0.0550), (0.8150, 0.1130, 0.0690, 0.0725), (0.8550, 0.1055, 0.0710, 0.0980), (0.9000, 0.0995, 0.0735, 0.1130),
    (0.9350, 0.0955, 0.0765, 0.1090), (0.9650, 0.0920, 0.0795, 0.0900), (0.9860, 0.0885, 0.0825, 0.0610)]
RIM = [(0, 1.0), (.0125, .9996), (.0250, .9985), (.0360, .9965), (.0440, .9935)]  # rear edge of the paddle: half width, place
RIM_HEIGHT = 0.0855
FACE_RINGS = len(MUZZLE)  # those in front of the cheek
CORNER = FACE_RINGS - 1   # ring at the corner of the mouth

# Cross-sections: half width and depth below the back, as shares, of the points from the back to the belly.
CHEEK = np.array([(0, 0), (.34, .025), (.68, .120), (.91, .270), (1, .430), (1, .575), (.90, .725), (.55, .940), (0, 1)])
TRUNK = np.array([(0, 0), (.40, .040), (.73, .150), (.94, .320), (1, .515), (.93, .705), (.74, .865), (.42, .970), (0, 1)])
LENS = np.array([(0, 0), (.32, .035), (.62, .150), (.86, .330), (1, .500), (.86, .670), (.62, .850), (.32, .965), (0, 1)])
POINTS, ANCHOR, LIP = 9, 4, 6

EYE_AT, EYE = (0.0900, 0.1350), (0.62, 0.50)  # place; half axes with the lids, in units
NOSTRIL = (0.0098, 0.1345)                    # half distance, height
SHOULDER = (0.215, 0.062)
JAW_AT = (0.0215, 0.0330, 0.0520, 0.0705, 0.0860)
CHIN = [(0.0215, 0.0640), (0.0330, 0.0565), (0.0520, 0.0520), (0.0705, 0.0505), (0.0880, 0.0480)]

LAYOUT = {"right": (3, 3), "left": (3, 190), "skin": (418, 3), "face": (420, 150), "eye": (420, 235), "jaw": (420, 270), "floor": (420, 330),
          "chin": (470, 330), "arm": (3, 380), "arm_under": (110, 380), "mouth": (480, 235), "wall": (494, 235), "lip": (480, 249)}
PATCH = 10  # side of the plain patches


def z(d):
    return (d - 0.5) * LENGTH


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Skin

outline = Profile(("top", "bot", "w"), OUTLINE)


def section(d):
    """Half ring across the body behind the corner of the mouth, in units."""
    top, bot, w = (float(outline(name, d)) for name in ("top", "bot", "w"))
    shape = CHEEK + (TRUNK - CHEEK) * step(0.088, 0.200, d)
    shape = shape + (LENS - shape) * step(0.70, 0.83, d)
    return np.stack([shape[:, 0] * w, top - shape[:, 1] * (top - bot), np.full(POINTS, d - 0.5)], axis=1) * LENGTH


def muzzle_section(i):
    """As far as the lip; then it goes on as the palate, or at the corner of the mouth as the throat."""
    ring = [tuple(p) for p in MUZZLE[i]]
    x, y, d = ring[LIP]
    ring += THROAT if i == CORNER else [(0.52 * x, y + 0.010, d + 0.002), (0, y + 0.012, d + 0.002)]
    return (np.array(ring) - (0, 0, 0.5)) * LENGTH


def rim():
    """The skin ends in the edge of the paddle, where upper and lower side meet."""
    half = [(x, RIM_HEIGHT + (0.0004 if n < 4 else 0), d) for n, (x, d) in enumerate(RIM)]
    return (np.array(half + [(x, 2 * RIM_HEIGHT - y, d) for x, y, d in half[-2::-1]]) - (0, 0, 0.5)) * LENGTH


RINGS = [muzzle_section(i) for i in range(FACE_RINGS)] + [section(row[0]) for row in OUTLINE] + [rim()]
STATIONS = np.array([ring[ANCHOR, 2] / LENGTH + 0.5 for ring in RINGS])
RING_JOINTS = [int(np.argmin(np.abs(STATIONS - joint))) for joint in JOINTS]
# Head and body lie apart on the texture, so the ring between them is there twice.
SPLIT = RING_JOINTS[0] + 1
SOURCE = [*range(SPLIT), *range(SPLIT - 1, len(RINGS))]
LOFT = Loft([RINGS[i] for i in SOURCE], 1.0, anchor=ANCHOR)


def lay_out():
    """Places the unrolled skin on the texture; returns by how much the left flank lies lower than the right one."""
    for part, name, density in ((slice(0, SPLIT), "skin", HEAD_DENSITY), (slice(SPLIT, None), "right", DENSITY)):
        flats = [flat * density for flat in LOFT.flat[part]]
        # the palate shows a patch, so its places take no room
        shown = [f[:LIP + 1] if part.start is not None and part.start + n < CORNER else f for n, f in enumerate(flats)]
        shift = np.array(LAYOUT[name]) - np.concatenate(shown).min(axis=0)
        LOFT.flat[part] = [flat + shift for flat in flats]
    return np.array(LAYOUT["left"]) - LAYOUT["right"]


LEFT_SHIFT = lay_out()
# The painter counts the way round the muzzle as if the lower jaw belonged to it.
LIP_SHARE = float(Loft.share(RINGS[CORNER])[LIP])
for n in range(CORNER):
    LOFT.girth[n] = LOFT.girth[n] / LOFT.girth[n][LIP] * LIP_SHARE

LIPS = np.array([ring[LIP] for ring in RINGS[:FACE_RINGS]]) / LENGTH + (0, 0, 0.5)  # half width, height, place


def beside(d, y):
    """Point of the flank at a height."""
    ring = ring_at(d)
    k = float(np.interp(-y * LENGTH, -ring[:, 1], range(POINTS)))
    return np.array([np.interp(k, range(POINTS), ring[:, 0]), y * LENGTH, np.interp(k, range(POINTS), ring[:, 2])])


def ring_at(d):
    """The cross-section between two rings."""
    n = float(np.interp(d, STATIONS, np.arange(len(STATIONS))))
    i = min(int(n), len(RINGS) - 2)
    return RINGS[i] * (1 - n + i) + RINGS[i + 1] * (n - i)


def patch(name, count):
    x, y = np.array(LAYOUT[name]) + 2
    return [(x, y), (x + PATCH - 4, y), (x + PATCH - 4, y + PATCH - 4), (x, y + PATCH - 4)][:count]


# ---------------------------------------------------------------------------------------------
# Head

def face_uv(p):
    """The front of the muzzle leans back above and below, so its texture is unrolled over that curve."""
    y = p[1] / LENGTH
    px, py = LAYOUT["face"]
    return px + 1 + p[0] * HEAD_DENSITY, py + 1 + (0.1425 - y - 0.35 * max(0.0, y - 0.1285) + 0.0050) * LENGTH * HEAD_DENSITY


def face_on(mesh, points, side, outward=(0, 0, -1), borrowed=False):
    mesh.add([np.asarray(p) * (side, 1, 1) for p in points], [face_uv(p) for p in points], outward=outward, island="face",
             attrs=[tuple(np.asarray(p) / LENGTH) for p in points], mirrored=side < 0 or borrowed)


def add_face(mesh, far=False):
    """Closes the skin in front of its first ring. Two broad lobes hang down on either side of a groove."""
    p = RINGS[0]
    m0, m1, m2 = ((np.array(point) - (0, 0, 0.5)) * LENGTH for point in SNOUT)
    lobe = (np.array(LOBE) - (0, 0, 0.5)) * LENGTH
    faces = [(p[0], p[1], p[2], m0), (m0, p[2], p[3]), (m0, p[3], lobe, m1), (p[3], p[4], lobe), (lobe, p[4], p[5]), (lobe, p[5], p[6]), (m1, lobe, p[6], m2)]
    if far:
        faces = [(p[0], p[2], p[4], m0), (m0, p[4], p[6], m2)]
    for side in (1, -1):
        for points in faces:
            face_on(mesh, points, side, borrowed=far)


def eye_place():
    d, y = EYE_AT
    spot = beside(d, y)
    along, up = unit(beside(d + 0.010, y) - beside(d - 0.010, y)), unit(beside(d, y + 0.008) - beside(d, y - 0.008))
    normal = unit(np.cross(up, along))
    normal = normal if normal[0] > 0 else -normal
    corner = np.array(LAYOUT["eye"]) + np.array(EYE) * EYE_DENSITY + 1

    def place(share, angle, height):
        a, b = EYE[0] * share * np.cos(angle), EYE[1] * share * np.sin(angle)
        return spot + a * along + b * up + (0.20 * height - 0.05) * normal, corner + EYE_DENSITY * np.array([a, -b]), (a / EYE[0], b / EYE[1])
    return place


def add_eye(mesh, count=6):
    """A low mound of wrinkled skin with the tiny eye on top."""
    place = eye_place()
    angles = 2 * np.pi * np.arange(count) / count
    outer, top = [place(1.0, a, 0) for a in angles], [place(0.52, a, 1) for a in angles]
    faces = [[outer[j], outer[(j + 1) % count], top[(j + 1) % count], top[j]] for j in range(count)]
    faces += [[top[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
    normal = frame_of([outer[j][0] for j in (0, 2, 4)])[1]
    normal = normal * np.sign(normal[0])
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for face in faces:
            mesh.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)


def jaw_rings():
    """Half rings of the lower jaw: middle of its upper side, lip, side, edge below, middle of its underside. It is a
    round lump that sits behind and under the upper lip; the last ring lies within the throat."""
    rings = []
    for d in JAW_AT:
        lip = float(np.interp(d, LIPS[:, 2], LIPS[:, 1])) + 0.0045 * step(0.0705, 0.050, d) + 0.0035 * step(0.040, 0.022, d)  # the upper lip hangs over it
        bot = float(np.interp(d, *np.array(CHIN).T)) + (0.010 if d > 0.071 else 0)
        wide = float(np.interp(d, [0.0215, 0.0330, 0.0520, 0.0705, 0.0860], [0.0230, 0.0318, 0.0372, 0.0390, 0.0300]))
        high = lip - bot
        rings.append(np.array([(0, lip - 0.001, d), (wide, lip, d), (wide * (0.99 - 0.13 * step(0.052, 0.0705, d)), lip - 0.42 * high, d), (wide * 0.62, bot + 0.10 * high, d), (0, bot, d)]) * LENGTH - (0, 0, LENGTH / 2))
    return rings


def add_jaw(mesh):
    rings = jaw_rings()
    start = rings[0][0, 2]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a, b in zip(rings, rings[1:]):
            inside = (0, (a[:, 1].mean() + b[:, 1].mean()) / 2, (a[0, 2] + b[0, 2]) / 2)
            for island, first, last in (("floor", 0, 1), ("jaw", 1, 4)):
                px, py = LAYOUT[island]
                for k in range(first, last):
                    corners = [(a, k), (b, k), (b, k + 1), (a, k + 1)]
                    uvs, attrs = [], []
                    for ring, m in corners:
                        way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ring[first:last + 1], axis=0), axis=1))])
                        uvs.append((px + 1 + (ring[0, 2] - start) * HEAD_DENSITY, py + 1 + way[m - first] * HEAD_DENSITY))
                        attrs.append((*ring[m], ring[0, 2] - start, way[m - first], way[-1]))
                    mesh.add([ring[m] * flip for ring, m in corners], uvs, outward=(0, 1, 0) if island == "floor" else None, inside=None if island == "floor" else inside,
                             island=island, attrs=attrs, mirrored=side < 0)
        px, py = LAYOUT["chin"]
        ring = rings[0]
        for points in ((ring[0], ring[1], ring[2]), (ring[0], ring[2], ring[3], ring[4])):
            mesh.add([p * flip for p in points], [(px + 1 + p[0] * HEAD_DENSITY, py + 1 + (ring[0, 1] + 0.05 - p[1]) * HEAD_DENSITY) for p in points], outward=(0, -0.3, -1),
                     island="chin", attrs=[tuple(p) for p in points], mirrored=side < 0)


# ---------------------------------------------------------------------------------------------
# Flippers: thick arms. Half rings at places along the arm: half width, half thickness. The first lies within the body.

ARM = [(-0.010, 0.0150, 0.0110), (0.030, 0.0255, 0.0165), (0.068, 0.0275, 0.0152), (0.112, 0.0315, 0.0112), (0.150, 0.0290, 0.0068)]
ELBOW = 2  # its ring
ARM_TIP = [(0.167, 0.0190), (0.179, 0.0085)]  # the round end: places of its outer and inner points and their half widths
ARM_SHAPE = [(1, 0), (0.46, 1), (-0.46, 1), (-1, 0)]  # share of half width and thickness across the outer side


def direction(out, down, ahead):
    """Of the right flipper."""
    return unit((out, -down, -ahead))


def frame(way, chord):
    """Columns: along the arm, towards its front edge, away from its outer or upper side."""
    way = unit(way)
    chord = unit(np.asarray(chord, float) - way * np.dot(way, chord))
    return np.stack([way, chord, np.cross(way, chord)], axis=1)


# As built the arms are spread, so that the animal can lie on its belly; every animation lets them hang.
UPPER = frame(direction(0.90, 0.42, -0.05), (0, 0.10, -1))
FORE = frame(direction(0.90, 0.21, 0.16), (0, 0.10, -1))
ROOT = beside(*SHOULDER) - (0.010 * LENGTH, 0, 0)
HINGE = ROOT + ARM[ELBOW][0] * LENGTH * UPPER[:, 0]


def arm_point(s, q, t):
    """A place of the spread arm: along it, across it towards the front edge, out of its plane."""
    if s <= ARM[ELBOW][0]:
        bend = UPPER if s < ARM[ELBOW][0] else (UPPER + FORE) / 2
        return ROOT + LENGTH * (s * UPPER[:, 0] + q * bend[:, 1] + t * bend[:, 2])
    beyond = s - ARM[ELBOW][0]
    return HINGE + LENGTH * (beyond * FORE[:, 0] + (q + 1.4 * beyond ** 2) * FORE[:, 1] + t * FORE[:, 2])  # the hand curves forward


def arm_strips():
    """The rows of points of the outer side, each with its place on the arm and its place on the texture."""
    rows = [([(s, q * w, t * h) for q, t in ARM_SHAPE]) for s, w, h in ARM]
    (outer, wide), (inner, narrow) = ARM_TIP
    rows.append([(outer, wide, 0), (inner, narrow, 0.0006), (inner, -narrow, 0.0006), (outer, -wide, 0)])
    flat = []
    for row in rows:
        points = np.array(row)
        way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points[:, 1:], axis=0).T))])
        flat.append(np.stack([points[:, 0] - ARM[0][0], way - way[-1] / 2 + 0.0380], axis=1) * LENGTH * DENSITY + 1)
    return rows, flat


ARM_ROWS, ARM_FLAT = arm_strips()


def add_arm(upper, fore, sign, only=None, across=(0, 1, 2, 3), far=False):
    """`only` names the rows and `across` the points of a row to use."""
    kept = only or range(len(ARM_ROWS))
    flip = np.array([sign, 1, 1])
    for a, b in zip(kept, kept[1:]):
        mesh = upper if b <= ELBOW else fore
        for i, k in zip(across, across[1:]):
            for island, face in (("arm", 1), ("arm_under", -1)):
                corners = [(a, i), (b, i), (b, k), (a, k)]
                places = [np.array(ARM_ROWS[r][c]) * (1, 1, face) + (0, 0, 0.003 * face * far) for r, c in corners]
                points = [arm_point(*place) for place in places]
                core = np.mean([arm_point(place[0], 0, 0) for place in places], axis=0)
                mesh.add([p * flip for p in points], [ARM_FLAT[r][c] + LAYOUT[island] for r, c in corners], inside=core * flip, island=island,
                         attrs=[tuple(place) for place in places], mirrored=sign < 0 or far)
    if not far:  # a sleeve within the upper arm fills the elbow when it bends
        ring = [ARM_ROWS[ELBOW][c] for c in range(4)]
        s = ARM[ELBOW][0]
        for i in range(3):
            for island, face in (("arm", 1), ("arm_under", -1)):
                outer = [arm_point(s, ring[c][1], face * ring[c][2]) for c in (i, i + 1)]
                inner = [arm_point(s - 0.013, 0.74 * ring[c][1], face * 0.74 * ring[c][2]) for c in (i + 1, i)]
                uvs = [ARM_FLAT[ELBOW][c] + LAYOUT[island] + (shift, 0) for c, shift in ((i, 0), (i + 1, 0), (i + 1, 5), (i, 5))]
                fore.add([p * flip for p in (*outer, *inner)], uvs, inside=arm_point(s - 0.007, 0, 0) * flip, island=island, mirrored=True)


# ---------------------------------------------------------------------------------------------

def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle_of = lambda d: (0.0, float(outline("top", d) + outline("bot", d)) / 2 * LENGTH, z(d))
    model.bone("root", None, (0, middle_of(0.40)[1], 0))
    body = model.bone("body", "root", middle_of(0.36))
    head = model.bone("head", "body", middle_of(JOINTS[0]))
    meshes = [body] + [model.bone(name, parent, middle_of(d)) for name, parent, d in zip(("rear", "tail", "paddle"), ("body", "rear", "tail"), JOINTS[1:])]
    corner = RINGS[CORNER][LIP]
    jaw = model.bone("jaw", "head", (0, corner[1], corner[2]))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"flipper_{side}", "body", ROOT * (sign, 1, 1))
        model.bone(f"flipper_{side}_tip", f"flipper_{side}", HINGE * (sign, 1, 1))

    for i, k, side, points, flat, attrs in LOFT.quads(range(SPLIT - 1)):
        if i < CORNER and k >= LIP:  # palate and back of the mouth
            island = "wall" if i == CORNER - 1 else "lip" if k == LIP or i == 0 else "mouth"
            head.add(points, patch(island, 4), outward=(0, -1, -0.3), island=island, mirrored=side < 0)
        else:
            head.add(points, flat, inside=(0, LOFT.rings[i][[0, LIP], 1].mean(), np.mean([p[2] for p in points]) + (0.03 * LENGTH if i < 2 else 0)), island="skin", attrs=attrs, mirrored=side < 0)
    add_face(head)
    add_eye(head)
    add_jaw(jaw)

    joints = [SPLIT, *(joint + 1 for joint in RING_JOINTS[1:]), len(LOFT.rings) - 1]
    for mesh, first, last in zip(meshes, joints, joints[1:]):
        for i, _, side, points, flat, attrs in LOFT.quads(range(first, last)):
            if side < 0:
                flat, attrs = [uv + LEFT_SHIFT for uv in flat], [(-a[0], *a[1:]) for a in attrs]
            mesh.add(points, flat, inside=(0, LOFT.rings[i][:, 1].mean(), np.mean([p[2] for p in points])), island="right" if side > 0 else "left", attrs=attrs)
        # A sleeve inside each joint moves with the hind part and fills the gap that opens when the joint bends.
        ring = LOFT.rings[first]
        centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
        reach = 0.26 * (ring[0, 1] - ring[-1, 1])
        ahead = ring_at(ring[0, 2] / LENGTH + 0.5 - reach / LENGTH)
        inner = (ahead - centre) * (0.88, 0.84, 1) + centre
        for k in range(POINTS - 1):
            for side in (1, -1):
                flat = [LOFT.flat[first][m] + (shift, 0) + (LEFT_SHIFT if side < 0 else 0) for m, shift in ((k, DENSITY * reach), (k, 0), (k + 1, 0), (k + 1, DENSITY * reach))]
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])], flat, inside=centre, island="right" if side > 0 else "left", mirrored=True)

    for side, sign in (("left", -1), ("right", 1)):
        add_arm(model.mesh(f"flipper_{side}"), model.mesh(f"flipper_{side}_tip"), sign)

    eye = eye_place()
    model.add_far(LOFT, np.zeros(2), {"head": (0, SPLIT - 1), "body": (joints[0], joints[1]), "rear": (joints[1], joints[2]), "tail": (joints[2], joints[3]), "paddle": (joints[3], joints[4])},
                  mouth=CORNER, lip=LIP, eye=[eye(0.8, a, 0.8)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw", "flipper_left", "flipper_right", "flipper_left_tip", "flipper_right_tip"), tolerance=0.011)
    add_face(model.far["head"], far=True)
    for name, first in zip(("body", "rear", "tail", "paddle"), joints):  # a coarse sleeve keeps the joints closed from afar too
        ring, back = LOFT.rings[first], ring_at(LOFT.rings[first][0, 2] / LENGTH + 0.5 - 0.025)
        for k, m in ((0, 3), (3, 8)):
            for sign in (1, -1):
                centre = np.array([0, ring[[0, -1], 1].mean(), ring[0, 2]])
                model.far[name].add([((q - centre) * (0.92, 0.92, 1) + centre) * (sign, 1, 1) for q in (back[k], ring[k], ring[m], back[m])],
                                    [LOFT.flat[first][n] + (shift, 0) for n, shift in ((k, 6), (k, 0), (m, 0), (m, 6))], inside=centre, island="right", mirrored=True)
    for side, sign in (("left", -1), ("right", 1)):
        add_arm(model.far[f"flipper_{side}"], model.far[f"flipper_{side}_tip"], sign, only=(0, ELBOW, 4, 5), across=(0, 3), far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the animal, as paintkit.bake reports it.

BACK, FLANK, BELLY = (128, 122, 115), (152, 145, 137), (172, 163, 154)
WARM, COOL, FOLD, LINE = (152, 135, 118), (128, 131, 134), (94, 87, 82), (60, 54, 51)
MUZZLE_TONE, PINK, PALE = (164, 154, 147), (176, 154, 146), (190, 184, 176)
ALGAE, ALGAE_DARK, ALGAE_BROWN = (98, 98, 70), (76, 77, 56), (112, 98, 72)


def noise3(x, y, z_, seed=0):
    """Smooth noise 0..1 in space, so that a pattern runs on over every seam of the texture."""
    layer = np.floor(z_)
    f = z_ - layer
    f = f * f * (3 - 2 * f)
    layer = layer.astype(np.int64)
    return noise(x, y, seed + 31 * layer) * (1 - f) + noise(x, y, seed + 31 * (layer + 1)) * f


def cloud(p, size, seed):
    """Two octaves of noise in space; `size` is the width of its patches along x, y and z."""
    x, y, z_ = (p[..., i] / size[i] for i in range(3))
    return 0.68 * noise3(x, y, z_, seed) + 0.32 * noise3(x * 2.3, y * 2.3, z_ * 2.3, seed + 1)


def creases(p, size, seed):
    """Lines 0..1 where a cloud passes its middle: a net of soft wrinkles."""
    return step(0.085, 0.0, np.abs(cloud(p, size, seed) - 0.5)) ** 1.5


def tint(p, t):
    """The plain hide with its mottling and wrinkles; `p` is the place in units."""
    colour = paintkit.ramp(t, [0, 0.32, 0.62, 0.90, 1.0], [BACK, BACK, FLANK, BELLY, BELLY])
    spots = cloud(p, (3.4, 3.0, 4.2), 11)
    colour = mix(colour, WARM, 0.60 * step(0.52, 0.74, spots))
    colour = mix(colour, COOL, 0.60 * step(0.46, 0.26, spots))
    colour = colour * (1 + 0.16 * (cloud(p, (1.3, 1.1, 1.0), 17) - 0.5) + 0.05 * (noise3(*(p[..., i] * 2.6 for i in range(3)), 19) - 0.5))[..., None]
    return mix(colour, FOLD, 0.30 * creases(p, (2.2, 1.9, 1.15), 23) * step(0.30, 0.60, cloud(p, (4, 4, 5), 29)) * step(0.98, 0.80, t))


def algae(colour, p, amount):
    """A thin, grainy growth of algae, torn into streaks along the body; `amount` 0..1 says how much skin it covers."""
    fine = cloud(p, (0.55, 0.55, 0.85), 43)
    growth = 0.50 * cloud(p, (2.4, 2.2, 5.5), 41) + 0.50 * fine
    cover = step(0.0, 0.16, growth - (0.76 - 0.50 * amount)) * (amount > 0.02)
    green = mix(np.broadcast_to(np.array(ALGAE, float), colour.shape), ALGAE_BROWN, step(0.42, 0.64, cloud(p, (4.5, 4.0, 8.0), 47)))
    green = mix(green, ALGAE_DARK, 0.70 * step(0.44, 0.70, 0.6 * cloud(p, (2.0, 1.8, 3.4), 53) + 0.4 * fine))
    return mix(colour, green, 0.80 * cover)


def stroke(colour, a, b, points, tone, width, strength):
    distance, where = paintkit.polyline_distance(a, b, points)
    fade = np.sin(np.pi * np.clip(where, 0.06, 0.94)) ** 0.5
    return mix(colour, tone, strength * fade * step(width, 0.35 * width, distance))


def paint_body(attrs):
    p, t = attrs[..., :3], attrs[..., 5]
    d, y = p[..., 2] / LENGTH + 0.5, p[..., 1] / LENGTH
    colour = tint(p, t)
    paddle = step(0.76, 0.84, d)
    colour = mix(colour, mix(np.broadcast_to(np.array(FLANK, float), colour.shape), BACK, step(0.6, 0.3, t)), 0.35 * paddle)

    # rings of folds behind the head, fading towards the shoulder; they wander a little
    wander = 0.0070 * (cloud(p, (2.5, 2.5, 60.0), 61) - 0.5) * 2
    broken = step(0.28, 0.62, cloud(p, (3.2, 2.4, 1.3), 65))
    for place, strength in ((0.1500, 0.62), (0.1690, 0.50), (0.1950, 0.34), (0.2300, 0.22)):
        place = place + wander * 1.5 - 0.020 * step(0.45, 1.0, t) * (place < 0.18)
        colour = mix(colour, FOLD, strength * broken * step(0.0050, 0.0004, np.abs(d - place)) * step(1.05, 0.75, t))
        colour = mix(colour, PALE, 0.30 * strength * broken * step(0.0055, 0.0005, np.abs(d - place - 0.0075)))
    # crosswise folds at the root of the tail
    for place, strength in ((0.690, 0.30), (0.722, 0.45), (0.752, 0.45), (0.790, 0.30)):
        colour = mix(colour, FOLD, strength * step(0.0040, 0.0010, np.abs(d - place - wander * 1.6)) * step(0.1, 0.35, cloud(p, (4, 3, 9), 63)))
    # long soft folds low on the flank
    a, b = d * LENGTH, y * LENGTH
    for points, strength in (([(12.5, 2.2), (15, 1.65), (19, 1.5), (23, 1.55), (26, 2.0)], 0.40), ([(25, 3.0), (28.5, 3.2), (32, 4.0), (34.5, 4.6)], 0.32)):
        colour = stroke(colour, a, b, points, FOLD, 0.40, strength)

    # algae grow where light falls: on back, upper flanks and paddle, not behind the head
    lit = step(0.66, 0.22, t + 0.14 * (cloud(p, (6, 5, 7), 67) - 0.5) * 2)
    amount = lit * np.interp(d, [0.150, 0.185, 0.26, 0.60, 0.78, 0.96, 1.0], [0.0, 0.72, 1.0, 0.92, 0.60, 0.45, 0.2])
    colour = algae(colour, p, amount)
    # where grazing fish have cleaned it, and the bases of the sparse hairs
    cleaned = step(0.66, 0.76, cloud(p, (0.8, 0.7, 1.1), 71)) * step(0.75, 0.35, t)
    colour = mix(colour, PALE, 0.24 * cleaned)
    cells = np.stack([p[..., 2] * 0.62, t * 9 * np.sign(p[..., 0])], axis=-1)
    index = np.floor(cells)
    spot = np.stack([paintkit.cell_random(index[..., 0], index[..., 1], s) for s in (81, 82)], axis=-1) * 0.7 + 0.15
    hair = np.hypot((cells[..., 0] - index[..., 0] - spot[..., 0]) / 0.62, (cells[..., 1] - index[..., 1] - spot[..., 1]) * 1.6)
    colour = mix(colour, FOLD, 0.30 * step(0.13, 0.08, hair) * (paddle < 0.5))

    # an old wound from a propeller on the right side of the back: a row of short, pale, parallel cuts
    side = np.sign(p[..., 0])
    if (side > 0).any():
        across = np.abs(p[..., 0])
        for n in range(4):
            start = 27.6 + 1.25 * n
            colour = stroke(colour, a, np.where(side > 0, across, -9), [(start, 1.5 + 0.12 * n), (start + 0.45, 2.5), (start + 0.55, 3.5 - 0.15 * n)], PALE, 0.26, 0.62)
    # the paddle: its edge is paler and worn, long wrinkles run out over it
    edge = np.abs(p[..., 0]) / LENGTH
    rim_at = np.interp(d, [row[0] for row in OUTLINE] + [0.989], [row[3] for row in OUTLINE] + [0.050])
    outwards = np.minimum(rim_at - edge, np.interp(edge, [r[0] for r in RIM], [r[1] for r in RIM]) - d) * LENGTH
    colour = mix(colour, FOLD, 0.35 * paddle * step(1.5, 0.5, outwards + 0.6 * cloud(p, (1.2, 9, 1.2), 91)))
    colour = mix(colour, PALE, 0.50 * paddle * step(0.55, 0.15, outwards + 0.25 * cloud(p, (0.7, 9, 0.7), 93)))
    fan = np.arctan2(p[..., 0], (d - 0.70) * LENGTH) * 11 + 0.8 * cloud(p, (2, 9, 2), 95)
    colour = mix(colour, FOLD, 0.26 * paddle * step(0.16, 0.04, np.abs(fan - np.round(fan))) * step(0.4, 0.65, cloud(p, (1.6, 9, 3.0), 97)))
    # navel, and soft shade in the armpit
    colour = mix(colour, FOLD, 0.8 * step(0.45, 0.15, np.hypot((d - 0.455) * LENGTH * 0.6, p[..., 0])) * (t > 0.9))
    fd, fy = SHOULDER
    near = np.hypot((d - fd - 0.004) / 0.040, (y - fy + 0.004) / 0.030)
    colour = mix(colour, FOLD, 0.55 * step(1.0, 0.5, near) * (t > 0.4))
    return mix(colour, FOLD, 0.35 * step(0.10, 0.03, np.abs(near - 1.18)) * step(fd - 0.01, fd + 0.02, d) * (t > 0.4))


def muzzle_skin(colour, p, amount):
    """Paler, a little pink, closely stippled where the bristles stand."""
    tone = mix(np.broadcast_to(np.array(MUZZLE_TONE, float), colour.shape), PINK, step(0.40, 0.70, cloud(p, (1.6, 1.6, 1.6), 101)))
    return mix(colour, tone, 0.68 * amount)


def bristles(colour, a, b, amount):
    """Loose rows of small pits, in each of which a bristle stands; its pale stub shows beside some of them."""
    row = np.floor(b / 0.36)
    u = a / 0.38 + 0.5 * (row % 2)
    column = np.floor(u)
    aside, below, depth = (paintkit.cell_random(column, row, seed) for seed in (121, 122, 123))
    pit = np.hypot((u - column - 0.32 - 0.36 * aside) * 0.38, (b / 0.36 - row - 0.34 - 0.32 * below) * 0.36)
    colour = mix(colour, PALE, 0.30 * amount * (np.abs(pit - 0.15) < 0.05) * (depth > 0.45))
    return mix(colour, FOLD, amount * (0.22 + 0.40 * depth) * step(0.10, 0.05, pit))


def paint_head(attrs):
    p, t = attrs[..., :3], attrs[..., 5]
    x, d, y = p[..., 0], p[..., 2] / LENGTH + 0.5, p[..., 1] / LENGTH
    a, b = d * LENGTH, y * LENGTH
    colour = mix(tint(p, t), FLANK, 0.35)
    crease = np.interp(y, [0.085, 0.0965, 0.114, 0.1335, 0.1488, 0.1572, 0.1592], [0.0705, 0.0695, 0.0675, 0.0645, 0.0615, 0.0585, 0.0570])
    front = d - crease
    colour = muzzle_skin(colour, p, step(0.004, -0.010, front))
    # the deep crease between muzzle and cheek, with its fellows before and behind it
    colour = mix(colour, LINE, 0.80 * step(0.0048, 0.0010, np.abs(front)) * np.interp(t, [0, 0.2, 0.4], [0.45, 0.8, 1.0]))
    colour = mix(colour, PALE, 0.35 * step(0.0045, 0.0010, np.abs(front + 0.0075)))
    for shift, strength in ((-0.0170, 0.40), (0.0125, 0.42), (0.0480, 0.34), (0.0670, 0.55)):
        wavy = shift + 0.004 * (cloud(p, (1.5, 1.5, 9), 103) - 0.5) * 2
        clear = step(0.7, 1.5, np.hypot(a - EYE_AT[0] * LENGTH, b - EYE_AT[1] * LENGTH))
        reach = step(0.45, 0.25, t) if shift < 0.02 else step(1.0, 0.75, t)
        broken = step(0.25, 0.55, cloud(p, (2.0, 1.6, 2.0), 105))
        colour = mix(colour, FOLD, strength * broken * step(0.0042, 0.0004, np.abs(front - wavy)) * clear * reach)
        colour = mix(colour, PALE, 0.25 * strength * broken * step(0.0045, 0.0010, np.abs(front - wavy - 0.0055)) * clear * reach)
    # lips: stippled above, dark along the mouth
    up = (y - np.interp(d, LIPS[:, 2], LIPS[:, 1])) * LENGTH
    muzzle = step(0.0, -0.012, front)
    colour = bristles(colour, a, up, 0.75 * muzzle * step(2.4, 1.2, up))
    colour = mix(colour, LINE, 0.80 * step(0.20, 0.05, up) * (front < 0.002))
    # the corner of the mouth runs on into a short fold
    colour = stroke(colour, a, b, [(0.0690 * LENGTH, 0.0860 * LENGTH), (0.0760 * LENGTH, 0.0850 * LENGTH), (0.0830 * LENGTH, 0.0790 * LENGTH)], LINE, 0.34, 0.75)
    colour = stroke(colour, a, b, [(0.0800 * LENGTH, 0.0560 * LENGTH), (0.0960 * LENGTH, 0.0640 * LENGTH), (0.1080 * LENGTH, 0.0790 * LENGTH), (0.1130 * LENGTH, 0.0960 * LENGTH)], FOLD, 0.30, 0.50)
    # the hollow round the eye, wrinkles running out of it, and the pit of the ear behind
    da, db = a - EYE_AT[0] * LENGTH, b - EYE_AT[1] * LENGTH
    away, angle = np.hypot(da * 0.85, db), np.arctan2(db, da)
    colour = mix(colour, FOLD, 0.80 * step(1.45, 0.55, away + 0.5 * (cloud(p, (0.7, 0.7, 0.7), 131) - 0.5)))
    ray = angle * 7 / (2 * np.pi) + 1.2 * cloud(p, (0.9, 0.9, 0.9), 133)
    colour = mix(colour, FOLD, 0.34 * step(0.17, 0.05, np.abs(ray - np.round(ray))) * step(1.8, 1.1, away))
    ear = np.hypot(a - 0.1260 * LENGTH, b - 0.1290 * LENGTH)
    colour = mix(colour, LINE, 0.55 * step(0.17, 0.08, ear))
    return algae(colour, p, step(0.105, 0.145, d) * step(0.42, 0.18, t) * 0.62)


def paint_face(attrs):
    """The muzzle from ahead: nostrils above, a groove down the middle, bristles on both halves of the lip."""
    x, y, d = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    p = attrs * LENGTH
    colour = muzzle_skin(tint(p, np.full(x.shape, 0.5)), p, 1.0)
    lobes = step(0.1200, 0.1080, y)
    colour = bristles(colour, p[..., 0], p[..., 1], 0.80 * lobes * step(0.0030, 0.0070, x))
    colour = mix(colour, FOLD, 0.75 * step(0.0035, 0.0008, x) * step(0.1180, 0.1050, y))
    colour = mix(colour, FOLD, 0.40 * step(0.0024, 0.0006, np.abs(y - 0.1205 + 0.12 * x)) * step(0.030, 0.020, x))
    colour = mix(colour, LINE, 0.70 * step(0.0045, 0.0010, y - np.interp(x, [0, 0.0325], [0.0835, 0.0775])))
    # nostrils: round, closed by a valve from below unless it breathes
    nx, ny = NOSTRIL
    away = np.hypot(x - nx, (y - ny) * 1.05) * LENGTH
    colour = mix(colour, PALE, 0.55 * step(0.50, 0.40, away))
    colour = mix(colour, (44, 37, 36), 0.95 * step(0.33, 0.24, away))
    valve = np.hypot(x - nx, (y - ny + 0.0024) * 1.05) * LENGTH
    return mix(colour, (112, 98, 92), 0.85 * step(0.22, 0.15, valve))


def paint_eye(attrs):
    """A tiny dark eye, puckered by the skin around it."""
    a, b = attrs[..., 0], attrs[..., 1]
    away, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = mix(np.broadcast_to(np.array(FLANK, float), (*a.shape, 3)).copy(), FOLD, step(1.05, 0.55, away))
    ray = angle * 9 / (2 * np.pi)
    colour = mix(colour, LINE, 0.30 * step(0.18, 0.06, np.abs(ray - np.round(ray))) * step(0.40, 0.55, away))
    colour = mix(colour, LINE, step(0.50, 0.40, np.hypot(a, b * 1.15)))
    colour = mix(colour, (20, 17, 18), step(0.36, 0.28, np.hypot(a, b * 1.15)))
    return mix(colour, (196, 200, 204), 0.85 * (np.maximum(np.abs(a + 0.10), np.abs(b - 0.13)) < 0.075))


def paint_jaw(attrs):
    p, down = attrs[..., :3], attrs[..., 4]
    d = p[..., 2] / LENGTH + 0.5
    colour = tint(p, np.full(d.shape, 0.86))
    colour = muzzle_skin(colour, p, 0.75 * step(0.075, 0.050, d))
    colour = bristles(colour, p[..., 2], down, 0.55 * step(1.6, 0.9, down) * step(0.066, 0.052, d))
    colour = mix(colour, FOLD, 0.45 * step(0.0035, 0.0010, np.abs(d - 0.0615 - 0.004 * down)) * step(0.4, 0.9, down))
    return mix(colour, LINE, 0.65 * step(0.26, 0.06, down))


def paint_chin(attrs):
    colour = muzzle_skin(tint(attrs, np.full(attrs.shape[:2], 0.86)), attrs, 0.75)
    top = jaw_rings()[0][0, 1]
    colour = bristles(colour, attrs[..., 0], attrs[..., 1], 0.5)
    return mix(colour, LINE, 0.65 * step(0.24, 0.08, top - attrs[..., 1]))


def paint_floor(attrs):
    """Upper side of the lower jaw: a dark lip round pink flesh."""
    share = attrs[..., 4] / np.maximum(attrs[..., 5], 0.05)
    colour = mix(np.broadcast_to(np.array((176, 124, 116), float), (*share.shape, 3)).copy(), (132, 84, 82), step(1.2, 2.6, attrs[..., 3]))
    colour = colour * (0.94 + 0.12 * noise(attrs[..., 3] * 1.4, attrs[..., 4] * 1.4, 89))[..., None]
    return mix(colour, FOLD, np.maximum(step(0.66, 0.80, share), step(0.30, 0.12, attrs[..., 3])))


def paint_arm(attrs, upper):
    s, q, h = (attrs[..., i] for i in range(3))
    p = np.stack([s * LENGTH + 40, q * LENGTH + 7, h * LENGTH], axis=-1)
    colour = tint(p, np.full(s.shape, 0.60 if upper else 0.80))
    colour = mix(colour, MUZZLE_TONE, 0.25 * step(0.0, 0.06, s))
    # folds across the shoulder and the elbow
    wander = 0.007 * (cloud(p, (30, 1.3, 9), 111) - 0.5) * 2
    broken = step(0.25, 0.60, cloud(p, (1.6, 1.1, 9), 113))
    for place, strength in ((0.006, 0.50), (0.017, 0.38), (0.030, 0.26), (0.056, 0.30), (0.066, 0.50), (0.076, 0.38), (0.092, 0.20)):
        bow = 3.5 * q * q
        colour = mix(colour, FOLD, strength * broken * step(0.0034, 0.0006, np.abs(s - place - wander - bow)))
    colour = mix(colour, FOLD, 0.55 * step(0.010, -0.006, s))
    # worn pale skin at the edges of the hand
    half = np.interp(s, [row[0] for row in ARM] + [0.167, 0.179], [row[1] for row in ARM] + [0.0190, 0.0085])
    colour = mix(colour, PALE, 0.40 * step(0.0045, 0.0010, half - np.abs(q)) * step(0.06, 0.10, s))
    if upper:
        colour = algae(colour, p, 0.42 * step(0.01, 0.04, s) * step(0.13, 0.10, s))
        for place, across in ((0.1655, 0.0140), (0.1700, 0.0050), (0.1695, -0.0050)):  # nails
            nail = np.hypot((s - place) / 0.0048, (q - across) / 0.0032)
            colour = mix(colour, FOLD, 0.60 * step(1.55, 1.15, nail))
            colour = mix(colour, (198, 187, 169), step(1.10, 0.90, nail))
    return colour


def paint(faces):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)

    def show(island, painter):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        colour[box][mask[box]] = painter(attrs[box])[mask[box]]
        alpha[mask] = True
    for island, painter in (("right", paint_body), ("left", paint_body), ("skin", paint_head), ("face", paint_face), ("eye", paint_eye), ("jaw", paint_jaw),
                            ("chin", paint_chin), ("floor", paint_floor), ("arm", lambda attrs: paint_arm(attrs, True)), ("arm_under", lambda attrs: paint_arm(attrs, False))):
        show(island, painter)
    for name, plain in (("mouth", (128, 96, 91)), ("lip", (134, 122, 115)), ("wall", (76, 54, 52))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    return paintkit.bleed(colour, alpha, 2)


# ---------------------------------------------------------------------------------------------
# Animations. A manatee beats its tail slowly up and down; the arms steer, scull and otherwise lie at its sides.

CHAIN = ("body", "rear", "tail", "paddle")
ENDS = (0.0, *JOINTS[1:], 1.0)
SWING = ([0, 0.145, 0.32, 0.50, 0.66, 0.775, 1.0], [0.0050, 0.0030, 0.0040, 0.0150, 0.0440, 0.0730, 0.1280])


def undulate(clip, wave, share=1.0, lag=0.0, steady=0.8):
    """A wave travels down the body, up and down: each bone lies along the chord of the bent midline between its joints.
    SWING gives how far places along the length move, in shares of it, `wave` the wavelength; the paddle lags behind by
    further `lag` degrees. The head keeps still by `steady`. Positive degrees about X lift what lies behind a joint."""
    def swing(d, phase):
        return share * np.interp(d, *SWING) * np.sin(2 * np.pi * (phase - d / wave))

    def heading(index, phase):
        a, b = ENDS[index], ENDS[index + 1]
        phase = phase - (lag / 360 if index == 3 else 0)
        return np.degrees(np.arctan2(swing(b, phase) - swing(a, phase), b - a))
    for index, bone in enumerate(CHAIN):
        clip.rotate(bone, lambda phase, i=index: (heading(i, phase) - (heading(i - 1, phase) if i else 0), 0, 0))
    clip.rotate("head", lambda phase: (-steady * heading(0, phase), 0, 0))
    clip.track("root", "position", lambda phase: (0, LENGTH * np.interp(0.36, [0, JOINTS[1]], [swing(0.0, phase), swing(JOINTS[1], phase)]), 0))


def angles(turn):
    """Bedrock's rotation, in degrees, for a turn given as a matrix."""
    return np.degrees([-np.arctan2(turn[2, 1], turn[2, 2]), np.arcsin(np.clip(turn[2, 0], -1, 1)), np.arctan2(turn[1, 0], turn[0, 0])])


def hold_arms(clip, pose):
    """`pose(phase, side)` returns the frames of upper arm and forearm as they should lie on the right side."""
    for side, mirror in (("right", (1, 1, 1)), ("left", (1, -1, -1))):
        def upper(phase, s=side, m=mirror):
            return angles(pose(phase, s)[0] @ UPPER.T) * m

        def fore(phase, s=side, m=mirror):
            first, second = pose(phase, s)
            return angles((first @ UPPER.T).T @ (second @ FORE.T)) * m
        clip.rotate(f"flipper_{side}", upper)
        clip.rotate(f"flipper_{side}_tip", fore)


def swung(frame_, about, degrees):
    """A frame turned about an axis through the joint."""
    axis, angle = unit(about), np.radians(degrees)
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return (np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross) @ frame_


def animations():
    clips, sine = {}, animkit.sine

    # Hanging in the water: the arms reach down and forward and scull, the tail sags and stirs.
    idle = animkit.Clip(4.5, 36)
    undulate(idle, 1.6, 0.14)
    hang, reach = frame(direction(0.44, 0.86, 0.12), (0.25, 0, -1)), frame(direction(0.24, 0.86, 0.42), (0.30, -0.4, -1))

    def scull(phase, side):
        late = 50 if side == "left" else 0
        out = 5 * sine(phase, 1, late)
        return swung(swung(hang, (1, 0, 0), 7 * sine(phase, 1, late + 30)), (0, 0, 1), out), swung(swung(reach, (1, 0, 0), 11 * sine(phase, 1, late + 75)), (0, 0, 1), 1.4 * out)
    hold_arms(idle, scull)
    clips["idle"] = idle

    # Travelling: one slow beat of the tail, the arms laid back along the sides.
    laid, trail = frame(direction(0.36, 0.36, -0.86), (0.30, -0.95, -0.5)), frame(direction(0.10, 0.18, -0.98), (0.30, -0.95, 0))
    swim = animkit.Clip(2.4, 36)
    undulate(swim, 1.5, 0.66, lag=20)
    hold_arms(swim, lambda phase, side: (swung(laid, (0, 0, 1), 2.5 * sine(phase, 1, 200)), swung(trail, (1, 0, 0), 2.5 * sine(phase, 1, 230))))
    clips["swim"] = swim

    dart = animkit.Clip(0.9, 36)
    undulate(dart, 1.5, 0.95, lag=18)
    close, tight = frame(direction(0.30, 0.28, -0.91), (0.30, -0.95, -0.4)), frame(direction(0.06, 0.10, -1), (0.30, -0.95, 0))
    hold_arms(dart, lambda phase, side: (swung(close, (0, 0, 1), 1.5 * sine(phase, 1, 200)), tight))
    clips["dart"] = dart

    # Stranded: it lies on its belly and can do little more than breathe, lift the paddle and let it sink again.
    flop = animkit.Clip(4.0, 48)

    def effort(phase, delay=0.0):
        p = (phase - delay) % 1.0
        return np.sin(np.pi * p / 0.55) ** 2 if p < 0.55 else 0.0

    def breath(phase):
        p = (phase - 0.55) % 1.0
        return np.sin(np.pi * p / 0.45) ** 2 if p < 0.45 else 0.0
    for bone, rest, lift, delay in (("rear", -4.0, 2.5, 0.0), ("tail", -6.0, 7.0, 0.04), ("paddle", 2.5, 5.0, 0.09)):
        flop.rotate(bone, lambda phase, r=rest, f=lift, l=delay: (r + f * effort(phase, l), 0, 0))
    flop.rotate("head", lambda phase: (6.0 - 7.0 * breath(phase), 0, 0))
    flop.track("body", "scale", lambda phase: (1 + 0.022 * breath(phase), 1 + 0.030 * breath(phase), 1))
    flop.track("root", "position", lambda phase: (0, 0.030 * breath(phase) * 0.107 * LENGTH, 0))
    spread, flat = frame(direction(0.84, 0.50, -0.20), (0, 0.10, -1)), frame(direction(0.90, 0.17, 0.30), (0, 0.05, -1))
    hold_arms(flop, lambda phase, side: (spread, swung(flat, (0, 1, 0), 9 * effort(phase, 0.03))))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a bite.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
    return clips


def layout_picture(faces):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(faces):
    for island in sorted({face.island for face in faces}):
        uvs = np.concatenate([face.uvs for face in faces if face.island == island])
        print(f"  {island:14}", uvs.min(axis=0).round(1), uvs.max(axis=0).round(1))
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{island} leaves the texture"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    manatee = build()
    skins = manatee.faces()
    print(f"{len(skins)} faces, {manatee.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", manatee.json(bounds=(5, 3, 0.8)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(skins) if args.layout else paint(skins)))
    check_layout(skins)
