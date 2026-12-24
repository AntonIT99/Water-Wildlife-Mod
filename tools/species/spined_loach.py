"""Spined loach (Cobitis taenia): model, texture and animations.

    python tools/species/spined_loach.py            writes the three asset files
    python tools/species/spined_loach.py --layout   writes a texture that shows the layout instead

An adult of 10 cm total length at real size: 16 units to the block, so 1.6 units from the snout to the tip
of the tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin. It
rests on the ground, so the belly is at 0.01 and only the anal fin, which folds aside when it lies, reaches lower.
Outline, blotches and places of the fins were measured on photographs taken from the side. Unlike the
weatherfish it is a ribbon rather than a tube: much taller than wide, with a steep snout.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "spined_loach"
WIDTH, HEIGHT = 512, 128
DENSITY = 240       # texels per unit: a texel is a quarter of a millimetre of fish
EYE_DENSITY = 300
LENGTH = 1.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. The depth hardly changes from
# the head to the root of the tail fin; the width does.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.24, 0.195, 0.012, 0.059),
    (0.50, 0.220, 0.010, 0.067),
    (0.75, 0.229, 0.010, 0.067),
    (0.93, 0.217, 0.016, 0.058),
    (1.17, 0.196, 0.037, 0.040),
    (1.39, 0.182, 0.056, 0.019),
])
JOINTS = (0.50, 0.93, 1.17, 1.39)   # body | mid | rear | tail | caudal fin
AXIS = 0.119                        # height of the middle of the tail fin
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back.
BODY_SHAPE = [(0.46, 0.045), (0.86, 0.200), (1.00, 0.480), (0.88, 0.770), (0.50, 0.950)]
TAIL_SHAPE = [(0.40, 0.050), (0.84, 0.230), (1.00, 0.500), (0.84, 0.770), (0.40, 0.950)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
LIP = 4         # index of the lip on the ring of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. The forehead falls steeply to a blunt snout
# above the small mouth. The eye lies high, between points 2 and 3.
HEAD = [
    [(0.016, 0.000, 0.114), (0.016, 0.019, 0.109), (0.013, 0.033, 0.094), (0.010, 0.038, 0.074), (0.013, 0.032, 0.054),
     (0.026, 0.014, 0.053), (0.024, 0.000, 0.053)],
    # corner of the mouth: the last points are the throat behind the lower jaw
    [(0.060, 0.000, 0.152), (0.060, 0.022, 0.147), (0.060, 0.039, 0.128), (0.060, 0.047, 0.089), (0.062, 0.041, 0.052),
     (0.064, 0.025, 0.034), (0.064, 0.000, 0.028)],
    [(0.150, 0.000, 0.180), (0.150, 0.026, 0.176), (0.150, 0.046, 0.164), (0.150, 0.059, 0.104), (0.147, 0.053, 0.052),
     (0.140, 0.031, 0.021), (0.136, 0.000, 0.014)],
    # rear edge of the gill cover, swept forward to the throat
    [(0.226, 0.000, 0.194), (0.230, 0.029, 0.187), (0.240, 0.054, 0.164), (0.248, 0.065, 0.106), (0.240, 0.058, 0.052),
     (0.216, 0.035, 0.019), (0.196, 0.000, 0.012)],
]
STEP = (0.0, 0.0, 0.003, 0.006, 0.006, 0.002, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.001, 0)], axis=1)
    # the flesh of the tail thins out to nothing between the rays
    end = section(JOINTS[3], TAIL_SHAPE) * (0, 1, 1)
    end[:, 2] += (0.018, 0.028, 0.042, 0.050, 0.042, 0.028, 0.018)
    return [
        *head,
        shoulder,
        section(JOINTS[0], BODY_SHAPE),
        section(0.75, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        section(JOINTS[3], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, GILL_RING, FIRST_MID, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 5, 7, 8, 9
EYE = dict(d=0.113, y=0.134, radius=0.0165)
EYE_RIM = 1.12
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (396, 2), "dorsal": (2, 78), "anal": (66, 78), "pectoral": (112, 78), "pelvic": (158, 78),
          "jaw": (200, 78), "barbel": (290, 78), "eye": (236, 78), "mouth": (252, 78), "gills": (260, 78), "lip": (268, 78)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0.0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


DORSAL_START, ANAL_START = 0.745, 1.120


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Dorsal: in the middle of the body, higher than long, with a rounded corner.
    bases = np.linspace(DORSAL_START, 0.895, 8)
    dorsal = [((b, float(top(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(0.846, 0.336), (0.874, 0.342), (0.908, 0.324), (0.936, 0.294), (0.950, 0.262), (0.950, 0.236)], 8))]
    # Anal: small and far back.
    bases = np.linspace(ANAL_START, 1.195, 6)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, along_contour(
        [(1.182, -0.038), (1.204, -0.042), (1.232, -0.028), (1.252, -0.004), (1.258, 0.018)], 6))]
    # Tail fin: a broad fan, cut off almost straight with rounded corners.
    half = [(1.530, 0.092), (1.556, 0.100), (1.577, 0.094), (1.588, 0.070), (1.596, 0.036)]
    contour = [(d, AXIS + h) for d, h in half] + [(LENGTH, AXIS)] + [(d, AXIS - h) for d, h in half[::-1]]
    heights = np.linspace(0.180, 0.058, 13)
    caudal = [((1.394 + 0.018 * (1 - abs(s)), h), tuple(t)) for s, h, t in zip(np.linspace(-1, 1, 13), heights, along_contour(contour, 13))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.015, -0.015, 7), along_contour(
        [(0.118, 0.034), (0.136, 0.022), (0.136, -0.004), (0.118, -0.030), (0.088, -0.046), (0.062, -0.048)], 7))]
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.011, -0.011, 6), along_contour(
        [(0.092, 0.028), (0.106, 0.016), (0.106, -0.008), (0.090, -0.030), (0.062, -0.036)], 6))]
    return {
        "dorsal": Fin(dorsal, [0, 2, 4, 7], embed=0.020, pad=0.004),
        "anal": Fin(anal, [0, 2, 5], embed=0.018, pad=0.004),
        "caudal": Fin(caudal, [0, 2, 6, 10, 12], embed=0.030, pad=0.004),
        "pectoral": Fin(pectoral, [0, 3, 6], embed=0.022, pad=0.004),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.018, pad=0.004),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. Spread to the sides and
# sloping to the ground, on which the fish props itself.
PECTORAL_ORIGIN = np.array([0.046, 0.036, z(0.272)])
PECTORAL_ALONG = unit([0.72, -0.16, 0.66])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.60, 0.30, -0.70]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.030, 0.026, z(0.785)])
PELVIC_ALONG = unit([0.62, -0.15, 0.78])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.74, 0.28, -0.58]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.022, 0.031, 0.054, 0.036), (0.082, 0.047, 0.051, 0.0215)]
JAW_PIVOT = (0, 0.046, z(0.066))

# The six barbels, those of the right side as root and tip (d, x, y), with their width there. They hang from the upper
# lip and the corner of the mouth and are very short; a little wider than the real ones, or they would vanish.
BARBELS = {
    "snout": ((0.018, 0.012, 0.062), (-0.004, 0.019, 0.034), 0.011, 0.004),
    "lip": ((0.026, 0.029, 0.060), (0.008, 0.050, 0.028), 0.012, 0.004),
    "corner": ((0.056, 0.040, 0.055), (0.060, 0.064, 0.014), 0.013, 0.004),
}


def add_barbel(mesh, name, side, wide=1.0, mirrored=False):
    """One tapering quad that lies aslant, so that it shows from the side and from the front."""
    root, tip, thick, thin = BARBELS[name]
    a, b = (np.array([x, y, z(d)]) for d, x, y in (root, tip))
    across = unit(np.cross(unit(b - a), unit([1.0, 0.25, -1.0])))
    x, y = LAYOUT["barbel"][0], LAYOUT["barbel"][1] + 5 * list(BARBELS).index(name)
    points = [(a, -thick, 0), (a, thick, 0), (b, thin, 1), (b, -thin, 1)]
    mesh.add([(p + across * w * wide / 2) * (side, 1, 1) for p, w, _ in points], [(x + 12 * s, y + (3 if w > 0 else 0)) for _, w, s in points],
             outward=(0.6 * side, 0.4, -0.6), island="barbel", attrs=[(s, np.sign(w)) for _, w, s in points], mirrored=mirrored or side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.115, 0))
    body = model.bone("body", "root", (0, 0.115, z(BODY_PIVOT)))
    mid = model.bone("mid", "body", middle(JOINTS[0]))
    rear = model.bone("rear", "mid", middle(JOINTS[1]))
    tail = model.bone("tail", "rear", middle(JOINTS[2]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[3]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    # Each fin hangs on the part of the body it stands on, or it would come off when the long body bends.
    model.bone("dorsal_fin_1", "mid", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)) + 0.006, z(ANAL_START)))
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "mid", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_MID else mid if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RING and k >= LIP:  # the palate, down to the throat
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:             # the edge of the gill cover
            if 1 <= k <= 4:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: it bulges, with its foremost point halfway up.
    ring, flat, girth = loft.rings[0], loft.flat[0], loft.girth[0]
    tip = {j: (ring[j], flat[j], j, girth[j]) for j in range(LIP + 1)}
    tip["n"] = np.array([0, 0.076, z(0.0)]), (flat[0] + flat[LIP]) / 2, 2.2, (girth[0] + girth[LIP]) / 2
    for side in (1, -1):
        for corners in ((0, 1, 2, "n"), (2, 3, 4, "n")):
            body.add([tip[j][0] * (side, 1, 1) for j in corners], [tip[j][1] + corner + (1.5, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j][0], tip[j][2], 0, tip[j][3]) for j in corners], mirrored=True)
    body.add([ring[LIP], ring[LIP] * (-1, 1, 1), tip["n"][0]], patch("lip")[:3], outward=(0, -0.3, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens at the flank when the joint bends.
    # On the midline nothing opens, so it leaves out back and belly.
    for index, mesh, slope in ((FIRST_MID, mid, 0.26), (FIRST_REAR, rear, 0.26), (FIRST_TAIL, tail, 0.24), (FIRST_CAUDAL, caudal, 0.24)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        wide = ring[:, 0].max()
        reach = 0.005 + 0.42 * wide
        sleeve = Loft([(ring - centre) * (1 - slope * reach / wide, 0.96, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a small shallow trough of its own, so that the mouth can open.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        return [(0, lip, z(d)), (w, lip, z(d + 0.003)), (0.70 * w, chin + 0.12 * depth, z(d + 0.002)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) + (4, 0) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    front = chin.rings[0]
    jaw.add([front[1], front[2], front[2] * (-1, 1, 1), front[1] * (-1, 1, 1)], [chin.flat[0][j] + chin_corner + (dx, 0) for j, dx in ((1, 1), (2, 1), (2, 4), (1, 4))],
            outward=(0, 0, -1), island="jaw", attrs=[(*front[j], j, 0, chin.girth[0][j]) for j in (1, 2, 2, 1)], mirrored=True)

    for side in (1, -1):
        for barbel in BARBELS:
            add_barbel(body, barbel, side)

    # Eyes: a low dome on the side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((1, 2), (2, 2), (2, 3), (1, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians([45, 135, 225, 315])
    outer = [eye_point(EYE["radius"] * EYE_RIM * 1.36, a, -0.002) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.90, a, 0.0055) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for face in [[outer[j], outer[(j + 1) % 4], inner[(j + 1) % 4], inner[j]] for j in range(4)] + [inner]:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.3, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_MID), "mid": (FIRST_MID, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.003)[:2] for a in angles], keep=("caudal",), without=("jaw",), tolerance=0.0078)
    # From afar only the longest pair of barbels still shows.
    for side in (1, -1):
        add_barbel(model.far["body"], "corner", side, wide=1.4, mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

SAND, PALE, BELLY = (218, 188, 120), (242, 216, 166), (255, 232, 200)
BACK = (178, 146, 92)
SPECK, BLOTCH = (128, 98, 60), (74, 56, 42)
FIN = [(214, 188, 132), (232, 212, 160), (238, 220, 172), (230, 206, 154)]
RAY, DOT = (186, 152, 98), (112, 80, 50)

# The large blotches along the middle of the flank: place, half length, half height. Small and close behind the
# head, largest under the dorsal fin, small again on the tail. Fixed, not random: they are what one knows the fish by.
BLOTCHES = [(0.285, 0.013, 0.017), (0.338, 0.017, 0.020), (0.400, 0.021, 0.023), (0.470, 0.024, 0.024), (0.546, 0.025, 0.026), (0.627, 0.028, 0.026),
            (0.710, 0.026, 0.027), (0.793, 0.028, 0.026), (0.875, 0.026, 0.025), (0.955, 0.026, 0.023), (1.033, 0.024, 0.022), (1.108, 0.024, 0.020),
            (1.180, 0.021, 0.019), (1.250, 0.020, 0.018), (1.318, 0.018, 0.017)]
SADDLES = [(0.262 + 0.0745 * i + 0.010 * ((i * 7) % 3 - 1), 0.022 + 0.003 * ((i * 5) % 3 - 1)) for i in range(15)]   # those along the back


def blotch(p, q, at, height, length, tall, edge=0.35):
    """1 inside a rounded square, 0 outside, with a rim of `edge` of its size."""
    far = (np.abs((p - at) / length) ** 4 + np.abs((q - height) / tall) ** 4) ** 0.25
    return step(1 + edge / 2, 1 - edge / 2, far)


def cells(u, v, size, seed, chance, radius):
    """Distance from the edge of irregular spots, one per cell at most: positive inside, in units of `size`."""
    best = np.full(np.shape(u), -9.0)
    iu, iv = np.floor(u / size), np.floor(v / size)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            cu, cv = iu + a, iv + b
            r = [paintkit.cell_random(cu, cv, seed + n) for n in range(5)]
            du = u / size - (cu + 0.2 + 0.6 * r[0])
            dv = v / size - (cv + 0.2 + 0.6 * r[1])
            here = radius * (0.65 + 0.7 * r[2]) - np.hypot(du * (0.70 + 0.3 * r[3]), dv)
            best = np.where((r[4] < chance) & (here > best), here, best)
    return best


def share_of(d, y):
    return (top(d) - y) / (top(d) - bot(d))


def line_height(d):
    """Height of the middle of the large blotches."""
    return top(d) - np.interp(d, [0.25, 0.75, 1.39], [0.50, 0.49, 0.48]) * (top(d) - bot(d))


def tail_spot(d, y, colour):
    """The one black spot on the upper root of the tail fin. The painters of skin and fin both call it, so no edge shows."""
    far = np.hypot((d - 1.404) / 0.012, (y - 0.156) / 0.018)
    return mix(colour, (30, 24, 22), 0.95 * step(1.12, 0.88, far))


def tail_root(d, y):
    share = np.abs(y - AXIS) / 0.062
    colour = ramp(share, [0.0, 0.7, 1.0], [(224, 200, 146), (220, 194, 138), (212, 182, 124)])
    return colour * (1 + 0.06 * (noise(d * 40, y * 48, 11) - 0.5))[..., None]


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    s = share_of(d, y)
    colour = ramp(s, [0.0, 0.10, 0.22, 0.40, 0.62, 0.76, 1.0], [BACK, BACK, (200, 170, 110), SAND, PALE, BELLY, (252, 236, 202)])
    colour *= (1 + 0.07 * (noise(d * 9, t * 4, 3) - 0.5))[..., None]

    # Fine speckles in the fields between the rows, along lines that run lengthwise.
    p, q = d + 0.006 * (noise(d * 60, t * 20, 31) - 0.5), t * 0.27
    fine = np.maximum(cells(p * 0.72, q, 0.0125, 33, 0.80, 0.40), cells(p, q, 0.017, 38, 0.35, 0.36))
    field = step(0.66, 0.58, s) * np.where(np.abs(s - 0.345) < 0.035, 0.45, 1.0)
    colour = mix(colour, SPECK, 0.62 * step(-0.03, 0.10, fine) * field)
    # A row of narrow dashes above the blotches, joined to a line behind the head.
    beat = np.sin(2 * np.pi * d / 0.047 + 2.5 * noise(d * 9, 3, 44))
    dash = step(0.040, 0.018, np.abs(s - 0.225 - 0.012 * (noise(d * 24, 5, 45) - 0.5))) * np.maximum(step(-0.35, 0.05, beat), step(0.44, 0.34, d))
    colour = mix(colour, (104, 78, 50), 0.74 * dash * step(1.38, 1.32, d))

    ragged_d, ragged_y = d + 0.018 * (noise(d * 60, y * 60, 51) - 0.5), y + 0.018 * (noise(d * 60, y * 60, 52) - 0.5)
    offset = ragged_y - line_height(d)
    for at, length, tall in BLOTCHES:
        colour = mix(colour, BLOTCH, 0.90 * blotch(ragged_d, offset, at, 0.0, length, tall))
    for at, length in SADDLES:
        colour = mix(colour, (96, 72, 48), 0.80 * blotch(ragged_d, t, at, 0.0, length, 0.135))

    # The lighting shades each flat face: painted form only rounds the edges between them a little.
    colour *= np.interp(k, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [0.97, 0.99, 1.0, 1.04, 1.05, 1.03, 1.0])[..., None]
    colour = mix(colour, tail_root(d, y), step(1.365, 1.405, d))
    colour = tail_spot(d, y, colour)

    # root of the pectoral fin, and the shadow under the edge of the gill cover
    behind = d - 0.246
    colour *= (1 - 0.26 * step(0.016, 0.002, behind) * step(1.3, 2.1, k) * step(4.6, 3.8, k))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, t), colour)


def paint_head(x, y, d, k, ring, t):
    """Sandy, sprinkled with dark spots down to the cheek, whitish at the throat; a dark stripe runs from the eye to the snout."""
    crown = np.interp(d, [0.0, 0.018, 0.060, 0.150, 0.235], [0.096, 0.110, 0.147, 0.180, 0.195])
    pale = np.interp(d, [0.0, 0.060, 0.140, 0.240], [0.058, 0.052, 0.046, 0.048]) + 0.010 * (noise(d * 40, y * 32, 21) - 0.5)
    share = (y - pale) / (crown - pale)   # 0 where the throat begins, 1 on the crown
    head = ramp(share, [-0.25, 0.0, 0.25, 0.60, 0.85, 1.0],
                [(252, 234, 198), (242, 220, 168), (220, 194, 132), (208, 178, 114), (190, 158, 100), (180, 148, 94)])
    head *= (1 + 0.08 * (noise(d * 28, y * 32, 22) - 0.5))[..., None]
    p, q = (v + 0.012 * (noise(d * 76, t * 17, seed) - 0.5) for v, seed in ((d, 81), (t * 0.23, 82)))
    spots = np.maximum(cells(p, q, 0.021, 83, 0.78, 0.32), cells(p, q, 0.013, 90, 0.45, 0.34))
    head = mix(head, (108, 80, 50), 0.70 * step(-0.02, 0.10, spots) * step(-0.05, 0.20, share) * step(0.02, 0.04, d))
    # a dark cloud on the gill cover, where the row of blotches begins
    head = mix(head, (92, 68, 46), 0.50 * step(1.2, 0.5, np.hypot((d - 0.205) / 0.030, (y - 0.098) / 0.030) + 0.5 * (noise(d * 60, y * 60, 25) - 0.5)))
    stripe, _ = paintkit.polyline_distance(d, y, [(0.012, 0.082), (0.060, 0.106), (0.113, 0.134)])
    head = mix(head, (70, 52, 38), 0.85 * step(0.0105, 0.0060, stripe) * (k > 1) * (d > 0.006))
    # pale fleshy lips, a dark slit above the lower jaw
    slit = np.interp(d, [0.018, 0.062], [0.0555, 0.051])
    head = mix(head, (240, 214, 184), 0.75 * step(0.012, 0.005, np.abs(y - slit - 0.006)) * (d < 0.066) * (k > 2.8))
    head = mix(head, (120, 84, 60), 0.60 * step(0.005, 0.001, np.abs(y - slit)) * (d < 0.066) * (k > 3))
    # rear edge of the gill cover: paler, with a crease in front of it
    rim, side = GILL_RING - ring, step(1.4, 2.2, k) * step(4.7, 3.9, k)
    head = mix(head, (232, 212, 164), 0.50 * side * step(0.14, 0.05, rim))
    head *= (1 - 0.14 * side * step(0.08, 0.02, np.abs(rim - 0.24)))[..., None]
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (120, 92, 58), 0.45 * step(1.55, 1.15, socket) * (k > 1))
    return mix(head, (60, 44, 32), 0.80 * (np.hypot(d - 0.064, y - 0.120) < 0.0055) * (k > 1) * (k < 3))   # nostril


def paint_jaw(attrs):
    k = attrs[..., 3]
    return ramp(k, [1.0, 1.4, 2.0, 3.0], [(240, 208, 170), (246, 220, 180), (250, 230, 192), (252, 234, 198)])


def paint_eye(attrs):
    """Small, a black pupil in a pale golden ring, dusky above, and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.6, 0.9], [(232, 214, 160), (212, 184, 116), (156, 126, 76), (118, 94, 60)])
    colour = np.where((radius < 0.62)[..., None], (18, 16, 16), colour)
    colour = np.where((radius > 0.97)[..., None], (92, 72, 48), colour)
    colour = np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.26)) < 0.13)[..., None], (232, 232, 220), colour)
    return colour, radius <= 1.12


def paint_barbel(attrs):
    return ramp(attrs[..., 0], [0.0, 0.4, 1.0], [(214, 178, 132), (222, 192, 146), (232, 210, 170)])


def within(p, q, fin):
    """Whether points lie inside the outline of a fin: the rays of a rounded fin cross when drawn out beyond it."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def membrane(m, seed, rows=0, first=0.2, dots=0.85, strength=0.5):
    """Pale skin between slightly darker rays, on which `rows` rows of dark dots stand."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], FIN)
    colour = mix(colour, RAY, strength * (m.ray < 0.0024) * step(0.0, 0.10, m.along))
    if rows:
        number = np.rint(m.position * (m.count - 1))
        at = (m.along - first) / (0.96 - first) * rows + 0.60 * (paintkit.cell_random(number, 0 * number, seed) - 0.5)
        spot = (np.abs(at - np.floor(at) - 0.5) < 0.24) & (m.along > first) & (m.along < 0.97) & (m.ray < 0.0052)
        colour = mix(colour, DOT, dots * spot * (0.75 + 0.25 * paintkit.cell_random(number, np.floor(at), seed + 1)))
    return colour


def paint_caudal(m, p, q):
    colour = mix(membrane(m, 71, rows=5, first=0.22), tail_root(p, q), step(1.450, 1.425, p))
    return tail_spot(p, q, colour)


FIN_PAINTERS = {
    "dorsal": lambda m, p, q: membrane(m, 41, rows=4, first=0.10),
    "anal": lambda m, p, q: membrane(m, 51),
    "caudal": paint_caudal,
    "pectoral": lambda m, p, q: membrane(m, 81, rows=3, first=0.25, dots=0.35, strength=0.7),
    "pelvic": lambda m, p, q: membrane(m, 91, strength=0.6),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (208, 154, 128)), ("gills", (128, 88, 62)), ("lip", (236, 206, 174))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        m = paintkit.FinMap(p, q, parts[name].rays)
        shape = m.inside & (m.along <= 1 - 0.04 * np.sin(np.pi * m.across)) & within(p, q, parts[name])
        colour[mask], alpha[mask] = painter(m, p, q)[mask], shape[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

BODY_PIVOT = 0.27


def eel_wave(clip, head, tail, wavelength=1.50):
    """A wave that runs down the whole body. Every point swings sideways, by `head` at the snout and by `tail` at
    the tip of the tail, later the further back it lies; each bone is the chord of that curve between its joints,
    so the bones follow one smooth line instead of angles guessed for each."""
    def swing(d):
        return (head + (tail - head) * (d / LENGTH) ** 1.6) * np.exp(-2j * np.pi * d / wavelength)
    ends = [0.0, *JOINTS, LENGTH]
    before = 0.0
    for bone, a, b in zip(("body", "mid", "rear", "tail", "caudal_fin"), ends, ends[1:]):
        slope = (swing(b) - swing(a)) / (b - a)
        turn = (slope - before) * 180 / np.pi
        before = slope
        clip.rotate(bone, lambda phase, w=turn: (0, float(np.imag(w * np.exp(2j * np.pi * phase))), 0))
        if bone == "body":
            place = swing(a) + slope * (BODY_PIVOT - a)
    clip.track("body", "position", lambda phase: (float(np.imag(place * np.exp(2j * np.pi * phase))), 0, 0))


def animations():
    clips = {}
    sine = animkit.sine

    # Lying on its belly, propped on the paired fins: it breathes, and the tail fin stirs a little.
    idle = animkit.Clip(3.0, 45)
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 3)) ** 1.5, 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 2.0 * sine(phase, 1, 60 + 30 * s), 0))
    animkit.yaw_wave(idle, [("tail", 0.6, 0), ("caudal_fin", 1.8, 60)])
    idle.hold("anal_fin", "rotation", (0, 0, 78))   # it lies on its side under the tail
    clips["idle"] = idle

    # Wriggling along just above the ground, two beats a second.
    swim = animkit.Clip(0.5, 16)
    eel_wave(swim, 0.020, 0.105)
    swim.hold("root", "position", (0, 0.050, 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (18 + 4 * sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (0, sign * 14, 0))
    clips["swim"] = swim

    # Fleeing: the same wave, wider and three times as fast, all fins laid against the body.
    dart = animkit.Clip(0.1667, 12)
    eel_wave(dart, 0.026, 0.145)
    dart.hold("root", "position", (0, 0.050, 0))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 38, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.80, 1, 1))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 28, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.45, 1))
    dart.hold("anal_fin", "scale", (1, 0.6, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: it writhes in two bursts, then lies still but for a twitch, gasping.
    flop = animkit.Clip(1.6, 40)

    def curl(phase, lag=0.0):
        beat = np.sin(2 * np.pi * 3 * phase - np.radians(lag)) * np.sin(np.pi * min(1.0, phase * 1.5)) ** 0.5
        return beat * (1.0 if beat > 0 else 0.45) + 0.08 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.018 + 0.21 * max(0.0, -curl(phase, 25)), 0))
    for bone, degrees, lag in (("body", 9, 0), ("mid", -13, 0), ("rear", -16, 20), ("tail", -17, 40), ("caudal_fin", -14, 60)):
        flop.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * curl(phase, l), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for name in ("pectoral", "pelvic"):
        flop.hold(f"{name}_left", "scale", (0.15, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 24 - 12 * max(0.0, curl(phase)), 0))
    clips["flop"] = flop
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
