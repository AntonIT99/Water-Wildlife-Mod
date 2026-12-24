"""Green moray (Gymnothorax funebris): model, texture and animations.

    python tools/species/green_moray.py            writes the three asset files
    python tools/species/green_moray.py --layout   writes a texture that shows the layout instead

An adult of 150 cm total length at real size: 16 units to the block, so 24 units from the snout to the tip of
the tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin, with the
belly at 0.2. Proportions are measured from photographs of living and landed fish: eye at 3 % of the length,
corner of the mouth at 5.5 %, dorsal fin from 10.5 %, gill opening at 14.5 %, anal fin from the middle of
the body, depth without the fins 9 %. It has neither pectoral nor pelvic fins, and no scales.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "green_moray"
WIDTH, HEIGHT = 512, 512
DENSITY = 42        # texels per unit: a texel is about 1.5 mm of fish
EYE_DENSITY = 84
LENGTH = 24.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline without the fins from the corner of the mouth on: height of back and belly, half width. The muscles of
# the jaw swell the nape; behind them, at the gill opening, the neck is a little narrower.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.35, 1.990, 0.450, 0.545),
    (1.75, 2.215, 0.330, 0.690),
    (2.25, 2.375, 0.240, 0.775),
    (2.85, 2.390, 0.200, 0.780),
    (3.50, 2.320, 0.205, 0.700),
    (4.10, 2.320, 0.200, 0.735),
    (4.60, 2.330, 0.200, 0.750),
    (6.40, 2.290, 0.200, 0.745),
    (8.20, 2.210, 0.200, 0.710),
    (10.10, 2.080, 0.210, 0.645),
    (12.00, 1.930, 0.240, 0.565),
    (13.50, 1.800, 0.290, 0.490),
    (15.00, 1.665, 0.350, 0.415),
    (16.50, 1.530, 0.420, 0.340),
    (17.90, 1.405, 0.490, 0.270),
    (19.40, 1.275, 0.570, 0.200),
    (20.90, 1.150, 0.650, 0.135),
    (22.30, 1.040, 0.725, 0.080),
    (23.40, 0.950, 0.810, 0.030),
    (23.60, 0.880, 0.880, 0.0),
    (24.00, 0.880, 0.880, 0.0),
])
# The chain that bends: where each bone hands over to the next.
CHAIN = ("body", "trunk", "rear", "rear_2", "tail", "tail_2", "caudal_fin")
JOINTS = (4.60, 8.20, 12.00, 15.00, 17.90, 20.90)

# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. The head carries its muscles high, the trunk is an upright
# oval, the tail a slim lens.
HEAD_SHAPE = np.array([(0.42, 0.022), (0.78, 0.125), (0.97, 0.290), (1.00, 0.490), (0.89, 0.745), (0.64, 0.895), (0.33, 0.975)])
FRONT_SHAPE = np.array([(0.34, 0.032), (0.68, 0.140), (0.92, 0.310), (1.00, 0.530), (0.93, 0.740), (0.69, 0.900), (0.36, 0.978)])
REAR_SHAPE = np.array([(0.30, 0.055), (0.62, 0.180), (0.89, 0.340), (1.00, 0.510), (0.89, 0.680), (0.62, 0.830), (0.30, 0.950)])
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate
MOUTH = 4       # ring at the corner of the mouth
SLIM = 17.5     # from here on the rings have fewer points

# The upper jaw: d, height of its top and of its lip, half width. Blunt at the tip, rising steeply behind the eye.
SNOUT = [(0.050, 1.330, 1.080, 0.165), (0.240, 1.470, 1.030, 0.285), (0.560, 1.585, 0.980, 0.360), (0.960, 1.780, 0.910, 0.445)]
SNOUT_SHAPE = np.array([(0.46, 0.030), (0.82, 0.160), (0.99, 0.420), (1.00, 0.720), (0.94, 1.000)])
# The lower jaw: d, half width, height of the lip, height of the chin. Heavy, and nearly as long as the upper one.
JAW = [(0.070, 0.155, 1.062, 0.835), (0.240, 0.272, 1.018, 0.715), (0.560, 0.346, 0.968, 0.610), (0.960, 0.432, 0.898, 0.520), (1.480, 0.560, 0.815, 0.415)]

# Height of the fold of skin that is the fin: above the back, and below the belly. In front it rises like a crest.
FOLD = {"dorsal": ([2.52, 2.62, 2.85, 3.20, 4.10, 8.00, 12.00, 16.00, 20.00, 22.30, 23.40, 23.80, 24.00],
                   [0.0, 0.150, 0.330, 0.460, 0.530, 0.565, 0.600, 0.580, 0.480, 0.385, 0.310, 0.235, 0.070]),
        "anal": ([12.00, 12.50, 13.50, 16.00, 20.00, 22.30, 23.40, 23.80, 24.00], [0.0, 0.110, 0.225, 0.300, 0.300, 0.270, 0.235, 0.180, 0.060])}
FOLD_ROOM = 0.74    # height of its strip on the texture
FOLD_ROOT = 0.075   # how deep it stands in the body
FOLD_FOOT = 0.100   # half its thickness at the foot of the dorsal fin, which is fleshy


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, and of its painted end behind the corner."""
    return np.interp(d, [0.05, 0.24, 0.56, 0.96, 1.35, 1.62], [1.080, 1.030, 0.980, 0.910, 0.843, 0.730])


def section(d, points=POINTS):
    """Half ring of the trunk. A ring of fewer points lays some of them together, whose faces then vanish."""
    neck, share = np.interp(d, [2.9, 4.6], [0.0, 1.0]), np.interp(d, [6.4, 16.5], [0.0, 1.0])
    shape = (HEAD_SHAPE * (1 - neck) + FRONT_SHAPE * neck) * (1 - share) + REAR_SHAPE * share
    ring = np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])
    if points < POINTS:
        ring[1] = (ring[1] + ring[2]) / 2 + (0.06 * half_width(d), 0, 0)
        ring[7] = (ring[7] + ring[6]) / 2 + (0.06 * half_width(d), 0, 0)
        ring[2], ring[6] = ring[1], ring[7]
    return ring


def snout(d, high, lip, w):
    arch = np.interp(d, [0.07, 0.24], [0.10, 1.0])
    palate = [(0.66 * w, lip + 0.055 * arch, z(d)), (0.34 * w, lip + 0.095 * arch, z(d)), (0, lip + 0.105 * arch, z(d))]
    ring = np.array([(0, high, z(d)), *((fx * w, high - fy * (high - lip), z(d)) for fx, fy in SNOUT_SHAPE), *palate])
    if d < 0.1:     # the snout is round when seen from above
        ring[:, 2] += 0.095 * (ring[:, 0] / w) ** 2
    return ring


# Where the rings behind the mouth lie, bone by bone. The texture of the fish lies in two strips; the ring where
# the second begins is there twice.
STATIONS = [(1.35, 1.75, 2.25, 2.85, 3.50, 4.10), (4.60, 6.40), (8.20, 10.10), (12.00, 13.50), (15.00, 16.50), (17.90, 19.40), (20.90, 22.30, 23.40)]
SECOND_STRIP = 3        # the bone it begins with


def rings():
    """All rings, and the first and last one of each bone."""
    result, stretches = [snout(*ring) for ring in SNOUT], {}
    for i, (name, stations) in enumerate(zip(CHAIN, STATIONS)):
        first = 0 if i == 0 else len(result) if i == SECOND_STRIP else len(result) - 1
        for d in stations[(0 if i in (0, SECOND_STRIP) else 1):]:
            result.append(section(d, POINTS if d < SLIM else 7))
        if i < len(JOINTS):
            result.append(section(JOINTS[i], POINTS if JOINTS[i] < SLIM else 7))
        stretches[name] = (first, len(result) - 1)
    return result, stretches


EYE = dict(d=0.735, y=1.365, radius=0.128)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2
GILL = (3.56, 0.860)

# Where each part lies on the texture: its top left corner.
LAYOUT = {"front": (2, 2), "rear": (2, 142), "dorsal_1": (2, 254), "dorsal_2": (2, 290), "anal": (2, 326), "jaw": (2, 366),
          "eye": (90, 366), "mouth": (122, 366), "teeth": (90, 396), "nostril": (134, 366)}
PATCH = 6       # width of the patch for the inside of the mouth
GUM = 22        # its height
TEETH = 7       # texels a row of teeth is high
TUBE = 8        # side of the patch for the nostrils


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 1.27, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, float((top(d) + bot(d)) / 2), z(d)))
        parent = name
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", (0, 0.760, z(1.40)))

    every, stretches = rings()
    loft = Loft(every, DENSITY, anchor=WIDEST)
    cut = stretches[CHAIN[SECOND_STRIP]][0]
    corners = {}
    for name, part in (("front", slice(0, cut)), ("rear", slice(cut, None))):
        low = np.concatenate(loft.flat[part]).min(axis=0)
        corners[name] = np.array(LAYOUT[name]) - low
        loft.flat[part] = [flat + corners[name] for flat in loft.flat[part]]

    def gum(near, far):
        """The inside of the mouth between two shares of the way from its middle (0) to the lip (1)."""
        x, y = LAYOUT["mouth"]
        near, far = (y + 1.5 + share * (GUM - 3) for share in (near, far))
        return [(x + 1.5, near), (x + PATCH - 1.5, near), (x + PATCH - 1.5, far), (x + 1.5, far)]

    owner = {i: name for name, (first, last) in stretches.items() for i in range(first, last)}
    for i, k, side, points, flat, attrs in loft.quads():
        if i not in owner:              # between the two strips
            continue
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            body.add(points, gum((8 - k) / 3, (7 - k) / 3), outward=(0, -1, -0.3), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in every[i:i + 2]])), float(np.mean([p[2] for p in points])))
            model.mesh(owner[i]).add(points, flat, inside=inside, island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the snout.
    tip = every[0]
    for side in (1, -1):
        for ring in ((0, 1, 7, 8), (1, 2, 6, 7), (2, 3, 5, 6), (3, 4, 5)):
            body.add([tip[j] * (side, 1, 1) for j in ring], [(loft.flat[0][2][0] + 4, min(loft.flat[0][min(j, LIP)][1], loft.flat[0][LIP][1] - 1.5)) for j in ring], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the outside of a bend.
    # It runs forward on a circle round the joint, and shows the skin behind the joint once more.
    for name, joint in zip(CHAIN[1:], JOINTS):
        first = stretches[name][0]
        ring, reach = every[first], 0.04 + 0.56 * float(half_width(joint))
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.82, 0.94, 1) + centre - (0, 0, reach)
        for k in range(POINTS - 1):
            uvs = [loft.flat[first][k] + (reach * DENSITY, 0), loft.flat[first][k], loft.flat[first][k + 1], loft.flat[first][k + 1] + (reach * DENSITY, 0)]
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])], uvs, inside=centre, island="skin", mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open. Its floor closes the view through the gap.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        return [(0, lip - np.interp(d, [0.07, 0.24], [0.008, 0.045]), z(d)), (w, lip, z(d)), (np.interp(d, [0.6, 1.48], [0.95, 0.83]) * w, chin + 0.50 * depth, z(d)), (0.60 * w, chin + 0.13 * depth, z(d)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, gum(0.25, 1), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for ring in ((0, 1, 2, 4), (2, 3, 4)):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in ring], [chin.flat[0][max(j, 1)] + chin_corner + (2, 0) for j in ring], outward=(0, 0, -1), island="jaw", mirrored=True)

    # Teeth: a sheet along each jaw, cut out by the texture. With the mouth shut the upper row stands inside the lower one.
    tx, ty = LAYOUT["teeth"]
    high = TEETH / DENSITY
    upper = [(0.74 * float(np.interp(d, *np.array(SNOUT).T[[0, 3]])), float(mouth(d)) + 0.02, z(d)) for d in (0.13, 0.24, 0.56, 1.02)]
    lower = [(0.88 * float(np.interp(d, *np.array(JAW).T[[0, 1]])), float(np.interp(d, *np.array(JAW).T[[0, 2]])) - 0.02, z(d)) for d in (0.13, 0.24, 0.56, 0.98)]
    for mesh, row, sign, v in ((body, upper, -1, ty), (jaw, lower, 1, ty + TEETH + 2)):
        for a, b in zip(row, row[1:]):
            for side in (1, -1):
                points = [(a[0] * side, a[1], a[2]), (b[0] * side, b[1], b[2]), (b[0] * side, b[1] + sign * high, b[2]), (a[0] * side, a[1] + sign * high, a[2])]
                us = [tx + (p[2] - row[0][2]) * DENSITY for p in points]
                mesh.add(points, [(us[0], v), (us[1], v), (us[2], v + TEETH), (us[3], v + TEETH)], outward=(side, 0, 0), island="teeth", mirrored=True)

    # Nostrils: a pair of tubes on the tip of the snout, and a pair of low rims above the front of the eyes.
    nx, ny = LAYOUT["nostril"]
    for base, way, radius in (((0.115, 1.255, z(0.110)), (0.055, 0.060, -0.165), 0.036), ((0.215, 1.515, z(0.590)), (0.030, 0.050, -0.012), 0.034)):
        base, way = np.array(base), np.array(way)
        across = unit(np.cross(way, (0.3, 1, 0.2)))
        other = unit(np.cross(way, across))
        foot = [base + radius * (np.cos(a) * across + np.sin(a) * other) for a in np.radians((90, 210, 330))]
        head = [p + way - 0.25 * (p - base) for p in foot]
        for side in (1, -1):
            for a, b in ((0, 1), (1, 2), (2, 0)):
                body.add([p * (side, 1, 1) for p in (foot[a], foot[b], head[b], head[a])], [(nx + 1, ny + TUBE - 1), (nx + 4, ny + TUBE - 1), (nx + 4, ny + 1), (nx + 1, ny + 1)],
                         inside=(base + way / 2) * (side, 1, 1), island="nostril", mirrored=True)

    # Eyes: a low eight-sided dome on the side of the snout, looking where that face looks.
    centre, normal, _, _ = frame_of([every[a][b] for a, b in ((2, 2), (3, 2), (3, 4), (2, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] + 0.012 - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.016) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.036) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # The fold: a wedge of two sheets above the back, one sheet below the belly, piece by piece with the bones.
    ends = (0, *JOINTS, LENGTH)

    def add_fold(mesh, fold, island, places, foot, spare):
        x, y = LAYOUT[island]
        first, sign, edge = strip_start(island), 1 if fold == "dorsal" else -1, top if fold == "dorsal" else bot
        for a, b in zip(places, places[1:]):
            if b in JOINTS:     # overlap the next piece a little, or the smallest nod would show a slit
                b += 0.16
            quad = [(a, -root_of(a)), (b, -root_of(b)), (b, fold_height(fold, b) + spare), (a, fold_height(fold, a) + spare)]
            wide = [min(foot, 0.5 * float(half_width(d))) if h < 0 else 0.0 for d, h in quad]
            for side in (1, -1) if foot else (1,):
                mesh.add([(side * w, float(edge(d)) + sign * h, z(d)) for (d, h), w in zip(quad, wide)], [(x + (d - first) * DENSITY, y + (FOLD_ROOM - h) * DENSITY - 1) for d, h in quad],
                         outward=(side, 0, 0), island=island, attrs=quad, mirrored=side < 0)

    folds = []
    for i, name in enumerate(CHAIN):
        inner = [d for d in STATIONS[i] if ends[i] < d < ends[i + 1]]
        for fold in ("dorsal", "anal"):
            start = FOLD[fold][0][0]
            if start >= ends[i + 1]:
                continue
            extra = [2.62, 2.85, 3.20, 4.10] if i == 0 else [12.50] if fold == "anal" and i == 3 else []
            places = [d for d in inner if d > start and i] + extra + [max(ends[i], start), ends[i + 1]] + ([23.80] if i == len(CHAIN) - 1 else [])
            island = f"{fold}_{1 if i < SECOND_STRIP else 2}" if fold == "dorsal" else "anal"
            add_fold(model.mesh(name), fold, island, sorted({*places}), FOLD_FOOT if fold == "dorsal" else 0, 0)
            far = [max(ends[i], start), ends[i + 1]] + ([2.85] if i == 0 else [22.30] if i == len(CHAIN) - 1 else [])
            folds.append((name, fold, island, sorted(far)))

    model.add_far(loft, np.zeros(2), stretches, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])],
                  without=("jaw",), tolerance=0.0035)
    for name, fold, island, places in folds:
        add_fold(model.far[name], fold, island, places, 0, 0.03)
    return model, corners


NECK = 3.60     # the head turns about this point


def strip_start(island):
    return {"dorsal_1": FOLD["dorsal"][0][0], "dorsal_2": JOINTS[SECOND_STRIP - 1], "anal": FOLD["anal"][0][0]}[island]


def root_of(d):
    return min(FOLD_ROOT, float(top(d) - bot(d)) / 2 + 0.02)


def fold_height(fold, d):
    return float(np.interp(d, *FOLD[fold]))


# ---------------------------------------------------------------------------------------------
# Texture. The animal has one colour and no pattern at all, so what keeps it from looking like a hose is the change
# of that green along the body, the muscles and folds painted into it, and its leathery skin.

HEAD, NECK_GREEN = (166, 176, 62), (136, 154, 68)       # yellowish green, then olive
TRUNK, REAR, TAIL = (114, 140, 70), (114, 144, 62), (144, 160, 62)
FIN = (152, 180, 66)
SHADE, DEEP = (62, 82, 40), (34, 44, 26)                # in folds, and in holes
LIP_GREEN = (176, 172, 92)

GIRTH_AT = np.linspace(1.35, 23.4, 90)
GIRTH = np.array([(lambda ring: np.hypot(*np.diff(ring[:, :2], axis=0).T).sum())(section(d)) for d in GIRTH_AT])


def ridge(x, y, seed, width):
    """Thin winding lines, 0..1: where smooth noise passes through its middle."""
    return step(width, 0.25 * width, np.abs(noise(x, y, seed) - 0.5))


def paint_skin(mask, attrs, corners):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    s = t * np.interp(d, GIRTH_AT, GIRTH)       # way round the body from the back, in units
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    colour = ramp(d + 0.5 * (noise(d * 1.3, s * 1.6, 9) - 0.5), [0.0, 2.1, 3.3, 5.5, 10.0, 16.0, 21.0, 24.0],
                  [HEAD, HEAD, (152, 160, 62), NECK_GREEN, TRUNK, REAR, TAIL, (146, 154, 60)])
    # Form: a dark back beside the fin with a furrow below it, a full flank, a greyer and paler belly.
    behind = step(2.6, 4.6, d)
    colour *= (1 + behind * (np.interp(t, [0.0, 0.07, 0.14, 0.22, 0.36, 0.52, 0.66, 0.80, 0.92, 1.0], [0.80, 0.80, 0.86, 0.96, 1.08, 1.10, 1.04, 1.03, 1.10, 1.14]) - 1))[..., None]
    colour = mix(colour, (146, 152, 96), 0.45 * step(0.74, 0.98, t) * behind)
    colour = mix(colour, (184, 178, 92), 0.40 * step(0.66, 0.95, t) * (1 - behind))
    colour = mix(colour, SHADE, 0.22 * step(0.045, 0.015, np.abs(t - 0.155 - 0.012 * noise(d * 0.9, d * 0, 14))) * step(3.6, 5.5, d) * step(23, 18, d))
    # the muscle segments show faintly as slanting bands on the trunk
    band = np.sin(2 * np.pi * (d + 0.55 * np.abs(t - 0.46) * 2) / 0.95)
    colour *= (1 + 0.030 * band * step(4.0, 6.5, d) * step(0.10, 0.25, t) * step(0.92, 0.75, t))[..., None]
    # clouds in the green, and the grain of the skin
    colour *= (1 + 0.13 * (noise(d * 0.8, s * 1.5, 3) - 0.5) + 0.08 * (noise(d * 3, s * 3.4, 4) - 0.5) + 0.045 * (paintkit.cell_random(xs, ys, 5) - 0.5))[..., None]

    # Leather: fine wrinkles on neck and throat, which grow faint along the flank.
    slant = s + 0.25 * d
    grain = 0.55 * noise(d * 11.0, slant * 25.0, 11) + 0.45 * noise(d * 19.0 + 7, (s - 0.35 * d) * 21.0, 12) - 0.5
    where = step(1.7, 3.0, d) * np.interp(d, [3.0, 5.0, 9.0, 24.0], [1.0, 0.75, 0.40, 0.30])
    colour *= (1 + 0.40 * np.clip(grain, -0.30, 0.16) * where)[..., None]
    # low lengthwise folds, strongest on the throat
    warp = 0.22 * (noise(d * 0.8, s * 0.8, 15) - 0.5)
    fold = ridge(d * 0.60, (s + warp) * 6.5, 16, 0.09)
    where = 0.50 * step(1.5, 2.1, d) * step(3.7, 2.9, d) * step(0.56, 0.72, t) * step(0.98, 0.84, t) + 0.20 * step(4.0, 6.0, d) * step(0.16, 0.24, t) * step(0.95, 0.85, t)
    colour = mix(colour, SHADE, fold * where)
    return paint_head(colour, x, y, d, k, ring, t)


def line(d, y, points, half, soft=0.02):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(colour, x, y, d, k, ring, t):
    """What is drawn over the ground: muscles, the mouth, folds of skin, the gill opening, the hollow of the eye."""
    low = k > 1.6
    side = k > 0.9
    # the great muscle of the jaw, swelling behind the eye, with a soft hollow round it
    bulge = np.hypot((d - 2.15) / 0.80, (y - 1.62) / 0.52)
    colour *= (1 + (0.13 * step(1.0, 0.2, bulge) - 0.13 * step(0.26, 0.0, np.abs(bulge - 1.16)) * step(1.2, 1.5, d)) * side)[..., None]
    # the crown is darker, with a shallow groove along its middle
    colour = mix(colour, (112, 122, 46), 0.50 * step(0.13, 0.0, t) * step(3.0, 2.4, d))
    colour = mix(colour, SHADE, 0.35 * step(0.035, 0.015, x) * step(1.1, 1.6, d) * step(2.7, 2.4, d) * (t < 0.3))
    # snout: a paler ridge from the eye forward, and a few pores
    colour = mix(colour, (188, 180, 84), 0.45 * line(d, y, [(0.10, 1.26), (0.50, 1.40)], 0.03, 0.05) * (ring < MOUTH) * side)
    for at, high in ((0.33, 1.18), (0.50, 1.12), (0.36, 1.40)):
        colour = mix(colour, SHADE, 0.6 * (np.maximum(np.abs(d - at), np.abs(y - high)) < 0.0125))

    # the cleft of the mouth with its lighter lip, and the dark fold behind the corner
    lip = mouth(d)
    ahead = ring < MOUTH + 0.02
    colour = mix(colour, LIP_GREEN, 0.60 * step(0.085, 0.045, np.abs(y - lip - 0.065)) * ahead * low)
    colour = mix(colour, (48, 48, 36), 0.80 * (y < lip + 0.022) * ahead * low)
    colour = mix(colour, DEEP, 0.85 * line(d, y, [(1.30, 0.850), (1.50, 0.790), (1.68, 0.710)], 0.018) * (ring >= MOUTH) * low)
    # creases: they fan back from the corner of the mouth to throat and gill opening
    for points, strength in (([(1.62, 0.76), (2.05, 0.80), (2.60, 0.74), (3.10, 0.78)], 0.42), ([(1.66, 0.62), (2.15, 0.62), (2.75, 0.58), (3.25, 0.66)], 0.50),
                             ([(1.52, 0.55), (2.05, 0.47), (2.70, 0.43), (3.30, 0.48)], 0.50), ([(1.50, 0.45), (2.00, 0.35), (2.60, 0.31), (3.20, 0.33)], 0.42),
                             ([(3.05, 1.45), (3.24, 1.18), (3.27, 0.90), (3.20, 0.62)], 0.34), ([(3.78, 1.12), (3.88, 0.88), (3.80, 0.60)], 0.26),
                             ([(1.02, 1.02), (1.25, 0.99), (1.45, 0.92)], 0.30)):
        colour = mix(colour, SHADE, strength * line(d, y, points, 0.012) * low)
        above = [(a, b + 0.055) for a, b in points]
        colour = mix(colour, (190, 188, 92), 0.45 * strength * line(d, y, above, 0.012) * low)
    # the gill opening: a small dark hole with a swollen rim
    away = np.hypot((d - GILL[0]) / 0.092, (y - GILL[1]) / 0.125)
    colour = mix(colour, (160, 164, 80), 0.60 * step(1.85, 1.45, away) * low)
    colour = mix(colour, (30, 28, 30), 0.95 * step(1.10, 0.92, away) * low)
    # the eye lies in a hollow
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    return mix(colour, (96, 104, 48), 0.65 * step(1.65, 1.15, socket) * (k > 1.2) * (ring < MOUTH + 1))


def paint_jaw(attrs):
    """Yellowish green like the snout, with a pale lip and folds that run on into the throat."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.2, 3.0, 4.0], [LIP_GREEN, (168, 175, 68), (158, 169, 60), (164, 173, 66), (173, 178, 74)])
    colour *= (1 + 0.12 * (noise(d * 4, k * 3, 7) - 0.5) + 0.045 * (noise(d * 30, k * 25, 8) - 0.5))[..., None]
    for at in (1.75, 2.45, 3.2):
        colour = mix(colour, SHADE, 0.34 * step(0.14, 0.05, np.abs(k - at - 0.08 * np.sin(5 * d))) * step(0.60, 1.10, d))
    return mix(colour, (70, 68, 48), 0.60 * (k < 1.10))


def paint_eye(attrs):
    """A blue-violet ring round a dark pupil, paler towards its outer edge, a dark rim and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.45, 0.62, 0.80], [(76, 78, 176), (108, 108, 206), (158, 164, 214)])
    colour *= np.interp(b, [-0.9, 0.9], [1.10, 0.90])[..., None]
    colour = np.where((radius < 0.47)[..., None], (14, 16, 40), colour)
    colour = np.where((radius > 0.86)[..., None], (50, 50, 74), colour)
    colour = np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.18)) < 0.10)[..., None], (226, 234, 250), colour)
    return colour, radius <= 1.0


def paint_fold(attrs, fold):
    """The fin: thick skin, a fresher green than the body, with fine pleats running back and up, and a lighter edge."""
    d, h = attrs[..., 0], attrs[..., 1]
    high = np.interp(d, *FOLD[fold])
    share = np.clip(h / np.maximum(high, 1e-3), 0, 1)
    base = ramp(d, [2.5, 4.5, 9.0, 16.0, 24.0], [(172, 184, 66), (160, 182, 66), FIN, (152, 180, 64), (166, 180, 68)])
    colour = base * np.interp(share, [0.0, 0.18, 0.55, 1.0], [0.72, 0.88, 1.0, 1.06])[..., None]
    colour *= (1 + 0.12 * (noise(d * 1.4, h * 5, 21) - 0.5))[..., None]
    # The pleats keep their distance: they start at the foot, lean back and fade before the edge.
    way = (h - 0.16 * d + 0.030 * noise(d * 1.6, h * 2, 22)) / 0.105
    pleat = step(0.30, 0.10, np.abs(way - np.round(way))) * step(0.12, 0.42, noise(d * 0.8, way * 0.9, 23))
    colour = mix(colour, SHADE, 0.27 * pleat * step(0.98, 0.75, share))
    colour = mix(colour, (202, 210, 100), 0.55 * (high - h < 0.030))
    return colour, h <= high


def paint_teeth(colour, alpha):
    """Long, thin, pointed teeth, wide apart. The gum lies at the top of the upper row and at the foot of the lower."""
    x0, y0 = LAYOUT["teeth"]
    for row, teeth in enumerate((((1, 5), (5, 6), (10, 4), (15, 6), (21, 4), (26, 4), (32, 3), (38, 3)), ((2, 5), (6, 6), (12, 4), (18, 5), (24, 3), (30, 3), (36, 2)))):
        y = y0 + row * (TEETH + 2)
        for at, long_ in teeth:
            for j in range(long_ + 1):
                for column in range(2 if j < 0.55 * long_ else 1):
                    colour[y + j, x0 + at + column], alpha[y + j, x0 + at + column] = (246, 244, 234), True


def paint(model, corners):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs, corners)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    # the inside of the mouth: greyish violet, pale along the lips, dark in the throat
    px, py = LAYOUT["mouth"]
    colour[py:py + GUM, px:px + PATCH] = ramp(np.linspace(0, 1, GUM), [0.0, 0.3, 0.7, 1.0], [(56, 48, 66), (92, 80, 104), (108, 95, 118), (140, 128, 146)])[:, None]
    alpha[py:py + GUM, px:px + PATCH] = True
    px, py = LAYOUT["nostril"]
    colour[py:py + TUBE, px:px + TUBE] = ramp(np.linspace(0, 1, TUBE), [0.0, 0.2, 0.3, 1.0], [(186, 184, 96), (186, 184, 96), (166, 172, 72), (150, 158, 62)])[:, None]
    alpha[py:py + TUBE, px:px + TUBE] = True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name in ("dorsal_1", "dorsal_2", "anal"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin, cut = paint_fold(attrs, name.split("_")[0])
        fin, mask = paintkit.bleed(fin, mask & cut, 1)      # or the upper edge would sample nothing in places
        colour[mask], alpha[mask] = fin[mask], True
    paint_teeth(colour, alpha)
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The whole body is one wave, so they are made from the curve it follows: `curve(share, phase)` is how
# far the middle line lies to the animal's right, in units, at a share of the length.

NODES = np.array([0.0, NECK, *JOINTS, LENGTH])


def headings(curve, phase):
    """Where each bone points, in degrees; positive turns the hind end to the left."""
    x = np.array([curve(d / LENGTH, phase) for d in NODES])
    x = np.concatenate([[x[0]], x[2:]])
    return -np.degrees(np.arcsin(np.clip(np.diff(x) / np.diff(np.concatenate([[0.0], NODES[2:]])), -0.95, 0.95)))


def follow(clip, curve, pitch=lambda i, phase: 0.0, twist=lambda i, phase: 0.0, height=None):
    """Bends the chain of bones along a curve."""
    for i, name in enumerate(CHAIN):
        def turn(phase, i=i):
            way = headings(curve, phase)
            return pitch(i, phase), way[i] - (way[i - 1] if i else 0.0), twist(i, phase)
        clip.rotate(name, turn)
    if height is not None:
        clip.track("root", "position", height)
    return clip


def wave(head, tail, length, cycles=1, bend=1.6):
    """A travelling wave whose height grows from `head` to `tail`; all in shares of the length of the fish."""
    return lambda s, phase: LENGTH * (head + (tail - head) * s ** bend) * np.sin(2 * np.pi * (cycles * phase - s / length))


def lowest(clip, phase):
    """How far a fish lying on its side reaches below the middle of its neck: the root rises by that, so that it
    writhes on the ground and not in it. `clip` gives the rotation of each bone at a phase."""
    point, turn, low = np.zeros(3), np.eye(3), []
    roll = np.radians(90)
    turn = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    pivots = np.array([(0, (top(d) + bot(d)) / 2, d) for d in (NECK, *JOINTS, LENGTH)])
    ways = np.diff(pivots, axis=0)
    for i, name in enumerate(CHAIN):
        rx, ry, rz = np.radians(clip[name](phase)) * (-1, -1, 1)
        rot_x = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        rot_y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        rot_z = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        turn = turn @ rot_z @ rot_y @ rot_x
        if i == 0:
            low += [(turn @ (0, 0, d - NECK))[1] - float(np.hypot(turn[1, 0] * w, turn[1, 1] * 1.05)) for d, w in ((0.1, 0.17), (1.35, 0.54), (2.25, 0.78))]
        for share in (0.0, 0.5, 1.0):
            d = float(np.interp(share, [0, 1], [[NECK, *JOINTS][i], [*JOINTS, LENGTH][i]]))
            half = np.array([half_width(d), (top(d) - bot(d)) / 2 + 0.28])
            low.append((point + turn @ (share * ways[i]))[1] - float(np.hypot(turn[1, 0] * half[0], turn[1, 1] * half[1])))
        point = point + turn @ ways[i]
    return min(low)


def animations():
    clips = {}

    # Resting: the belly on the ground, the body in a lasting curve that hardly drifts, and the mouth
    # slowly opening and closing, which pumps water over the gills.
    idle = animkit.Clip(8.0, 48)
    amount = lambda s: 0.066 * np.clip((s - 0.10) / 0.35, 0, 1) ** 1.2

    def rest(s, phase):
        return LENGTH * amount(s) * np.sin(2 * np.pi * 1.12 * (s - 0.10) + 0.16 * animkit.sine(phase, 1, 100 * s))
    follow(idle, rest, pitch=lambda i, phase: (0.2 * animkit.sine(phase, 2, 40), 0, 0, 0, -0.3, -1.2, -1.8)[i],
           height=lambda phase: (0, -0.130, 0))
    idle.rotate("jaw", lambda phase: (5.0 - 3.5 * np.cos(2 * np.pi * 2 * phase), 0, 0))
    clips["idle"] = idle

    # Cruising, half a length a second: nearly one and a half waves on the body, 0.8 beats a second.
    swim = follow(animkit.Clip(1.25, 32), wave(0.006, 0.062, 0.72))
    swim.hold("jaw", "rotation", (2, 0, 0))
    clips["swim"] = swim

    # Fleeing: two and a half beats a second.
    dart = follow(animkit.Clip(0.4, 24), wave(0.010, 0.080, 0.84))
    clips["dart"] = dart

    # Out of the water, on its side: it writhes, winding its rear round so that the curves lie on the ground.
    flop = animkit.Clip(2.4, 64)
    curve = wave(0.036, 0.088, 0.90, cycles=2, bend=1.0)
    twist = lambda i, phase: (0, -6, -7, -7, -7, -6, -5)[i] * (1 + 0.25 * animkit.sine(phase, 1, 40 * i))
    turns = {name: (lambda phase, i=i: (0.0, headings(curve, phase)[i] - (headings(curve, phase)[i - 1] if i else 0.0), twist(i, phase))) for i, name in enumerate(CHAIN)}
    follow(flop, curve, twist=twist)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.02 - lowest(turns, phase) - 1.27, 0))
    flop.rotate("jaw", lambda phase: (12 + 9 * animkit.sine(phase, 2, 40), 0, 0))
    clips["flop"] = flop

    # Threatening and striking, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (40, 0, 0))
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
    fish, strips_at = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(4, 2, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, strips_at))
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for island in sorted({face.island for face in fish.faces()}):
            spots = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, spots.min(axis=0), spots.max(axis=0))
        check_layout(fish)
