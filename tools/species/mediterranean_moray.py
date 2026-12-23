"""Mediterranean moray (Muraena helena): model, texture and animations.

    python tools/species/mediterranean_moray.py            writes the three asset files
    python tools/species/mediterranean_moray.py --layout   writes a texture that shows the layout instead

An adult of 80 cm total length at real size: 16 units to the block, so 12.8 units from the snout to the tip
of the tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin, with
the belly at 0.2. Proportions are measured from photographs of living and landed fish: gill opening at 14 %
of the length, corner of the mouth at 8 %, eye at 5 %, greatest depth 10 % behind the head, anal fin from
the middle of the body. It has neither pectoral nor pelvic fins, and no scales.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "mediterranean_moray"
WIDTH, HEIGHT = 512, 256
DENSITY = 58        # texels per unit: a texel is about 1 mm of fish
EYE_DENSITY = 110
LENGTH = 12.8


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline without the fins from the corner of the mouth on: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.02, 1.310, 0.338, 0.272),
    (1.28, 1.458, 0.262, 0.350),
    (1.62, 1.530, 0.214, 0.396),
    (2.05, 1.512, 0.202, 0.378),
    (2.50, 1.488, 0.200, 0.386),
    (3.40, 1.474, 0.200, 0.394),
    (4.25, 1.430, 0.200, 0.386),
    (5.20, 1.366, 0.200, 0.366),
    (6.00, 1.290, 0.202, 0.340),
    (6.90, 1.196, 0.216, 0.304),
    (7.75, 1.100, 0.242, 0.262),
    (8.60, 0.996, 0.284, 0.214),
    (9.40, 0.900, 0.332, 0.168),
    (10.30, 0.816, 0.384, 0.124),
    (11.10, 0.750, 0.430, 0.088),
    (11.90, 0.688, 0.482, 0.054),
    (12.55, 0.622, 0.558, 0.016),
    (12.62, 0.592, 0.592, 0.0),
    (12.80, 0.592, 0.592, 0.0),
])
# The chain that bends: where each bone hands over to the next.
CHAIN = ("body", "trunk", "rear", "rear_2", "tail", "tail_2", "caudal_fin")
JOINTS = (2.50, 4.25, 6.00, 7.75, 9.40, 11.10)

# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. Round behind the head, a slim lens towards the tail.
FRONT_SHAPE = np.array([(0.36, 0.030), (0.68, 0.130), (0.91, 0.300), (1.00, 0.520), (0.94, 0.735), (0.71, 0.895), (0.37, 0.975)])
REAR_SHAPE = np.array([(0.30, 0.055), (0.62, 0.180), (0.89, 0.340), (1.00, 0.510), (0.89, 0.680), (0.62, 0.830), (0.30, 0.950)])
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate
MOUTH = 4       # ring at the corner of the mouth

# The upper jaw: d, height of its top and of its lip, half width. A long, narrow snout, blunt at the tip.
SNOUT = [(0.030, 0.892, 0.772, 0.078), (0.180, 0.976, 0.744, 0.138), (0.430, 1.022, 0.722, 0.170), (0.790, 1.132, 0.652, 0.214)]
SNOUT_SHAPE = np.array([(0.42, 0.030), (0.78, 0.150), (0.97, 0.420), (1.00, 0.720), (0.96, 1.000)])
# The lower jaw: d, half width, height of the lip, height of the chin. Bowed, so that the mouth never quite closes.
JAW = [(0.045, 0.066, 0.746, 0.632), (0.180, 0.122, 0.724, 0.562), (0.430, 0.156, 0.690, 0.482), (0.790, 0.202, 0.630, 0.370), (1.100, 0.268, 0.560, 0.304)]

# Height of the fold of skin that is the fin: above the back, and below the belly.
FOLD = {"dorsal": ([1.42, 1.70, 2.10, 2.50, 4.25, 6.00, 7.75, 9.40, 11.10, 12.10, 12.55, 12.80], [0.0, 0.045, 0.080, 0.095, 0.115, 0.135, 0.150, 0.155, 0.140, 0.108, 0.072, 0.010]),
        "anal": ([6.20, 6.60, 7.75, 9.40, 11.10, 12.10, 12.55, 12.80], [0.0, 0.055, 0.100, 0.118, 0.112, 0.090, 0.064, 0.010])}
FOLD_ROOM = 0.18    # height of its strip on the texture
FOLD_ROOT = 0.045   # how deep it stands in the body


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, and of its painted end behind the corner."""
    return np.interp(d, [0.03, 0.18, 0.43, 0.79, 1.02, 1.16], [0.772, 0.744, 0.722, 0.652, 0.578, 0.505])


def section(d, points=POINTS):
    """Half ring of the trunk. A ring of fewer points lays some of them together, whose faces then vanish."""
    share = np.interp(d, [1.02, 3.4, 8.6], [0.0, 0.0, 1.0])
    shape = FRONT_SHAPE * (1 - share) + REAR_SHAPE * share
    ring = np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])
    if points < POINTS:
        ring[1] = (ring[1] + ring[2]) / 2 + (0.06 * half_width(d), 0, 0)
        ring[7] = (ring[7] + ring[6]) / 2 + (0.06 * half_width(d), 0, 0)
        ring[2], ring[6] = ring[1], ring[7]
    return ring


def snout(d, high, lip, w):
    arch = np.interp(d, [0.05, 0.18], [0.10, 1.0])
    palate = [(0.66 * w, lip + 0.030 * arch, z(d)), (0.34 * w, lip + 0.050 * arch, z(d)), (0, lip + 0.056 * arch, z(d))]
    ring = np.array([(0, high, z(d)), *((fx * w, high - fy * (high - lip), z(d)) for fx, fy in SNOUT_SHAPE), *palate])
    if d < 0.1:     # the snout is round when seen from above
        ring[:, 2] += 0.045 * (ring[:, 0] / w) ** 2
    return ring


# Where the rings behind the mouth lie, bone by bone. The texture of the fish lies in two strips; the ring where
# the second begins is there twice.
STATIONS = [(1.02, 1.28, 1.62, 2.05), (2.50, 3.40), (4.25, 5.20), (6.00, 6.90), (7.75, 8.60), (9.40, 10.30), (11.10, 11.90, 12.55)]
SECOND_STRIP = 3        # the bone it begins with


def rings():
    """All rings, and the first and last one of each bone."""
    result, stretches = [snout(*ring) for ring in SNOUT], {}
    for i, (name, stations) in enumerate(zip(CHAIN, STATIONS)):
        first = 0 if i == 0 else len(result) if i == SECOND_STRIP else len(result) - 1
        for d in stations[(0 if i in (0, SECOND_STRIP) else 1):]:
            result.append(section(d, POINTS if d < 9.3 else 7))
        if i < len(JOINTS):
            result.append(section(JOINTS[i], POINTS if JOINTS[i] < 9.3 else 7))
        stretches[name] = (first, len(result) - 1)
    return result, stretches


EYE = dict(d=0.610, y=0.915, radius=0.098)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2
GILL = (1.90, 0.600)

# Where each part lies on the texture: its top left corner.
LAYOUT = {"front": (2, 2), "rear": (2, 116), "dorsal_1": (2, 208), "dorsal_2": (2, 224), "anal": (2, 240), "jaw": (410, 2),
          "eye": (410, 44), "mouth": (440, 44), "teeth": (410, 74), "nostril": (450, 44)}
PATCH = 6       # width of the patch for the inside of the mouth
GUM = 22        # its height
TEETH = 7       # texels a row of teeth is high
TUBE = 8        # side of the patch for the nostrils


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.85, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, float((top(d) + bot(d)) / 2), z(d)))
        parent = name
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", (0, 0.575, z(1.05)))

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
        ring, reach = every[first], 0.03 + 0.56 * float(half_width(joint))
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.82, 0.94, 1) + centre - (0, 0, reach)
        for k in range(POINTS - 1):
            uvs = [loft.flat[first][k] + (reach * DENSITY, 0), loft.flat[first][k], loft.flat[first][k + 1], loft.flat[first][k + 1] + (reach * DENSITY, 0)]
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])], uvs, inside=centre, island="skin", mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open. Its floor closes the view through the gap.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        return [(0, lip - 0.022, z(d)), (w, lip, z(d)), (np.interp(d, [0.4, 1.1], [0.95, 0.83]) * w, chin + 0.50 * depth, z(d)), (0.60 * w, chin + 0.13 * depth, z(d)), (0, chin, z(d))]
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
    upper = [(0.74 * float(np.interp(d, *np.array(SNOUT).T[[0, 3]])), float(mouth(d)) + 0.012, z(d)) for d in (0.10, 0.18, 0.43, 0.86)]
    lower = [(0.88 * float(np.interp(d, *np.array(JAW).T[[0, 1]])), float(np.interp(d, *np.array(JAW).T[[0, 2]])) - 0.014, z(d)) for d in (0.09, 0.18, 0.43, 0.82)]
    for mesh, row, sign, v in ((body, upper, -1, ty), (jaw, lower, 1, ty + TEETH + 2)):
        for a, b in zip(row, row[1:]):
            for side in (1, -1):
                points = [(a[0] * side, a[1], a[2]), (b[0] * side, b[1], b[2]), (b[0] * side, b[1] + sign * high, b[2]), (a[0] * side, a[1] + sign * high, a[2])]
                us = [tx + (p[2] - row[0][2]) * DENSITY for p in points]
                mesh.add(points, [(us[0], v), (us[1], v), (us[2], v + TEETH), (us[3], v + TEETH)], outward=(side, 0, 0), island="teeth", mirrored=True)

    # Nostrils: a pair of tubes on the tip of the snout, and a shorter pair above the eyes.
    nx, ny = LAYOUT["nostril"]
    for base, way, radius in (((0.060, 0.845, z(0.085)), (0.040, 0.030, -0.120), 0.022), ((0.098, 1.030, z(0.530)), (0.030, 0.100, -0.022), 0.026)):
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
    spot[0] = centre[0] + 0.008 - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.026) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # The fold: one sheet above the back and one below the belly, piece by piece with the bones.
    ends = (0, *JOINTS, LENGTH)
    for i, name in enumerate(CHAIN):
        inner = [d for d in STATIONS[i] if ends[i] < d < ends[i + 1]]
        for fold, sign in (("dorsal", 1), ("anal", -1)):
            start = FOLD[fold][0][0]
            places = sorted({ends[i], *inner, ends[i + 1], max(ends[i], min(start, ends[i + 1]))} | ({1.70} if i == 0 else set()))
            island = "anal" if fold == "anal" else "dorsal_1" if i < SECOND_STRIP else "dorsal_2"
            x, y = LAYOUT[island]
            first = strip_start(island)
            for a, b in zip(places, places[1:]):
                if a < start:
                    continue
                if b in JOINTS:     # overlap the next piece a little, or the smallest nod would show a slit
                    b += 0.05
                quad = [(a, -root_of(a)), (b, -root_of(b)), (b, fold_height(fold, b) + 0.012), (a, fold_height(fold, a) + 0.012)]
                edge = top if sign > 0 else bot
                model.mesh(name).add([(0, float(edge(d)) + sign * h, z(d)) for d, h in quad], [(x + (d - first) * DENSITY, y + (FOLD_ROOM - h) * DENSITY - 1) for d, h in quad],
                                     outward=(-1, 0, 0), island=island, attrs=quad)

    model.add_far(loft, np.zeros(2), stretches, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("dorsal_1", "dorsal_2", "anal"), without=("jaw",), tolerance=0.0058)
    return model, corners


NECK = 2.05     # the head turns about this point


def strip_start(island):
    return {"dorsal_1": FOLD["dorsal"][0][0], "dorsal_2": JOINTS[SECOND_STRIP - 1], "anal": FOLD["anal"][0][0]}[island]


def root_of(d):
    return min(FOLD_ROOT, float(top(d) - bot(d)) / 2)


def fold_height(fold, d):
    return float(np.interp(d, *FOLD[fold]))


# ---------------------------------------------------------------------------------------------
# Texture. Places on the skin are (d, v): `v` runs round the body in units, as the texture does.

GROUND = (86, 64, 67)       # purplish brown
BLUE = (62, 54, 72)         # towards the fins and the tail
HEAD = (84, 74, 92)         # violet grey
GOLD, CREAM, WHITE = (228, 184, 72), (236, 208, 122), (232, 226, 190)


class Specks:
    """Blots of paint on the skin: centre, half length, half breadth, angle, brightness."""

    def __init__(self):
        self.list = []

    def add(self, d, v, length, breadth, angle, light):
        self.list.append((d, v, length, breadth, angle, light))

    def draw(self, mask, corner):
        """How much of each texel a blot covers, and how bright the blot is."""
        cover, light = np.zeros(mask.shape), np.ones(mask.shape)
        for d, v, a, b, angle, shine in self.list:
            cx, cy, reach = z(d) * DENSITY + corner[0], v * DENSITY + corner[1], int(max(a, b) * DENSITY) + 2
            x0, x1, y0, y1 = max(int(cx) - reach, 0), min(int(cx) + reach + 1, mask.shape[1]), max(int(cy) - reach, 0), min(int(cy) + reach + 1, mask.shape[0])
            if x0 >= x1 or y0 >= y1:
                continue
            ys, xs = np.mgrid[y0:y1, x0:x1] + 0.5
            along, across = (xs - cx) * np.cos(angle) + (ys - cy) * np.sin(angle), (ys - cy) * np.cos(angle) - (xs - cx) * np.sin(angle)
            size = np.hypot(along / (a * DENSITY), across / (b * DENSITY))
            inside = np.clip((1 - size) * min(a, b) * DENSITY + 0.5, 0, 1)
            # three tones only: full, edge, nothing
            inside = np.where(inside > 0.62, 1.0, np.where(inside > 0.25, 0.45, 0.0))
            better = inside > cover[y0:y1, x0:x1]
            cover[y0:y1, x0:x1][better] = inside[better]
            light[y0:y1, x0:x1][better] = shine
        return cover * mask, light


class Skin:
    """The span of `v` between back and belly at each length."""

    def __init__(self):
        lofted = Loft([section(d) for d in np.linspace(1.02, 12.55, 120)], 1.0, anchor=WIDEST)
        self.d = np.linspace(1.02, 12.55, 120)
        self.low = np.array([flat[0, 1] for flat in lofted.flat])
        self.high = np.array([flat[-1, 1] for flat in lofted.flat])

    def v(self, d, t):
        low, high = np.interp(d, self.d, self.low), np.interp(d, self.d, self.high)
        return low + t * (high - low)

    def girth(self, d):
        return np.interp(d, self.d, self.high) - np.interp(d, self.d, self.low)


def rosettes(skin, rng):
    """Centres and radii of the blotches of the rear half: columns of four, then three, then two, each a little out of line."""
    result, d, column = [], 2.50, 0
    while d < 10.3:
        count = 4 if d < 6.9 else 3 if d < 8.8 else 2
        gap = np.interp(d, [2.5, 6.0, 8.5, 10.3], [0.45, 0.40, 0.345, 0.27])
        radius = min(0.5 * gap, 0.47 * skin.girth(d) / count, np.interp(d, [6.0, 8.5, 10.3], [0.172, 0.150, 0.120]))
        for row in range(count):
            share = (row + 0.5 + (0.13 if column % 2 else -0.13)) / count + rng.uniform(-0.02, 0.02)
            at = np.clip(skin.v(d, share), skin.v(d, 0.06) + radius, skin.v(d, 0.97) - 0.9 * radius)
            result.append((d + (rng.uniform(-0.12, 0.12) + 0.34 * (row % 2)) * gap, at, radius * rng.uniform(0.86, 1.04)))
        d += gap
        column += 1
    return np.array(result)


def specks():
    rng = np.random.default_rng(41)
    skin, blots = Skin(), Specks()
    centres = rosettes(skin, rng)
    taken = []

    # Fine specks behind the head, some of them run together. Towards the rear they gather round the centres of
    # the rosettes, which leaves a dark net between them and a brown spot in the middle of each.
    for _ in range(30000):
        d = rng.uniform(0.85, 5.9)
        t = rng.uniform(0.02, 0.985)
        v = skin.v(max(d, 1.02), t)
        whim = rng.uniform()
        size = np.interp(d, [0.9, 1.5, 2.2, 3.6, 5.6], [0.012, 0.017, 0.024, 0.031, 0.034]) * (0.62 + 0.85 * whim)
        room = np.interp(d, [0.9, 1.45, 1.8, 2.3, 4.0, 5.6], [0.30, 0.16, 0.082, 0.068, 0.080, 0.080]) * (0.80 + 0.45 * whim)
        gather = np.interp(d, [2.6, 5.4], [0.0, 1.0])
        if gather > 0:
            near = (np.hypot(centres[:, 0] - d, centres[:, 1] - v) / centres[:, 2]).min()
            if near > 1.55 - 0.75 * gather or near < 0.30 * gather:
                continue
        if d < 4.0 and noise(np.array(d * 6.0), np.array(v * 6.0), 31) < 0.24:    # a gap here and there
            continue
        if any(abs(d - a) < room and np.hypot(d - a, v - b) < room for a, b in taken):
            continue
        taken.append((d, v))
        blots.add(d, v, size * rng.uniform(1.0, 2.0), size, rng.uniform(-1.1, 1.1) + np.pi / 2, rng.uniform(0.80, 1.06))

    # Rosettes: a broken, uneven ring of blots round a brown middle.
    for d, v, radius in centres:
        if d < 5.9:
            continue
        count = int(round(np.interp(radius, [0.10, 0.14, 0.19], [4, 5, 7])))
        turn = rng.uniform(0, 2 * np.pi)
        missing = rng.integers(0, count) if rng.uniform() < 0.5 else -1
        for i in range(count):
            if i == missing:
                continue
            a = turn + 2 * np.pi * (i + rng.uniform(-0.16, 0.16)) / count
            spread, size = radius * rng.uniform(0.56, 0.74), radius * rng.uniform(0.19, 0.30)
            blots.add(d + spread * np.cos(a), v + spread * np.sin(a), size * rng.uniform(1.0, 1.7), size, a + np.pi / 2 + rng.uniform(-0.5, 0.5), rng.uniform(0.84, 1.08))

    # The tail: single spots, smaller and smaller.
    taken = []
    for _ in range(1500):
        d = rng.uniform(10.25, 12.45)
        v = skin.v(d, rng.uniform(0.14, 0.86))
        room = np.interp(d, [10.3, 12.4], [0.160, 0.120])
        if all(np.hypot(d - a, v - b) > room for a, b in taken):
            taken.append((d, v))
            size = np.interp(d, [10.3, 12.4], [0.040, 0.020]) * rng.uniform(0.7, 1.15)
            blots.add(d, v, size * rng.uniform(1.0, 1.5), size, rng.uniform(0, 3), rng.uniform(0.86, 1.05))
    return blots


def paint_skin(mask, attrs, corners):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # The ground: brown on the flank, bluish towards the fins and the tail, a little paler below.
    cloud = noise(d * 2.6, t * 4, 3) - 0.5
    colour = np.broadcast_to(np.array(GROUND, float), (*mask.shape, 3)).copy()
    colour = mix(colour, BLUE, np.clip(0.75 * step(0.16, 0.03, t) + 0.60 * step(8.5, 12.0, d) + 0.35 * step(0.86, 1.0, t), 0, 1))
    colour *= (1 + 0.16 * cloud + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 4) - 0.5))[..., None]
    colour *= np.interp(t, [0.0, 0.10, 0.30, 0.50, 0.70, 0.86, 1.0], [0.88, 0.96, 1.05, 1.04, 0.98, 1.0, 1.06])[..., None]

    # The head: plain violet grey, paler along the jaws.
    violet = mix(np.broadcast_to(np.array(HEAD, float), colour.shape), (104, 94, 108), 0.75 * step(0.95, 0.70, y) * step(1.7, 0.9, d))
    violet = mix(violet, (66, 57, 72), 0.65 * step(1.02, 1.30, y) * step(0.7, 1.1, d))
    violet *= (1 + 0.14 * (noise(d * 7, y * 9, 6) - 0.5) + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 5) - 0.5))[..., None]
    share = step(1.86, 1.42, d + 0.10 * (y - 0.85) + 0.10 * (noise(d * 6, y * 6, 9) - 0.5))
    colour = mix(colour, violet, share)

    blots = specks()
    strips = np.split(mask, [LAYOUT["rear"][1] - 1])
    front = np.concatenate([strips[0], np.zeros_like(strips[1])])
    cover, light = np.zeros(mask.shape), np.ones(mask.shape)
    for part, corner in ((front, corners["front"]), (mask & ~front, corners["rear"])):
        c, l = blots.draw(part, corner)
        cover, light = np.where(part, c, cover), np.where(part, l, light)
    paint = ramp(d, [0.9, 1.9, 4.0, 6.5, 10.0, 12.0], [(176, 158, 130), (214, 176, 88), GOLD, CREAM, (236, 214, 146), WHITE])
    paint = mix(paint, WHITE, 0.30 * step(0.80, 0.97, t))
    snouty = (ring < MOUTH)
    cover = np.where(snouty, 0, cover)
    colour = mix(colour, paint * light[..., None], 0.96 * cover)
    return paint_head(colour, x, y, d, k, ring, t)


def line(d, y, points, half, soft=0.010):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(colour, x, y, d, k, ring, t):
    """What is drawn over the ground: the mouth, folds of skin, the gill opening, the ring round the eye."""
    low = k > 2.0
    # a few pale crumbs on snout and cheek
    for at, high in ((0.30, 0.86), (0.36, 0.79), (0.52, 0.77), (0.86, 1.02), (0.94, 0.86), (1.06, 1.10), (0.84, 0.72)):
        colour = mix(colour, (164, 150, 140), 0.65 * (np.maximum(np.abs(d - at), np.abs(y - high)) < 0.0125))
    # the cleft of the mouth with its lighter lip, and the dark fold behind the corner
    lip = mouth(d)
    ahead = ring < MOUTH + 0.02
    colour = mix(colour, (136, 122, 130), 0.55 * step(0.060, 0.030, np.abs(y - lip - 0.040)) * ahead * low * step(1.0, 0.65, d))
    colour = mix(colour, (52, 42, 50), 0.80 * (y < lip + 0.015) * ahead * low)
    colour = mix(colour, (36, 28, 34), 0.85 * line(d, y, [(0.98, 0.592), (1.10, 0.535), (1.17, 0.500)], 0.011) * (ring >= MOUTH) * low)
    # creases on the throat: they fan back from the corner of the mouth and before the gill opening
    for points, strength in (([(1.10, 0.62), (1.32, 0.56), (1.60, 0.52)], 0.36), ([(1.12, 0.45), (1.38, 0.42), (1.66, 0.43)], 0.45), ([(1.08, 0.38), (1.34, 0.335), (1.66, 0.33)], 0.40),
                             ([(1.60, 0.92), (1.70, 0.74), (1.70, 0.55), (1.62, 0.40)], 0.28)):
        colour = mix(colour, (40, 31, 38), strength * line(d, y, points, 0.008) * low)
        above = [(a, b + 0.024) for a, b in points]
        colour = mix(colour, (128, 114, 122), 0.5 * strength * line(d, y, above, 0.006) * low)
    # the gill opening: a small dark hole with a swollen rim
    away = np.hypot((d - GILL[0]) / 0.074, (y - GILL[1]) / 0.056)
    colour = mix(colour, (96, 80, 88), 0.85 * step(1.75, 1.45, away) * low)
    colour = mix(colour, (22, 16, 22), 0.95 * step(1.08, 0.92, away) * low)
    # the eye lies in a dark hollow
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    return mix(colour, (48, 40, 52), 0.70 * step(1.45, 1.15, socket) * (k > 1.2) * (ring < MOUTH + 1))


def paint_jaw(attrs):
    """Violet grey, paler than the snout, with a light lip."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.5, 2.2, 3.0, 4.0], [(126, 114, 126), (112, 101, 114), (100, 89, 102), (104, 93, 106), (112, 100, 110)])
    colour = mix(colour, (132, 120, 134), 0.5 * step(0.30, 0.08, d))
    colour = mix(colour, (86, 76, 90), 0.85 * step(0.55, 1.00, d))      # as dark as the cheek behind it
    colour *= (1 + 0.14 * (noise(d * 9, k * 4, 7) - 0.5))[..., None]
    for at in (2.35, 3.1):
        colour = mix(colour, (52, 42, 50), 0.40 * step(0.12, 0.05, np.abs(k - at)) * step(0.55, 0.85, d))
    return mix(colour, (44, 34, 40), 0.60 * (k < 1.12))


def paint_eye(attrs):
    """A white to pale yellow ring round a black pupil, a dark rim and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(226, 224, 212), (214, 214, 206), (184, 186, 190)])
    colour = np.where((radius < 0.60)[..., None], (226, 184, 92), colour)
    colour = np.where((radius < 0.47)[..., None], (12, 12, 20), colour)
    colour = np.where((radius > 0.86)[..., None], (52, 44, 58), colour)
    colour = np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.18)) < 0.10)[..., None], (240, 246, 252), colour)
    return colour, radius <= 1.0


def paint_fold(attrs, fold):
    """The fin: dark skin with a row of pale spots along its foot, a light, broken edge that grows wider to the rear."""
    d, h = attrs[..., 0], attrs[..., 1]
    high = np.interp(d, *FOLD[fold])
    share = np.clip(h / np.maximum(high, 1e-3), 0, 1)
    colour = mix(np.broadcast_to(np.array(BLUE, float), (*d.shape, 3)), (50, 44, 62), share)
    colour *= (1 + 0.10 * (noise(d * 6, h * 20, 21) - 0.5))[..., None]
    spots = np.random.default_rng(7 if fold == "dorsal" else 8)
    at, near = 1.8, np.full(d.shape, 9.0)
    while at < 12.5:
        lift = spots.uniform(0.25, 0.60) * np.interp(at, *FOLD[fold])
        near = np.minimum(near, np.hypot((d - at) / spots.uniform(0.9, 1.7), h - lift))
        at += spots.uniform(0.10, 0.34)
    colour = mix(colour, ramp(d, [2.0, 6.0, 11.0], [(186, 150, 78), (206, 178, 104), (214, 206, 172)]), 0.85 * (near < 0.0195) * (high > 0.06))
    # the edge: hardly lighter in front, then a thin pale line with breaks in it
    dash = noise(d * 7, d * 0, 24)
    strength = np.interp(d, [2.0, 5.0, 8.0], [0.25, 0.60, 0.95]) * (dash > np.interp(d, [2.0, 5.0, 9.0], [0.55, 0.42, 0.25]))
    colour = mix(colour, (206, 200, 186), strength * (high - h < np.interp(d, [4.0, 9.0], [0.018, 0.024])))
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
    # the inside of the mouth: pale flesh along the lips, darker in the throat
    px, py = LAYOUT["mouth"]
    colour[py:py + GUM, px:px + PATCH] = ramp(np.linspace(0, 1, GUM), [0.0, 0.3, 0.7, 1.0], [(120, 84, 92), (172, 136, 142), (206, 182, 186), (190, 172, 182)])[:, None]
    alpha[py:py + GUM, px:px + PATCH] = True
    px, py = LAYOUT["nostril"]
    colour[py:py + TUBE, px:px + TUBE] = ramp(np.linspace(0, 1, TUBE), [0.0, 0.2, 0.3, 1.0], [(172, 156, 158), (172, 156, 158), (104, 90, 104), (76, 66, 80)])[:, None]
    alpha[py:py + TUBE, px:px + TUBE] = True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name in ("dorsal_1", "dorsal_2", "anal"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin, cut = paint_fold(attrs, name.split("_")[0])
        colour[mask], alpha[mask] = fin[mask], cut[mask]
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
            low += [(turn @ (0, 0, d - NECK))[1] - float(np.hypot(turn[1, 0] * w, turn[1, 1] * 0.60)) for d, w in ((0.1, 0.10), (1.02, 0.28), (1.62, 0.40))]
        for share in (0.0, 0.5, 1.0):
            d = float(np.interp(share, [0, 1], [[NECK, *JOINTS][i], [*JOINTS, LENGTH][i]]))
            half = np.array([half_width(d), (top(d) - bot(d)) / 2 + 0.10])
            low.append((point + turn @ (share * ways[i]))[1] - float(np.hypot(turn[1, 0] * half[0], turn[1, 1] * half[1])))
        point = point + turn @ ways[i]
    return min(low)


def animations():
    clips = {}

    # Resting in its hole: the belly on the ground, the body in a lasting curve that hardly drifts, and the mouth
    # slowly opening and closing, which pumps water over the gills.
    idle = animkit.Clip(6.0, 48)
    amount = lambda s: 0.066 * np.clip((s - 0.10) / 0.35, 0, 1) ** 1.2

    def rest(s, phase):
        return LENGTH * amount(s) * np.sin(2 * np.pi * 1.12 * (s - 0.10) + 0.16 * animkit.sine(phase, 1, 100 * s))
    follow(idle, rest, pitch=lambda i, phase: (0.5 * animkit.sine(phase, 2, 40), 0, 0, -0.4, -0.8, -1.2, -1.6)[i],
           height=lambda phase: (0, -0.120, 0))
    idle.rotate("jaw", lambda phase: (8.5 - 5.5 * np.cos(2 * np.pi * 2 * phase), 0, 0))
    clips["idle"] = idle

    # Cruising, half a length a second: one and a half waves on the body, one beat a second.
    swim = follow(animkit.Clip(1.0, 32), wave(0.006, 0.062, 0.72))
    swim.hold("jaw", "rotation", (2, 0, 0))
    clips["swim"] = swim

    # Fleeing: three beats a second.
    dart = follow(animkit.Clip(0.3333, 24), wave(0.010, 0.080, 0.84))
    clips["dart"] = dart

    # Out of the water, on its side: it writhes, winding its rear round so that the curves lie on the ground.
    flop = animkit.Clip(1.6, 64)
    curve = wave(0.036, 0.088, 0.90, cycles=2, bend=1.0)
    twist = lambda i, phase: (0, -9, -10, -10, -9, -8, -6)[i] * (1 + 0.25 * animkit.sine(phase, 1, 40 * i))
    turns = {name: (lambda phase, i=i: (0.0, headings(curve, phase)[i] - (headings(curve, phase)[i - 1] if i else 0.0), twist(i, phase))) for i, name in enumerate(CHAIN)}
    follow(flop, curve, twist=twist)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.02 - lowest(turns, phase) - 0.85, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 1.5, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, strips_at))
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for island in sorted({face.island for face in fish.faces()}):
            spots = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, spots.min(axis=0), spots.max(axis=0))
        check_layout(fish)
