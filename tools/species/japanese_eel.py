"""Japanese eel (Anguilla japonica): model, texture and animations.

    python tools/species/japanese_eel.py            writes the three asset files
    python tools/species/japanese_eel.py --layout   writes a texture that shows the layout instead

A yellow eel of 55 cm total length at real size: 16 units to the block, so 8.8 units from the tip of the lower jaw to
the end of the tail. Lengths below are `d`, units behind that tip; heights are `y` above the entity's origin, with
the belly at 0.2. Proportions follow photographs of living fish: gill opening at 11.4 % of the length, eye at a
quarter of the way there, corner of the mouth below its hind edge, greatest depth 5.9 %, head slender and pointed.
The dorsal fin begins at 30.5 % of the length, well ahead of the anal fin at 40 %. Both are low, and they run
together round a tail that ends in a blunt point with a dark hem.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "japanese_eel"
WIDTH, HEIGHT = 512, 256
DENSITY = 84        # texels per unit: a texel is a little less than 1 mm of fish
EYE_DENSITY = 170
LENGTH = 8.8


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline without the fins from the corner of the mouth on: height of back and belly, half width.
TAIL_TIP = 8.60     # here the flesh ends and only the fin goes on
OUTLINE = Profile(("top", "bot", "w"), [
    (0.30, 0.566, 0.318, 0.120),
    (0.58, 0.638, 0.258, 0.166),
    (0.98, 0.694, 0.226, 0.202),
    (1.85, 0.718, 0.203, 0.228),
    (2.66, 0.720, 0.200, 0.234),
    (3.48, 0.716, 0.200, 0.226),
    (4.60, 0.692, 0.208, 0.200),
    (5.65, 0.654, 0.226, 0.166),
    (6.75, 0.602, 0.262, 0.124),
    (7.85, 0.532, 0.322, 0.074),
    (TAIL_TIP, 0.446, 0.404, 0.014),
    (8.68, 0.425, 0.425, 0.0),
    (LENGTH, 0.425, 0.425, 0.0),
])
# The chain that bends: where each bone hands over to the next.
CHAIN = ("body", "trunk", "trunk_2", "rear", "rear_2", "tail", "tail_2", "caudal_fin")
JOINTS = (1.85, 2.66, 3.48, 4.60, 5.65, 6.75, 7.85)
NECK = 1.15     # the head turns about this point

# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share
# of the half width and of the depth below the back. At the corner of the mouth its fifth point is the lip; the
# trunk is round, the tail a slim lens.
MOUTH_SHAPE = np.array([(0.36, 0.030), (0.68, 0.115), (0.90, 0.250), (1.00, 0.410), (0.985, 0.585), (0.82, 0.815), (0.43, 0.965)])
FRONT_SHAPE = np.array([(0.37, 0.032), (0.70, 0.142), (0.93, 0.312), (1.00, 0.515), (0.94, 0.715), (0.72, 0.882), (0.37, 0.975)])
REAR_SHAPE = np.array([(0.32, 0.050), (0.64, 0.175), (0.90, 0.335), (1.00, 0.510), (0.90, 0.685), (0.64, 0.840), (0.32, 0.955)])
POINTS = 9      # of a half ring
SLIM = 5.0      # behind this the tail is so slim that fewer faces show its curve
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate
MOUTH = 3       # ring at the corner of the mouth

# The upper jaw: d, height of its top and of its lip, half width. A slender, pointed wedge.
SNOUT = [(0.036, 0.486, 0.446, 0.046), (0.098, 0.514, 0.440, 0.079), (0.180, 0.538, 0.430, 0.101)]
SNOUT_SHAPE = np.array([(0.42, 0.030), (0.78, 0.160), (0.96, 0.430), (1.00, 0.720), (0.97, 1.000)])
# The lower jaw: d, half width, height of the lip, height of the chin. It is a little longer than the upper one, and its
# thick lip stands out from under it.
JAW = [(0.003, 0.046, 0.449, 0.408), (0.085, 0.083, 0.443, 0.380), (0.180, 0.104, 0.431, 0.351), (0.345, 0.125, 0.408, 0.305)]

# Height of the fins above the back and below the belly. They run into each other round the tail.
FOLD = {"dorsal": ([2.68, 2.84, 3.04, 3.48, 4.60, 5.65, 6.75, 7.60, 8.05, 8.35, 8.55, 8.68, 8.76, LENGTH],
                   [0.0, 0.032, 0.052, 0.066, 0.076, 0.084, 0.098, 0.116, 0.130, 0.136, 0.126, 0.102, 0.076, 0.036]),
        "anal": ([3.51, 3.68, 3.90, 4.20, 4.60, 5.65, 6.75, 7.60, 8.05, 8.35, 8.55, 8.68, 8.76, LENGTH],
                 [0.0, 0.040, 0.066, 0.086, 0.098, 0.112, 0.122, 0.130, 0.135, 0.133, 0.118, 0.094, 0.070, 0.034])}
FOLD_ROOM = 0.175    # height of its strip on the texture
FOLD_ROOT = 0.045   # how deep it stands in the body


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [0.036, 0.098, 0.18, 0.30], [0.446, 0.440, 0.430, 0.421])


def section(d):
    """Half ring of the trunk. On the slim tail some points lie together, whose faces then vanish."""
    ahead, behind = np.interp(d, [0.30, 0.58], [1.0, 0.0]), np.interp(d, [2.66, 6.4], [0.0, 1.0])
    shape = MOUTH_SHAPE * ahead + REAR_SHAPE * behind + FRONT_SHAPE * (1 - ahead - behind)
    if d > SLIM:
        shape[1], shape[5] = shape[0], shape[6] = shape[:2].mean(axis=0) + (0.05, 0), shape[5:].mean(axis=0) + (0.05, 0)
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def snout(d, high, lip, w):
    arch = np.interp(d, [0.04, 0.10], [0.0, 0.8])
    palate = [(0.66 * w, lip + 0.022 * arch, z(d)), (0.34 * w, lip + 0.036 * arch, z(d)), (0, lip + 0.040 * arch, z(d))]
    ring = np.array([(0, high, z(d)), *((fx * w, high - fy * (high - lip), z(d)) for fx, fy in SNOUT_SHAPE), *palate])
    if d < 0.08:    # the snout is round when seen from above
        ring[:, 2] += 0.034 * (ring[:, 0] / w) ** 2
    return ring


# Where the rings behind the mouth lie, bone by bone. The texture of the fish lies in two strips; the ring where
# the second begins is there twice.
STATIONS = [(0.30, 0.58, 0.98), *((joint,) for joint in JOINTS[:-1]), (JOINTS[-1], TAIL_TIP)]
SECOND_STRIP = 4        # the bone it begins with


def rings():
    """All rings, and the first and last one of each bone."""
    result, stretches = [snout(*ring) for ring in SNOUT], {}
    for i, (name, stations) in enumerate(zip(CHAIN, STATIONS)):
        first = 0 if i == 0 else len(result) if i == SECOND_STRIP else len(result) - 1
        for d in stations[(0 if i in (0, SECOND_STRIP) else 1):]:
            result.append(section(d))
        if i < len(JOINTS):
            result.append(section(JOINTS[i]))
        stretches[name] = (first, len(result) - 1)
    return result, stretches


EYE = dict(d=0.232, y=0.489, radius=0.040)
EYE_RIM = 1.22  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2
GILL = (1.005, 0.430)   # the small slit just before the pectoral fin

# Plane of the right pectoral fin: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.186, 0.436, z(1.065)])
PECTORAL_ALONG = np.array([0.52, -0.22, 0.82]) / np.linalg.norm([0.52, -0.22, 0.82])

# Where each part lies on the texture: its top left corner.
LAYOUT = {"front": (2, 2), "rear": (2, 92), "dorsal_1": (2, 184), "dorsal_2": (2, 204), "anal": (2, 224), "jaw": (402, 2),
          "eye": (442, 2), "mouth": (468, 2), "nostril": (478, 2), "pectoral": (402, 40)}
PATCH = 6       # width of the patch for the inside of the mouth
GUM = 20        # its height
TUBE = 7        # side of the patch for the nostrils


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def pectoral_fin():
    """A rounded paddle. p runs along the fin, q across it, the leading edge at +q."""
    tips = [(0.235, 0.100), (0.318, 0.086), (0.366, 0.036), (0.366, -0.024), (0.324, -0.074), (0.240, -0.098), (0.150, -0.088)]
    rays = [((0.0, q), tip) for q, tip in zip(np.linspace(0.026, -0.026, len(tips)), tips)]
    return Fin(rays, [0, 1, 3, 5, 6], pad=0.012, embed=0.05)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.55, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, float((top(d) + bot(d)) / 2), z(d)))
        parent = name
    body = model.mesh("body")
    jaw = model.bone("jaw", "body", (0, 0.412, z(0.315)))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", PECTORAL_ORIGIN * (sign, 1, 1))

    every, stretches = rings()
    loft = Loft(every, DENSITY, anchor=WIDEST)
    cut = stretches[CHAIN[SECOND_STRIP]][0]
    for name, part in (("front", slice(0, cut)), ("rear", slice(cut, None))):
        low = np.concatenate(loft.flat[part]).min(axis=0)
        loft.flat[part] = [flat + np.array(LAYOUT[name]) - low for flat in loft.flat[part]]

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
            body.add([tip[j] * (side, 1, 1) for j in ring], [(loft.flat[0][2][0] + 4, min(loft.flat[0][min(j, LIP)][1], loft.flat[0][LIP][1] - 2.5)) for j in ring], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the outside of a bend.
    # It runs forward on a circle round the joint, and shows the skin behind the joint once more.
    for name, joint in zip(CHAIN[1:], JOINTS):
        first = stretches[name][0]
        ring, reach = every[first], 0.02 + 0.50 * float(half_width(joint))
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.86, 0.97, 1) + centre - (0, 0, reach)
        around = (0, 2, 3, 4, 6, 8) if joint < 4.5 else (0, 2, 4, 6, 8)
        for k, m in zip(around, around[1:]):
            uvs = [loft.flat[first][k] + (reach * DENSITY, 0), loft.flat[first][k], loft.flat[first][m], loft.flat[first][m] + (reach * DENSITY, 0)]
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[m], inner[m])], uvs, inside=centre, island="skin", mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open. Its floor closes the view through the gap.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        return [(0, lip - (0.016 if d > 0.05 else 0.004), z(d)), (w, lip, z(d)), (0.94 * w, chin + 0.48 * depth, z(d)), (0.58 * w, chin + 0.10 * depth, z(d)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin.rings[0][:, 2] += 0.036 * (chin.rings[0][:, 0] / JAW[0][1]) ** 2     # round from above
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            floor = gum(0.25, 1)
            if i == 0:                  # the tip is lip all over
                floor[0] = (floor[0][0], floor[2][1])
            jaw.add(points, floor, outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for ring in ((0, 1, 2, 4), (2, 3, 4)):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in ring], [chin.flat[0][min(max(j, 1), 2)] + chin_corner + (2, 0) for j in ring], outward=(0, 0, -1), island="jaw", mirrored=True)

    # The front nostrils: a pair of tiny tubes at the edge of the upper lip. The hind ones are pores before the eyes, painted.
    nx, ny = LAYOUT["nostril"]
    base, way, radius = np.array((0.035, 0.470, z(0.056))), np.array((0.012, 0.004, -0.032)), 0.012
    across = unit(np.cross(way, (0.3, 1, 0.2)))
    other = unit(np.cross(way, across))
    foot = [base + radius * (np.cos(a) * across + np.sin(a) * other) for a in np.radians((90, 210, 330))]
    head = [p + way - 0.20 * (p - base) for p in foot]
    for side in (1, -1):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            body.add([p * (side, 1, 1) for p in (foot[a], foot[b], head[b], head[a])], [(nx + 1, ny + TUBE - 1), (nx + 4, ny + TUBE - 1), (nx + 4, ny + 1), (nx + 1, ny + 1)],
                     inside=(base + way / 2) * (side, 1, 1), island="nostril", mirrored=True)

    # Eyes: a low six-sided dome on the side of the head, looking where that face looks.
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

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.010) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.020) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Pectoral fins.
    pectoral = pectoral_fin()
    across = unit(np.cross(np.cross(PECTORAL_ALONG, (0.55, 1, 0)), PECTORAL_ALONG))
    for side in ("right", "left"):
        pectoral.add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, across, DENSITY, LAYOUT["pectoral"], "pectoral",
                        outward=(1, 0.2, 0), mirror=side == "left", mirrored=side == "left")

    # The fin round the tail: one sheet above the back and one below the belly, piece by piece with the bones.
    ends = (0, *JOINTS, LENGTH)
    for i, name in enumerate(CHAIN):
        for fold, sign in (("dorsal", 1), ("anal", -1)):
            start = FOLD[fold][0][0]
            if start >= ends[i + 1]:
                continue
            extra = {start, start + 0.40} if start > ends[i] else {TAIL_TIP} if i == len(CHAIN) - 1 else {ends[i]}
            places = sorted(({ends[i]} if start <= ends[i] else set()) | extra | {ends[i + 1]})
            island = "anal" if fold == "anal" else "dorsal_1" if i < SECOND_STRIP else "dorsal_2"
            x, y = LAYOUT[island]
            first = strip_start(island)
            for a, b in zip(places, places[1:]):
                b_out = b + 0.04 if b in JOINTS else b      # overlap the next piece a little, or the smallest nod would show a slit
                room = 0.010 if b < LENGTH else 0.030
                quad = [(a, -root_of(a)), (b_out, -root_of(b)), (b_out, fold_height(fold, b) + room), (a, fold_height(fold, a) + 0.010)]
                if b == LENGTH:     # the rounded end is cut out by the texture
                    quad[2] = (b, 0.120)
                edge = top if sign > 0 else bot
                model.mesh(name).add([(0, float(edge(d)) + sign * h, z(d)) for d, h in quad], [(x + (d - first) * DENSITY, y + (FOLD_ROOM - h) * DENSITY - 1) for d, h in quad],
                                     outward=(-1, 0, 0), island=island, attrs=quad)

    model.add_far(loft, np.zeros(2), stretches, mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("dorsal_1", "dorsal_2", "anal"), without=("jaw",), tolerance=0.0040)
    return model, pectoral


def strip_start(island):
    return {"dorsal_1": FOLD["dorsal"][0][0], "dorsal_2": JOINTS[SECOND_STRIP - 1], "anal": FOLD["anal"][0][0]}[island]


def root_of(d):
    return min(FOLD_ROOT, float(top(d) - bot(d)) / 2 + 0.012)     # above and below the flesh of the tail both halves overlap


def fold_height(fold, d):
    return float(np.interp(d, *FOLD[fold]))


# ---------------------------------------------------------------------------------------------
# Texture.

BACK, FLANK, OCHRE = (77, 76, 47), (124, 118, 70), (182, 168, 108)
BELLY, CREAM = (255, 250, 224), (250, 241, 200)
DARK = (40, 36, 26)


def paint_skin(attrs):
    """Dark olive brown above and white below, without a pattern: only the grain of the skin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(t, [0.0, 0.12, 0.28, 0.42, 0.54, 0.64], [(62, 60, 39), BACK, (99, 95, 57), FLANK, (152, 141, 86), OCHRE])

    # White reaches up to the lower flank, with a soft, finely frayed border; towards the tail it sinks and turns tan.
    waver = 0.026 * (noise(d * 2.4, t * 0, 5) - 0.5) + 0.030 * (noise(d * 16, t * 3, 6) - 0.5)
    border = np.interp(d, [0.6, 1.2, 2.6, 4.2, 6.4, 8.6], [0.57, 0.58, 0.60, 0.66, 0.80, 0.94]) + waver
    pale = mix(np.broadcast_to(np.array(CREAM, float), colour.shape), BELLY, step(border + 0.03, border + 0.20, t))
    pale = mix(pale, (216, 198, 144), 0.75 * step(4.0, 7.4, d))
    colour = mix(colour, pale, 0.45 * step(border - 0.08, border + 0.02, t) + 0.55 * step(border, border + 0.11, t))

    # On the slim tail the muscles of the back and of the belly part along the middle: dark above, tan below.
    tail = step(3.6, 5.2, d) * step(8.5, 7.7, d)
    colour = mix(colour, (112, 104, 62), 0.40 * tail * step(0.20, 0.36, t) * step(0.515, 0.495, t))
    colour = mix(colour, (176, 158, 104), 0.45 * tail * step(0.495, 0.525, t) * step(0.80, 0.60, t))
    colour = mix(colour, (132, 116, 74), 0.9 * step(7.9, 8.5, d))      # its end runs into the fin
    # The lateral line, thin and hardly darker.
    line = np.abs(y - (top(d) + bot(d)) / 2 - 0.02)
    colour = mix(colour, (70, 66, 42), 0.22 * (line < 0.011) * step(1.1, 1.5, d) * step(8.1, 7.6, d))

    # Tiny scales lie in short rows across each other: a faint basket weave, and the soft folds of muscle.
    weave = paintkit.cell_random((xs + ys) // 2, (xs - ys) // 3, 4) - 0.5
    cloud = noise(d * 3.4, t * 5, 3) - 0.5
    colour *= (1 + 0.075 * cloud + 0.055 * weave * step(0.5, 1.0, d))[..., None]
    # Form: a little darker under the curve of the flank, light again on the belly.
    colour *= np.interp(t, [0.0, 0.08, 0.30, 0.50, 0.72, 0.86, 1.0], [0.94, 0.98, 1.05, 1.03, 0.98, 0.98, 1.01])[..., None]
    return paint_head(colour, y, d, k, ring, t)


def stroke(d, y, points, half, soft=0.008):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(colour, y, d, k, ring, t):
    """What is drawn over the ground: lips, pores, the white throat, the gill opening, the ring round the eye."""
    side = k > 1.5
    # Cheek and throat are white from the corner of the mouth back to the pectoral fin, yellowish along the ragged border.
    edge = np.interp(d, [0.27, 0.40, 0.62, 0.95, 1.30], [0.402, 0.432, 0.452, 0.440, 0.405]) + 0.024 * (noise(d * 12, y * 5, 8) - 0.5)
    cheek = step(edge + 0.026, edge - 0.020, y) * step(0.275, 0.32, d) * step(1.45, 1.10, d)
    colour = mix(colour, (255, 248, 220), 0.92 * cheek)
    colour = mix(colour, (238, 214, 142), 0.50 * cheek * step(edge - 0.075, edge - 0.010, y) * step(1.0, 0.85, d))
    colour = mix(colour, (240, 204, 180), 0.30 * cheek * step(0.20, 0.07, np.hypot(d - 0.82, (y - 0.33) * 1.4)))    # a breath of pink over the gills
    # The crown is a little darker, the snout browner.
    colour = mix(colour, (58, 55, 36), 0.45 * step(0.30, 0.10, t) * step(1.3, 0.7, d))
    colour = mix(colour, (100, 86, 54), 0.50 * step(0.26, 0.05, d))
    # The muscles of the jaw swell behind the eye: a soft light on them and a shade behind.
    bulge = np.hypot((d - 0.54) / 0.21, (y - 0.525) / 0.075)
    colour = mix(colour, (132, 124, 76), 0.34 * step(1.0, 0.35, bulge) * side)
    colour = mix(colour, (72, 68, 42), 0.18 * stroke(d, y, [(0.75, 0.62), (0.80, 0.54), (0.79, 0.45)], 0.010, 0.030) * side)
    # The upper lip: a lighter roll above the cleft, set off by a crease.
    lip = mouth(d)
    ahead = ring < MOUTH + 0.02
    colour = mix(colour, (176, 148, 92), 0.75 * step(0.030, 0.021, y - lip) * ahead * side)
    colour = mix(colour, DARK, 0.30 * step(0.015, 0.005, np.abs(y - lip - 0.034)) * ahead * side * step(0.05, 0.10, d) * step(0.20, 0.17, d))
    colour = mix(colour, (76, 58, 40), 0.80 * (y < lip + 0.011) * ahead * side * (k < LIP + 0.05))
    # The corner of the mouth and the fold behind it.
    colour = mix(colour, (62, 48, 34), 0.85 * stroke(d, y, [(0.275, 0.424), (0.318, 0.415)], 0.007) * (ring >= MOUTH - 0.3) * side)
    colour = mix(colour, (142, 118, 82), 0.50 * stroke(d, y, [(0.318, 0.415), (0.362, 0.390), (0.378, 0.360)], 0.006) * (ring >= MOUTH) * side)
    # Pores on the lip, and the hind nostril before the eye.
    colour = mix(colour, (180, 160, 106), 0.40 * (np.maximum(np.abs(d - 0.115), np.abs(y - 0.492)) < 0.0072) * side)
    colour = mix(colour, (36, 32, 23), 0.75 * (np.maximum(np.abs(d - 0.163), np.abs(y - 0.507)) < 0.010) * side)
    # The gill cover swells and ends in a small slit before the fin.
    colour = mix(colour, (68, 63, 40), 0.32 * stroke(d, y, [(0.93, 0.60), (0.985, 0.54), (GILL[0] + 0.01, GILL[1] + 0.065)], 0.010, 0.028) * side)
    slit = [(GILL[0] - 0.010, GILL[1] + 0.066), (GILL[0] + 0.010, GILL[1] + 0.018), (GILL[0] + 0.004, GILL[1] - 0.040), (GILL[0] - 0.024, GILL[1] - 0.082)]
    colour = mix(colour, (252, 246, 222), 0.35 * stroke(d + 0.030, y, slit, 0.010, 0.018) * side)
    colour = mix(colour, (150, 116, 94), 0.60 * stroke(d, y, slit, 0.009, 0.018) * side)
    colour = mix(colour, (86, 62, 52), 0.75 * stroke(d, y, slit[1:3], 0.007) * side)
    # The eye lies in a shallow hollow.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    return mix(colour, (56, 52, 34), 0.55 * step(1.65, 1.25, socket) * (k > 1.0) * (ring < MOUTH + 1))


def paint_jaw(attrs):
    """White like the throat, with a thick, yellowish lip that is browner at the tip."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.6, 2.2, 3.0, 4.0], [(222, 194, 128), (234, 212, 156), (248, 236, 198), (253, 246, 218), (255, 250, 224)])
    colour = mix(colour, (184, 152, 88), 0.65 * step(0.13, 0.02, d) * step(3.4, 1.4, k))
    colour *= (1 + 0.06 * (noise(d * 11, k * 4, 7) - 0.5))[..., None]
    colour = mix(colour, (150, 122, 84), 0.34 * step(0.34, 0.08, np.abs(k - 1.85)) * step(0.06, 0.12, d))     # crease under the lip
    return mix(colour, (120, 92, 62), 0.45 * (k < 1.10))


def paint_eye(attrs):
    """A narrow brass ring round a large round black pupil, a dark rim and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(204, 184, 128), (190, 164, 104), (142, 118, 74)])
    colour = np.where((radius < 0.70)[..., None], (236, 220, 168), colour)
    colour = np.where((radius < 0.58)[..., None], (14, 13, 16), colour)
    colour = np.where((radius > 0.86)[..., None], (66, 56, 40), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.12)[..., None], (244, 246, 244), colour)
    return colour, radius <= 1.08


def paint_fold(attrs, fold):
    """The fin: thin skin over fine rays, ochre above, pale cream below, with a dark hem round the tail."""
    d, h = attrs[..., 0], attrs[..., 1]
    high = np.interp(d, *FOLD[fold])
    share = np.clip(h / np.maximum(high, 1e-3), 0, 1)
    if fold == "dorsal":
        colour = ramp(share, [0.0, 0.5, 1.0], [(114, 102, 60), (152, 134, 78), (180, 158, 96)])
    else:
        front = ramp(share, [0.0, 0.5, 1.0], [(240, 228, 186), (234, 218, 170), (238, 224, 180)])
        behind = ramp(share, [0.0, 0.5, 1.0], [(196, 174, 118), (206, 184, 130), (202, 178, 126)])
        colour = mix(front, behind, step(4.4, 7.6, d))
    slant = (d - 0.55 * h) / 0.050
    ray = slant - np.floor(slant) < 0.30
    colour = mix(colour, colour * 0.86, 0.75 * ray)
    colour *= (1 + 0.06 * (noise(d * 5, h * 12, 21) - 0.5))[..., None]
    # Round the tip of the tail both halves are one fin of one colour.
    end = ramp(share, [0.0, 1.0], [(140, 122, 80), (166, 144, 98)]) * (1 - 0.13 * ray)[..., None]
    colour = mix(colour, end, step(7.7, 8.55, d))
    hem = np.maximum(step(0.030, 0.012, high - h), step(8.72, 8.76, d))
    colour = mix(colour, (72, 56, 44), 0.80 * hem * step(5.6 if fold == "dorsal" else 6.6, 8.1, d))
    return colour, h <= high


def paint_pectoral(m):
    colour = ramp(m.along, [0.0, 0.35, 1.0], [(196, 176, 122), (170, 152, 102), (188, 172, 124)])
    colour = mix(colour, (122, 108, 72), 0.36 * (m.ray < 0.0062))
    return colour, m.inside & (m.along <= 1)


def paint(model, pectoral):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    # the inside of the mouth: pale flesh along the lips, darker in the throat
    px, py = LAYOUT["mouth"]
    colour[py:py + GUM, px:px + PATCH] = ramp(np.linspace(0, 1, GUM), [0.0, 0.3, 0.7, 0.80, 0.86, 1.0], [(110, 72, 66), (164, 118, 106), (200, 160, 142), (196, 158, 132), (160, 138, 88), (160, 138, 88)])[:, None]
    alpha[py:py + GUM, px:px + PATCH] = True
    px, py = LAYOUT["nostril"]
    colour[py:py + TUBE, px:px + TUBE] = ramp(np.linspace(0, 1, TUBE), [0.0, 0.2, 0.3, 1.0], [(104, 88, 50), (104, 88, 50), (186, 162, 100), (150, 130, 78)])[:, None]
    alpha[py:py + TUBE, px:px + TUBE] = True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name in ("dorsal_1", "dorsal_2", "anal"):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin, cut = paint_fold(attrs, name.split("_")[0])
        colour[mask], alpha[mask] = fin[mask], cut[mask]
    mask, attrs = paintkit.bake(faces, "pectoral", WIDTH, HEIGHT)
    fin, cut = paint_pectoral(paintkit.FinMap(attrs[..., 0], attrs[..., 1], pectoral.rays))
    colour[mask], alpha[mask] = fin[mask], cut[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The whole body is one wave, so they are made from the curve it follows: `curve(share, phase)` is how
# far the middle line lies to the animal's right, in units, at a share of the length.

NODES = np.array([0.0, *JOINTS, LENGTH])


def headings(curve, phase):
    """Where each bone points, in degrees; positive turns the hind end to the left."""
    x = np.array([curve(d / LENGTH, phase) for d in NODES])
    return -np.degrees(np.arcsin(np.clip(np.diff(x) / np.diff(NODES), -0.95, 0.95)))


def turns_along(curve, twist):
    """The rotation of each bone that bends the chain along a curve, as functions of the phase."""
    def turn(phase, i):
        way = headings(curve, phase)
        return 0.0, way[i] - (way[i - 1] if i else 0.0), twist(i, phase)
    return {name: (lambda phase, i=i: turn(phase, i)) for i, name in enumerate(CHAIN)}


def follow(clip, curve, twist=lambda i, phase: 0.0):
    for name, turn in turns_along(curve, twist).items():
        clip.rotate(name, turn)
    return clip


def pectorals(clip, movement):
    """`movement(phase, lag)` gives spread, lift and roll in degrees; positive spread presses the fin to the body."""
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        def turn(phase, s=sign, l=lag):
            pitch, press, roll = movement(phase, l)
            return pitch, s * press, s * roll
        clip.rotate(f"pectoral_{side}", turn)


def wave(head, tail, length, cycles=1, bend=1.6):
    """A travelling wave whose height grows from `head` to `tail`; all in shares of the length of the fish."""
    return lambda s, phase: LENGTH * (head + (tail - head) * s ** bend) * np.sin(2 * np.pi * (cycles * phase - s / length))


def lowest(turns, phase):
    """How far a fish lying on its side reaches below the middle of its neck: the root rises by that, so that it
    writhes on the ground and not in it. `turns` gives the rotation of each bone at a phase."""
    point, low = np.zeros(3), []
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    joints = [NECK, *JOINTS, LENGTH]
    pivots = np.array([(0, (top(d) + bot(d)) / 2, d) for d in joints])
    for i, name in enumerate(CHAIN):
        rx, ry, rz = np.radians(turns[name](phase)) * (-1, -1, 1)
        rot_x = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        rot_y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        rot_z = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        turn = turn @ rot_z @ rot_y @ rot_x
        if i == 0:
            low += [(turn @ (0, 0, d - NECK))[1] - float(np.hypot(turn[1, 0] * w, turn[1, 1] * 0.30)) for d, w in ((0.05, 0.06), (0.30, 0.13), (0.95, 0.21))]
        way = pivots[i + 1] - pivots[i]
        for share in (0.0, 0.5, 1.0):
            d = joints[i] + share * (joints[i + 1] - joints[i])
            low.append((point + turn @ (share * way))[1] - float(np.hypot(turn[1, 0] * half_width(d), turn[1, 1] * ((top(d) - bot(d)) / 2 + 0.07))))
        point = point + turn @ way
    return min(low)


def animations():
    clips = {}

    # Resting near the bottom: a lasting, gentle S that sways a little, the jaw pumping water over the gills.
    idle = animkit.Clip(3.0, 36)

    def rest(s, phase):
        return LENGTH * 0.046 * np.clip((s + 0.05) / 0.45, 0, 1) * np.sin(2 * np.pi * 1.05 * (s - 0.10) + 0.26 * animkit.sine(phase, 1, 100 * s))
    follow(idle, rest)
    idle.track("root", "position", lambda phase: (0, -0.050 + 0.010 * animkit.sine(phase, 1, 30), 0))
    pectorals(idle, lambda phase, lag: (0, -2 + 13 * animkit.sine(phase, 2, lag), 9 * animkit.sine(phase, 2, lag + 80)))
    idle.rotate("jaw", lambda phase: (2.5 - 2.5 * np.cos(2 * np.pi * 2 * phase), 0, 0))
    clips["idle"] = idle

    # Cruising, 0.6 lengths a second: one and a half waves on the body, not quite two beats a second.
    swim = follow(animkit.Clip(0.6, 24), wave(0.012, 0.070, 0.68))
    pectorals(swim, lambda phase, lag: (0, 20 + 3 * animkit.sine(phase, 1, lag), 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, the pectoral fins pressed to the body.
    dart = follow(animkit.Clip(0.1667, 16), wave(0.014, 0.084, 0.78))
    pectorals(dart, lambda phase, lag: (0, 30, 0))
    clips["dart"] = dart

    # Out of the water, on its side: it writhes, winding its rear round so that the curves lie on the ground.
    flop = animkit.Clip(1.2, 48)
    curve = wave(0.036, 0.088, 0.90, cycles=2, bend=1.0)
    twist = lambda i, phase: (0, -8, -9, -9, -9, -8, -7, -6)[i] * (1 + 0.25 * animkit.sine(phase, 1, 40 * i))
    turns = turns_along(curve, twist)
    follow(flop, curve, twist)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.02 - lowest(turns, phase) - 0.55, 0))
    pectorals(flop, lambda phase, lag: (0, 14 + 10 * animkit.sine(phase, 2, lag), 0))
    flop.rotate("jaw", lambda phase: (9 + 7 * animkit.sine(phase, 2, 40), 0, 0))
    clips["flop"] = flop

    # Hunting and gasping, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (32, 0, 0))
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
    fish, fin = build()
    replaced = sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar ({sum(len(mesh.faces) for mesh in fish.far.values())} replace {replaced})")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            spots = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, spots.min(axis=0), spots.max(axis=0))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 1.5, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin)))
