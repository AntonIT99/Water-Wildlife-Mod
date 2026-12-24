"""Sea lamprey (Petromyzon marinus): model, texture and animations.

    python tools/species/sea_lamprey.py            writes the three asset files
    python tools/species/sea_lamprey.py --layout   writes a texture that shows the layout instead

A grown animal of 70 cm total length at real size: 16 units to the block, so 11.2 units from the upper rim of the
sucker to the end of the tail. Lengths below are `d`, units behind that rim; heights are `y` above the entity's origin,
with the belly at 0.2. Proportions follow photographs of living and fresh animals: eye at 9.5 % of the length, the seven
gill openings from 13.4 to 24 %, first dorsal fin from 48 to 59 %, second from 62 %, highest at 71 %, running down into the
spade of the tail fin; greatest depth 8 %. There are no jaws, no paired fins and no scales.

The front of the head is cut off obliquely by the sucker, whose face looks forwards and down. The rings of the skin
are tilted like the sucker there and stand up straight step by step until the gills.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, Profile, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "sea_lamprey"
WIDTH, HEIGHT = 512, 256
DENSITY = 74        # texels per unit: a texel is a little less than 1 mm of fish
DISC_DENSITY = 128
EYE_DENSITY = 124
LENGTH = 11.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline without the fins: height of back and belly, half width. The head has rings of its own, see HEAD.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.800, 0.200, 0.350),
    (0.45, 0.870, 0.215, 0.360),
    (0.95, 0.950, 0.222, 0.372),
    (1.48, 0.996, 0.212, 0.390),
    (2.10, 1.052, 0.200, 0.412),
    (2.90, 1.088, 0.200, 0.424),
    (4.05, 1.100, 0.200, 0.426),
    (5.25, 1.090, 0.202, 0.408),
    (6.00, 1.072, 0.210, 0.378),
    (6.75, 1.044, 0.226, 0.340),
    (8.00, 0.976, 0.272, 0.256),
    (9.25, 0.886, 0.346, 0.164),
    (10.10, 0.806, 0.424, 0.094),
    (10.92, 0.680, 0.552, 0.0),
    (11.00, 0.616, 0.616, 0.0),
    (LENGTH, 0.616, 0.616, 0.0),
])
FLESH_END = 10.92       # here the flesh ends and only the fin goes on

# The chain that bends: where each bone hands over to the next. The head with the gills is one stiff piece.
CHAIN = ("body", "trunk", "trunk_2", "rear", "rear_2", "tail", "tail_2", "caudal_fin")
JOINTS = (2.90, 4.05, 5.25, 6.75, 8.00, 9.25, 10.10)
NECK = 1.60             # the head turns about this point

# The sucker: a shallow funnel round DISC, looking along NORMAL. UP points to its upper, foremost rim.
TILT = np.radians(42)
NORMAL = np.array([0.0, -np.sin(TILT), -np.cos(TILT)])
UP = np.array([0.0, np.cos(TILT), -np.sin(TILT)])
RIM = 0.420             # to the tips of the fringe
LIP_EDGE = 0.392
DISC = np.array([0.0, 0.200 + RIM * np.cos(TILT), -LENGTH / 2 + RIM * np.sin(TILT)])
FUNNEL = [(RIM, 0.0), (0.290, -0.030), (0.150, -0.115), (0.0, -0.235)]     # radius, height along NORMAL

# Rings of the head: d and y of the middle, half height along the tilted ring, half width, tilt in degrees.
HEAD = [(0.352, 0.568, 0.352, 0.352, 42), (0.530, 0.578, 0.366, 0.362, 36), (0.790, 0.580, 0.374, 0.368, 26), (1.100, 0.587, 0.379, 0.376, 15),
        (1.420, 0.602, 0.398, 0.392, 5)]

# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. Round in front, flattened sideways behind.
ANGLES = np.radians(np.linspace(0, 180, 9))
ROUND = np.array([(np.sin(a), (1 - np.cos(a)) / 2) for a in ANGLES[1:-1]])
TRUNK = np.array([(0.39, 0.036), (0.72, 0.142), (0.94, 0.305), (1.00, 0.505), (0.94, 0.715), (0.71, 0.878), (0.37, 0.972)])
REAR = np.array([(0.32, 0.050), (0.64, 0.175), (0.90, 0.335), (1.00, 0.510), (0.90, 0.685), (0.64, 0.840), (0.32, 0.955)])
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
SLIM = 7.6      # behind this the tail is so slim that fewer faces show its curve

# The fins: height above the back or below the belly. The second dorsal fin runs on into the tail fin.
FOLD = {
    "dorsal_1": ([5.36, 5.55, 5.80, 6.08, 6.30, 6.46, 6.58, 6.66, 6.70], [0.0, 0.085, 0.200, 0.305, 0.345, 0.330, 0.265, 0.130, 0.0]),
    "dorsal_2": ([6.94, 7.10, 7.35, 7.65, 7.92, 8.12, 8.40, 8.80, 9.25, 9.70, 10.00, 10.30, 10.60, 10.82, 10.98, 11.09, 11.16, LENGTH],
                 [0.0, 0.095, 0.235, 0.380, 0.450, 0.445, 0.385, 0.285, 0.190, 0.130, 0.120, 0.160, 0.222, 0.240, 0.218, 0.160, 0.090, 0.0]),
    "caudal": ([9.10, 9.40, 9.80, 10.10, 10.40, 10.70, 10.88, 11.00, 11.09, 11.16, LENGTH],
               [0.0, 0.035, 0.075, 0.130, 0.205, 0.255, 0.255, 0.215, 0.155, 0.085, 0.0])}
# Where the sheets of each fin are cut, beside the joints.
CUTS = {"dorsal_1": (5.36, 6.08, 6.50, 6.72), "dorsal_2": (6.94, 7.55, 8.00, 8.55, 9.25, 10.10, 10.78, LENGTH), "caudal": (9.10, 9.25, 10.10, 10.70, LENGTH)}
FOLD_ROOT = 0.10        # how deep they stand in the body
FIN_BONES = {"dorsal_fin_1": ("rear", 5.95), "dorsal_fin_2": ("rear_2", 7.30)}

EYE = dict(d=1.070, y=0.640, radius=0.084)
EYE_RIM = 1.24          # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2
GILLS = [(1.505 + 0.197 * i, 0.560 - 0.010 * abs(i - 2.5)) for i in range(7)]
NOSTRIL = 0.800

# Where each part lies on the texture: its top left corner.
LAYOUT = {"front": (2, 2), "rear": (2, 112), "disc": (452, 2), "lip": (402, 196), "eye": (420, 2), "nostril": (406, 2), "tooth": (406, 20),
          "dorsal_1": (2, 217), "dorsal_2": (108, 210), "caudal": (352, 113)}


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fold_height(fold, d):
    return np.interp(d, *FOLD[fold])


def head_ring(d, y, high, w, tilt):
    """A half ring of the head, tilted forwards like the sucker."""
    along, share = np.array([0.0, np.cos(np.radians(tilt)), -np.sin(np.radians(tilt))]), np.interp(tilt, [0, 42], [0, 1])
    shape = ROUND * share + TRUNK * (1 - share)
    return np.array([np.array([fx * w, y, z(d)]) + high * (1 - 2 * fy) * along for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def section(d):
    """Half ring of the trunk. On the slim tail some points lie together, whose faces then vanish."""
    behind = np.interp(d, [4.0, 8.0], [0.0, 1.0])
    shape = REAR * behind + TRUNK * (1 - behind)
    if d > SLIM:
        shape[1], shape[5] = shape[0], shape[6] = shape[:2].mean(axis=0) + (0.05, 0), shape[5:].mean(axis=0) + (0.05, 0)
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


# Rings behind the head, bone by bone. The texture lies in two strips; the ring where the second begins is there twice.
STATIONS = [(2.10,), (), (), (6.00,), (), (), (), (FLESH_END,)]
SECOND_STRIP = 3        # the bone it begins with
GILL_RING = len(HEAD) - 1


def rings():
    """All rings, and the first and last one of each bone."""
    result, stretches = [head_ring(*ring) for ring in HEAD], {}
    for i, (name, stations) in enumerate(zip(CHAIN, STATIONS)):
        first = 0 if i == 0 else len(result) if i == SECOND_STRIP else len(result) - 1
        if i == SECOND_STRIP:
            result.append(section(JOINTS[i - 1]))
        result += [section(d) for d in (*stations, *JOINTS[i:i + 1])]
        stretches[name] = (first, len(result) - 1)
    return result, stretches


def surface(every, d, y):
    """The point of the right flank at a length and height, and the direction the skin looks there."""
    for a, b in zip(every, every[1:]):
        for k in range(POINTS - 1):
            quad = np.array([a[k], b[k], b[k + 1], a[k + 1]])
            for corners in (quad[[0, 1, 2]], quad[[0, 2, 3]]):
                normal = newell(corners)
                if abs(normal[0]) < 1e-9:
                    continue
                flat = np.vstack([corners[:, 2], corners[:, 1], np.ones(3)])
                weights = np.linalg.solve(flat, (z(d), y, 1.0))
                if weights.min() >= -1e-9:
                    normal = unit(newell(quad))
                    return weights @ corners, normal * np.sign(normal[0])
    raise ValueError(f"no skin at {d}, {y}")


def on_disc(radius, angle, height):
    """A point of the sucker: `angle` 0 at its upper rim, growing over the animal's right to the lower rim."""
    return DISC + radius * (np.sin(angle) * np.array([1.0, 0, 0]) + np.cos(angle) * UP) + height * NORMAL


def disc_flat(radius, angle):
    x, y = LAYOUT["disc"]
    return x + radius * np.sin(angle) * DISC_DENSITY, y + 1 + (RIM - radius * np.cos(angle)) * DISC_DENSITY


def add_disc(mesh, far):
    """The sucker: a fringed rim, a funnel with teeth and the mouth in its middle, and the lip round the outside."""
    angles = ANGLES[::2] if far else ANGLES
    levels = [FUNNEL[0], FUNNEL[3]] if far else FUNNEL
    grow = 1 / np.cos(np.pi / 16) if not far else 1.0       # the round rim is cut out by the texture
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for a, b in zip(angles, angles[1:]):
            for (r0, h0), (r1, h1) in zip(levels, levels[1:]):
                spots = [(r0 * (grow if r0 == RIM else 1), a, h0), (r0 * (grow if r0 == RIM else 1), b, h0), (r1, b, h1), (r1, a, h1)]
                mesh.add([on_disc(*spot) * flip for spot in spots], [disc_flat(r, angle) for r, angle, _ in spots], outward=NORMAL, island="disc",
                         attrs=[(r * np.sin(angle), r * np.cos(angle)) for r, angle, _ in spots], mirrored=side < 0 or far)
            x, y = LAYOUT["lip"]
            spots = [(LIP_EDGE, a, -0.016), (LIP_EDGE, b, -0.016), (0.340, b, -0.150), (0.340, a, -0.150)]
            shares = [(a / np.pi, 0), (b / np.pi, 0), (b / np.pi, 1), (a / np.pi, 1)]
            mesh.add([on_disc(*spot) * flip for spot in spots], [(x + 1 + s * 96, y + 1 + t * 13) for s, t in shares], inside=DISC - 0.10 * NORMAL, island="lip",
                     attrs=shares, mirrored=side < 0 or far)


def envelope(fold, a, b, pad):
    """Heights at both ends of a sheet that leave room for the curved edge of the fin between them."""
    places = np.linspace(a, b, 40)
    edge = fold_height(fold, places) + pad
    start, end = edge[0], edge[-1]
    over = (edge - np.interp(places, [a, b], [start, end])).max()
    return start + over, end + over


def add_fin(model, fold):
    x, y = LAYOUT[fold]
    first, high = FOLD[fold][0][0], max(FOLD[fold][1]) + 0.07
    ends = (0, *JOINTS, LENGTH)
    sign, edge = (-1, bot) if fold == "caudal" else (1, top)
    for a, b in zip(CUTS[fold], CUTS[fold][1:]):
        bone = CHAIN[next(i for i in range(len(CHAIN)) if a < ends[i + 1] - 1e-6)]
        for name, (parent, _) in FIN_BONES.items():
            if parent == bone and name[-1] == fold[-1]:
                bone = name
        far_end = b + 0.04 if b in JOINTS else b    # overlap the next piece a little, or the smallest nod would show a slit
        ha, hb = envelope(fold, a, b, 0.012)
        ha, hb = min(ha, high), min(hb, high)
        root = [min(FOLD_ROOT, float(top(d) - bot(d)) / 2 + 0.012) for d in (a, b)]     # above and below the flesh of the tail both halves overlap
        quad = [(a, -root[0]), (far_end, -root[1]), (far_end, hb), (a, ha)]
        model.mesh(bone).add([(0, float(edge(d)) + sign * h, z(d)) for d, h in quad], [(x + (d - first) * DENSITY, y + (high - h) * DENSITY) for d, h in quad],
                             outward=(-1, 0, 0), island=fold, attrs=quad)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.62, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, float((top(d) + bot(d)) / 2), z(d)))
        parent = name
    for name, (holder, d) in FIN_BONES.items():
        model.bone(name, holder, (0, float(top(d)), z(d)))
    disc = model.bone("disc", "body", DISC)
    model.bone("gills", "body", (0, 0.58, z(2.10)))
    body = model.mesh("body")

    every, stretches = rings()
    loft = Loft(every, DENSITY, anchor=WIDEST)
    cut = stretches[CHAIN[SECOND_STRIP]][0]
    for name, part in (("front", slice(0, cut)), ("rear", slice(cut, None))):
        low = np.concatenate(loft.flat[part]).min(axis=0)
        loft.flat[part] = [flat + np.array(LAYOUT[name]) + 0.5 - low for flat in loft.flat[part]]

    owner = {i: name for name, (first, last) in stretches.items() for i in range(first, last)}
    for i, k, side, points, flat, attrs in loft.quads():
        if i in owner:              # not between the two strips
            name = "gills" if owner[i] == "body" and i >= GILL_RING else owner[i]
            middle = (0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in every[i:i + 2]])), float(np.mean([p[2] for p in points])))
            model.mesh(name).add(points, flat, inside=middle, island="skin", attrs=attrs, mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the outside of a bend, and
    # shows the skin behind the joint once more. The gills have one too, for when they swell.
    for name, joint, first in (("gills", HEAD[-1][0], GILL_RING), *((name, joint, stretches[name][0]) for name, joint in zip(CHAIN[1:], JOINTS))):
        ring, reach = every[first], 0.08 if name == "gills" else 0.02 + 0.50 * float(half_width(joint))
        centre = np.array([0, ring[:, 1].mean(), ring[WIDEST, 2]])
        inner = (ring - centre) * ((0.86, 0.88, 1) if name == "gills" else (0.86, 0.97, 1)) + centre - (0, 0, reach)
        for k, m in zip(range(POINTS - 1), range(1, POINTS)):
            uvs = [loft.flat[first][k] + (reach * DENSITY, 0), loft.flat[first][k], loft.flat[first][m], loft.flat[first][m] + (reach * DENSITY, 0)]
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[m], inner[m])], uvs, inside=centre, island="skin", mirrored=True)

    add_disc(disc, far=False)
    # The largest teeth, round the mouth, stand up and point inwards.
    x, y = LAYOUT["tooth"]
    at, count, size = TEETH[0]
    for j in range(count // 2):
        angle = 2 * np.pi * (j + 0.5) / count
        base = [on_disc(at + size * 1.25 * np.cos(a), angle + size * 1.05 * np.sin(a) / at, float(np.interp(at + size * 1.25 * np.cos(a), [0.15, 0.29], [-0.115, -0.030])) - 0.006) for a in np.radians((0, 125, 235))]
        point = on_disc(at - 0.040, angle, -0.046)
        for side in (1, -1):
            for a in range(3):
                disc.add([p * (side, 1, 1) for p in (base[a], base[(a + 1) % 3], point)], [(x + 1, y + 7), (x + 7, y + 7), (x + 4, y + 1)],
                         inside=np.mean(base, axis=0) * (side, 1, 1), island="tooth", mirrored=True)

    # The single nostril: a short tube on the crown just before the eyes.
    x, y = LAYOUT["nostril"]
    height = float(np.interp(z(NOSTRIL), [ring[0, 2] for ring in every[:5]], [ring[0, 1] for ring in every[:5]]))
    foot = [np.array([a, height - 0.020, z(NOSTRIL) + b]) for a, b in ((-0.050, -0.055), (0.050, -0.055), (0.050, 0.060), (-0.050, 0.060))]
    rim = [np.array([a, height + 0.030 + 0.20 * b, z(NOSTRIL) + b]) for a, b in ((-0.030, -0.045), (0.030, -0.045), (0.030, 0.030), (-0.030, 0.030))]
    for a in range(4):
        b = (a + 1) % 4
        body.add([foot[a], foot[b], rim[b], rim[a]], [(x + 1, y + 11), (x + 7, y + 11), (x + 7, y + 8), (x + 1, y + 8)], inside=(0, height, z(NOSTRIL)), island="nostril", mirrored=True)
    body.add(rim, [(x + 1, y + 7), (x + 7, y + 7), (x + 7, y + 1), (x + 1, y + 1)], outward=(0, 1, 0), island="nostril", mirrored=True)

    # Eyes: a low dome on the side of the head, looking where the skin looks.
    spot, normal = surface(every, EYE["d"], EYE["y"])
    normal = unit(normal * (1, 0.6, 0.6))
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.030) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    for fold in FOLD:
        add_fin(model, fold)

    model.add_far(loft, np.zeros(2), stretches, mouth=0, lip=WIDEST, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.022)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=tuple(FOLD), without=("gills",), tolerance=0.0036)
    model.far["disc"] = Mesh()
    add_disc(model.far["disc"], far=True)
    return model


# ---------------------------------------------------------------------------------------------
# Texture.

DARK = (50, 42, 30)
BLOTCH = (74, 62, 40)


def marbling(d, g, share):
    """0..1: how far a place lies in one of the dark blotches, which cover about `share` of the skin there. `g` runs down the
    flank in units. Blotches with ragged edges, joined to each other, never single pixels."""
    # Each layer lies askew to the others, or the noise would show its grid.
    def layer(across, down, angle, seed):
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        return noise((c * d - s * g) * across, (s * d + c * g) * down, seed)
    value = 0.17 * layer(2.4, 2.4, 20, 10) + 0.33 * layer(6.4, 5.2, 34, 11) + 0.28 * layer(10.5, 9.0, -27, 12) + 0.22 * layer(19.0, 17.0, 50, 13)
    edge = np.interp(share, [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0], [0.90, 0.640, 0.555, 0.500, 0.445, 0.355, 0.10])
    return step(edge - 0.022, edge + 0.022, value), step(edge + 0.05, edge + 0.11, value)


def paint_skin(attrs):
    """Olive yellow above, greyer on the lower flank, pale below, and over it the dark marbling."""
    x, y, zz, k, ring, t = (attrs[..., i] for i in range(6))
    d = zz + LENGTH / 2
    girth = np.interp(d, [0, 1.5, 3, 5.25, 8, 9.25, 10.9], [1.02, 1.24, 1.38, 1.34, 0.98, 0.70, 0.18])
    g = t * girth
    colour = ramp(t, [0.0, 0.14, 0.32, 0.50, 0.64, 0.76], [(124, 112, 68), (146, 130, 78), (170, 152, 94), (188, 172, 114), (206, 194, 142), (224, 215, 172)])

    # The pale belly, with a soft border that wavers.
    waver = 0.040 * (noise(d * 2.6, g * 0, 5) - 0.5) + 0.030 * (noise(d * 8, g * 7, 6) - 0.5)
    border = np.interp(d, [0.6, 1.4, 3.0, 5.0, 7.5, 9.5, 10.6], [0.66, 0.66, 0.70, 0.71, 0.76, 0.88, 1.05]) + waver
    colour = mix(colour, (246, 238, 206), 0.55 * step(border - 0.08, border + 0.03, t) + 0.45 * step(border + 0.02, border + 0.15, t))
    # Warm ochre patches, as if the ground itself were uneven.
    colour = mix(colour, (188, 146, 76), 0.30 * step(0.52, 0.72, noise(d * 2.2, g * 3.4, 17)) * step(0.72, 0.55, t))

    # The marbling: nearly closed on the back, broken on the flanks, a few flecks towards the belly.
    share = np.interp(t, [0.0, 0.10, 0.25, 0.42, 0.56, 0.68, 0.80], [0.96, 0.80, 0.64, 0.53, 0.40, 0.19, 0.0])
    share = share * np.interp(d, [0.6, 1.0, 1.6, 2.3, 9.0, 10.4], [0.0, 0.34, 0.84, 1.0, 1.0, 0.80])
    dark, core = marbling(d, g, share)
    colour = mix(colour, ramp(t, [0.0, 0.35, 0.7], [(58, 50, 34), BLOTCH, (104, 94, 72)]), 0.92 * dark)
    colour = mix(colour, DARK, 0.65 * core * step(0.70, 0.45, t))

    colour = mix(colour, (112, 94, 52), 0.75 * step(10.0, 10.85, d))      # the end runs into the fin
    # Smooth skin without scales: only clouds, and the faint fold of each muscle.
    muscle = (d + 0.10 * np.abs(t - 0.5)) / 0.155
    colour *= (1 + 0.07 * (noise(d * 3.0, g * 4.5, 3) - 0.5) - 0.030 * (muscle - np.floor(muscle) < 0.22) * step(2.9, 3.4, d) * step(0.85, 0.6, t))[..., None]
    # Form: a little darker under the curve of the flank, light again on the belly.
    colour *= np.interp(t, [0.0, 0.08, 0.30, 0.50, 0.72, 0.86, 1.0], [0.95, 1.0, 1.06, 1.03, 0.97, 0.97, 1.01])[..., None]
    return paint_head(colour, y, d, g, t)


def stroke(d, y, points, half, soft):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(colour, y, d, g, t):
    """The hood of the sucker, the hollow of the eye, the furrow with the gill openings, the third eye."""
    # The hood is plain brown ochre with fine freckles; its underside is paler.
    hood = step(1.25, 0.70, d + 0.35 * (0.5 - t))
    colour = mix(colour, ramp(t, [0.0, 0.3, 0.6, 1.0], [(94, 78, 46), (130, 104, 58), (170, 138, 80), (206, 182, 128)]), 0.80 * hood)
    freckle = step(0.60, 0.70, noise(d * 19, g * 19, 41)) * step(1.7, 1.1, d) * step(0.62, 0.45, t)
    colour = mix(colour, (82, 66, 40), 0.42 * freckle)
    # Shallow folds where the hood gathers behind the rim.
    fold = d + 0.62 * (y - 0.5)
    for at, strength in ((0.40, 0.30), (0.52, 0.20)):
        colour = mix(colour, (88, 66, 38), strength * step(0.034, 0.010, np.abs(fold - at - 0.02 * noise(g * 6, at * 9, 8))))
    # The nostril lies in a dark spot, the third eye behind it in a pale one.
    crown = np.hypot((d - NOSTRIL) / 1.3, g)
    colour = mix(colour, (76, 60, 38), 0.55 * step(0.085, 0.055, crown))
    colour = mix(colour, (208, 188, 122), 0.70 * step(0.065, 0.045, np.hypot((d - NOSTRIL - 0.170) / 1.2, g)))

    # A dark band from the eye back above the gills, and the pale throat below them.
    colour = mix(colour, (96, 78, 46), 0.40 * stroke(d, y, [(0.98, 0.72), (1.30, 0.685), (2.00, 0.700), (2.76, 0.700)], 0.020, 0.070))
    throat = step(0.485, 0.40, y + 0.03 * (noise(d * 6, y * 5, 9) - 0.5)) * step(0.85, 1.15, d) * step(3.1, 2.7, d)
    colour = mix(colour, (232, 220, 178), 0.60 * throat)
    # The furrow, the bulge of each pouch, and the openings themselves.
    colour = mix(colour, (212, 190, 128), 0.62 * stroke(d, y, [(GILLS[0][0] - 0.06, GILLS[0][1] - 0.025), (GILLS[3][0], GILLS[3][1] - 0.02), (GILLS[6][0] + 0.05, GILLS[6][1] - 0.02)], 0.070, 0.055))
    for at, high in GILLS:
        across, down = (d - at) / 0.92, y - high
        away = np.hypot(across, down)
        colour = mix(colour, (150, 122, 74), 0.55 * step(0.085, 0.066, away))
        colour = mix(colour, (240, 224, 170), 0.65 * (step(0.085, 0.070, np.hypot(across + 0.028, down)) * step(0.050, 0.062, away) * (across < -0.02)))
        colour = np.where((away < 0.056)[..., None], (56, 38, 34), colour)
        colour = np.where((np.hypot(across - 0.006, down - 0.006) < 0.040)[..., None], (22, 16, 18), colour)
    # The eye lies in a shallow hollow.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (196, 170, 104), 0.40 * step(2.1, 1.7, socket) * step(1.2, 1.5, socket))
    return mix(colour, (72, 58, 40), 0.62 * step(1.62, 1.26, socket))


def paint_eye(attrs):
    """A bluish grey iris round a large dark pupil, a thin pale ring between them and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(158, 176, 188), (124, 146, 164), (84, 104, 126)])
    colour = np.where((radius < 0.58)[..., None], (196, 206, 204), colour)
    colour = np.where((radius < 0.48)[..., None], (16, 18, 30), colour)
    colour = np.where((radius > 0.90)[..., None], (60, 62, 66), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.11)[..., None], (244, 248, 250), colour)
    return colour, radius <= 1.10


# Rings of teeth from the mouth outwards: radius, how many all round, half size.
TEETH = [(0.178, 14, 0.0270), (0.228, 20, 0.0225), (0.272, 27, 0.0190), (0.311, 35, 0.0155), (0.345, 42, 0.0125)]
MOUTH_HOLE = 0.140


def paint_disc(attrs):
    """The sucker from in front: a fringed brown rim, orange flesh with rows of horny teeth, smaller and smaller outwards, the
    dark mouth with the toothed tongue in it. The plate above the mouth has two points, the one below it a row of them."""
    x, q = attrs[..., 0], attrs[..., 1]
    radius, angle = np.hypot(x, q), np.arctan2(x, q)
    colour = ramp(radius, [0.13, 0.20, 0.30, 0.37, RIM], [(150, 66, 46), (188, 100, 62), (192, 118, 70), (168, 112, 70), (150, 112, 72)])
    for i, (at, count, size) in enumerate(TEETH):
        cell = angle / (2 * np.pi) * count + 0.5 * (i % 2)
        off = (cell - np.floor(cell) - 0.5) * 2 * np.pi / count * radius
        out = radius - at
        gap = np.hypot(off, out)
        colour = mix(colour, (128, 62, 40), 0.60 * step(size * 1.55, size * 1.10, gap))
        colour = np.where((gap < size)[..., None], (236, 170, 74), colour)
        colour = np.where((np.hypot(off, out + size * 0.25) < size * 0.56)[..., None], (255, 220, 134), colour)
    # The rim: a smooth roll, then fine fringes.
    colour = mix(colour, (206, 158, 100), 0.80 * step(0.362, 0.370, radius) * step(0.392, 0.386, radius))
    ray = angle * 92 / (2 * np.pi) * 1.0
    fringe = ray - np.floor(ray)
    colour = np.where((radius > 0.390)[..., None], np.where((fringe < 0.55)[..., None], (170, 126, 78), (112, 80, 52)), colour)
    # The mouth.
    hole = np.hypot(x / 0.96, q)
    colour = np.where((hole < MOUTH_HOLE)[..., None], ramp(hole, [0.0, 0.09, MOUTH_HOLE], [(30, 12, 14), (44, 16, 16), (92, 34, 28)]), colour)
    # The plates and the tongue.
    pair = np.hypot((x - 0.028) / 1.0, (q - 0.128) / 1.5)
    colour = np.where((pair < 0.024)[..., None], (244, 186, 88), colour)
    colour = np.where((np.hypot(x - 0.028, (q - 0.118) / 1.5) < 0.012)[..., None], (255, 226, 146), colour)
    bar = np.abs(radius - 0.134) < 0.020
    lower = bar & (np.abs(angle) > np.radians(128))
    cusp = np.degrees(np.pi - np.abs(angle)) / 14.5
    colour = np.where(lower[..., None], np.where(((np.abs(cusp - np.round(cusp)) < 0.30))[..., None], (252, 206, 112), (190, 104, 54)), colour)
    tongue = np.hypot(x / 1.35, (q + 0.036)) 
    colour = np.where((tongue < 0.044)[..., None], (190, 92, 58), colour)
    colour = np.where((np.hypot((x - 0.030) / 1.1, q + 0.020) < 0.018)[..., None], (246, 190, 100), colour)
    ragged = RIM - 0.010 * (fringe > 0.55)
    return colour, radius <= ragged


def paint_lip(attrs):
    """The outside of the sucker's rim: a fleshy roll, darker behind it, paler below."""
    s, t = attrs[..., 0], attrs[..., 1]
    colour = ramp(s, [0.0, 0.4, 0.75, 1.0], [(140, 108, 60), (154, 120, 68), (190, 160, 104), (212, 188, 134)])
    colour *= np.interp(t, [0.0, 0.15, 0.40, 0.75, 1.0], [0.86, 1.10, 1.02, 0.80, 0.70])[..., None]
    ray = s * 46
    return mix(colour, (104, 76, 46), 0.38 * (t < 0.24) * (ray - np.floor(ray) < 0.45))


def paint_fold(attrs, fold):
    """Thin olive skin over fine rays of gristle, mottled at the root, with a pale edge."""
    d, h = attrs[..., 0], attrs[..., 1]
    high = fold_height(fold, d)
    share = np.clip(h / np.maximum(high, 1e-3), 0, 1)
    colour = ramp(share, [0.0, 0.35, 0.8, 1.0], [(140, 118, 62), (158, 134, 76), (172, 144, 86), (184, 154, 96)])
    dark, _ = marbling(d, 3.0 + h, np.interp(share, [0.0, 0.45, 0.85, 1.0], [0.62, 0.44, 0.20, 0.05]) * step(10.6, 9.6, d))
    colour = mix(colour, (84, 70, 44), 0.78 * dark)
    colour = mix(colour, (100, 82, 48), 0.72 * step(9.9, 10.7, d))       # the tail fin is darker
    slant = (d - 0.70 * h) / 0.062
    colour *= (1 - 0.13 * (slant - np.floor(slant) < 0.32))[..., None]
    colour = mix(colour, (212, 184, 124), 0.62 * step(0.030, 0.020, high - h) * step(0.03, 0.08, high) * np.interp(d, [9.5, 10.6], [1.0, 0.45]))
    return colour, h <= high


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("lip", paint_lip)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    x, y = LAYOUT["nostril"]
    colour[y:y + 12, x:x + 8], alpha[y:y + 12, x:x + 8] = (150, 122, 72), True
    colour[y + 2:y + 6, x + 2:x + 6] = (30, 22, 20)
    x, y = LAYOUT["tooth"]
    colour[y:y + 9, x:x + 8], alpha[y:y + 9, x:x + 8] = ramp(np.linspace(0, 1, 9), [0.0, 0.45, 1.0], [(255, 232, 164), (250, 194, 96), (214, 128, 56)])[:, None], True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for island, painter in (("eye", paint_eye), ("disc", paint_disc), *((fold, lambda attrs, fold=fold: paint_fold(attrs, fold)) for fold in FOLD)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        painted, shown = painter(attrs)
        colour[mask], alpha[mask] = painted[mask], shown[mask]
    # The mirrored half of the sucker meets the painted one in this column.
    x, y = LAYOUT["disc"]
    colour[:y + 112, x - 1], alpha[:y + 112, x - 1] = colour[:y + 112, x], alpha[:y + 112, x]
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


def wave(head, tail, length, cycles=1, bend=1.6):
    """A travelling wave whose height grows from `head` to `tail`; all in shares of the length of the fish."""
    return lambda s, phase: LENGTH * (head + (tail - head) * s ** bend) * np.sin(2 * np.pi * (cycles * phase - s / length))


def breathe(clip, cycles, most):
    """Water goes in and out through the gill openings, as the mouth is often shut on a stone or a host."""
    clip.track("gills", "scale", lambda phase: (1 + most * (0.5 - 0.5 * np.cos(2 * np.pi * cycles * phase)), 1, 1))


def lowest(turns, phase):
    """How far an animal lying on its side reaches below the middle of its neck: the root rises by that, so that it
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
            low += [(turn @ (0, 0, d - NECK))[1] - w for d, w in ((0.10, 0.41), (0.60, 0.39), (1.50, 0.42))]
        way = pivots[i + 1] - pivots[i]
        for share in (0.0, 0.5, 1.0):
            d = joints[i] + share * (joints[i + 1] - joints[i])
            high = (top(d) - bot(d)) / 2 + max(fold_height("dorsal_1", d), fold_height("dorsal_2", d), 0.0) * (d > 9.5)
            low.append((point + turn @ (share * way))[1] - float(np.hypot(turn[1, 0] * half_width(d), turn[1, 1] * high)))
        point = point + turn @ way
    return min(low)


def animations():
    clips = {}

    # At rest: a lasting, gentle bend that hardly sways, while the gill pouches pump.
    idle = animkit.Clip(3.6, 36)

    def rest(s, phase):
        return LENGTH * 0.042 * np.clip((s - 0.05) / 0.50, 0, 1) * np.sin(2 * np.pi * 0.95 * (s - 0.16) + 0.22 * animkit.sine(phase, 1, 110 * s))
    follow(idle, rest)
    idle.track("root", "position", lambda phase: (0, 0.012 * animkit.sine(phase, 1, 30), 0))
    breathe(idle, 4, 0.045)
    clips["idle"] = idle

    # Cruising, 0.8 lengths a second: one and a third waves on the body, a stride of half a length per beat. The sucker
    # is drawn in from the sides.
    swim = follow(animkit.Clip(0.64, 24), wave(0.014, 0.082, 0.74))
    swim.hold("disc", "scale", (0.90, 0.97, 1))
    clips["swim"] = swim

    # Fleeing: five beats a second.
    dart = follow(animkit.Clip(0.20, 16), wave(0.018, 0.100, 0.82))
    dart.hold("disc", "scale", (0.86, 0.95, 1))
    clips["dart"] = dart

    # Out of the water, on its side: it writhes, winding its rear round so that the curves lie on the ground.
    flop = animkit.Clip(1.4, 48)
    curve = wave(0.036, 0.088, 0.90, cycles=2, bend=1.0)
    twist = lambda i, phase: (0, -8, -9, -9, -9, -8, -7, -6)[i] * (1 + 0.25 * animkit.sine(phase, 1, 40 * i))
    turns = turns_along(curve, twist)
    follow(flop, curve, twist)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.02 - lowest(turns, phase) - 0.62, 0))
    breathe(flop, 3, 0.05)
    clips["flop"] = flop

    # Fastened to a host that swims on: root, head and sucker keep still, the sucker wide open, and what lies behind the
    # gills trails in the current.
    hold = animkit.Clip(2.4, 32)

    def trail(s, phase):
        behind = np.clip((s - JOINTS[0] / LENGTH) / (1 - JOINTS[0] / LENGTH), 0, 1)
        return LENGTH * 0.072 * behind ** 1.35 * np.sin(2 * np.pi * (phase - (s - 0.26) / 0.80))
    follow(hold, trail)
    hold.hold("disc", "scale", (1.07, 1.07, 1.07))
    breathe(hold, 3, 0.045)
    clips["hold"] = hold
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
    fish = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            spots = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, spots.min(axis=0).round(1), spots.max(axis=0).round(1))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 1.5, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish)))
