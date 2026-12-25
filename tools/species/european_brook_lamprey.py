"""European brook lamprey (Lampetra planeri): model, texture and animations.

    python tools/species/european_brook_lamprey.py            writes the three asset files
    python tools/species/european_brook_lamprey.py --layout   writes a texture that shows the layout instead

A mature adult of 14 cm total length at real size: 16 units to the block, so 2.24 units from the snout to the end of the
tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin. It lies on the ground when
it rests, so its lowest point is at 0. Proportions were measured on photographs of a fresh adult from the side: eye at 7.3 %
of the length, the seven gill openings from 11.3 to 20.5 %, first dorsal fin from 47 to 62 %, second from there, highest
at 71 %, running down into the tail fin at 87 %; greatest depth 6 %. There are no jaws, no paired fins and no scales.

The hood of the small sucker ends in an oblique rim that looks down and forwards. The rings of the skin are tilted like
that rim there and stand up straight step by step until the gills.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Model, Profile, newell, write_json
from paintkit import mix, noise, ramp, step

NAME = "european_brook_lamprey"
WIDTH, HEIGHT = 512, 128
DENSITY = 222       # texels per unit: a texel is a little more than a quarter of a millimetre of the animal
DISC_DENSITY = 330
EYE_DENSITY = 520
LENGTH = 2.24


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline without the fins: height of back and belly, half width. The head has rings of its own, see HEAD.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.000, 0.090, 0.004, 0.046),
    (0.215, 0.119, 0.006, 0.051),
    (0.350, 0.130, 0.002, 0.057),
    (0.500, 0.135, 0.000, 0.060),
    (0.770, 0.136, 0.000, 0.060),
    (1.040, 0.132, 0.001, 0.057),
    (1.390, 0.126, 0.007, 0.049),
    (1.660, 0.114, 0.022, 0.036),
    (1.920, 0.097, 0.037, 0.021),
    (2.195, 0.071, 0.063, 0.0),
    (LENGTH, 0.067, 0.067, 0.0),
])
FLESH_END = 2.195       # here the flesh ends and only the fin goes on

# The chain that bends: where each bone hands over to the next. The head with the gills is one stiff piece.
CHAIN = ("body", "trunk", "trunk_2", "rear", "rear_2", "tail", "caudal_fin")
JOINTS = (0.500, 0.770, 1.040, 1.390, 1.660, 1.920)
NECK = 0.24             # the head turns about this point
AXIS = 0.066

# Rings of the head: d and y of the middle, half height along the tilted ring, half width, tilt in degrees. The first is
# the rim of the sucker.
HEAD = [(0.040, 0.0345, 0.051, 0.042, 48), (0.0475, 0.0420, 0.0535, 0.0465, 43), (0.069, 0.0480, 0.0525, 0.0475, 33),
        (0.112, 0.0550, 0.0475, 0.0440, 20), (0.166, 0.060, 0.050, 0.046, 9), (0.215, 0.0625, 0.0565, 0.051, 0)]

# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the half width
# and of the depth below the back. Round in front, flattened sideways behind.
TRUNK = np.array([(0.64, 0.095), (1.00, 0.325), (1.00, 0.685), (0.65, 0.915)])
REAR = np.array([(0.54, 0.120), (1.00, 0.385), (1.00, 0.615), (0.54, 0.880)])
POINTS = 6      # of a half ring
ANCHOR = 2      # index of the point where the texture is anchored

# The fins: height above the back or below the belly. The second dorsal fin runs on into the tail fin.
FOLD = {
    "dorsal_1": ([1.045, 1.09, 1.15, 1.20, 1.25, 1.31, 1.36, 1.39], [0.0, 0.022, 0.041, 0.046, 0.043, 0.028, 0.012, 0.004]),
    "dorsal_2": ([1.39, 1.43, 1.48, 1.53, 1.575, 1.61, 1.66, 1.74, 1.82, 1.90, 1.96, 2.03, 2.10, 2.15, 2.19, 2.22, LENGTH],
                 [0.004, 0.022, 0.054, 0.083, 0.097, 0.095, 0.080, 0.053, 0.031, 0.017, 0.017, 0.030, 0.045, 0.050, 0.045, 0.030, 0.0]),
    "caudal": ([1.58, 1.61, 1.66, 1.78, 1.90, 1.97, 2.04, 2.11, 2.16, 2.20, 2.225, LENGTH],
               [0.0, 0.010, 0.013, 0.014, 0.016, 0.023, 0.036, 0.046, 0.047, 0.037, 0.022, 0.0])}
# Where the sheets of each fin are cut, beside the joints.
CUTS = {"dorsal_1": (1.045, 1.17, 1.39), "dorsal_2": (1.39, 1.56, 1.66, 1.92, 2.13, LENGTH), "caudal": (1.58, 1.66, 1.92, 2.13, LENGTH)}
FOLD_ROOT = 0.022       # how deep they stand in the body
FIN_BONES = {"dorsal_fin_1": ("rear", 1.045), "dorsal_fin_2": ("rear_2", 1.39), "anal_fin": ("rear_2", 1.58)}

EYE = dict(d=0.163, y=0.074, radius=0.0215)
EYE_RIM = 1.18          # the dome reaches this far beyond the eye itself
GILLS = [(0.253 + 0.0343 * i, 0.0690 + 0.0012 * min(i, 3)) for i in range(7)]
NOSTRIL = 0.118

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "disc": (3, 64), "eye": (30, 64), "nostril": (76, 64), "dorsal_1": (90, 64), "dorsal_2": (180, 64), "caudal": (180, 100)}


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
    along = np.array([0.0, np.cos(np.radians(tilt)), -np.sin(np.radians(tilt))])
    return np.array([np.array([fx * w, y, z(d)]) + high * (1 - 2 * fy) * along for fx, fy in [(0.0, 0.0), *TRUNK, (0.0, 1.0)]])


def section(d):
    behind = np.interp(d, [0.8, 1.7], [0.0, 1.0])
    shape = REAR * behind + TRUNK * (1 - behind)
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


STATIONS = [(0.350,), (), (), (), (), (), (FLESH_END,)]     # rings behind the head between the joints, bone by bone
GILL_RING = len(HEAD) - 1


def rings():
    """All rings, and the first and last one of each bone."""
    result, stretches = [head_ring(*ring) for ring in HEAD], {}
    for i, (name, stations) in enumerate(zip(CHAIN, STATIONS)):
        first = 0 if i == 0 else len(result) - 1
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
                weights = np.linalg.solve(np.vstack([corners[:, 2], corners[:, 1], np.ones(3)]), (z(d), y, 1.0))
                if weights.min() >= -1e-9:
                    normal = unit(newell(quad))
                    return weights @ corners, normal * np.sign(normal[0])
    raise ValueError(f"no skin at {d}, {y}")


def add_disc(mesh, rim):
    """The sucker: its fleshy rim and a shallow funnel with the mouth in the middle. The rim is the first ring of the skin."""
    centre = (rim[0] + rim[-1]) / 2
    tilt = np.radians(HEAD[0][4])
    normal, up = np.array([0.0, -np.sin(tilt), -np.cos(tilt)]), np.array([0.0, np.cos(tilt), -np.sin(tilt)])
    high = HEAD[0][2]
    levels = [(1.0, 0.0), (0.70, -0.008), (0.0, -0.030)]
    x, y = LAYOUT["disc"]
    for side in (1, -1):
        for a, b in zip(rim, rim[1:]):
            for (s0, h0), (s1, h1) in zip(levels, levels[1:]):
                points, uvs, attrs = [], [], []
                for corner, share, depth in ((a, s0, h0), (b, s0, h0), (b, s1, h1), (a, s1, h1)):
                    offset = (corner - centre) * share
                    points.append((centre + offset + depth * normal) * (side, 1, 1))
                    across, upward = offset[0], float(offset @ up)
                    uvs.append((x + across * DISC_DENSITY, y + 1 + (high - upward) * DISC_DENSITY))
                    attrs.append((across, upward, share))
                mesh.add(points, uvs, outward=normal, island="disc", attrs=attrs, mirrored=side < 0)


def envelope(fold, a, b, pad):
    """Heights at both ends of a sheet that leave room for the curved edge of the fin between them."""
    places = np.linspace(a, b, 40)
    edge = fold_height(fold, places) + pad
    over = (edge - np.interp(places, [a, b], [edge[0], edge[-1]])).max()
    return edge[0] + over, edge[-1] + over


def add_fin(model, fold):
    x, y = LAYOUT[fold]
    first, high = FOLD[fold][0][0], max(FOLD[fold][1]) + 0.014
    ends = (0, *JOINTS, LENGTH)
    sign, edge = (-1, bot) if fold == "caudal" else (1, top)
    fin_bone = {"dorsal_1": "dorsal_fin_1", "dorsal_2": "dorsal_fin_2", "caudal": "anal_fin"}[fold]
    for a, b in zip(CUTS[fold], CUTS[fold][1:]):
        bone = CHAIN[next(i for i in range(len(CHAIN)) if a < ends[i + 1] - 1e-6)]
        if FIN_BONES[fin_bone][0] == bone:
            bone = fin_bone
        far_end = b + 0.010 if b in JOINTS else b    # overlap the next piece a little, or the smallest nod would show a slit
        ha, hb = (min(h, high) for h in envelope(fold, a, b, 0.004))
        root = [min(FOLD_ROOT, float(top(d) - bot(d)) / 2 + 0.003) for d in (a, b)]     # beyond the flesh both halves overlap
        quad = [(a, -root[0]), (far_end, -root[1]), (far_end, hb), (a, ha)]
        model.mesh(bone).add([(0, float(edge(d)) + sign * h, z(d)) for d, h in quad], [(x + (d - first) * DENSITY, y + (high - h) * DENSITY) for d, h in quad],
                             outward=(-1, 0, 0), island=fold, attrs=quad)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, float((top(d) + bot(d)) / 2), z(d)))
        parent = name
    for name, (holder, d) in FIN_BONES.items():
        model.bone(name, holder, (0, float((bot if name == "anal_fin" else top)(d)), z(d)))
    model.bone("gills", "body", (0, 0.066, z(0.36)))
    body = model.mesh("body")

    every, stretches = rings()
    loft = Loft(every, DENSITY, anchor=ANCHOR)
    low = loft.bounds()[0]
    loft.flat = [flat + np.array(LAYOUT["skin"]) - low for flat in loft.flat]

    owner = {i: name for name, (first, last) in stretches.items() for i in range(first, last)}
    for i, k, side, points, flat, attrs in loft.quads():
        name = "gills" if owner[i] == "body" and i >= GILL_RING else owner[i]
        middle = (0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in every[i:i + 2]])), float(np.mean([p[2] for p in points])))
        model.mesh(name).add(points, flat, inside=middle, island="skin", attrs=attrs, mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens on the outside of a bend, and
    # shows the skin behind the joint once more. The gills have one too, for when they swell.
    for name, joint, first in (("gills", HEAD[-1][0], GILL_RING), *((name, joint, stretches[name][0]) for name, joint in zip(CHAIN[1:], JOINTS))):
        ring, reach = every[first], 0.014 if name == "gills" else 0.004 + 0.50 * float(half_width(joint))
        centre = np.array([0, ring[:, 1].mean(), ring[ANCHOR, 2]])
        inner = (ring - centre) * ((0.86, 0.88, 1) if name == "gills" else (0.86, 0.96, 1)) + centre - (0, 0, reach)
        for k, m in zip(range(POINTS - 1), range(1, POINTS)):
            uvs = [loft.flat[first][k] + (reach * DENSITY, 0), loft.flat[first][k], loft.flat[first][m], loft.flat[first][m] + (reach * DENSITY, 0)]
            for side in (1, -1):
                model.mesh(name).add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[m], inner[m])], uvs, inside=centre, island="skin", mirrored=True)

    add_disc(body, every[0])

    # The single nostril: a low tube on the crown before the eyes.
    x, y = LAYOUT["nostril"]
    crown = [ring[0] for ring in every[:GILL_RING + 1]]
    height = [float(np.interp(z(NOSTRIL + b), [p[2] for p in crown], [p[1] for p in crown])) for b in (-0.012, 0.012)]
    foot = [np.array([a, height[b > 0] - 0.004, z(NOSTRIL) + b]) for a, b in ((-0.012, -0.012), (0.012, -0.012), (0.012, 0.012), (-0.012, 0.012))]
    rim = [np.array([a, height[b > 0] + 0.0045, z(NOSTRIL) + b]) for a, b in ((-0.007, -0.009), (0.007, -0.009), (0.007, 0.007), (-0.007, 0.007))]
    for a in range(4):
        b = (a + 1) % 4
        body.add([foot[a], foot[b], rim[b], rim[a]], [(x + 1, y + 11), (x + 7, y + 11), (x + 7, y + 8), (x + 1, y + 8)], inside=(0, height[0] - 0.01, z(NOSTRIL)), island="nostril", mirrored=True)
    body.add(rim, [(x + 1, y + 7), (x + 7, y + 7), (x + 7, y + 1), (x + 1, y + 1)], outward=(0, 1, 0), island="nostril", mirrored=True)

    # Eyes: a low dome on the side of the head, looking where the skin looks.
    spot, normal = surface(every, EYE["d"], EYE["y"])
    normal = unit(normal * (1, 0.6, 0.6))
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + np.ceil(EYE["radius"] * EYE_RIM * EYE_DENSITY) + 1

    def eye_point(radius, angle, height):
        a, b = radius * np.cos(angle), radius * np.sin(angle)
        return spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.004) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.0062) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    for fold in FOLD:
        add_fin(model, fold)

    model.add_far(loft, np.zeros(2), stretches, mouth=0, lip=ANCHOR, eye=[eye_point(EYE["radius"] * EYE_RIM * 1.1, a, 0.006)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=tuple(FOLD), without=("gills",), tolerance=0.0049)
    simplify_ends(model, loft)
    return model


def simplify_ends(model, loft):
    """From afar the sucker is flat, and the slim blade in the tail fin has only two faces on each side."""
    rim, blade = loft.rings[0], len(loft.rings) - 2
    x, y = LAYOUT["disc"]
    up = unit(rim[0] - rim[-1])
    end = model.far["caudal_fin"]
    end.faces = [face for face in end.faces if face.island != "skin"]
    ring, flat = loft.rings[blade], loft.flat[blade]
    middle, middle_flat = (ring[2] + ring[3]) / 2, (flat[2] + flat[3]) / 2
    tip, tip_flat = loft.rings[blade + 1][0], loft.flat[blade + 1][0]
    for side in (1, -1):
        corners = [rim[i] for i in (0, 2, 3, 5)]
        model.far["body"].add([p * (side, 1, 1) for p in corners], [(x + p[0] * DISC_DENSITY, y + 1 + float((rim[0] - p) @ up) * DISC_DENSITY) for p in corners],
                              outward=(0, -1, -1), island="disc", mirrored=True)
        for edge, edge_flat in ((ring[0], flat[0]), (ring[-1], flat[-1])):
            end.add([p * (side, 1, 1) for p in (edge, middle, tip)], [edge_flat, middle_flat, tip_flat], inside=(0, middle[1], middle[2]), island="skin", mirrored=True)


# ---------------------------------------------------------------------------------------------
# Texture.

def paint_skin(attrs):
    """Olive bronze above, silvery yellow on the flank, white below; plain, with soft dusky clouds only."""
    x, y, zz, k, ring, t = (attrs[..., i] for i in range(6))
    d = zz + LENGTH / 2
    g = t * np.interp(d, [0, 0.25, 0.8, 1.4, 1.9, 2.2], [0.14, 0.18, 0.21, 0.18, 0.10, 0.02])
    waver = 0.030 * (noise(d * 14, g * 0, 5) - 0.5) + 0.030 * (noise(d * 45, g * 36, 6) - 0.5)
    s = t + waver
    colour = ramp(s, [0.0, 0.14, 0.30, 0.44, 0.56, 0.66, 0.76, 1.0],
                  [(82, 80, 54), (98, 94, 64), (130, 121, 85), (170, 158, 120), (206, 196, 160), (230, 226, 206), (244, 243, 232), (248, 247, 238)])

    # Large dusky clouds on back and flank, without edges.
    cloud = step(0.48, 0.80, noise(d * 4.6 + 0.4, g * 9, 21)) * step(0.64, 0.42, s) * step(0.42, 0.60, d)
    colour = mix(colour, (84, 76, 66), 0.38 * cloud)
    # Pink bronze sheen along the middle of the flank.
    colour = mix(colour, (214, 180, 152), 0.26 * step(0.28, 0.42, s) * step(0.62, 0.50, s))
    # Fine dust of pigment that thins out towards the belly.
    dust = step(0.62, 0.72, noise(d * 95, g * 95, 31)) * step(0.62, 0.40, s)
    colour = mix(colour, (86, 78, 56), 0.20 * dust)

    # The end of the body is a dark brown blade between pale fins.
    blade = step(1.52, 1.95, d)
    colour = mix(colour, ramp(t, [0.0, 0.5, 0.8, 1.0], [(82, 66, 46), (92, 72, 50), (112, 90, 64), (140, 116, 84)]), 0.88 * blade)

    # The fold of each muscle, as faint upright lines.
    muscle = (d + 0.012 * np.abs(t - 0.5)) / 0.0225
    line = (muscle - np.floor(muscle) < 0.28) * step(0.50, 0.60, d) * step(0.12, 0.25, t) * step(0.80, 0.66, t) * step(2.1, 1.9, d)
    colour *= (1 - 0.075 * line + 0.05 * (noise(d * 16, g * 24, 3) - 0.5))[..., None]
    colour *= np.interp(t, [0.0, 0.10, 0.35, 0.55, 0.75, 0.88, 1.0], [0.95, 1.0, 1.05, 1.03, 0.98, 0.98, 1.0])[..., None]
    return paint_head(colour, y, d, g, t)


def stroke(d, y, points, half, soft):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(colour, y, d, g, t):
    """The hood of the sucker, the hollow of the eye, the furrow with the gill openings, the pineal spot."""
    # The hood is brown above and yellow ochre at the lip.
    tilted = d + 0.45 * (y - 0.05)
    hood = step(0.135, 0.075, tilted)
    colour = mix(colour, ramp(t, [0.0, 0.35, 0.60, 1.0], [(90, 80, 52), (112, 96, 60), (180, 144, 84), (208, 174, 112)]), 0.85 * hood)
    colour = mix(colour, (112, 84, 48), 0.40 * step(0.007, 0.002, np.abs(tilted - 0.108)) * step(0.35, 0.60, t))
    # The pale spot of the third eye lies behind the nostril.
    colour = mix(colour, (74, 64, 42), 0.45 * step(0.022, 0.012, np.hypot(d - NOSTRIL, g)))
    colour = mix(colour, (178, 164, 116), 0.65 * step(0.011, 0.006, np.hypot((d - NOSTRIL - 0.034) / 1.2, g)))

    # The throat is silvery white up to the gills.
    throat = step(0.060, 0.050, y + 0.006 * (noise(d * 40, y * 40, 9) - 0.5)) * step(0.115, 0.140, d) * step(0.58, 0.48, d)
    colour = mix(colour, (236, 234, 220), 0.72 * throat)
    # A row of sense organs, tiny dark dots from the hood to below the eye.
    for i in range(5):
        spot = np.hypot(d - 0.112 - 0.012 * i, y - 0.050 + 0.0022 * i)
        colour = mix(colour, (126, 106, 72), 0.55 * (spot < 0.0030))

    # The furrow, a pale edge of each pouch, and the openings themselves.
    colour = mix(colour, (212, 190, 146), 0.60 * stroke(d, y, [(GILLS[0][0] - 0.010, GILLS[0][1]), GILLS[3], (GILLS[6][0] + 0.008, GILLS[6][1])], 0.012, 0.010))
    for at, high in GILLS:
        across, down = d - at, y - high
        colour = mix(colour, (238, 226, 196), 0.45 * ((np.abs(across - 0.0125) < 0.0035) & (np.abs(down) < 0.009)))
        away = np.hypot(across / 0.0072, down / 0.0105)
        colour = np.where((away < 1.25)[..., None], mix(colour, (112, 88, 66), 0.75), colour)
        colour = np.where((away < 0.95)[..., None], (36, 28, 28), colour)
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    return mix(colour, (80, 68, 48), 0.55 * step(1.55, 1.22, socket))


def paint_eye(attrs):
    """A silver iris round a dark pupil, a dark rim and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], [(204, 200, 184), (184, 180, 166), (140, 134, 118)])
    colour = np.where((radius < 0.62)[..., None], (222, 216, 194), colour)
    colour = np.where((radius < 0.47)[..., None], (18, 18, 24), colour)
    colour = np.where((radius > 0.90)[..., None], (66, 58, 46), colour)
    colour = np.where((radius > 1.06)[..., None], (106, 94, 68), colour)     # the skin round it
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.12)[..., None], (240, 244, 244), colour)
    return colour, radius < 9


# The few blunt teeth beside the mouth: across, up, radius.
TEETH = [(0.0190, 0.014, 0.0032), (0.0215, 0.002, 0.0034), (0.0195, -0.010, 0.0032), (0.0100, 0.0185, 0.0036), (0.0050, -0.0150, 0.0026), (0.0115, -0.0140, 0.0026)]


def paint_disc(attrs):
    """The sucker from below: a pale fringed rim, pinkish flesh, the small dark mouth with a few blunt teeth round it."""
    across, up, share = (attrs[..., i] for i in range(3))
    colour = ramp(share, [0.2, 0.55, 0.80, 0.90, 1.0], [(150, 96, 82), (184, 130, 110), (196, 146, 118), (214, 176, 126), (210, 172, 112)])
    ray = np.arctan2(across, up) / np.pi * 17
    colour = np.where(((share > 0.90) & (ray - np.floor(ray) < 0.42))[..., None], (166, 128, 80), colour)
    mouth = np.hypot(across / 0.0125, (up - 0.001) / 0.0135)
    colour = np.where((mouth < 1.0)[..., None], (74, 34, 34), colour)
    colour = np.where((mouth < 0.65)[..., None], (38, 18, 22), colour)
    for at, high, size in TEETH:
        colour = np.where((np.hypot(across - at, up - high) < size)[..., None], (234, 204, 150), colour)
    return colour


def paint_fold(attrs, fold):
    """Pale yellowish skin over fine rays of gristle, darker at the root."""
    d, h = attrs[..., 0], attrs[..., 1]
    high = fold_height(fold, d)
    share = np.clip(h / np.maximum(high, 1e-3), 0, 1)
    colour = ramp(share, [0.0, 0.25, 0.75, 1.0], [(156, 138, 100), (190, 174, 130), (212, 197, 154), (228, 214, 174)])
    colour = mix(colour, (192, 164, 116), 0.35 * step(0.45, 0.75, noise(d * 9, h * 18, 12)))
    slant = (d - 0.75 * h) / 0.0182
    colour *= (1 - 0.085 * (slant - np.floor(slant) < 0.30))[..., None]
    if fold == "dorsal_2":      # a dark line where the second dorsal fin stands on the back
        colour = mix(colour, (92, 76, 52), 0.75 * step(0.011, 0.005, h) * step(1.42, 1.50, d))
    if fold == "caudal":        # the small fold behind the vent is a little redder
        colour = mix(colour, (206, 150, 104), 0.45 * step(1.74, 1.62, d))
    return colour, h <= high


def paint(model):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("disc", paint_disc)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    x, y = LAYOUT["nostril"]
    colour[y:y + 12, x:x + 8], alpha[y:y + 12, x:x + 8] = (128, 110, 70), True
    colour[y + 2:y + 6, x + 2:x + 6] = (34, 28, 24)
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for island, painter in (("eye", paint_eye), *((fold, lambda attrs, fold=fold: paint_fold(attrs, fold)) for fold in FOLD)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        painted, shown = painter(attrs)
        colour[mask], alpha[mask] = painted[mask], shown[mask]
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

    def aside(phase):       # where the curve passes the point the head turns about
        share = NECK / JOINTS[0]
        return -float((1 - share) * curve(0.0, phase) + share * curve(JOINTS[0] / LENGTH, phase)), 0, 0
    clip.track("body", "position", aside)
    return clip


def wave(head, tail, length, cycles=1, bend=1.6):
    """A travelling wave whose height grows from `head` to `tail`; all in shares of the length of the animal."""
    return lambda s, phase: LENGTH * (head + (tail - head) * s ** bend) * np.sin(2 * np.pi * (cycles * phase - s / length))


def breathe(clip, cycles, most):
    """Water goes in and out through the gill openings."""
    clip.track("gills", "scale", lambda phase: (1 + most * (0.5 - 0.5 * np.cos(2 * np.pi * cycles * phase)), 1, 1))


def lowest(turns, phase):
    """How far an animal lying on its side reaches below the middle of its neck: the root rises by that, so that it
    writhes on the ground and not in it. `turns` gives the rotation of each bone at a phase."""
    point, low = np.zeros(3), []
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    joints = [NECK, *JOINTS, LENGTH]
    pivots = np.array([(0, (top(d) + bot(d)) / 2, d) for d in joints])
    for i, name in enumerate(CHAIN):
        ry, rz = np.radians(turns[name](phase))[1:] * (-1, 1)
        rot_y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        rot_z = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        turn = turn @ rot_z @ rot_y
        if i == 0:
            low += [(turn @ (0, 0, d - NECK))[1] - w for d, w in ((0.02, 0.047), (0.16, 0.056))]
        way = pivots[i + 1] - pivots[i]
        for share in np.linspace(0, 1, 7):
            d = joints[i] + share * (joints[i + 1] - joints[i])
            high = (top(d) - bot(d)) / 2 + (max(fold_height("dorsal_1", d), fold_height("dorsal_2", d)) if d > JOINTS[2] else 0.0)
            low.append((point + turn @ (share * way))[1] - float(np.hypot(turn[1, 0] * half_width(d), turn[1, 1] * high)))
        point = point + turn @ way
    return min(low)


def animations():
    clips = {}

    # At rest on the ground: a lasting, gentle bend that hardly stirs, while the gill pouches pump.
    idle = animkit.Clip(3.2, 40)

    def rest(s, phase):
        return LENGTH * 0.056 * np.clip((s - 0.08) / 0.50, 0, 1) * np.sin(2 * np.pi * 0.95 * (s - 0.18) + 0.14 * animkit.sine(phase, 1, 110 * s))
    follow(idle, rest)
    breathe(idle, 4, 0.060)
    clips["idle"] = idle

    # Cruising, 0.7 lengths a second, just above the ground: the wave runs down the whole body, the head hardly swings.
    swim = follow(animkit.Clip(0.5, 20), wave(0.012, 0.085, 0.72))
    swim.hold("root", "position", (0, 0.05, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second. The first dorsal fin is laid down; the second is one piece with the tail fin.
    dart = follow(animkit.Clip(0.1667, 16), wave(0.018, 0.108, 0.82))
    dart.hold("root", "position", (0, 0.05, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.45, 1))
    clips["dart"] = dart

    # Out of the water, on its side: it writhes, winding its rear round so that the curves lie on the ground.
    flop = animkit.Clip(1.2, 48)
    curve = wave(0.036, 0.092, 0.90, cycles=2, bend=1.0)

    def twist(i, phase):
        return (0, -8, -9, -10, -10, -9, -7)[i] * (1 + 0.25 * animkit.sine(phase, 1, 40 * i))
    turns = turns_along(curve, twist)
    for name, turn in turns.items():
        flop.rotate(name, turn)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.010 - lowest(turns, phase) - AXIS, 0))
    breathe(flop, 3, 0.06)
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
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 0.5, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish)))
