"""Wolf-eel (Anarrhichthys ocellatus): model of both sexes, three textures and animations.

    python tools/species/wolf_eel.py            writes the five asset files
    python tools/species/wolf_eel.py --layout   writes textures that show the layout instead

An adult of 150 cm total length at real size: 16 units to the block, so 24 units from the lower jaw to the tip of
the tail. Lengths below are `d`, units behind that tip; heights are `y` above the entity's origin, with the belly at
0.2. No photograph shows a whole one flat from the side, so the proportions are estimated from several of living
fish: head 11 % of the length, body 8 % high behind it, tapering evenly to a pointed tail; dorsal fin from the
nape and anal fin from 31 % on, both running into the tail fin. It is a wolffish, no eel: broad pectoral fins and
gill covers, but no pelvic fins.

Old males have a swollen forehead, cheeks and lips. The front of the body, as far as the first joint, is therefore
built twice, from the same rings of points: `body_male` and the bones on it replace the female's. Both lie in the
same place on the texture, as each sex has a texture of its own. The young have the shape of the female.
"""
import argparse
from types import SimpleNamespace

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "wolf_eel"
WIDTH, HEIGHT = 512, 512
DENSITY = 44        # texels per unit on trunk and fins: a texel is about 1.4 mm of fish
HEAD_DENSITY = 48
EYE_DENSITY = 84
LENGTH = 24.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

COLUMNS = ("top", "bot", "w")
# Outline without the fins: height of back and belly, half width.
TRUNK = [
    (4.20, 2.200, 0.200, 0.740), (5.80, 2.180, 0.200, 0.725), (7.40, 2.120, 0.200, 0.685), (9.00, 2.040, 0.220, 0.625),
    (10.60, 1.950, 0.260, 0.555), (12.20, 1.840, 0.310, 0.475), (13.80, 1.720, 0.370, 0.395), (15.40, 1.600, 0.430, 0.318),
    (17.00, 1.480, 0.500, 0.248), (18.60, 1.360, 0.570, 0.184), (20.30, 1.230, 0.650, 0.124), (21.80, 1.120, 0.725, 0.076),
    (23.00, 1.010, 0.810, 0.034), (23.35, 0.930, 0.900, 0.006), (24.00, 0.915, 0.915, 0.000)]
OUTLINE = Profile(COLUMNS, [(1.90, 2.150, 0.205, 0.740), (2.60, 2.190, 0.200, 0.750), (3.40, 2.205, 0.200, 0.745), *TRUNK])
MALE_OUTLINE = Profile(COLUMNS, [(1.90, 2.740, 0.080, 1.060), (2.60, 2.660, 0.080, 1.000), (3.00, 2.560, 0.100, 0.930), (3.60, 2.360, 0.155, 0.820), *TRUNK])
# The chain that bends: where each bone hands over to the next.
CHAIN = ("body", "trunk", "rear", "rear_2", "tail", "tail_2", "caudal_fin")
JOINTS = (4.20, 7.40, 10.60, 13.80, 17.00, 20.30)
NECK = 3.2          # the head turns about this point
SECOND_STRIP = 4    # the bone with which the second strip of skin on the texture begins

# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back.
FRONT_SHAPE = np.array([(0.38, 0.026), (0.74, 0.140), (0.96, 0.330), (1.00, 0.560), (0.93, 0.770), (0.72, 0.920), (0.38, 0.990)])
REAR_SHAPE = np.array([(0.34, 0.045), (0.66, 0.160), (0.91, 0.330), (1.00, 0.510), (0.90, 0.690), (0.64, 0.850), (0.32, 0.960)])
POINTS = 9      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 6         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate
MOUTH, GILL = 4, 6      # rings at the corner of the mouth and at the edge of the gill cover
STEP = np.array([0, 0.02, 0.05, 0.075, 0.085, 0.08, 0.055, 0.02, 0])    # how far the gill cover stands out from the shoulder

# The head, ring by ring: d, half width and height of every point. Ring 0 is no cross-section but the profile of the
# snout on the plane of symmetry. On rings 0 to 3 the upper jaw has a crease (4), a thick rolled lip (5) and the lip's
# lower edge (6), behind which lies the palate. The lower jaw is a trough: middle of its floor, upper edge of
# the lip, its roll, the crease under it, side of the chin, middle of the chin.
FEMALE = SimpleNamespace(
    outline=OUTLINE,
    head=[
        [(0.33, 0, 1.52), (0.21, 0, 1.38), (0.15, 0, 1.24), (0.13, 0, 1.12), (0.15, 0, 1.04), (0.10, 0, 0.97), (0.12, 0, 0.86), (0.20, 0, 0.83), (0.30, 0, 0.82)],
        [(0.47, 0, 1.68), (0.42, 0.16, 1.62), (0.35, 0.27, 1.46), (0.28, 0.32, 1.24), (0.27, 0.33, 1.07), (0.20, 0.355, 0.97), (0.23, 0.335, 0.84), (0.30, 0.17, 0.79), (0.34, 0, 0.78)],
        [(0.78, 0, 1.90), (0.75, 0.21, 1.84), (0.70, 0.39, 1.64), (0.62, 0.48, 1.32), (0.58, 0.49, 1.04), (0.51, 0.52, 0.92), (0.52, 0.50, 0.78), (0.56, 0.22, 0.74), (0.58, 0, 0.73)],
        [(1.12, 0, 2.04), (1.10, 0.24, 1.98), (1.05, 0.46, 1.77), (1.00, 0.59, 1.36), (0.96, 0.62, 0.98), (0.87, 0.64, 0.84), (0.88, 0.615, 0.70), (0.88, 0.30, 0.68), (0.88, 0, 0.67)],
        [(1.46, 0, 2.12), (1.45, 0.27, 2.06), (1.42, 0.52, 1.84), (1.38, 0.69, 1.42), (1.34, 0.73, 0.98), (1.26, 0.715, 0.68), (1.22, 0.62, 0.46), (1.12, 0.35, 0.30), (1.04, 0, 0.28)],
        [(1.86, 0, 2.165), (1.85, 0.29, 2.11), (1.83, 0.56, 1.88), (1.80, 0.76, 1.46), (1.78, 0.81, 1.00), (1.70, 0.765, 0.62), (1.58, 0.60, 0.36), (1.44, 0.32, 0.235), (1.36, 0, 0.225)],
        [(2.60, 0, 2.19), (2.60, 0.30, 2.14), (2.62, 0.60, 1.91), (2.72, 0.79, 1.50), (2.78, 0.83, 1.02), (2.64, 0.77, 0.62), (2.36, 0.59, 0.33), (2.08, 0.30, 0.215), (1.96, 0, 0.205)],
    ],
    jaw=[
        [(0.20, 0, 0.79), (0.07, 0, 0.865), (0.03, 0, 0.79), (0.05, 0, 0.69), (0.10, 0, 0.57), (0.22, 0, 0.46)],
        [(0.28, 0, 0.77), (0.14, 0.315, 0.85), (0.11, 0.34, 0.77), (0.13, 0.32, 0.65), (0.20, 0.25, 0.50), (0.30, 0, 0.37)],
        [(0.50, 0, 0.72), (0.39, 0.475, 0.80), (0.38, 0.505, 0.71), (0.41, 0.48, 0.58), (0.48, 0.37, 0.37), (0.56, 0, 0.27)],
        [(0.80, 0, 0.62), (0.71, 0.605, 0.725), (0.70, 0.63, 0.62), (0.74, 0.61, 0.47), (0.80, 0.45, 0.28), (0.88, 0, 0.225)],
        [(1.15, 0, 0.45), (1.32, 0.63, 0.62), (1.32, 0.655, 0.53), (1.34, 0.655, 0.40), (1.34, 0.51, 0.25), (1.30, 0, 0.215)],
    ],
    teeth=[("body", (0.14, 0.09, 0.93), (0.01, 0.10, 0.765), 0.044), ("body", (0.18, 0.24, 0.92), (0.055, 0.25, 0.775), 0.040),
           ("jaw", (0.09, 0.165, 0.80), (0.055, 0.175, 0.950), 0.040)],
    shoulder=3.30, eye=SimpleNamespace(d=1.10, y=1.575, radius=0.165), corner=(1.22, 0.60), pectoral=np.array([0.70, 0.72, z(2.98)]))

MALE = SimpleNamespace(
    outline=MALE_OUTLINE,
    head=[
        [(0.42, 0, 1.96), (0.28, 0, 1.75), (0.22, 0, 1.54), (0.20, 0, 1.34), (0.21, 0, 1.20), (0.13, 0, 1.08), (0.15, 0, 0.90), (0.26, 0, 0.86), (0.36, 0, 0.84)],
        [(0.60, 0, 2.21), (0.50, 0.20, 2.13), (0.38, 0.36, 1.90), (0.32, 0.43, 1.55), (0.33, 0.46, 1.24), (0.25, 0.51, 1.09), (0.28, 0.49, 0.88), (0.34, 0.25, 0.81), (0.40, 0, 0.80)],
        [(0.94, 0, 2.51), (0.88, 0.28, 2.44), (0.78, 0.51, 2.18), (0.70, 0.66, 1.70), (0.67, 0.72, 1.20), (0.58, 0.77, 1.00), (0.60, 0.75, 0.80), (0.62, 0.35, 0.74), (0.64, 0, 0.73)],
        [(1.32, 0, 2.70), (1.28, 0.33, 2.63), (1.20, 0.61, 2.34), (1.12, 0.85, 1.78), (1.06, 0.92, 1.14), (0.97, 0.955, 0.90), (0.99, 0.91, 0.70), (0.97, 0.45, 0.66), (0.97, 0, 0.65)],
        [(1.74, 0, 2.77), (1.72, 0.36, 2.70), (1.66, 0.68, 2.40), (1.58, 0.98, 1.82), (1.52, 1.08, 1.12), (1.42, 1.07, 0.70), (1.36, 0.92, 0.40), (1.24, 0.52, 0.17), (1.16, 0, 0.14)],
        [(2.20, 0, 2.74), (2.19, 0.36, 2.67), (2.15, 0.71, 2.38), (2.10, 1.05, 1.82), (2.06, 1.17, 1.12), (1.96, 1.11, 0.62), (1.80, 0.88, 0.28), (1.62, 0.47, 0.12), (1.52, 0, 0.10)],
        [(2.90, 0, 2.60), (2.90, 0.35, 2.53), (2.92, 0.70, 2.27), (3.00, 0.98, 1.74), (3.06, 1.05, 1.10), (2.92, 0.99, 0.60), (2.62, 0.78, 0.28), (2.32, 0.42, 0.115), (2.20, 0, 0.10)],
    ],
    jaw=[
        [(0.22, 0, 0.81), (0.09, 0, 0.91), (0.04, 0, 0.80), (0.06, 0, 0.65), (0.08, 0, 0.48), (0.22, 0, 0.31)],
        [(0.30, 0, 0.79), (0.16, 0.47, 0.89), (0.12, 0.51, 0.79), (0.14, 0.49, 0.62), (0.20, 0.40, 0.40), (0.32, 0, 0.21)],
        [(0.55, 0, 0.74), (0.44, 0.72, 0.83), (0.41, 0.77, 0.72), (0.45, 0.74, 0.54), (0.54, 0.58, 0.28), (0.64, 0, 0.14)],
        [(0.90, 0, 0.62), (0.80, 0.88, 0.74), (0.77, 0.945, 0.62), (0.82, 0.92, 0.44), (0.90, 0.69, 0.21), (1.00, 0, 0.11)],
        [(1.30, 0, 0.42), (1.50, 0.95, 0.63), (1.50, 0.99, 0.53), (1.52, 0.98, 0.36), (1.50, 0.76, 0.17), (1.46, 0, 0.10)],
    ],
    teeth=[("body", (0.17, 0.12, 0.98), (0.01, 0.13, 0.765), 0.058), ("body", (0.21, 0.32, 0.97), (0.065, 0.335, 0.775), 0.054),
           ("jaw", (0.11, 0.220, 0.82), (0.070, 0.230, 1.02), 0.052)],
    shoulder=3.60, eye=SimpleNamespace(d=1.36, y=1.970, radius=0.175), corner=(1.42, 0.62), pectoral=np.array([0.88, 0.72, z(3.26)]))

# Height of the long fins above the back and below the belly. Towards the tail both run together into its point.
FOLD = {"dorsal": ([2.75, 2.95, 3.40, 4.40, 6.00, 14.0, 18.0, 21.0, 23.0, 23.6, 24.0], [0.10, 0.30, 0.43, 0.50, 0.52, 0.50, 0.44, 0.35, 0.235, 0.135, 0.012]),
        "anal": ([7.40, 7.70, 8.30, 10.0, 16.0, 20.0, 23.0, 23.6, 24.0], [0.08, 0.20, 0.29, 0.345, 0.345, 0.300, 0.215, 0.130, 0.012])}
FOLD_ROOM = {"dorsal": 0.56, "anal": 0.38}      # height of their strips on the texture, above the foot
FOLD_ROOT = 0.12    # how deep they stand in the body
# Bones of the long fins: name, parent, front end. The last of both make up the tail fin.
DORSAL_BONES = [("dorsal_fin_1", "body", 2.75), ("dorsal_fin_2", "trunk", JOINTS[0]), ("dorsal_fin_3", "rear", JOINTS[1]),
                ("dorsal_fin_4", "rear_2", JOINTS[2]), ("dorsal_fin_5", "tail", JOINTS[3]), ("dorsal_fin_6", "tail_2", JOINTS[4]), ("dorsal_fin_7", "caudal_fin", JOINTS[5])]
ANAL_BONES = [("anal_fin", "rear", JOINTS[1]), ("anal_fin_2", "rear_2", JOINTS[2]), ("anal_fin_3", "tail", JOINTS[3]), ("anal_fin_4", "tail_2", JOINTS[4]),
              ("anal_fin_5", "caudal_fin", JOINTS[5])]
FOLD_CUT = JOINTS[3]    # where their second strip on the texture begins

# Where each part lies on the texture: its top left corner.
LAYOUT = {"head": (2, 2), "trunk": (2, 197), "tail": (2, 325), "dorsal_1": (2, 402), "dorsal_2": (2, 433), "anal_1": (2, 465), "anal_2": (2, 489),
          "jaw": (262, 2), "pectoral": (372, 2), "eye": (262, 92), "mouth": (306, 92), "gills": (316, 92), "tooth": (326, 92)}
PATCH = 6
JAW_PIVOT = np.array([0.0, 0.62, z(1.25)])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def top(d, outline=OUTLINE):
    return outline("top", d)


def bot(d, outline=OUTLINE):
    return outline("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds, outline=OUTLINE, points=POINTS):
    """Half ring of the trunk. Each point may sit at its own length, which lets a ring sweep. A ring of fewer
    points lays some of them together, whose faces then vanish."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    share = np.interp(ds[0], [4.2, 17.0], [0.0, 1.0])
    shape = [(0.0, 0.0), *(FRONT_SHAPE * (1 - share) + REAR_SHAPE * share), (0.0, 1.0)]
    ring = np.array([(fx * outline("w", d), outline("top", d) - fy * (outline("top", d) - outline("bot", d)), z(d)) for d, (fx, fy) in zip(ds, shape)])
    if points < POINTS:
        out = (0.06 * outline("w", ds[0]), 0, 0)
        ring[1] = ring[2] = (ring[1] + ring[2]) / 2 + out
        ring[7] = ring[6] = (ring[7] + ring[6]) / 2 + out
    return ring


def body_rings(sex):
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in sex.head]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.008 * (STEP > 0)], axis=1)
    s = sex.shoulder
    return [*head, shoulder, section([s, s, s + 0.02, s + 0.06, s + 0.08, s + 0.04, s - 0.08, s - 0.20, s - 0.26], sex.outline), section(JOINTS[0])]


def trunk_rings():
    """The rings behind the first joint in two strips, and the first and last ring of each bone."""
    strips, stretches = ([], []), {}
    ends = (0, *JOINTS, None)
    for i, name in enumerate(CHAIN[1:], 1):
        strip = strips[i >= SECOND_STRIP]
        stations = [ends[i], (ends[i] + ends[i + 1]) / 2, ends[i + 1]] if ends[i + 1] else [ends[i], 21.8, 23.0, 23.35]
        if strip:
            stations = stations[1:]
        first = max(len(strip) - 1, 0)
        strip += [section(d, points=POINTS if d < 16.9 else 7) for d in stations]
        stretches[name] = (first, len(strip) - 1)
    return strips, stretches


def front_of(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length. The front of the
    texture gets the width it has on the animal, and its rows keep the order of ring 1, so that nothing folds."""
    one, zero = loft.flat[1], loft.flat[0]
    anchor = one[loft.anchor][1]
    for k in range(len(one)):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        zero[k] = one[k][0] - np.hypot(dx, dz) * loft.density, anchor + 0.82 * (one[k][1] - anchor)


def placed(loft, corner, skip=0):
    low = np.min([flat[skip:].min(axis=0) for flat in loft.flat], axis=0)
    loft.flat = [flat + np.array(corner) - low for flat in loft.flat]
    return loft


def patch(name):
    x, y = LAYOUT[name]
    return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]


def sleeve(mesh, ring, flat, joint):
    """Fills the gap that opens on the outside of a bend. It lies inside the part before the joint and moves with
    the hind part. It runs forward on a circle round the joint, and shows the skin behind the joint once more."""
    reach = 0.03 + 0.42 * float(half_width(joint))
    centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
    inner = (ring - centre) * (0.88, 0.96, 1) + centre - (0, 0, reach)
    for k in range(POINTS - 1):
        uvs = [flat[k] + (reach * DENSITY, 0), flat[k], flat[k + 1], flat[k + 1] + (reach * DENSITY, 0)]
        for side in (1, -1):
            mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])], uvs, inside=centre, island="skin", mirrored=True)


def eye_points(sex, loft):
    """A function that gives points of the right eye: place, place on the texture, attributes. And where the eye looks."""
    eye = sex.eye
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 2), (4, 2), (4, 3), (2, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, eye.y, z(eye.d)])
    spot[0] = centre[0] + 0.012 - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    normal = unit(normal * (1.0, 0.55, 1.0))    # the eye looks more to the side than the slope it sits on
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    size = int(np.ceil(FEMALE.eye.radius * EYE_RIM * 2 * EYE_DENSITY)) + 2
    corner = np.array(LAYOUT["eye"]) + size / 2

    def point(radius, angle, height):
        """`radius` as a share of the eye's."""
        way = np.array([np.cos(angle), np.sin(angle)])
        return (spot + eye.radius * radius * (way[0] * back + way[1] * up) + height * normal,
                corner + EYE_DENSITY * FEMALE.eye.radius * radius * way * (1, -1), tuple(radius * way))
    return point, normal


EYE_RIM = 1.22  # the dome reaches this far beyond the eye itself


def build_front(sex, meshes, parts):
    """Head and shoulders of one sex: all that hangs on `body` and its children. Returns the lofts of skin and jaw."""
    body, jaw = meshes["body"], meshes["jaw"]
    loft = Loft(body_rings(sex), HEAD_DENSITY, anchor=WIDEST)
    front_of(loft)
    placed(loft, LAYOUT["head"])
    for i, k, side, points, flat, attrs in loft.quads():
        middle = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        inside = (0, middle, float(np.mean([p[2] for p in points])) + (0.3 if i == 0 else 0))
        if i < MOUTH and k >= LIP:
            body.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL:
            body.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            body.add(points, flat, inside=inside, island="head", attrs=attrs, mirrored=side < 0)

    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in sex.jaw], HEAD_DENSITY, anchor=1)
    front_of(chin)
    placed(chin, LAYOUT["jaw"], skip=1)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[1][2] + ring[5][2]) / 2 for ring in sex.jaw[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.2 if i == 0 else 0))
            jaw.add(points, flat, inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Teeth: blunt pegs with three sides.
    tooth = np.array(LAYOUT["tooth"], float)
    for bone, foot, tip, thick in sex.teeth:
        foot, tip = (np.array([x, y, z(d)]) for d, x, y in (foot, tip))
        way = unit(tip - foot)
        across = unit(np.cross(way, [0, 0, 1.0]))
        other = np.cross(way, across)
        low, high = ([at + size * (np.cos(a) * across + np.sin(a) * other) for a in np.radians([90, 210, 330])] for at, size in ((foot, thick), (tip, 0.42 * thick)))
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            for a, b in ((0, 1), (1, 2), (2, 0)):
                meshes[bone].add([p * flip for p in (low[a], low[b], high[b], high[a])], [tooth + uv for uv in ((1, 9), (5, 9), (5, 1), (1, 1))], inside=(foot + tip) / 2 * flip, island="tooth")
            meshes[bone].add([p * flip for p in high], [tooth + uv for uv in ((1, 1), (5, 1), (3, 3))], outward=way * flip, island="tooth")

    # Eyes: an eight-sided dome high on the head.
    point, normal = eye_points(sex, loft)
    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [point(EYE_RIM, a, -0.035) for a in angles]
    inner = [point(0.74, a, 0.060) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    for side in ("right", "left"):
        add_pectoral(meshes[f"pectoral_{side}"], parts["pectoral"], sex.pectoral, side == "left")
    add_fold(meshes["dorsal_fin_1"], "dorsal", [2.75, 3.05, 3.5, JOINTS[0]], sex.outline)
    return loft, chin


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, 0.85, 0))
    parent = "root"
    for name, d in zip(CHAIN, (NECK, *JOINTS)):
        model.bone(name, parent, (0, float((top(d) + bot(d)) / 2), z(d)))
        parent = name
    model.bone("jaw", "body", JAW_PIVOT)
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", FEMALE.pectoral * (sign, 1, 1))
    for bones, edge in ((DORSAL_BONES, top), (ANAL_BONES, bot)):
        for name, parent, d in bones:
            model.bone(name, parent, (0, float(edge(d)), z(d)))

    parts = {"pectoral": pectoral_fin()}
    fronts = ("body", "jaw", "pectoral_left", "pectoral_right", "dorsal_fin_1")
    skin, chin = build_front(FEMALE, {name: model.mesh(name) for name in fronts}, parts)
    model.male.update({name: Mesh() for name in fronts})
    build_front(MALE, model.male, parts)

    # The trunk, which both sexes share.
    strips, stretches = trunk_rings()
    lofts = [placed(Loft(rings, DENSITY, anchor=WIDEST), LAYOUT[name]) for rings, name in zip(strips, ("trunk", "tail"))]
    for i, name in enumerate(CHAIN[1:], 1):
        loft, (first, last) = lofts[i >= SECOND_STRIP], stretches[name]
        for a, _, side, points, flat, attrs in loft.quads(range(first, last)):
            inside = (0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[a:a + 2]])), float(np.mean([p[2] for p in points])))
            model.mesh(name).add(points, flat, inside=inside, island="skin", attrs=attrs, mirrored=side < 0)
        sleeve(model.mesh(name), loft.rings[first], loft.flat[first], JOINTS[i - 1])

    for kind, bones in (("dorsal", DORSAL_BONES[1:]), ("anal", ANAL_BONES)):
        for (name, parent, start), end in zip(bones, [*(d for _, _, d in bones[1:]), LENGTH]):
            add_fold(model.mesh(name), kind, [start, 8.2, end] if name == "anal_fin" else [start, 23.0, 23.6, end] if parent == "caudal_fin" else [start, end])

    # From afar.
    every = Loft([*skin.rings, *lofts[0].rings, *lofts[1].rings], DENSITY, anchor=WIDEST)
    every.flat = [*skin.flat, *lofts[0].flat, *lofts[1].flat]
    at = {"body": (0, len(skin.rings) - 1)}
    for i, name in enumerate(CHAIN[1:], 1):
        offset = len(skin.rings) + (len(lofts[0].rings) if i >= SECOND_STRIP else 0)
        at[name] = tuple(offset + ring for ring in stretches[name])
    point, _ = eye_points(FEMALE, skin)
    model.add_far(every, np.zeros(2), at, mouth=MOUTH, lip=LIP, eye=[point(1.05, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])],
                  without=("jaw",), tolerance=0.0052)
    # The heavy lower jaw makes the profile of the head, so it stays, as a wedge of a few faces.
    for i, j in ((0, 2), (2, 4)):
        for k, m in ((1, 3), (3, 5)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                model.far["jaw"].add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] for a, b in corners],
                                     outward=(side * 0.6, -0.6, -0.5), island="jaw", mirrored=True)
    for side in ("right", "left"):
        model.far[f"pectoral_{side}"] = Mesh()
        add_pectoral(model.far[f"pectoral_{side}"], parts["pectoral"], FEMALE.pectoral, side == "left", columns=(0, 6, 12, 18), borrowed=True)
    for meshes in (model.male, model.far):
        for mesh in meshes.values():
            split_well(mesh.faces)
    split_well(model.faces())
    return model, parts


def fold_height(kind, d):
    return float(np.interp(d, *FOLD[kind]))


def fold_pixel(kind, strip, d, h):
    x, y = LAYOUT[f"{kind}_{strip}"]
    first = FOLD_CUT if strip == 2 else FOLD[kind][0][0]
    return x + (d - first) * DENSITY, y + (FOLD_ROOM[kind] - h) * DENSITY


def add_fold(mesh, kind, places, outline=OUTLINE):
    """A piece of a long fin: a sheet on the midline, whose foot follows the back or the belly."""
    sign = 1 if kind == "dorsal" else -1
    strip = 2 if places[0] >= FOLD_CUT else 1
    root = lambda d: min(FOLD_ROOT, float(top(d, outline) - bot(d, outline)) / 2)
    for a, b in zip(places, places[1:]):
        if b in JOINTS:
            b += 0.05   # overlaps the next piece a little, or the smallest nod would show a slit
        quad = [(a, -root(a)), (b, -root(b)), (b, fold_height(kind, b) + 0.015), (a, fold_height(kind, a) + 0.015)]
        # The sheet must hold the whole curve of the edge.
        bulge = max(fold_height(kind, d) + 0.015 - np.interp(d, [a, b], [quad[3][1], quad[2][1]]) for d in np.linspace(a, b, 20))
        quad[2:] = [(d, min(h + bulge, FOLD_ROOM[kind])) for d, h in quad[2:]]
        mesh.add([(0, float((top if sign > 0 else bot)(d, outline)) + sign * h, z(d)) for d, h in quad], [fold_pixel(kind, strip, d, h) for d, h in quad],
                 outward=(-1, 0, 0), island=kind, attrs=quad)


def pectoral_fin():
    """The big fan spread out flat, p along the fin and q across it; `add_pectoral` tells how it stands on the fish."""
    share = np.linspace(0, 1, 19)
    turn = np.radians(np.interp(share, [0, 1], [62, -66]))
    length = np.interp(share, [0.0, 0.12, 0.30, 0.50, 0.70, 0.86, 1.0], [1.02, 1.28, 1.46, 1.50, 1.42, 1.22, 0.92])
    rays = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.30, -0.30, 19), turn, length)]
    return Fin(rays, [0, 3, 6, 9, 12, 15, 18], embed=0.14, pad=0.03)


PECTORAL_BASE = unit([0.14, 1.0, 0.20])
PECTORAL_ALONG = unit([0.62, -0.10, 0.78])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.05, 0.80, 0.50]), PECTORAL_ALONG))
GROUND = 0.12


def add_pectoral(mesh, fin, origin, left, columns=None, borrowed=False):
    """It stands out from the body like a fan, and rays that would reach below the ground are laid flat on it."""
    flip = np.array([-1.0 if left else 1.0, 1, 1])

    def place(ray, pq):
        base = fin.rays[ray, 0]
        root = origin + base[1] * PECTORAL_BASE
        way = np.asarray(pq) - base
        inward = np.dot(way, fin.rays[ray, 1] - base) < 0
        angle = np.arctan2(*(fin.rays[ray, 1] - base)[::-1])
        direction = np.cos(angle) * PECTORAL_ALONG + np.sin(angle) * PECTORAL_ACROSS
        lowest = (GROUND - root[1]) / np.linalg.norm(fin.outer[ray] - base)
        if direction[1] < lowest:
            direction = unit(direction * (1, 0, 1)) * np.sqrt(1 - lowest ** 2) + np.array([0, lowest, 0])
        return root + direction * np.linalg.norm(way) * (-1 if inward else 1)

    columns = columns or fin.columns
    for a, b in zip(columns, columns[1:]):
        corners = [(a, fin.inner[a]), (b, fin.inner[b]), (b, fin.outer[b]), (a, fin.outer[a])]
        mesh.add([place(ray, pq) * flip for ray, pq in corners], [fin.pixel(pq, DENSITY, LAYOUT["pectoral"]) for _, pq in corners],
                 outward=np.array([0.6, 0.8, -0.2]) * flip, island="pectoral", attrs=[tuple(pq) for _, pq in corners], mirrored=left or borrowed)


def split_well(faces):
    """A quad is drawn as two triangles along the diagonal from its first corner. Where that diagonal leaves the
    quad on the texture, foreign texels show, so such a quad starts at its next corner instead."""
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    for face in faces:
        if len(face.uvs) == 4:
            a, b, c, d = face.uvs
            if turn(a, b, c) * turn(a, c, d) < 0 < turn(b, c, d) * turn(b, d, a):
                face.points = face.points[1:] + face.points[:1]
                face.uvs = face.uvs[1:] + face.uvs[:1]
                if face.attrs is not None:
                    face.attrs = list(face.attrs[1:]) + list(face.attrs[:1])


# ---------------------------------------------------------------------------------------------
# Textures. Places on the skin are (d, v): `v` is the way round the body from the middle of the back, in units.

def girth(ring):
    return float(np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))))


GIRTH = tuple(np.array([(d, girth(section(d))) for d in np.linspace(JOINTS[0], 23.0, 30)]).T)


def cells(a, b, seed, loose=0.72):
    """Irregular cells about one unit wide: distance to the nearest centre, how much nearer it is than the next one, a random number for each cell."""
    ia, ib = np.floor(a), np.floor(b)
    first, second, name = np.full(a.shape, 9.0), np.full(a.shape, 9.0), np.zeros(a.shape)
    for da in (-1, 0, 1):
        for db in (-1, 0, 1):
            ca, cb = ia + da, ib + db
            away = np.hypot(a - ca - 0.5 - loose * (paintkit.cell_random(ca, cb, seed) - 0.5), b - cb - 0.5 - loose * (paintkit.cell_random(ca, cb, seed + 1) - 0.5))
            nearer = away < first
            second = np.where(nearer, first, np.minimum(second, away))
            name = np.where(nearer, paintkit.cell_random(ca, cb, seed + 2), name)
            first = np.where(nearer, away, first)
    return first, second - first, name


def eyespots():
    """Dark round spots of the adults: d, share of the girth, radius. A close row along the back, a looser one under it, a
    few on the flank; further back they are larger and stand in no order."""
    rng = np.random.default_rng(12)
    spots = [(1.62, 0.12, 0.060), (1.95, 0.17, 0.075), (2.35, 0.11, 0.070)]
    for share, gap, size, start, end in ((0.150, 0.54, 0.105, 3.55, 22.4), (0.300, 0.74, 0.092, 3.85, 19.5), (0.45, 1.10, 0.080, 4.9, 16.5), (0.62, 1.6, 0.062, 6.6, 14.5)):
        d = start
        while d < end:
            grow = np.interp(d, [4, 11, 15, 18, 22.4], [1.0, 1.40, 1.15, 0.85, 0.50])
            spots.append((d, share + rng.uniform(-0.03, 0.03), size * grow * rng.uniform(0.80, 1.15)))
            d += gap * np.interp(d, [4, 11, 21], [1.0, 1.0, 0.85]) * rng.uniform(0.82, 1.2)
    return spots


def spotted(d, v, spots=None):
    """Strength of the dark eyespots and of the pale rims round them."""
    dark, pale = np.zeros(d.shape), np.zeros(d.shape)
    for at, share, size in spots or eyespots():
        near = np.abs(d - at) < 0.5
        if near.any():
            away = np.hypot((d - at) * 0.88, v - share * np.interp(at, *GIRTH))
            dark = np.maximum(dark, near * step(size + 0.012, size - 0.012, away))
            pale = np.maximum(pale, near * step(size + 0.060, size + 0.030, away))
    return dark, pale * (1 - dark)


def adult_skin(d, v, t, look):
    """Fine net and eyespots on a plain ground. `look` holds the colours of the sex."""
    colour = ramp(t, [0.0, 0.14, 0.35, 0.60, 0.82, 1.0], look.ground)
    colour = colour * (1 + 0.14 * (noise(d * 1.3, v * 2.0, 1) - 0.5))[..., None]
    # Dark crumbs, a texel or two wide and thicker in some places than in others; between them pale threads.
    dense = 0.10 * (noise(d * 2.6, v * 3.0, 6) - 0.5)
    crumb = 0.55 * noise(d * 15 + 1.5 * noise(d * 5, v * 5, 5), v * 16, 2) + 0.45 * noise(0.8 * d * 23 + 0.6 * v * 23, 0.8 * v * 23 - 0.6 * d * 23, 3)
    colour = mix(colour, look.dark, look.net * step(0.53, 0.60, crumb + dense) * (0.40 + 0.60 * step(1.02, 0.72, t)))
    thread = np.minimum(np.abs(noise(d * 6.5 + 2 * v, v * 5.0, 7) - 0.5), np.abs(noise(d * 4.6 - 2 * v, v * 7.0, 8) - 0.5))
    colour = mix(colour, look.pale, look.thread * step(0.050, 0.020, thread) * step(0.60, 0.50, crumb))
    dark, pale = spotted(d, v)
    colour = mix(colour, look.pale, 0.62 * pale)
    colour = mix(colour, look.spot, 0.92 * dark)
    return mix(colour, look.rear, look.rear_share * step(15.0, 23.0, d) * (1 - dark))


def young_skin(d, v, t, head):
    """Bright orange under a net of brown red spots, close and round on the head. Behind it they are larger, and further
    back they stretch and run together lengthwise, until the rear is dark with orange threads."""
    ground = ramp(d, [0.0, 3.0, 7.0, 13.0, 20.0], [(255, 126, 26), (255, 136, 30), (250, 132, 42), (218, 100, 48), (184, 76, 42)])
    ground = mix(ground, (255, 172, 84), 0.45 * step(0.72, 1.0, t))
    near, edge, name = cells(d * 5.4, v * 5.6, 11)
    small = step(0.54, 0.44, near) * step(0.05, 0.14, edge) * (name > 0.06)
    # the cells grow longer towards the tail
    along = np.interp(d, *STRETCH) + 0.30 * noise(d * 1.6, v * 3, 8)
    wide, wide_edge, wide_name = cells(along, v * 3.5 + 0.35 * noise(d * 1.1, v * 2, 10), 21, 0.95)
    thin = np.interp(d, [4, 9, 14], [0.15, 0.14, 0.13])
    joined = 0.85 * step(6.0, 12.0, d) * step(0.30, 0.62, noise(d * 1.3, v * 4, 12))    # the thread fades where two spots run together
    large = np.maximum(joined, step(thin * 0.45, thin, wide_edge)) * step(1.0, 0.86, wide)
    cover = np.where(head, small, large) * step(1.04, np.interp(d, [2, 8, 14], [0.74, 0.86, 0.98]), t)
    blot = ramp(d, [0.0, 2.6, 6.0, 12.0, 20.0], [(158, 54, 20), (142, 48, 22), (118, 44, 26), (98, 38, 32), (80, 32, 32)])
    blot = blot * (0.90 + 0.22 * wide_name)[..., None]
    # the middle of a spot is lighter than its edge
    core = np.where(head, 0, step(0.40, 0.18, wide)) * step(16, 10, d)
    return mix(ground, mix(blot, (166, 76, 40), 0.42 * core), 0.90 * cover)


STRETCH = (np.linspace(2, 24, 200), np.cumsum(np.interp(np.linspace(2, 24, 200), [3, 6, 9, 14], [2.5, 1.9, 1.5, 1.05])) * 22 / 199)


def paint_skin(attrs, look, head=None):
    """`head` gives, on the front of the body, the places by which its pattern goes: they run on round the snout."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    a, v = head if head else (d, t * np.interp(d, *GIRTH))
    colour = young_skin(a, v, t, (ring <= GILL + 0.5) if head else np.zeros(d.shape, bool)) if look.young else adult_skin(a, v, t, look)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = colour * (1 + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 4) - 0.5))[..., None]
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour = colour * np.interp(t, [0.0, 0.08, 0.22, 0.40, 0.60, 0.78, 0.92, 1.0], [0.84, 0.94, 1.03, 1.06, 1.02, 0.95, 0.96, 1.0])[..., None]
    # the skin sinks in along the foot of the fins
    return colour * (1 - 0.22 * step(0.035, 0.0, t) * (d > 2.7) - 0.18 * step(0.97, 1.0, t) * (d > 7.4))[..., None]


def line(d, y, points, half, soft=0.018):
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_head(attrs, look):
    """The skin of the body, and over it thick lips, folds, the socket of the eye, pores and the edge of the gill cover."""
    sex = look.sex
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    rings = body_rings(sex)
    round_ = np.interp(ring, np.arange(len(rings)), [0.82 * girth(rings[1]), *(girth(r) for r in rings[1:])])
    # Along the body the texture is as long as the fish; before the first ring it runs on across the front of the snout.
    behind = ring > 1.5
    along = d[behind][-1] + LENGTH / 2 + (np.mgrid[0:HEIGHT, 0:WIDTH][1] - np.argwhere(behind)[-1][1]) / HEAD_DENSITY
    colour = paint_skin(attrs, look, (along, t * round_))
    d = d + LENGTH / 2
    side, eye, (cd, cy) = step(0.08, 0.14, t), sex.eye, sex.corner
    shape = 0.55 if look.young else 1.0         # the young are smooth
    male = sex is MALE
    colour = mix(colour, look.face, look.face_share * step(cy + 1.0, cy + 0.1, y) * step(cd + 0.9, cd - 0.1, d))
    # the swollen cheek is paler and set off by a soft fold
    size = 1.15 if male else 0.85
    cheek = np.hypot((d - cd - 0.62) / (0.62 * size), (y - 1.10) / (0.62 * size))
    colour = mix(colour, look.pale, 0.20 * shape * np.clip(1 - cheek, 0, 1) * side)
    colour = colour * (1 - 0.15 * shape * step(0.12, 0.0, np.abs(cheek - 1.0)) * side)[..., None]
    folds = [([(cd - 0.06, cy + 0.16), (cd + 0.05, cy - 0.02), (cd + 0.06, cy - 0.20)], 0.018, 0.60),            # behind the corner of the mouth
             ([(cd - 0.50, cy + 0.42), (cd - 0.18, cy + 0.36), (cd + 0.12, cy + 0.12)], 0.010, 0.26),            # above the lip
             ([(cd + 0.12, cy - 0.22), (cd + 0.48, cy - 0.32), (cd + 0.95, cy - 0.20)], 0.012, 0.22),            # under the cheek
             ([(eye.d + 0.20, eye.y - 0.10), (eye.d + 0.48, eye.y - 0.06), (eye.d + 0.82, eye.y - 0.22)], 0.010, 0.18)]
    if male:    # the hump of the forehead and wrinkles in front of the eye
        folds += [([(0.52, 1.86), (0.82, 1.74), (1.10, 1.70), (1.44, 1.70)], 0.014, 0.24), ([(1.04, 2.36), (1.40, 2.30), (1.80, 2.32), (2.30, 2.22)], 0.014, 0.18),
                  ([(0.46, 1.42), (0.70, 1.36), (0.98, 1.20)], 0.012, 0.22), ([(1.72, 0.46), (2.14, 0.40), (2.60, 0.62)], 0.014, 0.22)]
    for points, half, strength in folds:
        colour = colour * (1 - strength * shape * line(d, y, points, half, 0.03) * side)[..., None]
    # pores under the eye and one pair above it, and the nostril
    for at in ((-0.42, -0.24), (-0.22, -0.33), (0.02, -0.36), (0.26, -0.30), (0.42, -0.12)):
        away = np.hypot(d - eye.d - at[0], y - eye.y - at[1])
        colour = mix(colour, look.spot, 0.55 * shape * (away < 0.024) * side)
    colour = mix(colour, look.spot, 0.80 * (np.hypot(d - eye.d + 0.46, y - eye.y - (0.0 if male else 0.02)) < 0.030) * side)
    # the eye lies in a dusky hollow
    socket = np.hypot(d - eye.d, y - eye.y) / eye.radius
    colour = mix(colour, look.socket, look.socket_share * step(1.62, 1.18, socket) * side)
    # the upper lip: a thick pale roll under a dark crease
    upper = step(MOUTH + 0.3, MOUTH - 0.4, ring)
    lip = upper * (k > 4.35) * (k < 6.3)
    colour = mix(colour, look.lip, look.lip_share * lip)
    colour = colour * (1 - 0.34 * upper * step(0.32, 0.10, np.abs(k - 4.12)) * step(0.2, 1.1, ring))[..., None]
    colour = colour * (1 - 0.40 * upper * step(5.62, 5.95, k))[..., None]
    # the edge of the gill cover, and the shadow behind it
    colour = mix(colour, look.pale, 0.34 * step(GILL - 0.14, GILL - 0.04, ring) * (ring <= GILL) * (k > 1.4) * (k < 6.8))
    return colour * (1 - 0.40 * step(GILL + 1.55, GILL + 1.05, ring) * (ring > GILL + 0.5) * (k > 1.0) * (k < 7.0))[..., None]


def paint_jaw(attrs, look):
    """The lower lip as pale as the upper one, a crease under it, then the chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    v = 2.2 + (k - 1) * 0.28
    if look.young:
        colour = young_skin(d, v, np.full(d.shape, 0.80), np.ones(d.shape, bool))
    else:
        colour = adult_skin(d, v, np.full(d.shape, 0.86), look.plain)
    colour = mix(colour, look.face, 0.8 * look.face_share)
    colour = mix(colour, look.lip, 0.7 * look.lip_share * (k < 2.75))
    colour = colour * (1 - 0.30 * step(1.85, 1.05, k))[..., None]     # the lip turns inwards
    colour = colour * (1 - 0.34 * step(0.30, 0.08, np.abs(k - 3.0)) * step(0.2, 1.0, ring))[..., None]
    if not look.young:
        wrinkle = np.cos(2 * np.pi * (k * 2.2 + 0.7 * noise(d * 3, k * 2, 22)))
        colour = colour * (1 - 0.13 * step(0.5, 0.95, wrinkle) * (k > 3.2))[..., None]
    return mix(colour, look.socket, 0.60 * step(1.20, 1.05, k))


def paint_eye(attrs, look):
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.8], look.iris)
    colour = np.where((radius < 0.60)[..., None], look.ring, colour)
    colour = np.where((radius < 0.48)[..., None], (14, 18, 30), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.10)[..., None], (226, 234, 242), colour)
    return mix(colour, look.socket, step(0.84, 0.94, radius)), radius <= 1.16


def paint_fold(attrs, look, kind):
    """The long fins: slanting rays in a thin skin, spots of the body running up into the dorsal fin, a light edge."""
    d, h = attrs[..., 0], attrs[..., 1]
    high = np.interp(d, *FOLD[kind])
    share = np.clip(h / high, 0, 1)
    foot = d - 0.62 * np.maximum(h, 0)      # where the ray through this point starts
    colour = mix(np.broadcast_to(np.array(look.fin[0], float), (*d.shape, 3)), look.fin[1], share)
    colour = colour * (1 + 0.14 * (noise(foot * 4, h * 9, 31) - 0.5))[..., None]
    if look.young:
        # the dark of the spots reaches up along the rays; near the front a black blotch
        flame = step(0.46, 0.68, noise(foot * 1.9, h * 1.6 + 5, 32) + 0.12 * (share - 0.5))
        colour = mix(colour, (214, 92, 34), 0.75 * flame * step(1.0, 0.6, share))
        if kind == "dorsal":
            colour = mix(colour, (34, 18, 22), 0.9 * step(1.05, 0.90, np.hypot((d - 3.75) / 0.34, (h - 0.22) / 0.17)))
    elif kind == "dorsal":
        rng = np.random.default_rng(5)
        at = 3.3
        while at < 22.5:
            size = np.interp(at, [3, 10, 22], [0.085, 0.115, 0.055]) * rng.uniform(0.8, 1.15)
            middle = np.interp(at, *FOLD[kind]) * rng.uniform(0.36, 0.52)
            away = np.hypot((d - at) * 0.8, h - middle)
            colour = mix(colour, look.pale, 0.50 * step(size + 0.055, size + 0.03, away))
            colour = mix(colour, look.spot, 0.90 * step(size + 0.012, size - 0.012, away))
            at += rng.uniform(0.62, 1.15)
    ray = np.abs((foot * 7.0) % 1 - 0.5) < 0.17
    colour = np.where(ray[..., None], colour * 0.80, colour)
    colour = colour * (1 - 0.22 * step(0.10, 0.0, h))[..., None]
    colour = mix(colour, look.edge, look.edge_share * step(0.075, 0.045, high - h) * (h > 0.05))
    nick = 0.018 * (np.abs((foot * 7.0) % 1 - 0.5) > 0.36)     # the skin between two rays ends a little lower
    return colour, h <= high - nick


def paint_pectoral(attrs, look, fin):
    m = paintkit.FinMap(attrs[..., 0], attrs[..., 1], fin.rays)
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], look.fan)
    colour = colour * (1 + 0.16 * (noise(m.position * 14, m.along * 6, 34) - 0.5))[..., None]
    if look.young:
        colour = mix(colour, (120, 44, 22), 0.6 * step(0.55, 0.66, noise(m.position * 13, m.along * 7, 35)) * step(0.05, 0.3, m.along))
    colour = np.where(((m.ray < 0.022) & (m.along > 0.10))[..., None], colour * 0.72, colour)
    colour = colour * (1 - 0.24 * step(0.16, 0.0, m.along))[..., None]
    colour = mix(colour, look.edge, 0.8 * look.edge_share * step(0.93, 0.97, m.along))
    return colour, m.inside & (m.along <= 1 - 0.06 * np.sin(np.pi * m.across))


FEMALE_LOOK = SimpleNamespace(
    sex=FEMALE, young=False,
    ground=[(112, 102, 86), (128, 116, 98), (146, 133, 113), (156, 143, 123), (164, 152, 134), (172, 161, 145)],
    dark=(78, 70, 60), pale=(196, 184, 158), spot=(34, 32, 36), rear=(98, 90, 78), net=0.52, thread=0.50, rear_share=0.45,
    face=(150, 138, 126), face_share=0.40, lip=(160, 146, 132), lip_share=0.45, socket=(70, 64, 60), socket_share=0.55,
    iris=[(96, 106, 124), (72, 82, 102), (56, 64, 84)], ring=(112, 116, 118),
    fin=((112, 102, 88), (84, 78, 72)), fan=[(140, 128, 110), (126, 116, 100), (108, 100, 90), (86, 80, 76)], edge=(164, 154, 136), edge_share=0.55)
MALE_LOOK = SimpleNamespace(
    sex=MALE, young=False,
    ground=[(150, 158, 174), (166, 174, 190), (184, 191, 205), (196, 202, 214), (206, 211, 221), (214, 218, 226)],
    dark=(94, 102, 122), pale=(230, 234, 238), spot=(36, 40, 54), rear=(128, 138, 158), net=0.55, thread=0.45, rear_share=0.45,
    face=(208, 208, 212), face_share=0.42, lip=(222, 218, 218), lip_share=0.55, socket=(84, 92, 110), socket_share=0.55,
    iris=[(98, 110, 134), (72, 84, 110), (54, 64, 90)], ring=(120, 122, 124),
    fin=((150, 159, 176), (108, 118, 140)), fan=[(190, 197, 210), (172, 180, 196), (146, 156, 176), (112, 122, 146)], edge=(202, 208, 218), edge_share=0.55)
YOUNG_LOOK = SimpleNamespace(
    sex=FEMALE, young=True, pale=(255, 172, 84), spot=(70, 28, 20),
    face=(255, 128, 40), face_share=0.30, lip=(255, 140, 62), lip_share=0.45, socket=(150, 58, 22), socket_share=0.35,
    iris=[(232, 206, 112), (226, 190, 92), (190, 150, 70)], ring=(246, 236, 180),
    fin=((116, 44, 28), (62, 26, 30)), fan=[(236, 118, 34), (206, 94, 32), (158, 66, 30), (104, 42, 28)], edge=(255, 128, 34), edge_share=0.95)
for sexed in (FEMALE_LOOK, MALE_LOOK):      # the chin has no spots, and finer crumbs
    sexed.plain = SimpleNamespace(**{**vars(sexed), "spot": sexed.dark, "rear_share": 0})


def paint(model, parts, look):
    faces = [face for name, bone in model.bones.items() for face in (model.male.get(name, bone.mesh) if look.sex is MALE else bone.mesh).faces]
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("head", paint_head), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs, look)[mask]
        alpha |= mask
    for name, plain in (("mouth", (112, 62, 68)), ("gills", tuple(0.45 * c for c in look.fan[0]))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    x, y = LAYOUT["tooth"]
    colour[y:y + 10, x:x + 6], alpha[y:y + 10, x:x + 6] = ramp(np.linspace(0, 1, 10), [0, 0.6, 1], [(255, 250, 232), (250, 240, 214), (226, 204, 178)])[:, None], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for island, painter in (("eye", paint_eye), ("dorsal", lambda a, l: paint_fold(a, l, "dorsal")), ("anal", lambda a, l: paint_fold(a, l, "anal")),
                            ("pectoral", lambda a, l: paint_pectoral(a, l, parts["pectoral"]))):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        painted, cut = painter(attrs, look)
        colour[mask], alpha[mask] = painted[mask], cut[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The whole body is one wave, so they are made from the curve it follows: `curve(share, phase)` is how
# far the middle line lies to the animal's right, in units, at a share of the length.

NODES = np.array([0.0, *JOINTS, LENGTH])


def headings(curve, phase):
    """Where each bone points, in degrees; positive turns the hind end to the left."""
    x = np.array([curve(d / LENGTH, phase) for d in NODES])
    return -np.degrees(np.arcsin(np.clip(np.diff(x) / np.diff(NODES), -0.95, 0.95)))


def bends(curve, phase):
    way = headings(curve, phase)
    return np.diff(way, prepend=0.0)


def follow(clip, curve, pitch=lambda i, phase: 0.0, twist=lambda i, phase: 0.0):
    """Bends the chain of bones along a curve."""
    for i, name in enumerate(CHAIN):
        clip.rotate(name, lambda phase, i=i: (pitch(i, phase), bends(curve, phase)[i], twist(i, phase)))
    return clip


def wave(head, tail, length, cycles=1, bend=1.5):
    """A travelling wave whose height grows from `head` to `tail`; all in shares of the length of the fish."""
    return lambda s, phase: LENGTH * (head + (tail - head) * s ** bend) * np.sin(2 * np.pi * (cycles * phase - s / length))


def fold(clip, bones, outline, share):
    """Lowers a long fin to a share of its height. Its foot follows the slope of the back, so each part is also
    turned a little, which keeps the foot on the body and the parts together."""
    for (name, _, front), back in zip(bones, [*(d for _, _, d in bones[1:]), 23.0]):
        slope = float((outline(back) - outline(front)) / (back - front))
        clip.hold(name, "scale", (1, share, 1))
        clip.hold(name, "rotation", (np.degrees(np.arctan(slope) - np.arctan(slope * share)), 0, 0))


def lowest(turns, phase):
    """How far a fish lying on its side reaches below the middle of its neck: the root rises by that, so that it
    writhes on the ground and not in it. `turns` gives the rotation of each bone at a phase."""
    point, turn, low = np.zeros(3), np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]), []
    pivots = np.array([(0, (top(d) + bot(d)) / 2, d) for d in (NECK, *JOINTS, LENGTH)])
    ways = np.diff(pivots, axis=0)
    for i, name in enumerate(CHAIN):
        rx, ry, rz = np.radians(turns[name](phase)) * (-1, -1, 1)
        rot_x = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        rot_y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        rot_z = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
        turn = turn @ rot_z @ rot_y @ rot_x
        if i == 0:
            low += [(turn @ (0, 0, d - NECK))[1] - float(np.hypot(turn[1, 0] * w, turn[1, 1] * 0.9)) for d, w in ((0.2, 0.40), (1.2, 0.72), (2.2, 0.90))]
        for share in (0.0, 0.5, 1.0):
            d = float(np.interp(share, [0, 1], [[NECK, *JOINTS][i], [*JOINTS, LENGTH][i]]))
            half = np.array([half_width(d), (top(d) - bot(d)) / 2 + 0.25])
            low.append((point + turn @ (share * ways[i]))[1] - float(np.hypot(turn[1, 0] * half[0], turn[1, 1] * half[1])))
        point = point + turn @ ways[i]
    return min(low)


def animations():
    clips = {}

    # Lying on its belly in a lasting S, the tail down on the ground too. It breathes slowly.
    idle = animkit.Clip(6.0, 48)

    def rest(s, phase):
        return LENGTH * 0.043 * np.clip((s - 0.10) / 0.35, 0, 1) ** 1.2 * np.sin(2 * np.pi * 1.10 * (s - 0.10) + 0.10 * animkit.sine(phase, 1, 100 * s))
    follow(idle, rest, pitch=lambda i, phase: (0.3 * animkit.sine(phase, 2, 40), 0, -0.5, -0.8, -0.5, -0.3, -0.6)[i])
    idle.hold("root", "position", (0, -0.13, 0))
    idle.rotate("jaw", lambda phase: (2.6 - 2.6 * np.cos(2 * np.pi * 2 * phase), 0, 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (3 + 4 * animkit.sine(phase, 1, l)), 0))
    fold(idle, DORSAL_BONES, top, 0.72)
    fold(idle, ANAL_BONES, bot, 0.35)   # laid down between the fish and the ground
    clips["idle"] = idle

    # Cruising, a third of a length a second: more than one wave on the body, two beats in three seconds.
    swim = follow(animkit.Clip(1.5, 32), wave(0.008, 0.070, 0.78))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (12 + 8 * animkit.sine(phase, 1, l)), s * (3 + 6 * animkit.sine(phase, 1, l + 90))))
    swim.hold("root", "position", (0, 0.13, 0))     # the anal fin clears the ground
    clips["swim"] = swim

    # Fleeing: two and a half beats a second, the long fins lowered, the pectorals folded back.
    dart = follow(animkit.Clip(0.4, 24), wave(0.012, 0.092, 0.86))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 28, 0))
        dart.hold(f"pectoral_{side}", "scale", (0.45, 0.75, 1))
    fold(dart, DORSAL_BONES, top, 0.50)
    fold(dart, ANAL_BONES, bot, 0.60)
    clips["dart"] = dart

    # Out of the water, on its side: it writhes, winding its rear round so that the curves lie on the ground.
    flop = animkit.Clip(1.8, 64)
    curve = wave(0.030, 0.080, 0.90, cycles=2, bend=1.0)
    twist = lambda i, phase: (0, -9, -10, -10, -9, -8, -6)[i] * (1 + 0.25 * animkit.sine(phase, 1, 40 * i))
    turns = {name: (lambda phase, i=i: (0.0, bends(curve, phase)[i], twist(i, phase))) for i, name in enumerate(CHAIN)}
    follow(flop, curve, twist=twist)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.20 - lowest(turns, phase) - 0.85, 0))
    flop.rotate("jaw", lambda phase: (8 + 7 * animkit.sine(phase, 2, 40), 0, 0))
    flop.hold("pectoral_left", "scale", (0.35, 0.6, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 12 + 10 * animkit.sine(phase, 2), 0))
    fold(flop, DORSAL_BONES, top, 0.60)
    fold(flop, ANAL_BONES, bot, 0.60)
    clips["flop"] = flop
    # Held open to crack an urchin or a crab.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (28, 0, 0))
    clips["gape"] = gape

    return clips


def layout_picture(faces):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(faces):
    for island in sorted({face.island for face in faces}):
        uvs = np.concatenate([face.uvs for face in faces if face.island == island])
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{island} leaves the texture: {uvs.min(axis=0)} {uvs.max(axis=0)}"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    strips = [[f for f in faces if f.island == "skin" and not f.mirrored and (np.mean([a[2] for a in f.attrs]) > z(FOLD_CUT)) == rear] for rear in (False, True)]
    assert sum(paintkit.coverage(strip, WIDTH, HEIGHT) for strip in strips).max() <= 1, "the two strips of the trunk overlap"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    his_faces = [face for name, bone in fish.bones.items() for face in fish.male.get(name, bone.mesh).faces]
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar, male {len(his_faces)}")
    if args.layout:
        for owner, some in (("female", fish.faces()), ("male", his_faces)):
            for island in sorted({face.island for face in some}):
                corners = np.concatenate([face.uvs for face in some if face.island == island])
                print(owner, island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish.faces())
        check_layout(his_faces)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 1.5, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for file, look, some in ((NAME, FEMALE_LOOK, fish.faces()), (f"{NAME}_male", MALE_LOOK, his_faces), (f"{NAME}_young", YOUNG_LOOK, fish.faces())):
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(some) if args.layout else paint(fish, fin_parts, look)))
