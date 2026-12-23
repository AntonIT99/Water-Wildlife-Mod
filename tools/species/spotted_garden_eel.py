"""Spotted garden eel (Heteroconger hassi): model, texture and animations.

    python tools/species/spotted_garden_eel.py            writes the three asset files
    python tools/species/spotted_garden_eel.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the snout to the tip of the
tail. Lengths below are `d`, units behind the snout; heights are `y` above the entity's origin, with the belly at 0.2.
The body is 1/38 to 1/55 of the length deep (Fishes of the Andaman Sea, National Museum of Nature and Science, Tokyo);
the model takes the stout end of that. The anus lies at 40 % of the length, as the anal fin starts below vertebra 59-66
of 163-177 (FishBase). Head and spots are measured on photographs, in depths of the body: eye at 0.7, black spots at
2.8 around the gill opening and at 8.4 between it and the anus, where the third one lies.
It lives in colonies and shows little more than its front, so the front has most of the faces and joints.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Loft, Mesh, Model, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "spotted_garden_eel"
WIDTH, HEIGHT = 512, 128
DENSITY = 160       # texels per unit on the trunk: a texel is about 0.4 mm of fish, a dot three texels
REAR_DENSITY = 150
HEAD_DENSITY = 210
EYE_DENSITY = 270
HEM_DENSITY = 100
FAR_DENSITY = 30    # of the strip seen from afar, on which the dots have run together
LENGTH = 5.6
DEPTH = 0.146
AXIS = 0.2 + DEPTH / 2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# The bones follow each other from head to tail, with the joints close together where the eel bends over its burrow.
# The joint before the rear lies just under the sand.
BONES = ("body", "neck", "trunk", "trunk_2", "trunk_3", "trunk_4", "rear", "rear_2", "tail", "caudal_fin")
JOINTS = tuple(LENGTH * share for share in (0.09, 0.14, 0.19, 0.25, 0.33, 0.47, 0.605, 0.735, 0.865))
SAND = BONES.index("rear")      # this bone and those behind it stay in the burrow

# The head, ring by ring, in depths of the body: d behind the snout, half width x, height y above the axis. The blunt
# snout ends in the lower jaw, which juts out a little.
HEAD = [
    [(0.140, 0.000, 0.265), (0.130, 0.155, 0.230), (0.050, 0.245, 0.040), (0.000, 0.230, -0.175), (0.030, 0.140, -0.330), (0.050, 0.000, -0.370)],
    # front and rear edge of the eye
    [(0.420, 0.000, 0.400), (0.420, 0.210, 0.345), (0.420, 0.350, 0.110), (0.420, 0.340, -0.175), (0.420, 0.210, -0.400), (0.420, 0.000, -0.475)],
    [(1.020, 0.000, 0.485), (1.020, 0.265, 0.410), (1.020, 0.425, 0.145), (1.020, 0.435, -0.175), (1.020, 0.275, -0.410), (1.020, 0.000, -0.500)],
    # the throat swells a little in front of the gill opening
    [(2.200, 0.000, 0.500), (2.200, 0.285, 0.405), (2.200, 0.470, 0.155), (2.200, 0.475, -0.165), (2.200, 0.300, -0.430), (2.200, 0.000, -0.540)],
]
# Radius of the trunk, in depths: it keeps its girth up to the last third and ends in a hard point, which digs.
TRUNK = [(JOINTS[0], 0.500), (JOINTS[5], 0.500), (JOINTS[6], 0.490), (JOINTS[7], 0.450), (JOINTS[8], 0.365), (5.30, 0.250), (5.60, 0.0)]
POINTS = 6          # of a half ring
ANCHOR = 2


def radius(d):
    return DEPTH * np.interp(d, *np.array(TRUNK).T)


def section(d):
    """Half ring of the trunk: half of a decagon, a little flatter from side to side than a circle."""
    angles = np.radians(np.arange(POINTS) * 180 / (POINTS - 1))
    ring = np.stack([0.98 * radius(d) * np.sin(angles), AXIS + radius(d) * np.cos(angles), np.full(POINTS, z(d))], axis=1)
    ring[[0, -1], 0] = 0
    return ring


def rings():
    head = [np.array([(x * DEPTH, AXIS + y * DEPTH, z(d * DEPTH)) for d, x, y in ring]) for ring in HEAD]
    tip = np.stack([np.zeros(POINTS), AXIS + np.linspace(0.010, -0.010, POINTS), np.full(POINTS, z(LENGTH))], axis=1)
    return [*head, *(section(d) for d in JOINTS), section(5.30), tip]


FIRST = [len(HEAD) + i for i in range(len(JOINTS))]     # the ring at each joint
EYE = dict(d=0.715 * DEPTH, y=AXIS + 0.075 * DEPTH, radius=0.235 * DEPTH)
EYE_RIM = 1.12      # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"head": (2, 2), "trunk": (116, 2), "eye": (466, 2), "rear": (2, 58), "far": (2, 116), "dorsal_1": (180, 101), "dorsal_2": (180, 108),
          "anal": (180, 115), "pectoral": (466, 30)}
PARTS = {"head": (0, FIRST[0], HEAD_DENSITY), "trunk": (FIRST[0], FIRST[5], DENSITY), "rear": (FIRST[5], len(HEAD) + len(JOINTS) + 1, REAR_DENSITY)}


class SplitLoft(Loft):
    """A skin that lies on the texture in three pieces. The rings between two of them have a place in each."""

    def __init__(self):
        super().__init__(rings(), 1.0, anchor=ANCHOR)
        self.pieces, self.sizes = {}, {}
        for name, (first, last, density) in PARTS.items():
            flat = np.stack(self.flat[first:last + 1]) * density
            low = flat.reshape(-1, 2).min(axis=0)
            self.pieces[name] = dict(enumerate(flat - low + LAYOUT[name], start=first))
            self.sizes[name] = np.ptp(flat.reshape(-1, 2), axis=0)

    def piece(self, segment):
        return next(name for name, (first, last, _) in PARTS.items() if first <= segment < last)


def far_loft():
    loft = Loft(rings(), FAR_DENSITY, anchor=ANCHOR)
    low = loft.bounds()[0]
    return loft, np.array(LAYOUT["far"]) - low


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# The low fins on the midline are strips along the outline, cut at the joints: island, stretches, side, height.
HEM = {"dorsal": dict(at=(0.46, *JOINTS, 5.30, 5.57), way=1, height=0.024), "anal": dict(at=(2.30, *JOINTS[5:], 5.30, 5.57), way=-1, height=0.019)}
HEM_SPLIT = JOINTS[5]
HEM_LAP = 0.018     # each piece reaches this far over the joints at its ends, so that the edge stays whole when they bend


def hem_island(name, d):
    return name if name == "anal" else "dorsal_1" if d < HEM_SPLIT else "dorsal_2"


def bone_at(d):
    return BONES[sum(d >= joint - 1e-9 for joint in JOINTS)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    # The head turns about its rear end: then the eel sinks straight into its burrow while two clips blend.
    trunk = [model.bone("body", "root", (0, AXIS, z(JOINTS[0])))]
    for name, parent, joint in zip(BONES[1:], BONES, JOINTS):
        trunk.append(model.bone(name, parent, (0, AXIS, z(joint))))
    body = trunk[0]

    loft = SplitLoft()
    left = np.array([-1, 1, 1])
    for i, k, side, points, _, attrs in loft.quads():
        name = loft.piece(i)
        flat = loft.pieces[name]
        axis = (0.0, AXIS, float(np.mean([p[2] for p in points])))
        trunk[sum(i >= first for first in FIRST)].add(points, [flat[a][b] for a, b in ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1))], inside=axis,
                                                      island=name, attrs=attrs, mirrored=side < 0)
    # The blunt end of the snout.
    tip, flat = loft.rings[0], loft.pieces["head"][0] + (0.6, 0)
    for k in range(POINTS - 1):
        corners = [(tip[k], k), (tip[k + 1], k + 1), (tip[k + 1] * left, k + 1), (tip[k] * left, k)]
        body.add([p for p, _ in corners], [flat[j] for _, j in corners], outward=(0, 0, -1), island="head", mirrored=True)

    # A sleeve inside each joint, moving with the hind part, fills the gap that opens when the joint bends. It shows
    # the skin just behind the joint.
    for index, joint, mesh in zip(FIRST, JOINTS, trunk[1:]):
        name = loft.piece(index)
        ring, flat = loft.rings[index], loft.pieces[name][index]
        centre = np.array([0, AXIS, ring[0, 2]])
        reach = 0.008 + 0.40 * radius(joint)
        front = (ring - centre) * (0.86, 0.86, 1) + centre - (0, 0, reach)
        behind = np.array([reach * PARTS[name][2], 0])
        for k in range(POINTS - 1):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[k], ring[k], ring[k + 1], front[k + 1])],
                         [flat[k] + behind, flat[k], flat[k + 1], flat[k + 1] + behind], inside=centre, island=name, mirrored=True)

    # Eyes: large low domes that stand out from the narrow head.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((1, 2), (2, 2), (2, 3), (1, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(reach, angle, height):
        offset = reach * np.cos(angle) * back + reach * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * reach * np.array([np.cos(angle), -np.sin(angle)]), (reach * np.cos(angle), reach * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.006) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.74, a, 0.0085) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (3, 4, 7, 0), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins on the midline, hardly raised.
    for name, hem in HEM.items():
        at, way = hem["at"], hem["way"]
        for a, b in zip(at, at[1:]):
            island = hem_island(name, a)
            px, py = LAYOUT[island]
            start = HEM_SPLIT if island == "dorsal_2" else at[0]
            points, uvs, attrs = [], [], []
            for d, h in ((a - HEM_LAP, -0.006), (b + HEM_LAP, -0.006), (b + HEM_LAP, hem["height"]), (a - HEM_LAP, hem["height"])):
                points.append((0.0, AXIS + way * (outline(d, way) + h), z(d)))
                uvs.append((px + (d - start + HEM_LAP) * HEM_DENSITY, py + (hem["height"] - h) * HEM_DENSITY))
                attrs.append((d, h / hem["height"]))
            model.mesh(bone_at(a)).add(points, uvs, outward=(-1, 0, 0), island=island, attrs=attrs)

    # Minute pectoral fins at the gill opening.
    px, py = LAYOUT["pectoral"]
    root = np.array([0.455 * DEPTH, AXIS - 0.13 * DEPTH, z(2.95 * DEPTH)])
    along, across = unit([0.42, -0.10, 0.90]) * 0.040, np.array([0.0, 0.011, 0.002])
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        body.add([p * flip for p in (root - across, root + across, root + along + across * 0.5, root + along - across * 1.2)],
                 [(px + u, py + v) for u, v in ((0, 5), (0, 0), (8, 0), (8, 5))], outward=(side, 0, 0), island="pectoral", mirrored=side < 0)

    # From afar the skin comes from a strip of its own: dots smaller than a pixel would only flicker.
    simple, corner = far_loft()
    eye = [eye_point(EYE["radius"] * 1.10, a, 0.006)[:2] for a in np.radians([45, 135, 225, 315])]
    ends = [0, *FIRST, len(simple.rings) - 1]
    model.add_far(simple, corner, {name: (a, b) for name, a, b in zip(BONES, ends, ends[1:])}, mouth=0, lip=ANCHOR, eye=eye, tolerance=FAR_TOLERANCE)
    return model, simple, corner


def outline(d, way):
    """Distance of back or belly from the axis, as straight between the rings as the skin is."""
    at = [ring[0, 2] + LENGTH / 2 for ring in rings()[1:]]
    return np.interp(d, at, [way * (ring[0 if way > 0 else -1, 1] - AXIS) for ring in rings()[1:]])


FAR_TOLERANCE = 0.0030

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

GROUND, DOT, BLACK = (243, 236, 219), (82, 63, 50), (24, 19, 19)
# The big spots: d, share of the girth from back to belly, half length, half height (share of the girth).
SPOTS = [(2.80 * DEPTH, 0.475, 0.046, 0.185), (8.40 * DEPTH, 0.50, 0.056, 0.190), (0.40 * LENGTH, 0.60, 0.058, 0.230)]
HALF_GIRTH = np.pi * DEPTH / 2

# How far apart the dots lie, in units: finer on the head.
_D = np.linspace(-0.2, LENGTH + 0.2, 4000)
_SPACING = np.interp(_D, [0.0, 0.10, 0.30, 0.55, 5.0, 5.6], [0.0155, 0.0195, 0.0245, 0.0285, 0.0285, 0.0230])
_CELLS = np.concatenate([[0.0], np.cumsum(np.diff(_D) / _SPACING[1:])])


def dots(d, t):
    """Strength 0..1 of the dots: one in each cell of a skewed grid, shifted at random."""
    u, spacing = np.interp(d, _D, _CELLS), np.interp(d, _D, _SPACING)
    v = (t - 0.5) * HALF_GIRTH / spacing / 0.95
    # The rows wander, or they would look woven.
    u, v = u + 1.1 * (noise(d * 9, t * 5, 6) - 0.5), v + 1.5 * (noise(d * 11, t * 3, 7) - 0.5)
    row, best = np.floor(v), np.zeros(np.shape(d))
    for j in (-1, 0, 1):
        r = row + j
        shift = 0.5 * (r % 2)
        column = np.floor(u - shift)
        for i in (-1, 0, 1):
            c = column + i
            cu = c + shift + 0.5 + 0.52 * (paintkit.cell_random(c, r, 1) - 0.5)
            cv = r + 0.5 + 0.46 * (paintkit.cell_random(c, r, 2) - 0.5)
            size = 0.300 + 0.12 * (paintkit.cell_random(c, r, 3) - 0.5)
            stretch = 1.0 + 0.35 * paintkit.cell_random(c, r, 4)    # some are drawn out along the body
            best = np.maximum(best, step(size + 0.14, size - 0.12, np.hypot((u - cu) / stretch, (v - cv) * 0.95)))
    return best


def big_spots(d, t):
    """Strength 0..1 of the three black spots, with the ragged edge that dots running into them give."""
    best = np.zeros(np.shape(d))
    for n, (at, share, length, height) in enumerate(SPOTS):
        angle = np.arctan2((t - share) / height, (d - at) / length)
        ragged = 1 + 0.16 * (noise(angle * 2.2 + 10, np.full(np.shape(d), n * 7.0), 21) - 0.4)
        best = np.maximum(best, step(1.08, 0.90, np.hypot((d - at) / length, (t - share) / height) / ragged))
    return best


def ground(d, t):
    """Cream, a little greyer on the back and white on the belly; the snout is pale grey."""
    colour = ramp(t, [0.0, 0.25, 0.7, 1.0], [(224, 214, 194), GROUND, (246, 240, 226), (252, 249, 240)])
    colour = mix(colour, (236, 220, 180), 0.35 * step(0.45, 0.8, noise(d * 5, t * 3, 5)) * step(0.85, 0.6, t))
    return mix(colour, (212, 205, 200), 0.75 * step(0.105, 0.035, d))


# Shades that make up for a part of the difference in light between the upper and the lower faces.
def easing(t):
    return np.interp(t, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], [0.95, 0.97, 1.03, 1.04, 1.03, 1.02])[..., None]


def crowding(d, t):
    """How dark the dots are: they fade on the belly, the throat and the lips."""
    return (1 - 0.55 * step(0.84, 1.0, t)) * step(0.015, 0.085, d) * (1 - 0.6 * step(0.80, 0.95, t) * step(0.42, 0.30, d))


def paint_trunk(attrs):
    d, t = attrs[..., 2] + LENGTH / 2, attrs[..., 5]
    colour = mix(ground(d, t), DOT, dots(d, t) * crowding(d, t))
    colour = mix(colour, BLACK, big_spots(d, t))
    # The hard tip of the tail is bare and pinkish.
    colour = mix(colour, (226, 200, 182), 0.8 * step(5.40, 5.56, d))
    return np.minimum(253, colour * easing(t))


GAPE = [(0.000, -0.115), (0.16, -0.165), (0.38, -0.280), (0.52, -0.365)]    # d, y in depths of the body


def paint_head(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = paint_trunk(attrs)
    a, b = d / DEPTH, (y - AXIS) / DEPTH
    # Thick pale lips around the mouth, whose corners hang under the eye.
    away, _ = paintkit.polyline_distance(a, b, GAPE)
    colour = mix(colour, (238, 218, 208), 0.85 * step(0.150, 0.095, away) * step(0.68, 0.58, a))
    colour = mix(colour, (174, 146, 138), 0.65 * step(0.030, 0.0, np.abs(away - 0.150)) * step(0.62, 0.50, a) * (a > 0.10))
    colour = mix(colour, (58, 40, 38), 0.95 * step(0.050, 0.022, away) * step(0.63, 0.58, a))
    # Nostril in the upper lip.
    colour = mix(colour, (112, 92, 88), 0.8 * step(0.055, 0.030, np.hypot(a - 0.20, b - 0.075)))
    # The dark socket, broadest behind and above the eye.
    dx, dy = (d - EYE["d"]) / EYE["radius"], (y - EYE["y"]) / EYE["radius"]
    reach = 1.20 + 0.20 * step(-0.2, 0.9, dx) + 0.10 * step(0.2, 0.9, dy)
    colour = mix(colour, (52, 38, 34), 0.92 * step(reach + 0.10, reach - 0.06, np.hypot(dx, dy)))
    # A soft crease in front of the gill opening.
    crease = np.abs(a - (2.24 + 0.5 * (b + 0.05) ** 2))
    return colour * (1 - 0.10 * step(0.09, 0.03, crease) * step(0.45, 0.35, np.abs(b + 0.05)))[..., None]


def paint_eye(attrs):
    """A golden ring, darker under the brow, around a large black pupil."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    away = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.2, 0.45, 0.9], [(250, 206, 70), (244, 190, 44), (214, 150, 28), (150, 100, 24)])
    colour = mix(colour, (252, 226, 130), 0.55 * step(0.72, 0.62, away))
    colour = mix(colour, (44, 32, 28), step(0.86, 1.00, away))
    colour = mix(colour, (12, 11, 14), step(0.61, 0.53, np.hypot(a + 0.05, b - 0.05)))
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.10)[..., None], (232, 238, 240), colour)
    return colour, away <= 1.2


def paint_far(attrs):
    """What is left of the pattern from afar: dots and ground run together, the big spots and the pale lips stay."""
    d, t = attrs[..., 2] + LENGTH / 2, attrs[..., 5]
    colour = mix(ground(d, t), DOT, 0.35 * crowding(d, t))
    colour = mix(colour, DOT, 0.10 * (noise(d * 9, t * 3, 31) - 0.5))
    place = d + 0.0 * t
    strength = np.zeros(np.shape(d))
    for at, share, length, height in SPOTS:
        strength = np.maximum(strength, step(1.45, 0.75, np.hypot((place - at) / length, (t - share) / height)))
    colour = mix(colour, BLACK, strength)
    return np.minimum(253, colour * easing(t))


def paint_hem(name, attrs):
    """A transparent membrane, whitish against the water, with faint specks; it tapers at both ends."""
    d, h = attrs[..., 0], attrs[..., 1]
    first, last = HEM[name]["at"][0], HEM[name]["at"][-1]
    colour = ramp(h, [0.0, 0.5, 1.0], [(226, 219, 203), (236, 231, 218), (244, 241, 232)])
    colour = mix(colour, (192, 181, 163), 0.45 * (noise(d * 45, h * 2.5, 41) > 0.72))
    limit = np.minimum(1.0, np.minimum(step(first - 0.02, first + 0.22, d), step(last + 0.05, last - 0.35, d)))
    return colour, h <= limit


def paint(model, simple, corner):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    strip = Mesh()
    for _, _, side, points, flat, attrs in simple.quads(sides=(1,)):
        strip.add(points, [uv + corner for uv in flat], island="far", attrs=attrs)
    for island, painter, shown in (("head", paint_head, faces), ("trunk", paint_trunk, faces), ("rear", paint_trunk, faces), ("far", paint_far, strip.faces)):
        mask, attrs = paintkit.bake(shown, island, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    px, py = LAYOUT["pectoral"]
    colour[py:py + 5, px:px + 8] = ramp(np.linspace(0, 1, 8), [0.0, 0.5, 1.0], [(70, 60, 56), (128, 118, 110), (170, 162, 152)])[None]
    alpha[py:py + 5, px:px + 8] = True
    alpha[py + 4, px + 6:px + 8] = alpha[py, px + 7] = False
    colour, alpha_wide = paintkit.bleed(colour, alpha, 1)
    alpha_wide[py - 1:py + 6, px - 1:px + 9] = alpha[py - 1:py + 6, px - 1:px + 9]
    alpha = alpha_wide
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for island in ("dorsal_1", "dorsal_2", "anal"):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        fin, cut = paint_hem(island.split("_")[0], attrs)
        colour[mask], alpha[mask] = fin[mask], cut[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The body is a chain: `NODES` are its ends and joints, each bone lies between two of them.

NODES = np.array([0.0, *JOINTS, LENGTH])
LINKS = np.diff(NODES)


def rot_x(a):
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def rot_y(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def rot_z(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def matrix(rotation):
    """Of a bone's keyframe: about Z, Y, X in that order, X and Y negated."""
    x, y, zed = np.radians(rotation) * (-1, -1, 1)
    return rot_z(zed) @ rot_y(y) @ rot_x(x)


def keyframe(turn):
    """The inverse of `matrix`."""
    return -np.degrees(np.arctan2(turn[2, 1], turn[2, 2])), np.degrees(np.arcsin(np.clip(turn[2, 0], -1, 1))), np.degrees(np.arctan2(turn[1, 0], turn[0, 0]))


def between(a, b):
    """The smallest rotation that takes direction a to direction b."""
    axis, cosine = np.cross(a, b), float(np.dot(a, b))
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + cross + cross @ cross / (1 + cosine)


UPRIGHT = rot_x(np.pi / 2)      # turns a level eel so that its head points up and its belly forward


def upright(pitches, leans, depth):
    """Keyframes of an eel in its burrow. Given are, for each bone, how steeply it rises (90 straight up, 0 level and
    forward) and how far it leans to the animal's right, in degrees; what is in the sand stands straight. `depth` is how
    far the last joint above the burrow lies below the surface. The bones are turned from the burrow upwards without
    twisting, and the root is moved so that the burrow stays at x = 0, z = 0."""
    turns = [UPRIGHT] * len(BONES)
    for i in range(SAND - 1, -1, -1):
        p, a = np.radians(pitches[i]), np.radians(leans[i])
        way = np.array([np.sin(a), np.cos(a) * np.sin(p), -np.cos(a) * np.cos(p)])
        turns[i] = between(turns[i + 1] @ (0, 0, -1), way) @ turns[i + 1]
    rotations = {"body": keyframe(turns[0])}
    for i in range(1, len(BONES)):
        rotations[BONES[i]] = keyframe(turns[i - 1].T @ turns[i])
    # from the pivot of the body, the first joint, down to the joint in the sand
    down = sum(turns[i] @ (0, 0, LINKS[i]) for i in range(1, SAND))
    pivot = np.array([0, AXIS, z(JOINTS[0])])
    shift = np.array([0, -depth, 0]) - down - pivot
    return rotations, (-shift[0], shift[1], shift[2])


def place(clip, pose):
    """Adds the keyframes of pose(phase), which returns rotations by bone and the position of the root."""
    for name in BONES:
        clip.rotate(name, lambda phase, n=name: pose(phase)[0][n])
    clip.track("root", "position", lambda phase: pose(phase)[1])
    return clip


def headings(curve, phase):
    """Where each bone points, in degrees; positive turns the hind end to the animal's left."""
    x = np.array([curve(d / LENGTH, phase) for d in NODES])
    return -np.degrees(np.arcsin(np.clip(np.diff(x) / LINKS, -0.95, 0.95)))


def follow(clip, curve, pitch=lambda i, phase: 0.0, height=lambda phase: 0.0):
    """Bends the chain of bones along a curve seen from above: `curve(share, phase)` is how far the middle line lies to
    the animal's right, in units, at a share of the length."""
    for i, name in enumerate(BONES):
        def turn(phase, i=i):
            way = headings(curve, phase)
            return pitch(i, phase), way[i] - (way[i - 1] if i else 0.0), 0.0
        clip.rotate(name, turn)
    clip.track("root", "position", lambda phase: (-curve(NODES[1] / LENGTH, phase), height(phase), 0.0))
    return clip


def wave(head, tail, length, cycles=1, bend=1.3):
    """A travelling wave whose height grows from `head` to `tail`; all in shares of the length of the fish."""
    return lambda s, phase: LENGTH * (head + (tail - head) * s ** bend) * np.sin(2 * np.pi * (cycles * phase - s / length))


#                 body  neck  trunk trunk_2 trunk_3 trunk_4, then what stands in the sand
STANCE = np.array([3.0, 22.0, 43.0, 65.0, 85.0, 99.0, 90.0, 90.0, 90.0, 90.0])
BENT = np.array([-9.0, -13.0, -11.0, -6.0, -3.0, -1.0, 0.0, 0.0, 0.0, 0.0])      # what a peck forward adds
PECKS = ((0.30, 1.0), (0.385, 0.6), (0.79, 0.85))                           # phase and strength


def burrow_pose(phase):
    """The front of the eel stands in the current like a walking stick and sways slowly; now and then it pecks."""
    peck = sum(strength * max(0.0, 1 - abs(phase - at) / 0.045) ** 1.5 for at, strength in PECKS)
    height = np.array([1.0, 0.95, 0.85, 0.7, 0.5, 0.25, 0, 0, 0, 0])
    order = np.arange(len(BONES))
    sway = np.array([5.0 * animkit.sine(phase, 1, 90 - 22 * i) + 1.6 * animkit.sine(phase, 2, 200 - 30 * i) for i in order]) * height
    lean = np.array([7.0 * animkit.sine(phase, 1, 10 - 26 * i) + 2.0 * animkit.sine(phase, 3, 60 - 30 * i) for i in order]) * height
    return upright(STANCE + sway + peck * BENT, lean, depth=0.03)


def hidden_pose(phase):
    """Straight down in the sand, the snout 0.18 below its surface."""
    return upright(np.full(len(BONES), 90.0), np.zeros(len(BONES)), depth=0.18 + NODES[SAND])


def side_height(turns):
    """How far an eel lying on its side reaches below the level of its first joint, bones turned by `turns`."""
    turn, point, low = rot_z(np.pi / 2), np.zeros(3), []
    for i, name in enumerate(BONES):
        turn = turn @ matrix(turns[name])
        ways = [turn @ (0, 0, -LINKS[0])] if i == 0 else [turn @ (0, 0, LINKS[i])]
        low += [point[1], (point + ways[0])[1]]
        if i:
            point = point + ways[0]
    return min(low) - DEPTH / 2


def animations():
    clips = {}

    # Without a burrow, hovering: slack slow waves, the tail hanging a little.
    clips["idle"] = follow(animkit.Clip(3.0, 32), wave(0.008, 0.030, 0.80), pitch=lambda i, phase: (0, 0, -0.3, -0.4, -0.5, -0.5, -0.3, 0, 0.6, 1.0)[i] + 0.5 * animkit.sine(phase, 1, 50 * i),
                          height=lambda phase: 0.02 * animkit.sine(phase, 1, 30))
    # Swimming, 0.6 lengths a second: one and a half beats a second, waves over the whole body.
    clips["swim"] = follow(animkit.Clip(0.6667, 24), wave(0.013, 0.054, 0.70))
    # Fleeing: three and a half beats a second.
    clips["dart"] = follow(animkit.Clip(0.2857, 20), wave(0.017, 0.072, 0.82))

    # Out of the water, on its side: it writhes in bursts.
    flop = animkit.Clip(1.6, 64)
    ripple = wave(0.036, 0.080, 0.85, cycles=4, bend=1.0)
    curve = lambda s, phase: (0.45 + 0.55 * np.sin(np.pi * phase) ** 2) * ripple(s, phase)
    lift = lambda i, phase: (0, 1, -1, 1, 2, 1, -1, -2, -1, 0)[i] * 3.0 + 4.0 * animkit.sine(phase, 2, 55 * i) * (i > 0)

    def turns(phase):
        way = headings(curve, phase)
        return {name: (lift(i, phase), way[i] - (way[i - 1] if i else 0.0), 0.0) for i, name in enumerate(BONES)}
    for name in BONES:
        flop.rotate(name, lambda phase, n=name: turns(phase)[n])
    flop.hold("root", "rotation", (0, 0, 90))
    # The root turns about its own pivot, which lies at the height of the axis.
    flop.track("root", "position", lambda phase: (0, 0.01 - side_height(turns(phase)) - AXIS, 0))
    clips["flop"] = flop

    clips["burrow"] = place(animkit.Clip(6.0, 120), burrow_pose)
    clips["hide"] = place(animkit.Clip(1.0, 2), hidden_pose)
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 4 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 4) + (ys // 4)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model, simple, corner):
    strip = Mesh()
    for _, _, _, points, flat, _ in simple.quads(sides=(1,)):
        strip.add(points, [uv + corner for uv in flat], island="far")
    faces = model.faces() + strip.faces
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, skin, skin_corner = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            spots = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, spots.min(axis=0), spots.max(axis=0))
        print("far", skin.bounds()[0] + skin_corner, skin.bounds()[1] + skin_corner)
    check_layout(fish, skin, skin_corner)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, skin, skin_corner)))
