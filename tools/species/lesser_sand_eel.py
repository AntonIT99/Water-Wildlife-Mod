"""Lesser sand eel (Ammodytes tobianus): model, texture and animations.

    python tools/species/lesser_sand_eel.py            writes the three asset files
    python tools/species/lesser_sand_eel.py --layout   writes a texture that shows the layout instead

A fish of 15 cm total length at real size: 16 units to the block, so 2.4 units from the tip of the lower jaw to
the tips of the tail fin. Lengths below are `d`, units behind the tip of the lower jaw; heights are `y` above the
entity's origin, with the belly at 0. The outline is measured on two whole fish photographed from the side:
greatest depth 8.4 % of the total length, eye at 6.8 %, edge of the gill cover at 18 %, tail stalk 2.7 %.
It lives in large shoals, so it has few faces, and its fins on the midline lie in the bones of the body.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "lesser_sand_eel"
WIDTH, HEIGHT = 256, 64
DENSITY = 100       # texels per unit on the trunk and the fins: a texel is about 0.6 mm of fish
HEAD_DENSITY = 132
EYE_DENSITY = 190
LENGTH = 2.4


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.44, 0.1960, 0.0000, 0.0740),
    (0.82, 0.2020, 0.0000, 0.0780),
    (1.28, 0.2010, 0.0020, 0.0770),
    (1.72, 0.1830, 0.0150, 0.0630),
    (2.15, 0.1330, 0.0670, 0.0240),
    (2.30, 0.1330, 0.0670, 0.0200),
])
JOINTS = (0.82, 1.28, 1.72, 2.15)         # body | middle | rear | tail | caudal fin
BONES = ("body", "middle", "rear", "tail", "caudal_fin")
# For the points between the middle of the back and the middle of the belly, the share of the half width and of the
# depth below the back. The dark back ends on the edge at the second of them.
BODY_SHAPE = [(0.52, 0.055), (0.85, 0.270), (1.00, 0.670), (0.64, 0.935)]
POINTS = 6      # of a half ring
ANCHOR = 2      # the texture is anchored at the edge between back and flank

# The head, ring by ring: d, half width x and height y of every point.
HEAD = [
    # The lower jaw juts out: the points of the upper jaw lie further back.
    [(0.052, 0.000, 0.1300), (0.050, 0.012, 0.1265), (0.044, 0.019, 0.1130), (0.004, 0.013, 0.1050), (0.000, 0.009, 0.0960), (0.004, 0.000, 0.0920)],
    # front and rear edge of the eye
    [(0.118, 0.000, 0.1550), (0.118, 0.024, 0.1510), (0.118, 0.038, 0.1390), (0.118, 0.047, 0.0780), (0.112, 0.030, 0.0510), (0.108, 0.000, 0.0430)],
    [(0.216, 0.000, 0.1770), (0.216, 0.034, 0.1720), (0.216, 0.053, 0.1540), (0.216, 0.066, 0.0740), (0.206, 0.042, 0.0270), (0.200, 0.000, 0.0180)],
    # cheek
    [(0.310, 0.000, 0.1880), (0.310, 0.038, 0.1820), (0.312, 0.061, 0.1500), (0.314, 0.077, 0.0680), (0.300, 0.049, 0.0140), (0.290, 0.000, 0.0050)],
    # rounded rear edge of the gill cover
    [(0.410, 0.000, 0.1950), (0.414, 0.0385, 0.1850), (0.434, 0.0665, 0.1430), (0.442, 0.080, 0.0660), (0.420, 0.0515, 0.0130), (0.392, 0.000, 0.0000)],
]
STEP = (0.0, 0.0, 0.0040, 0.0060, 0.0040, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(d):
    """Half ring of the trunk."""
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *BODY_SHAPE, (0.0, 1.0)]])


# The flesh of the tail ends in an upright edge between the rays.
FLESH = [(2.226, 0.136), (2.236, 0.128), (2.242, 0.111), (2.242, 0.090), (2.236, 0.073), (2.226, 0.065)]
GILL_RING = 4


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.zeros(POINTS)], axis=1)
    return [*head, shoulder, *(section(d) for d in JOINTS), np.array([(0.0, y, z(d)) for d, y in FLESH])]


FIRST = [GILL_RING + 2 + i for i in range(len(JOINTS))]     # the ring at each joint
EYE = dict(d=0.166, y=0.1170, radius=0.0325)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"trunk": (2, 2), "head": (194, 2), "dorsal": (2, 35), "anal": (2, 48), "caudal": (168, 35), "pectoral": (90, 48), "eye": (194, 44), "gills": (212, 44)}
PATCH = 5           # side of the plain patch for the edge of the gill cover


class SplitLoft(Loft):
    """A skin whose rings lie on the texture in two pieces, parted at the gill slit: the head, drawn finer, and the trunk."""

    def __init__(self):
        super().__init__(rings(), DENSITY, anchor=ANCHOR)
        for part, name, density in ((slice(0, GILL_RING + 1), "head", HEAD_DENSITY), (slice(GILL_RING + 1, None), "trunk", DENSITY)):
            flat = np.stack(self.flat[part]) * density / DENSITY
            self.flat[part] = list(flat + np.array(LAYOUT[name]) - flat.reshape(-1, 2).min(axis=0))
            self.__dict__[f"{name}_size"] = np.ptp(flat.reshape(-1, 2), axis=0)


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# The low fins on the midline are strips along the outline, cut at the joints: first and last d, bones, height.
HEM = {"dorsal": dict(at=(0.54, *JOINTS[:3], 2.125), bones=BONES[:4], edge=top, way=1, height=0.046),
       "anal": dict(at=(1.30, JOINTS[2], 2.115), bones=BONES[2:4], edge=bot, way=-1, height=0.041)}
HEM_ROOT = 0.012    # how deep a strip reaches into the body


def fins():
    """Tail and pectoral fin in their own planes; for the tail fin that plane is (d, y)."""
    base = [(2.205, y) for y in np.linspace(0.133, 0.068, 9)]
    caudal = [(b, tuple(t)) for b, t in zip(base, along_contour(
        [(2.400, 0.194), (2.365, 0.152), (2.330, 0.118), (2.322, 0.1005), (2.330, 0.083), (2.365, 0.049), (2.400, 0.007)], 9))]
    # p runs along the fin, q across it, the leading edge at +q
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.016, -0.016, 5), along_contour([(0.135, 0.022), (0.138, 0.002), (0.110, -0.026), (0.070, -0.036)], 5))]
    return {"caudal": Fin(caudal[::-1], [0, 2, 4, 6, 8], pad=0.012, embed=0.02), "pectoral": Fin(pectoral, [0, 2, 4], pad=0.010, embed=0.02)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Plane of the right pectoral fin: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.071, 0.066, z(0.462)])
PECTORAL_ALONG = unit([0.30, -0.14, 0.94])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 1, 0]), PECTORAL_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.1, 0))
    trunk = [model.bone("body", "root", middle(0.50))]
    for name, parent, joint in zip(BONES[1:], BONES, JOINTS):
        trunk.append(model.bone(name, parent, middle(joint)))
    body = trunk[0]
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", PECTORAL_ORIGIN * (sign, 1, 1))

    loft = SplitLoft()
    left = np.array([-1, 1, 1])
    gx, gy = LAYOUT["gills"]
    patch = [(gx + 1.5, gy + 1.5), (gx + PATCH - 1.5, gy + 1.5), (gx + PATCH - 1.5, gy + PATCH - 1.5), (gx + 1.5, gy + PATCH - 1.5)]
    for i, k, side, points, flat, attrs in loft.quads():
        mesh = trunk[sum(i >= first for first in FIRST)]
        if i == GILL_RING:              # the edge of the gill cover, where it stands off at all
            if max(STEP[k], STEP[k + 1]) > 0:
                mesh.add(points, patch, outward=(0, 0, 1), island="gills")
            continue
        axis = (0.0, float(np.mean([p[1] for r in loft.rings[i:i + 2] for p in (r[0], r[-1])])), float(np.mean([p[2] for p in points])))
        mesh.add(points, flat, inside=axis, island="head" if i < GILL_RING else "trunk", attrs=attrs, mirrored=side < 0)
    # Tip of the snout: the end of the upper jaw above that of the lower one.
    tip = loft.rings[0]
    for corners in ((0, 1, 2), (3, 4, 5)):
        a, b, c = corners
        ring = [tip[a], tip[b], tip[c], tip[c] * left, tip[b] * left] if a == 0 else [tip[a], tip[b], tip[c], tip[b] * left, tip[a] * left]
        uvs = [loft.flat[0][j] + (0.6, 0) for j in ((a, b, c, c, b) if a == 0 else (a, b, c, b, a))]
        body.add([ring[0], ring[1], ring[2], ring[3]], uvs[:4], outward=(0, 0, -1), island="head", mirrored=True)
        body.add([ring[0], ring[3], ring[4]], [uvs[0], uvs[3], uvs[4]], outward=(0, 0, -1), island="head", mirrored=True)
    body.add([tip[2], tip[3], tip[3] * left, tip[2] * left], [loft.flat[0][j] + (0.6, 0) for j in (2, 3, 3, 2)], outward=(0, 1, -1), island="head", mirrored=True)

    # A sleeve inside each joint, moving with the hind part, fills the gap that opens when the joint bends. On the
    # midline nothing opens, so back and belly need one face each.
    for index, mesh in zip(FIRST, trunk[1:]):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.010 + 0.36 * ring[:, 0].max()
        front = (ring - centre) * (0.80, 0.93, 1) + centre - (0, 0, reach)
        flat = loft.flat[index]
        ahead = np.array([reach * DENSITY, 0])
        for k in range(1, POINTS - 2):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[k], ring[k], ring[k + 1], front[k + 1])],
                         [flat[k] - ahead, flat[k], flat[k + 1], flat[k + 1] - ahead], inside=centre, island="trunk", mirrored=True)
        for k, way in ((1, 1), (POINTS - 2, -1)):
            mesh.add([front[k], ring[k], ring[k] * left, front[k] * left], [flat[k] - ahead, flat[k], flat[k], flat[k] - ahead],
                     outward=(0, way, 0), island="trunk", mirrored=True)

    # Eyes: a low six-sided dome on the flat of the head.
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

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM * 1.05, a, -0.001) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.009) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (3, 4, 5, 0))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    for name, hem in HEM.items():
        px, py = LAYOUT[name]
        at = hem["at"]
        for a, b, bone in zip(at, at[1:], hem["bones"]):
            points, uvs, attrs = [], [], []
            for d, h in ((a, -HEM_ROOT), (b, -HEM_ROOT), (b, hem["height"]), (a, hem["height"])):
                points.append((0.0, float(hem["edge"](d)) + hem["way"] * h, z(d)))
                uvs.append((px + (d - at[0]) * DENSITY, py + (hem["height"] - h) * DENSITY))
                attrs.append((d, h / hem["height"]))
            model.mesh(bone).add(points, uvs, outward=(-1, 0, 0), island=name, attrs=attrs)
    parts = fins()
    parts["caudal"].add_to(model.mesh("caudal_fin"), (0, 0, z(0)), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["caudal"], "caudal", outward=(-1, 0, 0))
    for side in ("right", "left"):
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral",
                                 outward=(1, 0.2, 0), mirror=side == "left", mirrored=side == "left")

    # From afar. The head and the trunk lie apart on the texture, so each is simplified by itself: no face may span both.
    eye = [eye_point(EYE["radius"] * 1.05, a, 0.006)[:2] for a in np.radians([45, 135, 225, 315])]
    model.add_far(loft, np.zeros(2), {"body": (0, GILL_RING)}, mouth=0, lip=ANCHOR, eye=eye, tolerance=FAR_TOLERANCE)
    head = model.far["body"].faces
    ends = [GILL_RING + 1, *FIRST, len(loft.rings) - 1]
    model.add_far(loft, np.zeros(2), {name: (a, b) for name, a, b in zip(BONES, ends, ends[1:])}, mouth=0, lip=ANCHOR, eye=[],
                  keep=("dorsal", "anal", "caudal"), tolerance=FAR_TOLERANCE)
    model.far["body"].faces += head
    return model, parts


FAR_TOLERANCE = 0.0085

# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Colours by the ring coordinate: 0 the middle of the back, 2 the edge between back and flank, 5 the middle of the belly.
SHADES = ([0.0, 0.6, 1.0, 1.60, 1.88, 2.00, 2.10, 2.35, 2.75, 3.2, 4.0, 5.0],
          [(68, 65, 40), (82, 79, 49), (97, 95, 60), (108, 108, 70), (104, 108, 74), (138, 156, 134), (204, 234, 234), (218, 240, 245), (236, 241, 247),
           (250, 247, 247), (252, 252, 248), (253, 252, 246)])
# How each facet is lifted or lowered; the two values on either side of an edge make up for part of the difference in light.
EASING_AT = [0.0, 0.97, 1.03, 1.97, 2.03, 2.97, 3.03, 5.0]
EASING = [0.94, 0.98, 1.02, 1.08, 1.02, 1.00, 1.05, 1.05]


def unclipped(colour, limit=253):
    """Keeps the hue of what has become too bright for the picture."""
    return colour / np.maximum(1, colour.max(axis=-1, keepdims=True) / limit)


def paint_trunk(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    place = np.clip(k + 0.10 * (noise(d * 18, 0, 1) - 0.5) * step(1.5, 1.8, k) * step(2.4, 2.1, k), 0, 5)
    # The first texel of the flank also shows on the edge of the back, so it keeps the colour in between.
    texel = 1 / (0.4 * (top(d) - bot(d)) * DENSITY)
    place = np.where(place > 2, np.maximum(2, place - 0.6 * texel * step(3, 2, place)), place)
    colour = ramp(place, *SHADES)
    # The back: long sandy streaks.
    streak = noise(d * 7, k * 3.5, 3) * 0.6 + noise(d * 20, k * 5, 4) * 0.4
    colour = mix(colour, (132, 126, 80), 0.38 * step(0.50, 0.80, streak) * step(1.90, 1.70, k))
    # The flank changes softly between blue-green and pink.
    sheen = noise(d * 3.1, k * 0.8, 5)
    upper = step(2.02, 2.15, k) * step(3.3, 2.7, k)
    colour = mix(colour, (190, 232, 236), 0.50 * step(0.52, 0.25, sheen) * upper)
    colour = mix(colour, (246, 214, 226), 0.50 * step(0.50, 0.78, sheen) * step(2.25, 2.5, k) * step(3.8, 3.1, k))
    # Fine folds of the skin, running down and back.
    fold = (d * 24.0 - (k - 2) * 1.1) % 1.0
    colour *= (1 - 0.10 * (fold < 0.27) * step(2.02, 2.15, k) * step(3.9, 3.0, k))[..., None]
    # Shadow behind the gill cover.
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.24 * step(0.09, 0.01, behind) * step(1.7, 2.1, k) * step(4.6, 4.0, k))[..., None]
    colour = colour * np.interp(k, EASING_AT, EASING)[..., None]
    # A dusky patch at the root of the tail fin.
    colour = mix(colour, (72, 76, 62), 0.72 * step(FIRST[3] - 0.14, FIRST[3] + 0.35, ring))
    return unclipped(colour)


def line(d, y, points, half, soft=0.004):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


GAPE = [(0.046, 0.1080), (0.080, 0.0985), (0.124, 0.0800)]
CHEEK_EDGE = [(0.292, 0.150), (0.306, 0.110), (0.300, 0.070), (0.262, 0.036)]


def paint_head(mask, attrs):
    """Dark crown and snout, silver cheek and gill cover, pale throat."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    silver = ramp(k, [1.8, 2.5, 3.2, 5.0], [(206, 232, 236), (232, 242, 246), (250, 248, 248), (253, 252, 246)])
    silver = mix(silver, (244, 218, 226), 0.35 * step(0.50, 0.75, noise(d * 14, y * 22, 11)) * (k > 2.1))
    crown = ramp(k, [0.0, 1.0, 2.0], [(66, 63, 38), (86, 83, 51), (102, 101, 64)])
    crown = mix(crown, (126, 120, 74), 0.40 * step(0.55, 0.8, noise(d * 26, k * 4, 12)))
    # The border of the dark back drops from the shoulder over the eye to the lip.
    edge = np.interp(d, [0.0, 0.09, 0.13, 0.20, 0.25, 0.32, 0.44], [0.107, 0.103, 0.128, 0.147, 0.1475, 0.144, 0.137])
    over = step(-0.004, 0.004, y - edge) * step(0.038, 0.046, d)
    head = mix(silver, crown, over)
    # The tip of the lower jaw is sandy.
    head = mix(head, (146, 142, 98), 0.85 * step(0.095, 0.040, d) * (1 - over))
    head = mix(head, (44, 44, 30), 0.85 * line(d, y, GAPE, 0.0030) * (k > 1.9))
    # Relief: the crease behind the cheek and the rim of the gill cover.
    side = step(1.9, 2.1, k) * step(4.7, 4.2, k)
    head *= (1 - 0.24 * side * line(d, y, CHEEK_EDGE, 0.0035))[..., None]
    head = mix(head, (255, 255, 255), 0.5 * side * step(GILL_RING - 0.35, GILL_RING - 0.15, ring))
    head *= (1 - 0.12 * side * step(GILL_RING - 0.09, GILL_RING - 0.03, ring))[..., None]
    # The socket of the eye.
    away = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (84, 92, 80), 0.55 * step(1.32, 1.12, away) * (k > 1.8))
    return unclipped(head * np.interp(k, EASING_AT, EASING)[..., None])


def paint_eye(attrs):
    """Pale silver ring, large black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(252, 252, 246), (246, 246, 232), (206, 212, 190)])
    colour = mix(colour, (70, 80, 72), 0.75 * step(0.90, 1.02, radius))
    colour = np.where((radius < 0.50)[..., None], (10, 12, 16), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.085)[..., None], (240, 246, 248), colour)
    return colour, radius <= 1.10


def paint_hem(name, attrs):
    """Dorsal and anal fin: a transparent, dusky membrane with slanting rays, tapering at both ends."""
    d, h = attrs[..., 0], attrs[..., 1]
    first, last = HEM[name]["at"][0], HEM[name]["at"][-1]
    pale, dark = ((192, 188, 148), (150, 146, 106)) if name == "dorsal" else ((234, 236, 224), (206, 210, 194))
    colour = mix(np.broadcast_to(np.array(dark, float), (*d.shape, 3)), pale, step(0.0, 0.75, h))
    colour = mix(colour, dark, 0.45 * (((d * DENSITY - h * 4) % 4) < 1))
    limit = np.minimum(1.0, np.minimum(step(first - 0.03, first + 0.075, d), 0.35 + 0.65 * step(last, last - 0.09, d)))
    return colour, h <= limit


def paint_caudal(m):
    """Pale and dusky, darkest at its root."""
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(76, 80, 62), (138, 140, 112), (186, 186, 156), (170, 170, 140)])
    colour = mix(colour, (150, 150, 122), 0.35 * (m.ray < 0.0045))
    return colour, m.inside & (m.along <= 1)


def paint_pectoral(m):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(246, 248, 242), (232, 236, 224), (212, 216, 198)])
    colour = mix(colour, (178, 184, 162), 0.45 * (m.ray < 0.0045))
    return colour, m.inside & (m.along <= 1)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("head", paint_head), ("trunk", paint_trunk)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (128, 122, 118), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    painted = {"eye": (mask, *paint_eye(attrs))}
    for name in HEM:
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        painted[name] = (mask, *paint_hem(name, attrs))
    for name, painter in (("caudal", paint_caudal), ("pectoral", paint_pectoral)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        painted[name] = (mask, *painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)))
    for mask, part_colour, part_alpha in painted.values():
        colour[mask], alpha[mask] = part_colour[mask], part_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def eel_wave(clip, amplitudes, lags, shape=lambda phase, lag: animkit.sine(phase, 1, lag)):
    """A wave running down the whole body. Given is how far each part turns from the way the fish is heading, in
    degrees, and how late; each bone turns by the difference to the one before it."""
    def turned(i, phase):
        return amplitudes[i] * shape(phase, lags[i])
    for i, bone in enumerate(BONES):
        clip.rotate(bone, lambda phase, i=i: (0, turned(i, phase) - (turned(i - 1, phase) if i else 0.0), 0))
    return clip


def animations():
    clips = {}

    # Hovering: slight waves, the small pectoral fins scull.
    idle = eel_wave(animkit.Clip(2.4, 32), (1.0, 2.0, 3.5, 5.5, 8.0), (0, 60, 120, 180, 235))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-4 + 13 * animkit.sine(phase, 2, l)), s * 8 * animkit.sine(phase, 2, l + 80)))
    idle.track("root", "position", lambda phase: (0, 0.012 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Swimming like an eel, two and a half beats a second: the wave starts at the head and grows towards the tail.
    swim = eel_wave(animkit.Clip(0.4, 16), (4.0, 8.0, 13.0, 18.5, 24.0), (0, 65, 130, 190, 245))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (3 + 3 * animkit.sine(phase, 1, 90 * s)), 0))
    clips["swim"] = swim

    # Fleeing: seven beats a second, the pectoral fins pressed to the body.
    dart = eel_wave(animkit.Clip(0.1429, 12), (6.0, 12.0, 18.0, 24.5, 31.0), (0, 58, 116, 170, 222))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 10, 0))
    clips["dart"] = dart

    # Out of the water, on its side: it wriggles on like an eel, in bursts, and lifts off the ground a little.
    flop = animkit.Clip(1.6, 64)
    force = lambda phase: 0.35 + 0.65 * np.sin(np.pi * phase) ** 2
    eel_wave(flop, (7.0, 13.0, 19.0, 24.0, 29.0), (0, 62, 124, 180, 232), shape=lambda phase, lag: force(phase) * animkit.sine(phase, 6, lag))
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.02 + 0.10 * force(phase), 0))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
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
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        skin = SplitLoft()
        print("head", skin.head_size, "trunk", skin.trunk_size, "eye", EYE_SIZE, {name: fin.size(DENSITY) for name, fin in fin_parts.items()})
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 0.5, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
