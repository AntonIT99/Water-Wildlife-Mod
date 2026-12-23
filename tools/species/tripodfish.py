"""Tripodfish (Bathypterois grallator): model, texture and animations.

    python tools/species/tripodfish.py            writes the three asset files
    python tools/species/tripodfish.py --layout   writes a texture that shows the layout instead

A fish of 30 cm total length at real size: 16 units to the block, so 4.8 units from the snout to the tip of the
upper lobe of the tail fin; the long rays do not count. It is built as it stands on the sea floor: the tips of its
three long rays lie at the height 0.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above the line from
the snout to the middle of the tail stalk, `x` to the right. Only `finish` turns that into units; it also tilts the
fish, which stands with its head a little lower. The proportions are measured on two living fish photographed from the
side on the sea floor: body 11.9 % deep, dorsal fin from 39 %, pelvic fins at 32.5 %, anal fin from 48 %, gill cover to
23 %, eye at 6.5 %, end of the scales between 79 % below and 85.5 % above. The long rays are nearly as long as the fish;
they are shortened by about a fifth, so that it does not stand higher than it is long.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "tripodfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 4.6       # texels to one percent: a texel is about two thirds of a millimetre of fish
EYE_DENSITY = 9.0
TILT = np.radians(2.5)      # the head stands lower than the tail
LEVEL = 77.5                # height of the snout-tail line above the ground, in percent
UPPER_TIP = (100.0, 8.2)    # d and y of the tip of the upper lobe
LENGTH = 4.8

# The tilt shortens the fish by a hair; the scale makes up for it.
SPAN = UPPER_TIP[0] * np.cos(TILT) - UPPER_TIP[1] * np.sin(TILT)
UNIT = LENGTH / SPAN
SHIFT = 50 - 50 * np.cos(TILT) + SPAN / 2 - 50


def standing(point):
    """From the measures of the fish to percent above the ground, tilted as it stands."""
    x, y, d = point
    return np.array([x, LEVEL + y * np.cos(TILT) + (d - 50) * np.sin(TILT), 50 + (d - 50) * np.cos(TILT) - y * np.sin(TILT)])


def measured(x, height, d):
    """The other way round, for the rays that end on the ground."""
    y, d = height - LEVEL, d - 50
    return np.array([x, y * np.cos(TILT) - d * np.sin(TILT), 50 + d * np.cos(TILT) + y * np.sin(TILT)])


def in_game(point):
    x, y, d = standing(point)
    return x * UNIT, y * UNIT, (d - 50 - SHIFT) * UNIT


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (19.0, 4.95, -5.00, 4.70),
    (23.0, 5.25, -5.20, 4.85),
    (28.0, 5.55, -5.45, 5.05),
    (33.0, 5.95, -5.60, 5.15),
    (38.5, 6.30, -5.60, 5.10),
    (47.0, 5.20, -5.35, 4.70),
    (55.0, 4.10, -4.45, 3.95),
    (63.0, 3.50, -3.70, 3.20),
    (70.0, 3.25, -3.35, 2.60),
    (76.5, 3.40, -3.60, 1.85),
])
JOINTS = (47.0, 63.0, 76.5)       # body | rear | tail | caudal fin
# For the six points between the middle of the back and the middle of the belly, the share of the half width and of the
# depth below the back: nearly a circle, widest a little below the middle, so that most of the flank catches light from above.
BODY_SHAPE = [(0.43, 0.045), (0.78, 0.180), (0.960, 0.380), (1.00, 0.600), (0.82, 0.815), (0.46, 0.955)]
POINTS = 8      # of a half ring
WIDEST = 4      # the texture is anchored there; on the head this point is the edge of the upper jaw
STEP = (0.0, 0.0, 0.22, 0.40, 0.45, 0.42, 0.25, 0.0)    # how far the gill cover stands out from the shoulder

# The head, ring by ring: x, y and d of every point. The snout is long and flat like a duck's bill, the lower jaw a slim
# rail around it, a little longer than the upper one; the point 5 is its edge.
HEAD = [
    [(0.00, 0.22, 0.45), (0.62, 0.16, 0.5), (1.10, 0.00, 0.7), (1.38, -0.28, 0.95), (1.48, -0.62, 1.1), (1.46, -0.72, 0.7), (0.92, -1.28, 0.1), (0.00, -1.40, 0.0)],
    [(0.00, 0.90, 3.4), (1.05, 0.78, 3.4), (1.80, 0.40, 3.4), (2.25, -0.35, 3.4), (2.42, -1.30, 3.4), (2.36, -1.42, 3.3), (1.50, -2.32, 3.0), (0.00, -2.55, 2.8)],
    # The naked snout ends in a step below the scaly crown.
    [(0.00, 1.45, 7.0), (1.35, 1.30, 7.0), (2.35, 0.80, 7.0), (2.88, -0.35, 7.0), (3.08, -2.10, 7.0), (3.00, -2.24, 6.9), (1.80, -3.35, 6.4), (0.00, -3.60, 6.0)],
    [(0.00, 2.20, 7.5), (1.50, 2.00, 7.6), (2.60, 1.30, 7.8), (3.05, -0.10, 8.0), (3.25, -2.32, 8.2), (3.17, -2.46, 8.1), (1.90, -3.56, 7.6), (0.00, -3.82, 7.2)],
    [(0.00, 3.95, 14.0), (1.95, 3.65, 14.0), (3.40, 2.55, 14.0), (4.05, 0.70, 14.0), (4.28, -2.70, 14.4), (4.14, -2.86, 14.2), (2.35, -4.42, 13.0), (0.00, -4.70, 12.2)],
]
CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 5, 9, 11, 13


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(ds):
    """Half ring of the trunk. Each point may sit at its own length `d`."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *BODY_SHAPE, (0.0, 1.0)])])


# The scales end on the tail fin in a crescent, further back above than below.
FLESH = [(85.6, 4.75), (86.0, 4.05), (85.3, 2.5), (83.9, 0.4), (82.7, -1.7), (81.8, -3.6), (80.7, -5.3), (79.0, -6.3)]


def rings():
    gill = section([19.0, 19.2, 20.2, 21.6, 22.9, 22.9, 21.2, 18.6])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.12, 0)], axis=1)
    return [*(np.array(ring, float) for ring in HEAD), gill, shoulder, section(28.0), section(38.5), section(JOINTS[0]),
            section(55.0), section(JOINTS[1]), section(70.0), section(JOINTS[2]), np.array([(0.0, y, d) for d, y in FLESH])]


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# ---------------------------------------------------------------------------------------------
# The long rays. Each is a pair of narrow strips that cross at a right angle, so that it is as thick from every side.

# The right pelvic ray: the first three points run along the front edge of the fin, the others hang free.
PELVIC_ORIGIN = np.array([2.9, -4.6, 32.6])
PELVIC_REACH = 23.0     # length of the fin's membrane along its ray
PELVIC_FOOT = (17.5, 45.5)      # x and d of the tip on the ground
PECTORAL_ORIGIN = np.array([4.75, 1.0, 21.4])
PECTORAL_PATH = [(0.0, 0.0, 0.0), (1.3, 8.0, 3.2), (2.7, 17.5, 6.2), (3.9, 28.0, 8.0), (4.8, 41.0, 8.4)]     # from the origin: outwards, up, back
CAUDAL_START = [(78.3, -5.3), (79.0, -11.4), (81.1, -17.6), (84.4, -24.0)]      # d, y: along the front edge of the lower lobe
CAUDAL_FOOT = 114.5


def curve(points, bend, count):
    """Points from the first of the given places to the last, bulging by `bend`; the middle ones follow from it."""
    a, b = np.asarray(points[0], float), np.asarray(points[-1], float)
    share = np.linspace(0, 1, count)[:, None]
    return a + (b - a) * share + 4 * share * (1 - share) * np.asarray(bend, float)


def pelvic_path():
    foot = measured(PELVIC_FOOT[0], 0.0, PELVIC_FOOT[1])
    line = curve([PELVIC_ORIGIN, foot], (0.6, -0.3, -1.6), 41)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    return np.stack([np.interp([-0.0, PELVIC_REACH / 2, PELVIC_REACH, 46.0, 62.0, arc[-1]], arc, line[:, i]) for i in range(3)], axis=1)


def caudal_path():
    start = [np.array([0.0, y, d]) for d, y in CAUDAL_START]
    foot = measured(0.0, 0.0, CAUDAL_FOOT)
    free = curve([start[-1], foot], (0, -1.4, -1.2), 5)
    return np.array([*start, *free[1:]])


# Width of each ray at its points; the tips are a little thickened.
PELVIC_WIDTH = [1.7, 1.6, 1.5, 1.4, 1.35, 1.65]
CAUDAL_WIDTH = [1.4, 1.6, 1.6, 1.5, 1.45, 1.4, 1.35, 1.65]
PECTORAL_WIDTH = [1.2, 1.2, 1.1, 1.0, 0.85]
FAR_WIDTH = 3.2         # from afar a thinner one would break up into single pixels
RAY_TEXELS = 5


def add_ray(mesh, path, widths, corner, side=1, segments=None, mirrored=False, crossed=True, foot=False):
    """The stretches `segments` of a ray, with the texture running along it from `corner`. One that stands on the ground
    is cut off level there."""
    path, corner = np.asarray(path, float), np.asarray(corner, float)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]) * DENSITY
    tangents = [unit(path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]) for i in range(len(path))]
    flip = np.array([side, 1, 1])
    for strip in range(2 if crossed else 1):
        across = []
        for tangent in tangents:
            u = unit(np.array([1.0, 0, 0]) - tangent * tangent[0])
            v = np.cross(tangent, u)
            across.append(unit(u + v) if strip == 0 and crossed else unit(u - v) if crossed else v)
        # The strips are seen from both sides, but lit from one: the same along the whole ray, or it would change its brightness.
        light = np.cross(tangents[len(path) // 2], across[len(path) // 2])
        light = (light if light[1] > 0 else -light) * flip
        for i in segments if segments is not None else range(len(path) - 1):
            points = [path[i] - across[i] * widths[i] / 2, path[i + 1] - across[i + 1] * widths[i + 1] / 2,
                      path[i + 1] + across[i + 1] * widths[i + 1] / 2, path[i] + across[i] * widths[i] / 2]
            uvs = [corner + (arc[i], RAY_TEXELS), corner + (arc[i + 1], RAY_TEXELS), corner + (arc[i + 1], 0), corner + (arc[i], 0)]
            attrs = [(arc[j] / arc[-1], arc[j], v) for j, v in ((i, 1), (i + 1, 1), (i + 1, 0), (i, 0))]
            if foot and i == len(path) - 2:
                points[1:3] = [p - tangents[-1] * standing(p)[1] / (standing(p + tangents[-1]) - standing(p))[1] for p in points[1:3]]
            mesh.add([p * flip for p in points], uvs, outward=light, island="rays", attrs=attrs, mirrored=mirrored or strip > 0 or side < 0)


# ---------------------------------------------------------------------------------------------
# Fins.

def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    def upright(first, last, contour, count, edge):
        return [((d, float(edge(d))), tuple(tip)) for d, tip in zip(np.linspace(first, last, count), along_contour(contour, count))]
    # A sail: the front edge is a gentle arch, the rear one falls steeply.
    dorsal = upright(39.0, 53.0, [(40.6, 7.9), (43.6, 10.5), (47.4, 13.2), (51.0, 15.2), (53.9, 16.2), (54.1, 13.6), (54.4, 10.6), (55.0, 7.8), (56.6, 5.4)], 13, top)
    anal = upright(48.0, 59.0, [(49.5, -7.4), (52.6, -10.2), (56.6, -12.8), (60.8, -14.3), (60.7, -11.8), (60.7, -9.2), (61.0, -7.0), (62.2, -5.0)], 12, bot)
    # Tail fin: the upper lobe reaches back, the lower one hangs down along its long ray.
    upper = along_contour([(91.6, 7.1), (95.8, 8.1), (99.9, 8.2), (98.6, 6.2), (95.2, 3.2), (91.2, 0.6), (87.8, -0.9), (85.2, -2.2)], 10)
    lower = along_contour([(85.2, -2.2), (84.5, -5.0), (84.5, -9.5), (84.3, -14.0), (84.4, -19.0), (84.8, -24.0)], 8)
    base = along_contour([(d - 0.9, y) for d, y in FLESH], 17)
    caudal = [(tuple(b), tuple(t)) for b, t in zip(base, [*upper, *lower[1:]])]
    # The front edge of the lower lobe is a bow, along the long ray.
    caudal += [((78.6, -5.4), (81.1, -17.9)), ((78.1, -5.0), (78.9, -11.5))]
    # Paired fins: p runs back from the long ray, q along it.
    pelvic = []
    for t in np.linspace(0, 1, 9):
        length, angle = np.interp(t, [0, 0.25, 0.5, 0.75, 1], [PELVIC_REACH, 20.0, 15.5, 11.0, 7.5]), np.radians(np.interp(t, [0, 0.4, 1], [0, 1, 20]))
        root = np.array([5.2 * t, -0.2 * t])
        pelvic.append((tuple(root), tuple(root + length * np.array([np.sin(angle), np.cos(angle)]))))
    pectoral = []
    for t in np.linspace(0, 1, 9):
        length, angle = np.interp(t, [0, 0.25, 0.5, 0.75, 1], [18.6, 15.6, 12.8, 10.6, 8.6]), np.radians(np.interp(t, [0, 0.5, 1], [0, 13, 40]))
        root = np.array([1.5 * t, -1.0 * t])
        pectoral.append((tuple(root), tuple(root + length * np.array([np.sin(angle), np.cos(angle)]))))
    return {
        "dorsal": Fin(dorsal, [0, 3, 6, 12], pad=0.3, embed=1.2),
        "anal": Fin(anal, [0, 3, 6, 11], pad=0.3, embed=1.2),
        "caudal": Fin(caudal, [0, 2, 4, 6, 9, 12, 16, 17, 18], pad=0.2, embed=0.6),
        "pelvic": Fin(pelvic, [0, 4, 8], pad=0.3, embed=0.8),
        "pectoral": Fin(pectoral, [0, 4, 8], pad=0.3, embed=0.5),
    }


EYE = dict(d=6.1, y=-0.95, radius=0.50)
EYE_RIM = 1.25
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2
# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (404, 2), "gills": (404, 160), "eye": (416, 160), "dorsal": (2, 112), "anal": (100, 112), "pelvic": (180, 112), "pectoral": (260, 112),
          "pelvic_ray": (2, 232), "caudal_ray": (2, 240), "pectoral_ray": (2, 248), "fork": (230, 248)}
PATCH = 6


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    pelvic, caudal = pelvic_path(), caudal_path()
    pectoral = PECTORAL_ORIGIN + np.array([(x, y, d) for x, y, d in PECTORAL_PATH])
    model.bone("root", None, (0, 0, 50))
    body = model.bone("body", "root", (0, 0.2, 33))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal_fin = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    model.bone("caudal_ray", "caudal_fin", caudal[3])
    model.bone("caudal_ray_tip", "caudal_ray", caudal[5])
    model.bone("dorsal_fin_1", "body", (0, float(top(39.0)), 39.0))
    model.bone("anal_fin", "rear", (0, float(bot(48.0)), 48.0))
    for side, sign in (("left", -1), ("right", 1)):
        flip = np.array([sign, 1, 1])
        model.bone(f"pectoral_{side}", "body", pectoral[0] * flip)
        model.bone(f"pectoral_{side}_ray", f"pectoral_{side}", pectoral[2] * flip)
        model.bone(f"pelvic_{side}", "body", pelvic[0] * flip)
        model.bone(f"pelvic_{side}_ray", f"pelvic_{side}", pelvic[2] * flip)
        model.bone(f"pelvic_{side}_ray_tip", f"pelvic_{side}_ray", pelvic[3] * flip)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - np.floor(loft.bounds()[0])
    gx, gy = LAYOUT["gills"]
    patch = [(gx + 1.5, gy + 1.5), (gx + PATCH - 1.5, gy + 1.5), (gx + PATCH - 1.5, gy + PATCH - 1.5), (gx + 1.5, gy + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal_fin
        if i == GILL_RING:      # the edge of the gill cover, where it stands off at all
            if max(STEP[k], STEP[k + 1]) > 0:
                mesh.add(points, patch, outward=(0, 0, 1), island="gills")
            continue
        axis = (0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points])))
        skin(mesh, points, flat, attrs, side, axis)

    # Front of the snout: the end of the upper jaw, the slit of the mouth and the tip of the longer lower jaw.
    tip = loft.rings[0]
    lip, chin = np.array([0, -0.60, 0.30]), np.array([0, -0.72, 0.02])     # the middle of both jaws
    front = [uv + corner + (0.8, 0) for uv in loft.flat[0]]
    for side in (1, -1):
        for points, uvs, outward in (([*tip[:4]], front[:4], (0, 0, -1)), ([tip[0], tip[3], tip[4], lip], [front[j] for j in (0, 3, 4, 4)], (0, 0, -1)),
                                     ([tip[4], tip[5], chin, lip], [front[j] for j in (4, 5, 5, 4)], (0, 0.5, -1)), ([tip[5], tip[6], tip[7], chin], [front[j] for j in (5, 6, 7, 5)], (0, 0, -1))):
            body.add([p * (side, 1, 1) for p in points], uvs, outward=outward, island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part, fills the gap that opens when the joint bends. On the
    # midline nothing opens, so back and belly need one face each.
    left = np.array([-1, 1, 1])
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal_fin)):
        ring, flat = loft.rings[index], [uv + corner for uv in loft.flat[index]]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.5 + 0.40 * ring[:, 0].max()
        front, ahead = (ring - centre) * (0.76, 0.92, 1) + centre - (0, 0, reach), np.array([reach * DENSITY, 0])
        for k in range(1, POINTS - 2):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (front[k], ring[k], ring[k + 1], front[k + 1])],
                         [flat[k] - ahead, flat[k], flat[k + 1], flat[k + 1] - ahead], inside=centre, island="skin", mirrored=True)
        for k, way in ((1, 1), (POINTS - 2, -1)):
            mesh.add([front[k], ring[k], ring[k] * left, front[k] * left], [flat[k] - ahead, flat[k], flat[k], flat[k] - ahead],
                     outward=(0, way, 0), island="skin", mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), (0, 0, 0), (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT[name], name, outward=(-1, 0, 0))
    planes = {"pelvic": (pelvic, np.array([0.16, 0, 1])), "pectoral": (pectoral, np.array([0.22, 0, 1]))}
    for name, (path, back) in planes.items():
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), path[0], unit(back), unit(path[2] - path[0]), DENSITY, LAYOUT[name], name,
                               outward=(0.3, 1, -0.2), mirror=side == "left", mirrored=side == "left")

    # Long rays.
    def long_rays(target, widths, segments):
        for side, sign in (("right", 1), ("left", -1)):
            for bone, stretch in ((f"pelvic_{side}", segments[0]), (f"pelvic_{side}_ray", segments[1]), (f"pelvic_{side}_ray_tip", segments[2])):
                add_ray(target(bone), pelvic, widths[0], LAYOUT["pelvic_ray"], sign, stretch, foot=True)
        for bone, stretch in (("caudal_fin", segments[3]), ("caudal_ray", segments[4]), ("caudal_ray_tip", segments[5])):
            add_ray(target(bone), caudal, widths[1], LAYOUT["caudal_ray"], 1, stretch, foot=True)
    long_rays(model.mesh, (PELVIC_WIDTH, CAUDAL_WIDTH), ([0, 1], [2], [3, 4], [0, 1, 2], [3, 4], [5, 6]))
    # The first ray of the pectoral fin splits; its thinner branch bends away backwards.
    branch = np.array([pectoral[2], pectoral[2] + (0.4, 9.0, 3.6), pectoral[2] + (0.6, 17.0, 8.6)])
    for side, sign in (("right", 1), ("left", -1)):
        add_ray(model.mesh(f"pectoral_{side}"), pectoral, PECTORAL_WIDTH, LAYOUT["pectoral_ray"], sign, [0, 1])
        add_ray(model.mesh(f"pectoral_{side}_ray"), pectoral, PECTORAL_WIDTH, LAYOUT["pectoral_ray"], sign, [2, 3])
        add_ray(model.mesh(f"pectoral_{side}_ray"), branch, [0.9, 0.8, 0.7], LAYOUT["fork"], sign, crossed=False)

    model.add_far(loft, corner, {"body": (0, GILL_RING)}, mouth=0, lip=WIDEST, eye=far_eye, tolerance=0.008)
    head = model.far["body"].faces
    model.add_far(loft, corner, {"body": (GILL_RING + 1, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=[], keep=("caudal",), tolerance=0.008)
    model.far["body"].faces += head
    for side in ("left", "right"):
        for name in ("pelvic", "pectoral"):
            fan = model.far[f"{name}_{side}"] = Mesh()
            fan.faces += [face for face in model.mesh(f"{name}_{side}").faces if face.island == name]
        for bone in (f"pelvic_{side}_ray", f"pelvic_{side}_ray_tip", f"pectoral_{side}_ray"):
            model.far[bone] = Mesh()
    for bone in ("caudal_ray", "caudal_ray_tip"):
        model.far[bone] = Mesh()
    add_far_rays(model, pelvic, caudal, pectoral)
    finish(model)
    return model, parts


def add_far_rays(model, pelvic, caudal, pectoral):
    """The rays from afar: wider, and with only as many bends as show."""
    for side, sign in (("right", 1), ("left", -1)):
        for bone, (a, b) in ((f"pelvic_{side}", (0, 2)), (f"pelvic_{side}_ray", (2, 3)), (f"pelvic_{side}_ray_tip", (3, 5))):
            add_far_ray(model.far[bone], pelvic, a, b, LAYOUT["pelvic_ray"], sign, foot=b == 5)
        for bone, (a, b) in ((f"pectoral_{side}", (0, 2)), (f"pectoral_{side}_ray", (2, 4))):
            add_far_ray(model.far[bone], pectoral, a, b, LAYOUT["pectoral_ray"], sign, width=2.4)
    for bone, (a, b) in (("caudal_fin", (0, 3)), ("caudal_ray", (3, 5)), ("caudal_ray_tip", (5, 7))):
        add_far_ray(model.far[bone], caudal, a, b, LAYOUT["caudal_ray"], 1, foot=b == 7)


def add_far_ray(mesh, path, a, b, corner, sign, width=FAR_WIDTH, foot=False):
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    straight = np.array([path[a], path[b]])
    add_ray(mesh, straight, [width, width], np.array(corner) + (arc[a] * DENSITY, 0), sign, mirrored=True, foot=foot)


def finish(model):
    """Turns percent of the length into units of the game."""
    for bone in model.bones.values():
        bone.pivot = in_game(bone.pivot)
    # the simple skin shares some faces with the full one
    for face in {id(face): face for mesh in [*(bone.mesh for bone in model.bones.values()), *model.far.values()] for face in mesh.faces}.values():
        face.points = [in_game(point) for point in face.points]


def add_eyes(body, loft):
    """Eyes: minute four-sided domes, low on the snout. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((1, 3), (2, 3), (2, 4), (1, 4))])
    normal = normal if normal[0] > 0 else -normal
    spot = np.array([0.0, EYE["y"], EYE["d"]])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        points = []
        for angle in np.radians([45, 135, 225, 315]):
            a, b = EYE["radius"] * share * np.sqrt(2) * np.cos(angle), EYE["radius"] * share * np.sqrt(2) * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(EYE_RIM, -0.08), circle(0.72, 0.20)
    faces = [[foot[j], foot[(j + 1) % 4], dome[(j + 1) % 4], dome[j]] for j in range(4)] + [dome]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.0, 0.2)]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# By the corners of the rings: 0 the middle of the back, 4 the widest point, 7 the middle of the belly.
SCALE = ([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0], [(170, 187, 202), (190, 207, 221), (218, 236, 251), (229, 244, 255), (222, 240, 255), (218, 238, 255), (218, 238, 255)])
NET = ([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0], [(82, 95, 109), (92, 106, 121), (112, 128, 144), (128, 145, 161), (136, 156, 174), (144, 166, 186), (168, 189, 208)])
CELL = 6        # texels from one scale to the next


def smooth(t):
    return t * t * (3 - 2 * t)


def line(d, y, points, half, soft):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def scaled(d, k, colour, net, strength=1.0):
    """Scales as a net of crisp diamonds, each lighter towards its rear edge."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    s, t = (xs + ys) % CELL, (xs - ys) % CELL
    row, column = (xs + ys) // CELL, (xs - ys) // CELL
    edge = (s == 0) | (t == 0)
    colour = colour * (0.86 + 0.030 * np.minimum(s + t, 8) / 1.7 + 0.07 * (paintkit.cell_random(row, column, 3) - 0.5))[..., None]
    dark = np.where((s == 0) & (t == 0), 0.95, 0.60) * edge * strength
    return mix(colour, net, np.clip(dark, 0, 1))


MOUTH = [(0.8, -0.68), (3.3, -1.42), (7.0, -2.24), (14.2, -2.95)]
CROWN = ([7.0, 8.4, 11.0, 14.5, 18.0, 20.5, 22.0], [1.55, 1.15, 1.35, 1.60, 1.30, 0.95, 0.9])   # lower edge of the scaly crown


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    # Trunk: cool bright silver, every scale with a slightly darker edge.
    base = ramp(k, *SCALE)
    base = mix(base, (158, 178, 198), 0.25 * step(0.35, 0.75, noise(d * 0.22, k * 0.9, 5)) * step(4.6, 3.0, k))
    base = mix(base, (204, 224, 242), 0.30 * step(0.45, 0.8, noise(d * 0.17 + 9, k * 0.8, 6)) * step(1.5, 3.0, k))
    trunk = scaled(d, k, base, ramp(k, *NET), 0.45)
    # A dark line along the flank, on the lateral line.
    along = np.interp(d, [22, 30, 45, 60, 85], [1.5, 1.2, 0.7, 0.2, 0.4])
    trunk *= (1 - 0.13 * step(0.62, 0.30, np.abs(y - along)) * step(22, 26, d) * (k > 1.5))[..., None]
    # A little duskier up to the last joint, behind which the narrower tail root gets less light; the scales end in a dark blue-grey patch that begins softly.
    trunk *= (1 - 0.08 * step(62, JOINTS[2], d) * (d < JOINTS[2]))[..., None]
    rim = np.interp(np.clip(y, -6.3, 4.75), [q for _, q in FLESH[::-1]], [p for p, _ in FLESH[::-1]])
    patch = smooth(step(4.8, 0.0, rim - d + 1.6 * (noise(d * 0.9, y * 0.9, 8) - 0.5)))
    trunk = mix(trunk, (78, 92, 110), 0.72 * patch)
    # Shadow behind the gill cover, and pale skin at the root of the pectoral fin.
    behind = ring - (GILL_RING + 1)
    trunk *= (1 - 0.12 * step(0.30, 0.02, behind) * step(1.6, 2.4, k) * step(6.8, 6.0, k))[..., None]

    # Head: silvery grey-blue, about a third darker than the body, the crown scaled like the back.
    head = ramp(k, [0.0, 1.0, 2.0, 3.0, 4.0, 4.4, 5.0, 6.0, 7.0], [(132, 149, 164), (138, 156, 171), (150, 169, 184), (158, 178, 194), (164, 184, 200), (150, 170, 186), (176, 194, 208), (178, 196, 210), (182, 199, 212)])
    head = mix(head, (196, 214, 227), 0.55 * step(0.50, 0.80, noise(d * 0.95, y * 0.95, 11)) * step(1.5, 2.5, k) * step(5.0, 4.5, k))
    head = mix(head, (98, 116, 134), 0.55 * step(0.50, 0.22, noise(d * 0.65 + 5, y * 0.8, 12)) * step(1.5, 2.5, k) * step(5.2, 4.6, k))
    snout = step(7.6, 6.6, d) * (k < 4.05)
    head = mix(head, (116, 133, 148), 0.45 * snout)
    head = mix(head, (190, 206, 216), 0.55 * step(1.9, 0.9, d) * (k < 4.05))        # the clear tip of the snout
    # The gill cover is smudged darker; pale struts of bone cross the cheek.
    cover = step(13.5, 17.0, d + 0.25 * (y + 2)) * step(22.5, 19.0, d) * step(1.5, 2.2, k) * step(5.8, 4.8, k) * (0.45 + 0.75 * noise(d * 0.55, y * 0.7, 14))
    head = mix(head, (84, 101, 119), 0.56 * cover)
    for points, tone, half in (([(12.0, 0.3), (15.0, -1.0), (17.6, -3.4)], (76, 92, 110), 0.20), ([(12.6, 1.1), (16.6, -0.1), (20.2, -2.9)], (76, 92, 110), 0.20),
                               ([(12.9, 0.5), (15.9, -0.8), (18.6, -3.3)], (214, 229, 240), 0.16), ([(9.0, -0.7), (11.6, -0.9), (13.6, -2.2)], (208, 224, 236), 0.16)):
        head = mix(head, tone, 0.62 * line(d, y, points, half, 0.16) * (k > 1.6) * (k < 5.5))
    head = mix(head, (206, 222, 234), 0.35 * step(GILL_RING - 0.13, GILL_RING - 0.05, ring) * step(2.0, 2.6, k) * step(6.6, 6.0, k))   # rim of the gill cover
    crown_edge = np.interp(d, *CROWN)
    crown = step(-0.12, 0.12, y - crown_edge) * (d > 7.0) * (k < 4)
    scaly = scaled(d, k, ramp(k, [0, 1, 2, 3], [(164, 181, 196), (182, 199, 213), (214, 229, 240), (228, 241, 249)]), np.array([104, 119, 134.0]), 0.42)
    scaly *= (1 - 0.16 * step(9.5, 7.2, d))[..., None]
    head = mix(head, scaly, crown)
    head = mix(head, (92, 108, 124), 0.45 * step(0.42, 0.10, np.abs(y - crown_edge + 0.30)) * (d > 8.0) * (k < 4) * (1 - crown))
    # The slit of the mouth and the pale rail of the lower jaw below it.
    slit = (k > 4.0) & (k < 5.0) & (d < 14.6)
    head = np.where(slit[..., None], np.array([30, 37, 46.0]), head)
    jaw = step(5.0, 5.05, k) * step(5.75, 5.35, k) * step(15.2, 13.0, d)
    head = mix(head, (240, 248, 250), 0.88 * jaw)
    head = mix(head, (78, 92, 108), 0.55 * step(0.30, 0.0, 4.0 - k) * (k <= 4.0) * step(15.0, 13.5, d) * step(1.2, 2.0, d))
    away = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (70, 84, 98), 0.5 * step(1.9, 1.35, away) * (k > 2))
    # The colour of the head runs out into that of the body, on both sides of the edge of the gill cover.
    into = smooth(step(18.6, 26.0, d + 2.0 * (noise(d * 0.7, y * 0.8, 15) - 0.5)))
    colour = mix(head, trunk, into)
    return np.clip(colour, 14, 253)


def paint_eye(attrs):
    """A black speck in a thin silvery ring, with one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(radius, [0.0, 0.62, 0.72, 1.0, 1.3], [(10, 12, 16), (10, 12, 16), (104, 118, 126), (84, 98, 108), (40, 48, 58)])
    return np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.24)) < 0.14)[..., None], (226, 236, 238), colour), np.ones(radius.shape, bool)


def paint_fin(m, root=(186, 212, 232), ragged=0.0, seed=0):
    """Clear whitish membrane with faint rays. The texture can only be cut out, so clear means pale and bluish."""
    colour = ramp(m.along, [0.0, 0.18, 0.55, 1.0], [root, (198, 224, 244), (205, 230, 250), (213, 236, 254)])
    colour = mix(colour, (238, 250, 255), 0.45 * (m.ray < 0.13))
    tip = 1 - ragged * step(0.25, 0.5, np.abs(m.across - 0.5) * -1 + 0.5) * (0.5 + paintkit.cell_random(m.cell, 0 * m.cell, seed))
    return colour, m.inside & (m.along <= tip)


def paint_rays(attrs):
    """Bluish white, ringed finely by the joints of the ray, whiter towards the tips."""
    share, texel, across = attrs[..., 0], attrs[..., 1], attrs[..., 2]
    colour = ramp(share, [0.0, 0.3, 0.9, 1.0], [(212, 233, 250), (222, 240, 253), (230, 245, 255), (238, 249, 255)])
    colour = colour * (1 - 0.03 * (texel % 8 < 1))[..., None]
    return colour * (1 - 0.05 * ((across < 0.2) | (across > 0.8)))[..., None], np.ones(share.shape, bool)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_skin(mask, attrs)[mask], True
    x, y = LAYOUT["gills"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (126, 143, 158), True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_eye(attrs)[0][mask], True
    mask, attrs = paintkit.bake(faces, "rays", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_rays(attrs)[0][mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    for name, more in (("caudal", dict(root=(122, 139, 156))), ("dorsal", {}), ("anal", {}), ("pelvic", dict(ragged=0.22, seed=4)), ("pectoral", dict(ragged=0.26, seed=7))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = paint_fin(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), **more)
        if name == "caudal":        # no gap between the lower lobe and the long ray along its front edge
            gap = ~fin_alpha & (attrs[..., 1] < -14) & (attrs[..., 1] > -24) & (attrs[..., 0] > 80) & (attrs[..., 0] < 84.6)
            fin_colour[gap], fin_alpha[gap] = (205, 230, 250), True
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

BONES = ("body", "rear", "tail", "caudal_fin")


def wave(clip, amplitudes, lags, shape=lambda phase, lag: animkit.sine(phase, 1, lag)):
    """A wave running down the whole body. Given is how far each part turns from the way the fish is heading, in
    degrees, and how late; each bone turns by the difference to the one before it."""
    def turned(i, phase):
        return amplitudes[i] * shape(phase, lags[i])
    for i, bone in enumerate(BONES):
        clip.rotate(bone, lambda phase, i=i: (0, turned(i, phase) - (turned(i - 1, phase) if i else 0.0), 0))
    return clip


def planted(pivot, foot, moved):
    """The rotation about `pivot` that leaves `foot` where it is while the whole fish is shifted by `moved`, in the
    degrees of the animation file. The shifts are so small that the length of the ray does not matter."""
    ray = np.subtract(foot, pivot)
    wanted = unit(ray - moved)
    angles = np.zeros(2)            # about X and Z

    def turned(angles):
        x, z = angles
        y1, z1 = ray[1] * np.cos(x) - ray[2] * np.sin(x), ray[1] * np.sin(x) + ray[2] * np.cos(x)
        return unit([ray[0] * np.cos(z) - y1 * np.sin(z), ray[0] * np.sin(z) + y1 * np.cos(z), z1])
    for _ in range(6):
        miss = (wanted - turned(angles))[[0, 2]]
        slope = np.stack([(turned(angles + step) - turned(angles))[[0, 2]] / 1e-5 for step in np.eye(2) * 1e-5], axis=1)
        angles += np.linalg.solve(slope, miss)
    return -np.degrees(angles[0]), 0.0, np.degrees(angles[1])


def animations():
    clips = {}
    level = -np.degrees(TILT)       # swimming, it is level

    # Standing on its rays: only the pectoral fins feel the current, and the body sways by a hair over its planted feet.
    idle = animkit.Clip(6.0, 24)
    sway = lambda phase: np.array([0.030 * animkit.sine(phase, 1), 0.0, 0.022 * animkit.sine(phase, 1, 70)])
    idle.track("root", "position", lambda phase: sway(phase) * (-1, 1, 1))
    pelvic, caudal = pelvic_path(), caudal_path()
    for side, sign in (("right", 1), ("left", -1)):
        hip, foot = (np.array(in_game(point * (sign, 1, 1))) for point in (pelvic[0], pelvic[-1]))
        idle.rotate(f"pelvic_{side}", lambda phase, a=hip, b=foot: planted(a, b, sway(phase)))
        lag = 0 if sign > 0 else 75
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (-3 + 6 * animkit.sine(phase, 1, l), 0, s * (-4 + 6 * animkit.sine(phase, 1, l + 50))))
        idle.rotate(f"pectoral_{side}_ray", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 1, l + 60), 0, s * 5 * animkit.sine(phase, 1, l + 115)))
    knee, foot = (np.array(in_game(point)) for point in (caudal[3], caudal[-1]))
    idle.rotate("caudal_ray", lambda phase: planted(knee, foot, sway(phase)))
    clips["idle"] = idle

    def trail(clip, pelvic, caudal, wag, lags):
        """Lets the long rays stream behind: the angles by which hip, ray and tip turn back, and how far they wave."""
        for side, sign in (("right", 1), ("left", -1)):
            for bone, back, swing, lag in zip((f"pelvic_{side}", f"pelvic_{side}_ray", f"pelvic_{side}_ray_tip"), pelvic, wag, lags):
                clip.rotate(bone, lambda phase, s=sign, b=back, w=swing, l=lag: (b + w * animkit.sine(phase, 1, l + 40 * s), 0.8 * w * animkit.sine(phase, 1, l), 0))
        for bone, back, swing, lag in zip(("caudal_ray", "caudal_ray_tip"), caudal, wag[1:], lags[1:]):
            clip.rotate(bone, lambda phase, b=back, w=swing, l=lag: (b, 1.3 * w * animkit.sine(phase, 1, l + 90), 0))

    # Swimming unhurriedly, a little more than one beat a second, the rays trailing.
    swim = wave(animkit.Clip(0.8333, 20), (3.5, 8.0, 14.0, 21.0), (0, 65, 125, 180))
    swim.hold("root", "rotation", (level, 0, 0))
    trail(swim, (38, 10, 9), (28, 15), (3, 5, 8), (60, 130, 200))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (-34 + 3 * animkit.sine(phase, 1, 30), 0, s * (-62 + 5 * animkit.sine(phase, 1, 90))))
        swim.rotate(f"pectoral_{side}_ray", lambda phase, s=sign: (-10 + 4 * animkit.sine(phase, 1, 90), 0, s * (4 + 7 * animkit.sine(phase, 1, 170))))
    clips["swim"] = swim

    # Fleeing: three and a half beats a second, all fins folded, the rays straight behind.
    dart = wave(animkit.Clip(0.2857, 12), (5.0, 11.0, 19.0, 28.0), (0, 60, 118, 170))
    dart.hold("root", "rotation", (level, 0, 0))
    trail(dart, (62, 10, 5), (44, 12), (1.5, 3, 5), (60, 130, 200))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (-66, 0, sign * -8))
        dart.rotate(f"pectoral_{side}_ray", lambda phase, s=sign: (-10, 0, s * 4 * animkit.sine(phase, 1, 90)))
    dart.hold("dorsal_fin_1", "scale", (1, 0.55, 1))
    clips["dart"] = dart

    # Out of the water, on its side: two beats and a pause, the rays limp on the ground.
    flop = animkit.Clip(1.4, 28)
    ground = (OUTLINE.columns["w"].max() - LEVEL) * UNIT

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 0.24 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -14), ("tail", -17), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pelvic_{side}", lambda phase, s=sign: (58, s * 13 - 5 * curl(phase), 0))
        flop.rotate(f"pelvic_{side}_ray", lambda phase: (8, 5 * curl(phase - 0.05), 0))
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (-58, s * 8, s * 2 + 4 * curl(phase)))
        flop.hold(f"pectoral_{side}_ray", "rotation", (-14, 0, 0))
    # The ray of the tail stays flat on the ground when the tail strikes down, and is dragged up with it otherwise.
    flop.rotate("caudal_ray", lambda phase: (22, 44 * min(0.0, curl(phase)) + 14 * max(0.0, curl(phase)), 0))
    flop.rotate("caudal_ray_tip", lambda phase: (12, 14 * max(0.0, curl(phase)), 0))
    flop.hold("dorsal_fin_1", "scale", (1, 0.7, 1))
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
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs.max(axis=0)}"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        low, high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", high - low, "eye", EYE_SIZE, {name: fin.size(DENSITY).tolist() for name, fin in fin_parts.items()})
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1.5, 0.4)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
