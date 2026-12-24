"""Payara (Hydrolycus scomberoides): model, texture and animations.

    python tools/species/payara.py            writes the three asset files
    python tools/species/payara.py --layout   writes a texture that shows the layout instead

An adult of 50 cm total length at real size: 16 units to the block, so 8 units from the tip of the lower jaw to
the tips of the tail. The shape is stated in percent of the total length, as measured in two photographs taken
exactly from the side: d behind the tip of the jaw, x from the plane of symmetry, y above the line from that tip to
the middle of the tail. Greatest depth 27 % at a third of the length, head 20 %, tail stalk 7 %, dorsal fin from 54 %,
anal fin from 60 to 84 %, pectoral fins 30 % long.

The mouth rises so steeply that rings across the body cannot hold it. The first ring of the skin is therefore the
rim of the mouth itself: down along the upper lip to the corner of the mouth, then across the throat.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "payara"
WIDTH, HEIGHT = 512, 256
DENSITY = 58        # texels per unit: a texel is about one millimetre of fish
EYE_DENSITY = 100
LENGTH = 8.0
PERCENT = LENGTH / 100
BASE = 1.576        # height of the line that y is measured from; it puts the breast at 0.2


def z(d):
    """Place along the body of a point d percent behind the snout."""
    return d * PERCENT - LENGTH / 2


def h(y):
    return BASE + y * PERCENT


def at(d, x, y):
    return np.array([x * PERCENT, h(y), z(d)])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (13.0, 4.6, -14.9, 4.90),
    (18.0, 6.3, -16.1, 5.35),
    (22.0, 7.5, -16.8, 5.70),
    (30.0, 9.2, -17.2, 5.95),
    (41.0, 9.75, -16.8, 5.75),
    (52.0, 9.45, -15.1, 5.05),
    (60.5, 8.35, -11.3, 4.15),
    (70.0, 6.60, -7.70, 3.10),
    (80.0, 4.60, -4.30, 2.10),
    (87.5, 3.55, -3.25, 1.40),
    (92.0, 3.60, -3.30, 1.10),
])
# Height of the widest points.
FLANK = ([18.0, 30.0, 41.0, 52.0, 60.5, 70.0, 80.0, 87.5], [-6.3, -5.4, -4.6, -3.7, -2.4, -1.1, 0.0, 0.2])
JOINTS = (52.0, 80.0, 87.5)         # body | rear | tail | caudal fin
AXIS = 0.15                         # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. The breast narrows to a keel.
BODY_SHAPE = [(0.32, 0.026), (0.610, 0.112), (0.820, 0.255), (0.960, 0.430), (1.00, 0.590), (0.88, 0.800), (0.50, 0.950)]
TAIL_SHAPE = [(0.38, 0.040), (0.680, 0.140), (0.870, 0.290), (0.980, 0.430), (1.00, 0.550), (0.90, 0.770), (0.52, 0.940)]
POINTS = 9      # of a half ring
WIDEST = 5      # index of the widest point, where the texture is anchored; on the first ring the corner of the mouth

# The head, ring by ring: d, x and y of every point. Between points 3 and 4 lies the flat that carries the eye.
HEAD = [
    # rim of the mouth
    [(0.8, 0.0, 0.5), (0.9, 0.95, 0.4), (1.35, 1.65, -0.5), (2.2, 2.25, -2.2), (4.0, 3.0, -5.2), (7.9, 3.8, -10.7), (8.9, 3.35, -12.1), (9.4, 1.9, -13.1), (9.7, 0.0, -13.4)],
    # in front of the eye
    [(2.4, 0.0, 2.15), (2.5, 1.05, 2.05), (2.8, 1.9, 1.75), (3.4, 2.55, 1.0), (4.9, 3.35, -3.9), (9.0, 4.25, -9.3), (9.9, 3.80, -11.7), (10.4, 2.1, -13.3), (10.6, 0.0, -13.75)],
    # behind the eye
    [(10.0, 0.0, 3.45), (10.0, 1.4, 3.35), (10.0, 2.55, 2.95), (10.0, 3.35, 2.0), (10.3, 4.50, -3.2), (11.4, 5.00, -7.2), (11.4, 4.40, -10.9), (11.3, 2.4, -13.5), (11.3, 0.0, -14.1)],
    # edge of the preopercle, then the crease behind it
    [(13.0, 0.0, 4.55), (13.1, 1.6, 4.40), (13.2, 2.95, 3.85), (13.4, 3.85, 2.6), (13.9, 5.05, -2.4), (13.7, 5.35, -6.6), (12.8, 4.75, -10.4), (12.2, 2.6, -13.8), (12.0, 0.0, -14.45)],
    [(14.0, 0.0, 4.90), (14.1, 1.7, 4.75), (14.3, 3.10, 4.10), (14.5, 3.95, 2.7), (15.0, 4.75, -2.4), (14.8, 5.05, -6.6), (13.8, 4.50, -10.6), (13.0, 2.6, -14.0), (12.7, 0.0, -14.65)],
    # rear edge of the gill cover
    [(16.4, 0.0, 5.75), (16.5, 1.8, 5.60), (16.8, 3.40, 4.85), (17.4, 4.40, 3.1), (19.4, 5.40, -2.4), (19.6, 5.65, -6.3), (17.8, 5.10, -10.7), (14.8, 2.9, -14.5), (13.6, 0.0, -15.05)],
]
STEP = (0.0, 0.0, 0.10, 0.40, 0.55, 0.55, 0.45, 0.15, 0.0)  # how far the gill cover stands out from the shoulder

PREOPERCLE, GILL_RING = 3, 5
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 10, 13, 14
EYE = dict(d=6.7, y=-0.75, radius=0.204)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself: the clear lid that covers its edge
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The lower jaw, ring by ring from its tip to the hinge: floor of the mouth, lip, side, lower side, keel.
JAW = [
    [(1.3, 0.0, -0.9), (0.78, 1.02, 0.28), (0.15, 1.05, -1.0), (0.0, 0.60, -1.45), (0.0, 0.0, -1.55)],
    [(2.7, 0.0, -3.6), (2.12, 2.34, -2.30), (1.00, 2.25, -3.9), (0.65, 1.35, -4.55), (0.55, 0.0, -4.75)],
    [(4.7, 0.0, -7.0), (3.98, 3.12, -5.32), (2.95, 3.05, -7.1), (2.50, 1.85, -7.9), (2.35, 0.0, -8.1)],
    [(8.0, 0.0, -11.3), (7.95, 3.92, -10.80), (7.05, 3.65, -11.75), (6.65, 2.15, -12.4), (6.50, 0.0, -12.65)],
    [(9.2, 0.0, -11.6), (8.6, 3.72, -10.9), (9.2, 3.46, -12.2), (9.7, 2.0, -13.25), (10.0, 0.0, -13.6)],
]
JAW_PIVOT = at(8.6, 0, -11.2)
GAPE = 42           # degrees of a full bite: these fish open their mouth very wide
# The fangs stand at the tip of the lower jaw and run up and back into two sheaths in the snout.
FANG_ROOT, FANG_BEND, FANG_TIP = at(1.35, 0.72, -0.75), at(3.65, 0.80, 0.65), at(5.90, 0.86, 1.40)
FANG_WIDTH = 0.040
# Rows of small teeth: roots and height, from the front to the corner of the mouth.
UPPER_TEETH = [(at(1.2, 1.35, -0.35), 1.5), (at(3.9, 2.75, -5.2), 1.0), (at(7.4, 3.5, -10.3), 0.6)]
LOWER_TEETH = [(at(1.1, 1.05, -0.9), 1.9), (at(4.0, 2.72, -5.9), 1.3), (at(7.4, 3.45, -10.8), 0.6)]
TOOTH_ROOM, TOOTH_RUN = 10, 74

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (430, 2), "pectoral": (2, 152), "anal": (160, 152), "dorsal": (296, 152), "pelvic": (2, 194), "adipose": (372, 232),
          "jaw": (372, 152), "eye": (372, 182), "upper_teeth": (2, 220), "lower_teeth": (2, 232), "palate": (450, 152), "gills": (490, 152), "fang": (490, 162)}
INSIDE = (36, 40)  # texels of the palate, across and along
PATCH = 6          # side of the plain patches


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    shape = [(0.0, 0.0), *shape, (0.0, 1.0)]
    widest = shape[WIDEST][1]
    return np.array([at(d, fx * OUTLINE("w", d), np.interp(fy, [0, widest, 1], [OUTLINE("top", d), np.interp(d, *FLANK), OUTLINE("bot", d)])) for d, (fx, fy) in zip(ds, shape)])


def rings():
    head = [np.array([at(*point) for point in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([np.array(STEP) * PERCENT, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.006, 0)], axis=1)
    # the scaly flesh of the tail stalk ends in a rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = h(AXIS) + (end[:, 1] - h(AXIS)) * 1.04
    end[:, 2] += (0.14, 0.19, 0.26, 0.31, 0.33, 0.33, 0.28, 0.20, 0.14)
    return [
        *head,
        shoulder,
        section([21.5, 21.5, 22.0, 23.2, 24.6, 24.6, 23.0, 20.5, 19.0], BODY_SHAPE),
        section(30, BODY_SHAPE),
        section(41, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(60.5, BODY_SHAPE),
        section(70, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


class DrawnFin(Fin):
    """A fin whose sheet has a given outer edge, one point for each column. The long lobes of the tail run
    almost along their own outline, where the sheet that Fin works out would reach far beyond them."""

    def __init__(self, rays, columns, edge, embed):
        super().__init__(rays, columns, embed=embed)
        self.outer[self.columns] = edge
        every = np.concatenate([self.inner[self.columns], self.outer[self.columns]])
        self.low, self.high = every.min(axis=0), every.max(axis=0)


DORSAL_START, DORSAL_END = 53.8, 59.8
ANAL_START, ANAL_END = 60.2, 83.6
ADIPOSE_START, ADIPOSE_END = 81.3, 83.2


def fins():
    """The fins in their own planes, in units. For the fins on the midline that plane is (behind the snout, y)."""
    def flat(points):
        return [(d * PERCENT, h(y)) for d, y in points]
    back, belly = (lambda d: (d * PERCENT, h(OUTLINE("top", d)))), (lambda d: (d * PERCENT, h(OUTLINE("bot", d))))

    # Short and pointed, leaning far back, with a hollow rear edge.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.4], np.linspace(DORSAL_START + 1.0, DORSAL_END, 9)])
    tips = [*flat([(57.2, 13.9), (61.4, 18.2)]), *along_contour(flat([(64.4, 20.1), (65.5, 19.9), (64.5, 16.6), (64.0, 13.2), (64.6, 10.3)]), 9)]
    dorsal = [(back(b), tuple(t)) for b, t in zip(bases, tips)]
    # Long and low: a short lobe in front, then a hem of even height.
    bases = np.linspace(ANAL_START, ANAL_END, 25)
    tips = [*flat([(62.4, -13.7), (64.6, -15.1)]), *along_contour(flat([(66.6, -15.4), (68.6, -14.2), (71.5, -12.3), (76.0, -9.9), (81.0, -7.7), (86.4, -5.0)]), 23)]
    anal = [(belly(b), tuple(t)) for b, t in zip(bases, tips)]
    adipose = [(back(ADIPOSE_START), *flat([(82.2, 5.5)])), (back(81.9), *flat([(83.6, 6.5)])), (back(82.5), *flat([(85.2, 6.5)])), (back(ADIPOSE_END), *flat([(85.4, 5.2)]))]

    # Tail fin: broad, its rear edge only a little hollow, the lower lobe the larger one. The outermost rays are the
    # short stiff ones of the front edge.
    def lobe(s, tall):
        edge = along_contour([(97.4, 0.0), (97.6, 0.30 * tall), (98.4, 0.60 * tall), (99.6, 0.80 * tall), (100.0, 0.90 * tall), (99.3, 0.985 * tall)], 9)
        return [(d, AXIS + s * y) for d, y in (*edge, (97.2, 0.985 * tall), (94.2, 0.85 * tall), (91.4, 0.61 * tall))]
    tips = flat(lobe(-1, 11.6)[:0:-1] + lobe(1, 10.2))
    caudal = [((88.4 * PERCENT, h(AXIS + 3.1 * s)), t) for s, t in zip(np.linspace(-1, 1, len(tips)), tips)]
    sheet = flat([(89.0, -6.3), (94.0, -11.4), (100.5, -12.0), (99.4, -7.0), (98.0, AXIS), (99.4, 6.6), (100.5, 10.9), (94.0, 10.3), (89.0, 6.3)])

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is a long pointed wing.
    tips = along_contour([(2.42, 0.10), (2.16, -0.06), (1.72, -0.24), (1.24, -0.36), (0.82, -0.38), (0.50, -0.29)], 15)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.135, -0.135, 15), tips)]
    tips = along_contour([(1.20, 0.10), (1.14, 0.03), (0.88, -0.12), (0.60, -0.20), (0.36, -0.20)], 9)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.075, -0.075, 9), tips)]
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 10], embed=0.12),
        "anal": Fin(anal[::-1], [0, 8, 17, 22, 24], embed=0.10),
        "adipose": Fin(adipose, [0, 3], embed=0.06),
        "caudal": DrawnFin(caudal, [0, 2, 4, 8, 11, 14, 18, 20, 22], sheet, embed=0.10),
        "pectoral": Fin(pectoral, [0, 4, 9, 14], embed=0.10),
        "pelvic": Fin(pelvic, [0, 3, 8], embed=0.08),
    }


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = at(20.6, 4.75, -9.3)
PECTORAL_ALONG = unit([0.44, -0.10, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.75, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = at(33.0, 1.7, -16.3)
PELVIC_ALONG = unit([0.26, -0.38, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, -0.60, 0]), PELVIC_ALONG))


def shades(points):
    """How bright the game draws a face, averaged over the fish facing all ways."""
    a, b, c = (np.asarray(points[i], float) for i in (0, 1, 2))
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal)
    normal *= np.sign(normal[0]) or 1.0
    result = []
    for turn in np.radians([0, 90, 180, 270]):
        lights = [np.array([l[0] * np.cos(turn) + l[2] * np.sin(turn), l[1], l[2] * np.cos(turn) - l[0] * np.sin(turn)]) / 1.2369 for l in ((0.2, 1.0, -0.7), (-0.2, 1.0, 0.7))]
        result.append(min(1.0, 0.4 + 0.6 * sum(max(0.0, float(normal @ l)) for l in lights)))
    return float(np.mean(result))


def unrolled():
    return Loft(rings(), DENSITY, anchor=WIDEST)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: at(d, 0, (OUTLINE("top", d) + OUTLINE("bot", d)) / 2)
    model.bone("root", None, at(50, 0, -3))
    body = model.bone("body", "root", at(33, 0, -3))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_2", "rear", at(DORSAL_START, 0, OUTLINE("top", DORSAL_START)))
    model.bone("anal_fin", "rear", at(ANAL_START, 0, OUTLINE("bot", ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = unrolled()
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    slit = patch("gills")
    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i == GILL_RING:                 # the step behind the edge of the gill cover
            if k > 1:                      # on the back it has no height
                mesh.add(points, slit, outward=(0, 0, 1), island="gills")
        else:
            centre = (0.0, float(np.mean([(ring[k, 1] + ring[k + 1, 1] + ring[:, 1].min() + ring[:, 1].max()) / 4 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.3 if i == 0 else 0))
            skin(mesh, points, flat, attrs, side, centre)

    # The uneven edge of the scales on the tail leaves a slit through which one would look into the fish from behind.
    stalk, end = loft.rings[FIRST_CAUDAL], loft.rings[-1]
    for side in (1, -1):
        plug = [(0.30 * stalk[j] + 0.70 * end[j]) * (side * (0 < n < 3), 1, 1) for n, j in enumerate((0, 3, 6, 8))]
        caudal.add(plug, [0.45 * loft.flat[FIRST_CAUDAL][j] + 0.55 * loft.flat[-1][j] + corner for j in (0, 3, 6, 8)], outward=(0, 0, 1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint
    # bends. It is nearly as wide as the skin over it, or it would catch the light at another angle.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 + 0.27 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.90, 0.955, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sleeve.flat = [loft.flat[index] - (reach * DENSITY, 0), loft.flat[index]]
        sectors = range(1, POINTS - 2) if index == FIRST_CAUDAL else None  # at the slender end back and belly hardly open
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=sectors):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    add_palate(body, loft.rings[0])
    far_jaw = add_jaw(jaw)
    add_teeth(body, jaw)
    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, -LENGTH / 2), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("adipose", "tail"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    # The skin starts at the rim of the mouth, so nothing of it lies before the mouth; the jaw has a simple version of its own.
    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=WIDEST, eye=far_eye, keep=("caudal", "adipose", "palate"), tolerance=FAR_TOLERANCE)
    model.far["jaw"] = far_jaw
    return model, parts


FAR_TOLERANCE = 0.010


def patch(name):
    x, y = LAYOUT[name]
    return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]


def inside_mouth(points):
    """Texture of the inside of the mouth, seen from the front: the middle at the left, the snout at the top."""
    x, y = LAYOUT["palate"]
    return [(x + 1 + (INSIDE[0] - 2) * np.clip(abs(p[0]) / (4.0 * PERCENT), 0, 1), y + 1 + (INSIDE[1] - 2) * np.clip((h(0.6) - p[1]) / (14.2 * PERCENT), 0, 1)) for p in points]


def add_palate(body, rim):
    """The hollow of the mouth: from its rim back to a fold in the middle. Its foot, which shows below the hinge of an open jaw, lies in the shade."""
    front, deep, throat = at(3.6, 0, -1.6), at(8.6, 0, -6.0), at(10.0, 0, -11.6)
    for side in (1, -1):
        for corners in ([rim[0], rim[1], rim[2], front], [rim[2], rim[3], deep, front], [rim[3], rim[4], deep], [rim[4], rim[5], throat, deep]):
            points = [p * (side, 1, 1) for p in corners]
            body.add(points, inside_mouth(corners), outward=(0, -0.3, -1), island="palate")
        for corners in ((5, 6), (6, 7, 8)):
            body.add([p * (side, 1, 1) for p in (*rim[list(corners)], throat)], patch("gills")[:len(corners) + 1], outward=(0, -0.3, -1), island="gills")


def add_jaw(jaw):
    """A trough of its own, so that the mouth can open. Returns the simple jaw seen from afar."""
    shape = [np.array([at(*point) for point in ring]) for ring in JAW]
    along = np.cumsum([0.0] + [np.linalg.norm(b[1:4].mean(axis=0)[1:] - a[1:4].mean(axis=0)[1:]) for a, b in zip(shape, shape[1:])])
    x0, y0 = LAYOUT["jaw"]
    flat, attrs = [], []
    for s, ring in zip(along, shape):
        around = np.concatenate([[0.0, 0.0], np.cumsum(np.linalg.norm(np.diff(ring[1:], axis=0), axis=1))])
        flat.append([(x0 + 1 + s * DENSITY, y0 + 1 + v * DENSITY) for v in around])
        attrs.append([(s / along[-1], j, *point) for j, point in enumerate(ring)])

    def face(mesh, corners, side, **way):
        points = [shape[i][j] * (side, 1, 1) for i, j in corners]
        if any(j == 0 for _, j in corners):
            mesh.add(points, inside_mouth([(p[0] * 0.6, h(-6 - 4 * i), 0) for p, (i, _) in zip(points, corners)]), island="palate", **way)
        else:
            mesh.add(points, [flat[i][j] for i, j in corners], island="jaw", attrs=[attrs[i][j] for i, j in corners], mirrored=side < 0, **way)

    for side in (1, -1):
        for i in range(len(shape) - 1):
            centre = (shape[i][0] + shape[i + 1][0]) / 2
            for j in range(4):
                if j == 0:
                    if i < 3:
                        face(jaw, [(i, 0), (i + 1, 0), (i + 1, 1), (i, 1)], side, outward=(0, 0.6, 0.8))
                else:
                    face(jaw, [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)], side, inside=centre)
        # the blunt tip
        tip = [(p * (side, 1, 1)) for p in shape[0]]
        jaw.add([tip[0], tip[1], tip[2]], [flat[0][1], flat[0][1], flat[0][2]], outward=(0, 1, 0.2), island="jaw", mirrored=True)
        jaw.add([tip[0], tip[2], tip[3], tip[4]], [flat[0][1], flat[0][2], flat[0][3], flat[0][4]], outward=(0, 1, -0.4), island="jaw", mirrored=True)

    far = Mesh()
    for side in (1, -1):
        for a, b in ((0, 2), (2, 4)):
            for j, m in ((1, 2), (2, 4)):
                face(far, [(a, j), (b, j), (b, m), (a, m)], side, inside=(shape[a][0] + shape[b][0]) / 2)
    return far


def add_teeth(body, jaw):
    # The two fangs: slender, three-sided and curved.
    u, v = LAYOUT["fang"]
    for side in (1, -1):
        rows = []
        for point, share in ((FANG_ROOT, 1.0), (FANG_BEND, 0.68)):
            r = FANG_WIDTH * share
            rows.append([point + r * np.array(o) for o in ((1.0, -0.2, 0.3), (-1.0, -0.2, 0.3), (0.0, 0.8, -0.9))])
        for j in range(3):
            m = (j + 1) % 3
            jaw.add([p * (side, 1, 1) for p in (rows[0][j], rows[0][m], rows[1][m], rows[1][j])], [(u + 1, v + 1), (u + 5, v + 1), (u + 5, v + 12), (u + 1, v + 12)],
                    inside=(FANG_ROOT + FANG_BEND) / 2 * (side, 1, 1), island="fang")
            jaw.add([p * (side, 1, 1) for p in (rows[1][j], rows[1][m], FANG_TIP)], [(u + 1, v + 12), (u + 5, v + 12), (u + 3, v + 22)],
                    inside=(FANG_BEND + FANG_TIP) / 2 * (side, 1, 1), island="fang")
    # The rows of small teeth: bands along the jaws, out of which the alpha of the texture cuts them.
    for name, mesh, roots, way in (("upper_teeth", body, UPPER_TEETH, unit((0, -0.62, -0.78))), ("lower_teeth", jaw, LOWER_TEETH, unit((0, 0.62, 0.78)))):
        x0, y0 = LAYOUT[name]
        run = [0.0, 0.45, 1.0]
        for i in range(len(roots) - 1):
            corners = [(i, 0), (i + 1, 0), (i + 1, 1), (i, 1)]
            points = [roots[j][0] + way * roots[j][1] * PERCENT * end for j, end in corners]
            uvs = [(x0 + 1 + run[j] * (TOOTH_RUN - 2), y0 + 1 + (TOOTH_ROOM - 2) * end) for j, end in corners]
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in points], uvs, outward=(0, 1, 0), island=name, attrs=[(run[j], end) for j, end in corners], mirrored=side < 0)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((1, 3), (2, 3), (2, 4), (1, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = at(EYE["d"], 0, EYE["y"])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    outer, inner = circle(EYE_RIM, -0.016), circle(0.72, 0.040)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
    faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.03)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the back (0) round to the belly (1): grey olive, then bright silver, then white.
BACK_TO_BELLY = ([0.00, 0.07, 0.14, 0.20, 0.26, 0.33, 0.45, 0.60, 0.78, 1.00],
                 [(66, 74, 70), (76, 85, 81), (98, 110, 106), (136, 152, 150), (188, 206, 208), (224, 238, 242), (240, 248, 251), (247, 251, 252), (251, 252, 250), (254, 252, 246)])
INK = (24, 25, 29)
WHITE = (252, 254, 253)
ROW, SCALE = 3, 4          # texels between two rows of scales, and between two scales of a row: they are small


def facet_ease(loft, k, ring, amount):
    """The game shades each facet as a whole. This leads the paint towards the mean of both at every edge
    between two of them, which makes the cross-section look round. One factor for every texel; `amount` None
    leaves them alone, for the skin seen from afar, whose facets are others."""
    if amount is None:
        return np.ones_like(k)
    count = len(loft.rings) - 1
    table = np.ones((count, POINTS - 1))
    for i, n, _, points, _, _ in loft.quads(sides=(1,)):
        if i == GILL_RING:      # the step of the gill cover has a paint of its own, and no height on the back
            continue
        table[i, n] = shades(points) if np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0])) > 1e-6 else shades([points[0], points[2], points[3]])
    segment, sector = np.clip(ring.astype(int), 0, count - 1), np.clip(k.astype(int), 0, POINTS - 2)
    own = table[segment, sector]
    share = k - sector
    before, after = table[segment, np.maximum(sector - 1, 0)], table[segment, np.minimum(sector + 1, POINTS - 2)]
    want = np.where(share < 0.5, own + (before - own) * (0.5 - share), own + (after - own) * (share - 0.5))
    return (want / own) ** (2 * amount)


def line(d, y, points, half, soft=0.20):
    """Strength 0..1 of a line drawn on the side of the fish."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def paint_skin(attrs, loft):
    k, ring, t = (attrs[..., i] for i in (3, 4, 5))
    d, y = (attrs[..., 2] + LENGTH / 2) / PERCENT, (attrs[..., 1] - BASE) / PERCENT
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    colour = ramp(np.clip(t + 0.035 * (noise(d * 0.20, t * 5, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    # The sheen of the silver: turquoise along the upper flank, a breath of lilac below it, in long soft clouds.
    cloud = noise(d * 0.13, t * 5, 2)
    teal, lilac = step(0.16, 0.26, t) * step(0.46, 0.34, t), step(0.40, 0.50, t) * step(0.80, 0.62, t)
    colour *= 1 + (teal * (0.35 + 0.65 * cloud))[..., None] * np.array([-0.075, -0.012, 0.0]) + (lilac * step(0.35, 0.8, cloud))[..., None] * np.array([-0.012, -0.018, 0.0])

    # Fine scales: a bright middle and a little shade along the rear edge.
    row = ys // ROW
    shift = xs + row % 2 * 2
    chance = paintkit.cell_random(shift // SCALE, row, 5)
    rim = np.maximum(1.0 * (shift % SCALE == SCALE - 1), 0.35 * (ys % ROW == 0))
    strength = np.interp(t, [0.0, 0.10, 0.30, 0.55, 0.80, 0.95], [0.06, 0.08, 0.085, 0.045, 0.02, 0.0]) * step(90.0, 84.0, d)
    colour *= (1 - strength * rim + 0.06 * step(0.95, 0.55, t) * (chance - 0.5))[..., None]

    colour *= facet_ease(loft, k, ring, 0.32)[..., None]
    # the lateral line runs almost straight, a little above the middle
    colour = mix(colour, (92, 108, 110), 0.42 * line(d, y, [(21.5, 1.9), (32, 1.7), (50, 1.7), (70, 1.0), (88, 0.3)], 0.10, 0.12))
    # Where fins stand on the body, and the bones of the anal fin that show as a faint edge above it.
    colour *= (1 - 0.20 * (t < 0.012) * (d > DORSAL_START) * (d < DORSAL_END))[..., None]
    colour *= (1 - 0.14 * step(0.95, 1.0, t) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # The base of the tail takes on the colour of the fin.
    colour = mix(colour, (104, 107, 101), 0.88 * step(85.5, 91.0, d) ** 1.5)

    # The black blotch of the shoulder, close behind the upper part of the gill cover, and the shade of the cover itself.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (112, 120, 122), 0.55 * step(0.22, 0.02, behind) * step(1.4, 2.6, k) * step(7.4, 6.2, k))
    ragged = 0.30 * (noise(d * 1.5, y * 1.5, 9) - 0.5)
    blotch = np.hypot((d - 19.9 + 0.22 * (y - 0.4)) / 2.0, (y - 0.5) / 3.0) + ragged
    colour = mix(colour, INK, 0.96 * step(1.08, 0.86, blotch))
    # a second, small one at the lower end of the base of the pectoral fin
    colour = mix(colour, INK, 0.85 * step(1.0, 0.7, np.hypot((d - 22.2) / 1.5, (y + 10.2) / 0.95)))
    return np.where((ring <= GILL_RING)[..., None], paint_head(d, y, k, ring, loft), colour)


def paint_head(d, y, k, ring, loft):
    """Bare bone under thin skin: a dark crown and snout, cheek and gill cover in large plates of polished silver."""
    head = ramp(k, [0.0, 1.0, 2.0, 2.7, 3.2, 3.8, 4.6, 5.4, 6.4, 8.0],
                [(62, 66, 60), (68, 74, 68), (82, 90, 84), (112, 122, 116), (182, 196, 196), (222, 234, 236), (236, 245, 248), (242, 248, 249), (250, 249, 244), (254, 251, 244)])
    head *= (1 + 0.09 * (noise(d * 1.1, y * 1.1, 12) - 0.5))[..., None]
    # the snout is dark down to the lip in front, and paler along the side of the upper jaw
    head = mix(head, (76, 76, 68), 0.85 * step(3.6, 1.9, d - 0.35 * y) * step(-2.6, -0.6, y))
    head *= facet_ease(loft, k, ring, 0.32)[..., None]

    # The upper jaw is a long strap that runs down from the snout to the corner of the mouth.
    strap = [(1.0, 0.2), (1.8, -1.6), (3.2, -4.0), (5.4, -7.2), (8.4, -11.2)]
    away = paintkit.polyline_distance(d, y, strap)[0]
    low = step(-0.6, -2.4, y) * (ring < PREOPERCLE)
    head = mix(head, (232, 222, 196), 0.60 * low * step(1.05, 0.85, away))
    head = mix(head, (138, 142, 132), 0.62 * low * step(0.34, 0.10, np.abs(away - 1.20)))
    head = mix(head, (150, 118, 104), 0.55 * step(0.46, 0.24, away) * step(-0.2, -1.2, y))

    # The bony plates of the cheek, with bluish hollows between them that fan out from below the eye.
    side = step(3.4, 3.9, k) * step(7.0, 6.2, k)
    cheek = side * (ring < PREOPERCLE)
    for seam, strength in (([(5.6, -4.4), (7.6, -8.2), (9.0, -10.2)], 0.42), ([(8.0, -4.6), (9.2, -7.4), (10.0, -9.8)], 0.38), ([(9.9, -3.0), (11.4, -5.4), (11.8, -8.0)], 0.30)):
        head = mix(head, (142, 164, 184), strength * cheek * line(d, y, seam, 0.20, 0.45))
    head = mix(head, WHITE, 0.55 * cheek * step(1.0, 0.3, np.hypot((d - 11.0) / 1.9, (y + 4.4) / 2.6)))
    # relief: a pale brassy rim on the preopercle and the dark crease behind it
    plates = step(2.4, 3.1, k) * step(7.6, 6.8, k)
    head = mix(head, (250, 238, 200), 0.52 * plates * step(2.9, 3.6, k) * step(PREOPERCLE - 0.40, PREOPERCLE - 0.20, ring) * (ring < PREOPERCLE))
    head = mix(head, (92, 102, 104), 0.62 * plates * (ring > PREOPERCLE) * step(PREOPERCLE + 1.10, PREOPERCLE + 0.25, ring))
    # The gill cover: two plates with a seam between them and a soft dusky hem.
    cover = plates * (ring > PREOPERCLE + 1)
    head = mix(head, WHITE, 0.50 * cover * step(1.0, 0.2, np.hypot((d - 17.0) / 1.5, (y + 4.4) / 3.0)))
    head = mix(head, (126, 134, 130), 0.46 * cover * line(d, y, [(14.6, -1.9), (16.6, -2.4), (18.8, -2.1)], 0.10, 0.22))
    head = mix(head, (134, 142, 138), 0.38 * cover * line(d, y, [(14.4, -8.4), (16.2, -8.0), (18.4, -8.0)], 0.08, 0.22))
    rear = GILL_RING - ring
    head = mix(head, (206, 196, 160), 0.45 * cover * step(0.42, 0.24, rear))
    head = mix(head, (74, 78, 78), 0.66 * cover * step(0.15, 0.05, rear))

    # The eye sits in clear lids; nostrils in front of it.
    socket = np.hypot((d - EYE["d"]) / 1.06, y - EYE["y"]) * PERCENT / EYE["radius"]
    head = mix(head, (112, 116, 104), 0.50 * step(1.42, 1.22, socket) * (k > 2.4))
    for (nd, ny), size in (((3.75, 0.55), 0.26), ((3.15, 0.45), 0.20)):
        head = mix(head, (30, 31, 31), 0.80 * (np.hypot(d - nd, y - ny) < size) * (k > 2.2))
    return head


def paint_jaw(attrs):
    """Silver along the side, a dusky lip, and a black tip."""
    s, k = attrs[..., 0], attrs[..., 1]
    colour = ramp(k, [1.0, 1.35, 1.7, 2.3, 3.0, 4.0], [(198, 180, 160), (232, 226, 210), (242, 246, 246), (236, 242, 242), (242, 240, 230), (246, 240, 226)])
    colour *= (1 + 0.07 * (noise(s * 22, k * 3, 7) - 0.5))[..., None]
    colour = mix(colour, (156, 162, 160), 0.45 * step(0.16, 0.05, np.abs(k - 2.05)) * step(0.10, 0.30, s))
    colour = mix(colour, (96, 80, 72), 0.55 * step(1.22, 1.06, k))
    return mix(colour, (54, 50, 48), 0.86 * step(0.17, 0.04, s + 0.05 * (k - 2)))


def paint_inside():
    """The mouth from within: a pale rim, flesh, dark towards the gullet, and in front the two holes for the fangs."""
    v, u = np.mgrid[0:INSIDE[1], 0:INSIDE[0]]
    across, down = (u - 0.5) / (INSIDE[0] - 2), (v - 0.5) / (INSIDE[1] - 2)
    rim = np.interp(down, [0.0, 0.08, 0.20, 0.42, 0.80, 1.0], [0.24, 0.42, 0.56, 0.75, 0.95, 0.4])
    share = np.clip(across / rim, 0, 1)
    colour = ramp(share, [0.0, 0.45, 0.80, 1.0], [(92, 44, 48), (150, 84, 82), (206, 158, 146), (232, 208, 192)])
    colour = mix(colour, (222, 178, 164), 0.7 * step(0.20, 0.05, down))
    return mix(colour, (52, 24, 28), 0.9 * (np.hypot((across - 0.20) / 0.075, (down - 0.075) / 0.045) < 1))


def paint_teeth(attrs, seed):
    """Small pointed teeth of uneven length with room between them."""
    run, rise = attrs[..., 0], attrs[..., 1]
    place = run * 11
    tooth = np.floor(place)
    tall = 0.45 + 0.55 * paintkit.cell_random(tooth, 0, seed)
    width = 0.26 * (1 - np.clip(rise / tall, 0, 1))
    colour = ramp(rise, [0.0, 0.3, 1.0], [(228, 204, 186), (250, 243, 226), (255, 254, 246)])
    return colour, (np.abs(place - tooth - 0.5) < np.maximum(width, 0.08)) & (rise < tall)


def paint_eye(attrs):
    """Silvery iris with a breath of gold and a fine bright ring round the large pupil."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.3, 0.3, 0.95], [(244, 236, 204), (236, 222, 176), (206, 188, 140), (128, 118, 92)])
    colour = mix(colour, (104, 88, 62), 0.55 * step(0.74, 0.92, radius))
    colour = np.where((radius < 0.62)[..., None], (252, 244, 214), colour)
    colour = np.where((radius < 0.54)[..., None], (11, 12, 16), colour)
    colour = np.where((radius > 0.94)[..., None], (62, 62, 56), colour)
    colour = np.where((radius > 1.03)[..., None], ramp(b, [-1.1, 0.0, 1.1], [(210, 216, 210), (166, 172, 162), (92, 98, 90)]), colour)
    return np.where((np.maximum(np.abs(a + 0.19), np.abs(b - 0.21)) < 0.09)[..., None], (252, 252, 250), colour)


def fin_map(p, q, rays):
    """The map of a fin that also knows the place of each point itself."""
    result = paintkit.FinMap(p, q, rays)
    result.p, result.q = p, q
    return result


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a pointed fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.0095):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def dusky(m, seed, root, middle, tip):
    colour = ramp(m.along, [0.0, 0.5, 1.0], [root, middle, tip])
    return colour * (1 + 0.10 * (noise(m.position * 18, m.along * 5, seed) - 0.5) - 0.12 * step(0.10, 0.0, m.along))[..., None]


def paint_dorsal(m):
    colour = rays_of(m, dusky(m, 21, (146, 148, 138), (162, 163, 152), (180, 179, 168)), (98, 98, 90), 0.38, 0.55)
    return mix(colour, (78, 76, 68), 0.62 * step(1.9, 0.6, m.cell + m.across))


def paint_adipose(m):
    """A small dark flap."""
    return dusky(m, 20, (116, 118, 108), (66, 66, 62), (48, 48, 48))


def paint_anal(m):
    colour = rays_of(m, dusky(m, 22, (194, 195, 188), (146, 145, 134), (108, 105, 97)), (90, 88, 80), 0.32, 0.6)
    return mix(colour, (70, 66, 60), 0.55 * step(0.72, 0.94, m.along))


def paint_pectoral(m):
    """A dusky wing with dark rays, pale at its root, and the dark spot at the lower end of its base."""
    colour = rays_of(m, dusky(m, 34, (190, 191, 182), (132, 132, 121), (102, 100, 92)), (76, 75, 69), 0.26, 0.55)
    colour = mix(colour, (70, 68, 60), 0.60 * step(1.3, 0.5, m.cell + m.across))
    return mix(colour, INK, 0.88 * step(0.20, 0.10, m.p) * step(0.50, 0.66, m.position))


def paint_pelvic(m):
    colour = rays_of(m, dusky(m, 35, (202, 203, 194), (156, 155, 142), (126, 123, 113)), (90, 88, 80), 0.32, 0.6)
    return mix(colour, (84, 80, 70), 0.50 * step(1.3, 0.5, m.cell + m.across))


def paint_caudal(m):
    """Dark on its inner half, clearing to a pale hem."""
    colour = ramp(m.along, [0.0, 0.22, 0.55, 0.80, 1.0], [(118, 121, 114), (80, 81, 78), (90, 90, 85), (156, 156, 146), (222, 221, 208)])
    colour *= (1 + 0.12 * (noise(m.position * 30, m.along * 5, 23) - 0.5))[..., None]
    colour = rays_of(m, colour, (62, 60, 56), 0.42 * step(1.05, 0.55, m.along), 0.45)
    return mix(colour, (70, 70, 64), 0.60 * step(0.86, 0.95, np.abs(m.position * 2 - 1)))


FIN_PAINTERS = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    loft = unrolled()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin_attrs, loft)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask

    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in an uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 4, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["pectoral"][1] - 2, int(np.nonzero(skin)[1].max()) - 14:LAYOUT["caudal"][0] - 1] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (skin_attrs[..., 4] > FIRST_CAUDAL + 0.80 + 0.18 * tongues))
    px, py = LAYOUT["palate"]
    colour[py:py + INSIDE[1], px:px + INSIDE[0]], alpha[py:py + INSIDE[1], px:px + INSIDE[0]] = paint_inside(), True
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (58, 54, 56), True
    px, py = LAYOUT["fang"]
    rise = np.arange(24)[:, None].repeat(PATCH, axis=1) / 23
    colour[py:py + 24, px:px + PATCH], alpha[py:py + 24, px:px + PATCH] = ramp(rise, [0.0, 0.18, 0.5, 1.0], [(226, 198, 176), (246, 236, 212), (254, 250, 236), (255, 255, 252)]), True
    for name, seed in (("upper_teeth", 71), ("lower_teeth", 72)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        teeth, there = paint_teeth(attrs, seed)
        colour[mask], alpha[mask] = teeth[mask], there[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = fin_map(attrs[..., 0], attrs[..., 1], parts[name].rays)
        there = place.inside & (place.along <= 1 - (0 if name == "adipose" else 0.02) * np.sin(np.pi * place.across)) & within(place.p, place.q, parts[name])
        # a texel that hangs on by no more than a corner would float beside the tip of the fin
        around = sum(np.roll(there & mask, (dy, dx), (0, 1)).astype(int) for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)))
        there &= around > 0
        colour[mask], alpha[mask] = painter(place)[mask], there[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering, a little head-down as these fish do: the large pectoral fins scull in turn, the tail sways slowly. The
    # breathing jaw never closes quite, so that the roots of the fangs show.
    idle = animkit.Clip(2.8, 42)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.6, 50), ("tail", 3.2, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-6 + 9 * animkit.sine(phase, 2, l)), s * 11 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * 4 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (4.5 + 3.0 * animkit.sine(phase, 2), 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.rotate("root", lambda phase: (4.0 + 0.8 * animkit.sine(phase, 1, 60), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Holding its own in a strong river: two powerful beats a second, the wings half spread.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 5.0, 55), ("tail", 10.0, 105), ("caudal_fin", 12.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 2 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (8, sign * 5, 0))
    swim.hold("dorsal_fin_2", "rotation", (-7, 0, 0))
    swim.hold("jaw", "rotation", (2.5, 0, 0))
    clips["swim"] = swim

    # Fleeing: six hard beats a second, the dorsal fin laid back, the paired fins pressed on, the mouth shut.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 9.5, 55), ("tail", 15.5, 105), ("caudal_fin", 18.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (3, sign * 24, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 12, sign * 8))
    dart.hold("dorsal_fin_2", "rotation", (-33, 0, 0)).hold("dorsal_fin_2", "position", (0, -0.05, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.4, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_HEIGHT + 0.32 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (8 + 14 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 9 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a bite.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
    return clips


FLOP_HEIGHT = 0.46 - 1.336  # the root lies this much lower on its side: half the width of the fish above the ground


def all_faces(model):
    return model.faces() + [face for mesh in model.far.values() for face in mesh.faces]


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = all_faces(model)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    faces = all_faces(model)
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in all_faces(fish)}):
            every = np.concatenate([face.uvs for face in all_faces(fish) if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
