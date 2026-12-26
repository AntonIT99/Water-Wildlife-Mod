"""Machaca (Brycon guatemalensis), the strong characin of Central American rivers: model, texture and animations.

    python tools/species/machaca.py            writes the three asset files
    python tools/species/machaca.py --layout   writes a texture that shows the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the snout to the tips of
the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above the
axis of the tail, `x` to the right. Only `finish` turns that into units. Proportions are measured on
photographs of adults from the side: the gill cover ends at 21.3 %, the large eye lies at 8 %, the oblique mouth
ends below its front edge, the body is 26 % deep and not quite half as wide, the pelvic fins stand at 39 %, the dorsal
fin from 45.5 to 54.5 %, the adipose fin at 74 %, the long anal fin with its lobe in front from 53 to 75.5 %, the tail
stalk is 7.3 % deep and the tail forked to 91 %. The snout is blunt and juts a little over the lower jaw.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "machaca"
WIDTH, HEIGHT = 512, 256
UNIT = 6.4 / 100    # units of the game to one percent of the length
DENSITY = 4.5       # texels to one percent: a texel is a little less than a millimetre of fish
EYE_DENSITY = 7.0

# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. The belly hangs deeper than the back
# rises, is deepest at the pelvic fins and climbs along the whole anal fin to the tail stalk.
OUTLINE = Profile(("top", "bot", "w"), [
    (15.5, 9.00, -9.60, 4.90),
    (18.0, 9.60, -10.90, 5.25),
    (25.0, 10.75, -13.20, 5.75),
    (32.0, 11.35, -14.30, 5.95),
    (40.0, 11.60, -14.60, 5.90),
    (45.5, 11.35, -14.50, 5.65),
    (50.0, 10.45, -14.10, 5.25),
    (54.5, 9.20, -13.00, 4.75),
    (60.0, 7.80, -10.75, 4.10),
    (67.0, 6.00, -7.60, 3.25),
    (75.0, 4.15, -4.30, 2.25),
    (79.0, 3.65, -3.70, 1.80),
    (83.5, 3.60, -3.75, 1.40),
    (89.0, 3.90, -4.10, 1.00),
])
JOINTS = (54.5, 75.0, 83.5)       # body | rear | tail | caudal fin
AXIS = -0.05                      # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A tall oval, widest in the middle, with a broad back.
# Behind the pelvic fins the belly is a keel.
BODY_SHAPE = [(0.33, 0.022), (0.66, 0.100), (0.89, 0.245), (1.00, 0.490), (0.920, 0.715), (0.66, 0.885), (0.33, 0.972)]
KEEL_SHAPE = [(0.33, 0.024), (0.66, 0.105), (0.89, 0.250), (1.00, 0.470), (0.860, 0.700), (0.53, 0.880), (0.20, 0.972)]
TAIL_SHAPE = [(0.38, 0.036), (0.70, 0.135), (0.91, 0.295), (1.00, 0.500), (0.90, 0.715), (0.64, 0.880), (0.33, 0.970)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Points 0 to 2 are the broad crown, point 3
# is the edge of the skull over the eye; between points 3 and 4 lies the flat that carries the eye.
HEAD = [
    # the blunt tip of the snout
    [(0.06, 0.00, 4.05), (0.08, 0.85, 3.94), (0.16, 1.58, 3.54), (0.28, 2.00, 2.92), (0.44, 2.16, 2.05), (0.62, 2.00, 1.20),
     (0.80, 1.30, 1.35), (0.80, 0.65, 1.50), (0.80, 0.00, 1.55)],
    [(1.40, 0.00, 5.10), (1.42, 1.32, 4.97), (1.50, 2.32, 4.50), (1.64, 2.84, 3.56), (1.88, 3.02, 1.70), (2.10, 2.84, 0.50),
     (2.00, 1.90, 0.62), (1.90, 1.00, 0.86), (1.90, 0.00, 0.95)],
    [(3.30, 0.00, 5.78), (3.30, 1.60, 5.64), (3.34, 2.80, 5.14), (3.44, 3.42, 4.10), (3.66, 3.58, 1.00), (3.80, 3.48, -0.52),
     (3.80, 2.50, -0.36), (3.80, 1.30, 0.00), (3.80, 0.00, 0.20)],
    # before the eye
    [(5.40, 0.00, 6.34), (5.40, 1.80, 6.20), (5.42, 3.18, 5.66), (5.48, 3.94, 4.56), (5.56, 4.18, 0.20), (5.60, 4.02, -1.60),
     (5.60, 2.90, -1.40), (5.60, 1.50, -0.95), (5.60, 0.00, -0.70)],
    # behind the eye, and below it the corner of the mouth; the last points are the throat
    [(10.80, 0.00, 7.62), (10.80, 2.00, 7.47), (10.82, 3.66, 6.84), (10.80, 4.54, 5.50), (10.20, 4.90, -0.10), (7.00, 4.32, -2.45),
     (7.70, 3.36, -4.90), (8.00, 1.86, -5.94), (8.00, 0.00, -6.16)],
    # edge of the preopercle, sweeping forward to the throat
    [(14.00, 0.00, 8.55), (14.00, 2.18, 8.39), (14.20, 4.02, 7.64), (14.60, 4.92, 6.10), (15.50, 5.34, 0.00), (14.90, 5.00, -3.90),
     (13.20, 3.92, -6.80), (12.00, 2.08, -8.00), (11.60, 0.00, -8.20)],
    # rear edge of the gill cover
    [(17.40, 0.00, 9.46), (17.50, 2.24, 9.28), (18.00, 4.18, 8.42), (19.40, 5.16, 6.50), (21.30, 5.68, 0.30), (20.70, 5.30, -4.40),
     (18.60, 4.16, -8.10), (16.30, 2.20, -9.72), (15.60, 0.00, -9.80)],
]
STEP = (0.0, 0.0, 0.14, 0.34, 0.48, 0.44, 0.30, 0.08, 0.0)  # how far the gill cover stands out from the shoulder
JAW_LINE = [0.62, 2.10, 3.80, 5.60, 7.00]                   # d of the points that shape both jaws


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, JAW_LINE, [1.20, 0.50, -0.52, -1.60, -2.45])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, d) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.10, 0)], axis=1)
    # the flesh of the tail stalk ends in a blunt, rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.8, 1.4, 2.1, 2.7, 2.9, 2.7, 2.1, 1.4, 0.8)
    return [
        *head,
        shoulder,
        section([26.5, 26.5, 26.8, 27.4, 28.2, 27.8, 26.6, 25.2, 24.6], BODY_SHAPE),
        section(36.0, BODY_SHAPE),
        section(46.0, np.mean([BODY_SHAPE, KEEL_SHAPE], axis=0)),
        section(JOINTS[0], KEEL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 5, 6, 11, 12, 13
EYE = dict(d=8.05, y=2.20, radius=2.05)
EYE_RIM = 1.05   # the dome reaches this far beyond the eye itself
SOCKET = 1.20    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (424, 2), "eye": (424, 122), "jaw": (466, 122), "mouth": (424, 164), "gills": (434, 164), "chin": (444, 164),
          "dorsal": (2, 156), "anal": (76, 156), "pectoral": (206, 156), "pelvic": (290, 156), "adipose": (358, 156)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 45.5, 54.3
ANAL_START, ANAL_END = 53.0, 75.6
ADIPOSE_START, ADIPOSE_END = 72.4, 74.8
DORSAL_SLOPE = np.arctan2(top(DORSAL_START) - top(DORSAL_END), DORSAL_END - DORSAL_START)


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Two unbranched rays lean on each other in front, nine branched ones follow: short, high, with a blunt tip.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.6], np.linspace(DORSAL_START + 1.5, DORSAL_END, 9)])
    dorsal = lean(bases, [6.4, 12.4, 13.0, 12.6, 11.6, 10.4, 9.2, 8.2, 7.4, 6.8, 6.4], np.interp(np.arange(11), [0, 2, 10], [36, 39, 56]))
    # The long anal fin: a rounded lobe in front, then hollow and low as far as the tail stalk.
    bases = np.linspace(ANAL_START, ANAL_END, 26)
    tips = along_contour([(55.2, -17.8), (57.0, -20.3), (58.9, -21.5), (60.9, -21.2), (62.7, -19.3), (64.9, -16.2), (67.6, -13.0), (71.0, -9.9), (74.4, -7.3), (77.3, -5.6)], 26)
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]
    # The adipose fin: a small fleshy lobe, narrow at its foot and rounded behind.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (73.2, 5.7)), (foot(72.9), (74.3, 6.5)), (foot(73.5), (75.6, 6.7)), (foot(74.0), (76.7, 6.2)), (foot(74.4), (76.9, 5.3)),
               (foot(ADIPOSE_END), (76.3, 4.5))]

    # Tail fin: forked into broad, pointed lobes, the lower one a little stronger.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    stops = [0, 0.1, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0]
    far = np.interp(share, stops, [91.2, 92.2, 93.9, 96.6, 98.5, 99.2, 99.7, 100.0, 96.4])
    far = 84 + (far - 84) * np.where(spread > 0, 0.975, 1.0)
    wide = np.interp(share, stops, [0, 1.2, 2.4, 5.0, 7.8, 9.2, 10.7, 12.2, 11.8]) * np.where(spread > 0, 1.0, 0.98)
    caudal = [((84.0 + 1.2 * (1 - s), AXIS + 3.2 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [5.0, 6.8, 9.2, 12.0, 14.2, 15.2, 15.4, 14.4])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-28, -10, 3]))
        base = np.array([0.3 * t, 1.25 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 9):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [5.4, 7.4, 9.4, 10.8, 11.2, 10.4])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-32, -9, 9]))
        base = np.array([0.0, 1.05 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 10], pad=0.4, embed=1.2),
        "adipose": Fin(adipose, [0, 2, 5], pad=0.3, embed=1.0),
        "anal": Fin(anal, [0, 5, 9, 14, 25], pad=0.4, embed=1.2),
        "caudal": Fin(caudal, [0, 2, 6, 10, 14, 18, 20], pad=0.3, embed=1.4),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], pad=0.4, embed=1.4),
        "pelvic": Fin(pelvic, [0, 3, 8], pad=0.4, embed=1.3),
    }


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.35, -7.10, 21.2])
PECTORAL_ALONG = unit([0.40, -0.20, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, -0.2]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.35, -13.20, 39.2])
PELVIC_ALONG = unit([0.32, -0.32, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))

# The lower jaw: a deep trough that ends just behind the tip of the snout. At each ring the middle of the floor, the lip,
# the side, the chin beside the middle and its middle: d, half width, height.
JAW = [
    [(1.00, 0.00, 1.25), (1.12, 1.72, 0.94), (1.24, 1.60, 0.02), (1.20, 0.92, -0.52), (1.16, 0.00, -0.66)],
    [(2.50, 0.00, -0.20), (2.50, 2.88, 0.22), (2.60, 2.58, -1.30), (2.60, 1.48, -2.16), (2.60, 0.00, -2.36)],
    [(4.80, 0.00, -1.90), (4.80, 3.88, -1.04), (4.90, 3.22, -3.14), (4.90, 1.82, -4.04), (4.90, 0.00, -4.26)],
    [(7.50, 0.00, -3.60), (7.50, 4.54, -2.48), (7.80, 3.52, -5.02), (8.10, 1.96, -6.10), (8.10, 0.00, -6.32)],
]
JAW_PIVOT = np.array([0.0, -2.55, 7.0])


def unrolled(points, density):
    """The skin with its place on the texture. The slope of the mouth is taken out there, so that the
    line where the jaws meet runs along a row of texels."""
    loft = Loft(points, density, anchor=WIDEST)
    for flat in loft.flat[:CORNER_RING]:
        flat[:, 1] += loft.flat[CORNER_RING][LIP, 1] - flat[LIP, 1]
    return loft


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, 0, 50))
    body = model.bone("body", "root", (0, 0, 35))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), DORSAL_START))
    model.bone("dorsal_fin_2", "rear", (0, float(top(ADIPOSE_START)), ADIPOSE_START))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), ANAL_START))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = unrolled(rings(), DENSITY)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body between these rings: one height for all would turn faces of the low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= LIP:     # palate and back of the mouth
            # Cut in two where the wall behind the lips turns down: along the other diagonal it would show through the closed jaw.
            cuts = ((0, 1, 3), (1, 2, 3)) if i == CORNER_RING - 1 and k == LIP else ((0, 1, 2, 3),)
            for cut_out in cuts:
                mesh.add([points[j] for j in cut_out], patch("mouth", len(cut_out)), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 8]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (1.5, -0.6 * (j >= LIP)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It continues the skin in front of it, turned a little inwards, so that it catches the same light.
    for index, mesh, reach, inset in ((FIRST_REAR, rear, 2.8, 0.46), (FIRST_TAIL, tail, 2.2, 0.42), (FIRST_CAUDAL, caudal, 1.5, 0.34)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        ahead = ring + (loft.rings[index - 1] - ring) * reach / (ring[0, 2] - loft.rings[index - 1][0, 2])
        front = (ahead - centre) * (1 - inset / ahead[:, 0].max(), 0.965, 1) + centre
        sleeve = Loft([front, ring], DENSITY, anchor=WIDEST)
        sectors = range(1, POINTS - 2) if index == FIRST_CAUDAL else None    # at the slender end back and belly hardly open
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=sectors):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    add_jaw(jaw, patch)
    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0107)
    finish(model, parts)
    return model, parts


def add_jaw(jaw, patch):
    """Lower jaw: a trough of its own, so that the mouth can open."""
    chin = Loft([np.array([(x, y, d) for d, x, y in ring]) for ring in JAW], DENSITY, anchor=1)
    for flat in chin.flat:
        flat[:, 1] -= flat[1, 1]
    corner = np.array(LAYOUT["jaw"]) - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([ring[1, 1] for ring in chin.rings[i:i + 2]])) - 0.3, float(np.mean([p[2] for p in points])))
            jaw.add(points, [uv + corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            # the front of the chin catches the light: a dusky patch of its own keeps it from shining out under the snout
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], patch("chin", len(corners)), outward=(0, 0, -1), island="chin")


def finish(model, parts):
    """Turns percent of the length into units of the game: the middle of the fish at z = 0, the lowest tip of a
    fin at y = 0."""
    meshes = [*(bone.mesh for bone in model.bones.values()), *model.far.values()]
    # the simple skin shares some faces with the full one
    faces = {id(face): face for mesh in meshes for face in mesh.faces}.values()
    lowest = min(tip[1] for _, tip in parts["anal"].rays)

    def in_game(point):
        x, y, d = point
        return x * UNIT, (y - lowest) * UNIT, (d - 50) * UNIT
    for bone in model.bones.values():
        bone.pivot = in_game(bone.pivot)
    for face in faces:
        face.points = [in_game(point) for point in face.points]


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 3), (4, 3), (4, 4), (3, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], EYE["d"]])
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

    foot, rim, dome = circle(SOCKET, -0.16), circle(EYE_RIM, 0.17), circle(0.66, 0.36)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.35)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Greenish grey above, silver flanks, a white belly. Painted bright: a flank that faces east or west shows less than
# half of it.
GIRTH = [0.00, 0.08, 0.16, 0.25, 0.34, 0.44, 0.56, 0.70, 0.84, 1.00]
BACK_TO_BELLY = (GIRTH, [(72, 80, 68), (86, 97, 84), (122, 135, 122), (170, 182, 172), (210, 218, 210), (232, 236, 230), (246, 246, 238), (252, 250, 243), (255, 254, 250), (255, 255, 252)])
# The dark edges of the scales: a strong net on the back, nearly gone on the silver.
NET = (GIRTH, [(40, 46, 38), (44, 52, 44), (56, 66, 60), (82, 94, 92), (116, 128, 128), (156, 164, 164), (192, 196, 192), (222, 222, 214), (242, 240, 232), (255, 254, 250)])
# On the head by the corners of the rings instead of by girth: the dark crown ends where the cheek begins.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.8, 3.12, 3.45, 4.0, 5.0, 6.0, 8.0],
                  [(66, 70, 58), (70, 74, 60), (86, 88, 68), (122, 118, 86), (184, 176, 142), (226, 222, 204), (242, 240, 230), (252, 249, 243), (255, 253, 248), (255, 254, 249)])
# It hangs in a bow below the middle of the flank.
LATERAL_LINE = ([22.0, 26.0, 31.0, 38.0, 46.0, 56.0, 66.0, 76.0, 84.0], [1.6, -0.6, -2.4, -3.7, -4.1, -3.4, -1.9, -0.5, 0.0])
SCALE = 6                                       # texels from one scale to the next: about fifty along the lateral line
ROW = ([25.0, 45.0, 60.0, 75.0, 84.0], [1.60, 1.62, 1.42, 1.12, 1.02])   # distance of the rows of scales
BLOTCH = (25, 28, 30)


def rows(d, ring, t):
    """Number of the scale row at a place, 0 on the lateral line and negative above it: the rows run
    parallel to that line and end one by one on back and belly, as they do on the fish."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = np.interp(points[:, 2], *LATERAL_LINE)
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(girth))
    return (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / np.interp(d, *ROW)


def shades(points):
    """How bright the game draws a face, averaged over the fish facing all ways."""
    normal = np.cross(points[1] - points[0], points[2] - points[0])
    if np.linalg.norm(normal) < 1e-6:
        normal = np.cross(points[2] - points[0], points[3] - points[0])
    normal = normal / np.linalg.norm(normal) * (np.sign(normal[0]) or 1.0)
    result = []
    for turn in np.radians([0, 90, 180, 270]):
        lights = [np.array([a * np.cos(turn) + c * np.sin(turn), b, c * np.cos(turn) - a * np.sin(turn)]) / 1.2369 for a, b, c in ((0.2, 1.0, -0.7), (-0.2, 1.0, 0.7))]
        result.append(min(1.0, 0.4 + 0.6 * sum(max(0.0, float(normal @ light)) for light in lights)))
    return float(np.mean(result))


def facet_ease(k, ring, amount=0.65):
    """The game shades each facet as a whole. This leads the paint towards the mean of both at every edge
    between two of them, which makes the cross-section look round. One factor for every texel."""
    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    table = np.ones((len(loft.rings) - 1, POINTS - 1))
    for i, n, _, points, _, _ in loft.quads(sides=(1,)):
        if i != GILL_RING:      # the step of the gill cover has a paint of its own
            table[i, n] = shades(points)
    sector = np.clip(k.astype(int), 0, POINTS - 2)
    share = k - sector

    def ease(segment):
        own = table[segment, sector]
        before, after = table[segment, np.maximum(sector - 1, 0)], table[segment, np.minimum(sector + 1, POINTS - 2)]
        want = np.where(share < 0.5, own + (before - own) * (0.5 - share), own + (after - own) * (share - 0.5))
        return want / own
    # Along the body it changes gradually from one stretch to the next, but not across the edge of the gill cover.
    first = np.where(ring < GILL_RING + 0.5, 0, GILL_RING + 1)
    last = np.where(ring < GILL_RING + 0.5, GILL_RING - 1, len(table) - 1)
    low = np.floor(ring - 0.5).astype(int)
    toward = ring - 0.5 - low
    return (ease(np.clip(low, first, last)) * (1 - toward) + ease(np.clip(low + 1, first, last)) * toward) ** amount


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    # Large scales, six texels long, each row shifted by half a scale. The free hind edge is a dark arc, and
    # before it lies the gleam of the scale. Some rows are off by a texel, so that no regular grid shows from afar.
    row = rows(d, ring, t)
    j = np.floor(row + 0.5)
    place = xs + 3 * (j % 2) + (paintkit.cell_random(j + 80, 0, 17) > 0.6)
    along, across = place % SCALE, np.abs(row - j)
    chance = paintkit.cell_random(place // SCALE, j + 80, 5)
    edge = np.where(across < 0.24, 5, np.where(across < 0.40, 4, 3))    # texel of the hind edge: an arc

    colour = ramp(t, *BACK_TO_BELLY)
    # a cool blue sheen on the upper flank, a warm one of brass and rose on the lower, both in large soft patches
    colour = mix(colour, (112, 160, 176), 0.40 * step(0.07, 0.17, t) * step(0.45, 0.28, t) * (0.35 + 0.65 * noise(d / 10 + 3, t * 5, 9)))
    colour = mix(colour, (240, 214, 170), 0.30 * step(0.44, 0.54, t) * step(0.84, 0.70, t) * (0.25 + 0.75 * noise(d / 9 + 5, t * 5, 21)))
    colour = mix(colour, (204, 228, 236), 0.26 * step(0.34, 0.44, t) * step(0.60, 0.50, t) * (0.3 + 0.7 * noise(d / 11, t * 4, 8)))
    scaly = step(0.96, 0.80, t)
    colour *= (1 + 0.10 * (chance - 0.5) * scaly)[..., None]
    dark = ramp(t, *NET)
    gleam = ((along == edge - 2) | (along == edge - 1)) & (across < 0.36)
    colour = mix(colour, (250, 255, 250), np.interp(t, [0.02, 0.10, 0.24, 0.5, 0.8], [0.10, 0.24, 0.34, 0.22, 0.0]) * gleam * (0.6 + 0.8 * chance))
    colour = mix(colour, dark, scaly * np.select([along == edge, along == (edge + 1) % SCALE], [0.62, 0.26], 0.0))
    # lateral line: a fine grey line, one dash to a scale
    on_line = (np.abs(row * np.interp(d, *ROW) * DENSITY) < 0.55) & (d > 22.8) & (d < 80)
    colour = mix(colour, (132, 138, 134), 0.44 * on_line * (along > 0) * (along < 5))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.90, 0.97, 1.0, 1.03, 1.02, 1.00, 0.96, 0.97, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d / 6, t * 7, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.20 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.10 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # the faint spot behind the gill cover
    spot = np.hypot((d - 24.6) / 1.7, (y - 2.7) / 2.3)
    colour = mix(colour, (92, 102, 102), 0.46 * step(1.15, 0.55, spot))
    # The last scales take on the olive grey of the fin; the black blotch lies over them and runs on into its middle rays.
    colour = mix(colour, (146, 144, 126), (0.50 + 0.40 * step(4.5, 6.5, k)) * step(FIRST_CAUDAL - 0.30, FIRST_CAUDAL + 0.6, ring))
    colour *= (1 - 0.17 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.3, ring) * step(1.5, 3.0, k))[..., None]     # these faces look backwards into the light
    blotch = np.hypot(np.minimum(d - 83.0, 0) / 4.6, (y - AXIS) / np.interp(d, [78, 82, 86], [1.6, 2.1, 1.7])) + 0.22 * (noise(d * 1.1, y * 1.1, 33) - 0.5)
    colour = mix(colour, BLOTCH, 0.93 * step(1.10, 0.74, blotch))
    # the shaded band of skin behind the gill cover
    colour *= (1 - 0.24 * step(GILL_RING + 1.30, GILL_RING + 1.0, ring) * (k > 1.6) * (k < 6.6))[..., None]
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)
    return colour * np.where(ring < FIRST_CAUDAL, facet_ease(k, ring), 1.0)[..., None]


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: an olive crown, brass behind the eye and on the gill cover, a silver cheek with
    a breath of rose. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) / 1.9, block(t) * 13, 2)
    head = ramp(k + 0.34 * (fleck - 0.5), *HEAD_TO_THROAT)
    head *= (1 + 0.07 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    sides = step(6.6, 5.6, k)       # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights, places = [-6.6, -5.2, -3.0, 0.0, 3.4, 6.0], [11.4, 13.6, 15.2, 15.5, 15.1, 14.6]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = (d > np.interp(y, heights, places)) & (k > 3.05)
    cheek = ~behind & (d > 9.6) & (y < 4.2)
    head *= (1 + cheek * sides * (0.04 * step(3.2, 0.8, np.hypot(d - 12.2, (y + 1.4) * 1.0)) - 0.12 * step(1.1, 0.2, crease)))[..., None]
    head = mix(head, (240, 206, 190), 0.30 * sides * step(3.4, 0.8, np.hypot(d - 11.6, (y + 2.4) * 1.1)))
    head = mix(head, (255, 253, 240), 0.45 * behind * sides * step(0.2, 0.5, crease) * step(2.0, 0.8, crease))
    head = mix(head, (222, 192, 104), 0.60 * behind * step(5.2, 1.0, np.hypot(d - 17.6, (y - 3.4) * 0.8)))
    head = mix(head, (214, 184, 92), 0.55 * (d > 9.5) * step(2.4, 0.8, np.hypot((d - 13.2) * 0.6, y - 5.3)) * (k > 2.7))
    sheen = np.round(step(0.45, 0.75, noise(block(d) / 1.7, block(y) / 1.7, 4)) * 3) / 3
    head = mix(head, (212, 226, 228), 0.30 * (behind | cheek) * sheen * sides)
    # the dusky snout, down to the lip and round to the eye
    head = mix(head, (96, 96, 80), 0.74 * step(6.4, 3.4, d + 0.8 * (fleck - 0.5)) * step(4.6, 3.6, k))
    # the ring of bones round the eye, silver again below it
    under = np.hypot(d - EYE["d"], y - EYE["y"])
    head = mix(head, (236, 230, 206), 0.50 * (under < 3.4) * (d > 5.6) * (y < EYE["y"] - 1.0) * (y > mouth(d) + 0.9))
    head = mix(head, (150, 146, 122), 0.40 * (np.abs(under - 3.55) < 0.14) * (y < EYE["y"] + 0.6) * (d > 7.4))
    head = mix(head, (128, 118, 92), 0.46 * sides * (crease < 0.16) * (y < 5.6))
    # the seam between the gill cover and the bone below it, and the edge of the throat
    seam, _ = paintkit.polyline_distance(d, y, [(14.8, -4.6), (17.4, -5.9), (20.2, -4.9)])
    head = mix(head, (170, 156, 136), 0.55 * (seam < 0.15) * sides)
    # pale skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, (222, 212, 196), 0.60 * (ring > GILL_RING - 0.10) * (k > 3.05) * (k < 6.7))
    head = mix(head, (118, 110, 90), 0.54 * (np.abs(ring - GILL_RING + 0.135) < 0.022) * (k > 3.05) * (k < 6.4))
    # the brow: the edge of the skull throws a shadow on the eye
    brow = (d > 5.4) & (d < 11.0) & (k > 2.94) & (k < 3.14)
    head = mix(head, (72, 72, 54), 0.46 * brow * step(11.0, 9.4, d))

    # The upper lip, the maxilla, is a pale plate along the steep mouth, widest near the corner; a nostril lies before the eye.
    above = y - mouth(d)
    front = (d < 7.2) & (k <= LIP + 0.01) & (k > 3.1)
    height = np.interp(d, [0.6, 2.0, 4.0, 6.2, 7.2], [0.55, 0.70, 0.95, 1.05, 0.5])
    lip = front & (above < height)
    head = mix(head, ramp(d, [0.8, 3.0], [(158, 148, 130), (232, 214, 198)]), 0.88 * lip)
    head = mix(head, (128, 116, 98), 0.44 * front * ~lip * (above < height + 0.24) * (d > 1.2))
    head = mix(head, (118, 78, 70), 0.80 * front * (above < 0.21) * (d < 5.4))
    head = mix(head, (128, 126, 104), 0.80 * step(1.1, 0.5, ring) * step(1.2, 2.6, k) * ~lip * (k < 4.3))     # the steep front of the snout gets the least light of all
    head = mix(head, (40, 42, 34), 0.85 * (np.hypot((d - 4.1) / 0.50, (k - 2.45) / 0.24) < 1))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.6, 2.0, 3.0, 4.0], [(238, 224, 210), (244, 236, 226), (251, 247, 240), (255, 253, 248), (255, 254, 250)])
    lip = np.interp(d, *zip(*[(ring_[1][0], ring_[1][2]) for ring_ in JAW]))
    colour = mix(colour, (178, 160, 144), 0.45 * (np.abs(lip - y - 0.85) < 0.13) * step(1.4, 2.6, d) * (k < 2.2))      # fold under the lower lip
    colour *= (1 + 0.04 * (noise(d * 0.7, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (160, 152, 134), 0.70 * step(2.8, 1.2, d) * step(3.4, 1.6, k))    # dusky lip in front
    return mix(colour, (126, 86, 76), 0.55 * (lip - y < 0.18))


def paint_eye(attrs):
    """A large eye: golden iris, dusky above, with a bright ring round the wide pupil and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    size = EYE["radius"]
    radius = np.hypot(a, b) / size
    colour = ramp(b / size, [-0.95, -0.3, 0.35, 0.9], [(250, 240, 196), (246, 224, 136), (228, 190, 82), (138, 120, 60)])
    colour = np.where(((radius > 0.50) & (radius < 0.62))[..., None], (255, 242, 176), colour)
    colour = np.where((radius <= 0.50)[..., None], (12, 13, 16), colour)
    colour = np.where((radius > 0.93)[..., None], (104, 96, 72), colour)
    rim = ramp(b / size, [-1.3, -0.4, 0.4, 1.2], [(226, 222, 202), (196, 190, 160), (138, 132, 100), (88, 88, 66)])
    colour = np.where((radius > 1.04)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.42), np.abs(b - 0.42)) < 0.22)[..., None], (248, 248, 244), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


THIN = 0.12   # half the thickness of a drawn ray


def cut(m, dip=0.02):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)))


def fan(m, stops, colours, seed, rays, strength=0.40, first=1, edge=2.4, edge_colour=None, width=0.20):
    colour = ramp(m.along, stops, colours)
    colour *= (1 + 0.07 * (noise(m.position * 30, m.along * 5, seed) - 0.5) - 0.12 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, rays, THIN, strength, branch=0.6, first=first)
    if edge_colour is not None:
        colour = np.where(((m.ray < width) & (m.cell + m.across < edge))[..., None], edge_colour, colour)
    return colour


def paint_dorsal(m):
    """Olive grey with dusky rays and a dark front edge, the tip dusky."""
    colour = fan(m, [0.0, 0.25, 0.65, 1.0], [(150, 146, 122), (156, 152, 132), (134, 132, 120), (100, 100, 96)], 7, (98, 98, 86), edge_colour=(92, 92, 80))
    return colour, cut(m)


def paint_adipose(m):
    """Fleshy, without rays: orange brown with a dusky rim."""
    colour = ramp(m.along, [0.0, 0.5, 0.8, 1.0], [(130, 124, 92), (172, 134, 84), (142, 112, 76), (88, 80, 66)])
    return colour, m.inside & (m.along <= 1)


def paint_anal(m):
    """Grey, washed with reddish orange, most in the lobe; its rays are fine and close."""
    colour = fan(m, [0.0, 0.3, 0.7, 1.0], [(200, 194, 184), (190, 164, 148), (170, 134, 118), (124, 106, 101)], 11, (142, 112, 100), 0.34, edge_colour=(160, 112, 98))
    colour = mix(colour, (160, 154, 148), 0.62 * step(0.30, 0.85, m.position))
    return colour, cut(m)


def paint_pelvic(m):
    colour = fan(m, [0.0, 0.3, 0.7, 1.0], [(204, 192, 180), (194, 166, 148), (174, 140, 122), (134, 114, 106)], 12, (152, 114, 100), 0.32, edge=0.5, edge_colour=(196, 158, 138), width=0.24)
    colour = mix(colour, (180, 172, 164), 0.40 * step(0.35, 0.9, m.position))
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return 0.76 * colour, cut(m)


def paint_caudal(m):
    """Grey with an olive foot and a reddish hue, dusky along the rear edge; the black of the stalk runs out along the middle rays."""
    colour = ramp(m.along, [0.0, 0.2, 0.5, 0.82, 1.0], [(166, 156, 122), (164, 154, 134), (152, 140, 132), (124, 114, 114), (84, 80, 84)])
    side = np.abs(m.position * 2 - 1)
    colour = mix(colour, (186, 120, 98), 0.34 * step(0.10, 0.30, side) * step(0.95, 0.6, side) * step(0.08, 0.3, m.along) * step(0.95, 0.6, m.along))
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.17 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    colour *= (1 - 0.16 * step(0.88, 0.98, side))[..., None]
    colour = mix(colour, BLOTCH, np.interp(m.along, [0.0, 0.35, 0.75, 1.0], [0.93, 0.80, 0.42, 0.30]) * step(1.25, 0.65, side / np.interp(m.along, [0.0, 0.25, 0.6, 1.0], [0.52, 0.34, 0.17, 0.10])))
    return colour, cut(m)


def paint_pectoral(m):
    """Greyish with an orange tinge and a dusky front edge."""
    colour = fan(m, [0.0, 0.2, 0.6, 1.0], [(182, 170, 154), (174, 154, 136), (158, 140, 124), (126, 118, 111)], 14, (146, 122, 106), 0.24, edge=0.45, edge_colour=(118, 106, 94), width=0.24)
    return 0.90 * colour, cut(m, 0.015)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (206, 146, 132)), ("gills", (126, 118, 108)), ("chin", (146, 137, 122))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.66 + 0.30 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    painters = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, height):
    """Lowers the dorsal fin to a share of its height. The slope of its base flattens with it, so the fin is
    turned back by the difference and its base stays on the back."""
    turn = np.degrees(DORSAL_SLOPE - np.arctan(height * np.tan(DORSAL_SLOPE)))
    clip.hold("dorsal_fin_1", "scale", (1, height, 1)).hold("dorsal_fin_1", "rotation", (-turn, 0, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.6, 36)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 2.0, 50), ("tail", 3.4, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-9 + 14 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    fold_dorsal(idle, 0.90)
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, 1.4 lengths per second at a good two tail beats: a strong fish of fast water.
    swim = animkit.Clip(0.45, 12)
    animkit.yaw_wave(swim, [("body", -1.7, 0), ("rear", 6.5, 50), ("tail", 10.0, 105), ("caudal_fin", 13.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (6 + 4 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    fold_dorsal(swim, 0.72)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 10.0, 50), ("tail", 15.5, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 12, sign * 10))
    fold_dorsal(dart, 0.30)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.1, 24)
    lowest = min(tip[1] for _, tip in fins()["anal"].rays)
    ground = OUTLINE.columns["w"].max() * UNIT + lowest * UNIT

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 0.60 * max(0.0, -curl(phase)) + 0.24 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -16), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
    fold_dorsal(flop, 0.55)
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
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
