"""Asp (Leuciscus aspius), the hunter among the European carp relatives: model, texture and animations.

    python tools/species/asp.py            writes the three asset files
    python tools/species/asp.py --layout   writes a texture that shows the layout instead

A river fish of 55 cm total length at real size: 16 units to the block, so 8.8 units from the tip of the
lower jaw to the tips of the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the lower jaw, `y` above the
axis of the body, `x` to the right. Only `finish` turns that into units. Proportions are measured on
photographs of fish from the side: the gill cover ends at 21.8 %, the small eye lies at 7 %, the oblique mouth
ends below it, the body is 19 % deep and little more than half as wide, the pelvic fins stand at 41 %, the dorsal fin
from 45.5 to 54.5 %, the long, hollow anal fin from 58 to 70.5 %, the tail stalk is 7.8 % deep and the tail forked
to 90 %, its lower lobe a little longer. The lower jaw projects, and the knob on its tip fits into a notch of
the upper jaw.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "asp"
WIDTH, HEIGHT = 512, 256
UNIT = 8.8 / 100    # units of the game to one percent of the length
DENSITY = 4.6       # texels to one percent: a texel is a little over a millimetre of fish
EYE_DENSITY = 10.0

# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. The back rises to the dorsal
# fin; behind the pelvic fins the belly climbs steadily to a slender stalk.
OUTLINE = Profile(("top", "bot", "w"), [
    (18.0, 7.75, -7.50, 4.90),
    (25.0, 9.25, -8.10, 5.20),
    (32.0, 10.25, -8.40, 5.30),
    (40.0, 10.75, -8.35, 5.25),
    (46.0, 10.60, -8.10, 5.05),
    (52.0, 9.70, -7.75, 4.70),
    (57.0, 8.60, -7.35, 4.25),
    (64.0, 6.90, -5.65, 3.50),
    (71.5, 5.20, -3.85, 2.65),
    (77.0, 4.40, -3.50, 2.05),
    (82.5, 4.15, -3.60, 1.50),
    (88.0, 4.40, -3.85, 1.05),
])
JOINTS = (57.0, 71.5, 82.5)       # body | rear | tail | caudal fin
AXIS = 0.28                       # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A tall oval, widest a little below the middle, so that most
# of the flank catches some light from above and the silver does not turn grey. Behind the pelvic fins the belly is a keel.
BODY_SHAPE = [(0.32, 0.024), (0.64, 0.110), (0.88, 0.265), (1.00, 0.525), (0.905, 0.735), (0.62, 0.895), (0.30, 0.974)]
KEEL_SHAPE = [(0.32, 0.026), (0.64, 0.115), (0.88, 0.270), (1.00, 0.500), (0.850, 0.715), (0.52, 0.880), (0.19, 0.972)]
TAIL_SHAPE = [(0.38, 0.036), (0.70, 0.135), (0.91, 0.295), (1.00, 0.515), (0.90, 0.715), (0.64, 0.880), (0.33, 0.970)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Points 0 to 2 are the flat crown, point 3
# is the edge of the skull over the eye; between points 3 and 4 lies the flat that carries the eye.
HEAD = [
    # tip of the snout, behind the tip of the lower jaw; the palate is notched in the middle for the knob
    [(0.72, 0.00, 1.42), (0.75, 0.62, 1.36), (0.82, 1.08, 1.12), (0.92, 1.32, 0.70), (1.04, 1.45, 0.24), (1.10, 1.40, -0.14),
     (1.00, 0.90, -0.08), (0.90, 0.45, 0.22), (0.86, 0.00, 0.40)],
    [(1.70, 0.00, 2.12), (1.72, 1.00, 2.04), (1.78, 1.76, 1.74), (1.88, 2.12, 1.14), (2.02, 2.28, 0.24), (2.12, 2.22, -0.62),
     (2.02, 1.50, -0.52), (1.90, 0.80, -0.16), (1.90, 0.00, 0.00)],
    [(3.30, 0.00, 2.98), (3.30, 1.25, 2.90), (3.36, 2.22, 2.52), (3.46, 2.70, 1.80), (3.70, 2.98, 0.10), (3.90, 2.90, -1.46),
     (3.90, 2.10, -1.30), (3.90, 1.10, -0.80), (3.90, 0.00, -0.50)],
    # before the eye
    [(5.30, 0.00, 3.72), (5.30, 1.45, 3.64), (5.32, 2.60, 3.24), (5.38, 3.20, 2.52), (5.50, 3.54, -0.10), (5.60, 3.46, -2.24),
     (5.60, 2.50, -2.00), (5.60, 1.35, -1.50), (5.60, 0.00, -1.20)],
    # behind the eye, and below it the corner of the mouth; the last points are the throat
    [(9.00, 0.00, 4.92), (9.00, 1.65, 4.83), (9.02, 3.00, 4.38), (9.06, 3.70, 3.50), (8.80, 4.10, -0.20), (7.40, 3.90, -3.06),
     (7.60, 3.10, -4.50), (7.80, 1.70, -5.24), (7.80, 0.00, -5.38)],
    # edge of the preopercle, sweeping forward to the throat
    [(13.60, 0.00, 6.25), (13.60, 1.88, 6.13), (13.80, 3.45, 5.58), (14.20, 4.26, 4.40), (15.10, 4.72, -0.05), (14.70, 4.42, -3.30),
     (13.40, 3.48, -5.40), (12.40, 1.84, -6.36), (12.00, 0.00, -6.50)],
    # rear edge of the gill cover
    [(18.40, 0.00, 7.84), (18.50, 1.96, 7.70), (19.00, 3.64, 6.98), (20.10, 4.54, 5.46), (21.80, 5.08, 0.30), (21.20, 4.70, -3.40),
     (19.20, 3.68, -5.95), (16.90, 1.94, -7.20), (16.20, 0.00, -7.38)],
]
STEP = (0.0, 0.0, 0.14, 0.34, 0.46, 0.42, 0.28, 0.08, 0.0)  # how far the gill cover stands out from the shoulder
JAW_LINE = [1.10, 2.12, 3.90, 5.60, 7.40]                   # d of the points that shape both jaws


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, JAW_LINE, [-0.14, -0.62, -1.46, -2.24, -3.06])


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
    end[:, 2] += (0.7, 1.5, 2.3, 3.0, 3.2, 3.0, 2.3, 1.5, 0.7)
    return [
        *head,
        shoulder,
        section([27.0, 27.0, 27.3, 27.9, 28.6, 28.2, 27.0, 25.6, 25.0], BODY_SHAPE),
        section(37.0, BODY_SHAPE),
        section(47.0, BODY_SHAPE),
        section(JOINTS[0], KEEL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 5, 6, 11, 12, 13
EYE = dict(d=7.15, y=1.62, radius=1.14)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.26    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (416, 2), "eye": (416, 126), "jaw": (448, 126), "mouth": (416, 164), "gills": (426, 164), "knob": (436, 164),
          "dorsal": (2, 150), "anal": (80, 150), "pectoral": (176, 150), "pelvic": (262, 150)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 45.5, 54.5
ANAL_START, ANAL_END = 58.0, 70.5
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
    # Three unbranched rays lean on each other in front, eight branched ones follow: a high fin with a pointed tip.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.5, DORSAL_START + 1.1], np.linspace(DORSAL_START + 2.1, DORSAL_END, 8)])
    dorsal = lean(bases, [4.2, 8.6, 12.5, 12.4, 11.2, 9.8, 8.6, 7.6, 6.8, 6.2, 5.8], np.interp(np.arange(11), [0, 2, 10], [38, 41, 55]))
    # The long anal fin, thirteen branched rays, is cut out hollow.
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.5, ANAL_START + 1.0], np.linspace(ANAL_START + 1.9, ANAL_END, 13)])
    anal = lean(bases, [3.8, 7.4, 10.6, 10.7, 9.8, 8.6, 7.5, 6.6, 5.9, 5.3, 4.9, 4.6, 4.4, 4.3, 4.3, 4.4],
                np.interp(np.arange(16), [0, 2, 15], [40, 43, 62]), down=True)

    # Tail fin: deeply forked into pointed lobes, the lower one a little longer.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    stops = [0, 0.1, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0]
    far = np.interp(share, stops, [91.2, 91.8, 93.0, 95.6, 97.9, 98.9, 99.6, 100.0, 97.0])
    far = 83 + (far - 83) * np.where(spread > 0, 0.945, 1.0)
    wide = np.interp(share, stops, [0, 1.1, 2.4, 5.2, 7.9, 9.2, 10.5, 11.7, 11.1]) * np.where(spread > 0, 0.95, 1.04)
    caudal = [((83.1 + 1.3 * (1 - s), AXIS + 3.4 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 15):
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [4.8, 6.4, 8.4, 10.6, 12.4, 13.2, 13.4, 12.6])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-31, -11, 3]))
        base = np.array([0.3 * t, 1.15 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [5.2, 7.2, 9.0, 10.2, 10.6, 9.8])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-33, -9, 10]))
        base = np.array([0.0, 1.05 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 10], pad=0.4, embed=1.2),
        "anal": Fin(anal, [0, 2, 4, 8, 15], pad=0.4, embed=1.2),
        "caudal": Fin(caudal, [0, 2, 6, 10, 14, 18, 20], pad=0.3, embed=1.4),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], pad=0.4, embed=1.4),
        "pelvic": Fin(pelvic, [0, 3, 6, 9], pad=0.4, embed=1.3),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.25, -4.60, 21.4])
PECTORAL_ALONG = unit([0.42, -0.22, 0.86])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, -0.2]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.0, -7.45, 41.0])
PELVIC_ALONG = unit([0.34, -0.34, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))

# The lower jaw: a trough that projects in front of the upper jaw. At each ring the middle of the floor, the lip, the side,
# the chin beside the middle and its middle: d, half width, height. In front the middle rises to the knob.
JAW = [
    [(0.04, 0.00, 0.46), (0.42, 1.30, 0.02), (0.58, 1.20, -0.86), (0.40, 0.72, -1.24), (0.34, 0.00, -1.34)],
    [(2.10, 0.00, -1.20), (2.14, 2.36, -0.66), (2.14, 2.14, -1.90), (2.14, 1.22, -2.52), (2.14, 0.00, -2.66)],
    [(5.00, 0.00, -2.70), (5.00, 3.30, -2.00), (5.00, 2.86, -3.42), (5.00, 1.60, -4.16), (5.00, 0.00, -4.32)],
    [(7.90, 0.00, -4.00), (7.90, 4.03, -3.22), (8.00, 3.24, -4.62), (8.10, 1.80, -5.38), (8.10, 0.00, -5.52)],
]
JAW_PIVOT = np.array([0.0, -3.20, 7.4])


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
        for _, _, side, points, flat, attrs in sleeve.quads():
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
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0078)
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
            # the floor behind the tip is seen from above, in front of the upper jaw: it has the dusky colour of the knob
            jaw.add(points, patch("mouth" if i else "knob"), outward=(0, 1, 0), island="mouth" if i else "knob")
        else:
            inside = (0, float(np.mean([ring[1, 1] for ring in chin.rings[i:i + 2]])) - 0.3, float(np.mean([p[2] for p in points])))
            jaw.add(points, [uv + corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + corner + (1.0, 0.3) for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)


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

# Olive grey with a bluish sheen above, bright silver flanks, a white belly. Painted bright: a flank that faces east or
# west shows less than half of it.
GIRTH = [0.00, 0.08, 0.16, 0.25, 0.34, 0.44, 0.56, 0.70, 0.84, 1.00]
BACK_TO_BELLY = (GIRTH, [(66, 76, 72), (76, 87, 82), (104, 116, 108), (150, 160, 148), (202, 208, 196), (232, 237, 230), (246, 250, 248), (252, 254, 254), (255, 255, 255), (255, 255, 253)])
# The dark base of the scales: strong on the back, nearly gone on the silver.
NET = (GIRTH, [(38, 46, 46), (42, 51, 50), (54, 64, 62), (82, 92, 88), (122, 132, 128), (158, 167, 166), (190, 199, 202), (224, 231, 235), (246, 249, 250), (255, 255, 253)])
# On the head by the corners of the rings instead of by girth: the dark crown ends where the cheek begins.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.8, 3.12, 3.45, 4.0, 5.0, 6.0, 8.0],
                  [(70, 78, 72), (74, 82, 76), (88, 96, 88), (118, 126, 114), (178, 184, 172), (220, 225, 218), (242, 246, 243), (252, 253, 252), (255, 255, 253), (255, 254, 250)])
LATERAL_LINE = ([22.0, 27.0, 33.0, 42.0, 52.0, 65.0, 84.0], [2.7, 1.2, 0.2, -0.6, -0.6, -0.1, 0.25])
SCALE = 4                                       # texels from one scale to the next: about seventy along the lateral line
ROW = ([25.0, 45.0, 60.0, 75.0, 84.0], [1.06, 1.10, 1.02, 0.86, 0.82])   # distance of the rows of scales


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


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    # Small scales, four texels long and four or five high, each row shifted by half a scale: a dark texel
    # where one comes out from under the other, a softer one beside it at the seam between the rows. Some rows are off by
    # a texel more and all contrast is low: from some way off a strong, regular grid would show as broad bars.
    row = rows(d, ring, t)
    j = np.floor(row + 0.5)
    place = xs + 2 * (j % 2) + (paintkit.cell_random(j + 80, 0, 17) > 0.5)
    along, seam = place % SCALE, np.abs(row + 0.5 - j - 0.5)
    chance = paintkit.cell_random(place // SCALE, j + 80, 5)

    colour = ramp(t, *BACK_TO_BELLY)
    # a cool blue sheen where the back passes into the silver, a breath of brass below it, both in large soft patches
    colour = mix(colour, (128, 164, 178), 0.34 * step(0.05, 0.14, t) * step(0.36, 0.22, t) * (0.3 + 0.7 * noise(d / 9 + 3, t * 5, 9)))
    colour = mix(colour, (240, 226, 176), 0.20 * step(0.24, 0.34, t) * step(0.56, 0.42, t) * noise(d / 10 + 5, t * 4, 21))
    colour = mix(colour, (208, 230, 240), 0.28 * step(0.42, 0.54, t) * step(0.84, 0.66, t) * (0.3 + 0.7 * noise(d / 11, t * 4, 8)))
    colour *= (1 + 0.09 * (chance - 0.5) * step(0.95, 0.6, t))[..., None]
    dark = ramp(t, *NET)
    colour = mix(colour, (250, 255, 255), 0.18 * (along == 2) * (seam < 0.34) * step(0.08, 0.24, t) * step(0.80, 0.55, t))
    colour = mix(colour, dark, np.select([(along == 0) & (seam < 0.40), (along == 0) | ((along == 1) & (seam > 0.30))], [0.50, 0.27], 0.0))
    # lateral line: a fine grey line, one dash to a scale
    on_line = (np.abs(row * np.interp(d, *ROW) * DENSITY) < 0.55) & (d > 23.5) & (d < 83)
    colour = mix(colour, (124, 134, 134), 0.42 * on_line * (along > 0))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.88, 0.96, 1.0, 1.03, 1.02, 1.00, 0.96, 0.97, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d / 6, t * 7, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.20 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.07 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # the last scales take on the grey of the fin
    colour = mix(colour, (132, 146, 156), 0.58 * step(FIRST_CAUDAL - 0.45, FIRST_CAUDAL + 0.6, ring))
    colour *= (1 - 0.17 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.3, ring) * step(1.5, 3.0, k))[..., None]     # these faces look backwards into the light
    # the shaded band of skin behind the gill cover
    colour *= (1 - 0.24 * step(GILL_RING + 1.30, GILL_RING + 1.0, ring) * (k > 1.6) * (k < 6.6))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: a dark crown, a silver cheek and a large gill cover with a gleam of brass.
    Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) / 1.9, block(t) * 13, 2)
    head = ramp(k + 0.34 * (fleck - 0.5), *HEAD_TO_THROAT)
    head = mix(head, (108, 116, 110), 0.62 * step(5.6, 2.2, d) * step(4.4, 3.3, k) * (y > mouth(d) + 0.5))      # the dusky snout
    head *= (1 + 0.07 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    sides = step(6.6, 5.6, k)       # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights, places = [-5.2, -4.4, -2.6, 0.0, 2.6, 4.6], [10.6, 13.0, 14.8, 15.2, 14.9, 14.3]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = (d > np.interp(y, heights, places)) & (k > 3.05)
    cheek = ~behind & (d > 8.6) & (y < 3.4)
    head *= (1 + cheek * sides * (0.05 * step(3.2, 0.8, np.hypot(d - 11.4, (y + 0.6) * 1.1)) - 0.13 * step(1.1, 0.2, crease)))[..., None]
    head = mix(head, (255, 254, 244), 0.45 * behind * sides * step(0.2, 0.5, crease) * step(2.0, 0.8, crease))
    glow = step(4.4, 1.0, np.hypot(d - 18.0, (y - 2.2) * 0.8))
    head = mix(head, (226, 212, 156), 0.42 * glow * behind)
    sheen = np.round(step(0.45, 0.75, noise(block(d) / 1.7, block(y) / 1.7, 4)) * 3) / 3
    head = mix(head, (204, 224, 234), 0.30 * (behind | cheek) * sheen * sides)
    # the dark of the crown reaches down over the snout to the eye, and ends in a dusky, uneven border
    border = np.interp(d, [0.8, 4.0, 6.0, 8.6, 12.0, 15.0, 18.0], [0.5, 0.6, 1.0, 2.0, 3.6, 4.5, 5.6]) + 0.8 * (fleck - 0.5)
    dusk = (k > 2.9) * (d < 18.6) * (k < 4.6)
    head = mix(head, (120, 130, 122), 0.66 * dusk * step(border - 0.5, border + 0.5, y))
    head = mix(head, (188, 176, 122), 0.34 * dusk * (d > 9) * step(1.0, 0.2, np.abs(y - border + 0.5)))     # brass below the crown
    head = mix(head, (112, 116, 108), 0.40 * sides * (crease < 0.17) * (y < 4.2))
    # seam between gill cover and the bone below it
    seam, _ = paintkit.polyline_distance(d, y, [(14.4, -3.4), (17.0, -4.7), (19.8, -4.2)])
    head = mix(head, (162, 160, 148), 0.55 * (seam < 0.15) * sides)
    # pale skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, (226, 222, 208), 0.60 * (ring > GILL_RING - 0.10) * (k > 3.05) * (k < 6.7))
    head = mix(head, (112, 114, 104), 0.54 * (np.abs(ring - GILL_RING + 0.135) < 0.022) * (k > 3.05) * (k < 6.4))
    # the brow: the edge of the skull throws a shadow on the eye
    brow = (d > 5.4) & (d < 10.0) & (k > 2.94) & (k < 3.16)
    head = mix(head, (62, 70, 64), 0.50 * brow * step(10.0, 8.8, d))
    # a soft shadow in the hollow below and behind the eye, and the fold of skin behind the corner of the mouth
    under = np.hypot(d - EYE["d"] - 0.3, y - EYE["y"] + 0.2)
    head = mix(head, (168, 178, 178), 0.40 * (under < 2.1) * (under > 1.3) * (y < EYE["y"] + 0.4) * (y > mouth(d) + 0.9))
    fold, _ = paintkit.polyline_distance(d, y, [(7.9, -2.2), (8.5, -3.0), (8.5, -4.0)])
    head = mix(head, (150, 146, 138), 0.36 * (fold < 0.17))

    # The upper lip is a narrow pale band along the steep mouth, dark at the tip; a nostril lies in front of the eye.
    above = y - mouth(d)
    front = (d < 7.8) & (k <= LIP + 0.01) & (k > 3.2)
    height = np.interp(d, [1.0, 2.5, 5.0, 7.4, 7.8], [0.50, 0.68, 0.85, 0.75, 0.4])
    lip = front & (above < height)
    head = mix(head, ramp(d, [1.4, 3.4], [(150, 150, 140), (240, 232, 220)]), 0.88 * lip)
    head = mix(head, (112, 116, 108), 0.44 * front * ~lip * (above < height + 0.24) * (d > 1.6))
    head = mix(head, (112, 78, 72), 0.80 * front * (above < 0.22))
    head = mix(head, (124, 132, 124), 0.80 * step(1.1, 0.5, ring) * step(1.2, 2.6, k) * ~lip * (k < 4.3))     # the steep front of the snout gets the least light of all
    head = mix(head, (38, 44, 42), 0.85 * (np.hypot((d - 4.7) / 0.46, (k - 2.45) / 0.24) < 1))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.6, 2.0, 3.0, 4.0], [(244, 236, 226), (246, 242, 234), (252, 250, 246), (255, 254, 251), (255, 254, 250)])
    lip = np.interp(d, *zip(*[(ring_[1][0], ring_[1][2]) for ring_ in JAW]))
    colour = mix(colour, (164, 160, 150), 0.45 * (np.abs(lip - y - 0.80) < 0.13) * step(1.4, 2.6, d) * (k < 2.2))      # fold under the lower lip
    colour *= (1 + 0.04 * (noise(d * 0.7, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (126, 130, 124), 0.80 * step(2.3, 0.7, d) * np.maximum(step(2.6, 1.7, k), step(1.4, 0.9, d)))    # the dark knob at the tip
    return mix(colour, (122, 88, 80), 0.50 * (lip - y < 0.16) * (d > 1.0))


def paint_eye(attrs):
    """A small eye: yellow iris, dusky above, with a bright ring round the pupil and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    size = EYE["radius"]
    radius = np.hypot(a, b) / size
    colour = ramp(b / size, [-0.95, -0.3, 0.35, 0.9], [(250, 236, 158), (242, 218, 104), (212, 184, 78), (112, 106, 60)])
    colour = np.where(((radius > 0.52) & (radius < 0.66))[..., None], (255, 244, 170), colour)
    colour = np.where((radius <= 0.52)[..., None], (12, 13, 16), colour)
    colour = np.where((radius > 0.93)[..., None], (54, 58, 52), colour)
    rim = ramp(b / size, [-1.3, -0.4, 0.4, 1.2], [(222, 226, 220), (186, 192, 184), (120, 128, 118), (72, 80, 74)])
    colour = np.where((radius > 1.06)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.24), np.abs(b - 0.24)) < 0.14)[..., None], (248, 248, 244), colour)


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
    """Dark bluish grey, a little lighter near the back."""
    colour = fan(m, [0.0, 0.25, 0.65, 1.0], [(128, 138, 138), (138, 150, 154), (116, 128, 136), (88, 98, 108)], 7, (84, 94, 100), edge_colour=(82, 92, 98))
    return colour, cut(m)


def paint_anal(m):
    """Reddish in front, fading to grey behind."""
    colour = fan(m, [0.0, 0.3, 0.7, 1.0], [(222, 210, 206), (222, 178, 170), (210, 146, 138), (178, 130, 128)], 11, (172, 122, 118), 0.30, edge_colour=(196, 128, 120))
    colour = mix(colour, (170, 168, 170), 0.55 * step(0.25, 0.8, m.position))
    return colour, cut(m)


def paint_pelvic(m):
    colour = fan(m, [0.0, 0.3, 0.7, 1.0], [(226, 206, 196), (226, 174, 160), (216, 146, 134), (184, 136, 130)], 12, (178, 122, 112), 0.30, edge=0.5, edge_colour=(222, 150, 134), width=0.24)
    colour = mix(colour, (180, 176, 174), 0.45 * step(0.35, 0.9, m.position))
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return 0.75 * colour, cut(m)


def paint_caudal(m):
    """Slate grey, darkest along the edge, the lower lobe with a breath of red."""
    colour = ramp(m.along, [0.0, 0.2, 0.5, 0.82, 1.0], [(150, 162, 170), (150, 164, 174), (134, 148, 160), (112, 126, 138), (82, 94, 106)])
    colour = mix(colour, (186, 132, 128), 0.30 * step(0.45, 0.1, m.position) * step(0.1, 0.4, m.along))
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.16 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    colour *= (1 - 0.16 * step(0.88, 0.98, np.abs(m.position * 2 - 1)))[..., None]
    return colour, cut(m)


def paint_pectoral(m):
    """Greyish with an orange tinge and a dusky front edge."""
    colour = fan(m, [0.0, 0.2, 0.6, 1.0], [(198, 186, 172), (196, 174, 154), (178, 164, 152), (150, 148, 146)], 14, (142, 130, 120), 0.22, edge=0.45, edge_colour=(120, 118, 112), width=0.24)
    return 0.92 * colour, cut(m, 0.015)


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
    for name, plain in (("mouth", (206, 146, 132)), ("gills", (126, 118, 108)), ("knob", (118, 122, 116))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.66 + 0.30 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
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
    idle = animkit.Clip(3.0, 40)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 2.0, 50), ("tail", 3.2, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-9 + 14 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    fold_dorsal(idle, 0.88)
    idle.track("root", "position", lambda phase: (0, 0.06 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, 0.7 lengths per second at two tail beats: a stiff trunk and a strong tail.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 5.5, 50), ("tail", 9.0, 105), ("caudal_fin", 12.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (5 + 4 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    fold_dorsal(swim, 0.72)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 9.0, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 165)])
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

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (28, 0, 0))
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
