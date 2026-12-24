"""Mangar or pike barbel (Luciobarbus esocinus), the hunting giant of the Tigris and Euphrates: model, texture and animations.

    python tools/species/mangar.py            writes the three asset files
    python tools/species/mangar.py --layout   writes a texture that shows the layout instead

A fish of 120 cm total length at real size: 16 units to the block, so 19.2 units from the snout to the tips of
the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above the
axis of the body, `x` to the right. Only `finish` turns that into units. Proportions are the mean of four
photographs of fish from the side: the gill cover ends at 25 %, the small eye lies at 7.6 % just under the
flat crown, the corner of the mouth is below its front edge, the body is 19 % deep, the dorsal fin stands
from 46.5 to 58.5 % above the pelvic fins at 50 %, the anal fin from 68.5 to 75 %, the tail stalk is 7.4 %
deep and the tail forked to 91.5 %. It is a barbel that hunts fish: the head is a long low wedge with fleshy lips, and of
the barbels only four short ones are left.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "mangar"
WIDTH, HEIGHT = 512, 256
UNIT = 19.2 / 100   # units of the game to one percent of the length
DENSITY = 4.6       # texels to one percent: a texel is about two and a half millimetres of fish
EYE_DENSITY = 12.0

# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. The back rises evenly to the
# dorsal fin, the belly is nearly straight.
OUTLINE = Profile(("top", "bot", "w"), [
    (18.0, 6.70, -8.25, 6.05),
    (25.0, 8.20, -8.75, 6.65),
    (32.0, 9.25, -9.10, 6.95),
    (40.0, 9.85, -9.25, 7.00),
    (47.0, 9.75, -9.10, 6.80),
    (59.5, 7.75, -7.75, 5.75),
    (68.0, 5.95, -5.85, 4.50),
    (76.0, 4.55, -3.90, 3.10),
    (80.0, 4.15, -3.35, 2.42),
    (84.5, 4.15, -3.25, 1.72),
    (89.5, 4.45, -3.55, 1.25),
])
JOINTS = (59.5, 76.0, 84.5)       # body | rear | tail | caudal fin
AXIS = 0.45                       # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Widest below the middle, so that most of
# the flank catches some light from above and the silver does not turn grey.
BODY_SHAPE = [(0.36, 0.028), (0.67, 0.118), (0.89, 0.272), (1.00, 0.590), (0.925, 0.785), (0.67, 0.920), (0.34, 0.982)]
TAIL_SHAPE = [(0.40, 0.040), (0.72, 0.145), (0.92, 0.300), (1.00, 0.570), (0.91, 0.765), (0.67, 0.900), (0.36, 0.975)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Points 0 to 2 are the flat crown, point 3
# is the edge of the skull over the eye; between points 3 and 4 lies the flat that carries the eye.
HEAD = [
    # tip of the snout: the thick upper lip, blunt and a little longer than the lower jaw
    [(0.00, 0.00, -0.46), (0.03, 0.86, -0.53), (0.10, 1.50, -0.76), (0.20, 1.86, -1.14), (0.28, 2.00, -1.68), (0.42, 1.92, -2.20),
     (0.36, 1.30, -2.24), (0.30, 0.60, -2.24), (0.28, 0.00, -2.24)],
    [(0.90, 0.00, 0.28), (0.92, 1.24, 0.20), (1.02, 2.14, -0.08), (1.12, 2.62, -0.62), (1.24, 2.84, -1.72), (1.32, 2.76, -2.46),
     (1.26, 1.95, -2.44), (1.20, 0.90, -2.32), (1.20, 0.00, -2.30)],
    [(2.60, 0.00, 0.94), (2.60, 1.38, 0.88), (2.64, 2.40, 0.62), (2.70, 2.94, 0.10), (2.80, 3.28, -1.74), (2.80, 3.20, -2.98),
     (2.80, 2.40, -2.90), (2.80, 1.30, -2.40), (2.80, 0.00, -2.20)],
    # before the eye: the snout is a little hollow between here and its tip
    [(5.30, 0.00, 2.02), (5.30, 1.60, 1.96), (5.30, 2.76, 1.70), (5.32, 3.36, 1.06), (5.30, 3.90, -1.90), (4.90, 3.86, -3.82),
     (4.90, 2.80, -3.60), (4.90, 1.60, -3.00), (4.90, 0.00, -2.70)],
    # behind the eye; the corner of the mouth lies further forward. The last points are the throat
    [(9.60, 0.00, 3.60), (9.60, 1.94, 3.53), (9.60, 3.38, 3.24), (9.62, 4.16, 2.64), (9.40, 4.76, -1.50), (7.20, 4.50, -4.72),
     (7.20, 3.74, -5.80), (7.20, 2.10, -6.42), (7.20, 0.00, -6.56)],
    # edge of the preopercle, sweeping forward to the throat
    [(15.80, 0.00, 5.78), (15.80, 2.34, 5.69), (16.00, 4.20, 5.22), (16.60, 5.26, 4.02), (17.70, 5.92, -0.60), (16.70, 5.52, -4.40),
     (14.90, 4.44, -6.66), (13.20, 2.42, -7.74), (12.40, 0.00, -7.90)],
    # rear edge of the gill cover
    [(21.80, 0.00, 7.54), (21.90, 2.54, 7.43), (22.40, 4.64, 6.86), (23.40, 5.94, 5.30), (25.20, 6.72, -0.20), (24.50, 6.26, -4.30),
     (22.20, 4.98, -6.96), (19.20, 2.70, -8.32), (18.20, 0.00, -8.50)],
]
STEP = (0.0, 0.0, 0.16, 0.38, 0.52, 0.48, 0.30, 0.08, 0.0)  # how far the gill cover stands out from the shoulder
JAW_LINE = [0.42, 1.32, 2.80, 4.90, 7.20]                   # d of the points that shape both jaws


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, JAW_LINE, [-2.16, -2.46, -2.98, -3.82, -4.72])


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
        section([31.0, 31.0, 31.2, 31.6, 32.2, 31.8, 30.6, 29.4, 29.0], BODY_SHAPE),
        section(39.0, BODY_SHAPE),
        section(49.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(68.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 5, 6, 11, 13, 14
EYE = dict(d=7.55, y=0.92, radius=0.88)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.26    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (416, 2), "eye": (416, 126), "jaw": (448, 126), "mouth": (416, 172), "gills": (426, 172), "barbel": (440, 172),
          "dorsal": (2, 150), "anal": (124, 150), "pectoral": (206, 150), "pelvic": (292, 150)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 46.5, 58.5
ANAL_START, ANAL_END = 68.5, 75.0
DORSAL_SLOPE = np.arctan2(top(DORSAL_START) - top(DORSAL_END), DORSAL_END - DORSAL_START)

# Barbels of the right side, as points (d, x, y) from the root to the tip, with the width there: one hangs from the
# edge of the snout, one from the corner of the mouth. Both are short and thin in this species.
BARBELS = {
    "rostral": ([(1.90, 3.00, -1.85), (2.40, 3.55, -3.10), (3.40, 3.62, -4.40)], (0.40, 0.34, 0.22)),
    "maxillary": ([(6.10, 4.05, -4.10), (6.90, 4.75, -5.50), (8.40, 4.95, -6.90)], (0.44, 0.38, 0.24)),
}


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Three unbranched rays lean on each other in front, eight branched ones follow. The edge is a little hollow.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.7, DORSAL_START + 1.4], np.linspace(DORSAL_START + 2.6, DORSAL_END, 8)])
    dorsal = lean(bases, [4.0, 7.9, 10.8, 10.9, 9.8, 8.7, 7.7, 6.9, 6.3, 5.7, 5.2], np.interp(np.arange(11), [0, 2, 10], [42, 45, 60]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.5, ANAL_START + 1.1], np.linspace(ANAL_START + 2.0, ANAL_END, 6)])
    anal = lean(bases, [4.6, 8.4, 10.6, 10.9, 10.2, 9.0, 7.8, 6.7, 5.7], np.interp(np.arange(9), [0, 2, 8], [38, 41, 58]), down=True)

    # Tail fin: deeply forked, the lobes broad with rounded points.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    stops = [0, 0.1, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0]
    far = np.interp(share, stops, [91.5, 92.2, 93.9, 97.0, 99.1, 99.7, 100.0, 99.3, 96.8])
    wide = np.interp(share, stops, [0, 1.0, 2.1, 4.5, 7.0, 8.3, 9.5, 10.5, 10.8])
    caudal = [((85.1 + 1.3 * (1 - s), AXIS + 3.55 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 15):
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [5.6, 7.4, 9.6, 11.4, 12.7, 13.2, 13.0, 12.0])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-31, -11, 3]))
        base = np.array([0.3 * t, 1.15 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [5.8, 7.6, 9.1, 10.0, 10.2, 9.4])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-33, -9, 10]))
        base = np.array([0.0, 1.05 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 10], pad=0.4, embed=1.2),
        "anal": Fin(anal, [0, 2, 5, 8], pad=0.4, embed=1.2),
        "caudal": Fin(caudal, [0, 2, 6, 10, 14, 18, 20], pad=0.3, embed=1.4),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], pad=0.4, embed=1.4),
        "pelvic": Fin(pelvic, [0, 3, 6, 9], pad=0.4, embed=1.3),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.15, -6.0, 24.6])
PECTORAL_ALONG = unit([0.42, -0.22, 0.86])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, -0.2]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.0, -7.95, 50.0])
PELVIC_ALONG = unit([0.34, -0.34, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))

# The lower jaw: a trough a little shorter than the upper jaw. At each ring the middle of the floor, the lip, the side,
# the chin beside the middle and its middle: d, half width, height.
JAW = [
    [(0.40, 0.00, -2.40), (0.72, 1.98, -2.32), (0.84, 1.88, -3.10), (0.60, 1.10, -3.58), (0.50, 0.00, -3.68)],
    [(2.80, 0.00, -3.30), (2.80, 3.02, -3.02), (2.80, 2.78, -4.10), (2.80, 1.60, -4.78), (2.80, 0.00, -4.92)],
    [(4.90, 0.00, -4.20), (4.95, 3.74, -3.88), (4.95, 3.28, -5.00), (4.95, 1.84, -5.60), (4.95, 0.00, -5.74)],
    [(7.50, 0.00, -5.30), (7.60, 4.66, -4.88), (7.60, 3.94, -6.06), (7.60, 2.20, -6.68), (7.60, 0.00, -6.82)],
]
JAW_PIVOT = np.array([0.0, -4.85, 7.1])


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
    add_barbels(body)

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
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0096)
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
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + corner + (1.0, 0.3) for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)


def add_barbels(mesh):
    """Each barbel is one thin strip, broad side outwards, so that it shows from the side as well as from below."""
    for row, (points, widths) in enumerate(BARBELS.values()):
        points = np.array([(x, y, d) for d, x, y in points])
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        x, y = LAYOUT["barbel"][0], LAYOUT["barbel"][1] + 3 + 7 * row
        for side in (1, -1):
            for i in range(len(points) - 1):
                quad = []
                for j, sign in ((i, 1), (i + 1, 1), (i + 1, -1), (i, -1)):
                    way = points[min(j + 1, len(points) - 1)] - points[max(j - 1, 0)]
                    across = unit(np.cross(way, [1, 0.25, 0]))
                    quad.append(((points[j] + sign * widths[j] / 2 * across) * (side, 1, 1), (x + 1 + arc[j] * DENSITY, y + 1.6 * sign), (arc[j] / arc[-1], sign)))
                mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0.3, 0), island="barbel", attrs=[a for _, _, a in quad], mirrored=side < 0)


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

# Olive with a gleam of old gold above, silver on the flanks, a white belly. Painted bright and a little warm: a flank
# that faces east or west shows less than half of it.
GIRTH = [0.00, 0.08, 0.16, 0.25, 0.34, 0.44, 0.56, 0.70, 0.84, 1.00]
BACK_TO_BELLY = (GIRTH, [(86, 86, 58), (99, 98, 65), (134, 130, 90), (180, 172, 128), (218, 209, 168), (242, 234, 202), (252, 244, 216), (255, 249, 226), (255, 251, 236), (255, 252, 242)])
# The dark base of the scales: a clear net on the back and the upper flank, faint on the silver.
NET = (GIRTH, [(44, 45, 30), (48, 49, 32), (58, 58, 38), (80, 78, 52), (112, 108, 78), (142, 138, 110), (174, 169, 146), (208, 203, 186), (238, 234, 222), (252, 249, 240)])
# On the head by the corners of the rings instead of by girth: the olive crown ends above the eye, the cheek is a cool grey silver.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.8, 3.12, 3.45, 4.0, 5.0, 6.0, 8.0],
                  [(96, 92, 60), (100, 95, 62), (112, 106, 70), (132, 124, 84), (158, 154, 126), (200, 197, 172), (238, 232, 208), (254, 247, 228), (255, 251, 242), (255, 253, 246)])
LATERAL_LINE = ([25.0, 28.5, 33.0, 40.0, 50.0, 62.0, 76.0, 88.0], [2.6, 1.5, 0.6, 0.0, -0.2, 0.0, 0.35, 0.45])
SCALE = 5                                       # texels from one scale to the next: nearly sixty along the lateral line
ROW = ([25.0, 45.0, 60.0, 76.0, 85.0], [1.12, 1.12, 1.02, 0.84, 0.80])   # distance of the rows of scales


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
    # Medium scales, five texels long and four or five high, each row shifted by half a scale: a dark crescent where one
    # comes out from under the other, a soft seam between the rows and a light spot in the middle of each.
    # Some rows are off by a texel more: from some way off a regular grid would show as upright bars.
    row = rows(d, ring, t)
    j = np.floor(row + 0.5)
    place = xs + 3 * (j % 2) + (paintkit.cell_random(j + 80, 0, 17) > 0.5)
    along, seam = place % SCALE, np.abs(row + 0.5 - j - 0.5)
    chance = paintkit.cell_random(place // SCALE, j + 80, 5)

    colour = ramp(t, *BACK_TO_BELLY)
    # old gold on the upper flank and a cool sheen on the silver, both in large soft patches
    colour = mix(colour, (234, 204, 118), 0.30 * step(0.06, 0.18, t) * step(0.48, 0.32, t) * (0.35 + 0.65 * noise(d / 9 + 3, t * 5, 9)))
    colour = mix(colour, (218, 228, 220), 0.20 * step(0.40, 0.52, t) * step(0.80, 0.64, t) * (0.3 + 0.7 * noise(d / 11, t * 4, 8)))
    colour *= (1 + 0.10 * (chance - 0.5) * step(0.95, 0.6, t))[..., None]
    dark = ramp(t, *NET)
    colour = mix(colour, (255, 248, 214), 0.24 * ((along == 2) | (along == 3)) * (seam < 0.30) * step(0.04, 0.16, t) * step(0.85, 0.60, t))
    colour = mix(colour, dark, np.select([(along == 0) & (seam < 0.38), (along == 0) | ((along == 1) & (seam > 0.24)), seam > 0.38], [0.54, 0.36, 0.16], 0.0))
    # lateral line: a fine olive line, one dash to a scale
    on_line = (np.abs(row * np.interp(d, *ROW) * DENSITY) < 0.55) & (d > 26) & (d < 85.5)
    colour = mix(colour, (128, 120, 88), 0.40 * on_line * (along > 0))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.88, 0.96, 1.0, 1.03, 1.02, 1.00, 0.96, 0.97, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d / 6, t * 7, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.20 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.07 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # the last scales take on the warm colour of the fin; a soft edge
    colour = mix(colour, (196, 172, 92), 0.46 * step(FIRST_CAUDAL - 0.45, FIRST_CAUDAL + 0.6, ring))
    colour *= (1 - 0.17 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.3, ring) * step(1.5, 3.0, k))[..., None]     # these faces look backwards into the light
    # the shaded band of skin behind the gill cover
    colour *= (1 - 0.36 * step(GILL_RING + 1.30, GILL_RING + 1.0, ring) * (k > 1.6) * (k < 6.6))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: a flat olive crown, a long grey silver cheek and a large gill cover with a bluish shine.
    Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) / 1.9, block(t) * 13, 2)
    head = ramp(k + 0.34 * (fleck - 0.5), *HEAD_TO_THROAT)
    head = mix(head, (136, 130, 96), 0.50 * step(6.4, 2.6, d) * step(4.4, 3.3, k) * (y > mouth(d) + 0.6))      # the snout before the eyes
    head *= (1 + 0.08 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    sides = step(6.6, 5.6, k)       # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights, places = [-7.0, -5.8, -3.4, -0.6, 2.4, 4.2], [12.8, 14.9, 17.0, 17.5, 17.0, 16.4]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = (d > np.interp(y, heights, places)) & (k > 3.05)
    cheek = ~behind & (d > 9) & (y < 3.4) & (k > 3.05)
    head *= (1 + cheek * sides * (0.06 * step(3.4, 0.8, np.hypot((d - 12.6) * 0.8, (y + 2.0) * 1.1)) - 0.15 * step(1.2, 0.2, crease)))[..., None]
    head = mix(head, (255, 250, 226), 0.45 * behind * sides * step(0.2, 0.5, crease) * step(2.2, 0.8, crease))
    # the bluish field on the upper part of the gill cover, and a streak of it over the cheek to the eye
    field = step(4.4, 2.2, np.hypot((d - 20.6) * 0.95, (y - 1.4) * 0.85))
    head = mix(head, (160, 172, 168), 0.50 * field * behind)
    streak = step(1.5, 0.4, np.abs(y - np.interp(d, [6.0, 9.0, 16.0], [-0.9, -0.1, 1.7])))
    head = mix(head, (166, 176, 170), 0.50 * streak * step(8.4, 10.5, d) * step(17.0, 14.0, d) * ~behind * (k > 2.9))
    sheen = np.round(step(0.45, 0.75, noise(block(d) / 1.7, block(y) / 1.7, 4)) * 3) / 3
    head = mix(head, (252, 244, 212), 0.26 * (behind * (1 - 0.8 * field) + cheek) * sheen * sides)
    # the olive of the crown reaches down over the snout and past the eye, and ends in a dusky, uneven border
    border = np.interp(d, [0.5, 6.0, 9.0, 13.0, 17.0, 20.0], [-1.4, 0.0, 1.2, 2.5, 3.7, 4.9]) + 0.9 * (fleck - 0.5)
    dusk = (k > 2.9) * (d < 20) * (k < 4.6)
    head = mix(head, (166, 156, 116), 0.62 * dusk * step(border - 0.5, border + 0.5, y))
    head = mix(head, (128, 122, 96), 0.34 * dusk * (d > 5) * step(1.0, 0.2, np.abs(y - border - 0.3)))
    head = mix(head, (118, 108, 82), 0.50 * sides * (crease < 0.18) * (y < 3.8))
    # seam between gill cover and the bone below it
    seam, _ = paintkit.polyline_distance(d, y, [(16.6, -4.6), (19.4, -5.7), (22.6, -5.0)])
    head = mix(head, (166, 152, 120), 0.55 * (seam < 0.15) * sides)
    # pale skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, (236, 220, 190), 0.60 * (ring > GILL_RING - 0.10) * (k > 3.05) * (k < 6.7))
    head = mix(head, (128, 116, 90), 0.52 * (np.abs(ring - GILL_RING + 0.135) < 0.022) * (k > 3.05) * (k < 6.4))
    # the brow: the edge of the flat skull throws a shadow on the eye
    brow = (d > 5.9) & (d < 10.0) & (k > 2.94) & (k < 3.14)
    head = mix(head, (74, 70, 50), 0.60 * brow * step(10.0, 8.8, d))
    # the fold of skin behind the corner of the mouth
    fold, _ = paintkit.polyline_distance(d, y, [(7.6, -3.9), (8.3, -4.6), (8.3, -5.5)])
    head = mix(head, (150, 130, 104), 0.55 * (fold < 0.17))

    # Thick, fleshy, rosy lips round the front of the mouth, a nostril in front of the eye.
    above = y - mouth(d)
    front = (d < 7.5) & (k <= LIP + 0.01) & (k > 3.2)
    height = np.interp(d, [0.6, 2.0, 4.5, 7.0, 7.5], [1.00, 0.95, 0.90, 0.75, 0.4])
    lip = front & (above < height)
    head = mix(head, (244, 204, 188), 0.90 * lip)
    head = mix(head, (134, 118, 88), 0.55 * front * ~lip * (above < height + 0.24) * (d > 2.4))
    head = mix(head, (120, 66, 58), 0.85 * front * (above < 0.24))
    head = mix(head, (204, 184, 150), 0.70 * step(1.20, 0.5, ring) * step(1.2, 2.6, k) * ~lip * (k < 4.3))     # the steep front of the snout gets the least light of all
    head *= (1 + 0.16 * step(0.3, 0.05, ring) * (k < 4))[..., None]
    head = mix(head, (44, 42, 32), 0.85 * (np.hypot((d - 5.2) / 0.42, (k - 2.55) / 0.24) < 1))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.6, 2.0, 3.0, 4.0], [(250, 216, 200), (250, 222, 206), (253, 242, 230), (255, 250, 240), (255, 253, 246)])
    lip = np.interp(d, *zip(*[(ring_[1][0], ring_[1][2]) for ring_ in JAW]))
    colour = mix(colour, (176, 152, 120), 0.45 * (np.abs(lip - y - 0.86) < 0.13) * step(1.4, 2.6, d) * (k < 2.2))      # fold under the lower lip
    colour *= (1 + 0.04 * (noise(d * 0.7, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (248, 208, 192), 0.8 * step(2.4, 1.0, d) * step(3.6, 2.2, k))    # the lip goes round the tip of the jaw
    return mix(colour, (132, 78, 68), 0.55 * (lip - y < 0.16))


def paint_barbel(attrs):
    """Pale flesh, a little darker towards the root."""
    return ramp(attrs[..., 0], [0.0, 0.3, 1.0], [(206, 168, 150), (240, 212, 190), (252, 236, 218)])


def paint_eye(attrs):
    """A small eye: pale silver-gold iris, dusky above, with a bright ring round the pupil and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    size = EYE["radius"]
    radius = np.hypot(a, b) / size
    colour = ramp(b / size, [-0.95, -0.3, 0.35, 0.9], [(248, 238, 186), (238, 222, 146), (206, 186, 108), (124, 112, 70)])
    colour = np.where(((radius > 0.50) & (radius < 0.64))[..., None], (255, 242, 176), colour)
    colour = np.where((radius <= 0.50)[..., None], (12, 13, 16), colour)
    colour = np.where((radius > 0.93)[..., None], (112, 106, 82), colour)
    rim = ramp(b / size, [-1.3, -0.4, 0.4, 1.2], [(222, 218, 200), (200, 196, 172), (150, 144, 112), (112, 106, 72)])
    colour = np.where((radius > 1.06)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.20)) < 0.12)[..., None], (248, 248, 244), colour)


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
    """Olive grey all over, a little warmer in the middle."""
    colour = fan(m, [0.0, 0.25, 0.65, 1.0], [(150, 138, 92), (180, 168, 118), (194, 184, 138), (178, 172, 138)], 7, (124, 116, 80), edge_colour=(150, 140, 98))
    return colour, cut(m)


def paint_anal(m):
    """Orange-yellow like the pelvic fins, with a pale edge."""
    colour = fan(m, [0.0, 0.3, 0.7, 1.0], [(246, 214, 160), (250, 206, 124), (250, 200, 108), (248, 226, 180)], 11, (206, 150, 76), edge_colour=(252, 232, 192))
    return colour, cut(m)


def paint_pelvic(m):
    colour = fan(m, [0.0, 0.3, 0.7, 1.0], [(246, 220, 176), (248, 208, 132), (246, 200, 114), (240, 220, 180)], 12, (202, 150, 82), edge=0.5, edge_colour=(250, 232, 196), width=0.24)
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return 0.80 * colour, cut(m)


def paint_caudal(m):
    """Olive yellow, warmest in the middle of the lobes, with a greyish edge."""
    colour = ramp(m.along, [0.0, 0.2, 0.5, 0.82, 1.0], [(196, 170, 88), (226, 192, 88), (238, 200, 92), (226, 196, 112), (186, 170, 116)])
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.18 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    colour *= (1 - 0.14 * step(0.88, 0.98, np.abs(m.position * 2 - 1)))[..., None]
    return colour, cut(m)


def paint_pectoral(m):
    """Greyish with a tinge of yellow and a dusky front edge."""
    colour = fan(m, [0.0, 0.2, 0.6, 1.0], [(222, 206, 166), (218, 200, 150), (210, 192, 142), (200, 188, 154)], 14, (176, 156, 114), strength=0.28, edge=0.45, edge_colour=(150, 136, 102), width=0.24)
    return 0.94 * colour, cut(m, 0.015)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (206, 142, 132)), ("gills", (138, 118, 92))):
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
    idle.track("root", "position", lambda phase: (0, 0.10 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, 0.7 lengths per second at one slow beat of the tail: a stiff trunk and a strong tail.
    swim = animkit.Clip(1.0, 24)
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
    flop.track("root", "position", lambda phase: (0, ground + 1.0 * max(0.0, -curl(phase)) + 0.4 * max(0.0, curl(phase)), 0))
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
