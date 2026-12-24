"""Ripon barbel (Labeobarbus altianalis) of Lake Victoria and its rivers: model, texture and animations.

    python tools/species/ripon_barbel.py            writes the three asset files
    python tools/species/ripon_barbel.py --layout   writes a texture that shows the layout instead

An adult of 50 cm total length at real size: 16 units to the block, so 8 units from the snout to the tips of the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above the
axis of the body, `x` to the right. Only `finish` turns that into units. Proportions are measured on four
photographs of living fish from the side: the gill cover ends at 20 %, the eye lies at 7.8 %, the thick lips
reach back to 5.4 %, the body is 24 % deep under the first ray of the dorsal fin, which stands at 41 % right above
the pelvic fins; the anal fin starts at 62 %, is higher than it is long and reaches to 75 %, the tail stalk is 9 %
deep, the scales end at 80 % and the tail is forked to 88 %. Along the lateral line lie about 34 large scales.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "ripon_barbel"
WIDTH, HEIGHT = 512, 256
UNIT = 8.0 / 100    # units of the game to one percent of the length
DENSITY = 5.0       # texels to one percent: a texel is a millimetre of fish
EYE_DENSITY = 9.0

# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. The nape rises in one long curve
# to the dorsal fin, and behind it the back falls steeply to the tail stalk.
OUTLINE = Profile(("top", "bot", "w"), [
    (16.0, 8.10, -7.30, 5.60),
    (20.0, 9.75, -8.30, 6.05),
    (28.0, 11.95, -9.95, 6.60),
    (41.5, 13.40, -10.90, 6.55),
    (50.0, 10.75, -10.45, 5.75),
    (58.0, 7.20, -9.35, 4.60),
    (66.0, 5.35, -6.95, 3.35),
    (74.0, 4.60, -4.80, 2.20),
    (80.0, 4.70, -4.60, 1.55),
    (86.0, 4.90, -4.80, 1.10),
])
JOINTS = (58.0, 74.0, 80.0)       # body | rear | tail | caudal fin
AXIS = 0.05                       # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The back is narrow, the flank widest
# below the middle, so that most of it leans up into the light and stays bright.
BODY_SHAPE = [(0.36, 0.030), (0.68, 0.125), (0.885, 0.285), (1.00, 0.620), (0.93, 0.815), (0.58, 0.952)]
TAIL_SHAPE = [(0.42, 0.045), (0.74, 0.150), (0.93, 0.310), (1.00, 0.610), (0.92, 0.790), (0.56, 0.935)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 4         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Points 0 to 2 are the rounded crown; point 3 is
# its edge over the eye; between points 3 and 4 lies the flat that carries the eye.
HEAD = [
    # the pointed tip of the snout, which overhangs the mouth a little
    [(0.00, 0.00, 0.50), (0.05, 0.72, 0.44), (0.20, 1.22, 0.20), (0.42, 1.46, -0.16), (0.80, 1.56, -0.84),
     (0.72, 1.00, -0.88), (0.66, 0.50, -0.88), (0.64, 0.00, -0.88)],
    [(1.30, 0.00, 1.48), (1.30, 1.06, 1.39), (1.40, 1.88, 1.06), (1.60, 2.28, 0.48), (2.00, 2.66, -1.36),
     (1.90, 1.75, -1.34), (1.84, 0.88, -1.28), (1.80, 0.00, -1.26)],
    [(3.10, 0.00, 2.50), (3.10, 1.36, 2.41), (3.15, 2.44, 2.04), (3.25, 2.96, 1.42), (3.55, 3.50, -2.06),
     (3.50, 2.30, -1.95), (3.50, 1.15, -1.66), (3.50, 0.00, -1.56)],
    # before the eye, and at its lower end the corner of the mouth; the last points are the throat
    [(5.40, 0.00, 3.56), (5.40, 1.62, 3.46), (5.40, 2.92, 3.08), (5.40, 3.46, 2.50), (5.55, 4.10, -2.90),
     (5.60, 3.50, -4.20), (5.60, 2.00, -4.80), (5.60, 0.00, -4.92)],
    # behind the eye
    [(10.30, 0.00, 5.66), (10.30, 2.00, 5.56), (10.30, 3.64, 5.12), (10.35, 4.34, 4.36), (10.40, 5.08, -1.90),
     (10.00, 4.36, -4.40), (9.60, 2.46, -5.60), (9.40, 0.00, -5.80)],
    # edge of the preopercle, sweeping forward to the throat
    [(13.60, 0.00, 7.10), (13.60, 2.20, 6.98), (13.70, 4.14, 6.38), (14.00, 5.06, 5.32), (14.30, 5.72, -1.90),
     (13.60, 4.94, -4.80), (12.60, 2.76, -6.28), (12.00, 0.00, -6.52)],
    # rear edge of the gill cover
    [(17.00, 0.00, 8.55), (17.10, 2.34, 8.38), (17.50, 4.46, 7.56), (18.50, 5.72, 5.60), (20.40, 6.26, -1.80),
     (19.50, 5.60, -4.90), (17.40, 3.20, -7.05), (16.40, 0.00, -7.40)],
]
STEP = (0.0, 0.0, 0.10, 0.36, 0.54, 0.44, 0.22, 0.0)        # how far the gill cover stands out from the shoulder
JAW_LINE = [0.80, 2.00, 3.55, 5.55]                         # d of the points that shape both jaws


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, JAW_LINE, [-0.84, -1.36, -2.06, -2.90])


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
    end[:, 2] += (0.6, 1.4, 2.2, 2.9, 3.1, 2.7, 1.7, 0.6)
    return [
        *head,
        shoulder,
        section([27.6, 27.6, 27.8, 28.2, 28.8, 28.4, 27.2, 26.6], BODY_SHAPE),
        section(41.5, BODY_SHAPE),
        section(50.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(66.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 6, 11, 13, 14
EYE = dict(d=7.85, y=1.62, radius=1.38)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.26    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner. The tail fin lies on its side.
LAYOUT = {"skin": (2, 2), "caudal": (2, 146), "dorsal": (152, 156), "anal": (270, 162), "pectoral": (362, 162), "pelvic": (428, 40),
          "eye": (436, 2), "jaw": (364, 214), "mouth": (476, 2), "gills": (486, 2), "barbel": (476, 12)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 41.2, 56.8
ANAL_START, ANAL_END = 61.8, 69.4
DORSAL_SLOPE = np.arctan2(top(DORSAL_START) - top(DORSAL_END), DORSAL_END - DORSAL_START)

# Barbels of the right side, as points (d, x, y) from the root to the tip, with the width there: one in front
# at the edge of the snout, a longer one at the corner of the mouth.
BARBELS = {
    "rostral": ([(1.55, 2.25, -0.22), (1.35, 3.05, -1.75), (1.95, 3.30, -3.35)], (0.46, 0.40, 0.26)),
    "maxillary": ([(5.05, 4.00, -2.45), (5.60, 4.85, -4.50), (7.40, 5.15, -6.55)], (0.54, 0.46, 0.28)),
}


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


class Turned(Fin):
    """A fin that lies on its side on the texture, where it would be too high upright."""

    def pixel(self, pq, density, corner):
        pq = np.asarray(pq, float)
        return np.stack([corner[0] + (self.high[1] - pq[..., 1]) * density, corner[1] + (pq[..., 0] - self.low[0]) * density], axis=-1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Two short rays lean on the strong bony spine, ten branched ones follow; the edge is deeply hollow.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.7, DORSAL_START + 1.5], np.linspace(DORSAL_START + 2.8, DORSAL_END, 10)])
    dorsal = lean(bases, [5.0, 10.6, 16.8, 16.4, 14.2, 12.0, 10.4, 9.1, 8.1, 7.4, 6.9, 6.6, 6.4], np.interp(np.arange(13), [0, 2, 12], [47, 47, 62]))
    # The name of the species says "high anal fin": it is twice as high as its base is long.
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.7], np.linspace(ANAL_START + 1.5, ANAL_END, 6)])
    anal = lean(bases, [5.4, 10.4, 14.3, 15.2, 14.6, 12.6, 10.2, 8.0], np.interp(np.arange(8), [0, 2, 7], [45, 46, 58]), down=True)

    # Tail fin: large and deeply forked, both lobes pointed, the lower one a little longer.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    stops = [0, 0.1, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0]     # the outermost ray is a short one, which rounds the outer edge
    far = np.interp(share, stops, [88.0, 88.7, 90.0, 92.6, 95.4, 97.2, 98.6, 99.7, 90.6]) + np.where(spread < 0, 0.3, -0.9) * step(0.3, 0.9, share)
    wide = np.interp(share, stops, [0, 1.1, 2.4, 5.2, 8.0, 10.3, 12.3, 13.8, 10.2])
    caudal = [((80.6 + 1.2 * (1 - s), AXIS + 4.1 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 15):
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [5.4, 7.4, 10.0, 12.6, 15.0, 16.4, 16.6, 15.6])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-31, -10, 3]))
        base = np.array([0.3 * t, 1.35 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [6.0, 8.2, 10.6, 12.4, 13.2, 12.6])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -9, 7]))
        base = np.array([0.0, 1.20 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 12], pad=0.4, embed=1.3),
        "anal": Fin(anal, [0, 2, 4, 7], pad=0.4, embed=1.3),
        "caudal": Turned(caudal, [0, 1, 6, 10, 14, 19, 20], pad=0.3, embed=1.4),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], pad=0.4, embed=1.4),
        "pelvic": Fin(pelvic, [0, 3, 9], pad=0.4, embed=1.3),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.85, -5.30, 20.2])
PECTORAL_ALONG = unit([0.42, -0.34, 0.84])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.80, 0.70, 0.0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.7, -9.90, 41.0])
PELVIC_ALONG = unit([0.36, -0.46, 0.81])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))

# The lower jaw: a trough a little shorter than the upper jaw, with a thick lip that swells beyond the upper one. At each
# ring the middle of the floor, the lip, the side, the chin beside the middle and its middle: d, half width, height.
JAW = [
    [(1.05, 0.00, -0.95), (1.30, 1.66, -1.02), (1.00, 1.86, -1.90), (1.35, 1.05, -2.55), (1.30, 0.00, -2.62)],
    [(3.40, 0.00, -2.20), (3.40, 3.30, -2.06), (3.30, 3.52, -3.02), (3.40, 1.95, -3.92), (3.40, 0.00, -4.04)],
    [(5.95, 0.00, -3.60), (5.95, 4.16, -3.02), (5.95, 4.08, -3.90), (5.95, 2.06, -4.92), (5.95, 0.00, -5.04)],
]
JAW_PIVOT = np.array([0.0, -3.10, 5.6])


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
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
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
    add_barbels(body)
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
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0105)
    finish(model)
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
            # all of the front is lip: it shows the strip of the side that lies between the edge and the fold
            low = lambda j: (chin.rings[0][1, 1] - chin.rings[0][j, 1]) / np.ptp(chin.rings[0][:, 1])
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners],
                    [chin.flat[0][1] + corner + (2.0 + chin.rings[0][j, 0], 0.6 + 2.8 * max(0.0, low(j))) for j in corners],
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


def finish(model):
    """Turns percent of the length into units of the game: the middle of the fish at z = 0, the lowest tip of a
    fin at y = 0."""
    meshes = [*(bone.mesh for bone in model.bones.values()), *model.far.values()]
    # the simple skin shares some faces with the full one
    faces = {id(face): face for mesh in meshes for face in mesh.faces}.values()

    def in_game(point):
        x, y, d = point
        return x * UNIT, (y - lowest()) * UNIT, (d - 50) * UNIT
    for bone in model.bones.values():
        bone.pivot = in_game(bone.pivot)
    for face in faces:
        face.points = [in_game(point) for point in face.points]


def lowest():
    """Height of the lowest tip of a fin."""
    parts = fins()
    paired = ((parts["pectoral"], PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), (parts["pelvic"], PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS))
    return min([tip[1] for _, tip in parts["anal"].rays] + [(origin + p * along + q * across)[1] for fin, origin, along, across in paired for _, (p, q) in fin.rays])


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    front, behind = CORNER_RING, CORNER_RING + 1
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((front, 3), (behind, 3), (behind, 4), (front, 4))])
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

    foot, rim, dome = circle(SOCKET, -0.16), circle(EYE_RIM, 0.26), circle(0.66, 0.54)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.35)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Dark olive bronze above, silver with a breath of gold on the flanks, white below. A flank that faces east or west shows
# only about half of what is painted, so the flank is kept as bright as it can be.
GIRTH = [0.00, 0.08, 0.16, 0.25, 0.34, 0.46, 0.58, 0.70, 0.84, 1.00]
BACK_TO_BELLY = (GIRTH, [(106, 101, 70), (120, 113, 75), (146, 137, 90), (190, 176, 118), (238, 222, 160), (255, 241, 192), (255, 244, 208), (255, 246, 222), (255, 248, 234), (255, 250, 242)])
# The dark base of the scales: nearly black on the back, fading out towards the belly.
BASES = (GIRTH, [(40, 38, 30), (40, 38, 29), (44, 42, 31), (54, 51, 36), (80, 75, 52), (132, 123, 88), (184, 174, 136), (214, 205, 174), (236, 229, 208), (250, 244, 232)])
# On the head by the corners of the rings instead of by girth: the dark crown ends where the cheek begins.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.7, 3.05, 3.3, 3.6, 4.0, 5.0, 7.0],
                  [(92, 86, 60), (94, 88, 60), (104, 97, 64), (124, 115, 74), (164, 152, 100), (214, 200, 142), (246, 232, 180), (255, 242, 206), (255, 246, 224), (255, 248, 236)])
LATERAL_LINE = ([20.0, 24.0, 30.0, 40.0, 50.0, 62.0, 75.0, 88.0], [2.0, 1.0, 0.1, -0.6, -0.6, -0.3, 0.0, 0.1])
FIRST_SCALE = 19.4                              # where the lateral line starts
COLUMNS = ((18, 10), (16, 8))                   # scales along it and their length in texels
ROW = ([20.0, 42.0, 58.0, 74.0, 80.0], [2.35, 2.55, 2.25, 1.75, 1.70])   # distance of the rows of scales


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


def scales(xs, row):
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `size`, its length in texels, `v` its
    distance from the middle of the row, and the numbers of row and column. Scales are rounded behind and each
    covers the one after it. Their columns are whole texels long, which keeps the net regular."""
    edges = np.concatenate([[0], np.cumsum(np.concatenate([[size] * count for count, size in COLUMNS]))])
    x = xs - np.floor(LAYOUT["skin"][0] + FIRST_SCALE * DENSITY)
    place = np.interp(x, edges, np.arange(len(edges)))
    place = np.where(x < 0, x / COLUMNS[0][1], place)
    size = np.where(place < COLUMNS[0][0], COLUMNS[0][1], COLUMNS[1][1])
    best = None
    for offset in (0, 1):
        j = np.floor(row) + offset
        v = row - j
        shift = 0.5 * (j % 2)
        reach = 1 - 0.60 * np.abs(v / 0.8) ** 1.7
        i = np.ceil(place - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - place) * size, np.abs(v), j, i])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    _, rim, v, j, i = best
    return rim, size, v, j, i


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows(d, ring, t)
    rim, size, v, j, i = scales(xs, row)
    chance = paintkit.cell_random(i, j + 40, 5)

    colour, dark = ramp(t, *BACK_TO_BELLY), ramp(t, *BASES)
    # a warm gleam along the upper flank, in patches, and single scales that shine more or less than their neighbours
    colour = mix(colour, (255, 222, 132), 0.42 * step(0.20, 0.32, t) * step(0.66, 0.46, t) * (0.2 + 0.8 * noise(d / 9 + 3, t * 5, 9)))
    colour *= (1 - 0.08 * chance * step(0.95, 0.6, t))[..., None]
    # The free part of each scale is pale, and its base, where it comes out from under the one before it, is dark: a
    # crescent that follows the round edge of that scale. On the back only a pale spot is left of the scale.
    from_base = size - rim
    pale = step(0.42, 0.78, from_base / size) * step(0.72, 0.36, v)
    colour = mix(colour, (255, 244, 196), 0.50 * pale * step(0.02, 0.22, t) * step(0.9, 0.6, t))
    behind = lambda n: (np.roll(j, n, axis=1) != j) | (np.roll(i, n, axis=1) != i)
    near = lambda n: behind(n) & np.roll(mask, n, axis=1)
    reach = np.interp(t, [0.0, 0.2, 0.4, 0.6, 1.0], [1.0, 1.0, 0.86, 0.30, 0.0])
    colour = mix(colour, dark, np.select([near(1), near(2), near(3), near(4)], [0.88, 0.80 * reach + 0.06, 0.70 * reach, 0.42 * reach], 0.0))
    # lateral line: one dash to a scale
    on_line = (np.abs(row * np.interp(d, *ROW) * DENSITY) < 0.55) & (d > 21) & (d < 80)
    colour = mix(colour, (120, 110, 80), 0.50 * on_line * (rim > 2.5))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= (1 - 0.05 * noise(d / 6, t * 7, 1))[..., None]
    colour *= (1 - 0.16 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END))[..., None]
    # rosy skin round the root of the anal fin and at the end of the tail stalk
    colour = mix(colour, (255, 206, 184), 0.45 * step(0.84, 0.97, t) * step(58, 62, d) * step(73, 69, d))
    colour = mix(colour, (246, 216, 180), 0.40 * step(FIRST_CAUDAL - 0.35, FIRST_CAUDAL + 0.3, ring) * step(1.6, 2.6, k))
    # shadow behind the gill cover
    colour *= (1 - 0.40 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 1.6) * (k < 5.8))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: a dark olive crown, a pale silvery cheek and gill cover, thick pink lips.
    Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) / 1.9, block(t) * 13, 2)
    head = ramp(k + 0.20 * (fleck - 0.5), *HEAD_TO_THROAT)
    head *= (1 + 0.06 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    sides = step(5.8, 4.9, k)       # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights, places = [-6.0, -4.6, -2.4, 0.4, 3.0, 5.0], [10.6, 12.1, 13.0, 13.5, 13.5, 13.2]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = (d > np.interp(y, heights, places)) & (k > 3.05)
    cheek = ~behind & (d > 8.6) & (y < 3.4)
    head *= (1 - cheek * sides * 0.10 * step(1.1, 0.2, crease))[..., None]
    head = mix(head, (255, 252, 232), 0.50 * behind * sides * step(0.2, 0.5, crease) * step(2.0, 0.8, crease))
    gold = np.round(step(0.30, 0.72, noise(block(d) / 2.6, block(y) / 2.6, 4)) * 3) / 3
    head = mix(head, (246, 214, 124), 0.42 * behind * gold * sides * step(5.0, 3.0, y))
    # a dusky smudge on the upper gill cover
    head = mix(head, (134, 124, 84), 0.55 * behind * step(2.4, 0.9, np.hypot((d - 15.4) / 1.1, y - 3.3)))
    # the olive of the crown reaches down over the snout and round the eye, and ends in an uneven border
    border = np.interp(d, [0.3, 3.0, 5.5, 8.0, 10.5, 13.0, 18.0], [-0.1, 0.3, 0.2, 0.1, 2.2, 3.5, 4.8]) + 0.9 * (fleck - 0.5)
    head = mix(head, (134, 124, 82), 0.70 * (k > 2.9) * (k < 4.0) * step(border - 0.6, border + 0.6, y))
    head = mix(head, (112, 104, 74), 0.60 * sides * (crease < 0.17) * (y < 4.6))
    seam, _ = paintkit.polyline_distance(d, y, [(13.0, -4.0), (16.2, -3.6), (18.9, -1.6)])
    head = mix(head, (176, 160, 122), 0.55 * (seam < 0.15) * sides)
    # pale skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, (250, 238, 208), 0.60 * (ring > GILL_RING - 0.14) * (k > 3.05) * (k < 5.8))
    head = mix(head, (116, 106, 76), 0.60 * (np.abs(ring - GILL_RING + 0.175) < 0.026) * (k > 2.9) * (k < 5.6))

    # Thick fleshy lips, and two nostrils close together in front of the eye.
    above = y - mouth(d)
    front = (d < 5.9) & (k <= LIP + 0.01) & (k > 3.0)
    height = np.interp(d, [0.6, 1.6, 3.6, 5.2, 5.9], [0.62, 1.10, 1.24, 0.95, 0.4])
    lip = front & (above < height)
    head = mix(head, (255, 184, 160), 0.94 * lip)
    head = mix(head, (255, 222, 202), 0.60 * lip * (above > height - 0.44))
    head = mix(head, (142, 118, 88), 0.62 * front * ~lip * (above < height + 0.24))
    head = mix(head, (138, 72, 66), 0.80 * front * (above < 0.24))
    head = mix(head, (136, 122, 84), 0.70 * step(0.45, 0.10, ring) * ~lip)
    for place, tall in (((4.75, 1.62), 0.36), ((5.45, 1.80), 0.26)):
        head = mix(head, (46, 42, 32), 0.85 * (np.hypot((d - place[0]) / 0.32, (y - place[1]) / tall) < 1) * (k > 3))
    return head


def paint_jaw(attrs):
    """The lower lip is a thick pink roll, set off from the white chin by a fold."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.8, 2.2, 3.0, 4.0], [(255, 204, 184), (255, 206, 186), (255, 230, 212), (255, 244, 228), (255, 247, 236)])
    fold = np.interp(d, [1.0, 3.4, 5.95], [2.30, 2.16, 1.75])
    lip = k < fold
    colour = mix(colour, (255, 192, 170), 0.70 * lip)
    colour = mix(colour, (166, 118, 98), 0.55 * (np.abs(k - fold - 0.08) < 0.09) * step(1.2, 1.9, d))
    colour *= (1 + 0.04 * (noise(d * 0.7, k * 5, 6) - 0.5))[..., None]
    return mix(colour, (150, 86, 76), 0.55 * (k < 1.16))


def paint_barbel(attrs):
    """Pale pink flesh, a little darker towards the root."""
    return ramp(attrs[..., 0], [0.0, 0.3, 1.0], [(236, 180, 152), (255, 208, 184), (255, 226, 206)])


def paint_eye(attrs):
    """A golden eye, dusky above, with a bright ring round the pupil and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    size = EYE["radius"]
    radius = np.hypot(a, b) / size
    colour = ramp(b / size, [-0.95, -0.3, 0.35, 0.9], [(255, 244, 200), (252, 228, 158), (204, 180, 112), (104, 96, 70)])
    colour = np.where(((radius > 0.50) & (radius < 0.64))[..., None], (255, 240, 176), colour)
    colour = np.where((radius <= 0.50)[..., None], (12, 13, 16), colour)
    colour = np.where((radius > 0.93)[..., None], (62, 58, 44), colour)
    rim = ramp(b / size, [-1.3, -0.4, 0.4, 1.2], [(232, 220, 178), (190, 176, 128), (130, 122, 86), (92, 88, 66)])
    colour = np.where((radius > 1.06)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.30), np.abs(b - 0.30)) < 0.18)[..., None], (250, 250, 244), colour)


THIN = 0.12   # half the thickness of a drawn ray


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.6, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < THIN
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def cut(m, dip=0.02):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)))


def fan(m, stops, colours, seed, rays, strength=0.40, first=1, edge=2.4, edge_colour=None, width=0.20):
    """The common look of the fins: a colour from base to edge, soft mottling, darker rays and a firm front edge."""
    colour = ramp(m.along, stops, colours)
    colour *= (1 + 0.07 * (noise(m.position * 30, m.along * 5, seed) - 0.5) - 0.12 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, rays, strength, first=first)
    if edge_colour is not None:
        colour = np.where(((m.ray < width) & (m.cell + m.across < edge))[..., None], edge_colour, colour)
    return colour


def paint_dorsal(m):
    """Olive grey, clearer behind; the strong bony spine in front is darker."""
    colour, alpha = fan(m, [0.0, 0.3, 0.7, 1.0], [(196, 178, 124), (194, 180, 136), (172, 162, 126), (134, 127, 102)], 7, (102, 95, 70), 0.55, first=2), cut(m)
    spine = (m.cell + m.across > 1.35) & (m.cell + m.across < 2.6) & (m.ray < 0.30) & (m.cell + m.across > 1.7)
    return mix(colour, (96, 88, 62), 0.85 * spine), alpha


def paint_anal(m):
    """Pink, orange towards the tip."""
    return fan(m, [0.0, 0.3, 0.7, 1.0], [(255, 226, 202), (255, 208, 180), (255, 190, 154), (252, 192, 162)], 11, (218, 142, 114), edge_colour=(255, 222, 196)), cut(m)


def paint_pelvic(m):
    # This sheet and the pectoral fin face upwards and get full light, unlike the flank beside them.
    return 0.84 * fan(m, [0.0, 0.3, 0.7, 1.0], [(250, 220, 194), (250, 206, 172), (248, 190, 150), (242, 194, 164)], 12, (210, 146, 112), edge=0.5,
                      edge_colour=(252, 222, 194), width=0.24), cut(m)


def paint_pectoral(m):
    """Orange in the middle of the fin, dusky along the front edge."""
    return 0.84 * fan(m, [0.0, 0.25, 0.6, 1.0], [(238, 196, 150), (244, 172, 112), (240, 172, 118), (230, 188, 146)], 14, (180, 120, 78), edge=0.45,
                      edge_colour=(140, 112, 80), width=0.24), cut(m, 0.015)


def paint_caudal(m):
    """Olive grey, warm in the middle, with a dusky margin and dark outer rays."""
    colour = ramp(m.along, [0.0, 0.2, 0.5, 0.82, 1.0], [(224, 196, 146), (216, 192, 136), (204, 186, 136), (178, 166, 128), (122, 116, 94)])
    outer = np.abs(m.position * 2 - 1)
    colour = mix(colour, (234, 184, 128), 0.40 * step(0.75, 0.35, outer) * step(0.05, 0.3, m.along) * step(0.95, 0.6, m.along))
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.32 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    colour *= (1 - 0.28 * step(0.88, 0.98, outer))[..., None]
    return colour, cut(m)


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
    for name, plain in (("mouth", (206, 140, 122)), ("gills", (126, 104, 66))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 4, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["caudal"][1] - 1, int(np.nonzero(skin)[1].max()) - 5:LAYOUT["eye"][0] - 2] = True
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
    sine, clips = animkit.sine, {}

    # Holding its place: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 40)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 2.0, 50), ("tail", 3.2, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-7 + 13 * sine(phase, 3, l)), s * 8 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * (-4 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.06 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising steadily, 0.9 lengths per second at two tail beats: the deep trunk stays still, the tail works.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.5, 0), ("rear", 5.8, 50), ("tail", 9.6, 105), ("caudal_fin", 12.5, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (7 + 4 * sine(phase, 1, l)), s * 4 * sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    fold_dorsal(swim, 0.82)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 9.5, 50), ("tail", 15.5, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (8, sign * 17, sign * 20))   # rolled upright, or it would cut into the belly
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 12, sign * 10))
    fold_dorsal(dart, 0.32)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.1, 24)
    ground = (OUTLINE.columns["w"].max() + lowest()) * UNIT

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 0.52 * max(0.0, -curl(phase)) + 0.20 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -16), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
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
