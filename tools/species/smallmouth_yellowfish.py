"""Smallmouth yellowfish (Labeobarbus aeneus), the golden shoaling barb of the Orange-Vaal: model, texture and animations.

    python tools/species/smallmouth_yellowfish.py            writes the three asset files
    python tools/species/smallmouth_yellowfish.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the snout to the tips of the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above the
tip of the snout, `x` to the right. Only `finish` turns that into units. Proportions are measured on
photographs of living fish from the side: the gill cover ends at 21 %, the eye lies at 7.6 % and well below the
rounded crown, the snout overhangs a small mouth whose corner lies before the eye, the body is 20 % deep and
12 % wide, the dorsal fin starts at 45.5 %, just before the pelvic fins, the anal fin at 63 %, the tail stalk is
7.3 % deep, the scales end at 83 % and the tail is forked to 89 %. Along the lateral line lie about forty scales.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "smallmouth_yellowfish"
WIDTH, HEIGHT = 512, 256
UNIT = 5.6 / 100    # units of the game to one percent of the length
DENSITY = 5.0       # texels to one percent: a texel is 0.7 mm of fish
EYE_DENSITY = 10.0

# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. An elegant spindle, deepest before
# the dorsal fin.
OUTLINE = Profile(("top", "bot", "w"), [
    (16.0, 7.05, -7.30, 5.40),
    (21.0, 8.35, -8.15, 5.80),
    (28.0, 9.70, -9.10, 6.10),
    (37.0, 10.55, -9.60, 6.15),
    (45.5, 10.70, -9.45, 5.85),
    (55.0, 9.05, -8.15, 5.05),
    (64.0, 6.75, -5.75, 3.85),
    (73.0, 4.85, -3.55, 2.60),
    (80.5, 4.25, -3.05, 1.65),
    (86.0, 4.40, -3.20, 1.10),
])
JOINTS = (55.0, 73.0, 80.5)       # body | rear | tail | caudal fin
AXIS = 0.60                       # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The upper half has more facets, for that is where the
# light changes; the widest point lies a little below the middle, so that the golden flank leans up into the light.
BODY_SHAPE = [(0.33, 0.022), (0.61, 0.095), (0.82, 0.215), (0.95, 0.385), (1.00, 0.610), (0.84, 0.820), (0.46, 0.955)]
TAIL_SHAPE = [(0.38, 0.035), (0.68, 0.125), (0.87, 0.255), (0.97, 0.410), (1.00, 0.600), (0.84, 0.800), (0.48, 0.945)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the point on the flank at which the texture is anchored
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Points 0 to 2 are the rounded crown; point 3 is
# its edge over the eye; between points 3 and 4 lies the flat that carries the eye, between 4 and 5 the cheek.
SNOUT = (0.0, 0.0, 0.62)     # the foremost point: it overhangs the mouth
HEAD = [
    [(0.36, 0.00, 2.06), (0.40, 0.92, 1.98), (0.50, 1.56, 1.62), (0.60, 1.88, 1.00), (0.66, 1.96, 0.06), (1.05, 1.72, -0.90),
     (1.05, 1.15, -0.90), (1.05, 0.58, -0.90), (1.05, 0.00, -0.90)],
    [(1.90, 0.00, 3.30), (1.95, 1.34, 3.18), (2.05, 2.34, 2.76), (2.25, 2.82, 1.86), (2.35, 3.02, 0.16), (2.55, 2.74, -1.40),
     (2.45, 1.75, -1.32), (2.45, 0.88, -1.20), (2.45, 0.00, -1.16)],
    # before the eye, and at its lower end the corner of the mouth; the last points are the throat
    [(5.10, 0.00, 4.62), (5.10, 1.62, 4.50), (5.15, 2.90, 4.06), (5.25, 3.50, 3.16), (5.45, 4.02, 0.02), (5.10, 3.66, -2.62),
     (5.00, 3.00, -3.56), (4.90, 1.62, -4.06), (4.90, 0.00, -4.16)],
    # behind the eye
    [(10.05, 0.00, 5.86), (10.05, 1.95, 5.73), (10.05, 3.52, 5.22), (10.05, 4.26, 4.16), (10.25, 4.92, 0.10), (9.95, 4.66, -2.90),
     (9.60, 3.72, -4.62), (9.40, 2.02, -5.50), (9.40, 0.00, -5.64)],
    # edge of the preopercle, sweeping forward to the throat
    [(14.00, 0.00, 6.62), (14.00, 2.28, 6.48), (14.20, 4.06, 5.92), (14.50, 4.92, 4.76), (15.20, 5.50, 0.50), (14.80, 5.24, -3.12),
     (13.60, 4.28, -5.40), (12.60, 2.36, -6.42), (12.10, 0.00, -6.56)],
    # rear edge of the gill cover
    [(18.20, 0.00, 7.68), (18.20, 2.45, 7.50), (18.80, 4.42, 6.82), (19.80, 5.42, 5.28), (21.10, 6.04, 1.00), (20.70, 5.82, -3.40),
     (19.00, 4.72, -6.20), (17.00, 2.60, -7.36), (16.30, 0.00, -7.50)],
]
STEP = (0.0, 0.0, 0.14, 0.34, 0.46, 0.44, 0.28, 0.08, 0.0)  # how far the gill cover stands out from the shoulder
JAW_LINE = [1.05, 2.55, 5.10]                               # d of the points that shape both jaws


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, JAW_LINE, [-0.90, -1.40, -2.62])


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
    end[:, 2] += (0.7, 1.4, 2.2, 2.9, 3.3, 3.3, 2.6, 1.5, 0.7)
    return [
        *head,
        shoulder,
        section([26.6, 26.6, 26.8, 27.3, 28.0, 27.7, 26.6, 25.4, 25.0], BODY_SHAPE),
        section(36.0, BODY_SHAPE),
        section(45.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(64.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 10, 12, 13
EYE = dict(d=7.70, y=2.02, radius=1.50)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.26    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner. The tail fin lies on its side.
LAYOUT = {"skin": (2, 2), "caudal": (2, 146), "dorsal": (142, 146), "anal": (240, 146), "pectoral": (322, 146), "pelvic": (406, 146),
          "eye": (458, 2), "jaw": (458, 46), "mouth": (458, 80), "gills": (468, 80), "barbel": (458, 94)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 45.5, 55.0
ANAL_START, ANAL_END = 63.0, 69.4
DORSAL_SLOPE = np.arctan2(top(DORSAL_START) - top(DORSAL_END), DORSAL_END - DORSAL_START)

# Barbels of the right side, as points (d, x, y) from the root to the tip, with the width there: a short one in front
# above the lip, a slightly longer one at the corner of the mouth.
BARBELS = {
    "rostral": ([(2.45, 2.92, -0.76), (2.95, 3.32, -1.90), (3.90, 3.52, -2.94)], (0.40, 0.34, 0.22)),
    "maxillary": ([(4.95, 3.74, -2.36), (5.75, 4.26, -3.62), (7.20, 4.40, -4.66)], (0.44, 0.38, 0.24)),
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
    # Short rays lean on the bony spine in front, eight branched ones follow; the edge is hollow.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.8], np.linspace(DORSAL_START + 1.6, DORSAL_END, 9)])
    dorsal = lean(bases, [4.6, 9.0, 13.2, 12.6, 11.0, 9.5, 8.3, 7.3, 6.5, 5.9, 5.5], np.interp(np.arange(11), [0, 2, 10], [36, 38, 60]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.6], np.linspace(ANAL_START + 1.2, ANAL_END, 6)])
    anal = lean(bases, [4.2, 8.2, 11.6, 11.7, 10.6, 9.2, 7.6, 6.2], np.interp(np.arange(8), [0, 2, 7], [40, 44, 58]), down=True)

    # Tail fin: large and deeply forked, the upper lobe pointed, the lower one a little blunter.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    stops = [0, 0.1, 0.2, 0.4, 0.6, 0.75, 0.87, 0.95, 1.0]
    far = np.interp(share, stops, [89.0, 89.8, 91.4, 94.6, 97.3, 98.9, 99.7, 100.0, 98.6])
    far = np.where(spread < 0, 100 - (100 - far) * np.interp(share, [0, 0.5, 0.9, 1], [1, 0.92, 0.9, 1.35]), far)
    wide = np.interp(share, stops, [0, 1.0, 2.1, 4.8, 7.7, 9.8, 11.4, 12.2, 12.2])
    caudal = [((81.0 + 1.3 * (1 - s), AXIS + 3.3 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 15):
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [4.6, 6.4, 8.8, 11.0, 12.8, 13.6, 13.4, 12.4])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -11, 4]))
        base = np.array([0.3 * t, 1.25 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [5.6, 7.6, 9.6, 11.0, 11.4, 10.6])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-38, -9, 8]))
        base = np.array([0.0, 1.10 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 10], pad=0.4, embed=1.3),
        "anal": Fin(anal, [0, 2, 4, 7], pad=0.4, embed=1.3),
        "caudal": Turned(caudal, [0, 2, 6, 10, 14, 18, 20], pad=0.3, embed=1.4),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], pad=0.4, embed=1.4),
        "pelvic": Fin(pelvic, [0, 3, 9], pad=0.4, embed=1.3),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.00, -4.90, 21.4])
PECTORAL_ALONG = unit([0.42, -0.26, 0.86])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.80, 0.70, 0.0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.7, -8.55, 46.8])
PELVIC_ALONG = unit([0.34, -0.50, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))

# The lower jaw: a trough a little shorter than the upper jaw. At each ring the middle of the floor, the lip, the side,
# the chin beside the middle and its middle: d, half width, height.
JAW = [
    [(1.25, 0.00, -0.94), (1.45, 1.66, -0.98), (1.52, 1.52, -1.78), (1.36, 0.88, -2.20), (1.30, 0.00, -2.28)],
    [(2.95, 0.00, -1.70), (3.00, 2.84, -1.62), (3.00, 2.62, -2.74), (3.00, 1.48, -3.30), (3.00, 0.00, -3.42)],
    [(5.35, 0.00, -3.40), (5.45, 3.78, -2.80), (5.45, 3.24, -3.86), (5.45, 1.78, -4.42), (5.45, 0.00, -4.52)],
]
JAW_PIVOT = np.array([0.0, -2.75, 5.1])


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

    # Front of the snout: a blunt nose, rounded towards all sides.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2], [2, 3, 4], [4, 5, 8]):
            body.add([np.array([SNOUT[1], SNOUT[2], SNOUT[0]])] + [tip[j] * (side, 1, 1) for j in corners],
                     [loft.flat[0][4] + corner + (0.8, -4.0)] + [loft.flat[0][min(j, LIP)] + corner + (0.8, -0.6 * (j >= LIP)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in (4, *corners)], mirrored=True)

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
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0075)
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
    """Eyes: an eight-sided bulge with a sloping rim, the socket, on the flat of the cheek and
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

    foot, rim = circle(SOCKET, -0.18), circle(EYE_RIM * 0.92, 0.42)
    faces = [[foot[j], foot[(j + 1) % 8], rim[(j + 1) % 8], rim[j]] for j in range(8)]
    faces += [[rim[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.75)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Olive bronze above, strong gold on the flanks, white below. A flank that faces east or west shows only about half of
# what is painted: the gold is kept yellow and as bright as it can be, because a darker one would look brown there.
GIRTH = [0.00, 0.08, 0.16, 0.25, 0.34, 0.46, 0.58, 0.70, 0.84, 1.00]
BACK_TO_BELLY = (GIRTH, [(120, 110, 52), (132, 120, 54), (162, 142, 58), (214, 180, 64), (255, 214, 74), (255, 218, 78), (255, 226, 98), (255, 238, 152), (255, 248, 212), (255, 252, 240)])
# The dark base of the scales and the seams between them.
NET = (GIRTH, [(58, 57, 30), (62, 60, 31), (72, 66, 32), (92, 82, 34), (126, 106, 40), (166, 136, 46), (208, 172, 62), (240, 206, 94), (255, 236, 164), (255, 248, 222)])
# On the head by the corners of the rings instead of by girth: the dark crown ends where the cheek begins.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.8, 3.10, 3.45, 4.0, 4.6, 5.2, 6.0, 8.0],
                  [(104, 100, 52), (108, 103, 52), (118, 111, 54), (142, 130, 58), (184, 162, 68), (226, 196, 80), (255, 222, 88), (255, 232, 122), (255, 240, 190), (255, 248, 226), (255, 250, 236)])
LATERAL_LINE = ([21.0, 25.0, 32.0, 42.0, 55.0, 70.0, 84.0], [2.9, 1.9, 1.0, 0.5, 0.6, 0.8, 0.7])
FIRST_SCALE = 20.6                              # where the lateral line starts
COLUMNS = ((24, 8), (18, 7))                    # scales along it and their length in texels
ROW = ([22.0, 42.0, 56.0, 72.0, 81.0], [2.05, 2.05, 1.80, 1.35, 1.25])   # distance of the rows of scales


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
    covers the one after it; they are a little pointed. Their columns are whole texels long, which keeps the net regular."""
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
        reach = 1 - 0.66 * np.abs(v / 0.8) ** 1.5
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

    colour, dark = ramp(t, *BACK_TO_BELLY), ramp(t, *NET)
    # soft patches of deeper gold, and single scales that gleam more or less than their neighbours
    colour = mix(colour, (255, 206, 48), 0.40 * step(0.24, 0.36, t) * step(0.76, 0.56, t) * (0.25 + 0.75 * noise(d / 8 + 3, t * 5, 9)))
    colour = mix(colour, (255, 208, 60), 0.35 * step(56, 72, d) * step(0.24, 0.4, t))     # deepest towards the tail
    colour *= (1 - 0.08 * chance * step(0.95, 0.6, t))[..., None]
    # Each scale has a dusky patch where it comes out from under the one before it, broad on the back and gone on the
    # belly, and is bright towards its free edge.
    from_base = size - rim
    gleam = step(5.2, 2.2, rim) * step(0.70, 0.30, v)
    colour = mix(colour, (255, 244, 146), 0.55 * gleam * step(0.05, 0.26, t) * step(0.9, 0.6, t))
    colour = mix(colour, dark, np.interp(t, [0, 0.35, 0.6, 0.8], [0.50, 0.38, 0.24, 0.10]) * step(3.4, 0.8, from_base + 0.6 * v))
    behind = (np.roll(j, 1, axis=1) != j) | (np.roll(i, 1, axis=1) != i)
    colour = mix(colour, dark, 0.66 * (behind & np.roll(mask, 1, axis=1)))
    # lateral line: one dash to a scale
    on_line = (np.abs(row * np.interp(d, *ROW) * DENSITY) < 0.55) & (d > 22) & (d < 82)
    colour = mix(colour, (126, 104, 42), 0.40 * on_line * (rim > 1.5))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.92, 0.97, 1.0, 1.0, 1.0, 1.0, 0.98, 0.98, 1.0])[..., None]
    colour *= (1 - 0.05 * noise(d / 6, t * 7, 1))[..., None]
    colour *= (1 - 0.20 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.07 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # the last scales take on the yellow of the fin; they look backwards into the light
    colour = mix(colour, (255, 214, 84), 0.62 * step(FIRST_CAUDAL - 0.5, FIRST_CAUDAL + 0.4, ring) * step(2.6, 4.0, k))
    colour *= (1 - 0.14 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.3, ring) * step(1.5, 3.0, k))[..., None]
    # shadow behind the gill cover
    colour *= (1 - 0.34 * step(GILL_RING + 1.30, GILL_RING + 1.0, ring) * (k > 1.6) * (k < 6.6))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: an olive crown, a yellow cheek and gill cover, and everything below them white.
    Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) / 1.9, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), *HEAD_TO_THROAT)
    head *= (1 + 0.08 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    sides = step(7.0, 6.2, k)       # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights, places = [-6.4, -5.4, -3.1, 0.5, 3.0, 4.8], [12.6, 13.6, 14.8, 15.2, 14.9, 14.5]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = (d > np.interp(y, heights, places)) & (k > 3.05)
    cheek = ~behind & (d > 9.2) & (y < 4.0)
    head *= (1 + cheek * sides * (0.05 * step(3.4, 0.8, np.hypot(d - 12.2, (y + 0.8) * 1.1)) - 0.13 * step(1.1, 0.2, crease)))[..., None]
    head = mix(head, (255, 240, 170), 0.45 * behind * sides * step(0.2, 0.5, crease) * step(2.0, 0.8, crease))
    gold = np.round(step(0.25, 0.68, noise(block(d) / 2.6, block(y) / 2.6, 4)) * 3) / 3
    head = mix(head, (255, 208, 58), 0.46 * (behind | cheek) * gold * sides * step(4.8, 3.4, y) * step(-4.4, -2.6, y))
    # the olive of the crown reaches down over the snout and round the eye, and ends in a dusky, uneven border
    border = np.interp(d, [0.5, 3.0, 5.5, 9.0, 12.0, 16.0, 19.0], [0.3, 0.7, 0.3, 0.9, 2.4, 3.5, 5.0]) + 0.9 * (fleck - 0.5)
    dusk = (k > 2.9) * (d < 19) * (k < 4.6)
    head = mix(head, (156, 140, 62), 0.58 * dusk * step(border - 0.6, border + 0.6, y))
    # below the eye the skin is pale
    head = mix(head, (255, 238, 166), 0.40 * (d > 3.5) * (d < 11) * (k > 3.6) * (k < 5.1) * step(border - 0.3, border - 1.2, y))
    head = mix(head, (118, 100, 46), 0.55 * sides * (crease < 0.16) * (y < 4.4))
    seam, _ = paintkit.polyline_distance(d, y, [(14.5, -3.9), (16.6, -4.9), (19.2, -4.5)])
    head = mix(head, (196, 168, 100), 0.55 * (seam < 0.15) * sides)
    # pale skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, (255, 230, 150), 0.60 * (ring > GILL_RING - 0.11) * (k > 3.05) * (k < 6.7))
    head = mix(head, (122, 104, 50), 0.55 * (np.abs(ring - GILL_RING + 0.145) < 0.024) * (k > 3.05) * (k < 6.4))

    # Fleshy lips round the small mouth and a nostril high in front of the eye.
    above = y - mouth(d)
    front = (d < 5.5) & (k <= LIP + 0.01) & (k > 3.6)
    height = np.interp(d, [1.0, 2.0, 3.6, 4.9, 5.4], [0.62, 0.86, 1.00, 0.80, 0.3])
    lip = front & (above < height)
    head = mix(head, (255, 224, 186), 0.90 * lip)
    head = mix(head, (134, 112, 62), 0.55 * front * ~lip * (above < height + 0.24))
    head = mix(head, (138, 78, 62), 0.80 * front * (above < 0.22))
    corner, _ = paintkit.polyline_distance(d, y, [(5.3, -1.7), (5.9, -2.4), (5.8, -3.3)])
    head = mix(head, (190, 160, 104), 0.60 * (corner < 0.16))
    head = mix(head, (206, 186, 92), 0.55 * step(1.0, 0.4, ring) * step(1.2, 2.6, k) * ~lip * (k < 4.4))     # the steep front of the snout gets the least light of all
    return mix(head, (44, 42, 26), 0.85 * (np.hypot((d - 4.45) / 0.42, (y - 2.25) / 0.32) < 1) * (k > 3))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.6, 2.0, 3.0, 4.0], [(255, 226, 192), (255, 232, 202), (255, 240, 214), (255, 246, 226), (255, 248, 232)])
    colour *= (1 - 0.50 * step(0.20, 0.12, ring))[..., None]      # the front looks into the light, unlike the chin
    lip = np.interp(d, *zip(*[(ring_[1][0], ring_[1][2]) for ring_ in JAW]))
    colour = mix(colour, (176, 146, 100), 0.45 * (np.abs(lip - y - 0.66) < 0.12) * step(1.8, 2.6, d) * (k < 2.2))      # fold under the lower lip
    colour *= (1 + 0.04 * (noise(d * 0.7, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (255, 224, 184), 0.6 * step(2.6, 1.5, d) * step(3.6, 2.2, k))    # the lip goes round the tip of the jaw
    return mix(colour, (134, 78, 64), 0.55 * (lip - y < 0.16))


def paint_barbel(attrs):
    """Pale flesh, a little darker towards the root."""
    return ramp(attrs[..., 0], [0.0, 0.3, 1.0], [(206, 176, 118), (240, 212, 156), (252, 234, 190)])


def paint_eye(attrs):
    """Pale golden iris, dusky above, with a bright ring round the pupil and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    size = EYE["radius"]
    radius = np.hypot(a, b) / size
    colour = ramp(b / size, [-0.95, -0.3, 0.35, 0.9], [(255, 240, 150), (255, 226, 104), (236, 200, 80), (136, 118, 52)])
    colour = np.where(((radius > 0.50) & (radius < 0.62))[..., None], (255, 236, 140), colour)
    colour = np.where((radius <= 0.50)[..., None], (12, 13, 16), colour)
    colour = np.where((radius > 0.94)[..., None], (112, 98, 48), colour)
    rim = ramp(b / size, [-1.3, -0.4, 0.4, 1.2], [(252, 232, 160), (226, 200, 112), (148, 134, 66), (100, 94, 48)])
    colour = np.where((radius > 1.06)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.26), np.abs(b - 0.26)) < 0.16)[..., None], (250, 250, 244), colour)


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
    """Olive yellow with dusky rays, darkest along the bony one in front."""
    return fan(m, [0.0, 0.3, 0.7, 1.0], [(250, 218, 92), (252, 220, 104), (238, 210, 108), (206, 186, 104)], 7, (150, 132, 62), 0.44, first=2,
               edge_colour=(148, 132, 64), width=0.20), cut(m)


def paint_anal(m):
    """Olive yellow, warmer towards the tip, with dark membranes between the pale front rays."""
    colour = fan(m, [0.0, 0.3, 0.7, 1.0], [(255, 228, 112), (255, 220, 96), (255, 206, 88), (246, 192, 92)], 11, (170, 134, 62), 0.45, edge_colour=(255, 226, 132))
    dusky = (np.abs(m.across - 0.62) < 0.16) & (m.cell >= 1) & (m.cell < 6) & (m.along > 0.22) & (m.along < 0.86)
    return mix(colour, (142, 122, 66), 0.34 * dusky), cut(m)


def paint_pelvic(m):
    # This sheet and the pectoral fin face upwards and get full light, unlike the flank beside them.
    return 0.74 * fan(m, [0.0, 0.3, 0.7, 1.0], [(248, 220, 124), (250, 212, 100), (240, 196, 86), (220, 178, 86)], 12, (166, 132, 62), edge=0.5,
                      edge_colour=(255, 232, 160), width=0.26), cut(m)


def paint_pectoral(m):
    return 0.78 * fan(m, [0.0, 0.2, 0.6, 1.0], [(238, 206, 110), (232, 200, 100), (218, 188, 96), (194, 170, 92)], 14, (150, 126, 62), edge=0.45,
                      edge_colour=(140, 122, 62), width=0.24), cut(m, 0.015)


def paint_caudal(m):
    """Yellow olive where it leaves the body, duskier towards the edge."""
    colour = ramp(m.along, [0.0, 0.2, 0.5, 0.82, 1.0], [(255, 222, 84), (255, 226, 88), (255, 224, 98), (248, 216, 108), (208, 186, 100)])
    outer = np.abs(m.position * 2 - 1)
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.20 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    colour *= (1 - 0.18 * step(0.88, 0.98, outer))[..., None]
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
    for name, plain in (("mouth", (214, 150, 134)), ("gills", (128, 108, 58))):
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
    idle = animkit.Clip(2.6, 40)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 2.0, 50), ("tail", 3.2, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-7 + 13 * sine(phase, 3, l)), s * 8 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * (-4 + 4 * sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.04 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising in the current, one length per second at two tail beats.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 6.6, 50), ("tail", 10.8, 105), ("caudal_fin", 13.8, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (7 + 4 * sine(phase, 1, l)), s * 4 * sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    fold_dorsal(swim, 0.82)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 10.0, 50), ("tail", 16.0, 105), ("caudal_fin", 19.5, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (8, sign * 21, sign * -4))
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
    flop.track("root", "position", lambda phase: (0, ground + 0.30 * max(0.0, -curl(phase)) + 0.12 * max(0.0, curl(phase)), 0))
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
