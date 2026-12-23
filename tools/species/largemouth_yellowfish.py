"""Largemouth yellowfish (Labeobarbus kimberleyensis), the great predator of the Orange-Vaal: model, texture and animations.

    python tools/species/largemouth_yellowfish.py            writes the three asset files
    python tools/species/largemouth_yellowfish.py --layout   writes a texture that shows the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the snout to the tips of the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above the
axis of the body, `x` to the right. Only `finish` turns that into units. Proportions are measured on
photographs of living fish from the side: the gill cover ends at 23.5 %, the small eye lies at 8 % and close
under the flat crown, the mouth is cut to below its front edge, the body is 18.5 % deep and nearly as wide as
that, the dorsal fin starts at 48 %, right above the pelvic fins, the anal fin at 67 %, the tail stalk is 7 %
deep, the scales end at 87 % and the tail is forked to 90 %. Along the lateral line lie about forty scales.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "largemouth_yellowfish"
WIDTH, HEIGHT = 512, 256
UNIT = 9.6 / 100    # units of the game to one percent of the length
DENSITY = 5.0       # texels to one percent: a texel is a little more than a millimetre of fish
EYE_DENSITY = 10.0

# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. Almost a cylinder.
OUTLINE = Profile(("top", "bot", "w"), [
    (18.0, 5.55, -8.60, 6.10),
    (24.0, 7.15, -9.00, 6.60),
    (30.0, 8.50, -9.25, 6.90),
    (38.0, 9.05, -9.35, 6.95),
    (47.5, 8.85, -9.05, 6.65),
    (57.0, 7.55, -7.95, 5.80),
    (66.0, 5.80, -6.10, 4.60),
    (75.0, 4.45, -4.05, 3.25),
    (80.0, 4.00, -3.35, 2.45),
    (84.5, 4.00, -3.20, 1.75),
    (90.0, 4.20, -3.40, 1.20),
])
JOINTS = (57.0, 75.0, 84.5)       # body | rear | tail | caudal fin
AXIS = 0.40                       # height of the middle of the tail
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Widest below the middle, so that most of the flank
# leans up into the light and stays golden.
BODY_SHAPE = [(0.34, 0.025), (0.62, 0.105), (0.835, 0.240), (1.00, 0.590), (0.925, 0.780), (0.67, 0.910), (0.34, 0.978)]
TAIL_SHAPE = [(0.40, 0.040), (0.72, 0.145), (0.92, 0.300), (1.00, 0.570), (0.91, 0.735), (0.67, 0.880), (0.36, 0.968)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Points 0 to 2 are the crown, broad and flat as
# a board; point 3 is its edge over the eye; between points 3 and 4 lies the flat that carries the eye. It leans
# inwards, which lets the eyes look upwards a little.
HEAD = [
    # the broad, blunt tip of the snout
    [(0.00, 0.00, 1.24), (0.05, 1.20, 1.20), (0.20, 2.00, 0.96), (0.40, 2.36, 0.46), (0.62, 2.42, -0.10), (0.72, 2.38, -0.52),
     (0.60, 1.60, -0.56), (0.50, 0.80, -0.56), (0.48, 0.00, -0.56)],
    [(0.95, 0.00, 2.30), (0.98, 1.74, 2.25), (1.10, 2.92, 1.96), (1.38, 3.48, 1.20), (1.66, 3.62, -0.36), (1.76, 3.54, -1.08),
     (1.60, 2.50, -1.06), (1.50, 1.25, -0.96), (1.50, 0.00, -0.94)],
    [(3.10, 0.00, 2.94), (3.10, 1.92, 2.90), (3.15, 3.28, 2.68), (3.25, 3.86, 2.14), (3.46, 4.38, -0.70), (3.50, 4.28, -2.08),
     (3.50, 3.20, -1.95), (3.50, 1.60, -1.40), (3.50, 0.00, -1.20)],
    # before the eye, and at its lower end the corner of the mouth; the last points are the throat
    [(5.75, 0.00, 3.40), (5.75, 2.10, 3.36), (5.75, 3.50, 3.18), (5.80, 3.95, 2.82), (6.65, 5.08, -1.75), (6.95, 4.96, -4.10),
     (6.95, 4.20, -5.45), (6.95, 2.32, -6.18), (6.95, 0.00, -6.34)],
    # behind the eye
    [(10.30, 0.00, 4.10), (10.30, 2.35, 4.06), (10.30, 4.05, 3.86), (10.35, 4.52, 3.48), (10.50, 5.74, -2.00), (10.10, 5.46, -4.35),
     (9.90, 4.52, -6.15), (9.80, 2.46, -7.06), (9.80, 0.00, -7.20)],
    # edge of the preopercle, sweeping forward to the throat
    [(16.00, 0.00, 5.06), (16.00, 2.60, 5.00), (16.20, 4.60, 4.70), (16.60, 5.62, 3.90), (17.60, 6.36, -1.95), (17.00, 5.96, -4.80),
     (15.70, 4.82, -6.86), (14.40, 2.62, -8.02), (13.70, 0.00, -8.15)],
    # rear edge of the gill cover
    [(20.80, 0.00, 6.22), (20.90, 2.65, 6.14), (21.40, 4.85, 5.68), (22.30, 6.12, 4.50), (23.70, 6.90, -1.75), (23.10, 6.48, -5.10),
     (21.20, 5.22, -7.30), (18.80, 2.86, -8.55), (18.00, 0.00, -8.70)],
]
STEP = (0.0, 0.0, 0.14, 0.38, 0.54, 0.50, 0.32, 0.08, 0.0)  # how far the gill cover stands out from the shoulder
JAW_LINE = [0.72, 1.76, 3.50, 6.95]                         # d of the points that shape both jaws


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, JAW_LINE, [-0.52, -1.08, -2.08, -4.10])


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
    end[:, 2] += (0.7, 1.6, 2.6, 3.4, 3.6, 3.4, 2.6, 1.6, 0.7)
    return [
        *head,
        shoulder,
        section([29.0, 29.0, 29.2, 29.6, 30.4, 30.0, 28.8, 27.6, 27.2], BODY_SHAPE),
        section(38.0, BODY_SHAPE),
        section(47.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(66.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 6, 11, 13, 14
EYE = dict(d=8.05, y=1.62, radius=1.18)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.26    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner. The tail fin lies on its side.
LAYOUT = {"skin": (2, 2), "caudal": (2, 146), "dorsal": (142, 146), "anal": (240, 146), "pectoral": (322, 146), "pelvic": (406, 146),
          "eye": (458, 2), "jaw": (458, 38), "mouth": (458, 80), "gills": (468, 80), "barbel": (458, 94)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 48.0, 57.6
ANAL_START, ANAL_END = 67.0, 73.4
DORSAL_SLOPE = np.arctan2(top(DORSAL_START) - top(DORSAL_END), DORSAL_END - DORSAL_START)

# Barbels of the right side, as points (d, x, y) from the root to the tip, with the width there: a short one in front
# at the edge of the snout, a slightly longer one at the corner of the mouth.
BARBELS = {
    "rostral": ([(2.60, 3.98, -0.55), (3.30, 4.75, -1.95), (4.50, 5.00, -3.20)], (0.44, 0.38, 0.24)),
    "maxillary": ([(6.70, 4.95, -3.70), (7.90, 5.75, -5.25), (10.00, 5.95, -6.35)], (0.50, 0.42, 0.26)),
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
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.7], np.linspace(DORSAL_START + 1.5, DORSAL_END, 9)])
    dorsal = lean(bases, [4.4, 8.6, 12.2, 11.9, 10.8, 9.6, 8.6, 7.7, 7.0, 6.4, 6.0], np.interp(np.arange(11), [0, 2, 10], [36, 38, 58]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.6], np.linspace(ANAL_START + 1.2, ANAL_END, 6)])
    anal = lean(bases, [4.4, 8.6, 12.2, 11.9, 10.4, 8.8, 7.4, 6.2], np.interp(np.arange(8), [0, 2, 7], [38, 41, 56]), down=True)

    # Tail fin: large and deeply forked, both lobes pointed, the lower one a little longer.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    stops = [0, 0.1, 0.2, 0.4, 0.6, 0.75, 0.87, 0.95, 1.0]
    far = np.interp(share, stops, [90.6, 91.3, 92.7, 95.4, 97.7, 99.1, 99.8, 100.0, 98.8])
    wide = np.interp(share, stops, [0, 0.9, 2.0, 4.6, 7.4, 9.6, 11.3, 12.2, 12.2]) * np.where(spread < 0, 1.05, 1.0)
    caudal = [((85.0 + 1.3 * (1 - s), AXIS + 3.5 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 15):
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [5.0, 6.6, 8.6, 10.4, 12.0, 12.8, 12.8, 12.0])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -11, 4]))
        base = np.array([0.3 * t, 1.25 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [5.4, 7.0, 8.8, 10.2, 10.8, 10.2])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -9, 8]))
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
PECTORAL_ORIGIN = np.array([5.45, -6.00, 23.6])
PECTORAL_ALONG = unit([0.44, -0.40, 0.80])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.80, 0.70, 0.0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.0, -8.10, 47.4])
PELVIC_ALONG = unit([0.38, -0.50, 0.78])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))

# The lower jaw: a trough a little shorter than the upper jaw. At each ring the middle of the floor, the lip, the side,
# the chin beside the middle and its middle: d, half width, height.
JAW = [
    [(0.40, 0.00, -0.58), (0.86, 2.44, -0.66), (0.94, 2.26, -1.80), (0.68, 1.30, -2.40), (0.58, 0.00, -2.50)],
    [(3.45, 0.00, -2.50), (3.50, 4.08, -2.12), (3.50, 3.68, -3.66), (3.50, 2.06, -4.50), (3.50, 0.00, -4.66)],
    [(7.35, 0.00, -5.00), (7.45, 5.16, -4.24), (7.45, 4.40, -5.70), (7.45, 2.46, -6.46), (7.45, 0.00, -6.64)],
]
JAW_PIVOT = np.array([0.0, -4.30, 7.0])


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

# Olive bronze above, clear gold on the flanks, creamy below. A flank that faces east or west shows only about half of
# what is painted: the gold is kept yellow and as bright as it can be, because a darker one would look brown there.
GIRTH = [0.00, 0.08, 0.16, 0.25, 0.34, 0.46, 0.58, 0.70, 0.84, 1.00]
BACK_TO_BELLY = (GIRTH, [(116, 107, 58), (124, 114, 60), (140, 126, 66), (170, 148, 74), (240, 206, 102), (255, 227, 120), (255, 231, 132), (255, 233, 148), (255, 239, 184), (255, 246, 220)])
# The dark base of the scales and the seams between them.
NET = (GIRTH, [(62, 58, 34), (66, 62, 36), (78, 71, 40), (102, 88, 46), (148, 122, 58), (182, 152, 72), (212, 182, 94), (238, 210, 126), (252, 230, 164), (255, 241, 200)])
# On the head by the corners of the rings instead of by girth: the dark crown ends where the cheek begins.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.8, 3.12, 3.45, 4.0, 5.0, 6.0, 8.0],
                  [(114, 105, 60), (118, 109, 62), (130, 119, 66), (154, 138, 76), (200, 176, 94), (240, 212, 122), (255, 226, 138), (255, 231, 152), (255, 236, 180), (255, 242, 206)])
LATERAL_LINE = ([23.5, 27.0, 32.0, 40.0, 50.0, 62.0, 75.0, 88.0], [1.6, 0.6, -0.5, -1.1, -1.0, -0.4, 0.1, 0.4])
FIRST_SCALE = 23.0                              # where the lateral line starts
COLUMNS = ((26, 8), (30, 7))                    # scales along it and their length in texels
ROW = ([25.0, 45.0, 60.0, 75.0, 84.0], [1.95, 1.95, 1.75, 1.40, 1.30])   # distance of the rows of scales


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
        reach = 1 - 0.62 * np.abs(v / 0.8) ** 1.9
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
    colour = mix(colour, (255, 214, 88), 0.36 * step(0.22, 0.34, t) * step(0.74, 0.52, t) * (0.25 + 0.75 * noise(d / 8 + 3, t * 5, 9)))
    colour *= (1 - 0.09 * chance * step(0.95, 0.6, t))[..., None]
    # Each scale is dusky where it comes out from under the one before it and bright towards its free edge, and a thin
    # dark line, the shadow of that edge, draws the net.
    from_base = size - rim
    gleam = step(5.0, 2.4, rim) * step(0.66, 0.34, v)
    colour = mix(colour, (255, 245, 168), 0.60 * gleam * step(0.06, 0.24, t) * step(0.9, 0.6, t))
    colour = mix(colour, dark, 0.32 * step(3.2, 0.6, from_base + 1.2 * v))
    behind = (np.roll(j, 1, axis=1) != j) | (np.roll(i, 1, axis=1) != i)
    colour = mix(colour, dark, 0.60 * (behind & np.roll(mask, 1, axis=1)))
    # lateral line: one dash to a scale
    on_line = (np.abs(row * np.interp(d, *ROW) * DENSITY) < 0.55) & (d > 24) & (d < 86)
    colour = mix(colour, (134, 112, 58), 0.42 * on_line * (rim > 1.5))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.92, 0.97, 1.0, 1.0, 1.0, 1.0, 0.98, 0.98, 1.0])[..., None]
    colour *= (1 - 0.05 * noise(d / 6, t * 7, 1))[..., None]
    colour *= (1 - 0.20 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.07 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # the last scales take on the yellow of the fin; they look backwards into the light
    colour = mix(colour, (255, 218, 108), 0.62 * step(FIRST_CAUDAL - 0.5, FIRST_CAUDAL + 0.4, ring) * step(2.6, 4.0, k))
    colour *= (1 - 0.14 * step(FIRST_CAUDAL - 0.1, FIRST_CAUDAL + 0.3, ring) * step(1.5, 3.0, k))[..., None]
    # shadow behind the gill cover
    colour *= (1 - 0.34 * step(GILL_RING + 1.30, GILL_RING + 1.0, ring) * (k > 1.6) * (k < 6.6))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: a flat olive crown, a golden cheek and a large pale gill cover.
    Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) / 1.9, block(t) * 13, 2)
    head = ramp(k + 0.34 * (fleck - 0.5), *HEAD_TO_THROAT)
    head *= (1 + 0.08 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    sides = step(6.6, 5.6, k)       # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights, places = [-6.4, -5.2, -3.0, -0.4, 2.4, 4.3], [12.6, 15.0, 17.1, 17.6, 17.1, 16.4]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = (d > np.interp(y, heights, places)) & (k > 3.05)
    cheek = ~behind & (d > 9.6) & (y < 3.4)
    head *= (1 + cheek * sides * (0.06 * step(3.6, 0.8, np.hypot(d - 13.0, (y + 1.4) * 1.1)) - 0.14 * step(1.2, 0.2, crease)))[..., None]
    head = mix(head, (255, 248, 212), 0.45 * behind * sides * step(0.2, 0.5, crease) * step(2.2, 0.8, crease))
    gold = np.round(step(0.30, 0.72, noise(block(d) / 2.6, block(y) / 2.6, 4)) * 3) / 3
    head = mix(head, (255, 216, 104), 0.34 * (behind | cheek) * gold * sides * step(4.4, 3.0, y))
    # the olive of the crown reaches down over the snout and past the eye, and ends in a dusky, uneven border
    border = np.interp(d, [0.5, 6.0, 9.0, 13.0, 17.0, 20.0], [0.2, -0.9, 0.0, 1.5, 2.6, 4.0]) + 0.9 * (fleck - 0.5)
    dusk = (k > 2.9) * (d < 20) * (k < 4.6)
    head = mix(head, (166, 146, 82), 0.62 * dusk * step(border - 0.5, border + 0.5, y))
    head = mix(head, (112, 98, 58), 0.55 * sides * (crease < 0.17) * (y < 3.9))
    seam, _ = paintkit.polyline_distance(d, y, [(16.8, -4.0), (19.4, -5.3), (22.0, -5.0)])
    head = mix(head, (176, 152, 98), 0.55 * (seam < 0.15) * sides)
    # pale skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, (250, 232, 184), 0.60 * (ring > GILL_RING - 0.12) * (k > 3.05) * (k < 6.7))
    head = mix(head, (126, 108, 64), 0.55 * (np.abs(ring - GILL_RING + 0.155) < 0.024) * (k > 3.05) * (k < 6.4))
    # the brow: the edge of the flat crown throws a shadow
    brow = (d > 5.4) & (d < 11.5) & (k > 2.93) & (k < 3.14)
    head = mix(head, (84, 76, 46), 0.55 * brow * step(11.5, 10.0, d))
    # the fold of skin behind the corner of the mouth
    fold, _ = paintkit.polyline_distance(d, y, [(7.5, -3.0), (8.2, -3.9), (8.1, -5.2)])
    head = mix(head, (158, 134, 88), 0.55 * (fold < 0.17))

    # Lips all along the wide mouth, thin as those of a hunter, and a nostril in front of the eye.
    above = y - mouth(d)
    front = (d < 7.3) & (k <= LIP + 0.01) & (k > 3.2)
    height = np.interp(d, [1.0, 3.0, 5.5, 6.9, 7.3], [0.70, 0.78, 0.78, 0.62, 0.3])
    lip = front & (above < height)
    head = mix(head, (255, 210, 164), 0.90 * lip)
    head = mix(head, (128, 108, 66), 0.55 * front * ~lip * (above < height + 0.24) * (d > 1.6))
    head = mix(head, (124, 66, 54), 0.85 * front * (above < 0.24))
    head = mix(head, (236, 208, 134), 0.80 * step(1.10, 0.5, ring) * step(1.2, 2.6, k) * ~lip * (k < 4.3))     # the steep front of the snout gets the least light of all
    head = mix(head, (216, 192, 118), 0.85 * step(0.30, 0.10, ring) * ~lip)
    return mix(head, (46, 42, 28), 0.85 * (np.hypot((d - 5.35) / 0.42, (y - 1.95) / 0.30) < 1) * (k > 3))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.6, 2.0, 3.0, 4.0], [(255, 218, 176), (255, 224, 178), (255, 232, 186), (255, 240, 202), (255, 244, 212)])
    colour *= (1 - 0.28 * step(0.20, 0.12, ring))[..., None]      # the front looks into the light, unlike the chin
    lip = np.interp(d, *zip(*[(ring_[1][0], ring_[1][2]) for ring_ in JAW]))
    colour = mix(colour, (176, 146, 100), 0.45 * (np.abs(lip - y - 0.80) < 0.13) * step(1.4, 2.4, d) * (k < 2.2))      # fold under the lower lip
    colour *= (1 + 0.04 * (noise(d * 0.7, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (255, 224, 184), 0.8 * step(2.2, 0.9, d) * step(3.6, 2.2, k))    # the lip goes round the tip of the jaw
    return mix(colour, (134, 78, 64), 0.55 * (lip - y < 0.16))


def paint_barbel(attrs):
    """Pale flesh, a little darker towards the root."""
    return ramp(attrs[..., 0], [0.0, 0.3, 1.0], [(206, 176, 118), (240, 212, 156), (252, 234, 190)])


def paint_eye(attrs):
    """A small eye: golden iris, dusky above, with a bright ring round the pupil and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    size = EYE["radius"]
    radius = np.hypot(a, b) / size
    colour = ramp(b / size, [-0.95, -0.3, 0.35, 0.9], [(255, 236, 160), (250, 218, 116), (216, 180, 88), (124, 104, 58)])
    colour = np.where(((radius > 0.52) & (radius < 0.66))[..., None], (255, 240, 160), colour)
    colour = np.where((radius <= 0.52)[..., None], (12, 13, 16), colour)
    colour = np.where((radius > 0.93)[..., None], (66, 58, 38), colour)
    rim = ramp(b / size, [-1.3, -0.4, 0.4, 1.2], [(238, 218, 158), (210, 186, 124), (148, 132, 82), (96, 88, 54)])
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
    """Olive with a warm base; the bony ray in front is darker."""
    return fan(m, [0.0, 0.3, 0.7, 1.0], [(226, 196, 112), (226, 200, 126), (214, 192, 130), (190, 172, 120)], 7, (142, 124, 76), 0.40, first=2,
               edge_colour=(150, 130, 78), width=0.18), cut(m)


def paint_anal(m):
    """Yellowish, orange towards the tip."""
    return fan(m, [0.0, 0.3, 0.7, 1.0], [(255, 224, 140), (255, 214, 126), (255, 198, 112), (248, 184, 110)], 11, (206, 148, 80), edge_colour=(255, 222, 150)), cut(m)


def paint_pelvic(m):
    # This sheet and the pectoral fin face upwards and get full light, unlike the flank beside them.
    return 0.82 * fan(m, [0.0, 0.3, 0.7, 1.0], [(246, 214, 134), (248, 212, 132), (246, 202, 124), (232, 188, 120)], 12, (192, 148, 84), edge=0.5,
                      edge_colour=(252, 226, 160), width=0.24), cut(m)


def paint_pectoral(m):
    return 0.82 * fan(m, [0.0, 0.2, 0.6, 1.0], [(232, 200, 124), (232, 202, 130), (226, 196, 128), (206, 180, 122)], 14, (170, 142, 86), edge=0.45,
                      edge_colour=(164, 144, 92), width=0.24), cut(m, 0.015)


def paint_caudal(m):
    """Yellow olive where it leaves the body, clearer towards the edge, with dusky outer rays."""
    colour = ramp(m.along, [0.0, 0.2, 0.5, 0.82, 1.0], [(250, 216, 116), (255, 226, 124), (255, 224, 134), (246, 212, 136), (204, 178, 116)])
    outer = np.abs(m.position * 2 - 1)
    colour = mix(colour, (255, 198, 104), 0.35 * step(0.40, 0.9, outer) * step(0.35, 0.8, m.along))
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.20 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    colour *= (1 - 0.22 * step(0.88, 0.98, outer))[..., None]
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

    # Cruising steadily, 0.8 lengths per second at two tail beats: a stiff trunk and a strong tail.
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
    flop.track("root", "position", lambda phase: (0, ground + 0.52 * max(0.0, -curl(phase)) + 0.20 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -16), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 10 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
    fold_dorsal(flop, 0.55)
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (26, 0, 0))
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
