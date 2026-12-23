"""Goldfish (Carassius auratus): model, two textures and animations.

    python tools/species/goldfish.py            writes the four asset files
    python tools/species/goldfish.py --layout   writes a texture that shows the layout instead

The natural fish with a single forked tail, no fancy breed: goldfish.png in the olive and bronze of the wild,
goldfish_gold.png in the gold of the ponds. An adult of 20 cm total length at real size: 16 units to the
block, so 3.2 units from the snout to the tips of the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above
the line from the snout to the middle of the tail, `x` to the right. Only `finish` turns that into units.
Proportions are measured from photographs exactly from the side: the gill cover ends at 22 %, the scales
at 80 %, the tail is forked to 91 %, the dorsal fin stands from 37 to 64 %, its front right above the pelvic
fins. Slender fish are 29 to 30 % deep, well-fed ones 33 and more; this one is 32 %. The Amur carp is
26 % deep, has a longer head with a smaller eye, barbels, and 33 scales along the side instead of 28.
"""
import argparse
from dataclasses import dataclass

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "goldfish"
WIDTH, HEIGHT = 512, 256
UNIT = 3.2 / 100    # units of the game to one percent of the length
DENSITY = 4.1       # texels to one percent: a texel is about half a millimetre of fish
EYE_DENSITY = 6.0

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.5, -2.5, 1.7),
    (1.2, 2.7, -3.6, 2.6),
    (3.4, 4.2, -4.9, 3.6),
    (7.5, 6.8, -6.4, 5.1),
    (13.0, 10.8, -8.5, 6.5),
    (18.0, 14.1, -10.4, 7.4),
    (22.0, 15.8, -11.7, 7.9),
    (29.0, 17.5, -13.4, 8.3),
    (34.0, 18.1, -13.8, 8.4),
    (39.0, 18.0, -13.8, 8.2),
    (45.0, 17.0, -13.2, 7.7),
    (50.0, 15.5, -12.4, 7.0),
    (55.0, 13.7, -11.1, 6.2),
    (60.0, 11.8, -9.2, 5.2),
    (65.0, 9.7, -6.7, 4.2),
    (70.0, 8.0, -5.0, 3.2),
    (75.0, 7.1, -4.5, 2.4),
    (80.0, 6.9, -4.7, 1.7),
    (85.0, 7.1, -4.9, 1.2),
])
LOWEST = -13.8                    # the belly, which floats at 0.2 units
MOUTH_CORNER = 3.4
JOINTS = (50.0, 70.0, 80.0)       # body | rear | tail | caudal fin
AXIS = 1.1                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face. The upper
# flank leans back enough to catch light from above, or the gold would turn brown.
BODY_SHAPE = [(0.36, 0.030), (0.66, 0.110), (0.83, 0.235), (1.00, 0.52), (0.95, 0.72), (0.63, 0.930)]
REAR_SHAPE = [(0.36, 0.036), (0.66, 0.125), (0.83, 0.260), (1.00, 0.52), (0.93, 0.72), (0.58, 0.92)]
TAIL_SHAPE = [(0.46, 0.05), (0.76, 0.17), (0.91, 0.32), (1.00, 0.52), (0.94, 0.69), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.20, 0.42, 0.44, 0.30, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: a small mouth at the very tip, sloping down."""
    return -0.6 - d * 1.1 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, d), (0.90 * w, b + 0.42 * (m - b), d), (0.56 * w, b + 0.10 * (m - b), d), (0, b, d)]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, d), *((fx * w, t - fy * (t - m), d) for fx, fy in sides), (w * 0.98, m, d),
                     (0.6 * w, m - 0.06, d), (0.3 * w, m - 0.09, d), (0, m - 0.09, d)])
    ring[:4, 2] += np.interp(d, [0.0, 1.2], [0.55, 0.0]) * (ring[:4, 1] - m) / (t - m)      # a blunt tip, foremost at the lip
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 2.4], [1.3, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.44, 0.015), (0.78, 0.045), (0.96, 0.110), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([13.0, 13.0, 13.0, 12.9, 12.6, 12.2, 10.8, 9.6], [(0.40, 0.024), (0.72, 0.070), (0.90, 0.150), (1.0, 0.60), (0.88, 0.80), (0.54, 0.95)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([7.6, 7.6, 7.6, 7.6, 7.6, 7.3, 6.5, 6.0], [(0.42, 0.020), (0.76, 0.060), (0.95, 0.140), (1.0, 0.62), (0.88, 0.80), (0.54, 0.95)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (7.6 - MOUTH_CORNER) / (cheek[k][2] - MOUTH_CORNER)
    gill = section([18.0, 18.2, 19.0, 20.7, 22.0, 21.2, 18.0, 15.0], [(0.35, 0.028), (0.68, 0.105), (0.84, 0.22), (1.0, 0.500), (0.950, 0.71), (0.61, 0.922)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.12, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.96
    fork[:, 2] += (0.7, 1.3, 2.0, 2.5, 2.6, 2.1, 1.4, 0.7)
    return [
        snout(0.0, [(0.52, 0.10), (0.86, 0.32), (1.00, 0.66)]),
        snout(1.3, [(0.46, 0.05), (0.80, 0.18), (0.98, 0.48)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([28.5, 28.5, 28.5, 28.7, 29.0, 28.8, 27.5, 26.0], BODY_SHAPE),
        section([39.5, 39.5, 39.5, 39.4, 39.2, 39.0, 38.5, 38.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(60.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 9, 11, 12
EYE = dict(d=7.6, y=1.9, radius=2.05)
EYE_RIM = 0.80   # the flat top of the eye; from its edge the dome falls to the rim of the socket
SOCKET = 1.25
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (350, 2), "eye": (456, 2), "jaw": (456, 40), "mouth": (490, 40), "gills": (500, 40),
          "dorsal": (2, 180), "anal": (150, 180), "pectoral": (222, 180), "pelvic": (300, 180)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 37.0, 64.0
ANAL_START, ANAL_END = 58.5, 67.0
# The plane of the dorsal fin is turned to lie along its base, which saves room on the texture.
DORSAL_SLOPE = np.arctan2(top(DORSAL_START) - top(DORSAL_END), DORSAL_END - DORSAL_START)
DORSAL_P = np.array([np.cos(DORSAL_SLOPE), -np.sin(DORSAL_SLOPE)])      # as (d, y)
DORSAL_Q = np.array([np.sin(DORSAL_SLOPE), np.cos(DORSAL_SLOPE)])
DORSAL_ORIGIN = np.array([DORSAL_START, float(top(DORSAL_START))])


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


class Sheet(Fin):
    """A fin whose sheet is not cut along its rays but along lines of its own, given as (base, edge) pairs."""

    def __init__(self, rays, cuts):
        self.rays, cuts = np.asarray(rays, float), np.asarray(cuts, float)
        self.columns = list(range(len(cuts)))
        self.inner, self.outer = cuts[:, 0], cuts[:, 1]
        every = cuts.reshape(-1, 2)
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def part(self, first, last):
        """The same fin with only the strips between two cuts; it lies at the same place on the texture."""
        piece = Sheet(self.rays, np.stack([self.inner, self.outer], axis=1))
        piece.columns = self.columns[first:last + 1]
        return piece


def fins():
    """The fins in their own planes. For the anal and the tail fin that plane is (d, y)."""
    # Three short rays lean on the strong serrated spine in front; 17 soft rays follow. The edge falls
    # in a nearly straight, slightly hollow line towards the tail.
    bases = np.concatenate([[37.0, 37.6, 38.2, 38.9], np.linspace(40.2, DORSAL_END, 17)])
    dorsal = lean(bases, [2.4, 5.4, 9.2, 13.4, 13.9, 13.5, 12.8, 12.0, 11.2, 10.5, 9.8, 9.2, 8.7, 8.2, 7.8, 7.4, 7.1, 6.8, 6.5, 6.1, 5.4],
                  np.interp(np.arange(21), [0, 3, 10, 20], [22, 25, 38, 60]))
    # The sheet is cut upright where body and rear meet, right above the joint: so its halves stay one
    # fin however far the joint bends.
    cuts = [((36.2, 16.6), (41.8, 31.6)), ((41.0, 15.8), (47.6, 31.2)), ((JOINTS[0], 13.6), (JOINTS[0], 28.9)), ((57.4, 10.8), (59.8, 21.6)), ((64.6, 7.6), (69.7, 13.6))]
    flat = lambda pairs: (np.asarray(pairs, float) - DORSAL_ORIGIN) @ np.stack([DORSAL_P, DORSAL_Q], axis=1)

    bases = np.concatenate([[ANAL_START, ANAL_START + 0.6, ANAL_START + 1.3], np.linspace(ANAL_START + 2.5, ANAL_END, 6)])
    anal = lean(bases, [3.6, 7.4, 11.4, 11.9, 11.3, 10.2, 9.0, 7.9, 6.6], np.interp(np.arange(9), [0, 2, 8], [30, 33, 60]), down=True)

    # Tail fin: a shallow fork, broad lobes with rounded tips, the lower one a little longer.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.84, 0.93, 1.0], [91.5, 92.8, 95.6, 97.8, 99.2, 99.75, 99.2, 96.9]) + 0.25 * (spread < 0) * share
    wide = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.84, 0.93, 1.0], [0, 1.3, 4.6, 8.2, 11.0, 12.6, 13.4, 13.6])
    caudal = [((80.6 + 1.6 * (1 - s), AXIS + 5.4 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 14):  # a broad, rounded paddle
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [6.6, 9.0, 11.6, 13.6, 14.7, 15.0, 14.4, 13.0])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-35, -10, 7]))
        base = np.array([0.3 * t, 1.5 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [7.4, 10.6, 13.0, 14.2, 14.2, 12.8])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-36, -9, 13]))
        base = np.array([0.0, 1.5 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal": Sheet(flat(dorsal), flat(cuts)),
        "anal": Fin(anal, [0, 3, 8], pad=0.5, embed=1.5),
        "caudal": Fin(caudal, [0, 2, 5, 15, 18, 20], pad=0.25, embed=1.4),
        "pectoral": Fin(pectoral, [0, 3, 8, 13], pad=0.5, embed=1.4),
        "pelvic": Fin(pelvic, [0, 3, 9], pad=0.5, embed=1.4),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.6, -7.9, 21.6])
PECTORAL_ALONG = unit([0.50, -0.20, 0.84])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, -0.2]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.0, -12.7, 37.5])
PELVIC_ALONG = unit([0.32, -0.55, 0.77])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, 1.0, 50))
    body = model.bone("body", "root", (0, 1.0, 36))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, -2.0, 3.8))
    # Both halves of the dorsal fin turn about one point, so that they fold as one.
    model.bone("dorsal_fin_1", "body", (0, *DORSAL_ORIGIN[::-1]))
    model.bone("dorsal_fin_2", "rear", (0, *DORSAL_ORIGIN[::-1]))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), ANAL_START))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - mouth(MOUTH_CORNER)) * DENSITY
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
        if i < CORNER_RING and k >= WIDEST:  # palate and back of the mouth
            if i > 0:
                mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
            elif k == WIDEST and side > 0:   # the front of the palate is flat: one face from side to side
                mesh.add([loft.rings[a][WIDEST] * (across, 1, 1) for a, across in ((0, 1), (1, 1), (1, -1), (0, -1))], patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # At the fin a wall and the ends of the scales hide the gap as well, so there every other point is enough.
    for index, mesh, points in ((FIRST_REAR, rear, range(POINTS)), (FIRST_TAIL, tail, range(POINTS)), (FIRST_CAUDAL, caudal, (0, 2, WIDEST, 6, 7))):
        ring = loft.rings[index][list(points)]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 0.9 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=list(points).index(WIDEST))
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    heights = [0, *range(2, POINTS)]
    for k, m in zip(heights, heights[1:]):
        corners = [(k, 1), (m, 1), (m, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.5):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, d), (lip[0], lip[1] - 0.06, d), *below], d)
    chin = Loft([jaw_ring(0.35, 0.95, tongue=0.06), jaw_ring(1.4), jaw_ring(3.9, 1.04) - (0, 0.12, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            if side > 0:    # the floor of the mouth, one face from side to side
                jaw.add([chin.rings[a][1] * (across, 1, 1) - (0, 0.05, 0) for a, across in ((i, 1), (i + 1, 1), (i + 1, -1), (i, -1))], patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, -2.2, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 6, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    dorsal_plane = dict(origin=(0, DORSAL_ORIGIN[1], DORSAL_ORIGIN[0]), p_axis=(0, DORSAL_P[1], DORSAL_P[0]), q_axis=(0, DORSAL_Q[1], DORSAL_Q[0]), density=DENSITY, outward=(-1, 0, 0))
    for bone, first, last in (("dorsal_fin_1", 0, 2), ("dorsal_fin_2", 2, 4)):
        parts["dorsal"].part(first, last).add_to(model.mesh(bone), corner=LAYOUT["dorsal"], island="dorsal", **dorsal_plane)
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.014)
    finish(model)
    return model, parts


def in_game(point):
    x, y, d = point
    return x * UNIT, 0.2 + (y - LOWEST) * UNIT, (d - 50) * UNIT


def finish(model):
    """Turns percent of the length into units of the game, the middle of the fish at z = 0."""
    for bone in model.bones.values():
        bone.pivot = in_game(bone.pivot)
    # the simple skin shares some faces with the full one
    for face in {id(face): face for mesh in [*(bone.mesh for bone in model.bones.values()), *model.far.values()] for face in mesh.faces}.values():
        face.points = [in_game(point) for point in face.points]


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CHEEK_RING, 3), (CHEEK_RING, 4), (CORNER_RING, 4))])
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

    foot, dome = circle(SOCKET, -0.25), circle(EYE_RIM, 0.62)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.1, 0.4)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it, and takes
# its colours from a `Form`: the wild fish and the gold one have the same scales, bones and rays.

GIRTH = [0.00, 0.07, 0.14, 0.21, 0.30, 0.42, 0.56, 0.76, 1.00]          # from the middle of the back to that of the belly
HEAD = [0.0, 1.0, 2.0, 2.7, 3.10, 3.60, 4.1, 5.2, 7.0]                  # by the corners of the rings: the crown ends where the cheek begins
ALONG = [0.0, 0.35, 0.75, 1.0]                                         # from the root of a fin to its edge


@dataclass(frozen=True)
class Form:
    back_to_belly: list     # ground colour, painted bright: a flank that faces east or west shows less than half of it
    net: list               # the shaded root of each scale
    rim: tuple              # and its shining rear edge
    glint: tuple            # single scales and patches that mirror the light
    glint_strength: float
    stalk: tuple            # what the colour turns to towards the tail stalk
    stalk_strength: float
    dash: tuple             # lateral line
    head: list
    snout: tuple
    cheek: tuple            # the bones below and behind the eye
    gill: tuple             # glow of the gill cover
    line: tuple             # creases of the head
    skin: tuple             # soft edge of the gill cover
    lip: tuple
    chin: list
    mouth: tuple
    gills: tuple
    iris: list
    ring: tuple             # around the pupil
    socket: list
    dorsal: list
    caudal: list
    anal: list
    paired: list
    rays: tuple
    spine: tuple


WILD = Form(
    back_to_belly=[(58, 58, 38), (68, 67, 42), (94, 91, 56), (144, 135, 80), (202, 188, 122), (232, 218, 156), (246, 234, 186), (254, 246, 212), (255, 250, 228)],
    net=[(24, 25, 18), (27, 28, 19), (34, 34, 22), (50, 48, 31), (80, 75, 50), (116, 110, 80), (158, 151, 122), (212, 205, 184), (240, 235, 220)],
    rim=(255, 248, 214), glint=(255, 240, 178), glint_strength=0.50, stalk=(224, 192, 100), stalk_strength=0.34, dash=(98, 92, 66),
    head=[(54, 53, 36), (58, 57, 38), (68, 66, 43), (92, 88, 57), (152, 142, 90), (212, 202, 148), (238, 230, 190), (252, 246, 220), (255, 250, 232)],
    snout=(92, 87, 60), cheek=(206, 218, 216), gill=(236, 204, 104), line=(92, 86, 58), skin=(204, 186, 130), lip=(180, 163, 124),
    chin=[(184, 167, 130), (196, 182, 146), (224, 214, 182), (246, 241, 226), (252, 248, 238)],
    mouth=(150, 98, 88), gills=(92, 78, 60),
    iris=[(240, 206, 112), (232, 184, 78), (206, 146, 50), (138, 100, 42)], ring=(255, 226, 132), socket=[(224, 216, 180), (186, 178, 138), (124, 119, 82), (76, 74, 50)],
    dorsal=[(158, 148, 104), (154, 146, 108), (142, 136, 106), (122, 118, 96)],
    caudal=[(190, 174, 116), (172, 158, 112), (156, 146, 110), (132, 125, 100)],
    anal=[(196, 178, 130), (180, 162, 120), (162, 147, 113), (140, 129, 104)],
    paired=[(178, 156, 106), (162, 143, 102), (146, 132, 100), (130, 120, 96)],
    rays=(72, 70, 54), spine=(104, 100, 76))

GOLD = Form(
    back_to_belly=[(186, 54, 12), (196, 62, 13), (218, 80, 15), (244, 108, 20), (255, 128, 20), (255, 139, 26), (255, 146, 32), (255, 157, 46), (255, 170, 66)],
    net=[(120, 22, 5), (128, 26, 6), (146, 34, 7), (170, 44, 8), (194, 58, 10), (212, 76, 14), (222, 90, 18), (228, 108, 28), (236, 130, 44)],
    rim=(255, 196, 76), glint=(255, 190, 60), glint_strength=0.62, stalk=(255, 126, 26), stalk_strength=0.36, dash=(176, 56, 14),
    head=[(188, 52, 12), (194, 56, 12), (206, 66, 14), (228, 84, 18), (252, 112, 22), (255, 130, 30), (255, 142, 38), (255, 152, 46), (255, 166, 62)],
    snout=(214, 78, 22), cheek=(255, 148, 40), gill=(255, 174, 54), line=(178, 50, 12), skin=(250, 128, 42), lip=(250, 144, 70),
    chin=[(250, 144, 70), (252, 150, 72), (255, 150, 58), (255, 160, 60), (255, 172, 70)],
    mouth=(190, 76, 54), gills=(150, 46, 22),
    iris=[(255, 186, 62), (255, 172, 50), (240, 150, 40), (196, 92, 24)], ring=(255, 206, 84), socket=[(255, 176, 72), (252, 146, 48), (232, 100, 24), (192, 62, 14)],
    dorsal=[(236, 82, 18), (246, 100, 28), (252, 142, 66), (252, 198, 146)],
    caudal=[(255, 112, 24), (250, 102, 28), (254, 148, 74), (255, 220, 180)],
    anal=[(255, 126, 36), (252, 112, 36), (254, 156, 84), (255, 218, 176)],
    paired=[(238, 112, 34), (234, 106, 38), (238, 146, 82), (242, 206, 166)],
    rays=(196, 56, 14), spine=(226, 76, 22))

LATERAL_LINE = ([22.0, 28.0, 38.0, 48.0, 60.0, 70.0, 82.0], [6.2, 4.8, 3.2, 2.2, 1.6, 1.3, 1.1])
FIRST_SCALE = 22.4                              # where the lateral line starts
COLUMNS = ((6, 9), (14, 9), (8, 7))             # scales along it and their length in texels: 28, shorter towards the tail
ROW = ([23.0, 42.0, 56.0, 70.0, 80.0], [2.85, 2.85, 2.35, 1.80, 1.75])   # distance of the rows of scales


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
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `u` 0..1 from where it comes
    out from under its neighbours to that edge, `v` its distance from the middle of the row, and the
    numbers of row and column. Scales are rounded behind and each covers the one after it. Their
    columns are whole texels long, which keeps the net regular."""
    edges = np.concatenate([[0], np.cumsum(np.concatenate([[size] * count for count, size in COLUMNS]))])
    x = xs - np.floor(LAYOUT["skin"][0] + FIRST_SCALE * DENSITY)
    place = np.interp(x, edges, np.arange(len(edges)))
    place = np.where(x < 0, x / COLUMNS[0][1], np.where(x > edges[-1], len(edges) - 1 + (x - edges[-1]) / COLUMNS[-1][1], place))
    size = np.select([place < COLUMNS[0][0], place < COLUMNS[0][0] + COLUMNS[1][0]], [COLUMNS[0][1], COLUMNS[1][1]], COLUMNS[-1][1])
    best = None
    for offset in (0, 1):
        j = np.floor(row) + offset
        v = row - j
        shift = 0.5 * (j % 2)
        reach = 1 - 0.62 * np.abs(v / 0.8) ** 1.7
        i = np.ceil(place - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - place) * size, np.abs(v), j, i])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    _, rim, v, j, i = best
    return rim, np.clip(1 - rim / size, 0, 1), v, j, i, size


def paint_skin(mask, attrs, form):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows(d, ring, t)
    rim, u, v, j, i, size = scales(xs, row)
    chance = paintkit.cell_random(i, j + 40, 5)
    base = np.full(xs.shape, 9)     # texels behind the edge of the scale before, under which this one comes out
    for back in (3, 2, 1):
        _, _, _, other_j, other_i, _ = scales(xs - back, row)
        base[(other_j != j) | (other_i != i)] = back

    colour = ramp(t, GIRTH, form.back_to_belly)
    colour = mix(colour, form.stalk, form.stalk_strength * step(45, 72, d) * step(0.18, 0.34, t) * step(1.0, 0.8, t))
    # The metal: a band of light along the upper flank that breaks up into patches, and scales that mirror
    # more of it than their neighbours. Whole scales change, never single texels.
    level = np.where(mask, form.glint_strength * step(0.14, 0.32, t) * step(0.86, 0.58, t), 0)
    patch = step(0.35, 0.75, noise(d / 9 + 3, t * 5, 9))
    colour = mix(colour, form.glint, level * (0.45 * patch + 0.55 * step(0.62, 0.95, chance)))
    colour *= (1 + 0.10 * (chance - 0.5) * step(1.0, 0.8, t))[..., None]
    # Each scale comes out shaded from under the others and brightens to a shining edge.
    dark = ramp(t, GIRTH, form.net)
    colour = mix(colour, form.rim, 0.46 * step(0.50, 0.90, u) * step(0.08, 0.30, t) * step(0.98, 0.78, t))
    colour = mix(colour, dark, np.select([base == 1, base == 2, base == 3], [0.66, 0.34, 0.12], 0.0))
    # lateral line: one dark dash to a scale
    on_line = (np.abs(row * np.interp(d, *ROW) * DENSITY) < 0.6) & (j == 0) & (d > FIRST_SCALE + 1) & (d < 79)
    colour = mix(colour, form.dash, 0.42 * on_line * (rim > 1) * (rim < 6))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.86, 0.95, 1.0, 1.04, 1.02, 0.99, 0.95, 0.98, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d / 6, t * 7, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.20 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.06 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    colour *= (1 - (0.05 + 0.10 * (k > 4)) * step(FIRST_CAUDAL - 0.05, FIRST_CAUDAL + 0.05, ring))[..., None]   # the end of the flesh faces back, into more light
    # shadow behind the gill cover
    colour *= (1 - 0.34 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.6))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys, form), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys, form):
    """Smooth and without scales: a dark crown, a bright cheek and a gill cover with a golden glow and fine
    radiating furrows. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) / 1.9, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), HEAD, form.head)
    head = mix(head, form.snout, 0.50 * step(6.5, 2, d) * (y > mouth(d) - 0.3) * step(4.0, 3.0, k))     # the snout before the eyes
    head *= (1 + 0.08 * (fleck - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights, places = [-6.6, -5.2, -2.4, 1.0, 4.6, 8.4], [9.2, 11.4, 12.9, 13.3, 12.9, 12.2]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = (d > np.interp(y, heights, places)) & (y < 9.8)
    cheek = ~behind & (d > 4.5) & (y < 4)
    plate = step(5.4, 2.2, np.hypot((d - 8.4) * 0.9, y + 3.0)) * cheek
    head = mix(head, form.cheek, 0.62 * plate * sides)
    head *= (1 - 0.14 * cheek * sides * step(1.1, 0.2, crease))[..., None]
    fade = step(9.8, 7.8, y)
    glow = step(6.2, 1.5, np.hypot(d - 17.0, (y - 2.6) * 0.8))
    head = mix(head, form.gill, 0.62 * glow * behind)
    head = mix(head, form.rim, 0.46 * fade * behind * sides * step(0.2, 0.5, crease) * step(2.0, 0.8, crease))
    # furrows that radiate from the upper front corner of the gill cover
    angle = np.arctan2(7.2 - y, d - 13.0)
    furrow = (np.cos(angle * 22) > 0.5) & (np.hypot(d - 13.0, y - 7.2) > 3)
    head = mix(head, form.line, 0.14 * furrow * behind * sides * step(7.6, 6.0, y))
    head = mix(head, form.line, 0.50 * sides * (crease < 0.18) * step(8.8, 7.8, y))
    # seam between gill cover and the bone below it
    seam, _ = paintkit.polyline_distance(d, y, [(12.2, -3.4), (15.4, -6.2), (19.4, -6.6)])
    head = mix(head, form.line, 0.34 * (seam < 0.16) * sides)
    # soft skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, form.skin, 0.60 * (ring > GILL_RING - 0.11) * (k > 2.6) * (k < 6.7))
    head = mix(head, form.line, 0.46 * (np.abs(ring - GILL_RING + 0.14) < 0.026) * (k > 2.6) * (k < 6.4))

    # Lips around a small mouth, a fold behind them, a nostril in front of the eye.
    cleft = mouth(d)
    height = np.interp(d, [0.4, 2.2, 3.5, 4.2], [1.4, 1.2, 0.8, 0.3])
    front = (y > cleft - 0.4) & (d < 4.1)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.32)
    head = mix(head, form.lip, 0.85 * lip)
    head = mix(head, form.line, 0.55 * fold * step(0.9, 1.6, d))
    head = mix(head, form.lip, 0.55 * step(1.4, 0.7, d) * ~lip)      # the lip runs out softly on the tip of the snout
    head = mix(head, form.mouth, 0.80 * (d < 3.6) * (y > cleft - 0.7) * (y < cleft + 0.26))
    return mix(head, 0.35 * np.asarray(form.line, float), 0.85 * (np.hypot((d - 4.2) / 0.50, (k - 2.45) / 0.26) < 1))


def paint_jaw(attrs, form):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.7, 2.0, 3.0, 4.0], form.chin)
    colour = mix(colour, form.line, 0.34 * (np.abs(k - 1.78) < 0.12) * step(0.6, 1.2, d))      # fold under the lower lip
    colour *= (1 + 0.05 * (noise(d * 0.7, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, form.lip, 0.7 * step(1.9, 0.9, d) * step(3.6, 2.2, k))    # the lip goes round the tip of the jaw
    return mix(colour, form.mouth, 0.45 * (k < 1.10))


def paint_eye(attrs, form):
    """A golden iris, duskier above, brighter in a thin ring around the pupil, and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.3, 0.35, 0.9], form.iris)
    colour = np.where(((radius > 0.48) & (radius < 0.61))[..., None], form.ring, colour)
    colour = np.where((radius <= 0.48)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.93)[..., None], 0.62 * np.asarray(form.line, float), colour)
    colour = np.where((radius > 1.04)[..., None], ramp(b / EYE["radius"], [-1.2, -0.4, 0.4, 1.1], form.socket), colour)
    return np.where((np.maximum(np.abs(a + 0.40), np.abs(b - 0.40)) < 0.20)[..., None], (250, 250, 244), colour)


THIN = 0.13   # half the thickness of a drawn ray


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < THIN
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


def cut(m, dip=0.02):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)))


def membrane(m, colours, seed, tone=0.08):
    colour = ramp(m.along, ALONG, colours)
    return colour * (1 + tone * (noise(m.position * 30, m.along * 5, seed) - 0.5))[..., None]


def paint_dorsal(m, form):
    """Darker rays; the strong spine in front is serrated behind."""
    colour = membrane(m, form.dorsal, 7) * (1 - 0.16 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, form.rays, 0.46, branch=0.70, first=4)
    spine = (m.cell + m.across > 2.50) & (m.cell + m.across < 3.2)
    return np.where(spine[..., None], form.spine, colour), cut(m)


def paint_anal(m, form):
    """One strong spine in front, as in the dorsal fin."""
    colour = rays_of(m, membrane(m, form.anal, 11), form.rays, 0.30, branch=0.62, first=3)
    spine = (m.cell + m.across > 1.5) & (m.cell + m.across < 2.25)
    return np.where(spine[..., None], mix(np.asarray(form.spine, float), form.anal[0], 0.5), colour), cut(m)


def paint_caudal(m, form):
    colour = membrane(m, form.caudal, 13)
    colour = mix(colour, form.rays, 0.24 * (m.ray < THIN) * step(0.12, 0.35, m.along))
    colour *= (1 - 0.12 * step(0.90, 0.99, np.abs(m.position * 2 - 1)))[..., None]
    return colour, cut(m)


def paint_pelvic(m, form):
    colour = rays_of(m, membrane(m, form.paired, 12), form.rays, 0.28, branch=0.62, first=1)
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return 0.82 * colour, cut(m)


def paint_pectoral(m, form):
    colour = membrane(m, form.paired, 14) * (1 - 0.14 * step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, form.rays, 0.28, branch=2, first=1)
    colour = np.where(((m.ray < 0.24) & (m.cell + m.across < 0.45))[..., None], mix(np.asarray(form.spine, float), form.paired[0], 0.5), colour)
    return 0.86 * colour, cut(m, 0.015)


def paint(model, parts, form):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs, form)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs, form)[mask]
        alpha |= mask
    for name in ("mouth", "gills"):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = getattr(form, name), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.70 + 0.28 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), form)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, height):
    """Lowers the dorsal fin to a share of its height. The slope of its base flattens with it, so the fin is
    turned back by the difference and its base stays on the back. Both halves do the same about the same point."""
    turn = np.degrees(DORSAL_SLOPE - np.arctan(height * np.tan(DORSAL_SLOPE)))
    for bone in ("dorsal_fin_1", "dorsal_fin_2"):
        clip.hold(bone, "scale", (1, height, 1)).hold(bone, "rotation", (-turn, 0, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 40)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.0, 50), ("tail", 3.4, 100), ("caudal_fin", 4.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 14 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (7.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    fold_dorsal(idle, 0.90)
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: not quite two tail beats a second, a calm wave of the rear half, all fins half spread.
    swim = animkit.Clip(0.55, 14)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 6.0, 50), ("tail", 10.5, 105), ("caudal_fin", 13.5, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (4 + 5 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    fold_dorsal(swim, 0.70)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.5, 50), ("tail", 15.5, 105), ("caudal_fin", 18.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 15, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 12, sign * 10))
    fold_dorsal(dart, 0.32)
    dart.hold("anal_fin", "position", (0, 0.04, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)
    ground = (OUTLINE.columns["w"].max() - (1.0 - LOWEST)) * UNIT - 0.2

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -15), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 10 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (16 + 6 * max(0.0, curl(phase))), 0))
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
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    simple, replaced = sum(len(mesh.faces) for mesh in fish.far.values()), sum(len(fish.mesh(name).faces) for name in fish.far)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; {simple} on the far bones replace {replaced}")
    assert 2 * simple < replaced, "the version seen from afar has to have fewer than half of the faces it replaces"
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for name, form in (("goldfish", WILD), ("goldfish_gold", GOLD)):
        paintkit.save(ASSETS / f"textures/entity/{name}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, form)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
