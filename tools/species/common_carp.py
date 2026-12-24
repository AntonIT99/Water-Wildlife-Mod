"""European common carp (Cyprinus carpio), scaled and in its wild colours: model, texture and animations.

    python tools/species/common_carp.py            writes the three asset files
    python tools/species/common_carp.py --layout   writes a texture that shows the layout instead

The stout, high-backed, bronze-gold carp of European lakes. An adult of 50 cm total length at real size:
16 units to the block, so 8 units from the snout to the tips of the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above
the line from the snout to the middle of the tail, `x` to the right. Only `finish` turns that into units.
Proportions are measured from photographs from the side. A landed adult gave the fins and the tail: the dorsal
fin stands from 35 to 73 %, the pelvic fins from 39 %, the anal fin from 65 to 71 %, the tail stalk is
10.5 % deep, the scales end at 84 %. A living one under water gave the depth, 31 %, and the head, 23 %.
Beside its East Asian sister, amur_carp.py, it is deeper, its back is highest just before the dorsal fin
and dips at the nape, its dorsal fin is longer and lower, and its flanks are of a warmer gold.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "common_carp"
WIDTH, HEIGHT = 512, 256
UNIT = 8.0 / 100    # units of the game to one percent of the length
DENSITY = 4.4       # texels to one percent: a texel is about two millimetres of fish
EYE_DENSITY = 8.0

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.1, -3.7, 2.2),
    (1.3, 1.9, -4.5, 3.2),
    (4.5, 4.9, -5.5, 4.3),
    (8.4, 7.7, -6.6, 5.4),
    (13.5, 10.5, -8.1, 6.5),
    (18.0, 12.3, -9.4, 7.3),
    (23.0, 15.3, -10.6, 8.1),
    (28.5, 17.6, -11.5, 8.6),
    (35.0, 18.6, -12.2, 8.75),
    (43.0, 17.6, -12.4, 8.6),
    (52.0, 14.9, -11.8, 7.8),
    (58.5, 12.4, -10.6, 6.7),
    (64.5, 10.0, -8.8, 5.4),
    (71.0, 7.7, -6.7, 3.9),
    (76.0, 6.4, -5.5, 2.8),
    (81.0, 5.9, -5.0, 1.9),
    (86.0, 6.2, -5.3, 1.3),
])
LOWEST = -12.4                    # the belly
FLOAT = 0.32                      # floats at this height in units, the tips of the pelvic fins at 0
MOUTH_CORNER = 4.5
JOINTS = (52.0, 71.0, 81.0)       # body | rear | tail | caudal fin
AXIS = 0.4                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face.
BODY_SHAPE = [(0.40, 0.030), (0.72, 0.110), (0.92, 0.260), (1.00, 0.48), (0.94, 0.71), (0.62, 0.925)]
REAR_SHAPE = [(0.38, 0.036), (0.70, 0.125), (0.88, 0.280), (1.00, 0.49), (0.91, 0.71), (0.57, 0.92)]
TAIL_SHAPE = [(0.46, 0.05), (0.78, 0.17), (0.95, 0.33), (1.00, 0.50), (0.94, 0.68), (0.62, 0.88)]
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
    """Height of the line where the jaws meet: it points forward and slopes a little down."""
    return -1.75 - d * 1.55 / MOUTH_CORNER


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
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 2.4], [1.3, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.44, 0.015), (0.78, 0.045), (0.96, 0.110), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([13.5, 13.5, 13.5, 13.4, 13.0, 12.6, 11.2, 10.0], [(0.42, 0.022), (0.75, 0.060), (0.93, 0.125), (1.0, 0.60), (0.88, 0.80), (0.54, 0.95)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([8.4, 8.4, 8.4, 8.4, 8.4, 8.1, 7.3, 6.7], [(0.43, 0.018), (0.77, 0.050), (0.95, 0.120), (1.0, 0.62), (0.88, 0.80), (0.54, 0.95)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (8.4 - MOUTH_CORNER) / (cheek[k][2] - MOUTH_CORNER)
    gill = section([18.0, 18.3, 19.3, 21.1, 22.6, 22.0, 18.8, 15.8], [(0.38, 0.028), (0.70, 0.105), (0.90, 0.24), (1.0, 0.475), (0.945, 0.70), (0.61, 0.922)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.12, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.96
    fork[:, 2] += (0.8, 1.7, 2.7, 3.4, 3.5, 2.9, 1.8, 0.8)
    return [
        snout(0.0, [(0.52, 0.10), (0.86, 0.32), (1.00, 0.66)]),
        snout(1.3, [(0.46, 0.05), (0.80, 0.18), (0.98, 0.48)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([28.0, 28.0, 28.0, 28.2, 28.7, 28.5, 27.2, 25.8], BODY_SHAPE),
        section(35.0, BODY_SHAPE),
        section(43.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(58.5, REAR_SHAPE),
        section(64.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(76.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 10, 13, 15
EYE = dict(d=8.2, y=4.1, radius=1.22)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.28    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (392, 2), "eye": (486, 2), "jaw": (392, 129), "mouth": (430, 146), "gills": (440, 146), "barbel": (430, 158),
          "dorsal": (2, 184), "anal": (196, 184), "pectoral": (264, 184), "pelvic": (356, 184)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 36.0, 71.5
ANAL_START, ANAL_END = 64.0, 70.6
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
    # Three short rays lean on the strong serrated one in front; 20 soft rays follow. The edge falls
    # behind the tip and then runs along the back, so that the long fin is concave above.
    bases = np.concatenate([[36.0, 36.6, 37.3, 38.1], np.linspace(39.6, DORSAL_END, 20)])
    dorsal = lean(bases, [2.4, 4.8, 7.6, 10.4, 10.3, 9.6, 8.7, 7.9, 7.3, 6.9, 6.65, 6.45, 6.3, 6.2, 6.1, 6.0, 5.9, 5.8, 5.7, 5.6, 5.5, 5.3, 5.0, 4.4],
                  np.interp(np.arange(24), [0, 3, 10, 23], [28, 31, 40, 60]))
    # The sheet is cut upright where body and rear meet, right above the joint: so its halves stay one
    # fin however far the joint bends.
    cuts = [((34.8, 16.9), (40.8, 29.2)), ((42.5, 16.0), (46.3, 28.0)), ((JOINTS[0], 13.4), (JOINTS[0], 23.0)), ((62.0, 9.4), (64.5, 18.2)), ((72.0, 6.3), (77.8, 11.6))]
    flat = lambda pairs: (np.asarray(pairs, float) - DORSAL_ORIGIN) @ np.stack([DORSAL_P, DORSAL_Q], axis=1)

    bases = np.concatenate([[ANAL_START, ANAL_START + 0.6, ANAL_START + 1.3], np.linspace(ANAL_START + 2.3, ANAL_END, 6)])
    anal = lean(bases, [3.2, 6.6, 9.9, 10.2, 9.6, 8.6, 7.5, 6.5, 5.6], np.interp(np.arange(9), [0, 2, 8], [40, 42, 66]), down=True)

    # Tail fin: deeply forked, broad lobes with rounded tips, the lower one a little longer.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.84, 0.93, 1.0], [91.0, 91.7, 93.8, 96.3, 98.6, 99.75, 99.5, 96.9]) + 0.25 * (spread < 0) * share
    wide = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.84, 0.93, 1.0], [0, 1.3, 4.1, 7.5, 10.9, 13.3, 14.9, 15.3])
    caudal = [((81.6 + 1.6 * (1 - s), AXIS + 5.6 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 15):  # a broad, rounded paddle
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [7.4, 10.0, 12.6, 14.8, 16.0, 16.3, 15.6, 14.2])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-33, -10, 6]))
        base = np.array([0.3 * t, 1.5 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [6.8, 9.4, 11.6, 12.8, 12.9, 11.6])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -8, 12]))
        base = np.array([0.0, 1.35 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal": Sheet(flat(dorsal), flat(cuts)),
        "anal": Fin(anal, [0, 3, 8], pad=0.5, embed=1.5),
        "caudal": Fin(caudal, [0, 2, 5, 15, 18, 20], pad=0.25, embed=1.4),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], pad=0.5, embed=1.4),
        "pelvic": Fin(pelvic, [0, 3, 9], pad=0.5, embed=1.4),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.5, -7.0, 23.2])
PECTORAL_ALONG = unit([0.50, -0.14, 0.85])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, -0.2]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.0, -11.2, 39.4])
PELVIC_ALONG = unit([0.40, -0.27, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))

# Barbels of the right side, from root to tip as points (x, y, d), and their width there: a short one on
# the upper lip, one twice as long at the corner of the mouth. Broader than real, or they would vanish.
BARBELS = {
    "front": ([(2.9, -1.5, 2.4), (4.0, -4.1, 2.8)], (0.62, 0.40)),
    "rear": ([(4.0, -2.9, 4.4), (5.2, -5.6, 4.9), (5.7, -8.3, 6.4)], (0.90, 0.70, 0.42)),
}


def add_barbels(mesh):
    """Each barbel is one flat strip, turned halfway between side and front: both see it, and best from between them."""
    for index, (points, widths) in enumerate(BARBELS.values()):
        points = np.array(points)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        x, y = LAYOUT["barbel"][0], LAYOUT["barbel"][1] + 7 * index + 3
        across = unit([0.62, 0.0, 0.78])
        for i in range(len(points) - 1):
            quad = [(points[j] + s * widths[j] / 2 * across, (x + arc[j] * DENSITY, y + 2 * s), (arc[j] / arc[-1], s)) for j, s in ((i, -1), (i + 1, -1), (i + 1, 1), (i, 1))]
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0.3, -0.3), island="barbel",
                         attrs=[a for _, _, a in quad], mirrored=side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, 1.0, 50))
    body = model.bone("body", "root", (0, 1.0, 36))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, -3.7, 5.0))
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
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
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
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.86, 0.95, 1) + centre - (0, 0, 0.9 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.5):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, d), (lip[0], lip[1] - 0.06, d), *below], d)
    chin = Loft([jaw_ring(0.35, 0.95, tongue=0.06), jaw_ring(1.7), jaw_ring(5.0, 1.04) - (0, 0.32, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, -3.7, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 6, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)
    add_barbels(body)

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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.009)
    finish(model)
    return model, parts


def in_game(point):
    x, y, d = point
    return x * UNIT, FLOAT + (y - LOWEST) * UNIT, (d - 50) * UNIT


def finish(model):
    """Turns percent of the length into units of the game, the middle of the fish at z = 0."""
    for bone in model.bones.values():
        bone.pivot = in_game(bone.pivot)
    # the simple skin shares some faces with the full one
    for face in {id(face): face for mesh in [*(bone.mesh for bone in model.bones.values()), *model.far.values()] for face in mesh.faces}.values():
        face.points = [in_game(point) for point in face.points]


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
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

    foot, rim, dome = circle(SOCKET, -0.25), circle(EYE_RIM, 0.22), circle(0.66, 0.46)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.4)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Bronze above, brassy gold on the flank, yellow cream below, painted bright: a flank that faces east or west shows less than half of it.
GIRTH = [0.00, 0.07, 0.14, 0.21, 0.30, 0.42, 0.56, 0.76, 1.00]
BACK_TO_BELLY = (GIRTH, [(70, 60, 34), (82, 70, 37), (108, 88, 42), (160, 122, 50), (216, 162, 62), (248, 192, 76), (255, 208, 96), (255, 226, 140), (255, 236, 182)])
# The dark base of the scales, the net.
NET = (GIRTH, [(32, 27, 17), (35, 30, 18), (42, 35, 19), (56, 44, 22), (84, 62, 28), (126, 90, 38), (168, 124, 56), (216, 170, 92), (244, 214, 146)])
# On the head by the corners of the rings instead of by girth: the dark crown ends where the cheek begins.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.7, 3.10, 3.60, 4.1, 5.2, 7.0],
                  [(66, 58, 36), (69, 60, 37), (78, 67, 38), (112, 91, 46), (172, 133, 60), (214, 166, 78), (242, 196, 108), (252, 224, 160), (255, 236, 190)])
LATERAL_LINE = ([22.6, 30.0, 40.0, 50.0, 60.0, 70.0, 84.0], [5.6, 4.3, 2.7, 1.5, 0.8, 0.5, 0.45])
FIRST_SCALE = 23.2                              # where the lateral line starts
COLUMNS = ((10, 8), (16, 8), (10, 6))           # scales along it and their length in texels: 36, shorter towards the tail
ROW = ([25.0, 45.0, 60.0, 72.0, 82.0], [2.85, 2.85, 2.3, 1.7, 1.5])   # distance of the rows of scales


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


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows(d, ring, t)
    rim, u, v, j, i, size = scales(xs, row)
    chance = paintkit.cell_random(i, j + 40, 5)
    base = np.full(xs.shape, 9)     # texels behind the edge of the scale before, under which this one comes out
    for back in (5, 4, 3, 2, 1):
        _, _, _, other_j, other_i, _ = scales(xs - back, row)
        base[(other_j != j) | (other_i != i)] = back

    colour = ramp(t, *BACK_TO_BELLY)
    # brass grows towards the tail stalk and the root of the anal fin
    colour = mix(colour, (238, 180, 58), 0.36 * step(38, 68, d) * step(0.20, 0.36, t) * step(1.0, 0.84, t))
    colour = mix(colour, (136, 140, 116), 0.12 * step(0.08, 0.18, t) * step(0.42, 0.28, t) * noise(d / 9, t * 4, 8))   # blue-grey shimmer above
    colour = mix(colour, (255, 244, 206), 0.18 * step(0.32, 0.46, t) * step(0.80, 0.62, t) * noise(d / 10 + 3, t * 5, 9))
    colour *= (1 + 0.08 * (chance - 0.5) * step(1.0, 0.8, t))[..., None]
    # Each scale comes out from under the others with a broad dark base, glows golden in its middle and
    # darkens a little again at its edge: a soft net of large shapes instead of thin outlines.
    dark = ramp(t, *NET)
    colour = mix(colour, (255, 214, 112), 0.42 * step(4.6, 1.0, np.hypot(rim - 0.42 * size, v * 7)) * step(0.08, 0.26, t) * step(0.97, 0.70, t))
    shade = np.select([base == n for n in range(1, 6)], [0.80, 0.58, 0.34, 0.16, 0.06], 0.0) * np.interp(v, [0.0, 0.35, 0.8], [1.0, 0.92, 0.66])
    colour = mix(colour, dark, np.maximum(shade, 0.20 * (rim < 1.0)) * np.interp(t, [0.0, 0.7, 1.0], [1.0, 0.95, 0.55]))
    # lateral line: one dark dash to a scale
    on_line = (np.abs(row * np.interp(d, *ROW) * DENSITY) < 0.6) & (j == 0) & (d > FIRST_SCALE + 1) & (d < 83)
    colour = mix(colour, (112, 100, 72), 0.40 * on_line * (rim > 1) * (rim < 6))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.84, 0.94, 1.0, 1.04, 1.02, 0.99, 0.94, 0.98, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d / 6, t * 7, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.06 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    colour *= (1 - (0.05 + 0.10 * (k > 4)) * step(FIRST_CAUDAL - 0.05, FIRST_CAUDAL + 0.05, ring))[..., None]   # the end of the flesh faces back, into more light
    # shadow behind the gill cover
    colour *= (1 - 0.38 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.6))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: a dark crown, an olive-brassy cheek and a brassy gill cover with fine
    radiating furrows. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) / 1.9, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), *HEAD_TO_THROAT)
    head = mix(head, (92, 82, 52), 0.55 * step(9, 3, d) * (y > mouth(d) - 0.3) * step(3.9, 3.0, k))     # the snout before the eyes
    head *= (1 + 0.08 * (fleck - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights, places = [-6.2, -5.0, -2.4, 0.8, 4.0, 8.0], [9.0, 11.4, 13.0, 13.4, 13.1, 12.3]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = (d > np.interp(y, heights, places)) & (y < 9.6)
    cheek = ~behind & (d > 6) & (y < 4)
    head *= (1 + cheek * sides * (0.08 * step(3.4, 0.8, np.hypot(d - 10.2, (y + 1.8) * 1.1)) - 0.14 * step(1.1, 0.2, crease)))[..., None]
    fade = step(9.6, 7.6, y)
    head = mix(head, (252, 236, 178), 0.42 * fade * behind * sides * step(0.2, 0.5, crease) * step(2.2, 0.8, crease))
    # brassy glow in the middle of the gill cover, and furrows that radiate from its upper front corner
    glow = step(6.0, 1.5, np.hypot(d - 17.4, (y - 2.6) * 0.85))
    head = mix(head, (232, 176, 74), 0.50 * glow * behind)
    angle = np.arctan2(6.8 - y, d - 13.6)
    furrow = (np.cos(angle * 26) > 0.55) & (np.hypot(d - 13.6, y - 6.8) > 3)
    head = mix(head, (140, 122, 74), 0.16 * furrow * behind * sides * step(7.6, 6.0, y))
    head = mix(head, (96, 86, 60), 0.48 * sides * (crease < 0.17) * step(8.6, 7.6, y))
    # seam between gill cover and the bone below it
    seam, _ = paintkit.polyline_distance(d, y, [(12.6, -3.4), (16.0, -5.8), (19.8, -6.2)])
    head = mix(head, (142, 126, 88), 0.45 * (seam < 0.15) * sides)
    # pale skin along the free edge of the gill cover with a dusky line before it, folds of the throat
    head = mix(head, (222, 176, 96), 0.55 * (ring > GILL_RING - 0.10) * step(3.0, 3.4, k) * (k < 6.7))
    head = mix(head, (112, 98, 70), 0.50 * (np.abs(ring - GILL_RING + 0.13) < 0.024) * (k > 3.0) * (k < 6.4))

    # Thick pale lips, a fold behind them, two nostrils in front of the eye.
    cleft = mouth(d)
    height = np.interp(d, [0.6, 3.0, 4.6, 5.4], [1.7, 1.6, 1.1, 0.4])
    front = (y > cleft - 0.4) & (d < 5.3)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.32)
    head = mix(head, (246, 190, 120), 0.90 * lip)
    head = mix(head, (70, 64, 48), 0.55 * fold * step(1.3, 2.2, d))
    head = mix(head, (150, 122, 84), 0.80 * step(2.0, 1.1, d) * ~lip)      # the lip runs out softly on the tip of the snout
    head = mix(head, (240, 188, 122), 0.85 * step(0.75, 0.45, d) * ~lip)     # its steep front gets the least light of all
    head = mix(head, (112, 66, 56), 0.80 * (d < 4.7) * (y > cleft - 0.7) * (y < cleft + 0.24))
    head = mix(head, (30, 32, 28), 0.85 * (np.hypot((d - 5.5) / 0.55, (k - 2.5) / 0.28) < 1))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.7, 2.0, 3.0, 4.0], [(250, 194, 130), (244, 186, 124), (244, 208, 150), (252, 222, 162), (255, 232, 182)])
    colour = mix(colour, (150, 122, 88), 0.45 * (np.abs(k - 1.78) < 0.12) * step(0.8, 1.4, d))      # fold under the lower lip
    colour *= (1 + 0.05 * (noise(d * 0.7, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (246, 188, 126), 0.8 * step(2.4, 1.2, d) * step(3.6, 2.2, k))    # the lip goes round the tip of the jaw
    return mix(colour, (128, 80, 66), 0.45 * (k < 1.10))


def paint_eye(attrs):
    """A small, calm eye: a dusky golden iris, brighter in a thin ring around the pupil, and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.3, 0.35, 0.9], [(244, 200, 104), (224, 172, 78), (170, 130, 62), (106, 88, 50)])
    colour = np.where(((radius > 0.52) & (radius < 0.66))[..., None], (250, 222, 142), colour)
    colour = np.where((radius <= 0.52)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.95)[..., None], (50, 48, 38), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.2], [(206, 190, 140), (164, 152, 112), (112, 110, 84), (78, 82, 66)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.26), np.abs(b - 0.26)) < 0.14)[..., None], (246, 246, 242), colour)


def paint_barbel(attrs):
    return ramp(attrs[..., 0], [0.0, 0.5, 1.0], [(226, 160, 86), (232, 172, 98), (242, 196, 130)])


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


THIN = 0.12   # half the thickness of a drawn ray


def cut(m, dip=0.02):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_dorsal(m):
    """Dusky grey-olive with darker rays; the strong spine in front is serrated behind."""
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(138, 122, 76), (132, 120, 80), (114, 108, 78), (94, 91, 72)])
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 5, 7) - 0.5) - 0.20 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (56, 57, 47), THIN, 0.50, branch=0.68, first=4)
    colour = np.where(((m.cell + m.across > 2.55) & (m.cell + m.across < 3.18))[..., None], (92, 90, 74), colour)
    return colour, cut(m)


def paint_anal(m):
    """Reddish orange, with one strong spine in front."""
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(206, 160, 80), (232, 146, 68), (238, 130, 62), (206, 104, 54)])
    colour *= (1 + 0.08 * (noise(m.position * 20, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (186, 90, 40), THIN, 0.42, branch=0.6, first=3)
    colour = np.where(((m.cell + m.across > 1.5) & (m.cell + m.across < 2.3))[..., None], (206, 128, 78), colour)
    return colour, cut(m)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(204, 164, 96), (218, 152, 82), (220, 132, 70), (196, 106, 58)])
    colour *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (174, 92, 46), THIN, 0.42, branch=0.6, first=1)
    colour = np.where(((m.ray < 0.22) & (m.cell == 0) & (m.across < 0.5))[..., None], (232, 176, 118), colour)
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return 0.74 * colour, cut(m, 0.02)


def paint_caudal(m):
    """The upper lobe dusky grey-olive, the lower one reddish orange, one flowing into the other."""
    upper = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(196, 156, 76), (148, 128, 78), (118, 110, 78), (98, 94, 72)])
    lower = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(204, 156, 72), (222, 142, 66), (234, 124, 58), (206, 96, 50)])
    colour = mix(lower, upper, step(0.30, 0.64, m.position))
    colour *= (1 + 0.08 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.24 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    colour *= (1 - 0.14 * step(0.90, 0.99, np.abs(m.position * 2 - 1)))[..., None]
    return colour, cut(m, 0.02)


def paint_pectoral(m):
    """Brassy grey, warming to orange towards the leading edge."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(190, 158, 92), (178, 146, 86), (164, 130, 80), (142, 112, 74)])
    colour = mix(colour, (222, 134, 66), 0.45 * step(0.25, 0.8, m.position))
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.14 * step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (92, 88, 74), THIN, 0.42, branch=2, first=1)
    colour = np.where(((m.ray < 0.24) & (m.cell + m.across < 0.45))[..., None], (120, 112, 88), colour)
    return colour, cut(m, 0.015)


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
    for name, plain in (("mouth", (164, 100, 90)), ("gills", (112, 92, 72))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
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
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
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

    # Hovering with the head a little down, as over the ground it searches: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 40)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.0, 50), ("tail", 3.4, 100), ("caudal_fin", 4.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 14 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (7.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    fold_dorsal(idle, 0.90)
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (6.0 + 1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.7 lengths a second: seven tail beats in six seconds, a calm wave of the rear half, all fins half spread.
    swim = animkit.Clip(0.86, 14)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 5.2, 50), ("tail", 9.5, 105), ("caudal_fin", 12.5, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (4 + 5 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    fold_dorsal(swim, 0.70)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.22, 10)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.5, 50), ("tail", 15.5, 105), ("caudal_fin", 18.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 25, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (19, sign * 12, sign * 10))
    fold_dorsal(dart, 0.32)
    dart.hold("anal_fin", "position", (0, 0.10, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 26)
    ground = (OUTLINE.columns["w"].max() - (1.0 - LOWEST)) * UNIT - FLOAT

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 0.48 * max(0.0, -curl(phase)), 0))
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
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 2, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
