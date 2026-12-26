"""Tinfoil barb (Barbonymus schwanenfeldii): model, texture and animations.

    python tools/species/tinfoil_barb.py            writes the three asset files
    python tools/species/tinfoil_barb.py --layout   writes a texture that shows the layout instead

A fish of 28 cm total length at real size: 16 units to the block, so 4.48 units from the snout to the tips of
the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above
the line from the snout to the middle of the tail, `x` to the right. Only `finish` turns that into units.
Proportions are measured from photographs of fish exactly from the side: the gill cover ends at 20 %, the body is a
third of the total length deep, which is 45 % of the length without the tail fin, and deepest at the dorsal fin, which
begins at 38.5 % right above the pelvic fins. The scales end at 73 % and the tail is forked to 81 %. The back climbs
steeply from the small pointed head, a little hollow at the nape, and falls straight from the dorsal fin, which makes the
body a lozenge. The marks of the species are the black blotch in the tip of the red dorsal fin and the dark band along
each edge of the red tail, with a thin line of red left outside it.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "tinfoil_barb"
WIDTH, HEIGHT = 512, 256
UNIT = 4.48 / 100   # units of the game to one percent of the length
DENSITY = 4.4       # texels to one percent: a texel is a good half millimetre of fish
EYE_DENSITY = 7.0
FAR_TOLERANCE = 0.0135

# Outline of head and trunk: height of back and belly, half width. A compressed fish, broadest behind the gill cover.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, -0.7, -3.7, 1.2),
    (1.2, 0.8, -4.7, 2.0),
    (4.0, 3.1, -6.2, 3.2),
    (8.0, 5.4, -7.9, 4.3),
    (13.0, 7.8, -9.8, 5.1),
    (19.0, 11.6, -12.1, 5.7),
    (25.5, 15.1, -14.1, 6.0),
    (32.0, 17.3, -15.2, 6.0),
    (38.5, 18.1, -15.3, 5.8),
    (46.0, 15.1, -14.7, 5.3),
    (54.0, 11.4, -12.5, 4.5),
    (59.5, 8.8, -9.2, 3.6),
    (65.0, 6.6, -6.2, 2.7),
    (69.0, 5.4, -5.1, 2.1),
    (71.5, 5.1, -4.9, 1.8),
    (75.0, 5.4, -5.2, 1.3),
])
LOWEST = -15.3                    # the belly, which floats at 0.2 units
MOUTH_CORNER = 4.0
JOINTS = (54.0, 65.0, 71.5)       # body | rear | tail | caudal fin; the dorsal fin stands on the body
AXIS = 0.1                        # height of the middle of the tail
ROOT_Y = 1.0
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. A high narrow oval with a keeled back and a
# belly that narrows: seven facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.27, 0.036), (0.58, 0.140), (0.84, 0.315), (1.00, 0.59), (0.90, 0.795), (0.54, 0.940)]
REAR_SHAPE = [(0.31, 0.038), (0.63, 0.145), (0.86, 0.310), (1.00, 0.55), (0.89, 0.765), (0.53, 0.925)]
TAIL_SHAPE = [(0.44, 0.05), (0.77, 0.17), (0.95, 0.33), (1.00, 0.50), (0.94, 0.68), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.16, 0.30, 0.32, 0.22, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: low on the snout and sloping down towards the eye. The mouth is small."""
    return -2.7 - d * 1.6 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, d), (0.88 * w, b + 0.42 * (m - b), d), (0.54 * w, b + 0.10 * (m - b), d), (0, b, d)]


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
    ring[:, 2] += np.interp(d, [0.0, 2.4], [1.0, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.45, 0.02), (0.78, 0.09), (0.96, 0.24), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([12.6, 12.6, 12.6, 12.6, 12.4, 12.0, 11.0, 10.0], [(0.38, 0.025), (0.72, 0.105), (0.94, 0.245), (1.0, 0.69), (0.88, 0.84), (0.54, 0.95)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the big eye can sit on it.
    eye = section([8.0, 8.0, 8.0, 8.0, 8.0, 7.8, 7.2, 6.6], [(0.42, 0.022), (0.76, 0.090), (0.96, 0.220), (1.0, 0.70), (0.88, 0.85), (0.54, 0.96)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (8.0 - MOUTH_CORNER) / (cheek[k][2] - MOUTH_CORNER)
    gill = section([15.0, 15.4, 16.6, 18.6, 20.4, 20.0, 17.0, 13.8], [(0.33, 0.030), (0.65, 0.125), (0.88, 0.275), (1.0, 0.58), (0.92, 0.77), (0.57, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.12, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.97
    fork[:, 2] += (0.9, 1.6, 2.5, 3.2, 3.3, 2.9, 1.8, 0.9)
    return [
        snout(0.0, [(0.50, 0.10), (0.85, 0.32), (1.00, 0.66)]),
        snout(1.2, [(0.47, 0.06), (0.82, 0.22), (0.98, 0.52)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([25.5, 25.5, 25.5, 25.8, 26.4, 26.2, 25.0, 23.6], BODY_SHAPE),
        section(32.0, BODY_SHAPE),
        section(38.5, BODY_SHAPE),
        section(46.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(59.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 11, 13, 14
EYE = dict(d=8.0, y=-0.35, radius=2.8)
SOCKET = 1.18    # the raised rim of the socket reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (358, 2), "eye": (370, 184), "jaw": (426, 184), "mouth": (460, 184), "gills": (470, 184), "lip": (480, 184),
          "barbel": (456, 200), "dorsal": (2, 168), "anal": (110, 180), "pectoral": (186, 180), "pelvic": (272, 180)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 38.6, 53.4
ANAL_START, ANAL_END = 54.6, 64.6
DORSAL_SLOPE = np.arctan2(top(DORSAL_START) - top(DORSAL_END), DORSAL_END - DORSAL_START)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # High and pointed: the front edge bends back into the tip, the rear edge is hollow and ends in a small point.
    dorsal = [(38.6, 42.6, 21.2), (39.3, 48.0, 24.9), (40.1, 53.6, 27.4), (41.2, 57.6, 28.1), (42.6, 55.8, 24.6), (44.2, 54.4, 21.3), (46.0, 53.6, 18.3),
              (48.2, 53.9, 15.4), (50.7, 55.4, 12.9), (53.4, 58.0, 10.9)]
    dorsal = [((b, float(top(b))), (d, y)) for b, d, y in dorsal]
    # The anal fin repeats it below, smaller.
    anal = [(54.6, 59.4, -16.0), (55.3, 63.0, -18.5), (56.3, 66.4, -19.6), (57.7, 66.0, -16.8), (59.4, 65.8, -13.9), (61.7, 66.8, -10.8), (64.6, 69.2, -8.0)]
    anal = [((b, float(bot(b))), (d, y)) for b, d, y in anal]

    # Tail fin: large and deeply forked into two broad, pointed lobes.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    stops = [0, 0.1, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0]
    far = np.interp(share, stops, [81.0, 81.4, 84.8, 89.6, 94.4, 97.8, 100.0, 99.2]) - 0.6 * (spread < 0) * share
    wide = np.interp(share, stops, [0, 1.0, 3.8, 7.2, 11.0, 14.2, 16.4, 16.8]) + 0.9 * (spread < 0) * share
    caudal = [((71.9 + 1.4 * (1 - s), AXIS + 4.4 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [4.4, 6.0, 8.4, 11.2, 13.8, 15.2, 15.2, 13.6])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -10, 3]))
        base = np.array([0.3 * t, 1.0 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.75, 1], [6.4, 8.2, 10.8, 13.8, 15.4, 12.2])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-36, -10, 9]))
        base = np.array([0.0, 1.3 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 3, 6, 9], pad=0.35, embed=1.4),
        "anal": Fin(anal, [0, 2, 4, 6], pad=0.35, embed=1.4),
        "caudal": Fin(caudal, [0, 2, 7, 13, 18, 20], pad=0.25, embed=1.2),
        "pectoral": Fin(pectoral, [0, 4, 8, 12], pad=0.35, embed=1.2),
        "pelvic": Fin(pelvic, [0, 4, 9], pad=0.35, embed=1.2),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.6, -8.4, 20.8])
PECTORAL_ALONG = unit([0.40, -0.20, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, -0.2]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.2, -14.2, 37.0])
PELVIC_ALONG = unit([0.30, -0.40, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))

# Barbels of the right side, from root to tip as points (x, y, d), and their width there: a tiny one on the snout and
# one a little longer at the corner of the mouth. Broader than real, or they would vanish.
BARBELS = [([(1.5, -2.2, 1.5), (2.4, -4.2, 0.8)], (0.44, 0.28)),
           ([(2.9, -4.2, 4.0), (4.1, -6.2, 4.3), (4.6, -8.0, 5.4)], (0.60, 0.46, 0.28))]


def add_barbels(model):
    """Each barbel is one flat strip, turned halfway between side and front: both see it, and best from between them."""
    across = unit([0.62, 0.0, 0.78])
    for index, (points, widths) in enumerate(BARBELS):
        points = np.array(points)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        x, y = LAYOUT["barbel"][0], LAYOUT["barbel"][1] + 7 * index + 3
        for i in range(len(points) - 1):
            quad = [(points[j] + s * widths[j] / 2 * across, (x + arc[j] * DENSITY, y + 2 * s), (arc[j] / arc[-1], s)) for j, s in ((i, -1), (i + 1, -1), (i + 1, 1), (i, 1))]
            for name, side in (("right", 1), ("left", -1)):
                model.mesh(f"barbel_{name}").add([p * (side, 1, 1) for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0.3, -0.3), island="barbel",
                                                 attrs=[a for _, _, a in quad], mirrored=side < 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, ROOT_Y, 50))
    body = model.bone("body", "root", (0, ROOT_Y, 34))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    for side, sign in (("right", 1), ("left", -1)):
        model.bone(f"barbel_{side}", "body", np.array(BARBELS[1][0][0]) * (sign, 1, 1))
    jaw = model.bone("jaw", "body", (0, -4.3, 4.4))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), DORSAL_START))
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
        sleeve = Loft([(ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 0.9 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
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
    chin = Loft([jaw_ring(0.6, 0.94, tongue=0.06), jaw_ring(1.6), jaw_ring(4.5, 1.03) - (0, 0.12, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, mouth(np.mean([p[2] for p in points])) - 0.4, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        # the steep front of the lower lip gets far more light than its sides, so it has a darker colour of its own
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], patch("lip", len(corners)), outward=(0, 0, -1), island="lip")

    far_eye = add_eyes(body, loft)
    add_barbels(model)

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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw", "barbel_left", "barbel_right"), tolerance=FAR_TOLERANCE)
    close_far_snout(model, loft, corner)
    finish(model)
    return model, parts


def close_far_snout(model, loft, corner):
    """From afar the lips have no front, and the swept lower one would leave the snout a beak: this brings
    the middle of the chin forward and closes the front with two faces."""
    tip, mesh = loft.rings[0], model.far["body"]
    recessed = lambda p: abs(p[0]) < 1e-6 and p[1] < tip[WIDEST, 1] and abs(p[2] - tip[WIDEST, 2]) < 1e-6
    chin = None
    for face in mesh.faces:
        for i, point in enumerate(face.points):
            if recessed(point):
                chin = face.points[i] = (0.0, point[1], 0.3)
    for side in (1, -1):
        mesh.add([np.multiply(p, (side, 1, 1)) for p in (tip[0], tip[3], tip[WIDEST], chin)], [loft.flat[0][j] + corner + (1, 0) for j in (0, 3, WIDEST, WIDEST)],
                 outward=(0, 0, -1), island="skin", mirrored=True)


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
    """Eyes: a low eight-sided dome, flat in the middle, on the flat of the cheek and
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

    foot, dome = circle(SOCKET, -0.30), circle(0.84, 0.42)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, dome),) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.3)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Golden olive above, polished silver below, painted near white: a flank that faces east or west shows less than half of it.
GIRTH = [0.00, 0.06, 0.13, 0.20, 0.29, 0.42, 0.56, 0.76, 1.00]
BACK_TO_BELLY = (GIRTH, [(98, 92, 56), (116, 110, 68), (154, 148, 100), (200, 197, 158), (240, 242, 226), (250, 253, 254), (252, 254, 255), (254, 254, 252), (255, 255, 250)])
# The dusky base of the scales, the net.
NET = (GIRTH, [(56, 52, 32), (64, 60, 38), (82, 78, 52), (108, 107, 84), (138, 142, 134), (160, 168, 174), (180, 188, 194), (212, 215, 214), (246, 246, 242)])
# On the head by the corners of the rings instead of by girth: the dark crown ends where the cheek begins.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.7, 3.10, 3.60, 4.1, 5.2, 7.0],
                  [(104, 96, 60), (112, 104, 66), (132, 124, 80), (170, 162, 112), (226, 222, 188), (244, 244, 228), (252, 252, 246), (254, 254, 248), (255, 255, 250)])
LATERAL_LINE = ([20.0, 25.0, 32.0, 39.0, 46.0, 54.0, 62.0, 70.0, 76.0], [1.6, -0.2, -1.8, -2.7, -3.0, -2.6, -1.5, -0.3, 0.0])
FIRST_SCALE = 20.4                              # where the lateral line starts
COLUMNS = ((14, 8), (12, 7), (10, 5))           # scales along it and their length in texels: 36, shorter towards the tail
ROW = ([19.0, 38.0, 54.0, 65.0, 72.0], [2.15, 2.40, 2.00, 1.45, 1.30])   # distance of the rows of scales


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
        reach = 1 - 0.80 * np.abs(v / 0.8) ** 1.35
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
    for back in (3, 2, 1):
        _, _, _, other_j, other_i, _ = scales(xs - back, row)
        base[(other_j != j) | (other_i != i)] = back

    colour = ramp(t, *BACK_TO_BELLY)
    flank, high = step(0.22, 0.34, t) * step(0.92, 0.76, t), step(0.07, 0.18, t) * step(0.95, 0.80, t)
    # The silver is a mirror: a cool blue and a breath of violet lie over it in large soft patches, warm gold along the upper flank.
    colour = mix(colour, (190, 217, 252), 0.50 * flank * step(0.30, 0.70, noise(d / 10, t * 4, 8)))
    colour = mix(colour, (226, 218, 255), 0.36 * flank * step(0.45, 0.80, noise(d / 9 + 7, t * 4.5, 18)))
    colour = mix(colour, (240, 226, 158), 0.36 * step(0.10, 0.20, t) * step(0.46, 0.30, t) * (0.4 + 0.6 * noise(d / 9 + 3, t * 5, 9)))
    # Each scale is a bright plate: single ones flash or stay a shade darker, their hind half glints.
    colour *= (1 + 0.13 * (chance - 0.78) * high)[..., None]
    colour = mix(colour, (255, 255, 255), 0.62 * step(0.35, 0.80, u) * step(0.66, 0.25, v) * high * (0.45 + 0.75 * chance).clip(0, 1))
    colour = mix(colour, ramp(t, *NET), np.select([base == 1, base == 2], [0.66, 0.24], 0.0) * (1 - 0.22 * flank))
    # lateral line: one fine dash to a scale
    on_line = (np.abs(row * np.interp(d, *ROW) * DENSITY) < 0.6) & (j == 0) & (d > FIRST_SCALE + 1) & (d < 74)
    colour = mix(colour, (132, 138, 142), 0.36 * on_line * (rim > 1) * (rim < 5))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.88, 0.96, 1.0, 1.02, 1.02, 1.00, 0.97, 0.98, 1.0])[..., None]
    colour *= (1 + 0.04 * (noise(d / 6, t * 7, 1) - 0.5))[..., None]
    colour = mix(colour, (190, 112, 70), 0.78 * step(FIRST_CAUDAL - 0.45, FIRST_CAUDAL + 0.35, ring))   # the last scales take on the red of the tail
    colour *= (1 - 0.26 * step(FIRST_CAUDAL - 0.05, FIRST_CAUDAL + 0.15, ring))[..., None]     # and face backwards, where the game lights them more
    # a dark line where the fins stand on the body
    colour *= (1 - 0.20 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.06 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # the shade behind the gill cover
    colour *= (1 - 0.36 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: a golden olive crown, a silver cheek and a polished gill cover with a yellow gleam.
    Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) / 1.9, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), *HEAD_TO_THROAT)
    head = mix(head, (158, 148, 104), 0.60 * step(5.5, 1.5, d) * (y > mouth(d) + 0.8) * step(4.0, 3.0, k))     # the snout before the eyes
    head *= (1 + 0.06 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights, places = [-9.0, -7.8, -5.6, -2.4, 1.0, 4.4], [9.6, 11.6, 13.0, 13.6, 13.4, 12.6]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = (d > np.interp(y, heights, places)) & (y < 6.4)
    fade = step(6.0, 4.0, y)
    head = mix(head, (255, 255, 246), 0.50 * fade * behind * sides * step(0.2, 0.5, crease) * step(1.8, 0.8, crease))
    head *= (1 - 0.15 * ~behind * (d > 9) * (y < 4.0) * sides * step(0.9, 0.2, crease))[..., None]
    glow = step(4.6, 1.0, np.hypot(d - 16.4, (y - 1.6) * 0.75))
    head = mix(head, (238, 220, 138), 0.44 * glow * behind)
    sheen = np.round(step(0.45, 0.75, noise(block(d) / 1.7, block(y) / 1.7, 4)) * 3) / 3
    head = mix(head, (186, 210, 232), 0.34 * step(2.0, -1.0, y) * behind * sheen * sides)
    head = mix(head, (124, 122, 104), 0.50 * sides * (crease < 0.17) * step(4.8, 4.0, y))
    # seam between gill cover and the bone below it
    seam, _ = paintkit.polyline_distance(d, y, [(13.0, -7.0), (15.6, -8.4), (18.2, -8.3)])
    head = mix(head, (158, 156, 138), 0.45 * (seam < 0.15) * sides)
    # pale skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, (232, 228, 206), 0.55 * (ring > GILL_RING - 0.10) * (k > 2.6) * (k < 6.7))
    head = mix(head, (112, 108, 88), 0.50 * (np.abs(ring - GILL_RING + 0.13) < 0.026) * (k > 2.6) * (k < 6.4))

    # Pale lips round a small mouth, a fold behind them, a nostril in front of the eye.
    cleft = mouth(np.where(ring < CORNER_RING, np.interp(ring, [0, 1, 2], [0.0, 1.2, MOUTH_CORNER]), d))     # the lips are swept back, their height is not
    height = np.interp(d, [0.4, 2.6, 4.0, 4.6], [0.70, 0.75, 0.65, 0.2])
    front = (y > cleft - 0.4) & (d < 4.5)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.28)
    head = mix(head, (240, 226, 198), 0.90 * lip)
    head = mix(head, (104, 94, 66), 0.45 * fold * step(1.2, 2.0, d))
    head = mix(head, (184, 172, 130), 0.80 * step(1.1, 0.3, ring) * step(1.2, 2.6, k) * ~lip * (k < 4))     # the steep front of the snout gets the least light of all
    head = mix(head, (130, 94, 78), 0.75 * (d < 4.1) * (y > cleft - 0.7) * (y < cleft + 0.22))
    head = mix(head, (48, 44, 32), 0.85 * (np.hypot(d - 3.9, y - 1.7) < 0.42))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.7, 2.0, 3.0, 4.0], [(250, 240, 220), (244, 236, 214), (246, 242, 230), (252, 250, 242), (255, 253, 246)])
    colour = mix(colour, (150, 142, 124), 0.26 * (np.abs(k - 1.80) < 0.12) * step(1.0, 1.6, d))      # the pocket under the lower lip
    colour *= (1 + 0.04 * (noise(d * 0.7, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (246, 232, 206), 0.8 * step(2.2, 1.0, d) * step(3.6, 2.2, k))    # the lip goes round the tip of the jaw
    return mix(colour, (136, 104, 92), 0.45 * (k < 1.10))


def paint_eye(attrs):
    """A large pupil in a golden iris, dusky above and paler below, with a bright ring round the pupil and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.3, 0.35, 0.9], [(252, 244, 200), (250, 226, 136), (246, 212, 84), (190, 154, 48)])
    colour = np.where(((radius > 0.54) & (radius < 0.63))[..., None], (255, 244, 176), colour)
    colour = np.where((radius <= 0.54)[..., None], (11, 13, 19), colour)
    colour = np.where((radius > 0.93)[..., None], (70, 64, 44), colour)
    rim = ramp(b / EYE["radius"], [-1.2, -0.4, 0.4, 1.2], [(242, 240, 222), (214, 208, 178), (158, 150, 108), (112, 104, 68)])
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.56), np.abs(b - 0.56)) < 0.29)[..., None], (248, 250, 250), colour)


def paint_barbel(attrs):
    return ramp(attrs[..., 0], [0.0, 0.5, 1.0], [(204, 188, 142), (184, 162, 112), (166, 138, 92)])


THIN = 0.12   # half the thickness of a drawn ray
BLACK = (24, 20, 24)


def cut(m, dip=0.02):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)))


def rayed(m, colour, dark, seed, branch=0.55, strength=0.36):
    """Soft rays over a membrane, each split in two beyond `branch` of its length."""
    colour = colour * (1 + 0.07 * (noise(m.position * 34, m.along * 5, seed) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch)
    return mix(colour, dark, strength * ((m.ray < THIN) + 0.7 * (twig & (m.ray >= THIN))) * step(0.02, 0.15, m.along))


def red(m):
    """Orange at the base, clear orange-red further out."""
    return ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(252, 186, 124), (255, 138, 78), (255, 98, 54), (255, 88, 50)])


def paint_dorsal(m, place, rays):
    """Red, with a dusky front edge that widens into the black blotch of the tip."""
    p, q = place[..., 0], place[..., 1]
    colour = rayed(m, red(m), (150, 44, 30), 7)
    rays = np.asarray(rays, float)
    ahead, _ = paintkit.polyline_distance(p, q, [rays[0][0], *(ray[1] for ray in rays[:4])])
    # The blotch follows the rays in teeth and leaves the lower hind half of the fin red.
    teeth = 0.9 * (np.abs(m.across - 0.5) * 2 - 0.5)
    band = np.interp(q, [18.0, 20.5, 23.0, 25.5], [0.6, 1.5, 3.8, 8.0]) + teeth
    colour = mix(colour, (112, 44, 38), 0.60 * (ahead < band + 0.9))
    return np.where((ahead < band)[..., None], mix(np.broadcast_to(np.array(BLACK, float), colour.shape), (70, 56, 58), 0.6 * (m.ray < THIN)), colour), cut(m)


def paint_anal(m, place, rays):
    colour = rayed(m, red(m), (164, 44, 34), 11)
    return mix(colour, (255, 214, 190), 0.55 * (m.cell + m.across < 0.35)), cut(m)


def paint_pelvic(m, place, rays):
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    colour = 0.84 * rayed(m, red(m), (164, 44, 34), 12)
    return mix(colour, (226, 170, 146), 0.55 * (m.cell + m.across < 0.35)), cut(m)


def paint_caudal(m, place, rays):
    """Two mirrored halves: along the edge of each lobe a thin line of pale red, inside it the dark band, then clear orange-red."""
    p, q = place[..., 0], place[..., 1]
    rays = np.asarray(rays, float)
    colour = rayed(m, red(m), (160, 48, 30), 13, 0.5)
    colour = mix(colour, (222, 168, 112), 0.45 * step(0.22, 0.0, m.along))      # still scaly at the root
    ahead = np.minimum(*(paintkit.segment_distance(p, q, *ray)[0] for ray in (rays[0], rays[-1])))
    lobe = np.abs(m.position * 2 - 1)
    width = np.interp(m.along, [0.0, 0.06, 0.25, 0.7, 1.0], [-0.8, 0.5, 1.5, 1.8, 1.5])
    colour = mix(colour, (124, 44, 36), 0.55 * (ahead < 0.8 + width + 0.5))
    colour = np.where((ahead < 0.8 + width)[..., None], BLACK, colour)
    colour = np.where(((ahead < 0.8) & (m.along < 0.95))[..., None], (255, 142, 104), colour)
    return np.where(((lobe > 0.86) & (m.along > 0.95))[..., None], BLACK, colour), cut(m, 0.02 * (lobe < 0.8))


def paint_pectoral(m, place, rays):
    """Clear, with a yellowish tinge, fine rays and a dusky front edge."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(196, 178, 126), (190, 178, 140), (190, 180, 150), (184, 174, 150)])
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.12 * step(0.08, 0.0, m.along))[..., None]
    colour = mix(colour, (134, 122, 88), 0.36 * (m.ray < THIN))
    colour = np.where(((m.ray < 0.24) & (m.cell + m.across < 0.45))[..., None], (122, 110, 82), colour)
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
    for name, plain in (("mouth", (182, 132, 122)), ("gills", (116, 104, 88)), ("lip", (178, 170, 152))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.66 + 0.32 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        rays = parts[name].rays
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], rays), attrs, rays)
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

    # Hovering: a restless fish that sculls with its pectoral fins and sways its tail, breathing visibly.
    idle = animkit.Clip(2.4, 40)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 2.2, 50), ("tail", 3.8, 100), ("caudal_fin", 5.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 15 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.022 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.4 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at two tail beats a second, the dorsal fin half lowered.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 5.5, 50), ("tail", 10.0, 105), ("caudal_fin", 14.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (6 + 4 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    fold_dorsal(swim, 0.88)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 50), ("tail", 15.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (18, sign * 10, sign * 10))
    fold_dorsal(dart, 0.34)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)
    ground = (OUTLINE.columns["w"].max() - (ROOT_Y - LOWEST)) * UNIT - 0.2

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 0.22 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -16), ("tail", -18), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
    fold_dorsal(flop, 0.60)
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
