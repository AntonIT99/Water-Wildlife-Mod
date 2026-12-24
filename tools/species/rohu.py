"""Rohu (Labeo rohita): model, texture and animations.

    python tools/species/rohu.py            writes the three asset files
    python tools/species/rohu.py --layout   writes a texture that shows the layout instead

A river fish of 60 cm total length at real size: 16 units to the block, so 9.6 units from the snout to
the tips of the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above
the line from the snout to the middle of the tail, `x` to the right. Only `finish` turns that into units.
Proportions are measured from photographs of a grown fish and of a living young one exactly from the side:
the gill cover ends at 22.5 %, the body is 26 % deep and deepest at 36 %, the dorsal fin stands from 40 to
59 %, well before the pelvic fins at 44 %, the anal fin at 65 %, the scales end at 82 % and the tail is forked
to 90 %. Back and belly are arched alike. The blunt snout hangs over a small mouth with thick, fringed lips.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "rohu"
WIDTH, HEIGHT = 512, 256
UNIT = 9.6 / 100   # units of the game to one percent of the length
DENSITY = 4.6       # texels to one percent: a texel is about 1.3 millimetres of fish
EYE_DENSITY = 9.0

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.0, -1.9, 2.0),
    (1.5, 2.3, -3.0, 2.9),
    (4.2, 3.5, -4.7, 4.3),
    (8.2, 5.3, -6.5, 5.5),
    (13.0, 7.5, -8.1, 6.4),
    (18.0, 9.5, -9.7, 7.0),
    (23.0, 10.9, -11.3, 7.4),
    (29.0, 12.0, -12.7, 7.8),
    (36.0, 12.6, -13.4, 7.9),
    (43.0, 12.3, -13.2, 7.7),
    (51.0, 10.8, -11.9, 6.8),
    (60.0, 8.4, -9.2, 5.4),
    (66.0, 6.9, -7.2, 4.4),
    (72.0, 5.7, -5.6, 3.4),
    (77.0, 5.2, -4.9, 2.7),
    (82.0, 5.1, -4.8, 2.1),
    (86.5, 5.4, -5.1, 1.5),
])
LOWEST = -13.4                    # the belly, which floats at 0.2 units
MOUTH_CORNER = 3.7
EYE_RING, CHEEK_END = 8.2, 14.0   # lengths of the rings through the eye and behind the cheek
JOINTS = (60.0, 72.0, 82.0)       # body | rear | tail | caudal fin; the dorsal fin stands wholly on the body
AXIS = 0.15                       # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the trunk its volume under the game's one normal per face: a tall oval, fuller
# below than above, so that most of the flank catches some light and the silver does not turn grey.
BODY_SHAPE = [(0.37, 0.030), (0.69, 0.125), (0.885, 0.280), (1.00, 0.56), (0.945, 0.765), (0.61, 0.938)]
REAR_SHAPE = [(0.38, 0.036), (0.69, 0.135), (0.87, 0.285), (1.00, 0.55), (0.93, 0.750), (0.60, 0.928)]
TAIL_SHAPE = [(0.46, 0.05), (0.78, 0.17), (0.95, 0.33), (1.00, 0.50), (0.94, 0.68), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.22, 0.42, 0.44, 0.30, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: under the blunt snout, slanting down to its corner."""
    return -1.55 - d * 1.45 / MOUTH_CORNER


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
    ring[:, 2] += np.interp(d, [0.0, 2.8], [1.5, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.48, 0.020), (0.82, 0.085), (0.975, 0.215), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([14.0, 14.0, 14.0, 13.9, 13.6, 13.2, 11.8, 10.4], [(0.44, 0.022), (0.78, 0.085), (0.96, 0.205), (1.0, 0.63), (0.90, 0.82), (0.56, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([EYE_RING] * 5 + [7.9, 7.2, 6.6], [(0.46, 0.020), (0.80, 0.078), (0.97, 0.200), (1.0, 0.64), (0.90, 0.815), (0.56, 0.95)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE_RING - MOUTH_CORNER) / (cheek[k][2] - MOUTH_CORNER)
    gill = section([17.8, 18.0, 18.9, 21.0, 22.6, 21.8, 18.6, 15.8], [(0.40, 0.026), (0.73, 0.105), (0.92, 0.25), (1.0, 0.54), (0.95, 0.735), (0.62, 0.930)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.12, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.96
    fork[:, 2] += (1.2, 2.0, 2.9, 3.6, 3.7, 3.2, 2.2, 1.2)
    # The snout stands out over the mouth: its lower edge lies further back.
    tip = snout(0.0, [(0.50, 0.07), (0.86, 0.27), (1.00, 0.62)])
    tip[:, 2] += (0.0, -0.2, -0.4, -0.5, 0.1, 0.4, 0.5, 0.5)
    return [
        tip,
        snout(1.5, [(0.48, 0.05), (0.83, 0.19), (0.985, 0.49)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([28.0, 28.0, 28.0, 28.4, 28.8, 28.5, 27.2, 25.8], BODY_SHAPE),
        section(35.5, BODY_SHAPE),
        section(43.0, BODY_SHAPE),
        section(51.0, BODY_SHAPE),
        section(JOINTS[0], REAR_SHAPE),
        section(66.0, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(77.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 11, 13, 15
EYE = dict(d=8.3, y=0.05, radius=1.50)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.25    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (408, 2), "eye": (408, 130), "jaw": (448, 130), "mouth": (490, 130), "gills": (498, 130),
          "dorsal": (284, 146), "anal": (2, 164), "pectoral": (74, 164), "pelvic": (170, 164)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 40.0, 59.0
ANAL_START, ANAL_END = 65.2, 71.6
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
    # Three unbranched rays lean on each other in front, twelve branched ones follow: a high front, a hollow edge and a long low rear.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.7, DORSAL_START + 1.5], np.linspace(DORSAL_START + 2.8, DORSAL_END, 12)])
    dorsal = lean(bases, [6.0, 11.5, 16.0, 15.6, 14.0, 12.2, 10.6, 9.3, 8.3, 7.6, 7.1, 6.8, 6.6, 6.5, 6.4], np.interp(np.arange(15), [0, 2, 14], [34, 37, 58]))
    # Anal fin: short based but long, laid back it nearly reaches the tail; its edge is hollow too.
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.5, ANAL_START + 1.1], np.linspace(ANAL_START + 1.9, ANAL_END, 5)])
    anal = lean(bases, [4.6, 9.0, 12.4, 12.3, 10.6, 9.0, 7.7, 6.8], np.interp(np.arange(8), [0, 2, 7], [40, 42, 58]), down=True)

    # Tail fin: deeply forked, with pointed lobes, the lower one slightly broader.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.84, 0.93, 1.0], [90.0, 90.5, 92.8, 95.8, 98.3, 99.7, 100.0, 98.4]) - 0.5 * (spread < 0) * share
    wide = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.84, 0.93, 1.0], [0, 1.1, 3.1, 5.7, 8.5, 10.7, 12.0, 12.7]) + 0.5 * (spread < 0) * share
    caudal = [((82.6 + 1.4 * (1 - s), AXIS + 4.2 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 15):
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [5.6, 7.8, 10.4, 13.0, 15.2, 16.0, 15.6, 14.0])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -12, 3]))
        base = np.array([0.3 * t, 1.4 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [6.6, 8.9, 11.0, 12.6, 13.0, 11.6])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-33, -8, 13]))
        base = np.array([0.0, 1.3 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 4, 7, 10, 14], pad=0.4, embed=1.4),
        "anal": Fin(anal, [0, 2, 4, 7], pad=0.4, embed=1.4),
        "caudal": Fin(caudal, [0, 2, 6, 14, 18, 20], pad=0.25, embed=1.4),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], pad=0.4, embed=1.3),
        "pelvic": Fin(pelvic, [0, 3, 6, 9], pad=0.4, embed=1.3),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.0, -7.3, 22.0])
PECTORAL_ALONG = unit([0.44, -0.30, 0.84])
# It leans in at the top, so that the side one sees does not face the ground, where the game leaves it almost black.
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.30, 1, -0.2]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.2, -12.2, 44.2])
PELVIC_ALONG = unit([0.34, -0.36, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, 0, 50))
    body = model.bone("body", "root", (0, 0, 33))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), 4.2))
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

    # Lower jaw: a small wedge of its own that begins behind the tip of the snout, which hangs over it.
    def jaw_ring(d, scale=1.0, tongue=0.5):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, d), (lip[0], lip[1] - 0.06, d), *below], d)
    chin = Loft([jaw_ring(1.3, 0.80, tongue=0.06), jaw_ring(2.5, 0.97), jaw_ring(4.0, 1.03) - (0, 0.09, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(mouth(np.mean([p[2] for p in points]))) - 0.3, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 6, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0105)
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

# Slate blue and brown above, bright silver on the flanks, white below, painted bright: a flank that faces east
# or west shows less than half of it.
GIRTH = [0.00, 0.07, 0.14, 0.21, 0.30, 0.42, 0.56, 0.76, 1.00]
BACK_TO_BELLY = (GIRTH, [(74, 76, 84), (86, 90, 100), (112, 118, 130), (150, 164, 186), (192, 210, 234), (216, 230, 246), (242, 245, 244), (255, 251, 240), (255, 250, 238)])
# The dark edge of the scales, the net.
NET = (GIRTH, [(32, 31, 36), (34, 34, 40), (40, 41, 48), (50, 53, 62), (68, 72, 84), (98, 104, 118), (150, 156, 166), (212, 214, 216), (244, 242, 238)])
# On the head by the corners of the rings instead of by girth: the dark crown ends where the cheek begins.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.65, 3.05, 3.50, 4.1, 5.2, 7.0],
                  [(66, 62, 60), (70, 67, 66), (84, 82, 82), (112, 110, 108), (188, 178, 170), (230, 220, 210), (246, 238, 228), (255, 249, 236), (255, 251, 240)])
RED = (190, 104, 72)                            # the mark on every scale
LATERAL_LINE = ([22.0, 25.0, 30.0, 36.0, 44.0, 52.0, 60.0, 70.0, 82.0], [2.4, 1.7, 1.0, 0.7, 0.6, 0.6, 0.5, 0.3, 0.2])
FIRST_SCALE = 22.6                              # where the lateral line starts
COLUMNS = ((28, 7), (6, 7), (7, 6))             # scales along it and their length in texels: 41, shorter towards the tail
ROW = ([22.0, 43.0, 60.0, 72.0, 82.0], [2.30, 2.35, 1.95, 1.55, 1.45])   # distance of the rows of scales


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
        reach = 1 - 0.86 * np.abs(v / 0.8) ** 1.5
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
    for back in (4, 3, 2, 1):
        _, _, _, other_j, other_i, _ = scales(xs - back, row)
        base[(other_j != j) | (other_i != i)] = back

    colour = ramp(t, *BACK_TO_BELLY)
    # a blue sheen and a warm brown one, both in large soft patches
    colour = mix(colour, (142, 176, 224), 0.34 * step(0.12, 0.26, t) * step(0.66, 0.44, t) * (0.25 + 0.75 * noise(d / 13, t * 4, 8)))
    colour = mix(colour, (170, 128, 88), 0.40 * step(0.36, 0.10, t) * (0.25 + 0.75 * noise(d / 11 + 3, t * 5, 9)))
    colour *= (1 + 0.06 * (chance - 0.5) * step(1.0, 0.8, t))[..., None]
    # The mark of the species: a reddish crescent in the middle of every scale, strongest on the upper flank.
    where = step(0.02, 0.12, t) * step(0.64, 0.36, t) * step(FIRST_CAUDAL + 0.2, FIRST_CAUDAL - 1.5, ring)
    crescent = np.select([(base == 2) & (v < 0.44), (base == 3) & (v < 0.40), (base == 4) & (v < 0.24)], [0.46, 0.56, 0.30], 0.0)
    colour = mix(colour, RED, crescent * where * (0.35 + 0.80 * chance) * (0.75 + 0.45 * noise(d / 9 + 5, t * 5, 15)))
    # Each scale is plain and bright towards its end and has a dark edge. The net fades on the belly.
    colour = mix(colour, (255, 252, 242), 0.30 * (rim < 2.2) * (v < 0.42) * step(0.10, 0.28, t) * step(0.95, 0.75, t))
    colour = mix(colour, ramp(t, *NET), np.select([base == 1, (base == 2) & (v > 0.36)], [0.72, 0.30], 0.0))
    # lateral line: one dark dash to a scale
    on_line = (np.abs(row * np.interp(d, *ROW) * DENSITY) < 0.6) & (j == 0) & (d > FIRST_SCALE + 1) & (d < 81)
    colour = mix(colour, (84, 88, 100), 0.40 * on_line * (rim > 0.9) * (rim < 4))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.88, 0.96, 1.0, 1.03, 1.02, 1.00, 0.97, 0.98, 1.0])[..., None]
    colour *= (1 + 0.04 * (noise(d / 6, t * 7, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.06 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    colour = mix(colour, (132, 116, 120), 0.62 * step(FIRST_CAUDAL - 0.3, FIRST_CAUDAL + 0.6, ring))   # the last scales are dusky like the fin
    # the dark band of skin behind the gill cover
    colour *= (1 - 0.40 * step(GILL_RING + 1.26, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.4))[..., None]
    # rosy skin at the root of the pectoral fin
    colour = mix(colour, (246, 184, 158), 0.55 * step(1.2, 0.6, np.hypot((d - 23.0) / 1.7, (y + 7.3) / 1.7)) * (k > 4))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: a dark brown crown and snout, a silvery cheek and a gill cover with a blue sheen.
    Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) / 1.9, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), *HEAD_TO_THROAT)
    head = mix(head, (120, 98, 84), 0.70 * step(6.4, 2.4, d) * (y > mouth(d) - 0.3) * step(3.95, 3.1, k))     # the snout before the eyes
    head *= (1 + 0.07 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights, places = [-7.6, -6.4, -4.0, -0.6, 2.4, 5.0], [10.6, 12.6, 14.0, 14.4, 14.1, 13.4]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = (d > np.interp(y, heights, places)) & (y < 6.4)
    cheek = ~behind & (d > 5.5) & (y < 3.0)
    head *= (1 + cheek * sides * (0.06 * step(3.2, 0.8, np.hypot(d - 10.8, (y + 3.6) * 1.1)) - 0.14 * step(1.0, 0.2, crease)))[..., None]
    fade = step(5.8, 4.0, y)
    head = mix(head, (255, 253, 246), 0.40 * fade * behind * sides * step(0.2, 0.5, crease) * step(2.0, 0.8, crease))
    # blue above and a faint rose below on the gill cover
    head = mix(head, (138, 162, 206), 0.52 * step(4.4, 1.0, np.hypot((d - 17.6) * 0.9, y - 2.4)) * behind * sides)
    head = mix(head, (240, 206, 190), 0.36 * step(3.6, 0.8, np.hypot(d - 17.6, (y + 3.6) * 0.9)) * behind * sides)
    sheen = np.round(step(0.45, 0.75, noise(block(d) / 1.7, block(y) / 1.7, 4)) * 3) / 3
    head = mix(head, (252, 250, 240), 0.26 * fade * behind * sheen * sides)
    head = mix(head, (96, 92, 92), 0.42 * sides * (crease < 0.18) * step(5.0, 4.2, y))
    # seam between gill cover and the bone below it
    seam, _ = paintkit.polyline_distance(d, y, [(13.4, -5.9), (16.4, -7.1), (19.6, -7.0)])
    head = mix(head, (150, 146, 144), 0.45 * (seam < 0.15) * sides)
    # pale skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, (150, 142, 138), 0.55 * (ring > GILL_RING - 0.09) * (k > 2.6) * (k < 6.7))
    head = mix(head, (84, 82, 86), 0.50 * (np.abs(ring - GILL_RING + 0.12) < 0.022) * (k > 2.6) * (k < 6.4))

    # The upper lip lies under the overhanging snout, thick, rosy and fringed; a fold parts it from the snout.
    cleft = mouth(np.where(ring < CORNER_RING, np.interp(ring, [0, 1, 2], [0.0, 1.5, MOUTH_CORNER]), d))     # the lips are swept back, their height is not
    height = np.interp(d, [0.0, 1.6, 3.2, 4.2], [0.50, 0.75, 0.80, 0.25])
    front = (y > cleft - 0.4) & (d < 4.2)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.32)
    head = mix(head, (96, 80, 72), 0.70 * step(1.0, 0.1, ring) * ~lip * (k < 4))      # the steep, dark front of the snout
    head = mix(head, (222, 160, 142), 0.85 * lip)
    head = mix(head, (176, 110, 98), 0.45 * lip * (xs % 2 == 0) * (y < cleft + 0.50))  # the fringe
    head = mix(head, (64, 54, 52), 0.60 * fold)
    head = mix(head, (104, 60, 54), 0.75 * front * (d < 3.7) * (y > cleft - 0.7) * (y < cleft + 0.20))
    head = mix(head, (30, 28, 30), 0.85 * (np.hypot((d - 5.1) / 0.50, (k - 2.30) / 0.26) < 1))     # nostril
    return head


def paint_jaw(attrs):
    """A thick rosy lower lip with a fringed edge round the front, a white chin behind it."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.7, 2.0, 3.0, 4.0], [(236, 180, 162), (232, 176, 158), (244, 222, 208), (252, 246, 238), (255, 251, 244)])
    colour = mix(colour, (164, 116, 104), 0.42 * (np.abs(k - 1.85) < 0.12) * step(1.8, 2.4, d))      # fold under the lower lip
    colour *= (1 + 0.04 * (noise(d * 0.7, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (228, 168, 150), 0.9 * step(3.6, 2.7, d) * step(3.8, 2.4, k))    # the lip goes round the tip of the jaw
    return mix(colour, (120, 70, 64), 0.45 * (k < 1.10))


def paint_eye(attrs):
    """A copper-red iris, darker above, with a thin golden ring round the pupil and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.3, 0.35, 0.9], [(236, 122, 78), (214, 88, 56), (168, 62, 44), (110, 48, 40)])
    colour = np.where((radius < 0.60)[..., None], (240, 176, 106), colour)
    colour = np.where((radius < 0.50)[..., None], (12, 11, 16), colour)
    rim = ramp(b, [-1.3, -0.4, 0.4, 1.2], [(222, 222, 220), (186, 184, 182), (118, 114, 114), (78, 74, 74)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    colour = np.where(((radius > 0.92) & (radius <= 1.05))[..., None], (52, 40, 42), colour)
    return np.where((np.maximum(np.abs(a + 0.23), np.abs(b - 0.23)) < 0.13)[..., None], (250, 250, 246), colour)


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
    """Slate grey with a rosy tinge, dusky along the front and the edge."""
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(148, 138, 142), (138, 126, 132), (122, 104, 110), (92, 76, 82)])
    colour = mix(colour, (190, 126, 116), 0.34 * step(0.25, 0.9, m.position) * step(0.1, 0.5, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 5, 7) - 0.5) - 0.16 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (66, 58, 66), THIN, 0.50, branch=0.62, first=3)
    colour = np.where(((m.ray < 0.20) & (m.cell + m.across < 2.4))[..., None], (84, 76, 82), colour)
    return colour, cut(m)


def paint_anal(m):
    """Red, paler at the base, dusky at the edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 0.92, 1.0], [(244, 212, 196), (238, 166, 146), (226, 122, 102), (196, 98, 86), (156, 84, 80)])
    colour *= (1 + 0.07 * (noise(m.position * 20, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (168, 70, 58), THIN, 0.42, branch=0.6, first=3)
    colour = np.where(((m.ray < 0.18) & (m.cell + m.across < 2.4))[..., None], (246, 164, 140), colour)
    return colour, cut(m)


def paint_pelvic(m):
    """Orange-red, the brightest of the fins."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(240, 204, 180), (230, 158, 122), (218, 120, 86), (194, 92, 70)])
    colour *= (1 + 0.07 * (noise(m.position * 24, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (178, 74, 50), THIN, 0.40, branch=0.6, first=1)
    colour = np.where(((m.ray < 0.22) & (m.cell == 0) & (m.across < 0.5))[..., None], (250, 176, 140), colour)
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return 0.80 * colour, cut(m, 0.02)


def paint_caudal(m):
    """Slate grey at the root, rosy red along the edges and in the lower lobe."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 0.86, 1.0], [(162, 148, 150), (156, 136, 138), (152, 118, 118), (150, 98, 96), (112, 74, 76)])
    colour = mix(colour, (222, 112, 88), 0.46 * step(0.55, 0.12, m.position) * step(0.05, 0.5, m.along))    # the first ray is the lowest
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.26 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    colour *= (1 - 0.20 * step(0.88, 0.98, np.abs(m.position * 2 - 1)))[..., None]
    return colour, cut(m, 0.02)


def paint_pectoral(m):
    """Orange, rosy at the root, dusky along the front edge. It faces upwards and gets full light."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(218, 172, 150), (212, 142, 114), (204, 116, 86), (180, 90, 70)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.12 * step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (150, 72, 52), THIN, 0.42, branch=2, first=1)
    colour = np.where(((m.ray < 0.24) & (m.cell + m.across < 0.45))[..., None], (132, 78, 66), colour)
    return colour, cut(m, 0.015)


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
    for name, plain in (("mouth", (186, 118, 112)), ("gills", (112, 104, 100))):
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
    turned back by the difference and its base stays on the back."""
    turn = np.degrees(DORSAL_SLOPE - np.arctan(height * np.tan(DORSAL_SLOPE)))
    clip.hold("dorsal_fin_1", "scale", (1, height, 1)).hold("dorsal_fin_1", "rotation", (-turn, 0, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 40)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.0, 50), ("tail", 3.4, 100), ("caudal_fin", 4.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-9 + 14 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (6.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    fold_dorsal(idle, 0.88)
    idle.track("root", "position", lambda phase: (0, 0.055 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising with steady beats, not quite two a second.
    swim = animkit.Clip(0.6, 16)
    animkit.yaw_wave(swim, [("body", -2.2, 0), ("rear", 7.5, 50), ("tail", 11.0, 105), ("caudal_fin", 14.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (5 + 4 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    fold_dorsal(swim, 0.70)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.18, 8)
    animkit.yaw_wave(dart, [("body", -2.8, 0), ("rear", 8.0, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 12, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 12, sign * 10))
    fold_dorsal(dart, 0.30)
    dart.hold("anal_fin", "position", (0, 0.12, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)
    ground = (OUTLINE.columns["w"].max() - (0 - LOWEST)) * UNIT - 0.2

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 0.57 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -15), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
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
