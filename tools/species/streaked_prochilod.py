"""Streaked prochilod or sabalo (Prochilodus lineatus): model, texture and animations.

    python tools/species/streaked_prochilod.py            writes the three asset files
    python tools/species/streaked_prochilod.py --layout   writes a texture that shows the layout instead

A river fish of 45 cm total length at real size: 16 units to the block, so 7.2 units from the snout to
the tips of the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above
the line from the snout to the middle of the tail, `x` to the right. Only `finish` turns that into units.
Proportions are measured from photographs from the side, a half-grown fish on sand beside a scale and a large living
one in clear water: the gill cover ends at 21 %, the body is 28 % deep and deepest where the dorsal fin begins, that
fin stands from 37.5 to 51 %, the pelvic fins at 42 %, the anal fin from 66 to 74 % with the small adipose fin above its
end, the scales end at 82.5 % and the tail is forked to 89 %. The head is small and pointed like a wedge, the nape
rises steeply behind it, and the mouth is a round, fleshy sucker right at the front.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "streaked_prochilod"
WIDTH, HEIGHT = 512, 256
UNIT = 7.2 / 100   # units of the game to one percent of the length
DENSITY = 4.5       # texels to one percent: a texel is about one millimetre of fish
EYE_DENSITY = 8.0

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 2.9, -2.2, 2.9),
    (1.5, 4.1, -3.5, 3.6),
    (4.3, 5.6, -5.0, 4.5),
    (9.0, 8.0, -6.9, 5.4),
    (13.5, 9.9, -8.4, 6.0),
    (17.5, 11.8, -9.7, 6.4),
    (21.5, 13.2, -10.8, 6.7),
    (28.0, 14.7, -12.1, 7.1),
    (36.0, 15.3, -12.9, 7.2),
    (43.5, 14.3, -13.0, 7.0),
    (51.0, 12.2, -12.3, 6.3),
    (59.0, 9.7, -10.7, 5.3),
    (66.0, 7.6, -8.7, 4.3),
    (74.0, 5.6, -5.4, 3.0),
    (78.0, 5.1, -4.9, 2.5),
    (82.5, 5.0, -4.9, 2.0),
    (87.0, 5.4, -5.3, 1.5),
])
LOWEST = -13.0                    # the belly, which floats at 0.2 units
MOUTH_CORNER = 4.3
EYE_RING, CHEEK_END = 9.0, 13.5   # lengths of the rings through the eye and behind the cheek
JOINTS = (59.0, 74.0, 82.5)       # body | rear | tail | caudal fin; the dorsal fin stands wholly on the body
AXIS = 0.05                       # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the trunk its volume under the game's one normal per face: a tall, stout oval, a
# little narrower at the back, whose belly is rounded in front and an edge behind the pelvic fins.
BODY_SHAPE = [(0.35, 0.028), (0.67, 0.120), (0.885, 0.285), (1.00, 0.565), (0.935, 0.775), (0.60, 0.940)]
REAR_SHAPE = [(0.37, 0.036), (0.69, 0.140), (0.88, 0.295), (1.00, 0.550), (0.90, 0.755), (0.52, 0.930)]
TAIL_SHAPE = [(0.46, 0.05), (0.78, 0.17), (0.95, 0.33), (1.00, 0.50), (0.94, 0.68), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.24, 0.42, 0.42, 0.28, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: at the front of the head, slanting down to its corner."""
    return 0.75 - d * 1.15 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, d), (0.92 * w, b + 0.42 * (m - b), d), (0.58 * w, b + 0.10 * (m - b), d), (0, b, d)]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, d), *((fx * w, t - fy * (t - m), d) for fx, fy in sides), (w * 0.98, m, d),
                     (0.6 * w, m - 0.06, d), (0.3 * w, m - 0.09, d), (0, m - 0.09, d)])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the sucker mouth is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 3.2], [1.2, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.46, 0.030), (0.80, 0.125), (0.965, 0.29), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([13.5, 13.5, 13.5, 13.4, 13.1, 12.7, 11.4, 10.0], [(0.42, 0.028), (0.76, 0.115), (0.95, 0.270), (1.0, 0.62), (0.91, 0.81), (0.57, 0.950)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([EYE_RING] * 5 + [8.5, 7.7, 7.0], [(0.44, 0.028), (0.78, 0.110), (0.96, 0.270), (1.0, 0.63), (0.91, 0.81), (0.57, 0.95)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE_RING - MOUTH_CORNER) / (cheek[k][2] - MOUTH_CORNER)
    gill = section([15.4, 15.8, 17.2, 19.4, 21.0, 20.4, 17.6, 14.8], [(0.40, 0.030), (0.73, 0.125), (0.92, 0.29), (1.0, 0.56), (0.95, 0.75), (0.62, 0.930)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.12, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.96
    fork[:, 2] += (1.0, 1.6, 2.3, 2.8, 2.9, 2.6, 1.8, 1.0)
    # The thick upper lip stands out a little before the snout above it.
    tip = snout(0.0, [(0.46, 0.08), (0.82, 0.28), (0.98, 0.60)])
    tip[:, 2] += (0.8, 0.7, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0)
    return [
        tip,
        snout(1.5, [(0.46, 0.06), (0.81, 0.22), (0.975, 0.52)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([26.6, 26.7, 27.0, 27.4, 27.8, 27.5, 26.0, 24.6], BODY_SHAPE),
        section(35.5, BODY_SHAPE),
        section(43.5, BODY_SHAPE),
        section(51.0, BODY_SHAPE),
        section(JOINTS[0], REAR_SHAPE),
        section(66.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(78.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 11, 13, 15
EYE = dict(d=9.0, y=1.15, radius=1.70)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.25    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (404, 2), "eye": (404, 160), "jaw": (444, 160), "mouth": (490, 160), "gills": (498, 160),
          "dorsal": (2, 178), "anal": (110, 178), "pectoral": (180, 178), "pelvic": (264, 178), "adipose": (404, 204)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 37.5, 51.0
ANAL_START, ANAL_END = 66.2, 73.4
ADIPOSE_START, ADIPOSE_END = 70.0, 73.2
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
    # Two unbranched rays lean on each other in front, nine branched ones follow: tall in front, less than half as high behind, with a nearly straight edge.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.8], np.linspace(DORSAL_START + 1.9, DORSAL_END, 10)])
    dorsal = lean(bases, [8.0, 16.2, 16.8, 15.9, 14.6, 13.2, 11.9, 10.7, 9.7, 8.9, 8.2, 7.6], np.interp(np.arange(12), [0, 2, 11], [38, 42, 60]))
    # Anal fin: a short triangle with a hollow edge.
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.7], np.linspace(ANAL_START + 1.5, ANAL_END, 7)])
    anal = lean(bases, [5.5, 10.8, 11.4, 10.2, 8.8, 7.6, 6.7, 6.1, 5.8], np.interp(np.arange(9), [0, 2, 8], [42, 45, 64]), down=True)
    # Adipose fin: a small fleshy flap without rays, rounded behind and free of the back there.
    adipose = lean(np.linspace(ADIPOSE_START, ADIPOSE_END, 5), [2.0, 3.7, 4.1, 3.9, 3.0], [52, 58, 62, 68, 76])

    # Tail fin: wide lobes with blunt tips, the lower one slightly broader.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.84, 0.94, 1.0], [90.0, 91.2, 94.6, 97.4, 99.1, 99.8, 100.0, 98.5]) - 0.6 * (spread < 0) * share
    wide = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.84, 0.94, 1.0], [0, 1.3, 3.6, 6.5, 9.6, 12.0, 13.8, 14.8]) + 0.3 * (spread < 0) * share
    caudal = [((83.0 + 1.3 * (1 - s), AXIS + 4.2 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [4.6, 6.6, 9.0, 11.4, 13.4, 14.4, 14.4, 12.6])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-32, -11, 3]))
        base = np.array([0.3 * t, 1.3 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [6.4, 8.8, 11.2, 13.2, 13.8, 12.2])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -8, 13]))
        base = np.array([0.0, 1.3 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal": Fin(dorsal, [0, 1, 3, 7, 11], pad=0.4, embed=1.4),
        "anal": Fin(anal, [0, 2, 4, 8], pad=0.4, embed=1.4),
        "adipose": Fin(adipose, [0, 2, 4], pad=0.25, embed=0.9),
        "caudal": Fin(caudal, [0, 2, 6, 14, 18, 20], pad=0.25, embed=1.3),
        "pectoral": Fin(pectoral, [0, 3, 8, 13], pad=0.4, embed=1.3),
        "pelvic": Fin(pelvic, [0, 3, 6, 9], pad=0.4, embed=1.3),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.5, -7.0, 20.8])
PECTORAL_ALONG = unit([0.46, -0.24, 0.84])
# It leans in at the top, so that the side one sees does not face the ground, where the game leaves it almost black.
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.30, 1, -0.2]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.9, -12.0, 42.0])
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

    # Front of the head: the upper lip.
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
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner + (3, 0) for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a short, round wedge of its own that reaches as far forward as the upper lip.
    LIP_CURVE = np.outer((0, 0, 0.15, 0.55, 0.80), (0, 0, 1))     # the front of the lip falls back towards the chin

    def jaw_ring(d, scale=1.0, tongue=0.5):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, d), (lip[0], lip[1] - 0.06, d), *below], d)
    chin = Loft([jaw_ring(0.10, 0.96, tongue=0.0) + LIP_CURVE, jaw_ring(1.7, 1.02), jaw_ring(4.6, 1.03) - (0, 0.09, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(mouth(np.mean([p[2] for p in points]))) - 0.3, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 7, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("adipose", "rear"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "adipose"), without=("jaw",), tolerance=0.0105)
    close_far_snout(model, loft, corner, chin, chin_corner)
    finish(model)
    return model, parts


def close_far_snout(model, loft, corner, chin, chin_corner):
    """From afar the lips have no front: two faces close it. The lower jaw, which borrows the skin behind the mouth
    there, gets its own texels back, or the fleshy lip would vanish."""
    tip, mesh = loft.rings[0], model.far["body"]

    def lip_texel(point):
        x, y, d = point
        share = (mouth(d) - y) / (mouth(d) - bot(d))
        k = np.interp(share, [0.05, 0.58, 0.90, 1.0], [1, 2, 3, 4])
        at = [[np.interp(k, range(5), flat[:, axis]) for flat in chin.flat] for axis in (0, 1)]
        u = np.clip(d * DENSITY, at[0][0], at[0][-1])
        return np.array([u, np.interp(u, at[0], at[1])]) + chin_corner

    under = lambda p: p[2] < MOUTH_CORNER + 0.01 and p[1] < mouth(min(p[2], MOUTH_CORNER)) + 0.45
    for face in mesh.faces:
        if face.island == "skin" and all(under(p) for p in face.points):
            face.uvs = [tuple(lip_texel(p)) for p in face.points]
    # The rim of the lower jaw is swept back as a whole: its middle comes forward to the lips again.
    first = lambda p: abs(p[2] - tip[WIDEST, 2]) < 1e-6 and p[1] < tip[WIDEST, 1] - 1e-6
    rim = sorted({(abs(p[0]), p[1], p[2]) for face in mesh.faces for p in face.points if first(p)})
    middle, *others = rim
    chin_front = (0.0, middle[1], 0.2)
    for face in mesh.faces:
        face.points = [chin_front if first(p) and abs(p[0]) < 1e-6 else p for p in face.points]
    lips = (0.0, float(tip[WIDEST, 1]), 0.0)
    for side in (1, -1):
        mesh.add([np.multiply(p, (side, 1, 1)) for p in (tip[0], tip[3], tip[WIDEST], lips)], [loft.flat[0][j] + corner + (1, 0) for j in (0, 3, WIDEST, WIDEST)],
                 outward=(0, 0, -1), island="skin", mirrored=True)
        lower = [lips, tuple(tip[WIDEST]), *others[-1:], chin_front]
        mesh.add([np.multiply(p, (side, 1, 1)) for p in lower], [lip_texel((0.0, p[1], 1.6)) for p in lower], outward=(0, 0, -1), island="jaw", mirrored=True)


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
    return [(point, uv) for point, uv, _ in circle(EYE_RIM + 0.05, 0.4)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Slate olive above, silver with a green-grey tinge on the flanks, cream below, painted bright: a flank that faces east
# or west shows less than half of it.
GIRTH = [0.00, 0.07, 0.14, 0.21, 0.30, 0.42, 0.56, 0.76, 1.00]
BACK_TO_BELLY = (GIRTH, [(88, 92, 84), (104, 110, 102), (136, 146, 138), (168, 182, 174), (196, 211, 201), (217, 229, 216), (240, 245, 232), (254, 251, 235), (255, 252, 240)])
# The dark edge of the scales, the net.
NET = (GIRTH, [(34, 36, 36), (36, 40, 40), (42, 48, 49), (50, 58, 60), (62, 72, 74), (82, 92, 92), (116, 122, 114), (184, 180, 160), (240, 232, 212)])
# On the head by the corners of the rings instead of by girth: the dark crown ends at the level of the eye.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.65, 3.05, 3.50, 4.1, 5.2, 7.0],
                  [(82, 82, 74), (88, 90, 80), (104, 108, 96), (132, 138, 122), (178, 184, 160), (218, 220, 190), (242, 238, 208), (255, 247, 222), (255, 249, 232)])
LATERAL_LINE = ([20.5, 24.0, 29.0, 36.0, 44.0, 52.0, 60.0, 70.0, 82.0], [2.6, 2.1, 1.6, 1.2, 0.9, 0.7, 0.5, 0.2, 0.05])
FIRST_SCALE = 21.0                              # where the lateral line starts
COLUMNS = ((21, 7), (14, 6), (10, 5))           # scales along it and their length in texels: 45, shorter towards the tail
ROW = ([21.0, 36.0, 51.0, 66.0, 74.0, 82.0], [2.05, 2.20, 2.00, 1.65, 1.38, 1.32])   # distance of the rows of scales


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
    numbers of row and column. What shows of a scale is an upright lozenge, taller than long. The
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
        reach = 1 - 0.5 * np.abs(v) ** 1.2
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
    # a cool sheen on the upper flank and a brassy one lower down, in large soft patches
    colour = mix(colour, (164, 194, 204), 0.34 * step(0.10, 0.24, t) * step(0.60, 0.40, t) * (0.2 + 0.8 * noise(d / 13, t * 4, 8)))
    colour = mix(colour, (236, 222, 176), 0.24 * step(0.40, 0.62, t) * step(0.98, 0.80, t) * (0.2 + 0.8 * noise(d / 12 + 3, t * 5, 9)))
    colour *= (1 + 0.07 * (chance - 0.5) * step(1.0, 0.8, t))[..., None]
    # Each scale is plain and bright towards its end and dark where it comes out from under the one before. The net fades on the belly.
    colour = mix(colour, (255, 254, 240), 0.34 * (rim < 3.2) * (v < 0.40) * step(0.08, 0.26, t) * step(0.95, 0.75, t))
    colour = mix(colour, ramp(t, *NET), np.select([base == 1, base == 2], [0.80, 0.26 + 0.26 * (v > 0.30)], 0.0))
    # The streaks: between the rows of scales the dark edges join to faint lines along the fish, clearest behind the middle.
    streak = step(0.36, 0.50, v) * step(0.05, 0.14, t) * step(0.82, 0.60, t) * step(24, 40, d) * step(FIRST_CAUDAL, FIRST_CAUDAL - 1, ring)
    colour = mix(colour, ramp(t, *NET), 0.52 * streak * (0.7 + 0.5 * noise(d / 7, j * 1.7, 15)))
    # lateral line: one dark dash to a scale
    on_line = (np.abs(row * np.interp(d, *ROW) * DENSITY) < 0.6) & (j == 0) & (d > FIRST_SCALE + 1) & (d < 81.5)
    colour = mix(colour, (72, 80, 82), 0.42 * on_line * (rim > 0.9) * (rim < 4))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.88, 0.96, 1.0, 1.03, 1.02, 1.00, 0.97, 0.98, 1.0])[..., None]
    colour *= (1 + 0.04 * (noise(d / 6, t * 7, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.08 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    colour = mix(colour, (112, 122, 124), (0.60 + 0.16 * (t > 0.6)) * step(FIRST_CAUDAL - 0.5, FIRST_CAUDAL + 0.6, ring))   # the last scales are dusky like the fin
    # the dusky band of skin behind the gill cover
    colour = mix(colour, (76, 80, 76), 0.55 * step(GILL_RING + 1.24, GILL_RING + 1.0, ring) * (k > 2.0) * step(6.2, 4.6, k))
    # warm skin at the root of the pectoral fin
    colour = mix(colour, (240, 190, 140), 0.50 * step(1.2, 0.6, np.hypot((d - 21.8) / 1.7, (y + 7.0) / 1.7)) * (k > 4))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: an olive-grey crown and snout, a silvery, slightly brassy cheek and a large plain gill cover.
    Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) / 1.9, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), *HEAD_TO_THROAT)
    head = mix(head, (96, 100, 96), 0.62 * step(8.2, 3.6, d) * (y > mouth(d) - 0.3) * step(3.95, 3.2, k))     # the snout before the eyes
    head *= (1 + 0.07 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights, places = [-7.8, -6.8, -4.6, -1.4, 1.8, 5.0], [9.8, 11.8, 13.2, 13.8, 13.6, 13.0]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = (d > np.interp(y, heights, places)) & (y < 6.8)
    cheek = ~behind & (d > 5.5) & (y < 3.4)
    head *= (1 + cheek * sides * (0.06 * step(3.0, 0.8, np.hypot(d - 10.6, (y + 3.2) * 1.1)) - 0.14 * step(1.0, 0.2, crease)))[..., None]
    # the ring of bones below the eye, a shade darker
    under = np.hypot(d - EYE["d"], y - EYE["y"])
    head = mix(head, (150, 152, 128), 0.30 * step(3.4, 2.6, under) * (y < EYE["y"] + 1.2) * sides)
    fade = step(6.4, 4.4, y)
    head = mix(head, (255, 254, 236), 0.40 * fade * behind * sides * step(0.2, 0.5, crease) * step(2.0, 0.8, crease))
    # a green sheen above and a brassy one below on the gill cover
    head = mix(head, (142, 160, 140), 0.46 * step(4.2, 1.0, np.hypot((d - 16.9) * 0.9, y - 3.4)) * behind * sides)
    head = mix(head, (240, 224, 164), 0.44 * step(3.8, 0.8, np.hypot(d - 16.8, (y + 2.8) * 0.9)) * behind * sides)
    sheen = np.round(step(0.45, 0.75, noise(block(d) / 1.7, block(y) / 1.7, 4)) * 3) / 3
    head = mix(head, (253, 252, 236), 0.13 * fade * behind * sheen * sides)
    head = mix(head, (92, 94, 82), 0.42 * sides * (crease < 0.18) * step(5.0, 4.2, y))
    # seam between gill cover and the bone below it
    seam, _ = paintkit.polyline_distance(d, y, [(12.6, -5.7), (15.4, -6.7), (18.4, -6.5)])
    head = mix(head, (146, 142, 122), 0.45 * (seam < 0.15) * sides)
    # pale skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, (84, 88, 80), 0.62 * (ring > GILL_RING - 0.10) * (k > 2.2) * (k < 6.7))
    head = mix(head, (236, 232, 206), 0.36 * (np.abs(ring - GILL_RING + 0.15) < 0.03) * (k > 2.6) * (k < 6.4))

    # The upper lip: thick, fleshy, slate with a rosy tinge; a fold parts it from the snout.
    cleft = mouth(np.where(ring < CORNER_RING, np.interp(ring, [0, 1, 2], [0.0, 1.5, MOUTH_CORNER]), d))     # the lips are swept back, their height is not
    height = np.interp(d, [0.0, 1.6, 3.4, 4.8], [1.15, 1.10, 0.95, 0.35])
    front = (y > cleft - 0.4) & (d < 4.9)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.30)
    head = mix(head, (166, 146, 136), 0.88 * lip)
    head = mix(head, (190, 168, 150), 0.50 * lip * (y > cleft + 0.45 * height))
    head = mix(head, (48, 48, 46), 0.62 * fold)
    head = mix(head, (84, 50, 46), 0.80 * front * (d < 4.6) * (y > cleft - 0.7) * (y < cleft + 0.20))
    nostril = np.hypot((d - 5.6) / 0.46, (y - 3.3) / 0.42)
    head = mix(head, (168, 170, 150), 0.40 * (nostril < 1.8) * (nostril >= 1) * (k < 3.6))
    head = mix(head, (30, 32, 32), 0.88 * (nostril < 1))
    return head


def paint_jaw(attrs):
    """A thick, round lower lip, rosy and fleshy, a cream chin behind it."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.7, 2.0, 3.0, 4.0], [(206, 200, 170), (226, 222, 192), (242, 236, 206), (253, 246, 222), (255, 249, 232)])
    colour *= (1 + 0.04 * (noise(d * 0.7, k * 5, 6) - 0.5))[..., None]
    # The lip goes round the tip of the jaw and runs out before the corner of the mouth, a fold parts it from the chin.
    edge = np.interp(d, [0.0, 1.65, 1.95, 2.6, 3.4, 4.2], [4.2, 4.2, 2.8, 2.2, 1.7, 1.0])
    colour = mix(colour, (206, 174, 154), 0.90 * (k < edge))
    colour = mix(colour, (150, 116, 102), 0.50 * (k >= edge) * (k < edge + 0.16) * (d < 4.2))
    return mix(colour, (110, 64, 58), 0.50 * (k < 1.12))


def paint_eye(attrs):
    """A brassy grey iris, darker above, with a thin golden ring round the pupil and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.3, 0.35, 0.9], [(232, 218, 170), (206, 190, 144), (152, 140, 108), (96, 90, 74)])
    colour = np.where((radius < 0.60)[..., None], (246, 214, 128), colour)
    colour = np.where((radius < 0.48)[..., None], (12, 13, 16), colour)
    rim = ramp(b, [-1.3, -0.4, 0.4, 1.2], [(214, 212, 186), (178, 178, 156), (118, 120, 106), (86, 88, 78)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    colour = np.where(((radius > 0.90) & (radius <= 1.05))[..., None], (46, 44, 40), colour)
    return np.where((np.maximum(np.abs(a + 0.23), np.abs(b - 0.23)) < 0.13)[..., None], (250, 250, 244), colour)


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
    """Slate grey, with loose rows of small dark dots on the rays."""
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(146, 150, 142), (132, 136, 132), (112, 116, 116), (84, 88, 90)])
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 5, 7) - 0.5) - 0.16 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (70, 74, 76), THIN, 0.46, branch=0.66, first=2)
    # The dots sit on the rays, in rows that run along the fin, every second one shifted.
    nearest = np.where(m.across < 0.5, m.cell, m.cell + 1)
    place = m.along * 6.5 + 0.35 * (nearest % 2)
    dot = (m.ray < 0.30) & (np.abs(place % 1 - 0.5) < 0.19) & (place > 1) & (nearest > 1) & (m.along < 0.93)
    colour = mix(colour, (44, 46, 50), 0.42 * dot)
    colour = np.where(((m.ray < 0.20) & (m.cell + m.across < 1.4))[..., None], (92, 94, 92), colour)
    return colour, cut(m)


def paint_adipose(m):
    """Fleshy and without rays: grey, pale in the middle, with a dark edge."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(120, 128, 120), (156, 166, 158), (142, 150, 144), (84, 90, 88)])
    return colour, m.inside & (m.along <= 1.0)


def paint_anal(m):
    """Yellowish grey, dusky towards the edge, with an orange tinge in front."""
    colour = ramp(m.along, [0.0, 0.25, 0.6, 0.88, 1.0], [(246, 238, 212), (232, 218, 174), (208, 190, 144), (172, 154, 122), (140, 124, 104)])
    colour = mix(colour, (232, 150, 92), 0.34 * step(0.45, 0.05, m.position) * step(0.1, 0.5, m.along))
    colour *= (1 + 0.07 * (noise(m.position * 20, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (140, 114, 72), THIN, 0.42, branch=0.6, first=2)
    colour = np.where(((m.ray < 0.18) & (m.cell + m.across < 1.4))[..., None], (246, 220, 164), colour)
    return colour, cut(m)


def paint_pelvic(m):
    """Yellow-grey with an orange tip."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(234, 224, 194), (218, 200, 154), (194, 174, 128), (196, 136, 86)])
    colour = mix(colour, (150, 146, 124), 0.36 * step(0.40, 0.85, m.position))
    colour *= (1 + 0.07 * (noise(m.position * 24, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (142, 114, 66), THIN, 0.40, branch=0.6, first=1)
    colour = np.where(((m.ray < 0.22) & (m.cell == 0) & (m.across < 0.5))[..., None], (246, 214, 150), colour)
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return 0.80 * colour, cut(m, 0.02)


def paint_caudal(m):
    """Slate grey, darker towards the ends of the lobes, with a thin reddish edge behind."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 0.86, 1.0], [(156, 162, 154), (146, 150, 146), (122, 126, 126), (96, 100, 104), (74, 76, 82)])
    colour = mix(colour, (164, 158, 134), 0.40 * step(0.50, 0.15, m.position) * step(0.9, 0.3, m.along))    # the first ray is the lowest
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.26 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    colour *= (1 - 0.20 * step(0.88, 0.98, np.abs(m.position * 2 - 1)))[..., None]
    colour = mix(colour, (134, 82, 70), 0.50 * step(0.955, 0.975, m.along))
    return colour, cut(m, 0.02)


def paint_pectoral(m):
    """Yellowish, warm at the root, grey along the front edge. It faces upwards and gets full light."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(220, 190, 146), (206, 188, 142), (188, 172, 128), (166, 142, 106)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.10 * step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (126, 112, 82), THIN, 0.34, branch=2, first=1)
    colour = np.where(((m.ray < 0.24) & (m.cell + m.across < 0.45))[..., None], (112, 106, 88), colour)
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

    # Cruising a body length a second with steady beats, not quite two a second.
    swim = animkit.Clip(0.55, 16)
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
