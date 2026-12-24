"""Orange River mudfish (Labeo capensis): model, texture and animations.

    python tools/species/orange_river_mudfish.py            writes the three asset files
    python tools/species/orange_river_mudfish.py --layout   writes a texture that shows the layout instead

A grazer of South African rivers, 35 cm total length at real size: 16 units to the block, so 5.6 units from the
snout to the tips of the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above
the line from the snout to the middle of the tail, `x` to the right. Only `finish` turns that into units.
Proportions are the mean of four grown fish photographed exactly from the side: the head is small and ends at 17.5 %,
its crown slopes evenly down to the snout; the back rises steeply behind it to 21.5 % of depth at 36 %, while the
belly stays much flatter; the sickle of the dorsal fin stands from 36 to 55 %, the pelvic fins at 44 %, the anal fin at
63 %, the scales end at 81 % and the tail is forked to 87 %. The fleshy snout hangs over a mouth that opens downwards.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "orange_river_mudfish"
WIDTH, HEIGHT = 512, 256
UNIT = 5.6 / 100    # units of the game to one percent of the length
DENSITY = 4.6       # texels to one percent: a texel is about 0.8 millimetres of fish
EYE_DENSITY = 9.0

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.7, -2.2, 2.2),
    (1.5, 2.3, -3.2, 3.1),
    (4.4, 3.7, -4.3, 4.2),
    (7.7, 4.9, -4.6, 5.0),
    (10.8, 5.9, -4.8, 5.6),
    (14.0, 7.2, -5.2, 6.1),
    (17.5, 9.0, -5.9, 6.5),
    (22.0, 11.2, -6.8, 7.0),
    (29.0, 13.0, -7.8, 7.5),
    (36.5, 13.5, -8.0, 7.5),
    (46.0, 12.1, -7.5, 6.9),
    (57.0, 9.1, -6.5, 5.4),
    (64.0, 7.1, -5.3, 4.2),
    (71.0, 5.6, -4.4, 3.2),
    (81.0, 4.6, -4.3, 2.0),
    (85.5, 4.9, -4.6, 1.5),
])
LOWEST = -8.0                     # the belly, which floats at 0.2 units
MOUTH_CORNER = 4.4
EYE_RING, CHEEK_END = 7.7, 10.8   # lengths of the rings through the eye and behind the cheek
JOINTS = (57.0, 71.0, 81.0)       # body | rear | tail | caudal fin; the dorsal fin stands wholly on the body
AXIS = 0.15                       # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a clearly
# different way, give the trunk its volume under the game's one normal per face: a full, almost round barrel.
BODY_SHAPE = [(0.40, 0.030), (0.72, 0.125), (0.91, 0.290), (1.00, 0.56), (0.93, 0.775), (0.61, 0.942)]
REAR_SHAPE = [(0.40, 0.036), (0.71, 0.135), (0.89, 0.290), (1.00, 0.55), (0.93, 0.755), (0.60, 0.930)]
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
    """Height of the line where the jaws meet: on the underside of the snout, slanting down to its corner."""
    return -1.75 - d * 1.35 / MOUTH_CORNER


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
    # The crown is broad and flat: the third point lies high, which leaves room for the eye on the flat of the cheek.
    corner = section(MOUTH_CORNER, [(0.44, 0.012), (0.76, 0.045), (0.93, 0.115), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([10.8, 10.8, 10.8, 10.7, 10.4, 10.0, 9.0, 8.0], [(0.44, 0.015), (0.77, 0.055), (0.94, 0.135), (1.0, 0.62), (0.91, 0.82), (0.58, 0.96)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([EYE_RING] * 5 + [7.4, 6.9, 6.4], [(0.44, 0.013), (0.77, 0.050), (0.94, 0.125), (1.0, 0.64), (0.91, 0.82), (0.58, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (EYE_RING - MOUTH_CORNER) / (cheek[k][2] - MOUTH_CORNER)
    gill = section([13.6, 13.8, 14.6, 16.2, 17.5, 16.9, 14.4, 12.2], [(0.42, 0.022), (0.75, 0.090), (0.935, 0.215), (1.0, 0.54), (0.95, 0.745), (0.62, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.12, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.96
    fork[:, 2] += (1.0, 1.7, 2.5, 3.1, 3.2, 2.8, 1.9, 1.0)
    # The snout stands out over the mouth: its lower edge lies further back.
    tip = snout(0.0, [(0.50, 0.07), (0.86, 0.27), (1.00, 0.62)])
    tip[:, 2] += (0.0, -0.1, -0.4, -0.5, 0.0, 0.3, 0.4, 0.4)
    return [
        tip,
        snout(1.5, [(0.48, 0.04), (0.83, 0.15), (0.985, 0.42)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([22.0, 22.0, 22.0, 22.4, 23.0, 22.8, 21.5, 20.0], BODY_SHAPE),
        section(29.0, BODY_SHAPE),
        section(36.5, BODY_SHAPE),
        section(46.0, BODY_SHAPE),
        section(JOINTS[0], REAR_SHAPE),
        section(64.0, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 11, 13, 14
EYE = dict(d=7.7, y=2.15, radius=1.28)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.25    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (406, 2), "eye": (406, 122), "jaw": (440, 122), "mouth": (490, 122), "gills": (498, 122),
          "dorsal": (2, 146), "pectoral": (150, 146), "pelvic": (242, 146), "anal": (320, 146)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 36.0, 55.0
ANAL_START, ANAL_END = 63.0, 69.2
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
    # Dorsal fin, a tall sickle: three unbranched rays lean on each other in front, eleven branched ones follow and shorten quickly.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.7, DORSAL_START + 1.5], np.linspace(DORSAL_START + 2.9, DORSAL_END, 11)])
    dorsal = lean(bases, [7.0, 13.0, 17.4, 16.4, 13.7, 11.5, 9.8, 8.5, 7.5, 6.8, 6.3, 6.0, 5.8, 5.6], np.interp(np.arange(14), [0, 2, 13], [39, 43, 58]))
    # Anal fin: short based but long and pointed; its edge is hollow too.
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.5, ANAL_START + 1.1], np.linspace(ANAL_START + 1.9, ANAL_END, 5)])
    anal = lean(bases, [5.2, 10.4, 14.0, 13.7, 11.6, 9.7, 8.2, 7.1], np.interp(np.arange(8), [0, 2, 7], [41, 44, 55]), down=True)

    # Tail fin: large and deeply forked, with broad, pointed lobes.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.84, 0.93, 1.0], [87.6, 88.5, 92.0, 95.5, 98.0, 99.3, 99.9, 100.0]) - 0.8 * (spread < 0) * share
    wide = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.84, 0.93, 1.0], [0, 0.9, 2.8, 5.0, 7.6, 9.8, 11.4, 12.2])
    caudal = [((81.6 + 1.2 * (1 - s), AXIS + 3.9 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectorals are large and broad: the fish props itself on them against the current.
    pectoral = []
    for t in np.linspace(1, -1, 15):
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [6.2, 8.2, 10.8, 13.4, 15.6, 16.8, 17.0, 16.0])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-38, -14, 4]))
        base = np.array([0.3 * t, 1.4 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [7.0, 8.9, 11.0, 12.8, 14.0, 13.2])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-37, -10, 13]))
        base = np.array([0.0, 1.3 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 4, 6, 9, 13], pad=0.4, embed=1.4),
        "anal": Fin(anal, [0, 2, 4, 7], pad=0.4, embed=1.4),
        "caudal": Fin(caudal, [0, 2, 6, 14, 18, 20], pad=0.25, embed=1.3),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], pad=0.4, embed=1.3),
        "pelvic": Fin(pelvic, [0, 3, 6, 9], pad=0.4, embed=1.3),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.5, -4.2, 17.0])
PECTORAL_ALONG = unit([0.55, -0.32, 0.78])
# It leans in at the top, so that the side one sees does not face the ground, where the game leaves it almost black.
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.30, 1, -0.2]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.4, -6.7, 44.0])
PELVIC_ALONG = unit([0.40, -0.40, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, 0, 50))
    body = model.bone("body", "root", (0, 0, 30))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(mouth(MOUTH_CORNER)), 4.9))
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

    # The scales of the tail end in tongues with gaps between them; this wall, dusky like the last scales, keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner + (5, 0) for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a small wedge of its own that begins behind the tip of the snout, which hangs over it.
    def jaw_ring(d, scale=1.0, tongue=0.5):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, d), (lip[0], lip[1] - 0.06, d), *below], d)
    chin = Loft([jaw_ring(1.7, 0.80, tongue=0.06), jaw_ring(3.0, 0.98), jaw_ring(4.7, 1.03) - (0, 0.09, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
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

# Olive grey above, plain grey on the flanks, whitish below, painted bright: a flank that faces east
# or west shows less than half of it.
GIRTH = [0.00, 0.07, 0.14, 0.21, 0.30, 0.42, 0.56, 0.72, 0.84, 1.00]
BACK_TO_BELLY = (GIRTH, [(66, 66, 59), (74, 74, 65), (90, 89, 78), (114, 112, 98), (162, 158, 140), (200, 197, 180), (216, 215, 204), (232, 232, 225), (246, 244, 237), (248, 245, 236)])
# The dark edge of the scales, the net.
NET = (GIRTH, [(38, 38, 35), (41, 41, 37), (46, 46, 41), (56, 55, 50), (78, 77, 70), (104, 103, 96), (138, 138, 132), (184, 184, 178), (226, 224, 216), (239, 236, 227)])
# On the head by the corners of the rings instead of by girth: slate grey far down the cheek, darker than the body.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.9, 3.2, 3.6, 4.1, 4.8, 5.6, 7.0],
                  [(68, 70, 71), (72, 74, 75), (80, 82, 83), (96, 99, 100), (138, 142, 142), (158, 161, 159), (178, 180, 176), (208, 207, 200), (234, 231, 222), (242, 238, 228)])
SPOT = (72, 68, 62)                             # the scattered dark scales
COPPER = (184, 142, 96)
LATERAL_LINE = ([17.0, 20.0, 25.0, 31.0, 40.0, 50.0, 57.0, 70.0, 81.0], [2.6, 2.2, 1.7, 1.4, 1.2, 1.0, 0.8, 0.4, 0.2])
FIRST_SCALE = 17.6                              # where the lateral line starts
COLUMNS = ((22, 7), (23, 6))                    # scales along it and their length in texels: 45, shorter towards the tail
ROW = ([17.0, 25.0, 43.0, 57.0, 71.0, 81.0], [1.75, 1.90, 1.90, 1.65, 1.32, 1.22])   # distance of the rows of scales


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
    size = np.where(place < COLUMNS[0][0], COLUMNS[0][1], COLUMNS[1][1])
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
    chance, second = paintkit.cell_random(i, j + 40, 5), paintkit.cell_random(i, j + 40, 23)
    behind = np.zeros(xs.shape, bool)       # the first texels of a scale, just behind the edge of the one before it
    _, _, _, other_j, other_i, _ = scales(xs - 1, row)
    behind |= (other_j != j) | (other_i != i)

    colour = ramp(t, *BACK_TO_BELLY)
    # an olive and a cooler grey tinge in large soft patches
    colour = mix(colour, (164, 152, 104), 0.30 * step(0.04, 0.16, t) * step(0.62, 0.36, t) * noise(d / 13, t * 4, 8))
    colour = mix(colour, (164, 172, 182), 0.30 * step(0.24, 0.45, t) * step(0.90, 0.66, t) * noise(d / 12 + 3, t * 4, 9))
    colour *= (1 + 0.09 * (chance - 0.5) * step(1.0, 0.8, t))[..., None]
    flank = step(0.04, 0.14, t) * step(0.86, 0.70, t) * step(FIRST_CAUDAL + 0.3, FIRST_CAUDAL - 0.2, ring)
    # each scale is lighter in its middle, a few on the upper flank gleam like copper
    colour = mix(colour, (240, 236, 218), 0.20 * (rim < 3.6) * (rim >= 1) * (v < 0.45) * flank)
    colour = mix(colour, COPPER, 0.40 * (second < 0.06) * (rim < 4.6) * (v < 0.55) * flank * step(0.54, 0.40, t) * (d > 22))
    # Single darker scales, in loose groups: the marks of this species.
    crowd = noise(d / 5.5 + 9, t * 6, 17)
    marked = chance < 0.07 + 0.24 * step(0.35, 0.80, crowd)
    colour = mix(colour, SPOT, (0.20 + 0.26 * second) * marked * (rim < 4.0) * (v < 0.46) * flank * step(0.80, 0.62, t))
    # The net of dark edges fades on the belly.
    colour = mix(colour, ramp(t, *NET), np.where(behind, 0.66, 0.0))
    # lateral line: one short dash to a scale
    on_line = (np.abs(row * np.interp(d, *ROW) * DENSITY) < 0.6) & (j == 0) & (d > FIRST_SCALE + 1) & (d < 80)
    colour = mix(colour, (88, 86, 78), 0.42 * on_line * (rim > 0.9) * (rim < 4))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.90, 0.97, 1.0, 1.03, 1.02, 1.00, 0.97, 0.98, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d / 6, t * 7, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.06 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    colour = mix(colour, (130, 131, 134), 0.62 * step(FIRST_CAUDAL - 0.12, FIRST_CAUDAL + 0.7, ring))   # the last scales are dusky like the fin
    # the dark band of skin behind the gill cover
    colour *= (1 - 0.42 * step(GILL_RING + 1.30, GILL_RING + 1.0, ring) * (k > 2.2) * step(5.6, 4.4, k))[..., None]
    # bare skin at the root of the pectoral fin
    colour = mix(colour, (150, 142, 132), 0.55 * step(1.2, 0.6, np.hypot((d - 17.8) / 1.6, (y + 3.9) / 0.9)) * (k > 4))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: slate grey, paler below, with a faint olive gold on the gill cover.
    Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) / 1.7, block(t) * 13, 2)
    head = ramp(k + 0.35 * (fleck - 0.5), *HEAD_TO_THROAT)
    head = mix(head, (92, 90, 86), 0.60 * step(5.6, 2.2, d) * (y > mouth(d) - 0.3) * step(4.0, 3.4, k))     # the fleshy snout
    head = mix(head, (128, 124, 119), 0.55 * step(1.2, 0.3, ring) * (y > mouth(d)) * (k < 4))     # its front, which the game leaves dark
    head *= (1 + 0.08 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]

    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights, places = [-5.0, -4.2, -2.4, 0.4, 2.8, 4.6], [8.4, 10.0, 11.2, 11.6, 11.4, 10.8]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = (d > np.interp(y, heights, places)) & (y < 6.0)
    cheek = ~behind & (d > 5.0) & (y < 3.4)
    head *= (1 + cheek * sides * (0.07 * step(2.6, 0.6, np.hypot(d - 8.8, (y + 1.7) * 1.1)) - 0.13 * step(0.9, 0.2, crease)))[..., None]
    fade = step(5.4, 3.8, y)
    head = mix(head, (212, 210, 194), 0.34 * fade * behind * sides * step(0.2, 0.5, crease) * step(1.5, 0.6, crease))
    head = mix(head, (178, 164, 116), 0.36 * step(4.6, 0.6, np.hypot(d - 13.6, (y - 0.6) * 0.95)) * sides)
    head = mix(head, (100, 106, 112), 0.30 * step(1.0, 2.6, np.hypot(d - 13.6, (y + 0.6) * 0.8)) * behind * sides * step(-3.0, -1.0, y) * fade)
    head = mix(head, (62, 64, 66), 0.30 * sides * (crease < 0.18) * step(4.6, 3.9, y))
    # seam between gill cover and the bone below it
    seam, _ = paintkit.polyline_distance(d, y, [(10.2, -3.7), (12.6, -4.2), (15.2, -4.0)])
    head = mix(head, (112, 112, 108), 0.45 * (seam < 0.14) * sides)
    # pale skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, (186, 186, 180), 0.55 * (ring > GILL_RING - 0.11) * step(2.6, 3.2, k) * (k < 6.7))
    head = mix(head, (60, 62, 64), 0.32 * (np.abs(ring - GILL_RING + 0.14) < 0.028) * (k > 2.4) * (k < 6.4))

    # The upper lip lies under the overhanging snout, thick, soft and pinkish grey; a fold parts it from the snout.
    cleft = mouth(np.where(ring < CORNER_RING, np.interp(ring, [0, 1, 2], [0.0, 1.5, MOUTH_CORNER]), d))     # the lips are swept back, their height is not
    height = np.interp(d, [0.0, 1.8, 3.8, 4.8], [0.55, 0.85, 0.95, 0.35])
    front = (y > cleft - 0.4) & (d < 4.9)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.30)
    head = mix(head, (172, 158, 150), 0.85 * lip)
    head = mix(head, (58, 56, 56), 0.55 * fold)
    head = mix(head, (84, 62, 58), 0.75 * front * (d < 4.4) * (y > cleft - 0.7) * (y < cleft + 0.20))
    # the minute barbel, tucked into the fold at the corner of the mouth
    head = mix(head, (206, 190, 176), 0.85 * (np.abs(d - 4.95) < 0.24) * (np.abs(y + 2.75) < 0.55))
    head = mix(head, (30, 30, 32), 0.80 * (np.hypot((d - 4.75) / 0.46, (k - 3.14) / 0.10) < 1))     # nostril
    return head


def paint_jaw(attrs):
    """The thick lower lip, a soft pad that goes round the front, and the whitish chin behind it."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.7, 2.0, 3.0, 4.0], [(176, 156, 148), (180, 162, 154), (206, 196, 186), (234, 228, 216), (242, 236, 226)])
    colour = mix(colour, (128, 108, 100), 0.45 * (np.abs(d - 3.55 - 0.06 * x * x) < 0.13))      # fold behind the lip
    colour *= (1 + 0.04 * (noise(d * 0.7, k * 5, 6) - 0.5))[..., None]
    colour = mix(colour, (172, 156, 149), 0.85 * (d < 3.55 + 0.06 * x * x))
    return mix(colour, (104, 76, 70), 0.45 * (k < 1.12))


def paint_eye(attrs):
    """A dark grey-brown iris with a thin golden ring round the pupil and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.3, 0.35, 0.9], [(150, 122, 82), (122, 98, 68), (82, 70, 56), (54, 50, 46)])
    colour = np.where((radius < 0.66)[..., None], (232, 190, 112), colour)
    colour = np.where((radius < 0.54)[..., None], (12, 11, 14), colour)
    rim = ramp(b, [-1.3, -0.4, 0.4, 1.2], [(150, 152, 148), (130, 132, 130), (94, 96, 96), (74, 76, 76)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    colour = np.where(((radius > 0.92) & (radius <= 1.05))[..., None], (34, 32, 34), colour)
    return np.where((np.maximum(np.abs(a + 0.25), np.abs(b - 0.25)) < 0.14)[..., None], (240, 242, 240), colour)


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
    """Dark slate with a bluish sheen between the rays, blackish along the front."""
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(122, 122, 122), (120, 123, 131), (110, 113, 126), (86, 88, 100)])
    colour = mix(colour, (150, 157, 178), 0.34 * step(0.15, 0.5, m.position) * step(0.1, 0.4, m.along) * step(1.0, 0.75, m.along))
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 5, 7) - 0.5) - 0.14 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (56, 56, 64), THIN, 0.50, branch=0.60, first=3)
    colour = np.where(((m.ray < 0.22) & (m.cell + m.across < 2.4))[..., None], (66, 67, 74), colour)
    return colour, cut(m)


def paint_anal(m):
    """Paler than the fins above it: light grey, dusky towards the front edge and the tip."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 0.92, 1.0], [(222, 218, 208), (196, 194, 186), (164, 163, 160), (132, 132, 134), (110, 110, 114)])
    colour *= (1 + 0.07 * (noise(m.position * 20, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (104, 102, 100), THIN, 0.46, branch=0.6, first=3)
    colour = np.where(((m.ray < 0.18) & (m.cell + m.across < 2.4))[..., None], (150, 148, 144), colour)
    return colour, cut(m)


def paint_pelvic(m):
    """Grey with an olive tinge and darker rays. The sheet faces upwards and gets full light, unlike the flank."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(158, 152, 138), (132, 128, 116), (110, 108, 102), (84, 84, 86)])
    colour *= (1 + 0.07 * (noise(m.position * 24, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (66, 64, 62), THIN, 0.46, branch=0.6, first=1)
    colour = np.where(((m.ray < 0.22) & (m.cell == 0) & (m.across < 0.5))[..., None], (120, 116, 108), colour)
    return colour, cut(m, 0.02)


def paint_caudal(m):
    """Dark slate like the dorsal fin, blackish along the edges, with a bluish sheen in the lobes."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 0.86, 1.0], [(134, 134, 132), (128, 130, 134), (120, 124, 135), (106, 109, 122), (82, 84, 96)])
    colour = mix(colour, (148, 157, 180), 0.36 * step(0.12, 0.4, m.along) * step(0.95, 0.7, m.along) * noise(m.position * 9, m.along * 2, 19))
    colour *= (1 + 0.08 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.34 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    colour *= (1 - 0.28 * step(0.88, 0.98, np.abs(m.position * 2 - 1)))[..., None]
    return colour, cut(m, 0.02)


def paint_pectoral(m):
    """Dark olive grey, paler between the rays behind, blackish along the front edge. It faces upwards and gets full light."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(116, 112, 102), (106, 104, 94), (92, 91, 86), (68, 69, 72)])
    colour = mix(colour, (142, 136, 116), 0.40 * step(0.3, 0.8, m.position) * step(0.95, 0.6, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 14) - 0.5) - 0.12 * step(0.08, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (52, 51, 50), THIN, 0.50, branch=2, first=1)
    colour = np.where(((m.ray < 0.26) & (m.cell + m.across < 0.5))[..., None], (50, 50, 54), colour)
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
    for name, plain in (("mouth", (138, 108, 102)), ("gills", (84, 80, 78))):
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

    # Grazing: it hangs over the stones, head a little down, on spread and slowly sculling pectorals, and its lips rasp.
    idle = animkit.Clip(3.0, 40)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.8, 50), ("tail", 3.0, 100), ("caudal_fin", 4.4, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 9 * animkit.sine(phase, 2, l)), s * 6 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (7.0 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    fold_dorsal(idle, 0.94)
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (3.0 + 1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.9 body lengths a second with not quite two beats, a body of this girth bending mostly behind the dorsal fin.
    swim = animkit.Clip(0.56, 16)
    animkit.yaw_wave(swim, [("body", -2.0, 0), ("rear", 6.8, 50), ("tail", 10.0, 105), ("caudal_fin", 13.5, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (13 + 4 * animkit.sine(phase, 1, l)), s * 4 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    fold_dorsal(swim, 0.78)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -2.8, 0), ("rear", 8.0, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 27, sign * -3))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 12, sign * 10))
    fold_dorsal(dart, 0.30)
    dart.hold("anal_fin", "position", (0, 0.07, 0))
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
    flop.track("root", "position", lambda phase: (0, ground + 0.33 * max(0.0, -curl(phase)), 0))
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
