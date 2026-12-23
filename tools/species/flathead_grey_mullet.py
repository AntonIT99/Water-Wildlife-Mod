"""Flathead grey mullet (Mugil cephalus): model, texture and animations.

    python tools/species/flathead_grey_mullet.py            writes the three asset files
    python tools/species/flathead_grey_mullet.py --layout   writes a texture that shows the layout instead

A fish of coasts, lagoons and river mouths, 50 cm total length at real size: 16 units to the block, so 8 units
from the snout to the tips of the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above
the line from the snout to the middle of the tail, `x` to the right. Only `finish` turns that into units.
Proportions are averaged from photographs of living and fresh fish from the side: the gill cover ends at 23 %,
the body is 20.5 % deep, four spines stand at 42 %, the soft dorsal fin at 64 % above the anal fin, which begins
at 60.5 %; the tail is forked to 92 %. From above and in front the head is a wide, low wedge, flat between the
eyes, and at the eyes wider than high. The pectoral fins sit above the middle of the flank.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "flathead_grey_mullet"
WIDTH, HEIGHT = 512, 256
UNIT = 8.0 / 100    # units of the game to one percent of the length
DENSITY = 4.6       # texels to one percent: a texel is about eleven tenths of a millimetre of fish
EYE_DENSITY = 7.0

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.3, -1.6, 3.1),
    (1.2, 2.2, -2.4, 4.1),
    (4.2, 3.8, -3.8, 5.2),
    (8.0, 5.2, -5.1, 6.0),
    (13.0, 6.8, -6.5, 6.8),
    (17.0, 7.9, -7.4, 7.2),
    (22.0, 9.0, -8.4, 7.5),
    (30.0, 10.1, -9.6, 7.7),
    (39.0, 10.6, -10.0, 7.5),
    (45.0, 10.4, -9.9, 7.1),
    (50.0, 9.9, -9.6, 6.6),
    (57.5, 8.9, -8.6, 5.6),
    (65.0, 7.4, -7.0, 4.4),
    (72.0, 5.6, -5.3, 3.3),
    (78.0, 4.4, -4.2, 2.5),
    (83.0, 4.1, -3.9, 1.8),
    (86.0, 4.2, -4.0, 1.5),
])
LOWEST = -10.0                    # the belly, which floats at 0.2 units
MOUTH_CORNER = 4.2
JOINTS = (50.0, 72.0, 83.0)       # body | rear | tail | caudal fin
AXIS = 0.1                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. Seven facets a side round the thick trunk under the game's one normal
# per face: a broad back, and a flank that leans to the light down to its middle, so that the silver does not turn grey.
BODY_SHAPE = [(0.42, 0.030), (0.74, 0.118), (0.93, 0.275), (1.00, 0.53), (0.93, 0.755), (0.60, 0.935)]
REAR_SHAPE = [(0.41, 0.034), (0.72, 0.125), (0.91, 0.280), (1.00, 0.53), (0.93, 0.745), (0.60, 0.925)]
TAIL_SHAPE = [(0.46, 0.05), (0.78, 0.17), (0.95, 0.33), (1.00, 0.51), (0.94, 0.69), (0.62, 0.88)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.10, 0.30, 0.46, 0.46, 0.30, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet. It falls towards its corners: from the front a flat, upturned V."""
    return -0.15 - d * 2.05 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, m, d), (0.88 * w, b + 0.45 * (m - b), d), (0.54 * w, b + 0.10 * (m - b), d), (0, b, d)]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    ring = np.array([(0, t, d), *((fx * w, t - fy * (t - m), d) for fx, fy in sides), (w * 0.98, m, d),
                     (0.6 * w, m - 0.06, d), (0.3 * w, m - 0.09, d), (0, m - 0.09, d)])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 2.6], [1.5, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    # The skull is flat from eye to eye and turns down to the cheek in a narrow edge.
    corner = section(MOUTH_CORNER, [(0.50, 0.010), (0.86, 0.050), (0.985, 0.170), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([13.6, 13.6, 13.6, 13.5, 13.2, 12.6, 11.2, 10.0], [(0.47, 0.018), (0.82, 0.070), (0.975, 0.175), (1.0, 0.66), (0.89, 0.83), (0.54, 0.96)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([8.4, 8.4, 8.4, 8.4, 8.4, 8.0, 7.2, 6.6], [(0.49, 0.010), (0.85, 0.052), (0.985, 0.150), (1.0, 0.66), (0.89, 0.83), (0.54, 0.96)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (8.4 - MOUTH_CORNER) / (cheek[k][2] - MOUTH_CORNER)
    gill = section([18.6, 18.9, 20.2, 22.2, 23.4, 22.2, 18.4, 15.0], [(0.43, 0.026), (0.76, 0.100), (0.94, 0.235), (1.0, 0.54), (0.94, 0.76), (0.60, 0.94)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.12, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.98
    fork[:, 2] += (2.4, 3.0, 3.8, 4.5, 4.6, 4.0, 3.2, 2.4)
    return [
        snout(0.0, [(0.52, 0.06), (0.88, 0.24), (1.00, 0.60)]),
        snout(1.2, [(0.51, 0.03), (0.87, 0.14), (0.99, 0.44)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([30.0, 30.0, 30.0, 30.2, 30.6, 30.4, 28.6, 27.0], BODY_SHAPE),
        section(39.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(57.5, REAR_SHAPE),
        section(65.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(78.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 9, 12, 14
EYE = dict(d=8.3, y=0.85, radius=1.80)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.46    # and the fatty lid round it this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (418, 2), "eye": (418, 152), "jaw": (460, 152), "mouth": (498, 152), "gills": (498, 162),
          "dorsal_1": (2, 180), "dorsal_2": (92, 180), "anal": (186, 180), "pectoral": (290, 180), "pelvic": (384, 196)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES_START, SPINES_END = 42.0, 49.0
DORSAL_START, DORSAL_END = 64.0, 72.6
ANAL_START, ANAL_END = 60.5, 71.0


def slope(start, end):
    """How steeply the back falls along the base of a fin, in radians."""
    return np.arctan2(top(start) - top(end), end - start)


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Four slender spines, close together at the base; the membrane runs out low behind the last one.
    dorsal_1 = lean([SPINES_START, 43.0, 44.2, 45.8, SPINES_END], [10.8, 10.6, 9.0, 6.4, 1.2], [38, 45, 53, 61, 70])
    # One spine and eight rays with a hollow edge.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.8], np.linspace(DORSAL_START + 2.0, DORSAL_END, 7)])
    dorsal_2 = lean(bases, [6.4, 10.8, 10.2, 8.4, 6.9, 5.8, 5.0, 4.5, 4.4], [46, 49, 52, 54, 56, 58, 60, 63, 68])
    # Three spines and eight rays, a little larger and as hollow.
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.6, ANAL_START + 1.3], np.linspace(ANAL_START + 2.4, ANAL_END, 8)])
    anal = lean(bases, [3.4, 7.4, 11.0, 11.6, 10.4, 8.6, 7.1, 6.0, 5.2, 4.7, 4.6], [42, 45, 46, 47, 49, 51, 53, 55, 58, 61, 66], down=True)

    # Tail fin: large, broad and forked, the lobes pointed, the hind edge gently curved.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0], [92.4, 92.6, 93.6, 95.3, 97.3, 98.9, 100.0, 99.3])
    wide = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0], [0, 1.4, 4.1, 7.5, 10.7, 12.9, 14.2, 14.4])
    caudal = [((83.6 + 1.6 * (1 - s), AXIS + 4.25 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 15):
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [5.0, 6.8, 9.2, 12.0, 14.6, 15.8, 15.8, 14.6])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -13, 3]))
        base = np.array([0.3 * t, 1.55 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [5.6, 7.6, 9.6, 11.2, 11.4, 10.4])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-36, -10, 9]))
        base = np.array([0.0, 1.2 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 2, 4], pad=0.4, embed=1.4),
        "dorsal_2": Fin(dorsal_2, [0, 1, 4, 8], pad=0.4, embed=1.4),
        "anal": Fin(anal, [0, 3, 6, 10], pad=0.4, embed=1.4),
        "caudal": Fin(caudal, [0, 2, 6, 10, 14, 18, 20], pad=0.25, embed=1.4),
        "pectoral": Fin(pectoral, [0, 3, 8, 14], pad=0.4, embed=1.3),
        "pelvic": Fin(pelvic, [0, 3, 6, 9], pad=0.4, embed=1.3),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([7.05, 2.5, 24.4])
PECTORAL_ALONG = unit([0.40, -0.03, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.50, 1, -0.1]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.6, -9.2, 32.2])
PELVIC_ALONG = unit([0.34, -0.40, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, 1.2, 50))
    body = model.bone("body", "root", (0, 1.2, 33))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, -1.9, 4.6))
    model.bone("dorsal_fin_1", "body", (0, float(top(SPINES_START)), SPINES_START))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_START)), DORSAL_START))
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
    # It is nearly as wide as the skin over it, or it would catch the light at another angle and show as a line.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.91, 0.955, 1) + centre - (0, 0, 0.7 + 0.28 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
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
    chin = Loft([jaw_ring(0.25, 0.96, tongue=0.06), jaw_ring(1.6), jaw_ring(4.5, 1.03) - (0, 0.12, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, -1.9, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 6, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.009)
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
    """Eyes: a low eight-sided dome inside the ring of the fatty lid, on the flat of the cheek and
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
    return [(point, uv) for point, uv, _ in circle(1.16, 0.75)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Grey olive above, silver on the flanks, painted bright: a flank that faces east or west shows less than half of it.
GIRTH = [0.00, 0.07, 0.14, 0.21, 0.29, 0.40, 0.54, 0.74, 1.00]
BACK_TO_BELLY = (GIRTH, [(76, 82, 72), (86, 92, 80), (110, 116, 102), (152, 158, 144), (196, 202, 192), (226, 232, 228), (242, 246, 246), (252, 253, 253), (255, 255, 253)])
# The dark base of the scales, the net.
NET = (GIRTH, [(34, 38, 34), (38, 42, 37), (48, 53, 47), (72, 78, 72), (104, 111, 108), (140, 147, 147), (176, 183, 185), (228, 232, 233), (250, 250, 249)])
# The dusky middle of the scales; together they are the lengthwise stripes.
STRIPE = (GIRTH, [(56, 61, 53), (60, 65, 56), (72, 77, 68), (94, 100, 92), (110, 117, 113), (122, 130, 131), (144, 153, 157), (202, 210, 214), (250, 250, 249)])
# On the head by the corners of the rings instead of by girth: the dark crown ends where the cheek begins.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.85, 3.15, 3.60, 4.1, 5.2, 7.0],
                  [(70, 75, 64), (74, 79, 67), (84, 89, 76), (118, 122, 104), (170, 174, 160), (214, 219, 212), (240, 243, 240), (253, 253, 252), (255, 255, 254)])
MIDDLE_ROW = ([21.0, 40.0, 60.0, 86.0], [0.9, 0.9, 0.7, 0.1])       # the row that the others run beside
FIRST_SCALE = 21.4
COLUMNS = ((14, 8), (18, 7), (9, 6))            # scales along the flank and their length in texels: about 41
ROW = ([22.0, 45.0, 60.0, 72.0, 82.0], [1.85, 1.90, 1.62, 1.22, 1.08])   # distance of the rows of scales


def rows(d, ring, t):
    """Number of the scale row at a place, 0 in the middle of the flank and negative above it. The rows run
    parallel to each other and end one by one on back and belly, as they do on the fish."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = np.interp(points[:, 2], *MIDDLE_ROW)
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
    return rim, np.clip(1 - rim / size, 0, 1), v, j, i


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows(d, ring, t)
    rim, u, v, j, i = scales(xs, row)
    chance = paintkit.cell_random(i, j + 40, 5)
    base = np.full(xs.shape, 9)     # texels behind the edge of the scale before, under which this one comes out
    for back in (2, 1):
        _, _, _, other_j, other_i = scales(xs - back, row)
        base[(other_j != j) | (other_i != i)] = back

    colour = ramp(t, *BACK_TO_BELLY)
    # a cool blue sheen on the silver, a breath of brass on the upper scales, both in large soft patches
    colour = mix(colour, (190, 212, 232), 0.34 * step(0.30, 0.46, t) * step(0.86, 0.66, t) * (0.3 + 0.7 * noise(d / 12, t * 4, 8)))
    colour = mix(colour, (214, 204, 158), 0.26 * step(0.12, 0.22, t) * step(0.42, 0.30, t) * (0.3 + 0.7 * noise(d / 9 + 3, t * 5, 9)))
    colour *= (1 + 0.05 * (chance - 0.5) * step(1.0, 0.8, t))[..., None]
    # The rim of each scale shines, its base lies in shade.
    colour = mix(colour, (250, 252, 250), 0.34 * step(0.55, 0.85, u) * step(0.08, 0.26, t) * step(0.95, 0.75, t))
    colour = mix(colour, ramp(t, *NET), np.select([base == 1, base == 2], [0.42, 0.18], 0.0))
    # The stripes: dusky along the middle of each row, a little broken where the rim of a scale shines.
    off = np.abs(row - np.round(row))
    along = np.interp(d, [22, 30, 78, 86], [0.45, 1.0, 1.0, 0.55])
    down = np.interp(t, [0.0, 0.10, 0.22, 0.58, 0.72, 0.82], [0.35, 0.50, 0.86, 0.80, 0.34, 0.0])
    colour = mix(colour, ramp(t, *STRIPE), step(0.36, 0.16, off) * along * down * (0.62 + 0.38 * step(0.95, 0.60, u)))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.88, 0.95, 1.0, 1.03, 1.02, 1.00, 0.97, 0.98, 1.0])[..., None]
    colour *= (1 + 0.04 * (noise(d / 6, t * 7, 1) - 0.5))[..., None]
    colour *= (1 - 0.07 * step(4.1, 4.95, k) * (k < 5))[..., None]      # towards the belly, which turns from the light
    colour *= (1 - 0.05 * (k > 2) * step(3.0, 2.92, k))[..., None]
    # the end of the stalk stands steeper than the belly side before it; this evens the step out
    colour *= (1 - np.interp(k, [4.0, 4.02, 4.98, 5.0, 5.9, 6.1], [0.0, 0.05, 0.05, 0.10, 0.10, 0.0]) * (ring > FIRST_CAUDAL))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.20 * (t < 0.022) * ((d > SPINES_START) & (d < SPINES_END) | (d > DORSAL_START) & (d < DORSAL_END)) - 0.06 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    colour *= (1 - 0.08 * step(FIRST_CAUDAL - 0.05, FIRST_CAUDAL + 0.6, ring))[..., None]   # the last scales are dusky like the fin
    # the dark band of skin behind the gill cover
    colour *= (1 - 0.40 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 2.0) * (k < 6.4))[..., None]
    # the blue-black spot in the axil of the pectoral fin
    axil = np.hypot((d - 25.3) / 1.6, (y - 2.5) / 2.1)
    colour = mix(colour, (34, 42, 66), 0.88 * step(1.1, 0.70, axil + 0.2 * (noise(d * 1.4, y * 1.4, 17) - 0.5)) * (k > 2))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """A dusky flat crown, a silver cheek and a gill cover with a faint golden gleam, white below.
    Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) / 1.9, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), *HEAD_TO_THROAT)
    head *= (1 + 0.08 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    # scales cover the crown as far as the snout
    rim, u, v, j, i = scales(xs, rows(d, ring, t))
    head *= (1 + (0.10 * step(0.4, 0.9, u) - 0.12 * step(0.3, 0.1, u)) * step(6, 12, d) * step(3.0, 2.6, k))[..., None]

    # towards the nape the crown takes on the silver-edged tone of the back
    head = mix(head, ramp(t, *BACK_TO_BELLY) * 0.93, 0.75 * step(13, 21, d) * step(3.05, 2.8, k))

    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights, places = [-5.6, -4.4, -2.0, 1.0, 3.6, 6.4], [9.6, 12.4, 14.4, 14.8, 14.4, 13.6]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = (d > np.interp(y, heights, places)) & (y < 6.6)
    cheek = ~behind & (d > 5) & (y < 3.5)
    head *= (1 + cheek * sides * (0.06 * step(3.0, 0.8, np.hypot(d - 11.8, (y + 1.8) * 1.1)) - 0.14 * step(1.0, 0.2, crease)))[..., None]
    fade = step(5.8, 4.4, y)
    head = mix(head, (255, 255, 250), 0.45 * fade * behind * sides * step(0.2, 0.5, crease) * step(2.0, 0.8, crease))
    # dusky olive runs down behind the eye and over the top of the gill cover
    head = mix(head, (120, 122, 96), 0.45 * step(3.0, 0.8, np.hypot((d - 13.4) * 0.8, y - 4.0)) * step(2.6, 3.1, k))
    glow = step(4.2, 1.0, np.hypot(d - 18.2, (y - 1.8) * 0.9))
    head = mix(head, (232, 214, 142), 0.42 * glow * behind)
    sheen = np.round(step(0.45, 0.75, noise(block(d) / 1.7, block(y) / 1.7, 4)) * 3) / 3
    head = mix(head, (196, 214, 224), 0.30 * fade * behind * sheen * sides)
    head = mix(head, (120, 124, 118), 0.42 * sides * (crease < 0.18) * step(5.6, 5.0, y))
    # seam between gill cover and the bone below it
    seam, _ = paintkit.polyline_distance(d, y, [(14.2, -3.0), (17.4, -4.6), (20.2, -4.6)])
    head = mix(head, (176, 180, 178), 0.40 * (seam < 0.15) * sides)
    # pale skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, (236, 238, 234), 0.60 * (ring > GILL_RING - 0.10) * (k > 2.6) * (k < 6.7))
    head = mix(head, (118, 122, 118), 0.42 * (np.abs(ring - GILL_RING + 0.13) < 0.024) * (k > 2.6) * (k < 6.4))

    # Thin pale lips, a dusky snout, two nostrils between lip and eye.
    cleft = mouth(np.where(ring < CORNER_RING, np.interp(ring, [0, 1, 2], [0.0, 1.2, MOUTH_CORNER]), d))     # the lips are swept back, their height is not
    head = mix(head, (112, 114, 100), 0.50 * step(6.0, 2.0, d) * (y > cleft) * step(4.0, 2.8, k))
    height = np.interp(d, [0.4, 2.6, 4.2, 5.0], [0.62, 0.66, 0.55, 0.2])
    front = (y > cleft - 0.4) & (d < 5.0) & (k > 2.2)
    lip = front & (y < cleft + height)
    fold = front & ~lip & (y < cleft + height + 0.30)
    head = mix(head, (216, 203, 190), 0.85 * lip)
    head = mix(head, (84, 86, 78), 0.28 * fold * step(1.2, 2.2, d))
    head = mix(head, (92, 72, 68), 0.80 * (d < 4.5) * (y > cleft - 0.7) * (y < cleft + 0.12) * (k > 3))
    for at, across in ((4.3, 2.62), (5.4, 2.70)):
        head = mix(head, (36, 40, 38), 0.80 * (np.hypot((d - at) / 0.36, (k - across) / 0.16) < 1))
    # behind the corner of the mouth the white of the lower jaw runs on
    return mix(head, (246, 248, 246), 0.6 * step(8.0, 5.0, d) * step(0.2, -0.5, y - mouth(np.minimum(d, 5.2))) * (ring >= CORNER_RING))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.7, 2.0, 3.0, 4.0], [(230, 212, 203), (234, 226, 220), (243, 243, 240), (252, 252, 250), (255, 255, 254)])
    colour = mix(colour, (150, 146, 138), 0.22 * (np.abs(k - 1.62) < 0.12) * step(1.0, 1.6, d))      # fold under the lower lip
    colour *= (1 + 0.03 * (noise(d * 0.7, k * 5, 6) - 0.5))[..., None]
    # the lip goes round the tip of the jaw; duskier there, for the front of the chin looks into the light
    colour = mix(colour, (190, 188, 182), 0.85 * step(3.0, 1.9, d))
    colour = mix(colour, (170, 158, 148), 0.85 * step(3.0, 1.9, d) * step(3.2, 2.2, k))
    return mix(colour, (112, 88, 82), 0.45 * (k < 1.10))


def paint_eye(attrs):
    """A pale golden iris. The clear, fatty lid covers it before and behind and leaves an upright slit; it shows
    as a pale film there and as a broad, greyish ring round the eye."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.3, 0.35, 0.9], [(246, 240, 196), (236, 222, 146), (206, 190, 116), (124, 118, 84)])
    colour = np.where(((radius > 0.50) & (radius < 0.64))[..., None], (252, 246, 208), colour)
    colour = np.where((radius <= 0.51)[..., None], (10, 12, 18), colour)
    colour = mix(colour, (214, 222, 218), 0.72 * step(0.60, 0.70, np.abs(a) + 0.12 * b * b))
    colour = np.where((radius > 0.95)[..., None], (74, 80, 76), colour)
    lid = ramp(b, [-1.4, -0.5, 0.4, 1.3], [(240, 243, 240), (222, 227, 222), (178, 184, 174), (112, 117, 102)])
    lid = mix(lid, (104, 110, 102), 0.40 * step(1.30, 1.40, radius))
    colour = np.where((radius > 1.06)[..., None], lid, colour)
    return np.where((np.maximum(np.abs(a + 0.19), np.abs(b - 0.21)) < 0.10)[..., None], (250, 250, 248), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < thickness
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * (lines | twig))


THIN = 0.12   # half the thickness of a drawn ray


def cut(m, dip=0.02):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_spines(m):
    """Four pale spines and a thin dusky membrane, cut out between their tips."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(150, 154, 138), (136, 141, 128), (108, 113, 104)])
    colour *= (1 + 0.07 * (noise(m.position * 14, m.along * 5, 21) - 0.5) - 0.16 * step(0.13, 0.0, m.along))[..., None]
    spines = (m.ray < np.interp(m.along, [0.0, 1.0], [0.24, 0.13])) & (m.along <= 1.0) & (m.position < 0.80)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.8, 1.0], [(196, 200, 186), (184, 188, 176), (140, 145, 136)]), colour)
    return colour, (m.inside & (m.along <= 1 - 0.16 * np.sin(np.pi * m.across) * np.where(m.cell == 3, 0.4, 1.0))) | spines


def paint_dorsal(m):
    """Dusky, paler and yellowish at the base."""
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(166, 168, 146), (150, 153, 136), (130, 134, 123), (96, 101, 96)])
    colour *= (1 + 0.07 * (noise(m.position * 34, m.along * 5, 7) - 0.5) - 0.16 * step(0.14, 0.0, m.along))[..., None]
    return rays_of(m, colour, (86, 90, 82), THIN, 0.46, branch=0.6, first=1), cut(m)


def paint_anal(m):
    """Whitish grey, a little dusky towards its tip."""
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(250, 251, 248), (238, 240, 235), (220, 223, 216), (196, 200, 194)])
    colour *= (1 + 0.05 * (noise(m.position * 22, m.along * 5, 11) - 0.5))[..., None]
    return rays_of(m, colour, (172, 177, 172), THIN, 0.46, branch=0.6, first=2), cut(m)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(238, 240, 236), (228, 231, 227), (214, 218, 213), (196, 200, 195)])
    colour *= (1 + 0.05 * (noise(m.position * 24, m.along * 5, 12) - 0.5))[..., None]
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return 0.74 * rays_of(m, colour, (168, 173, 168), THIN, 0.42, branch=0.6, first=1), cut(m, 0.02)


def paint_caudal(m):
    """Yellowish grey, dusky towards the hind edge, which is blackish."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 0.86, 1.0], [(208, 210, 196), (190, 190, 162), (172, 171, 140), (134, 134, 114), (72, 75, 70)])
    colour *= (1 + 0.07 * (noise(m.position * 44, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.24 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    colour *= (1 - 0.18 * step(0.88, 0.98, np.abs(m.position * 2 - 1)))[..., None]
    return colour, cut(m, 0.02)


def paint_pectoral(m):
    """Yellowish grey with a dusky upper edge; blue-black where it leaves the body."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(172, 169, 142), (166, 164, 138), (154, 153, 132), (134, 134, 118)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (112, 111, 94), THIN, 0.32, branch=2, first=1)
    colour = np.where(((m.ray < 0.24) & (m.cell + m.across < 0.45))[..., None], (112, 112, 94), colour)
    colour = mix(colour, (36, 44, 66), 0.85 * step(0.17, 0.08, m.along + 0.05 * m.position + 0.04 * paintkit.cell_random(m.cell, 0, 44)))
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
    for name, plain in (("mouth", (150, 116, 108)), ("gills", (120, 118, 112))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.66 + 0.30 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    painters = {"dorsal_1": paint_spines, "dorsal_2": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, spines, soft):
    """Lowers the dorsal fins to a share of their height. The slope of the base flattens with the fin, so it is
    turned by the difference and its base stays on the back."""
    for bone, height, fall in (("dorsal_fin_1", spines, slope(SPINES_START, SPINES_END)), ("dorsal_fin_2", soft, slope(DORSAL_START, DORSAL_END))):
        turn = np.degrees(fall - np.arctan(height * np.tan(fall)))
        clip.hold(bone, "scale", (1, height, 1)).hold(bone, "rotation", (-turn, 0, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins stand out and scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 40)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.8, 50), ("tail", 3.2, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 14 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    fold_dorsal(idle, 0.80, 0.95)
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, 0.8 lengths a second at two tail beats: the thick trunk stays stiff, the broad tail drives. The spines lie low.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.8, 50), ("tail", 9.0, 105), ("caudal_fin", 12.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (8 + 3 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    fold_dorsal(swim, 0.45, 0.85)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fins folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -2.8, 0), ("rear", 8.0, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 18, 0))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 12, sign * 10))
    fold_dorsal(dart, 0.16, 0.50)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.1, 26)
    ground = (OUTLINE.columns["w"].max() - (1.2 - LOWEST)) * UNIT - 0.2

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 0.46 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -15), ("tail", -18), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
    fold_dorsal(flop, 0.35, 0.60)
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
