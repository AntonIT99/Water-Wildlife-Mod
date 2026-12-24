"""Golden grey mullet (Chelon auratus, long known as Liza aurata): model, texture and animations.

    python tools/species/golden_grey_mullet.py            writes the three asset files
    python tools/species/golden_grey_mullet.py --layout   writes a texture that shows the layout instead

A slender mullet of clear coasts, 32 cm total length at real size: 16 units to the block, so 5.12 units
from the snout to the tips of the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above
the line from the snout to the middle of the tail, `x` to the right. Only `finish` turns that into units.
Proportions are averaged from photographs of living and fresh fish from the side: the gill cover ends at 20.5 %,
the body is 18 % deep, four spines stand at 43 %, the soft dorsal fin at 62 % and the anal fin a little before it
at 58.5 %; the tail is forked to 92.5 %. From above the fish is a spindle 13 % wide with a broad, round snout.
What sets it apart from other mullets is the golden spot on the gill cover, the thin upper lip and an eye
without a fatty lid.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "golden_grey_mullet"
WIDTH, HEIGHT = 256, 192
UNIT = 5.12 / 100   # units of the game to one percent of the length
DENSITY = 2.80      # texels to one percent: a texel is about eleven tenths of a millimetre of fish
EYE_DENSITY = 4.4

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.9, -1.45, 2.5),
    (1.0, 1.75, -2.0, 3.3),
    (3.4, 3.2, -3.05, 4.25),
    (6.5, 4.6, -4.15, 5.0),
    (11.5, 6.2, -5.5, 5.8),
    (15.0, 7.0, -6.2, 6.15),
    (20.0, 7.9, -7.2, 6.4),
    (29.0, 8.95, -8.6, 6.6),
    (39.0, 9.2, -9.0, 6.4),
    (50.0, 8.6, -8.5, 5.6),
    (58.0, 7.5, -7.4, 4.7),
    (66.0, 5.9, -5.7, 3.6),
    (73.0, 4.6, -4.4, 2.6),
    (83.0, 3.8, -3.9, 1.4),
    (87.0, 3.9, -4.0, 1.2),
])
LOWEST = -9.0                     # the belly, which floats at 0.2 units
MOUTH_CORNER = 3.4
JOINTS = (50.0, 73.0, 83.0)       # body | rear | tail | caudal fin
AXIS = -0.05                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. The game shades each facet by its one normal: the flank leans to the
# light down to its middle, so that the silver does not turn grey, and the belly tucks under in two steps.
BODY_SHAPE = [(0.40, 0.030), (0.73, 0.120), (0.89, 0.270), (1.00, 0.62), (0.88, 0.810), (0.54, 0.950)]
REAR_SHAPE = [(0.40, 0.034), (0.72, 0.130), (0.88, 0.275), (1.00, 0.61), (0.89, 0.800), (0.55, 0.945)]
TAIL_SHAPE = [(0.46, 0.05), (0.78, 0.17), (0.92, 0.32), (1.00, 0.58), (0.91, 0.76), (0.58, 0.91)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.10, 0.28, 0.40, 0.40, 0.26, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet, falling gently towards its corners."""
    return -0.35 - d * 1.35 / MOUTH_CORNER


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
                     (0.6 * w, m - 0.05, d), (0.3 * w, m - 0.08, d), (0, m - 0.08, d)])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 2.4], [1.25, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    # A low, flattened crown that turns down to the cheek above the eye.
    corner = section(MOUTH_CORNER, [(0.46, 0.015), (0.82, 0.075), (0.98, 0.215), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([11.6, 11.6, 11.6, 11.5, 11.2, 10.6, 9.4, 8.4], [(0.44, 0.022), (0.79, 0.090), (0.965, 0.215), (1.0, 0.64), (0.88, 0.82), (0.52, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    eye = section([6.8, 6.8, 6.8, 6.8, 6.8, 6.4, 5.8, 5.4], [(0.45, 0.014), (0.82, 0.075), (0.98, 0.200), (1.0, 0.64), (0.88, 0.82), (0.52, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (6.8 - MOUTH_CORNER) / (cheek[k][2] - MOUTH_CORNER)
    gill = section([16.6, 16.9, 18.0, 19.7, 20.6, 19.4, 16.0, 13.0], [(0.42, 0.028), (0.75, 0.110), (0.92, 0.250), (1.0, 0.62), (0.89, 0.81), (0.55, 0.95)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.12, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.98
    fork[:, 2] += (3.0, 3.8, 4.7, 5.3, 5.5, 5.0, 4.0, 3.0)
    return [
        snout(0.0, [(0.50, 0.07), (0.86, 0.26), (1.00, 0.62)]),
        snout(1.0, [(0.48, 0.04), (0.85, 0.17), (0.99, 0.48)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([29.0, 29.0, 29.0, 29.2, 29.6, 29.4, 27.4, 26.0], BODY_SHAPE),
        section(39.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(58.0, REAR_SHAPE),
        section(66.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 9, 12, 13
EYE = dict(d=6.3, y=0.65, radius=1.80)
EYE_RIM = 1.18    # the foot of the dome: a narrow rim of skin round the eye
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 82), "dorsal_1": (60, 82), "dorsal_2": (106, 82), "anal": (154, 82), "eye": (206, 82),
          "pectoral": (60, 128), "pelvic": (112, 128), "jaw": (160, 128), "mouth": (206, 110), "gills": (216, 110)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SPINES_START, SPINES_END = 43.0, 49.2
DORSAL_START, DORSAL_END = 62.0, 70.0
ANAL_START, ANAL_END = 58.5, 68.5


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
    dorsal_1 = lean([SPINES_START, 44.0, 45.1, 46.5, SPINES_END], [9.6, 9.3, 7.9, 5.4, 1.0], [30, 38, 47, 56, 68])
    # One spine and eight rays with a hollow edge.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.7], np.linspace(DORSAL_START + 1.8, DORSAL_END, 7)])
    dorsal_2 = lean(bases, [5.4, 9.2, 8.8, 7.2, 5.9, 4.9, 4.3, 3.9, 3.9], [38, 42, 46, 49, 52, 55, 58, 61, 66])
    # Three spines and nine rays, longer at the base than the fin above it and as hollow.
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.5, ANAL_START + 1.1], np.linspace(ANAL_START + 2.1, ANAL_END, 9)])
    anal = lean(bases, [2.8, 5.8, 8.8, 9.4, 8.5, 7.1, 6.0, 5.2, 4.6, 4.2, 4.0, 4.0], [42, 45, 46, 47, 49, 51, 53, 55, 57, 60, 63, 67], down=True)

    # Tail fin: clearly forked, the lobes slender and pointed, the hind edge gently curved.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0], [92.3, 92.5, 93.5, 95.2, 97.2, 98.9, 100.0, 99.2])
    wide = np.interp(share, [0, 0.12, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0], [0, 1.3, 3.8, 6.9, 9.8, 11.8, 13.0, 13.2])
    caudal = [((83.6 + 1.5 * (1 - s), AXIS + 3.95 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [4.2, 5.8, 8.2, 11.0, 13.4, 14.6, 14.7, 13.4])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-36, -13, 3]))
        base = np.array([0.3 * t, 1.4 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 7):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [5.0, 6.8, 8.6, 9.9, 10.0, 9.0])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-36, -10, 9]))
        base = np.array([0.0, 1.1 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 2, 4], pad=0.5, embed=1.3),
        "dorsal_2": Fin(dorsal_2, [0, 1, 4, 8], pad=0.5, embed=1.3),
        "anal": Fin(anal, [0, 3, 6, 11], pad=0.5, embed=1.3),
        "caudal": Fin(caudal, [0, 2, 6, 10, 14, 18, 20], pad=0.3, embed=1.3),
        "pectoral": Fin(pectoral, [0, 2, 6, 12], pad=0.5, embed=1.2),
        "pelvic": Fin(pelvic, [0, 2, 4, 6], pad=0.5, embed=1.2),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.0, 2.7, 21.9])
PECTORAL_ALONG = unit([0.42, -0.05, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.50, 1, -0.1]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.2, -8.3, 32.6])
PELVIC_ALONG = unit([0.34, -0.42, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, 0.5, 50))
    body = model.bone("body", "root", (0, 0.5, 33))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, -1.6, 3.7))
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

    # Front of the snout, down to the thin upper lip.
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

    # Lower jaw: a small wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.4):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, d), (lip[0], lip[1] - 0.05, d), *below], d)
    chin = Loft([jaw_ring(0.2, 0.96, tongue=0.05), jaw_ring(1.2, tongue=0.25), jaw_ring(3.7, 1.03) - (0, 0.10, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, -1.6, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 4, 0) + chin_corner for j in corners], outward=(0, 0, -1),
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
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    Returns a flat square that stands for the right one from afar."""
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

    foot, dome = circle(EYE_RIM, -0.12), circle(0.80, 0.42)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.00, 0.70)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# Olive grey with a cool tinge above, silver on the flanks, painted bright: a flank that faces east or west shows
# only half of it.
GIRTH = [0.00, 0.08, 0.16, 0.24, 0.31, 0.40, 0.54, 0.72, 1.00]
BACK_TO_BELLY = (GIRTH, [(87, 98, 88), (95, 106, 93), (114, 124, 107), (156, 164, 146), (210, 214, 200), (240, 243, 238), (250, 252, 252), (254, 255, 255), (255, 255, 253)])
STRIPE = (GIRTH, [(66, 78, 72), (72, 83, 75), (86, 96, 84), (112, 118, 100), (134, 138, 120), (150, 154, 142), (168, 173, 168), (206, 210, 210), (250, 250, 249)])
# On the head by the corners of the rings instead of by girth: the olive crown ends above the eye.
HEAD_TO_THROAT = ([0.0, 1.0, 2.0, 2.8, 3.10, 3.50, 4.1, 5.2, 7.0],
                  [(90, 98, 84), (95, 103, 87), (108, 115, 96), (142, 148, 124), (190, 196, 178), (232, 236, 230), (250, 252, 250), (254, 255, 254), (255, 255, 254)])
MIDDLE_ROW = ([18.0, 40.0, 60.0, 87.0], [0.9, 0.7, 0.4, -0.05])      # the row that the others run beside
ROW = ([20.0, 42.0, 58.0, 73.0, 84.0], [1.95, 2.00, 1.72, 1.36, 1.25])   # distance of the rows of scales
FIRST_SCALE, SCALE = 18.0, 4                    # where the scales begin and their length in texels: about 44
GOLD = dict(d=15.9, y=1.75, length=1.85, height=1.45)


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
    """How far each texel lies from the front of its scale, in whole texels, and the numbers of its scale.
    Neighbouring rows are set off by half a scale; at its corners a scale begins one texel later."""
    j = np.round(row)
    off = np.abs(row - j)
    x = xs - int(LAYOUT["skin"][0] + FIRST_SCALE * DENSITY) + (SCALE // 2) * (j % 2).astype(int) + (off > 0.30)
    return x % SCALE, x // SCALE, j, off


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows(d, ring, t)
    place, i, j, off = scales(xs, row)

    colour = ramp(t, *BACK_TO_BELLY)
    # a cool sheen on the lower silver, a faint golden one along the upper flank, both in large soft patches
    colour = mix(colour, (196, 218, 236), 0.30 * step(0.42, 0.52, t) * step(0.90, 0.70, t) * (0.3 + 0.7 * noise(d / 12, t * 4, 8)))
    colour = mix(colour, (236, 214, 140), 0.30 * step(0.20, 0.30, t) * step(0.50, 0.38, t) * (0.45 + 0.55 * noise(d / 10 + 3, t * 4, 9)))
    colour *= (1 + 0.05 * (paintkit.cell_random(i, j + 40, 5) - 0.5) * step(0.9, 0.7, t))[..., None]
    # The stripes: a steady dusky line along the middle of each row, a shade lighter at the joint of two scales.
    # They keep one strength along the body, so that they do not flicker at a distance.
    along = np.interp(d, [19, 27, 80, 87], [0.35, 1.0, 1.0, 0.6])
    down = np.interp(row, [-6.5, -4.5, -3.5, -2, 1.4, 2.4, 3.4, 4.2], [0.25, 0.45, 0.75, 0.95, 0.90, 0.62, 0.28, 0.0])
    colour = mix(colour, ramp(t, *STRIPE), step(0.38, 0.16, off) * along * down * np.where(place == 0, 0.72, 1.0))
    # The net of the scales is plain on the dark back and hardly there on the silver.
    net = np.interp(t, [0.0, 0.20, 0.34, 0.75, 0.95], [0.15, 0.13, 0.055, 0.035, 0.0])
    colour *= (1 - net * (place == 0) + 0.6 * net * (place == SCALE - 1))[..., None]
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.82, 0.92, 1.0], [0.88, 0.95, 1.0, 1.02, 1.02, 1.00, 0.98, 0.98, 1.0])[..., None]
    colour *= (1 + 0.03 * (noise(d / 6, t * 7, 1) - 0.5))[..., None]
    colour *= (1 - 0.05 * step(4.1, 4.95, k) * (k < 5))[..., None]      # towards the belly, which turns from the light
    # a dark line where the fins stand on the body
    colour *= (1 - 0.18 * (t < 0.03) * ((d > SPINES_START) & (d < SPINES_END) | (d > DORSAL_START) & (d < DORSAL_END)) - 0.06 * (t > 0.98) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    colour *= (1 - 0.07 * step(FIRST_CAUDAL - 0.05, FIRST_CAUDAL + 0.6, ring) * step(0.2, 0.4, t))[..., None]   # the last scales are dusky like the fin
    # the shaded skin behind the gill cover, and the warm one in the axil of the pectoral fin
    colour *= (1 - 0.30 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 2.0) * (k < 6.4))[..., None]
    axil = np.hypot((d - 22.2) / 1.5, (y - 2.6) / 1.7)
    colour = mix(colour, (150, 116, 92), 0.55 * step(1.1, 0.6, axil) * (k > 2))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def golden_spot(d, y):
    """The mark of the species: one sharply bounded, slightly ragged golden spot on the gill cover. Below 1 inside."""
    a, b = (d - GOLD["d"]) / GOLD["length"], (y - GOLD["y"]) / GOLD["height"]
    angle = np.arctan2(b, a)
    return np.hypot(a, b) / (1 + 0.10 * np.sin(3 * angle + 0.7) + 0.05 * np.sin(5 * angle))


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """An olive crown, a silver cheek and gill cover with the golden spot, white below."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) / 1.9, block(t) * 11, 2)
    head = ramp(k + 0.28 * (fleck - 0.5), *HEAD_TO_THROAT)
    head *= (1 + 0.07 * (fleck - 0.5))[..., None]
    # scales cover the crown as far as the eyes
    place, _, _, _ = scales(xs, rows(d, ring, t))
    head *= (1 + (0.05 * (place == SCALE - 1) - 0.09 * (place == 0)) * step(5, 10, d) * step(3.0, 2.6, k))[..., None]
    # towards the nape the crown takes on the tone of the back
    head = mix(head, ramp(t, *BACK_TO_BELLY), step(8, 18, d) * step(3.10, 2.8, k))

    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights, places = [-5.0, -3.9, -1.8, 0.8, 3.0, 5.2], [8.2, 10.4, 12.0, 12.3, 12.0, 11.4]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = (d > np.interp(y, heights, places)) & (y < 5.4)
    cheek = ~behind & (d > 4) & (y < 3.0)
    head *= (1 - cheek * sides * 0.09 * step(1.1, 0.2, crease))[..., None]
    head = mix(head, (255, 255, 252), 0.55 * step(4.8, 3.6, y) * behind * sides * step(0.1, 0.5, crease) * step(2.2, 0.9, crease))
    head = mix(head, (128, 134, 126), 0.36 * sides * (crease < 0.20) * step(4.6, 4.0, y))
    # faint blue and brass gleams on cheek and gill cover
    sheen = np.round(step(0.45, 0.75, noise(block(d) / 1.8, block(y) / 1.8, 4)) * 3) / 3
    head = mix(head, (194, 216, 228), 0.28 * sheen * sides * step(3.0, 3.5, k) * (d > 8.5))
    head = mix(head, (232, 210, 140), 0.26 * step(1.8, 0.7, np.hypot((d - 9.9) * 0.9, y + 1.0)) * sides)
    # pale skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, (244, 246, 243), 0.60 * (ring > GILL_RING - 0.12) * (k > 2.6) * (k < 6.7))
    head = mix(head, (126, 132, 128), 0.34 * (np.abs(ring - GILL_RING + 0.155) < 0.03) * (k > 2.6) * (k < 6.4))
    # The golden spot on a bright ground, which carries it also where the flank lies in shade.
    spot = golden_spot(d, y)
    head = mix(head, (250, 250, 238), 0.60 * step(1.75, 1.15, spot))
    gold = ramp(spot, [0.0, 0.55, 1.0], [(255, 208, 12), (255, 200, 6), (248, 184, 10)])
    head = np.where((spot < 1.0)[..., None], gold, head)

    # A thin, pale upper lip, an olive snout, two nostrils between lip and eye.
    cleft = mouth(np.where(ring < CORNER_RING, np.interp(ring, [0, 1, 2], [0.0, 1.0, MOUTH_CORNER]), d))     # the lips are swept back, their height is not
    front = (y > cleft - 0.4) & (d < 4.2) & (k > 2.2)
    head = mix(head, (128, 130, 110), 0.40 * step(4.6, 1.6, d) * (y > cleft) * step(4.0, 2.8, k))
    head = mix(head, (240, 222, 214), 0.90 * (front & (y < cleft + 0.52)))
    head = mix(head, (120, 88, 82), 0.70 * (d < 3.7) * (y > cleft - 0.6) * (y < cleft + 0.10) * (k > 3))
    for at, across in ((3.3, 2.62), (4.3, 2.70)):
        head = mix(head, (48, 52, 46), 0.75 * (np.hypot((d - at) / 0.30, (k - across) / 0.17) < 1))
    # behind the corner of the mouth the white of the lower jaw runs on
    return mix(head, (250, 251, 249), 0.6 * step(6.8, 4.2, d) * step(0.2, -0.5, y - mouth(np.minimum(d, 4.2))) * (ring >= CORNER_RING))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.7, 2.0, 3.0, 4.0], [(240, 224, 217), (243, 236, 231), (248, 248, 246), (254, 254, 252), (255, 255, 254)])
    colour = mix(colour, (226, 214, 208), 0.7 * step(2.0, 1.2, d))     # the front of the chin looks into the light
    return mix(colour, (140, 108, 100), 0.45 * (k < 1.14))


def paint_eye(attrs):
    """A silvery white iris with a yellow upper rim and a round pupil; no fatty lid lies over it."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.45, 0.85], [(255, 255, 250), (252, 250, 236), (244, 230, 170), (214, 188, 96)])
    colour = np.where((radius < 0.50)[..., None], (10, 12, 18), colour)
    rim = ramp(b, [-1.1, -0.2, 0.5, 1.1], [(206, 210, 204), (176, 181, 172), (134, 138, 120), (98, 104, 88)])
    colour = np.where((radius > 0.96)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.19), np.abs(b - 0.21)) < 0.13)[..., None], (250, 250, 248), colour)


THIN = 0.18   # half the thickness of a drawn ray


def rays_of(m, colour, ray_colour, strength=1.0, first=0):
    """Draws the rays over a membrane."""
    return mix(colour, ray_colour, strength * ((m.ray < THIN) & (m.cell + m.across >= first - 0.3)))


def cut(m, dip=0.02):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_spines(m):
    """Four pale spines and a thin greyish membrane, cut out between their tips."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(150, 158, 148), (142, 150, 142), (118, 126, 122)])
    colour *= (1 - 0.14 * step(0.13, 0.0, m.along))[..., None]
    spines = (m.ray < np.interp(m.along, [0.0, 1.0], [0.28, 0.20])) & (m.along <= 1.0) & (m.position < 0.80)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.8, 1.0], [(206, 211, 202), (196, 202, 194), (156, 163, 156)]), colour)
    return colour, (m.inside & (m.along <= 1 - 0.16 * np.sin(np.pi * m.across) * np.where(m.cell == 3, 0.4, 1.0))) | spines


def paint_dorsal(m):
    """Pale grey, a little dusky at the edge."""
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(176, 182, 168), (164, 171, 162), (144, 152, 148), (112, 120, 120)])
    colour *= (1 + 0.05 * (noise(m.position * 18, m.along * 4, 7) - 0.5) - 0.14 * step(0.14, 0.0, m.along))[..., None]
    return rays_of(m, colour, (108, 116, 112), 0.42, first=1), cut(m)


def paint_anal(m):
    """Whitish."""
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(253, 254, 252), (244, 246, 243), (230, 234, 231), (210, 215, 213)])
    return rays_of(m, colour, (190, 196, 194), 0.45, first=2), cut(m)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(244, 246, 243), (236, 239, 236), (224, 228, 225), (208, 213, 210)])
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return 0.76 * rays_of(m, colour, (182, 188, 185), 0.42, first=1), cut(m)


def paint_caudal(m):
    """Bluish grey, a little darker along the hind edge."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 0.84, 1.0], [(216, 221, 214), (196, 203, 198), (176, 184, 182), (142, 151, 153), (84, 92, 98)])
    colour *= (1 + 0.05 * (noise(m.position * 24, m.along * 5, 13) - 0.5))[..., None]
    colour *= (1 - 0.10 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    colour *= (1 - 0.14 * step(0.88, 0.98, np.abs(m.position * 2 - 1)))[..., None]
    return colour, cut(m)


def paint_pectoral(m):
    """Pale grey with a breath of yellow, dusky along the upper edge."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(196, 192, 166), (188, 188, 168), (178, 181, 168), (160, 165, 156)])
    colour = rays_of(m, colour, (134, 137, 122), 0.36, first=1)
    colour = np.where(((m.ray < 0.30) & (m.cell + m.across < 0.45))[..., None], (124, 128, 114), colour)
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
    for name, plain in (("mouth", (168, 128, 120)), ("gills", (134, 134, 128))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 2, 0, 31)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.62 + 0.34 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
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
    idle = animkit.Clip(2.6, 40)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.0, 50), ("tail", 3.4, 100), ("caudal_fin", 4.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-13 + 14 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    fold_dorsal(idle, 0.80, 0.95)
    idle.track("root", "position", lambda phase: (0, 0.035 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, 0.9 lengths a second at two tail beats: a slender fish that bends a little more than its stouter kin.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.2, 50), ("tail", 9.5, 105), ("caudal_fin", 12.5, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (9 + 3 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    fold_dorsal(swim, 0.40, 0.85)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fins folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 50), ("tail", 15.5, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, 0))
        dart.hold(f"pelvic_{side}", "rotation", (17, sign * 12, sign * 10))
    fold_dorsal(dart, 0.16, 0.50)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 26)
    ground = (OUTLINE.columns["w"].max() - (0.5 - LOWEST)) * UNIT - 0.2

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 0.30 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -16), ("tail", -18), ("caudal_fin", -18)):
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
