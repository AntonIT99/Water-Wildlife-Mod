"""Pacific four-eyed fish (Anableps dowei): model, texture and animations.

    python tools/species/pacific_four_eyed_fish.py            writes the three asset files
    python tools/species/pacific_four_eyed_fish.py --layout   writes a texture that shows the layout instead

A fish of the surface of lagoons and river mouths from southern Mexico to Nicaragua, 22 cm total length at real size:
16 units to the block, so 3.52 units from the snout to the tip of the tail.

Everything here is authored in percent of the total length: `d` behind the tip of the snout, `y` above the
straight line of the back, `x` to the right. Only `finish` turns that into units.
Proportions are measured on photographs of living and fresh fish: the gill cover ends at 22 %, the body is 14 % deep and
13 % wide, the pelvic fins sit at 48.5 %, the anal fin at 60 to 63.5 %, the small dorsal fin behind it at 69 to 74.5 %.
The eyes stand on the upper edges of the flat head, half of them above it, and look sideways.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import mix, noise, ramp, step

NAME = "pacific_four_eyed_fish"
WIDTH, HEIGHT = 512, 256
UNIT = 3.52 / 100   # units of the game to one percent of the length
DENSITY = 4.4       # texels to one percent: a texel is half a millimetre of fish
EYE_DENSITY = 6.6

# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, -2.0, -4.1, 2.5),
    (1.6, -1.4, -4.7, 3.2),
    (4.5, -0.85, -5.8, 3.7),
    (7.5, -0.45, -6.5, 4.5),
    (12.0, -0.05, -7.5, 5.4),
    (17.0, 0.12, -8.8, 6.1),
    (22.0, 0.25, -10.6, 6.5),
    (28.0, 0.35, -12.3, 6.6),
    (35.0, 0.4, -13.35, 6.45),
    (42.0, 0.4, -13.5, 6.15),
    (48.0, 0.35, -13.0, 5.8),
    (52.0, 0.3, -12.4, 5.5),
    (59.0, 0.15, -10.6, 4.8),
    (64.0, -0.05, -9.1, 4.2),
    (69.0, -0.35, -8.5, 3.7),
    (75.0, -1.05, -8.3, 3.0),
    (80.0, -1.6, -8.2, 2.4),
    (85.5, -1.8, -8.5, 1.75),
    (89.0, -1.8, -8.5, 1.4),
])
LOWEST = -13.5                    # the belly, which floats at 0.2 units
MOUTH_CORNER = 4.5
JOINTS = (52.0, 75.0, 85.5)       # body | rear | tail | caudal fin
AXIS = -5.15                      # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. The trunk is almost a cylinder, a little flattened on the back.
BODY_SHAPE = [(0.46, 0.045), (0.79, 0.165), (0.940, 0.335), (1.00, 0.585), (0.92, 0.785), (0.57, 0.942)]
REAR_SHAPE = [(0.46, 0.050), (0.78, 0.175), (0.940, 0.345), (1.00, 0.585), (0.92, 0.775), (0.57, 0.935)]
TAIL_SHAPE = [(0.48, 0.06), (0.80, 0.19), (0.96, 0.35), (1.00, 0.52), (0.93, 0.70), (0.60, 0.89)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.0, 0.40, 0.40, 0.24, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: wide, below the tip of the snout, and turned down to its corners."""
    return -3.3 - d * 1.45 / MOUTH_CORNER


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
    """Sweeps the sides of the foremost rings back, so that the snout is a round shovel when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 3.4], [1.7, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    # The skull is flat from eye to eye and turns down to the cheek in a narrow edge.
    corner = section(MOUTH_CORNER, [(0.50, 0.010), (0.86, 0.060), (0.985, 0.210), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    return [
        snout(0.0, [(0.52, 0.06), (0.88, 0.26), (1.00, 0.62)]),
        snout(1.6, [(0.51, 0.03), (0.87, 0.16), (0.99, 0.48)]),
        corner,
        section([7.6, 7.6, 7.6, 7.6, 7.6, 7.4, 7.0, 6.6], [(0.49, 0.010), (0.84, 0.070), (0.950, 0.215), (1.0, 0.64), (0.90, 0.84), (0.55, 0.965)]),
        section([13.0, 13.0, 13.0, 13.0, 12.8, 12.2, 11.2, 10.4], [(0.47, 0.018), (0.81, 0.090), (0.940, 0.235), (1.0, 0.62), (0.91, 0.82), (0.56, 0.96)]),
        section([17.8, 18.0, 19.2, 21.0, 22.0, 21.2, 18.0, 15.0], [(0.45, 0.032), (0.80, 0.130), (0.940, 0.290), (1.0, 0.60), (0.92, 0.795), (0.57, 0.945)]),
        None,
        section([29.0, 29.0, 29.0, 29.4, 29.8, 29.4, 28.0, 27.0], BODY_SHAPE),
        section(35.0, BODY_SHAPE),
        section(42.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(64.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        None,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 9, 12, 13


def all_rings():
    found = rings()
    gill = found[GILL_RING]
    found[GILL_RING + 1] = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.12, 0)], axis=1)
    # the scaly flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = AXIS + (fork[:, 1] - AXIS) * 0.98
    fork[:, 2] += (2.6, 3.4, 4.2, 5.0, 5.2, 4.6, 3.6, 2.6)
    found[-1] = fork
    return found


# The eye: a globe whose pole, the middle of the pupils, looks sideways and a little up and forward.
EYE_CENTRE = np.array([3.45, -0.10, 7.1])
EYE_RADII = np.array([2.05, 2.4, 2.4])
EYE_REACH = (30.0, 64.0, 100.0, 140.0)      # rings of the globe, in degrees from the pole
EYE_SIZE = int(np.ceil(np.radians(EYE_REACH[-1]) * 2 * 2.3 * EYE_DENSITY)) + 3

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (420, 2), "eye": (420, 80), "jaw": (420, 160), "mouth": (498, 160), "gills": (498, 170),
          "dorsal_2": (2, 130), "anal": (60, 130), "pelvic": (110, 130), "pectoral": (170, 130)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 69.0, 74.5
ANAL_START, ANAL_END = 60.0, 63.6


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
    dorsal = lean(np.linspace(DORSAL_START, DORSAL_END, 8), [2.4, 3.8, 4.6, 5.0, 5.0, 4.7, 4.2, 3.4], [42, 46, 50, 53, 56, 60, 65, 72])
    anal = lean(np.linspace(ANAL_START, ANAL_END, 9), [2.8, 4.4, 5.6, 6.2, 6.4, 6.3, 5.8, 5.0, 4.0], [40, 43, 46, 49, 52, 55, 59, 64, 70], down=True)

    # Tail fin: a rounded paddle on a broad base.
    caudal = []
    for t in np.linspace(-1, 1, 19):
        s = abs(t)
        far = np.interp(s, [0, 0.25, 0.5, 0.7, 0.85, 0.95, 1.0], [100.0, 99.8, 99.2, 98.1, 96.6, 94.9, 93.2])
        wide = np.interp(s, [0, 0.25, 0.5, 0.7, 0.85, 0.95, 1.0], [0, 1.50, 3.0, 4.15, 4.90, 5.25, 5.15])
        caudal.append(((86.0 + 1.2 * (1 - s), AXIS + 3.35 * t), (far, AXIS + np.sign(t) * wide)))

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.75, -0.4, 0.0, 0.4, 0.7, 0.9, 1], [5.2, 7.0, 9.4, 11.3, 12.4, 12.4, 11.6, 10.4])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-46, -12, 14]))
        base = np.array([0.3 * t, 1.75 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 8):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [4.4, 6.0, 7.4, 7.9, 7.4, 6.2])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-32, -6, 14]))
        base = np.array([0.0, 0.9 * t])
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    return {
        "dorsal_2": Fin(dorsal, [0, 2, 4, 7], pad=0.4, embed=1.3),
        "anal": Fin(anal, [0, 3, 5, 8], pad=0.4, embed=1.3),
        "caudal": Fin(caudal, [0, 2, 5, 9, 13, 16, 18], pad=0.3, embed=1.2),
        "pectoral": Fin(pectoral, [0, 2, 5, 8, 12], pad=0.4, embed=1.3),
        "pelvic": Fin(pelvic, [0, 2, 5, 7], pad=0.4, embed=1.2),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.05, -6.2, 23.2])
PECTORAL_ALONG = unit([0.52, -0.10, 0.85])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.42, 1, -0.1]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.7, -12.1, 48.6])
PELVIC_ALONG = unit([0.34, -0.22, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, 0.55, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, -6.5, 50))
    body = model.bone("body", "root", (0, -6.5, 32))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, -4.9, 4.9))
    model.bone("dorsal_fin_2", "rear", (0, float(top(DORSAL_START)), DORSAL_START))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), ANAL_START))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(all_rings(), DENSITY, anchor=WIDEST)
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
    def jaw_ring(d, scale=1.0, tongue=0.4):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, d), (lip[0], lip[1] - 0.06, d), *below], d)
    chin = Loft([jaw_ring(0.45, 0.95, tongue=0.06), jaw_ring(1.9), jaw_ring(4.8, 1.03) - (0, 0.10, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - mouth(MOUTH_CORNER)) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, -4.3, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0] + 6, 0) + chin_corner for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    add_eyes(body)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    pupils = globe((50,), 4, 45)[0]
    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=[(point, uv) for point, uv, _ in pupils], keep=("caudal",), without=("jaw",), tolerance=0.0105)
    # The eyes stand up from the head from afar too: four sides round the flat square of the pupils.
    inner, outer = globe((50, 125), 4, 45)
    for side in (1, -1):
        for j in range(4):
            quad = [inner[j], inner[(j + 1) % 4], outer[(j + 1) % 4], outer[j]]
            if j != 2:  # the lower one is hidden in the head
                model.far["body"].add([p * (side, 1, 1) for p, _, _ in quad], [uv for _, uv, _ in quad], inside=EYE_CENTRE * (side, 1, 1), island="eye", mirrored=True)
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


def globe(reach, corners, first):
    """Rings of points on the right eye, each with its place on the texture and in the eye: that is the angle from
    the pole, spread flat in all directions, `a` backwards and `b` upwards, in radians."""
    pole = unit([0.95, 0.16, -0.16])
    back = unit(np.array([0, 0, 1.0]) - pole * pole[2])
    up = np.cross(back, pole)
    up = up if up[1] > 0 else -up
    middle, found = np.array(LAYOUT["eye"]) + EYE_SIZE / 2, []
    for theta in np.radians(reach):
        ring = []
        for phi in np.radians(first + np.arange(corners) * 360 / corners):
            a, b = theta * np.cos(phi), theta * np.sin(phi)
            way = pole * np.cos(theta) + (back * np.cos(phi) + up * np.sin(phi)) * np.sin(theta)
            ring.append((EYE_CENTRE + EYE_RADII * way, middle + EYE_DENSITY * 2.3 * np.array([a, -b]), (a, b)))
        found.append(ring)
    return found


def buried(point):
    """Whether a point of the eye lies well inside the head."""
    x, y, d = point
    share = (top(d) - y) / (top(d) - bot(d))
    return share > 0.07 and x < half_width(d) * np.interp(share, [0.07, 0.22, 0.6], [0.80, 0.93, 0.97])


def add_eyes(body):
    circles = globe(EYE_REACH, 8, 22.5)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for inner, outer in zip(circles, circles[1:]) for j in range(8)]
    # Towards the other eye the globe is closed with the plain skin of its edge.
    spot = circles[-1][1][1]
    closed = [(point, spot + (0.3 * (j % 2), 0.3 * (j // 2 % 2)), None) for j, (point, _, _) in enumerate(circles[-1])]
    faces += [[circle[j] for j in quad] for circle in (circles[0], closed) for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for face in faces:
        if all(buried(point) for point, _, _ in face):
            continue
        for side in (1, -1):
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], inside=EYE_CENTRE * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face] if face[0][2] else None, mirrored=side < 0)


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The marks along the flank, as shares of the depth below the back: upper and lower edge of the cream stripe,
# lower edge of the dark band under it.
MARKS_AT = [22.0, 27.5, 33.0, 43.0, 48.0, 54.0, 59.0, 64.0, 69.0, 80.0, 86.0]
STRIPE_TOP = [0.245, 0.235, 0.225, 0.230, 0.240, 0.260, 0.305, 0.375, 0.395, 0.380, 0.400]
STRIPE_END = [0.300, 0.345, 0.385, 0.405, 0.415, 0.435, 0.470, 0.560, 0.605, 0.590, 0.600]
BAND_END = [0.420, 0.520, 0.590, 0.650, 0.670, 0.660, 0.670, 0.755, 0.790, 0.775, 0.770]

BACK = ([0.0, 0.08, 0.17, 0.25, 0.36], [(112, 97, 66), (106, 91, 62), (92, 78, 54), (76, 64, 47), (62, 52, 42)])
CREAM, BAND, PALE, WHITE = (255, 240, 186), (70, 57, 46), (252, 246, 214), (255, 255, 252)
SCALE_LONG, SCALE_HIGH = 5, 1.22     # of a scale: texels along the fish, percent of the length across


def across(d, ring, t):
    """Distance round the body from the middle of the cream stripe, in percent of the length, negative above it:
    the rows of scales run beside the stripe."""
    line, girth = [], []
    for points in all_rings():
        share, d_there = Loft.share(points), points[:, 2]
        height = top(d_there) - (np.interp(d_there, MARKS_AT, STRIPE_TOP) + np.interp(d_there, MARKS_AT, STRIPE_END)) / 2 * (top(d_there) - bot(d_there))
        line.append(np.interp(0.0, points[:, 1][::-1] - height[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))))
    index = np.arange(len(girth))
    return (t - np.interp(ring, index, line)) * np.interp(ring, index, girth)


def scales(xs, row):
    """Number of the row and of the scale a texel belongs to, and how far it lies from the scale's front (0) to its rear edge (1)."""
    j = np.round(row)
    place = xs + SCALE_LONG / 2 * (j % 2) - 1.6 * (1 - (2 * np.abs(row - j)) ** 2)
    i = np.floor(place / SCALE_LONG)
    return j, i, place / SCALE_LONG - i


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    j, i, u = scales(xs, across(d, ring, t) / SCALE_HIGH)
    chance = paintkit.cell_random(i, j + 40, 5)
    share = np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)
    # Whole scales are dark or light where two colours meet, which gives the edges their fine teeth.
    toothed = share + 0.026 * (chance - 0.5) + 0.018 * (u - 0.5)

    colour = ramp(t, *BACK)
    colour *= (1 + (0.16 * step(0.45, 0.9, u) - 0.10 * step(0.3, 0.0, u) + 0.08 * (chance - 0.5)) * step(0.0, 0.05, t))[..., None]
    upper, lower, end = (np.interp(d, MARKS_AT, marks) for marks in (STRIPE_TOP, STRIPE_END, BAND_END))
    below = ramp(share, [0.45, 0.62, 0.74, 0.88, 1.0], [PALE, PALE, (253, 251, 234), WHITE, WHITE])
    band = np.array(BAND) * (1 + 0.30 * step(0.5, 0.9, u) - 0.10 * step(0.3, 0.0, u) + 0.12 * (chance - 0.5))[..., None]
    # The band is close where it touches the stripe and breaks up into single scales towards the belly.
    depth = step(lower, end, share)
    strength = step(23.5, 31, d) * np.where(chance > np.interp(depth, [0.0, 0.55, 1.0], [-1, 0.05, 0.75]), 0.96, 0.96 - 0.62 * step(0.35, 0.9, depth))
    below = np.where((toothed < end)[..., None], mix(below, band, strength), below)
    stripe = np.array(CREAM) * (1 + 0.05 * (chance - 0.5) - 0.06 * step(0.25, 0.0, u))[..., None]
    colour = np.where((toothed > upper)[..., None], stripe, colour)
    colour = np.where((toothed > lower)[..., None], below, colour)
    # a silvery sheen between band and belly
    colour = mix(colour, (206, 212, 212), 0.42 * step(end, end + 0.04, share) * step(end + 0.18, end + 0.08, share) * noise(d / 7, t * 6, 8) * (k < 6))
    # The end of the stalk is dark all round, as the fin is.
    dark = ramp(t, [0.0, 0.3, 0.7, 1.0], [(92, 77, 56), (74, 61, 50), (82, 67, 56), (110, 92, 78)]) * (1 + 0.14 * (u - 0.5) + 0.10 * (chance - 0.5))[..., None]
    colour = mix(colour, dark, step(83.6, 85.2, d + 1.6 * (chance - 0.5)))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.34, 0.60, 0.80, 0.92, 1.0], [0.94, 0.98, 1.0, 1.02, 1.0, 0.96, 0.95, 0.97])[..., None]
    colour *= (1 + 0.05 * (noise(d / 6, t * 7, 1) - 0.5))[..., None]
    colour *= (1 - 0.22 * (t < 0.03) * (d > DORSAL_START) * (d < DORSAL_END) - 0.08 * (t > 0.98) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # the shadow behind the gill cover, and the dusky axil of the pectoral fin
    colour *= (1 - 0.32 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 2.0) * (k < 6.4))[..., None]
    axil = np.hypot((d - 23.9) / 1.6, (y + 6.2) / 2.3)
    colour = mix(colour, (92, 74, 66), 0.75 * step(1.1, 0.6, axil))
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """A flat brown crown that ends below the eye, a white and silver cheek, a gill cover with yellowish folds."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) / 1.5, block(t) * 13, 2)
    crown = ramp(np.minimum(t, np.interp(d, [9, 20], [0.16, 0.40])), *BACK)
    crown = mix(crown, (134, 126, 110), 0.55 * step(5.5, 1.5, d))          # the snout is greyer
    # scales cover the crown as far as the eyes
    j, i, u = scales(xs, across(d, ring, t) / SCALE_HIGH)
    crown *= (1 + step(9, 13, d) * (0.16 * step(0.45, 0.9, u) - 0.10 * step(0.3, 0.0, u) + 0.08 * (paintkit.cell_random(i, j + 40, 5) - 0.5)) * step(0.0, 0.05, t))[..., None]
    crown *= (1 + 0.16 * (fleck - 0.5) + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    low = np.interp(d, [2.0, 6.0, 8.0, 12.0, 17.0, 22.0], [-2.9, -2.6, -1.9, -2.0, -2.5, -2.9])
    face = ramp(k, [3.0, 3.6, 4.2, 5.2, 7.0], [(240, 236, 216), (252, 250, 238), (255, 254, 248), WHITE, WHITE])
    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek and gill cover: relief from soft light and shade.
    heights, places = [-8.0, -6.4, -4.4, -2.6], [11.2, 13.4, 14.4, 14.4]
    crease, _ = paintkit.polyline_distance(d, y, list(zip(places, heights)))
    behind = d > np.interp(y, heights, places)
    face *= (1 - 0.13 * sides * ~behind * step(1.1, 0.2, crease) - 0.05 * sides * ~behind * step(3.0, 1.0, np.hypot(d - 8.6, y + 5.4)))[..., None]
    face = mix(face, (150, 142, 122), 0.42 * sides * (crease < 0.16))
    face = mix(face, (238, 216, 140), 0.55 * sides * behind * step(2.6, 0.6, np.abs(d - 18.6 - 0.35 * (y + 5.0))) * step(-8.4, -7.0, y))
    face = mix(face, (198, 208, 206), 0.45 * sides * np.round(step(0.45, 0.75, noise(block(d) / 1.7, block(y) / 1.5, 4)) * 3) / 3)
    head = mix(face, crown, step(-0.22, 0.22, y - low + 0.9 * (fleck - 0.5)))
    # pale skin along the free edge of the gill cover with a dusky line before it
    head = mix(head, (250, 240, 204), 0.70 * (ring > GILL_RING - 0.09) * (k > 3.0) * (k < 6.7))
    head = mix(head, (120, 106, 86), 0.45 * (np.abs(ring - GILL_RING + 0.12) < 0.025) * (k > 2.8) * (k < 6.4))
    # a soft shadow round the foot of the eye
    foot = np.hypot(d - EYE_CENTRE[2], (y - EYE_CENTRE[1]) * 0.95)
    head *= (1 - 0.18 * step(3.3, 2.4, foot) * (k > 2.4) * (k < 4.4))[..., None]

    # A fleshy, pale upper lip, and the nostril before the eye.
    cleft = mouth(np.where(ring < CORNER_RING, np.interp(ring, [0, 1, 2], [0.0, 1.6, MOUTH_CORNER]), d))     # the lips are swept back, their height is not
    height = np.interp(d, [0.4, 2.6, 4.5, 5.2], [0.75, 0.75, 0.6, 0.2])
    front = (y > cleft - 0.4) & (d < 5.2) & (k > 2.2)
    lip = front & (y < cleft + height)
    head = mix(head, (222, 206, 186), 0.85 * lip)
    head = mix(head, (96, 84, 70), 0.35 * (front & ~lip & (y < cleft + height + 0.28)))
    head = mix(head, (96, 72, 62), 0.75 * (d < 4.8) * (y > cleft - 0.7) * (y < cleft + 0.12) * (k > 3))
    head = mix(head, (44, 38, 32), 0.85 * (np.hypot((d - 2.7) / 0.38, (k - 2.35) / 0.18) < 1))
    # behind the corner of the mouth the white of the lower jaw runs on
    return mix(head, WHITE, 0.6 * step(8.0, 5.0, d) * step(0.2, -0.5, y - mouth(np.minimum(d, 5.4))) * (ring >= CORNER_RING))


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.7, 2.0, 3.0, 4.0], [(236, 208, 192), (240, 220, 208), (248, 242, 234), (254, 252, 248), WHITE])
    colour = mix(colour, (170, 146, 132), 0.24 * (np.abs(k - 1.62) < 0.12) * step(1.0, 1.6, d))      # fold under the lower lip
    colour = mix(colour, (206, 190, 174), 0.70 * step(2.8, 1.7, d))
    return mix(colour, (120, 90, 80), 0.45 * (k < 1.10))


def paint_eye(attrs):
    """Two pupils in a pale golden iris, one above the other, parted by a dark band at the height of the water. Round it
    the globe is dark, and behind and above it covered by pale skin, bluish white, which turns brown at its foot."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    skin = ramp(radius, [1.05, 1.25, 1.65, 2.05, 2.6], [(188, 194, 194), (198, 204, 204), (182, 180, 166), (168, 154, 122), (186, 166, 124)])
    skin = mix(skin, (150, 133, 98), 0.70 * step(0.1, -0.7, b))
    iris = ramp(b, [-0.8, -0.25, 0.3, 0.85], [(255, 246, 204), (250, 226, 150), (226, 188, 104), (190, 150, 84)])
    colour = np.where((radius < 0.98)[..., None], iris, skin)
    colour = np.where(((radius >= 0.88) & (radius < 1.10))[..., None], (46, 40, 36), colour)
    pupils = (np.hypot(a / 0.50, (b - 0.40) / 0.32) < 1) | (np.hypot(a / 0.36, (b + 0.42) / 0.25) < 1)
    colour = np.where(pupils[..., None], (8, 9, 13), colour)
    colour = np.where(((np.abs(b + 0.03) < 0.075) & (radius < 0.98))[..., None], (92, 62, 34), colour)
    return np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.50)) < 0.085)[..., None], (252, 252, 250), colour)


THIN = 0.13   # half the thickness of a drawn ray


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig))


def cut(m, dip=0.02):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_dorsal(m):
    """Dusky brown, orange yellow towards its hind end."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(92, 76, 52), (112, 88, 56), (96, 74, 52)])
    colour = mix(colour, (206, 150, 76), 0.65 * step(0.45, 0.95, m.position + 0.2 * m.along))
    return rays_of(m, colour, (66, 52, 40), 0.55), cut(m)


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(255, 236, 190), (252, 206, 122), (240, 176, 84), (232, 178, 104)])
    return rays_of(m, colour, (186, 130, 66), 0.42), cut(m)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(236, 214, 164), (226, 184, 106), (208, 158, 84), (204, 166, 108)])
    # The sheet faces upwards and gets full light, unlike the flank and the anal fin beside it.
    return 0.88 * rays_of(m, colour, (150, 110, 62), 0.42), cut(m)


def paint_caudal(m):
    """Dark reddish brown with fine dark rays, blackish towards the edge."""
    colour = ramp(m.along, [0.0, 0.35, 0.7, 0.9, 1.0], [(104, 86, 66), (124, 96, 80), (112, 82, 72), (72, 56, 56), (44, 38, 44)])
    colour *= (1 + 0.10 * (noise(m.position * 30, m.along * 5, 13) - 0.5))[..., None]
    colour *= (1 - 0.20 * step(0.88, 1.0, np.abs(m.position * 2 - 1)))[..., None]
    return rays_of(m, colour, (58, 45, 42), 0.55 * step(0.05, 0.3, m.along), branch=0.5), cut(m, 0.015)


def paint_pectoral(m):
    """Dusky brown above, yellowish below, with dark rays and a pale edge."""
    colour = ramp(m.position, [0.0, 0.45, 0.75, 1.0], [(104, 86, 70), (118, 98, 76), (168, 142, 92), (208, 184, 126)])
    colour = mix(colour, (178, 158, 122), 0.45 * step(0.22, 0.0, m.along))
    colour = rays_of(m, colour, (66, 53, 45), 0.50 * step(0.05, 0.40, m.along), branch=2)
    colour = mix(colour, (206, 194, 164), 0.60 * step(0.92, 0.97, m.along))
    return np.where(((m.ray < 0.24) & (m.cell + m.across < 0.45))[..., None], (120, 102, 80), colour), cut(m, 0.015)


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
    for name, plain in (("mouth", (168, 122, 110)), ("gills", (150, 130, 108))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal_2"][1] - 2, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.62 + 0.34 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    painters = {"dorsal_2": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, height):
    """Lowers the dorsal fin to a share of its height. The slope of the base flattens with the fin, so it is
    turned by the difference and its base stays on the back."""
    fall = slope(DORSAL_START, DORSAL_END)
    turn = np.degrees(fall - np.arctan(height * np.tan(fall)))
    clip.hold("dorsal_fin_2", "scale", (1, height, 1)).hold("dorsal_fin_2", "rotation", (-turn, 0, 0))


def animations():
    clips = {}

    # Resting at the surface: it hardly rises or sinks, for the eyes stay at the water line. The pectoral fins scull in turn.
    idle = animkit.Clip(3.0, 40)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.2, 50), ("tail", 3.8, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 15 * animkit.sine(phase, 3, l)), s * 10 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-4 + 4 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -3.0 * animkit.sine(phase, 1, 120)))
    fold_dorsal(idle, 0.85)
    idle.track("root", "position", lambda phase: (0, 0.015 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising, 1.2 lengths a second at two tail beats: the head stays steady, the slender hind half drives.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 6.5, 50), ("tail", 11.0, 105), ("caudal_fin", 14.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (12 + 3 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (6, 0, sign * 5))
    fold_dorsal(swim, 0.70)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 8.5, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 26, 0))
        dart.hold(f"pelvic_{side}", "rotation", (10, sign * 12, sign * 8))
    fold_dorsal(dart, 0.40)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.1, 26)
    ground = (OUTLINE.columns["w"].max() - (-6.5 - LOWEST)) * UNIT - 0.2

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, ground + 0.20 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (20 + 6 * max(0.0, curl(phase))), 0))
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
