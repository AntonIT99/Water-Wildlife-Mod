"""Sphinx blenny (Aidablennius sphynx): model, both textures and animations.

    python tools/species/sphinx_blenny.py            writes the four asset files
    python tools/species/sphinx_blenny.py --layout   writes a texture that shows the layout instead

A fish of 6 cm total length at real size: 16 units to the block, so 0.96 units from the snout to the edge
of the tail. Lengths `d` behind the tip of the snout and heights `h` above the ground are given in percent of
the total length, as measured from photographs of living fish from the side.

It sits on the rock with its front raised: the head is propped on the pelvic rays, which stand under the throat
like two fingers, while the edge of the anal fin and the lower corner of the tail fin touch the ground at y = 0.

Female and male share the model. The male's front dorsal fin is a sail and its tentacles are longer, so their
sheets are as high as his, and her texture leaves the upper part clear.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "sphinx_blenny"
WIDTH, HEIGHT = 192, 128
LENGTH = 0.96
U = LENGTH / 100            # one percent of the length
TEXELS = 1.5                # to the percent: the blue lines are one texel wide
DENSITY = TEXELS / U
EYE_DENSITY = 2.7 / U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 17.4, 13.0, 3.20),
    (0.9, 19.4, 12.3, 3.80),
    (3.9, 25.0, 10.9, 5.40),
    (8.6, 26.3, 9.2, 6.60),
    (14.0, 26.5, 8.0, 7.40),
    (20.0, 26.0, 7.3, 7.60),
    (31.0, 24.2, 6.2, 6.70),
    (45.0, 20.4, 5.0, 5.20),
    (58.0, 17.1, 4.7, 3.90),
    (70.0, 14.1, 4.8, 2.70),
    (82.0, 11.6, 5.8, 1.55),
    (87.0, 11.4, 6.0, 1.20),
])
MOUTH_CORNER = 4.8
JOINTS = (45.0, 70.0, 82.0)       # body | rear | tail | caudal fin
AXIS = 8.7                        # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back.
BODY_SHAPE = [(0.52, 0.045), (0.95, 0.30), (0.97, 0.66), (0.54, 0.96)]
TAIL_SHAPE = [(0.70, 0.12), (1.00, 0.36), (1.00, 0.64), (0.70, 0.88)]
POINTS = 6      # of a half ring
LIP = 3         # index of the point on the lips, and lower on the flank behind them: the texture is anchored there
STEP = np.array([0.0, 0.3, 1.1, 1.1, 0.4, 0.0]) * U      # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet, slanting down to its corner."""
    return 15.0 - d * 1.4 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.62 * w, y(b + 0.10 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [1.5 * U, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    m = y(mouth(0))
    palate = (0, m - 0.0005, z(0))
    # the blunt front of the snout leans back only a little
    snout = rounded([(0, y(top(0.9)), z(0.9)), (0.62 * half_width(0), y(18.6), z(0.7)), (0.98 * half_width(0), y(16.7), z(0.2)),
                     (0.97 * half_width(0), m, z(0)), palate, palate], 0.0)
    corner = section([3.9, 4.0, 4.6, MOUTH_CORNER, MOUTH_CORNER, MOUTH_CORNER], [(0.46, 0.04), (0.84, 0.32), (1.0, 0.0), (0.6, 0.0)])
    corner[LIP:] = chin_points(MOUTH_CORNER)
    # The crown is narrow between the eyes, which stand high and near the front; the cheeks below them are full.
    eye = section([8.9, 8.9, 9.2, 9.2, 8.4, 8.0], [(0.42, 0.02), (0.76, 0.30), (1.0, 0.68), (0.58, 0.96)])
    cheek = section([14.5, 14.5, 15.0, 14.6, 12.6, 12.0], [(0.48, 0.035), (0.93, 0.29), (1.03, 0.66), (0.60, 0.96)])
    gill = section([19.8, 20.2, 22.0, 21.6, 18.2, 16.8], [(0.50, 0.04), (0.96, 0.29), (1.03, 0.66), (0.58, 0.96)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.25 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([3.2, 3.6, 4.2, 4.2, 3.6, 3.2]) * U
    return [snout, corner, eye, cheek, gill, shoulder,
            section([31.0, 31.0, 31.0, 31.0, 30.0, 29.0], BODY_SHAPE),
            section(JOINTS[0], BODY_SHAPE), section(58.0, BODY_SHAPE), section(JOINTS[1], BODY_SHAPE), section(JOINTS[2], TAIL_SHAPE), fork]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 4, 7, 9, 10
EYE = dict(d=8.2, h=21.3, x=4.75, radius=2.65 * U)
EYE_LOOK = (0.90, 0.20, -0.32)   # a little upwards and forwards
SOCKET = 1.26                    # the raised rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2
TENTACLE = 9.4                   # length of the male's; the female's is shorter

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (138, 2), "eye": (138, 38), "jaw": (162, 38), "front": (176, 38), "mouth": (174, 50), "gills": (174, 58), "tentacle": (184, 46),
          "sail": (2, 60), "flag": (54, 66), "anal": (2, 104), "pectoral": (124, 62), "pelvic": (70, 104)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def rise(bases, heights, leans, down=False):
    """Rays from the outline of the body at `bases`, each so much higher and further back at its tip."""
    edge, sign = (bot, -1) if down else (top, 1)
    return [((float(d * U), float(y(edge(d)))), (float((d + lean) * U), float(y(edge(d) + sign * height)))) for d, height, lean in zip(bases, heights, leans)]


SPINES = np.linspace(0, 1, 13)
SAIL_MALE = np.interp(SPINES, [0, 0.08, 0.25, 0.5, 0.8, 1], [12.6, 14.0, 13.6, 10.6, 6.0, 3.0])
SAIL_FEMALE = np.interp(SPINES, [0, 0.08, 0.25, 0.5, 0.8, 1], [4.6, 5.8, 6.4, 6.4, 5.0, 2.8])


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, h), in units."""
    sail = rise(np.linspace(18.5, 43.6, 13), SAIL_MALE, np.interp(SPINES, [0, 0.3, 1], [1.5, 3.6, 2.2]))
    where = np.linspace(0, 1, 15)
    flag = rise(np.linspace(45.4, 80.0, 15), np.interp(where, [0, 0.10, 0.25, 0.6, 1], [5.6, 7.8, 8.6, 8.0, 5.4]), np.interp(where, [0, 0.3, 1], [2.6, 4.6, 6.0]))
    where = np.linspace(0, 1, 18)
    anal = np.linspace(42.0, 80.5, 18)
    anal = rise(anal, bot(anal) - np.interp(where, [0, 0.1, 0.9, 1], [1.2, 0.3, 0.3, 1.0]), np.interp(where, [0, 0.2, 1], [2.0, 3.0, 4.2]), down=True)

    # Tail fin: a fan with a rounded edge.
    spread = np.linspace(-1, 1, 11)
    far = np.interp(np.abs(spread), [0, 0.4, 0.8, 1], [100.0, 99.6, 97.8, 95.6])
    wide = np.interp(np.abs(spread), [0, 0.4, 0.8, 1], [0, 3.6, 7.0, 8.4])
    caudal = [((83.2 * U, y(AXIS + 2.6 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the upper edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # a large rounded fan; the lower rays are thick and free at their tips
        length = np.interp(t, [-1, -0.6, -0.2, 0.2, 0.6, 1], [10.0, 13.6, 17.6, 19.6, 18.6, 14.6]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-44, -6, 26]))
        base = np.array([0.5 * abs(t), 3.0 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = [((0.0, 0.65 * U), (11.6 * U, 1.9 * U)), ((0.0, -0.65 * U), (10.2 * U, -1.7 * U))]
    more = dict(pad=0.7 * U, embed=2.2 * U)
    return {
        "sail": Fin(sail, [0, 2, 6, 12], **more),
        "flag": Fin(flag, [0, 2, 7, 14], **more),
        "anal": Fin(anal, [0, 3, 12, 17], **more),
        "caudal": Fin(caudal, [0, 3, 7, 10], pad=0.7 * U, embed=2.4 * U),
        "pectoral": Fin(pectoral, [0, 4, 8, 12], pad=0.7 * U, embed=2.2 * U),
        "pelvic": Fin(pelvic, [0, 1], pad=0.7 * U, embed=1.6 * U),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The pectorals are spread
# on the rock to both sides; the pelvic rays stand on it like fingers, under the throat.
PECTORAL_ORIGIN = np.array([6.7 * U, y(13.6), z(22.6)])
PECTORAL_ALONG = unit([0.56, -0.30, 0.77])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.30, 0.86, 0.42]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.2 * U, y(8.9), z(14.2)])
PELVIC_ALONG = unit([0.36, -0.66, 0.55])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.45, 0.10, -1.0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    hinge = (0, float(y(top(JOINTS[0]))), float(z(JOINTS[0])))
    model.bone("root", None, (0, float(y(12.0)), 0))
    body = model.bone("body", "root", (0, float(y(12.0)), float(z(38))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    # The fin is one, with a notch over this joint, so both halves hinge there.
    model.bone("dorsal_fin_1", "body", hinge)
    model.bone("dorsal_fin_2", "rear", hinge)
    model.bone("anal_fin", "rear", (0, float(y(bot(JOINTS[0]))), float(z(JOINTS[0]))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=LIP)
    corner = np.array(LAYOUT["skin"]) - np.floor(loft.bounds()[0])

    def patch(name):
        x, v = LAYOUT[name]
        return [(x + 1.5, v + 1.5), (x + PATCH - 1.5, v + 1.5), (x + PATCH - 1.5, v + PATCH - 1.5), (x + 1.5, v + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / U
        return 0.0, float(y((top(d) + max(bot(d), mouth(d) if d < MOUTH_CORNER else -99)) / 2)), float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= LIP:        # palate and back of the mouth, a little inside the lips
            mesh.add([p * (0.985 if a else 1, 1, 1) + (0, 0.001, 0) for p, a in zip(points, (i, 1, 1, i))], patch("mouth"), inside=(0, y(30), z(2)), island="mouth")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout, seen from the front on the texture.
    tip = loft.rings[0]
    front = lambda point: (LAYOUT["front"][0] + 1 + point[0] * DENSITY, LAYOUT["front"][1] + 1 + (tip[0, 1] - point[1]) * DENSITY)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [front(tip[j]) for j in corners], outward=(0, 0, -1), island="front",
                     attrs=[tuple(tip[j]) for j in corners], mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, chosen in ((FIRST_REAR, rear, range(POINTS)), (FIRST_TAIL, tail, [0, 2, 3, 5]), (FIRST_CAUDAL, caudal, [0, 2, 3, 5])):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.87, 0.95, 1) + centre - (0, 0, 1.0 * U + 0.26 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        for a, b in zip(chosen, list(chosen)[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # Lower jaw: a wedge of its own.
    def jaw_ring(d, scale=1.0):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - 0.0012, z(d)), (lip[0], lip[1] - 0.0005, z(d)), *below], d)
    chin = Loft([jaw_ring(0.3, 0.96), jaw_ring(MOUTH_CORNER + 0.2, 1.012) - (0, 0.001, 0)], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) + 1 - np.floor(chin.bounds()[0])
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(14.0), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        corners = [0, 1, 2, 3]
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (0.8, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("sail", "dorsal_fin_1"), ("flag", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("caudal", "tentacle"), without=("jaw",), tolerance=0.014)
    return model, parts


def add_eyes(body):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, high on the head. From the upper
    rim rises the thread-like tentacle, on a sheet turned halfway to the back, so that it shows from the
    side and from the front and catches some light. Returns a flat square that stands for the right eye from afar."""
    normal = unit(EYE_LOOK)
    spot = np.array([EYE["x"] * U, y(EYE["h"]), z(EYE["d"])])
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * U * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(SOCKET, -1.1), circle(0.84, 0.95)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    x, v = LAYOUT["tentacle"]
    root = spot + 0.95 * EYE["radius"] * up - 0.6 * U * normal
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
        # attributes of the tentacle: across it and up it
        flap = [(-0.5, 0), (0.5, 0), (0.5, 1), (-0.5, 1)]
        body.add([(root + a * 3.0 * U * unit([0.7, 0, -0.7]) + b * TENTACLE * U * unit([0.18, 1, -0.45])) * (side, 1, 1) for a, b in flap],
                 [(x + 1 + (a + 0.5) * 3, v + 1 + (1 - b) * 14) for a, b in flap], outward=(side, 0, 1), island="tentacle", attrs=flap, mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.15, 0.6)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

GIRTH = [0.00, 0.12, 0.24, 0.38, 0.55, 0.72, 0.86, 1.00]      # from the back to the belly
SAND = [(168, 144, 94), (174, 149, 98), (202, 173, 115), (244, 210, 146), (248, 212, 150), (252, 222, 174), (250, 232, 204), (240, 226, 204)]
DARK = [(92, 68, 44), (98, 72, 46), (124, 90, 58), (148, 106, 68), (162, 116, 74), (204, 164, 116), (240, 216, 182), (240, 226, 204)]
MALE_SAND = [(128, 112, 70), (133, 116, 73), (157, 136, 86), (196, 168, 107), (200, 168, 108), (204, 172, 122), (206, 180, 146), (200, 180, 152)]
MALE_DARK = [(66, 52, 36), (70, 56, 38), (92, 72, 48), (112, 86, 58), (120, 90, 60), (146, 112, 80), (188, 160, 126), (196, 174, 146)]
BLUE, MALE_BLUE = (190, 240, 255), (150, 238, 255)
PALE = [(28.6, 1.5), (39.8, 1.9), (50.6, 2.0), (61.4, 1.9), (71.2, 1.6), (79.6, 1.2)]        # pale spaces between the bars: place, half width
# The lines of the head, as (d, h).
STROKES = [[(5.8, 16.3), (8.0, 17.3), (10.2, 17.9)], [(12.2, 17.0), (13.0, 14.0)], [(17.4, 17.6), (16.4, 14.6), (15.0, 12.0)],
           [(20.4, 15.6), (18.6, 12.0), (17.6, 9.8)]]
DOTS = [(4.4, 18.6), (6.4, 13.4), (4.0, 13.9), (9.4, 13.3), (8.4, 11.0), (12.4, 11.2), (12.0, 9.2), (2.6, 16.6), (18.9, 15.6)]


def paint_skin(attrs, male):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, h / U
    sand, dark = ramp(t, GIRTH, MALE_SAND if male else SAND), ramp(t, GIRTH, MALE_DARK if male else DARK)
    blue = MALE_BLUE if male else BLUE

    # Dark bars, which are saddles on the back, leave pale spaces between them. Each space is edged by two blue lines.
    ragged = 1.1 * (noise(d * 0.42, t * 7, 17) - 0.5)
    pale, lines = np.zeros(d.shape), np.zeros(d.shape)
    for number, (at, half) in enumerate(PALE):
        lean = np.interp(at, [39, 72], [2.2, -2.4]) * (t - 0.45)       # the lines run a little together towards the belly
        off = d - at - lean
        pale = np.maximum(pale, step(half + 0.9, half - 0.5, np.abs(off + ragged) - 0.7 * step(0.30, 0.10, t)))
        if number == 0:
            continue
        for sign in (-1, 1):
            hook = 0.9 * step(0.36, 0.24, t)            # at the top they turn away from each other
            start, end = 0.25 + 0.05 * (sign < 0), (0.76, 0.80, 0.78, 0.70, 0.52)[number - 1] - 0.05 * (sign > 0)
            near = np.abs(off - sign * (half + hook))
            lines = np.maximum(lines, (near < (0.40 if male else 0.34)) * (t > start) * (t < end))
    mottle = step(0.44, 0.62, noise(d * 0.46 + 3, t * 9, 5))
    front = step(31, 26, d)
    share = (1 - pale) * (1 - front) + (0.30 + 0.70 * mottle) * front * (1 - 0.8 * pale)
    colour = mix(sand, dark, share * (0.66 if male else 0.80) * np.interp(t, [0, 0.62, 0.80], [1, 0.9, 0.5]))
    # within the bars a darker core at mid flank, as if the bar were made of two blotches
    colour = mix(colour, dark * 0.84, 0.55 * share * step(0.60, 0.75, noise(d * 0.3 + 8, t * 6, 9)) * (t < 0.62))
    colour = mix(colour, blue, (1.0 if male else 0.90) * lines)

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.06, 0.18, 0.50, 0.80, 1.0], [0.90, 0.97, 1.0, 1.0, 0.95, 0.94])[..., None]
    colour *= (1 - 0.26 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 1) * (k < 4.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t, male), colour)


def paint_head(h, d, k, ring, t, male):
    """Olive with a pale throat; behind the eye the bluish spot edged with red, and the blue lines and dots."""
    stops = [0, 1, 2, 3, 4, 5]
    if male:
        colour = ramp(k, stops, [(118, 106, 62), (128, 114, 66), (178, 158, 92), (204, 178, 108), (212, 182, 124), (196, 170, 128)])
    else:
        colour = ramp(k, stops, [(150, 128, 78), (160, 136, 82), (214, 184, 116), (248, 216, 150), (255, 232, 180), (246, 230, 200)])
    dusk = (74, 60, 40) if male else (138, 104, 66)
    colour = mix(colour, dusk, 0.40 * step(0.50, 0.68, noise(d * 0.36 + 5, t * 9, 3)) * step(4.2, 3.4, k))
    sides = (k > 0.9) & (k < 4.3)
    colour = mix(colour, dusk, 0.35 * step(1.2, 0.5, np.hypot((d - 13.4) / 2.6, (h - 9.8) / 1.8)))       # dusky bands on the cheek
    # the fold of the upper lip and the line of the mouth
    colour = mix(colour, dusk, 0.35 * (d < 5.4) * (np.abs(h - mouth(d) - 1.7) < 0.36))
    colour = mix(colour, dusk, 0.65 * (d < 5.4) * (h < mouth(d) + 0.45) * (h > mouth(d) - 0.5))
    # the edge of the gill cover, light before the slit
    colour = mix(colour, (252, 228, 176), (0.30 if male else 0.45) * (ring > GILL_RING - 0.14) * (k > 2) * (k < 4.4))

    # the spot behind the eye
    a, b = (d - 14.9 - 0.12 * (h - 20.6)) / 2.5, (h - 20.4) / 3.4
    spot = np.hypot(a, b)
    red, core = ((222, 74, 62), (136, 186, 190)) if male else ((224, 142, 106), (186, 194, 176))
    colour = mix(colour, red, (0.95 if male else 0.62) * (spot < 1.0) * sides)
    colour = mix(colour, core, (1.0 if male else 0.75) * (np.hypot(a / 0.44, b / 1.02) < 1) * sides)

    lines = np.zeros(d.shape, bool)
    for stroke in STROKES:
        lines |= paintkit.polyline_distance(d, h, stroke)[0] < (0.44 if male else 0.37)
    for x, v in DOTS:
        lines |= np.maximum(np.abs(d - x), np.abs(h - v)) < 0.40
    return mix(colour, MALE_BLUE if male else BLUE, (1.0 if male else 0.92) * lines * sides)


def paint_front(attrs, male):
    """The snout from the front: a few pale blue dots over the lip."""
    x, h = attrs[..., 0] / U, attrs[..., 1] / U
    colour = ramp(h, [15, 17, 19.4], [(214, 186, 128), (206, 176, 112), (168, 142, 88)])
    if male:
        colour *= 0.80
    colour = mix(colour, (92, 70, 44), 0.65 * (h < 15.5))
    dots = (np.abs(x - 1.5) < 0.36) & (np.abs(h - 17.3) < 0.36)
    return mix(colour, MALE_BLUE if male else BLUE, 0.9 * dots)


def paint_jaw(attrs, male):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0], [(246, 220, 160), (242, 212, 152), (246, 224, 184), (240, 224, 196)])
    colour = mix(colour, (120, 88, 56), 0.35 * (np.abs(d - 3.2) < 0.7) * (k > 1.3))
    colour *= np.where(d < 1.7, 0.78, 1.0)[..., None]       # the tip faces forwards and gets more light
    return colour * (0.76 if male else 1.0)


def paint_eye(attrs, male):
    """A golden ring round the dark pupil, in a dusky iris; round it the olive rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    rim = [(198, 168, 110), (180, 152, 94), (150, 128, 78), (138, 118, 72)]
    colour = ramp(b, [-1.2, -0.3, 0.4, 1.2], rim) * (0.80 if male else 1.0)
    colour = np.where((radius < 1.0)[..., None], (112, 84, 48) if male else (156, 122, 72), colour)
    colour = np.where((radius < 0.76)[..., None], (255, 176, 58) if male else (255, 206, 92), colour)
    colour = np.where((radius < 0.50)[..., None], (14, 16, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.20)) < 0.13)[..., None], (244, 250, 244), colour)


THIN = 0.36 * U   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0):
    """Draws the rays over a membrane, as far as they stand apart by more than two texels."""
    return mix(colour, ray_colour, strength * (m.ray < THIN) * step(1.6 / DENSITY, 2.6 / DENSITY, m.gap))


def cut(m, dip=0.04):
    """Outline of a fin: the membrane hollows a little between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5)


def paint_sail(m, male):
    """Oblique dark and pale stripes, on the male parallel to the edge of a high sail."""
    ratio = np.interp(m.position, SPINES, SAIL_MALE if male else SAIL_FEMALE) / np.interp(m.position, SPINES, SAIL_MALE)
    height = m.along * np.interp(m.position, SPINES, SAIL_MALE)     # over the back, in percent
    if male:
        wave = (height / 3.4 + 0.9 * m.position) % 1
        colour = ramp(m.along, [0, 0.5, 1], [(214, 176, 120), (240, 206, 158), (252, 232, 206)])
        colour = mix(colour, (104, 70, 58), 0.85 * (wave < 0.46) * (m.along < 0.88))
        colour = mix(colour, (255, 246, 238), 0.85 * (m.along > 0.93))
        return rays_of(m, colour, (150, 112, 82), 0.18), cut(m, 0.04)
    wave = (height / 3.0 + 3.0 * m.position) % 1
    colour = ramp(m.along / ratio, [0, 0.6, 1], [(236, 196, 132), (250, 216, 156), (255, 232, 186)])
    colour = mix(colour, (160, 108, 74), 0.74 * (wave < 0.45))
    colour = rays_of(m, colour, (236, 210, 164), 0.25)
    return colour, m.inside & (m.along <= ratio)


def paint_flag(m, male):
    """Rows of dark dashes, each a little further out from one ray to the next."""
    base = [(206, 166, 108), (226, 186, 126), (240, 206, 158)] if male else [(236, 198, 136), (250, 216, 160), (255, 232, 194)]
    colour = ramp(m.along, [0, 0.5, 1], base)
    ray = np.where(m.across < 0.5, m.cell, m.cell + 1)
    dash = (np.abs((m.along * 2.6 + 0.34 * ray) % 1 - 0.5) < 0.26) & (m.along > 0.06)
    colour = mix(colour, (112, 76, 56) if male else (170, 116, 80), (0.85 if male else 0.72) * dash)
    return rays_of(m, colour, (238, 220, 184), 0.28 * (m.along > 0.5)), cut(m, 0.10)


def paint_anal(m, male):
    """Reddish brown, with a row of blue dashes near its base and pale blue free tips."""
    base = [(214, 148, 110), (192, 122, 96), (150, 92, 78)] if male else [(246, 194, 148), (232, 172, 132), (200, 142, 112)]
    colour = ramp(m.along, [0, 0.5, 1], base)
    blue = MALE_BLUE if male else BLUE
    colour = mix(colour, blue, (0.95 if male else 0.60) * (m.ray < THIN) * (m.along > 0.10) * (m.along < 0.36))
    colour = mix(colour, blue, (1.0 if male else 0.80) * (m.ray < 1.3 * THIN) * (m.along > 0.82))
    return colour, m.inside & (m.along <= 0.84) | (m.ray < THIN) & (m.along <= 1.03) & (m.along > -0.5)


def paint_pectoral(m, male):
    """A large fan. Its lower rays are thick, and the membrane between their tips is cut in."""
    lower = step(0.55, 0.80, m.position)
    keep = m.inside & (m.along <= 1 - (0.05 + 0.25 * lower) * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.6)
    keep |= (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5) & (lower > 0.3)
    base = [(150, 122, 78), (146, 118, 80), (134, 108, 80)] if male else [(182, 150, 98), (184, 156, 108), (176, 150, 112)]
    colour = rays_of(m, ramp(m.along, [0, 0.4, 1], base), (178, 146, 100) if male else (214, 188, 138), 0.50)
    ray = np.where(m.across < 0.5, m.cell, m.cell + 1)
    speck = (np.abs((m.along * 3.2) % 1 - 0.5) < 0.20) & (m.along > 0.15) & (cell_random(ray, np.floor(m.along * 3.2), 11) > 0.35)
    return mix(colour, (104, 76, 50), (0.28 if male else 0.38) * speck * (lower < 0.8)), keep


def paint_pelvic(m, male):
    """Two rays like fingers, joined by skin only at their root."""
    keep = (m.ray < 0.62 * U) & (m.along < 1.02) | m.inside & (m.along < 0.24)
    return ramp(m.along, [0, 0.5, 1], [(186, 126, 86), (200, 128, 92), (210, 142, 110)] if male else [(204, 172, 130), (210, 174, 142), (216, 184, 158)]), keep


def paint_caudal(m, male):
    """A clear fan with brown specks in rows across the rays."""
    base = [(212, 174, 112), (226, 190, 132), (232, 204, 158)] if male else [(244, 210, 144), (252, 222, 168), (255, 234, 194)]
    colour = rays_of(m, ramp(m.along, [0, 0.5, 1], base), (255, 240, 200), 0.40)
    speck = (np.abs((m.along * 5.0) % 1 - 0.5) < 0.26) & (m.along > 0.14) & (np.abs(m.across - 0.5) < 0.42) & (cell_random(m.cell, np.floor(m.along * 5.0), 7) > 0.22)
    return mix(colour, (168, 118, 72), 0.62 * speck), cut(m, 0.05)


def paint_tentacle(attrs, male):
    """A thread, one texel wide; the female's ends lower on the sheet."""
    across, up = attrs[..., 0], attrs[..., 1]
    colour = ramp(up, [0, 0.4, 1], [(255, 160, 84), (255, 172, 104), (255, 206, 160)] if male else [(255, 196, 142), (255, 206, 160), (255, 222, 192)])
    thread = np.abs(across) < 0.17
    return colour, thread & (up < (1.01 if male else 0.72))


def paint(model, parts, male):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("front", paint_front), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, male)[mask], True
    for name, plain in (("mouth", (176, 110, 92)), ("gills", (116, 74, 54) if male else (150, 104, 74))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    painters = {"sail": paint_sail, "flag": paint_flag, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), male)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    mask, attrs = paintkit.bake(faces, "tentacle", WIDTH, HEIGHT)
    thread_colour, thread = paint_tentacle(attrs, male)
    colour[mask], alpha[mask] = thread_colour[mask], thread[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def lower_dorsals(clip, front, back):
    """Lets the dorsal fin sink into the back. Both halves turn about the notch, where the two bones meet."""
    clip.hold("dorsal_fin_1", "rotation", (front, 0, 0)).hold("dorsal_fin_2", "rotation", (-back, 0, 0))


def pulse(phase, start, end):
    """Rises from 0 to 1 and falls back between two phases."""
    share = np.clip((phase - start) / (end - start), 0, 1)
    return np.sin(np.pi * share) ** 2


def animations():
    clips = {}

    # Sitting on the rock, propped on the pelvic fins. It only breathes, now and then looks aside and flicks
    # its dorsal fin. Nothing here lifts or tips the body, so that it keeps its hold on the ground.
    idle = animkit.Clip(3.0, 60)

    def look(phase):                    # a quick turn, held for a while, and back
        return step(0.38, 0.44, phase) - step(0.78, 0.88, phase)
    idle.rotate("body", lambda phase: (0, -5.0 * look(phase), 0))
    idle.rotate("rear", lambda phase: (0, 6.0 * look(phase), 0))
    idle.rotate("tail", lambda phase: (0, -1.0 * look(phase) + 0.8 * animkit.sine(phase, 1), 0))
    idle.rotate("caudal_fin", lambda phase: (0, 1.6 * animkit.sine(phase, 1, 50), 0))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 4)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (5.0 * (pulse(phase, 0.12, 0.21) + 0.8 * pulse(phase, 0.60, 0.70)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 2.0 * animkit.sine(phase, 4, 60), 0))
    clips["idle"] = idle

    # Short low hops, close over the rock: the whole body winds, the pectoral fins row with it.
    swim = animkit.Clip(1.0, 40)
    animkit.yaw_wave(swim, [("body", -5.0, 0), ("rear", 11.0, 50), ("tail", 13.0, 100), ("caudal_fin", 16.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (14 + 20 * animkit.sine(phase, 2)), s * (8 + 10 * animkit.sine(phase, 2, 80))))
        swim.hold(f"pelvic_{side}", "rotation", (30, sign * 10, 0))
    swim.track("root", "position", lambda phase: (0, 0.028 + 0.022 * animkit.sine(phase, 1), 0))
    swim.rotate("root", lambda phase: (-3.0 * animkit.sine(phase, 1, -90), 0, 0))
    lower_dorsals(swim, 4, 3)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, all fins laid on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -6.5, 0), ("rear", 14.0, 50), ("tail", 15.0, 100), ("caudal_fin", 19.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (18, sign * 30, -sign * 14))
        dart.hold(f"pelvic_{side}", "rotation", (42, sign * 16, 0))
    lower_dorsals(dart, 14, 8)
    dart.hold("anal_fin", "position", (0, 1.8 * U, 0))
    dart.hold("root", "position", (0, 0.02, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -3.8 * U + 4.5 * U * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -18), ("tail", -14), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (18, s * (30 - 5 * max(0.0, curl(phase))), -s * 14))
        flop.hold(f"pelvic_{side}", "rotation", (42, sign * 16, 0))
    lower_dorsals(flop, 8, 5)
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 4 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 4) + (ys // 4)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for suffix, breeding in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, breeding)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
        for name, bone in fish.bones.items():
            if bone.mesh.faces:
                every = np.concatenate([face.points for face in bone.mesh.faces])
                print(name, len(bone.mesh.faces), "low, high in percent:", np.round(every.min(axis=0) / U, 2), np.round(every.max(axis=0) / U, 2))
    check_layout(fish)
