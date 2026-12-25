"""Freshwater blenny (Salariopsis fluviatilis): model, both textures and animations.

    python tools/species/freshwater_blenny.py            writes the four asset files
    python tools/species/freshwater_blenny.py --layout   writes textures that show the layout instead

A fish of 9 cm total length at real size: 16 units to the block, so 1.44 units from the snout to the edge
of the tail. Lengths `d` behind the tip of the snout and heights `h` above the ground are given in percent of
the total length, as measured from photographs of living fish from the side and from above.

It sits on a stone with its belly close to the ground, propped on the finger-like pelvic rays and the lower rays
of the pectorals; the edge of the anal fin and the lower corner of the tail fin touch the ground at y = 0.

Female and male share the model, but only the male has the fleshy crest on the head: the bone `crest` is empty,
and its male version holds the mesh.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "freshwater_blenny"
WIDTH, HEIGHT = 256, 128
LENGTH = 1.44
U = LENGTH / 100            # one percent of the length
TEXELS = 2.0                # to the percent: the dots on the cheek are one texel wide
DENSITY = TEXELS / U
EYE_DENSITY = 3.2 / U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 14.2, 9.0, 3.50),
    (1.0, 16.7, 8.2, 4.20),
    (4.6, 20.8, 6.0, 5.50),
    (9.4, 22.6, 4.6, 6.30),
    (15.0, 22.9, 3.8, 6.90),
    (21.0, 22.5, 3.5, 6.90),
    (31.0, 21.7, 3.1, 6.40),
    (47.0, 20.0, 2.8, 5.40),
    (58.0, 18.2, 3.0, 4.30),
    (69.0, 15.8, 3.7, 3.10),
    (82.0, 12.6, 5.2, 1.75),
    (87.0, 12.6, 5.2, 1.30),
])
MOUTH_CORNER = 5.6
JOINTS = (47.0, 69.0, 82.0)       # body | rear | tail | caudal fin
AXIS = 8.8                        # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back.
BODY_SHAPE = [(0.54, 0.05), (0.95, 0.30), (0.98, 0.64), (0.58, 0.955)]
TAIL_SHAPE = [(0.70, 0.12), (1.00, 0.36), (1.00, 0.64), (0.70, 0.88)]
POINTS = 6      # of a half ring
LIP = 3         # index of the point on the lips, and lower on the flank behind them: the texture is anchored there
STEP = np.array([0.0, 0.2, 0.9, 0.9, 0.4, 0.0]) * U      # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet, almost level."""
    return 11.3 - np.asarray(d) * 0.9 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.66 * w, y(b + 0.12 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [1.7 * U, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    m = y(mouth(0))
    palate = (0, m - 0.0008, z(0))
    # thick lips under a steep, blunt forehead
    snout = rounded([(0, y(top(1.0)), z(1.0)), (0.60 * half_width(0), y(15.7), z(0.8)), (0.98 * half_width(0), y(13.3), z(0.2)),
                     (0.98 * half_width(0), m, z(0)), palate, palate], 0.0)
    corner = section([4.6, 4.7, 5.3, MOUTH_CORNER, MOUTH_CORNER, MOUTH_CORNER], [(0.46, 0.04), (0.84, 0.32), (1.0, 0.0), (0.6, 0.0)])
    corner[LIP:] = chin_points(MOUTH_CORNER)
    # The crown is narrow between the eyes, which stand high and near the front; the cheeks below them are full.
    eye = section([9.6, 9.6, 9.9, 9.9, 9.1, 8.7], [(0.46, 0.03), (0.80, 0.29), (1.0, 0.66), (0.60, 0.955)])
    cheek = section([15.2, 15.2, 15.7, 15.3, 13.4, 12.8], [(0.52, 0.04), (0.93, 0.28), (1.03, 0.64), (0.62, 0.955)])
    gill = section([20.4, 20.8, 22.7, 22.3, 19.2, 17.6], [(0.54, 0.045), (0.96, 0.29), (1.02, 0.64), (0.60, 0.955)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.25 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([2.6, 3.2, 3.8, 3.8, 3.2, 2.6]) * U
    return [snout, corner, eye, cheek, gill, shoulder,
            section([32.0, 32.0, 32.0, 32.0, 31.0, 30.0], BODY_SHAPE),
            section(JOINTS[0], BODY_SHAPE), section(58.0, BODY_SHAPE), section(JOINTS[1], BODY_SHAPE), section(JOINTS[2], TAIL_SHAPE), fork]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 4, 7, 9, 10
EYE = dict(d=7.2, h=18.5, x=4.45, radius=1.95 * U)
EYE_LOOK = (0.90, 0.24, -0.32)   # a little upwards and forwards
SOCKET = 1.28                    # the raised rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# The male's crest, a thick lobe from above the eyes to the nape, whose end overhangs: length, half width and height
# over the head of its middle line, of its shoulder and of its foot, which lies inside the skin.
CREST = [
    (4.7, [(0, -0.3), (0, -0.3), (0, -0.3)]),
    (7.8, [(0, 4.0), (2.4, 2.4), (3.3, -1.4)]),
    (14.4, [(0, 6.1), (3.0, 4.3), (3.9, -1.1)]),
    (22.2, [(0, 5.0), (2.5, 3.3), (3.1, -1.1)]),
    (24.5, [(0, 2.0), (0, 2.0), (0, 2.0)]),
]

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (186, 2), "eye": (232, 2), "jaw": (232, 46), "front": (232, 34), "mouth": (248, 34), "gills": (248, 42), "tentacle": (248, 20),
          "sail": (2, 72), "flag": (66, 72), "anal": (2, 104), "pectoral": (154, 62), "crest": (92, 106), "pelvic": (205, 62)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def rise(bases, heights, leans, down=False):
    """Rays from the outline of the body at `bases`, each so much higher and further back at its tip."""
    edge, sign = (bot, -1) if down else (top, 1)
    return [((float(d * U), float(y(edge(d)))), (float((d + lean) * U), float(y(edge(d) + sign * height)))) for d, height, lean in zip(bases, heights, leans)]


SPINES, RAYS = 13, 17
NOTCH = 47.6        # here the spiny and the soft part of the dorsal fin meet, in one ray that both draw


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, h), in units."""
    where = np.linspace(0, 1, SPINES)
    sail = rise(np.linspace(22.6, NOTCH, SPINES), np.interp(where, [0, 0.12, 0.35, 0.8, 1], [5.4, 6.6, 7.0, 6.2, 5.6]), np.interp(where, [0, 0.2, 1], [1.2, 2.4, 3.0]))
    where = np.linspace(0, 1, RAYS)
    flag = rise(np.linspace(NOTCH, 81.6, RAYS), np.interp(where, [0, 0.12, 0.3, 0.7, 1], [5.6, 7.2, 8.2, 8.0, 5.4]), np.interp(where, [0, 0.3, 0.8, 1], [3.0, 4.0, 5.0, 5.6]))
    where = np.linspace(0, 1, 19)
    anal = np.linspace(46.0, 79.5, 19)
    anal = rise(anal, bot(anal) - np.interp(where, [0, 0.1, 0.85, 1], [1.0, 0.2, 0.2, 0.9]), np.interp(where, [0, 0.2, 1], [1.8, 2.6, 4.6]), down=True)

    # Tail fin: a fan with a rounded edge.
    spread = np.linspace(-1, 1, 11)
    far = np.interp(np.abs(spread), [0, 0.4, 0.8, 1], [100.0, 99.5, 97.4, 94.8])
    wide = np.interp(np.abs(spread), [0, 0.4, 0.8, 1], [0, 3.8, 7.3, 8.6])
    caudal = [((82.8 * U, y(AXIS + 3.1 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the upper edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # a large rounded fan; the lower rays are thick and free at their tips
        length = np.interp(t, [-1, -0.6, -0.2, 0.2, 0.6, 1], [11.0, 14.6, 18.0, 19.4, 18.4, 14.4]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-38, -5, 28]))
        base = np.array([0.5 * abs(t), 3.6 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = [((0.0, 0.7 * U), (9.4 * U, 1.9 * U)), ((0.0, -0.7 * U), (8.2 * U, -1.5 * U))]
    more = dict(pad=0.6 * U, embed=2.0 * U)
    return {
        "sail": Fin(sail, [0, 2, 7, 12], **more),
        "flag": Fin(flag, [0, 4, 11, 16], **more),
        "anal": Fin(anal, [0, 3, 13, 18], **more),
        "caudal": Fin(caudal, [0, 3, 7, 10], pad=0.6 * U, embed=2.4 * U),
        "pectoral": Fin(pectoral, [0, 4, 8, 12], pad=0.6 * U, embed=2.0 * U),
        "pelvic": Fin(pelvic, [0, 1], pad=0.6 * U, embed=1.4 * U),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The pectorals are spread
# to both sides with their lower edge on the ground; the pelvic rays stand on it under the throat.
PECTORAL_ORIGIN = np.array([6.0 * U, y(9.8), z(23.4)])
PECTORAL_ALONG = unit([0.58, -0.13, 0.80])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.42, 0.84, 0.30]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.3 * U, y(4.6), z(17.4)])
PELVIC_ALONG = unit([0.42, -0.36, 0.62])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, 0.10, -1.0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    hinge = (0, float(y(top(NOTCH) + 5.6)), float(z(NOTCH + 3.0)))
    model.bone("root", None, (0, float(y(10.0)), 0))
    body = model.bone("body", "root", (0, float(y(10.0)), float(z(38))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("crest", "body", (0, float(y(top(15))), float(z(15))))
    # The fin is one, so both halves hinge at the tip of the ray they share: lowered, no slit opens there.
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
            mesh.add([p * (0.985 if a else 1, 1, 1) + (0, 0.0015, 0) for p, a in zip(points, (i, 1, 1, i))], patch("mouth"), inside=(0, y(30), z(2)), island="mouth")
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
        return rounded([(0, lip[1] - 0.0018, z(d)), (lip[0], lip[1] - 0.0008, z(d)), *below], d)
    chin = Loft([jaw_ring(0.4, 0.96), jaw_ring(MOUTH_CORNER + 0.2, 1.012) - (0, 0.0015, 0)], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) + 1 - np.floor(chin.bounds()[0])
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(10.6), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        corners = [0, 1, 2, 3]
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (0.8, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body)
    model.male["crest"] = Mesh()
    add_crest(model.male["crest"])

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
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.012)
    return model, parts


def add_eyes(body):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, high on the head. Above it stands
    the tiny branched tentacle, on a sheet turned halfway to the back, so that it shows from the
    side and from the front. Returns a flat square that stands for the right eye from afar."""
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

    foot, dome = circle(SOCKET, -1.1), circle(0.84, 0.80)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    x, v = LAYOUT["tentacle"]
    root = spot + 0.95 * EYE["radius"] * up - 0.7 * U * normal
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
        # five texels wide and six high; the attributes count them
        flap = [(0, 0), (5, 0), (5, 6), (0, 6)]
        body.add([(root + (a / 5 - 0.5) * 2.0 * U * unit([0.7, 0, 0.7]) + b / 6 * 2.7 * U * unit([0.10, 1, 0.12])) * (side, 1, 1) for a, b in flap],
                 [(x + 1 + a, v + 1 + 6 - b) for a, b in flap], outward=(side, 0, 1), island="tentacle", attrs=flap, mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.15, 0.6)[::2]]


def add_crest(mesh):
    """The male's crest, with a skin of its own on the texture."""
    # a ring that ends in one point keeps a hair of girth, which the unrolling divides by
    shape = [np.array([(w * U, y(top(d) + rise_) - j * 1e-9, z(d)) for j, (w, rise_) in enumerate(points)]) for d, points in CREST]
    loft = Loft(shape, DENSITY, anchor=2)
    corner = np.array(LAYOUT["crest"]) + 1 - np.floor(loft.bounds()[0])
    for i, k, side, points, flat, attrs in loft.quads():
        mesh.add(points, [uv + corner for uv in flat], inside=(0, float(y(20.5)), float(z(15.5))), island="crest", attrs=attrs, mirrored=side < 0)


def every_face(model):
    """The faces to paint: those of the female, and the crest."""
    return model.faces() + model.male["crest"].faces


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

GIRTH = [0.00, 0.12, 0.24, 0.38, 0.55, 0.72, 0.86, 1.00]      # from the back to the belly
GROUND = [(132, 116, 58), (140, 122, 60), (186, 162, 80), (228, 198, 102), (234, 206, 112), (250, 226, 146), (252, 234, 176), (238, 224, 180)]
DARK = [(58, 46, 28), (60, 48, 28), (78, 62, 36), (98, 78, 44), (116, 92, 52), (186, 156, 90), (240, 218, 154), (238, 224, 180)]
MALE_GROUND = [(100, 82, 42), (106, 86, 44), (138, 110, 56), (168, 134, 70), (166, 134, 76), (166, 138, 90), (170, 148, 108), (158, 140, 106)]
MALE_DARK = [(44, 35, 26), (46, 36, 26), (56, 44, 32), (70, 55, 40), (78, 62, 46), (98, 80, 60), (138, 118, 88), (150, 132, 100)]
LEMON, AMBER = (255, 236, 128), (255, 206, 92)
SADDLES = [(26.8, 2.2), (34.4, 3.1), (43.6, 2.5), (51.4, 3.1), (60.2, 2.2), (67.6, 2.6), (75.0, 1.9), (81.4, 1.3)]      # place and half width


def texel_dots(shape, seed, share):
    """Dots of one texel, in slightly irregular rows as on the living fish."""
    ys, xs = np.indices(shape)
    row = ys // 2
    column = (xs + (row % 2) * 1 + (cell_random(row, xs // 6, seed + 1) > 0.6)) // 3
    return (ys % 2 == 0) & ((xs + (row % 2) + (cell_random(row, xs // 6, seed + 1) > 0.6)) % 3 == 0) & (cell_random(column, row, seed) < share)


def paint_skin(attrs, male):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, h / U
    ground, dark = ramp(t, GIRTH, MALE_GROUND if male else GROUND), ramp(t, GIRTH, MALE_DARK if male else DARK)

    # Dark saddles on the back, ragged at their edges.
    ragged = 2.8 * (noise(d * 0.6, t * 24, 17) - 0.5) + 1.6 * (noise(d * 0.3 + 4, t * 9, 71) - 0.5)
    saddle = np.zeros(d.shape)
    for number, (at, half) in enumerate(SADDLES):
        depth = 0.40 + 0.10 * cell_random(number, 3, 5)
        saddle = np.maximum(saddle, step(half + 0.5, half - 0.5, np.abs(d - at - 3.0 * t) + ragged) * step(depth + 0.05, depth - 0.05, t))
    # Below them narrow bars follow the muscles, bent like a chevron, with pale marks between.
    bend = 3.2 * np.abs(t - 0.46)
    phase = (d - bend) / 3.1 + 0.30 * (noise(d * 0.25, t * 4, 31) - 0.5)
    number = np.floor(phase)
    share = np.abs(phase - number - 0.5) * 2
    low = 0.62 + 0.14 * cell_random(number, 7, 3)
    bars = step(0.34, 0.52, share) * step(0.26, 0.34, t) * step(low + 0.06, low - 0.06, t)
    behind = step(25, 30, d)
    pattern = np.maximum(saddle, bars * behind * (0.75 if male else 0.85))
    if male:        # nearly all dark; what is left of the pale ground are marks along the flank
        cover = np.clip(0.80 + 0.5 * (noise(d * 0.3 + 4, t * 5, 8) - 0.5), 0, 1) * step(0.98, 0.72, t)
        pattern = np.maximum(pattern, cover)
    pattern = pattern * (1 - 0.40 * step(0.60, 0.74, noise(d * 0.8, t * 17, 53)))      # lighter islands in the dark
    colour = mix(ground, dark, 0.86 * pattern)

    keep = cell_random(number, 11, 6 if male else 4)
    centre = 0.45 + 0.10 * (cell_random(number, 5, 9) - 0.5)
    reach = (0.05 + 0.07 * keep) * (1.15 if male else 1.0)
    wander = 0.5 * (noise(d * 0.7, t * 22, 37) - 0.5)
    marks = step(0.46, 0.30, share + 2 * wander) * step(reach + 0.02, reach - 0.02, np.abs(t - centre - 0.10 * wander)) * (keep > (0.22 if male else 0.22)) * behind * (d < 81)
    colour = mix(colour, AMBER if male else LEMON, (0.90 if male else 0.66) * marks)
    if male:        # yellow marks between the saddles, high on the back
        gaps = step(0.55, 0.72, noise(d * 0.36 + 2, t * 5 + 3, 23)) * (1 - saddle) * (t > 0.08) * (t < 0.32)
        colour = mix(colour, (232, 178, 78), 0.85 * gaps * behind)
        shoulder = step(0.50, 0.62, noise(d * 0.5 + 1, t * 11, 29)) * step(29, 27, d) * (t > 0.16) * (t < 0.40)
        colour = mix(colour, (232, 184, 96), 0.75 * shoulder)
    # Small dark dots strew the front of the body, thinning out backwards.
    dots = texel_dots(d.shape, 41, 1.0) & (cell_random(np.floor(d * 2), np.floor(t * 60), 77) < np.interp(d, [22, 45, 60], [0.70, 0.35, 0.0]))
    colour = mix(colour, (52, 40, 26), 0.62 * dots * (t < 0.52) * (1 - 0.6 * pattern))
    # pale spots above and below at the root of the tail fin
    root = np.maximum(step(1.5, 0.9, np.hypot(d - 83.6, h - 11.2)), step(1.5, 0.9, np.hypot(d - 83.6, h - 6.4)))
    colour = mix(colour, (252, 212, 128), 0.80 * root)

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.06, 0.18, 0.50, 0.80, 1.0], [0.92, 0.97, 1.0, 1.0, 0.96, 0.94])[..., None]
    colour *= (1 - 0.26 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 1) * (k < 4.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t, male), colour)


def paint_head(h, d, k, ring, t, male):
    """Olive with a pale throat. The mark of the species: a slanting band of dark dots from the eye down over the cheek."""
    stops = [0, 1, 2, 3, 4, 5]
    if male:
        colour = ramp(k, stops, [(84, 70, 38), (90, 74, 40), (120, 96, 52), (136, 108, 62), (164, 136, 88), (164, 140, 98)])
    else:
        colour = ramp(k, stops, [(132, 118, 58), (140, 124, 62), (186, 166, 84), (222, 198, 108), (240, 224, 156), (234, 224, 184)])
    dusk, ink = ((40, 32, 24), (26, 21, 16)) if male else ((92, 76, 40), (50, 38, 24))
    colour = mix(colour, dusk, (0.45 if male else 0.28) * step(0.48, 0.66, noise(d * 0.34 + 5, t * 8, 3)) * step(4.0, 3.2, k))
    snout = step(7.2, 3.6, d)
    colour = mix(colour, (226, 166, 74) if male else (206, 178, 92), (0.75 if male else 0.35) * snout * step(2.8, 1.0, k))
    sides = (k > 0.6) & (k < 4.4)

    # pale stripes from the eye: one back to the nape, one down behind the mouth
    pale = (236, 190, 100) if male else (244, 220, 132)
    for stroke, wide in (([(9.4, 16.2), (13.0, 14.0), (15.6, 11.2)], 0.95), ([(6.4, 15.6), (8.6, 12.6), (10.0, 9.6)], 0.85)):
        colour = mix(colour, pale, (0.75 if male else 0.55) * sides * step(wide + 0.3, wide - 0.3, paintkit.polyline_distance(d, h, stroke)[0]))
    # The band itself, between the two stripes: dusky, with dots close together.
    off, along = paintkit.polyline_distance(d, h, [(8.0, 16.4), (10.6, 13.4), (13.0, 9.6), (13.8, 7.4)])
    band = step(np.interp(along, [0, 1], [1.5, 2.1]) + 0.3, np.interp(along, [0, 1], [1.5, 2.1]) - 0.3, off) * sides
    colour = mix(colour, dusk, 0.30 * band)
    dots = texel_dots(d.shape, 13, 1.0)
    chance = cell_random(np.floor(d * 2), np.floor(t * 60), 19)
    colour = mix(colour, ink, 0.85 * dots * (band > 0.4) * (chance < 0.95))
    # elsewhere they are looser, and end on the snout and the throat
    loose = np.interp(d, [4, 8, 14, 22], [0.0, 0.45, 0.65, 0.60]) * np.interp(k, [0, 2.6, 3.4, 4], [1, 1, 0.5, 0])
    colour = mix(colour, ink, 0.62 * dots * (band <= 0.4) * (chance < loose))

    # the fold of the thick upper lip and the line of the mouth
    colour = mix(colour, dusk, 0.40 * (d < 6.0) * (np.abs(h - mouth(d) - 2.3) < 0.32))
    colour = mix(colour, (250, 196, 110) if male else (236, 212, 136), 0.45 * (d < 6.0) * (h < mouth(d) + 2.0))
    colour = mix(colour, (96, 60, 34), 0.70 * (d < 6.2) * (h < mouth(d) + 0.45) * (h > mouth(d) - 0.5))
    # the edge of the gill cover, light before the slit
    return mix(colour, (206, 172, 112) if male else (246, 226, 150), 0.50 * (ring > GILL_RING - 0.13) * (k > 1.8) * (k < 4.4))


def paint_crest(attrs, male):
    """Dark, with slanting yellow stripes and a fine row of dots; pale at its upper edge."""
    h, d, k = attrs[..., 1] / U, (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [0, 1, 2], [(84, 68, 36), (96, 76, 40), (112, 88, 46)] if male else [(132, 118, 58), (150, 132, 66), (180, 160, 82)])
    dots = texel_dots(d.shape, 5, 0.9)
    colour = mix(colour, (30, 24, 18), 0.60 * dots)
    for (a, b), wide in (((6.4, 20.6), (24.0, 26.4)), 1.0), (((9.0, 25.0), (16.4, 29.4)), 0.8):
        off = paintkit.segment_distance(d, h, a, b)[0]
        colour = mix(colour, (238, 194, 88) if male else (200, 176, 94), (0.92 if male else 0.4) * step(wide + 0.25, wide - 0.25, off) * (1 - 0.35 * dots))
    return colour * np.interp(k, [0, 0.25, 1, 2], [1.06, 1.0, 1.0, 0.86])[..., None]


def paint_front(attrs, male):
    """The snout from the front, with the thick upper lip."""
    h = attrs[..., 1] / U
    colour = ramp(h, [11.4, 13.2, 14.6, 16.2], [(210, 164, 88), (206, 156, 78), (156, 118, 58), (116, 90, 46)] if male else [(204, 184, 116), (196, 174, 100), (166, 144, 76), (144, 126, 64)])
    colour = mix(colour, (100, 76, 44), 0.35 * (np.abs(h - 13.6) < 0.3))
    return mix(colour, (88, 56, 32), 0.65 * (h < 11.75))


def paint_jaw(attrs, male):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.35, 1.7, 3.0], [(248, 206, 124), (236, 184, 106), (176, 140, 92), (160, 134, 96)] if male else [(248, 230, 160), (242, 222, 152), (236, 220, 164), (232, 222, 184)])
    colour = mix(colour, (104, 78, 46), 0.22 * (np.abs(k - 1.42) < 0.10) * (d > 1.9))
    return colour * np.where(d < 1.9, 0.80, 1.0)[..., None]       # the tip faces forwards and gets more light


def paint_eye(attrs, male):
    """A thin copper ring round the dark pupil, in a dusky iris; round it the olive rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    rim = [(200, 178, 96), (182, 160, 82), (150, 132, 68), (138, 122, 62)]
    colour = ramp(b, [-1.2, -0.3, 0.4, 1.2], rim) * (0.66 if male else 1.0)
    colour = np.where((radius < 1.0)[..., None], (92, 66, 38) if male else (128, 98, 52), colour)
    colour = np.where((radius < 0.80)[..., None], (244, 160, 70) if male else (250, 190, 92), colour)
    colour = np.where((radius < 0.58)[..., None], (14, 15, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.22)) < 0.14)[..., None], (238, 246, 244), colour)


THIN = 0.27 * U   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0):
    """Draws the rays over a membrane, as far as they stand apart by more than two texels."""
    return mix(colour, ray_colour, strength * (m.ray < THIN) * step(1.6 / DENSITY, 2.6 / DENSITY, m.gap))


def cut(m, dip=0.04):
    """Outline of a fin: the membrane hollows a little between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5)


def nearest(m):
    return np.where(m.across < 0.5, m.cell, m.cell + 1)


def paint_dorsal(m, male, first, last):
    """Both halves of the long dorsal fin, drawn alike over their common length: rows of brown dashes on the rays, and the
    saddles of the back running up into its base."""
    d = first + (last - first) * m.position
    if male:
        colour = ramp(m.along, [0, 0.35, 0.8, 1], [(84, 64, 38), (128, 98, 54), (184, 152, 92), (206, 178, 122)])
        fire = step(0.50, 0.66, noise(d * 0.24 + 6, m.along * 1.6, 12)) * (m.along < 0.62)
        colour = mix(colour, (250, 178, 74), 0.85 * fire)
    else:
        colour = ramp(m.along, [0, 0.4, 1], [(206, 170, 94), (226, 186, 116), (238, 196, 138)])
    colour = rays_of(m, colour, (228, 184, 104) if male else (250, 216, 146), 0.45)
    over = np.zeros(d.shape)
    for at, half in SADDLES:
        over = np.maximum(over, step(half + 0.4, half - 0.6, np.abs(d - at + 1.0)) * step(0.36, 0.20, m.along))
    colour = mix(colour, (62, 46, 30), (0.75 if male else 0.62) * over)
    dash = (np.abs((m.along * 2.7 + 0.25 * nearest(m)) % 1 - 0.5) < 0.30) & (m.along > 0.10) & (m.along < 0.92)
    colour = mix(colour, (52, 38, 28) if male else (136, 72, 44), (0.70 if male else 0.66) * dash * (m.ray < 1.15 * THIN))
    colour = mix(colour, (255, 236, 176) if male else (250, 220, 168), (0.90 if male else 0.45) * (m.along > 0.90))
    return colour, cut(m, 0.07)


def paint_anal(m, male):
    """Warm yellow to reddish, darker outwards, with pale free tips."""
    colour = ramp(m.along, [0, 0.5, 0.85], [(170, 134, 72), (128, 96, 56), (76, 58, 42)] if male else [(244, 212, 136), (232, 180, 112), (190, 126, 82)])
    colour = mix(colour, (232, 214, 170) if male else (255, 236, 196), 0.9 * (m.along > 0.86))
    colour = rays_of(m, colour, (236, 190, 110), 0.35)
    return colour, m.inside & (m.along <= 0.88) | (m.ray < THIN) & (m.along <= 1.03) & (m.along > -0.5)


def paint_pectoral(m, male):
    """A large golden fan, freckled at its base. Its lower rays are thick, and the membrane between their tips is cut in."""
    lower = step(0.55, 0.80, m.position)
    keep = m.inside & (m.along <= 1 - (0.05 + 0.22 * lower) * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.6)
    keep |= (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5) & (lower > 0.3)
    base = [(150, 106, 52), (112, 88, 50), (98, 82, 54)] if male else [(168, 136, 62), (178, 150, 74), (172, 148, 86)]
    colour = rays_of(m, ramp(m.along, [0, 0.4, 1], base), (188, 146, 74) if male else (216, 184, 98), 0.55)
    row = np.floor(m.along * 6.0)
    speck = (np.abs((m.along * 6.0) % 1 - 0.5) < 0.30) & (cell_random(nearest(m), row, 11) < np.interp(m.along, [0, 0.4, 0.9], [0.8, 0.45, 0.10])) & (m.ray < 1.6 * THIN)
    colour = mix(colour, (58, 42, 28) if male else (110, 78, 40), 0.60 * speck)
    return mix(colour, (52, 38, 26) if male else (112, 84, 42), 0.50 * step(0.10, 0.04, m.along)), keep


def paint_pelvic(m, male):
    """Two rays like fingers, joined by skin only at their root."""
    keep = (m.ray < 0.62 * U) & (m.along < 1.02) | m.inside & (m.along < 0.24)
    return ramp(m.along, [0, 0.5, 1], [(140, 116, 76), (150, 128, 88), (178, 158, 116)] if male else [(204, 184, 122), (212, 194, 136), (224, 210, 160)]), keep


def paint_caudal(m, male):
    """A clear fan with brown specks in rows across the rays and a reddish edge."""
    base = [(190, 144, 72), (170, 140, 84), (188, 150, 104), (206, 118, 78)] if male else [(236, 202, 120), (240, 212, 136), (244, 206, 140), (238, 158, 104)]
    colour = rays_of(m, ramp(m.along, [0, 0.45, 0.78, 1], base), (255, 226, 150), 0.35)
    beat = m.along * 5.6 + 0.12 * (nearest(m) % 2)
    speck = (np.abs(beat % 1 - 0.5) < 0.27) & (m.along > 0.14) & (m.along < 0.93) & (cell_random(nearest(m), np.floor(beat), 7) > 0.12) & (m.ray < 1.35 * THIN)
    return mix(colour, (50, 36, 26) if male else (128, 82, 44), (0.80 if male else 0.66) * speck), cut(m, 0.05)


def paint_tentacle(attrs, male):
    """A short stem that branches into three."""
    column, row = np.floor(attrs[..., 0]), np.floor(attrs[..., 1])
    stem = (column == 2) & (row < 5) | (np.abs(column - 2) == 1) & (row >= 2) & (row < 4) | (np.abs(column - 2) == 2) & (row == 4)
    colour = ramp(attrs[..., 1], [0, 6], [(214, 170, 76), (255, 222, 116)] if male else [(204, 180, 96), (244, 220, 146)])
    return colour, stem


def paint(model, parts, male):
    faces = every_face(model)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("front", paint_front), ("jaw", paint_jaw), ("eye", paint_eye), ("crest", paint_crest)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, male)[mask], True
    for name, plain in (("mouth", (190, 122, 86) if male else (196, 142, 108)), ("gills", (58, 42, 28) if male else (118, 92, 50))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    painters = {"sail": lambda m, his: paint_dorsal(m, his, 22.6, NOTCH), "flag": lambda m, his: paint_dorsal(m, his, NOTCH, 81.6),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), male)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    mask, attrs = paintkit.bake(faces, "tentacle", WIDTH, HEIGHT)
    flap_colour, flap = paint_tentacle(attrs, male)
    colour[mask], alpha[mask] = flap_colour[mask], flap[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def lower_dorsals(clip, front, back):
    """Lets the dorsal fin sink into the back. Both halves turn about the place where they meet."""
    clip.hold("dorsal_fin_1", "rotation", (front, 0, 0)).hold("dorsal_fin_2", "rotation", (-back, 0, 0))


def pulse(phase, start, end):
    """Rises from 0 to 1 and falls back between two phases."""
    share = np.clip((phase - start) / (end - start), 0, 1)
    return np.sin(np.pi * share) ** 2


def animations():
    clips = {}

    # Sitting on the stone. It breathes, shifts its pectorals a little and now and then raises its dorsal fin.
    # Nothing here lifts or tips the body, so that it keeps its hold on the ground.
    idle = animkit.Clip(3.0, 60)

    def look(phase):                    # a quick turn, held for a while, and back
        return step(0.30, 0.37, phase) - step(0.70, 0.80, phase)
    idle.rotate("body", lambda phase: (0, 4.0 * look(phase), 0))
    idle.rotate("rear", lambda phase: (0, -5.0 * look(phase), 0))
    idle.rotate("tail", lambda phase: (0, 1.0 * look(phase) + 0.8 * animkit.sine(phase, 1), 0))
    idle.rotate("caudal_fin", lambda phase: (0, 1.8 * animkit.sine(phase, 1, 50), 0))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 4)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (4.0 * (1 - pulse(phase, 0.08, 0.34)), 0, 0))
    for side, sign, lag in (("right", 1, 60), ("left", -1, 100)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2.4 * animkit.sine(phase, 3, l) + 5.0 * pulse(phase, 0.76, 0.92)), 0))
    clips["idle"] = idle

    # Short darting hops close over the ground: the whole body winds, the pectorals row with it.
    swim = animkit.Clip(1.0, 40)
    animkit.yaw_wave(swim, [("body", -5.5, 0), ("rear", 12.0, 55), ("tail", 14.0, 110), ("caudal_fin", 16.0, 160)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (16 + 16 * animkit.sine(phase, 2)), s * (6 + 9 * animkit.sine(phase, 2, 80))))
        swim.hold(f"pelvic_{side}", "rotation", (24, sign * 10, 0))
    swim.track("root", "position", lambda phase: (0, 0.045 + 0.030 * animkit.sine(phase, 1), 0))
    swim.rotate("root", lambda phase: (-3.0 * animkit.sine(phase, 1, -90), 0, 0))
    lower_dorsals(swim, 5, 3)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, all fins laid on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -7.0, 0), ("rear", 14.5, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (14, sign * 34, -sign * 8))
        dart.hold(f"pelvic_{side}", "rotation", (30, sign * 14, 0))
    lower_dorsals(dart, 11, 7)
    dart.hold("anal_fin", "position", (0, 1.6 * U, 0))
    dart.hold("root", "position", (0, 0.03, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -2.6 * U + 4.5 * U * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -18), ("tail", -14), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (35 - 5 * max(0.0, curl(phase))), -s * 8))
        flop.hold(f"pelvic_{side}", "rotation", (30, sign * 14, 0))
    lower_dorsals(flop, 7, 5)
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 4 texels: shows the layout and any stretching."""
    faces = every_face(model)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 4) + (ys // 4)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    for face in every_face(model):
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    count = paintkit.coverage(every_face(model), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; the male's crest {len(fish.male['crest'].faces)} more")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for suffix, male in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, male)))
    if args.layout:
        for part in sorted({face.island for face in every_face(fish)}):
            every = np.concatenate([face.uvs for face in every_face(fish) if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
        for name, mesh in [(name, bone.mesh) for name, bone in fish.bones.items()] + [("crest_male", fish.male["crest"])]:
            if mesh.faces:
                every = np.concatenate([face.points for face in mesh.faces])
                print(name, len(mesh.faces), "low, high in percent:", np.round(every.min(axis=0) / U, 2), np.round(every.max(axis=0) / U, 2))
    check_layout(fish)
