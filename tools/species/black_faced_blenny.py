"""Black-faced blenny (Tripterygion delaisi), a triplefin: model, both textures and animations.

    python tools/species/black_faced_blenny.py            writes the four asset files
    python tools/species/black_faced_blenny.py --layout   writes a texture that shows the layout instead

A fish of 7 cm total length at real size: 16 units to the block, so 1.12 units from the snout to the edge
of the tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in percent of the
total length, as measured from photographs of living fish exactly from the side.

It sits on the rock: the belly is a straight, level line while the back slopes down to a slim tail stalk,
and the tips of the pelvic fins, two long rays like legs, reach the ground at y = 0, as does the edge of the
anal fin. The family has its name from the three dorsal fins: III spines right behind the head, XVII spines
over the middle, and 13 soft rays before the tail stalk.

Females, young and males out of season are sandy to reddish brown with a black bar on the tail stalk. The
territorial male is orange-yellow with a black head; that is the second texture, for the same model.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "black_faced_blenny"
WIDTH, HEIGHT = 512, 256
LENGTH = 1.12
U = LENGTH / 100            # one percent of the length
DENSITY = 4 / U             # texels per unit: four to the percent
EYE_DENSITY = 5.2 / U
SNOUT = 15.2 * U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.15, -1.75, 1.70),
    (2.0, 2.45, -3.00, 2.75),
    (5.0, 4.10, -4.80, 3.90),
    (10.0, 5.05, -7.90, 5.30),
    (16.0, 4.95, -10.30, 6.55),
    (24.0, 4.65, -11.20, 7.00),
    (33.0, 3.95, -11.35, 6.65),
    (45.0, 2.40, -11.20, 5.60),
    (58.0, 0.45, -10.80, 4.20),
    (71.0, -2.10, -10.20, 2.75),
    (82.0, -4.15, -9.75, 1.65),
    (87.0, -4.20, -9.80, 1.30),
])
MOUTH_CORNER = 5.0
JOINTS = (45.0, 71.0, 82.0)       # body | rear | tail | caudal fin
AXIS = -7.0                       # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
BODY_SHAPE = [(0.50, 0.045), (0.89, 0.22), (1.00, 0.52), (0.88, 0.80), (0.50, 0.97)]
TAIL_SHAPE = [(0.75, 0.13), (0.75, 0.13), (1.00, 0.50), (0.75, 0.87), (0.75, 0.87)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = np.array([0.0, 0.0, 0.35, 1.0, 1.0, 0.45, 0.0]) * U      # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet, slanting down to its corner."""
    return -0.75 - d * 2.0 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.86 * w, y(b + 0.42 * (m - b)), z(d)), (0.48 * w, y(b + 0.05 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [1.0 * U, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.0006, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.96, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.44, 0.03), (0.82, 0.24), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    # The crown is narrow and lies low between the eyes, which stand up beside it.
    eye = section([10.5, 10.5, 10.5, 10.5, 9.8, 8.6, 8.0], [(0.42, 0.020), (0.80, 0.20), (1.0, 0.52), (0.90, 0.80), (0.50, 0.97)])
    cheek = section([16.5, 16.5, 16.5, 16.5, 15.2, 13.0, 12.0], [(0.46, 0.035), (0.86, 0.19), (1.02, 0.56), (0.92, 0.82), (0.52, 0.97)])
    gill = section([21.5, 21.5, 22.0, 25.0, 24.2, 20.0, 17.5], [(0.49, 0.045), (0.90, 0.21), (1.03, 0.53), (0.94, 0.81), (0.52, 0.97)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.25 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([3.2, 3.6, 3.6, 4.2, 3.6, 3.6, 3.2]) * U
    return [
        snout(0.0, [(0.50, 0.08), (0.90, 0.45)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([33.0, 33.0, 33.0, 33.5, 33.0, 31.0, 30.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 4, 7, 8, 9
EYE = dict(d=9.8, h=2.05, x=4.45, radius=3.45 * U)
EYE_LOOK = (0.90, 0.30, -0.24)   # a little upwards and forwards
SOCKET = 1.24                    # the raised rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (366, 2), "eye": (456, 2), "jaw": (456, 48), "mouth": (490, 48), "gills": (498, 48), "tentacle": (490, 60),
          "crest": (2, 118), "sail": (54, 118), "flag": (206, 118), "anal": (2, 174), "pectoral": (306, 118), "pelvic": (400, 118)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def rise(bases, heights, leans, down=False):
    """Rays from the outline of the body at `bases`, each so much higher and further back at its tip."""
    edge, sign = (bot, -1) if down else (top, 1)
    return [((float(d * U), float(y(edge(d)))), (float((d + lean) * U), float(y(edge(d) + sign * height)))) for d, height, lean in zip(bases, heights, leans)]


SAIL_BASES = np.linspace(27.6, 58.6, 17)
SPLIT = 9                       # this spine of the second fin stands on the joint between body and rear
ANAL_BASES = np.linspace(37.5, 76.0, 24)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    crest = rise([17.6, 19.4, 21.2, 23.6], [6.6, 6.5, 5.2, 0.9], [1.6, 2.9, 3.7, 1.7])
    where = np.linspace(0, 1, 17)
    sail = rise(SAIL_BASES, np.interp(where, [0, 0.07, 0.16, 0.5, 0.8, 1], [5.6, 6.9, 7.5, 6.2, 4.0, 1.1]), np.interp(where, [0, 0.2, 0.7, 1], [3.6, 4.6, 3.6, 1.0]))
    where = np.linspace(0, 1, 13)
    flag = rise(np.linspace(62.0, 76.8, 13), np.interp(where, [0, 0.08, 0.25, 0.5, 0.8, 1], [5.6, 7.4, 8.6, 8.0, 5.7, 3.0]), np.interp(where, [0, 0.3, 1], [2.4, 4.2, 5.6]))
    where = np.linspace(0, 1, 24)
    edge = np.interp(where, [0, 0.06, 0.16, 0.85, 1], [-12.7, -13.35, -13.7, -13.7, -12.6])      # level, for the fish rests on it
    anal = rise(ANAL_BASES, bot(ANAL_BASES) - edge, np.interp(where, [0, 0.2, 1], [1.8, 3.2, 4.8]), down=True)

    # Tail fin: a fan with an almost straight rear edge and rounded corners.
    spread = np.linspace(-1, 1, 13)
    far = np.interp(np.abs(spread), [0, 0.5, 0.8, 1], [98.5, 98.3, 97.5, 95.4])
    wide = np.interp(np.abs(spread), [0, 0.5, 0.8, 1], [0, 3.3, 5.3, 6.3])
    caudal = [((83.4 * U, y(AXIS + 2.5 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the upper edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 15):  # a broad fan; the lower rays are thick and free at their tips
        length = np.interp(t, [-1, -0.7, -0.35, 0.1, 0.5, 0.8, 1], [7.4, 9.4, 12.4, 15.8, 17.0, 15.8, 13.2]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-47, -14, 13]))
        base = np.array([0.5 * abs(t), 2.6 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = [((0.0, 0.55 * U), (9.2 * U, 2.1 * U)), ((0.0, -0.55 * U), (8.4 * U, -1.5 * U))]
    more = dict(pad=0.6 * U, embed=2.2 * U)
    return {
        "crest": Fin(crest, [0, 1, 3], **more),
        "sail": Fin(sail, [0, 2, SPLIT, SPLIT + 2, 16], **more),
        "flag": Fin(flag, [0, 4, 12], **more),
        "anal": Fin(anal, [0, 4, 20, 23], **more),
        "caudal": Fin(caudal, [0, 3, 9, 12], pad=0.6 * U, embed=2.5 * U),
        "pectoral": Fin(pectoral, [0, 4, 9, 14], pad=0.6 * U, embed=2.4 * U),
        "pelvic": Fin(pelvic, [0, 1], pad=0.6 * U, embed=1.6 * U),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The pectorals are spread
# on the rock to both sides; the pelvic rays stand on it like legs, under the throat.
PECTORAL_ORIGIN = np.array([6.0 * U, y(-6.9), z(25.8)])
PECTORAL_ALONG = unit([0.66, -0.09, 0.70])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.38, 0.80, 0.42]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9 * U, y(-9.6), z(15.6)])
PELVIC_ALONG = unit([0.42, -0.424, 0.62])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.35, 0.05, -1.0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    hinge = (0, float(y(top(JOINTS[0]))), float(z(JOINTS[0])))
    model.bone("root", None, (0, float(y(-3.4)), 0))
    body = model.bone("body", "root", (0, float(y(-3.4)), float(z(38))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    # Both dorsal bones hinge where they meet: so the second fin stays one when its halves are lowered.
    model.bone("dorsal_fin_1", "body", hinge)
    model.bone("dorsal_fin_2", "rear", hinge)
    model.bone("anal_fin", "rear", (0, float(y(bot(JOINTS[0]))), float(z(JOINTS[0]))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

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
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth, a little inside the lips
            mesh.add([p * (0.985 if a else 1, 1, 1) + (0, 0.001, 0) for p, a in zip(points, (i, 1, 1, i))], patch("mouth"), inside=(0, y(6), z(2)), island="mouth")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.87, 0.95, 1) + centre - (0, 0, 1.0 * U + 0.26 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        chosen = {FIRST_REAR: range(POINTS), FIRST_TAIL: [0, 2, 4, 6], FIRST_CAUDAL: [0, 1, 4, 6]}[index]     # the widest gap needs the closest fit
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # Lower jaw: a wedge of its own.
    def jaw_ring(d, scale=1.0):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - 0.0015, z(d)), (lip[0], lip[1] - 0.0006, z(d)), *below], d)
    chin = Loft([jaw_ring(0.25, 0.96), jaw_ring(MOUTH_CORNER + 0.2, 1.012) - (0, 0.001, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-2.0), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        corners = [0, 1, 2, 4]
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("crest", "dorsal_fin_1"), ("flag", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    # The second fin stands on both bones, divided at one of its spines. The front half reaches two spines
    # further, over the other one, so that no slit opens between them when they are lowered.
    sail, columns = parts["sail"], parts["sail"].columns
    for bone, wanted in (("dorsal_fin_1", [c for c in columns if c <= SPLIT + 2]), ("dorsal_fin_2", [c for c in columns if c >= SPLIT])):
        sail.columns = wanted
        sail.add_to(model.mesh(bone), corner=LAYOUT["sail"], island="sail", **midline)
    sail.columns = columns
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.014)
    return model, parts


def add_eyes(body):
    """Eyes: a low eight-sided dome that rises from the rim of the socket. They stand high on the head, look a
    little upwards and break its outline. On the rim stands a tiny tentacle. Returns a flat square that
    stands for the right eye from afar."""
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

    foot, dome = circle(SOCKET, -1.7), circle(0.84, 1.15)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    x, v = LAYOUT["tentacle"]
    root = spot + 1.0 * EYE["radius"] * up + 0.1 * EYE["radius"] * back
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
        # attributes of the tentacle: across it and up it
        flap = [(-0.5, 0), (0.5, 0), (0.5, 1), (-0.5, 1)]
        body.add([(root + (a * 1.0 + 0.3 * b) * U * np.array([0, 0, 1]) + b * 1.6 * U * unit([0.25, 1, 0])) * (side, 1, 1) for a, b in flap],
                 [(x + (a + 0.5) * 4, v + (1 - b) * 8) for a, b in flap], outward=(side, 0, 0), island="tentacle", attrs=flap, mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.9)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

GIRTH = [0.00, 0.10, 0.20, 0.32, 0.45, 0.58, 0.72, 0.86, 1.00]      # from the back to the belly
PLATE = [(150, 104, 64), (164, 114, 72), (200, 142, 94), (234, 172, 120), (246, 188, 142), (250, 202, 164), (252, 220, 192), (250, 232, 214), (246, 232, 216)]
NET = [(96, 58, 34), (104, 62, 38), (130, 76, 46), (164, 92, 58), (184, 104, 72), (200, 128, 96), (222, 168, 138), (238, 208, 186), (242, 224, 206)]
MALE_PLATE = [(214, 136, 20), (222, 144, 22), (244, 168, 28), (255, 190, 38), (255, 196, 46), (255, 192, 50), (255, 188, 54), (255, 184, 58), (250, 178, 58)]
MALE_NET = [(178, 100, 12), (184, 104, 12), (208, 126, 16), (228, 148, 20), (234, 156, 24), (238, 164, 30), (240, 172, 40), (240, 180, 54), (240, 184, 62)]
MIDLINE = ([20.0, 33.0, 45.0, 58.0, 71.0, 86.0], [-1.6, -2.4, -3.4, -4.6, -6.0, -7.0])     # the middle row of scales
FIRST_SCALE, COLUMN = 20.0, 6                   # scales are counted from here; their length in texels
ROW = ([20, 45, 71, 84], [1.85, 1.75, 1.35, 1.2])    # distance of the rows of scales
BARS = [(28.5, 2.9), (39.5, 2.9), (50.0, 2.7), (60.5, 2.5), (70.0, 2.1)]        # oblique darker bars: place on the back, half width
SADDLES = [22.6, 34.0, 45.0, 55.3, 65.4, 75.4]                    # white spots between them on the back
BAR = (78.6, 85.6)                                                # the blackish bar before the tail fin


def rows(d, ring, t):
    """Number of the scale row at a place, 0 on the middle row and negative above it."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = y(np.interp((points[:, 2] + LENGTH / 2) / U, *MIDLINE))
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / U)
    index = np.arange(len(girth))
    return (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / np.interp(d, *ROW)


def scales(xs, row):
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `u` 0..1 from where it comes out
    from under its neighbours to that edge, `v` its distance from the middle of the row, and the numbers of row and column."""
    place = (xs - np.floor(LAYOUT["skin"][0] + FIRST_SCALE * U * DENSITY)) / COLUMN
    best = None
    for offset in (0, 1):
        j = np.floor(row) + offset
        v = row - j
        shift = 0.5 * (j % 2)
        reach = 1 - 0.62 * np.abs(v / 0.8) ** 1.7
        i = np.ceil(place - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - place) * COLUMN, np.abs(v), j, i])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    _, rim, v, j, i = best
    return rim, np.clip(1 - rim / COLUMN, 0, 1), v, j, i


def paint_skin(attrs, male):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, (h - SNOUT) / U
    xs = np.mgrid[0:HEIGHT, 0:WIDTH][1]
    row = rows(d, ring, t)
    rim, u, v, j, i = scales(xs, row)
    chance = cell_random(i, j + 40, 5)
    above = -row * np.interp(d, *ROW)           # height over the middle row, measured round the body

    plate, net = ramp(t, GIRTH, MALE_PLATE if male else PLATE), ramp(t, GIRTH, MALE_NET if male else NET)
    plate *= (1 + 0.10 * (chance - 0.5) * step(1.0, 0.7, t))[..., None]
    edge = np.maximum(np.where(rim <= 1.0, 1.0, 0.0), 0.45 * step(0.30, 0.05, u))
    colour = mix(plate, net, np.interp(t, [0, 0.6, 0.85, 1], [0.75, 0.66, 0.40, 0.2]) * (0.55 if male else 1.0) * edge)
    trunk = paint_male_trunk if male else paint_female_trunk
    colour = trunk(colour, d, h, t, above, rim, u, v, i, j, chance)

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.88, 1.0], [0.90, 0.96, 1.0, 1.02, 1.0, 0.97, 0.93, 0.96])[..., None]
    colour *= (1 + 0.06 * (noise(d * 0.3, t * 7, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body, and the shadow behind the gill cover
    stands = ((d > 27) & (d < 59.5)) | ((d > 61.5) & (d < 77.5))
    colour *= (1 - 0.22 * (t < 0.022) * stands - 0.14 * (t > 0.975) * (d > 37.5) * (d < 77))[..., None]
    colour *= (1 - 0.30 * step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.4))[..., None]
    head = paint_male_head(h, d, k, ring, t, colour) if male else paint_female_head(h, d, k, ring, t, colour)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_female_trunk(colour, d, h, t, above, rim, u, v, i, j, chance):
    """Reddish brown with oblique bars, white spots on the back and rows of pale bluish marks on the flank."""
    # rust-coloured skin along the middle, as the scales there are the reddest
    colour = mix(colour, (240, 142, 104), 0.32 * step(2.4, 0.6, np.abs(above)) * step(26, 34, d))
    ragged = 1.5 * (noise(d * 0.7, above * 0.8, 17) - 0.5) + 0.9 * (chance - 0.5)
    lean = d - 0.42 * (5.5 - above) * step(25, 40, d)
    bars = np.zeros(d.shape)
    for at, half in BARS:
        bars = np.maximum(bars, step(half + 0.8, half - 0.8, np.abs(lean - at) + ragged))
    fade = np.interp(t, [0, 0.35, 0.62, 0.80], [0.72, 0.70, 0.54, 0.0])
    colour = mix(colour, ramp(t, [0, 0.25, 0.5, 1], [(74, 44, 28), (98, 56, 38), (134, 74, 54), (150, 92, 70)]), fade * bars)
    # marks of a few pale scales side by side, two rows on the flank and a fainter one low on it
    marks = np.zeros(d.shape)
    for height, first, gap, tall, strength in ((-2.9, 32.5, 6.2, 0.62, 0.90), (2.4, 30.0, 6.2, 0.0, 0.50)):
        height = height * np.interp(d, [30, 78], [1.0, 0.62])
        nearest = first + gap * np.clip(np.round((d - first) / gap), 0, np.floor((76.5 - first) / gap))
        odd = cell_random(np.round(nearest), int(first), 51)
        across = np.abs(d - nearest)
        height = height + 0.9 * (cell_random(np.round(nearest), 7, 52) - 0.5)
        dash = (across < 0.7 + 1.1 * odd) & (np.abs(above - height) < 0.30)
        ends = (np.abs(across - 0.7) < 0.25) & (np.abs(above - height) < tall + 0.35) & (odd > 0.3)      # some are a small H
        marks = np.maximum(marks, strength * (0.6 + 0.4 * odd) * np.maximum(dash, 0.7 * ends * (tall > 0)))
    colour = mix(colour, (232, 240, 252), 0.92 * marks)
    saddle = np.zeros(d.shape)
    for number, at in enumerate(SADDLES):
        long, deep = 1.15 + 0.5 * (number % 2), 0.085 + 0.035 * (number % 2)
        saddle = np.maximum(saddle, step(1.15, 0.80, np.hypot((d - at) / long, t / deep) + 0.5 * (noise(d * 1.4, t * 30, 61) - 0.5)))
    colour = mix(colour, (244, 236, 214), 0.88 * saddle)
    # fine dark freckles on the shoulder
    freckle = (cell_random(np.floor(d * 2.0), np.floor(above * 2.0), 23) > 0.86) & (d < 33) & (t < 0.75)
    colour = mix(colour, (120, 60, 36), 0.35 * freckle)
    # the bar before the tail fin, with a white spot before it above and one behind it below
    wobble = 2.6 * (noise(d * 0.4 + 3, t * 6, 71) - 0.5) + 0.8 * (chance - 0.5)
    bar = step(BAR[0] - 0.25, BAR[0] + 0.25, d + wobble + 0.9 * (t - 0.4)) * step(BAR[1] + 0.25, BAR[1] - 0.25, d + 0.7 * wobble)
    white = step(1.15, 0.85, np.hypot((d - 77.0) / 1.35, (t - 0.16) / 0.26)) + step(1.15, 0.85, np.hypot((d - 77.3) / 1.0, (t - 0.80) / 0.12))
    colour = mix(colour, (250, 244, 232), 0.90 * np.clip(white, 0, 1) * (1 - bar))
    colour = mix(colour, (44, 26, 24), 0.95 * bar)
    colour = mix(colour, (92, 58, 48), 0.40 * bar * step(0.2, 0.5, u) * step(0.4, 0.1, v))
    return mix(colour, (238, 206, 176), 0.85 * step(BAR[1], BAR[1] + 0.3, d + 0.7 * wobble))


def paint_male_trunk(colour, d, h, t, above, rim, u, v, i, j, chance):
    """Orange-yellow all over, reddest on the shoulder, with rows of small dusky dots on the scales."""
    colour = mix(colour, (255, 128, 22), 0.60 * step(36, 21, d) * step(0.75, 0.35, t))
    colour = mix(colour, (222, 116, 14), 0.20 * step(1.0, 0.2, np.abs(above)) * step(24, 32, d))
    dot = (rim > 1.4) & (rim < 3.4) & (v < 0.26) & (t < 0.80) & (d < 82)
    strong = np.where(np.isin(j, (-3, 0, 2)), 0.44, 0.20) * step(0.30, 0.95, chance)
    colour = mix(colour, (140, 70, 10), strong * dot)
    # the dark bars of the other dress shine through as a shade
    bars = np.max([step(half + 1, half - 1, np.abs(d - 0.42 * (5.5 - above) - at)) for at, half in BARS], axis=0)
    colour = mix(colour, (196, 104, 14), 0.20 * bars * step(0.7, 0.3, t))
    colour = mix(colour, (252, 176, 40), 0.50 * step(83, 86, d))
    # white skin at the root of the pectoral fin, just behind the black
    return mix(colour, (252, 246, 236), 0.88 * step(1.15, 0.85, np.hypot((d - 25.2) / 1.15, (h + 3.7) / 2.3)))


def relief(h, d, k):
    """Where the bones of the head show: distance from the edge of the preopercle, whether a place lies behind it, and whether on the side."""
    heights, lengths = [-9.5, -7.8, -5.6, -3.0, 0.4], [12.0, 15.4, 17.3, 17.9, 17.4]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 1.4)
    return crease, behind, step(5.0, 4.4, k)


def lips(h, d):
    """The upper lip, the fold above it, and the line of the mouth."""
    cleft, thick = mouth(d), np.interp(d, [0, MOUTH_CORNER], [0.95, 0.85])
    lip = (d < 5.5) & (h > cleft - 0.5) & (h < cleft + thick)
    fold = (d < 5.8) & (h >= cleft + thick) & (h < cleft + thick + 0.30)
    return lip, fold, (d < 5.2) & (h > cleft - 0.5) & (h < cleft + 0.24)


def paint_female_head(h, d, k, ring, t, trunk):
    """Yellow snout, orange crown, pale cheek and throat, and a red gill cover through which the gills shine."""
    crease, behind, sides = relief(h, d, k)
    colour = ramp(k + 0.25 * (noise(d * 0.6, t * 13, 2) - 0.5), [0, 1, 2, 3, 4, 5, 6],
                  [(166, 104, 48), (176, 112, 54), (226, 154, 90), (250, 204, 158), (252, 226, 200), (250, 236, 216), (246, 234, 214)])
    yellow = ramp(k, [0, 1, 2, 3, 6], [(158, 138, 42), (170, 148, 46), (218, 196, 82), (240, 222, 130), (244, 236, 196)])
    colour = mix(colour, yellow, step(8.4, 5.0, d + 0.25 * h))
    mottle = step(0.50, 0.66, noise(d * 0.55 + 5, t * 15, 3))
    colour = mix(colour, (124, 66, 36), 0.42 * mottle * step(3.0, 2.2, k) * step(5.0, 7.5, d))
    freckle = (cell_random(np.floor(d * 2.0), np.floor(t * 44), 33) > 0.84) & (d > 5) & (k < 4.6)
    colour = mix(colour, (150, 78, 44), 0.34 * freckle)
    # bluish white under the eye, above the corner of the mouth
    colour = mix(colour, (236, 240, 246), 0.62 * step(1.15, 0.6, np.hypot((d - 9.6) / 3.6, (h + 5.0) / 1.7)) * sides)
    # the gills shine red through the thin cover
    glow = step(1.15, 0.45, np.hypot((d - 19.4) / 3.6, (h + 4.4) / 3.4) + 0.35 * (noise(d * 0.8, h * 0.8, 27) - 0.5)) * sides
    colour = mix(colour, (232, 92, 72), 0.72 * glow)
    colour = mix(colour, (252, 226, 214), 0.75 * step(1.1, 0.7, np.hypot((d - 16.2) / 1.0, (h + 4.4) / 0.7)) * sides)
    colour *= (1 - 0.20 * sides * ~behind * (d > 8) * (h < 0.5) * step(1.3, 0.1, crease))[..., None]
    colour = mix(colour, (255, 214, 176), 0.45 * behind * sides * step(0.15, 0.4, crease) * step(1.3, 0.6, crease) * (h > -8.5))
    # a brown streak from the eye down to the mouth and one behind the eye
    streak, _ = paintkit.polyline_distance(d, h, [(8.6, -2.0), (7.0, -4.3)])
    colour = mix(colour, (150, 92, 48), 0.46 * step(0.9, 0.4, streak) * sides)
    colour = mix(colour, (255, 222, 170), 0.60 * (ring > GILL_RING - 0.10) * (k > 2) * (k < 5.2))
    colour = mix(colour, (156, 78, 52), 0.45 * (np.abs(ring - GILL_RING + 0.13) < 0.025) * (k > 2) * (k < 5.2))
    lip, fold, line = lips(h, d)
    colour = mix(colour, (250, 232, 128), 0.75 * lip)
    colour = mix(colour, (142, 108, 44), 0.55 * fold)
    colour = mix(colour, (110, 66, 34), 0.75 * line)
    colour = mix(colour, (92, 58, 30), 0.80 * (np.hypot((d - 4.2) / 0.40, (h - 1.7) / 0.40) < 1))      # nostril
    return colour


INK = [(24, 24, 34), (28, 28, 40), (38, 40, 58), (46, 49, 72), (42, 45, 66), (34, 36, 54), (30, 31, 46)]
SHINE = (112, 124, 172)


def paint_male_head(h, d, k, ring, t, trunk):
    """Black as far as the root of the pectoral fins. A blue sheen on snout, cheek, gill cover and lips keeps its form."""
    crease, behind, sides = relief(h, d, k)
    colour = ramp(k, np.arange(7), INK)

    def shine(at, height, long, tall, strength, slope=0.0):
        away = np.hypot((d - at) / long, (h - height - slope * (d - at)) / tall)
        return mix(colour, SHINE, strength * step(1.0, 0.0, away) * sides)
    colour = shine(9.5, -4.2, 4.6, 1.9, 0.62, -0.30)        # cheek below the eye
    colour = shine(20.6, -3.2, 3.2, 3.2, 0.62)              # the bulge of the gill cover
    colour = shine(5.8, 1.2, 2.2, 1.6, 0.50, 0.55)          # side of the snout
    colour = shine(17.0, 1.7, 3.0, 1.0, 0.38)               # temple
    colour = mix(colour, (12, 12, 20), 0.75 * sides * ~behind * (d > 8) * (h < 0.4) * step(1.1, 0.1, crease))
    colour = mix(colour, (104, 116, 162), 0.55 * behind * sides * step(0.12, 0.35, crease) * step(1.1, 0.5, crease) * (h > -8.8))
    colour = mix(colour, (124, 136, 184), 0.60 * (ring > GILL_RING - 0.11) * (k > 2) * (k < 5.0))
    colour = mix(colour, (10, 10, 16), 0.70 * (np.abs(ring - GILL_RING + 0.15) < 0.030) * (k > 2) * (k < 5.0))
    lip, fold, line = lips(h, d)
    colour = mix(colour, (92, 102, 146), 0.75 * lip)
    colour = mix(colour, (12, 12, 20), 0.70 * fold)
    colour = mix(colour, (8, 8, 14), 0.90 * line)
    colour = mix(colour, (8, 8, 14), 0.90 * (np.hypot((d - 4.2) / 0.40, (h - 1.7) / 0.40) < 1))
    # On the nape the black ends behind the eyes, against orange-red skin, and runs out in fine pale and dark freckles.
    edge = np.interp(k, [0, 1, 2, 2.7, 3.2], [14.6, 15.0, 17.4, 21.5, 30.0]) + 1.6 * (noise(d * 1.1, t * 22, 81) - 0.5)
    nape = step(edge - 0.4, edge + 0.6, d)
    skin = ramp(k, [0, 1, 2, 3], [(206, 92, 20), (216, 98, 22), (248, 120, 30), (255, 144, 44)])
    speck = cell_random(np.floor(d * 2.0), np.floor(t * 44), 33)
    skin = mix(skin, (70, 34, 26), 0.60 * (speck > 0.72) * step(edge + 4.5, edge, d))
    colour = mix(colour, skin, nape)
    return mix(colour, (190, 196, 214), 0.45 * (speck < 0.10) * step(3.0, 1.0, np.abs(d - edge)) * (d > 12) * (k < 3.4))


def paint_jaw(attrs, male):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    if male:
        colour = ramp(k, [1.0, 1.35, 1.8, 3.0, 4.0], [(98, 108, 152), (86, 96, 138), (44, 47, 70), (32, 34, 50), (30, 31, 46)])
        return mix(colour, (8, 8, 14), 0.75 * (k < 1.12))
    colour = ramp(k, [1.0, 1.6, 2.2, 3.0, 4.0], [(250, 230, 124), (242, 222, 124), (240, 232, 176), (246, 238, 212), (246, 236, 216)])
    colour = mix(colour, (164, 124, 60), 0.40 * (np.abs(k - 1.75) < 0.12) * (d > 1.6))
    return mix(colour, (120, 76, 36), 0.60 * (k < 1.12))


def paint_eye(attrs, male):
    """An orange iris with a thin golden ring around the round pupil and one highlight; that of the male is dark
    red and sits in a black socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    if male:
        iris, ring, rim = [(168, 52, 38), (150, 42, 32), (112, 30, 26), (76, 22, 22)], (226, 84, 50), [(64, 70, 104), (48, 51, 76), (36, 38, 56), (30, 31, 44)]
        dark = (14, 12, 18)
    else:
        iris, ring, rim = [(255, 176, 74), (250, 152, 52), (222, 116, 38), (178, 88, 32)], (255, 226, 130), [(252, 218, 176), (240, 176, 116), (196, 116, 60), (170, 98, 48)]
        dark = (138, 70, 34)
    colour = ramp(b, [-0.9, -0.3, 0.3, 0.9], iris)
    spokes = cell_random(np.floor((np.arctan2(b, a) / np.pi + 1) * 9), 0, 91)
    colour = mix(colour, dark, 0.26 * (spokes > 0.6) * (radius > 0.60) * (radius < 0.92))
    colour = np.where((radius < 0.56)[..., None], ring, colour)
    colour = np.where((radius < 0.44)[..., None], (12, 11, 15), colour)
    colour = np.where((radius > 0.97)[..., None], ramp(b, [-1.2, -0.3, 0.4, 1.2], rim), colour)
    colour = mix(colour, dark, 0.75 * (radius > 0.90) * (radius <= 1.01))
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.20)) < 0.09)[..., None], (250, 250, 244), colour)


THIN = 0.14 * U   # half the thickness of a drawn ray, a little more than half a texel
DASH = (176, 74, 48)


def rays_of(m, colour, ray_colour, strength=1.0, branch=9.0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.4 / DENSITY, 2.8 / DENSITY, m.gap))


def cut(m, dip=0.04):
    """Outline of a fin: the membrane hollows a little between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5)


def dashes(m, count, half=0.24, drift=0.35):
    """Rows of dashes on the rays, each a little further out from one ray to the next: they make the slanting lines of these fins."""
    ray = np.where(m.across < 0.5, m.cell, m.cell + 1)
    return (np.abs((m.along * count + drift * ray) % 1 - 0.5) < half) & (m.ray < THIN) & (m.along > 0.08)


# Clear fins cannot be drawn see-through, so they get a pale rosy sand between the colour of the flank and the water.
CLEAR = [(232, 194, 160), (238, 212, 186), (236, 218, 200), (228, 212, 200)]
GOLD = [(242, 156, 26), (255, 178, 36), (255, 190, 50), (255, 184, 50)]


def blue_edge(m, colour, strength=1.0, width=0.75):
    """The light blue seam: a bright scallop between two rays each, as if of small beads."""
    seam = m.along > 1 - width * U / np.maximum(m.gap * 0 + 5.0 * U, U)
    bead = step(0.02, 0.18, m.across) * step(0.98, 0.82, m.across)
    return mix(colour, (150, 200, 255), strength * seam * (0.55 + 0.45 * bead))


def paint_crest(m, male):
    """The first fin: small, blotched, with a white tip."""
    if male:
        colour = ramp(m.along, [0, 0.4, 0.8, 1], [(222, 140, 30), (220, 196, 74), (206, 208, 118), (230, 232, 190)])
        colour = mix(colour, (52, 44, 34), 0.72 * (np.abs(m.across - 0.45) < 0.22) * (m.along > 0.10) * (m.along < 0.85))
        return rays_of(m, colour, (96, 70, 30), 0.6), cut(m, 0.10)
    colour = ramp(m.along, [0, 0.45, 0.85, 1], [(206, 134, 82), (226, 160, 106), (242, 222, 194), (250, 246, 236)])
    blotch = step(0.50, 0.62, noise(m.position * 4.5 + 2, m.along * 3.6, 13))
    colour = mix(colour, (140, 66, 38), 0.62 * blotch * (m.along < 0.86))
    return rays_of(m, colour, (140, 70, 40), 0.62), cut(m, 0.10)


def paint_sail(m, male):
    if male:
        colour = rays_of(m, ramp(m.along, [0, 0.3, 0.8, 1], GOLD), (196, 104, 14), 0.62)
        return blue_edge(m, colour, step(0.12, 0.35, m.position)), cut(m, 0.06)
    colour = rays_of(m, ramp(m.along, [0, 0.25, 0.75, 1], CLEAR), (206, 140, 106), 0.55)
    return mix(colour, DASH, 0.80 * dashes(m, 3.6)), cut(m, 0.12)


def paint_flag(m, male):
    if male:
        colour = rays_of(m, ramp(m.along, [0, 0.3, 0.8, 1], GOLD), (196, 104, 14), 0.60, branch=0.7)
        return blue_edge(m, colour, 0.9 * step(0.55, 0.80, m.position), 0.6), cut(m)
    colour = rays_of(m, ramp(m.along, [0, 0.25, 0.75, 1], CLEAR), (206, 140, 106), 0.50)
    return mix(colour, DASH, 0.74 * dashes(m, 4.2)), cut(m)


def paint_anal(m, male):
    if male:
        colour = rays_of(m, ramp(m.along, [0, 0.3, 0.8, 1], [(226, 130, 24), (250, 158, 34), (252, 172, 44), (244, 170, 48)]), (200, 104, 18), 0.55)
        return blue_edge(m, colour, 1.0, 0.95), cut(m, 0.10)
    colour = rays_of(m, ramp(m.along, [0, 0.3, 0.8, 1], [(232, 176, 140), (238, 194, 162), (240, 212, 190), (246, 232, 218)]), (206, 120, 84), 0.55)
    bars = step(0.25, 0.75, noise(m.position * 9, 0.5, 15))
    return mix(colour, (190, 96, 66), 0.34 * bars * (m.along < 0.85)), cut(m, 0.14)


def paint_pectoral(m, male):
    """A yellowish fan. Its lower rays are thick, and the membrane between their tips is cut in."""
    lower = step(0.55, 0.75, m.position)
    dip = 0.05 + 0.38 * lower
    keep = m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.6)
    keep |= (m.ray < np.where(lower > 0.4, 0.20, 0.14) * U) & (m.along <= 1.02) & (m.along > -0.5)
    if male:
        colour = rays_of(m, ramp(m.along, [0, 0.3, 0.8, 1], [(232, 176, 36), (226, 186, 34), (222, 186, 40), (214, 172, 40)]), (170, 116, 16), 0.58)
        return mix(colour, (244, 208, 70), 0.55 * lower * (m.ray < THIN)), keep
    colour = rays_of(m, ramp(m.along, [0, 0.2, 0.7, 1], [(226, 156, 100), (220, 174, 114), (212, 180, 124), (202, 176, 126)]), (164, 112, 50), 0.62)
    colour = mix(colour, (236, 206, 118), 0.60 * lower * (m.ray < 1.3 * THIN))
    return mix(colour, (146, 76, 46), 0.62 * dashes(m, 4.4, half=0.20, drift=0.0) * (lower < 0.7)), keep


def paint_pelvic(m, male):
    """Two rays like legs, joined by skin only at their root."""
    half = np.interp(m.along, [0, 0.5, 1], [0.48, 0.40, 0.26]) * U
    keep = (m.ray < half) & (m.along < 1.03) | m.inside & (m.along < 0.24)
    if male:
        colour = ramp(m.along, [0, 0.45, 0.8, 1], [(28, 28, 40), (32, 33, 50), (70, 82, 130), (176, 204, 252)])
        return mix(colour, (178, 206, 252), 0.75 * (m.along > 0.5) * (m.cell + m.across > 0.5)), keep
    return ramp(m.along, [0, 0.4, 1], [(240, 214, 186), (238, 230, 218), (226, 232, 238)]), keep


def paint_caudal(m, male):
    outer = np.abs(m.position * 2 - 1)
    if male:
        colour = rays_of(m, ramp(m.along, [0, 0.3, 0.8, 1], GOLD), (200, 112, 16), 0.46)
        return mix(colour, (222, 118, 18), 0.40 * step(0.75, 0.95, outer)), cut(m, 0.03)
    colour = rays_of(m, ramp(m.along, [0, 0.25, 0.75, 1], CLEAR), (212, 146, 112), 0.50, branch=0.60)
    colour = mix(colour, (214, 112, 74), 0.45 * step(0.70, 0.95, outer))
    ray = np.where(m.across < 0.5, m.cell, m.cell + 1)
    colour = mix(colour, DASH, 0.72 * (np.abs((m.along * 4.6 + 0.12 * (ray % 2)) % 1 - 0.5) < 0.22) * (m.ray < 1.3 * THIN) * (m.along > 0.12))
    white = np.hypot((m.along - 0.13) / 0.12, (m.position - 0.24) / 0.16) < 1
    return mix(colour, (252, 246, 236), 0.85 * white), cut(m, 0.03)


def paint(model, parts, male):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, male)[mask], True
    for name, plain in (("mouth", (120, 60, 66) if male else (224, 160, 130)), ("gills", (20, 18, 26) if male else (150, 74, 54))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # the tentacle narrows to a point
    mask, attrs = paintkit.bake(faces, "tentacle", WIDTH, HEIGHT)
    colour[mask] = (34, 36, 52) if male else (196, 108, 54)
    alpha[mask] = (np.abs(attrs[..., 0]) < 0.5 - 0.28 * attrs[..., 1])[mask]
    painters = {"crest": paint_crest, "sail": paint_sail, "flag": paint_flag, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), male)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def lower_dorsals(clip, front, back):
    """Lets the dorsal fins sink into the back. They turn about the point where the two bones meet, so the second fin stays whole."""
    clip.hold("dorsal_fin_1", "rotation", (front, 0, 0)).hold("dorsal_fin_2", "rotation", (-back, 0, 0))


def pulse(phase, start, end):
    """Rises from 0 to 1 and falls back between two phases."""
    share = np.clip((phase - start) / (end - start), 0, 1)
    return np.sin(np.pi * share) ** 2


def animations():
    clips = {}

    # Sitting on the rock, propped on the pelvic fins. It only breathes, now and then looks aside and flicks
    # its first dorsal fin. Nothing here lifts or tips the body, so that it keeps its hold on the ground.
    idle = animkit.Clip(3.6, 72)

    def look(phase):                    # a quick turn, held for a while, and back
        return step(0.42, 0.48, phase) - step(0.80, 0.90, phase)
    idle.rotate("body", lambda phase: (0, 5.0 * look(phase), 0))
    idle.rotate("rear", lambda phase: (0, -6.0 * look(phase), 0))
    idle.rotate("tail", lambda phase: (0, 1.0 * look(phase) + 0.8 * animkit.sine(phase, 1), 0))
    idle.rotate("caudal_fin", lambda phase: (0, 1.6 * animkit.sine(phase, 1, 50), 0))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, animkit.sine(phase, 4)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (6.0 * (pulse(phase, 0.12, 0.20) + pulse(phase, 0.21, 0.29) + 0.8 * pulse(phase, 0.62, 0.72)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 2.0 * animkit.sine(phase, 4, 60), 0))
    clips["idle"] = idle

    # A hop from stone to stone: the pectoral fins row together, the body bends with them.
    swim = animkit.Clip(0.6667, 24)
    animkit.yaw_wave(swim, [("body", -2.6, 0), ("rear", 7.0, 50), ("tail", 9.0, 100), ("caudal_fin", 12.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (14 + 24 * animkit.sine(phase, 2)), s * (8 + 12 * animkit.sine(phase, 2, 80))))
        swim.hold(f"pelvic_{side}", "rotation", (26, sign * 12, 0))
    swim.track("root", "position", lambda phase: (0, 0.03 + 0.012 * animkit.sine(phase, 1), 0))
    swim.rotate("root", lambda phase: (-1.5 * animkit.sine(phase, 1, 90), 0, 0))
    lower_dorsals(swim, 3, 3)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, all fins laid on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.2, 0), ("rear", 11.0, 50), ("tail", 12.0, 100), ("caudal_fin", 17.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 38, -sign * 24))
        dart.hold(f"pelvic_{side}", "rotation", (30, sign * 26, 0))
    lower_dorsals(dart, 9, 8)
    dart.hold("anal_fin", "position", (0, 1.8 * U, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -4.6 * U + 4.5 * U * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -18), ("tail", -14), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (38 - 5 * max(0.0, curl(phase))), -s * 24))
        flop.hold(f"pelvic_{side}", "rotation", (30, sign * 26, 0))
    lower_dorsals(flop, 5, 5)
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
