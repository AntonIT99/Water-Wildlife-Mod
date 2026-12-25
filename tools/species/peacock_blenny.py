"""Peacock blenny (Salaria pavo): model, both textures and animations.

    python tools/species/peacock_blenny.py            writes the four asset files
    python tools/species/peacock_blenny.py --layout   writes a texture that shows the layout instead

A fish of 10 cm total length at real size: 16 units to the block, so 1.6 units from the snout to the edge
of the tail. Lengths `d` behind the tip of the snout and heights `h` above the ground are given in percent of
the total length, as measured from photographs of a female and a male from the side.

It sits on the rock with its front raised: the head is propped on the two rays of each pelvic fin, which stand under the
throat like fingers, while the edge of the anal fin touches the ground at y = 0.

The grown male carries a high, rounded crest on his head. It hangs on a bone of its own, `crest_male`, whose
counterpart `crest` is empty, so that all the rest is shared by both sexes. His first dorsal rays are a little longer
too: the sheet is as high as his, and her texture leaves its edge clear.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "peacock_blenny"
WIDTH, HEIGHT = 256, 160
LENGTH = 1.6
U = LENGTH / 100            # one percent of the length
TEXELS = 2.0                # to the percent: the blue lines are one texel wide, the dots two
DENSITY = TEXELS / U
EYE_DENSITY = 3.4 / U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 18.0, 13.5, 2.60),
    (1.0, 19.8, 12.9, 3.20),
    (3.9, 24.0, 12.0, 4.50),
    (7.5, 26.1, 10.6, 5.50),
    (12.0, 26.9, 9.1, 6.20),
    (17.0, 27.3, 8.1, 6.30),
    (25.0, 27.0, 6.7, 6.10),
    (31.0, 26.4, 6.3, 5.70),
    (45.0, 22.9, 5.6, 4.40),
    (58.0, 19.8, 5.0, 3.20),
    (68.0, 17.6, 4.9, 2.40),
    (76.0, 16.0, 5.3, 1.80),
    (84.0, 14.4, 6.3, 1.25),
    (89.0, 13.6, 6.9, 0.95),
])
MOUTH_CORNER = 4.4
JOINTS = (45.0, 68.0, 84.0)       # body | rear | tail | caudal fin
AXIS = 10.3                       # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back.
BODY_SHAPE = [(0.50, 0.045), (0.93, 0.28), (1.00, 0.64), (0.60, 0.95)]
TAIL_SHAPE = [(0.66, 0.10), (1.00, 0.34), (1.00, 0.66), (0.66, 0.90)]
POINTS = 6      # of a half ring
LIP = 3         # index of the point on the lips, and lower on the flank behind them: the texture is anchored there
STEP = np.array([0.0, 0.3, 0.95, 1.0, 0.4, 0.0]) * U      # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet, slanting down to its corner."""
    return 15.8 - d * 1.2 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.64 * w, y(b + 0.12 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [1.4 * U, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def rings():
    m = y(mouth(0))
    palate = (0, m - 0.0008, z(0))
    # the blunt front of the snout leans back only a little
    snout = rounded([(0, y(top(1.0)), z(1.0)), (0.60 * half_width(0), y(18.9), z(0.8)), (0.98 * half_width(0), y(17.3), z(0.25)),
                     (0.98 * half_width(0), m, z(0)), palate, palate], 0.0)
    corner = section([3.7, 3.8, 4.2, MOUTH_CORNER, MOUTH_CORNER, MOUTH_CORNER], [(0.46, 0.04), (0.84, 0.32), (1.0, 0.0), (0.6, 0.0)])
    corner[LIP:] = chin_points(MOUTH_CORNER)
    # The crown is narrow; the cheeks below are full.
    cheek = section([9.6, 9.6, 10.2, 10.0, 8.6, 8.2], [(0.47, 0.035), (0.88, 0.29), (1.04, 0.66), (0.62, 0.95)])
    gill = section([15.6, 16.0, 17.6, 17.2, 14.4, 13.4], [(0.48, 0.04), (0.92, 0.29), (1.04, 0.66), (0.62, 0.96)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.25 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] += np.array([-0.7, -0.6, -0.2, 0.2, 0.4, 0.5]) * U
    fork[:, 2] += np.array([3.6, 4.2, 5.0, 5.0, 4.2, 3.6]) * U
    return [snout, corner, cheek, gill, shoulder,
            section([29.0, 29.0, 29.0, 29.0, 28.0, 27.0], BODY_SHAPE),
            section(JOINTS[0], BODY_SHAPE), section(57.0, BODY_SHAPE), section(JOINTS[1], BODY_SHAPE), section(JOINTS[2], TAIL_SHAPE), fork]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 6, 8, 9
EYE = dict(d=5.0, h=21.1, x=3.95, radius=1.75 * U)
EYE_LOOK = (0.91, 0.20, -0.32)   # a little upwards and forwards
SOCKET = 1.28                    # the raised rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# The male's crest: its ridge as (d, h), and how full it is at each point; it starts and ends flush with the head.
RIDGE = [(1.0, 20.0, 0.0), (1.8, 25.0, 0.80), (4.0, 29.6, 1.0), (7.6, 31.5, 1.0), (11.2, 30.6, 0.92), (12.5, 26.8, 0.0)]
CREST_FOOT = [1.2, 2.6, 4.8, 8.0, 11.2, 13.2]     # d of its lower edge, which lies on the head at this line between the points of a ring:
CREST_LINE = 1.45

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal": (2, 66), "anal": (2, 118), "caudal": (192, 2), "pectoral": (164, 66), "pelvic": (110, 118), "crest": (164, 124), "eye": (208, 108),
          "jaw": (226, 40), "front": (240, 42), "mouth": (228, 68), "gills": (238, 68)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def rise(bases, heights, leans, down=False):
    """Rays from the outline of the body at `bases`, each so much higher and further back at its tip."""
    edge, sign = (bot, -1) if down else (top, 1)
    return [((float(d * U), float(y(edge(d)))), (float((d + lean) * U), float(y(edge(d) + sign * height)))) for d, height, lean in zip(bases, heights, leans)]


DORSAL_RAYS, ANAL_RAYS = 35, 26         # 12 spines and 23 soft rays; 2 spines and 24 soft rays
DORSAL_AT = np.linspace(14.0, 83.5, DORSAL_RAYS)
DORSAL_JOINT = 16                       # the column that stands where the body bends
DORSAL_AT[:DORSAL_JOINT + 1] = np.linspace(14.0, JOINTS[0], DORSAL_JOINT + 1)
DORSAL_AT[DORSAL_JOINT:] = np.linspace(JOINTS[0], 83.5, DORSAL_RAYS - DORSAL_JOINT)
WHERE = np.linspace(0, 1, DORSAL_RAYS)
HIS = np.interp(WHERE, [0, 0.06, 0.16, 0.26, 0.45, 0.80, 0.93, 1], [3.4, 6.4, 9.0, 9.0, 7.8, 7.8, 6.6, 4.2])
HERS = np.interp(WHERE, [0, 0.06, 0.16, 0.26, 0.45, 0.80, 0.93, 1], [3.0, 5.2, 6.7, 7.1, 7.2, 7.6, 6.4, 4.0])


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, h), in units."""
    dorsal = rise(DORSAL_AT, HIS, np.interp(WHERE, [0, 0.1, 0.3, 1], [2.2, 4.2, 5.2, 5.6]))
    where = np.linspace(0, 1, ANAL_RAYS)
    at = np.linspace(39.5, 83.5, ANAL_RAYS)
    anal = rise(at, np.interp(where, [0, 0.06, 0.2, 0.75, 0.93, 1], [3.6, 4.7, 5.0, 4.7, 4.4, 3.2]), np.interp(where, [0, 0.2, 1], [1.8, 2.8, 4.6]), down=True)

    # Tail fin: a fan with a rounded edge.
    spread = np.linspace(-1, 1, 11)
    far = np.interp(np.abs(spread), [0, 0.4, 0.8, 1], [100.0, 99.6, 97.6, 95.2])
    wide = np.interp(np.abs(spread), [0, 0.4, 0.8, 1], [0, 3.0, 5.9, 7.0])
    caudal = [((85.4 * U, y(AXIS + 2.7 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the upper edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # a large rounded fan; the lower rays are thick and free at their tips
        length = np.interp(t, [-1, -0.6, -0.2, 0.2, 0.6, 1], [9.4, 12.6, 15.8, 17.4, 16.4, 13.0]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-42, -6, 26]))
        base = np.array([0.5 * abs(t), 2.9 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = [((0.0, 0.5 * U), (11.2 * U, 1.5 * U)), ((0.0, -0.5 * U), (9.8 * U, -1.5 * U))]
    more = dict(pad=0.6 * U, embed=2.2 * U)
    return {
        "dorsal": Fin(dorsal, [0, 2, 6, DORSAL_JOINT, 29, 34], **more),
        "anal": Fin(anal, [0, 2, 18, 25], pad=0.5 * U, embed=1.8 * U),
        "caudal": Fin(caudal, [0, 3, 7, 10], pad=0.6 * U, embed=2.4 * U),
        "pectoral": Fin(pectoral, [0, 4, 8, 12], pad=0.6 * U, embed=2.0 * U),
        "pelvic": Fin(pelvic, [0, 1], pad=0.6 * U, embed=1.6 * U),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The pectorals are spread
# to both sides; the pelvic rays stand on the rock like fingers, under the throat.
PECTORAL_ORIGIN = np.array([5.7 * U, y(13.4), z(18.6)])
PECTORAL_ALONG = unit([0.55, -0.30, 0.78])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.30, 0.86, 0.42]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.8 * U, y(9.6), z(12.4)])
PELVIC_ALONG = unit([0.34, -0.80, 0.42])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.45, 0.10, -1.0]), PELVIC_ALONG))


def on_skin(lines, line, d):
    """Point of the skin at the length `d` on a line of the rings; a broken number lies between two lines."""
    k = int(line)
    way = np.array([ring[k] + (line - k) * (ring[k + 1] - ring[k]) for ring in lines])
    return np.array([np.interp(z(d), way[:, 2], way[:, axis]) for axis in range(3)])


def crest_rings(skin):
    """Half rings of the crest: ridge, shoulder and foot. The foot is sunk a little into the skin of the head."""
    result = []
    for (d, h, full), foot_d in zip(RIDGE, CREST_FOOT):
        foot = on_skin(skin, CREST_LINE, foot_d) - (0.35 * U, 0, 0)
        ridge = np.array([0.0, y(h), z(d)])
        if full:
            shoulder = np.array([0.76 * full * foot[0], ridge[1] - 1.25 * U, z(d) + 0.3 * (foot[2] - z(d))])
        else:
            shoulder = (ridge + foot) / 2
        result.append(np.array([ridge, shoulder, foot]))
    return result


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(12.0)), 0))
    body = model.bone("body", "root", (0, float(y(12.0)), float(z(36))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("crest", "body", (0, float(y(25.0)), float(z(7))))
    # The fin is one, so both halves hinge at the same point.
    hinge = (0, float(y(top(JOINTS[0]))), float(z(JOINTS[0])))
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
            if 1 <= k <= 3:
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
    for index, mesh, chosen in ((FIRST_REAR, rear, [0, 1, 2, 3, 5]), (FIRST_TAIL, tail, [0, 2, 3, 5]), (FIRST_CAUDAL, caudal, [0, 2, 3, 5])):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.87, 0.95, 1) + centre - (0, 0, 1.0 * U + 0.26 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # Lower jaw: a wedge of its own.
    def jaw_ring(d, scale=1.0):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - 0.0020, z(d)), (lip[0], lip[1] - 0.0008, z(d)), *below], d)
    chin = Loft([jaw_ring(0.3, 0.96), jaw_ring(MOUTH_CORNER + 0.2, 1.012) - (0, 0.0015, 0)], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) + 1 - np.floor(chin.bounds()[0])
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(14.8), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        corners = [0, 1, 2, 3]
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (0.8, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body)
    crest = model.male["crest"] = Mesh()
    add_crest(crest, loft.rings)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    # The long dorsal fin is one sheet, divided where the body bends.
    whole = Mesh()
    parts["dorsal"].add_to(whole, corner=LAYOUT["dorsal"], island="dorsal", **midline)
    front_columns = parts["dorsal"].columns.index(DORSAL_JOINT)
    model.mesh("dorsal_fin_1").faces += whole.faces[:front_columns]
    model.mesh("dorsal_fin_2").faces += whole.faces[front_columns:]
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.019)
    return model, parts


def add_crest(mesh, skin):
    """Unrolled from the ridge down, so that its flat top is not smeared on the texture."""
    half = crest_rings(skin)
    x, v = LAYOUT["crest"]
    highest = max(h for _, h, _ in RIDGE)
    flat = []
    for (d, h, _), ring in zip(RIDGE, half):
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1])))]) / U
        flat.append([(x + 1 + ((ring[j, 2] + LENGTH / 2) / U - RIDGE[0][0]) * TEXELS, v + 1 + (highest - h + arc[j]) * TEXELS) for j in range(3)])
    for i in range(len(half) - 1):
        for k in range(2):
            corners = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)]
            for side in (1, -1):
                mesh.add([half[a][b] * (side, 1, 1) for a, b in corners], [flat[a][b] for a, b in corners], inside=(0, y(23), z(7.5)), island="crest",
                         attrs=[tuple(half[a][b]) for a, b in corners], mirrored=side < 0)


def add_eyes(body):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, high and far in front on the head.
    Returns a flat square that stands for the right eye from afar."""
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

    foot, dome = circle(SOCKET, -0.85), circle(0.86, 0.75)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.15, 0.6)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

GIRTH = [0.00, 0.12, 0.24, 0.38, 0.55, 0.72, 0.86, 1.00]      # from the back to the belly
SAND = [(150, 134, 78), (158, 141, 82), (196, 178, 104), (234, 212, 126), (240, 216, 130), (252, 228, 146), (255, 230, 158), (238, 214, 156)]
DARK = [(86, 66, 38), (92, 70, 40), (118, 90, 52), (142, 108, 62), (156, 120, 70), (196, 160, 98), (232, 208, 154), (232, 212, 170)]
MALE_SAND = [(112, 92, 42), (120, 98, 44), (156, 130, 56), (200, 166, 72), (212, 172, 76), (224, 178, 88), (226, 182, 104), (206, 168, 104)]
MALE_DARK = [(40, 34, 24), (44, 37, 26), (58, 48, 32), (76, 62, 38), (104, 82, 44), (162, 124, 60), (210, 166, 92), (204, 166, 102)]
BLUE, MALE_BLUE = (226, 244, 240), (162, 230, 255)
BARS = [(21.5, 3.0), (32.5, 3.2), (43.5, 3.0), (54.0, 2.7), (63.5, 2.3), (72.0, 2.0), (79.5, 1.6)]      # dark bars: place, half width


def dots(d, h, male):
    """Rows of light dots over the hind part, and dashes further in front, on a grid in which each other row is shifted."""
    pitch, row = 2.75, 2.35
    line = np.floor(h / row)
    column = np.floor(d / pitch + 0.5 * (line % 2))
    at_d = (column + 0.5 - 0.5 * (line % 2) + 0.34 * (cell_random(column, line, 3) - 0.5)) * pitch
    at_h = (line + 0.5 + 0.30 * (cell_random(column, line, 4) - 0.5)) * row
    # a texel is half a percent wide: snapped to texels, so that every dot is a full square of two by two
    snap = lambda v: np.round(v * TEXELS) / TEXELS
    tall = np.where((d < 52) & (cell_random(column, line, 6) > 0.45), 1.05, 0.52)
    seen = cell_random(column, line, 5) > np.interp(d, [16, 40, 60], [0.45, 0.20, 0.06])
    return (np.abs(d - snap(at_d)) < 0.5) & (np.abs(h - snap(at_h)) < tall) & seen


def paint_skin(attrs, male):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, h / U
    sand, dark = ramp(t, GIRTH, MALE_SAND if male else SAND), ramp(t, GIRTH, MALE_DARK if male else DARK)
    blue = MALE_BLUE if male else BLUE

    ragged = 1.3 * (noise(d * 0.40, t * 7, 17) - 0.5)
    share, lines = np.zeros(d.shape), np.zeros(d.shape)
    for number, (at, half) in enumerate(BARS):
        off = d - at - np.interp(at, [21, 80], [1.6, -1.2]) * (t - 0.4)
        # A bar is darkest under the dorsal fin, paler at mid flank and has a second blotch there.
        strength = np.interp(t, [0, 0.36, 0.50, 0.62, 0.80], [1, 1, 0.62, 0.72, 0.0])
        share = np.maximum(share, step(half + 0.7, half - 0.5, np.abs(off + ragged)) * strength)
        if number > 3:
            continue
        for sign in (-1, 1):            # both its edges are drawn with a fine light line, a little wavy and broken
            wave = 0.55 * np.round(np.sin(h * 0.9 + number * 2.1 + sign))
            start, end = 0.17 + 0.05 * (sign > 0), (0.66, 0.60, 0.50, 0.38)[number] - 0.07 * (sign > 0)
            gap = np.abs(t - (0.40 + 0.05 * sign + 0.02 * number)) < 0.022
            lines = np.maximum(lines, (np.abs(off - sign * (half + 0.2) - wave * 0.5) < 0.29) * (t > start) * (t < end) * ~gap)
        if number < 3:                  # a shorter one in the pale space behind it
            lines = np.maximum(lines, (np.abs(off - half - 2.5 - 0.3 * np.sin(h)) < 0.27) * (t > 0.26) * (t < 0.46))
    mottle = step(0.50, 0.68, noise(d * 0.5 + 3, t * 11, 5)) * (t < 0.75)
    colour = mix(sand, dark, np.maximum(share, 0.30 * mottle) * (0.92 if male else 0.80))
    spots = dots(d, h, male) & (t > 0.14) & (t < 0.86) & (d > 26) & (d < 88)
    spots &= (d > 50) | (t > np.interp(d, [26, 50], [0.62, 0.40]))
    colour = mix(colour, blue, (1.0 if male else 0.82) * np.maximum(lines, spots))
    # the yellowish flesh where the tail fin begins
    colour = mix(colour, (214, 160, 72) if male else (240, 214, 140), 0.5 * step(84, 88, d) * ~spots)

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.06, 0.18, 0.50, 0.80, 1.0], [0.90, 0.97, 1.0, 1.0, 0.95, 0.94])[..., None]
    colour *= (1 - 0.28 * step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * (k > 1) * (k < 4.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t, male), colour)


OCELLUS = (9.0, 22.2)           # the dark spot behind the eye
# Light lines of the head, and dots round and below the eye, as (d, h).
STROKES = [[(5.7, 23.4), (6.6, 25.2), (7.6, 26.4)], [(12.4, 25.9), (12.9, 23.6), (12.5, 21.3), (13.0, 19.8)], [(15.7, 25.0), (15.9, 22.4)]]
DOTS = [(2.4, 20.4), (2.9, 18.4), (4.4, 17.6), (6.0, 18.2), (5.4, 16.4), (7.4, 17.3), (8.0, 18.8), (3.2, 16.7)]
STREAKS = [[(9.6, 16.2), (10.9, 14.4), (11.6, 12.6)], [(12.6, 18.4), (13.6, 16.0)], [(6.4, 13.8), (8.0, 11.8)]]       # dusky, on the cheek


def paint_head(h, d, k, ring, t, male):
    """Dark over the nape, a yellow cheek with dusky streaks, and the spot behind the eye with its light ring."""
    stops = [0, 1, 2, 3, 4, 5]
    if male:
        colour = ramp(k, stops, [(132, 100, 48), (138, 104, 48), (184, 144, 62), (226, 172, 74), (232, 178, 90), (206, 160, 92)])
        dusk = (62, 48, 32)
    else:
        colour = ramp(k, stops, [(150, 130, 76), (158, 138, 80), (204, 182, 108), (242, 214, 134), (250, 226, 160), (234, 214, 168)])
        dusk = (128, 98, 58)
    sides = (k > 0.7) & (k < 4.4)
    # the dark band from the crown over the spot down to the edge of the gill cover
    band = step(5.6, 7.0, d) * step(14.6, 12.6, d) * step(18.2, 20.4, h + 0.25 * (d - 9))
    colour = mix(colour, dusk, (0.82 if male else 0.62) * band)
    colour = mix(colour, dusk, 0.34 * step(0.52, 0.70, noise(d * 0.42 + 5, t * 9, 3)) * step(3.6, 2.6, k))
    colour = mix(colour, dusk, (0.42 if male else 0.22) * step(5.4, 4.0, d) * step(15.6, 17.0, h) * step(21.5, 20.0, h))      # the snout is dusky grey
    for streak in STREAKS:
        colour = mix(colour, dusk, (0.62 if male else 0.40) * step(0.95, 0.45, paintkit.polyline_distance(d, h, streak)[0]) * sides)
    # the fold of the upper lip and the line of the mouth
    colour = mix(colour, dusk, 0.35 * (d < 5.0) * (np.abs(h - mouth(d) - 1.6) < 0.30))
    colour = mix(colour, dusk, 0.70 * (d < 5.0) * (h < mouth(d) + 0.40) * (h > mouth(d) - 0.5))
    # the edge of the gill cover, light before the slit
    colour = mix(colour, (252, 206, 120) if male else (255, 236, 180), 0.42 * (ring > GILL_RING - 0.10) * (k > 2) * (k < 4.4))

    a, b = (d - OCELLUS[0] - 0.10 * (h - OCELLUS[1])) / 1.95, (h - OCELLUS[1]) / 2.75
    spot = np.hypot(a, b)
    blue = MALE_BLUE if male else BLUE
    colour = mix(colour, blue, (1.0 if male else 0.80) * (spot < 1.0) * sides)
    colour = mix(colour, (74, 46, 34) if male else (134, 98, 62), (np.hypot(a / 0.72, b / 0.79) < 1) * sides)
    lines = np.zeros(d.shape, bool)
    for stroke in STROKES:
        lines |= paintkit.polyline_distance(d, h, stroke)[0] < 0.31
    for x, v in DOTS:
        lines |= (np.abs(d - x) < 0.31) & (np.abs(h - v) < 0.40)
    return mix(colour, blue, (1.0 if male else 0.80) * lines * sides)


def paint_crest(attrs, male):
    """Orange on the forehead and the ridge; behind the eye the dark of the nape runs up into it."""
    x, h, d = attrs[..., 0] / U, attrs[..., 1] / U, (attrs[..., 2] + LENGTH / 2) / U
    colour = ramp(h, [20, 25, 30, 32], [(206, 142, 66), (232, 158, 72), (220, 154, 72), (190, 134, 66)])
    colour = mix(colour, (62, 48, 32), 0.80 * step(5.6, 7.0, d) * step(28.6, 26.0, h + 0.2 * (d - 8)))
    colour = mix(colour, (120, 78, 40), 0.45 * step(0.52, 0.66, noise(d * 0.34 + 2, h * 0.34, 8)))
    lines = paintkit.polyline_distance(d, h, [(5.7, 23.4), (6.2, 25.8), (7.5, 28.4)])[0] < 0.31
    lines |= paintkit.polyline_distance(d, h, [(10.4, 26.2), (10.6, 28.6)])[0] < 0.28
    return mix(colour, MALE_BLUE, lines)


def paint_front(attrs, male):
    """The snout from the front, with a few dots over the lip."""
    x, h = attrs[..., 0] / U, attrs[..., 1] / U
    colour = ramp(h, [15.6, 17.6, 19.8], [(196, 160, 92), (156, 128, 74), (176, 130, 62)] if male else [(214, 192, 128), (186, 164, 104), (168, 148, 90)])
    colour = mix(colour, (76, 56, 34), 0.60 * (h < 16.3))
    spots = (np.abs(x - 1.2) < 0.36) & (np.abs(h - 18.2) < 0.36)
    return mix(colour, MALE_BLUE if male else BLUE, 0.9 * spots)


def paint_jaw(attrs, male):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0], [(222, 176, 92), (220, 170, 84), (222, 176, 104), (206, 164, 100)] if male else [(244, 222, 150), (240, 216, 146), (244, 224, 170), (232, 214, 172)])
    colour = mix(colour, (90, 64, 38), (0.50 if male else 0.28) * (np.abs(d - 3.3) < 0.6) * (k > 1.2))
    return colour * np.where(d < 1.7, 0.80, 1.0)[..., None]       # the tip faces forwards and gets more light


def paint_eye(attrs, male):
    """A copper ring round the dark pupil, and round it the pale edge of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    rim = [(196, 156, 82), (150, 118, 64), (112, 88, 50), (124, 94, 50)] if male else [(222, 200, 128), (196, 172, 106), (150, 128, 78), (142, 122, 74)]
    colour = ramp(b, [-1.2, -0.3, 0.4, 1.2], rim)
    colour = np.where((radius < 1.02)[..., None], (232, 214, 170), colour)
    colour = np.where((radius < 0.84)[..., None], (176, 88, 48) if male else (206, 132, 62), colour)
    colour = np.where((radius < 0.52)[..., None], (18, 14, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.15)[..., None], (246, 248, 240), colour)


THIN = 0.27 * U   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0):
    """Draws the rays over a membrane, as far as they stand apart by more than two texels."""
    return mix(colour, ray_colour, strength * (m.ray < THIN) * step(1.6 / DENSITY, 2.6 / DENSITY, m.gap))


def cut(m, dip=0.04):
    """Outline of a fin: the membrane hollows a little between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5)


def paint_dorsal(m, male):
    """The dark bars of the back run up into its base; light slanting dashes follow the rays."""
    ratio = np.ones(m.position.shape) if male else np.interp(m.position, WHERE, HERS / HIS)
    along = m.along / ratio
    ray = np.where(m.across < 0.5, m.cell, m.cell + 1)
    d = np.interp(m.position, WHERE, DORSAL_AT)
    if male:
        colour = ramp(along, [0, 0.35, 0.8, 1], [(176, 126, 62), (206, 144, 70), (226, 164, 78), (238, 184, 100)])
        dark, blue = (66, 48, 32), MALE_BLUE
    else:
        colour = ramp(along, [0, 0.35, 0.8, 1], [(208, 184, 108), (228, 204, 126), (240, 220, 146), (250, 234, 176)])
        dark, blue = (138, 104, 60), BLUE
    bars = np.zeros(d.shape)
    for at, half in BARS:
        bars = np.maximum(bars, step(half + 1.0, half - 0.4, np.abs(d - at - 0.3)))
    colour = mix(colour, dark, (0.85 if male else 0.62) * bars * step(0.62, 0.30, along + 0.12 * (cell_random(ray, 0, 21) - 0.5)))
    colour = rays_of(m, colour, colour * 0.86, 0.8)
    # dashes on the rays: long ones on the male, dots on the female
    shift = cell_random(ray, 0, 9)
    if male:
        dash = (m.ray < THIN) & (along > 0.14 + 0.12 * shift) & (along < 0.52 + 0.22 * shift) & (np.abs(along - 0.36 - 0.10 * shift) > 0.05) & (ray % 2 == 0)
    else:
        dash = (m.ray < THIN) & (np.abs((along * 2.2 + 0.22 * ray) % 1 - 0.5) < 0.13) & (along > 0.08) & (along < 0.9)
    colour = mix(colour, blue, (0.95 if male else 0.75) * dash)
    outline = m.inside & (along <= 1 - 0.09 * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (along <= 1.02) & (m.along > -0.5)
    return colour, outline


def paint_anal(m, male):
    """Amber, with a light dash on each ray near its base, and free tips in a dark edge."""
    base = [(214, 156, 72), (222, 158, 74), (150, 108, 56)] if male else [(236, 208, 130), (240, 212, 136), (206, 172, 104)]
    colour = ramp(m.along, [0, 0.6, 1], base)
    colour = mix(colour, (74, 58, 44) if male else (150, 116, 72), (0.80 if male else 0.50) * (m.along > 0.80))
    blue = MALE_BLUE if male else BLUE
    colour = rays_of(m, colour, colour * 0.78, 0.7)
    colour = mix(colour, blue, (0.95 if male else 0.75) * (m.ray < THIN) * (m.along > 0.12) * (m.along < (0.50 if male else 0.32)))
    colour = mix(colour, blue, (1.0 if male else 0.70) * (m.ray < THIN) * (m.along > 0.90))
    return colour, m.inside & (m.along <= 0.90) | (m.ray < THIN) & (m.along <= 1.03) & (m.along > -0.5)


def paint_pectoral(m, male):
    """A large yellowish fan. Its lower rays are thick, and the membrane between their tips is cut in."""
    lower = step(0.55, 0.80, m.position)
    keep = m.inside & (m.along <= 1 - (0.05 + 0.22 * lower) * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.6)
    keep |= (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5) & (lower > 0.3)
    base = [(150, 108, 50), (160, 108, 48), (176, 120, 60)] if male else [(186, 164, 96), (192, 172, 106), (200, 182, 124)]
    colour = rays_of(m, ramp(m.along, [0, 0.4, 1], base), (206, 148, 76) if male else (228, 210, 148), 0.45)
    ray = np.where(m.across < 0.5, m.cell, m.cell + 1)
    speck = (np.abs((m.along * 3.6) % 1 - 0.5) < 0.16) & (m.along > 0.15) & (m.ray < THIN) & (cell_random(ray, np.floor(m.along * 3.6), 11) > 0.35)
    return mix(colour, (232, 190, 96) if male else (150, 122, 74), 0.28 * speck), keep


def paint_pelvic(m, male):
    """Two rays like fingers, joined by skin only at their root."""
    keep = (m.ray < 0.50 * U) & (m.along < 1.02) | m.inside & (m.along < 0.24)
    return ramp(m.along, [0, 0.5, 1], [(196, 146, 82), (208, 154, 96), (222, 176, 124)] if male else [(206, 186, 130), (214, 194, 146), (224, 208, 168)]), keep


def paint_caudal(m, male):
    """An amber fan with rows of light dots near its root; the male's edge is reddish."""
    base = [(198, 142, 66), (218, 154, 72), (196, 104, 66)] if male else [(236, 210, 132), (246, 222, 148), (250, 232, 176)]
    colour = ramp(m.along, [0, 0.6, 1], base)
    colour = rays_of(m, colour, colour * 0.80, 0.7)
    speck = (np.abs((m.along * 5.0) % 1 - 0.5) < 0.17) & (m.along > 0.12) & (np.abs(m.across - 0.5) < 0.36) & (cell_random(m.cell, np.floor(m.along * 5.0), 7) > np.where(m.along < 0.55, 0.42, 0.80))
    return mix(colour, MALE_BLUE if male else (176, 138, 82), (0.85 if male else 0.55) * speck), cut(m, 0.05)


def faces_of(model, male):
    """The faces seen from near on one sex. Her texture holds the plain colour of a crest she does not show."""
    return [face for name, bone in model.bones.items() for face in (model.male[name] if name in model.male else bone.mesh).faces if male or face.island != "crest"]


def paint(model, parts, male):
    faces = faces_of(model, male)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("front", paint_front), ("jaw", paint_jaw), ("eye", paint_eye), ("crest", paint_crest)):
        if name == "crest" and not male:
            continue
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, male)[mask], True
    for name, plain in (("mouth", (170, 104, 78)), ("gills", (96, 60, 36) if male else (150, 112, 70))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), male)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def lower_dorsals(clip, share):
    """Lets the dorsal fin sink into the back. Both halves are lowered alike, so that the sheet stays one."""
    for bone in ("dorsal_fin_1", "dorsal_fin_2"):
        clip.hold(bone, "position", (0, -share * U, 0))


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
        return step(0.32, 0.39, phase) - step(0.74, 0.84, phase)
    idle.rotate("body", lambda phase: (0, 5.0 * look(phase), 0))
    idle.rotate("rear", lambda phase: (0, -6.0 * look(phase), 0))
    idle.rotate("tail", lambda phase: (0, 1.0 * look(phase) + 0.8 * animkit.sine(phase, 1), 0))
    idle.rotate("caudal_fin", lambda phase: (0, 1.8 * animkit.sine(phase, 1, 50), 0))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 4)) ** 1.5, 0, 0))
    for bone in ("dorsal_fin_1", "dorsal_fin_2"):
        idle.track(bone, "position", lambda phase: (0, -1.7 * U * (1 - pulse(phase, 0.10, 0.24) - 0.8 * pulse(phase, 0.56, 0.70)), 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 2.5 * animkit.sine(phase, 3, 60), s * 1.5 * animkit.sine(phase, 3)))
    clips["idle"] = idle

    # Short low hops, close over the rock: the whole body winds, the pectoral fins row with it.
    swim = animkit.Clip(1.0, 40)
    animkit.yaw_wave(swim, [("body", -4.5, 0), ("rear", 10.0, 50), ("tail", 13.0, 100), ("caudal_fin", 16.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (14 + 18 * animkit.sine(phase, 2)), s * (8 + 10 * animkit.sine(phase, 2, 80))))
        swim.hold(f"pelvic_{side}", "rotation", (34, sign * 10, 0))
    swim.track("root", "position", lambda phase: (0, 0.045 + 0.03 * animkit.sine(phase, 1), 0))
    swim.rotate("root", lambda phase: (-2.5 * animkit.sine(phase, 1, -90), 0, 0))
    lower_dorsals(swim, 1.5)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, all fins laid on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -6.5, 0), ("rear", 13.0, 50), ("tail", 16.0, 100), ("caudal_fin", 19.0, 150)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (18, sign * 29, -sign * 14))
        dart.hold(f"pelvic_{side}", "rotation", (52, sign * 16, 0))
    lower_dorsals(dart, 4.2)
    dart.hold("anal_fin", "position", (0, 2.0 * U, 0))
    dart.hold("root", "position", (0, 0.03, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -5.4 * U + 4.5 * U * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -18), ("tail", -14), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (18, s * (29 - 5 * max(0.0, curl(phase))), -s * 14))
        flop.hold(f"pelvic_{side}", "rotation", (52, sign * 16, 0))
    lower_dorsals(flop, 2.8)
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 4 texels: shows the layout and any stretching."""
    faces = faces_of(model, True)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 4) + (ys // 4)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    faces = faces_of(model, True)
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    his = len(fish.male["crest"].faces)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar; the male's crest adds {his}")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for suffix, crested in (("", False), ("_male", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, crested)))
    if args.layout:
        every_face = faces_of(fish, True)
        for part in sorted({face.island for face in every_face}):
            every = np.concatenate([face.uvs for face in every_face if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
        for name, bone in fish.bones.items():
            if bone.mesh.faces:
                every = np.concatenate([face.points for face in bone.mesh.faces])
                print(name, len(bone.mesh.faces), "low, high in percent:", np.round(every.min(axis=0) / U, 2), np.round(every.max(axis=0) / U, 2))
    check_layout(fish)
