"""Incognito goby (Gobius incognitus): model, texture and animations.

    python tools/species/incognito_goby.py            writes the three asset files
    python tools/species/incognito_goby.py --layout   writes a texture that shows the layout instead

A fish of 8 cm total length at real size: 16 units to the block, so 1.28 units from the snout to the edge
of the tail. Lengths `d` behind the tip of the snout and heights `h` above the ground are given in percent of the
total length, as measured from photographs of living fish from the side: head 27 %, greatest depth 17 %, tail
stalk 7.3 %, first dorsal fin from 28.5 to 43 %, second from 45 to 78 %, anal fin from 48 to 76 %, tail fin 19 %.

It sits on the ground: the pelvic fins, grown together into a round suction disc, touch y = 0, and the spread
pectoral fins prop it up on both sides.

A sandy fish with lengthwise rows of brown dots and dashes, of which the row along the middle of the flank is the
strongest. Both sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "incognito_goby"
WIDTH, HEIGHT = 192, 128
LENGTH = 1.28
U = LENGTH / 100            # one percent of the length
DENSITY = 1.6 / U           # texels per unit
EYE_DENSITY = 2.6 / U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 12.6, 9.3, 3.30),
    (2.6, 14.4, 7.4, 4.90),
    (6.5, 16.6, 5.6, 6.30),
    (11.0, 18.0, 4.3, 7.20),
    (17.0, 19.0, 3.1, 7.90),
    (24.0, 19.8, 2.5, 7.90),
    (33.0, 19.9, 2.7, 7.10),
    (44.0, 19.1, 3.6, 5.90),
    (62.0, 16.7, 4.9, 3.90),
    (80.0, 13.5, 6.1, 1.70),
    (86.0, 13.4, 6.1, 1.40),
])
MOUTH_CORNER = 6.5
JOINTS = (44.0, 62.0, 80.0)       # body | rear | tail | caudal fin
AXIS = 9.8                        # height of the middle of the tail
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Widest below the middle: the flanks look up a little.
BODY_SHAPE = [(0.56, 0.065), (0.90, 0.34), (1.00, 0.69), (0.54, 0.97)]
TAIL_SHAPE = [(0.66, 0.10), (0.94, 0.38), (1.00, 0.70), (0.60, 0.95)]
POINTS = 6      # of a half ring
SIDE = 2        # index of the point the texture is anchored at; on the snout it is the edge of the upper lip
STEP = np.array([0.0, 0.0, 0.9, 0.9, 0.35, 0.0]) * U      # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet, slanting down to its corner."""
    return 10.9 - d * 1.5 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.95 * w, y(b + 0.44 * (m - b)), z(d)), (0.50 * w, y(b + 0.05 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [1.5 * U, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, side):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.0007, z(d))
    return rounded([(0, y(t), z(d)), (side[0] * w, y(t - side[1] * (t - m)), z(d)), (w, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.62, 0.06), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[2:] = chin_points(MOUTH_CORNER)
    # The crown is narrow between the eyes, which stand up beside it; the cheeks are full.
    eye = section([11.5, 11.5, 11.5, 11.0, 10.5, 10.5], [(0.58, 0.07), (0.95, 0.44), (1.00, 0.79), (0.54, 0.97)])
    cheek = section([18.0, 18.0, 18.0, 17.0, 15.5, 15.0], [(0.59, 0.065), (0.93, 0.38), (1.03, 0.73), (0.56, 0.97)])
    gill = section([24.5, 24.5, 26.0, 26.5, 23.0, 21.0], [(0.59, 0.065), (0.94, 0.35), (1.04, 0.70), (0.56, 0.965)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.25 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([3.4, 4.2, 5.0, 5.0, 4.2, 3.4]) * U
    return [
        snout(0.0, (0.70, 0.18)),
        snout(2.6, (0.66, 0.12)),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([34.0, 34.0, 34.5, 34.5, 33.0, 32.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 8, 9, 10
EYE = dict(d=9.1, h=15.9, x=4.15, radius=2.65 * U)
EYE_LOOK = (0.84, 0.48, -0.24)   # upwards and a little forwards
SOCKET = 1.22                    # the raised rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (147, 2), "eye": (147, 50), "jaw": (169, 50), "mouth": (170, 68), "gills": (178, 68), "disc": (147, 72),
          "first": (2, 77), "second": (2, 102), "anal": (72, 107), "pectoral": (102, 56)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DISC = dict(d=33.0, long=6.6, wide=5.6, root=2.7)      # middle, half length, half width; height of its middle under the belly


def rise(bases, heights, leans, down=False):
    """Rays from the outline of the body at `bases`, each so much higher and further back at its tip."""
    edge, sign = (bot, -1) if down else (top, 1)
    return [((float(d * U), float(y(edge(d)))), (float((d + lean) * U), float(y(edge(d) + sign * height)))) for d, height, lean in zip(bases, heights, leans)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    first = rise([28.5, 31.0, 33.5, 36.0, 38.6, 41.2], [8.2, 9.6, 9.7, 8.8, 6.6, 3.0], [0.6, 1.6, 2.6, 3.6, 3.8, 2.4])
    where = np.linspace(0, 1, 14)
    second = rise(np.linspace(45.2, 77.6, 14), np.interp(where, [0, 0.08, 0.2, 0.6, 0.9, 1], [7.6, 9.2, 9.7, 8.6, 6.8, 5.2]), np.interp(where, [0, 0.3, 1], [1.2, 2.6, 4.4]))
    where, bases = np.linspace(0, 1, 12), np.linspace(48.2, 75.6, 12)
    anal = rise(bases, np.interp(where, [0, 0.12, 0.7, 1], [2.8, 4.2, 5.2, 4.0]), np.interp(where, [0, 0.3, 1], [1.6, 3.0, 4.6]), down=True)

    # Tail fin: a round fan.
    spread = np.linspace(-1, 1, 13)
    far = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.82, 1], [100.0, 99.4, 97.0, 93.4, 88.8])
    wide = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.82, 1], [0, 3.6, 7.0, 8.8, 9.2])
    caudal = [((82.0 * U, y(AXIS + 3.2 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # The pectorals lie in planes of their own: p runs along the fin, q across it, the upper edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.35, 0.1, 0.5, 0.8, 1], [9.8, 12.0, 14.0, 15.4, 15.2, 14.0, 12.0]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-46, -8, 32]))
        base = np.array([0.5 * abs(t), 2.8 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    more = dict(pad=0.5 * U, embed=1.4 * U)
    return {
        "first": Fin(first, [0, 2, 4, 5], **more),
        "second": Fin(second, [0, 2, 8, 13], **more),
        "anal": Fin(anal, [0, 2, 9, 11], **more),
        "caudal": Fin(caudal, [0, 2, 4, 8, 10, 12], pad=0.5 * U, embed=2.0 * U),
        "pectoral": Fin(pectoral, [0, 3, 6, 10, 13], pad=0.5 * U, embed=1.8 * U),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Plane of the right pectoral fin: origin, direction of the fin, direction across it. The fins are spread to both
# sides, and their lower rays reach the ground.
PECTORAL_ORIGIN = np.array([6.9 * U, y(9.6), z(27.6)])
PECTORAL_ALONG = unit([0.62, -0.10, 0.76])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.42, 0.86, 0.20]), PECTORAL_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(9)), 0))
    body = model.bone("body", "root", (0, float(y(9)), float(z(33))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(y(top(28.5))), float(z(28.5))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(45))), float(z(45))))
    model.bone("anal_fin", "rear", (0, float(y(bot(48))), float(z(48))))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", PECTORAL_ORIGIN * (sign, 1, 1))
        model.bone(f"pelvic_{side}", "body", (0, float(y(DISC["root"])), float(z(DISC["d"] - DISC["long"]))))

    loft = Loft(rings(), DENSITY, anchor=SIDE)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[SIDE, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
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
        if i < CORNER_RING and k >= SIDE:     # palate and back of the mouth
            mesh.add([p + (0, 0.001, 0) for p in points], patch("mouth"), inside=(0, y(16), z(3)), island="mouth")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        corners = [0, 1, 2, 3]
        flat = [loft.flat[0][min(j, SIDE)] + (0.6, -0.4 * (j >= SIDE)) for j in corners]
        body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                 attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.87, 0.95, 1) + centre - (0, 0, 0.8 * U + 0.26 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        chosen = [0, 1, 2, 4, 5]
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # Lower jaw: a wedge of its own.
    def jaw_ring(d, scale=1.0):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - 0.0016, z(d)), (lip[0], lip[1] - 0.0007, z(d)), *below], d)
    chin = Loft([jaw_ring(0.2, 0.97), jaw_ring(2.6, 1.0), jaw_ring(MOUTH_CORNER + 0.2, 1.012) - (0, 0.001, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0) + (1, 1)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(9.2), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        corners = [0, 1, 2, 4]
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (0.6, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body)
    add_disc(model)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("first", "dorsal_fin_1"), ("second", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for side in ("right", "left"):
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral",
                                 outward=(0.2, 1, 0), mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=SIDE, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0185)
    return model, parts


def add_disc(model):
    """The pelvic fins, grown together into one shallow cup: each bone carries half of it. The middle of the cup hangs on
    the breast and its rim lies on the ground. The texture shows the right half from below."""
    x0, v0 = LAYOUT["disc"]
    angles = np.radians([0, 60, 120, 180])      # from the front edge round the side to the rear edge

    def point(share, angle):
        # the outer corners lie a little outside the rim, which the texture cuts round
        a, b = share * np.sin(angle), -share * np.cos(angle)
        height = np.interp(share, [0.4, 1.0], [DISC["root"] + 0.5, 0.06])
        return (np.array([a * DISC["wide"] * U, y(max(height, 0.02)), z(DISC["d"] + b * DISC["long"])]),
                (x0 + 1 + a * DISC["wide"] * 1.6, v0 + 1 + (b + 1.16) * DISC["long"] * 1.6), (a, b))
    for start, end in zip(angles, angles[1:]):
        reach = 1.15
        corners = [point(0.40, start), point(0.40, end), point(reach, end), point(reach, start)]
        for side, sign in (("right", 1), ("left", -1)):
            model.mesh(f"pelvic_{side}").add([p * (sign, 1, 1) for p, _, _ in corners], [uv for _, uv, _ in corners],
                                             outward=(0, 1, 0), island="disc", attrs=[a for _, _, a in corners], mirrored=sign < 0)


def add_eyes(body):
    """Eyes: a low eight-sided dome that rises from the rim of the socket. They stand high on the head, look a
    little upwards and break its outline. Returns a flat square that stands for the right eye from afar."""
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

    foot, dome = circle(SOCKET, -1.5), circle(0.80, 1.25)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.08, 0.5)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

GIRTH = [0.00, 0.10, 0.20, 0.32, 0.45, 0.58, 0.72, 0.86, 1.00]      # from the back to the belly
SAND = [(174, 150, 112), (180, 156, 117), (190, 166, 126), (208, 184, 144), (250, 232, 198), (252, 238, 210), (250, 240, 220), (242, 234, 216), (232, 226, 210)]
BROWN = [(88, 60, 38), (92, 62, 38), (104, 68, 40), (104, 64, 38), (92, 56, 36), (96, 60, 40)]     # of the marks, by the same stops
ORANGE = (196, 134, 74)


def dots():
    """The marks of the trunk: (place, share of the girth from the back, half length, half height, strength). They lie in rows:
    fine ones on the back, dashes on the shoulder, the strong row along the middle of the flank and a second one below it."""
    marks = []

    def row(number, start, gap, count, line, long, tall, strength, stray):
        for i in range(count):
            chance = [float(cell_random(i, number, seed)) for seed in (3, 5, 7, 11)]
            at = start + gap * (i + 0.30 * (chance[2] - 0.5)) * (1 - 0.0022 * gap * i)      # closer together towards the tail
            shrink = np.interp(at, [28, 60, 82], [1.0, 0.90, 0.62])
            marks.append((at, float(np.interp(at, *line)) + stray * (chance[0] - 0.5), long * (0.75 + 0.5 * chance[1]) * shrink,
                          tall * (0.9 + 0.2 * chance[2]) * shrink, strength * (0.8 + 0.2 * chance[3])))
            if number == 4:         # the strongest marks are two dots run together
                marks.append((at + long * shrink, marks[-1][1] + 0.05 * (chance[3] - 0.5), 0.55 * long * shrink, 0.80 * tall * shrink, strength))
    row(1, 28.4, 4.7, 12, ([28, 82], [0.075, 0.09]), 0.95, 0.60, 0.60, 0.07)
    row(2, 27.4, 4.3, 13, ([28, 82], [0.165, 0.19]), 0.95, 0.58, 0.62, 0.05)
    row(3, 29.4, 4.7, 12, ([28, 82], [0.255, 0.30]), 1.35, 0.60, 0.72, 0.03)
    row(4, 29.6, 5.4, 10, ([28, 50, 82], [0.405, 0.44, 0.49]), 1.40, 0.95, 1.00, 0.02)
    row(5, 32.7, 5.4, 10, ([28, 50, 82], [0.555, 0.595, 0.645]), 1.25, 0.80, 0.84, 0.03)
    row(6, 31.6, 5.4, 10, ([28, 50, 82], [0.485, 0.52, 0.57]), 0.60, 0.52, 0.45, 0.03)
    return marks


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, h / U
    girth = [np.sum(np.hypot(np.diff(r[:, 0]), np.diff(r[:, 1]))) / U for r in rings()]
    around = np.interp(ring, np.arange(len(girth)), girth)      # half the girth there, in percent of the length
    trunk = ramp(t, GIRTH, SAND)
    trunk = trunk * (1 + 0.07 * (noise(d * 0.55, t * 11, 2) - 0.5))[..., None]
    warm = step(0.45, 0.75, noise(d * 0.40 + 3, t * 8 + 5, 21)) * np.interp(t, [0, 0.1, 0.55, 0.66], [0.25, 0.32, 0.26, 0.0])
    trunk = mix(trunk, (222, 168, 106), warm)
    plain = trunk
    marks = ramp(t, [0, 0.15, 0.3, 0.42, 0.55, 0.7], BROWN)
    for at, share, long, tall, strength in dots():
        away = np.hypot((d - at) / long, (t - share) * around / tall)
        trunk = mix(trunk, ORANGE, 0.36 * strength * step(1.75, 1.2, away))
        trunk = mix(trunk, marks, strength * step(1.15, 0.90, away))
    # the dark spot at the root of the tail fin
    trunk = mix(trunk, (92, 58, 38), 0.90 * step(1.15, 0.85, np.hypot((d - 82.6) / 1.1, (h - AXIS) / 1.5)))
    stands = ((d > 28.5) & (d < 42)) | ((d > 45) & (d < 78))
    form = 1 - 0.14 * (t < 0.03) * stands - 0.26 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 1.2) * (k < 4.4)
    trunk = trunk * form[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t, plain), trunk)


# Marks of the head seen from the side: place, height, half length, half height, slant in degrees, strength.
HEAD_MARKS = [
    (4.3, 13.6, 2.3, 0.62, 24, 0.92),       # from the eye to the mouth
    (6.9, 9.0, 0.95, 0.70, 0, 0.95),        # at the corner of the mouth
    (9.4, 10.6, 1.1, 0.55, 30, 0.80), (11.9, 11.6, 0.9, 0.55, 30, 0.75), (14.2, 13.4, 0.9, 0.60, 0, 0.75), (15.4, 10.6, 0.75, 0.60, 0, 0.70),
    (8.6, 6.8, 1.0, 0.55, 0, 0.78), (12.0, 7.1, 1.0, 0.55, 0, 0.78), (15.4, 7.2, 1.0, 0.55, 0, 0.75), (18.6, 8.9, 0.8, 0.60, 0, 0.65),
    (13.9, 16.3, 1.6, 0.60, -4, 0.85), (17.6, 15.6, 1.0, 0.60, 0, 0.70), (20.8, 15.4, 0.9, 0.60, 0, 0.65), (18.2, 12.9, 0.8, 0.60, 0, 0.60),
    (21.4, 12.6, 0.8, 0.60, 0, 0.60), (23.8, 13.4, 0.9, 0.7, 0, 0.72), (22.2, 10.0, 0.75, 0.60, 0, 0.55),
]


def paint_head(h, d, k, ring, t, plain):
    """A sandy crown with fine dots, pale cheeks with rows of dark dots and thick lips."""
    colour = ramp(k, [0, 1, 2, 3, 4, 5], [(172, 146, 108), (184, 158, 118), (222, 196, 156), (250, 234, 206), (240, 230, 212), (232, 226, 210)])
    colour = colour * (1 + 0.08 * (noise(d * 0.6, t * 12, 2) - 0.5))[..., None]
    colour = mix(colour, plain, step(13, 21, d))       # the nape runs on into the back
    sides = step(1.05, 1.35, k)
    # form of cheek and gill cover
    crease, _ = paintkit.polyline_distance(d, h, [(14.6, 5.0), (17.0, 7.6), (17.4, 11.0), (16.8, 13.8)])
    colour = mix(colour, (196, 150, 108), 0.40 * step(1.0, 0.2, crease) * sides * (k < 4.4))
    colour = mix(colour, (255, 244, 216), 0.40 * step(1.0, 0.3, np.hypot((d - 12.4) / 3.4, (h - 9.2) / 2.6)) * sides)
    colour = mix(colour, (240, 190, 150), 0.30 * step(1.0, 0.3, np.hypot((d - 21.2) / 3.2, (h - 9.6) / 3.4)) * sides)
    # fine dots on the crown and the nape
    for i in range(6):
        for j in range(3):
            at = 12.2 + 2.7 * i + 1.35 * (j % 2) + 1.3 * (float(cell_random(i, j, 61)) - 0.5)
            share = 0.045 + 0.085 * j + 0.05 * (float(cell_random(i, j, 62)) - 0.5)
            away = np.hypot((d - at) / (0.60 + 0.35 * float(cell_random(i, j, 63))), (t - share) * 27 / 0.55)
            colour = mix(colour, (96, 64, 40), (0.45 + 0.25 * float(cell_random(i, j, 64))) * step(1.15, 0.9, away) * (h > 15))
    colour = mix(colour, (104, 70, 44), 0.55 * step(1.1, 0.8, np.hypot((d - 6.2) / 1.0, t / 0.10)))      # between the nostrils
    # the lips and the line of the mouth
    cleft = mouth(d)
    lip = (d < 7.0) & (h < cleft + 1.35) & (h > cleft - 0.5)
    colour = mix(colour, (232, 204, 166), 0.70 * lip)
    colour = mix(colour, (112, 74, 50), 0.70 * lip * (np.abs(d - 3.4) < 0.42))
    colour = mix(colour, (112, 74, 50), 0.55 * lip * (np.abs(d - 5.4) < 0.36))
    colour = mix(colour, (150, 108, 78), 0.55 * (d < 7.0) * (h >= cleft + 1.35) * (h < cleft + 1.85))
    colour = mix(colour, (96, 62, 46), 0.85 * (d < 6.8) * (h < cleft + 0.40) * (h > cleft - 0.5))
    for at, height, long, tall, slant, strength in HEAD_MARKS:
        c, s = np.cos(np.radians(slant)), np.sin(np.radians(slant))
        along, across = (d - at) * c + (h - height) * s, (h - height) * c - (d - at) * s
        colour = mix(colour, (98, 60, 38), strength * step(1.15, 0.85, np.hypot(along / long, across / tall)) * step(0.7, 1.0, k))
    return mix(colour, (164, 118, 82), 0.38 * (ring > GILL_RING - 0.10) * (k > 1.4) * (k < 4.4))


def paint_jaw(attrs):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(236, 208, 172), (240, 216, 182), (248, 232, 204), (240, 230, 212), (232, 226, 210)])
    colour = mix(colour, (110, 72, 50), 0.70 * ((np.abs(d - 2.0) < 0.55) | (np.abs(d - 4.8) < 0.45)) * (k < 1.72))       # bars on the lip
    colour = mix(colour, (104, 66, 44), 0.75 * step(1.15, 0.85, np.hypot((d - 4.6) / 0.95, (k - 2.12) / 0.30)))
    colour = mix(colour, (112, 76, 58), 0.45 * (k < 1.14))
    return colour * (1 - 0.24 * step(3.2, 2.0, d))[..., None]        # the front looks into the light


def paint_eye(attrs):
    """A pale, dark-barred eyeball, a bright ring of greenish gold and a round dark pupil with one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-1.2, -0.4, 0.3, 1.2], [(248, 226, 188), (238, 216, 172), (196, 176, 130), (176, 150, 108)])
    colour = mix(colour, (112, 78, 50), 0.62 * (np.abs(b) < 0.17) * (radius > 0.62))                    # bar before and behind the pupil
    colour = mix(colour, (98, 66, 42), 0.72 * (np.abs(a - 0.08) < 0.20) * (b > 0.62))                    # and one over the crown of the eye
    colour = np.where((radius < 0.64)[..., None], (230, 210, 122), colour)
    colour = mix(colour, (170, 184, 120), 0.5 * (radius < 0.64) * (b < -0.2))
    colour = np.where((radius < 0.47)[..., None], (16, 18, 20), colour)
    return np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.17)) < 0.10)[..., None], (244, 248, 240), colour)


THIN = 0.36 * U   # half the thickness of a drawn ray, a little more than half a texel


def cut(m, dip=0.04):
    """Outline of a fin: the membrane hollows a little between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5)


# Clear fins cannot be drawn see-through, so they get a pale sand with a breath of green, between the fish and the water.
CLEAR = [(228, 204, 164), (222, 206, 170), (208, 204, 174), (196, 200, 176)]
DOT = (134, 92, 58)


def spotted(m, count, strength=0.70, start=0.06):
    """Rows of dots that run lengthwise over the fin: one dot where a row meets a ray."""
    level = (m.along * count) % 1
    colour = ramp(m.along, [0, 0.35, 0.75, 1], CLEAR)
    colour = mix(colour, (184, 156, 116), 0.38 * (m.ray < THIN))
    return mix(colour, DOT, strength * (np.abs(level - 0.5) < 0.24) * (m.ray < 1.15 * THIN) * (m.along > start) * (m.along < 0.94))


def paint_first(m):
    return mix(spotted(m, 4), (214, 220, 196), 0.6 * (m.along > 0.90)), cut(m, 0.10)


def paint_second(m):
    return mix(spotted(m, 4), (210, 218, 194), 0.6 * (m.along > 0.92)), cut(m)


def paint_anal(m):
    colour = ramp(m.along, [0, 0.3, 0.8, 1], [(236, 222, 196), (222, 216, 200), (202, 208, 204), (190, 200, 204)])
    return mix(colour, (180, 172, 156), 0.45 * (m.ray < THIN)), cut(m, 0.08)


def paint_pectoral(m):
    """Clear, with a dark mark at the root. The uppermost rays are free of the membrane, like hairs."""
    colour = ramp(m.along, [0, 0.12, 0.4, 1], [(204, 176, 134), (204, 180, 142), (194, 180, 148), (186, 180, 156)])
    colour = mix(colour, (160, 138, 104), 0.40 * (m.ray < THIN))
    colour = mix(colour, (118, 78, 48), 0.75 * step(1.15, 0.85, np.hypot((m.along - 0.05) / 0.09, (m.position - 0.32) / 0.16)))
    free = (m.position < 3.5 / 13) & (m.along > 0.48)
    return colour, cut(m, 0.04) & ~(free & (m.ray > 0.9 * THIN))


def paint_caudal(m):
    colour = spotted(m, 5, 0.62, 0.42)
    return mix(colour, (206, 208, 186), 0.6 * (m.along > 0.94)), cut(m, 0.03)


def paint_disc(attrs):
    """The suction disc: a pale cup with rays running out to its rim."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, angle = np.hypot(a, b), np.degrees(np.arctan2(a, -b))
    ray = np.abs((angle / 180 * 6) % 1 - 0.5) < 0.2
    colour = ramp(radius, [0.4, 0.85, 1], [(176, 162, 136), (168, 156, 134), (184, 174, 152)])
    return mix(colour, (144, 130, 106), 0.45 * ray * (radius < 0.9)), radius <= 1.0


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (214, 160, 138)), ("gills", (158, 116, 86))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 1)
    mask, attrs = paintkit.bake(faces, "disc", WIDTH, HEIGHT)
    disc_colour, disc_alpha = paint_disc(attrs)
    colour[mask], alpha[mask] = disc_colour[mask], disc_alpha[mask]
    for name, painter in {"first": paint_first, "second": paint_second, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral}.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def pulse(phase, start, end):
    """Rises from 0 to 1 and falls back between two phases."""
    share = np.clip((phase - start) / (end - start), 0, 1)
    return np.sin(np.pi * share) ** 2


def animations():
    clips = {}

    # Sitting on the disc, propped on the pectoral fins. It breathes, now and then looks aside, and flicks the
    # first dorsal fin. Nothing here lifts or tips the body, so that the disc keeps its hold on the ground.
    idle = animkit.Clip(3.0, 60)

    def look(phase):                    # a quick turn, held for a while, and back
        return step(0.30, 0.36, phase) - step(0.72, 0.80, phase)
    idle.rotate("body", lambda phase: (0, -4.0 * look(phase), 0))
    idle.rotate("rear", lambda phase: (0, 5.0 * look(phase), 0))
    idle.rotate("tail", lambda phase: (0, -1.0 * look(phase) + 0.9 * animkit.sine(phase, 1), 0))
    idle.rotate("caudal_fin", lambda phase: (0, 1.8 * animkit.sine(phase, 1, 50), 0))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-10.0 * (pulse(phase, 0.10, 0.18) + pulse(phase, 0.19, 0.27) + 0.8 * pulse(phase, 0.84, 0.94)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (2.0 * animkit.sine(phase, 3, 60) + 5.0 * pulse(phase, 0.30, 0.42)), 0))
    clips["idle"] = idle

    # A short hop over the ground: the pectoral fins scull together, the tail wags, and it sinks back between two strokes.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -2.6, 0), ("rear", 6.0, 50), ("tail", 8.5, 100), ("caudal_fin", 12.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 20 * animkit.sine(phase, 2)), s * (4 + 10 * animkit.sine(phase, 2, 80))))
        swim.hold(f"pelvic_{side}", "rotation", (-5, 0, 0))
    swim.track("root", "position", lambda phase: (0, 0.040 + 0.028 * animkit.sine(phase, 1), 0))
    swim.rotate("root", lambda phase: (-2.5 * animkit.sine(phase, 1, 270), 0, 0))
    swim.hold("dorsal_fin_1", "rotation", (-16, 0, 0)).hold("dorsal_fin_2", "rotation", (-3, 0, 0))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, all fins laid on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.2, 0), ("rear", 10.0, 50), ("tail", 12.0, 100), ("caudal_fin", 17.0, 150)])
    fold_fins(dart)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.5 * U + 4.5 * U * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -18), ("tail", -14), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    fold_fins(flop)
    clips["flop"] = flop
    return clips


def fold_fins(clip):
    """Both dorsal fins laid back, the pectorals pressed to the body and the disc drawn up to the breast."""
    for side, sign in (("right", 1), ("left", -1)):
        clip.hold(f"pectoral_{side}", "rotation", (0, sign * 38, -sign * 15))
        clip.hold(f"pelvic_{side}", "rotation", (-6, 0, 0))
    clip.hold("dorsal_fin_1", "rotation", (-24, 0, 0)).hold("dorsal_fin_2", "rotation", (-7, 0, 0))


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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0), 1), np.round(every.max(axis=0), 1))
        for name, bone in fish.bones.items():
            if bone.mesh.faces:
                every = np.concatenate([face.points for face in bone.mesh.faces])
                print(name, len(bone.mesh.faces), "low, high in percent:", np.round(every.min(axis=0) / U, 2), np.round(every.max(axis=0) / U, 2))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    check_layout(fish)
