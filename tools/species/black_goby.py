"""Black goby (Gobius niger): model, texture and animations.

    python tools/species/black_goby.py            writes the three asset files
    python tools/species/black_goby.py --layout   writes a texture that shows the layout instead

A fish of 12 cm total length at real size: 16 units to the block, so 1.92 units from the snout to the edge
of the tail. Lengths `d` behind the tip of the snout and heights `h` above the ground are given in percent of the
total length, as measured from photographs of living fish from the side: head 24 %, greatest depth 18 %, tail stalk
8.5 %, first dorsal fin from 26 to 42 %, second from 44 to 76 %, anal fin from 51 to 74 %, tail fin 21 %.

Its marks are the high first dorsal fin, whose middle rays run out into long threads, and the black spot at the
upper front corner of both dorsal fins. The snout is blunt and steep, and the eyes stand close together on the crown.
It sits on the ground: the pelvic fins, grown together into an oval suction disc, and the lower edge of the anal
fin touch y = 0, and the spread pectoral fins prop it up.

One texture, of a rather dark, mottled brown fish. Only the breeding male turns black; his threads are the longer ones.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "black_goby"
WIDTH, HEIGHT = 256, 224
LENGTH = 1.92
U = LENGTH / 100            # one percent of the length
DENSITY = 2.5 / U           # texels per unit
EYE_DENSITY = 5.0 / U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 12.9, 7.4, 4.40),
    (1.4, 15.4, 6.0, 6.00),
    (3.8, 17.2, 4.6, 7.30),
    (6.8, 18.2, 3.5, 8.10),
    (11.0, 18.7, 2.9, 8.60),
    (16.0, 19.2, 2.5, 8.90),
    (23.0, 19.9, 2.2, 8.60),
    (33.0, 20.1, 2.4, 7.80),
    (43.5, 19.3, 3.4, 6.50),
    (57.0, 17.4, 5.2, 4.80),
    (72.5, 15.7, 6.8, 3.00),
    (79.0, 15.4, 6.9, 2.10),
    (84.0, 15.4, 6.9, 1.70),
])
MOUTH_CORNER = 6.8
JOINTS = (43.5, 72.5, 79.0)       # body | rear | tail | caudal fin
AXIS = 11.2                       # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Nearly round in front, flat-sided behind.
BODY_SHAPE = [(0.53, 0.050), (0.89, 0.23), (1.00, 0.50), (0.87, 0.78), (0.50, 0.96)]
TAIL_SHAPE = [(0.72, 0.12), (0.72, 0.12), (1.00, 0.50), (0.72, 0.88), (0.72, 0.88)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = np.array([0.0, 0.0, 0.0, 1.1, 1.1, 0.5, 0.0]) * U      # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet, slanting down to its corner."""
    return 9.9 - d * 2.2 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.88 * w, y(b + 0.40 * (m - b)), z(d)), (0.50 * w, y(b + 0.05 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [1.9 * U, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.0008, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.03), (0.76, 0.24), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    # The crown is narrow, with the eyes close together at its edges; the cheeks bulge out below it.
    eye = section([11.5, 11.5, 11.5, 11.5, 11.0, 10.0, 9.5], [(0.44, 0.025), (0.78, 0.20), (1.02, 0.56), (0.95, 0.82), (0.53, 0.97)])
    cheek = section([17.5, 17.5, 17.5, 17.0, 16.0, 14.0, 13.0], [(0.52, 0.040), (0.87, 0.20), (1.05, 0.56), (0.99, 0.81), (0.55, 0.97)])
    gill = section([22.8, 22.8, 23.3, 25.6, 24.8, 21.4, 19.2], [(0.54, 0.050), (0.90, 0.22), (1.06, 0.53), (0.97, 0.80), (0.54, 0.965)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.25 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([2.4, 3.2, 3.2, 4.4, 3.2, 3.2, 2.4]) * U
    return [
        snout(0.0, [(0.55, 0.10), (0.94, 0.52)]),
        snout(1.4, [(0.54, 0.07), (0.91, 0.44)]),
        snout(3.8, [(0.47, 0.045), (0.83, 0.34)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([33.5, 33.5, 33.5, 34.0, 33.5, 32.5, 31.5], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(57.0, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 9, 11, 12
EYE = dict(d=8.4, h=17.8, x=4.3, radius=2.35 * U)
EYE_LOOK = (0.84, 0.50, -0.20)   # upwards and a little forwards
SOCKET = 1.36                    # the raised rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 1), "caudal": (176, 77), "eye": (218, 1), "jaw": (214, 28), "mouth": (240, 60), "gills": (247, 60), "disc": (234, 77),
          "first": (112, 77), "second": (1, 144), "anal": (1, 186), "pectoral": (112, 146)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DISC = dict(d=30.0, long=7.6, wide=6.0, root=2.3)      # middle, half length, half width; height of its middle under the belly
FREE = 3                                               # this many of the uppermost rays of the pectoral fin are free


def rise(bases, heights, leans, down=False):
    """Rays from the outline of the body at `bases`, each so much higher and further back at its tip."""
    edge, sign = (bot, -1) if down else (top, 1)
    return [((float(d * U), float(y(edge(d)))), (float((d + lean) * U), float(y(edge(d) + sign * height)))) for d, height, lean in zip(bases, heights, leans)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    first = rise([26.2, 28.6, 31.4, 34.4, 37.8, 41.6], [9.6, 13.6, 19.6, 23.6, 11.6, 5.0], [2.8, 5.2, 10.4, 16.4, 6.0, 3.0])
    where = np.linspace(0, 1, 14)
    second = rise(np.linspace(44.4, 75.6, 14), np.interp(where, [0, 0.08, 0.25, 0.7, 0.9, 1], [8.6, 10.6, 11.8, 11.4, 9.8, 6.6]), np.interp(where, [0, 0.3, 1], [2.0, 3.8, 6.2]))
    where, bases = np.linspace(0, 1, 12), np.linspace(51.0, 74.0, 12)
    edge = np.interp(where, [0, 0.10, 0.2, 0.92, 1], [1.8, 0.5, 0.08, 0.08, 1.2])      # level, for the fish rests on it
    anal = rise(bases, bot(bases) - edge, np.interp(where, [0, 0.3, 1], [2.4, 4.4, 6.4]), down=True)

    # Tail fin: a long round fan.
    spread = np.linspace(-1, 1, 15)
    far = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.82, 1], [100.0, 99.3, 96.6, 92.2, 87.0])
    wide = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.82, 1], [0, 3.6, 7.0, 9.0, 9.4])
    caudal = [((80.4 * U, y(AXIS + 3.7 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # The pectorals lie in planes of their own: p runs along the fin, q across it, the upper edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 17):
        length = np.interp(t, [-1, -0.7, -0.35, 0.1, 0.5, 0.8, 1], [11.6, 15.4, 18.8, 20.6, 19.4, 17.0, 13.0]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-42, -4, 40]))
        base = np.array([0.6 * abs(t), 3.5 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    more = dict(pad=0.5 * U, embed=1.5 * U)
    return {
        "first": Fin(first, [0, 1, 2, 3, 4, 5], **more),
        "second": Fin(second, [0, 2, 7, 11, 13], **more),
        "anal": Fin(anal, [0, 2, 9, 11], **more),
        "caudal": Fin(caudal, [0, 2, 5, 9, 12, 14], pad=0.5 * U, embed=1.2 * U),
        "pectoral": Fin(pectoral, [0, 3, 8, 13, 16], pad=0.5 * U, embed=1.8 * U),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Plane of the right pectoral fin: origin, direction of the fin, direction across it. The fins are spread to both
# sides, and their lower rays reach the ground.
PECTORAL_ORIGIN = np.array([7.5 * U, y(10.8), z(26.6)])
PECTORAL_ALONG = unit([0.62, -0.10, 0.78])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.42, 0.86, 0.20]), PECTORAL_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(11)), 0))
    body = model.bone("body", "root", (0, float(y(11)), float(z(33))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(y(top(26))), float(z(26))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(44.5))), float(z(44.5))))
    model.bone("anal_fin", "rear", (0, float(y(bot(51))), float(z(51))))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", PECTORAL_ORIGIN * (sign, 1, 1))
        model.bone(f"pelvic_{side}", "body", (0, float(y(DISC["root"])), float(z(DISC["d"] - DISC["long"]))))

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
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            mesh.add([p + (0, 0.002, 0) for p in points], patch("mouth"), inside=(0, y(14.5), z(3)), island="mouth")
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
        return rounded([(0, lip[1] - 0.003, z(d)), (lip[0], lip[1] - 0.0012, z(d)), *below], d)
    chin = Loft([jaw_ring(-0.1, 1.0), jaw_ring(2.4, 1.02), jaw_ring(MOUTH_CORNER + 0.2, 1.012) - (0, 0.002, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(7.6), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                    island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body)
    add_lips(body, loft, corner)
    add_disc(model)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("first", "dorsal_fin_1"), ("second", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        # the folded first fin lies over the second: a hair to one side, or the two would flicker
        aside = {"origin": (0.004, 0, z(0))} if name == "first" else {}
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **{**midline, **aside})
    for side in ("right", "left"):
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral",
                                 outward=(0.2, 1, 0), mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0148)
    return model, parts


def add_lips(body, loft, corner):
    """The thick upper lip: a roll that stands out from the snout along the edge of the mouth. It shows the texels of the
    skin below it."""
    upper, edge = [], []
    for i in range(CORNER_RING + 1):
        ring, flat = loft.rings[i], loft.flat[i]
        out = np.array([1.0, 0, 0]) if i else unit([0.75, 0, -0.65])
        stands = [0.55, 0.65, 0.55, 0.0][i] * U
        share = min(1.0, [2.3, 2.3, 2.0, 1.4][i] * U / (ring[2, 1] - ring[3, 1]))
        above = (ring[3] + share * (ring[2] - ring[3]), flat[3] + share * (flat[2] - flat[3]))
        upper.append([above, (ring[3] + 0.62 * share * (ring[2] - ring[3]) + stands * out, flat[3] + 0.62 * share * (flat[2] - flat[3]))])
        edge.append((ring[3] + 0.8 * stands * out - (0, 0.05 * U, 0), flat[3]))
    lines = [[pair[0] for pair in upper], [pair[1] for pair in upper], edge]
    for i in range(CORNER_RING):
        for high, low in zip(lines, lines[1:]):
            quad = [high[i], high[i + 1], low[i + 1], low[i]]
            for side in (1, -1):
                body.add([point * (side, 1, 1) for point, _ in quad], [uv + corner for _, uv in quad], inside=(0, y(11.5), z(6)), island="skin", mirrored=True)
    # in front, round to the middle, which lies foremost
    for high, low, ahead in zip(lines, lines[1:], ((0, 0.35), (0.35, 0.3))):
        quad = [high[0], low[0], *(((0, line[0][0][1], z(-far)), line[0][1] + (4, 0)) for line, far in ((low, ahead[1]), (high, ahead[0])))]
        for side in (1, -1):
            body.add([np.asarray(point) * (side, 1, 1) for point, _ in quad], [uv + corner for _, uv in quad], outward=(0, 0, -1), island="skin", mirrored=True)


def add_disc(model):
    """The pelvic fins, grown together into one shallow oval cup: each bone carries half of it. The middle of the cup
    hangs on the breast and its rim lies on the ground. The texture shows the right half from below."""
    x0, v0 = LAYOUT["disc"]
    scale = DENSITY * U

    def point(share, angle):
        # the outer corners lie a little outside the rim, which the texture cuts round
        a, b = share * np.sin(angle), -share * np.cos(angle)
        height = np.interp(share, [0.4, 1.0], [DISC["root"] + 0.5, 0.06])
        return (np.array([a * DISC["wide"] * U, y(height), z(DISC["d"] + b * DISC["long"])]),
                (x0 + 1 + a * DISC["wide"] * scale, v0 + 1 + (b + 1.1) * DISC["long"] * scale), (a, b))
    corners = [(np.radians(angle), 1.09) for angle in (0, 45, 90, 135, 180)]
    for (start, near), (end, far) in zip(corners, corners[1:]):
        quad = [point(0.40, start), point(0.40, end), point(far, end), point(near, start)]
        for side, sign in (("right", 1), ("left", -1)):
            model.mesh(f"pelvic_{side}").add([np.maximum(p, (0, 0, -9)) * (sign, 1, 1) for p, _, _ in quad], [uv for _, uv, _ in quad],
                                             outward=(0, 1, 0), island="disc", attrs=[a for _, _, a in quad], mirrored=sign < 0)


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

    foot, dome = circle(SOCKET, -1.3), circle(0.86, 1.15)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.05, 0.1)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

GIRTH = [0.00, 0.10, 0.24, 0.31, 0.45, 0.58, 0.72, 0.86, 1.00]      # from the back to the belly
BROWN = [(98, 81, 60), (102, 84, 62), (118, 98, 72), (154, 127, 94), (162, 135, 101), (176, 150, 116), (212, 192, 158), (222, 206, 176), (208, 192, 164)]
PALE = [(142, 123, 92), (150, 130, 98), (170, 149, 114), (230, 206, 164), (238, 216, 176), (240, 222, 186), (242, 228, 198), (238, 224, 196), (222, 208, 180)]
DARK = [(46, 38, 31), (48, 39, 32), (54, 44, 36), (70, 56, 45), (70, 56, 46), (76, 62, 51), (102, 86, 70), (160, 142, 118), (176, 160, 134)]
# Dark bars that come down from the back and widen into the blotches of the flank: place, half width, strength.
SADDLES = [(27.4, 3.2, 0.60), (36.6, 2.2, 0.55), (45.6, 3.2, 0.85), (56.2, 1.9, 0.60), (64.0, 2.6, 0.80), (73.2, 1.6, 0.75)]
# Blotches along the middle of the flank: place, height over the middle row, half length, half height.
BLOTCHES = [(30.4, -0.8, 3.0, 2.3), (38.6, -0.2, 3.4, 2.8), (47.4, -0.8, 3.3, 2.7), (56.4, -0.3, 3.0, 2.4), (65.0, -0.5, 2.8, 2.2), (72.8, -0.3, 2.1, 1.9), (80.0, 0.0, 2.2, 2.9)]
MIDLINE = ([22.0, 33.0, 43.5, 57.0, 72.5, 84.0], [10.6, 10.8, 11.1, 11.2, 11.2, 11.2])


def grain():
    """Random numbers for the scales, one to a cluster of two by two texels, set like bricks: finer grains would
    flicker, because the game has no mipmaps."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = ys // 2
    column = (xs + row % 2) // 2
    return cell_random(column, row, 7), cell_random(column, row, 23)


def scaled(colour, other, much=0.13):
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    return colour * (1 + much * (other - 0.5) + 0.05 * (cell_random(xs, ys, 62) - 0.5))[..., None]


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, h / U
    chance, other = grain()
    trunk = paint_trunk(d, h, t, chance, other)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    form = np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.88, 1.0], [0.92, 0.97, 1.0, 1.02, 1.0, 0.97, 0.94, 0.97])
    stands = ((d > 26) & (d < 42)) | ((d > 44) & (d < 76))
    form *= 1 - 0.18 * (t < 0.022) * stands - 0.12 * (t > 0.975) * (d > 51) * (d < 74)
    form *= 1 - 0.32 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 2.3) * (k < 5.4)      # shadow behind the gill cover
    trunk = trunk * form[..., None]
    head = mix(paint_head(h, d, k, ring, t, chance, other), trunk, step(15, 23, d) * step(2.7, 1.8, k))     # no seam on the nape
    return np.where((ring <= GILL_RING)[..., None], head, trunk)


def paint_trunk(d, h, t, chance, other):
    above = h - np.interp(d, *MIDLINE)
    ragged = 1.0 * (noise(d * 0.55, h * 0.62 + t * 6, 17) - 0.5) + 0.9 * (noise(d * 1.15, h * 1.15 + t * 9, 18) - 0.5)
    cloud = noise(d * 0.30 + 3, t * 9 + 5, 41) + 0.50 * ragged
    # brown ground, broken by pale clouds between the dark bars
    colour = mix(ramp(t, GIRTH, BROWN), ramp(t, GIRTH, PALE), 0.66 * step(0.48, 0.70, cloud))
    dark = np.zeros(d.shape)
    for at, half, strength in SADDLES:
        dark = np.maximum(dark, strength * step(1.35, 0.80, np.hypot((d - at - 3.0 * t) / half, t / 0.44) + 1.7 * ragged))
    for at, height, half, tall in BLOTCHES:
        dark = np.maximum(dark, step(1.30, 0.85, np.hypot((d - at) / half, (above - height) / tall) + 1.1 * ragged) * (t > 0.2))
    fade = np.interp(t, [0, 0.64, 0.80, 0.90], [1.0, 1.0, 0.55, 0.0])
    colour = mix(colour, ramp(t, GIRTH, DARK), 0.86 * dark * fade)
    # single dark scales between the blotches and single pale ones in them
    colour = mix(colour, ramp(t, GIRTH, DARK), 0.55 * (chance < 0.13) * fade * (dark < 0.5))
    colour = mix(colour, ramp(t, GIRTH, PALE), 0.38 * (chance > 0.90) * fade)
    colour = mix(colour, (150, 126, 92), 0.55 * step(81.4, 83.0, d))      # the flesh runs out into the fin
    return scaled(colour, other)


def relief(h, d, k):
    """Where the bones of the head show: distance from the hind edge of the cheek, whether a place lies behind it, and whether on the side."""
    heights, lengths = [3.4, 5.2, 7.6, 10.6, 13.4], [13.0, 16.2, 17.9, 18.4, 17.6]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    return crease, (d > np.interp(h, heights, lengths)) & (h < 14.4), step(5.2, 4.6, k)


def paint_head(h, d, k, ring, t, chance, other):
    """Dark marbled crown, brown cheeks with worm-like dark marks and small pale dots, greyish throat."""
    crease, behind, sides = relief(h, d, k)
    colour = ramp(k + 0.2 * (noise(d * 0.5, t * 12, 2) - 0.5), [0, 1, 1.9, 2.15, 3, 4, 5, 6],
                  [(104, 86, 62), (108, 90, 66), (124, 104, 78), (172, 145, 108), (182, 155, 118), (184, 160, 126), (196, 178, 148), (196, 180, 152)])
    marks = noise(d * 0.62 + 5, t * 18, 3) + 0.55 * (noise(d * 1.2, t * 34, 4) - 0.5)
    pale = noise(d * 0.40 + 9, t * 12, 8)
    colour = mix(colour, ramp(k, [0, 1.9, 2.2, 4, 6], [(138, 118, 86), (150, 130, 96), (218, 192, 148), (222, 200, 160), (214, 198, 168)]), 0.60 * step(0.52, 0.72, pale))
    ink = ramp(k, [0, 1.9, 2.2, 4, 6], [(52, 42, 33), (58, 46, 36), (84, 67, 52), (96, 78, 62), (160, 142, 118)])
    colour = mix(colour, ink, 0.72 * step(0.54, 0.66, marks) * np.interp(d, [2, 6], [0.25, 1]) * np.interp(k, [0, 4.6, 5.6], [1, 1, 0.25]))
    # form of cheek and gill cover
    colour *= (1 - 0.26 * sides * ~behind * (d > 10) * (h < 14.0) * step(1.4, 0.2, crease))[..., None]
    colour = mix(colour, (222, 200, 160), 0.36 * behind * sides * step(0.15, 0.4, crease) * step(1.5, 0.7, crease) * (h > 4.4))
    colour = mix(colour, (220, 196, 154), 0.26 * step(1.1, 0.2, np.hypot((d - 13.4) / 3.4, (h - 9.6) / 2.8)) * sides)
    # the dark bar from the eye down to the corner of the mouth, and one from the eye back over the cheek
    bars = np.zeros(d.shape)
    for points, half in (([(7.4, 14.6), (7.0, 12.0), (8.0, 8.6)], 0.95), ([(11.0, 14.6), (14.6, 12.6), (17.4, 12.0)], 0.90), ([(21.0, 13.6), (22.6, 10.6), (21.6, 7.4)], 1.10)):
        streak, _ = paintkit.polyline_distance(d, h, points)
        bars = np.maximum(bars, step(half + 0.5, half - 0.3, streak + 1.0 * (noise(d, h, 12) - 0.5)) * sides)
    colour = mix(colour, (76, 60, 48), 0.70 * bars)
    # small pale dots on cheek and gill cover, one to a coarse cell
    colour = mix(colour, (240, 224, 188), 0.62 * (chance > 0.90) * step(9, 11, d) * step(14.6, 13.6, h) * np.interp(k, [0, 4.8, 5.6], [1, 1, 0]))
    colour = scaled(colour, other, 0.10)
    colour = mix(colour, (222, 202, 164), 0.40 * (ring > GILL_RING - 0.13) * (k > 2) * (k < 5.2))
    colour = mix(colour, (70, 56, 44), 0.50 * (np.abs(ring - GILL_RING + 0.18) < 0.05) * (k > 2) * (k < 5.2))
    # thick upper lip with dark bars, the fold above it, and the line of the mouth
    cleft, thick = mouth(d), np.interp(d, [0, MOUTH_CORNER], [2.0, 1.4])
    lip = (d < 7.4) & (h > cleft - 0.5) & (h < cleft + thick)
    colour = mix(colour, (154, 131, 100), 0.75 * lip)
    colour = mix(colour, (82, 66, 53), 0.62 * lip * (d > 3.2) * (noise(d * 0.8, h * 0.4, 31) > 0.56))
    colour = mix(colour, (62, 49, 39), 0.65 * (d < 7.8) * (h >= cleft + thick) * (h < cleft + thick + 0.50))
    colour = mix(colour, (48, 36, 30), 0.88 * (d < 7.0) * (h > cleft - 0.5) * (h < cleft + 0.42))
    return mix(colour, (38, 30, 25), 0.80 * (np.maximum(np.abs(d - 4.5), np.abs(h - 14.6)) < 0.42))      # nostril


def paint_jaw(attrs):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    _, other = grain()
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(178, 154, 120), (172, 148, 114), (180, 158, 126), (196, 178, 150), (196, 180, 154)])
    colour = mix(colour, (82, 66, 53), 0.50 * (np.abs(k - 1.85) < 0.14) * (d > 1.4))
    colour = mix(colour, (82, 66, 53), 0.55 * (noise(d * 0.7, k * 1.6, 6) > 0.58) * (k < 2.8) * (d > 2.4))
    colour = colour * (1 + 0.10 * (other - 0.5))[..., None]
    return mix(colour, (52, 39, 32), 0.65 * (k < 1.16)) * (1 - 0.34 * step(1.4, 0.6, d))[..., None]


def paint_eye(attrs):
    """A coppery iris with a golden ring round the pupil, in a dark mottled socket that stands out from the head."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.2, 0.4, 0.9], [(206, 150, 92), (184, 124, 74), (138, 90, 56), (92, 64, 44)])
    colour = np.where((radius < 0.62)[..., None], (242, 200, 104), colour)
    colour = np.where((radius < 0.48)[..., None], (13, 12, 15), colour)
    rim = ramp(b, [-1.4, -0.3, 0.4, 1.4], [(186, 160, 120), (146, 122, 90), (112, 92, 67), (102, 84, 61)])
    spots = cell_random(np.floor((np.arctan2(b, a) / np.pi + 1) * 7), np.floor(radius * 4), 91)
    rim = mix(rim, (50, 40, 32), 0.60 * (spots > 0.68))
    colour = np.where((radius > 0.95)[..., None], rim, colour)
    colour = mix(colour, (38, 30, 25), 0.80 * (radius > 0.86) * (radius <= 1.02))
    return np.where((np.maximum(np.abs(a + 0.24), np.abs(b - 0.26)) < 0.13)[..., None], (246, 246, 240), colour)


THIN = 0.24 * U   # half the thickness of a drawn ray, a little more than half a texel


def cut(m, dip=0.04):
    """Outline of a fin: the membrane hollows a little between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5)


# Clear fins cannot be drawn see-through, so their membrane gets a pale brown. The rows of brown spots on it join
# into wavy bands, which is what one sees of these fins from a distance.
CLEAR = [(182, 156, 116), (190, 164, 124), (184, 158, 122), (160, 136, 106)]
RAY = (222, 200, 158)
SPOT = (92, 70, 50)
BLACK = (26, 21, 20)


def banded(m, colour, heights, spot=0.78, high=2.6, slope=0.0, start=0.05, end=0.94):
    """Rows of brown spots on the membrane between the rays, which stay pale. The rows run along the base of the fin, `high`
    percent of the length apart; `heights` are the lengths of the rays."""
    cell = np.maximum(m.cell, 0)
    height = m.along * np.interp(m.position, np.linspace(0, 1, len(heights)), heights)
    rows = height / high + slope * m.position + 0.30 * (cell_random(cell, 0, 55) - 0.5) + 0.12 * np.cos(2 * np.pi * m.across)
    one = cell_random(cell, np.floor(rows), 56)
    on = m.inside & (m.along > start) & (m.along < end) & (rows % 1.0 < 0.46 + 0.22 * (one - 0.5))
    return mix(colour, SPOT, spot * (0.55 + 0.6 * one) * on * np.where(m.ray < THIN, 0.45, 1.0))


def rayed(m, stops, ray, strength):
    return mix(ramp(m.along, [0, 0.3, 0.75, 1], stops), ray, strength * (m.ray < THIN) * m.inside)


def spot_at(m, along, position, high, wide):
    return np.hypot((m.along - along) / high, (m.position - position) / wide)


def paint_first(m):
    # the membrane ends well below the tips of the third and fourth ray, which run on as free threads
    edge = np.interp(m.position * (m.count - 1), [0, 1, 2, 2.5, 3, 3.5, 4, 5], [0.98, 0.97, 0.80, 0.77, 0.74, 0.72, 0.96, 0.98])
    colour = banded(m, rayed(m, CLEAR, RAY, 0.55), [10, 14.6, 22.2, 28.7, 13, 5.8], high=3.0, slope=1.2)
    colour = mix(colour, (70, 54, 41), 0.70 * (m.along > edge - 0.05))
    colour = mix(colour, (104, 82, 60), 0.75 * (m.along > edge + 0.02) * (m.position > 0.3) * (m.position < 0.7))
    keep = m.inside & (m.along <= edge) | (m.ray < THIN * 1.15) & (m.along <= 1.02) & (m.along > -0.5)
    return mix(colour, BLACK, 0.94 * step(1.15, 0.85, spot_at(m, 0.86, 0.05, 0.25, 0.16))), keep


def paint_second(m):
    colour = banded(m, rayed(m, CLEAR, RAY, 0.55), [8.8, 12.2, 12.4, 11.6, 9], slope=0.9)
    colour = mix(colour, (66, 51, 40), 0.75 * (m.along > 0.93))
    return mix(colour, BLACK, 0.94 * step(1.15, 0.85, spot_at(m, 0.86, 0.02, 0.24, 0.085))), cut(m, 0.04)


def paint_caudal(m):
    colour = banded(m, rayed(m, [(170, 144, 106), (178, 152, 114), (158, 134, 104), (120, 100, 82)], RAY, 0.70), [20], high=3.2, spot=0.42, start=0.12, end=0.85)
    return mix(colour, (68, 54, 45), 0.70 * (m.along > 0.94)), cut(m, 0.02)


def paint_anal(m):
    stops = [(150, 130, 106), (122, 105, 88), (92, 80, 72), (66, 58, 56)]       # dusky towards the edge
    return rayed(m, stops, (150, 132, 108), 0.45), cut(m, 0.08)


def paint_pectoral(m):
    colour = rayed(m, [(134, 111, 80), (150, 126, 92), (146, 124, 94), (134, 114, 90)], (106, 86, 62), 0.55)
    nearest = np.rint(m.position * (m.count - 1))
    along = m.along * 6 + 0.5 * (nearest % 2)
    dots = (m.ray < 0.42 * U) & m.inside & (m.along > 0.2) & (m.along < 0.92) & (along % 1.0 < 0.26)
    colour = mix(colour, (226, 206, 166), 0.26 * dots)
    # the fleshy root, as brown and spotted as the flank
    chance, _ = grain()
    root = step(0.18, 0.10, m.along)
    colour = mix(colour, np.where((chance < 0.38)[..., None], (74, 59, 47), (176, 150, 114)), 0.85 * root)
    # the uppermost rays are free beyond the middle of their length
    free = m.position * (m.count - 1) < FREE
    keep = cut(m, 0.02) & (~free | (m.along < 0.66 + 0.08 * m.position * 4) | (m.ray < THIN))
    return colour, keep


def paint_disc(attrs):
    """The suction disc: a dusky cup with rays running out to its rim, which is thicker and paler."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, angle = np.hypot(a, b), np.arctan2(a, -b)
    ray = np.abs((angle / np.pi * 9) % 1 - 0.5) < 0.2
    colour = ramp(radius, [0.4, 0.85, 1], [(168, 150, 124), (138, 120, 98), (164, 146, 118)])
    return mix(colour, (98, 82, 66), 0.50 * ray * (radius < 0.93)), radius <= 1.0


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (214, 168, 146)), ("gills", (58, 44, 36))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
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

    # Sitting on the disc, propped on the pectoral fins. It breathes, now and then looks aside, and twitches a
    # fin. Nothing here lifts or tips the body, so that the disc keeps its hold on the ground.
    idle = animkit.Clip(3.0, 60)

    def look(phase):                    # a quick turn, held for a while, and back
        return step(0.42, 0.49, phase) - step(0.80, 0.90, phase)
    idle.rotate("body", lambda phase: (0, 4.0 * look(phase), 0))
    idle.rotate("rear", lambda phase: (0, -5.0 * look(phase), 0))
    idle.rotate("tail", lambda phase: (0, 1.0 * look(phase) + 0.9 * animkit.sine(phase, 1), 0))
    idle.rotate("caudal_fin", lambda phase: (0, 1.8 * animkit.sine(phase, 1, 50), 0))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-9.0 * (pulse(phase, 0.12, 0.20) + pulse(phase, 0.21, 0.29) + 0.8 * pulse(phase, 0.62, 0.72)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (2.0 * animkit.sine(phase, 3, 60) + 5.0 * pulse(phase, 0.44, 0.56)), 0))
    clips["idle"] = idle

    # A short hop over the ground: the pectoral fins scull together, the tail wags, and it sinks back between two strokes.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -2.4, 0), ("rear", 6.0, 50), ("tail", 8.5, 100), ("caudal_fin", 12.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 20 * animkit.sine(phase, 2)), s * (4 + 10 * animkit.sine(phase, 2, 80))))
        swim.hold(f"pelvic_{side}", "rotation", (-5, 0, 0))
    swim.track("root", "position", lambda phase: (0, 0.055 + 0.04 * animkit.sine(phase, 1), 0))
    swim.rotate("root", lambda phase: (-2.5 * animkit.sine(phase, 1, 270), 0, 0))
    swim.hold("dorsal_fin_1", "rotation", (-20, 0, 0)).hold("dorsal_fin_2", "rotation", (-3, 0, 0))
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
    flop.track("root", "position", lambda phase: (0, 0.3 * U + 4.5 * U * max(0.0, -curl(phase)), 0))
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
    clip.hold("dorsal_fin_1", "rotation", (-27, 0, 0)).hold("dorsal_fin_2", "rotation", (-7, 0, 0))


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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
        for name, bone in fish.bones.items():
            if bone.mesh.faces:
                every = np.concatenate([face.points for face in bone.mesh.faces])
                print(name, len(bone.mesh.faces), "low, high in percent:", np.round(every.min(axis=0) / U, 2), np.round(every.max(axis=0) / U, 2))
    check_layout(fish)
