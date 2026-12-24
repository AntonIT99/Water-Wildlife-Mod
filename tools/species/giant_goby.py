"""Giant goby (Gobius cobitis): model, texture and animations.

    python tools/species/giant_goby.py            writes the three asset files
    python tools/species/giant_goby.py --layout   writes a texture that shows the layout instead

A fish of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to the edge
of the tail. Lengths `d` behind the tip of the snout and heights `h` above the ground are given in percent of the
total length, as measured from photographs of living fish: head 27 %, greatest depth 21 %, tail stalk 11 %, first
dorsal fin from 33 to 49 %, second from 52 to 80 %, anal fin from 57 to 77 %, tail fin 16 % and very broad.

It is the most thickset of the European gobies: a broad, low head with full cheeks, thick lips and small eyes that
stand high and far apart. It sits on the ground as the round goby does: the pelvic fins, grown together into a
suction disc with a small lobe at each front corner, and the lower edge of the anal fin touch y = 0, and the
spread pectoral fins prop it up. The uppermost rays of the pectoral fins are free, like hairs.

Males and females look alike but for the darker male in the breeding season, so there is one texture.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "giant_goby"
WIDTH, HEIGHT = 256, 192
LENGTH = 3.2
U = LENGTH / 100            # one percent of the length
DENSITY = 2.35 / U          # texels per unit
EYE_DENSITY = 5.0 / U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 14.2, 8.8, 5.20),
    (1.6, 16.9, 7.0, 6.90),
    (4.2, 18.8, 5.6, 8.40),
    (7.8, 20.2, 4.4, 9.50),
    (12.0, 21.1, 3.7, 10.10),
    (18.0, 22.1, 3.0, 10.50),
    (26.0, 23.2, 2.5, 10.40),
    (36.0, 24.0, 2.6, 9.60),
    (50.5, 23.0, 4.6, 7.90),
    (62.0, 21.0, 6.7, 5.80),
    (74.0, 18.9, 7.4, 3.80),
    (82.0, 18.2, 7.2, 2.60),
    (88.0, 18.2, 7.2, 2.20),
])
MOUTH_CORNER = 7.8
JOINTS = (50.5, 74.0, 82.0)       # body | rear | tail | caudal fin
AXIS = 12.7                       # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Nearly round in front.
BODY_SHAPE = [(0.55, 0.050), (0.90, 0.23), (1.00, 0.51), (0.88, 0.79), (0.52, 0.96)]
TAIL_SHAPE = [(0.72, 0.12), (0.72, 0.12), (1.00, 0.50), (0.72, 0.88), (0.72, 0.88)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = np.array([0.0, 0.0, 0.0, 1.2, 1.2, 0.5, 0.0]) * U      # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet, slanting down to its corner."""
    return 11.0 - d * 2.6 / MOUTH_CORNER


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
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [2.0 * U, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.0012, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.48, 0.03), (0.83, 0.25), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    # The crown is broad and flat, with the eyes at its edges; the cheeks bulge out below it.
    eye = section([13.0, 13.0, 13.0, 13.0, 12.5, 11.5, 11.0], [(0.52, 0.025), (0.86, 0.20), (1.02, 0.57), (0.95, 0.82), (0.54, 0.97)])
    cheek = section([20.0, 20.0, 20.0, 19.5, 18.5, 16.5, 15.5], [(0.54, 0.040), (0.88, 0.19), (1.08, 0.57), (1.02, 0.82), (0.57, 0.97)])
    gill = section([26.0, 26.0, 26.5, 29.0, 28.2, 24.5, 22.0], [(0.55, 0.050), (0.91, 0.22), (1.06, 0.53), (0.98, 0.80), (0.55, 0.965)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.25 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([3.0, 3.8, 3.8, 5.0, 3.8, 3.8, 3.0]) * U
    return [
        snout(0.0, [(0.55, 0.10), (0.94, 0.52)]),
        snout(1.6, [(0.55, 0.07), (0.92, 0.44)]),
        snout(4.2, [(0.52, 0.045), (0.88, 0.34)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([38.0, 38.0, 38.0, 38.5, 38.0, 37.0, 36.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(62.0, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 9, 11, 12
EYE = dict(d=9.6, h=19.3, x=6.5, radius=2.2 * U)
EYE_LOOK = (0.80, 0.55, -0.22)   # upwards and a little forwards
SOCKET = 1.42                    # the raised rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (1, 2), "caudal": (210, 2), "eye": (172, 91), "jaw": (222, 92), "mouth": (246, 152), "gills": (246, 162), "disc": (60, 124),
          "first": (166, 131), "second": (82, 90), "anal": (96, 131), "pectoral": (2, 90)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DISC = dict(d=36.5, long=8.0, wide=7.2, root=2.4)      # middle, half length, half width; height of its middle under the belly
LOBE = (np.radians(36), 1.12, 0.20)                    # the lobe at the front corner of the disc: direction, distance, radius
FREE = 4                                               # this many of the uppermost rays of the pectoral fin are free


def rise(bases, heights, leans, down=False):
    """Rays from the outline of the body at `bases`, each so much higher and further back at its tip."""
    edge, sign = (bot, -1) if down else (top, 1)
    return [((float(d * U), float(y(edge(d)))), (float((d + lean) * U), float(y(edge(d) + sign * height)))) for d, height, lean in zip(bases, heights, leans)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    first = rise([33.0, 35.6, 38.4, 41.4, 44.6, 48.6], [6.6, 8.4, 9.0, 8.4, 6.4, 2.0], [1.4, 2.6, 3.6, 4.4, 4.6, 1.8])
    where = np.linspace(0, 1, 15)
    second = rise(np.linspace(52.2, 80.0, 15), np.interp(where, [0, 0.08, 0.2, 0.6, 0.88, 1], [7.0, 9.2, 10.0, 9.4, 7.8, 5.4]), np.interp(where, [0, 0.3, 1], [1.8, 3.4, 5.0]))
    where, bases = np.linspace(0, 1, 12), np.linspace(57.0, 77.0, 12)
    edge = np.interp(where, [0, 0.10, 0.2, 0.92, 1], [1.8, 0.5, 0.08, 0.08, 1.2])      # level, for the fish rests on it
    anal = rise(bases, bot(bases) - edge, np.interp(where, [0, 0.3, 1], [2.4, 4.2, 5.4]), down=True)

    # Tail fin: a broad round fan.
    spread = np.linspace(-1, 1, 15)
    far = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.82, 1], [100.0, 99.4, 97.0, 93.0, 88.4])
    wide = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.82, 1], [0, 3.9, 7.7, 10.0, 10.6])
    caudal = [((83.4 * U, y(AXIS + 4.6 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # The pectorals lie in planes of their own: p runs along the fin, q across it, the upper edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 17):
        length = np.interp(t, [-1, -0.7, -0.35, 0.1, 0.5, 0.8, 1], [12.0, 15.4, 18.0, 19.4, 18.6, 16.8, 13.4]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-46, -4, 46]))
        base = np.array([0.6 * abs(t), 4.0 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    more = dict(pad=0.5 * U, embed=1.6 * U)
    return {
        "first": Fin(first, [0, 1, 3, 4, 5], **more),
        "second": Fin(second, [0, 2, 7, 12, 14], **more),
        "anal": Fin(anal, [0, 2, 9, 11], **more),
        "caudal": Fin(caudal, [0, 2, 5, 9, 12, 14], pad=0.5 * U, embed=1.2 * U),
        "pectoral": Fin(pectoral, [0, 3, 8, 13, 16], pad=0.5 * U, embed=2.0 * U),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Plane of the right pectoral fin: origin, direction of the fin, direction across it. The fins are spread to both
# sides, and their lower rays reach the ground.
PECTORAL_ORIGIN = np.array([8.9 * U, y(11.7), z(30.4)])
PECTORAL_ALONG = unit([0.64, -0.08, 0.76])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.42, 0.86, 0.20]), PECTORAL_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(12)), 0))
    body = model.bone("body", "root", (0, float(y(12)), float(z(38))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(y(top(33))), float(z(33))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(52))), float(z(52))))
    model.bone("anal_fin", "rear", (0, float(y(bot(57))), float(z(57))))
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
            mesh.add([p + (0, 0.002, 0) for p in points], patch("mouth"), inside=(0, y(16), z(3)), island="mouth")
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
    chin = Loft([jaw_ring(-0.1, 1.0), jaw_ring(2.6, 1.02), jaw_ring(MOUTH_CORNER + 0.2, 1.012) - (0, 0.002, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(8.8), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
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
                body.add([point * (side, 1, 1) for point, _ in quad], [uv + corner for _, uv in quad], inside=(0, y(13), z(6)), island="skin", mirrored=True)
    # in front, round to the middle, which lies foremost
    for high, low, ahead in zip(lines, lines[1:], ((0, 0.35), (0.35, 0.3))):
        quad = [high[0], low[0], *(((0, line[0][0][1], z(-far)), line[0][1] + (4, 0)) for line, far in ((low, ahead[1]), (high, ahead[0])))]
        for side in (1, -1):
            body.add([np.asarray(point) * (side, 1, 1) for point, _ in quad], [uv + corner for _, uv in quad], outward=(0, 0, -1), island="skin", mirrored=True)


def add_disc(model):
    """The pelvic fins, grown together into one shallow cup: each bone carries half of it. The middle of the cup hangs on
    the breast and its rim lies on the ground. The texture shows the right half from below."""
    x0, v0 = LAYOUT["disc"]
    scale = DENSITY * U

    def point(share, angle):
        # the outer corners lie a little outside the rim, which the texture cuts round
        a, b = share * np.sin(angle), -share * np.cos(angle)
        height = np.interp(share, [0.4, 1.0], [DISC["root"] + 0.5, 0.06])
        return (np.array([a * DISC["wide"] * U, y(height), z(DISC["d"] + b * DISC["long"])]),
                (x0 + 1 + a * DISC["wide"] * scale, v0 + 1 + (b + 1.15) * DISC["long"] * scale), (a, b))
    # from the front edge over the lobe and round the side to the rear edge
    corners = [(np.radians(angle), reach) for angle, reach in ((0, 1.08), (36, 1.38), (84, 1.10), (132, 1.09), (180, 1.09))]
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
SAND = [(134, 122, 86), (144, 131, 92), (168, 154, 108), (240, 224, 172), (246, 232, 186), (250, 240, 204), (246, 236, 204), (242, 230, 192), (232, 218, 178)]
OLIVE = [(82, 76, 52), (88, 81, 55), (102, 94, 64), (176, 163, 118), (196, 183, 138), (216, 203, 160), (236, 224, 188), (240, 228, 194), (230, 216, 176)]
PEPPER = [(38, 36, 29), (42, 40, 32), (50, 48, 39), (60, 57, 48), (64, 61, 53), (72, 68, 58), (92, 86, 72), (130, 120, 100), (150, 138, 114)]
SALT = [(176, 164, 122), (190, 178, 136), (210, 198, 156), (254, 246, 214), (252, 246, 222), (253, 249, 230), (253, 249, 232), (246, 238, 212), (236, 226, 194)]
# Dark saddles on the back: place, half width, strength.
SADDLES = [(31.0, 2.6, 0.55), (45.5, 4.6, 1.0), (60.5, 2.6, 0.70), (72.5, 3.0, 0.90), (83.6, 1.9, 0.95)]
# Blotches along the middle of the flank: place, height over the middle row, half length, half height.
BLOTCHES = [(34.4, -0.6, 2.2, 1.9), (41.2, 0.2, 3.0, 2.5), (49.0, -1.6, 2.4, 2.2), (57.0, 0.0, 2.7, 2.1), (65.6, -0.4, 2.5, 2.0), (73.0, -0.4, 2.0, 1.7), (78.6, -0.8, 1.3, 1.3), (85.4, 0.0, 2.4, 3.2)]
MIDLINE = ([24.0, 36.0, 50.0, 62.0, 74.0, 88.0], [12.0, 12.4, 13.2, 13.6, 13.2, 12.7])


def grain():
    """Random numbers for the scales, one to a cluster of two by two texels, set like bricks. Pepper and salt are
    made of such whole scales: finer grains would flicker, because the game has no mipmaps."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = ys // 2
    column = (xs + row % 2) // 2
    return cell_random(column, row, 7), cell_random(column, row, 23)


def flecks(colour, t, density, chance, other, pale):
    """Strews pepper over the skin, the denser the higher `density`, and salt between it."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    ragged = cell_random(xs, ys, 61) < 0.80         # some scales miss a corner, or it would be a chequered cloth
    colour = colour * (1 + 0.16 * (other - 0.5) + 0.05 * (cell_random(xs, ys, 62) - 0.5))[..., None]
    colour = mix(colour, ramp(t, GIRTH, PEPPER), (0.40 + 0.38 * (other > 0.5)) * (chance < density) * np.where(ragged, 1.0, 0.35))
    return mix(colour, ramp(t, GIRTH, SALT), (0.34 + 0.44 * (other > 0.5)) * (chance > 1 - pale) * np.where(ragged, 1.0, 0.35))


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, h / U
    chance, other = grain()
    trunk = paint_trunk(d, h, t, chance, other)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    form = np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.88, 1.0], [0.92, 0.97, 1.0, 1.02, 1.0, 0.97, 0.94, 0.97])
    stands = ((d > 33) & (d < 49)) | ((d > 52) & (d < 80))
    form *= 1 - 0.18 * (t < 0.022) * stands - 0.12 * (t > 0.975) * (d > 57) * (d < 77)
    form *= 1 - 0.32 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 2.3) * (k < 5.4)      # shadow behind the gill cover
    trunk = trunk * form[..., None]
    head = mix(paint_head(h, d, k, ring, t, chance, other), trunk, step(18, 26, d) * step(2.7, 1.8, k))     # no seam on the nape
    return np.where((ring <= GILL_RING)[..., None], head, trunk)


def paint_trunk(d, h, t, chance, other):
    above = h - np.interp(d, *MIDLINE)
    ragged = 0.9 * (noise(d * 0.55, h * 0.62 + t * 6, 17) - 0.5) + 0.6 * (noise(d * 1.2, h * 1.2 + t * 9, 18) - 0.5)
    cloud = noise(d * 0.26 + 3, t * 9 + 5, 41) + 0.35 * ragged
    colour = mix(ramp(t, GIRTH, OLIVE), ramp(t, GIRTH, SAND), step(0.30, 0.68, cloud))
    dark = np.zeros(d.shape)
    for at, half, strength in SADDLES:
        dark = np.maximum(dark, strength * step(1.35, 0.75, np.hypot((d - at - 6.0 * t) / half, t / 0.36) + 0.8 * ragged))
    for at, height, half, tall in BLOTCHES:
        dark = np.maximum(dark, step(1.30, 0.80, np.hypot((d - at) / half, (above - height) / tall) + 1.3 * ragged) * (t > 0.2))
    fade = np.interp(t, [0, 0.62, 0.78, 0.90], [1.0, 1.0, 0.55, 0.0])
    # a blotch is a crowd of dark scales with a few pale ones left between them
    colour = mix(colour, ramp(t, GIRTH, PEPPER), 0.62 * dark * fade)
    colour = mix(colour, (168, 152, 110), 0.65 * step(85.4, 87.0, d))      # the flesh runs out into the fin
    return flecks(colour, t, (0.10 + 0.62 * dark) * fade, chance, other, 0.17 * fade * (1 - 0.4 * dark))


def relief(h, d, k):
    """Where the bones of the head show: distance from the hind edge of the cheek, whether a place lies behind it, and whether on the side."""
    heights, lengths = [4.0, 6.0, 8.8, 12.2, 15.6], [15.0, 18.6, 20.6, 21.2, 20.2]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    return crease, (d > np.interp(h, heights, lengths)) & (h < 16.8), step(5.2, 4.6, k)


def paint_head(h, d, k, ring, t, chance, other):
    """Olive crown, full sandy cheeks with small dark dots and pale spots, whitish throat."""
    crease, behind, sides = relief(h, d, k)
    colour = ramp(k + 0.2 * (noise(d * 0.5, t * 12, 2) - 0.5), [0, 1, 1.9, 2.15, 3, 4, 5, 6],
                  [(112, 102, 68), (122, 111, 74), (152, 138, 95), (222, 204, 150), (240, 223, 168), (236, 220, 172), (240, 226, 188), (232, 218, 180)])
    cloud = noise(d * 0.34 + 5, t * 11, 3) + 0.4 * (noise(d * 0.9, t * 26, 4) - 0.5)
    colour = mix(colour, ramp(k, [0, 1.9, 2.2, 4, 6], [(74, 68, 46), (98, 89, 60), (140, 128, 88), (190, 174, 126), (214, 200, 160)]), 0.70 * step(0.46, 0.66, cloud))
    # form of cheek and gill cover
    colour *= (1 - 0.26 * sides * ~behind * (d > 12) * (h < 16.4) * step(1.5, 0.2, crease))[..., None]
    colour = mix(colour, (250, 240, 204), 0.36 * behind * sides * step(0.15, 0.4, crease) * step(1.6, 0.7, crease) * (h > 5))
    colour = mix(colour, (252, 238, 194), 0.36 * step(1.1, 0.2, np.hypot((d - 15.6) / 3.8, (h - 11.4) / 3.2)) * sides)
    # the dark bar from the eye down to the corner of the mouth, and one from the eye back over the cheek
    bars = np.zeros(d.shape)
    for points, half in (([(8.6, 16.6), (7.8, 13.6), (8.6, 10.6)], 0.85), ([(12.6, 17.2), (16.6, 15.4), (20.4, 14.8)], 0.70)):
        streak, _ = paintkit.polyline_distance(d, h, points)
        bars = np.maximum(bars, step(half + 0.5, half - 0.3, streak + 0.9 * (noise(d, h, 12) - 0.5)) * sides)
    colour = mix(colour, (104, 92, 66), 0.50 * bars)
    low = step(9.5, 7.0, h) * step(12, 15, d)       # small dark spots crowd on the lower cheek
    density = (0.10 + 0.12 * step(0.5, 0.7, cloud) + 0.40 * bars + 0.10 * low) * np.interp(k, [0, 4.6, 5.4], [1, 1, 0]) * step(1.0, 4.0, d)
    colour = flecks(colour, t, density, chance, other, 0.17 * step(4, 8, d) * np.interp(k, [0, 4.8, 5.6], [1, 1, 0]))
    colour = mix(colour, (250, 236, 196), 0.42 * (ring > GILL_RING - 0.13) * (k > 2) * (k < 5.2))
    colour = mix(colour, (96, 82, 58), 0.50 * (np.abs(ring - GILL_RING + 0.18) < 0.05) * (k > 2) * (k < 5.2))
    # thick upper lip, the fold above it, and the line of the mouth
    cleft, thick = mouth(d), np.interp(d, [0, MOUTH_CORNER], [2.1, 1.5])
    lip = (d < 8.4) & (h > cleft - 0.5) & (h < cleft + thick)
    colour = mix(colour, (196, 177, 132), 0.70 * lip)
    colour = mix(colour, (98, 86, 60), 0.40 * lip * (noise(d * 0.9, h * 0.7, 31) > 0.60))
    colour = mix(colour, (88, 74, 52), 0.62 * (d < 8.8) * (h >= cleft + thick) * (h < cleft + thick + 0.50))
    colour = mix(colour, (72, 54, 42), 0.85 * (d < 8.0) * (h > cleft - 0.5) * (h < cleft + 0.42))
    return mix(colour, (52, 44, 32), 0.80 * (np.maximum(np.abs(d - 5.2), np.abs(h - 16.6)) < 0.42))      # nostril


def paint_jaw(attrs):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    _, other = grain()
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(224, 206, 164), (214, 196, 154), (226, 210, 172), (236, 222, 186), (232, 218, 180)])
    colour = mix(colour, (124, 106, 76), 0.55 * (np.abs(k - 1.85) < 0.14) * (d > 1.6))
    colour = mix(colour, (104, 92, 66), 0.45 * (noise(d * 0.75, k * 2.6, 6) > 0.60) * (k < 2.6))
    colour = colour * (1 + 0.10 * (other - 0.5))[..., None]
    return mix(colour, (78, 58, 44), 0.60 * (k < 1.16)) * (1 - 0.34 * step(1.4, 0.6, d))[..., None]


def paint_eye(attrs):
    """A grey-olive iris with a thin golden ring round the pupil, in a mottled socket that stands out from the head."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.2, 0.4, 0.9], [(186, 176, 132), (160, 152, 116), (120, 114, 88), (84, 80, 62)])
    colour = np.where((radius < 0.60)[..., None], (238, 206, 104), colour)
    colour = np.where((radius < 0.46)[..., None], (13, 13, 17), colour)
    rim = ramp(b, [-1.4, -0.3, 0.4, 1.4], [(208, 190, 140), (164, 150, 106), (122, 112, 76), (112, 102, 68)])
    spots = cell_random(np.floor((np.arctan2(b, a) / np.pi + 1) * 7), np.floor(radius * 4), 91)
    rim = mix(rim, (62, 56, 42), 0.55 * (spots > 0.74))
    colour = np.where((radius > 0.97)[..., None], rim, colour)
    colour = mix(colour, (56, 50, 38), 0.72 * (radius > 0.88) * (radius <= 1.03))
    return np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.24)) < 0.13)[..., None], (246, 248, 244), colour)


THIN = 0.24 * U   # half the thickness of a drawn ray, a little more than half a texel


def cut(m, dip=0.04):
    """Outline of a fin: the membrane hollows a little between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5)


# Clear fins cannot be drawn see-through, so they get a dusky olive between the colour of the flank and the water.
CLEAR = [(186, 167, 118), (194, 175, 126), (190, 173, 130), (182, 167, 128)]
RAY = (156, 134, 88)
DOT = (92, 76, 50)
FLECK = (255, 246, 210)
EDGE = (255, 246, 212)


def dotted(m, colour, rows, dot=0.72, fleck=0.72, wide=0.52, start=0.05, end=0.92):
    """Rows of dark dots on the rays, set alternately from ray to ray, with a pale dash behind each."""
    nearest = np.rint(m.position * (m.count - 1))
    along = m.along * rows + 0.5 * (nearest % 2) + 0.34 * (cell_random(nearest, 0, 55) - 0.5)
    phase, one = along % 1.0, cell_random(nearest, np.floor(along), 56)      # no two dots are quite the same
    dot = dot * (0.45 + 0.75 * one)
    on = (m.ray < wide * U) & m.inside & (m.along > start) & (m.along < end)
    colour = mix(colour, DOT, dot * on * (phase < 0.26 + 0.18 * one))
    return mix(colour, FLECK, fleck * (m.ray < THIN * 1.5) * on * (phase > 0.52) * (phase < 0.86))


def rayed(m, stops, ray, strength):
    return mix(ramp(m.along, [0, 0.3, 0.75, 1], stops), ray, strength * (m.ray < THIN) * m.inside)


def paint_first(m):
    return mix(dotted(m, rayed(m, CLEAR, RAY, 0.55), 3.6, wide=0.62), EDGE, 0.90 * (m.along > 0.89)), cut(m, 0.09)


def paint_second(m):
    return mix(dotted(m, rayed(m, CLEAR, RAY, 0.45), 4.0), EDGE, 0.90 * (m.along > 0.925)), cut(m, 0.03)


def paint_caudal(m):
    colour = mix(dotted(m, rayed(m, CLEAR, RAY, 0.45), 5.0, start=0.14), EDGE, 0.90 * (m.along > 0.935))
    return colour, cut(m, 0.02)


def paint_anal(m):
    stops = [(178, 168, 136), (160, 158, 136), (142, 144, 130), (134, 138, 128)]       # a hint of blue-grey
    return mix(dotted(m, rayed(m, stops, (112, 108, 88), 0.5), 3.0, dot=0.30, fleck=0.40), EDGE, 0.65 * (m.along > 0.86)), cut(m, 0.08)


def paint_pectoral(m):
    colour = rayed(m, [(146, 126, 82), (164, 141, 92), (160, 139, 92), (156, 139, 100)], (124, 102, 62), 0.5)
    colour = dotted(m, colour, 5.0, dot=0.55, fleck=0.50, start=0.16)
    # the fleshy root, as pale and spotted as the flank, with a dark spot at its upper end
    chance, _ = grain()
    root = step(0.17, 0.09, m.along)
    colour = mix(colour, np.where((chance < 0.28)[..., None], (84, 74, 54), (218, 202, 154)), 0.85 * root)
    colour = mix(colour, (46, 41, 32), 0.80 * (np.hypot((m.along - 0.08) / 0.09, (m.position - 0.22) / 0.13) < 1))
    colour = mix(colour, EDGE, 0.60 * (m.along > 0.95))
    # the uppermost rays are free beyond the middle of their length
    free = m.position * (m.count - 1) < FREE
    keep = cut(m, 0.02) & (~free | (m.along < 0.50 + 0.10 * m.position * 4) | (m.ray < THIN))
    return mix(colour, (214, 196, 146), 0.70 * free * (m.along > 0.55)), keep


def paint_disc(attrs):
    """The suction disc: a pale cup with rays running out to its rim, which is thicker, and a lobe at the front corner."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, angle = np.hypot(a, b), np.arctan2(a, -b)
    ray = np.abs((angle / np.pi * 9) % 1 - 0.5) < 0.2
    direction, reach, size = LOBE
    lobe = np.hypot(a - reach * np.sin(direction), b + reach * np.cos(direction)) < size
    colour = ramp(radius, [0.4, 0.85, 1], [(198, 182, 142), (182, 165, 124), (206, 190, 148)])
    return mix(colour, (142, 124, 86), 0.50 * ray * (radius < 0.93)), (radius <= 1.0) | lobe


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (222, 158, 130)), ("gills", (82, 62, 46))):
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
    swim.track("root", "position", lambda phase: (0, 0.09 + 0.065 * animkit.sine(phase, 1), 0))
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
    clip.hold("dorsal_fin_1", "rotation", (-24, 0, 0)).hold("dorsal_fin_2", "rotation", (-7, 0, 0))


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
