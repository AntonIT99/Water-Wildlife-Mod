"""Red-mouthed goby (Gobius cruentatus): model, texture and animations.

    python tools/species/red_mouthed_goby.py            writes the three asset files
    python tools/species/red_mouthed_goby.py --layout   writes a texture that shows the layout instead

A fish of 13 cm total length at real size: 16 units to the block, so 2.08 units from the snout to the edge
of the tail. Lengths `d` behind the tip of the snout and heights `h` above the ground are given in percent of the
total length, as measured from photographs of living fish from the side: head 27 %, greatest depth 18 %, tail
stalk 9 %, first dorsal fin from 30 to 45 %, second from 49 to 78 %, anal fin from 55 to 75 %, tail fin 19 %.

It sits on the ground: the pelvic fins, grown together into an oval suction disc, and the lower edge of the anal
fin touch y = 0, and the spread pectoral fins prop it up on both sides.

Its mark is the blood-red mouth: both lips, and patches of the same red between whitish ones on cheek and gill cover.
The sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "red_mouthed_goby"
WIDTH, HEIGHT = 256, 176
LENGTH = 2.08
U = LENGTH / 100            # one percent of the length
DENSITY = 2.5 / U           # texels per unit: five to two percent
EYE_DENSITY = 3.4 / U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 14.5, 9.6, 4.70),
    (2.0, 16.3, 8.1, 6.30),
    (5.0, 17.4, 6.5, 7.70),
    (8.4, 18.0, 5.2, 8.60),
    (12.0, 18.3, 4.4, 9.20),
    (18.0, 19.3, 3.4, 9.60),
    (25.0, 20.6, 2.7, 9.60),
    (32.0, 21.0, 2.6, 8.90),
    (45.0, 19.9, 3.4, 7.30),
    (58.0, 18.0, 4.7, 5.30),
    (71.0, 15.9, 5.5, 3.40),
    (81.0, 14.9, 5.6, 2.10),
    (87.0, 14.9, 5.6, 1.70),
])
MOUTH_CORNER = 8.4
JOINTS = (45.0, 71.0, 81.0)       # body | rear | tail | caudal fin
AXIS = 10.25                      # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Nearly round in front.
BODY_SHAPE = [(0.53, 0.050), (0.89, 0.23), (1.00, 0.51), (0.88, 0.79), (0.52, 0.96)]
TAIL_SHAPE = [(0.72, 0.12), (0.72, 0.12), (1.00, 0.50), (0.72, 0.88), (0.72, 0.88)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = np.array([0.0, 0.0, 0.5, 1.1, 1.1, 0.5, 0.0]) * U      # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: it slants steeply down to its corner below the front edge of the eye."""
    return 11.9 - d * 4.7 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth. The
    upper half is the thick lower lip."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.95 * w, y(b + 0.42 * (m - b)), z(d)), (0.54 * w, y(b + 0.05 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [2.6 * U, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.0012, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.03), (0.86, 0.36), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    # The cheeks are the widest part of the head; the crown is narrow between the eyes, which stand up beside it.
    eye = section([13.6, 13.6, 13.6, 13.6, 13.0, 12.0, 11.5], [(0.42, 0.030), (0.80, 0.25), (1.0, 0.68), (0.93, 0.86), (0.52, 0.97)])
    cheek = section([19.5, 19.5, 19.5, 19.5, 18.5, 16.5, 15.5], [(0.50, 0.045), (0.87, 0.21), (1.03, 0.66), (0.95, 0.86), (0.54, 0.97)])
    gill = section([24.5, 24.5, 25.0, 27.6, 27.0, 23.5, 21.0], [(0.53, 0.050), (0.91, 0.22), (1.05, 0.60), (0.96, 0.83), (0.54, 0.965)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.25 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([4.2, 5.0, 5.0, 6.0, 5.0, 5.0, 4.2]) * U
    return [
        snout(0.0, [(0.55, 0.10), (0.90, 0.48)]),
        snout(2.0, [(0.52, 0.07), (0.90, 0.52)]),
        snout(5.0, [(0.47, 0.045), (0.88, 0.50)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([34.5, 34.5, 34.5, 35.0, 34.5, 33.5, 32.5], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(58.0, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 9, 11, 12
EYE = dict(d=10.9, h=16.7, x=5.2, radius=2.85 * U)
EYE_LOOK = (0.80, 0.52, -0.28)   # upwards and a little forwards
SOCKET = 1.28                    # the raised rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (227, 2), "jaw": (230, 11), "mouth": (230, 60), "gills": (240, 60), "second": (2, 82), "anal": (2, 128),
          "first": (95, 82), "disc": (98, 122), "caudal": (143, 84), "pectoral": (196, 92)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DISC = dict(d=36.5, long=8.6, wide=6.6, root=2.7)      # middle, half length, half width; height of its middle under the belly


def rise(bases, heights, leans, down=False):
    """Rays from the outline of the body at `bases`, each so much higher and further back at its tip."""
    edge, sign = (bot, -1) if down else (top, 1)
    return [((float(d * U), float(y(edge(d)))), (float((d + lean) * U), float(y(edge(d) + sign * height)))) for d, height, lean in zip(bases, heights, leans)]


FREE_RAYS = 3      # the uppermost rays of the pectoral fin are free of the membrane


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    first = rise([30.5, 33.2, 36.0, 38.8, 41.8, 45.0], [7.6, 10.6, 11.7, 11.2, 9.4, 4.6], [1.2, 2.6, 3.6, 4.3, 4.6, 2.4])
    where = np.linspace(0, 1, 15)
    second = rise(np.linspace(49.4, 77.8, 15), np.interp(where, [0, 0.08, 0.2, 0.6, 0.88, 1], [5.4, 7.6, 9.8, 10.2, 8.9, 6.6]), np.interp(where, [0, 0.3, 1], [2.2, 3.4, 5.8]))
    where, bases = np.linspace(0, 1, 13), np.linspace(55.0, 75.4, 13)
    edge = np.interp(where, [0, 0.10, 0.2, 0.92, 1], [1.9, 0.6, 0.08, 0.08, 1.0])      # level, for the fish rests on it
    anal = rise(bases, bot(bases) - edge, np.interp(where, [0, 0.3, 1], [1.8, 3.4, 5.4]), down=True)

    # Tail fin: a round fan.
    spread = np.linspace(-1, 1, 15)
    far = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.82, 1], [100.0, 99.5, 97.4, 94.0, 89.4])
    wide = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.82, 1], [0, 3.3, 6.6, 8.6, 9.3])
    caudal = [((83.4 * U, y(AXIS + 3.7 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # The pectorals lie in planes of their own: p runs along the fin, q across it, the upper edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 17):
        length = np.interp(t, [-1, -0.7, -0.35, 0.1, 0.5, 0.8, 1], [11.0, 14.6, 17.8, 19.6, 18.6, 16.4, 13.4]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-48, -4, 44]))
        base = np.array([0.6 * abs(t), 3.5 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    more = dict(pad=0.6 * U, embed=1.6 * U)
    return {
        "first": Fin(first, [0, 1, 3, 4, 5], **more),
        "second": Fin(second, [0, 2, 7, 12, 14], **more),
        "anal": Fin(anal, [0, 2, 10, 12], **more),
        "caudal": Fin(caudal, [0, 2, 5, 9, 12, 14], pad=0.6 * U, embed=2.2 * U),
        "pectoral": Fin(pectoral, [0, 3, 8, 13, 16], pad=0.6 * U, embed=2.0 * U),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Plane of the right pectoral fin: origin, direction of the fin, direction across it. The fins are spread to both
# sides, and their lower rays reach the ground.
PECTORAL_ORIGIN = np.array([8.7 * U, y(11.0), z(28.6)])
PECTORAL_ALONG = unit([0.60, -0.06, 0.78])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.42, 0.86, 0.20]), PECTORAL_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(11)), 0))
    body = model.bone("body", "root", (0, float(y(11)), float(z(35))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(y(top(30.5))), float(z(30.5))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(49.4))), float(z(49.4))))
    model.bone("anal_fin", "rear", (0, float(y(bot(55))), float(z(55))))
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
    chin = Loft([jaw_ring(-0.3, 1.02), jaw_ring(2.8, 1.02), jaw_ring(MOUTH_CORNER + 0.2, 1.012) - (0, 0.002, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, np.mean([p[1] for p in points]) + 0.4 * U, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        corners = [0, 1, 2, 4]
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][min(max(j, 1), 2)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0135)
    # From afar too the snout is closed in front, or it would look like a beak.
    top_middle, side, corner_lip = (tip[j] for j in (0, 2, WIDEST))
    front = np.array([0, y(mouth(0)), z(-0.3)])
    below = np.array([0, y(mouth(0) - 0.4 * (mouth(MOUTH_CORNER) - bot(MOUTH_CORNER))), corner_lip[2]])
    chin_lip, chin_low = (chin.flat[0][j] + chin_corner + (1, 0) for j in (1, 2))
    lip_uv, side_uv = loft.flat[0][WIDEST] + corner + (1, -0.6), loft.flat[0][2] + corner + (1, 0)
    for sign in (1, -1):
        for points, uvs in (([top_middle, side, corner_lip, front], [side_uv, side_uv - (0, 1), lip_uv, lip_uv + (0, -0.4)]),
                            ([front, corner_lip, below], [chin_lip, chin_lip + (0.4, 0), chin_low])):
            model.far["body"].add([np.asarray(p) * (sign, 1, 1) for p in points], uvs, outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


def add_disc(model):
    """The pelvic fins, grown together into one shallow cup: each bone carries half of it. The middle of the cup hangs on
    the breast and its rim lies on the ground. The texture shows the right half from below."""
    x0, v0 = LAYOUT["disc"]
    angles = np.radians([0, 40, 90, 135, 180])      # from the front edge round the side to the rear edge

    def point(share, angle):
        # the outer corners lie a little outside the rim, which the texture cuts round
        a, b = share * np.sin(angle), -share * np.cos(angle)
        height = np.interp(share, [0.4, 1.0], [DISC["root"] + 0.5, 0.06])
        return (np.array([a * DISC["wide"] * U, y(height), z(DISC["d"] + b * DISC["long"])]),
                (x0 + 1 + a * DISC["wide"] * 2.5, v0 + 1 + (b + 1.1) * DISC["long"] * 2.5), (a, b))
    for start, end in zip(angles, angles[1:]):
        reach = 1.09
        corners = [point(0.40, start), point(0.40, end), point(reach, end), point(reach, start)]
        for side, sign in (("right", 1), ("left", -1)):
            model.mesh(f"pelvic_{side}").add([np.maximum(p, (0, 0, -9)) * (sign, 1, 1) for p, _, _ in corners], [uv for _, uv, _ in corners],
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

    foot, dome = circle(SOCKET, -1.3), circle(0.86, 1.15)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.9)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

GIRTH = [0.00, 0.10, 0.20, 0.32, 0.45, 0.58, 0.72, 0.86, 1.00]      # from the back to the belly
GROUND = [(130, 82, 58), (138, 87, 62), (170, 108, 80), (244, 166, 126), (250, 174, 138), (252, 190, 154), (255, 208, 176), (246, 208, 182), (226, 196, 176)]
DARK = [(72, 38, 28), (78, 40, 29), (92, 46, 34), (128, 62, 46), (134, 64, 50), (142, 72, 56), (170, 102, 82), (190, 142, 126), (206, 168, 154)]
PALE = [(188, 156, 108), (194, 162, 114), (222, 188, 138), (255, 230, 184), (255, 230, 192), (255, 226, 194), (255, 222, 192), (246, 214, 190), (232, 210, 192)]
RED = (255, 52, 34)
MIDLINE = ([20.0, 33.0, 45.0, 58.0, 71.0, 87.0], [11.6, 11.4, 11.2, 11.0, 10.5, 10.2])     # the middle of the flank
SADDLES = [(23.0, 1.5), (30.4, 1.5), (47.4, 1.7), (58.6, 1.6), (69.0, 1.5), (79.0, 1.3)]     # pale saddles: place, half width
BLOTCHES = [(33.5, 2.6, 2.2), (41.0, 3.0, 2.6), (50.0, 2.7, 2.4), (57.6, 2.6, 2.2), (65.0, 2.6, 2.0), (72.4, 2.2, 1.7), (79.0, 1.9, 1.5)]     # on the middle of the flank: place, half length, half height

FLECKS = [(29.6, 0.2, 1.1, 1.5), (37.4, -0.6, 1.2, 1.7), (45.6, -0.4, 1.2, 1.8), (53.9, -0.7, 1.1, 1.6), (61.4, -0.3, 1.1, 1.5), (68.8, -0.5, 1.0, 1.4), (75.8, -0.3, 0.9, 1.2),
          (41.6, -4.3, 1.5, 1.0), (50.4, -4.0, 1.4, 0.9), (58.2, -3.7, 1.3, 0.9), (65.2, -3.4, 1.2, 0.8)]     # whitish ones between and below them: place, height, half length, half height


def over_midline(ring, t):
    """How far above the middle of the flank a place lies, measured round the body, in percent."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = y(np.interp((points[:, 2] + LENGTH / 2) / U, *MIDLINE))
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / U)
    index = np.arange(len(girth))
    return (np.interp(ring, index, at_line) - t) * np.interp(ring, index, girth)


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, h / U
    trunk = paint_trunk(d, t, over_midline(ring, t))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    form = np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.88, 1.0], [0.92, 0.97, 1.0, 1.02, 1.0, 0.97, 0.93, 0.95])
    stands = ((d > 30) & (d < 46)) | ((d > 49) & (d < 78))
    form *= 1 - 0.20 * (t < 0.03) * stands - 0.14 * (t > 0.97) * (d > 55) * (d < 76)
    form *= 1 - 0.32 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.4)      # shadow behind the gill cover
    under = np.hypot((d - DISC["d"]) / (0.5 * DISC["long"]), (1 - t) / 0.16) < 1      # what shows through the middle of the suction disc
    trunk = mix(trunk, (186, 142, 124), 0.9 * under)
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t), trunk * form[..., None])


def paint_trunk(d, t, above):
    """Pinkish beige, marbled with red-brown; a row of dark blotches along the middle of the flank, pale saddles over the
    back, and whitish flecks below, between the blotches."""
    ground, dark, pale = ramp(t, GIRTH, GROUND), ramp(t, GIRTH, DARK), ramp(t, GIRTH, PALE)
    ragged = 1.0 * (noise(d * 0.60, above * 0.66, 17) - 0.5) + 0.45 * (noise(d * 1.3, above * 1.3, 18) - 0.5)
    marbling = step(0.40, 0.62, noise(d * 0.40 + 11, above * 0.46 + 3, 43) + 0.45 * ragged)
    colour = mix(ground, dark, marbling * np.interp(t, [0, 0.35, 0.60, 0.80, 1], [0.62, 0.52, 0.34, 0.14, 0.0]))
    blotch = np.zeros(d.shape)
    for at, long, tall in BLOTCHES:
        blotch = np.maximum(blotch, step(1.25, 0.85, np.hypot((d - at) / long, (above + 0.4) / tall) + 1.1 * ragged))
    saddle = np.zeros(d.shape)
    for at, half in SADDLES:        # each leans back a little on its way down
        saddle = np.maximum(saddle, step(1.30, 0.80, np.hypot((d - at - 0.12 * (8 - above)) / half, np.maximum(0, t - 0.10) / 0.24) + 0.8 * ragged))
    colour = mix(colour, pale, 0.80 * saddle * (1 - 0.6 * blotch))
    fleck = step(0.56, 0.68, noise(d * 0.52 + 3, above * 0.60 + 7, 61) + 0.25 * ragged) * np.interp(t, [0.36, 0.48, 0.76, 0.90], [0.0, 1.0, 1.0, 0.0]) * step(84, 81, d)
    for at, height, long, tall in FLECKS:
        fleck = np.maximum(fleck, step(1.25, 0.85, np.hypot((d - at) / long, (above - height) / tall) + 0.7 * ragged))
    colour = mix(colour, (255, 228, 198), 0.80 * fleck)
    colour = mix(colour, ramp(t, [0, 0.25, 0.5, 1], [(62, 32, 26), (74, 36, 30), (88, 42, 38), (120, 72, 62)]), 0.86 * blotch * (1 - 0.55 * fleck))
    grain = cell_random(np.floor(d / 0.9), np.floor(above / 0.9), 5) - 0.5        # scales, hardly more than a hint
    return colour * (1 + 0.11 * grain * np.interp(t, [0, 0.7, 1], [1, 1, 0.3]))[..., None]


def relief(h, d, k):
    """Where the bones of the head show: distance from the hind edge of the cheek, whether a place lies behind it, and whether on the side."""
    heights, lengths = [4.0, 6.0, 8.5, 11.5, 14.0], [15.4, 18.2, 19.8, 20.2, 19.6]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 14.8)
    return crease, behind, step(5.2, 4.6, k)


# Patches on the side of the head: place, half length, half height.
RED_PATCHES = [(11.4, 6.6, 2.7, 1.5), (16.0, 8.4, 2.1, 1.6), (15.4, 5.2, 2.4, 1.0), (22.4, 8.0, 1.7, 2.5), (18.8, 11.8, 1.8, 1.0), (24.6, 12.6, 1.4, 1.6)]
WHITE_PATCHES = [(10.6, 9.0, 1.4, 0.9), (13.6, 10.4, 1.7, 0.9), (13.9, 6.4, 0.9, 1.5), (18.6, 6.6, 1.0, 1.5), (18.9, 9.6, 1.1, 0.8), (24.6, 9.2, 0.9, 2.0), (21.8, 13.2, 1.5, 0.8)]


def patches(d, h, places, ragged):
    found = np.zeros(d.shape)
    for at, height, long, tall in places:
        found = np.maximum(found, step(1.25, 0.85, np.hypot((d - at) / long, (h - height) / tall) + 0.7 * ragged))
    return found


def paint_head(h, d, k, ring, t):
    """Mottled brown crown, reddish cheeks with blood-red and whitish patches, and the red upper lip."""
    crease, behind, sides = relief(h, d, k)
    ragged = 1.0 * (noise(d * 0.62, h * 0.70, 71) - 0.5) + 0.4 * (noise(d * 1.4, h * 1.4, 72) - 0.5)
    colour = ramp(k + 0.3 * (noise(d * 0.5, t * 12, 2) - 0.5), [0, 1, 2, 3, 4, 5, 6],
                  [(136, 90, 64), (144, 94, 66), (190, 118, 88), (224, 134, 108), (222, 138, 118), (222, 166, 150), (222, 190, 178)])
    mottle = step(0.44, 0.62, noise(d * 0.50 + 5, t * 15, 3) + 0.4 * ragged)
    colour = mix(colour, ramp(k, [0, 2, 4], [(82, 44, 33), (100, 48, 38), (132, 58, 50)]), np.interp(k, [0, 2.4, 3.6, 4.8], [0.70, 0.62, 0.48, 0.0]) * mottle * step(1.0, 5.0, d))
    light = step(0.55, 0.68, noise(d * 0.46 + 8, t * 13 + 2, 9) + 0.3 * ragged)
    colour = mix(colour, ramp(k, [0, 2, 4], [(204, 170, 118), (240, 206, 156), (250, 214, 190)]), 0.62 * light * (k < 4.6) * step(3.0, 7.0, d))
    # form of cheek and gill cover
    colour *= (1 - 0.30 * sides * ~behind * (d > 12) * (h < 14.4) * step(1.5, 0.1, crease))[..., None]
    colour = mix(colour, (255, 206, 180), 0.32 * behind * sides * step(0.15, 0.5, crease) * step(1.7, 0.7, crease) * (h > 5))
    white = patches(d, h, WHITE_PATCHES, ragged) * sides
    red = patches(d, h, RED_PATCHES, ragged) * sides
    colour = mix(colour, (255, 232, 220), 0.82 * white)
    colour = mix(colour, ramp(d, [10, 16, 26], [RED, (246, 60, 42), (226, 64, 48)]), np.interp(d, [10, 16, 26], [0.95, 0.85, 0.72]) * red * (1 - white))
    colour = mix(colour, (96, 38, 32), 0.55 * (np.abs(ring - GILL_RING + 0.18) < 0.06) * (k > 2) * (k < 5.2))
    # rows of sensory papillae: standing ones below the eye, and one that lies across the cheek
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    texel = 1 / 2.5
    rows = np.zeros(d.shape, bool)
    for at, low, high in ((12.2, 8.8, 12.4), (14.6, 8.0, 12.6), (17.0, 8.8, 12.4)):
        rows |= (np.abs(d - at) < 0.5 * texel) & (h > low) & (h < high) & (ys % 2 == 0)
    rows |= (np.abs(h - 13.0) < 0.5 * texel) & (d > 14.6) & (d < 23.0) & (xs % 2 == 0)
    colour = mix(colour, (70, 26, 24), 0.62 * rows * sides)
    # the thick upper lip, fiery red towards the corner of the mouth, paler and freckled at its front
    station = np.interp(ring, [0, 1, 2, 3, 4], [0, 2, 5, MOUTH_CORNER, 13])      # the sides of the snout sweep back, the mouth keeps its height
    cleft = mouth(station)
    thick = np.interp(station, [0, 2.0, 5.0, MOUTH_CORNER, 9.6], [1.4, 1.9, 2.5, 2.9, 0.6])
    lip = (d < 9.6) & (h < cleft + thick) & (ring < 4) & (k < 3.7)
    fold = (d < 9.0) & (h >= cleft + thick) & (h < cleft + thick + 0.45)
    colour = mix(colour, ramp(d, [0, 2.5, 5, 9], [(246, 84, 56), (250, 66, 44), RED, RED]), 0.97 * lip)
    colour = mix(colour, (255, 176, 140), 0.38 * lip * (cell_random(np.floor(d / 0.8), np.floor(h / 0.8), 44) > 0.68) * step(6.0, 2.0, d))
    colour = mix(colour, (124, 44, 34), 0.50 * fold)
    colour = mix(colour, (104, 16, 16), 0.85 * (d < 8.6) * (h > cleft - 0.6) * (h < cleft + 0.30))
    return mix(colour, (60, 30, 26), 0.75 * (np.hypot((d - 5.4) / 0.5, (h - 14.9) / 0.5) < 1))      # nostril


def paint_jaw(attrs):
    """The lower lip, red with a few whitish bars, and the pale chin."""
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 2.0, 2.25, 3.0, 4.0], [RED, (250, 62, 44), (226, 112, 92), (226, 178, 164), (224, 192, 180)])
    bars = np.maximum(step(0.75, 0.45, np.abs(d - 4.7)), step(0.75, 0.45, np.abs(d - 7.0))) * (k > 1.25) * (k < 2.1)
    colour = mix(colour, (255, 222, 204), 0.70 * bars)
    colour = mix(colour, (150, 60, 48), 0.40 * (np.abs(k - 2.12) < 0.10) * (d > 1.6))
    return mix(colour, (104, 16, 16), 0.70 * (k < 1.14))


def paint_eye(attrs):
    """A dark red-brown iris with a thin golden ring around the pupil and one highlight, in a socket mottled as the head."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(b, [-0.9, -0.3, 0.3, 0.9], [(150, 70, 52), (122, 56, 44), (92, 44, 36), (74, 38, 32)])
    colour = mix(colour, (214, 176, 120), 0.45 * (radius > 0.68) * (radius < 0.90) * (np.abs(np.abs(angle - 1.6) - 0.62) < 0.24))      # two pale marks above
    colour = np.where((radius < 0.57)[..., None], (226, 178, 72), colour)
    colour = np.where((radius < 0.46)[..., None], (13, 12, 16), colour)
    rim = ramp(b, [-1.2, -0.3, 0.4, 1.2], [(255, 120, 80), (244, 122, 84), (196, 116, 78), (150, 98, 68)])
    colour = np.where((radius > 0.92)[..., None], rim, colour)
    colour = mix(colour, (70, 32, 30), 0.45 * (radius > 0.84) * (radius <= 0.92))
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.13)[..., None], (246, 248, 244), colour)


THIN = 0.24 * U   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=9.0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.4 / DENSITY, 2.8 / DENSITY, m.gap))


def cut(m, dip=0.04):
    """Outline of a fin: the membrane hollows a little between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5)


def spots(m, count, first=0.10, last=0.95):
    """Rows of short dark marks on the rays, those of one ray set off against the next."""
    ray = np.rint(m.position * (m.count - 1))
    off = np.abs(m.position * (m.count - 1) - ray) * m.gap
    place = m.along * count + 0.5 * (ray % 2)
    return (off < 1.05 / DENSITY) * (np.abs(place % 1 - 0.5) < 0.26) * (m.along > first) * (m.along < last)


# Clear fins cannot be drawn see-through, so they get a dull reddish tone between the colour of the flank and the water.
CLEAR = [(238, 146, 108), (244, 166, 128), (244, 182, 148), (236, 196, 168)]
RAY, SPOT = (206, 120, 90), (136, 64, 48)


def paint_first(m):
    """The first dorsal fin: orange-red below, with brown bands, and a yellowish edge."""
    colour = ramp(m.along, [0, 0.4, 0.8, 1], [(248, 104, 62), (252, 132, 78), (250, 172, 100), (250, 204, 112)])
    band = step(0.45, 0.75, 0.5 + 0.5 * np.sin(2 * np.pi * (m.along * 3.4 + 0.12 * np.sin(m.position * 19))))
    colour = mix(colour, (150, 70, 44), 0.42 * band * (m.along < 0.86))
    colour = rays_of(m, colour, (255, 214, 164), 0.42)
    return mix(colour, (255, 224, 110), 0.85 * (m.along > 0.90)), cut(m, 0.13)


def paint_second(m):
    colour = rays_of(m, ramp(m.along, [0, 0.25, 0.75, 1], CLEAR), RAY, 0.35)
    colour = mix(colour, SPOT, 0.50 * spots(m, 4))
    return mix(colour, (236, 208, 168), 0.70 * (m.along > 0.93)), cut(m, 0.05)


def paint_anal(m):
    colour = rays_of(m, ramp(m.along, [0, 0.3, 0.8, 1], [(240, 184, 154), (232, 166, 136), (220, 156, 128), (214, 162, 138)]), (146, 88, 72), 0.45)
    colour = mix(colour, SPOT, 0.35 * spots(m, 3))
    return mix(colour, (222, 196, 176), 0.65 * (m.along > 0.87)), cut(m, 0.10)


def paint_pectoral(m):
    """Clear with rows of small dark spots. The uppermost rays stand free of the membrane like hairs."""
    colour = ramp(m.along, [0, 0.10, 0.3, 0.75, 1], [(196, 72, 52), (178, 94, 70), (166, 110, 86), (160, 122, 100), (158, 134, 116)])
    colour = rays_of(m, colour, (126, 72, 56), 0.45)
    colour = mix(colour, SPOT, 0.42 * spots(m, 5, first=0.16))
    colour = mix(colour, (226, 206, 184), 0.55 * (m.along > 0.94))
    ray = m.position * (m.count - 1)
    hair = (ray < FREE_RAYS) & (m.along > 0.52)
    return mix(colour, (222, 186, 158), 0.7 * hair), cut(m, 0.04) & (~hair | (m.ray < THIN))


def paint_caudal(m):
    colour = rays_of(m, ramp(m.along, [0, 0.25, 0.75, 1], CLEAR), RAY, 0.35)
    colour = mix(colour, SPOT, 0.42 * spots(m, 5))
    return mix(colour, (232, 206, 176), 0.65 * (m.along > 0.94)), cut(m, 0.03)


def paint_disc(attrs):
    """The suction disc: a pale cup with rays running out to its rim, which is thicker."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, angle = np.hypot(a, b), np.degrees(np.arctan2(a, -b))
    ray = np.abs((angle / 180 * 9) % 1 - 0.5) < 0.20
    colour = mix(ramp(radius, [0.4, 0.85, 1], [(178, 136, 118), (166, 126, 108), (190, 156, 138)]), (134, 88, 72), 0.50 * ray * (radius < 0.93))
    return colour, radius <= 1.0 + 0.02 * ray


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (214, 120, 104)), ("gills", (92, 34, 30))):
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
    swim.track("root", "position", lambda phase: (0, 0.07 + 0.05 * animkit.sine(phase, 1), 0))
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
