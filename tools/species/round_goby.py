"""Round goby (Neogobius melanostomus): model, both textures and animations.

    python tools/species/round_goby.py            writes the four asset files
    python tools/species/round_goby.py --layout   writes a texture that shows the layout instead

A fish of 15 cm total length at real size: 16 units to the block, so 2.4 units from the snout to the edge
of the tail. Lengths `d` behind the tip of the snout and heights `h` above the ground are given in percent of the
total length, as measured from photographs of living fish from the side: head 25 %, greatest depth 19 %, tail
stalk 8.5 %, first dorsal fin from 26 to 42 %, second from 44 to 75 %, anal fin from 47 to 72 %, tail fin 18 %.

It sits on the ground: the pelvic fins, grown together into a round suction disc, and the lower edge of the anal
fin touch y = 0, and the spread pectoral fins prop it up on both sides.

Females, young and males out of season are yellowish brown with dark blotches. The breeding male is black with pale
edges on the fins; that is the second texture, for the same model. Both have the black spot on the first dorsal fin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "round_goby"
WIDTH, HEIGHT = 512, 256
LENGTH = 2.4
U = LENGTH / 100            # one percent of the length
DENSITY = 4 / U             # texels per unit: four to the percent
EYE_DENSITY = 5.2 / U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 12.7, 8.4, 4.60),
    (1.6, 15.4, 7.1, 6.10),
    (4.2, 17.9, 5.9, 7.50),
    (7.5, 19.6, 4.9, 8.60),
    (11.0, 20.7, 4.2, 9.50),
    (16.0, 21.4, 3.4, 10.20),
    (22.0, 21.8, 2.9, 10.30),
    (30.0, 21.7, 2.6, 9.10),
    (43.0, 20.5, 3.7, 7.30),
    (56.0, 18.3, 5.0, 5.30),
    (70.0, 15.6, 6.0, 3.40),
    (80.0, 14.4, 5.9, 2.00),
    (86.0, 14.3, 5.9, 1.70),
])
MOUTH_CORNER = 7.5
JOINTS = (43.0, 70.0, 80.0)       # body | rear | tail | caudal fin
AXIS = 10.1                       # height of the middle of the tail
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
    """Height of the line where the jaws meet, slanting down to its corner."""
    return 9.9 - d * 1.9 / MOUTH_CORNER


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
    corner = section(MOUTH_CORNER, [(0.44, 0.03), (0.80, 0.25), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    # The cheeks are the widest part of the head; the crown is narrow between the eyes, which stand up beside it.
    eye = section([12.5, 12.5, 12.5, 12.5, 12.0, 11.0, 10.5], [(0.44, 0.030), (0.80, 0.22), (1.0, 0.56), (0.92, 0.81), (0.52, 0.97)])
    cheek = section([18.0, 18.0, 18.0, 18.0, 17.0, 15.0, 14.0], [(0.50, 0.045), (0.87, 0.20), (1.03, 0.55), (0.95, 0.81), (0.54, 0.97)])
    gill = section([23.5, 23.5, 24.0, 26.5, 25.8, 22.0, 19.5], [(0.53, 0.050), (0.91, 0.22), (1.05, 0.53), (0.96, 0.80), (0.54, 0.965)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.25 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([4.2, 5.0, 5.0, 6.0, 5.0, 5.0, 4.2]) * U
    return [
        snout(0.0, [(0.55, 0.10), (0.92, 0.50)]),
        snout(1.6, [(0.53, 0.07), (0.90, 0.42)]),
        snout(4.2, [(0.49, 0.045), (0.86, 0.33)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([33.0, 33.0, 33.0, 33.5, 33.0, 32.0, 31.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(56.0, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 9, 11, 12
EYE = dict(d=9.6, h=18.3, x=5.35, radius=3.0 * U)
EYE_LOOK = (0.82, 0.50, -0.26)   # upwards and a little forwards
SOCKET = 1.28                    # the raised rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (366, 2), "eye": (460, 2), "jaw": (460, 44), "mouth": (500, 44), "gills": (500, 54), "disc": (460, 124),
          "first": (190, 140), "second": (2, 140), "anal": (2, 214), "pectoral": (366, 86)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DISC = dict(d=34.2, long=8.0, wide=7.0, root=2.6)      # middle, half length, half width; height of its middle under the belly


def rise(bases, heights, leans, down=False):
    """Rays from the outline of the body at `bases`, each so much higher and further back at its tip."""
    edge, sign = (bot, -1) if down else (top, 1)
    return [((float(d * U), float(y(edge(d)))), (float((d + lean) * U), float(y(edge(d) + sign * height)))) for d, height, lean in zip(bases, heights, leans)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    first = rise([26.0, 28.6, 31.2, 33.8, 36.6, 40.6], [7.6, 9.8, 10.2, 9.6, 7.8, 2.6], [1.0, 2.4, 3.6, 4.6, 5.2, 2.2])
    where = np.linspace(0, 1, 16)
    second = rise(np.linspace(44.2, 74.4, 16), np.interp(where, [0, 0.08, 0.2, 0.6, 0.9, 1], [8.0, 10.0, 10.6, 9.6, 8.0, 6.2]), np.interp(where, [0, 0.3, 1], [1.6, 3.4, 5.6]))
    where, bases = np.linspace(0, 1, 13), np.linspace(47.0, 71.8, 13)
    edge = np.interp(where, [0, 0.10, 0.2, 0.92, 1], [1.5, 0.4, 0.08, 0.08, 1.0])      # level, for the fish rests on it
    anal = rise(bases, bot(bases) - edge, np.interp(where, [0, 0.3, 1], [1.8, 3.4, 5.4]), down=True)

    # Tail fin: a round fan.
    spread = np.linspace(-1, 1, 15)
    far = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.82, 1], [100.0, 99.5, 97.4, 93.6, 88.6])
    wide = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.82, 1], [0, 3.2, 6.3, 8.2, 8.8])
    caudal = [((82.6 * U, y(AXIS + 3.5 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # The pectorals lie in planes of their own: p runs along the fin, q across it, the upper edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 17):
        length = np.interp(t, [-1, -0.7, -0.35, 0.1, 0.5, 0.8, 1], [11.5, 14.5, 17.4, 19.2, 18.4, 16.0, 13.0]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-46, -4, 40]))
        base = np.array([0.6 * abs(t), 3.3 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    more = dict(pad=0.5 * U, embed=1.6 * U)
    return {
        "first": Fin(first, [0, 1, 3, 4, 5], **more),
        "second": Fin(second, [0, 2, 8, 13, 15], **more),
        "anal": Fin(anal, [0, 2, 10, 12], **more),
        "caudal": Fin(caudal, [0, 2, 5, 9, 12, 14], pad=0.5 * U, embed=2.2 * U),
        "pectoral": Fin(pectoral, [0, 3, 8, 13, 16], pad=0.5 * U, embed=2.0 * U),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Plane of the right pectoral fin: origin, direction of the fin, direction across it. The fins are spread to both
# sides, and their lower rays reach the ground.
PECTORAL_ORIGIN = np.array([8.7 * U, y(10.8), z(27.6)])
PECTORAL_ALONG = unit([0.60, -0.06, 0.78])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.42, 0.86, 0.20]), PECTORAL_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(11)), 0))
    body = model.bone("body", "root", (0, float(y(11)), float(z(34))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(y(top(26))), float(z(26))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(44))), float(z(44))))
    model.bone("anal_fin", "rear", (0, float(y(bot(47))), float(z(47))))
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
    chin = Loft([jaw_ring(0.2, 0.97), jaw_ring(2.6, 1.0), jaw_ring(MOUTH_CORNER + 0.2, 1.012) - (0, 0.002, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(8.8), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        corners = [0, 1, 2, 4]
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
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
                (x0 + 1 + a * DISC["wide"] * 4, v0 + 1 + (b + 1.1) * DISC["long"] * 4), (a, b))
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
PALE = [(142, 112, 62), (156, 124, 70), (194, 156, 90), (228, 188, 112), (242, 204, 130), (248, 212, 146), (250, 224, 174), (244, 228, 196), (234, 224, 202)]
DARK = [(62, 46, 30), (68, 50, 32), (84, 62, 40), (100, 74, 48), (106, 78, 52), (118, 88, 60), (150, 118, 84), (190, 162, 124), (206, 186, 156)]
BLACK = [(29, 29, 33), (31, 31, 36), (42, 43, 51), (53, 55, 66), (56, 58, 71), (52, 54, 66), (45, 46, 56), (38, 38, 46), (35, 35, 42)]
SHEEN = [(50, 52, 61), (54, 57, 68), (76, 81, 98), (97, 104, 128), (103, 111, 138), (94, 101, 125), (76, 81, 99), (57, 60, 72), (47, 49, 58)]
MIDLINE = ([20.0, 33.0, 43.0, 56.0, 70.0, 86.0], [12.6, 12.3, 12.2, 11.8, 10.9, 10.1])     # the middle row of scales
FIRST_SCALE, COLUMN = 20.0, 6                   # scales are counted from here; their length in texels
ROW = ([20, 45, 71, 84], [1.75, 1.65, 1.35, 1.25])    # distance of the rows of scales
SADDLES = [(29.5, 2.6), (43.0, 2.8), (56.0, 2.9), (68.0, 2.4), (77.5, 1.7)]     # dark saddles: place, half width
BLOTCHES = [(32.5, 2.2, 1.7), (41.0, 3.1, 2.1), (49.6, 2.2, 1.5), (57.0, 3.0, 1.8), (66.6, 2.6, 1.7), (74.2, 1.7, 1.2)]     # on the middle of the flank: place, half length, half height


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
    d, h = (d + LENGTH / 2) / U, h / U
    xs = np.mgrid[0:HEIGHT, 0:WIDTH][1]
    row = rows(d, ring, t)
    rim, u, v, j, i = scales(xs, row)
    chance = cell_random(i, j + 40, 5)
    above = -row * np.interp(d, *ROW)           # height over the middle row, measured round the body
    trunk = (paint_male_trunk if male else paint_female_trunk)(d, t, above, rim, u, v, chance)

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    form = np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.88, 1.0], [0.90, 0.96, 1.0, 1.02, 1.0, 0.97, 0.93, 0.96])
    stands = ((d > 26) & (d < 42)) | ((d > 44) & (d < 75))
    form *= 1 - 0.22 * (t < 0.022) * stands - 0.14 * (t > 0.975) * (d > 47) * (d < 72)
    form *= 1 - 0.32 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.4)      # shadow behind the gill cover
    trunk = trunk * form[..., None]
    head = (paint_male_head if male else paint_female_head)(h, d, k, ring, t)
    return np.where((ring <= GILL_RING)[..., None], head, trunk)


def paint_female_trunk(d, t, above, rim, u, v, chance):
    """Dark blotches in a mottled pattern of brown and yellow: saddles on the back, a row of blotches on the
    middle of the flank, and pale yellowish patches between them."""
    pale, dark = ramp(t, GIRTH, PALE), ramp(t, GIRTH, DARK)
    colour = mix(pale, dark, np.interp(t, [0, 0.35, 0.6, 0.8, 1], [0.44, 0.34, 0.22, 0.10, 0.0]))
    ragged = 0.9 * (noise(d * 0.62, above * 0.70, 17) - 0.5) + 0.55 * (noise(d * 1.5, above * 1.5, 18) - 0.5) + 0.22 * (chance - 0.5)
    # yellowish patches
    patch = step(0.50, 0.64, noise(d * 0.36 + 4, above * 0.42 + 9, 41) + 0.45 * ragged) * np.interp(t, [0, 0.62, 0.80], [0.75, 0.85, 0.0])
    colour = mix(colour, ramp(t, [0, 0.2, 0.35, 0.7], [(188, 148, 66), (214, 170, 78), (252, 212, 116), (254, 226, 156)]), patch)
    cloud = step(0.44, 0.56, noise(d * 0.42 + 11, above * 0.50 + 3, 43) + 0.5 * ragged) * np.interp(t, [0, 0.58, 0.76], [0.72, 0.90, 0.0])
    colour = mix(colour, dark, cloud * (1 - 0.75 * patch))
    blotch = np.zeros(d.shape)
    for at, half in SADDLES:
        blotch = np.maximum(blotch, 0.80 * step(1.22, 0.86, np.hypot((d - at - 0.25 * (6 - above)) / half, t / 0.27) + 0.9 * ragged))
    for at, half, tall in BLOTCHES:
        blotch = np.maximum(blotch, step(1.22, 0.86, np.hypot((d - at) / half, (above + 0.7) / tall) + 1.7 * ragged))
    colour = mix(colour, ramp(t, [0, 0.25, 0.5, 1], [(48, 36, 26), (62, 46, 32), (76, 54, 38), (96, 72, 52)]), 0.88 * blotch)
    # the dark spot at the root of the tail fin
    colour = mix(colour, (50, 36, 26), 0.92 * step(1.2, 0.85, np.hypot((d - 81.4) / 1.5, (above + 0.2) / 1.9) + 0.5 * ragged))
    # scales: a darker rim behind, a hint of light in the middle
    on = np.interp(t, [0, 0.6, 0.85, 1], [1.0, 1.0, 0.5, 0.2])
    colour = colour * (1 - on * np.where(rim <= 1.0, 0.15, 0.0) + 0.05 * on * (rim > 1) * (v < 0.3) + 0.10 * on * (chance - 0.5))[..., None]
    return colour


def paint_male_trunk(d, t, above, rim, u, v, chance):
    """Inky black; the middle of each scale has a blue-grey sheen, and the old blotches are just hinted at."""
    colour = ramp(t, GIRTH, BLACK)
    shine = np.interp(t, [0, 0.2, 0.6, 0.85, 1], [0.45, 0.60, 0.60, 0.35, 0.15]) * (0.55 + 0.45 * chance)
    cloud = noise(d * 0.30 + 2, above * 0.36, 47)
    shine = shine * (0.55 + 0.75 * cloud) * (1 - 0.65 * step(38, 22, d) * step(0.40, 0.22, t))      # the nape is as dull as the head
    colour = mix(colour, ramp(t, GIRTH, SHEEN), np.where(rim <= 1.0, 0.0, np.where(v < 0.34, shine, 0.40 * shine)))
    colour = colour * np.where(rim <= 1.0, 0.88, 1.0)[..., None]
    return mix(colour, (20, 20, 26), 0.55 * step(80.5, 84, d))


def relief(h, d, k):
    """Where the bones of the head show: distance from the hind edge of the cheek, whether a place lies behind it, and whether on the side."""
    heights, lengths = [4.0, 6.0, 8.5, 11.5, 14.6], [13.6, 16.8, 18.4, 18.8, 18.0]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 15.6)
    return crease, behind, step(5.2, 4.6, k)


def lips(h, d):
    """The thick upper lip, the fold above it, and the line of the mouth."""
    cleft, thick = mouth(d), np.interp(d, [0, MOUTH_CORNER], [1.35, 1.05])
    lip = (d < 8.0) & (h > cleft - 0.5) & (h < cleft + thick)
    fold = (d < 8.3) & (h >= cleft + thick) & (h < cleft + thick + 0.32)
    return lip, fold, (d < 7.7) & (h > cleft - 0.5) & (h < cleft + 0.26)


def paint_female_head(h, d, k, ring, t):
    """Brown crown, full golden cheeks with dark clouds, pale throat."""
    crease, behind, sides = relief(h, d, k)
    colour = ramp(k + 0.3 * (noise(d * 0.5, t * 12, 2) - 0.5), [0, 1, 2, 3, 4, 5, 6],
                  [(108, 82, 48), (118, 90, 52), (178, 138, 80), (226, 180, 108), (236, 200, 138), (236, 214, 172), (232, 218, 188)])
    colour = mix(colour, (128, 102, 78), 0.55 * step(6.5, 2.0, d) * step(4.2, 3.0, k))      # greyish snout
    mottle = step(0.50, 0.64, noise(d * 0.50 + 5, t * 14, 3) + 0.25 * (noise(d * 1.4, t * 40, 4) - 0.5))
    colour = mix(colour, ramp(k, [0, 2, 4], [(58, 43, 29), (82, 60, 38), (112, 80, 50)]), np.interp(k, [0, 2.4, 3.6, 4.6], [0.75, 0.70, 0.40, 0.0]) * mottle * step(1.5, 6.0, d))
    gold = step(0.54, 0.68, noise(d * 0.42 + 8, h * 0.40 + 2, 9))
    colour = mix(colour, ramp(k, [0, 1.5, 3], [(176, 138, 62), (206, 164, 76), (252, 206, 110)]), 0.60 * gold * (1 - 0.6 * mottle) * (d > 7) * (k < 4.8))
    freckle = (cell_random(np.floor(d * 2.0), np.floor(t * 44), 33) > 0.84) & (d > 9) & (k < 2.6)
    colour = mix(colour, (52, 38, 26), 0.32 * freckle)
    # form of cheek and gill cover
    colour *= (1 - 0.30 * sides * ~behind * (d > 11) * (h < 15) * step(1.5, 0.1, crease))[..., None]
    colour = mix(colour, (255, 224, 150), 0.38 * behind * sides * step(0.15, 0.4, crease) * step(1.5, 0.6, crease) * (h > 5))
    colour = mix(colour, (252, 214, 140), 0.32 * step(1.1, 0.3, np.hypot((d - 14.2) / 3.2, (h - 10.2) / 2.6)) * sides)
    # dark streaks from the eye down to the mouth and back over the cheek
    for points, half in (([(8.2, 15.0), (6.6, 12.0), (6.4, 10.4)], 0.95), ([(12.6, 14.6), (15.8, 12.6), (17.4, 12.0)], 0.80)):
        streak, _ = paintkit.polyline_distance(d, h, points)
        colour = mix(colour, (84, 58, 38), 0.62 * step(half + 0.4, half - 0.4, streak + 0.7 * (noise(d, h, 12) - 0.5)) * sides)
    colour = mix(colour, (250, 214, 140), 0.45 * (ring > GILL_RING - 0.12) * (k > 2) * (k < 5.2))
    colour = mix(colour, (90, 62, 40), 0.55 * (np.abs(ring - GILL_RING + 0.16) < 0.035) * (k > 2) * (k < 5.2))
    lip, fold, line = lips(h, d)
    colour = mix(colour, (188, 156, 118), 0.75 * lip)
    colour = mix(colour, (78, 56, 40), 0.60 * fold)
    colour = mix(colour, (62, 42, 32), 0.85 * line)
    colour = mix(colour, (48, 34, 26), 0.80 * (np.hypot((d - 4.6) / 0.45, (h - 14.8) / 0.45) < 1))      # nostril
    return colour


def paint_male_head(h, d, k, ring, t):
    """Black, with a grey sheen that keeps the form of cheek, gill cover and lips."""
    crease, behind, sides = relief(h, d, k)
    colour = ramp(k, np.arange(7), [(29, 29, 33), (32, 32, 37), (44, 45, 54), (54, 56, 67), (50, 51, 62), (40, 41, 49), (35, 35, 42)])
    colour = colour * (1 + 0.16 * (noise(d * 0.5, t * 12, 2) - 0.5))[..., None]
    for at, height, long, tall, strength in ((13.6, 10.0, 4.6, 3.2, 0.62), (22.4, 11.8, 3.4, 3.8, 0.60), (5.0, 13.4, 2.6, 1.8, 0.45), (18.5, 17.2, 3.6, 1.4, 0.35)):
        colour = mix(colour, (112, 119, 143), strength * step(1.0, 0.0, np.hypot((d - at) / long, (h - height) / tall)) * sides)
    colour = mix(colour, (14, 14, 18), 0.72 * sides * ~behind * (d > 11) * (h < 15) * step(1.3, 0.1, crease))
    colour = mix(colour, (106, 113, 136), 0.45 * behind * sides * step(0.12, 0.35, crease) * step(1.3, 0.5, crease) * (h > 5))
    colour = mix(colour, (112, 119, 142), 0.45 * (ring > GILL_RING - 0.12) * (k > 2) * (k < 5.0))
    colour = mix(colour, (12, 12, 16), 0.65 * (np.abs(ring - GILL_RING + 0.17) < 0.035) * (k > 2) * (k < 5.0))
    lip, fold, line = lips(h, d)
    colour = mix(colour, (92, 93, 106), 0.70 * lip)
    colour = mix(colour, (14, 14, 18), 0.70 * fold)
    colour = mix(colour, (9, 9, 12), 0.90 * line)
    return mix(colour, (9, 9, 12), 0.90 * (np.hypot((d - 4.6) / 0.45, (h - 14.8) / 0.45) < 1))


def paint_jaw(attrs, male):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    if male:
        colour = ramp(k, [1.0, 1.45, 1.9, 3.0, 4.0], [(98, 99, 112), (82, 83, 95), (50, 51, 61), (39, 40, 48), (35, 35, 42)])
        return mix(colour, (9, 9, 12), 0.75 * (k < 1.12))
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(206, 174, 132), (200, 168, 126), (212, 184, 144), (232, 212, 172), (232, 218, 188)])
    colour = mix(colour, (116, 86, 58), 0.45 * (np.abs(k - 1.75) < 0.13) * (d > 1.6))
    colour = mix(colour, (110, 80, 54), 0.35 * step(0.52, 0.62, noise(d * 0.7, k * 2.2, 6)) * (k < 3))
    return mix(colour, (70, 48, 36), 0.65 * (k < 1.12)) * (1 - 0.42 * step(1.4, 0.6, d))[..., None]


def paint_eye(attrs, male):
    """An amber iris, darker above, with a thin golden ring around the round pupil and one highlight, in a dark socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    if male:
        iris, ring, rim = [(92, 82, 72), (80, 70, 62), (60, 54, 52), (44, 42, 44)], (176, 146, 92), [(70, 73, 88), (52, 54, 65), (40, 41, 49), (33, 33, 39)]
        dark = (12, 12, 16)
    else:
        iris, ring, rim = [(178, 122, 58), (152, 100, 46), (116, 76, 38), (84, 58, 34)], (232, 188, 92), [(206, 162, 100), (152, 114, 70), (106, 80, 50), (92, 70, 44)]
        dark = (56, 38, 26)
    colour = ramp(b, [-0.9, -0.3, 0.3, 0.9], iris)
    spokes = cell_random(np.floor((np.arctan2(b, a) / np.pi + 1) * 9), 0, 91)
    colour = mix(colour, dark, 0.28 * (spokes > 0.6) * (radius > 0.60) * (radius < 0.92))
    colour = np.where((radius < 0.59)[..., None], ring, colour)
    colour = np.where((radius < 0.48)[..., None], (12, 12, 15), colour)
    colour = np.where((radius > 0.97)[..., None], ramp(b, [-1.2, -0.3, 0.4, 1.2], rim), colour)
    colour = mix(colour, dark, 0.80 * (radius > 0.88) * (radius <= 1.02))
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.10)[..., None], (246, 248, 244), colour)


THIN = 0.15 * U   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=9.0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.4 / DENSITY, 2.8 / DENSITY, m.gap))


def cut(m, dip=0.04):
    """Outline of a fin: the membrane hollows a little between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5)


# Clear fins cannot be drawn see-through, so they get a dusky olive between the colour of the flank and the water.
CLEAR = [(206, 170, 104), (222, 192, 128), (222, 200, 146), (212, 198, 158)]
RAY = (134, 100, 58)
SOOT = [(48, 49, 58), (43, 44, 53), (38, 39, 47), (34, 35, 42)]
SOOT_RAY = (82, 86, 102)
MALE_EDGE = (226, 228, 204)


def soot(m, seam=0.07, branch=9.0):
    """A black fin with a thin pale edge."""
    colour = rays_of(m, ramp(m.along, [0, 0.3, 0.8, 1], SOOT), SOOT_RAY, 0.55, branch)
    return mix(colour, MALE_EDGE, 0.92 * (m.along > 1 - seam))


def banded(m, count):
    """Brown bands across the rays, which run on from one ray to the next."""
    return step(0.50, 0.68, 0.5 + 0.5 * np.sin(2 * np.pi * (m.along * count + 0.05 * np.sin(m.position * 25))))


def paint_first(m, male):
    """The first dorsal fin, with the mark of the species: a large oblong black spot at its rear end, edged with white."""
    p, q = (m.position * 5), m.along
    spot = np.hypot((p - 3.95) / 0.86, (q - 0.34 - 0.10 * (p - 3.95)) / 0.21)
    keep = cut(m, 0.12)
    if male:
        colour = rays_of(m, ramp(m.along, [0, 0.3, 0.8, 1], SOOT), SOOT_RAY, 0.55)
        colour = mix(colour, (112, 116, 130), 0.22 * (spot >= 1) * (spot < 1.35))
        return mix(np.where((spot < 1)[..., None], (10, 10, 13), colour), MALE_EDGE, 0.70 * (m.along > 0.93)), keep
    colour = ramp(m.along, [0, 0.45, 0.85, 1], CLEAR)
    colour = mix(colour, (152, 104, 54), 0.52 * banded(m, 2.6))
    colour = rays_of(m, colour, RAY, 0.65)
    colour = mix(colour, (212, 146, 66), 0.70 * (m.along > 0.90))
    colour = mix(colour, (246, 238, 214), 0.80 * (spot >= 1) * (spot < 1.42) * step(-0.25, 0.25, (p - 3.95) * 0.9 + (q - 0.34) * 2.2 + 0.45))
    return np.where((spot < 1)[..., None], (17, 15, 17), colour), keep


def paint_second(m, male):
    if male:
        return soot(m, 0.075, 0.7), cut(m)
    colour = ramp(m.along, [0, 0.25, 0.75, 1], CLEAR)
    colour = mix(colour, (158, 116, 66), 0.32 * banded(m, 3.3))
    colour = rays_of(m, colour, RAY, 0.62, branch=0.7)
    return mix(colour, (226, 206, 158), 0.65 * (m.along > 0.93)), cut(m)


def paint_anal(m, male):
    if male:
        return soot(m, 0.13), cut(m, 0.10)
    colour = rays_of(m, ramp(m.along, [0, 0.3, 0.8, 1], [(196, 166, 120), (178, 152, 114), (158, 138, 112), (150, 134, 114)]), (112, 88, 62), 0.55)
    return mix(colour, (216, 204, 176), 0.65 * (m.along > 0.87)), cut(m, 0.10)


def paint_pectoral(m, male):
    if male:
        colour = rays_of(m, ramp(m.along, [0, 0.3, 0.8, 1], [(40, 41, 49), (38, 39, 47), (42, 42, 50), (50, 50, 57)]), (74, 78, 93), 0.55, 0.65)
        return mix(colour, (112, 113, 118), 0.55 * (m.along > 0.955)), cut(m, 0.04)
    colour = ramp(m.along, [0, 0.10, 0.3, 0.75, 1], [(120, 88, 50), (152, 116, 64), (178, 144, 78), (166, 140, 86), (150, 134, 98)])
    colour = mix(colour, (122, 92, 50), 0.32 * banded(m, 3.6) * (m.along < 0.9))
    colour = rays_of(m, colour, (112, 82, 42), 0.62, branch=0.6)
    colour = mix(colour, (58, 42, 28), 0.75 * step(1.15, 0.85, np.hypot((m.along - 0.03) / 0.12, (m.position - 0.24) / 0.17)))      # dark spot at its root
    return mix(colour, (206, 192, 150), 0.50 * (m.along > 0.955)), cut(m, 0.04)


def paint_caudal(m, male):
    if male:
        return soot(m, 0.065, 0.55), cut(m, 0.03)
    colour = ramp(m.along, [0, 0.25, 0.75, 1], CLEAR)
    colour = mix(colour, (160, 118, 66), 0.30 * banded(m, 4.4) * (m.along > 0.1) * (m.along < 0.92))
    colour = rays_of(m, colour, RAY, 0.60, branch=0.55)
    return mix(colour, (212, 198, 160), 0.65 * (m.along > 0.94)), cut(m, 0.03)


def paint_disc(attrs, male):
    """The suction disc: a pale cup with rays running out to its rim, which is thicker."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, angle = np.hypot(a, b), np.degrees(np.arctan2(a, -b))
    ray = np.abs((angle / 180 * 11) % 1 - 0.5) < 0.17
    keep = radius <= 1.0 + 0.02 * ray
    if male:
        colour = ramp(radius, [0.4, 0.85, 1], [(40, 41, 49), (47, 48, 57), (74, 77, 91)])
        return mix(colour, (72, 75, 89), 0.55 * ray), keep
    colour = ramp(radius, [0.4, 0.85, 1], [(162, 142, 110), (150, 129, 96), (174, 156, 124)])
    return mix(colour, (126, 102, 70), 0.50 * ray * (radius < 0.93)), keep


def paint(model, parts, male):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, male)[mask], True
    for name, plain in (("mouth", (104, 74, 78) if male else (206, 158, 134)), ("gills", (16, 16, 20) if male else (84, 54, 38))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "disc", WIDTH, HEIGHT)
    disc_colour, disc_alpha = paint_disc(attrs, male)
    colour[mask], alpha[mask] = disc_colour[mask], disc_alpha[mask]
    for name, painter in {"first": paint_first, "second": paint_second, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral}.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), male)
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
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
