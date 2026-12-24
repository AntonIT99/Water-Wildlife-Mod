"""Southern purple-spotted gudgeon (Mogurnda adspersa), an Australian sleeper goby: model, texture and animations.

    python tools/species/purple_spotted_gudgeon.py            writes the three asset files
    python tools/species/purple_spotted_gudgeon.py --layout   writes a texture that shows the layout instead

A fish of 9 cm total length at real size: 16 units to the block, so 1.44 units from the snout to the edge
of the tail. Lengths `d` behind the tip of the snout and heights `h` above the lowest point of the belly are given in
percent of the total length, as measured from photographs of living fish and a drawing from the side: head 29 %, greatest
depth 22 %, tail stalk 11.5 %, first dorsal fin from 35 to 47 %, second from 51 to 74 %, anal fin from 52 to 73 %.

It hovers just above the ground. Unlike in true gobies the pelvic fins are separate, without a sucker.

Male and female look nearly alike, so there is one texture, of a fish in good colour: olive brown above, bluish on the flank
and cream below, with red-brown spots and light blue flecks around a row of dark blue blotches, and three oblique
red-brown stripes on the cheek.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "purple_spotted_gudgeon"
WIDTH, HEIGHT = 512, 256
LENGTH = 1.44
U = LENGTH / 100            # one percent of the length
DENSITY = 4 / U             # texels per unit: four to the percent
EYE_DENSITY = 5.2 / U
BELLY = 0.2                 # its lowest point above the ground


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return BELLY + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 14.1, 9.9, 3.40),
    (2.5, 16.2, 7.7, 4.45),
    (7.0, 17.7, 4.2, 6.45),
    (12.0, 18.8, 2.5, 7.30),
    (20.0, 20.4, 1.2, 7.90),
    (29.0, 21.5, 0.4, 8.00),
    (38.0, 21.9, 0.0, 7.50),
    (48.0, 20.8, 0.3, 6.40),
    (58.0, 18.8, 1.6, 5.00),
    (69.0, 16.5, 3.4, 3.50),
    (81.0, 15.6, 4.1, 2.10),
    (88.0, 15.7, 4.0, 1.60),
])
MOUTH_CORNER = 7.0
JOINTS = (48.0, 69.0, 81.0)       # body | rear | tail | caudal fin
AXIS = 9.85                       # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Nearly round in front.
BODY_SHAPE = [(0.52, 0.050), (0.89, 0.23), (1.00, 0.51), (0.87, 0.79), (0.50, 0.96)]
TAIL_SHAPE = [(0.72, 0.12), (0.72, 0.12), (1.00, 0.50), (0.72, 0.88), (0.72, 0.88)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = np.array([0.0, 0.0, 0.45, 1.0, 1.0, 0.45, 0.0]) * U      # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: oblique, falling to its corner below the front of the eye."""
    return 12.3 - d * 3.7 / MOUTH_CORNER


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
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [1.7 * U, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.0008, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.46, 0.035), (0.82, 0.25), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    eye = section([13.0, 13.0, 13.0, 13.0, 12.4, 11.2, 10.6], [(0.48, 0.035), (0.85, 0.22), (1.0, 0.54), (0.90, 0.80), (0.50, 0.97)])
    cheek = section([21.0, 21.0, 21.0, 21.0, 19.8, 17.0, 15.6], [(0.51, 0.045), (0.88, 0.21), (1.02, 0.54), (0.93, 0.81), (0.52, 0.97)])
    gill = section([27.5, 27.5, 28.0, 30.5, 29.8, 25.5, 22.5], [(0.52, 0.050), (0.90, 0.22), (1.04, 0.53), (0.94, 0.80), (0.52, 0.965)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.25 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([3.4, 4.2, 4.2, 5.4, 4.2, 4.2, 3.4]) * U
    return [
        snout(0.2, [(0.55, 0.10), (0.92, 0.50)]),
        snout(2.5, [(0.52, 0.06), (0.88, 0.40)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([38.0, 38.0, 38.0, 38.0, 37.5, 36.5, 36.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 8, 9, 10
EYE = dict(d=11.2, h=13.6, x=6.15, radius=2.55 * U)
EYE_LOOK = (0.92, 0.30, -0.22)   # a little upwards and forwards
SOCKET = 1.26                    # the raised rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (366, 2), "eye": (460, 2), "jaw": (460, 44), "mouth": (500, 44), "gills": (500, 54),
          "first": (140, 134), "second": (2, 134), "anal": (2, 196), "pectoral": (366, 96), "pelvic": (366, 182)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def rise(bases, heights, leans, down=False):
    """Rays from the outline of the body at `bases`, each so much higher and further back at its tip."""
    edge, sign = (bot, -1) if down else (top, 1)
    return [((float(d * U), float(y(edge(d)))), (float((d + lean) * U), float(y(edge(d) + sign * height)))) for d, height, lean in zip(bases, heights, leans)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    where = np.linspace(0, 1, 8)
    first = rise(np.linspace(35.0, 46.6, 8), np.interp(where, [0, 0.15, 0.4, 0.7, 1], [5.4, 6.9, 7.4, 6.2, 2.6]), np.interp(where, [0, 0.5, 1], [1.4, 3.2, 3.2]))
    where = np.linspace(0, 1, 13)
    second = rise(np.linspace(51.0, 73.6, 13), np.interp(where, [0, 0.1, 0.3, 0.6, 0.85, 1], [6.0, 7.8, 9.0, 8.8, 7.2, 4.4]), np.interp(where, [0, 0.3, 1], [1.8, 3.6, 6.6]))
    anal = rise(np.linspace(52.0, 72.8, 13), np.interp(where, [0, 0.1, 0.3, 0.6, 0.85, 1], [4.4, 6.2, 7.8, 8.2, 7.2, 4.8]), np.interp(where, [0, 0.3, 1], [2.0, 3.8, 6.6]), down=True)

    # Tail fin: a large round fan.
    spread = np.linspace(-1, 1, 15)
    far = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.82, 1], [100.0, 99.5, 97.2, 93.2, 88.4])
    wide = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.82, 1], [0, 3.6, 7.1, 9.1, 9.6])
    caudal = [((83.2 * U, y(AXIS + 4.6 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the upper edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 15):
        length = np.interp(t, [-1, -0.7, -0.35, 0.1, 0.5, 0.8, 1], [9.5, 12.2, 14.8, 16.2, 15.4, 13.4, 11.0]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-38, -4, 32]))
        base = np.array([0.5 * abs(t), 2.9 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t, length in zip(np.linspace(1, -1, 6), [7.6, 10.0, 12.0, 12.4, 10.6, 7.6]):
        angle = np.radians(17 * t)
        base = np.array([0.0, 1.0 * t]) * U
        pelvic.append((tuple(base), tuple(base + length * U * np.array([np.cos(angle), np.sin(angle)]))))
    more = dict(pad=0.5 * U, embed=1.8 * U)
    return {
        "first": Fin(first, [0, 3, 7], **more),
        "second": Fin(second, [0, 4, 12], **more),
        "anal": Fin(anal, [0, 4, 12], **more),
        "caudal": Fin(caudal, [0, 3, 7, 11, 14], pad=0.5 * U, embed=2.4 * U),
        "pectoral": Fin(pectoral, [0, 4, 10, 14], pad=0.5 * U, embed=1.8 * U),
        "pelvic": Fin(pelvic, [0, 5], pad=0.5 * U, embed=1.6 * U),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.9 * U, y(8.8), z(31.6)])
PECTORAL_ALONG = unit([0.50, -0.20, 0.82])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.22, 0.92, 0.32]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.9 * U, y(0.9), z(29.0)])
PELVIC_ALONG = unit([0.34, -0.48, 0.80])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, 0.62, 0.05]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(10)), 0))
    body = model.bone("body", "root", (0, float(y(10)), float(z(38))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(y(top(35))), float(z(35))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(51))), float(z(51))))
    model.bone("anal_fin", "rear", (0, float(y(bot(52))), float(z(52))))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", PECTORAL_ORIGIN * (sign, 1, 1))
        model.bone(f"pelvic_{side}", "body", PELVIC_ORIGIN * (sign, 1, 1))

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
            mesh.add([p + (0, 0.0012, 0) for p in points], patch("mouth"), inside=(0, y(15.5), z(3)), island="mouth")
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
        return rounded([(0, lip[1] - 0.0018, z(d)), (lip[0], lip[1] - 0.0008, z(d)), *below], d)
    chin = Loft([jaw_ring(0.0, 1.0), jaw_ring(MOUTH_CORNER + 0.2, 1.012) - (0, 0.0012, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(9.6), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        corners = [0, 1, 2, 4]
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("first", "dorsal_fin_1"), ("second", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.6, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0135)
    return model, parts


def add_eyes(body):
    """Eyes: a low eight-sided dome that rises from the rim of the socket. They look a little upwards. Returns a flat square that stands for the right eye from afar."""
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
SKIN = [(98, 90, 64), (110, 101, 72), (146, 137, 102), (182, 180, 150), (196, 208, 196), (208, 224, 222), (232, 234, 222), (244, 236, 214), (236, 226, 204)]
MIDLINE = ([20.0, 33.0, 48.0, 69.0, 88.0], [11.8, 11.6, 11.2, 10.2, 9.85])     # the middle row of scales
FIRST_SCALE, COLUMN = 24.0, 6                   # scales are counted from here; their length in texels
ROW = ([25, 48, 70, 84], [1.75, 1.70, 1.45, 1.35])    # distance of the rows of scales
RED, PURPLE, BLUE = (156, 52, 38), (112, 42, 66), (50, 58, 122)
BLOTCHES = [(35.5, 1.7, 1.5, 0.45), (43.5, 2.2, 1.6, 0.55), (51.8, 2.4, 1.7, 0.65), (59.6, 2.4, 1.7, 0.75), (67.0, 2.3, 1.7, 0.85),
            (73.8, 2.0, 1.7, 0.90), (80.6, 1.9, 2.1, 1.0)]     # on the middle of the flank: place, half length, half height, strength


def spots():
    """The red-brown spots: four staggered rows of uneven spots, closer together on the slim tail stalk. Place, height over the
    middle row, radius, and share of purple."""
    found = []
    for row, height in enumerate((4.3, 1.5, -1.3, -4.0)):
        for i, at in enumerate(np.arange(33.0 + 1.7 * (row % 2), 86.8, 3.35)):
            a, b, c, e = (cell_random(i, row, seed) for seed in (201, 202, 203, 204))
            if e < (0.10, 0.06, 0.06, 0.34)[row]:
                continue
            squeeze = np.interp(at, [33, 50, 69, 82, 86], [1.0, 1.0, 0.86, 0.84, 1.0])
            found.append((at + 1.7 * (a - 0.5), height * squeeze + 1.5 * (b - 0.5), 0.62 + 0.56 * c - 0.14 * (row == 3), 0.8 * cell_random(i, row, 205)))
    return found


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


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, (h - BELLY) / U
    xs = np.mgrid[0:HEIGHT, 0:WIDTH][1]
    row = rows(d, ring, t)
    rim, u, v, j, i = scales(xs, row)
    chance = cell_random(i, j + 40, 5)
    above = -row * np.interp(d, *ROW)           # height over the middle row, measured round the body
    trunk = paint_trunk(d, h, t, above, rim, v, j, i, chance)

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    form = np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.88, 1.0], [0.90, 0.96, 1.0, 1.02, 1.0, 0.98, 0.94, 0.96])
    stands = ((d > 35) & (d < 47)) | ((d > 51) & (d < 74))
    form *= 1 - 0.22 * (t < 0.022) * stands - 0.14 * (t > 0.975) * (d > 52) * (d < 73)
    form *= 1 - 0.28 * step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.4)      # shadow behind the gill cover
    head = paint_head(h, d, k, ring, t)
    return np.where((ring <= GILL_RING)[..., None], head, trunk * form[..., None])


def paint_trunk(d, h, t, above, rim, v, j, i, chance):
    """Olive brown above and cream below; the flank between is bluish and carries the pattern."""
    colour = ramp(t + 0.03 * (noise(d * 0.35, t * 9, 1) - 0.5), GIRTH, SKIN)
    # scales: a darker rim behind, faint on the belly
    on = np.interp(t, [0, 0.55, 0.8, 1], [1.0, 0.7, 0.3, 0.1])
    colour = colour * (1 - on * np.where(rim <= 1.0, 0.13, 0.0) + 0.08 * on * (chance - 0.5))[..., None]
    # rows of fine dark dots on the back
    dot = (rim > 1.4) & (rim < 3.6) & (v < 0.30) & (t > 0.05) & (t < 0.27) & (chance > 0.45)
    colour = mix(colour, (76, 48, 42), 0.50 * dot)

    reach = np.interp(d, [30, 48, 69, 82], [5.6, 5.6, 4.9, 4.9])
    band = step(reach + 0.7, reach - 1.6, np.abs(above)) * step(86.0, 82.5, d)
    colour = mix(colour, (164, 208, 224), 0.50 * band * step(30, 36, d))
    # light blue flecks: the middle of some scales, whole patches of them together
    patch = noise(d * 0.34 + 3, above * 0.45 + 7, 61)
    fleck = (rim > 1.0) & (v < 0.42) & (chance + 0.9 * (patch - 0.5) > 0.42)
    colour = mix(colour, (216, 246, 252), 0.85 * band * fleck)
    colour = mix(colour, (184, 182, 130), 0.85 * step(82.0, 85.5, d))
    ragged = 0.8 * (noise(d * 0.75, above * 0.75, 17) - 0.5) + 0.25 * (chance - 0.5)
    for at, half, tall, strength in BLOTCHES:
        colour = mix(colour, BLUE, 0.88 * strength * step(1.18, 0.80, np.hypot((d - at) / half, above / tall) + ragged))
    for at, height, radius, purple in spots():
        away = np.hypot((d - at) * 0.96, above - height) / radius + 0.55 * (noise(d * 1.1, above * 1.1, 19) - 0.5)
        colour = mix(colour, np.array(RED) * (1 - purple) + np.array(PURPLE) * purple, 0.92 * step(1.16, 0.84, away))
    # the mark at the root of the pectoral fin: a dark bar in brilliant blue
    mark = np.hypot((d - 32.0) / 1.7, (h - 10.0) / 3.0)
    colour = mix(colour, (112, 208, 240), 0.90 * step(1.15, 0.85, mark))
    return mix(colour, (40, 44, 84), 0.92 * step(1.15, 0.85, np.hypot((d - 32.2) / 0.75, (h - 10.2) / 2.1)))


def relief(h, d, k):
    """Where the bones of the head show: distance from the hind edge of the cheek, whether a place lies behind it, and whether on the side."""
    heights, lengths = [2.6, 4.4, 7.0, 10.5, 14.0], [15.0, 18.8, 20.9, 21.6, 20.8]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 14.6)
    return crease, behind, step(5.2, 4.6, k)


def lips(h, d):
    """The upper lip, the fold above it, and the line of the mouth."""
    cleft, thick = mouth(d), np.interp(d, [0, MOUTH_CORNER], [1.25, 0.95])
    lip = (d < 7.5) & (h > cleft - 0.5) & (h < cleft + thick)
    fold = (d < 7.8) & (h >= cleft + thick) & (h < cleft + thick + 0.32)
    return lip, fold, (d < 7.2) & (h > cleft - 0.5) & (h < cleft + 0.26)


# Stripes on cheek and gill cover, from the eye obliquely down and back: their line, half width, strength.
STRIPES = [([(14.8, 14.9), (17.0, 14.7), (20.2, 13.7), (24.0, 12.2), (27.4, 11.5)], 0.52, 0.72),
           ([(13.2, 10.9), (16.0, 9.9), (19.4, 8.6), (23.4, 7.6), (27.2, 7.0)], 0.68, 0.86),
           ([(9.4, 9.4), (12.0, 8.0), (15.0, 6.5), (18.6, 5.0), (22.6, 4.1)], 0.52, 0.76)]


def paint_head(h, d, k, ring, t):
    """Olive crown, pale grey-blue snout and lips, creamy yellow cheek with three oblique stripes, pale throat."""
    crease, behind, sides = relief(h, d, k)
    colour = ramp(k + 0.25 * (noise(d * 0.5, t * 12, 2) - 0.5), [0, 1, 2, 3, 4, 5, 6],
                  [(98, 90, 64), (108, 99, 70), (156, 145, 110), (206, 198, 166), (228, 220, 190), (240, 232, 210), (234, 226, 206)])
    colour = mix(colour, ramp(k, [0, 1, 2, 3], [(112, 108, 96), (126, 122, 110), (176, 178, 176), (208, 212, 216)]), 0.70 * step(9.5, 3.0, d))
    # creamy yellow and light patches between the stripes
    gold = step(0.42, 0.62, noise(d * 0.42 + 8, h * 0.46 + 2, 9)) * step(11, 16, d) * step(14.5, 12.0, h) * sides
    colour = mix(colour, (252, 226, 138), 0.55 * gold)
    colour = mix(colour, (252, 214, 112), 0.55 * step(1.1, 0.4, np.hypot((d - 24.0) / 4.0, (h - 5.2) / 2.0)) * sides)
    # form of cheek and gill cover
    colour *= (1 - 0.24 * sides * ~behind * (d > 13) * (h < 14.2) * step(1.3, 0.1, crease))[..., None]
    colour = mix(colour, (255, 244, 208), 0.38 * behind * sides * step(0.15, 0.4, crease) * step(1.4, 0.6, crease) * (h > 3.4))
    for number, (points, half, strength) in enumerate(STRIPES):
        streak, along = paintkit.polyline_distance(d, h, points)
        gap = step(0.10, 0.22, np.abs((along * 2.6 + 0.2 * number) % 1 - 0.5) * -1 + 0.62)      # they break up into dashes
        half = half * (0.50 + 1.0 * noise(d * 0.7, h * 0.9 + 3.0 * number, 12))
        colour = mix(colour, (142, 60, 46), strength * (0.45 + 0.55 * gap) * step(half + 0.28, half - 0.28, streak) * sides)
    # small dark dots on snout, crown and nape
    for at, height in ((5.4, 13.6), (7.0, 12.0), (6.6, 15.0), (15.0, 16.4), (17.6, 17.0), (19.6, 16.0), (22.2, 17.4), (24.4, 15.8), (26.4, 17.6)):
        colour = mix(colour, (104, 48, 40), 0.75 * step(1.2, 0.8, np.hypot(d - at, h - height) / 0.48) * (k > 1))
    speck = (cell_random(np.floor(d * 1.3), np.floor(t * 30), 33) > 0.84) & (d > 11) & (k < 1.6)
    colour = mix(colour, (70, 50, 42), 0.34 * speck)
    colour = mix(colour, (252, 228, 150), 0.50 * (ring > GILL_RING - 0.12) * (k > 2) * (k < 5.2))
    colour = mix(colour, (132, 84, 60), 0.45 * (np.abs(ring - GILL_RING + 0.16) < 0.035) * (k > 2) * (k < 5.2))
    lip, fold, line = lips(h, d)
    colour = mix(colour, (204, 208, 218), 0.75 * lip)
    colour = mix(colour, (112, 106, 100), 0.55 * fold)
    colour = mix(colour, (78, 62, 62), 0.85 * line)
    return mix(colour, (62, 50, 44), 0.80 * (np.hypot((d - 4.2) / 0.42, (h - 14.0) / 0.42) < 1))      # nostril


def paint_jaw(attrs):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(188, 190, 196), (184, 187, 192), (208, 208, 202), (236, 230, 212), (234, 226, 206)])
    colour = mix(colour, (128, 122, 122), 0.40 * (np.abs(k - 1.75) < 0.13) * (d > 1.6))
    return mix(colour, (84, 66, 66), 0.65 * (k < 1.12)) * (1 - 0.26 * step(1.8, 0.4, d))[..., None]


def paint_eye(attrs):
    """A golden iris with a bright ring around the round pupil and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    dark = (88, 62, 38)
    colour = ramp(b, [-0.9, -0.3, 0.3, 0.9], [(244, 218, 152), (230, 200, 130), (200, 168, 104), (152, 128, 82)])
    spokes = cell_random(np.floor((np.arctan2(b, a) / np.pi + 1) * 9), 0, 91)
    colour = mix(colour, dark, 0.22 * (spokes > 0.6) * (radius > 0.62) * (radius < 0.90))
    colour = np.where((radius < 0.60)[..., None], (255, 232, 158), colour)
    colour = np.where((radius < 0.47)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.97)[..., None], ramp(b, [-1.2, -0.3, 0.4, 1.2], [(222, 212, 180), (190, 178, 142), (146, 134, 100), (118, 108, 78)]), colour)
    colour = mix(colour, dark, 0.78 * (radius > 0.88) * (radius <= 1.02))
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.10)[..., None], (248, 250, 246), colour)


THIN = 0.15 * U   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=9.0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.4 / DENSITY, 2.8 / DENSITY, m.gap))


def cut(m, dip=0.04):
    """Outline of a fin: the membrane hollows a little between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.0) & (m.along > -0.5)


# Clear fins cannot be drawn see-through, so they get a pale olive between the colour of the flank and the water.
CLEAR = [(188, 188, 160), (196, 192, 152), (200, 184, 116), (210, 180, 84)]
RAY = (138, 116, 70)
YELLOW = (244, 206, 84)
SPOT = (156, 66, 50)


def dots(m, count, first, last, size, seed, shift=0.5):
    """Rows of round spots that sit on the membrane between the rays, `count` of them from the base to the tip."""
    place = m.along * count + shift * (m.cell % 2)
    number = np.floor(place)
    chance = cell_random(m.cell, number, seed)
    centre = (number + 0.5 - shift * (m.cell % 2)) / count
    side, up = 0.5 + 0.4 * (cell_random(m.cell, number, seed + 20) - 0.5), 0.5 + 0.34 * (cell_random(m.cell, number, seed + 40) - 0.5)
    long = np.hypot((m.across - side) * m.gap, ((place - number) - up) / count * m.reach) / U
    return step(1.25, 0.75, long / (size * (0.70 + 0.45 * chance))) * (centre > first) * (centre < last) * (chance > 0.16) * m.inside


def paint_first(m):
    colour = rays_of(m, ramp(m.along, [0, 0.4, 0.8, 1], CLEAR), RAY, 0.55)
    colour = mix(colour, SPOT, 0.90 * dots(m, 3.4, 0.05, 0.72, 0.62, 71))
    return mix(colour, YELLOW, 0.85 * (m.along > 0.86)), cut(m, 0.08)


def paint_second(m):
    colour = rays_of(m, ramp(m.along, [0, 0.4, 0.8, 1], CLEAR), RAY, 0.52, branch=0.7)
    colour = mix(colour, SPOT, 0.90 * dots(m, 4.4, 0.04, 0.76, 0.66, 72))
    return mix(colour, YELLOW, 0.85 * (m.along > 0.88)), cut(m)


def paint_anal(m):
    """Red spots along its base, a light blue band below them, and a yellowish margin."""
    colour = ramp(m.along, [0, 0.3, 0.42, 0.6, 1], [(214, 222, 214), (186, 222, 234), (172, 214, 232), (184, 180, 146), (196, 172, 98)])
    colour = rays_of(m, colour, (132, 122, 92), 0.48)
    colour = mix(colour, SPOT, 0.90 * dots(m, 4.4, 0.02, 0.38, 0.62, 73, 0.0))
    return mix(colour, (240, 214, 116), 0.80 * (m.along > 0.89)), cut(m, 0.06)


def paint_caudal(m):
    colour = ramp(m.along, [0, 0.25, 0.6, 1], [(190, 204, 190), (204, 200, 148), (222, 198, 112), (230, 194, 92)])
    colour = rays_of(m, colour, (146, 114, 56), 0.50, branch=0.55)
    colour = mix(colour, SPOT, 0.88 * dots(m, 5.6, 0.05, 0.62, 0.62, 74))
    return mix(colour, (246, 202, 92), 0.70 * (m.along > 0.94)), cut(m, 0.03)


def paint_pectoral(m):
    colour = ramp(m.along, [0, 0.12, 0.4, 0.8, 1], [(178, 166, 118), (186, 172, 114), (190, 176, 114), (184, 174, 122), (188, 180, 138)])
    return rays_of(m, colour, (134, 114, 66), 0.52, branch=0.6), cut(m, 0.05)


def paint_pelvic(m):
    colour = ramp(m.along, [0, 0.4, 1], [(226, 218, 190), (208, 212, 200), (192, 208, 212)])
    return rays_of(m, colour, (150, 146, 126), 0.50), cut(m, 0.10)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (206, 160, 144)), ("gills", (92, 58, 48))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    painters = {"first": paint_first, "second": paint_second, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        lengths = np.linalg.norm(parts[name].rays[:, 1] - parts[name].rays[:, 0], axis=1)
        fin.reach = np.interp(fin.cell + fin.across, np.arange(len(lengths)), lengths)      # length of the fin at each place
        fin_colour, fin_alpha = painter(fin)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_fins(clip):
    """Dorsal and anal fins laid on, the paired fins pressed to the body."""
    for side, sign in (("right", 1), ("left", -1)):
        clip.hold(f"pectoral_{side}", "rotation", (0, sign * 27, -sign * 6))
        clip.hold(f"pelvic_{side}", "rotation", (24, sign * 14, 0))
    clip.hold("dorsal_fin_1", "rotation", (-22, 0, 0)).hold("dorsal_fin_2", "rotation", (-10, 0, 0)).hold("anal_fin", "rotation", (10, 0, 0))


def animations():
    clips = {}

    # Hovering just above the ground: the pectoral fins scull in turn, and it sinks and rises by a hair.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", -0.8, 0), ("rear", 1.8, 50), ("tail", 2.6, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 13 * animkit.sine(phase, 2, l)), s * 7 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign: (0, s * 3 * animkit.sine(phase, 1, 60), 0))
    idle.track("root", "position", lambda phase: (0, 0.012 * animkit.sine(phase, 1), 0))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-3 + 3 * animkit.sine(phase, 1, 90), 0, 0))
    clips["idle"] = idle

    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -2.4, 0), ("rear", 6.0, 50), ("tail", 8.5, 100), ("caudal_fin", 12.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 9 * animkit.sine(phase, 1)), s * 5 * animkit.sine(phase, 1, 80)))
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 6, 0))
    swim.hold("dorsal_fin_1", "rotation", (-9, 0, 0)).hold("dorsal_fin_2", "rotation", (-3, 0, 0))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, all fins laid on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.2, 0), ("rear", 10.0, 50), ("tail", 12.0, 100), ("caudal_fin", 17.0, 150)])
    fold_fins(dart)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    rest = float(8.6 * U - y(10))
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, rest + 4.5 * U * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -18), ("tail", -14), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    fold_fins(flop)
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
        for name, bone in fish.bones.items():
            if bone.mesh.faces:
                every = np.concatenate([face.points for face in bone.mesh.faces])
                print(name, len(bone.mesh.faces), "low, high in percent:", np.round(every.min(axis=0) / U, 2), np.round(every.max(axis=0) / U, 2))
    check_layout(fish)
