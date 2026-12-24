"""European bullhead (Cottus gobio): model, texture and animations.

    python tools/species/european_bullhead.py            writes the three asset files
    python tools/species/european_bullhead.py --layout   writes a texture that shows the layout instead

A fish of 10 cm total length at real size: 16 units to the block, so 1.6 units from the snout to the edge
of the tail. Lengths `d` behind the tip of the snout and heights `h` above the ground are given in percent of the
total length, as measured from photographs of living fish: head 26 % to the point of the gill cover, greatest depth
18 %, width of the head 23 %, tail stalk 6.5 %, first dorsal fin from 30 to 46 %, second from 48 to 79 %, anal fin from
52 to 76 %, tail fin 19 %.

It lies on its broad belly. The pectoral fins are spread on the ground to both sides, and the narrow pelvic fins lie
beneath them. The skin has no scales, but marbled patches, four dark saddles and pale ones between them.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "european_bullhead"
WIDTH, HEIGHT = 512, 256
LENGTH = 1.6
U = LENGTH / 100            # one percent of the length
DENSITY = 4 / U             # texels per unit: four to the percent
EYE_DENSITY = 5.2 / U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width. The hind body rises off the ground.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 9.9, 5.6, 5.00),
    (1.6, 12.5, 4.0, 7.00),
    (4.2, 14.6, 2.4, 8.80),
    (8.8, 16.7, 0.9, 10.50),
    (13.0, 17.4, 0.3, 10.90),
    (18.0, 17.8, 0.1, 11.00),
    (25.0, 18.0, 0.1, 10.10),
    (33.0, 17.7, 0.1, 8.80),
    (47.0, 16.0, 1.4, 6.40),
    (59.0, 14.2, 3.4, 4.50),
    (71.0, 12.5, 4.9, 2.90),
    (80.5, 11.6, 5.1, 1.75),
    (87.0, 11.6, 5.1, 1.50),
])
MOUTH_CORNER = 8.8
JOINTS = (47.0, 71.0, 80.5)       # body | rear | tail | caudal fin
AXIS = 8.35                       # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Widest low down and flat below.
BODY_SHAPE = [(0.52, 0.045), (0.88, 0.235), (1.00, 0.55), (0.88, 0.83), (0.54, 0.985)]
REAR_SHAPE = [(0.53, 0.050), (0.89, 0.23), (1.00, 0.51), (0.86, 0.79), (0.50, 0.96)]
TAIL_SHAPE = [(0.72, 0.12), (0.72, 0.12), (1.00, 0.50), (0.72, 0.88), (0.72, 0.88)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = np.array([0.0, 0.0, 0.45, 1.1, 1.1, 0.4, 0.0]) * U      # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet, slanting down steeply to its corner below the eye."""
    return 8.3 - d * 4.2 / MOUTH_CORNER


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
    corner = section(MOUTH_CORNER, [(0.42, 0.025), (0.76, 0.25), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    # The crown is narrow between the eyes, which stand up beside it; the cheeks are broad and low.
    eye = section([12.8, 12.8, 12.8, 12.8, 12.4, 11.4, 11.0], [(0.42, 0.030), (0.78, 0.23), (1.0, 0.65), (0.90, 0.86), (0.55, 0.985)])
    cheek = section([18.0, 18.0, 18.0, 18.2, 17.2, 15.2, 14.2], [(0.47, 0.040), (0.84, 0.21), (1.03, 0.60), (0.94, 0.84), (0.56, 0.985)])
    gill = section([23.6, 23.6, 24.0, 26.6, 25.0, 20.6, 18.6], [(0.51, 0.045), (0.88, 0.22), (1.05, 0.52), (1.00, 0.80), (0.56, 0.985)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.25 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([3.6, 4.4, 4.4, 5.4, 4.4, 4.4, 3.6]) * U
    return [
        snout(0.0, [(0.55, 0.10), (0.92, 0.50)]),
        snout(1.6, [(0.53, 0.07), (0.88, 0.42)]),
        snout(4.2, [(0.47, 0.045), (0.82, 0.33)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([34.0, 34.0, 34.0, 34.5, 34.0, 32.5, 31.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(59.0, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 9, 11, 12
EYE = dict(d=9.0, h=15.7, x=4.55, radius=2.45 * U)
EYE_LOOK = (0.80, 0.56, -0.22)   # upwards and a little forwards
SOCKET = 1.30                    # the raised rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2
SPINE = [(17.3, 8.3), (17.5, 6.9), (20.3, 9.1)]     # the spine of the cheek: its foot and, behind and above, its point

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (366, 2), "eye": (470, 2), "jaw": (466, 12), "mouth": (470, 120), "gills": (470, 130), "spine": (470, 140),
          "first": (190, 148), "second": (2, 148), "anal": (2, 214), "pectoral": (366, 74), "pelvic": (150, 214)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the spine


def rise(bases, heights, leans, down=False):
    """Rays from the outline of the body at `bases`, each so much higher and further back at its tip."""
    edge, sign = (bot, -1) if down else (top, 1)
    return [((float(d * U), float(y(edge(d)))), (float((d + lean) * U), float(y(edge(d) + sign * height)))) for d, height, lean in zip(bases, heights, leans)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    first = rise(np.linspace(30.5, 46.6, 7), [4.2, 5.8, 6.3, 6.3, 5.8, 4.7, 3.0], [0.8, 1.6, 2.2, 2.6, 2.9, 2.9, 2.4])
    where = np.linspace(0, 1, 17)
    second = rise(np.linspace(47.4, 78.4, 17), np.interp(where, [0, 0.08, 0.25, 0.6, 0.9, 1], [5.2, 7.6, 8.7, 8.0, 6.2, 4.6]), np.interp(where, [0, 0.3, 1], [1.2, 3.4, 5.0]))
    where, bases = np.linspace(0, 1, 13), np.linspace(52.0, 75.6, 13)
    edge = np.interp(where, [0, 0.12, 0.3, 0.75, 1], [0.9, 0.3, 0.1, 0.1, 0.9])      # it nearly brushes the ground
    anal = rise(bases, bot(bases) - edge, np.interp(where, [0, 0.3, 1], [2.4, 4.0, 5.0]), down=True)

    # Tail fin: a fan with a rounded edge.
    spread = np.linspace(-1, 1, 13)
    far = np.interp(np.abs(spread), [0, 0.35, 0.65, 0.85, 1], [100.0, 99.5, 97.8, 95.0, 90.6])
    wide = np.interp(np.abs(spread), [0, 0.35, 0.65, 0.85, 1], [0, 3.1, 5.8, 7.2, 7.5])
    caudal = [((83.0 * U, y(AXIS + 2.8 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # The paired fins lie in planes of their own: p runs along the fin, q across it, the upper edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.35, 0.1, 0.5, 0.8, 1], [8.5, 12.0, 15.6, 18.6, 18.8, 17.0, 14.0]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-72, -10, 36]))
        base = np.array([0.8 * abs(t), 4.6 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = [((0.0, q * U), (p * U, r * U)) for q, p, r in ((1.0, 11.2, 1.5), (0.35, 13.2, 0.75), (-0.35, 12.8, -0.35), (-1.0, 9.6, -1.2))]
    more = dict(pad=0.5 * U, embed=1.6 * U)
    return {
        "first": Fin(first, [0, 1, 3, 5, 6], **more),
        "second": Fin(second, [0, 2, 8, 14, 16], **more),
        "anal": Fin(anal, [0, 3, 9, 12], **more),
        "caudal": Fin(caudal, [0, 2, 4, 8, 10, 12], pad=0.5 * U, embed=2.0 * U),
        "pectoral": Fin(pectoral, [0, 3, 6, 10, 13], pad=0.5 * U, embed=2.0 * U),
        "pelvic": Fin(pelvic, [0, 3], pad=0.4 * U, embed=1.0 * U),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The pectorals are spread to both
# sides, their lower rays forward; what would reach below the ground is laid flat on it.
PECTORAL_ORIGIN = np.array([9.3 * U, y(6.6), z(27.4)])
PECTORAL_ALONG = unit([0.74, -0.10, 0.66])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.50, 0.66, 0.42]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([4.6 * U, y(0.9), z(27.5)])
PELVIC_ALONG = unit([0.42, -0.03, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.80, 0.34, -0.40]), PELVIC_ALONG))
GROUND = 0.12       # percent


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(9)), 0))
    body = model.bone("body", "root", (0, float(y(9)), float(z(33))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(y(top(30.5))), float(z(30.5))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(48))), float(z(48))))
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
    chin = Loft([jaw_ring(0.2, 0.97), jaw_ring(1.7, 1.0), jaw_ring(MOUTH_CORNER + 0.2, 1.012) - (0, 0.002, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(6.0), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        corners = [0, 1, 2, 4]
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body)
    add_spine(body)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("first", "dorsal_fin_1"), ("second", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            mesh = model.mesh(f"{name}_{side}")
            parts[name].add_to(mesh, origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0), mirror=side == "left", mirrored=side == "left")
            for face in mesh.faces:
                face.points = [(a, max(b, float(y(GROUND))), c) for a, b, c in face.points]

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0155)
    return model, parts


def add_spine(body):
    """The one spine of the cheek, hooked upwards: a small thorn that stands off the edge of the preopercle."""
    x, v = LAYOUT["spine"]
    for side in (1, -1):
        out = [half_width(18) * share for share in (0.99, 1.00, 1.11)]
        points = [(side * w, y(h), z(d)) for w, (d, h) in zip(out, SPINE)]
        body.add(points, [(x + 1.5, v + 1.5), (x + PATCH - 1.5, v + 1.5), (x + PATCH - 1.5, v + PATCH - 1.5)], outward=(side, 0.3, 0), island="spine")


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
PALE = [(140, 110, 72), (152, 120, 78), (188, 152, 100), (220, 182, 122), (234, 198, 138), (242, 212, 162), (244, 224, 188), (240, 228, 206), (234, 224, 206)]
DARK = [(54, 41, 30), (58, 44, 32), (72, 55, 40), (88, 67, 47), (96, 73, 52), (114, 89, 65), (156, 130, 102), (204, 184, 156), (222, 206, 182)]
SADDLE = [(38, 29, 23), (40, 31, 25), (50, 39, 31), (62, 48, 37), (70, 54, 41), (86, 67, 51), (124, 102, 80), (176, 156, 130), (200, 184, 160)]
SADDLES = [(37.5, 4.0), (52.5, 3.6), (66.5, 3.2), (78.5, 2.0)]      # dark saddles: place, half width


def around(ring, t):
    """Distance from the middle of the back, measured round the body in percent of the length."""
    girth = [np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / U for points in rings()]
    return t * np.interp(ring, np.arange(len(girth)), girth)


def marbling(d, a, seed):
    """Irregular patches with ragged edges, 0..1."""
    return 0.52 * noise(d * 0.42, a * 0.50, seed) + 0.30 * noise(d * 0.95, a * 1.05, seed + 1) + 0.18 * noise(d * 2.0, a * 2.0, seed + 2)


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, h / U
    a = around(ring, t)
    trunk = paint_trunk(d, t, a)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    form = np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.88, 1.0], [0.92, 0.97, 1.0, 1.02, 1.0, 0.97, 0.94, 0.96])
    stands = ((d > 30) & (d < 47)) | ((d > 47.5) & (d < 79))
    form *= 1 - 0.22 * (t < 0.022) * stands - 0.14 * (t > 0.975) * (d > 52) * (d < 76)
    form *= 1 - 0.34 * step(GILL_RING + 1.18, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.4)      # shadow behind the gill cover
    trunk = trunk * form[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t, a), trunk)


def paint_trunk(d, t, a):
    """Marbled in brown on tan, four dark saddles that run down the flank, tan patches between them, pale belly."""
    pale, dark = ramp(t, GIRTH, PALE), ramp(t, GIRTH, DARK)
    colour = mix(pale, dark, np.interp(t, [0, 0.35, 0.6, 0.8], [0.30, 0.20, 0.10, 0.0]))
    marble = marbling(d, a, 41)
    ragged = marble - 0.5
    cloud = step(0.49, 0.57, marble)
    colour = mix(colour, dark, cloud * np.interp(t, [0, 0.55, 0.74, 0.86], [0.78, 0.86, 0.45, 0.0]))
    # the saddles lean back a little and break up into the marbling on the lower flank
    saddle = np.zeros(d.shape)
    for at, half in SADDLES:
        reach = np.hypot((d - at - 0.14 * a) / half, t / 0.66)
        saddle = np.maximum(saddle, step(1.12, 0.88, reach + 1.9 * ragged * np.interp(t, [0, 0.3], [0.85, 1.0])))
    colour = mix(colour, ramp(t, GIRTH, SADDLE), 0.90 * saddle)
    # warm tan patches on the back between the saddles
    for (at, half), (then, other) in zip(SADDLES, SADDLES[1:]):
        middle = (at + half + then - other) / 2
        patch = step(1.15, 0.80, np.hypot((d - middle - 0.14 * a) / 2.9, t / 0.30) + 1.5 * ragged)
        colour = mix(colour, ramp(t, [0, 0.2, 0.4], [(172, 130, 82), (204, 160, 104), (238, 196, 134)]), 0.75 * patch * (1 - saddle))
    # pale flecks break the dark, as gold dust would
    fleck = (noise(d * 1.5 + 3, a * 1.7, 61) > 0.72) & (t < 0.66)
    colour = mix(colour, pale, 0.42 * fleck)
    grain = cell_random(np.floor(d * 2), np.floor(a * 2), 77)
    colour = colour * (1 + 0.07 * (grain - 0.5))[..., None]
    # The lateral line, a row of fine pale pores along the middle of the flank.
    line = np.abs(t - np.interp(d, [27, 47, 82], [0.36, 0.41, 0.48])) < 0.012
    return mix(colour, pale, 0.40 * line * ((d * 1.0) % 1 < 0.5) * (d > 27) * (d < 82))


def relief(h, d, k):
    """Where the bones of the head show: distance from the hind edge of the cheek, whether a place lies behind it, and whether on the side."""
    heights, lengths = [1.2, 3.0, 5.6, 8.6, 11.6], [12.6, 15.8, 17.6, 18.0, 17.0]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 12.6)
    return crease, behind, step(5.2, 4.6, k)


def lips(h, d):
    """The thick upper lip, the fold above it, and the line of the mouth."""
    cleft, thick = mouth(d), np.interp(d, [0, MOUTH_CORNER], [1.7, 1.45])
    lip = (d < 9.4) & (h > cleft - 0.5) & (h < cleft + thick)
    fold = (d < 9.7) & (h >= cleft + thick) & (h < cleft + thick + 0.34)
    return lip, fold, (d < 9.0) & (h > cleft - 0.5) & (h < cleft + 0.27)


def paint_head(h, d, k, ring, t, a):
    """Brown and marbled like the trunk, with greyish lips and a pale throat."""
    crease, behind, sides = relief(h, d, k)
    pale = ramp(k, [0, 1, 2, 3, 4, 5, 6], [(132, 103, 68), (142, 111, 72), (186, 148, 98), (222, 184, 128), (232, 206, 164), (234, 220, 196), (232, 222, 204)])
    dark = ramp(k, [0, 1, 2, 3, 4, 5, 6], [(54, 41, 31), (58, 44, 33), (80, 60, 43), (106, 80, 57), (142, 112, 86), (204, 184, 156), (222, 206, 182)])
    marble = marbling(d * 1.15 + 3, a * 1.15, 31)
    colour = mix(pale, dark, 0.28)
    colour = mix(colour, dark, step(0.47, 0.57, marble) * np.interp(k, [0, 2.6, 3.8, 4.8], [0.80, 0.74, 0.40, 0.0]))
    fleck = (noise(d * 1.6, a * 1.7, 62) > 0.72) & (k < 3.6)
    colour = mix(colour, pale, 0.45 * fleck)
    colour = mix(colour, (126, 104, 84), 0.35 * step(6.0, 1.5, d) * step(4.2, 3.0, k))      # greyish snout
    colour = colour * (1 + 0.07 * (cell_random(np.floor(d * 2), np.floor(a * 2), 78) - 0.5))[..., None]
    # the pale nape in front of the first saddle
    colour = mix(colour, (176, 134, 86), 0.45 * step(1.1, 0.8, np.hypot((d - 21.5) / 2.6, t / 0.22) + 1.2 * (marble - 0.5)))
    # form of cheek and gill cover
    colour = colour * (1 - 0.32 * sides * ~behind * (d > 11) * (h < 12) * step(1.5, 0.1, crease))[..., None]
    colour = mix(colour, (246, 214, 160), 0.34 * behind * sides * step(0.15, 0.4, crease) * step(1.5, 0.6, crease) * (h > 2.5))
    colour = mix(colour, (244, 206, 150), 0.26 * step(1.1, 0.3, np.hypot((d - 13.6) / 3.0, (h - 7.0) / 2.4)) * sides)
    # dark streaks from the eye down to the mouth and back over the cheek
    for points, half in (([(8.4, 13.0), (7.6, 10.4), (7.4, 8.0)], 0.85), ([(11.6, 12.4), (14.6, 10.4), (16.6, 9.6)], 0.75)):
        streak, _ = paintkit.polyline_distance(d, h, points)
        colour = mix(colour, (76, 56, 41), 0.60 * step(half + 0.4, half - 0.4, streak + 0.8 * (noise(d, h, 12) - 0.5)) * sides)
    colour = mix(colour, (236, 206, 160), 0.45 * (ring > GILL_RING - 0.12) * (k > 2) * (k < 5.2))
    colour = mix(colour, (82, 60, 44), 0.55 * (np.abs(ring - GILL_RING + 0.16) < 0.035) * (k > 2) * (k < 5.2))
    lip, fold, line = lips(h, d)
    bars = step(0.50, 0.60, noise(d * 0.75 + 2, 0 * d, 14))
    colour = mix(colour, mix(np.broadcast_to((176, 154, 132), colour.shape), (112, 90, 72), 0.65 * bars), 0.85 * lip)
    colour = mix(colour, (70, 52, 40), 0.62 * fold)
    colour = mix(colour, (52, 37, 30), 0.88 * line)
    return mix(colour, (44, 33, 26), 0.80 * (np.hypot((d - 4.4) / 0.45, (h - 12.4) / 0.45) < 1))      # nostril


def paint_jaw(attrs):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(142, 119, 98), (138, 115, 94), (164, 139, 112), (216, 196, 166), (232, 220, 200)])
    colour = mix(colour, (92, 72, 57), 0.60 * step(0.50, 0.60, noise(d * 0.75 + 2, 0 * d, 14)) * (k < 2.0))
    colour = mix(colour, (104, 80, 60), 0.45 * (np.abs(k - 1.85) < 0.13) * (d > 1.6))
    return mix(colour, (58, 41, 33), 0.65 * (k < 1.12)) * (1 - 0.48 * step(1.6, 0.5, d))[..., None]


def paint_eye(attrs):
    """A dark brown iris with a thin golden ring around the round pupil and one highlight, in a dark socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.3, 0.3, 0.9], [(152, 104, 58), (124, 84, 48), (88, 60, 38), (64, 46, 32)])
    spokes = cell_random(np.floor((np.arctan2(b, a) / np.pi + 1) * 9), 0, 91)
    colour = mix(colour, (46, 33, 25), 0.30 * (spokes > 0.6) * (radius > 0.60) * (radius < 0.92))
    colour = np.where((radius < 0.60)[..., None], (226, 180, 92), colour)
    colour = np.where((radius < 0.49)[..., None], (12, 12, 15), colour)
    colour = np.where((radius > 0.97)[..., None], ramp(b, [-1.2, -0.3, 0.4, 1.2], [(178, 142, 98), (132, 102, 70), (94, 72, 50), (84, 64, 46)]), colour)
    colour = mix(colour, (46, 33, 25), 0.80 * (radius > 0.88) * (radius <= 1.02))
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.11)[..., None], (246, 248, 244), colour)


THIN = 0.15 * U   # half the thickness of a drawn ray, a little more than half a texel


def cut(m, dip=0.04):
    """Outline of a fin: the membrane hollows between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5)


# Clear fins cannot be drawn see-through, so they get a dusky tan between the colour of the flank and the water.
CLEAR = [(196, 162, 110), (208, 178, 126), (208, 184, 138), (198, 180, 144)]
RAY = (158, 122, 76)
DOT = (72, 51, 36)


def dotted(m, colour, rows, strength=0.80, reach=0.60, ray_colour=RAY):
    """Rays over a membrane, crossed by rows of dark dots: strong on the rays, faint between them."""
    colour = mix(colour, ray_colour, 0.60 * (m.ray < THIN))
    # each ray has its dots a little out of line with its neighbours', and now and then one is missing
    ray = np.clip(np.rint(m.position * (m.count - 1)), 0, m.count)
    place = m.along * rows + 0.42 * (cell_random(ray, 0, 51) - 0.5) + 0.12 * np.sin(m.position * 9)
    strong = 0.45 + 0.55 * step(0.10, 0.45, cell_random(ray, np.floor(place), 52))
    on = step(0.15, 0.50, np.sin(2 * np.pi * place)) * (m.along < 0.95) * strong
    return mix(colour, DOT, strength * on * np.where(m.ray < np.minimum(reach * U, 0.36 * m.gap), 1.0, 0.28))


def paint_first(m):
    """The first dorsal fin: low, with dark bars that slant across it and a pale edge."""
    colour = ramp(m.along, [0, 0.45, 0.85, 1], CLEAR)
    colour = mix(colour, RAY, 0.55 * (m.ray < THIN))
    bars = np.sin(2 * np.pi * (m.position * 3.2 + m.along * 0.75))
    colour = mix(colour, DOT, 0.80 * step(0.0, 0.4, bars) * (m.along < 0.82))
    colour = mix(colour, DOT, 0.45 * step(0.30, 0.0, m.along))
    return mix(colour, (238, 218, 172), 0.85 * (m.along > 0.84)), cut(m, 0.12)


def paint_second(m):
    return dotted(m, ramp(m.along, [0, 0.25, 0.75, 1], CLEAR), 3.6), cut(m, 0.06)


def paint_anal(m):
    colour = ramp(m.along, [0, 0.3, 0.8, 1], [(214, 190, 152), (208, 184, 146), (200, 178, 142), (196, 178, 148)])
    return dotted(m, colour, 2.4, strength=0.50, ray_colour=(150, 122, 88)), cut(m, 0.10)


def paint_pectoral(m):
    """Rows of dark dots from the root to the edge. The lower rays are thicker and their pale tips stand free."""
    colour = ramp(m.along, [0, 0.12, 0.3, 0.75, 1], [(118, 88, 56), (164, 128, 80), (186, 150, 98), (184, 154, 106), (178, 156, 118)])
    colour = dotted(m, colour, 5.2, strength=0.78)
    low = step(0.55, 0.70, m.position)
    colour = mix(colour, (214, 190, 152), 0.75 * (m.along > np.interp(m.position, [0, 0.55, 0.8, 1], [0.96, 0.95, 0.82, 0.80])) * (0.5 + 0.5 * low))
    keep = m.inside & (m.along <= 1 - (0.05 + 0.24 * low) * np.sin(np.pi * np.clip(m.across, 0, 1)) ** 0.8) | (m.ray < THIN * (1 + low)) & (m.along <= 1.02) & (m.along > -0.5)
    return colour, keep


def paint_pelvic(m):
    """Narrow and pale, without a pattern."""
    colour = mix(ramp(m.along, [0, 0.5, 1], [(226, 204, 168), (222, 200, 164), (214, 194, 162)]), (168, 140, 106), 0.55 * (m.ray < THIN))
    return colour, cut(m, 0.14)


def paint_caudal(m):
    colour = dotted(m, ramp(m.along, [0, 0.25, 0.75, 1], CLEAR), 4.3)
    return mix(colour, DOT, 0.55 * step(0.16, 0.06, m.along)), cut(m, 0.05)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (98, 68, 60)), ("gills", (72, 50, 38)), ("spine", (186, 150, 106))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in {"first": paint_first, "second": paint_second, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Lying still on the ground, propped on the spread pectoral fins. It only breathes: the mouth opens a little, then
    # the gill covers swell. Now and then it rolls the edge of a fin.
    idle = animkit.Clip(3.0, 48)

    def breath(phase, lag=0.0):
        return max(0.0, animkit.sine(phase, 2, lag)) ** 1.5
    idle.rotate("jaw", lambda phase: (4.0 * breath(phase), 0, 0))
    idle.track("body", "scale", lambda phase: (1 + 0.024 * breath(phase, 80), 1, 1))
    idle.rotate("dorsal_fin_1", lambda phase: (-4.0 * max(0.0, animkit.sine(phase, 1, 30)) ** 3, 0, 0))
    idle.rotate("caudal_fin", lambda phase: (0, 1.8 * animkit.sine(phase, 1, 120), 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 1.8 * animkit.sine(phase, 1, 60), 0))
    clips["idle"] = idle

    # A short hop close over the ground: it has no swim bladder, so the big pectorals row while the hind body beats.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -3.0, 0), ("rear", 7.5, 50), ("tail", 9.5, 100), ("caudal_fin", 13.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 20 * animkit.sine(phase, 2)), s * (6 + 9 * animkit.sine(phase, 2, 80))))
        swim.hold(f"pelvic_{side}", "rotation", (-4, sign * 12, 0))
    swim.track("root", "position", lambda phase: (0, 0.06 + 0.035 * animkit.sine(phase, 1), 0))
    swim.rotate("root", lambda phase: (-2.5 * animkit.sine(phase, 1, 270), 0, 0))
    swim.hold("dorsal_fin_1", "rotation", (-14, 0, 0)).hold("dorsal_fin_2", "rotation", (-3, 0, 0))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, all fins laid on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("rear", 11.0, 50), ("tail", 13.0, 100), ("caudal_fin", 18.0, 150)])
    fold_fins(dart)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 3.0 * U + 4.5 * U * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -18), ("tail", -14), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    fold_fins(flop)
    clips["flop"] = flop
    return clips


def fold_fins(clip):
    """Both dorsal fins laid back, the pectorals and pelvics pressed to the body."""
    for side, sign in (("right", 1), ("left", -1)):
        clip.hold(f"pectoral_{side}", "rotation", (0, sign * 58, -sign * 12))
        clip.hold(f"pelvic_{side}", "rotation", (-3, sign * 20, 0))
    clip.hold("dorsal_fin_1", "rotation", (-22, 0, 0)).hold("dorsal_fin_2", "rotation", (-7, 0, 0))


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
