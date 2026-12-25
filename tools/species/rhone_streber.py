"""Rhone streber (Zingel asper), the apron du Rhone: model, texture and animations.

    python tools/species/rhone_streber.py            writes the three asset files
    python tools/species/rhone_streber.py --layout   writes a texture that shows the layout instead

A fish of 15 cm total length at real size: 16 units to the block, so 2.4 units from the snout to the tips of the
tail. Lengths `d` behind the tip of the snout and heights `h` above the ground are given in percent of the total length, as
measured from photographs of living fish: head 24 % to the point of the gill cover, greatest depth and width 12.5 %, tail
stalk 4.7 %, first dorsal fin from 29 to 43 %, second from 55 to 71 %, anal fin from 57 to 69 %, tail fin 13 %.

It has no working swim bladder and lies on the ground, propped on its broad pelvic fins, whose tips are the lowest point.
The snout overhangs the small mouth on the lower side of the head. Three dark bands cross the back obliquely, and a fourth,
often faint, lies under the first dorsal fin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "rhone_streber"
WIDTH, HEIGHT = 512, 192
LENGTH = 2.4
U = LENGTH / 100            # one percent of the length
DENSITY = 4 / U             # texels per unit: four to the percent
EYE_DENSITY = 5.6 / U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 6.1, 3.3, 2.30),
    (1.9, 8.1, 2.5, 3.75),
    (4.2, 9.3, 1.9, 4.55),
    (7.2, 10.3, 1.4, 5.10),
    (11.4, 11.6, 1.0, 5.75),
    (17.0, 12.5, 0.7, 6.20),
    (24.0, 13.0, 0.5, 6.25),
    (31.0, 13.2, 0.5, 6.10),
    (39.0, 13.0, 0.7, 5.65),
    (48.0, 12.4, 1.5, 4.80),
    (60.0, 11.2, 3.6, 3.55),
    (71.5, 10.2, 4.7, 2.55),
    (80.0, 9.9, 5.2, 2.05),
    (86.0, 10.0, 5.1, 1.70),
    (90.0, 10.0, 5.1, 1.60),
])
CHIN = 1.9                        # the lower jaw begins here, behind the overhanging snout
MOUTH_CORNER = 7.2
JOINTS = (48.0, 71.5, 86.0)       # body | rear | tail | caudal fin
AXIS = 7.55                       # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Nearly round, a little flatter below.
BODY_SHAPE = [(0.50, 0.055), (0.86, 0.235), (1.00, 0.53), (0.86, 0.82), (0.50, 0.975)]
REAR_SHAPE = [(0.52, 0.060), (0.87, 0.24), (1.00, 0.50), (0.85, 0.78), (0.48, 0.95)]
TAIL_SHAPE = [(0.72, 0.13), (0.72, 0.13), (1.00, 0.50), (0.72, 0.87), (0.72, 0.87)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = np.array([0.0, 0.0, 0.25, 0.65, 0.65, 0.3, 0.0]) * U      # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet, low on the head and almost level."""
    return 3.7 - d * 1.0 / MOUTH_CORNER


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
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [1.5 * U, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.0012, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.45, 0.045), (0.82, 0.25), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[3:] = chin_points(MOUTH_CORNER)
    # The crown is broad and flat between the eyes, which sit at its edge.
    eye = section([12.0, 12.0, 12.0, 12.0, 11.6, 10.6, 10.2], [(0.46, 0.030), (0.82, 0.21), (1.0, 0.62), (0.88, 0.86), (0.52, 0.98)])
    cheek = section([17.0, 17.0, 17.0, 17.2, 16.2, 14.2, 13.2], [(0.49, 0.040), (0.85, 0.21), (1.02, 0.56), (0.91, 0.83), (0.53, 0.98)])
    gill = section([22.0, 22.0, 22.4, 24.6, 23.0, 19.0, 17.4], [(0.50, 0.050), (0.86, 0.22), (1.03, 0.52), (0.95, 0.80), (0.54, 0.98)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.25 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([1.8, 2.3, 2.3, 3.2, 2.3, 2.3, 1.8]) * U
    return [
        snout(0.0, [(0.55, 0.12), (0.90, 0.46)]),
        snout(CHIN, [(0.52, 0.10), (0.88, 0.45)]),
        snout(4.2, [(0.48, 0.065), (0.85, 0.37)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([31.0, 31.0, 31.0, 31.5, 31.0, 30.0, 29.0], BODY_SHAPE),
        section(39.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(60.0, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 12, 13
EYE = dict(d=10.6, h=9.05, x=4.25, radius=2.15 * U)
EYE_LOOK = (0.84, 0.50, -0.20)   # a little upwards and forwards
SOCKET = 1.30                    # the raised rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (376, 2), "eye": (460, 2), "jaw": (460, 40), "mouth": (500, 2), "gills": (500, 10), "under": (500, 18),
          "first": (2, 100), "second": (84, 100), "anal": (180, 100), "pectoral": (260, 100), "pelvic": (350, 100)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the lower side of the snout


def rise(bases, heights, leans, down=False):
    """Rays from the outline of the body at `bases`, each so much higher and further back at its tip."""
    edge, sign = (bot, -1) if down else (top, 1)
    return [((float(d * U), float(y(edge(d)))), (float((d + lean) * U), float(y(edge(d) + sign * height)))) for d, height, lean in zip(bases, heights, leans)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # nine spines, then a last one that lies almost on the back
    first = rise(np.linspace(29.0, 42.6, 9), [6.6, 8.3, 8.6, 8.0, 6.9, 5.6, 4.2, 2.8, 1.3], [1.4, 2.6, 3.5, 4.1, 4.4, 4.4, 4.1, 3.5, 2.4])
    where = np.linspace(0, 1, 13)
    second = rise(np.linspace(55.0, 70.6, 13), np.interp(where, [0, 0.09, 0.2, 0.6, 1], [6.0, 8.0, 8.2, 5.9, 3.6]), np.interp(where, [0, 0.3, 1], [2.4, 4.4, 5.0]))
    where = np.linspace(0, 1, 11)
    anal = rise(np.linspace(57.0, 68.6, 11), np.interp(where, [0, 0.12, 0.3, 1], [1.9, 2.8, 3.3, 2.9]), np.interp(where, [0, 0.3, 1], [3.4, 5.8, 5.4]), down=True)

    # Tail fin: slightly forked, the lobes a little rounded.
    spread = np.linspace(-1, 1, 15)
    far = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.85, 1], [96.8, 97.7, 99.3, 100.0, 98.0])
    wide = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.85, 1], [0, 2.3, 4.7, 6.5, 7.2])
    caudal = [((87.3 * U, y(AXIS + 2.3 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # The paired fins lie in planes of their own: p runs along the fin, q across it, the upper edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.35, 0.1, 0.5, 0.8, 1], [8.0, 11.0, 14.0, 16.2, 16.4, 15.0, 12.6]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-58, -10, 26]))
        base = np.array([0.6 * abs(t), 2.5 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    # one spine and five soft rays, a broad fan
    pelvic = [((0.0, q * U), (p * U, r * U)) for q, p, r in ((1.3, 10.4, 5.0), (0.8, 13.6, 4.0), (0.25, 14.8, 1.7), (-0.25, 14.4, -0.9), (-0.8, 12.6, -3.2), (-1.3, 9.6, -4.7))]
    more = dict(pad=0.5 * U, embed=1.4 * U)
    return {
        "first": Fin(first, [0, 1, 2, 4, 6, 8], **more),
        "second": Fin(second, [0, 1, 3, 8, 12], **more),
        "anal": Fin(anal, [0, 3, 10], **more),
        "caudal": Fin(caudal, [0, 2, 5, 7, 9, 12, 14], pad=0.5 * U, embed=1.6 * U),
        "pectoral": Fin(pectoral, [0, 3, 6, 10, 13], pad=0.5 * U, embed=1.6 * U),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], pad=0.4 * U, embed=1.0 * U),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. Both pairs are spread to the
# sides, the pelvics on the ground and the pectorals over them; what would reach below the ground is laid flat on it.
PECTORAL_ORIGIN = np.array([5.75 * U, y(5.0), z(24.4)])
PECTORAL_ALONG = unit([0.60, -0.16, 0.78])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.42, 0.80, 0.42]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.3 * U, y(1.2), z(26.0)])
PELVIC_ALONG = unit([0.52, -0.085, 0.85])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [-0.80, 0.10, 0.50]), PELVIC_ALONG))
GROUND = 0.0


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(6.8)), 0))
    body = model.bone("body", "root", (0, float(y(6.8)), float(z(30))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(y(top(29))), float(z(29))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(55))), float(z(55))))
    model.bone("anal_fin", "rear", (0, float(y(bot(57))), float(z(57))))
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
            name = "mouth" if i else "under"    # what the snout overhangs is skin
            mesh.add([p + (0, 0.002, 0) for p in points], patch(name), inside=(0, y(16), z(3)), island=name)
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
    chin = Loft([jaw_ring(CHIN, 0.93), jaw_ring(4.2, 0.98), jaw_ring(MOUTH_CORNER + 0.2, 1.012) - (0, 0.002, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(3.4), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
            mesh = model.mesh(f"{name}_{side}")
            parts[name].add_to(mesh, origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0), mirror=side == "left", mirrored=side == "left")
            for face in mesh.faces:
                face.points = [(a, max(b, float(y(GROUND))), c) for a, b, c in face.points]

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0100)
    return model, parts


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

    foot, dome = circle(SOCKET, -1.3), circle(0.86, 0.90)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.7)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

GIRTH = [0.00, 0.10, 0.20, 0.32, 0.45, 0.58, 0.72, 0.86, 1.00]      # from the back to the belly
PALE = [(150, 130, 96), (158, 137, 102), (190, 167, 126), (222, 197, 152), (234, 211, 168), (240, 221, 184), (250, 227, 182), (249, 233, 200), (240, 230, 208)]
DARK = [(92, 75, 53), (96, 78, 55), (118, 97, 70), (140, 116, 84), (152, 128, 96), (176, 152, 120), (214, 198, 172), (228, 218, 200), (228, 220, 206)]
BAND = [(40, 32, 25), (42, 33, 26), (50, 39, 30), (60, 47, 36), (66, 52, 40), (78, 62, 48), (104, 84, 66), (150, 130, 108), (180, 162, 140)]
# Dark bands: front and hind edge at the back, the same at the lower end, share of the girth they reach, strength.
BANDS = [(21.0, 30.5, 24.0, 29.0, 0.55, 0.60), (45.5, 57.5, 44.5, 51.0, 0.80, 0.95), (69.0, 77.2, 67.6, 71.6, 0.92, 0.96), (83.4, 88.2, 83.0, 87.0, 1.10, 0.90)]


def around(ring, t):
    """Distance from the middle of the back, measured round the body in percent of the length."""
    girth = [np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / U for points in rings()]
    return t * np.interp(ring, np.arange(len(girth)), girth)


def marbling(d, a, seed):
    """Irregular patches with ragged edges, 0..1."""
    return 0.45 * noise(d * 0.45, a * 0.55, seed) + 0.33 * noise(d * 0.95, a * 1.05, seed + 1) + 0.22 * noise(d * 2.0, a * 2.0, seed + 2)


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, h / U
    a = around(ring, t)
    trunk = paint_trunk(d, t, a)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    form = np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.88, 1.0], [0.92, 0.97, 1.0, 1.02, 1.0, 0.98, 0.95, 0.97])
    stands = ((d > 29) & (d < 43)) | ((d > 55) & (d < 71))
    form *= 1 - 0.20 * (t < 0.03) * stands - 0.10 * (t > 0.97) * (d > 57) * (d < 69)
    form *= 1 - 0.30 * step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.4)      # shadow behind the gill cover
    trunk = trunk * form[..., None]
    # the marbling of the back runs on over the nape
    head = mix(paint_head(h, d, k, ring, t, a), trunk, step(17.0, 20.5, d) * step(2.3, 1.7, k))
    return np.where((ring <= GILL_RING)[..., None], head, trunk)


def bands(d, t, ragged):
    """How strongly each place is covered by one of the dark bands. Their hind edge runs forwards as it goes down."""
    cover = np.zeros(d.shape)
    for front, hind, low_front, low_hind, reach, strength in BANDS:
        share = np.clip(t / reach, 0, 1)
        inside = np.minimum(d - (front + (low_front - front) * share), hind + (low_hind - hind) * share - d)
        inside = np.minimum(inside, (reach - t) * 14)
        cover = np.maximum(cover, strength * step(-0.35, 0.45, inside + (9.0 if front < 30 else 5.0) * ragged))
    return cover


def paint_trunk(d, t, a):
    """Sandy, finely mottled in grey-brown, with dark bands and a pale belly."""
    pale, dark = ramp(t, GIRTH, PALE), ramp(t, GIRTH, DARK)
    marble = marbling(d, a, 141)
    colour = mix(pale, dark, np.interp(t, [0, 0.35, 0.6, 0.8], [0.30, 0.18, 0.08, 0.0]))
    colour = mix(colour, dark, step(0.48, 0.60, marble) * np.interp(t, [0, 0.55, 0.74, 0.88], [0.72, 0.66, 0.35, 0.0]))
    # each small rough scale has a darker middle
    row = np.floor(a * 1.0)
    across, down = (d + 0.5 * (row % 2)) % 1 - 0.5, (a * 1.0) % 1 - 0.5
    scale = step(0.42, 0.18, np.hypot(across, down))
    colour = mix(colour, dark, 0.34 * scale * np.interp(t, [0, 0.6, 0.8], [1, 0.8, 0.0]))
    cover = bands(d, t, marble - 0.5)
    colour = mix(colour, ramp(t, GIRTH, BAND), cover)
    colour = mix(colour, pale, 0.09 * scale * cover * (t < 0.7))
    grain = cell_random(np.floor(d * 2), np.floor(a * 2), 77)
    colour = colour * (1 + 0.06 * (grain - 0.5))[..., None]
    # The lateral line, a row of fine pale pores.
    line = np.abs(t - np.interp(d, [25, 48, 86], [0.34, 0.40, 0.48])) < 0.014
    return mix(colour, (246, 230, 196), 0.34 * line * (d % 1 < 0.5) * (d > 25) * (d < 86))


def relief(h, d, k):
    """Where the bones of the head show: distance from the hind edge of the cheek, whether a place lies behind it, and whether on the side."""
    heights, lengths = [1.0, 2.6, 5.0, 7.2, 9.2], [12.6, 15.4, 17.0, 17.3, 16.6]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    return crease, (d > np.interp(h, heights, lengths)) & (h < 9.8), step(5.2, 4.6, k)


def paint_head(h, d, k, ring, t, a):
    """Sandy like the trunk, peppered with dark dots, whitish below; the bony head has no bands."""
    crease, behind, sides = relief(h, d, k)
    pale = ramp(k, [0, 1, 2, 3, 4, 5, 6], [(148, 126, 92), (154, 131, 96), (194, 168, 126), (232, 208, 168), (242, 228, 202), (240, 232, 216), (236, 228, 214)])
    dark = ramp(k, [0, 1, 2, 3, 4, 5, 6], [(92, 74, 52), (96, 77, 54), (124, 100, 72), (166, 138, 106), (214, 196, 170), (228, 216, 198), (228, 218, 204)])
    marble = marbling(d * 1.1 + 3, a * 1.1, 131)
    colour = mix(pale, dark, 0.22)
    colour = mix(colour, dark, step(0.48, 0.60, marble) * np.interp(k, [0, 2.6, 3.6, 4.4], [0.72, 0.60, 0.30, 0.0]))
    pepper = (cell_random(np.floor(d * 2), np.floor(a * 2), 78) > 0.86) & (k < 3.9)
    colour = mix(colour, dark, 0.50 * pepper)
    colour = mix(colour, (204, 164, 130), 0.26 * step(6.5, 1.0, d) * step(4.2, 3.0, k))      # a flush of flesh on the snout
    # form of cheek and gill cover
    colour = colour * (1 - 0.26 * sides * ~behind * (d > 11) * step(1.2, 0.1, crease))[..., None]
    colour = mix(colour, (248, 226, 182), 0.36 * behind * sides * step(0.15, 0.4, crease) * step(1.6, 0.6, crease) * (h > 2.0))
    colour = mix(colour, (250, 230, 188), 0.28 * step(1.1, 0.3, np.hypot((d - 13.4) / 2.8, (h - 5.2) / 1.9)) * sides)
    # a dusky streak from the eye towards the snout and a patch on the gill cover
    streak, _ = paintkit.polyline_distance(d, h, [(8.6, 7.9), (5.6, 6.6), (3.4, 5.9)])
    colour = mix(colour, (112, 86, 62), 0.38 * step(0.9, 0.2, streak + 0.7 * (noise(d, h, 12) - 0.5)))
    colour = mix(colour, (112, 88, 62), 0.42 * step(1.1, 0.5, np.hypot((d - 20.4) / 2.2, (h - 8.0) / 1.6) + 1.2 * (marble - 0.5)) * sides)
    colour = mix(colour, (244, 222, 184), 0.45 * (ring > GILL_RING - 0.12) * (k > 2) * (k < 5.2))
    colour = mix(colour, (110, 86, 64), 0.55 * (np.abs(ring - GILL_RING + 0.17) < 0.04) * (k > 2) * (k < 5.2))
    cleft = mouth(d)
    lip = (d < MOUTH_CORNER + 0.5) & (h > cleft - 0.4) & (h < cleft + 0.95)
    colour = mix(colour, (238, 214, 186), 0.70 * lip)
    colour = mix(colour, (138, 108, 82), 0.42 * (d > 1.2) * (d < MOUTH_CORNER + 0.8) * (h >= cleft + 0.95) * (h < cleft + 1.25))
    colour = mix(colour, (84, 60, 48), 0.80 * (d > 1.0) * (d < MOUTH_CORNER) * (h > cleft - 0.4) * (h < cleft + 0.26))
    return mix(colour, (72, 55, 42), 0.75 * (np.hypot((d - 6.2) / 0.45, (h - 8.2) / 0.40) < 1))      # nostril


def paint_jaw(attrs):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0], [(236, 216, 190), (238, 222, 200), (238, 226, 208), (236, 226, 210)])
    return mix(colour, (120, 92, 72), 0.50 * (k < 1.15)) * (1 - 0.34 * step(3.2, 2.2, d))[..., None]


def paint_eye(attrs):
    """An amber iris, darker above, with a thin golden ring around the pupil and one highlight, in a dusky socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.3, 0.3, 0.9], [(190, 142, 80), (164, 118, 64), (118, 84, 48), (82, 60, 38)])
    spokes = cell_random(np.floor((np.arctan2(b, a) / np.pi + 1) * 9), 0, 91)
    colour = mix(colour, (70, 50, 34), 0.28 * (spokes > 0.6) * (radius > 0.55) * (radius < 0.92))
    colour = np.where((radius < 0.55)[..., None], (232, 190, 112), colour)
    colour = np.where((radius < 0.43)[..., None], (12, 13, 17), colour)
    colour = np.where((radius > 0.97)[..., None], ramp(b, [-1.2, -0.3, 0.4, 1.2], [(214, 186, 144), (176, 148, 110), (128, 104, 76), (112, 90, 65)]), colour)
    colour = mix(colour, (62, 47, 35), 0.60 * (radius > 0.90) * (radius <= 1.02))
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.11)[..., None], (246, 248, 244), colour)


THIN = 0.15 * U   # half the thickness of a drawn ray, a little more than half a texel


def cut(m, dip=0.04):
    """Outline of a fin: the membrane hollows between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5)


# Clear fins cannot be drawn see-through, so they get a pale beige between the colour of the flank and the water.
CLEAR = [(190, 166, 128), (204, 182, 146), (208, 188, 156), (206, 188, 160)]
RAY = (152, 126, 92)


def rayed(m, dusk=0.0, seed=0):
    """Thin brownish rays over a beige membrane, a little dusky in blurred specks near the base."""
    colour = ramp(m.along, [0, 0.25, 0.75, 1], CLEAR)
    speck = noise(m.position * m.count * 0.8, m.along * 5, seed) > 0.62
    colour = mix(colour, (134, 108, 78), dusk * speck * step(0.95, 0.5, m.along))
    return mix(colour, RAY, 0.58 * (m.ray < THIN))


def paint_first(m):
    """The membrane is deeply notched, so that the points of the spines stand free."""
    colour = mix(rayed(m, 0.40, 21), (120, 96, 68), 0.35 * step(0.30, 0.0, m.along))
    return colour, cut(m, 0.24)


def paint_second(m):
    return rayed(m, 0.34, 22), cut(m, 0.06)


def paint_anal(m):
    return mix(rayed(m), (226, 210, 184), 0.45), cut(m, 0.08)


def paint_pectoral(m):
    colour = mix(rayed(m, 0.26, 23), (214, 172, 138), 0.30 * step(0.7, 0.0, m.along))
    return colour, cut(m, 0.05)


def paint_pelvic(m):
    """Paler than the others, with a flush at the base, and a thick first ray."""
    return mix(rayed(m), (232, 206, 178), 0.50 * step(1.0, 0.0, m.along) + 0.15), cut(m, 0.08)


def paint_caudal(m):
    """The last band runs out on the base of the fin."""
    return mix(rayed(m, 0.30, 24), (70, 54, 41), 0.75 * m.inside * step(0.20, 0.08, m.along + 0.10 * (noise(m.position * 9, 0 * m.along, 5) - 0.5))), cut(m, 0.05)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (98, 68, 60)), ("gills", (72, 50, 38)), ("under", (232, 212, 184))):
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

    # Lying still on the ground, propped on the pelvic fins. It only breathes, and now and then rolls the edge of a
    # pectoral fin and lifts the first dorsal.
    idle = animkit.Clip(3.0, 48)

    def breath(phase, lag=0.0):
        return max(0.0, animkit.sine(phase, 2, lag)) ** 1.5
    idle.rotate("jaw", lambda phase: (3.0 * breath(phase), 0, 0))
    idle.track("body", "scale", lambda phase: (1 + 0.020 * breath(phase, 80), 1, 1))
    idle.rotate("dorsal_fin_1", lambda phase: (-14.0 * (0.5 - 0.5 * animkit.sine(phase, 1, 30)) ** 2, 0, 0))
    idle.rotate("caudal_fin", lambda phase: (0, 1.5 * animkit.sine(phase, 1, 120), 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 2.5 * animkit.sine(phase, 1, 60), s * 1.5 * animkit.sine(phase, 1, 100)))
    clips["idle"] = idle

    # A short dash close over the ground. The stiff front part hardly yaws; the slender hind body does the work.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -2.0, 0), ("rear", 6.0, 45), ("tail", 11.0, 100), ("caudal_fin", 14.0, 155)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (24 + 7 * animkit.sine(phase, 2)), s * (3 + 4 * animkit.sine(phase, 2, 80))))
        swim.hold(f"pelvic_{side}", "rotation", (-3, sign * 16, 0))
    swim.track("root", "position", lambda phase: (0, 0.07 + 0.03 * animkit.sine(phase, 1), 0))
    swim.rotate("root", lambda phase: (-1.5 * animkit.sine(phase, 1, 270), 0, 0))
    swim.hold("dorsal_fin_1", "rotation", (-24, 0, 0)).hold("dorsal_fin_2", "rotation", (-4, 0, 0))
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, all fins laid on.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 10.0, 45), ("tail", 15.0, 100), ("caudal_fin", 19.0, 155)])
    dart.hold("root", "position", (0, 0.06, 0))
    fold_fins(dart)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_HEIGHT * U + 4.5 * U * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -18), ("tail", -15), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    fold_fins(flop)
    clips["flop"] = flop
    return clips


FLOP_HEIGHT = 0.8      # lifts the root so that the fish lies on its flank, not in the ground


def fold_fins(clip):
    """Both dorsal fins laid back, the pectorals and pelvics pressed to the body."""
    for side, sign in (("right", 1), ("left", -1)):
        clip.hold(f"pectoral_{side}", "rotation", (0, sign * 40, sign * 22))
        # a little lower, or they would slide into the belly
        clip.hold(f"pelvic_{side}", "rotation", (0, sign * 24, 0)).hold(f"pelvic_{side}", "position", (0, -0.9 * U, 0))
    clip.hold("dorsal_fin_1", "rotation", (-38, 0, 0)).hold("dorsal_fin_2", "rotation", (-12, 0, 0))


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
