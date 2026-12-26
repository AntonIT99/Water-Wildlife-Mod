"""Sirajo goby (Sicydium plumieri): model, both textures and animations.

    python tools/species/sirajo_goby.py            writes the four asset files
    python tools/species/sirajo_goby.py --layout   writes a texture that shows the layout instead

A fish of 9 cm total length at real size: 16 units to the block, so 1.44 units from the snout to the edge of the tail.
Lengths `d` behind the tip of the snout and heights `h` above the ground are given in percent of the total length, as
measured from photographs of living fish: head 20.5 %, greatest depth 14.5 %, tail stalk 10 %, first dorsal fin from 26
to 39 %, second from 43 to 73 %, anal fin from 46 to 73 %, tail fin 18 %.

It lies on rock. The mouth is under the blunt snout, behind a thick upper lip, and the pelvic fins have grown together
into a thick round sucker, which hangs on the one bone `pelvic_left`. With both it climbs waterfalls: `climb`.

Females and males out of season are olive with dark bars. The breeding male is orange in front, with dark blotches, and
has dark dorsal fins with a bluish shine; that is the second texture, for the same model.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "sirajo_goby"
WIDTH, HEIGHT = 512, 256
LENGTH = 1.44
U = LENGTH / 100            # one percent of the length
DENSITY = 4 / U             # texels per unit: four to the percent
EYE_DENSITY = 6 / U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width. The hind part is held a little off the rock, which leaves
# room for the anal fin.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 9.3, 1.6, 5.40),
    (1.7, 11.9, 0.9, 7.00),
    (4.4, 13.4, 0.6, 7.80),
    (8.0, 14.5, 0.6, 8.10),
    (14.0, 15.2, 1.2, 8.10),
    (20.5, 16.0, 2.0, 7.90),
    (30.0, 16.6, 2.3, 7.20),
    (44.0, 16.3, 2.7, 6.10),
    (58.0, 15.4, 3.3, 4.90),
    (72.0, 14.2, 3.9, 3.30),
    (81.0, 13.5, 3.5, 2.10),
    (87.0, 13.6, 3.4, 1.80),
])
MOUTH_CORNER = 8.0
JAW_START = 1.9                   # the lower jaw begins behind the upper lip
JOINTS = (44.0, 72.0, 81.0)       # body | rear | tail | caudal fin
AXIS = 8.5                        # height of the middle of the tail
LIP = 2.8                         # height of the thick upper lip
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back.
BODY_SHAPE = [(0.54, 0.050), (0.90, 0.24), (1.00, 0.52), (0.88, 0.80), (0.52, 0.965)]
TAIL_SHAPE = [(0.72, 0.12), (0.72, 0.12), (1.00, 0.50), (0.72, 0.88), (0.72, 0.88)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = np.array([0.0, 0.0, 0.5, 1.0, 1.0, 0.4, 0.0]) * U      # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: low, almost on the rock."""
    return 2.7 - 0.06 * d


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.90 * w, y(b + 0.40 * (m - b)), z(d)), (0.55 * w, y(b + 0.05 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is a half circle when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [2.1 * U, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, near, far):
    """Half ring of the upper jaw: crown, cheek, the fold over the lip and the lip; behind that all points meet in the palate."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) + 0.10 * U, z(d))
    return rounded([(0, y(t), z(d)), (near[0] * w, y(t - near[1] * (t - m)), z(d)), (far * w, y(m + LIP), z(d)), (w, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.66, 0.10), (0.97, 0.0), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[2, 1] = y(mouth(MOUTH_CORNER) + LIP + 1.2)
    corner[3:] = chin_points(MOUTH_CORNER)
    cheek = section([14.0, 14.0, 14.0, 14.0, 13.2, 11.5, 11.0], [(0.56, 0.050), (0.91, 0.24), (1.04, 0.58), (0.94, 0.84), (0.55, 0.975)])
    gill = section([20.0, 20.0, 20.6, 22.0, 21.2, 18.4, 16.8], [(0.55, 0.050), (0.93, 0.24), (1.05, 0.54), (0.95, 0.81), (0.54, 0.97)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.25 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([3.6, 4.6, 4.6, 5.6, 4.6, 4.6, 3.6]) * U
    return [
        snout(0.0, (0.56, 0.13), 0.84),
        snout(1.7, (0.57, 0.10), 0.88),
        snout(4.4, (0.59, 0.09), 0.92),
        corner,
        cheek,
        gill,
        shoulder,
        section([30.0, 30.0, 30.0, 31.0, 30.0, 29.0, 29.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(58.0, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 8, 10, 11
EYE = dict(d=9.6, h=12.8, x=5.6, radius=2.05 * U)
EYE_LOOK = (0.84, 0.46, -0.24)   # upwards and a little forwards
SOCKET = 1.34                    # the raised rim of the socket ends here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (372, 2), "eye": (460, 2), "jaw": (460, 44), "mouth": (500, 44), "gills": (500, 54), "sucker": (372, 176),
          "first": (190, 118), "second": (2, 118), "anal": (2, 194), "pectoral": (372, 84)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

SUCKER = dict(d=24.6, long=5.0, wide=4.6)      # the cup of the pelvic fins: middle, half length, half width


def rise(bases, heights, leans, down=False):
    """Rays from the outline of the body at `bases`, each so much higher and further back at its tip."""
    edge, sign = (bot, -1) if down else (top, 1)
    return [((float(d * U), float(y(edge(d)))), (float((d + lean) * U), float(y(edge(d) + sign * height)))) for d, height, lean in zip(bases, heights, leans)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # six spines; the tips of the second to the fifth are drawn out into threads
    first = rise([26.0, 28.4, 30.8, 33.2, 35.8, 38.8], [7.6, 10.4, 11.6, 11.2, 9.2, 3.6], [2.2, 6.2, 9.6, 11.8, 12.2, 5.0])
    where = np.linspace(0, 1, 14)
    second = rise(np.linspace(43.2, 73.0, 14), np.interp(where, [0, 0.08, 0.3, 0.8, 1], [6.8, 8.0, 8.6, 8.0, 6.4]), np.interp(where, [0, 0.3, 1], [2.2, 4.6, 8.0]))
    where, bases = np.linspace(0, 1, 13), np.linspace(46.0, 73.0, 13)
    edge = np.interp(where, [0, 0.10, 0.2, 0.92, 1], [0.9, 0.3, 0.08, 0.08, 0.7])      # level, for it brushes the rock
    anal = rise(bases, bot(bases) - edge, np.interp(where, [0, 0.3, 1], [2.4, 4.6, 7.6]), down=True)

    # Tail fin: a broad round fan.
    spread = np.linspace(-1, 1, 15)
    far = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.82, 1], [100.0, 99.6, 97.8, 94.6, 90.0])
    wide = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.82, 1], [0, 3.0, 6.0, 7.8, 8.3])
    caudal = [((83.4 * U, y(AXIS + 4.1 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # The pectorals lie in planes of their own: p runs along the fin, q across it, the upper edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 17):
        length = np.interp(t, [-1, -0.7, -0.35, 0.1, 0.5, 0.8, 1], [9.5, 12.6, 15.4, 17.0, 16.2, 13.8, 11.0]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-44, -3, 40]))
        base = np.array([0.6 * abs(t), 3.0 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    more = dict(pad=0.5 * U, embed=1.5 * U)
    return {
        "first": Fin(first, [0, 1, 3, 4, 5], **more),
        "second": Fin(second, [0, 2, 8, 11, 13], **more),
        "anal": Fin(anal, [0, 2, 10, 12], pad=0.5 * U, embed=2.4 * U),
        "caudal": Fin(caudal, [0, 2, 5, 9, 12, 14], pad=0.5 * U, embed=2.4 * U),
        "pectoral": Fin(pectoral, [0, 3, 8, 13, 16], pad=0.5 * U, embed=2.0 * U),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Plane of the right pectoral fin: origin, direction of the fin, direction across it. The fins are spread to both
# sides, and their lower rays reach the rock.
PECTORAL_ORIGIN = np.array([6.9 * U, y(8.2), z(22.6)])
PECTORAL_ALONG = unit([0.60, -0.05, 0.78])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.52, 0.80, 0.20]), PECTORAL_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(9)), 0))
    body = model.bone("body", "root", (0, float(y(9)), float(z(34))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER))))
    model.bone("dorsal_fin_1", "body", (0, float(y(top(26))), float(z(26))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(43.2))), float(z(43.2))))
    model.bone("anal_fin", "rear", (0, float(y(bot(46))), float(z(46))))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", PECTORAL_ORIGIN * (sign, 1, 1))
    model.bone("pelvic_left", "body", (0, float(y(2.0)), float(z(SUCKER["d"]))))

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
            mesh.add(points, patch("mouth"), inside=(0, y(16), z(3)), island="mouth")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.87, 0.95, 1) + centre - (0, 0, 1.0 * U + 0.26 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        chosen = {FIRST_REAR: [0, 1, 2, 3, 4, 6], FIRST_TAIL: [0, 2, 4, 6], FIRST_CAUDAL: [0, 1, 4, 6]}[index]     # the widest gap needs the closest fit
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # Lower jaw: a flat wedge of its own, shorter than the upper lip.
    def jaw_ring(d, scale=1.0):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - 0.002, z(d)), (lip[0], lip[1] - 0.0008, z(d)), *below], d)
    chin = Loft([jaw_ring(JAW_START, 0.84), jaw_ring(MOUTH_CORNER + 0.2, 1.0) - (0, 0.0015, 0)], DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(3.0), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        corners = [0, 1, 2, 4]
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body)
    add_sucker(model.mesh("pelvic_left"))

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("first", "dorsal_fin_1"), ("second", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for side in ("right", "left"):
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral",
                                 outward=(0.2, 1, 0), mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw", "pelvic_left"), tolerance=0.0154)
    # The blunt snout is too broad to stay open in front, as it does on the usual fish seen from afar.
    far = model.far["body"]
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            far.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


def add_sucker(mesh):
    """The pelvic fins, grown together into a thick round cup: an outer wall that widens from the breast to the rim on the
    rock, and a hollow face, which the texture shows from below."""
    x0, v0 = LAYOUT["sucker"]
    size = 1.15 * SUCKER["long"] * 4

    def circle(share, height, drawn):
        points = []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = np.sin(angle), np.cos(angle)
            points.append((np.array([share * a * SUCKER["wide"] * U, y(height), z(SUCKER["d"] + share * b * SUCKER["long"])]),
                           (x0 + size + drawn * a * SUCKER["long"] * 4, v0 + size - drawn * b * SUCKER["long"] * 4), (drawn * a, drawn * b)))
        return points
    neck, rim, floor = circle(0.74, 2.8, 1.14), circle(1.0, 0.05, 0.92), circle(0.52, 0.95, 0.5)
    middle = np.array([0, y(2), z(SUCKER["d"])])

    def add(corners, outward):
        mesh.add([p for p, _, _ in corners], [uv for _, uv, _ in corners], outward=outward, island="sucker", attrs=[a for _, _, a in corners])
    for j in range(8):
        n = (j + 1) % 8
        add([neck[j], neck[n], rim[n], rim[j]], (rim[j][0] + rim[n][0]) / 2 * (1, 0, 1) - middle * (1, 0, 1))
        add([rim[j], rim[n], floor[n], floor[j]], (0, -1, 0))
    for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7)):
        add([floor[j] for j in quad], (0, -1, 0))


def add_eyes(body):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, high on the sides of the head.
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

    foot, dome = circle(SOCKET, -1.0), circle(0.86, 0.60)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.5)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

GIRTH = [0.00, 0.10, 0.20, 0.32, 0.45, 0.58, 0.72, 0.86, 1.00]      # from the back to the belly
PALE = [(150, 134, 84), (160, 142, 88), (196, 174, 108), (228, 204, 130), (240, 218, 146), (244, 226, 164), (246, 234, 190), (240, 230, 202), (232, 224, 202)]
DARK = [(56, 46, 28), (60, 48, 29), (72, 58, 36), (86, 70, 43), (98, 80, 50), (118, 97, 62), (158, 136, 96), (200, 180, 140), (214, 198, 164)]
ORANGE = [(196, 104, 24), (206, 112, 26), (232, 132, 32), (250, 150, 40), (254, 164, 52), (255, 178, 68), (255, 194, 92), (250, 200, 118), (240, 196, 126)]
YELLOW = [(168, 124, 44), (176, 130, 48), (212, 160, 62), (236, 184, 78), (246, 198, 92), (250, 208, 110), (252, 216, 132), (246, 216, 150), (236, 210, 156)]
INK = [(38, 28, 32), (42, 30, 34), (54, 38, 42), (68, 48, 50), (78, 54, 54), (88, 60, 56), (112, 78, 66), (150, 108, 82), (180, 138, 104)]
BARS = [(26.0, 2.0), (33.0, 2.1), (40.5, 2.1), (48.0, 2.1), (55.4, 2.0), (62.4, 1.9), (69.2, 1.8), (75.6, 1.6)]      # dark bars: place on the back, half width
COLUMN = 5                      # length of a scale in texels


def scales(d, above):
    """Texels to the hind edge of the scale a place belongs to, and a number of its own for each scale. Rows lie staggered."""
    row = np.floor(above / 1.25)
    place = d * 4 / COLUMN + 0.5 * (row % 2) - 0.30 * np.abs((above / 1.25) % 1 - 0.5) * 2
    column = np.floor(place)
    return (1 - (place - column)) * COLUMN, cell_random(column, row + 60, 5)


def paint_skin(attrs, male):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, h / U
    round_the_body = np.interp(d, OUTLINE.at, 0.5 * np.pi * np.sqrt((OUTLINE.columns["w"] ** 2 + ((OUTLINE.columns["top"] - OUTLINE.columns["bot"]) / 2) ** 2) / 2)) * 2
    down = t * round_the_body                   # way from the middle of the back, in percent of the length
    rim, chance = scales(d, down)
    trunk = (paint_male_trunk if male else paint_female_trunk)(d, t, down, rim, chance)

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    form = np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.70, 0.88, 1.0], [0.90, 0.96, 1.0, 1.02, 1.0, 0.97, 0.93, 0.95])
    stands = ((d > 26) & (d < 39)) | ((d > 43) & (d < 73))
    form *= 1 - 0.20 * (t < 0.022) * stands - 0.12 * (t > 0.975) * (d > 46) * (d < 73)
    form *= 1 - 0.30 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 5.4)      # shadow behind the gill cover
    trunk = trunk * form[..., None]
    head = (paint_male_head if male else paint_female_head)(h, d, k, ring, t, down)
    head = head * (1 + 0.24 * step(2.6, 0.6, d) * step(0.8, 1.6, k) * (h > 5.3))[..., None]      # the front of the snout looks down and gets little light
    return np.where((ring <= GILL_RING)[..., None], head, trunk)


def worm(x, v, seed, width=0.10):
    """Winding lines, as they cover head and nape: 1 on a line, 0 between them."""
    field = 0.7 * noise(x, v, seed) + 0.3 * noise(x * 2.1, v * 2.1, seed + 1)
    return step(width * 1.5, width * 0.5, np.abs(field - 0.5))


def paint_female_trunk(d, t, down, rim, chance):
    """Olive and sand, with eight dark bars that lean forward downwards and fade towards the pale belly."""
    pale, dark = ramp(t, GIRTH, PALE), ramp(t, GIRTH, DARK)
    ragged = 0.9 * (noise(d * 0.60, down * 0.60, 17) - 0.5) + 0.55 * (noise(d * 1.4, down * 1.4, 18) - 0.5) + 0.20 * (chance - 0.5)
    colour = mix(pale, dark, np.interp(t, [0, 0.35, 0.6, 0.8, 1], [0.34, 0.26, 0.16, 0.08, 0.0]))
    cloud = step(0.50, 0.62, noise(d * 0.45 + 11, down * 0.45 + 3, 43) + 0.5 * ragged)
    colour = mix(colour, dark, 0.38 * cloud * np.interp(t, [0, 0.55, 0.75], [1.0, 0.8, 0.0]))
    bar = np.zeros(d.shape)
    for at, half in BARS:
        wide = half * np.interp(t, [0, 0.15, 0.40, 0.62, 0.78], [1.0, 1.0, 0.80, 0.95, 0.5])
        bar = np.maximum(bar, step(1.18, 0.84, np.abs(d - at + 2.0 * t) / wide + 0.85 * ragged))
    bar *= np.interp(t, [0, 0.45, 0.64, 0.80], [0.86, 0.92, 0.70, 0.0])
    # in the bars the flank is lighter in the middle, which makes them look like pairs of saddles and blotches
    colour = mix(colour, ramp(t, [0, 0.25, 0.5, 0.8], [(46, 37, 24), (62, 50, 32), (78, 62, 40), (128, 106, 74)]), bar * (1 - 0.30 * step(0.12, 0.05, np.abs(t - 0.30))))
    # light crumbs on nape and back
    crumbs = worm(d * 0.62, down * 0.62, 71) * np.interp(d, [20, 32, 52, 70], [0.60, 0.50, 0.30, 0.10]) * np.interp(t, [0, 0.38, 0.55], [1.0, 0.8, 0.0])
    colour = mix(colour, ramp(t, [0, 0.2, 0.5], [(182, 164, 112), (214, 194, 136), (244, 226, 168)]), crumbs)
    # the dark mark at the root of the tail fin
    colour = mix(colour, (64, 50, 32), 0.75 * step(1.2, 0.8, np.abs(d - 82.6) / 1.4 + 0.5 * ragged) * (t < 0.86))
    on = np.interp(t, [0, 0.6, 0.85, 1], [1.0, 1.0, 0.4, 0.1]) * np.interp(d, [24, 42], [0.4, 1.0])      # scales are finest behind the head
    return colour * (1 - on * np.where(rim <= 1.0, 0.14, 0.0) + 0.09 * on * (chance - 0.5))[..., None]


def paint_male_trunk(d, t, down, rim, chance):
    """Orange in front, more yellow behind, with dark blotches that run together on the back."""
    fade = np.interp(d, [24, 60], [0, 1])
    colour = mix(ramp(t, GIRTH, ORANGE), ramp(t, GIRTH, YELLOW), fade)
    ink = ramp(t, GIRTH, INK)
    ragged = 0.55 * (noise(d * 1.3, down * 1.3, 28) - 0.5) + 0.20 * (chance - 0.5)
    field = noise(d * 0.36 + 3, down * 0.42 + 5, 51) + 0.45 * ragged
    # the closer to the back, the more of it is dark
    limit = np.interp(t, [0, 0.10, 0.30, 0.50, 0.68, 0.80], [0.34, 0.42, 0.52, 0.57, 0.70, 1.2]) - 0.05 * np.interp(d, [30, 80], [0, 1])
    blotch = step(limit - 0.03, limit + 0.05, field)
    colour = mix(colour, ink, 0.90 * blotch)
    # a bluish shine on the dark back
    colour = mix(colour, (74, 88, 118), 0.42 * blotch * step(0.36, 0.10, t) * step(0.45, 0.75, noise(d * 0.5, down * 0.8, 61)))
    freckles = (cell_random(np.floor(d * 1.35), np.floor(down * 1.35), 33) > 0.93) & (t > 0.35) & (t < 0.80)
    colour = mix(colour, ink, 0.60 * freckles)
    on = np.interp(t, [0, 0.6, 0.85, 1], [1.0, 1.0, 0.4, 0.1]) * np.interp(d, [24, 42], [0.4, 1.0])
    return colour * (1 - on * np.where(rim <= 1.0, 0.11, 0.0) + 0.07 * on * (chance - 0.5))[..., None]


def relief(h, d, k):
    """Where the bones of the head show: distance from the hind edge of the cheek, whether a place lies behind it, and whether on the side."""
    heights, lengths = [2.4, 4.0, 6.4, 9.0, 11.2], [11.6, 14.0, 15.6, 16.0, 15.4]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    return crease, (d > np.interp(h, heights, lengths)) & (h < 12.0), step(5.2, 4.6, k)


def lips(h, d):
    """The thick upper lip, the fold above it, and the line of the mouth."""
    cleft = mouth(d)
    thick = LIP - 0.30 + np.interp(d, [4.4, MOUTH_CORNER], [0, -0.7])
    lip = (d < 8.8) & (h > cleft - 0.5) & (h < cleft + thick)
    fold = (d < 9.0) & (h >= cleft + thick) & (h < cleft + thick + 0.35)
    return lip, fold, (d < 8.3) & (h > cleft - 0.5) & (h < cleft + 0.26)


def cheeks(colour, h, d, k, ring, dark, light):
    """Form of cheek and gill cover, for both sexes."""
    crease, behind, sides = relief(h, d, k)
    colour = colour * (1 - 0.26 * sides * ~behind * (d > 10) * (h < 11.6) * step(1.4, 0.1, crease))[..., None]
    colour = mix(colour, light, 0.36 * behind * sides * step(0.15, 0.4, crease) * step(1.4, 0.6, crease) * (h > 3))
    colour = mix(colour, light, 0.28 * step(1.1, 0.3, np.hypot((d - 12.4) / 2.6, (h - 6.8) / 2.2)) * sides)
    colour = mix(colour, light, 0.42 * (ring > GILL_RING - 0.13) * (k > 2) * (k < 5.2))
    return mix(colour, dark, 0.25 * (np.abs(ring - GILL_RING + 0.18) < 0.05) * (k > 2) * (k < 5.2))


def paint_female_head(h, d, k, ring, t, down):
    """Winding light lines on a dark crown, olive cheeks with a dark streak from the eye, a broad plain lip."""
    colour = ramp(k + 0.3 * (noise(d * 0.5, t * 12, 2) - 0.5), [0, 1, 2, 3, 4, 5, 6],
                  [(98, 82, 50), (108, 90, 54), (178, 154, 96), (226, 202, 134), (238, 220, 164), (238, 226, 186), (232, 222, 194)])
    mottle = step(0.48, 0.62, noise(d * 0.52 + 5, down * 0.52, 3) + 0.30 * (noise(d * 1.4, down * 1.4, 4) - 0.5))
    colour = mix(colour, ramp(k, [0, 1.5, 3, 4], [(54, 43, 27), (70, 56, 34), (112, 90, 56), (150, 126, 84)]), np.interp(k, [0, 2, 3.4, 4.4], [0.65, 0.60, 0.42, 0.0]) * mottle)
    lines = worm(d * 0.62, down * 0.62, 71, 0.11) * np.interp(k, [0, 1.6, 2.6], [0.68, 0.60, 0.0]) * step(2.0, 4.0, d)
    colour = mix(colour, ramp(k, [0, 1, 2], [(182, 164, 112), (190, 172, 118), (232, 212, 152)]), lines)
    colour = cheeks(colour, h, d, k, ring, (88, 70, 44), (252, 232, 170))
    sides = step(5.2, 4.6, k)
    for points, half in (([(8.6, 10.6), (7.4, 8.0), (7.6, 5.6)], 0.75), ([(11.6, 11.0), (14.8, 9.6), (17.6, 9.4)], 0.62)):
        streak, _ = paintkit.polyline_distance(d, h, points)
        colour = mix(colour, (82, 64, 40), 0.62 * step(half + 0.4, half - 0.4, streak + 0.7 * (noise(d, h, 12) - 0.5)) * sides)
    lip, fold, line = lips(h, d)
    colour = mix(colour, (196, 180, 134), 0.80 * lip)
    colour = mix(colour, (82, 66, 42), 0.62 * fold)
    colour = mix(colour, (72, 52, 38), 0.75 * line)
    return mix(colour, (48, 38, 26), 0.80 * (np.hypot((d - 4.6) / 0.42, (h - 9.9) / 0.42) < 1))      # nostril


# Round dark blotches on the head of the male, by place on its side: length, height, radius
BLOTCHES = [(3.6, 8.0, 1.0), (6.2, 7.4, 1.35), (12.6, 8.4, 1.3), (10.2, 6.0, 1.0), (14.4, 5.6, 1.15), (17.6, 8.2, 1.25), (18.4, 5.2, 0.9), (16.4, 11.4, 1.5), (13.4, 12.0, 0.9),
            (5.6, 4.0, 0.7), (2.8, 5.2, 0.6), (11.6, 3.4, 0.75), (19.6, 12.6, 1.1)]


def paint_male_head(h, d, k, ring, t, down):
    """Bright orange with large round dark blotches, darkest around the eye and on the crown."""
    colour = ramp(k, np.arange(7), [(206, 112, 26), (216, 120, 28), (242, 140, 34), (255, 158, 44), (255, 172, 60), (250, 178, 82), (240, 178, 96)])
    colour = colour * (1 + 0.10 * (noise(d * 0.5, t * 12, 2) - 0.5))[..., None]
    colour = cheeks(colour, h, d, k, ring, (150, 72, 24), (255, 206, 106))
    ragged = 0.55 * (noise(d * 0.9, down * 0.9, 14) - 0.5)
    blotch = np.zeros(d.shape)
    for at, height, radius in BLOTCHES:
        blotch = np.maximum(blotch, step(1.18, 0.86, np.hypot(d - at, h - height) / radius + ragged) * (k > 1.0))
    crown = step(0.50, 0.58, noise(d * 0.48 + 7, down * 0.55 + 1, 52) + 0.3 * ragged) * step(1.7, 1.2, k) * step(3.0, 4.5, d)
    blotch = np.maximum(blotch, crown)
    colour = mix(colour, ramp(k, [0, 2, 4, 6], [(48, 32, 32), (62, 40, 38), (86, 54, 46), (140, 88, 60)]), 0.90 * blotch)
    lip, fold, line = lips(h, d)
    colour = mix(colour, (255, 176, 74), 0.60 * lip * (1 - 0.75 * blotch))
    colour = mix(colour, (138, 66, 26), 0.60 * fold)
    colour = mix(colour, (92, 44, 26), 0.75 * line)
    return mix(colour, (48, 28, 24), 0.80 * (np.hypot((d - 4.6) / 0.42, (h - 9.9) / 0.42) < 1))


def paint_jaw(attrs, male):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    shade = (1 - 0.40 * step(5.6, 3.2, d))[..., None]      # it lies back under the lip
    if male:
        colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(244, 158, 66), (240, 150, 58), (255, 172, 60), (250, 178, 82), (240, 178, 96)])
        return mix(colour, (92, 44, 26), 0.60 * (k < 1.12)) * shade
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(198, 182, 136), (204, 186, 138), (238, 220, 164), (238, 226, 186), (232, 222, 194)])
    return mix(colour, (72, 52, 38), 0.55 * (k < 1.12)) * shade


def paint_eye(attrs, male):
    """A golden iris, darker above, with a thin bluish shine around the round pupil and one highlight, in a dark socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    if male:
        iris, ring, rim, dark = [(206, 128, 46), (176, 104, 40), (128, 76, 38), (88, 54, 34)], (116, 150, 160), [(238, 140, 44), (150, 86, 38), (92, 56, 38), (74, 46, 34)], (44, 28, 28)
    else:
        iris, ring, rim, dark = [(196, 156, 72), (168, 132, 60), (124, 98, 48), (88, 70, 40)], (118, 152, 156), [(208, 184, 120), (150, 128, 80), (108, 90, 56), (94, 78, 48)], (52, 42, 28)
    colour = ramp(b, [-0.9, -0.3, 0.3, 0.9], iris)
    colour = np.where((radius < 0.62)[..., None], ring, colour)
    colour = np.where((radius < 0.49)[..., None], (12, 13, 18), colour)
    colour = np.where((radius > 0.97)[..., None], ramp(b, [-1.2, -0.3, 0.4, 1.2], rim), colour)
    colour = mix(colour, dark, 0.78 * (radius > 0.88) * (radius <= 1.03))
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.11)[..., None], (246, 248, 244), colour)


THIN = 0.15 * U   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=9.0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.4 / DENSITY, 2.8 / DENSITY, m.gap))


def cut(m, dip=0.04):
    """Outline of a fin: the membrane hollows a little between the tips of its rays."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02) & (m.along > -0.5)


# Clear fins cannot be drawn see-through, so they get an olive yellow between the colour of the flank and the water.
CLEAR = [(196, 172, 104), (208, 184, 112), (206, 186, 122), (196, 182, 130)]
RAY = (122, 98, 54)
SHADE = [(66, 50, 50), (58, 52, 62), (54, 58, 78), (48, 50, 66)]       # dorsal fins of the male, with a bluish shine
SHADE_RAY = (104, 122, 156)


def spotted(m, count, seed=0):
    """Dark spots between the rays, in bands that run across the fin and are often broken."""
    band = 0.5 + 0.5 * np.sin(2 * np.pi * (m.along * count + 0.09 * np.sin(m.position * 21 + seed)))
    chance = cell_random(m.cell, np.floor(m.along * count + 0.25), 40 + seed)
    return step(0.42, 0.72, band) * (0.25 + 0.75 * (chance > 0.42))


def paint_first(m, male):
    """The membrane ends below the tips of the spines, which run on as free threads."""
    limit = 0.70 + 0.10 * np.abs(2 * np.clip(m.across, 0, 1) - 1) ** 2
    thread = (m.ray < 0.21 * U) & (m.along <= 1.02) & (m.along > -0.5)
    keep = m.inside & (m.along <= limit) | thread
    if male:
        colour = rays_of(m, ramp(m.along, [0, 0.25, 0.55, 0.75], SHADE), SHADE_RAY, 0.60)
        colour = mix(colour, (246, 148, 46), 0.85 * (m.along > limit - 0.09))
        return colour, keep
    colour = mix(ramp(m.along, [0, 0.35, 0.7, 1], CLEAR), (98, 76, 44), 0.60 * spotted(m, 3.6))
    colour = rays_of(m, colour, RAY, 0.60)
    return mix(colour, (222, 200, 134), 0.65 * (m.along > limit - 0.07)), keep


def paint_second(m, male):
    if male:
        colour = rays_of(m, ramp(m.along, [0, 0.3, 0.7, 1], SHADE), SHADE_RAY, 0.60, branch=0.6)
        colour = mix(colour, (236, 146, 56), 0.70 * spotted(m, 1.0, 2) * (m.along < 0.35) * (m.ray > 0.3 * U))
        return mix(colour, (246, 150, 48), 0.85 * (m.along > 0.90)), cut(m)
    colour = mix(ramp(m.along, [0, 0.25, 0.75, 1], CLEAR), (104, 82, 48), 0.50 * spotted(m, 3.2))
    colour = rays_of(m, colour, RAY, 0.58, branch=0.7)
    return mix(colour, (224, 206, 146), 0.65 * (m.along > 0.92)), cut(m)


def paint_anal(m, male):
    if male:
        colour = rays_of(m, ramp(m.along, [0, 0.35, 1], [(214, 136, 62), (128, 88, 72), (56, 56, 76)]), (92, 78, 86), 0.45)
        return mix(colour, (132, 176, 206), 0.75 * (m.along > 0.86)), cut(m, 0.08)
    colour = rays_of(m, ramp(m.along, [0, 0.4, 1], [(206, 190, 138), (178, 160, 108), (124, 106, 70)]), (110, 90, 54), 0.50)
    return mix(colour, (220, 208, 164), 0.60 * (m.along > 0.86)), cut(m, 0.08)


def paint_pectoral(m, male):
    if male:
        colour = ramp(m.along, [0, 0.2, 0.6, 1], [(226, 124, 32), (240, 142, 42), (236, 156, 66), (206, 146, 82)])
        colour = mix(colour, (92, 56, 42), 0.62 * spotted(m, 3.4) * (m.along > 0.08) * (m.along < 0.9) )
        return rays_of(m, colour, (156, 84, 34), 0.60, branch=0.6), cut(m, 0.04)
    colour = ramp(m.along, [0, 0.10, 0.3, 0.75, 1], [(122, 100, 54), (150, 126, 68), (176, 150, 80), (174, 152, 88), (160, 146, 96)])
    colour = mix(colour, (116, 94, 52), 0.34 * spotted(m, 3.6) * (m.along < 0.9))
    colour = rays_of(m, colour, (108, 86, 44), 0.60, branch=0.6)
    return mix(colour, (206, 192, 140), 0.45 * (m.along > 0.955)), cut(m, 0.04)


def paint_caudal(m, male):
    if male:
        colour = rays_of(m, ramp(m.along, [0, 0.2, 0.6, 1], [(126, 78, 50), (78, 56, 54), (60, 56, 70), (52, 52, 66)]), (112, 104, 118), 0.50, branch=0.55)
        flame = step(0.13, 0.07, np.minimum(m.position, 1 - m.position)) * (m.along > 0.05)
        colour = mix(colour, (244, 152, 52), 0.80 * flame)
        streaks = (np.abs(m.across - 0.5) < 0.28) & (cell_random(m.cell, 3, 19) > 0.45) & (m.along > 0.12) & (m.along < 0.72)
        return mix(colour, (232, 140, 50), 0.55 * streaks * (1 - flame)), cut(m, 0.03)
    colour = mix(ramp(m.along, [0, 0.25, 0.75, 1], CLEAR), (116, 92, 52), 0.36 * spotted(m, 4.2) * (m.along > 0.1) * (m.along < 0.9))
    colour = rays_of(m, colour, RAY, 0.58, branch=0.55)
    return mix(colour, (218, 204, 152), 0.55 * (m.along > 0.94)), cut(m, 0.03)


def paint_sucker(attrs, male):
    """The sucker: a pale fleshy cup with rays running out to its thick rim."""
    radius, angle = np.hypot(attrs[..., 0], attrs[..., 1]), np.degrees(np.arctan2(attrs[..., 0], attrs[..., 1]))
    ray = np.abs((angle / 360 * 20) % 1 - 0.5) < 0.18
    shades = [(168, 116, 74), (206, 146, 88), (246, 190, 114), (238, 160, 74)] if male else [(150, 130, 96), (188, 168, 124), (232, 218, 176), (220, 202, 152)]
    colour = ramp(radius, [0.2, 0.55, 0.85, 1.1], shades)
    return mix(colour, (120, 78, 48) if male else (122, 102, 70), 0.42 * ray * ((radius < 0.78) | (radius > 0.98)))


def paint(model, parts, male):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye), ("sucker", paint_sucker)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, male)[mask], True
    for name, plain in (("mouth", (236, 170, 108) if male else (214, 186, 146)), ("gills", (84, 44, 28) if male else (72, 54, 36))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in {"first": paint_first, "second": paint_second, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral}.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), male)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def pulse(phase, start, end):
    """Rises from 0 to 1 and falls back between two phases."""
    return np.sin(np.pi * np.clip((phase - start) / (end - start), 0, 1)) ** 2


def animations():
    clips, sine = {}, animkit.sine

    # Lying on its sucker, propped on the pectoral fins. It breathes, scrapes at the rock, looks aside for a moment and
    # twitches a fin. Nothing here lifts or tips the body, so that the sucker keeps its hold.
    idle = animkit.Clip(3.0, 60)

    def look(phase):                    # a quick turn, held for a while, and back
        return step(0.42, 0.49, phase) - step(0.80, 0.90, phase)
    idle.rotate("body", lambda phase: (0, 3.5 * look(phase), 0))
    idle.rotate("rear", lambda phase: (0, -4.5 * look(phase), 0))
    idle.rotate("tail", lambda phase: (0, 1.0 * look(phase) + 0.9 * sine(phase, 1), 0))
    idle.rotate("caudal_fin", lambda phase: (0, 1.8 * sine(phase, 1, 50), 0))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, sine(phase, 3)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-9.0 * (pulse(phase, 0.12, 0.20) + pulse(phase, 0.21, 0.29) + 0.8 * pulse(phase, 0.62, 0.72)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (2.0 * sine(phase, 3, 60) + 5.0 * pulse(phase, 0.44, 0.56)), 0))
    clips["idle"] = idle

    # A short hop from stone to stone: the pectoral fins scull together, the tail wags, the anal fin is spread.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -2.4, 0), ("rear", 6.0, 50), ("tail", 8.5, 100), ("caudal_fin", 12.0, 150)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 20 * sine(phase, 2)), s * (4 + 10 * sine(phase, 2, 80))))
    swim.track("root", "position", lambda phase: (0, (3.6 + 1.4 * sine(phase, 1)) * U, 0))
    swim.rotate("root", lambda phase: (-2.5 * sine(phase, 1, 270), 0, 0))
    swim.hold("pelvic_left", "scale", (0.85, 0.6, 1)).hold("anal_fin", "scale", (1, 1.4, 1))
    swim.hold("dorsal_fin_1", "rotation", (-14, 0, 0)).hold("dorsal_fin_2", "rotation", (-3, 0, 0))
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
    flop.rotate("jaw", lambda phase: (3 + 6 * max(0.0, sine(phase, 2, 40)), 0, 0))
    fold_fins(flop)
    clips["flop"] = flop
    clips["climb"] = climb()
    return clips


CLIMB_STEP = 2.0        # way of mouth and sucker while they climb, each, in percent of the length


def climb():
    """Up a wet rock face. The game turns the fish nose up with its belly to the rock and moves it evenly. So whatever holds on
    sinks slowly back against the fish and is then set forward at once: first the mouth and with it the body, half
    a loop later the sucker. The body stays straight; only the tail trembles."""
    clip, sine = animkit.Clip(2.0, 80), animkit.sine

    def way(phase):         # 0.5 at its foremost, -0.5 at its hindmost
        phase = phase % 1
        return -0.5 + phase / 0.3 if phase < 0.3 else 0.5 - (phase - 0.3) / 0.7

    def eased(phase):       # rounds the turning points
        return float(np.mean([way(phase + shift) for shift in np.linspace(-0.05, 0.05, 9)]))
    clip.track("body", "position", lambda phase: (0, 0, -CLIMB_STEP * U * eased(phase)))
    # the sucker hangs on the body, so the body's own movement is taken away from it
    clip.track("pelvic_left", "position", lambda phase: (0, 0.5 * U * pulse(phase, 0.5, 0.8), -CLIMB_STEP * U * (eased(phase - 0.5) - eased(phase))))
    # the head comes off the rock for a moment while the mouth reaches forward, and the lips spread as they take hold
    clip.rotate("body", lambda phase: (-1.6 * pulse(phase, 0.0, 0.32), 0, 0))
    clip.rotate("rear", lambda phase: (1.6 * pulse(phase, 0.0, 0.32), 0, 0))
    clip.rotate("jaw", lambda phase: (-3 + 7 * pulse(phase, 0.02, 0.40), 0, 0))
    for bone, degrees, lag in (("tail", 2.2, 0), ("caudal_fin", 4.5, 60)):
        clip.rotate(bone, lambda phase, a=degrees, l=lag: (0, a * sine(phase, 9, l), 0))
    for side, sign in (("right", 1), ("left", -1)):
        clip.hold(f"pectoral_{side}", "rotation", PECTORALS_FLAT * (1, sign, sign))
    clip.hold("dorsal_fin_1", "rotation", (-24, 0, 0)).hold("dorsal_fin_2", "rotation", (-6, 0, 0))
    return clip


PECTORALS_FLAT = np.array([-47.6, -6.7, 15.3])      # lays the right pectoral fin on the rock


def fold_fins(clip):
    """Both dorsal fins laid back, the pectorals pressed to the body and the sucker drawn up to the breast."""
    for side, sign in (("right", 1), ("left", -1)):
        clip.hold(f"pectoral_{side}", "rotation", (0, sign * 36, -sign * 15))
    clip.hold("pelvic_left", "scale", (0.8, 0.5, 1))
    clip.hold("dorsal_fin_1", "rotation", (-26, 0, 0)).hold("dorsal_fin_2", "rotation", (-7, 0, 0))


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
