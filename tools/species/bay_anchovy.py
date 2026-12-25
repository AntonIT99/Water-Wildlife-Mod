"""Bay anchovy (Anchoa mitchilli): model, texture and animations.

    python tools/species/bay_anchovy.py            writes the three asset files
    python tools/species/bay_anchovy.py --layout   writes a texture that shows the layout instead

A fish of 7 cm total length at real size: 16 units to the block, so 1.12 units from the tip of the snout to
the tips of the tail. Lengths `d` behind the snout and heights `h` above its tip are given in percent of the
total length; the belly is at y = 0.2. The outline was measured on a living fish exactly from the side and
checked against four others: 15.6 % deep, less than half as wide, with a deep tail stalk.

What sets it apart from the European anchovy: the snout is short and blunt with the eye close behind it, the
dorsal fin stands far back, right over the start of a long anal fin, and the body is glassy. Only the head,
the sac around the guts and a stripe along the flank are silver; the flesh is pale grey-green with rows of
fine dark dots. The texture has no half-clear texels, so the glass is painted as pale, slightly warm flesh.

It swims in enormous shoals, so it is made of few faces. The skin is one closed loft; the part of it below
the mouth moves with the jaw, and from afar the whole is drawn as one.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "bay_anchovy"
WIDTH, HEIGHT = 256, 128
LENGTH = 1.12
U = LENGTH / 100            # one percent of the length
TEXELS = 2.7                # to the percent
DENSITY = TEXELS / U        # texels per unit
EYE_DENSITY = 320
SNOUT = 0.2 + 8.35 * U      # height of the tip of the snout


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk without the fins: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.70, -1.00, 0.90),
    (1.6, 2.35, -3.60, 2.05),
    (4.0, 3.55, -4.75, 2.75),
    (10.4, 5.45, -7.10, 3.60),
    (14.0, 6.55, -8.05, 3.80),
    (20.0, 7.20, -8.35, 3.90),
    (30.0, 7.75, -7.90, 3.85),
    (40.0, 8.00, -7.20, 3.50),
    (47.5, 7.90, -6.65, 3.05),
    (60.0, 7.25, -4.75, 2.25),
    (73.0, 6.35, -2.65, 1.45),
    (84.0, 5.95, -2.15, 0.80),
    (90.0, 6.10, -2.30, 0.55),
])
# body | rear | tail | caudal fin. Both unpaired fins stand on the rear, which begins right in front of them.
JOINTS = (47.5, 73.0, 84.0)
AXIS = 1.9                  # height of the middle of the tail stalk
# Cross-sections: for the four points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back.
# The widest point lies below the middle: so the flank looks up a little into the light and shines.
BODY_SHAPE = [(0.54, 0.065), (0.90, 0.305), (1.00, 0.640), (0.72, 0.900)]
TAIL_SHAPE = [(0.58, 0.075), (0.90, 0.310), (1.00, 0.640), (0.70, 0.900)]
POINTS = 6      # of a half ring
WIDEST = 3      # index of the widest point, where the texture is anchored
LIP = 4         # index of the point that is the edge of the mouth on the head
STEP = (0.0, 0.003, 0.0065, 0.0075, 0.005, 0.0)      # how far the gill cover stands out from the shoulder
MOUTH = [(1.5, -2.95), (10.0, -6.05), (13.6, -7.30)]  # the line where the jaws meet, from the front to its corner


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    return np.interp(d, [p[0] for p in MOUTH], [p[1] for p in MOUTH])


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def face_ring(points):
    """Half ring of the head, each point given as share of the half width, h and d."""
    return np.array([(x * half_width(d), y(h), z(d)) for x, h, d in points])


def rings():
    gill = section([17.4, 18.2, 20.4, 21.0, 18.8, 16.2], BODY_SHAPE)
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.002, 0)], axis=1)
    # the flesh of the tail stalk runs out thin over the base of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 2] += np.array([1.5, 2.6, 3.4, 3.4, 2.6, 1.5]) * U
    return [
        # The blunt tip of the snout ends below in a level edge, from which its underside runs back to the mouth.
        face_ring([(0, 0.95, 0.25), (0.75, 0.70, 0.30), (1.05, 0.15, 0.40), (1.05, -0.65, 0.45), (0.80, -1.45, 0.55), (0, -1.50, 0.45)]),
        face_ring([(0, 2.45, 1.7), (0.62, 2.05, 1.7), (1.02, 0.80, 1.8), (1.06, -0.90, 1.8), (0.74, -2.95, 1.5), (0, -3.55, 1.5)]),
        face_ring([(0, 5.45, 10.4), (0.58, 4.75, 10.4), (0.92, 2.60, 10.4), (1.00, -2.00, 10.4), (0.74, -6.05, 10.0), (0, -7.00, 10.0)]),
        face_ring([(0, 6.55, 14.0), (0.56, 5.65, 14.2), (0.91, 2.40, 15.0), (1.00, -2.60, 15.0), (0.70, -7.30, 13.6), (0, -8.05, 13.2)]),
        gill,
        shoulder,
        section([32.0, 32.0, 32.0, 32.0, 31.4, 31.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(60.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


JAW_TIP, CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 7, 9, 10
EYE = dict(d=6.7, h=0.15, radius=3.15 * U)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 60), "dorsal": (48, 64), "anal": (100, 64), "eye": (190, 64), "mouth": (220, 64), "gills": (228, 64), "crease": (236, 64),
          "throat": (244, 64), "pectoral": (100, 98), "pelvic": (150, 98)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL = (48.3, 60.0)
ANAL = (49.6, 72.6)


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # One short triangular dorsal fin with a slightly hollow rear edge.
    bases = np.linspace(*DORSAL, 12)
    dorsal = between(bases, [(53.6, 17.0), (54.5, 17.7), (55.5, 17.4), (56.5, 16.2), (57.5, 14.8), (58.5, 13.5), (59.5, 12.4), (60.5, 11.5), (61.5, 10.7), (62.5, 10.0), (63.4, 9.4), (64.2, 8.8)])
    # The anal fin is twice as long, highest in front, and runs on low to the tail stalk.
    bases = np.linspace(*ANAL, 21)
    d = np.linspace(52.4, 75.6, 21)
    drop = np.interp(d, [52.4, 53.6, 55.0, 58.0, 62.0, 68.0, 75.6], [5.2, 6.7, 6.5, 4.9, 3.7, 2.7, 1.7])
    anal = between(bases, [(a, float(bot(a)) - b) for a, b in zip(d, drop)], down=True)

    # Tail fin: deeply forked, with pointed lobes.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.75, 0.90, 1.0]
    far = np.interp(np.abs(spread), share, [90.4, 91.4, 93.7, 96.2, 98.4, 99.5, 100.0])
    wide = np.interp(np.abs(spread), share, [0, 0.8, 2.4, 4.4, 6.7, 8.5, 9.6])
    caudal = [((84.6 * U, float(y(AXIS + 3.8 * t))), ((d - 0.4 * (t > 0) * abs(t)) * U, float(y(AXIS + np.sign(t) * w)))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 7):
        length = np.interp(t, [-1, -0.6, -0.2, 0.3, 0.7, 1], [4.0, 5.8, 7.8, 9.6, 10.6, 10.6]) * U
        a = np.radians(-4 + 10 * t)
        base = np.array([0.3 * t, 1.0 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(a), np.sin(a)]))))
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(0.6, -0.6, 5), [(5.3, 1.1), (5.3, 0.35), (4.6, -0.45), (3.6, -1.0), (2.7, -1.3)])]
    more = dict(pad=0.008, embed=0.020)
    return {
        "dorsal": Fin(dorsal, [0, 2, 11], **more),
        "anal": Fin(anal, [0, 3, 9, 20], **more),
        "caudal": Fin(caudal, [0, 4, 9, 14, 18], pad=0.008, embed=0.030),
        "pectoral": Fin(pectoral, [0, 2, 6], **more),
        "pelvic": Fin(pelvic, [0, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([2.75 * U, y(-6.1), z(21.6)])
PECTORAL_ALONG = unit([0.30, -0.10, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.55, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.3 * U, y(-6.8), z(37.0)])
PELVIC_ALONG = unit([0.22, -0.26, 0.94])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, -0.66, 0]), PELVIC_ALONG))
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away
UNSEEN = []                                 # set by build(): skin that only the version seen from afar shows
FAR_TOLERANCE = 0.0098


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(0)), 0))
    body = model.bone("body", "root", (0, float(y(0)), float(z(34))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(MOUTH[-1][1])), float(z(MOUTH[-1][0]))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(DORSAL[1]))) - 0.008, float(z(DORSAL[1]))))
    model.bone("anal_fin", "rear", (0, float(y(bot(ANAL[0]))) + 0.008, float(z(ANAL[0]))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    flip = np.array([-1, 1, 1])

    def patch(name, count=4):
        u, v = LAYOUT[name]
        return [(u + 1.5, v + 1.5), (u + PATCH - 1.5, v + 1.5), (u + PATCH - 1.5, v + PATCH - 1.5), (u + 1.5, v + PATCH - 1.5)][:count]

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / U
        return 0.0, float(y((top(d) + bot(d)) / 2)), float(z(d))

    UNSEEN.clear()
    for i, k, side, points, flat, attrs in loft.quads():
        uvs = [uv + corner for uv in flat]
        if i < JAW_TIP and k >= LIP:            # from near the underside of the snout is there instead
            UNSEEN.append(Face(points, uvs, island="skin", attrs=attrs, mirrored=side < 0))
            continue
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if JAW_TIP <= i < CORNER_RING and k >= LIP:
            mesh = jaw
        if i == GILL_RING:                      # the step behind the edge of the gill cover, in its own shadow
            name = "crease" if k < 1 else "gills" if k < 4 else "throat"
            mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            mesh.add(points, uvs, inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    # The front of the snout, and its underside back to the mouth.
    tip, front, cheek, hinge = loft.rings[:CORNER_RING + 1]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1), island="skin", mirrored=True)
    skin = lambda i, j: loft.flat[i][j] + corner + (1, 0)
    body.add([tip[LIP], tip[LIP] * flip, front[LIP] * flip, front[LIP]], [skin(0, LIP), skin(0, LIP), skin(1, LIP), skin(1, LIP)], outward=(0, -1, -0.2), island="skin", mirrored=True)
    # the front of the lower jaw
    jaw.add([front[LIP], front[LIP] * flip, front[5]], [skin(1, LIP) + (0, 1), skin(1, LIP) + (0, 1), skin(1, 5)], outward=(0, 0, -1), island="skin", mirrored=True)

    # Palate, back of the mouth and floor of the lower jaw, a hair inside the lips.
    roof = [ring[LIP] * (0.94, 1, 1) + (0, 0.002, 0) for ring in (front, cheek, hinge)]
    floor = [ring[LIP] * (0.94, 1, 1) - (0, 0.0003, 0) for ring in (front, cheek, hinge)]
    for a, b in zip(roof, roof[1:]):
        body.add([a, a * flip, b * flip, b], patch("mouth"), outward=(0, -1, 0), island="mouth")
    for a, b in zip(floor, floor[1:]):
        jaw.add([a, a * flip, b * flip, b], patch("mouth"), outward=(0, 1, 0), island="mouth")
    body.add([roof[2], roof[2] * flip, hinge[5] + (0, 0.002, 0)], patch("mouth", 3), outward=(0, 0, -1), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It shows the skin that lies over it.
    for index, mesh, depth in ((FIRST_REAR, rear, 0.026), (FIRST_TAIL, tail, 0.018), (FIRST_CAUDAL, caudal, 0.012)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.92, 0.97, 1) + centre - (0, 0, depth)
        shift = np.array([depth * DENSITY, 0])
        for a, b in zip(range(POINTS), range(1, POINTS)):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])], [uv + corner for uv in (loft.flat[index][a] - shift, loft.flat[index][a], loft.flat[index][b], loft.flat[index][b] - shift)],
                         inside=centre, island="skin", mirrored=True)

    # The end of the tail stalk is closed, because one looks into it between the ragged ends of the skin.
    end, flat = loft.rings[FIRST_CAUDAL] - (0, 0, 0.002), loft.flat[FIRST_CAUDAL] + corner
    for a, b in ((0, 1), (1, 4), (4, 5)):
        caudal.add([end[a], end[a] * flip, end[b] * flip, end[b]], [flat[j] for j in (a, a, b, b)], outward=(0, 0, 1), island="skin", mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=LIP, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=FAR_TOLERANCE)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the cheek, looking where the cheek looks. Returns a flat square that stands
    for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((1, 2), (2, 2), (2, 3), (1, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, float(y(EYE["h"])), float(z(EYE["d"]))])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(share, angle, height):
        a, b = EYE["radius"] * share * np.cos(angle), EYE["radius"] * share * np.sin(angle)
        return spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE_RIM, a, -0.002) for a in angles]
    inner = [eye_point(0.66, a, 0.0070) for a in angles]
    for side in (1, -1):
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, spot[1], spot[2]), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [eye_point(1.0, a, 0.008)[:2] for a in np.radians([45, 135, 225, 315])]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flank is painted much paler than it is
# to appear.

STRIPE = ([0, 20, 30, 50, 73, 90], [2.7, 2.7, 2.55, 2.3, 1.95, 1.9])          # height of its middle
STRIPE_HALF = ([19, 26, 40, 60, 80, 90], [0.60, 0.85, 1.05, 1.15, 1.25, 1.3])  # half its breadth
# The silver sac around the guts ends in a dark, curved line in front of the anal fin.
SAC_END = [(45.2, 1.6), (47.6, -0.6), (48.8, -3.2), (49.3, -6.8)]
BACK = ([0.0, 0.8, 1.8, 3.2, 5.4], [(142, 140, 96), (166, 168, 126), (200, 207, 178), (194, 202, 172), (172, 179, 144)])
GLASS = ([0.0, 0.7, 2.5, 6.0, 9.0], [(196, 201, 176), (222, 229, 210), (234, 241, 226), (238, 245, 232), (228, 234, 218)])
SILVER = ([0.0, 0.8, 3.0, 6.0, 9.0], [(208, 222, 226), (230, 243, 250), (238, 249, 255), (244, 252, 255), (250, 255, 255)])
DOT = (82, 78, 46)


def dots(xs, ys, spacing, chance, seed):
    """Single dark texels in rows, every second row set off, as the scales they edge are."""
    row = np.floor(ys / 2)
    column = np.floor((xs + (row % 2) * spacing / 2) / spacing)
    place = np.floor((xs + (row % 2) * spacing / 2) % spacing)
    spot = np.floor(paintkit.cell_random(column, row, seed) * 2)
    return (ys % 2 == 0) & (place == spot) & (paintkit.cell_random(column, row, seed + 1) < chance)


def paint_skin(mask, attrs):
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    d, h = (attrs[..., 2] + LENGTH / 2) / U, (attrs[..., 1] - SNOUT) / U
    k, ring, t = (attrs[..., i] for i in (3, 4, 5))
    middle, half = np.interp(d, *STRIPE), np.interp(d, *STRIPE_HALF)
    above, below = h - middle - half, middle - half - h

    # Flesh like frosted glass; the muscles show in it as faint chevrons that meet at the stripe.
    back, glass = ramp(above, *BACK), ramp(below, *GLASS)
    muscle = ((d + 0.55 * np.abs(h - middle)) / 2.6) % 1 < 0.34
    glass *= (1 - 0.045 * muscle * step(0.3, 1.0, below))[..., None]
    back *= (1 - 0.035 * muscle * step(0.8, 1.6, above))[..., None]
    back *= (1 + 0.05 * (noise(d * 0.3, t * 8, 3) - 0.5))[..., None]
    colour = np.where((above > 0)[..., None], back, glass)

    # The sac: silver with oblique blue shades between the ribs, leaden towards its end.
    end = np.interp(-h, [-p[1] for p in SAC_END], [p[0] for p in SAC_END])
    sac = (below > 0) & (d < end)
    silver = ramp(below, *SILVER)
    ribs = ((d + 0.45 * below) / 2.2) % 1 < 0.40
    silver = mix(silver, (184, 212, 236), 0.42 * ribs * step(0.4, 1.2, below) * step(7.0, 5.0, below) * step(43, 36, d))
    silver = mix(silver, (234, 214, 226), 0.40 * step(0.5, 0.8, noise(d * 0.2, t * 6, 5)))
    silver = mix(silver, (186, 192, 204), 0.55 * step(36, 46, d) * step(-6.5, -4.0, h))
    colour = np.where(sac[..., None], silver, colour)
    line, _ = paintkit.polyline_distance(d, h, SAC_END)
    colour = mix(colour, (104, 100, 82), 0.62 * (line < 0.28) * (below > 0) * (h > -6.0))

    # The bright stripe, with the narrow dark line that sets it off from the back.
    inside = (above <= 0) & (below <= 0)
    centre = np.abs(h - middle) / half
    stripe = ramp(centre, [0.0, 0.55, 1.0], [(255, 255, 252), (252, 252, 246), (232, 234, 226)])
    stripe = mix(stripe, (255, 226, 214), 0.45 * step(0.45, 0.7, noise(d * 0.35, 3, 8)) * step(40, 60, d))
    colour = np.where(inside[..., None], stripe, colour)
    colour = mix(colour, (112, 106, 62), 0.62 * (above > 0) * step(0.85, 0.15, above) * step(84, 78, d))

    # Rows of dots on the back, thinner downwards; a double row beside the dorsal ridge and one along the anal fin.
    depth = top(d) - h
    on_back = (above > 0.7) & (d > 15) & (d < 85)
    many = on_back * np.interp(t, [0.0, 0.10, 0.22, 0.32], [0.95, 0.70, 0.38, 0.0])
    colour = mix(colour, DOT, 0.58 * dots(xs, ys, 4, many, 11))
    colour = mix(colour, DOT, 0.50 * (t < 0.030) * on_back * (xs % 3 < 2))
    along_anal = (t > 0.945) * (d > ANAL[0]) * (d < 84)
    colour = mix(colour, (70, 66, 48), np.where(d < ANAL[1] + 2, 0.72, 0.45) * along_anal * (xs % 3 < 2))

    # The stalk runs out into the fin: it breaks up between the bases of the rays and ends ragged.
    into = step(FIRST_CAUDAL - 0.10, FIRST_CAUDAL + 0.95, ring)
    colour = mix(colour, CAUDAL_BASE, 0.65 * into)
    colour = mix(colour, (112, 104, 70), 0.40 * (ring > FIRST_CAUDAL + 0.08) * (ring < FIRST_CAUDAL + 0.30))
    SKIN_CUT[:] = (into > 0.42 + 0.52 * paintkit.cell_random(np.floor(h * 0.9), 0, 24)) & mask

    # shadow under the edge of the gill cover
    colour *= (1 - 0.16 * step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 0.8) * (k < 4.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t, xs, ys), colour)


CAUDAL_BASE = (222, 225, 200)
PREOPERCLE = [(12.4, 3.0), (13.0, 0.5), (14.0, -2.6), (14.9, -5.2), (14.6, -7.0)]  # its edge: slanting back and down, as the long jaws demand


def paint_head(h, d, k, ring, t, xs, ys):
    """Glassy olive crown with gold flecks, clear yellowish snout, bright plates."""
    fleck = paintkit.cell_random(xs // 2, ys, 2)
    edge = np.interp(d, [0, 3, 8, 14, 21], [1.4, 2.5, 3.6, 3.5, 3.3])
    above = h - edge
    crown = ramp(above, [0.0, 0.6, 1.6, 3.5], [(180, 180, 142), (156, 153, 106), (146, 143, 98), (160, 161, 118)])
    plate = ramp(-above, [0.0, 1.2, 5.0, 8.0, 12.0], [(222, 234, 234), (238, 248, 252), (240, 250, 255), (238, 248, 255), (248, 254, 255)])
    head = np.where((above > 0)[..., None], crown, plate)
    # the brain shows dark through the skull behind the eyes, among scales of gold and green
    nape = (above > 0.3) * step(8.0, 10.0, d) * step(18.5, 15.5, d)
    head = mix(head, (98, 92, 58), 0.50 * nape * (fleck < 0.45))
    head = mix(head, (196, 188, 112), 0.50 * nape * (fleck > 0.80))
    head = mix(head, (130, 164, 98), 0.45 * nape * (fleck > 0.66) * (fleck <= 0.80))

    silver = above <= 0
    line, _ = paintkit.polyline_distance(d, h, PREOPERCLE)
    edge_d = np.interp(-h, [-p[1] for p in PREOPERCLE], [p[0] for p in PREOPERCLE])
    behind = silver & (d > edge_d)
    # the gill cover is thin and lets the gills shimmer through, blue
    blue = np.hypot((d - 17.7 + 0.12 * h) / 1.7, (h + 0.6) / 2.7)
    head = mix(head, (150, 196, 228), behind * (0.28 * (blue < 1.0) + 0.22 * (blue < 0.66)))
    head = mix(head, (248, 226, 226), 0.40 * behind * step(-3.0, -5.0, h))
    head = mix(head, (146, 160, 164), 0.55 * (line < 0.24) * silver)
    head = mix(head, (255, 255, 252), 0.70 * (line >= 0.24) * (line < 0.70) * behind)
    # the rear edge of the gill cover: a pale rim, then a thin dark line
    head = mix(head, (255, 255, 252), 0.60 * (ring > GILL_RING - 0.20) * silver)
    head = mix(head, (120, 130, 120), 0.60 * (ring > GILL_RING - 0.075) * (k > 0.8) * (k < 4.6))

    # The snout is clear flesh with a tint of yellow, peppered at its tip.
    snout = step(4.2, 1.8, d - 0.25 * h)
    over = h - np.where(d < MOUTH[-1][0], mouth(d), MOUTH[-1][1] - 0.25 * (d - MOUTH[-1][0]))
    head = mix(head, (224, 220, 178), 0.85 * snout * (over > 0))
    head = mix(head, (200, 192, 130), 0.60 * step(1.5, 0.4, d) * (over > 0))
    head = mix(head, (112, 100, 56), 0.50 * step(3.0, 1.0, d) * (over > 0.4) * (fleck > 0.80))
    head = mix(head, (74, 68, 48), 0.65 * (np.hypot(d - 2.7, h - 1.5) < 0.30))  # nostril

    # The long upper jaw bone, bright along the mouth and beyond its corner; the slender lower jaw below.
    broad = np.interp(d, [1.4, 5.0, 11.0, 15.0], [0.80, 1.20, 1.60, 1.10])
    bone = (d > 1.6) & (d < 15.0) & silver
    head = mix(head, (255, 255, 254), 0.85 * bone * (over > 0.5) * (over < broad))
    head = mix(head, (176, 190, 194), 0.40 * bone * (over >= broad) * (over < broad + 0.36))
    head = mix(head, (92, 98, 92), 0.72 * (d > 1.3) * (d < 14.0) * step(0.62, 0.15, over) * (over > -0.3))
    lower = (k > LIP) & (ring >= JAW_TIP) & (ring < CORNER_RING)
    head = mix(head, (232, 240, 240), 0.8 * lower)
    head = mix(head, (150, 140, 90), 0.65 * lower * step(3.6, 2.0, d))
    # the eye sits in a dusky ring, darkest above
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / (EYE["radius"] / U)
    head = mix(head, (112, 116, 96), 0.42 * step(1.22, 1.02, socket) * np.where(h > EYE["h"], 1.0, 0.45))
    return head


def paint_eye(attrs):
    """A very large eye: silver iris, a dark arc above, a round black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.6, 1.0], [(244, 250, 252), (240, 247, 250), (222, 232, 236), (150, 156, 148)])
    colour = mix(colour, (255, 255, 255), 0.6 * (radius < 0.62))
    colour = np.where((radius < 0.47)[..., None], (10, 12, 16), colour)
    colour = mix(colour, ramp(b, [-0.8, 0.5], [(176, 188, 190), (88, 88, 76)]), step(0.80, 0.90, radius))
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.20)) < 0.13)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.0


RAY = 0.0021  # half the width of a painted ray


def sheet(m, tones, ray_colour, strength, leading=None, dotted=0.0, seed=7):
    """A clear fin with soft rays: membrane, rays, single dark dots on them, and, if wanted, a darker front ray."""
    colour = ramp(m.along, *tones)
    colour *= (1 + 0.06 * (noise(m.position * 20, m.along * 5, seed) - 0.5))[..., None]
    on_ray = m.ray < RAY
    colour = mix(colour, ray_colour, strength * on_ray)
    colour = mix(colour, DOT, dotted * on_ray * (paintkit.cell_random(np.floor(m.position * (m.count - 1) + 0.5), np.floor(m.along * 11), seed) > 0.55))
    if leading is not None:
        colour = mix(colour, leading, 0.60 * (m.position < 0.06))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across)) | on_ray


def paint_dorsal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(212, 217, 192), (230, 235, 218), (224, 229, 212)]), (186, 188, 158), 0.50, leading=(152, 150, 114), dotted=0.35)


def paint_anal(m):
    return sheet(m, ([0.0, 0.4, 1.0], [(226, 231, 216), (238, 243, 233), (232, 238, 228)]), (202, 207, 188), 0.55, seed=8)


def paint_pelvic(m):
    return sheet(m, ([0.0, 1.0], [(194, 200, 190), (182, 189, 179)]), (160, 166, 152), 0.5, seed=9)


def paint_pectoral(m):
    return sheet(m, ([0.0, 0.4, 1.0], [(196, 202, 190), (188, 194, 180), (178, 184, 170)]), (152, 156, 138), 0.5, leading=(132, 132, 108), seed=10)


def paint_caudal(m):
    """Clear, with a yellowish base and dusky dots along the rays; its rear edge is dusky."""
    outer = np.abs(m.position - 0.5) * 2
    colour, alpha = sheet(m, ([0.0, 0.30, 0.75, 1.0], [CAUDAL_BASE, (230, 234, 216), (220, 224, 206), (188, 189, 168)]), (184, 184, 152), 0.50, dotted=0.40, seed=12)
    return mix(colour, (142, 139, 108), 0.50 * step(0.88, 0.95, outer)), alpha


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces + UNSEEN, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (150, 128, 122)), ("gills", (128, 138, 134)), ("crease", (120, 116, 76)), ("throat", (206, 214, 210))):
        u, v = LAYOUT[name]
        colour[v:v + PATCH, u:u + PATCH], alpha[v:v + PATCH, u:u + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~SKIN_CUT & (mask | ~paintkit.grow(SKIN_CUT, 2))  # with the margin beside what is cut
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    def fold(clip, back, below):
        """Lowers the dorsal and anal fins into the body."""
        clip.hold("dorsal_fin_2", "position", (0, -back, 0))
        clip.hold("anal_fin", "position", (0, below, 0))

    # Hovering: a light beat keeps running through the tail while the pectoral fins scull in turn.
    idle = animkit.Clip(2.0, 48)
    animkit.yaw_wave(idle, [("body", -0.6, 0), ("rear", 1.8, 55), ("tail", 4.0, 105), ("caudal_fin", 6.0, 160)], cycles=4)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 12 * sine(phase, 4, l)), s * 7 * sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.012 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one and a half lengths a second: three small beats a second, all of them behind the guts.
    swim = animkit.Clip(0.333, 12)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 3.8, 60), ("tail", 7.8, 115), ("caudal_fin", 11.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", (0, sign * 9, 0))
        swim.hold(f"pelvic_{side}", "rotation", (6, sign * 4, 0))
    fold(swim, 0.008, 0.0)
    clips["swim"] = swim

    # Fleeing: more than six beats a second, wider; the dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.5, 0), ("rear", 9.0, 60), ("tail", 14.0, 115), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 16, 0))
        dart.hold(f"pelvic_{side}", "rotation", (9, sign * 9, 0))
    fold(dart, 0.060, 0.022)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch. The root is lowered so that the flank rests on the ground.
    flop = animkit.Clip(0.9, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    rest = float(half_width(22.0) - y(0))
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, rest + 0.08 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -18), ("tail", -20), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 6 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (3 + 8 * max(0.0, curl(phase))), 0))
    fold(flop, 0.02, 0.006)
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
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
