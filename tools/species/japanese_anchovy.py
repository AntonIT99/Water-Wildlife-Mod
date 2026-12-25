"""Japanese anchovy (Engraulis japonicus): model, texture and animations.

    python tools/species/japanese_anchovy.py            writes the three asset files
    python tools/species/japanese_anchovy.py --layout   writes a texture that shows the layout instead

A fish of 13 cm total length at real size: 16 units to the block, so 2.08 units from the tip of the snout to
the tips of the tail. Lengths `d` behind the snout and heights `h` above its tip are given in percent of the
total length; the belly is at y = 0.2. Measured on photographs of fresh fish from the side and of a living one:
13.3 % deep and almost three quarters as wide. The back runs nearly straight from the nape to the tail, the belly
carries the curve, the tail stalk is stout. The head takes up almost a quarter of the length, the eye is large.
The mouth runs low from a lower jaw that ends well behind the tip of the snout to far behind the eye. The dorsal
fin begins just behind the pelvic fins, the anal fin behind the end of the dorsal.

The blue-black back is narrow. Between it and the brilliant band lies a zone of scales that shimmer sky blue.

It swims in enormous shoals, so scales, gill cover and rays are painted. The skin is one closed loft; the part
of it below the mouth moves with the jaw, and from afar the whole is drawn as one.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "japanese_anchovy"
WIDTH, HEIGHT = 512, 256
LENGTH = 2.08
U = LENGTH / 100            # one percent of the length
TEXELS = 4.5                # to the percent
DENSITY = TEXELS / U        # texels per unit
EYE_DENSITY = 300
SNOUT = 0.2 + 7.50 * U       # height of the tip of the snout


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk without the fins: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.45, -0.60, 0.50),
    (2.0, 1.95, -1.60, 1.60),
    (3.5, 2.80, -2.75, 2.30),
    (9.2, 4.55, -4.95, 3.55),
    (14.0, 5.20, -6.05, 4.15),
    (20.0, 5.60, -6.90, 4.55),
    (23.0, 5.70, -7.20, 4.70),
    (32.0, 5.75, -7.50, 4.85),
    (38.0, 5.60, -7.45, 4.80),
    (45.0, 5.30, -7.15, 4.60),
    (56.0, 4.65, -6.15, 3.90),
    (66.0, 3.85, -4.90, 2.95),
    (76.0, 3.05, -3.60, 1.90),
    (82.0, 2.75, -2.95, 1.30),
    (87.0, 2.65, -2.70, 0.92),
    (91.0, 2.75, -2.80, 0.55),
])
# body | rear | tail | caudal fin. The first joint lies just behind the dorsal fin, which so stands on the
# stiff front part.
JOINTS = (56.0, 76.0, 87.0)
AXIS = -0.05               # height of the middle of the tail stalk
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back.
# The widest point lies a little below the middle: so the upper flank looks up into the light and shines.
BODY_SHAPE = [(0.44, 0.045), (0.79, 0.190), (1.00, 0.615), (0.93, 0.785), (0.69, 0.900), (0.36, 0.975)]
TAIL_SHAPE = [(0.45, 0.050), (0.80, 0.215), (1.00, 0.555), (0.93, 0.755), (0.68, 0.890), (0.35, 0.977)]
POINTS = 8      # of a half ring
WIDEST = 3      # index of the widest point, where the texture is anchored
LIP = 4         # index of the point that is the edge of the mouth on the head
STEP = (0.0, 0.0, 0.007, 0.011, 0.012, 0.010, 0.005, 0.0)  # how far the gill cover stands out from the shoulder
MOUTH = [(3.5, -1.95), (9.2, -3.75), (14.6, -5.05)]  # the line where the jaws meet, from the front to its corner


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
    gill = section([18.0, 18.7, 20.8, 22.7, 22.7, 21.4, 18.9, 16.6], BODY_SHAPE)
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.003, 0)], axis=1)
    # the flesh of the tail stalk runs out thin over the base of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 1.08
    fork[:, 2] += np.array([1.6, 2.4, 3.1, 3.4, 3.1, 2.4, 1.9, 1.6]) * U
    return [
        # The tip of the snout ends below in a level edge, from which its underside runs back to the mouth.
        face_ring([(0, 0.62, 0.15), (0.70, 0.45, 0.20), (1.15, 0.05, 0.30), (1.15, -0.30, 0.35), (0.85, -0.72, 0.45), (0.57, -0.72, 0.40), (0.29, -0.72, 0.35), (0, -0.72, 0.35)]),
        face_ring([(0, 1.95, 2.0), (0.57, 1.72, 2.0), (0.98, 1.00, 2.1), (1.06, -0.35, 2.3), (0.76, -1.95, 3.5), (0.57, -2.45, 3.5), (0.31, -2.70, 3.5), (0, -2.75, 3.5)]),
        face_ring([(0, 4.55, 9.2), (0.53, 4.20, 9.2), (0.91, 2.80, 9.2), (0.99, -0.70, 9.2), (0.85, -3.75, 9.2), (0.67, -4.40, 9.2), (0.35, -4.83, 9.2), (0, -4.95, 9.2)]),
        face_ring([(0, 5.20, 14.0), (0.50, 4.82, 14.3), (0.88, 3.10, 15.0), (1.0, -1.10, 15.6), (0.87, -5.05, 14.6), (0.67, -5.62, 14.1), (0.35, -5.90, 13.7), (0, -5.88, 13.2)]),
        gill,
        shoulder,
        section(36.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(66.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


JAW_TIP, CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 7, 9, 10
EYE = dict(d=6.8, h=0.60, radius=2.80 * U)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (412, 2), "eye": (412, 112), "mouth": (450, 112), "gills": (460, 112), "crease": (470, 112), "throat": (480, 112),
          "dorsal": (2, 142), "anal": (84, 142), "pectoral": (190, 142), "pelvic": (270, 142)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL = (44.8, 55.2)
ANAL = (59.2, 71.4)


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # One short triangular dorsal fin with a slightly hollow rear edge.
    bases = np.linspace(*DORSAL, 13)
    front = [(48.9, 11.0), (49.6, 11.9), (50.2, 12.3)]
    behind = [(50.9, 12.1), (51.6, 11.4), (52.3, 10.5), (53.0, 9.5), (53.7, 8.6), (54.4, 7.8), (55.1, 7.1), (55.8, 6.5), (56.5, 6.0), (57.2, 5.6)]
    dorsal = between(bases, front + behind)
    # The anal fin: longer than the dorsal and lower, falling away quickly behind its front rays.
    bases = np.linspace(*ANAL, 15)
    d = np.linspace(60.4, 74.0, 15)
    drop = np.interp(d, [60.4, 61.7, 63.0, 65.6, 69.0, 74.0], [2.3, 3.9, 4.2, 3.0, 2.0, 1.4])
    anal = between(bases, [(a, float(bot(a)) - b) for a, b in zip(d, drop)], down=True)

    # Tail fin: deeply forked, with pointed lobes.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.75, 0.90, 1.0]
    far = np.interp(np.abs(spread), share, [92.0, 92.8, 94.6, 96.8, 98.7, 99.7, 100.0])
    wide = np.interp(np.abs(spread), share, [0, 0.60, 1.75, 3.3, 5.1, 6.3, 7.0])
    caudal = [((87.5 * U, float(y(AXIS + 2.60 * t))), ((d - 0.4 * (t > 0) * abs(t)) * U, float(y(AXIS + np.sign(t) * w * (1.04 if t < 0 else 1.0))))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 7):
        length = np.interp(t, [-1, -0.6, -0.2, 0.3, 0.7, 1], [3.6, 5.2, 7.2, 9.4, 10.6, 10.6]) * U
        a = np.radians(-5 + 8 * t)
        base = np.array([0.3 * t, 0.95 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(a), np.sin(a)]))))
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(0.6, -0.6, 5), [(5.0, 1.0), (5.0, 0.35), (4.4, -0.35), (3.5, -0.9), (2.6, -1.2)])]
    more = dict(pad=0.013, embed=0.032)
    return {
        "dorsal": Fin(dorsal, [0, 3, 12], **more),
        "anal": Fin(anal, [0, 3, 14], **more),
        "caudal": Fin(caudal, [0, 4, 9, 14, 18], pad=0.013, embed=0.05),
        "pectoral": Fin(pectoral, [0, 2, 6], **more),
        "pelvic": Fin(pelvic, [0, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([3.25 * U, y(-5.55), z(23.2)])
PECTORAL_ALONG = unit([0.24, -0.12, 0.95])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.55, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.6 * U, y(-7.05), z(41.8)])
PELVIC_ALONG = unit([0.20, -0.28, 0.94])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, -0.66, 0]), PELVIC_ALONG))
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away
UNSEEN = []                                 # set by build(): skin that only the version seen from afar shows


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(AXIS)), 0))
    body = model.bone("body", "root", (0, float(y(AXIS)), float(z(36))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(MOUTH[-1][1])), float(z(MOUTH[-1][0]))))
    model.bone("dorsal_fin_1", "body", (0, float(y(top(DORSAL[1]))) - 0.015, float(z(DORSAL[1]))))
    model.bone("anal_fin", "rear", (0, float(y(bot(ANAL[0]))) + 0.015, float(z(ANAL[0]))))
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
            name = "crease" if k < 2 else "gills" if k < 5 else "throat"
            mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            mesh.add(points, uvs, inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    # The front of the snout, and its underside back to the mouth.
    tip, front, cheek, hinge = loft.rings[:CORNER_RING + 1]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1), island="skin", mirrored=True)
        body.add([tip[7], tip[4] * (side, 1, 1), front[LIP] * (side, 1, 1), front[LIP] * (0, 1, 1)], [loft.flat[i][j] + corner for i, j in ((0, 7), (0, 4), (1, 4), (1, 7))],
                 outward=(0, -1, 0), island="skin", mirrored=True)
        # the front of the lower jaw, as dusky as the snout: it catches the light from ahead
        jaw.add([front[LIP] * (0, 1, 1), *(front[j] * (side, 1, 1) for j in (4, 5, 7))], [loft.flat[0][j] + corner + (1, 0) for j in (4, 4, 5, 7)], outward=(0, 0, -1), island="skin", mirrored=True)

    # Palate, back of the mouth and floor of the lower jaw, a hair inside the lips.
    inside = [ring[LIP] * (0.94, 1, 1) + (0, 0.003, 0) for ring in (front, cheek, hinge)]
    for a, b in zip(inside, inside[1:]):
        body.add([a, a * flip, b * flip, b], patch("mouth"), outward=(0, -1, 0), island="mouth")
    low = hinge[LIP + 2] + (0, 0.004, 0)
    body.add([inside[2], inside[2] * flip, low * flip, low], patch("mouth"), outward=(0, 0, -1), island="mouth")
    floor = [ring[LIP] * (0.97, 1, 1) - (0, 0.005, 0) for ring in (front, cheek, hinge)]
    for a, b in zip(floor, floor[1:]):
        jaw.add([a, a * flip, b * flip, b], patch("mouth"), outward=(0, 1, 0), island="mouth")

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It shows the skin that lies over it.
    for index, mesh, depth, chosen in ((FIRST_REAR, rear, 0.052, [0, 2, 3, 4, 5, 7]), (FIRST_TAIL, tail, 0.036, [0, 2, 3, 5, 7]), (FIRST_CAUDAL, caudal, 0.022, [0, 2, 3, 5, 7])):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.94, 0.97, 1) + centre - (0, 0, depth)
        shift = np.array([depth * DENSITY, 0])
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])], [uv + corner for uv in (loft.flat[index][a] - shift, loft.flat[index][a], loft.flat[index][b], loft.flat[index][b] - shift)],
                         inside=centre, island="skin", mirrored=True)

    # The end of the tail stalk is closed, because one looks into it between the ragged ends of the skin.
    end, flat = loft.rings[FIRST_CAUDAL] - (0, 0, 0.003), loft.flat[FIRST_CAUDAL] + corner
    for a, b in ((0, 1), (1, 3), (3, 5), (5, 7)):
        caudal.add([end[a], end[a] * flip, end[b] * flip, end[b]], [flat[j] for j in (a, a, b, b)], outward=(0, 0, 1), island="skin", mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=LIP, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=FAR_TOLERANCE)
    return model, parts


FAR_TOLERANCE = 0.0098


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns a flat
    square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((1, 2), (2, 2), (2, LIP), (1, LIP))])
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
    outer = [eye_point(EYE_RIM, a, -0.004) for a in angles]
    inner = [eye_point(0.68, a, 0.012) for a in angles]
    for side in (1, -1):
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, spot[1], spot[2]), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [eye_point(EYE_RIM, a, 0.013)[:2] for a in np.radians([45, 135, 225, 315])]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the back is painted as dark as it is to
# appear and the silver much lighter: under that light a neutral grey looks like lead. The brilliant band
# along the upper flank is almost white, and shines because the flank below it is a clear pale blue.

# The edge between the blue back and the silver flank: share of the depth below the back.
EDGE = ([0, 5, 12, 18, 25, 40, 60, 76, 87], [0.26, 0.20, 0.20, 0.205, 0.215, 0.215, 0.225, 0.25, 0.28])
# Colours of the back from its edge upwards and of the flank from the edge down, by distance in percent of the
# length. The darkest line of the back lies right above the silver, as on the living fish.
BACK = ([0.0, 0.7, 1.5, 2.6, 4.5], [(34, 66, 98), (18, 38, 62), (22, 48, 66), (26, 52, 66), (20, 38, 50)])
FLANK = ([0.0, 0.5, 1.6, 2.3, 3.0, 5.2, 6.2, 8.0, 9.6, 11.0],
         [(108, 178, 226), (142, 206, 246), (176, 224, 252), (222, 242, 255), (255, 255, 255), (250, 254, 255), (206, 234, 255), (206, 232, 255), (228, 244, 255), (240, 250, 255)])
SCALE = (5.0, 5.0)  # texels


def edge(d):
    return top(d) - np.interp(d, *EDGE) * (top(d) - bot(d))


def paint_skin(mask, attrs):
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    d, h = (attrs[..., 2] + LENGTH / 2) / U, (attrs[..., 1] - SNOUT) / U
    k, ring, t = (attrs[..., i] for i in (3, 4, 5))

    # Large thin scales in rows along the fish. Each has nearly one tone, which it takes from its middle, so
    # the edge of the back follows the scales.
    rows = (ys + 0.5) / SCALE[1]
    row = np.floor(rows)
    along = (xs + 0.5) / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    column += (np.abs(rows - row - 0.5) > 0.35) * (along % 1 > 1 - 1.01 / SCALE[0])  # the rear end of a scale is round
    cx, cy = along - column, rows - row
    chance = paintkit.cell_random(column, row, 31)
    mid_x = np.clip(((column + 0.5 - 0.5 * (row % 2)) * SCALE[0]).astype(int), 0, WIDTH - 1)
    mid_y = np.clip(((row + 0.5) * SCALE[1]).astype(int), 0, HEIGHT - 1)
    above = h - edge(d)
    above = 0.6 * above + 0.4 * np.where(mask[mid_y, mid_x], above[mid_y, mid_x], above)

    dark = above > 0
    # the band narrows with the body towards the tail
    down = -above * 13.3 / np.maximum(top(d) - bot(d), 6.0)
    colour = np.where(dark[..., None], ramp(above, *BACK), ramp(down, *FLANK))
    # the metallic back shimmers from deep blue to blue-green, in large soft patches
    green = step(0.42, 0.78, noise(d * 0.12, t * 7, 9))
    colour = np.where(dark[..., None], mix(colour, colour * (0.80, 1.14, 0.94) + (0, 5, 0), 0.75 * green), colour)

    scaled = step(0.97, 0.86, t) * step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL - 0.4, ring)
    rim = (cx > 1 - 1.01 / SCALE[0] - (np.abs(cy - 0.5) > 0.35) / SCALE[0]).astype(float)
    shine = (cx > 0.25) * (cx < 0.75) * (np.abs(cy - 0.5) < 0.35)
    band = step(1.8, 2.8, down) * step(6.0, 5.0, down)
    colour *= (1 + scaled * np.where(dark, 0.04 - 0.20 * rim + 0.14 * (chance - 0.5), 0.01 - (0.10 - 0.035 * band) * rim + 0.07 * (chance - 0.5)))[..., None]
    # the upper flank shimmers from sky blue to turquoise, scale by scale; above it single scales flash
    colour = mix(colour, (120, 214, 232), 0.50 * scaled * ~dark * step(2.2, 1.4, down) * (chance > 0.60))
    colour = mix(colour, (60, 158, 196), 0.32 * scaled * shine * dark * (chance > 0.72) * step(1.4, 0.8, above))
    colour = mix(colour, (250, 254, 255), scaled * shine * ~dark * 0.30 * chance)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.08, 0.28, 0.50, 0.72, 0.86, 1.0], [0.90, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])[..., None]
    # faint sheens on the silver below the band: violet and blue
    for seed, sheen in ((12, (232, 222, 255)), (13, (190, 220, 255))):
        colour = np.where(dark[..., None], colour, mix(colour, sheen, 0.45 * step(0.45, 0.80, noise(d * 0.10, t * 5, seed)) * step(5.2, 6.4, down) * step(0.90, 0.72, t)))

    # a dusky line where each fin stands on the body
    colour *= (1 - 0.16 * (t < 0.02) * (d > DORSAL[0]) * (d < DORSAL[1]) - 0.10 * (t > 0.980) * (d > ANAL[0]) * (d < ANAL[1]))[..., None]

    # The stalk runs out into the fin: it breaks up between the bases of the rays and ends ragged.
    into = step(FIRST_CAUDAL - 0.12, FIRST_CAUDAL + 0.95, ring)
    streak = ((h * 0.9) % 1 < 0.42) | (noise(h * 1.09, d * 0.22, 23) < into)
    colour = mix(colour, CAUDAL_BASE, into * (0.40 + 0.45 * streak))
    colour *= (1 - 0.11 * (ring > FIRST_CAUDAL))[..., None]  # its facets look backwards into the light
    SKIN_CUT[:] = (into > 0.38 + 0.56 * paintkit.cell_random(np.floor(h * 0.9), 0, 24)) & mask

    # shadow under the edge of the gill cover
    behind = step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING)
    colour *= (1 - 0.24 * behind * (k > 1.2) * (k < 6.2))[..., None]

    head = paint_head(mask, h, d, k, ring, t, xs, ys)
    colour = np.where((ring <= GILL_RING)[..., None], head, colour)
    # in the half light of the flanks a neutral white looks like lead, a cold one like silver
    return np.where((above > 0)[..., None], colour, np.clip(colour, 0, 255) * SILVER)


SILVER = (0.86, 0.945, 1.0)
CAUDAL_BASE = (158, 174, 182)
PREOPERCLE = [(13.0, 3.0), (13.9, 1.2), (15.2, -1.2), (16.5, -3.3), (16.9, -4.6), (16.0, -5.8)]  # its edge: slanting back and down, as the long jaws demand
SUBOPERCLE = [(16.2, 2.0), (17.7, -0.4), (19.2, -2.7), (20.3, -4.3)]  # a slanting groove across the gill cover


def paint_head(mask, h, d, k, ring, t, xs, ys):
    """Dark crown, translucent dusky snout, bright plates. Mottling comes in clusters of 2 x 2 texels, which
    keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bh = block(d), block(h)
    fleck = noise(bd * 0.45, bh * 0.45, 2)
    above = h - edge(d) + 0.5 * (fleck - 0.5)
    crown = ramp(above, [0.0, 0.7, 2.0], [(52, 82, 106), (28, 50, 70), (20, 38, 52)])
    plate = ramp(-above, [0.0, 1.2, 5.0, 9.0, 12.0], [(222, 238, 248), (248, 253, 255), (250, 253, 255), (240, 248, 255), (252, 254, 255)])
    head = np.where((above > 0)[..., None], crown, plate)
    head *= (1 + np.where(above > 0, 0.20, 0.06) * (fleck - 0.5))[..., None]

    # rose-gold patches where the bright plates reach up into the dark crown behind the eye
    head = mix(head, (196, 160, 138), 0.42 * step(-1.0, -0.2, above) * step(1.3, 0.5, above) * step(0.35, 0.75, noise(bd * 0.9, bh * 0.9, 3)) * step(9.6, 10.6, d) * step(18, 15, d))

    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / (EYE["radius"] / U)
    line, _ = paintkit.polyline_distance(d, h, PREOPERCLE)
    edge_d = np.interp(h, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    silver = above < 0
    behind = silver & (d > edge_d) & (h > -6.2)
    cheek = silver & ~behind & (d > 8.6) & (h > mouth(d))
    # gill cover: brilliant, with a breath of rose and gold above
    warm = np.round(step(0.35, 0.80, noise(bd * 0.26, bh * 0.26, 4)) * 3) / 3
    head = mix(head, (255, 236, 212), 0.50 * behind * step(-1.0, 3.0, h) * warm)
    head = mix(head, (204, 224, 244), 0.55 * cheek * step(-0.5, -3.0, h + 0.35 * (d - 10)))
    # relief: cheek and gill cover bulge and fall away towards the edge of the preopercle
    head *= (1 - 0.08 * cheek * step(1.4, 0.3, line) - 0.05 * behind * step(1.3, 0.3, line))[..., None]
    crease = (h < 3.0) & silver
    head = mix(head, (112, 138, 162), 0.48 * (line < 0.22) * crease)
    head = mix(head, (255, 255, 250), 0.70 * (line > 0.22) * (line < 0.60) * behind * crease)
    groove, _ = paintkit.polyline_distance(d, h, SUBOPERCLE)
    head = mix(head, (170, 194, 214), 0.34 * (groove < 0.20) * behind)
    # rays of the gill membrane under the throat
    head *= (1 - 0.07 * (t > 0.86) * (t < 0.98) * (d > 14) * ((t * 26) % 1 < 0.35))[..., None]
    # the rear edge of the gill cover: a pale rim, then a thin dark line
    head = mix(head, (254, 255, 252), 0.60 * step(GILL_RING - 0.13, GILL_RING - 0.09, ring) * (k > 1.8) * (k < 6.0) * silver)
    head = mix(head, (50, 78, 104), 0.72 * (ring > GILL_RING - 0.045) * (k > 1.4) * step(6.2, 5.4, k))

    # The snout is translucent and dusky, olive in front, with the dark crown running out over it.
    snout = step(4.2, 2.0, d - 0.35 * h)
    head = mix(head, (146, 150, 128), 0.85 * snout * (h > mouth(d) - 0.1))
    head = mix(head, (66, 82, 84), 0.75 * snout * step(-0.2, 1.4, h - 0.45 * d))
    head = mix(head, (92, 86, 48), 0.70 * step(1.7, 0.4, d))
    head = mix(head, (26, 40, 48), 0.75 * (np.hypot((d - 2.75) / 1.2, h - 1.55) < 0.28))  # nostril

    # The bone of the upper jaw, slim and bright, runs along the mouth and far beyond its corner.
    corner_d, corner_h = MOUTH[-1]
    over = h - np.where(d < corner_d, mouth(d), corner_h + 0.02 * (d - corner_d))
    broad = np.interp(d, [3.2, 6.0, 11.6, 15.1, 17.0], [0.40, 0.62, 0.95, 0.80, 0.25])
    bone = (d > 3.2) & (d < 17.0)
    head = mix(head, (255, 255, 255), 0.90 * bone * (over > 0.10) * (over < broad))
    head = mix(head, (112, 138, 156), 0.66 * bone * (over >= broad) * (over < broad + 0.26))
    # the gap between the jaws, and below it the slender lower jaw, dusky at its tip
    head = mix(head, (36, 50, 62), 0.86 * (d > 3.0) * (d < 15.1) * (over <= 0.10) * (over > -0.32))
    lower = (k > LIP) & (ring >= JAW_TIP) & (ring < CORNER_RING) & (over <= -0.32)
    head = mix(head, ramp(k, [4.0, 5.0, 7.0], [(214, 228, 236), (232, 242, 247), (250, 253, 255)]), 0.85 * lower)
    head = mix(head, (128, 142, 146), 0.75 * lower * step(5.0, 3.6, d))
    # the eye sits in a shallow dusky ring
    head = mix(head, (70, 90, 108), 0.45 * (socket < 1.04))
    head *= (1 - 0.10 * (socket >= 1.04) * step(1.30, 1.04, socket) * silver)[..., None]
    return head


def paint_eye(attrs):
    """A large eye: bright silver iris, darker above, a round black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.2, 0.4, 0.9], [(246, 252, 255), (244, 251, 255), (216, 230, 238), (112, 134, 152)])
    colour = mix(colour, (255, 246, 216), 0.5 * (radius < 0.56))
    colour = np.where((radius < 0.46)[..., None], (8, 12, 20), colour)
    colour = np.where((radius > 0.92)[..., None], (74, 94, 112), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.20)) < 0.115)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.0


RAY = 0.0030  # half the width of a painted ray


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < RAY) | twig))


def sheet(m, tones, ray_colour, strength, leading=None, seed=7, branch=0.6):
    """A fin with soft rays only: membrane, rays and, if wanted, a darker front ray."""
    colour = ramp(m.along, *tones)
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, seed) - 0.5) - 0.16 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray_colour, strength, branch)
    if leading is not None:
        colour = mix(colour, leading, 0.70 * (m.position < 0.07))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across)) | (m.ray < RAY)


def paint_dorsal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(158, 188, 206), (198, 222, 236), (172, 200, 216)]), (120, 144, 160), 0.45, leading=(72, 98, 120))


def paint_anal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(218, 238, 250), (206, 230, 244), (196, 222, 238)]), (166, 184, 196), 0.5, seed=8)


def paint_pelvic(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(184, 197, 206), (176, 190, 200), (166, 181, 192)]), (138, 155, 168), 0.5, seed=9)


def paint_pectoral(m):
    return sheet(m, ([0.0, 0.4, 1.0], [(188, 202, 210), (178, 193, 203), (160, 177, 189)]), (134, 152, 166), 0.5, leading=(100, 122, 140), seed=10, branch=2)


def paint_caudal(m):
    """Clear grey, dusky along the rear edge and on the outer rays."""
    outer = np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.0, 0.30, 0.70, 1.0], [CAUDAL_BASE, (160, 176, 186), (142, 158, 170), (108, 124, 138)])
    colour *= (1 + 0.10 * (noise(m.position * 44, m.along * 6, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (112, 130, 146), 0.40, branch=0.45)
    colour = mix(colour, (88, 106, 124), 0.55 * step(0.88, 0.94, outer))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across)) | (m.ray < RAY)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces + UNSEEN, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (82, 84, 96)), ("gills", (84, 108, 128)), ("crease", (24, 52, 70)), ("throat", (112, 134, 150))):
        u, v = LAYOUT[name]
        colour[v:v + PATCH, u:u + PATCH], alpha[v:v + PATCH, u:u + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~SKIN_CUT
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
        clip.hold("dorsal_fin_1", "position", (0, -back, 0))
        clip.hold("anal_fin", "position", (0, below, 0))

    # Hovering: an anchovy never quite stops, so a light beat keeps running through the tail while the
    # pectoral fins scull in turn.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.6, 55), ("tail", 3.8, 105), ("caudal_fin", 5.8, 160)], cycles=4)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 11 * sine(phase, 3, l)), s * 7 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    fold(idle, 0.0, 0.0)
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.018 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one and a half lengths a second: three small beats a second. The front half stays stiff, the wave runs through the rear.
    swim = animkit.Clip(0.33, 12)
    animkit.yaw_wave(swim, [("body", -1.0, 0), ("rear", 3.2, 60), ("tail", 7.0, 115), ("caudal_fin", 11.5, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", (0, sign * 8, 0))
        swim.hold(f"pelvic_{side}", "rotation", (6, sign * 4, 0))
    fold(swim, 0.014, 0.0)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, all of the tail; the dorsal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.5, 60), ("tail", 14.0, 115), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 13, 0))
        dart.hold(f"pelvic_{side}", "rotation", (9, sign * 9, 0))
    fold(dart, 0.10, 0.03)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank
    # rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    rest = float(half_width(32.0) - y(AXIS))
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, rest + 0.14 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -17), ("tail", -20), ("caudal_fin", -20)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 6 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (3 + 8 * max(0.0, curl(phase))), 0))
    fold(flop, 0.03, 0.01)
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
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
