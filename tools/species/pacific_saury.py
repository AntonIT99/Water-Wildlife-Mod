"""Pacific saury (Cololabis saira): model, texture and animations.

    python tools/species/pacific_saury.py            writes the three asset files
    python tools/species/pacific_saury.py --layout   writes a texture that shows the layout instead

A fish of 30 cm total length at real size: 16 units to the block, so 4.8 units from the tip of the lower jaw to
the tips of the tail. Lengths `d` behind the lower jaw and heights `h` above its tip are given in percent of the
total length; the belly is at y = 0.2. The outline is measured on two whole fish photographed from the side, one
arched up and one down, and lies between them: 12.8 % deep and two thirds as wide, eye at 11.5 %, edge of the
gill cover at 22.5 %, pelvic fins at 56 %, anal fin from 68 %, dorsal fin from 72.5 %, behind them the finlets,
and the tail stalk 2.3 % deep. How far the tail fin spreads is taken from the fish whose fin is open.

It swims in shoals, so scales, gill cover and rays are painted. The skin is one closed loft; the part of it below
the mouth moves with the jaw, and from afar the whole is drawn as one.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "pacific_saury"
WIDTH, HEIGHT = 512, 128
LENGTH = 4.8
U = LENGTH / 100            # one percent of the length
TEXELS = 4.5                # to the percent
DENSITY = TEXELS / U        # texels per unit
EYE_DENSITY = 170
SNOUT = 0.2 + 5.65 * U      # height of the tip of the lower jaw


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline without the fins: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.30, -0.45, 0.35),
    (5.0, 2.20, -1.55, 1.35),
    (11.5, 4.20, -3.50, 2.60),
    (16.0, 5.40, -4.55, 3.35),
    (22.5, 6.50, -5.25, 3.90),
    (33.0, 7.15, -5.60, 4.15),
    (42.0, 7.10, -5.65, 4.15),
    (50.0, 6.75, -5.55, 4.00),
    (62.0, 5.55, -5.05, 3.40),
    (72.0, 4.30, -4.25, 2.60),
    (80.0, 3.10, -3.00, 1.80),
    (86.5, 2.00, -1.80, 1.15),
    (91.0, 1.35, -1.00, 0.80),
    (95.0, 1.35, -1.00, 0.55),
])
JOINTS = (62.0, 80.0, 91.0)  # body | rear | tail | caudal fin; no fin and no finlet stands across one
AXIS = 0.18                  # height of the middle of the tail stalk
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back.
# The widest point lies a little below the middle: so the upper flank looks up into the light and shines.
BODY_SHAPE = [(0.38, 0.030), (0.70, 0.150), (1.00, 0.600), (0.92, 0.810), (0.62, 0.935), (0.27, 0.990)]
TAIL_SHAPE = [(0.45, 0.050), (0.80, 0.210), (1.00, 0.600), (0.92, 0.780), (0.66, 0.905), (0.32, 0.978)]
POINTS = 8      # of a half ring
WIDEST = 3      # index of the widest point, where the texture is anchored
LIP = 4         # index of the point that is the edge of the mouth on the beak
STEP = (0.0, 0.0, 0.010, 0.017, 0.018, 0.013, 0.0, 0.0)  # how far the gill cover stands out from the shoulder
UPPER_TIP = 0.95  # the lower jaw is a little longer than the upper one
MOUTH = [(0.0, 0.0), (5.4, -0.55)]  # the line where the jaws meet, from the front to its corner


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
    gill = section([20.0, 20.4, 21.6, 22.9, 22.9, 21.8, 19.8, 18.0], BODY_SHAPE)
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk runs out thin over the base of the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 1.10
    fork[:, 2] += np.array([1.2, 1.9, 2.6, 2.9, 2.6, 1.9, 1.4, 1.2]) * U
    tip = UPPER_TIP
    return [
        # The beak: its upper half ends behind the tip of the lower one.
        face_ring([(0, 0.62, tip), (0.45, 0.55, tip), (0.75, 0.36, tip), (0.95, 0.16, tip - 0.1), (1.0, 0.0, 0.0), (0.75, -0.28, 0.05), (0.4, -0.42, 0.15), (0, -0.45, 0.2)]),
        face_ring([(0, 2.25, 5.2), (0.50, 2.02, 5.2), (0.88, 1.15, 5.3), (1.02, 0.15, 5.4), (1.00, -0.55, 5.4), (0.74, -1.18, 5.2), (0.36, -1.55, 5.0), (0, -1.60, 4.8)]),
        # The cheek is flat where the eye sits.
        face_ring([(0, 5.35, 15.8), (0.46, 5.05, 15.8), (0.84, 3.45, 16.0), (1.00, -0.55, 16.2), (0.95, -2.25, 16.2), (0.68, -3.75, 15.8), (0.32, -4.42, 15.0), (0, -4.30, 14.4)]),
        gill,
        shoulder,
        section([33.0, 33.0, 33.0, 33.0, 33.0, 32.4, 31.8, 31.5], BODY_SHAPE),
        section(48.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(72.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 7, 9, 10
EYE = dict(d=11.4, h=0.95, radius=1.95 * U)
EYE_RIM = 1.10  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (446, 2), "eye": (446, 72), "mouth": (490, 72), "gills": (490, 82), "crease": (490, 92), "throat": (490, 102),
          "dorsal": (2, 90), "anal": (53, 90), "pectoral": (124, 90), "pelvic": (169, 90), "finlet_up": (204, 90), "finlet_down": (220, 90)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL = (72.5, 79.2)
ANAL = (67.8, 78.8)
FINLETS_UP = (80.8, 82.8, 84.8, 86.7, 88.5)
FINLETS_DOWN = (80.4, 82.2, 84.0, 85.7, 87.3, 88.8)
FINLET = np.array([(-0.25, -0.45), (1.45, -0.45), (2.05, 0.68)])  # along the outline, out from it


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the jaw, y), in units."""
    # Both begin with a low pointed lobe and fall away quickly behind it.
    bases = np.linspace(*DORSAL, 10)
    d = np.linspace(75.6, 80.6, 10)
    rise = np.interp(d, [75.6, 76.6, 78.0, 80.6], [3.1, 2.9, 1.7, 0.9])
    dorsal = between(bases, [(a, float(top(a)) + b) for a, b in zip(d, rise)])
    bases = np.linspace(*ANAL, 13)
    d = np.linspace(70.8, 80.2, 13)
    drop = np.interp(d, [70.8, 72.0, 73.8, 80.2], [3.2, 3.0, 1.7, 0.8])
    anal = between(bases, [(a, float(bot(a)) - b) for a, b in zip(d, drop)], down=True)

    # Tail fin: deeply forked, with pointed lobes, the lower one a little longer.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.75, 0.90, 1.0]
    far = np.interp(np.abs(spread), share, [94.3, 94.9, 96.3, 97.8, 99.1, 99.8, 100.0])
    wide = np.interp(np.abs(spread), share, [0, 0.50, 1.45, 2.7, 4.2, 5.4, 6.1])
    caudal = [((91.5 * U, float(y(AXIS + 1.22 * t))), ((d - 0.5 * (t > 0) * abs(t)) * U, float(y(AXIS + np.sign(t) * w)))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 7):
        length = np.interp(t, [-1, -0.6, -0.2, 0.3, 0.7, 1], [2.2, 3.2, 4.4, 5.6, 6.2, 6.1]) * U
        a = np.radians(-4 + 11 * t)
        base = np.array([0.2 * t, 0.75 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(a), np.sin(a)]))))
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(0.45, -0.45, 5), [(3.9, 0.7), (3.8, 0.2), (3.3, -0.35), (2.6, -0.75), (1.9, -0.95)])]
    more = dict(pad=0.024, embed=0.055)
    return {
        "dorsal": Fin(dorsal, [0, 3, 9], **more),
        "anal": Fin(anal, [0, 4, 12], **more),
        "caudal": Fin(caudal, [0, 4, 9, 14, 18], pad=0.024, embed=0.06),
        "pectoral": Fin(pectoral, [0, 2, 6], **more),
        "pelvic": Fin(pelvic, [0, 4], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([3.45 * U, y(1.9), z(23.9)])
PECTORAL_ALONG = unit([0.30, -0.16, 0.94])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.85, 0.75, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.35 * U, y(-5.15), z(55.8)])
PELVIC_ALONG = unit([0.20, -0.26, 0.94])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, -0.66, 0]), PELVIC_ALONG))
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away
UNSEEN = []                                 # set by build(): skin that only the version seen from afar shows


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(AXIS)), 0))
    body = model.bone("body", "root", (0, float(y(AXIS)), float(z(38))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(MOUTH[-1][1])), float(z(MOUTH[-1][0]))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(DORSAL[0]))) - 0.03, float(z(DORSAL[0]))))
    model.bone("anal_fin", "rear", (0, float(y(bot(ANAL[0]))) + 0.03, float(z(ANAL[0]))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    flip = np.array([-1, 1, 1])
    # The edge of the upper jaw ends where the rest of that jaw does; the loft follows the lower one.
    upper_lip = np.array([half_width(UPPER_TIP) * 0.95, y(0.02), z(UPPER_TIP)])

    def patch(name, count=4):
        u, v = LAYOUT[name]
        return [(u + 1.5, v + 1.5), (u + PATCH - 1.5, v + 1.5), (u + PATCH - 1.5, v + PATCH - 1.5), (u + 1.5, v + PATCH - 1.5)][:count]

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / U
        return 0.0, float(y((top(d) + bot(d)) / 2)), float(z(d))

    UNSEEN.clear()
    for i, k, side, points, flat, attrs in loft.quads():
        uvs = [uv + corner for uv in flat]
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= LIP:
            mesh = jaw
        if i < CORNER_RING and k == LIP - 1:
            UNSEEN.append(Face(points, uvs, island="skin", attrs=attrs, mirrored=side < 0))
            points[3] = upper_lip * (side, 1, 1)
            uvs[3] = uvs[3] + (UPPER_TIP * TEXELS, 0)
            attrs[3] = (*upper_lip, *attrs[3][3:])
        if i == GILL_RING:                      # the step behind the edge of the gill cover, in its own shadow
            name = "crease" if k < 2 else "gills" if k < 4 else "throat"
            mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            mesh.add(points, uvs, inside=axis(points), island="skin", attrs=attrs, mirrored=side < 0)

    # The blunt ends of both jaws.
    tip, hinge = loft.rings[0], loft.rings[CORNER_RING]
    high, low = np.array(tip), np.array(tip)
    high[LIP] = upper_lip
    for mesh, ring, ends, last in ((body, high, (0, 1, 2, LIP), LIP), (jaw, low, (LIP, 5, 6, 7), 7)):
        first = ends[0]
        for side in (1, -1):
            mesh.add([ring[j] * (side, 1, 1) for j in ends], [loft.flat[0][j] + corner + (UPPER_TIP * TEXELS * (mesh is body) + 0.6, 0) for j in ends], outward=(0, 0, -1), island="skin", mirrored=True)
        a, b = (LIP, first) if mesh is body else (first, last)
        mesh.add([ring[a], ring[a] * flip, ring[b]], [loft.flat[0][j] + corner + (UPPER_TIP * TEXELS * (mesh is body) + 0.6, 0) for j in (a, a, b)], outward=(0, 0, -1), island="skin", mirrored=True)

    # Palate, back of the mouth and floor of the lower jaw, a hair inside the lips.
    a, b = upper_lip * (0.94, 1, 1) + (0, 0.003, 0), hinge[LIP] * (0.94, 1, 1) + (0, 0.004, 0)
    body.add([a, a * flip, b * flip, b], patch("mouth"), outward=(0, -1, 0), island="mouth")
    c = hinge[LIP + 2] + (0, 0.006, 0)
    body.add([b, b * flip, c * flip, c], patch("mouth"), outward=(0, 0, -1), island="mouth")
    a, b = tip[LIP] - (0, 0.002, 0), hinge[LIP] * (0.97, 1, 1) - (0, 0.007, 0)
    jaw.add([a, a * flip, b * flip, b], [loft.flat[i][LIP] + corner + (0.6, 0.5) for i in (0, 0, 1, 1)], outward=(0, 1, 0), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It shows the skin that lies over it.
    for index, mesh, depth, chosen in ((FIRST_REAR, rear, 0.085, [0, 2, 3, 4, 5, 7]), (FIRST_TAIL, tail, 0.055, [0, 2, 3, 5, 7]), (FIRST_CAUDAL, caudal, 0.030, [0, 2, 3, 5, 7])):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.94, 0.97, 1) + centre - (0, 0, depth)
        shift = np.array([depth * DENSITY, 0])
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (inner[a], ring[a], ring[b], inner[b])], [uv + corner for uv in (loft.flat[index][a] - shift, loft.flat[index][a], loft.flat[index][b], loft.flat[index][b] - shift)],
                         inside=centre, island="skin", mirrored=True)

    # The end of the tail stalk is closed, because one looks into it between the ragged ends of the skin.
    end, flat = loft.rings[FIRST_CAUDAL] - (0, 0, 0.004), loft.flat[FIRST_CAUDAL] + corner
    for a, b in ((0, 1), (1, 3), (3, 5), (5, 7)):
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
    add_finlets(tail)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=0, lip=LIP, eye=far_eye, keep=("caudal", "finlet_up", "finlet_down"), without=("jaw",), tolerance=FAR_TOLERANCE)
    return model, parts


FAR_TOLERANCE = 0.0068


def add_finlets(tail):
    """The small separate fins between dorsal and anal fin and the tail: one triangle each, whose edges are those of
    the fin itself. Nothing is cut out of them, so nothing flickers. All of a row show the same texels."""
    low, high = FINLET.min(axis=0), FINLET.max(axis=0)
    for name, starts, outline, out in (("finlet_up", FINLETS_UP, top, 1), ("finlet_down", FINLETS_DOWN, bot, -1)):
        for i, start in enumerate(starts):
            size = 1.0 - 0.05 * i
            slope = float(outline(start + 1) - outline(start))
            points = [(0, float(y(outline(start) + size * (out * q + p * slope))), float(z(start + size * p))) for p, q in FINLET]
            uvs = [np.array(LAYOUT[name]) + 1 + ((p - low[0]) * TEXELS, (high[1] - q) * TEXELS) for p, q in FINLET]
            tail.add(points, uvs, outward=(-1, 0, 0), island=name, attrs=[tuple(pq) for pq in FINLET], mirrored=i > 0)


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
    outer = [eye_point(EYE_RIM, a, 0.002) for a in angles]
    inner = [eye_point(0.68, a, 0.022) for a in angles]
    for side in (1, -1):
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, spot[1], spot[2]), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [eye_point(EYE_RIM, a, 0.022)[:2] for a in np.radians([45, 135, 225, 315])]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the back is painted as dark as it is to
# appear and the silver much lighter: under that light a neutral grey looks like lead.

# The edge between the blue back and the silver flank: share of the depth below the back.
EDGE = ([0, 5, 11, 16, 22, 33, 48, 62, 80, 91], [0.42, 0.33, 0.22, 0.23, 0.27, 0.29, 0.30, 0.32, 0.36, 0.40])
# Colours of the back from its edge upwards, by distance in percent of the length, and of the flank by the share of the way
# from that edge down to the belly.
BACK = ([0.0, 0.6, 1.6, 3.0, 5.0], [(52, 88, 120), (32, 60, 92), (32, 58, 88), (36, 62, 88), (28, 48, 70)])
FLANK = ([0.0, 0.05, 0.12, 0.30, 0.40, 0.54, 0.64, 0.78, 1.0],
         [(136, 204, 236), (214, 240, 255), (248, 254, 255), (240, 250, 255), (176, 212, 246), (184, 218, 248), (222, 242, 255), (238, 250, 255), (244, 252, 255)])
SCALE = (4.0, 4.0)  # texels
SILVER = (0.87, 0.955, 1.0)
CAUDAL_BASE = (150, 170, 184)


def edge(d):
    return top(d) - np.interp(d, *EDGE) * (top(d) - bot(d))


def paint_skin(mask, attrs):
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    d, h = (attrs[..., 2] + LENGTH / 2) / U, (attrs[..., 1] - SNOUT) / U
    k, ring, t = (attrs[..., i] for i in (3, 4, 5))

    # Small thin scales in rows along the fish, each with nearly one tone.
    rows = (ys + 0.5) / SCALE[1]
    row = np.floor(rows)
    along = (xs + 0.5) / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    cx = along - column
    chance = paintkit.cell_random(column, row, 5)
    # the border is sharp, only a little uneven by the scales
    above = h - edge(d) + 0.22 * (chance - 0.5)
    dark = above > 0
    down = -above / np.maximum(edge(d) - bot(d), 0.5)
    # the bluish band has a soft, slowly wandering edge
    down = down + 0.05 * (noise(d * 0.22, 0 * d, 31) - 0.5) * (down > 0.15)
    colour = np.where(dark[..., None], ramp(above, *BACK), ramp(down, *FLANK))
    # the back shimmers from deep steel blue to blue-green, in long soft patches
    green = step(0.40, 0.78, noise(d * 0.09, t * 6, 9))
    colour = np.where(dark[..., None], mix(colour, colour * (0.80, 1.18, 0.98) + (0, 6, 2), 0.8 * green), colour)

    scaled = step(0.97, 0.88, t) * step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL - 0.4, ring)
    rim = cx > 1 - 1.01 / SCALE[0]
    colour *= (1 + scaled * np.where(dark, 0.03 - 0.12 * rim + 0.13 * (chance - 0.5), 0.01 - 0.045 * rim + 0.055 * (chance - 0.5)))[..., None]
    # along the edge of the back single scales flash turquoise
    colour = mix(colour, (70, 150, 188), 0.26 * scaled * ~rim * dark * (chance > 0.60) * step(1.3, 0.6, above))
    # faint sheens on the silver: gold above the band, green in it
    for seed, sheen, low, high in ((13, (255, 252, 240), 0.10, 0.28), (14, (190, 236, 240), 0.30, 0.60)):
        colour = mix(colour, sheen, 0.30 * ~dark * step(0.45, 0.80, noise(d * 0.10, t * 4, seed)) * (down > low) * (down < high))

    # a dusky line where each fin stands on the body
    colour *= (1 - 0.14 * (t < 0.03) * (d > DORSAL[0]) * (d < DORSAL[1]) - 0.10 * (t > 0.975) * (d > ANAL[0]) * (d < ANAL[1]))[..., None]

    # The stalk runs out into the fin: it breaks up between the bases of the rays and ends ragged.
    into = step(FIRST_CAUDAL - 0.10, FIRST_CAUDAL + 0.95, ring)
    streak = (h * 1.6) % 1 < 0.45
    colour = mix(colour, CAUDAL_BASE, into * (0.45 + 0.45 * streak))
    SKIN_CUT[:] = (into > 0.40 + 0.52 * paintkit.cell_random(np.floor(h * 1.6), 0, 24)) & mask

    # shadow under the edge of the gill cover
    behind = step(GILL_RING + 1.10, GILL_RING + 1.0, ring) * (ring > GILL_RING)
    colour *= (1 - 0.22 * behind * (k > 1.2) * (k < 5.8))[..., None]
    # the dark root of the pectoral fin
    root = np.hypot((d - 23.9) / 0.9, (h - 1.9) / 1.2) < 1
    colour = mix(colour, (70, 98, 128), 0.55 * root * (ring > GILL_RING))

    head = paint_head(mask, h, d, k, ring, t)
    colour = np.where((ring <= GILL_RING)[..., None], head, colour)
    # in the half light of the flanks a neutral white looks like lead, a cold one like silver
    keep = (above > 0) | (d < 2.2)
    return np.where(keep[..., None], colour, np.clip(colour, 0, 255) * SILVER)


PREOPERCLE = [(15.6, 2.2), (16.0, 0.6), (16.5, -1.2), (16.4, -2.6), (15.2, -3.5)]  # its edge


def paint_head(mask, h, d, k, ring, t):
    """Dark crown down to the eye, bright plates, a dusky beak with the yellow tip of the lower jaw."""
    fleck = noise(d * 0.55, h * 0.55, 2)
    above = h - edge(d) + 0.25 * (fleck - 0.5)
    silver = above < 0
    crown = ramp(above, [0.0, 0.5, 1.6, 4.0], [(52, 88, 120), (32, 60, 92), (32, 58, 86), (28, 48, 70)])
    plate = ramp(-above, [0.0, 0.8, 3.0, 5.0, 8.0], [(196, 226, 244), (242, 251, 255), (244, 252, 255), (224, 242, 255), (238, 250, 255)])
    head = np.where(silver[..., None], plate, crown)
    head *= (1 + np.where(silver, 0.04, 0.16) * (fleck - 0.5))[..., None]

    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / (EYE["radius"] / U)
    line, _ = paintkit.polyline_distance(d, h, PREOPERCLE)
    edge_d = np.interp(h, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    behind = silver & (d > edge_d) & (h > -3.7)
    cheek = silver & (d <= edge_d) & (d > 7.5)
    # gill cover: brilliant, sky blue below and with a breath of rose above
    head = mix(head, (246, 242, 255), 0.45 * behind * step(-0.5, 2.0, h))
    head = mix(head, (196, 228, 255), 0.60 * behind * step(0.0, -2.4, h) * step(0.30, 0.65, noise(d * 0.35, h * 0.35, 4)))
    head = mix(head, (206, 226, 246), 0.55 * cheek * step(-0.4, -1.6, h))
    head *= (1 - 0.07 * cheek * step(1.0, 0.25, line))[..., None]
    crease = silver & (h < 2.4)
    head = mix(head, (122, 152, 182), 0.50 * (line < 0.17) * crease)
    head = mix(head, (255, 255, 252), 0.70 * (line > 0.17) * (line < 0.50) * behind)
    # rays of the gill membrane under the throat
    head *= (1 - 0.06 * (t > 0.86) * (t < 0.98) * (d > 11) * ((t * 24) % 1 < 0.35))[..., None]
    # the rear edge of the gill cover: a pale rim, then a thin dark line
    head = mix(head, (254, 255, 252), 0.60 * step(GILL_RING - 0.14, GILL_RING - 0.09, ring) * (k > 1.8) * (k < 6.0) * silver)
    head = mix(head, (52, 82, 112), 0.72 * (ring > GILL_RING - 0.040) * (k > 1.4) * step(6.2, 5.4, k))
    # a dusky smudge in front of the eye and the nostril
    head = mix(head, (120, 142, 166), 0.50 * silver * step(1.1, 0.4, np.abs(d - 8.2)) * step(-0.4, 0.6, h))
    head = mix(head, (14, 26, 40), 0.80 * (np.hypot((d - 7.9) / 1.3, h - 2.25) < 0.30))

    # The beak: dark above, the line of the mouth, and the pale lower jaw.
    over = h - mouth(d)
    beak = d < 5.6
    lower = beak & (k > LIP)
    head = mix(head, (44, 66, 90), 0.70 * beak * ~lower * step(0.25, 0.75, over / np.maximum(top(d) - mouth(d), 0.2)))
    head = mix(head, (34, 52, 72), 0.85 * (d < 6.0) * (np.abs(over + 0.02) < 0.17))
    head = mix(head, (220, 236, 248), 0.70 * lower * (over < -0.17))
    # The tip of the lower jaw is yellow, that of the upper one dusky olive.
    head = mix(head, (232, 176, 62), 0.92 * (k >= LIP - 0.02) * step(2.6, 1.7, d))
    head = mix(head, (92, 88, 62), 0.60 * (k < LIP - 0.02) * step(2.4, 1.0, d))
    # the eye sits in a shallow dusky ring
    head = mix(head, (70, 94, 118), 0.50 * (socket < 1.06))
    head *= (1 - 0.09 * (socket >= 1.06) * step(1.35, 1.06, socket) * silver)[..., None]
    return head


def paint_eye(attrs):
    """Bright silver iris, dusky above, a round black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, -0.2, 0.4, 0.9], [(200, 220, 236), (230, 243, 252), (196, 214, 230), (70, 94, 122)])
    colour = mix(colour, (255, 246, 220), 0.5 * (radius < 0.64))
    colour = np.where((radius < 0.54)[..., None], (8, 12, 20), colour)
    colour = np.where((radius > 0.90)[..., None], (48, 68, 92), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.20)) < 0.115)[..., None], (250, 252, 255), colour)
    return colour, radius <= 1.02


RAY = 0.0055  # half the width of a painted ray


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < RAY) | twig))


def sheet(m, tones, ray_colour, strength, leading=None, seed=7, branch=0.6):
    """A fin with soft rays only: membrane, rays and, if wanted, a darker front ray."""
    colour = ramp(m.along, *tones)
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, seed) - 0.5) - 0.14 * step(0.14, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray_colour, strength, branch)
    if leading is not None:
        colour = mix(colour, leading, 0.65 * (m.position < 0.08))
    return colour, m.inside & (m.along <= 1) | (m.ray < RAY)


def paint_dorsal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(98, 128, 158), (134, 164, 192), (124, 154, 184)]), (86, 114, 144), 0.45, leading=(62, 88, 112), branch=2)


def paint_anal(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(200, 224, 246), (180, 206, 230), (162, 190, 216)]), (138, 166, 192), 0.45, seed=8, branch=2)


def paint_pelvic(m):
    return sheet(m, ([0.0, 0.5, 1.0], [(128, 148, 166), (120, 141, 160), (110, 132, 152)]), (98, 120, 141), 0.45, seed=9, branch=2)


def paint_pectoral(m):
    return sheet(m, ([0.0, 0.4, 1.0], [(112, 134, 156), (146, 168, 187), (132, 156, 177)]), (108, 132, 155), 0.40, leading=(66, 92, 116), seed=10, branch=2)


def paint_caudal(m):
    """Dusky, darkest along the rear edge and on the outer rays, a little clearer in the middle of the lobes."""
    outer = np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [CAUDAL_BASE, (122, 142, 158), (96, 116, 134), (66, 86, 106)])
    colour *= (1 + 0.10 * (noise(m.position * 40, m.along * 6, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (70, 90, 110), 0.30, branch=2)
    colour = mix(colour, (44, 64, 86), 0.65 * step(0.84, 0.92, outer))
    return colour, m.inside & (m.along <= 1) | (m.ray < RAY)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "pelvic": paint_pelvic, "caudal": paint_caudal, "pectoral": paint_pectoral}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces + UNSEEN, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    for name, plain in (("mouth", (96, 92, 104)), ("gills", (92, 122, 146)), ("crease", (24, 48, 74)), ("throat", (176, 204, 222))):
        u, v = LAYOUT[name]
        colour[v:v + PATCH, u:u + PATCH], alpha[v:v + PATCH, u:u + PATCH] = plain, True
    # The finlets have nearly the colour of the skin they stand on, which keeps them calm from afar.
    for name, root, tip in (("finlet_up", (44, 72, 98), (104, 130, 150)), ("finlet_down", (232, 242, 250), (190, 208, 222))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = mix(np.full((int(mask.sum()), 3), root, float), tip, step(0.0, 0.6, attrs[mask][:, 1]))
        alpha |= mask
    painted = alpha
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    alpha &= ~SKIN_CUT & (painted | ~paintkit.grow(SKIN_CUT, 3))  # nor may the ragged end keep a seam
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

    # Hovering: a saury of the open sea hardly ever stops, so a light beat keeps running through the tail while
    # the pectoral fins scull in turn.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.7, 55), ("tail", 3.8, 105), ("caudal_fin", 5.6, 160)], cycles=3)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 12 * sine(phase, 3, l)), s * 8 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (0, 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    fold(idle, 0.0, 0.0)
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.03 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (0.8 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.6 lengths a second: two and a half beats a second, the front half nearly stiff.
    swim = animkit.Clip(0.4, 16)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 4.4, 60), ("tail", 8.0, 115), ("caudal_fin", 11.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pectoral_{side}", "rotation", (0, sign * 8, 0))
        swim.hold(f"pelvic_{side}", "rotation", (6, sign * 4, 0))
    fold(swim, 0.02, 0.0)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider; dorsal and anal fin laid down, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.5, 60), ("tail", 14.0, 115), ("caudal_fin", 18.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 15, 0))
        dart.hold(f"pelvic_{side}", "rotation", (9, sign * 9, 0))
    fold(dart, 0.09, 0.06)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank
    # rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    rest = float(half_width(36.0) - y(AXIS))
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, rest + 0.28 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -18), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (2 + 6 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (3 + 8 * max(0.0, curl(phase))), 0))
    fold(flop, 0.05, 0.02)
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
