"""Rock catfish (Austroglanis sclateri) of the Orange and Vaal rivers: model, texture and animations.

    python tools/species/rock_catfish.py            writes the three asset files
    python tools/species/rock_catfish.py --layout   writes a texture that shows the layout instead

An adult of 22 cm total length at real size: 16 units to the block, so 3.52 units from the snout to the tips of
the tail. Shapes are given in percent of that length: `d` behind the snout, heights above the lowest point of the
belly. Outline and fins are measured on a photograph of a live fish exactly from the side, widths on the plate in the
Annals of the South African Museum (vol. 2) and on photographs from above and below.

It lies on the bottom between stones, so the model does too: the belly is at y = 0.06, which leaves room for the anal
fin, and the swimming movements lift it. It has three pairs of barbels, none at the nose, and males and females look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "rock_catfish"
WIDTH, HEIGHT = 512, 256
LENGTH = 3.52
U = LENGTH / 100    # one percent of the length
BELLY = 0.06
DENSITY = 118       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 200


def z(d):
    return np.asarray(d, float) * U - LENGTH / 2


def h(y):
    return BELLY + np.asarray(y, float) * U


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. Long and sturdy: the back runs
# almost level from the dorsal fin to the tail, and the tail stalk stays deep.
OUTLINE = Profile(("top", "bot", "w"), [
    (15, 14.7, 1.9, 7.6),
    (21, 15.7, 1.0, 7.8),
    (27, 16.3, 0.0, 7.7),
    (36, 15.6, 0.1, 6.9),
    (46, 15.1, 1.5, 5.8),
    (66, 14.5, 4.0, 3.4),
    (75, 14.3, 5.7, 2.3),
    (83, 14.3, 5.9, 0.7),
])
JOINTS = (46, 75, 83)               # body | rear | tail | caudal fin
AXIS = 10.2                         # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Flat below in front, the tail an upright oval.
BODY_SHAPE = [(0.36, 0.030), (0.70, 0.150), (0.95, 0.380), (1.00, 0.620), (0.87, 0.855), (0.52, 0.970)]
TAIL_SHAPE = [(0.42, 0.040), (0.75, 0.150), (0.95, 0.330), (1.00, 0.550), (0.90, 0.760), (0.55, 0.930)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 4         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width and height of every point. Broad, the snout rounded in plan and hanging over
# the mouth, which lies on the underside. The eye looks aslant upwards from the face between points 2 and 3.
# Rings 0 and 1 are the upper jaw.
HEAD = [
    [(0.5, 0.0, 7.7), (0.7, 1.8, 7.55), (1.2, 3.4, 7.1), (2.0, 4.7, 6.2), (2.3, 4.9, 4.9),
     (1.5, 3.3, 4.8), (0.9, 1.6, 4.75), (0.7, 0.0, 4.75)],
    [(2.7, 0.0, 9.8), (2.75, 2.0, 9.6), (3.0, 3.7, 8.8), (3.5, 5.3, 7.0), (3.9, 5.6, 4.6),
     (3.9, 3.7, 4.55), (3.9, 1.8, 4.55), (3.9, 0.0, 4.55)],
    # corner of the mouth: the last points are the throat behind the lower jaw
    [(5.6, 0.0, 11.3), (5.6, 2.3, 11.05), (5.6, 4.0, 10.2), (5.6, 5.8, 7.6), (5.6, 6.2, 4.4),
     (5.6, 5.5, 3.7), (5.6, 3.4, 3.4), (5.6, 0.0, 3.3)],
    [(12.0, 0.0, 13.9), (12.0, 2.7, 13.6), (12.0, 4.9, 12.3), (12.0, 6.9, 8.8), (12.0, 7.3, 5.8),
     (11.6, 6.2, 3.5), (10.8, 3.7, 2.7), (10.2, 0.0, 2.6)],
    # the cheek, then the rear edge of the gill cover, swept forward to the throat
    [(16.2, 0.0, 15.0), (16.3, 2.8, 14.6), (16.5, 5.4, 13.2), (16.9, 7.5, 9.4), (16.5, 7.9, 6.0),
     (15.2, 6.9, 3.1), (13.6, 4.1, 2.1), (12.6, 0.0, 1.9)],
    [(20.0, 0.0, 15.6), (20.2, 2.9, 15.15), (20.8, 5.6, 13.6), (21.8, 7.7, 9.8), (21.4, 8.1, 6.2),
     (19.4, 7.1, 2.8), (16.8, 4.2, 1.5), (15.4, 0.0, 1.3)],
]
STEP = (0.0, 0.0, 0.12, 0.45, 0.65, 0.50, 0.15, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [2.3, 3.9, 5.6], [4.9, 4.6, 4.4])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d) * U, h(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x * U, h(y), z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([np.array(STEP) * U, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.003, 0)], axis=1)
    # the flesh of the tail thins out to nothing between the rays
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = h(AXIS) + (end[:, 1] - h(AXIS)) * 0.94
    end[:, 2] += np.array((2.0, 2.0, 2.2, 2.4, 2.6, 2.4, 2.2, 2.0)) * U
    return [
        *head,
        shoulder,
        section([28.0, 28.0, 28.4, 29.2, 29.2, 27.6, 25.0, 24.0], BODY_SHAPE),
        section(36.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(66, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 12
EYE = dict(d=8.9, y=9.95, radius=0.060)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIDES = 6
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal": (372, 2), "caudal": (372, 104), "pelvic": (452, 2), "adipose": (2, 112), "anal": (2, 170), "pectoral": (112, 150),
          "jaw": (200, 150), "eye": (246, 150), "barbel": (246, 200), "mouth": (290, 150), "gills": (300, 150), "lip": (310, 150)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes, in units. For the fins on the midline that plane is (d, height)."""
    def upright(bases, edge, contour):
        return [((b * U, float(h(edge(b)))), (t[0] * U, float(h(t[1])))) for b, t in zip(bases, along_contour(contour, len(bases)))]

    # Dorsal: a strong spine and seven soft rays, high, its rear edge upright.
    dorsal = upright(np.linspace(28.0, 40.0, 8), top, [(38.4, 26.6), (40.2, 27.0), (41.7, 25.4), (42.8, 22.6), (43.5, 19.6), (43.7, 17.2), (43.0, 15.7)])
    # Adipose fin: low and long, a fleshy ridge that rises slowly and ends in a short free lobe.
    adipose = upright(np.linspace(54, 74, 11), top, [(56.5, 15.5), (60, 16.4), (64, 17.5), (68, 18.2), (71.5, 18.3), (74.2, 17.6), (75.7, 16.4), (75.6, 15.2)])
    anal = upright(np.linspace(57, 73, 17), bot, [(58.6, 1.4), (60.8, 0.1), (63.6, -0.9), (66.6, -1.2), (69.6, -0.5), (72.2, 1.2), (74.0, 3.4), (74.4, 5.2)])

    # Tail fin: forked by a good third, both lobes broad and rounded, the upper one a little longer.
    spread = np.linspace(-1, 1, 23)
    tips = along_contour([(88.5, 2.4), (92.4, 0.3), (95.4, -0.3), (97.8, 0.6), (99.0, 2.9), (98.7, 5.4), (97.0, 7.7), (95.0, 9.4), (94.3, 10.5),
                          (95.2, 12.0), (97.8, 14.2), (99.8, 16.7), (100.4, 19.0), (99.3, 21.0), (96.8, 21.6), (93.0, 20.4), (88.5, 17.9)], len(spread))
    caudal = [(((83.0 - 1.6 * abs(s) ** 3) * U, float(h(AXIS + 4.2 * s))), (t[0] * U, float(h(t[1])))) for s, t in zip(spread, tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    def paired(root, contour, count):
        return [((0.0, q * U), (t[0] * U, t[1] * U)) for q, t in zip(np.linspace(root, -root, count), along_contour(contour, count))]
    pectoral = paired(1.6, [(13.4, 2.5), (14.6, 1.6), (14.4, -0.8), (13.0, -3.4), (10.6, -5.4), (7.8, -6.2), (5.0, -5.2)], 10)
    pelvic = paired(1.3, [(7.6, 2.6), (9.2, 1.8), (9.6, 0.0), (8.8, -2.2), (7.0, -3.8), (4.8, -3.9)], 7)
    pad = 0.4 * U
    return {
        "dorsal": Fin(dorsal, [0, 1, 3, 5, 7], pad=pad, embed=0.05),
        "adipose": Fin(adipose, [0, 5, 8, 10], pad=pad, embed=0.05),
        "anal": Fin(anal, [0, 5, 11, 16], pad=pad, embed=0.05),
        "caudal": Fin(caudal, [0, 4, 8, 11, 14, 18, 22], pad=0.2 * U, embed=0.07),
        "pectoral": Fin(pectoral, [0, 2, 5, 9], pad=pad, embed=0.06),
        "pelvic": Fin(pelvic, [0, 3, 6], pad=pad, embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. Both are spread to the side, as the
# fish props itself on them, and just clear the ground.
PECTORAL_ORIGIN = np.array([6.7 * U, h(3.2), z(22.6)])
PECTORAL_ALONG = unit([0.76, -0.12, 0.64])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 0.42, -0.66]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.9 * U, h(1.9), z(43.2)])
PELVIC_ALONG = unit([0.56, -0.10, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.72, 0.42, -0.50]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. Its tip lies well behind the snout.
JAW = [(2.5, 3.4, 4.7, 3.9), (4.3, 5.1, 4.55, 3.4), (7.4, 6.0, 4.3, 3.0)]

# Barbels of the right side, as points (d, x, height) from root to tip, and their width there in units. The one of
# the upper jaw grows out of the lip with a broad base, two finer and paler ones hang under the chin and trail
# on the ground. They are wider than the real ones, or they would vanish.
BARBELS = {
    "maxillary": ([(2.5, 4.2, 6.0), (3.4, 7.0, 5.5), (5.7, 9.5, 3.6), (9.2, 10.8, 0.9)], (0.062, 0.054, 0.036, 0.015)),
    "chin_outer": ([(5.4, 4.2, 3.7), (6.8, 5.8, 1.6), (10.6, 7.0, -0.6)], (0.036, 0.031, 0.015)),
    "chin_inner": ([(4.4, 1.9, 3.7), (5.6, 2.3, 1.4), (8.8, 2.9, -0.4)], (0.032, 0.027, 0.015)),
}
BARBEL_ROW = {name: 12 * i for i, name in enumerate(BARBELS)}  # height of each one's strip on the texture


def add_barbel(mesh, name, side, crossed=False, stations=None, wide=1.0, mirrored=False):
    """The two crossed strips of one barbel, or a single one that lies aslant."""
    points, widths = BARBELS[name]
    points = np.array([(x * U, h(y), z(d)) for d, x, y in points])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    stations = range(len(points)) if stations is None else stations
    flip, x, y = np.array([side, 1, 1]), LAYOUT["barbel"][0], LAYOUT["barbel"][1] + BARBEL_ROW[name] + 4
    course = np.gradient(points, axis=0)
    for strip in range(2 if crossed else 1):
        rows = []
        for i in stations:
            ahead = unit(course[i])
            level = unit(np.cross(ahead, (0.15, 1, 0.1) if name == "maxillary" else (0.3, 0, 1)))
            upright = np.cross(level, ahead)
            across = unit(level + upright * (1, -1)[strip])  # both strips aslant catch the same light, so that no stripes show
            rows.append([((points[i] + w * wide * across) * flip, (x + arc[i] * DENSITY, y + 3 * np.sign(w)), (arc[i] / arc[-1], np.sign(w), list(BARBELS).index(name)))
                         for w in (-widths[i] / 2, widths[i] / 2)])
        for (a, b), (c, e) in zip(rows, rows[1:]):
            quad = [a, c, e, b]
            mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(0.3 * side, 1, -0.2), island="barbel", attrs=[k for _, _, k in quad],
                     mirrored=mirrored or side < 0 or strip > 0)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(h((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(h(AXIS)), 0))
    body = model.bone("body", "root", (0, float(h(AXIS)), float(z(30))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(h(4.0)), float(z(6.6))))
    model.bone("dorsal_fin_1", "body", (0, float(h(top(28.0))), float(z(28.0))))
    model.bone("dorsal_fin_2", "rear", (0, float(h(top(54))), float(z(54))))
    model.bone("anal_fin", "rear", (0, float(h(bot(57))), float(z(57))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)
    d, x, y = BARBELS["maxillary"][0][0]
    model.bone("barbel_left", "body", (-x * U, float(h(y)), float(z(d))))
    model.bone("barbel_right", "body", (x * U, float(h(y)), float(z(d))))
    model.bone("chin_barbels", "jaw", (0, float(h(3.6)), float(z(5.0))))

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring: the snout lies lower than the rest, so one height for all would turn faces inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RING and k >= LIP:  # underside of the snout in front of the lower jaw, then the palate
            mesh.add(points, patch("lip" if i == 0 else "mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if 1 <= k <= 6:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: it bulges, with its foremost point halfway up.
    tip = {j: (loft.rings[0][j], loft.flat[0][min(j, LIP)], j, loft.girth[0][j]) for j in range(POINTS)}
    for name, j, (d, x, y) in (("n0", 0, (0.0, 0.0, 6.2)), ("n1", 1, (0.2, 1.8, 6.15)), ("n2", 2, (0.9, 3.4, 6.0))):
        tip[name] = np.array([x * U, float(h(y)), float(z(d))]), (loft.flat[0][j] + loft.flat[0][LIP]) / 2, (j + LIP) / 2, (loft.girth[0][j] + loft.girth[0][LIP]) / 2
    for side in (1, -1):
        for corners in ((0, 1, "n1", "n0"), (1, 2, "n2", "n1"), (2, 3, 4, "n2"), ("n0", "n1", 6, 7), ("n1", "n2", 5, 6), ("n2", 4, 5)):
            body.add([tip[j][0] * (side, 1, 1) for j in corners], [tip[j][1] + corner + (1.5, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j][0], tip[j][2], 0, tip[j][3]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends, so it
    # reaches further forward the wider the body is. The slim tail stalk does not
    # need it on the belly, nor the thin root of the tail fin at all.
    for index, mesh, slope, sectors in ((FIRST_REAR, rear, 0.22, range(POINTS - 1)), (FIRST_TAIL, tail, 0.21, range(POINTS - 2))):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        wide = ring[:, 0].max()
        reach = 0.015 + 0.37 * wide
        sleeve = Loft([(ring - centre) * (1 - slope * reach / wide, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=sectors):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a shallow trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 1.0 if d < 3 else 0.0
        return np.array([(0, h(lip + 0.15), z(d)), (w * U, h(lip - 0.02), z(d + sweep)), (0.92 * w * U, h(chin + 0.46 * depth), z(d + sweep)),
                         (0.56 * w * U, h(chin + 0.09 * depth), z(d + 0.4 * sweep)), (0, h(chin), z(d))], float)
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(h(np.mean([JAW[i][2:], JAW[i + 1][2:]]))), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][0][0], 0) + chin_corner + (4, 0) for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    for name, side in (("right", 1), ("left", -1)):
        add_barbel(model.mesh(f"barbel_{name}"), "maxillary", side, crossed=True)
        add_barbel(model.mesh("chin_barbels"), "chin_outer", side)
        add_barbel(model.mesh("chin_barbels"), "chin_inner", side)

    # Eyes: a low dome on the side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 2), (3, 2), (3, 3), (2, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, float(h(EYE["y"])), float(z(EYE["d"]))])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = 2 * np.pi * np.arange(EYE_SIDES) / EYE_SIDES
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.006) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.020) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % EYE_SIDES], inner[(j + 1) % EYE_SIDES], inner[j]] for j in range(EYE_SIDES)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.3, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.012)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0095)
    # The mesh from afar is open in front. The snout is closed with one face on each side.
    front = [loft.rings[0][0], loft.rings[0][3], loft.rings[0][4], np.array([0.0, float(h(3.9)), loft.rings[0][4][2]])]
    for side in (1, -1):
        model.far["body"].add([p * (side, 1, 1) for p in front], [loft.flat[0][j] + corner for j in (0, 3, 4, 4)], outward=(0, 0, -1), island="skin", mirrored=True)
    # From afar one strip is enough for a barbel, a little wider.
    model.far["chin_barbels"] = Mesh()
    for name, side in (("right", 1), ("left", -1)):
        far = model.far[f"barbel_{name}"] = Mesh()
        add_barbel(far, "maxillary", side, stations=(0, 1, 3), wide=1.4, mirrored=True)
        add_barbel(model.far["chin_barbels"], "chin_outer", side, stations=(0, 2), wide=1.4, mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it; d and heights are
# turned into percent of the length again.

LATERAL = ([21, 26, 34, 46, 56, 66, 75, 84], [10.6, 10.0, 9.3, 8.7, 8.9, 9.3, 9.8, 10.2])


def window(x, low, high, soft):
    """1 between low and high, fading out over `soft` around both."""
    return step(low - soft, low + soft, x) * step(high + soft, high - soft, x)


def spots(d, t):
    """Small dark spots strewn over trunk and tail, 0..1: one in some cells of a grid, each at its own place and of its
    own size. They get fewer towards the belly."""
    arc = t * np.interp(d, [15, 28, 46, 66, 83], [24.0, 24.0, 19.5, 13.5, 9.5])  # percent of the length round the body
    result = np.zeros(np.shape(d))
    ragged = 0.45 * (noise(d * 1.6, arc * 1.6, 77) - 0.5)
    for size, share, low, high, seed in ((3.6, 0.42, 0.34, 0.78, 71), (1.9, 0.26, 0.24, 0.42, 75)):
        cx, cy = np.floor(d / size), np.floor(arc / size)
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                ix, iy = cx + ox, cy + oy
                px, py = (ix + 0.2 + 0.6 * cell_random(ix, iy, seed)) * size, (iy + 0.2 + 0.6 * cell_random(ix, iy, seed + 1)) * size
                radius = low + (high - low) * cell_random(ix, iy, seed + 2) ** 2
                there = cell_random(ix, iy, seed + 3) < share
                result = np.maximum(result, there * step(radius + 0.16, radius - 0.12, np.hypot((d - px) * 0.9, arc - py) + ragged))
    return result * window(d, 22.5, 83, 1.5) * step(0.74, 0.60, t)


def mottling(d, y):
    """Soft clouds in the naked skin."""
    return 0.15 * (noise(d * 0.21, y * 0.34, 4) - 0.5) + 0.07 * (noise(d * 0.8, y * 0.9, 9) - 0.5)


def tail_root(d, y):
    """The dusky, golden end of the tail stalk. Skin and fin share it, so no edge shows."""
    colour = ramp(d, [76, 82, 85, 88, 93, 100], [(138, 102, 62), (130, 97, 58), (118, 90, 52), (142, 111, 60), (180, 148, 80), (168, 140, 80)])
    return colour * (1 + 0.14 * (noise(d * 0.5, y * 0.5, 36) - 0.5))[..., None]


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    x, y, d = x / U, (y - BELLY) / U, (d + LENGTH / 2) / U

    # Ground: naked, wet skin, dark olive brown on the back, warmer on the flank, a rosy grey below and pale on the belly.
    wave = 0.09 * (noise(d * 0.11, t * 4, 1) - 0.5)
    colour = ramp(np.clip(t + wave, 0, 1), [0.0, 0.12, 0.28, 0.44, 0.58, 0.72, 0.86, 1.0],
                  [(66, 54, 36), (78, 63, 40), (106, 82, 50), (134, 100, 62), (164, 118, 84), (192, 148, 122), (204, 176, 158), (204, 186, 174)])
    # Olive gold clouds on the flank, most of them behind the head.
    gold = step(0.46, 0.74, noise(d * 0.17, t * 7, 11)) * window(t, 0.14, 0.52, 0.08)
    colour = mix(colour, (160, 126, 58), 0.42 * gold)
    colour *= (1 + mottling(d, y))[..., None]

    # The sheen of wet skin: a soft pale band high on the flank.
    colour = mix(colour, (190, 172, 134), 0.15 * step(0.09, 0.0, np.abs(t - 0.27 - 0.03 * (noise(d * 0.06, 5, 5) - 0.5))) * (0.4 + 0.6 * noise(d * 0.09, 3, 6)))
    colour *= np.interp(k, [0.0, 0.5, 1.5, 3.0, 4.0, 5.0, 6.0, 7.0], [0.90, 0.96, 1.0, 1.0, 1.02, 1.05, 1.04, 1.02])[..., None]
    colour = mix(colour, (44, 36, 26), 0.72 * spots(d, t))

    # The lateral line is a fine pale thread.
    line = np.interp(d, *LATERAL)
    colour = mix(colour, (206, 176, 128), 0.40 * step(0.26, 0.10, np.abs(y - line)) * window(d, 23, 81, 1.0))

    # Where fins stand on the body: a golden root at the pectoral fin, a dark one at the dorsal spine.
    colour = mix(colour, (190, 146, 62), 0.55 * step(1.0, 0.3, np.hypot((d - 23.6) / 2.8, (y - 4.0) / 1.7)))
    colour = mix(colour, (56, 47, 32), 0.45 * step(1.0, 0.2, np.hypot((d - 28.0) / 2.6, t / 0.10)))
    colour = mix(colour, tail_root(d, y), step(77.5, 83.0, d))
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.36 * step(0.24, 0.02, behind) * step(1.4, 2.4, k) * step(6.4, 5.4, k))[..., None]

    head = mix(paint_head(x, y, d, k, ring, t), colour, 0.55 * step(GILL_RING - 0.5, GILL_RING, ring) * step(3.2, 1.6, k))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(x, y, d, k, ring, t):
    """Dark olive brown down to the edge of the jaw, the throat pale and rosy."""
    crown = np.interp(d, [0.0, 0.5, 2.7, 5.6, 12.0, 16.2, 21], [6.4, 7.7, 9.8, 11.3, 13.9, 15.0, 15.7])
    pale = np.interp(d, [0.0, 4.0, 7.0, 12, 17, 22], [4.6, 4.4, 4.2, 3.9, 3.7, 3.7]) + 0.8 * (noise(d * 0.25, y * 0.3, 21) - 0.5)
    share = (y - pale) / (crown - pale)   # 0 where the pale throat begins, 1 on the crown
    head = ramp(share, [-0.30, -0.08, 0.06, 0.20, 0.42, 0.70, 1.0],
                [(218, 190, 172), (210, 174, 150), (178, 138, 104), (130, 99, 64), (106, 83, 51), (82, 66, 42), (66, 54, 36)])
    head *= (1 + 0.18 * (noise(d * 0.3, t * 6, 22) - 0.5) + mottling(d, y))[..., None]
    head = mix(head, (74, 62, 42), 0.45 * step(4.4, 1.0, d) * step(0.0, 0.3, share))

    # Upper lip: a pale, orange edge that rises from the corner of the mouth to the barbel, below it the line of the mouth.
    lip = y - mouth(d)
    head = mix(head, (222, 158, 104), 0.72 * step(0.95, 0.45, lip) * step(1.6, 2.6, d) * step(6.4, 5.4, d) * (k > 2.8))
    head = mix(head, (84, 54, 38), 0.65 * step(0.30, 0.08, lip) * (d < 6.0) * (k > 2.8))
    # the root of the maxillary barbel
    head = mix(head, (58, 49, 35), 0.60 * step(1.0, 0.4, np.hypot((d - 2.0) / 1.7, (y - 6.0) / 1.2)) * (k > 2))

    # Relief: the cheek muscle catches light, a groove runs behind it, the gill cover has a pale membrane.
    head = mix(head, (168, 134, 78), 0.30 * step(1.0, 0.1, np.hypot((d - 13.6) / 3.8, (y - 6.8) / 2.6)))
    groove, _ = paintkit.polyline_distance(d, y, [(17.4, 12.4), (18.2, 9.4), (17.2, 6.6), (15.2, 4.4), (12.8, 3.0)])
    head *= (1 - 0.15 * step(0.75, 0.10, groove))[..., None]
    rim = GILL_RING - ring
    side = step(1.8, 2.8, k) * step(6.8, 5.8, k)
    head = mix(head, (186, 142, 98), 0.55 * side * step(0.17, 0.07, rim) * step(11.5, 8.5, y))
    head *= (1 - 0.14 * side * step(0.10, 0.03, np.abs(rim - 0.25)))[..., None]
    # a dark patch where the gill slit ends above
    head = mix(head, (52, 44, 31), 0.55 * step(1.0, 0.35, np.hypot((d - 20.6) / 2.2, (y - 10.6) / 2.3)))

    # The eye sits in a dark ring. Nostrils: the front one at the lip, the rear one with a small reddish flap.
    socket = np.hypot((d - EYE["d"]), (y - EYE["y"]) * 1.12) * U / EYE["radius"]
    head = mix(head, (54, 46, 32), 0.55 * step(1.45, 1.10, socket))
    head = mix(head, (34, 28, 22), 0.85 * (np.hypot(d - 2.0, x - 2.5) < 0.30) * (k < 3))
    head = mix(head, (34, 28, 22), 0.85 * (np.hypot(d - 4.5, x - 2.5) < 0.42) * (k < 3))
    head = mix(head, (176, 98, 62), 0.75 * (np.hypot(d - 3.95, x - 2.5) < 0.34) * (k < 3))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = (d + LENGTH / 2) / U
    colour = ramp(k, [1.0, 1.4, 2.2, 3.0, 4.0], [(196, 136, 96), (208, 160, 128), (211, 175, 150), (212, 179, 156), (213, 181, 159)])
    colour = mix(colour, (188, 140, 104), 0.5 * step(4.2, 2.6, d) * step(4.4, 2.0, k))
    return colour * (1 + 0.06 * (noise(d * 0.5, k * 3, 6) - 0.5))[..., None]


def paint_eye(attrs):
    """Dark bronze iris, a thin copper ring round the black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.5, 0.9], [(122, 106, 88), (102, 90, 76), (78, 69, 60), (58, 52, 45)])
    colour = np.where((radius < 0.70)[..., None], (176, 134, 92), colour)
    colour = np.where((radius < 0.56)[..., None], (14, 13, 16), colour)
    colour = np.where((radius > 0.92)[..., None], (40, 34, 26), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.10)[..., None], (240, 244, 246), colour)
    return colour, radius <= 1.0


def paint_barbel(attrs):
    """That of the upper jaw as dark as the snout, with a paler tip; those of the chin whitish."""
    s, kind = attrs[..., 0], np.rint(attrs[..., 2])
    long = ramp(s, [0.0, 0.3, 0.7, 1.0], [(76, 63, 42), (70, 59, 40), (86, 74, 54), (150, 134, 112)])
    chin = ramp(s, [0.0, 0.3, 1.0], [(204, 162, 136), (206, 174, 150), (196, 172, 152)])
    return np.where((kind == 0)[..., None], long, chin)


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out beyond it, so
    that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def notched(m, depth):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def membrane(m, colours, seed, rays=(58, 50, 32), strength=0.38, thickness=0.0052, branch=0.5):
    """Skin between the rays, which split in two towards the edge."""
    colour = ramp(m.along, [0.0, 0.2, 0.5, 0.8, 1.0], colours)
    colour *= (1 + 0.12 * (noise(m.position * 9, m.along * 4, seed) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & (m.gap > 0.035)
    return mix(colour, rays, strength * ((m.ray < thickness) | twig) * step(0.0, 0.12, m.along))


def spine(p, q, fin, colour, alpha, tint, half, teeth=0.0):
    """The stout bony ray in front, with fine teeth on its rear edge."""
    off, along = paintkit.segment_distance(p, q, *fin.rays[0])
    hit = off < half * (1 - 0.45 * along)
    colour = mix(colour, ramp(along, [0.0, 0.6, 1.0], tint), 0.92 * hit)
    if teeth:
        comb = ~hit & (off < half * (1 - 0.45 * along) + 0.010) & (np.floor(along * teeth) % 2 == 0) & (along > 0.15) & (along < 0.92)
        colour = mix(colour, ramp(along, [0.0, 0.6, 1.0], tint), 0.55 * comb)
    return colour, alpha | hit


def paint_dorsal(m, p, q, fin):
    colour = membrane(m, [(96, 80, 48), (138, 116, 64), (172, 146, 82), (182, 156, 92), (160, 136, 80)], 41, strength=0.48, branch=0.55)
    colour = mix(colour, (204, 180, 116), 0.34 * window(m.across, 0.25, 0.75, 0.15) * window(m.along, 0.3, 0.9, 0.1))  # clear skin between the rays
    # dark behind the spine and at the tip
    colour = mix(colour, (62, 52, 34), np.maximum(0.60 * step(0.20, 0.06, m.position), 0.60 * step(0.70, 1.0, m.along) * step(0.45, 0.15, m.position)))
    return spine(p, q, fin, colour, notched(m, 0.03), [(74, 61, 40), (62, 52, 35), (50, 42, 30)], 0.028)


def paint_anal(m, p, q, fin):
    colour = membrane(m, [(176, 138, 96), (160, 128, 78), (150, 122, 72), (176, 150, 104), (206, 184, 146)], 51, strength=0.30)
    return colour, notched(m, 0.02)


def paint_adipose(m, p, q, fin):
    """Flesh without rays: as the back at its root, olive gold towards the thin edge, which is dusky at the free end."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(74, 60, 39), (98, 78, 46), (142, 112, 60), (164, 132, 72)])
    dots = noise(p * 26, q * 26, 63) > 0.80
    colour = mix(colour, (58, 48, 32), 0.45 * dots * step(0.85, 0.6, m.along))
    colour *= (1 + 0.12 * (noise(p * 14, q * 14, 61) - 0.5))[..., None]
    return mix(colour, (92, 76, 46), 0.45 * step(0.86, 0.97, m.position)), m.inside & (m.along <= 1)


def paint_caudal(m, p, q, fin):
    d, y = p / U, (q - BELLY) / U
    colour = tail_root(d, y)
    twig = (np.abs(m.across - 0.5) * m.gap < 0.0045) & (m.along > 0.45) & (m.gap > 0.03)
    colour = mix(colour, (78, 60, 34), 0.30 * ((m.ray < 0.0055) | (twig & (m.along > 0.6))) * step(0.012, 0.024, m.gap))
    # dusky along the edges of both lobes, a paler hem behind
    colour = mix(colour, (92, 73, 42), 0.55 * step(0.16, 0.03, np.minimum(m.position, 1 - m.position)))
    colour = mix(colour, (196, 172, 116), 0.35 * step(0.90, 0.98, m.along))
    return colour, notched(m, 0.02)


def paint_pectoral(m, p, q, fin):
    colour = membrane(m, [(196, 150, 60), (180, 140, 62), (136, 110, 60), (118, 98, 58), (150, 130, 86)], 81, strength=0.50)
    # the thick spine is dusky in front and has a golden seam behind
    colour = mix(colour, (214, 172, 82), 0.65 * window(m.position, 0.05, 0.13, 0.03))
    return spine(p, q, fin, colour, notched(m, 0.05), [(150, 116, 66), (126, 102, 66), (168, 146, 108)], 0.034)


def paint_pelvic(m, p, q, fin):
    colour = membrane(m, [(196, 152, 84), (182, 144, 72), (164, 132, 66), (180, 152, 92), (206, 184, 136)], 91)
    return mix(colour, (206, 168, 98), 0.55 * step(0.13, 0.05, m.position)), notched(m, 0.05)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "adipose": paint_adipose, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (158, 100, 84)), ("gills", (120, 66, 52)), ("lip", (186, 132, 96))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q, parts[name])
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(p, q, parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

LIFT = 0.15     # how far off the ground it swims, in units


def animations():
    clips = {}
    sine = animkit.sine

    # Lying on the bottom, propped on the spread pectorals. Only the mouth and the gill covers breathe, and the barbels feel
    # about, each in its own time.
    idle = animkit.Clip(3.0, 48)

    def breath(phase, lag=0.0):
        return max(0.0, sine(phase, 2, lag)) ** 1.5
    idle.rotate("jaw", lambda phase: (3.2 * breath(phase), 0, 0))
    idle.track("body", "scale", lambda phase: (1 + 0.018 * breath(phase, 80), 1, 1))
    idle.rotate("barbel_right", lambda phase: (3 * sine(phase, 1, 40) + 2 * sine(phase, 2, 200), -2 + 8 * sine(phase, 1, 0) + 3 * sine(phase, 3, 70), 0))
    idle.rotate("barbel_left", lambda phase: (3 * sine(phase, 1, 230) + 2 * sine(phase, 3, 20), 2 + 7 * sine(phase, 1, 130) + 4 * sine(phase, 2, 310), 0))
    idle.rotate("chin_barbels", lambda phase: (3 + 3 * sine(phase, 2, 100), 5 * sine(phase, 1, 250), 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * 1.6 * sine(phase, 1, l), s * (0.8 + 0.8 * sine(phase, 1, l + 90))))
    idle.rotate("dorsal_fin_1", lambda phase: (-5.0 * max(0.0, sine(phase, 1, 30)) ** 3, 0, 0))
    idle.rotate("caudal_fin", lambda phase: (0, 2.2 * sine(phase, 1, 120), 0))
    clips["idle"] = idle

    # Cruising close over the ground, 0.8 lengths a second at 1.7 beats. The wave starts behind the head and grows
    # evenly to the tail.
    swim = animkit.Clip(0.6, 20)
    animkit.yaw_wave(swim, [("body", -2.8, 0), ("rear", 9.0, 55), ("tail", 11.0, 125), ("caudal_fin", 12.5, 190)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (16 + 2.5 * sine(phase, 1, l)), s * (4 + 3 * sine(phase, 1, l + 60))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (4, s * 6, s * (3 + 2 * sine(phase, 1, 60))))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (2 * sine(phase, 1, l + 30), s * 14 + 4 * sine(phase, 1, 150), 0))
    swim.rotate("chin_barbels", lambda phase: (6 + 3 * sine(phase, 1, 60), 4 * sine(phase, 1, 160), 0))
    swim.rotate("dorsal_fin_1", lambda phase: (-10, 0, 0))
    swim.rotate("anal_fin", lambda phase: (0, 1.5 * sine(phase, 1, 120), -4 * sine(phase, 1, 150)))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 2 * sine(phase, 1, 140), 0))
    swim.track("root", "position", lambda phase: (0, LIFT + 0.015 * sine(phase, 1, 30), 0))
    clips["swim"] = swim

    # Fleeing: the whole fish whips, fins and barbels lie along the body, the dorsal fin is folded.
    dart = animkit.Clip(0.17, 9)
    animkit.yaw_wave(dart, [("body", -5.5, 0), ("rear", 15.0, 50), ("tail", 17.0, 120), ("caudal_fin", 19.0, 185)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 40, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (4, sign * 26, 0))
        dart.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 34 + 2 * sine(phase, 1, 150), 0))
    dart.hold("chin_barbels", "rotation", (16, 0, 0))
    dart.hold("dorsal_fin_1", "rotation", (-24, 0, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.55, 1))
    dart.hold("root", "position", (0, LIFT, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back, then a pause with a
    # twitch, gasping all the while. The spines stay locked, as catfish hold them when they are seized.
    flop = animkit.Clip(1.5, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.13 + 0.05 * max(0.0, curl(phase)) + 0.22 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -19), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    # what lies under the fish is pressed flat against it, what lies above hangs
    flop.hold("pectoral_left", "scale", (0.15, 1, 1))
    flop.hold("pelvic_left", "scale", (0.4, 1, 1))
    flop.hold("barbel_left", "scale", (0.7, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 16 - 12 * max(0.0, curl(phase)), 0))
    flop.rotate("barbel_right", lambda phase: (0, 14 + 5 * curl(phase), 0))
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
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        low, high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", high - low, "eye", EYE_SIZE)
        check_layout(fish)
