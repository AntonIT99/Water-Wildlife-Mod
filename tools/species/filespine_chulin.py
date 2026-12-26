"""Filespine chulin (Rhamdia laticauda), a catfish of Central American mountain brooks: model, texture and animations.

    python tools/species/filespine_chulin.py            writes the three asset files
    python tools/species/filespine_chulin.py --layout   writes a texture that shows the layout instead

An adult of 22 cm total length at real size: 16 units to the block, so 3.52 units from the snout to the tips of
the tail. Shapes are given in percent of that length: `d` behind the snout, heights above the lowest point of the
belly. Outline and fins are measured on a photograph of a live fish exactly from the side, whose sagging tail is
straightened here, widths on photographs from above and aslant in front.

It lies on the bottom between stones, so the model does too: the belly is at y = 0.05, which leaves little room for the
anal fin. That one is half folded at rest and unfolds when the fish swims. Males and females look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "filespine_chulin"
WIDTH, HEIGHT = 512, 256
LENGTH = 3.52
U = LENGTH / 100    # one percent of the length
BELLY = 0.05
DENSITY = 118       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 200


def z(d):
    return np.asarray(d, float) * U - LENGTH / 2


def h(y):
    return BELLY + np.asarray(y, float) * U


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. Slender: back and belly run almost
# level from the dorsal fin to the end of the adipose fin, and the tail stalk is deep and widens again to the tail fin.
OUTLINE = Profile(("top", "bot", "w"), [
    (14, 10.3, 0.1, 7.1),
    (19, 11.6, 0.0, 7.2),
    (24, 12.6, 0.0, 7.1),
    (31, 13.4, 0.0, 6.5),
    (41, 13.4, 0.1, 5.7),
    (52, 13.3, 0.6, 4.8),
    (62, 12.8, 1.0, 3.9),
    (70, 12.1, 1.5, 3.1),
    (77, 11.4, 1.9, 2.3),
    (85, 12.0, 1.6, 0.9),
])
JOINTS = (47, 77, 85)               # body | rear | tail | caudal fin
AXIS = 6.8                          # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Flat below in front, the tail an upright oval.
BODY_SHAPE = [(0.40, 0.035), (0.74, 0.150), (0.96, 0.370), (1.00, 0.610), (0.86, 0.850), (0.50, 0.970)]
TAIL_SHAPE = [(0.42, 0.030), (0.76, 0.130), (0.97, 0.330), (1.00, 0.560), (0.88, 0.780), (0.52, 0.940)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 4         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width and height of every point. Broad and flat, the snout a wide round arch in plan that
# hangs a little over the mouth. The eye sits high and looks aslant upwards from the face between points 2 and 3.
# Rings 0 and 1 are the upper jaw.
HEAD = [
    [(0.6, 0.0, 4.75), (0.8, 1.9, 4.65), (1.4, 3.5, 4.3), (2.1, 4.6, 3.65), (2.3, 4.75, 2.75),
     (1.6, 3.3, 2.65), (0.9, 1.7, 2.6), (0.7, 0.0, 2.6)],
    [(2.6, 0.0, 5.75), (2.65, 2.1, 5.6), (2.9, 3.9, 5.1), (3.3, 5.3, 4.0), (3.6, 5.55, 2.5),
     (3.6, 3.7, 2.45), (3.6, 1.8, 2.45), (3.6, 0.0, 2.45)],
    # corner of the mouth: the last points are the throat behind the lower jaw
    [(5.2, 0.0, 6.9), (5.2, 2.3, 6.7), (5.2, 4.2, 6.05), (5.2, 5.85, 4.4), (5.2, 6.2, 2.35),
     (5.2, 5.5, 2.1), (5.2, 3.5, 1.2), (5.2, 0.0, 1.0)],
    [(11.0, 0.0, 9.15), (11.0, 2.7, 8.9), (11.0, 4.9, 7.9), (11.0, 6.7, 5.3), (11.0, 7.1, 3.1),
     (10.6, 6.1, 1.3), (10.0, 3.7, 0.45), (9.4, 0.0, 0.3)],
    # the cheek, then the rear edge of the gill cover, swept forward to the throat
    [(15.0, 0.0, 10.55), (15.1, 2.8, 10.2), (15.3, 5.2, 9.0), (15.7, 7.1, 6.0), (15.3, 7.5, 3.5),
     (14.0, 6.4, 1.3), (12.4, 3.9, 0.35), (11.4, 0.0, 0.15)],
    [(18.6, 0.0, 11.5), (18.8, 2.9, 11.1), (19.4, 5.4, 9.75), (20.2, 7.25, 6.4), (19.6, 7.65, 3.8),
     (17.6, 6.6, 1.35), (15.2, 4.0, 0.35), (13.8, 0.0, 0.1)],
]
STEP = (0.0, 0.0, 0.12, 0.45, 0.65, 0.50, 0.15, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [2.3, 3.6, 5.2], [2.75, 2.5, 2.35])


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
    end[:, 2] += np.array((0.6, 0.9, 1.6, 2.7, 3.1, 2.4, 1.2, 0.6)) * U
    return [
        *head,
        shoulder,
        section([26.0, 26.0, 26.4, 27.2, 27.0, 25.4, 23.0, 22.0], BODY_SHAPE),
        section(35.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(63, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 11, 12
EYE = dict(d=8.3, y=6.15, radius=0.047)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIDES = 6
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal": (372, 2), "caudal": (372, 104), "pelvic": (452, 2), "adipose": (2, 112), "anal": (2, 170), "pectoral": (138, 150),
          "jaw": (203, 150), "eye": (246, 150), "barbel": (246, 200), "mouth": (290, 150), "gills": (300, 150), "lip": (310, 150)}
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

    # Dorsal: a thin spine and six soft rays, high and rounded, its rear edge upright.
    dorsal = upright(np.linspace(30.5, 41.2, 7), top, [(35.8, 21.0), (37.7, 22.9), (39.8, 22.6), (41.6, 20.7), (42.8, 17.9), (43.2, 15.7), (42.6, 14.1)])
    # Adipose fin: a very long, low ridge that rises slowly and ends in a short free lobe.
    adipose = upright(np.linspace(50, 76.5, 13), top, [(52.5, 13.7), (57, 14.9), (62, 15.8), (67, 15.9), (71.5, 15.3), (75.5, 14.0), (78.2, 12.7), (78.4, 11.7)])
    anal = upright(np.linspace(60, 73.5, 13), bot, [(61.8, -0.1), (64.0, -0.9), (66.8, -1.3), (69.8, -1.2), (72.8, -0.5), (75.4, 0.7), (76.4, 2.2)])

    # Tail fin: both lobes broad and rounded with a deep notch between them, the lower one a little larger.
    spread = np.linspace(-1, 1, 25)
    tips = along_contour([(87.5, 0.9), (91.5, -0.4), (95.6, -1.2), (98.6, -1.0), (100.0, 0.4), (99.8, 2.4), (98.0, 4.3), (95.0, 5.9), (92.9, 7.0),
                          (94.4, 8.5), (97.0, 10.3), (98.6, 12.3), (98.8, 14.1), (97.5, 15.2), (94.8, 15.1), (91.4, 14.1), (87.5, 12.9)], len(spread))
    caudal = [(((85.0 - 1.8 * abs(s) ** 3) * U, float(h(AXIS + 4.3 * s))), (t[0] * U, float(h(t[1])))) for s, t in zip(spread, tips)]
    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    def paired(root, contour, count):
        return [((0.0, q * U), (t[0] * U, t[1] * U)) for q, t in zip(np.linspace(root, -root, count), along_contour(contour, count))]
    pectoral = paired(1.3, [(9.8, 1.9), (11.2, 1.3), (11.4, -0.6), (10.6, -2.8), (8.8, -4.4), (6.4, -4.9), (4.0, -4.0)], 10)
    pelvic = paired(1.3, [(7.8, 2.3), (9.3, 1.6), (9.8, 0.0), (9.1, -2.0), (7.3, -3.4), (4.8, -3.5)], 7)
    pad = 0.4 * U
    return {
        "dorsal": Fin(dorsal, [0, 1, 2, 4, 6], pad=pad, embed=0.05),
        "adipose": Fin(adipose, [0, 4, 8, 10, 12], pad=pad, embed=0.05),
        "anal": Fin(anal, [0, 4, 8, 12], pad=pad, embed=0.08),
        "caudal": Fin(caudal, [0, 5, 9, 12, 15, 19, 24], pad=0.2 * U, embed=0.07),
        "pectoral": Fin(pectoral, [0, 2, 5, 9], pad=pad, embed=0.06),
        "pelvic": Fin(pelvic, [0, 3, 6], pad=pad, embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. Both are spread to the side, as the
# fish props itself on them, and just clear the ground.
PECTORAL_ORIGIN = np.array([6.3 * U, h(2.5), z(20.0)])
PECTORAL_ALONG = unit([0.70, -0.06, 0.71])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.52, 0.60, -0.60]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.9 * U, h(1.1), z(41.5)])
PELVIC_ALONG = unit([0.52, -0.08, 0.85])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.66, 0.48, -0.50]), PELVIC_ALONG))
# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. Its tip lies just behind the snout.
JAW = [(1.6, 3.5, 2.55, 1.55), (3.6, 5.35, 2.5, 0.9), (7.4, 6.5, 2.4, 0.4)]

# Barbels of the right side, as points (d, x, height) from root to tip, and their width there in units. The one of
# the upper jaw is very long: it swings out from the lip and reaches back under the dorsal fin. Two finer and paler ones
# hang under the chin and trail on the ground. They are wider than the real ones, or they would vanish.
BARBELS = {
    "maxillary": ([(2.2, 3.7, 3.5), (2.6, 6.9, 4.2), (6.0, 10.4, 4.1), (12.5, 13.0, 2.7), (22.0, 14.2, 0.6), (34.0, 13.4, -0.9)], (0.046, 0.042, 0.038, 0.032, 0.024, 0.012)),
    "chin_outer": ([(4.2, 4.3, 1.2), (5.4, 7.0, 0.0), (13.0, 10.2, -1.1)], (0.033, 0.029, 0.013)),
    "chin_inner": ([(3.0, 2.0, 1.3), (3.6, 2.8, -0.3), (9.4, 5.0, -1.15)], (0.030, 0.026, 0.013)),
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
    jaw = model.bone("jaw", "body", (0, float(h(2.1)), float(z(6.0))))
    model.bone("dorsal_fin_1", "body", (0, float(h(top(30.5))), float(z(30.5))))
    model.bone("dorsal_fin_2", "rear", (0, float(h(top(50))), float(z(50))))
    model.bone("anal_fin", "rear", (0, float(h(bot(60))), float(z(60))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)
    d, x, y = BARBELS["maxillary"][0][0]
    model.bone("barbel_left", "body", (-x * U, float(h(y)), float(z(d))))
    model.bone("barbel_right", "body", (x * U, float(h(y)), float(z(d))))
    model.bone("chin_barbels", "jaw", (0, float(h(1.2)), float(z(3.8))))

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
            mesh.add(points, patch("lip" if i == 0 or k == LIP else "mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if 1 <= k <= 6:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: it bulges, with its foremost point halfway up.
    tip = {j: (loft.rings[0][j], loft.flat[0][min(j, LIP)], j, loft.girth[0][j]) for j in range(POINTS)}
    for name, j, (d, x, y) in (("n0", 0, (0.0, 0.0, 3.7)), ("n1", 1, (0.2, 1.9, 3.65)), ("n2", 2, (0.95, 3.5, 3.55))):
        tip[name] = np.array([x * U, float(h(y)), float(z(d))]), (loft.flat[0][j] + loft.flat[0][LIP]) / 2, (j + LIP) / 2, (loft.girth[0][j] + loft.girth[0][LIP]) / 2
    for side in (1, -1):
        for corners in ((0, 1, "n1", "n0"), (1, 2, "n2", "n1"), (2, 3, 4, "n2"), ("n0", "n1", 6, 7), ("n1", "n2", 5, 6), ("n2", 4, 5)):
            body.add([tip[j][0] * (side, 1, 1) for j in corners], [tip[j][1] + corner + (1.5, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j][0], tip[j][2], 0, tip[j][3]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends, so it
    # reaches further forward the wider the body is.
    for index, mesh, slope in ((FIRST_REAR, rear, 0.22), (FIRST_TAIL, tail, 0.21), (FIRST_CAUDAL, caudal, 0.21)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        wide = ring[:, 0].max()
        reach = 0.015 + 0.37 * wide
        sleeve = Loft([(ring - centre) * (1 - slope * reach / wide, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a shallow trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 1.1 if d < 3 else 0.0
        return np.array([(0, h(lip + 0.05), z(d)), (w * U, h(lip - 0.02), z(d + sweep)), (0.92 * w * U, h(chin + 0.46 * depth), z(d + sweep)),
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
    front = [loft.rings[0][0], loft.rings[0][3], loft.rings[0][4], np.array([0.0, float(h(1.5)), loft.rings[0][4][2]])]
    for side in (1, -1):
        model.far["body"].add([p * (side, 1, 1) for p in front], [loft.flat[0][j] + corner for j in (0, 3, 4, 4)], outward=(0, 0, -1), island="skin", mirrored=True)
    # From afar one strip is enough for a barbel, a little wider.
    model.far["chin_barbels"] = Mesh()
    for name, side in (("right", 1), ("left", -1)):
        far = model.far[f"barbel_{name}"] = Mesh()
        add_barbel(far, "maxillary", side, stations=(0, 2, 5), wide=1.4, mirrored=True)
        add_barbel(model.far["chin_barbels"], "chin_outer", side, stations=(0, 2), wide=1.4, mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it; d and heights are
# turned into percent of the length again.

LATERAL = ([18, 24, 31, 41, 52, 62, 70, 77, 88], [7.2, 7.4, 7.3, 7.0, 6.9, 6.9, 6.9, 6.9, 7.0])
def window(x, low, high, soft):
    """1 between low and high, fading out over `soft` around both."""
    return step(low - soft, low + soft, x) * step(high + soft, high - soft, x)


def freckles(d, arc):
    """The fine marbling of the flanks, -1..1: short pale and dark flecks a little longer than high."""
    return np.clip(2.6 * (noise(d * 1.05, arc * 1.35, 71) - 0.5) + 1.2 * (noise(d * 2.1, arc * 2.4, 75) - 0.5), -1, 1)


def mottling(d, y):
    """Soft clouds in the naked skin."""
    return 0.16 * (noise(d * 0.21, y * 0.34, 4) - 0.5) + 0.05 * (noise(d * 0.8, y * 0.9, 9) - 0.5)


def tail_root(d, y):
    """The dark, bowed end of the flesh and the amber fin behind it. Skin and fin share it, so no edge shows."""
    bow = d + 0.07 * (y - AXIS + 0.4) ** 2      # the dark edge bulges backwards in the middle
    colour = ramp(bow, [78, 84, 86.2, 88.4, 90.0, 94.5, 100], [(104, 76, 56), (96, 67, 50), (72, 49, 38), (78, 54, 38), (142, 104, 56), (170, 134, 78), (186, 154, 98)])
    return colour * (1 + 0.12 * (noise(d * 0.5, y * 0.5, 36) - 0.5))[..., None]


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    x, y, d = x / U, (y - BELLY) / U, (d + LENGTH / 2) / U
    arc = t * np.interp(d, [15, 28, 46, 66, 85], [20.0, 20.0, 18.0, 14.0, 10.5])  # percent of the length round the body

    # Ground: naked, wet skin, olive brown on the back, a warm reddish brown on the flank, a dull rose below and pale on the belly.
    wave = 0.08 * (noise(d * 0.11, t * 4, 1) - 0.5)
    colour = ramp(np.clip(t + wave, 0, 1), [0.0, 0.12, 0.28, 0.42, 0.56, 0.70, 0.84, 1.0],
                  [(74, 62, 42), (82, 67, 45), (96, 74, 50), (106, 76, 54), (114, 81, 62), (130, 97, 76), (166, 137, 114), (190, 168, 146)])
    # towards the tail the brown reaches further down
    colour = mix(colour, (106, 76, 57), 0.62 * step(44, 74, d) * step(0.50, 0.75, t))
    # Golden olive clouds behind the head and on the shoulder.
    gold = step(0.44, 0.74, noise(d * 0.19, t * 7, 11)) * window(t, 0.12, 0.50, 0.08) * np.interp(d, [18, 24, 50, 80], [0.6, 1.0, 0.6, 0.2])
    colour = mix(colour, (150, 118, 58), 0.40 * gold)
    colour *= (1 + mottling(d, y - x))[..., None]
    fleck = freckles(d, arc) * step(0.05, 0.16, t) * step(0.80, 0.62, t) * step(21, 27, d) * step(86, 80, d)
    colour = mix(colour, (164, 134, 98), 0.24 * np.clip(fleck, 0, 1))
    colour = mix(colour, (56, 43, 32), 0.30 * np.clip(-fleck, 0, 1))

    # A pale band runs over the nape and down behind the gill cover.
    nape = window(d - 0.10 * (y - 11), 20.4, 22.0, 1.1) * step(0.50, 0.34, t)
    colour = mix(colour, (150, 122, 80), 0.42 * nape)

    # The sheen of wet skin: a soft pale band high on the flank.
    colour = mix(colour, (176, 156, 122), 0.13 * step(0.09, 0.0, np.abs(t - 0.24 - 0.03 * (noise(d * 0.06, 5, 5) - 0.5))) * (0.4 + 0.6 * noise(d * 0.09, 3, 6)))
    colour *= np.interp(k, [0.0, 0.5, 1.5, 3.0, 4.0, 5.0, 6.0, 7.0], [0.90, 0.96, 1.0, 1.0, 1.02, 1.05, 1.04, 1.02])[..., None]

    # A dark stripe along the middle of the side, with the lateral line as a fine pale thread in it.
    line = np.interp(d, *LATERAL)
    stripe = step(1.15, 0.35, np.abs(y - line - 0.1)) * window(d, 20, 86, 2.5)
    colour = mix(colour, (48, 40, 34), 0.58 * stripe)
    colour = mix(colour, (162, 146, 122), 0.36 * step(0.22, 0.10, np.abs(y - line)) * window(d, 22, 83, 1.0) * (np.floor(d * 1.4) % 2 == 0))

    # Where fins stand on the body: a golden root at the pectoral fin, a dark one at the dorsal spine.
    colour = mix(colour, (178, 128, 62), 0.50 * step(1.0, 0.3, np.hypot((d - 21.0) / 2.6, (y - 2.6) / 1.5)))
    colour = mix(colour, (58, 46, 32), 0.40 * step(1.0, 0.2, np.hypot((d - 31.0) / 2.4, t / 0.10)))
    colour = mix(colour, tail_root(d, y), step(79.0, 84.5, d))
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.36 * step(0.24, 0.02, behind) * step(1.4, 2.4, k) * step(6.4, 5.4, k))[..., None]

    head = mix(paint_head(x, y, d, k, ring, t), colour, 0.55 * step(GILL_RING - 0.5, GILL_RING, ring) * step(3.2, 1.6, k))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(x, y, d, k, ring, t):
    """Olive brown above, a rosy brown cheek, the throat pale."""
    crown = np.interp(d, [0.0, 0.6, 2.6, 5.2, 11.0, 15.0, 19], [3.8, 4.75, 5.75, 6.9, 9.15, 10.55, 11.6])
    pale = np.interp(d, [0.0, 3.6, 7.0, 11, 15, 19], [2.4, 2.3, 1.7, 1.3, 1.2, 1.2]) + 0.6 * (noise(d * 0.25, y * 0.3, 21) - 0.5)
    share = (y - pale) / (crown - pale)   # 0 where the pale throat begins, 1 on the crown
    head = ramp(share, [-0.25, -0.05, 0.10, 0.26, 0.46, 0.72, 1.0],
                [(200, 174, 152), (186, 150, 124), (150, 111, 86), (126, 90, 65), (112, 82, 54), (90, 73, 47), (76, 63, 42)])
    head *= (1 + 0.10 * (noise(d * 0.3, t * 6, 22) - 0.5) + mottling(d, y - x))[..., None]
    speck = np.clip(2.4 * (noise(d * 1.2, (y - x) * 1.2, 23) - 0.5), -1, 1) * step(0.15, 0.35, share)
    head = mix(head, (148, 118, 72), 0.20 * np.clip(speck, 0, 1))
    head = mix(head, (56, 45, 32), 0.20 * np.clip(-speck, 0, 1))
    head = mix(head, (84, 68, 46), 0.40 * step(3.6, 0.8, d) * step(0.0, 0.3, share))
    # the band over the nape begins on the head
    head = mix(head, (150, 122, 80), 0.30 * step(17.6, 19.4, d) * step(3.4, 1.8, k))

    # Upper lip: a pale edge from the corner of the mouth to the barbel, below it the line of the mouth.
    lip = y - mouth(d)
    head = mix(head, (204, 146, 104), 0.62 * step(0.75, 0.35, lip) * step(1.4, 2.2, d) * step(6.0, 5.0, d) * (k > 2.8))
    head = mix(head, (78, 48, 36), 0.65 * step(0.26, 0.08, lip) * (d < 5.4) * (k > 2.8))
    # a reddish fold runs from the root of the barbel back under the eye
    fold, _ = paintkit.polyline_distance(d, y, [(2.2, 3.9), (4.2, 4.15), (6.6, 4.0), (8.6, 3.5)])
    head = mix(head, (150, 82, 52), 0.42 * step(0.42, 0.10, fold) * (k > 2))
    head = mix(head, (70, 56, 40), 0.50 * step(1.0, 0.4, np.hypot((d - 1.7) / 1.5, (y - 3.75) / 0.9)) * (k > 2))

    # Relief: the cheek muscle catches light, a groove runs behind it, the gill cover has a rosy membrane.
    head = mix(head, (158, 118, 78), 0.32 * step(1.0, 0.1, np.hypot((d - 12.2) / 3.4, (y - 4.3) / 1.9)))
    groove, _ = paintkit.polyline_distance(d, y, [(15.8, 8.0), (16.7, 6.0), (15.8, 4.1), (13.8, 2.4), (11.4, 1.4)])
    head *= (1 - 0.17 * step(0.70, 0.10, groove))[..., None]
    rim = GILL_RING - ring
    side = step(1.8, 2.8, k) * step(6.8, 5.8, k)
    head = mix(head, (186, 118, 92), 0.55 * side * step(0.19, 0.07, rim) * step(8.0, 6.2, y))
    head *= (1 - 0.14 * side * step(0.10, 0.03, np.abs(rim - 0.27)))[..., None]
    # a dark patch where the gill slit ends above
    head = mix(head, (56, 44, 32), 0.45 * step(1.0, 0.35, np.hypot((d - 19.4) / 1.8, (y - 7.4) / 1.6)))

    # The eye sits in a pale ring of thin skin. Nostrils: the front one a short tube at the lip, the rear one a slit before the eye.
    socket = np.hypot(np.hypot(d - EYE["d"], (y - EYE["y"]) * 1.12), (x - 5.25) * 0.7) * U / EYE["radius"]
    head = mix(head, (142, 112, 70), 0.45 * window(socket, 1.15, 1.45, 0.12))
    head = mix(head, (62, 48, 34), 0.45 * step(1.20, 1.05, socket))
    head = mix(head, (34, 26, 20), 0.80 * (np.hypot(d - 2.3, x - 2.4) < 0.32) * (k < 3))
    head = mix(head, (34, 26, 20), 0.80 * (np.hypot((d - 4.9) / 1.3, x - 2.9) < 0.34) * (k < 3))
    return head
def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = (d + LENGTH / 2) / U
    colour = ramp(k, [1.0, 1.4, 2.2, 3.0, 4.0], [(150, 108, 80), (166, 126, 98), (186, 154, 128), (194, 166, 142), (197, 170, 147)])
    colour = mix(colour, (140, 102, 74), 0.6 * step(3.8, 1.8, d) * step(4.4, 2.0, k))
    return colour * (1 + 0.06 * (noise(d * 0.5, k * 3, 6) - 0.5))[..., None]


def paint_eye(attrs):
    """Dark blue-grey iris, a thin paler ring round the large black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.5, 0.9], [(66, 70, 90), (54, 58, 80), (44, 47, 66), (36, 37, 50)])
    colour = np.where((radius < 0.70)[..., None], (80, 84, 104), colour)
    colour = np.where((radius < 0.56)[..., None], (12, 13, 20), colour)
    colour = np.where((radius > 0.92)[..., None], (40, 33, 27), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.12)[..., None], (226, 234, 242), colour)
    return colour, radius <= 1.0


def paint_barbel(attrs):
    """That of the upper jaw brown at its root and pale horn from there on; those of the chin whitish."""
    s, kind = attrs[..., 0], np.rint(attrs[..., 2])
    long = ramp(s, [0.0, 0.08, 0.3, 0.7, 1.0], [(92, 74, 50), (106, 87, 60), (130, 109, 78), (158, 136, 102), (182, 162, 130)])
    chin = ramp(s, [0.0, 0.3, 1.0], [(202, 168, 140), (212, 186, 158), (204, 186, 162)])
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


def membrane(m, colours, seed, rays=(84, 60, 36), strength=0.38, thickness=0.0052, branch=0.5):
    """Skin between the rays, which split in two towards the edge."""
    colour = ramp(m.along, [0.0, 0.2, 0.5, 0.8, 1.0], colours)
    colour *= (1 + 0.12 * (noise(m.position * 9, m.along * 4, seed) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & (m.gap > 0.035)
    return mix(colour, rays, strength * ((m.ray < thickness) | twig) * step(0.0, 0.12, m.along))


def spine(p, q, fin, colour, alpha, tint, half):
    """The bony ray in front."""
    off, along = paintkit.segment_distance(p, q, *fin.rays[0])
    hit = off < half * (1 - 0.45 * along)
    colour = mix(colour, ramp(along, [0.0, 0.6, 1.0], tint), 0.92 * hit)
    return colour, alpha | hit


def hem(colour, m, strength=0.6):
    """The pale edge that every fin has."""
    return mix(colour, (214, 192, 150), strength * step(0.84, 0.95, m.along))


def paint_dorsal(m, p, q, fin):
    """Amber, dusky at its root, with clear stripes of skin between the brown rays."""
    colour = membrane(m, [(100, 74, 44), (128, 94, 52), (152, 118, 66), (164, 132, 80), (172, 144, 96)], 41, strength=0.55, branch=0.6)
    colour = mix(colour, (216, 188, 130), 0.62 * window(m.across, 0.32, 0.68, 0.15) * window(m.along, 0.30, 0.80, 0.12))
    return spine(p, q, fin, hem(colour, m, 0.5), notched(m, 0.05), [(104, 78, 48), (124, 94, 58), (166, 136, 92)], 0.017)


def paint_anal(m, p, q, fin):
    colour = membrane(m, [(142, 98, 62), (158, 112, 62), (178, 130, 66), (196, 154, 88), (212, 184, 138)], 51, strength=0.30)
    return hem(colour, m, 0.4), notched(m, 0.02)


def paint_adipose(m, p, q, fin):
    """Flesh without rays: as the back at its root, amber above, with a pale hem."""
    colour = ramp(m.along, [0.0, 0.22, 0.6, 1.0], [(84, 68, 44), (112, 84, 48), (146, 108, 56), (160, 122, 66)])
    colour *= (1 + 0.13 * (noise(p * 14, q * 14, 61) - 0.5))[..., None]
    colour = mix(colour, (88, 64, 40), 0.26 * step(0.62, 0.80, noise(p * 24, q * 24, 63)))
    away, _ = paintkit.polyline_distance(p, q, fin.rays[:, 1])
    return mix(colour, (206, 178, 124), 0.62 * step(0.026, 0.012, away)), m.inside & (m.along <= 1)


def paint_caudal(m, p, q, fin):
    d, y = p / U, (q - BELLY) / U
    colour = tail_root(d, y)
    twig = (np.abs(m.across - 0.5) * m.gap < 0.0045) & (m.along > 0.6) & (m.gap > 0.03)
    colour = mix(colour, (98, 70, 40), 0.34 * ((m.ray < 0.0055) | twig) * step(0.012, 0.024, m.gap) * step(87.5, 89.5, d))
    # brown along the outer edges of both lobes, a pale hem behind
    colour = mix(colour, (112, 82, 48), 0.40 * step(0.12, 0.03, np.minimum(m.position, 1 - m.position)))
    away, _ = paintkit.polyline_distance(p, q, fin.rays[2:-2, 1])
    colour = mix(colour, (222, 200, 156), 0.58 * step(0.044, 0.016, away) * step(90, 92.5, d))
    return colour, notched(m, 0.02)


def paint_pectoral(m, p, q, fin):
    colour = membrane(m, [(178, 122, 60), (168, 122, 64), (150, 114, 66), (156, 126, 80), (178, 152, 108)], 81, strength=0.34)
    return spine(p, q, fin, hem(colour, m), notched(m, 0.07), [(152, 108, 62), (142, 110, 70), (182, 154, 110)], 0.026)


def paint_pelvic(m, p, q, fin):
    colour = membrane(m, [(176, 122, 72), (182, 134, 74), (178, 138, 80), (186, 152, 100), (204, 178, 134)], 91, strength=0.28)
    return hem(colour, m), notched(m, 0.06)
FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "adipose": paint_adipose, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 92, 78)), ("gills", (112, 58, 48)), ("lip", (150, 108, 82))):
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

LIFT = 0.17     # how far off the ground it swims, in units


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
    idle.rotate("barbel_right", lambda phase: (1.4 + 1.0 * sine(phase, 1, 40) + 0.6 * sine(phase, 2, 200), -1 + 6 * sine(phase, 1, 0) + 2.5 * sine(phase, 3, 70), 0))
    idle.rotate("barbel_left", lambda phase: (1.4 + 1.0 * sine(phase, 1, 230) + 0.6 * sine(phase, 3, 20), 1 + 5.5 * sine(phase, 1, 130) + 3 * sine(phase, 2, 310), 0))
    idle.rotate("chin_barbels", lambda phase: (3 + 3 * sine(phase, 2, 100), 5 * sine(phase, 1, 250), 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * 1.6 * sine(phase, 1, l), s * (0.8 + 0.8 * sine(phase, 1, l + 90))))
    idle.rotate("dorsal_fin_1", lambda phase: (-5.0 * max(0.0, sine(phase, 1, 30)) ** 3, 0, 0))
    idle.rotate("caudal_fin", lambda phase: (0, 2.2 * sine(phase, 1, 120), 0))
    clips["idle"] = idle

    # Cruising close over the ground, one length a second at 2 beats. The wave starts behind the head and grows
    # evenly to the tail.
    swim = animkit.Clip(0.5, 20)
    animkit.yaw_wave(swim, [("body", -3.0, 0), ("rear", 9.5, 55), ("tail", 11.5, 125), ("caudal_fin", 13.0, 190)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (16 + 2.5 * sine(phase, 1, l)), s * (4 + 3 * sine(phase, 1, l + 60))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (4, s * 6, s * (3 + 2 * sine(phase, 1, 60))))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (1.5 * sine(phase, 1, l + 30), s * 6 + 3 * sine(phase, 1, 150), 0))
    swim.rotate("chin_barbels", lambda phase: (6 + 3 * sine(phase, 1, 60), 4 * sine(phase, 1, 160), 0))
    swim.rotate("dorsal_fin_1", lambda phase: (-10, 0, 0))
    swim.rotate("anal_fin", lambda phase: (0, 1.5 * sine(phase, 1, 120), -4 * sine(phase, 1, 150)))
    swim.hold("anal_fin", "scale", (1, 1.4, 1))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 2 * sine(phase, 1, 140), 0))
    swim.track("root", "position", lambda phase: (0, LIFT + 0.015 * sine(phase, 1, 30), 0))
    clips["swim"] = swim

    # Fleeing: the whole fish whips, fins and barbels lie along the body, the dorsal fin is folded.
    dart = animkit.Clip(0.17, 9)
    animkit.yaw_wave(dart, [("body", -5.5, 0), ("rear", 15.0, 50), ("tail", 17.0, 120), ("caudal_fin", 19.0, 185)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 40, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (4, sign * 26, 0))
        dart.rotate(f"barbel_{side}", lambda phase, s=sign: (0, s * 13 + 2 * sine(phase, 1, 150), 0))
    dart.hold("chin_barbels", "rotation", (16, 0, 0))
    dart.hold("dorsal_fin_1", "rotation", (-20, 0, 0))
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
    flop.track("root", "position", lambda phase: (0, -0.01 + 0.05 * max(0.0, curl(phase)) + 0.22 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -19), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    # what lies under the fish is pressed flat against it, what lies above hangs
    flop.hold("pectoral_left", "scale", (0.15, 1, 1))
    flop.hold("pelvic_left", "scale", (0.4, 1, 1))
    flop.hold("barbel_left", "scale", (0.4, 1, 1))
    flop.hold("chin_barbels", "scale", (0.7, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 16 - 12 * max(0.0, curl(phase)), 0))
    flop.rotate("barbel_right", lambda phase: (0, 9 + 4 * curl(phase), 0))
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
