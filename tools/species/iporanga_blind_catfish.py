"""Iporanga blind catfish (Pimelodella kronei): model, texture and animations.

    python tools/species/iporanga_blind_catfish.py            writes the three asset files
    python tools/species/iporanga_blind_catfish.py --layout   writes a texture that shows the layout instead

An adult of 14 cm total length at real size: 16 units to the block, so 2.24 units from the snout to the tips of
the tail. Shapes are given in percent of that length: `d` behind the snout, heights above the lowest point of the
belly, which lies at y = 0.2. Outline and fins are measured on a photograph of a living fish from the side, widths
and the length of the barbels on one from above. It has no eyes: the skin has closed over them. Males and
females look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, write_json
from paintkit import mix, noise, ramp, step

NAME = "iporanga_blind_catfish"
WIDTH, HEIGHT = 512, 256
LENGTH = 2.24
U = LENGTH / 100    # one percent of the length
BELLY = 0.2
DENSITY = 180       # texels per unit: a texel is about a third of a millimetre of fish


def z(d):
    return np.asarray(d, float) * U - LENGTH / 2


def h(y):
    return BELLY + np.asarray(y, float) * U


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. Highest where the spine of the
# dorsal fin stands; the belly is deepest below it, and the long tail tapers evenly into a blade.
OUTLINE = Profile(("top", "bot", "w"), [
    (11, 14.0, 3.6, 6.7),
    (15, 15.1, 2.3, 7.1),
    (20, 16.8, 0.9, 7.0),
    (23, 17.5, 0.4, 6.8),
    (27, 18.0, 0.0, 6.4),
    (30, 17.9, 0.0, 6.0),
    (37, 17.2, 0.5, 5.0),
    (47, 16.6, 2.2, 3.9),
    (60, 15.7, 3.5, 2.9),
    (66, 14.9, 4.7, 2.3),
    (74, 14.1, 5.6, 1.55),
    (82.5, 14.2, 4.7, 0.2),
])
JOINTS = (47, 74, 82.5)             # body | rear | tail | caudal fin
AXIS = 9.4                          # height of the middle of the tail
# Cross-sections of the trunk: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The belly is broad in front, the tail an upright oval.
BODY_SHAPE = [(0.46, 0.055), (0.84, 0.240), (1.00, 0.540), (0.86, 0.820), (0.46, 0.965)]
TAIL_SHAPE = [(0.54, 0.070), (0.90, 0.270), (1.00, 0.520), (0.88, 0.770), (0.50, 0.940)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
LIP = 3         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width and height of every point. Flat and broad, the snout rounded in plan. Ring 0
# is the upper jaw.
HEAD = [
    [(0.7, 0.0, 11.4), (0.9, 1.7, 11.15), (1.6, 3.2, 10.3), (2.2, 3.9, 8.75),
     (1.6, 2.7, 8.6), (0.9, 1.3, 8.55), (0.7, 0.0, 8.55)],
    # corner of the mouth: the last points are the lower jaw
    [(4.8, 0.0, 13.1), (4.8, 2.8, 12.7), (5.0, 5.0, 11.2), (5.2, 5.7, 8.1),
     (5.1, 5.0, 6.2), (4.9, 2.8, 5.4), (4.8, 0.0, 5.2)],
    # the flat crown and the full cheek, then the rear edge of the gill cover, swept forward to the throat
    [(9.6, 0.0, 13.8), (9.6, 3.2, 13.3), (9.6, 6.0, 11.6), (9.5, 6.9, 8.2),
     (9.0, 6.0, 5.4), (8.3, 3.3, 4.4), (8.0, 0.0, 4.3)],
    [(15.0, 0.0, 15.1), (15.2, 3.3, 14.5), (15.8, 6.3, 12.4), (16.0, 7.45, 8.7),
     (14.4, 6.8, 5.1), (12.2, 3.8, 3.4), (11.0, 0.0, 3.5)],
]
STEP = (0.0, 0.0, 0.25, 0.60, 0.55, 0.15, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [2.2, 5.2], [8.75, 8.1])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d) * U, h(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x * U, h(y), z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([np.array(STEP) * U, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.002, 0)], axis=1)
    # the flesh of the tail ends in a rounded edge between the rays, reaching further along the two lobes
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = h(AXIS) + (end[:, 1] - h(AXIS)) * 1.08
    end[:, 2] += np.array((2.4, 2.3, 1.7, 1.2, 1.6, 2.2, 2.4)) * U
    return [
        *head,
        shoulder,
        section([19.6, 19.6, 20.2, 20.6, 19.4, 17.4, 16.6], BODY_SHAPE),
        section([27.0, 27.0, 27.0, 27.0, 26.0, 24.6, 24.0], BODY_SHAPE),
        section([36.5, 36.5, 36.5, 36.5, 36.0, 35.0, 34.5], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(61, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 8, 10, 11

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (346, 2), "mouth": (450, 2), "gills": (460, 2), "jaw": (450, 14), "dorsal": (2, 104), "adipose": (84, 104),
          "anal": (208, 104), "pectoral": (296, 104), "pelvic": (366, 104), "barbel": (2, 172)}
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

    # Dorsal: a slender spine and six soft rays on a short base, a high rounded sail just behind the head.
    dorsal = upright(np.linspace(25.8, 38.6, 7), top, [(33.2, 25.6), (35.4, 26.9), (37.6, 26.2), (39.8, 23.9), (41.6, 21.0), (42.4, 18.4)])
    # Adipose fin: a long low arch without rays, its rear end round and free over the tail.
    adipose = upright(np.linspace(48.5, 73, 13), top, [(49.4, 16.8), (53.0, 18.5), (57.5, 19.7), (63.0, 20.1), (67.0, 19.4), (69.8, 18.3), (72.0, 16.9), (74.0, 15.5), (75.4, 14.7), (75.0, 14.2)])
    anal = upright(np.linspace(57, 70.5, 12), bot, [(60.2, 0.7), (63.0, -1.6), (66.4, -2.7), (69.4, -1.8), (71.8, 0.4), (73.4, 2.7), (74.2, 4.9)])

    # Tail fin: deeply forked. The upper lobe is slender and the longer one, the lower one broader.
    knots = [0.0, 0.10, 0.28, 0.44, 0.60, 0.74, 8 / 9, 0.95, 1.0]
    upper = [88.0, 88.7, 90.7, 92.9, 95.3, 97.7, 100.0, 98.4, 94.0], [0.0, 0.7, 2.1, 3.6, 5.4, 7.3, 9.6, 9.8, 8.7]
    lower = [88.0, 88.8, 91.2, 93.6, 95.8, 97.5, 98.5, 97.0, 93.0], [0.0, 0.8, 2.5, 4.5, 6.8, 9.0, 11.0, 11.1, 9.8]
    caudal = []
    for s in np.linspace(-1, 1, 19):
        reach, height = (np.interp(abs(s), knots, values) for values in (upper if s > 0 else lower))
        caudal.append((((82.4 - 2.4 * abs(s) ** 3) * U, float(h(AXIS + 4.35 * s))), (reach * U, float(h(AXIS + np.sign(s) * height)))))

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    def paired(root, contour, count):
        return [((0.0, q * U), (t[0] * U, t[1] * U)) for q, t in zip(np.linspace(root, -root, count), along_contour(contour, count))]
    pectoral = paired(1.3, [(12.2, 2.5), (13.2, 1.7), (12.6, -0.4), (11.0, -2.6), (8.8, -4.1), (6.4, -4.6), (4.4, -3.8)], 9)
    pelvic = paired(1.1, [(8.8, 2.2), (10.5, 1.7), (10.5, 0.2), (9.4, -1.7), (7.4, -2.9), (5.0, -2.9)], 7)
    pad = 0.4 * U
    return {
        "dorsal": Fin(dorsal, [0, 2, 4, 6], pad=pad, embed=0.035),
        "adipose": Fin(adipose, [0, 3, 7, 10, 12], pad=pad, embed=0.035),
        "anal": Fin(anal, [0, 4, 8, 11], pad=pad, embed=0.035),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12, 15, 18], pad=0.18 * U, embed=0.045),
        "pectoral": Fin(pectoral, [0, 2, 5, 8], pad=pad, embed=0.04),
        "pelvic": Fin(pelvic, [0, 3, 6], pad=pad, embed=0.035),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. Both are held out like wings,
# the leading edge a little higher.
PECTORAL_ORIGIN = np.array([6.3 * U, h(4.9), z(16.2)])
PECTORAL_ALONG = unit([0.76, -0.17, 0.60])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.50, 0.50, -0.70]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.3 * U, h(1.5), z(38.5)])
PELVIC_ALONG = unit([0.56, -0.30, 0.77])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, 0.55, -0.55]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. Its tip lies behind that of the snout,
# its rear end inside the throat.
JAW = [(1.0, 3.45, 8.72, 7.5), (4.9, 5.85, 8.0, 5.0), (6.8, 5.3, 7.4, 5.4)]

# Barbels of the right side, as points (d, x, height) from root to tip, and their width there in units. There are three
# pairs: the long one from the upper lip, which reaches behind the root of the pelvic fins when laid back, and two under
# the chin. None stands at the nostrils. They are wider than the real ones, or they would vanish.
BARBELS = {
    "maxillary": ([(2.9, 3.2, 10.0), (9.0, 9.0, 10.9), (18.0, 14.6, 10.2), (28.0, 18.6, 7.6), (38.0, 20.5, 3.6)], (0.031, 0.028, 0.024, 0.019, 0.010)),
    "chin_outer": ([(4.2, 3.9, 6.6), (4.9, 6.0, 2.4), (8.6, 8.0, -2.4)], (0.025, 0.021, 0.011)),
    "chin_inner": ([(3.4, 1.7, 6.7), (4.5, 2.2, 3.0), (7.4, 2.7, -0.4)], (0.023, 0.019, 0.010)),
}
BARBEL_ROW = {name: 9 * i for i, name in enumerate(BARBELS)}  # height of each one's strip on the texture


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
    body = model.bone("body", "root", (0, float(h(AXIS)), float(z(27))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(h(7.6)), float(z(5.8))))
    model.bone("dorsal_fin_1", "body", (0, float(h(top(25.8))), float(z(25.8))))
    model.bone("dorsal_fin_2", "rear", (0, float(h(top(48.5))), float(z(48.5))))
    model.bone("anal_fin", "rear", (0, float(h(bot(57))), float(z(57))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)
    d, x, y = BARBELS["maxillary"][0][0]
    model.bone("barbel_left", "body", (-x * U, float(h(y)), float(z(d))))
    model.bone("barbel_right", "body", (x * U, float(h(y)), float(z(d))))
    model.bone("chin_barbels", "jaw", (0, float(h(6.7)), float(z(3.8))))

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
        if i < MOUTH_RING and k >= LIP:  # the palate, above the lower jaw
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:             # the edge of the gill cover
            if 1 <= k <= 4:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: it bulges, with its foremost point halfway up.
    tip = {j: (loft.rings[0][j], loft.flat[0][min(j, LIP)], j, loft.girth[0][j]) for j in range(POINTS)}
    for name, j, (d, x, y) in (("n0", 0, (0.0, 0.0, 9.9)), ("n1", 1, (0.35, 1.9, 9.8))):
        tip[name] = np.array([x * U, float(h(y)), float(z(d))]), (loft.flat[0][j] + loft.flat[0][LIP]) / 2, (j + LIP) / 2, (loft.girth[0][j] + loft.girth[0][LIP]) / 2
    for side in (1, -1):
        for corners in ((0, 1, "n1", "n0"), (1, 2, 3, "n1"), ("n0", "n1", 5, 6), ("n1", 3, 4, 5)):
            body.add([tip[j][0] * (side, 1, 1) for j in corners], [tip[j][1] + corner + (1.5, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j][0], tip[j][2], 0, tip[j][3]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends, so it
    # reaches further forward the wider the body is.
    for index, mesh, slope in ((FIRST_REAR, rear, 0.10), (FIRST_TAIL, tail, 0.12), (FIRST_CAUDAL, caudal, 0.12)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        wide = ring[:, 0].max()
        reach = 0.012 + 0.37 * wide
        sleeve = Loft([(ring - centre) * (1 - slope * reach / wide, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a shallow trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 1.0 if d < 3 else 0.0
        return np.array([(0, h(lip + 0.15), z(d)), (w * U, h(lip - 0.02), z(d + sweep)), (0.90 * w * U, h(chin + 0.40 * depth), z(d + sweep)),
                         (0.52 * w * U, h(chin + 0.07 * depth), z(d + 0.4 * sweep)), (0, h(chin), z(d))], float)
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

    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.3, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=(), keep=("caudal",), without=("jaw",), tolerance=0.013)
    # From afar one strip is enough for a barbel, a little wider; the inner ones of the chin vanish.
    model.far["chin_barbels"] = Mesh()
    for name, side in (("right", 1), ("left", -1)):
        far = model.far[f"barbel_{name}"] = Mesh()
        add_barbel(far, "maxillary", side, stations=(0, 2, 4), wide=1.35, mirrored=True)
        add_barbel(model.far["chin_barbels"], "chin_outer", side, stations=(0, 2), wide=1.4, mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it; d and heights are
# turned into percent of the length again. Without pigment the skin shows what lies under it: blood at the gills,
# the liver and gut through the belly, the segments of the muscles along the tail.

LATERAL = ([19, 22, 28, 35, 50, 84], [11.6, 11.3, 10.4, 9.7, 9.6, 9.4])
RAY = 0.0034        # half the width of a painted fin ray, in units
FIN_ROOT = (232, 216, 208)


def window(x, low, high, soft):
    """1 between low and high, fading out over `soft` around both."""
    return step(low - soft, low + soft, x) * step(high + soft, high - soft, x)


def clouds(d, y):
    """Soft unevenness of the naked skin, hardly darker than its surroundings."""
    return 0.045 * (noise(d * 0.32, y * 0.42, 4) - 0.5) + 0.03 * (noise(d * 1.1, y * 1.2, 9) - 0.5)


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    x, y, d = x / U, (y - BELLY) / U, (d + LENGTH / 2) / U

    # Ground: cream with a rosy flank, a little greyer on the back.
    wave = 0.05 * (noise(d * 0.09, t * 3, 1) - 0.5)
    colour = ramp(np.clip(t + wave, 0, 1), [0.0, 0.10, 0.26, 0.45, 0.62, 0.80, 1.0],
                  [(203, 187, 174), (214, 197, 181), (233, 213, 193), (241, 212, 196), (243, 208, 188), (245, 214, 192), (246, 224, 206)])

    # The gut and the fat of the belly show through, warm and without an edge.
    gut = np.hypot((d - 41) / 17, (y - 5.0) / 5.2) + 0.25 * (noise(d * 0.2, y * 0.25, 12) - 0.5)
    colour = mix(colour, (238, 180, 138), 0.52 * step(1.05, 0.25, gut))
    # a creamy yellow shoulder over the pectoral fin
    shoulder = np.hypot((d - 19.5) / 6.5, (y - 11.6) / 3.0)
    colour = mix(colour, (250, 233, 184), 0.60 * step(1.0, 0.2, shoulder))

    # Muscles: narrow segments, each folded so that it points forward at the lateral line.
    line = np.interp(d, *LATERAL)
    fold = (d - 0.95 * np.maximum(y - line, 0) - 0.35 * np.maximum(line - y, 0)) / 2.0
    seam = step(0.30, 0.05, np.abs(fold - np.rint(fold)))
    colour *= (1 - 0.050 * seam * window(d, 38, 79, 7) * window(t, 0.20, 0.70, 0.08))[..., None]

    # The lateral line is a fine pale thread in a rosy band.
    colour = mix(colour, (228, 180, 180), 0.42 * step(2.3, 0.4, np.abs(y - line + 0.8)) * window(d, 25, 81, 4))
    colour = mix(colour, (253, 240, 230), 0.72 * step(0.36, 0.14, np.abs(y - line)) * window(d, 21, 81.5, 1.5))

    colour *= (1 + clouds(d, y))[..., None]
    colour *= np.interp(k, [0.0, 0.5, 1.5, 3.0, 4.0, 5.0, 6.0], [0.95, 0.98, 1.0, 1.0, 1.01, 1.02, 1.0])[..., None]

    # Roots of the fins: blood at the pectoral fin, a pale foot under the others.
    colour = mix(colour, (232, 168, 160), 0.55 * step(1.0, 0.25, np.hypot((d - 16.4) / 2.6, (y - 5.4) / 2.2)))
    colour = mix(colour, (240, 226, 212), 0.55 * step(0.10, 0.02, t) * np.maximum(window(d, 26, 39, 1.0), window(d, 50, 73, 1.5)))
    colour = mix(colour, (240, 222, 212), 0.45 * step(0.10, 0.0, 1 - t) * window(d, 57, 71, 1.5))
    # The flesh of the tail ends in a rosy arch, then the skin of the fin begins.
    arch = d + 0.055 * (y - AXIS) ** 2
    colour = mix(colour, (231, 184, 178), 0.45 * window(arch, 80.2, 82.4, 0.9))
    colour = mix(colour, FIN_ROOT, step(81.8, 84.6, arch))

    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (206, 146, 140), 0.55 * step(0.16, 0.01, behind) * step(1.2, 2.2, k) * step(5.4, 4.6, k))
    head = mix(paint_head(x, y, d, k, ring, t, colour), colour, step(GILL_RING - 0.55, GILL_RING, ring) * step(2.4, 1.2, k))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(x, y, d, k, ring, t, ground):
    """Cream to yellowish above, where the skull shines through; a lilac cheek, rosy gills, a pale throat."""
    crown = np.interp(d, [0.0, 0.7, 4.8, 9.6, 15.0], [10.0, 11.4, 13.1, 13.8, 15.1])
    throat = np.interp(d, [0.0, 2.0, 5.0, 10.0, 15.0], [8.6, 8.4, 5.4, 4.2, 3.4])
    share = (y - throat) / (crown - throat)
    head = ramp(share + 0.06 * (noise(d * 0.3, t * 5, 22) - 0.5), [0.0, 0.20, 0.42, 0.62, 0.82, 1.0],
                [(246, 222, 200), (243, 212, 190), (236, 206, 198), (240, 213, 186), (230, 209, 178), (212, 194, 172)])
    # the brain case, yellowish between two greyer furrows, and the blood behind it
    head = mix(head, (240, 216, 158), 0.42 * step(1.0, 0.2, np.hypot((d - 7.5) / 5.5, x / 3.0)) * (k < 2.2))
    head = mix(head, (220, 146, 126), 0.55 * step(1.0, 0.25, np.hypot((d - 13.6) / 1.9, x / 2.0)) * (k < 2.2))
    head *= (1 + clouds(d, y))[..., None]

    # The gill cover: blood shines through its rear half; its edge is a pale membrane.
    side = step(1.3, 2.2, k) * step(5.4, 4.6, k)
    head = mix(head, (229, 158, 160), 0.62 * side * step(1.0, 0.25, np.hypot((d - 13.6) / 3.0, (y - 7.6) / 3.6)))
    rim = GILL_RING - ring
    head = mix(head, (212, 144, 146), 0.42 * side * window(rim, 0.13, 0.24, 0.05))
    head = mix(head, (250, 226, 214), 0.75 * side * step(0.13, 0.06, rim))
    # the bulge of the cheek muscle
    head = mix(head, (246, 224, 212), 0.45 * step(1.0, 0.2, np.hypot((d - 9.2) / 2.6, (y - 7.4) / 2.0)))

    # Where an eye would be the skin sinks in a little, with a grain of fat under it.
    pit = np.hypot((d - 7.6) / 1.35, (y - 11.4) / 0.95)
    head = mix(head, (206, 178, 156), 0.50 * step(1.15, 0.55, pit))
    head = mix(head, (240, 208, 142), 0.50 * step(0.62, 0.25, pit))

    # The furrow in which the barbel can lie, the lip, the line of the mouth.
    furrow, _ = paintkit.polyline_distance(d, y, [(2.8, 10.0), (5.0, 9.8), (8.2, 9.7)])
    head = mix(head, (208, 178, 168), 0.50 * step(0.50, 0.12, furrow) * (k > 1.9))
    lip = y - mouth(d)
    head = mix(head, (250, 222, 206), 0.60 * step(1.1, 0.5, lip) * (d < 5.4) * (k > 2.2))
    head = mix(head, (196, 140, 128), 0.70 * step(0.34, 0.10, lip) * step(-0.8, -0.4, lip) * (d < 5.4) * (k > 2.2))
    # Nostrils: the front one at the lip, the rear one far behind it.
    for at_d, at_x, size in ((1.9, 1.8, 0.50), (4.9, 2.3, 0.58)):
        head = mix(head, (164, 126, 112), 0.80 * step(size, 0.45 * size, np.hypot(d - at_d, x - at_x)) * (k < 2))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = (d + LENGTH / 2) / U
    colour = ramp(k, [1.0, 1.35, 1.9, 2.6, 4.0], [(236, 196, 178), (247, 218, 202), (243, 212, 190), (246, 220, 198), (247, 225, 206)])
    return colour * (1 + 0.05 * (noise(d * 0.6, k * 3, 6) - 0.5))[..., None]


def paint_barbel(attrs):
    """White threads, rosy at the root."""
    return ramp(attrs[..., 0], [0.0, 0.10, 0.4, 1.0], [(240, 212, 198), (242, 228, 220), (238, 234, 230), (222, 220, 220)])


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


def membrane(m, seed, root=FIN_ROOT, strength=0.62, branch=0.45):
    """Clear skin, which can only be painted as a bluish grey, between whitish rays that split towards the edge."""
    colour = ramp(m.along, [0.0, 0.14, 0.5, 1.0], [root, (224, 219, 218), (214, 216, 220), (206, 211, 219)])
    colour *= (1 + 0.07 * (noise(m.position * 9, m.along * 4, seed) - 0.5))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < RAY) & (m.along > branch) & (m.gap > 0.026)
    return mix(colour, (240, 238, 238), strength * ((m.ray < RAY) | twig) * step(0.0, 0.12, m.along))


def spine(p, q, fin, colour, alpha, half):
    """The slender bony ray in front."""
    off, along = paintkit.segment_distance(p, q, *fin.rays[0])
    hit = off < half * (1 - 0.45 * along)
    return mix(colour, (246, 238, 230), 0.90 * hit), alpha | hit


def paint_dorsal(m, p, q, fin):
    return spine(p, q, fin, membrane(m, 41, branch=0.55), notched(m, 0.05), 0.013)


def paint_anal(m, p, q, fin):
    return membrane(m, 51), notched(m, 0.045)


def paint_adipose(m, p, q, fin):
    """Flesh without rays: like the back at its foot, clearer above, with a pale hem."""
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(232, 215, 202), (226, 216, 210), (216, 213, 216), (208, 211, 219)])
    colour *= (1 + 0.06 * (noise(p * 16, q * 16, 61) - 0.5))[..., None]
    return mix(colour, (234, 232, 232), 0.65 * step(0.80, 0.94, m.along)), m.inside & (m.along <= 1)


def paint_caudal(m, p, q, fin):
    colour = membrane(m, 71, strength=0.58, branch=0.5)
    return mix(colour, FIN_ROOT, 0.85 * step(0.62, 0.16, m.along)), notched(m, 0.06)


def paint_pectoral(m, p, q, fin):
    return spine(p, q, fin, membrane(m, 81, root=(240, 208, 198)), notched(m, 0.05), 0.016)


def paint_pelvic(m, p, q, fin):
    return membrane(m, 91), notched(m, 0.05)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "adipose": paint_adipose, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (222, 160, 150)), ("gills", (224, 170, 162))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q, parts[name])
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(p, q, parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    # Hovering low: the pectoral fins stroke slowly, the long barbels sweep the water in front and beside it, each in
    # its own time, for they are what this fish has instead of eyes.
    idle = animkit.Clip(3.0, 45)
    animkit.yaw_wave(idle, [("body", 1.0, 0), ("rear", 2.8, 60), ("tail", 4.0, 115), ("caudal_fin", 5.2, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * sine(phase, 2, l + 80), s * (-3 + 9 * sine(phase, 2, l)), s * (2 + 11 * sine(phase, 2, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * 5 * sine(phase, 1, l + 60)))
    idle.rotate("barbel_right", lambda phase: (6 * sine(phase, 1, 40) + 3 * sine(phase, 2, 200), -16 + 15 * sine(phase, 1, 0) + 4 * sine(phase, 3, 70), 0))
    idle.rotate("barbel_left", lambda phase: (6 * sine(phase, 1, 230) + 3 * sine(phase, 3, 20), 13 + 14 * sine(phase, 1, 130) + 5 * sine(phase, 2, 310), 0))
    idle.rotate("chin_barbels", lambda phase: (-4 + 10 * sine(phase, 2, 100), 4 * sine(phase, 1, 250), 6 * sine(phase, 1, 20)))
    idle.rotate("jaw", lambda phase: (2.5 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 1.5 * sine(phase, 1, 100), -3 * sine(phase, 1, 160)))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 1.0 * sine(phase, 1, 130), 0))
    idle.track("root", "position", lambda phase: (0, 0.015 * sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: 2 beats a second. The whole slender body undulates, the wave growing evenly to the tail; the
    # barbels are held out in front of the shoulders, not laid back.
    swim = animkit.Clip(0.5, 18)
    animkit.yaw_wave(swim, [("body", -4.2, 0), ("rear", 12.0, 50), ("tail", 14.0, 120), ("caudal_fin", 14.0, 185)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (13 + 2.5 * sine(phase, 1, l)), s * (3 + 3 * sine(phase, 1, l + 60))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (5, 0, s * (3 + 2 * sine(phase, 1, 60))))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (3 + 3 * sine(phase, 1, l + 30), s * 4 + 5 * sine(phase, 1, 150), 0))
    swim.rotate("chin_barbels", lambda phase: (18 + 4 * sine(phase, 1, 60), 5 * sine(phase, 1, 160), 0))
    swim.rotate("dorsal_fin_1", lambda phase: (-6, 0, 0))
    swim.rotate("anal_fin", lambda phase: (0, 1.5 * sine(phase, 1, 120), -4 * sine(phase, 1, 150)))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 1.5 * sine(phase, 1, 140), 0))
    clips["swim"] = swim

    # Fleeing: the whole fish whips, the barbels lie along the body, the dorsal fin is folded.
    dart = animkit.Clip(0.17, 9)
    animkit.yaw_wave(dart, [("body", -6.5, 0), ("rear", 17.0, 50), ("tail", 18.0, 120), ("caudal_fin", 19.0, 185)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 36, sign * -6))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 22, 0))
        dart.rotate(f"barbel_{side}", lambda phase, s=sign: (3, s * 17 + 2 * sine(phase, 1, 150), 0))
    dart.hold("chin_barbels", "rotation", (44, 0, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.38, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a pause with a
    # twitch, gasping all the while.
    flop = animkit.Clip(1.3, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.24 + 0.05 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 10), ("rear", -20), ("tail", -19), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (20 + 10 * max(0.0, curl(phase))), 0))
    # the barbels are limp: the lower one is pressed on the head, the upper one falls across it
    flop.rotate("barbel_left", lambda phase: (0, -17 + 3 * curl(phase), 0))
    flop.rotate("barbel_right", lambda phase: (0, 17 + 5 * curl(phase), 0))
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
        print("skin", high - low)
        check_layout(fish)
