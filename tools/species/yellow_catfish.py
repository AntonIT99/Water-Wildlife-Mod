"""Yellow catfish (Tachysurus fulvidraco): model, texture and animations.

    python tools/species/yellow_catfish.py            writes the three asset files
    python tools/species/yellow_catfish.py --layout   writes a texture that shows the layout instead

An adult of 22 cm total length at real size: 16 units to the block, so 3.52 units from the snout to the tips of
the tail. Shapes are given in percent of that length: `d` behind the snout, heights above the lowest point of the
belly, which lies at y = 0.2. Outline and fins are measured on photographs of fish lying on their side, widths on
photographs from above. The blotches follow a strongly marked fish; males and females look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "yellow_catfish"
WIDTH, HEIGHT = 512, 256
LENGTH = 3.52
U = LENGTH / 100    # one percent of the length
BELLY = 0.2
DENSITY = 118       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 200


def z(d):
    return np.asarray(d, float) * U - LENGTH / 2


def h(y):
    return BELLY + np.asarray(y, float) * U


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. Highest where the spine of the
# dorsal fin stands, then ever narrower: the tail is a blade.
OUTLINE = Profile(("top", "bot", "w"), [
    (15, 17.4, 1.9, 8.5),
    (21, 19.0, 1.0, 8.7),
    (25, 20.0, 0.4, 8.7),
    (30, 20.6, 0.0, 8.4),
    (37, 20.3, 0.0, 7.6),
    (46, 19.4, 0.6, 6.2),
    (56, 18.0, 2.6, 4.6),
    (66, 16.2, 5.0, 3.2),
    (75, 14.9, 6.5, 2.1),
    (83, 14.7, 7.0, 0.5),
])
JOINTS = (46, 75, 83)               # body | rear | tail | caudal fin
AXIS = 10.75                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. The belly is broad in front, the tail an upright oval.
BODY_SHAPE = [(0.32, 0.030), (0.64, 0.135), (0.88, 0.310), (1.00, 0.580), (0.90, 0.800), (0.54, 0.955)]
TAIL_SHAPE = [(0.42, 0.040), (0.74, 0.150), (0.93, 0.320), (1.00, 0.550), (0.92, 0.740), (0.58, 0.915)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 4         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width and height of every point. Broad and flat, the snout rounded in plan, the
# crown a straight slope up to the dorsal fin. The eye lies between points 3 and 4. Rings 0 and 1 are the upper jaw.
HEAD = [
    [(0.7, 0.0, 12.4), (0.85, 1.6, 12.25), (1.4, 3.0, 11.75), (2.1, 4.0, 10.9), (2.5, 4.3, 9.1),
     (1.6, 2.9, 9.0), (0.9, 1.4, 8.95), (0.7, 0.0, 8.95)],
    [(3.4, 0.0, 13.9), (3.45, 2.0, 13.7), (3.7, 3.8, 13.05), (4.2, 5.1, 12.0), (4.6, 5.8, 8.6),
     (4.6, 3.8, 8.55), (4.6, 1.9, 8.55), (4.6, 0.0, 8.55)],
    # corner of the mouth, just in front of the eye: the last points are the lower jaw
    [(7.0, 0.0, 15.2), (7.0, 2.3, 15.0), (7.0, 4.5, 14.3), (7.0, 5.9, 13.2), (7.0, 6.8, 8.0),
     (7.0, 6.1, 6.6), (7.0, 3.7, 5.7), (7.0, 0.0, 5.5)],
    [(11.8, 0.0, 16.6), (11.8, 2.5, 16.35), (11.8, 5.0, 15.5), (11.8, 6.7, 14.1), (11.8, 7.9, 8.6),
     (11.4, 7.2, 5.7), (10.6, 4.4, 4.2), (10.0, 0.0, 3.9)],
    # the bulge of the cheek muscle, then the rear edge of the gill cover, swept forward to the throat
    [(16.4, 0.0, 17.8), (16.5, 2.6, 17.5), (16.7, 5.3, 16.5), (17.0, 7.3, 14.6), (16.6, 8.6, 9.0),
     (15.4, 7.9, 5.1), (13.6, 4.8, 3.0), (12.6, 0.0, 2.7)],
    [(20.8, 0.0, 19.0), (21.0, 2.7, 18.6), (21.6, 5.5, 17.3), (22.5, 7.7, 14.6), (22.4, 9.0, 9.2),
     (20.2, 8.3, 4.7), (17.2, 5.0, 2.0), (15.6, 0.0, 1.8)],
]
STEP = (0.0, 0.0, 0.12, 0.45, 0.70, 0.55, 0.15, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw."""
    return np.interp(d, [2.5, 4.6, 7.0], [9.1, 8.6, 8.0])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d) * U, h(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x * U, h(y), z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([np.array(STEP) * U, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.003, 0)], axis=1)
    # the flesh of the tail thins out to nothing between the rays, reaching further along the two lobes
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = h(AXIS) + (end[:, 1] - h(AXIS)) * 1.14
    end[:, 2] += np.array((2.6, 2.5, 2.1, 1.5, 1.2, 1.6, 2.2, 2.6)) * U
    return [
        *head,
        shoulder,
        section([28.5, 28.5, 28.8, 29.4, 29.4, 28.0, 25.5, 24.5], BODY_SHAPE),
        section(37, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(56, BODY_SHAPE),
        section(66, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 9, 12, 13
EYE = dict(d=9.1, y=12.0, radius=0.063)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIDES = 6
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal": (372, 2), "caudal": (372, 104), "pelvic": (446, 2), "adipose": (446, 56), "anal": (2, 150), "pectoral": (112, 150),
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

    # Dorsal: a strong spine and seven soft rays on a short base, tall and narrow like a flag.
    dorsal = upright(np.linspace(29.5, 37.6, 8), top, [(34.6, 35.4), (36.2, 36.6), (38.0, 36.0), (39.9, 33.0), (41.0, 29.6), (41.3, 26.4), (40.6, 23.6)])
    # Adipose fin: a low lobe without rays, its rear free over the back.
    adipose = upright(np.linspace(60, 69, 9), top, [(61.5, 18.2), (64.5, 19.2), (68.0, 19.6), (70.9, 19.1), (72.4, 17.7), (72.2, 16.4), (70.8, 15.9)])
    anal = upright(np.linspace(56, 74, 21), bot, [(57.8, 0.6), (60.4, -1.4), (64.4, -2.3), (68.6, -1.7), (72.4, 0.0), (75.4, 2.2), (77.0, 4.2), (77.0, 5.7)])

    # Tail fin: deeply forked, the lobes pointed.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    knots = [0.0, 0.10, 0.28, 0.44, 0.60, 0.74, 0.86, 0.95, 1.0]
    reach = np.interp(share, knots, [89.4, 90.3, 92.8, 95.4, 97.8, 99.6, 100.75, 99.0, 96.0])
    height = np.interp(share, knots, [0.0, 0.6, 1.9, 3.5, 5.4, 7.3, 9.3, 10.3, 9.8])
    caudal = [(((83.0 - 2.6 * abs(s) ** 3) * U, float(h(AXIS + 3.95 * s))), (r * U, float(h(AXIS + np.sign(s) * a)))) for s, r, a in zip(spread, reach, height)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    def paired(root, contour, count):
        return [((0.0, q * U), (t[0] * U, t[1] * U)) for q, t in zip(np.linspace(root, -root, count), along_contour(contour, count))]
    pectoral = paired(1.5, [(14.6, 3.3), (15.6, 2.4), (15.0, 0.0), (13.2, -2.8), (10.6, -4.8), (7.8, -5.5), (5.2, -4.7)], 9)
    pelvic = paired(1.2, [(8.2, 2.4), (10.2, 2.0), (10.8, 0.4), (10.2, -1.6), (8.2, -3.2), (5.8, -3.4)], 7)
    pad = 0.4 * U
    return {
        # from the last ray to the first: where the short front rays overlap the next ones, the longer ray counts
        "dorsal": Fin(dorsal, [0, 2, 4, 7], pad=pad, embed=0.05),
        "adipose": Fin(adipose, [0, 4, 8], pad=pad, embed=0.05),
        "anal": Fin(anal, [0, 5, 10, 15, 20], pad=pad, embed=0.05),
        "caudal": Fin(caudal, [0, 3, 7, 10, 13, 17, 20], pad=0.2 * U, embed=0.07),
        "pectoral": Fin(pectoral, [0, 2, 5, 8], pad=pad, embed=0.06),
        "pelvic": Fin(pelvic, [0, 3, 6], pad=pad, embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. Both are held out like wings,
# the leading edge a little higher.
PECTORAL_ORIGIN = np.array([7.5 * U, h(4.2), z(23.4)])
PECTORAL_ALONG = unit([0.66, -0.16, 0.74])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.58, 0.60, -0.60]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.7 * U, h(1.5), z(43.0)])
PELVIC_ALONG = unit([0.46, -0.24, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.65, 0.60, -0.50]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. Its tip lies behind that of the snout.
JAW = [(1.7, 3.2, 9.0, 7.9), (4.6, 5.75, 8.6, 6.3), (8.0, 7.4, 7.8, 4.85)]

# Barbels of the right side, as points (d, x, height) from root to tip, and their width there in units: the long one at the
# corner of the mouth reaches behind the head, two hang under the chin, one stands at the rear nostril. They are
# wider than the real ones, or they would vanish.
BARBELS = {
    "maxillary": ([(5.4, 5.7, 9.6), (11.5, 9.4, 9.4), (20.0, 12.2, 6.6), (28.5, 13.4, 2.6)], (0.052, 0.042, 0.032, 0.016)),
    "chin_outer": ([(5.4, 4.4, 6.6), (6.8, 5.2, 2.6), (9.8, 5.8, -0.8)], (0.036, 0.030, 0.016)),
    "chin_inner": ([(4.4, 1.9, 7.0), (5.4, 2.2, 3.8), (7.6, 2.5, 1.2)], (0.032, 0.026, 0.015)),
    "nasal": ([(4.5, 2.7, 13.6), (5.9, 3.7, 15.9), (8.8, 4.8, 17.3)], (0.030, 0.025, 0.013)),
}
CROSSED = ("maxillary",)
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
    body = model.bone("body", "root", (0, float(h(AXIS)), float(z(30))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(h(7.8)), float(z(7.4))))
    model.bone("dorsal_fin_1", "body", (0, float(h(top(29.5))), float(z(29.5))))
    model.bone("dorsal_fin_2", "rear", (0, float(h(top(60))), float(z(60))))
    model.bone("anal_fin", "rear", (0, float(h(bot(56))), float(z(56))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)
    d, x, y = BARBELS["maxillary"][0][0]
    model.bone("barbel_left", "body", (-x * U, float(h(y)), float(z(d))))
    model.bone("barbel_right", "body", (x * U, float(h(y)), float(z(d))))
    model.bone("chin_barbels", "jaw", (0, float(h(6.8)), float(z(5.0))))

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
    for name, j, (d, x, y) in (("n0", 0, (0.0, 0.0, 10.6)), ("n1", 1, (0.2, 1.6, 10.55)), ("n2", 2, (0.9, 3.1, 10.4))):
        tip[name] = np.array([x * U, float(h(y)), float(z(d))]), (loft.flat[0][j] + loft.flat[0][LIP]) / 2, (j + LIP) / 2, (loft.girth[0][j] + loft.girth[0][LIP]) / 2
    for side in (1, -1):
        for corners in ((0, 1, "n1", "n0"), (1, 2, "n2", "n1"), (2, 3, 4, "n2"), ("n0", "n1", 6, 7), ("n1", "n2", 5, 6), ("n2", 4, 5)):
            body.add([tip[j][0] * (side, 1, 1) for j in corners], [tip[j][1] + corner + (1.5, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j][0], tip[j][2], 0, tip[j][3]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends, so it
    # reaches further forward the wider the body is.
    for index, mesh, slope in ((FIRST_REAR, rear, 0.22), (FIRST_TAIL, tail, 0.21), (FIRST_CAUDAL, caudal, 0.20)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        wide = ring[:, 0].max()
        reach = 0.015 + 0.37 * wide
        sleeve = Loft([(ring - centre) * (1 - slope * reach / wide, 0.95, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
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
        add_barbel(body, "nasal", side)

    # Eyes: a low dome on the side of the head, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 3), (3, 3), (3, 4), (2, 4))])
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
    # From afar one strip is enough for a barbel, a little wider; the small ones at the nose vanish.
    model.far["chin_barbels"] = Mesh()
    for name, side in (("right", 1), ("left", -1)):
        far = model.far[f"barbel_{name}"] = Mesh()
        add_barbel(far, "maxillary", side, stations=(0, 1, 3), wide=1.4, mirrored=True)
        add_barbel(model.far["chin_barbels"], "chin_outer", side, stations=(0, 2), wide=1.4, mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it; d and heights are
# turned into percent of the length again.

GOLD = (232, 189, 44)
LATERAL = ([23, 30, 40, 50, 60, 70, 84], [13.4, 12.9, 12.3, 11.8, 11.3, 10.9, 10.75])


def window(x, low, high, soft):
    """1 between low and high, fading out over `soft` around both."""
    return step(low - soft, low + soft, x) * step(high + soft, high - soft, x)


def blotches(d, t):
    """How dark the skin is, 0..1, by the length and by the share of the girth from the back. Three saddles, under the
    dorsal fin, over the anal fin and at the root of the tail, each cut lengthwise into a band on the back, a
    broad one on the flank and a thin one above the belly. Yellow bars stand between them and on the nape."""
    d = d + 3.4 * (noise(d * 0.16, t * 6, 31) - 0.5) + 1.3 * (noise(d * 0.6, t * 16, 32) - 0.5)
    t = t + 0.060 * (noise(d * 0.17, t * 3, 33) - 0.5) + 0.028 * (noise(d * 0.65, t * 12, 34) - 0.5)
    back = step(0.185, 0.115, t) * np.interp(d, [20.5, 22, 24, 26, 45, 48, 50, 53, 66, 69, 72, 80], [0.15, 0.25, 0.35, 1, 1, 0.62, 0.62, 1, 1, 0.6, 0.6, 0.9])
    broad = window(t, 0.245, np.interp(d, [24, 32, 44, 52, 70, 80], [0.50, 0.49, 0.44, 0.48, 0.50, 0.62]), 0.030) * np.maximum.reduce(
        [window(d, 24.0, 44.5, 0.9), 0.96 * window(d, 51.5, 66.5, 0.9), 0.88 * window(d, 70.5, 84, 1.0)])
    thin = window(t, 0.560, np.interp(d, [26, 36, 52, 66], [0.68, 0.66, 0.66, 0.70]), 0.028) * np.maximum(0.80 * window(d, 27.5, 43.5, 1.6), 0.80 * window(d, 53, 67, 1.4))
    # the yellow line below the back is broken by a dark bridge
    bridge = window(t, 0.12, 0.30, 0.03) * 0.75 * window(d, 60, 65, 1.2)
    return np.maximum.reduce([back, broad, thin, bridge])


def tail_marks(d, y):
    """Colour of the end of the tail and of its fin: gold, with a dark stripe running out along each lobe. Skin and fin
    share it, so no edge shows."""
    off = np.abs(y - AXIS)
    ground = ramp(d, [78, 84, 90, 100], [(206, 164, 46), (206, 160, 52), (196, 152, 62), (172, 136, 66)])
    course = np.interp(d, [78, 84, 90, 100], [1.6, 2.7, 4.7, 7.9])
    half = np.interp(d, [78, 84, 90, 100], [1.1, 1.3, 1.8, 1.6])
    stripe = step(half + 0.7, half - 0.4, np.abs(off - course) + 0.8 * (noise(d * 0.6, y * 0.6, 36) - 0.5))
    return mix(ground, (54, 48, 32), 0.88 * stripe)


def mottling(d, y):
    """Soft clouds in the naked skin, hardly darker than their surroundings."""
    return 0.09 * (noise(d * 0.32, y * 0.42, 4) - 0.5) + 0.05 * (noise(d * 0.9, y * 1.0, 9) - 0.5)


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    x, y, d = x / U, (y - BELLY) / U, (d + LENGTH / 2) / U

    # Ground: naked, wet skin: olive gold on the back, clear yellow on the flank, paler on the belly.
    wave = 0.05 * (noise(d * 0.07, t * 3, 1) - 0.5)
    colour = ramp(np.clip(t + wave, 0, 1), [0.0, 0.12, 0.28, 0.50, 0.72, 0.86, 1.0],
                  [(148, 122, 44), (166, 136, 44), (208, 167, 46), GOLD, (252, 212, 68), (255, 222, 92), (252, 226, 134)])
    dark = blotches(d, t)
    shade = ramp(t, [0.0, 0.25, 0.45, 0.70], [(48, 45, 28), (52, 49, 29), (57, 54, 30), (74, 67, 32)])
    colour = mix(colour, shade, 0.95 * step(0.12, 0.88, dark) * np.minimum(1, dark * 1.05))
    colour *= (1 + mottling(d, y))[..., None]

    # The sheen of wet skin: a soft pale band high on the flank.
    colour = mix(colour, (214, 206, 158), 0.17 * step(0.10, 0.0, np.abs(t - 0.33 - 0.03 * (noise(d * 0.06, 5, 5) - 0.5))) * (0.4 + 0.6 * noise(d * 0.09, 3, 6)))
    colour *= np.interp(k, [0.0, 0.5, 1.5, 3.0, 4.0, 5.0, 6.0, 7.0], [0.90, 0.96, 1.0, 1.0, 1.02, 1.06, 1.05, 1.02])[..., None]

    # The lateral line is a fine pale thread, clearest where it crosses the blotches.
    line = np.interp(d, *LATERAL)
    colour = mix(colour, (208, 178, 88), 0.34 * step(0.28, 0.10, np.abs(y - line)) * window(d, 24, 81, 1.0))

    # Where fins stand on the body: a darker root behind the spine, a rosy one at the pectoral fin.
    colour = mix(colour, (222, 162, 104), 0.50 * step(1.0, 0.3, np.hypot((d - 23.6) / 2.4, (y - 4.2) / 1.7)))
    colour = mix(colour, (96, 80, 40), 0.35 * step(0.08, 0.0, 1 - t) * window(d, 57, 74, 1.5))
    colour = mix(colour, tail_marks(d, y), step(77.5, 82.5, d))
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.34 * step(0.22, 0.02, behind) * step(1.4, 2.4, k) * step(6.4, 5.4, k))[..., None]

    head = mix(paint_head(x, y, d, k, ring, t), colour, 0.55 * step(GILL_RING - 0.5, GILL_RING, ring) * step(3.2, 1.6, k))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(x, y, d, k, ring, t):
    """Dark olive above, a golden cheek, the lower face and throat pale and a little rosy."""
    crown = np.interp(d, [0.0, 0.7, 3.4, 7.0, 11.8, 16.4, 21], [11.6, 12.4, 13.9, 15.2, 16.6, 17.8, 19.0])
    pale = np.interp(d, [0.0, 4.0, 7.0, 12, 17, 22], [8.4, 8.4, 7.6, 6.6, 6.2, 6.0]) + 1.0 * (noise(d * 0.25, y * 0.3, 21) - 0.5)
    share = (y - pale) / (crown - pale)   # 0 where the pale throat begins, 1 on the crown
    head = ramp(share, [-0.40, -0.10, 0.08, 0.26, 0.48, 0.70, 1.0],
                [(255, 228, 164), (252, 214, 130), (232, 186, 82), (184, 146, 56), (128, 108, 46), (86, 76, 40), (72, 65, 36)])
    head *= (1 + 0.16 * (noise(d * 0.3, t * 5, 22) - 0.5) + mottling(d, y))[..., None]
    # A yellow bar rises behind the eye, as on the nape.
    bar, _ = paintkit.polyline_distance(d, y, [(14.4, 15.4), (13.4, 12.6), (13.8, 9.0)])
    head = mix(head, (206, 166, 58), 0.50 * step(1.6, 0.4, bar))
    # the dark of the shoulder reaches over the gill cover
    head = mix(head, (76, 68, 38), 0.62 * step(1.0, 0.45, np.hypot((d - 19.0) / 3.4, (y - 12.6) / 3.6)))
    head = mix(head, (90, 78, 42), 0.45 * step(4.6, 1.0, d) * step(0.0, 0.3, share))

    # Dark band from the snout to the eye, a pale lip below it, the line of the mouth.
    band, _ = paintkit.polyline_distance(d, y, [(1.5, 10.8), (5.0, 11.0), (8.0, 11.6)])
    head = mix(head, (70, 62, 36), 0.45 * step(1.1, 0.3, band) * (k > 2.2))
    lip = y - mouth(d)
    head = mix(head, (222, 176, 116), 0.62 * step(1.3, 0.6, lip) * (d < 7.4) * (k > 3))
    head = mix(head, (92, 62, 40), 0.70 * step(0.34, 0.10, lip) * (d < 7.2) * (k > 3))

    # Relief: the cheek muscle catches light, a groove runs behind it, the gill cover has a pale membrane.
    head = mix(head, (222, 184, 86), 0.26 * step(1.0, 0.1, np.hypot((d - 14.0) / 4.2, (y - 9.0) / 3.4)))
    groove, _ = paintkit.polyline_distance(d, y, [(18.0, 16.0), (18.6, 12.5), (17.6, 9.0), (15.8, 6.2), (13.4, 4.4)])
    head *= (1 - 0.13 * step(0.75, 0.10, groove))[..., None]
    rim = GILL_RING - ring
    side = step(1.8, 2.8, k) * step(6.8, 5.8, k)
    head = mix(head, (226, 178, 104), 0.60 * side * step(0.17, 0.07, rim) * step(15.0, 12.5, y))
    head *= (1 - 0.14 * side * step(0.10, 0.03, np.abs(rim - 0.25)))[..., None]

    # The eye sits in a dark ring. Nostrils: the front one at the lip, the rear one at the root of its barbel.
    socket = np.hypot((d - EYE["d"]), (y - EYE["y"])) * U / EYE["radius"]
    head = mix(head, (56, 50, 32), 0.60 * step(1.45, 1.10, socket))
    for at_d, at_x, size in ((2.4, 2.3, 0.28), (4.5, 2.7, 0.42)):
        head = mix(head, (34, 28, 22), 0.85 * (np.hypot(d - at_d, x - at_x) < size) * (k < 3))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = (d + LENGTH / 2) / U
    colour = ramp(k, [1.0, 1.4, 2.2, 3.0, 4.0], [(224, 170, 110), (238, 192, 126), (250, 212, 142), (255, 226, 162), (255, 230, 172)])
    colour = mix(colour, (190, 148, 96), 0.55 * step(4.4, 2.2, d) * step(4.4, 2.0, k))
    return colour * (1 + 0.06 * (noise(d * 0.5, k * 3, 6) - 0.5))[..., None]


def paint_eye(attrs):
    """Silver iris with a dusky top, a pale gold ring round the black pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.5, 0.9], [(214, 216, 204), (192, 196, 190), (142, 144, 140), (92, 92, 86)])
    colour = np.where((radius < 0.66)[..., None], (232, 220, 170), colour)
    colour = np.where((radius < 0.54)[..., None], (14, 14, 18), colour)
    colour = np.where((radius > 0.92)[..., None], (44, 40, 32), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.10)[..., None], (246, 250, 250), colour)
    return colour, radius <= 1.0


def paint_barbel(attrs):
    """The long one and that of the nose blackish olive, those of the chin pale at the root and dusky at the tip."""
    s, kind = attrs[..., 0], np.rint(attrs[..., 2])
    long = ramp(s, [0.0, 0.12, 0.35, 1.0], [(128, 98, 52), (82, 68, 40), (60, 52, 34), (46, 41, 30)])
    chin = ramp(s, [0.0, 0.3, 1.0], [(232, 190, 122), (206, 164, 98), (128, 102, 62)])
    return np.where(((kind == 0) | (kind == 3))[..., None], long, chin)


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
    colour = membrane(m, [(142, 118, 50), (136, 116, 56), (106, 94, 54), (76, 68, 42), (58, 52, 36)], 41, strength=0.55, branch=0.6)
    colour = mix(colour, (168, 146, 78), 0.36 * window(m.across, 0.25, 0.75, 0.15) * step(0.9, 0.5, m.along))  # clear skin between the rays
    return spine(p, q, fin, colour, notched(m, 0.045), [(156, 122, 66), (128, 102, 56), (78, 66, 42)], 0.026, teeth=26)


def paint_anal(m, p, q, fin):
    return membrane(m, [(206, 164, 56), (164, 130, 50), (92, 78, 40), (58, 50, 32), (50, 44, 30)], 51), notched(m, 0.035)


def paint_adipose(m, p, q, fin):
    """Flesh without rays: gold olive in front, dark towards its free end, with a thin pale hem."""
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(108, 92, 42), (92, 80, 40), (66, 58, 34), (58, 52, 32)])
    colour = mix(colour, (190, 152, 52), 0.62 * step(0.22, 0.05, m.position))
    colour *= (1 + 0.12 * (noise(p * 14, q * 14, 61) - 0.5))[..., None]
    return mix(colour, (176, 146, 70), 0.60 * (m.along > 0.90)), m.inside & (m.along <= 1)


def paint_caudal(m, p, q, fin):
    d, y = p / U, (q - BELLY) / U
    colour = tail_marks(d, y)
    twig = (np.abs(m.across - 0.5) * m.gap < 0.0045) & (m.along > 0.45) & (m.gap > 0.03)
    colour = mix(colour, (84, 66, 36), 0.32 * ((m.ray < 0.0050) | twig) * step(0.014, 0.028, m.gap))
    return colour * (1 - 0.16 * step(0.8, 1.0, m.along))[..., None], notched(m, 0.05)


def paint_pectoral(m, p, q, fin):
    colour = membrane(m, [(214, 168, 76), (176, 138, 62), (112, 92, 50), (74, 64, 40), (62, 54, 36)], 81)
    return spine(p, q, fin, colour, notched(m, 0.045), [(232, 178, 100), (222, 174, 88), (168, 130, 64)], 0.030, teeth=22)


def paint_pelvic(m, p, q, fin):
    colour = membrane(m, [(226, 184, 82), (206, 162, 66), (136, 110, 54), (74, 64, 38), (58, 50, 32)], 91)
    return mix(colour, (220, 176, 84), 0.60 * step(0.13, 0.05, m.position)), notched(m, 0.045)


FIN_PAINTERS = {"dorsal": paint_dorsal, "anal": paint_anal, "adipose": paint_adipose, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 96, 76)), ("gills", (128, 88, 52)), ("lip", (196, 150, 98))):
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

def animations():
    clips = {}
    sine = animkit.sine

    # Close above the bottom: the pectoral fins stroke slowly, the barbels feel about, each in its own time.
    idle = animkit.Clip(2.8, 42)
    animkit.yaw_wave(idle, [("body", 0.8, 0), ("rear", 2.2, 65), ("tail", 3.4, 120), ("caudal_fin", 4.8, 170)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * sine(phase, 2, l + 80), s * (-4 + 9 * sine(phase, 2, l)), s * (2 + 11 * sine(phase, 2, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * 5 * sine(phase, 1, l + 60)))
    idle.rotate("barbel_right", lambda phase: (4 * sine(phase, 1, 40) + 3 * sine(phase, 2, 200), -4 + 8 * sine(phase, 1, 0) + 3 * sine(phase, 3, 70), 0))
    idle.rotate("barbel_left", lambda phase: (5 * sine(phase, 1, 230) + 2 * sine(phase, 3, 20), 3 + 7 * sine(phase, 1, 130) + 4 * sine(phase, 2, 310), 0))
    idle.rotate("chin_barbels", lambda phase: (7 * sine(phase, 2, 100), 3 * sine(phase, 1, 250), 4 * sine(phase, 1, 20)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 1.5 * sine(phase, 1, 100), -3 * sine(phase, 1, 160)))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2 * sine(phase, 1, 130), 0))
    idle.track("root", "position", lambda phase: (0, 0.02 * sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: not quite 2 beats a second. The wave starts behind the head and grows evenly to the tail.
    swim = animkit.Clip(0.54, 18)
    animkit.yaw_wave(swim, [("body", -3.0, 0), ("rear", 9.5, 55), ("tail", 11.5, 125), ("caudal_fin", 13.0, 190)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (14 + 2.5 * sine(phase, 1, l)), s * (3 + 3 * sine(phase, 1, l + 60))))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (5, 0, s * (3 + 2 * sine(phase, 1, 60))))
        swim.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (3 + 2 * sine(phase, 1, l + 30), s * 6 + 4 * sine(phase, 1, 150), 0))
    swim.rotate("chin_barbels", lambda phase: (24 + 3 * sine(phase, 1, 60), 4 * sine(phase, 1, 160), 0))
    swim.rotate("dorsal_fin_1", lambda phase: (-8, 0, 0))
    swim.rotate("anal_fin", lambda phase: (0, 1.5 * sine(phase, 1, 120), -4 * sine(phase, 1, 150)))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 3 * sine(phase, 1, 140), 0))
    clips["swim"] = swim

    # Fleeing: the whole fish whips, the barbels lie along the body, the dorsal fin is folded.
    dart = animkit.Clip(0.17, 9)
    animkit.yaw_wave(dart, [("body", -5.5, 0), ("rear", 15.0, 50), ("tail", 17.0, 120), ("caudal_fin", 19.0, 185)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 30, sign * -6))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 18, 0))
        dart.rotate(f"barbel_{side}", lambda phase, s=sign: (3, s * 11 + 2 * sine(phase, 1, 150), 0))
    dart.hold("chin_barbels", "rotation", (46, 0, 0))
    dart.hold("dorsal_fin_1", "scale", (1, 0.38, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back, then a pause with a
    # twitch, gasping all the while. The spines stay locked, as this fish holds them when it is seized.
    flop = animkit.Clip(1.5, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.24 + 0.05 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -19), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 10 * max(0.0, curl(phase))), 0))
    # the barbels are limp: the lower one is pressed on the head, the upper one falls across it
    flop.rotate("barbel_left", lambda phase: (0, -12 + 3 * curl(phase), 0))
    flop.rotate("barbel_right", lambda phase: (0, 12 + 5 * curl(phase), 0))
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
