"""Striped red mullet (Mullus surmuletus): model, texture and animations, in the colours of the day.

    python tools/species/striped_red_mullet.py            writes the three asset files
    python tools/species/striped_red_mullet.py --layout   writes a texture that shows the layout instead

An adult of 24 cm total length at real size: 16 units to the block, so 3.84 units from the snout to the
tips of the tail. The tables below are in percent of that length, as measured on photographs taken from
the side and turned level: `d` behind the tip of the snout, heights above the lowest point of the belly.
The belly itself is held 0.35 units above the origin, which leaves room for the barbels: their tips
touch the ground at 0.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "striped_red_mullet"
WIDTH, HEIGHT = 512, 256
DENSITY = 118       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 190
LENGTH = 3.84
PERCENT = LENGTH / 100
BELLY = 0.35        # height of the lowest point of the belly


def z(d):
    return d * PERCENT - LENGTH / 2


def height(h):
    return BELLY + np.asarray(h, float) * PERCENT


def place(d, x, h):
    return np.array([x * PERCENT, height(h), z(d)])


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline: height of back and belly, half width. The back is arched, the belly almost flat.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 6.6, 3.6, 2.0),
    (2.0, 9.6, 2.4, 3.6),
    (4.6, 12.9, 1.3, 4.7),
    (7.4, 15.6, 0.9, 5.4),
    (13.6, 18.4, 0.6, 6.3),
    (22.0, 20.2, 0.2, 7.0),
    (28.0, 20.6, 0.0, 7.1),
    (35.0, 20.4, 0.0, 6.95),
    (42.0, 19.7, 0.0, 6.5),
    (47.0, 18.9, 0.1, 6.0),
    (53.0, 17.6, 0.45, 5.3),
    (60.0, 15.6, 1.4, 4.3),
    (67.5, 13.5, 2.9, 3.1),
    (75.0, 12.1, 3.6, 2.15),
    (79.0, 11.6, 3.7, 1.7),
    (82.5, 11.6, 3.5, 1.35),
    (90.0, 11.9, 3.2, 0.9),
])
JOINTS = (47.0, 67.5, 82.5)         # body | rear | tail | caudal fin
AXIS = 7.55                         # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. Nearly round, the belly broad and
# flattened, as in a fish that lives on the bottom; pressed flat only towards the tail.
BODY_SHAPE = [(0.40, 0.030), (0.72, 0.125), (0.93, 0.290), (1.00, 0.55), (0.89, 0.785), (0.55, 0.955)]
TAIL_SHAPE = [(0.46, 0.045), (0.80, 0.160), (0.97, 0.320), (1.00, 0.53), (0.91, 0.74), (0.57, 0.925)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored; on the upper jaw this point is the lip
LIP = 4

# The head, ring by ring: d, half width and height of every point. On rings 0 and 1, the upper jaw, the
# points after the lip are the palate. Between points 3 and 4 lies the flat that carries the eye.
HEAD = [
    [(0.30, 0.0, 6.9), (0.35, 0.95, 6.8), (0.50, 1.70, 6.4), (0.65, 2.10, 5.7), (0.75, 2.10, 4.6),
     (0.75, 1.40, 4.6), (0.55, 0.70, 4.6), (0.45, 0.0, 4.6)],
    [(2.00, 0.0, 9.6), (2.00, 1.55, 9.4), (2.05, 2.75, 8.7), (2.10, 3.40, 7.4), (2.20, 3.70, 4.0),
     (2.20, 2.50, 4.1), (2.20, 1.20, 4.2), (2.20, 0.0, 4.2)],
    # corner of the mouth: the last points are the lower jaw
    [(4.60, 0.0, 12.9), (4.60, 1.95, 12.7), (4.60, 3.40, 11.9), (4.60, 4.10, 10.5), (4.60, 4.75, 3.4),
     (4.50, 4.35, 2.2), (4.40, 2.75, 1.45), (4.30, 0.0, 1.25)],
    # in front of the eye
    [(7.40, 0.0, 15.6), (7.40, 2.30, 15.4), (7.40, 3.90, 14.6), (7.40, 4.55, 13.4), (7.40, 5.40, 6.6),
     (7.30, 5.20, 3.1), (7.10, 3.50, 1.20), (6.80, 0.0, 0.90)],
    # behind it
    [(13.60, 0.0, 18.4), (13.60, 2.70, 18.2), (13.60, 4.60, 17.3), (13.60, 5.35, 16.0), (13.60, 6.45, 8.4),
     (13.40, 6.20, 4.2), (12.60, 4.10, 1.10), (11.80, 0.0, 0.60)],
    # the edge of the preopercle, sweeping forward to the throat
    [(17.40, 0.0, 19.4), (17.40, 2.90, 19.2), (17.60, 5.05, 18.1), (17.80, 6.10, 16.2), (18.10, 7.05, 9.6),
     (17.40, 6.75, 4.2), (15.60, 4.50, 0.90), (14.40, 0.0, 0.40)],
    # the edge of the gill cover
    [(22.00, 0.0, 20.2), (22.20, 3.00, 20.0), (22.60, 5.25, 18.9), (23.20, 6.45, 16.4), (24.20, 7.25, 10.2),
     (23.30, 7.00, 4.5), (20.80, 4.80, 0.80), (18.60, 0.0, 0.25)],
]
STEP = np.array([0.0, 0.0, 0.20, 0.55, 0.75, 0.70, 0.35, 0.0]) * PERCENT  # how far the gill cover stands out


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the line where the jaws meet: small, low and nearly level."""
    return np.interp(d, [0.8, 2.2, 4.6, 5.4], [4.6, 4.0, 3.4, 3.1])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([place(d, fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d))) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([place(*point) for point in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.004)], axis=1)
    # the flesh of the tail stalk ends in a blunt point on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = height(AXIS) + (end[:, 1] - height(AXIS)) * 0.86
    end[:, 2] += np.array([1.6, 2.4, 3.6, 4.6, 4.6, 3.6, 2.4, 1.6]) * PERCENT
    return [
        *head,
        shoulder,
        section([30.0, 30.0, 30.2, 30.6, 31.0, 30.6, 29.6, 29.0], BODY_SHAPE),
        section(38.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(57.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(75.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 6, 10, 12, 14
EYE = dict(d=10.9, y=13.1, radius=2.5)
EYE_RADIUS = EYE["radius"] * PERCENT
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE_RADIUS * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (406, 2), "dorsal_1": (2, 142), "dorsal_2": (86, 142), "anal": (178, 142), "pectoral": (257, 142), "pelvic": (257, 184),
          "eye": (360, 142), "jaw": (410, 142), "barbel": (410, 200), "mouth": (360, 192), "gills": (370, 192)}
PATCH = 6           # side of the plain patches for the inside of the mouth and the gill slit

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. The snout overhangs it.
JAW = [(1.0, 1.95, 4.55, 3.3), (2.5, 3.70, 3.98, 2.0), (4.75, 4.95, 3.38, 1.05)]
JAW_PIVOT = place(5.2, 0, 3.0)

# The right barbel: d, half width and height from root to tip, and its thickness there. Stiff, about as
# long as the pectoral fin, stretched forward and down.
BARBEL = [(3.4, 1.15, 1.9), (-0.5, 1.9, -1.4), (-3.8, 2.7, -5.0), (-6.0, 3.2, -8.9)]
BARBEL_WIDTH = [1.80, 1.60, 1.25, 0.60]
BARBEL_TEXELS = 6   # across


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y), in units."""
    point = lambda d, h: (d * PERCENT, float(height(h)))
    on_edge = lambda edge, bases, tips: [(point(b, edge(b)), point(*t)) for b, t in zip(bases, tips)]
    # A high triangle of eight spines.
    dorsal_1 = on_edge(top, np.linspace(27.6, 41.0, 8),
                       [(33.4, 31.3), (34.9, 32.0), (36.4, 30.9), (37.8, 28.8), (39.2, 26.4), (40.5, 24.1), (41.7, 22.0), (42.6, 20.5)])
    # One spine and eight rays, the rear edge hollow; the anal fin below is smaller.
    dorsal_2 = on_edge(top, np.linspace(52.6, 65.0, 9),
                       [(57.2, 22.7), (59.2, 24.6), (60.6, 23.7), (61.6, 21.6), (62.8, 19.8), (64.2, 18.3), (65.7, 17.1), (67.2, 16.1), (68.8, 15.3)])
    anal = on_edge(bot, np.linspace(53.6, 62.6, 8),
                   [(57.6, -3.6), (60.2, -5.6), (61.6, -5.1), (62.4, -3.3), (63.4, -1.7), (64.6, -0.4), (65.8, 0.7), (67.0, 1.5)])

    # Tail fin: deeply forked, the lobes slim and pointed.
    half = along_contour([(91.6, 0.0), (92.3, 1.5), (94.6, 4.0), (97.0, 7.0), (98.7, 9.8), (100.0, 11.5), (99.3, 11.9), (96.0, 10.9), (91.6, 8.7), (88.2, 6.7)], 9)
    tips = [(d, AXIS - h) for d, h in half[:0:-1]] + [(d, AXIS + h) for d, h in half]
    caudal = [(point(83.2, AXIS + 3.5 * s), point(*t)) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(13.2, 3.0), (15.0, 2.8), (15.6, 1.9), (14.9, 0.1), (13.0, -1.9), (10.2, -3.3), (7.4, -3.7)], 10)
    pectoral = [((0.0, q * PERCENT), tuple(tip * PERCENT)) for q, tip in zip(np.linspace(1.6, -1.6, 10), tips)]
    tips = along_contour([(11.4, 2.7), (13.4, 2.2), (14.0, 1.0), (12.6, -1.4), (10.0, -3.0), (7.0, -3.5)], 7)
    pelvic = [((0.0, q * PERCENT), tuple(tip * PERCENT)) for q, tip in zip(np.linspace(1.2, -1.2, 7), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 4, 7], embed=0.06),
        "dorsal_2": Fin(dorsal_2, [0, 1, 3, 8], embed=0.06),
        "anal": Fin(anal[::-1], [0, 5, 6, 7], embed=0.06),
        "caudal": Fin(caudal, [0, 2, 4, 8, 12, 14, 16], embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 6, 9], embed=0.06),
        "pelvic": Fin(pelvic, [0, 3, 6], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = place(25.0, 6.35, 5.8)
PECTORAL_ALONG = unit([0.50, -0.24, 0.83])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = place(26.6, 2.7, 0.75)
PELVIC_ALONG = unit([0.34, -0.42, 0.84])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))
BARBEL_ROOT = place(*BARBEL[0])


def add_barbel(mesh, side, corners, stations=(0, 1, 2, 3), wide=1.0, borrowed=False):
    """A barbel as a tapering rod with that many `corners`, one of them above, so that its sides catch the light; with two it is a single sheet that lies aslant."""
    points, x, y = np.array([place(*p) for p in BARBEL]), *LAYOUT["barbel"]
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    along = unit(points[-1] - points[0])
    first = unit(np.cross(along, [1.0, 0.0, 0.0]))    # in the plane seen from the side
    second = np.cross(along, first)
    second = second if second[0] > 0 else -second
    turns = np.radians([270, 30, 150]) if corners == 3 else np.radians([35, 215])
    rows = [[points[i] + 0.5 * wide * BARBEL_WIDTH[i] * PERCENT * (np.sin(a) * first + np.cos(a) * second) for a in turns] for i in stations]
    flip = np.array([side, 1, 1])
    for m, (i, j) in enumerate(zip(stations, stations[1:])):
        for c in range(corners if corners > 2 else 1):
            e = (c + 1) % corners
            quad = [rows[m][c], rows[m + 1][c], rows[m + 1][e], rows[m][e]]
            uvs = [(x + arc[a] * DENSITY, y + v) for a, v in ((i, 0.5), (j, 0.5), (j, BARBEL_TEXELS - 0.5), (i, BARBEL_TEXELS - 0.5))]
            attrs = [(arc[a] / arc[-1], v) for a, v in ((i, 0), (j, 0), (j, 1), (i, 1))]
            aim = dict(outward=(0.5 * side, 0.7, -0.5)) if corners == 2 else dict(inside=(points[i] + points[j]) / 2 * flip)
            mesh.add([p * flip for p in quad], uvs, island="barbel", attrs=attrs, mirrored=borrowed or side < 0 or c > 0, **aim)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: place(d, 0, (top(d) + bot(d)) / 2)
    model.bone("root", None, (0, height(10), 0))
    body = model.bone("body", "root", place(34, 0, 9.5))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", place(27.6, 0, top(27.6)))
    model.bone("dorsal_fin_2", "rear", place(52.6, 0, top(52.6)))
    model.bone("anal_fin", "rear", place(53.6, 0, bot(53.6)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN), ("barbel", BARBEL_ROOT)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring: the snout lies lower than the rest, so one height for all would turn faces inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= LIP:    # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING and k > 1:      # the edge of the gill cover, which fades out on the nape
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 6, 7), (1, 2, 5, 6), (2, 3, 4, 5)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.91, 0.955, 1) + centre - (0, 0, 0.04 + 0.27 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        sectors = range(1, POINTS - 2) if index == FIRST_CAUDAL else None  # at the slender end back and belly hardly open
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=sectors):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a wedge of its own, so that the fish can breathe.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 0.5 if d < 2 else 0.0
        return np.array([place(d, 0, lip - 0.15), place(d + sweep, w, lip), place(d + sweep, 0.90 * w, chin + 0.42 * depth), place(d + sweep, 0.57 * w, chin + 0.09 * depth), place(d + sweep, 0, chin)])
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, height(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [(chin.flat[0].min(axis=0)[0] + 5, chin.flat[0][max(j, 1)][1]) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    for name, side in (("right", 1), ("left", -1)):
        add_barbel(model.mesh(f"barbel_{name}"), side, 3)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 3), (4, 3), (4, 4), (3, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = place(EYE["d"], 0, EYE["y"])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, high):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + high * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE_RADIUS * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE_RADIUS * 0.66, a, 0.026) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=[eye_point(EYE_RADIUS * EYE_RIM, a, 0.015)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.010)
    # From afar one sheet is enough for a barbel, a little wider.
    for name, side in (("right", 1), ("left", -1)):
        far = model.far[f"barbel_{name}"] = Mesh()
        add_barbel(far, side, 2, stations=(0, 2, 3), wide=1.35, borrowed=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it, with
# lengths and heights in percent.

# The red stripe from the eye to the tail, and how far below it the yellow lines run.
STRIPE = ([3.0, 8.0, 13.0, 18.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 84.0], [12.0, 12.9, 12.9, 12.6, 12.0, 11.5, 11.0, 10.3, 9.4, 8.7, 8.4])
YELLOW = [(([24.0, 40.0, 60.0, 84.0], [3.9, 3.7, 2.8, 1.75]), 1.0), (([24.0, 40.0, 60.0, 84.0], [6.7, 6.3, 4.7, 3.0]), 0.85)]
DARK_RED = (112, 24, 26)
GOLD = (236, 200, 34)
# From the ridge of the back down to the stripe, and from the stripe to the middle of the belly.
ABOVE = ([0.0, 0.18, 0.50, 0.78, 1.0], [(118, 92, 72), (152, 118, 98), (190, 150, 138), (218, 188, 184), (224, 200, 198)])
BELOW = ([0.0, 0.25, 0.55, 0.75, 1.0], [(232, 214, 218), (242, 228, 232), (246, 234, 236), (250, 246, 246), (252, 250, 248)])
# The game shades each facet as a whole; this takes the edge off the steps between them.
FACET_EASE = ([0.0, 1.0, 1.96, 2.04, 2.96, 3.04, 3.96, 4.04, 4.96, 5.04, 6.0, 7.0], [0.96, 0.98, 0.96, 1.03, 0.97, 1.04, 0.98, 1.05, 1.03, 1.06, 1.03, 1.0])


def stripe(d):
    return np.interp(d, *STRIPE)


# A scale in texels, along the body and across it: about 35 large ones stand in a row from the gill
# cover to the tail, and they shrink towards it.
SCALE_AT, SCALE_LONG, SCALE_HIGH = [20.0, 45.0, 84.0], [8.6, 8.2, 5.8], [10.0, 9.6, 6.4]


def scales(xs, ys, d):
    """The net of scales, row by row along the red stripe. Returns how far inside the rear edge of its
    scale a texel lies (0 at the edge, in texels), its place 0..1 from the front to the rear of the scale,
    how many texels the middle of the scale lies below the stripe, and its column and row."""
    line = np.arange(0, 100, 0.1)
    count = np.cumsum(0.1 * PERCENT * DENSITY / np.interp(line, SCALE_AT, SCALE_LONG))
    long, high = np.interp(d, SCALE_AT, SCALE_LONG), np.interp(d, SCALE_AT, SCALE_HIGH)
    along = np.interp(d, line, count)
    offset = ys + 0.5 - (LAYOUT["skin"][1] - LOW[1] - height(stripe(d)) * DENSITY)
    across = offset / high
    best = np.full(d.shape, np.inf)
    edge, where, centre, rows = np.zeros(d.shape), np.zeros(d.shape), np.zeros(d.shape), np.zeros(d.shape)
    for step_row in (-1, 0, 1):
        row = np.round(across) + step_row
        shift = 0.5 * (row % 2)
        for step_column in (-2, -1, 0, 1):
            column = np.floor(along - shift) + step_column
            # every scale is an oval that lies over the front of the next one behind it
            ahead, side = (along - shift - column) / 1.05, (across - row) / 0.98
            reach = np.hypot(ahead, side)
            hit = (reach < 1) & (ahead > -0.2) & (column + shift < best)
            best = np.where(hit, column + shift, best)
            edge = np.where(hit, (1 - reach) * long, edge)
            where = np.where(hit, ahead, where)
            centre = np.where(hit, row * high, centre)
            rows = np.where(hit, row, rows)
    return edge, where, offset, centre, best, rows


LOW = Loft(rings(), DENSITY, anchor=WIDEST).bounds()[0]


def percent(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    return x / PERCENT, (y - BELLY) / PERCENT, (d + LENGTH / 2) / PERCENT, k, ring, t


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = percent(attrs)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    line = stripe(d)
    net = edge, where, offset, centre, columns, rows = scales(xs, ys, d)
    chance = paintkit.cell_random(np.nan_to_num(columns, posinf=0) * 2, rows, 5)
    texel = PERCENT * DENSITY   # texels per percent

    girth_line = np.interp(d, [20, 45, 84], [0.40, 0.41, 0.42])
    above = np.clip((girth_line - t) / girth_line, 0, 1)
    colour = np.where((y > line)[..., None], ramp(1 - above, *ABOVE), ramp(np.clip((t - girth_line) / (1 - girth_line), 0, 1), *BELOW))
    colour *= np.interp(k, *FACET_EASE)[..., None]
    # soft clouds of rose and lilac in the flank
    flank = (y < line) * step(0.92, 0.75, t)
    cloud = noise(d * 0.13, y * 0.22, 9)
    colour = mix(colour, (244, 196, 196), 0.45 * flank * step(0.52, 0.85, cloud))
    colour = mix(colour, (214, 210, 232), 0.40 * flank * step(0.45, 0.15, cloud))

    # The red stripe, one row of scales high: its edges follow the scales.
    ragged = (0.75 * offset + 0.25 * centre) / texel
    half = np.interp(d, [13, 25, 50, 84], [0.95, 1.25, 1.18, 0.85])
    red = step(half + 0.22, half - 0.12, np.abs(ragged)) * step(87.5, 84.5, d)
    glow = noise(d * 0.35, 0 * d, 3)
    base_red = mix(np.broadcast_to(np.array(DARK_RED, float), colour.shape), (156, 40, 30), 0.65 * glow)
    colour = mix(colour, base_red, 0.95 * red)
    # The yellow lines below it.
    for (at, below), strength in YELLOW:
        away = np.abs(offset / texel - np.interp(d, at, below))
        wide = np.interp(d, [24, 50, 84], [0.62, 0.58, 0.45]) * (0.8 + 0.2 * strength)
        colour = mix(colour, GOLD, strength * step(wide + 0.16, wide - 0.10, away) * step(24.5, 27.0, d) * step(87.5, 85.0, d) * (red < 0.3))

    # The net: dark brown-red rims on the back, faint rosy ones on the flank, none on the belly.
    rim = step(2.1, 0.7, edge)
    shine = step(1.9, 3.0, edge) * step(0.25, 0.60, where)
    root = step(0.40, 0.05, where)
    bare = step(1.0, 3.5, y - bot(d)) * step(0.97, 0.88, t)
    back = np.where(y > line, 1.0, 0.0)
    strength = np.interp(t, [0.0, 0.10, 0.30, 0.42], [0.52, 0.62, 0.58, 0.46])
    colour *= (1 + back * (0.10 * (chance - 0.5) - 0.10 * root))[..., None]
    colour = mix(colour, (240, 214, 204), 0.26 * back * shine * (1 - red))
    colour = mix(colour, (106, 50, 42), strength * back * rim * (1 - red))
    colour = mix(colour, (194, 138, 146), 0.42 * (1 - back) * rim * bare * (1 - red))
    colour = mix(colour, (66, 12, 18), 0.50 * rim * red)
    colour = mix(colour, (190, 74, 56), 0.30 * shine * red)

    # Form, the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.45, 0.70, 0.84, 1.0], [0.88, 0.94, 1.02, 1.02, 0.98, 0.95, 1.0])[..., None]
    # a dark line where each fin stands on the body
    on_back = ((d > 27.4) & (d < 41.2)) | ((d > 52.4) & (d < 65.2))
    on_belly = (d > 53.4) & (d < 62.8)
    colour *= (1 - 0.15 * (t < 0.022) * on_back - 0.12 * (t > 0.975) * on_belly)[..., None]
    # shadow at the root of the pectoral fin and under the edge of the gill cover
    colour *= (1 - 0.20 * (np.hypot((d - 25.4) / 0.9, (y - 5.6) / 2.0) < 1))[..., None]
    colour *= (1 - 0.30 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * step(1.2, 2.6, k) * (k < 6.4))[..., None]
    # the stalk runs into the yellow of the fin
    colour = mix(colour, (218, 164, 42), step(FIRST_CAUDAL - 0.15, FIRST_CAUDAL + 0.55, ring) * (1 - 0.75 * red))

    head = paint_head(mask, y, d, k, ring, t, xs, ys, net)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(mask, y, d, k, ring, t, xs, ys, net):
    """Smooth skin: pinkish brown above, rosy white with red blotches on cheek and gill cover, white below."""
    share = np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)
    head = ramp(share, [0.0, 0.12, 0.28, 0.42, 0.62, 0.82, 1.0],
                [(134, 98, 92), (158, 116, 108), (188, 146, 140), (222, 192, 192), (240, 218, 222), (246, 234, 236), (250, 246, 246)])
    # the snout is flesh-coloured to mauve all round
    head = mix(head, (184, 138, 138), 0.70 * step(6.0, 0.8, d) * (y > mouth(d)))
    head *= np.interp(k, *FACET_EASE)[..., None]
    # clusters of 2 x 2 texels keep the mottling crisp
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, by = block(d), block(y)
    head *= (1 + 0.10 * (noise(bd * 0.45, by * 0.45, 2) - 0.5))[..., None]
    edge, where, offset, centre, columns, rows = net
    columns = np.nan_to_num(columns, posinf=0)
    rim = step(2.0, 0.8, edge)
    # dark flecks on the crown; behind them the scales of the back begin, first faint
    crown = step(0.24, 0.10, share) * step(5.0, 9.0, d) * step(16.0, 12.0, d)
    head = mix(head, (104, 66, 56), 0.40 * crown * (noise(bd * 0.9, block(t) * 26, 11) > 0.62))
    nape = step(10.5, 17.0, d + 6 * (paintkit.cell_random(columns * 2, rows, 8) - 0.5)) * step(0.5, 1.5, y - stripe(d))
    head = mix(head, (240, 214, 204), 0.26 * nape * step(1.9, 3.0, edge) * step(0.25, 0.60, where))
    head = mix(head, (98, 48, 40), 0.55 * nape * rim)

    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    # red blotches on cheek and gill cover, each a cluster of scales
    blotch = 0.75 * noise(columns * 0.62 + 0.3 * rows, rows * 0.72, 31) + 0.25 * paintkit.cell_random(columns * 2, rows, 9)
    cheek = (centre / (PERCENT * DENSITY) > 1.5) * step(1.8, 3.2, y) * step(5.0, 6.5, d) * (socket > 1.2)
    head = mix(head, (212, 92, 84), 0.62 * cheek * step(0.55, 0.64, blotch))
    head = mix(head, (232, 236, 246), 0.40 * cheek * step(0.36, 0.26, blotch))
    head = mix(head, (196, 124, 128), 0.34 * cheek * rim * step(6.5, 9.0, d))

    # relief: the edge of the preopercle, the cheek falling away towards it, the pale rim of the gill cover
    fold = [(16.9, 14.6), (17.3, 10.4), (16.9, 6.6), (15.4, 3.6), (12.4, 2.3)]
    distance, _ = paintkit.polyline_distance(d, y, fold)
    behind = d > np.interp(y, [2.3, 3.6, 6.6, 10.4, 14.6], [12.4, 15.4, 16.9, 17.3, 16.9])
    inside = (y < 14.8) & (y > 2.0)
    head *= (1 - 0.13 * inside * ~behind * step(1.5, 0.2, distance) + 0.05 * inside * behind * step(1.4, 0.3, distance))[..., None]
    head = mix(head, (150, 96, 98), 0.40 * (distance < 0.24))
    gill = GILL_RING - ring
    head *= (1 - 0.12 * step(0.42, 0.22, gill) * (gill > 0.13) * (k > 2.2) * (k < 6.6))[..., None]
    head = mix(head, (250, 232, 230), 0.50 * (gill < 0.13) * (k > 2.4) * (k < 6.6))

    # The red stripe starts behind the eye, broken by the gill cover, and shows as a dusky streak in front of it.
    line = stripe(d)
    half = np.interp(d, [13, 24], [0.90, 1.25])
    red = step(half + 0.20, half - 0.12, np.abs(0.8 * offset + 0.2 * centre) / (PERCENT * DENSITY)) * (d > EYE["d"])
    head = mix(head, mix(np.broadcast_to(np.array(DARK_RED, float), head.shape), (158, 42, 34), 0.6 * noise(d * 0.35, 0 * d, 3)), 0.93 * red)
    head = mix(head, (66, 12, 18), 0.45 * rim * red * step(12.0, 15.0, d))
    streak = step(1.05, 0.45, np.abs(y - line + 0.15)) * (d < EYE["d"]) * step(2.0, 4.2, d) * step(1.6, 2.3, k)
    head = mix(head, (112, 56, 58), 0.62 * streak)
    # the socket: a pale ring, dusky outside
    head = mix(head, (196, 142, 136), 0.60 * (socket < 1.18))
    head *= (1 - 0.10 * (socket >= 1.22) * step(1.65, 1.22, socket) * (red < 0.4))[..., None]

    # Pale upper lip, the cleft of the mouth, nostrils.
    cleft = mouth(d)
    lip = (d < 5.0) & (y > cleft) & (y < cleft + 1.15) & (k < 4.05)
    head = mix(head, (236, 196, 190), 0.75 * lip)
    head = mix(head, (138, 86, 86), 0.50 * (d < 5.4) * (np.abs(y - cleft - 1.30) < 0.17))
    head = mix(head, (92, 44, 48), 0.80 * (d < 5.5) * (d > 4.3) * (np.abs(y - cleft) < 0.24))
    for at in ((5.2, 11.0), (6.6, 11.9)):
        head = mix(head, (70, 38, 40), 0.80 * (np.maximum(np.abs(d - at[0]), np.abs(y - at[1])) < 0.26))
    return head


def paint_jaw(attrs):
    x, y, d, k, ring, t = percent(attrs)
    colour = ramp(k, [1.0, 1.5, 2.2, 3.0, 4.0], [(232, 192, 188), (240, 212, 208), (244, 226, 224), (248, 240, 238), (250, 246, 244)])
    colour *= (1 + 0.05 * (noise(d * 0.5, k * 4, 6) - 0.5))[..., None]
    return mix(colour, (120, 66, 68), 0.65 * (k < 1.12))


def paint_barbel(attrs):
    """Whitish with a breath of rose at the root; its lower edge a little darker, which makes it round."""
    along, across = attrs[..., 0], attrs[..., 1]
    colour = ramp(along, [0.0, 0.18, 0.7, 1.0], [(238, 212, 208), (246, 236, 236), (250, 246, 248), (252, 250, 252)])
    return colour * (1 - 0.10 * (across > 0.67))[..., None]


def paint_eye(attrs):
    """Large dark pupil in a fine pale ring, a broad red iris, gold above; one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, height_ = np.hypot(a, b) / EYE_RADIUS, b / EYE_RADIUS
    colour = ramp(height_, [-0.9, -0.3, 0.3, 0.8], [(214, 62, 52), (206, 42, 38), (184, 32, 34), (150, 34, 34)])
    colour = mix(colour, (228, 176, 156), 0.75 * step(0.88, 0.96, radius + 0.06 * (height_ < -0.5)))
    colour = mix(colour, (196, 184, 116), 0.75 * (radius > 0.78) * step(0.35, 0.60, height_))
    colour = np.where((radius < 0.52)[..., None], (244, 206, 190), colour)
    colour = np.where((radius < 0.45)[..., None], (16, 14, 26), colour)
    colour = np.where((radius > 0.99)[..., None], (128, 76, 70), colour)
    colour = np.where((np.maximum(np.abs(a + 0.17 * EYE_RADIUS), np.abs(b - 0.19 * EYE_RADIUS)) < 0.085 * EYE_RADIUS)[..., None], (250, 250, 252), colour)
    return colour, radius <= 1.04


RAY = 0.0052  # half the thickness of a ray, in units


def fin_shape(m):
    return m.inside & (m.along <= 1) & (m.along >= -0.35)


def paint_dorsal_1(m, d, y):
    """White with diagonal bands of dark brown and yellow: the mark that tells this species from Mullus barbatus."""
    # the bands sink towards the rear, and jump a little from ray to ray
    high = (y - top(d)) / 11.4 + 0.012 * (d - 34) + 0.045 * (paintkit.cell_random(m.cell, 0, 3) - 0.5)
    colour = np.broadcast_to(np.array((244, 240, 234), float), (*d.shape, 3)).copy()
    yellow, brown = (218, 184, 42), (92, 48, 26)
    colour = mix(colour, yellow, step(0.17, 0.13, high))
    colour = mix(colour, brown, 0.85 * step(0.035, 0.015, np.abs(high - 0.20)))
    colour = mix(colour, brown, step(0.36, 0.39, high) * step(0.76, 0.73, high))
    colour = mix(colour, (200, 128, 34), 0.9 * step(0.40, 0.44, high) * step(0.70, 0.66, high) * step(0.46, 0.56, noise(m.position * 9, high * 8, 4)))
    colour *= (1 - 0.13 * (m.ray < RAY) * (high < 0.8))[..., None]
    return colour, fin_shape(m)


def paint_dorsal_2(m, d, y):
    """Pale straw with a few rows of faint darker spots between the rays."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(198, 158, 112), (222, 196, 142), (234, 218, 172)])
    high = (y - top(d)) / 8.6 + 0.010 * (d - 58)
    band = (np.abs(high - 0.22) < 0.055) | (np.abs(high - 0.48) < 0.055) | (np.abs(high - 0.74) < 0.05)
    colour = mix(colour, (154, 112, 62), 0.52 * band)
    colour = mix(colour, (172, 130, 82), 0.45 * (m.ray < RAY))
    return mix(colour, (246, 238, 220), 0.6 * (m.along > 0.93)), fin_shape(m)


def paint_caudal(m, d, y):
    """Yellow, more orange at the root, olive along the rays, the tips and the rear edge pale."""
    colour = ramp(m.along, [0.0, 0.35, 0.80, 1.0], [(214, 156, 42), (228, 182, 38), (236, 204, 62), (242, 222, 124)])
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 4, 12) - 0.5))[..., None]
    colour = mix(colour, (184, 134, 32), 0.45 * (m.ray < RAY))
    lobe = np.abs(y - AXIS)
    colour = mix(colour, (250, 238, 220), 0.85 * step(8.4, 10.6, lobe) * step(96.2, 98.2, d))
    return mix(colour, (250, 236, 200), 0.55 * (m.along > 0.94) * (d > 91)), fin_shape(m)


def paint_paired(m, root, tip, ray):
    colour = ramp(m.along, [0.0, 0.25, 0.8, 1.0], [root, (np.array(root) + tip) / 2, tip, np.clip(np.array(tip, float) + 8, 0, 255)])
    colour = mix(colour, ray, 0.38 * (m.ray < RAY))
    return mix(colour, (252, 244, 230), 0.5 * (m.position < 0.05)), fin_shape(m)


FIN_PAINTERS = {"dorsal_1": paint_dorsal_1, "dorsal_2": paint_dorsal_2, "caudal": paint_caudal,
                "anal": lambda m, d, y: paint_paired(m, (246, 236, 222), (246, 226, 150), (218, 186, 116)),
                "pectoral": lambda m, d, y: paint_paired(m, (238, 190, 142), (244, 212, 158), (212, 152, 96)),
                "pelvic": lambda m, d, y: paint_paired(m, (250, 238, 226), (244, 220, 144), (220, 184, 108))}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    for name, painter in (("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (186, 122, 116)), ("gills", (128, 70, 70))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p / PERCENT, (q - BELLY) / PERCENT)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips, sine = {}, animkit.sine
    lean = lambda clip, amount, cycles, lag: [clip.rotate(bone, lambda phase, a=a, l=l: (0, 0, a * sine(phase, cycles, l)))
                                              for bone, a, l in (("dorsal_fin_1", amount * 0.5, lag), ("dorsal_fin_2", amount, lag + 50), ("anal_fin", -amount, lag + 50))]

    # Working the bottom: head down just above the sand, the barbels stirring quickly in turn, the
    # pectoral fins fanning, the tail swaying slowly.
    idle = animkit.Clip(2.4, 72)
    idle.rotate("body", lambda phase: (12.5 + 1.5 * sine(phase, 1, 60), 1.5 * sine(phase, 1, 0), 0))
    animkit.yaw_wave(idle, [("rear", 2.6, 50), ("tail", 4.2, 105), ("caudal_fin", 5.5, 155)])
    idle.track("root", "position", lambda phase: (0, 0.20 + 0.02 * sine(phase, 1, 30), 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (-24 + 13 * sine(phase, 5, l) + 4 * sine(phase, 2, l + 70), s * (4 + 8 * sine(phase, 5, l + 80)), 0))
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 15 * sine(phase, 3, l)), s * 10 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 1, l), 0, s * 4 * sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 3, 0)) ** 1.5, 0, 0))
    lean(idle, 2.5, 1, 60)
    clips["idle"] = idle

    # Cruising: level, about two beats a second, driven by the rear half; the barbels half folded back.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 6.0, 50), ("tail", 10.0, 110), ("caudal_fin", 13.0, 170)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        swim.rotate(f"barbel_{side}", lambda phase, s=sign, l=lag: (92 + 3.0 * sine(phase, 2, l), s * 2.0 * sine(phase, 2, l + 90), 0))
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 2.5 * sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (10, 0, sign * 3))
    lean(swim, 3.0, 1, 90)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider; barbels flat under the head, both dorsal fins folded,
    # paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 10.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"barbel_{side}", "rotation", (122, 0, 0))
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 12, sign * 8))
    dart.hold("dorsal_fin_1", "scale", (1, 0.25, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.40, 1))
    dart.hold("anal_fin", "scale", (1, 0.70, 1))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, FLOP_DROP + 0.25 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -20), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 6 * max(0.0, sine(phase, 2, 40)), 0, 0))
    # the lower paired fins are pressed on the body by its weight, the barbels hang limp
    flop.rotate("pectoral_right", lambda phase: (0, 4 + 10 * max(0.0, curl(phase)), 0))
    flop.hold("pectoral_left", "rotation", (0, -26, 0))
    flop.hold("pelvic_left", "rotation", (12, -18, 0))
    flop.rotate("barbel_right", lambda phase: (66 + 6 * curl(phase), 0, 0))
    flop.rotate("barbel_left", lambda phase: (78 + 4 * curl(phase), 0, 0))
    flop.hold("dorsal_fin_1", "scale", (1, 0.5, 1))
    clips["flop"] = flop
    return clips


FLOP_DROP = 0.30 - (BELLY + 10 * PERCENT)   # the root is lowered so that the flank rests on the ground


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    names = sorted({face.island for face in faces})
    for index, name in enumerate(names):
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
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
