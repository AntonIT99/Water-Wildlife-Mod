"""Spangled perch (Leiopotherapon unicolor): model, texture and animations.

    python tools/species/spangled_perch.py            writes the three asset files
    python tools/species/spangled_perch.py --layout   writes a texture that shows the layout instead

An adult of 18 cm total length at real size: 16 units to the block, so 2.88 units from the snout to the tips
of the tail fin. The shape is written in hundredths of that length: `d` behind the snout, `y` above or below the
tip of the snout. Measured on three photographs of live fish and on McCulloch's drawing: head 28 to 30 %, eye at 11 %,
greatest depth 27 % (26 to 28), tail stalk 10 %, dorsal fin from 34 to 71 % with the notch at 61 %, anal fin from
61 to 72 %, tail fin 22 % high. Males and females look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "spangled_perch"
WIDTH, HEIGHT = 512, 256
DENSITY = 144       # texels per unit: a texel is about 0.4 mm of fish, four to the hundredth of its length
EYE_DENSITY = 230
LENGTH = 2.88
UNIT = LENGTH / 100
BELLY = -10.9       # lowest point of the belly, which lies at 0.2 units


def z(d):
    return np.asarray(d) * UNIT - LENGTH / 2


def height(y):
    return 0.2 + (np.asarray(y) - BELLY) * UNIT


def place(d, x, y):
    return np.array([x * UNIT, height(y), z(d)])


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (20.0, 11.9, -8.7, 6.30),
    (25.5, 14.0, -9.6, 7.00),
    (30.0, 15.3, -10.3, 7.35),
    (38.0, 16.0, -10.9, 7.50),
    (47.0, 15.0, -10.7, 7.00),
    (57.0, 12.6, -9.4, 5.75),
    (73.0, 6.3, -5.3, 2.75),
    (83.0, 5.2, -4.9, 0.60),
])
JOINTS = (57.0, 73.0, 83.0)         # body | rear | tail | caudal fin
AXIS = 0.15                         # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back. An oval, fullest at the middle, with a rounded belly.
BODY_SHAPE = [(0.38, 0.030), (0.74, 0.135), (0.95, 0.310), (1.00, 0.520), (0.88, 0.765), (0.55, 0.945)]
TAIL_SHAPE = [(0.42, 0.045), (0.76, 0.165), (0.95, 0.335), (1.00, 0.530), (0.82, 0.750), (0.52, 0.918)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper jaw on its rings; the points after it are the palate

# The head, ring by ring: d, half width and y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. Between points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(2.4, 0, 2.5), (1.7, 0, 2.1), (1.1, 0, 1.6), (0.5, 0, 0.9), (0.3, 0, 0.3), (0.6, 0, -0.5), (1.6, 0, -0.5), (2.3, 0, -0.3)],
    [(3.6, 0, 3.2), (3.4, 1.3, 3.0), (3.1, 2.3, 2.4), (2.4, 2.8, 1.0), (1.9, 3.1, 0.0), (2.0, 2.9, -1.2), (2.8, 1.5, -0.7), (3.4, 0, -0.5)],
    [(6.3, 0, 4.9), (6.2, 1.7, 4.7), (6.0, 3.2, 4.0), (6.0, 4.1, -0.3), (6.0, 4.4, -1.6), (6.0, 4.2, -3.0), (6.3, 2.1, -2.4), (6.5, 0, -2.2)],
    [(15.0, 0, 9.4), (15.0, 2.2, 9.0), (15.0, 4.3, 7.4), (15.0, 5.7, 0.0), (15.0, 5.9, -2.9), (13.5, 5.1, -5.2), (13.5, 2.5, -4.7), (13.5, 0, -4.5)],
    # the edge of the preopercle, whose lower points are the throat behind the mouth; then the crease behind it,
    # which on the nape runs apart from it
    [(18.0, 0, 11.0), (18.2, 2.5, 10.5), (19.2, 4.7, 8.7), (20.3, 6.2, 0.6), (20.5, 6.4, -3.4), (18.5, 5.5, -6.5), (16.5, 3.1, -7.3), (15.8, 0, -7.3)],
    [(22.0, 0, 12.9), (21.8, 2.7, 12.3), (20.9, 4.9, 9.8), (20.7, 5.85, 0.6), (20.9, 6.0, -3.4), (18.8, 5.2, -6.7), (16.8, 3.0, -7.4), (16.1, 0, -7.4)],
    # the rear edge of the gill cover, with its blunt point
    [(26.0, 0, 14.4), (26.0, 2.9, 13.6), (26.4, 5.4, 10.8), (28.9, 6.9, 0.9), (27.6, 7.1, -3.3), (23.6, 6.0, -7.7), (20.2, 3.6, -8.7), (18.0, 0, -8.1)],
]
STEP = (0.0, 0.0, 0.08, 0.45, 0.60, 0.52, 0.32, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([place(d, fx * half_width(d), top(d) - fy * (top(d) - bot(d))) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([place(*point) for point in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([np.array(STEP) * UNIT, np.zeros(POINTS), np.zeros(POINTS)], axis=1)
    # the flesh of the tail thins out to nothing on the fin and spreads with it, so that no edge crosses the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = height(AXIS) + (end[:, 1] - height(AXIS)) * 1.30
    end[:, 2] += 4.6 * UNIT
    return [
        *head,
        shoulder,
        section([30.5, 30.5, 31.0, 32.6, 32.4, 30.6, 28.6, 27.0], BODY_SHAPE),
        section(38.5, BODY_SHAPE),
        section(47.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


THROAT, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 6, 11, 12, 13
EYE = dict(d=11.1, y=3.2, radius=2.45 * UNIT)
EYE_RIM = 1.17  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (426, 2), "pectoral": (428, 120), "pelvic": (428, 184), "jaw": (344, 130), "dorsal_1": (2, 184), "dorsal_2": (151, 174),
          "anal": (261, 176), "maxilla": (4, 146), "eye": (4, 4), "mouth": (420, 246), "gills": (410, 246), "lip": (380, 240)}
LIP_LENGTH = 24  # of the strip on which the colour of the lip passes into that of the mouth
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


PELVIC_RAYS = [((0.0, q), tip) for q, tip in zip(np.linspace(1.2, -1.2, 7), [(7.8, 2.6), (11.6, 2.5), (13.2, 1.3), (13.0, -0.5), (11.4, -2.1), (8.8, -3.0), (6.2, -3.0)])]


def fins():
    """The fins in their own planes, in units. For the fins on the midline that plane is (d, y)."""
    # Twelve slender spines, the fourth the longest, falling to a notch before the higher rounded soft part, whose first ray both share.
    bases = np.linspace(34.0, 60.4, 12)
    lengths = [2.6, 4.9, 6.7, 7.3, 7.1, 6.7, 6.2, 5.7, 5.2, 4.8, 4.6, 4.8]
    angles = np.radians(np.linspace(20, 42, 12))
    dorsal_1 = [((b, top(b)), (b + l * np.sin(a), top(b) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    tips = along_contour([(65.4, 16.0), (68.2, 17.8), (71.4, 18.3), (74.6, 17.0), (77.2, 14.2), (78.6, 11.0), (78.6, 8.8), (77.0, 7.0), (75.2, 6.6)], 13)
    dorsal_2 = [((b, top(b)), tuple(t)) for b, t in zip(np.linspace(61.6, 71.0, 13), tips)]
    dorsal_1.append(dorsal_2[0])
    # three spines, eight soft rays
    bases = np.concatenate([[61.2, 62.4, 63.6], np.linspace(64.7, 71.6, 8)])
    tips = np.concatenate([[(62.8, -10.6), (65.4, -12.6), (67.4, -13.1)], along_contour([(69.4, -14.0), (72.6, -14.0), (75.8, -12.4), (78.0, -9.8), (78.2, -7.6), (76.4, -6.1)], 8)])
    anal = [((b, bot(b)), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: broad, its rear edge barely hollow, the corners a little rounded.
    half = along_contour([(97.4, 0.0), (97.7, 3.0), (98.6, 6.4), (99.6, 9.4), (100.0, 11.0), (99.4, 12.0), (97.4, 11.7), (94.4, 10.0), (91.4, 8.2)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((83.7, AXIS + 5.0 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(8.6, 3.4), (11.8, 3.5), (14.0, 2.7), (15.0, 1.1), (14.6, -0.8), (13.0, -2.5), (10.6, -3.6), (7.9, -3.9), (5.6, -3.3)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.7, -1.7, 13), tips)]
    midline = lambda rays: [tuple((p * UNIT, height(q)) for p, q in ray) for ray in rays]
    paired = lambda rays: [tuple((p * UNIT, q * UNIT) for p, q in ray) for ray in rays]
    more = dict(pad=0.012)
    return {
        # set deep, because the back is lower in the version seen from afar
        "dorsal_1": Fin(midline(dorsal_1), [0, 1, 3, 6, 12], embed=0.095, **more),
        "dorsal_2": Fin(midline(dorsal_2), [0, 3, 6, 9, 12], embed=0.04, **more),
        "anal": Fin(midline(anal[::-1]), [0, 2, 5, 8, 10], embed=0.04, **more),
        "caudal": Fin(midline(caudal), [0, 2, 4, 8, 12, 14, 16], embed=0.045, **more),
        "pectoral": Fin(paired(pectoral), [0, 4, 8, 12], embed=0.026, **more),
        "pelvic": Fin(paired(PELVIC_RAYS), [0, 2, 4, 6], embed=0.033, **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = place(30.0, 6.6, -4.0)
PECTORAL_ALONG = unit([0.40, -0.10, 0.91])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = place(33.0, 2.7, -9.4)
PELVIC_ALONG = unit([0.24, -0.62, 0.78])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, 0.95, 0]), PELVIC_ALONG))

# The lower jaw: a trough that closes level with the snout. Ring 0 is again the profile on the plane of
# symmetry. Points: middle of the floor, upper edge of the lip, its roll, side of the chin, its middle.
JAW = [
    [(2.6, 0, -1.5), (0.4, 0, -0.45), (0.0, 0, -1.2), (0.7, 0, -2.2), (2.0, 0, -2.9)],
    [(3.0, 0, -1.9), (2.1, 2.5, -1.1), (1.5, 2.9, -2.0), (2.1, 2.2, -3.1), (3.0, 0, -3.7)],
    [(7.0, 0, -3.9), (6.2, 3.7, -3.0), (6.0, 4.05, -4.0), (6.6, 3.0, -5.0), (7.3, 0, -5.4)],
    [(17.6, 0, -6.6), (17.4, 4.8, -6.1), (17.2, 5.1, -6.4), (17.4, 3.4, -7.2), (16.6, 0, -7.3)],
]
JAW_CENTRES = [float(height((ring[1][2] + ring[4][2]) / 2)) for ring in JAW]
JAW_PIVOT = place(15.0, 0, -6.0)

# The end of the maxilla, which reaches below the front of the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((1.9, 0.5), (2.1, -0.9), 0.005), ((5.6, -1.0), (5.2, -2.8), 0.012), ((9.4, -2.7), (8.7, -4.9), 0.012)]


def wall(loft, d, y):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 5), range(0, 6), sides=(1,)):
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            tri = np.array([points[a], points[b], points[c]])
            matrix = np.array([tri[:, 2], tri[:, 1], np.ones(3)])
            if abs(np.linalg.det(matrix)) > 1e-9:
                weights = np.linalg.solve(matrix, [z(d), height(y), 1])
                if weights.min() > -1e-6:
                    best = max(best, float(weights @ tri[:, 0]))
    return best


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: place(d, 0, (top(d) + bot(d)) / 2)
    model.bone("root", None, place(50, 0, 2.6))
    body = model.bone("body", "root", place(36, 0, 2.6))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", place(34, 0, top(34)))
    model.bone("dorsal_fin_2", "rear", place(61.6, 0, top(61.6)))
    model.bone("anal_fin", "rear", place(61.2, 0, bot(61.2)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    loft.flat[0][0][0] = loft.flat[0][1][0] + 0.8  # keeps the first quad of the forehead convex on the texture
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        level = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, level, float(np.mean([p[2] for p in points])) + (0.08 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < THROAT and k >= LIP and i < THROAT - 1:  # palate; behind it the skin of the throat closes in over the jaw
            if k == LIP:
                a, b = loft.rings[i], loft.rings[i + 1]
                # beside the corner of the mouth a sliver of it shows from below: that one has the colour of the lip
                part = "lip" if i == THROAT - 2 else "mouth"
                uvs = [(LAYOUT["lip"][0] + 1.5 + j % 2, LAYOUT["lip"][1] + 1.5 + j) for j in range(4)] if part == "lip" else patch("mouth")
                mesh.add([p * (side, 1, 1) for p in (a[LIP], b[LIP], b[-1], a[-1])], uvs, outward=(0, -1, -0.3), island=part)
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    # Before the tail fin the flesh is too thin for a gap to show.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.016 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.84, 0.94, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for k in range(0, POINTS - 2, 2):  # half as many faces as the skin over it, whose colours it shows
            corners = [(0, k), (1, k), (1, k + 2), (0, k + 2)]
            for side in (1, -1):
                skin(mesh, [sleeve.rings[a][b] * (side, 1, 1) for a, b in corners], [sleeve.flat[a][b] for a, b in corners], None, side, centre, borrowed=True)

    # Lower jaw.
    chin = Loft([[place(*point) for point in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            # in front it is the lip, which shows from above where the jaw projects beyond the snout
            x, y = LAYOUT["lip"]
            front, back = [(x + 1.5, x + 2.5), (x + 2.5, x + LIP_LENGTH - 1.5)][min(i, 1)]
            lip_uv = [(front, y + 1.5), (back, y + 1.5), (back, y + 4.5), (front, y + 4.5)]
            jaw.add(points, lip_uv if i < 2 else patch("mouth"), outward=(0, 1, 0), island="lip" if i < 2 else "mouth")
        else:
            inside = (0, float(np.mean(JAW_CENTRES[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.06 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, y = at
        # below the lip there is no skin to lie on: the plate hangs straight down from its edge
        skin_at = next(x for x in (wall(loft, d, y + 0.15 * i) for i in range(30)) if x > 0)
        return np.array([skin_at + out, height(y), z(d)]), plate_corner + np.array([(d - MAXILLA[0][0][0]), MAXILLA[0][0][1] - y]) * UNIT * DENSITY, (d, y, 0.0)
    upper = [plate_point(a, 0.7 * out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    plates = [[upper[i], upper[i + 1], lower[i + 1], lower[i]] for i in range(len(MAXILLA) - 1)]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for corners in plates:
            body.add([p * flip for p, _, _ in corners], [uv for _, uv, _ in corners], outward=flip * (1, 0, 0), island="maxilla", attrs=[a for _, _, a in corners], mirrored=side < 0)

    # Eyes: a low six-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 2), (3, 2), (3, 3), (2, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = place(EYE["d"], 0, EYE["y"])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.004) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.019) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    # they take their light from the side that lies up when the fish flops
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=THROAT, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.013)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.017)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it, in hundredths of the length.

BACK_TO_BELLY = ([0.00, 0.10, 0.20, 0.32, 0.46, 0.60, 0.74, 0.87, 1.00],
                 [(84, 78, 56), (98, 91, 65), (128, 120, 88), (172, 161, 114), (198, 187, 146), (208, 200, 168), (214, 208, 187), (227, 221, 203), (233, 227, 211)])
HEAD_TO_THROAT = ([0.00, 0.16, 0.34, 0.52, 0.70, 0.86, 1.00],
                  [(86, 78, 54), (104, 95, 64), (143, 133, 93), (178, 169, 130), (196, 190, 160), (211, 207, 188), (222, 217, 202)])
GOLD = (204, 176, 108)
ICE = (182, 194, 200)
RUST = (150, 82, 40)
AMBER = (176, 106, 44)
DARK = (66, 54, 42)
LIPS = (150, 138, 104)
FIN_ROOT = (134, 117, 82)
FIN = [(150, 132, 94), (166, 147, 112), (172, 153, 123), (166, 146, 122)]
RAY = (106, 86, 62)
WHITE = (220, 224, 222)
SCALE = (5.0, 8.0)  # texels: about 46 scales along the lateral line, each higher than long
RAY_WIDTH = 0.6 / DENSITY


def girths():
    """Length of the skin from the middle of the back to the end of every half ring, in units."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def scattered_scales(seed=3):
    """The scales that carry a spangle, by their numbers in the net: scattered, and hardly ever two side by side, so that each
    stays a spot of its own. Two may touch one above the other, which gives the short upright strokes of the live fish."""
    size = 150
    order = np.argsort(paintkit.cell_random(*np.mgrid[0:size, 0:size], seed), axis=None)
    chosen = np.zeros((size, size), bool)
    for index in order:
        i, j = divmod(int(index), size)
        near = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)]
        if not any(chosen[(i + a) % size, (j + b) % size] for a, b in near):
            chosen[i, j] = True
    # one in four grows into the scale below it
    below = np.roll(chosen & (paintkit.cell_random(*np.mgrid[0:size, 0:size], seed + 1) > 0.75), (1, -1), (0, 1))
    return chosen | below


def on_fish(attrs):
    """The attributes of the skin with x, y and d in hundredths of the length."""
    x, y, along, k, ring, t = (attrs[..., i] for i in range(6))
    return x / UNIT, (y - 0.2) / UNIT + BELLY, (along + LENGTH / 2) / UNIT, k, ring, t


def tail_root(d, y):
    """Colour where the body runs out into the tail fin. The skin of the stalk and the fin both take it
    from here, so that nothing shows where one ends on the other."""
    reach = 5.2 + 0.38 * np.clip(d - JOINTS[2], 0, None)  # the fin spreads, and the colours of the body with it
    share = np.clip(0.5 - (y - AXIS) / (2 * reach), 0, 1)
    colour = ramp(0.14 + 0.60 * share, *BACK_TO_BELLY)
    return mix(colour, FIN_ROOT, step(80.0, 89.0, d + 2.5 * (noise(d * 0.5, y * 0.9, 8) - 0.5)))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = on_fish(attrs)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    # Scales: a net of two crossed families of lines. A scale is the lozenge between them, `u` and `v` grow towards its hind tip.
    u, v = xs / SCALE[0] + ys / SCALE[1], xs / SCALE[0] - ys / SCALE[1]
    iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
    chance, second = paintkit.cell_random(iu, iv, 5), paintkit.cell_random(iu, iv, 6)
    u, v = u - iu, v - iv

    # Ground: olive back, silvery flank with a warm cast, whitish belly.
    colour = ramp(np.clip(t + 0.07 * (noise(d * 0.12, t * 4, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    # broad soft sheens of gold high on the flank and of cool silver lower down keep the silver from turning grey
    sheen = noise(d * 0.13, t * 4.5, 9)
    colour = mix(colour, GOLD, 0.30 * step(0.42, 0.75, sheen) * step(0.10, 0.24, t) * step(0.62, 0.40, t))
    colour = mix(colour, ICE, 0.34 * step(0.50, 0.24, sheen) * step(0.28, 0.42, t) * step(0.86, 0.70, t))
    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.46, 0.62, 0.74, 0.86, 1.0], [0.92, 0.96, 1.0, 1.05, 1.06, 1.04, 1.0, 0.98, 0.98])[..., None]

    # Fine scales: a pale front, a slightly darker hind edge, strongest on the back.
    rim = step(0.66, 0.84, np.maximum(u, v))
    edge = np.interp(t, [0.0, 0.12, 0.3, 0.5, 0.75, 0.9, 1.0], [0.14, 0.26, 0.20, 0.13, 0.10, 0.06, 0.03])
    net = 1 - edge * rim + 0.07 * (chance - 0.5)
    net = 1 + (net - 1) * step(88.0, 84.0, d)
    colour = mix(colour, (236, 236, 228), 0.22 * (chance > 0.76) * step(0.24, 0.40, t) * step(0.95, 0.8, t) * (1 - rim))
    # lateral line, arched like the back
    line_at = np.interp(d, [27, 38, 50, 62, 72, 84], [0.300, 0.285, 0.300, 0.360, 0.440, 0.490])
    net *= 1 - 0.13 * (np.abs(t - line_at) * girth < 0.0055) * (d > 28) * step(84, 81, d)

    # A dark line where fins stand on the body.
    colour *= (1 - 0.20 * (arc < 0.013) * (d > 34) * (d < 71.5) - 0.16 * ((girth - arc) < 0.013) * (d > 61) * (d < 71.5))[..., None]
    colour = mix(colour, tail_root(d, y), step(79.5, 84.0, d)) * net[..., None]

    # The spangles: single scales in rust and amber. They thin out on the belly and grow small on the tail stalk, and on the back sink into the olive.
    spangled = scattered_scales()[iu % 150, iv % 150]
    centre = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5))
    size = np.interp(d, [28, 60, 74, 82], [0.50, 0.50, 0.42, 0.30]) * (0.80 + 0.36 * second)
    core = centre < size
    share = np.interp(t, [0.0, 0.08, 0.22, 0.34, 0.60, 0.72, 0.80], [0.20, 0.38, 0.60, 0.88, 0.88, 0.62, 0.0])
    share *= np.where(second > np.interp(t, [0.56, 0.78], [0.0, 0.75]), 1, 0)
    share *= step(83.5, 80.0, d)
    tone = mix(np.broadcast_to(np.array(RUST, float), colour.shape), AMBER, step(0.45, 0.85, chance))
    tone = mix(tone, (92, 60, 34), step(0.32, 0.12, t))
    colour = mix(colour, tone, share * core * spangled)

    # the last faces of the tail stand upright, unlike those before them: evens out the light where they begin
    even = np.interp(k, [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5], [1.30, 1.20, 1.08, 1.00, 0.92, 0.88, 0.76])
    colour *= (1 + (even - 1) * step(88.0, JOINTS[2], d) * (d > JOINTS[2]))[..., None]
    # Shadow under the gill cover, and the dusky base of the pectoral fin.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (112, 84, 56), 0.55 * step(1.05, 0.65, np.hypot((d - 29.9) / 1.2, (y + 4.0) / 2.6)))
    colour *= (1 - 0.34 * step(0.34, 0.04, behind) * step(1.9, 2.8, k) * step(6.9, 6.2, k))[..., None]

    head = paint_head(mask, x, y, d, k, ring, t, xs, ys)
    # over the nape the skin of the back runs on without an edge
    head = mix(head, colour, step(THROAT + 0.2, GILL_RING - 0.3, ring) * step(2.45, 1.7, k))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.2):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def head_spots():
    """Places and sizes of the round spots of cheek and gill cover: (d, y, radius), scattered but well apart."""
    dice, spots = np.random.default_rng(11), []
    for _ in range(1500):
        d, y = dice.uniform(5.0, 28.3), dice.uniform(-5.6, 9.0)
        low = np.interp(d, [5, 9.5, 14, 20, 28], [0.2, -2.2, -4.4, -5.6, -5.0])
        high = np.interp(d, [5, 14, 20, 28], [2.4, 6.4, 8.4, 9.0])
        if low < y < high and np.hypot(d - EYE["d"], y - EYE["y"]) > 3.9 and np.hypot(d - 6.1, y - 3.2) > 2.3 and all(np.hypot(d - a, y - b) > 2.05 for a, b, _ in spots):
            spots.append((d, y, dice.uniform(0.56, 0.80) * np.interp(d, [5, 12], [0.75, 1])))
    return spots


def paint_head(mask, x, y, d, k, ring, t, xs, ys):
    """Olive crown, silvery cheek and gill cover with a golden shine and round rusty spots."""
    bx, by = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[by, bx], values[by, bx], values)
    bd, bh = block(d), block(y)
    # colour by height above the lower edge of the head, so that the snout is not painted by its own short girth
    low = np.interp(d, [0, 6, 14, 20, 27], [-2.4, -5.0, -6.8, -8.3, -9.8])
    high = np.interp(d, [0, 2.4, 6.3, 15, 18, 22, 26], [1.4, 2.5, 4.9, 9.4, 11.0, 12.9, 14.4])
    fall = np.clip(1 - (y - low) / (high - low), 0, 1)
    fall = fall + 0.10 * (noise(d * 0.26, y * 0.3, 11) - 0.5) - 0.16 * step(9.0, 3.0, d)
    head = ramp(np.clip(fall, 0, 1), *HEAD_TO_THROAT)
    head *= (1 + 0.08 * (noise(bd * 0.8, bh * 0.8 + block(x) * 0.6, 12) - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]

    # a few dim speckles on the crown
    fleck = noise(d * 1.0, x * 1.1, 17)
    head = mix(head, (96, 66, 36), 0.45 * step(0.70, 0.80, fleck) * step(2.6, 2.0, k) * step(5.0, 9.0, d))

    # Relief: the cheek bulges and falls to the preopercle, which has a pale rim and a dark crease behind it.
    behind_edge = ring - THROAT
    side = step(1.9, 2.4, k)
    cheek = (ring < THROAT) * side
    plate = (ring > THROAT + 1) * side
    bulge = step(6.0, 1.0, np.hypot(d - 16.0, (y + 1.5) * 0.9))
    head = mix(head, (222, 214, 182), 0.40 * cheek * bulge)
    sheen = noise(d * 0.34, y * 0.22, 15)
    head = mix(head, GOLD, 0.45 * plate * step(0.42, 0.72, sheen) * step(-5.0, -2.0, y))
    head = mix(head, ICE, 0.35 * plate * step(0.48, 0.25, sheen))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) * UNIT / EYE["radius"]

    # The bluish streak that runs from the lip under the eye across the cheek.
    head = mix(head, (150, 182, 198), 0.60 * line(d, y, [(4.6, 0.1), (8.0, -0.9), (12.5, -1.0), (16.5, 0.2)], 0.22, 0.30) * cheek)
    for sd, sy, radius in head_spots():
        # a ring of points may cross an edge of the bones, never the crease itself
        head = mix(head, RUST if (sd * 7) % 1 < 0.6 else AMBER, 0.86 * step(radius + 0.12, radius - 0.06, np.hypot(d - sd, (y - sy) * 0.92)) * side)

    head = mix(head, (228, 218, 186), 0.40 * step(2.6, 3.3, k) * step(-0.17, -0.09, behind_edge) * (behind_edge < -0.03) * step(5.5, 4.9, k))
    head *= (1 - 0.30 * step(2.5, 3.2, k) * (behind_edge >= -0.03) * (behind_edge < 1.10) * step(5.7, 5.0, k))[..., None]
    # seam between the two bones of the gill cover, the dark skin along its rear edge, folds at the throat
    head *= (1 - 0.12 * plate * line(d, y, [(21.0, -3.8), (24.0, -4.3), (26.6, -4.6)], 0.12))[..., None]
    head = mix(head, (120, 88, 58), 0.55 * step(GILL_RING - 0.17, GILL_RING - 0.08, ring) * step(2.4, 3.0, k) * step(5.6, 4.6, k))
    head *= (1 - 0.10 * step(4.9, 5.3, k) * (ring > THROAT + 1) * step(0.09, 0.04, np.abs(ring - (GILL_RING - 0.45))))[..., None]

    # The eye sits in a dark ring. Two nostrils before it.
    head *= (1 - 0.28 * step(1.42, 1.12, socket) * (k > 1.6))[..., None]
    for place_of in ((7.0, 3.6), (5.3, 2.9)):
        head = mix(head, (44, 38, 28), 0.9 * (np.hypot(d - place_of[0], y - place_of[1]) < 0.33))

    # The upper lip, set off by a groove, and the shadow above the maxilla.
    jaw = ring < THROAT
    lip = jaw * step(3.45, 3.75, k) * step(3.0, 2.0, ring)
    head = mix(head, LIPS, 0.80 * lip)
    head *= (1 - 0.24 * jaw * step(3.05, 3.30, k) * step(3.70, 3.45, k) * step(2.4, 1.6, ring))[..., None]
    away, share = paintkit.polyline_distance(d, y, [upper for upper, _, _ in MAXILLA] + [(9.1, -5.0)])
    head *= (1 - 0.28 * step(0.65, 0.15, away) * step(0.0, 0.22, share) * (k > 2.5))[..., None]
    return head


def paint_jaw(attrs):
    """Olive lip, whitish chin."""
    x, y, d, k, ring, t = on_fish(attrs)
    # the lip shows below the shadow of the cleft; a groove parts it from the chin
    lip = ramp(k, [1.0, 1.2, 1.42, 1.95, 2.15, 2.35, 2.7, 3.2, 4.0], [(84, 72, 52), (120, 108, 78), (158, 146, 112), (166, 155, 122), (150, 139, 108), (134, 122, 94), (184, 174, 146), (206, 198, 176), (218, 212, 196)])
    # behind the corner of the mouth there is no lip, only the cheek running on
    cheek = ramp(k, [1.0, 1.5, 2.1, 2.5, 3.2, 4.0], [(96, 82, 60), (130, 116, 88), (190, 182, 154), (204, 198, 176), (212, 206, 188), (220, 214, 200)])
    colour = mix(lip, cheek, step(7.0, 9.8, d))
    # the two bones of the jaw, with the soft skin of the throat between them
    seam = np.interp(d, [1.5, 4, 7, 14], [0.4, 0.9, 1.5, 2.0])
    colour *= (1 - 0.14 * step(0.30, 0.10, np.abs(x - seam)) * (k > 2.6) * step(1.5, 3.5, d))[..., None]
    colour *= (1 + 0.08 * (noise(d * 0.8, k * 4 + x * 0.4, 7) - 0.5))[..., None]
    return colour


def paint_maxilla(attrs):
    """The bone at the corner of the mouth: olive, brightest along its middle, dark below."""
    d, y = attrs[..., 0], attrs[..., 1]
    upper = np.interp(d, [p[0][0] for p in MAXILLA], [p[0][1] for p in MAXILLA])
    lower = np.interp(d, [p[1][0] for p in MAXILLA], [p[1][1] for p in MAXILLA])
    v = np.clip((upper - y) / (upper - lower), 0, 1)
    colour = ramp(v, [0.06, 0.24, 0.50, 0.78, 0.94], [(130, 118, 84), (154, 143, 106), (180, 170, 134), (164, 153, 118), (112, 98, 70)])
    return colour * (1 + 0.08 * (noise(d * 0.9, y * 0.9, 51) - 0.5))[..., None]


def paint_eye(attrs):
    """Golden iris, dusky above, a bright ring round the pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.8, 0.0, 0.50, 0.85], [(206, 164, 82), (190, 142, 62), (142, 104, 50), (92, 72, 42)])
    colour = np.where((radius < 0.62)[..., None], (228, 188, 98), colour)
    colour = np.where((radius < 0.52)[..., None], (14, 15, 22), colour)
    colour = np.where((radius > 0.90)[..., None], (62, 52, 36), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.20)) < 0.085)[..., None], (232, 236, 240), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=RAY_WIDTH):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def within(p, q, base, tips):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([base, tips[::-1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_spines(m):
    """Slender brown spines before a pale membrane, which is cut in behind each of them and has a dusky edge."""
    colour = ramp(m.along, [0.0, 0.35, 0.72, 1.0], [(150, 132, 94), (180, 163, 126), (186, 169, 138), (150, 127, 104)])
    colour *= (1 + 0.10 * (noise(m.position * 30, m.along * 4, 61) - 0.5) - 0.14 * step(0.18, 0.0, m.along))[..., None]
    spines = (m.ray < np.interp(m.along, [0, 1], [1.0, 0.65]) / DENSITY) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.6, 1.0], [(112, 92, 62), (110, 86, 62), (96, 72, 54)]), colour)
    limit = np.interp(m.across, [0.0, 0.15, 0.55, 0.85, 1.0], [0.97, 0.86, 0.72, 0.74, 0.84])
    limit = np.where(m.cell == m.count - 2, 0.96, limit)
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, seed, stops=FIN, ray=RAY, strength=0.42, branch=0.5, depth=0.015, edge=None):
    """A soft-rayed fin: a membrane shaded from base to edge under rays of another tone, with an edge of its own if asked for."""
    colour = ramp(m.along, [0.0, 0.35, 0.72, 1.0], stops)
    colour *= (1 + 0.09 * (noise(m.position * 26, m.along * 5, seed) - 0.5) - 0.14 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray, strength * (1 - 0.45 * np.clip(m.along, 0, 1)), branch)
    if edge is not None:
        colour = mix(colour, edge, 0.75 * step(0.86, 0.92, m.along))
    return colour, m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_anal(m):
    """Yellowish with a whitish edge. The last rays, which are its foremost, are three short spines."""
    colour, alpha = paint_soft(m, 84, [(168, 150, 104), (186, 162, 102), (182, 160, 110), (176, 160, 124)], (134, 108, 66), 0.45, edge=WHITE)
    spines = (m.ray < 1.0 / DENSITY) & (m.along <= 1.0) & (m.position > 1 - 2.5 / (m.count - 1))
    return np.where(spines[..., None], (150, 128, 84), colour), alpha


def paint_tail_fin(m, p, q):
    """The tail fin, whose first fifth still wears the colours of the body: brown, darker outwards, with a dusky blotch on
    the lower lobe, the mark of the young that many grown fish keep, and a pale lower corner."""
    d, y = (p + 0.0) / UNIT, (q - 0.2) / UNIT + BELLY
    colour, alpha = paint_soft(m, 87, [FIN_ROOT, (146, 125, 90), (150, 126, 96), (158, 124, 94)], strength=0.5)
    blotch = step(1.15, 0.45, np.hypot((d - 95.6) / 4.2, (y - AXIS + 7.4) / 3.6) + 0.25 * (noise(d * 0.7, y * 0.7, 89) - 0.5))
    colour = mix(colour, (78, 66, 56), 0.60 * blotch)
    colour = mix(colour, WHITE, 0.60 * step(0.93, 0.96, m.along) * step(-8.6, -9.8, y - AXIS))
    return mix(tail_root(d, y), colour, step(87.0, 93.0, d + 1.8 * (noise(d * 0.6, y * 1.0, 88) - 0.5))), alpha


def paint_pelvic(m):
    """Pale, with the white spine and edge that catch the eye below a swimming fish."""
    colour, alpha = paint_soft(m, 93, [(214, 204, 174), (212, 201, 170), (212, 204, 180), (216, 211, 198)], (168, 148, 112), 0.45, 0.45, edge=WHITE)
    return mix(colour, WHITE, 0.85 * (m.cell == 0) * step(0.55, 0.40, m.across)), alpha


FIN_PAINTERS = {
    "dorsal_1": lambda m, p, q: paint_spines(m),
    "dorsal_2": lambda m, p, q: paint_soft(m, 81),
    "anal": lambda m, p, q: paint_anal(m),
    "caudal": paint_tail_fin,
    "pectoral": lambda m, p, q: paint_soft(m, 90, [(136, 112, 74), (170, 150, 110), (180, 162, 124), (184, 168, 134)], (124, 100, 66), 0.45, 0.6),
    "pelvic": lambda m, p, q: paint_pelvic(m),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (196, 164, 150)), ("gills", (70, 44, 38))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    px, py = LAYOUT["lip"]
    colour[py:py + PATCH, px:px + LIP_LENGTH] = ramp(np.arange(LIP_LENGTH), [4.0, 13.0], [(150, 138, 112), (196, 164, 150)])
    alpha[py:py + PATCH, px:px + LIP_LENGTH] = True
    # Wide, because the long faces of the far version cut across the dips in the outline, but not up to
    # the fins, whose faces would show it beside their own outline.
    painted = alpha
    colour, alpha = paintkit.bleed(colour, alpha, 6)
    fin_area = paintkit.coverage([face for face in faces if face.island in parts], WIDTH, HEIGHT) > 0
    alpha &= painted | ~paintkit.grow(fin_area, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, fin in parts.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q = mask[box], attrs[box][..., 0], attrs[box][..., 1]
        fin_colour, fin_alpha = FIN_PAINTERS[name](paintkit.FinMap(p, q, fin.rays), p, q)
        if name != "dorsal_1":
            fin_alpha &= within(p, q, fin.inner, fin.rays[:, 1])
        else:  # its foot reaches down into the back, which lies lower in the version seen from afar
            fin_alpha |= within(p, q, fin.inner, fin.rays[:, 0])
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering in midwater: the pectorals scull in turn, soft fins and tail ripple, it breathes.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 1.8, 50), ("tail", 3.2, 100), ("caudal_fin", 5.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 4, l + 80), s * (-7 + 17 * animkit.sine(phase, 4, l)), s * 10 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 4 * animkit.sine(phase, 2, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -4 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising at one length a second: the front hardly swings, the wave grows behind the middle.
    swim = animkit.Clip(0.50, 14)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.2, 55), ("tail", 9.5, 110), ("caudal_fin", 12.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (10 + 3 * animkit.sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (6, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.hold("dorsal_fin_1", "scale", (1, 0.75, 1))
    swim.hold("dorsal_fin_1", "rotation", (-1.5, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 10.5, 55), ("tail", 16.0, 110), ("caudal_fin", 18.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, 0))
        dart.hold(f"pelvic_{side}", "rotation", (18, sign * 10, sign * 5))
    # the fin follows the slope of the back: scaled alone it would lift off behind, so it also turns down
    dart.hold("dorsal_fin_1", "scale", (1, 0.32, 1))
    dart.hold("dorsal_fin_1", "rotation", (-5, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.70, 1))
    dart.hold("dorsal_fin_2", "rotation", (-7, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.1, 28)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.375 + 0.16 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -17), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (8 + 10 * max(0.0, curl(phase))), 0))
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
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(0.6, 0.6, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
