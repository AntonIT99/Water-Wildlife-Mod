"""Red lionfish (Pterois volitans): model, texture and animations.

    python tools/species/red_lionfish.py            writes the three asset files
    python tools/species/red_lionfish.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the tip of the lower
jaw to the edge of the tail fin. All measures below are in per cent of that length: `d` behind the jaw's
tip, `y` above the level of the upper end of the pectoral fin's base, `x` from the plane of symmetry. They
were taken from photographs of living fish from the side, from the front and from above: greatest depth
29 %, width 19 %, tail stalk 9 %, thirteen dorsal spines from 17 to 49 %, the longest 23 % long.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "red_lionfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 64        # texels per unit: a texel is about 1 mm of fish, a pale bar three texels
EYE_DENSITY = 100
LENGTH = 4.8
PERCENT = LENGTH / 100
LEVEL = 1.93        # height of y = 0: the pelvic fins hang far below the belly


def at(d, x, y):
    """A place given in per cent of the length, in units of the model."""
    return np.array([x * PERCENT, LEVEL + y * PERCENT, (d - 50) * PERCENT])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (13.0, 8.9, -11.7, 8.6),
    (18.0, 12.6, -13.0, 9.3),
    (22.0, 14.2, -13.7, 9.5),
    (28.0, 15.0, -14.1, 9.4),
    (34.0, 14.9, -14.0, 8.9),
    (40.0, 13.9, -13.5, 8.1),
    (46.0, 12.2, -12.8, 7.1),
    (52.0, 9.7, -11.8, 5.9),
    (58.0, 6.7, -10.7, 4.7),
    (63.0, 4.0, -9.8, 3.8),
    (67.0, 2.0, -9.2, 3.1),
    (71.0, 0.7, -8.9, 2.4),
    (74.5, 0.3, -8.9, 1.7),
    (80.0, 0.3, -8.9, 1.7),
])
JOINTS = (49.0, 66.0, 74.5)         # body | rear | tail | caudal fin
AXIS = -4.3                         # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back.
FRONT_SHAPE = [(0.34, 0.035), (0.76, 0.175), (1.00, 0.43), (0.95, 0.66), (0.70, 0.86), (0.36, 0.965)]
TAIL_SHAPE = [(0.42, 0.045), (0.80, 0.20), (1.00, 0.45), (0.95, 0.67), (0.72, 0.86), (0.40, 0.965)]
POINTS = 8      # of a half ring
WIDEST = 3      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry. Between the brows (point 2) the forehead is hollow, and it
# drops steeply before the eyes to the low snout. The mouth slants down at more than thirty degrees.
HEAD = [
    [(1.9, 0.0, 1.0), (1.6, 0.0, 0.5), (1.2, 0.0, -0.3), (0.9, 0.0, -1.3), (0.6, 0.0, -2.4), (1.2, 0.0, -3.6), (2.6, 0.0, -3.4), (3.2, 0.0, -3.3)],
    [(3.3, 0.0, 2.9), (3.2, 1.6, 2.8), (2.8, 2.9, 1.7), (2.3, 3.7, -0.5), (1.9, 4.4, -3.1), (2.4, 4.1, -5.0), (3.0, 2.0, -4.3), (3.3, 0.0, -4.1)],
    [(5.9, 0.0, 3.3), (5.9, 1.9, 3.5), (5.7, 3.3, 2.9), (5.3, 5.0, -0.4), (4.9, 6.1, -4.7), (5.3, 5.8, -7.3), (5.6, 2.8, -6.3), (5.9, 0.0, -6.1)],
    # behind the corner of the mouth: the last points are the throat
    [(8.1, 0.0, 5.4), (8.0, 2.0, 6.2), (7.7, 4.1, 6.9), (8.0, 6.4, 1.2), (8.2, 7.6, -4.4), (8.0, 7.0, -8.8), (7.4, 4.0, -9.9), (6.9, 0.0, -10.0)],
    [(12.4, 0.0, 8.3), (12.4, 2.3, 8.9), (12.2, 4.7, 8.4), (12.0, 7.4, 2.6), (12.6, 9.0, -3.6), (12.2, 7.9, -9.0), (11.2, 4.5, -11.3), (10.6, 0.0, -11.5)],
    # the edge of the gill cover, with its blunt point
    [(17.5, 0.0, 12.4), (17.5, 2.8, 11.8), (17.6, 6.4, 9.4), (19.2, 9.1, 4.2), (21.6, 9.9, -1.6), (19.4, 9.1, -8.2), (16.2, 5.0, -12.3), (14.4, 0.0, -12.3)],
]
STEP = (0.0, 0.0, 0.5, 1.0, 1.3, 1.1, 0.5, 0.0)  # how far the gill cover stands out from the shoulder
MOUTH, CROWN, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 5, 9, 11, 12


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([at(d, fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d))) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([at(*point) for point in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.zeros(POINTS)], axis=1) * PERCENT
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 2] += np.array([0.4, 1.2, 2.2, 3.0, 3.0, 2.2, 1.2, 0.4]) * PERCENT
    return [
        *head,
        shoulder,
        section([28, 28, 28, 29, 30, 29, 27, 26], FRONT_SHAPE),
        section(38.5, FRONT_SHAPE),
        section(JOINTS[0], FRONT_SHAPE),
        section(57.5, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


EYE = dict(d=9.9, y=5.0, radius=2.45)
EYE_RIM = 1.16  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * PERCENT * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "pectoral": (250, 2), "spine": (2, 122), "dorsal_2": (178, 122), "anal": (272, 122), "caudal": (354, 122), "pelvic": (160, 196),
          "jaw": (2, 206), "eye": (60, 218), "tentacle": (92, 218), "flap": (120, 218), "crown": (290, 226), "mouth": (504, 246), "gills": (496, 246)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

# The lower jaw: a trough. Points: middle of the floor, upper edge of the lip, its roll, side of the chin, middle of the chin.
JAW = [
    [(1.8, 0.0, -4.2), (0.6, 0.0, -2.9), (0.0, 0.0, -4.2), (0.8, 0.0, -6.1), (1.6, 0.0, -6.8)],
    [(2.8, 0.0, -5.6), (2.0, 3.7, -4.4), (1.6, 4.3, -5.8), (2.5, 3.0, -7.7), (3.3, 0.0, -8.3)],
    [(5.6, 0.0, -7.8), (5.2, 5.3, -7.2), (4.9, 5.9, -8.3), (5.5, 4.0, -9.7), (6.0, 0.0, -10.1)],
    [(9.6, 0.0, -9.0), (9.2, 6.2, -9.0), (9.0, 6.4, -9.5), (9.2, 4.0, -10.3), (9.6, 0.0, -10.7)],
]
JAW_PIVOT = at(8.6, 0, -7.6)
GAPE = 30  # degrees of a strike


# ---------------------------------------------------------------------------------------------
# Fins.

def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    places = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(places, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The soft fins in their own planes. For those on the midline that plane is that of `d` and `y`, in units."""
    place = lambda d, y: ((d - 50) * PERCENT, LEVEL + y * PERCENT)
    tips = along_contour([(60.5, 23.0), (66, 25.2), (71.5, 24.4), (76, 21.0), (78.8, 16.0), (79.2, 10.8), (77.5, 6.6), (74.0, 3.6)], 11)
    dorsal = [(place(b, float(top(b))), place(*t)) for b, t in zip(np.linspace(50.5, 65.5, 11), tips)]
    tips = np.concatenate([[(53.2, -19.0), (56.0, -25.0)], along_contour([(59.6, -29.2), (63.5, -30.6), (68.0, -28.8), (71.6, -24.6), (73.0, -19.4), (72.2, -14.6), (70.0, -11.6)], 8)])
    anal = [(place(b, float(bot(b))), place(*t)) for b, t in zip(np.linspace(50.0, 64.5, 10), tips)]
    half = along_contour([(100, 0), (99.6, 4), (98.2, 8), (95.6, 11.4), (92.0, 13.6), (88.4, 13.8)], 7)
    tips = [(d, AXIS - h) for d, h in half[:0:-1]] + [(d, AXIS + h) for d, h in half]
    caudal = [(place(75.5, AXIS + 4.1 * s), place(*t)) for s, t in zip(np.linspace(-1, 1, 13), tips)]
    # The pelvics lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(24.0, 7.7), (29.4, 6.2), (31.0, 1.4), (29.0, -4.6), (24.0, -8.2), (17.5, -8.4)], 7) * PERCENT
    pelvic = [((0.0, q * PERCENT), tuple(tip)) for q, tip in zip(np.linspace(1.6, -1.6, 7), tips)]
    return {
        "dorsal_2": Fin(dorsal, [0, 3, 6, 8, 10], embed=0.07),
        "anal": Fin(anal[::-1], [0, 3, 6, 9], embed=0.07),
        "caudal": Fin(caudal, [0, 2, 4, 8, 10, 12], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 4, 6], embed=0.08),
    }


PELVIC_ORIGIN = at(20.5, 4.2, -12.3)
PELVIC_ALONG = unit([0.18, -0.68, 0.70])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.42, -0.60, -0.68]), PELVIC_ALONG))

# The thirteen spines of the first dorsal fin: base, length, lean backwards from the vertical, tilt to the side.
# Each is a narrow sheet of its own, turned about its spine and leaning a little to one side, in turn.
SPINES = 13
SPINE_BASE = np.linspace(17.2, 48.5, SPINES)
SPINE_LENGTH = np.array([9.5, 14.5, 19.0, 21.5, 23.0, 23.5, 23.0, 22.0, 21.0, 19.5, 17.5, 14.5, 15.5])
SPINE_LEAN = np.linspace(8, 52, SPINES) + [0, 2.5, -1, 1.5, -2, 2, 0, -2, 2, 0.5, -2, 1, 0]  # no two gaps alike
SPINE_WIDTH = 13  # texels on the texture
SPINE_STATIONS = ((-0.06, 0.034, 0.125), (0.50, 0.034, 0.115), (1.02, 0.030, 0.155))  # share of the length, reach before and behind the spine

# The fourteen rays of a pectoral fin, from the uppermost to the lowest. The upper five are long, stand well apart
# and are free almost from the base; the others are shorter and share a web. Nothing about them is even: neither
# the angles above the horizontal as seen from the front, nor how far they point backwards, nor the lengths.
RAYS = 14
FREE_RAYS = 5
RAY_ANGLE = np.array([51, 41, 26, 15, 2, -8, -15, -26, -32, -43, -49, -60, -66, -76])
RAY_BACK = np.array([0.40, 0.56, 0.42, 0.58, 0.46, 0.56, 0.45, 0.55, 0.44, 0.53, 0.46, 0.50, 0.41, 0.44])
RAY_LENGTH = np.array([2.52, 2.66, 2.36, 2.50, 2.16, 1.96, 1.66, 1.86, 1.50, 1.64, 1.26, 1.42, 1.02, 1.04])
RAY_WEB = np.array([0.24, 0.20, 0.27, 0.22, 0.36, 0.62, 0.98, 0.60, 0.88, 0.52, 0.78, 0.46, 0.62, 0.42])  # how far the web reaches out along a ray
FREE_STATIONS = (0.0, 0.25, 0.52, 0.78, 1.0)
WEB_STATIONS = (0.0, 0.34, 0.70, 1.0)
FREE_REACH = (0.034, 0.060, 0.060, 0.085, 0.085)  # half width of the sheet at the stations
WEB_REACH = (0.034, 0.105, 0.105, 0.080)
FAR_RAYS = (0, 1, 3, 5, 7, 9, 11, 13)
RAY_ROW = 15


def ray_stations(i):
    return (FREE_STATIONS, FREE_REACH) if i < FREE_RAYS else (WEB_STATIONS, WEB_REACH)


def ray_frame(i):
    """Course of one ray of the right pectoral: its points and the direction across it at the stations."""
    def heading(k):
        angle, back = np.radians(np.interp(k, range(RAYS), RAY_ANGLE)), np.interp(k, range(RAYS), RAY_BACK)
        return unit([np.cos(angle), np.sin(angle), back])
    t = i / (RAYS - 1)
    base = at(np.interp(t, [0, 1], [22.0, 20.5]), np.interp(t, [0, 0.5, 1], [8.4, 8.3, 6.6]), np.interp(t, [0, 1], [0.4, -9.8]))
    # The rays bend backwards, the more the further out; the free ones also droop under their own length.
    bend = np.array([-0.10, -0.26, 0.62]) if i < FREE_RAYS else np.array([-0.18, -0.10 + 0.12 * (i % 3 - 1), 0.75])
    points, fine = [base], 12
    for j in range(fine):
        points.append(points[-1] + unit(heading(i) + (j + 0.5) / fine * bend) * RAY_LENGTH[i] / fine)
    course = np.array([[np.interp(s, np.linspace(0, 1, fine + 1), np.array(points)[:, c]) for c in range(3)] for s in ray_stations(i)[0]])
    along = unit(course[1] - course[0])
    across = heading(min(RAYS - 1, i + 0.6)) - heading(max(0, i - 0.6))
    across = unit(across - along * np.dot(across, along))
    normal = np.cross(along, across)
    # The sheets are pleated, so that light and view never meet a board; the slim free rays bear less of it.
    turn = np.radians((10 if i < FREE_RAYS else 24) * (1 if i % 2 else -1))
    return course, np.cos(turn) * across + np.sin(turn) * normal


def ray_row(i):
    """Place of the start of a ray's midline on the texture: a long one shares its row with a short one."""
    x, y = LAYOUT["pectoral"]
    row = i if i < 7 else RAYS - 1 - i
    return np.array([x + 2 + (0 if i < 7 else np.ceil(RAY_LENGTH[row] * DENSITY) + 3), y + RAY_ROW * row + RAY_ROW / 2])


def add_ray(mesh, i, side, mirrored=False, far=False):
    course, across = ray_frame(i)
    stations, reaches = ray_stations(i)
    flip = np.array([side, 1, 1])
    start = ray_row(i)
    wide = 1.0 if not far else 1.5 if i < FREE_RAYS else 1.8
    rows = []
    for j in (0, len(stations) - 1) if far else range(len(stations)):
        s, reach = stations[j], reaches[j] if j or not far else 0.05
        rows.append([((course[j] + wide * w * across) * flip, start + np.array([s * RAY_LENGTH[i], w]) * DENSITY, (s, w, i)) for w in (-reach, reach)])
    for (a, b), (c, e) in zip(rows, rows[1:]):
        quad = [a, c, e, b]
        mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(0.2 * side, 1, 0), island="pectoral", attrs=[k for _, _, k in quad], mirrored=mirrored)


def add_spine(mesh, i, stations, mirrored=False, wide=1.0):
    lean, sway = np.radians(SPINE_LEAN[i]), (1 if i % 2 else -1)
    length = SPINE_LENGTH[i] * PERCENT
    base = at(SPINE_BASE[i], 0, float(top(SPINE_BASE[i])))
    x, y = LAYOUT["spine"]
    rows = []
    for j in stations:
        s, before, behind = SPINE_STATIONS[j]
        bent = lean + 0.22 * (s - 0.5)  # a spine curves a little backwards
        point = base + s * length * np.array([0.13 * sway * max(s, 0) * (0.5 + 0.5 * (i % 3)), np.cos(bent), np.sin(bent)])
        back = unit([0.50 * sway, -np.sin(bent), np.cos(bent)])
        rows.append([(point + wide * w * back, (x + SPINE_WIDTH * i + 0.5 + (w + 0.034) * DENSITY, y + 2 + (1.02 - s) * length * DENSITY), (s, w, i)) for w in (-before, behind)])
    for (a, b), (c, e) in zip(rows, rows[1:]):
        quad = [a, b, e, c]
        mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(0.001, 1, 0), island="spine", attrs=[k for _, _, k in quad], mirrored=mirrored)


def add_pelvic(mesh, fin, side):
    """The fan of a pelvic fin, hollow like a hand: its middle lies further out than its edges."""
    normal = unit(np.cross(PELVIC_ALONG, PELVIC_ACROSS))
    normal = normal if normal[0] > 0 else -normal
    flip = np.array([side, 1, 1])
    for quad in fin.quads():
        points = [(PELVIC_ORIGIN + p * PELVIC_ALONG + q * PELVIC_ACROSS + (0.16 * p - 0.9 * q * q) * normal) * flip for p, q in quad]
        mesh.add(points, [fin.pixel(pq, DENSITY, LAYOUT["pelvic"]) for pq in quad], outward=(side, 0.3, 0), island="pelvic", attrs=[tuple(pq) for pq in quad], mirrored=side < 0)


def crown_uv(loft, i, k):
    """Place on the texture of a point of the forehead, which has a patch of its own: `d` alone would squeeze
    its steep front, and the lines that run down it would turn into steps."""
    lines = np.stack(loft.rings)
    way = np.sum(np.linalg.norm(np.diff(lines[:i + 1, 0], axis=0), axis=1))
    side = np.sum(np.linalg.norm(np.diff(lines[i, :k + 1, :2], axis=0), axis=1))
    return np.array(LAYOUT["crown"]) + np.array([way, side]) * DENSITY


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.unseen = []
    middle = lambda d: at(d, 0, float((top(d) + bot(d)) / 2))
    model.bone("root", None, (0, LEVEL, 0))
    body = model.bone("body", "root", at(32, 0, 0))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", at(17.2, 0, float(top(17.2))))
    model.bone("dorsal_fin_2", "rear", at(50.5, 0, float(top(50.5))))
    model.bone("anal_fin", "rear", at(50, 0, float(bot(50))))
    pectoral = np.mean([ray_frame(i)[0][0] for i in (0, RAYS - 1)], axis=0)
    for name, origin in (("pectoral", pectoral), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.15 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        elif i < CROWN and k < 2:
            uvs = [crown_uv(loft, a, b) for a, b in ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1))]
            mesh.add(points, uvs, inside=axis(i, points), island="crown", attrs=attrs, mirrored=side < 0)
            if side > 0:                # seen from afar it shows its place on the skin
                model.unseen.append(Face(points, [uv + corner for uv in flat], "skin", attrs))
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[at(*point) for point in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    centres = [(ring[1][2] + ring[4][2]) / 2 * PERCENT + LEVEL for ring in JAW]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean(centres[i:i + 2])), float(np.mean([p[2] for p in points])) + (0.1 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Eyes: a low six-sided dome on the flat under the brow, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 2), (4, 2), (4, 3), (3, 3))])
    if normal[0] < 0:
        normal = -normal
    spot = at(EYE["d"], 0, EYE["y"])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2
    radius = EYE["radius"] * PERCENT

    def eye_point(share, angle, height):
        r = share * radius
        offset = r * np.cos(angle) * back + r * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * r * np.array([np.cos(angle), -np.sin(angle)]), (share * np.cos(angle), share * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(0.66, a, 0.045) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # The tentacles over the eyes, and the skin flaps at the corner of the mouth and on the cheek.
    def sheet(island, slot, rows, side):
        """A strip of skin through pairs of points; `slot` is where it lies on the texture."""
        flip, x, y = np.array([side, 1, 1]), LAYOUT[island][0] + slot[0], LAYOUT[island][1] + slot[1]
        width, height = slot[2], slot[3]
        for j, ((a, b), (c, e)) in enumerate(zip(rows, rows[1:])):
            low, high = j / (len(rows) - 1), (j + 1) / (len(rows) - 1)
            corners = [(a, 0, low), (b, 1, low), (e, 1, high), (c, 0, high)]
            body.add([at(*p) * flip for p, _, _ in corners], [(x + u * width, y + v * height) for _, u, v in corners], outward=(side, 0.4, 0.001),
                     island=island, attrs=[(u, v, slot[4]) for _, u, v in corners], mirrored=side < 0)

    for side in (1, -1):
        sheet("tentacle", (0, 0, 9, 28, 0), [((8.6, 5.0, 6.8), (10.0, 3.6, 7.4)), ((7.8, 6.9, 11.6), (9.6, 5.1, 12.2)), ((7.4, 9.0, 16.2), (9.4, 7.0, 17.0))], side)
        sheet("flap", (0, 0, 11, 14, 1), [((6.0, 6.1, -7.0), (8.8, 7.4, -7.4)), ((7.0, 7.6, -12.0), (10.2, 8.4, -11.6))], side)
        sheet("flap", (14, 0, 9, 11, 2), [((12.2, 8.6, -7.2), (14.6, 8.9, -7.0)), ((13.2, 9.4, -11.2), (15.8, 9.8, -10.4))], side)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for i in range(SPINES):
        add_spine(model.mesh("dorsal_fin_1"), i, (0, 1, 2))
    for name, side in (("right", 1), ("left", -1)):
        add_pelvic(model.mesh(f"pelvic_{name}"), parts["pelvic"], side)
        for i in range(RAYS):
            add_ray(model.mesh(f"pectoral_{name}"), i, side, mirrored=side < 0)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH, lip=LIP, eye=[eye_point(EYE_RIM, a, 0.03)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "tentacle"), without=("jaw",), tolerance=0.02)
    # From afar every other spine and ray is enough, each one straight strip but twice as wide.
    spines = model.far["dorsal_fin_1"] = Mesh()
    for i in range(1, SPINES, 2):
        add_spine(spines, i, (0, 2), mirrored=True, wide=1.8)
    for name, side in (("right", 1), ("left", -1)):
        far = model.far[f"pectoral_{name}"] = Mesh()
        for i in FAR_RAYS:
            add_ray(far, i, side, mirrored=True, far=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

CREAM = (255, 236, 206)
CREAM_LOW = (250, 222, 190)
MAROON = (92, 26, 24)      # edges of the wide bars
RED = (142, 50, 32)         # their middle
THIN = (164, 74, 50)        # the line between two pale bars
DARK = (66, 18, 20)


def bars(c, seed=0):
    """The bars of the trunk by the place `c` where they start on the back: strength of the pale ones, and how
    far inside a wide dark one a texel lies. A period is one wide bar and a pair of pale ones, with a thin
    line between them that is missing here and there."""
    phase = np.interp(c, [12, 20, 32, 50, 66, 78], [0.0, 1.55, 3.75, 7.2, 10.7, 13.7])
    index, f = np.floor(phase), phase - np.floor(phase)
    period = np.interp(c, [12, 26, 41, 58, 78], [5.2, 5.45, 5.2, 4.85, 4.0])  # per cent of the length
    lone = paintkit.cell_random(index, 0 * index, 7 + seed) < 0.22
    wide = np.where(lone, 0.62, 0.46 + 0.06 * paintkit.cell_random(index, 0 * index, 9 + seed))
    edge = lambda x, soft=0.16: step(-soft, soft, x * period)
    pale = edge(f - wide) * edge(1.0 - f)
    middle = (wide + 1) / 2
    line = edge(f - (middle - 0.062)) * edge((middle + 0.062) - f) * ~lone
    return pale, line, np.clip(np.minimum(f, wide - f) / (wide / 2), 0, 1) * (f < wide)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring, in per cent."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()]) / PERCENT


def origin_of(d, y):
    """Where on the back the bar starts that passes a place on the flank. On the snout the lines run down and
    forward, under the eye straight down, behind it slanting backwards, and towards the tail upright again."""
    slant = lambda c: np.interp(c, [0, 5, 9, 13, 18, 26, 36, 48, 62, 78], [-1.0, -2.2, -0.4, 3.0, 6.2, 6.4, 3.6, 0.8, -0.8, 0.0])
    c = d
    for _ in range(12):
        height = np.clip((np.interp(c, [0, 6, 9, 13, 18, 28, 46, 67, 78], [2, 5, 8, 9, 12.6, 15, 12.2, 2, 0.3]) - y) / 26, 0, 1.1)
        c = 0.5 * c + 0.5 * (d - slant(c) * height ** 1.15)
    return c


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth                    # distance from the middle of the back along the skin
    x, y, d = x / PERCENT, (y - LEVEL) / PERCENT, d / PERCENT + 50
    c = origin_of(d, y)
    c = c + 0.9 * (noise(d * 0.30, y * 0.22, 1) - 0.5) + 0.5 * (noise(d * 0.7, y * 0.55, 2) - 0.5)
    pale, line, deep = bars(c)

    # Behind the gill cover the bars of the breast turn and run back to the base of the pectoral fin.
    breast = (ring > GILL_RING) & (y < -0.5) & (d < 27.5 + 0.2 * (y + 8))
    pb, lb, db = bars(25 + 1.15 * (arc - 20.5 - 0.10 * (d - 20)) + 0.5 * (noise(d * 0.4, y * 0.4, 4) - 0.5), 3)
    pale, line, deep = (np.where(breast, a, b) for a, b in ((pb, pale), (lb, line), (db, deep)))

    dark = mix(np.array(np.broadcast_to(MAROON, (*mask.shape, 3)), float), RED, step(0.15, 0.75, deep))
    dark *= (1 + 0.10 * (paintkit.cell_random(np.floor(d * 1.55), np.floor(y * 1.55 + np.floor(d * 1.55) % 2 * 0.5), 5) - 0.5))[..., None]
    light = mix(np.array(np.broadcast_to(CREAM, (*mask.shape, 3)), float), CREAM_LOW, step(0.45, 0.95, t))
    colour = mix(dark, light, pale)
    colour = mix(colour, THIN, 0.85 * line)

    head = paint_head(mask, x, y, d, k, ring, t, c)
    colour = np.where((ring <= GILL_RING)[..., None], head, colour)

    # Form, painted softly and the same on both sides.
    colour *= np.interp(k, [0.0, 0.9, 1.9, 2.1, 2.9, 3.1, 4.0, 5.0, 6.0, 7.0], [0.86, 0.93, 0.99, 1.02, 1.04, 1.08, 1.10, 1.06, 1.00, 0.95])[..., None]
    # the black spot behind the gill cover, over the pectoral fin
    spot = step(1.15, 0.8, np.hypot((d - 24.6) / 2.3, (y - 2.6) / 1.7)) * (ring > GILL_RING)
    colour = mix(colour, DARK, 0.92 * spot)
    # shadow under the gill cover and where fins stand on the body
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.45 * step(0.16, 0.0, behind) * (behind >= 0) * step(1.6, 2.6, k) * step(6.6, 5.8, k))[..., None]
    colour = mix(colour, MAROON, 0.55 * (arc < 0.6) * (d > 17) * (d < 66))
    # the last dark bar lies on the root of the tail fin
    colour = mix(colour, MAROON, 0.9 * step(74.2, 74.6, d) * step(76.4, 76.0, d))
    return mix(colour, (232, 190, 160), step(76.0, 76.5, d))


def lines_on(phase, share=0.5, soft=0.09):
    """Alternating stripes: strength of the pale ones, `share` of each period."""
    f = phase - np.floor(phase)
    return step(-soft, soft, f - (1 - share)) * step(-soft, soft, 1 - f) + step(soft, 0, f) * 0.5


def paint_head(mask, x, y, d, k, ring, t, c):
    """Finer lines than on the trunk. They radiate from the eye, and run lengthwise over the hollow forehead."""
    phase = np.interp(c, [0, 6, 10, 13, 17, 22, 26], [0.0, 3.3, 5.4, 6.7, 8.5, 10.7, 12.5])
    pale = lines_on(phase, 0.52)
    over = (k < 1.98) & (ring < 3.75)   # forehead and snout from above
    pale = np.where(over, lines_on(np.abs(x) / 2.5 + 0.74, 0.50), pale)
    deep = mix(np.array(np.broadcast_to(MAROON, (*mask.shape, 3)), float), RED, 0.35 + 0.5 * noise(d * 0.5, y * 0.5, 12))
    light = mix(np.array(np.broadcast_to(CREAM, (*mask.shape, 3)), float), (252, 208, 178), 0.8 * step(9, 2, d) * step(4, -4, y))
    head = mix(deep, light, pale)
    # one dark bar runs through the eye down over the cheek
    away = np.abs(d - np.interp(y, [-9, -4, 2, 8], [11.4, 10.7, 10.0, 9.8]))
    head = mix(head, DARK, 0.85 * step(1.1, 0.75, away) * (y < 3.4) * (y > -8.2) * (k > 2))
    head = mix(head, light, 0.80 * step(0.75, 0.45, np.abs(away - 1.6)) * (y < 3.4) * (y > -8.2) * (k > 2))
    # the socket
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, DARK, 0.65 * step(1.42, 1.18, socket) * (k > 1.7))
    # the preopercle: a crease along the hind edge of the cheek, with a pale rim before it
    crease = np.interp(y, [-10.5, -7, -3, 2, 6], [12.6, 15.0, 16.2, 15.6, 14.6])
    lower = step(5.5, 3.0, y) * (k > 2) * (k < 6.4)
    head *= (1 - 0.28 * lower * step(0.75, 0.25, np.abs(d - crease)))[..., None]
    # the pale skin along the edge of the gill cover
    rim = step(GILL_RING - 0.17, GILL_RING - 0.11, ring) * step(2.6, 3.2, k)
    head = mix(head, (244, 190, 160), 0.80 * rim)
    # the upper lip: rosy, with a dark crease above it
    jaw = ring < MOUTH
    lip = jaw * step(3.75, 4.0, k) * step(2.95, 2.6, ring)
    lip_lines = lines_on(ring * 2.2 + 0.4 * noise(d, y, 13), 0.62)
    head = mix(head, mix(np.array(np.broadcast_to((186, 84, 62), (*mask.shape, 3)), float), (250, 200, 172), lip_lines), 0.92 * lip)
    head = mix(head, MAROON, 0.60 * jaw * step(0.30, 0.10, np.abs(k - 3.75)) * step(2.95, 2.6, ring))
    # nostril
    return mix(head, DARK, 0.9 * (np.hypot(d - 4.3, y - 1.7) < 0.55) * (k > 1.5))


def paint_jaw(attrs):
    """Rosy lip, cream chin with thin lines that run back along it."""
    d, y, k = attrs[..., 2] / PERCENT + 50, (attrs[..., 1] - LEVEL) / PERCENT, attrs[..., 3]
    ring = attrs[..., 4]
    pale = lines_on(d * 0.42 + 0.35 * (k - 2) + 0.4 * noise(d * 0.6, k * 2, 21), 0.60)
    colour = mix(np.array(np.broadcast_to((176, 70, 48), (*d.shape, 3)), float), CREAM_LOW, pale)
    lip = mix(np.array(np.broadcast_to((186, 84, 62), (*d.shape, 3)), float), (250, 200, 172), lines_on(ring * 2.2 + 0.3, 0.62))
    colour = mix(colour, lip, step(2.2, 1.95, k))
    return colour * np.interp(k, [1.0, 1.5, 2.0, 2.2, 3.0, 4.0], [0.96, 1.05, 0.98, 0.84, 1.02, 0.96])[..., None]


def paint_eye(attrs):
    """Dark, large pupil in a pale ring that the bar through the eye interrupts, one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = np.array(np.broadcast_to((244, 226, 200), (*a.shape, 3)), float)
    colour = mix(colour, (112, 40, 30), 0.9 * (np.abs(np.abs(a) - 0.05) < 0.30) + 0.0)
    colour = np.where((radius < 0.66)[..., None], (206, 150, 84), colour)
    colour = np.where((radius < 0.56)[..., None], (14, 12, 22), colour)
    colour = np.where((radius > 0.90)[..., None], (60, 18, 20), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.10)[..., None], (240, 244, 244), colour)
    return colour, radius <= 1.02


def bands(length, first, period, share, soft=0.022):
    """Bands across a ray or spine by the distance from its base in units: strength of the dark ones."""
    f = (length - first) / period
    f = (f - np.floor(f)) * period
    return step(-soft, soft, f) * step(soft, -soft, f - share * period) + step(-soft, 0, f - period) * 0.5


def paint_rays(attrs):
    """The ribbons of the pectoral fin: bands of dark red-brown and cream, more red towards the tips. The upper ones
    are slim shafts with a flag at the tip; the lower ones share a dark web with pale rays and a ragged edge."""
    s, w, i = attrs[..., 0], attrs[..., 1], np.clip(np.rint(attrs[..., 2]).astype(int), 0, RAYS - 1)
    length, free = s * RAY_LENGTH[i], i < FREE_RAYS
    chance = paintkit.cell_random(i, 0 * i, 51)
    # The bands of neighbours do not meet, or they would join into rings around the fish.
    dark = np.where(free, bands(length, 0.30 + 0.22 * chance, 0.36, 0.52), bands(length, 0.62 + 0.30 * chance, 0.38 + 0.08 * paintkit.cell_random(i, 0 * i, 52), 0.52))
    red = mix(np.array(np.broadcast_to((112, 28, 24), (*s.shape, 3)), float), (178, 52, 30), step(0.45, 0.95, s))
    pale = mix(np.array(np.broadcast_to((236, 202, 170), (*s.shape, 3)), float), CREAM, step(0.25, 0.6, s))
    colour = mix(pale, red, dark)
    # the flag of a free ray: thin reddish skin behind the shaft
    flag = free & (w > 0.022)
    colour = np.where(flag[..., None], mix(colour, (206, 112, 80), 0.50), colour)

    # The web reaches out along the ray, hangs back between two rays and is frayed.
    frayed = 0.22 * (paintkit.cell_random(np.floor(w * DENSITY / 2).astype(int), i, 53) - 0.5)
    edge = RAY_WEB[i] + np.where(free, 0.0, frayed - 3.4 * np.maximum(np.abs(w) - 0.02, 0))
    web = step(0.03, -0.03, length - edge)
    line = np.abs(w) < np.interp(length, [0.0, 0.3], [0.009, 0.013])
    colour = mix(colour, mix(np.array(np.broadcast_to((84, 22, 24), (*s.shape, 3)), float), (224, 158, 126), 0.90 * line), web)
    # the ray itself, a stiff rib along the ribbon
    rib = (np.abs(w) < 0.017) & (web < 0.1) & ~free
    colour = np.where(rib[..., None], colour * np.where(dark > 0.5, 0.74, 0.90)[..., None], colour)

    slim = np.interp(s, [0, 0.55, 0.80, 0.93, 1.0], [0.030, 0.026, 0.030, 0.030, 0.012])
    broad = np.interp(s, [0, 0.55, 0.72, 0.86, 0.95, 1.0], [0.030, 0.026, 0.042, 0.074, 0.060, 0.016])
    before = np.where(free, slim, np.interp(s, [0, 0.75, 0.93, 1.0], [0.032, 0.034, 0.030, 0.012]))
    behind = np.where(free, broad, np.interp(s, [0, 0.5, 0.80, 0.93, 1.0], [0.032, 0.036, 0.056, 0.046, 0.014]))
    return colour, ((w > -before) & (w < behind) | (length < edge)) & (s <= 0.995)


def paint_spines(attrs):
    """Quills: a strong spine in front, banded, and behind it a narrow strip of skin that widens to a pale flag."""
    s, w, i = attrs[..., 0], attrs[..., 1], np.rint(attrs[..., 2]).astype(int)
    full = SPINE_LENGTH[np.clip(i, 0, SPINES - 1)] * PERCENT
    dark = bands(s * full + 0.02 * paintkit.cell_random(i, 0 * i, 61), 0.13, 0.205, 0.50) * step(0.93, 0.88, s)
    colour = mix(np.array(np.broadcast_to(CREAM, (*s.shape, 3)), float), (118, 32, 24), dark)
    skin = w > 0.012
    colour = np.where((skin & (dark < 0.5))[..., None], colour * (0.96, 0.90, 0.86), colour)
    colour = np.where((skin & (dark >= 0.5))[..., None], mix(colour, (164, 66, 44), 0.55), colour)
    colour = mix(colour, (255, 214, 192), 0.8 * step(0.86, 0.95, s) * skin)
    colour = mix(colour, MAROON, 0.85 * step(0.13, 0.05, s))
    behind = np.interp(s * full, [0.0, 0.10, 0.20], [0.125, 0.080, 0.036]) + np.interp(s, [0.45, 0.80, 0.93, 1.0], [0.0, 0.022, 0.080, 0.030])
    return colour, (w > -0.024) & (w < behind) & (s <= 1.0)


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_clear(m, p, q, fin, seed, rows, root=0.20):
    """A clear fin: pale rays with rows of dark spots. The clear skin between them is a pale, bluish web on the
    inner half, which holds the fin together when it is small on the screen, and cut out beyond."""
    colour = np.array(np.broadcast_to((255, 250, 244), (*p.shape, 3)), float)
    colour = mix(colour, (206, 152, 124), 0.8 * step(root + 0.10, 0.02, m.along))
    near = np.rint(m.cell + m.across).astype(int)
    size = np.hypot(fin.rays[:, 1, 0] - fin.rays[:, 0, 0], fin.rays[:, 1, 1] - fin.rays[:, 0, 1])[np.clip(near, 0, m.count - 1)]
    place = m.along * rows + 0.30 * (near % 2) + 0.22 * paintkit.cell_random(near, 0 * near, seed)
    off = np.abs(place - np.floor(place) - 0.5) * size / rows
    spot = (off < 0.024) & (m.ray < 0.030) & (m.along > 0.06) & (m.along < 0.97) & (m.gap > 0.045)
    colour = np.where(spot[..., None], (70, 22, 22), colour)
    ray = m.ray < 0.0165
    skin = ~(ray | spot)
    colour = np.where(skin[..., None], mix(colour, (172, 176, 190), 0.80 * step(0.5 * root, root + 0.12, m.along)), colour)
    alpha = ray | spot | (m.along < 0.56 - 0.12 * np.sin(np.pi * m.across))
    return colour, alpha & (m.along <= 1.0)


def paint_pelvic(m, p, q, fin):
    """Dark fan, nearly black between the rays, with pale spots on them and a pale leading edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(112, 36, 28), (84, 26, 26), (68, 20, 24), (96, 32, 30)])
    near = np.rint(m.cell + m.across).astype(int)
    place = m.along * 5 + 0.4 * (near % 2) + 0.25 * paintkit.cell_random(near, 0 * near, 71)
    spot = (np.abs(place - np.floor(place) - 0.5) < 0.24) & (m.ray < 0.022) & (m.along > 0.10)
    colour = np.where(spot[..., None], CREAM_LOW, colour)
    return colour, m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_tentacle(attrs):
    """A banded stalk with a leaf at its end."""
    u, v = attrs[..., 0], attrs[..., 1]
    dark = bands(v, 0.0, 0.20, 0.5, 0.02)
    colour = mix(np.array(np.broadcast_to((240, 196, 150), (*u.shape, 3)), float), (104, 32, 26), dark)
    half = np.interp(v, [0, 0.10, 0.45, 0.60, 0.80, 0.94, 1.0], [0.42, 0.20, 0.17, 0.34, 0.46, 0.32, 0.10])
    return colour, np.abs(u - 0.5) < half


def paint_flap(attrs):
    """Frayed, pale skin with dark specks."""
    u, v = attrs[..., 0], attrs[..., 1]
    colour = np.array(np.broadcast_to((252, 214, 178), (*u.shape, 3)), float)
    colour = mix(colour, (150, 56, 38), 0.85 * (noise(u * 5, v * 6, 81) > 0.60))
    half = np.interp(v, [0, 0.2, 0.6, 0.85, 1.0], [0.36, 0.40, 0.48, 0.40, 0.22]) - 0.12 * (np.floor(v * 7) % 2) * (v > 0.25)
    return colour, np.abs(u - 0.5) < half


FIN_PAINTERS = {
    "dorsal_2": lambda m, p, q, fin: paint_clear(m, p, q, fin, 31, 5),
    "anal": lambda m, p, q, fin: paint_clear(m, p, q, fin, 32, 4),
    "caudal": lambda m, p, q, fin: paint_clear(m, p, q, fin, 33, 5, 0.08),
    "pelvic": paint_pelvic,
}


def paint(model, parts):
    faces = model.faces() + model.unseen
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("crown", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (206, 112, 96)), ("gills", (84, 24, 22))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in (("eye", paint_eye), ("pectoral", paint_rays), ("spine", paint_spines), ("tentacle", paint_tentacle), ("flap", paint_flap)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        part, solid = painter(attrs)
        colour[mask], alpha[mask] = part[mask], solid[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q, fin = attrs[..., 0], attrs[..., 1], parts[name]
        part, solid = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        colour[mask], alpha[mask] = part[mask], (solid & within(p, q, fin))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering: hardly anything moves but the great fans, which rise and sink in turn, and the soft fins behind.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 1.0, 50), ("tail", 1.8, 100), ("caudal_fin", 3.5, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 70)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l + 60), s * 6 * animkit.sine(phase, 1, l), s * (2 + 9 * animkit.sine(phase, 1, l + 90))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 1, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (0.8 * animkit.sine(phase, 1, 40), 0, 1.2 * animkit.sine(phase, 1, 130)))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 2.0 * animkit.sine(phase, 2, 0), 3.5 * animkit.sine(phase, 2, 80)))
    idle.rotate("anal_fin", lambda phase: (0, 2.0 * animkit.sine(phase, 2, 120), -3.5 * animkit.sine(phase, 2, 200)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Gliding: one soft beat a second from the anal fin backwards, the fans spread and swaying.
    swim = animkit.Clip(1.0, 20)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 4.5, 55), ("tail", 7.0, 110), ("caudal_fin", 9.5, 170)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 40)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 1, l + 60), s * (8 + 3 * animkit.sine(phase, 1, l)), s * 5 * animkit.sine(phase, 1, l + 90)))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (10, 0, s * 3 * animkit.sine(phase, 1, 60)))
    swim.hold("dorsal_fin_1", "rotation", (-2, 0, 0))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 0, 3 * animkit.sine(phase, 1, 160)))
    swim.rotate("anal_fin", lambda phase: (0, 0, -3 * animkit.sine(phase, 1, 160)))
    clips["swim"] = swim

    # Fleeing: four and a half beats a second. One bone carries a whole fan, so closing it needs its scale:
    # flat against the flank, lower and a little longer.
    dart = animkit.Clip(0.22, 11)
    animkit.yaw_wave(dart, [("body", -3.6, 0), ("rear", 11.0, 55), ("tail", 15.0, 110), ("caudal_fin", 18.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "scale", (0.21, 0.42, 1.12))
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 9, 0))
        dart.hold(f"pectoral_{side}", "position", (-sign * 0.09, 0, 0))  # clear of the broad shoulder
        dart.hold(f"pelvic_{side}", "scale", (0.6, 0.55, 1.1))
        dart.hold(f"pelvic_{side}", "rotation", (32, 0, 0))
    dart.hold("dorsal_fin_1", "scale", (0.8, 0.50, 1.08))
    dart.hold("dorsal_fin_1", "rotation", (-5, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.80, 1))
    dart.hold("dorsal_fin_2", "rotation", (-3, 0, 0))
    dart.hold("anal_fin", "scale", (1, 0.80, 1))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a pause.
    flop = animkit.Clip(1.2, 30)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.62 - LEVEL + 0.25 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -14), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.08, 0.8, 1.1))   # it lies under the fish
    flop.hold("pelvic_left", "scale", (0.4, 0.9, 1))
    flop.hold("pectoral_right", "scale", (0.35, 0.8, 1.1))
    flop.rotate("pectoral_right", lambda phase: (0, 6 - 10 * max(0.0, curl(phase)), 0))
    flop.hold("dorsal_fin_1", "scale", (1, 0.75, 1))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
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
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
