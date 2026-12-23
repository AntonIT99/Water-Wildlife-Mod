"""Australian salmon, kahawai (Arripis trutta): model, texture and animations.

    python tools/species/australian_salmon.py            writes the three asset files
    python tools/species/australian_salmon.py --layout   writes a texture that shows the layout instead

A perch-like fish of the open coast in the shape of a salmon. An adult of 47 cm total length at real size: 16 units
to the block, so 7.52 units from the tip of the lower jaw to the tips of the tail.

Everything on the midline is given in percent of the total length, as measured on photographs of living fish in a
shoal and of fish just caught, taken from the side: `d` behind the tip of the jaw, `h` above the axis from there to
the middle of the tail. `z(d)` and `y(h)` turn them into units. Head 23 %, greatest depth 23.6 %, tail stalk 6.6 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "australian_salmon"
WIDTH, HEIGHT = 512, 352
DENSITY = 72        # texels per unit: a texel is about nine tenths of a millimetre of fish
EYE_DENSITY = 110
LENGTH = 7.52
P = LENGTH / 100    # one percent of the length, in units
BELLY = 11.0        # how far the belly hangs below the axis


def z(d):
    return np.asarray(d, float) * P - LENGTH / 2


def y(h):
    return 0.2 + (np.asarray(h, float) + BELLY) * P


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: back, belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (20.0, 10.6, -9.45, 6.10),
    (23.0, 11.35, -10.05, 6.50),
    (28.0, 12.15, -10.65, 6.95),
    (33.0, 12.55, -10.95, 7.15),
    (39.0, 12.55, -11.00, 7.15),
    (49.0, 11.55, -10.45, 6.65),
    (61.5, 8.75, -8.55, 5.10),
    (74.0, 5.00, -4.50, 2.95),
    (80.0, 3.65, -3.30, 1.95),
    (86.0, 3.45, -3.25, 1.10),
    (92.0, 3.45, -3.25, 1.10),
])
JOINTS = (49.0, 74.0, 86.0)         # body | rear | tail | caudal fin
AXIS = 0.1                          # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. A thick oval, hardly compressed, with a round back.
BODY_SHAPE = [(0.43, 0.030), (0.78, 0.130), (0.970, 0.295), (1.00, 0.49), (0.88, 0.72), (0.52, 0.930)]
TAIL_SHAPE = [(0.47, 0.045), (0.80, 0.160), (0.97, 0.320), (1.00, 0.50), (0.92, 0.70), (0.58, 0.900)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored; on the upper jaw this point is the lip
LIP = 4

# The head, ring by ring: d, half width and h of every point, all in percent. On rings 0 and 1, the upper jaw, the
# points after the lip are the palate. Between points 3 and 4 lies the flat that carries the eye.
HEAD = [
    [(0.30, 0.0, 0.95), (0.38, 0.80, 0.90), (0.62, 1.42, 0.70), (0.95, 1.82, 0.34), (1.20, 2.02, -0.20),
     (1.20, 1.35, -0.18), (0.80, 0.68, -0.15), (0.65, 0.0, -0.15)],
    [(2.40, 0.0, 2.75), (2.42, 1.22, 2.65), (2.50, 2.12, 2.22), (2.70, 2.62, 1.40), (3.30, 3.05, -0.85),
     (3.30, 2.00, -0.72), (3.20, 1.00, -0.45), (3.10, 0.0, -0.40)],
    # corner of the mouth, swept forward above it to pass before the eye: the last points are the lower jaw
    [(4.40, 0.0, 4.10), (4.42, 1.55, 3.98), (4.48, 2.70, 3.62), (4.60, 3.22, 3.05), (6.00, 4.02, -1.95),
     (6.10, 3.78, -3.00), (6.20, 2.40, -4.05), (6.30, 0.0, -4.32)],
    # behind the eye
    [(10.6, 0.0, 7.35), (10.6, 2.12, 7.22), (10.7, 3.75, 6.62), (10.8, 4.50, 5.65), (11.4, 5.55, -1.20),
     (11.3, 5.25, -4.10), (10.6, 3.20, -6.05), (10.0, 0.0, -6.20)],
    # edge of the preopercle, sweeping forward to the throat, then the crease behind it
    [(14.6, 0.0, 9.05), (14.8, 2.45, 8.90), (15.2, 4.45, 8.08), (15.7, 5.42, 6.30), (16.3, 6.28, -0.60),
     (15.4, 6.00, -4.60), (13.1, 3.80, -7.08), (11.9, 0.0, -7.02)],
    [(15.8, 0.0, 9.45), (16.0, 2.52, 9.30), (16.4, 4.52, 8.42), (16.9, 5.32, 6.45), (17.5, 5.92, -0.60),
     (16.6, 5.68, -4.70), (14.1, 3.78, -7.42), (12.9, 0.0, -7.42)],
    # the round edge of the gill cover
    [(20.2, 0.0, 10.65), (20.3, 2.75, 10.45), (20.8, 5.05, 9.30), (22.0, 6.30, 6.70), (23.4, 6.92, 0.40),
     (22.0, 6.72, -4.90), (18.1, 4.45, -8.42), (15.6, 0.0, -8.30)],
]
STEP = (0.0, 0.0, 0.25, 0.60, 0.76, 0.68, 0.30, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Lower edge of the upper jaw, and of the painted end of the cleft behind its corner."""
    return np.interp(d, [1.20, 3.30, 6.00, 7.20], [-0.20, -0.85, -1.95, -2.50])


def place(ring):
    """A ring of (d, half width, h) in units."""
    return np.array([(w * P, y(h), z(d)) for d, w, h in ring])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return place([(d, fx * half_width(d), top(d) - fy * (top(d) - bot(d))) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [place(ring) for ring in HEAD]
    shoulder = head[-1] - np.stack([np.array(STEP) * P, np.zeros(POINTS), np.array(STEP) * -0.008], axis=1)
    # The flesh of the tail runs out as a flat wedge into the sheet of the fin and spreads with its rays.
    # The texture cuts its end off along the rays, see TAIL_CUT, so that no edge shows.
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = y(AXIS) + (end[:, 1] - y(AXIS)) * 1.14
    end[:, 2] += 5.4 * P
    return [
        *head,
        shoulder,
        section([29.0, 29.0, 29.2, 29.8, 30.8, 30.0, 27.6, 26.0], BODY_SHAPE),
        section(39.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(61.5, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(80.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 6, 10, 12, 14
EYE = dict(d=7.05, h=1.75, radius=2.02 * P)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 174), "dorsal_1": (108, 174), "dorsal_2": (108, 238), "anal": (238, 174), "pelvic": (338, 174),
          "pectoral": (416, 174), "jaw": (290, 252), "eye": (350, 252), "maxilla": (398, 252), "palate": (290, 316), "tongue": (324, 316), "gills": (358, 316), "fold": (370, 316)}
INSIDE = (28, 12)  # texels of the palate and of the floor of the mouth, along and across
PATCH = 6          # side of the plain patches for the gill slit and the fold at the corner of the mouth


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 9
SOFT = 16


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, h), scaled to units."""
    def ray(d, length, lean):
        h, lean = float(top(d)), np.radians(lean)
        return (d, h), (d + length * np.sin(lean), h + length * np.cos(lean))
    # One fin on two bones: nine spines, the third and fourth the longest, whose edge falls to the long low soft part.
    # The first soft ray belongs to both halves, so that they meet without a seam.
    soft_length = np.interp(np.linspace(0, 1, SOFT), [0.0, 0.12, 0.5, 0.9, 1.0], [4.3, 4.6, 3.9, 2.9, 3.6])
    soft = [ray(d, l, a) for d, l, a in zip(np.linspace(JOINTS[0], 75.2, SOFT), soft_length, np.linspace(50, 62, SOFT))]
    lengths = [3.4, 6.7, 8.5, 8.7, 7.9, 6.7, 5.6, 4.8, 4.35]
    dorsal_1 = [ray(d, l, a) for d, l, a in zip(np.linspace(31.6, 47.2, SPINES), lengths, np.linspace(30, 50, SPINES))] + soft[:1]

    bases = np.linspace(61.6, 73.2, 13)
    tips = [(63.0, -9.9), (64.8, -11.6), (66.6, -12.7), *along_contour([(68.1, -12.9), (69.0, -12.1), (70.4, -9.8), (72.4, -7.7), (75.8, -5.8)], 10)]
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: large and deeply forked, the lobes long and pointed.
    half = along_contour([(92.6, 0.0), (93.4, 1.7), (95.3, 5.2), (97.4, 8.9), (99.1, 12.4), (100.0, 14.8), (98.3, 14.1), (94.4, 11.2), (90.0, 7.2)], 11)
    tips = [(d, AXIS - h) for d, h in half[:0:-1]] + [(d, AXIS + h) for d, h in half]
    caudal = [((86.6, AXIS + 3.3 * s), t) for s, t in zip(np.linspace(-1, 1, 21), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    tips = along_contour([(10.4, 1.9), (12.0, 1.7), (11.4, 1.0), (9.4, -0.2), (7.4, -1.2), (5.4, -1.9), (3.6, -2.3)], 13)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(1.35, -1.35, 13), tips)]
    tips = along_contour([(9.6, 1.6), (10.9, 1.1), (10.8, 0.3), (9.4, -1.4), (7.4, -2.7), (5.2, -3.0)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.95, -0.95, 7), tips)]
    units = lambda rays: np.asarray(rays, float) * P
    return {
        "dorsal_1": Fin(units(dorsal_1), [0, 2, 3, 9], embed=0.11),
        "dorsal_2": Fin(units(soft), [0, 7, 15], embed=0.11),
        "anal": Fin(units(anal[::-1]), [0, 9, 12], embed=0.11),
        "caudal": Fin(units(caudal), [0, 2, 5, 10, 15, 18, 20], embed=0.16),
        "pectoral": Fin(units(pectoral), [0, 4, 8, 12], embed=0.09),
        "pelvic": Fin(units(pelvic), [0, 3, 6], embed=0.08),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.35 * P, y(-2.0), z(25.6)])
PECTORAL_ALONG = unit([0.42, -0.09, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.16, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.3 * P, y(-10.35), z(31.5)])
PELVIC_ALONG = unit([0.26, -0.34, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.42, -0.86, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.0, 1.30, -0.12, -1.25), (1.5, 2.45, -0.24, -2.35), (3.6, 3.25, -1.00, -3.45), (6.5, 4.05, -2.15, -4.50)]
JAW_PIVOT = np.array([0.0, y(-2.3), z(6.75)])
GAPE = 30  # degrees of a wide strike

# The maxilla, the plate that ends below the front of the eye: upper edge, lower edge, how far it stands out.
MAXILLA = [((2.5, -0.05), (2.5, -0.70), 0.008), ((5.0, -0.80), (4.9, -1.95), 0.018), ((7.1, -1.75), (6.7, -3.25), 0.020)]


def wall(loft, d, h):
    """How far the skin of the head lies from the plane of symmetry at a place seen from the side."""
    best = 0.0
    for _, _, _, points, _, _ in loft.quads(range(0, 4), range(0, 6), sides=(1,)):
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            tri = np.array([points[a], points[b], points[c]])
            matrix = np.array([tri[:, 2], tri[:, 1], np.ones(3)])
            if abs(np.linalg.det(matrix)) > 1e-9:
                weights = np.linalg.solve(matrix, [z(d), y(h), 1])
                if weights.min() > -1e-6:
                    best = max(best, float(weights @ tri[:, 0]))
    return best


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, 1.05, 0))
    body = model.bone("body", "root", (0, 1.05, float(z(35))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, float(y(top(31.6))), float(z(31.6))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(JOINTS[0]))), float(z(JOINTS[0]))))
    model.bone("anal_fin", "rear", (0, float(y(bot(61.6))), float(z(61.6))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        u, v = LAYOUT[name]
        return [(u + 1.5, v + 1.5), (u + PATCH - 1.5, v + 1.5), (u + PATCH - 1.5, v + PATCH - 1.5), (u + 1.5, v + PATCH - 1.5)][:count]

    def inside_mouth(name, points):
        """Texture of the palate or the floor of the mouth: seen from below, the tip at the left, the middle at the top."""
        u, v = LAYOUT[name]
        return [(u + 1 + (INSIDE[0] - 2) * np.clip((p[2] - z(0)) / (6.6 * P), 0, 1), v + 1 + (INSIDE[1] - 2) * np.clip(abs(p[0]) / (4.1 * P), 0, 1)) for p in points]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring: the snout lies lower than the rest, so one height for all would turn faces inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RING and k >= LIP:          # palate and back of the mouth
            mesh.add(points, inside_mouth("palate", points), outward=(0, -1, -0.3), island="palate")
        elif i == GILL_RING:            # the edge of the gill cover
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
    # joint bends, so it reaches further forward the wider the body is. It is nearly as wide as the
    # skin over it, or it would catch the light at another angle and shine out of the gap.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = (0.10 if index == FIRST_CAUDAL else 0.05) + 0.25 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.91, 0.955, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        sectors = range(1, POINTS - 2) if index != FIRST_REAR else None  # at the slender end back and belly hardly open
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=sectors):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Behind the ragged end of the skin on the tail the body would stand open: a wall closes it.
    ring, flat = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL]
    for a, b in ((1, 3), (3, 5), (5, 6)):
        caudal.add([ring[a], ring[b], ring[b] * (-1, 1, 1), ring[a] * (-1, 1, 1)], [flat[j] + corner for j in (a, b, b, a)], outward=(0, 0, 1), island="skin",
                   attrs=[(*ring[j], j, FIRST_CAUDAL, loft.girth[FIRST_CAUDAL][j]) for j in (a, b, b, a)], mirrored=True)

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, sweep = lip - chin, 0.75 if d < 2 else 0.0
        floor = -0.30 * depth if d > 1 else -0.25
        return place([(d, 0, lip + floor), (d + sweep, w, lip), (d + 1.2 * sweep, 0.92 * w, chin + 0.50 * depth), (d + 1.3 * sweep, 0.60 * w, chin + 0.11 * depth), (d + 1.2 * sweep, 0, chin)])
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, inside_mouth("tongue", points), outward=(0, 1, 0), island="tongue")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(y(np.mean([JAW[i][2:], JAW[i + 1][2:]]))), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [(chin.flat[0].min(axis=0)[0] + 6, chin.flat[0][max(j, 1)][1]) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([3.40 * P, y(-1.52), z(5.0)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([3.20 * P, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        fold = [p * (side, 1, 1) for p in (np.array([3.75 * P, y(-2.25), z(6.15)]), lip, folded)]
        jaw.add(fold, patch("fold", 3), outward=(side, 0, 0), island="tongue")

    # The maxilla lies on the cheek as a plate of its own.
    plate_corner = np.array(LAYOUT["maxilla"]) + 1

    def plate_point(at, out):
        d, h = at
        return np.array([wall(loft, d, max(h, float(mouth(d)) + 0.05) if d < 6.0 else h) + out, y(h), z(d)]), plate_corner + np.array([d - MAXILLA[0][0][0], MAXILLA[0][0][1] - h]) * P * DENSITY, (d, h, 0.0)
    upper = [plate_point(a, out) for a, _, out in MAXILLA]
    lower = [plate_point(b, out) for _, b, out in MAXILLA]
    sunk = lambda p: (p[0] - (0.05, 0, 0), p[1], p[2])
    plates = [[upper[i], upper[i + 1], lower[i + 1], lower[i]] for i in range(2)]
    edges = [([lower[1], lower[2], sunk(lower[2]), sunk(lower[1])], (0.2, -1, 0)), ([upper[2], lower[2], sunk(lower[2]), sunk(upper[2])], (0.2, 0, 1))]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        for quad in plates:
            body.add([p * flip for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0, 0), island="maxilla", attrs=[a for _, _, a in quad], mirrored=side < 0)
        for quad, outward in edges:
            body.add([p * flip for p, _, _ in quad], [uv for _, uv, _ in quad], outward=np.array(outward) * flip, island="maxilla", mirrored=True)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 3), (3, 3), (3, 4), (2, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, float(y(EYE["h"])), float(z(EYE["d"]))])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.014) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.034) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, y(0), z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.010)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it, in percent of the length.

BACK_TO_BELLY = ([0.00, 0.07, 0.15, 0.22, 0.30, 0.40, 0.52, 0.66, 0.82, 1.00],
                 [(50, 65, 70), (61, 79, 84), (83, 104, 109), (117, 139, 144), (164, 185, 189), (204, 221, 224), (222, 234, 236), (232, 241, 242), (241, 248, 248), (247, 252, 251)])
DARK = (34, 43, 46)
WHITE = (250, 252, 250)
TAIL_CUT = (88.6, 90.4)  # between these lengths the skin ends on the fin, at another place on every ray
# One scale, in texels: they are small. Its rear edge is an arc of shade, its middle shines; rows shifted by half a scale make the net.
SCALE = np.array([[0.1, 0.1, -0.70, -0.35], [0.5, 0.6, 0.0, -1.0], [0.5, 0.6, 0.0, -1.0]])
# The game shades each facet as a whole; this takes the edge off the steps between them.
FACET_EASE = ([0.0, 1.0, 1.96, 2.04, 2.96, 3.04, 3.96, 4.04, 4.96, 5.04, 6.0, 7.0], [0.94, 0.97, 0.93, 1.06, 0.94, 1.07, 0.97, 1.08, 1.04, 1.08, 1.03, 1.0])
SPOT_ROW, SPOT_STEP = 1.28, 1.58    # distance of the dark spots across and along the back


def lateral_line(d):
    """The lateral line: high on the flank, following the back to the middle of the tail."""
    return np.interp(d, [22, 30, 40, 50, 60, 70, 78, 88], [6.3, 6.4, 6.1, 5.2, 3.8, 2.1, 1.0, 0.3])


def half_girth(d):
    """Way from the middle of the back round to the middle of the belly."""
    return np.interp(d, [0, 10, 20, 30, 40, 50, 62, 74, 80, 86, 92], [4, 16, 24, 27.6, 27.9, 26, 20.6, 11.4, 8.2, 7.1, 7.0])


def scales(xs, ys):
    """Light and shade -1..1 of the net of scales, and a random number for each scale."""
    rows, columns = SCALE.shape
    row = ys // rows
    along = xs + row % 2 * 2
    return SCALE[ys % rows, along % columns], paintkit.cell_random(along // columns, row, 5)


def spots(d, t):
    """The dark spots of the adult on the upper flank: rough rows along the body. On the shoulder they are short upright
    bars, further back lying ovals; they get smaller and fainter towards the middle of the flank."""
    across = t * half_girth(d)
    strength = np.zeros(d.shape)
    row = np.floor(across / SPOT_ROW)
    for dr in (-1, 0, 1):
        r = row + dr
        shifted = d / SPOT_STEP + 0.5 * (r % 2)
        for dc in (-1, 0, 1):
            c = np.floor(shifted) + dc
            random = [paintkit.cell_random(c, r, seed) for seed in (51, 52, 53, 54)]
            centre_d = (c + 0.5 - 0.5 * (r % 2) + 0.42 * (random[0] - 0.5)) * SPOT_STEP
            centre_a = (r + 0.5 + 0.30 * (random[1] - 0.5)) * SPOT_ROW
            size = (0.66 + 0.34 * random[2]) * np.interp(centre_a, [0.8, 5.5, 9.0], [1.0, 0.95, 0.62])
            upright = step(47, 36, centre_d)
            long, tall = (0.66 * (1 - upright) + 0.36 * upright) * size, (0.40 * (1 - upright) + 0.74 * upright) * size
            reach = np.hypot((d - centre_d) / long, (across - centre_a) / tall)
            limit = np.interp(centre_d, [24, 34, 55, 70, 82], [5.4, 8.2, 8.6, 5.6, 3.2])
            there = (random[3] < np.interp(centre_a / limit, [0.0, 0.55, 1.0, 1.01], [0.90, 0.86, 0.45, 0.0])) * step(23.5, 27, centre_d) * step(84, 79, centre_d)
            fade = np.interp(centre_a / limit, [0.0, 0.5, 1.0], [0.72, 0.74, 0.40])
            strength = np.maximum(strength, step(1.20, 0.85, reach) * there * fade)
    return strength


def blotches(d, t):
    """What is left of the golden bars of the young: faint blotches in upright rows on the middle of the flank."""
    across = t * half_girth(d)
    column = np.floor(d / 4.6)
    random = paintkit.cell_random(column, 0, 61)
    line_d = (column + 0.5 + 0.25 * (random - 0.5)) * 4.6
    row = np.floor(across / 2.5)
    chance = paintkit.cell_random(column, row, 62)
    reach = np.hypot((d - line_d - 0.5 * (chance - 0.5)) / 0.95, (across - (row + 0.5) * 2.5) / 0.95)
    share = across / half_girth(d)
    return step(1.15, 0.65, reach) * (chance < 0.8) * step(0.25, 0.32, share) * step(0.58, 0.46, share) * step(34, 42, d) * step(84, 76, d)


def paint_skin(mask, attrs, tail_rays):
    x, yy, zz, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = (zz + LENGTH / 2) / P, (yy - y(0)) / P
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    colour = ramp(np.clip(t + 0.035 * (noise(d * 0.19, t * 4, 1) - 0.5), 0, 1), *BACK_TO_BELLY)
    # a breath of green and blue in the silver, in broad clouds
    cloud = noise(d * 0.10, t * 4, 2)
    flank = step(0.14, 0.32, t) * step(0.90, 0.65, t)
    colour *= 1 + (flank * step(0.40, 0.85, cloud))[..., None] * np.array([-0.075, -0.01, -0.035]) + (flank * step(0.60, 0.15, cloud))[..., None] * np.array([-0.05, -0.02, 0.005])
    # olive in the green of the back
    colour *= 1 + (step(0.30, 0.10, t) * step(0.45, 0.75, noise(d * 0.16, t * 9, 3)))[..., None] * np.array([0.10, 0.03, -0.12])
    colour *= np.interp(t, [0.0, 0.05, 0.16], [0.84, 0.94, 1.0])[..., None]
    colour *= np.interp(k, *FACET_EASE)[..., None]

    # Scales: a fine net of darker rims, fading towards the belly, and glints in the upper half.
    net, chance = scales(xs, ys)
    strength = np.interp(t, [0.0, 0.10, 0.30, 0.50, 0.72, 0.92], [0.10, 0.14, 0.13, 0.085, 0.045, 0.0])
    colour *= (1 + strength * net + 0.05 * step(0.94, 0.7, t) * (chance - 0.5))[..., None]
    shine = step(0.05, 0.14, t) * step(0.46, 0.30, t) * (net > 0.45) * (0.25 + 0.75 * chance)
    colour = mix(colour, (224, 236, 236), 0.20 * shine)

    # The lateral line is faint. The old bars, then the dark spots.
    colour *= (1 - 0.17 * (np.abs(h - lateral_line(d)) < 0.13) * (d < 87))[..., None]
    colour = mix(colour, (186, 168, 112), 0.17 * blotches(d, t))
    dots = spots(d, t)
    colour = mix(colour, mix(np.broadcast_to(np.array(DARK, float), colour.shape), (78, 76, 56), step(0.16, 0.34, t)), dots)

    # Where fins stand on the body.
    colour *= (1 - 0.22 * (t < 0.0085) * (d > 31.4) * (d < 76))[..., None]
    colour *= (1 - 0.10 * (t > 0.990) * (d > 61.4) * (d < 74))[..., None]
    # On the wedge at the end of the tail the skin takes on the paint of the fin under it, ray by ray.
    fan = fin_map(d * P, h * P, tail_rays)
    colour = mix(colour, paint_caudal(fan)[0], step(85.4, 88.0, d + 1.6 * (paintkit.cell_random(fan.cell, 0, 41) - 0.5)) * np.where(k < 5.95, 1.0, 0.55))  # less so on the lower edge, which lies in the dark anyway
    # The wedge stands steeper than the stalk before it: darker than its back, lighter than its belly; this evens the step out where they
    # meet and fades towards the fin, which stands upright like the wedge. Only its narrow upper edge stays darker, as it faces the light.
    colour *= (1 + (d > JOINTS[2]) * step(89.2, 86.5, d) * (np.interp(k, [1.0, 1.05, 2.4, 3.2, 4.6, 5.0, 5.95, 6.0], [1.0, 1.30, 1.18, 1.0, 1.0, 0.86, 0.86, 1.0]) - 1))[..., None]
    colour *= (1 - 0.30 * step(85.7, 87.2, d) * (k < 1.0))[..., None]
    # shadow under the edge of the gill cover, the bright shoulder girdle behind it, the black axil of the pectoral fin
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, WHITE, 0.40 * step(0.60, 0.35, behind) * step(2.6, 3.4, k) * step(6.6, 5.6, k))
    colour *= (1 - 0.46 * step(0.20, 0.02, behind) * step(0.8, 1.8, k) * step(6.8, 5.6, k))[..., None]
    axil = np.hypot((d - 26.6) / 1.5, (h + 1.9) / 1.7)
    colour = mix(colour, (30, 35, 40), 0.88 * step(1.05, 0.72, axil + 0.2 * (noise(d * 1.6, h * 1.6, 17) - 0.5)))

    head = paint_head(mask, d, h, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, h, points, half, soft=0.18):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, h, points)[0])


HEAD_TO_THROAT = ([0.00, 0.10, 0.18, 0.26, 0.36, 0.50, 0.64, 0.80, 1.00],
                  [(50, 66, 68), (58, 77, 79), (80, 101, 102), (132, 153, 154), (184, 200, 200), (212, 225, 225), (228, 238, 238), (240, 247, 247), (247, 251, 250)])
# rear edge of the preopercle, from the upper cheek round to the throat
PREOPERCLE_EDGE = [(15.7, 6.3), (16.3, -0.6), (15.4, -4.6), (13.8, -6.3), (12.4, -7.1)]


def paint_head(mask, d, h, k, ring, t, xs, ys):
    """Dark crown, silver cheek and gill cover, white throat. Mottling comes in clusters of 2 x 2 texels, which keeps it crisp."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bt, bh = block(d), block(t), block(h)
    head = ramp(t, *HEAD_TO_THROAT)
    # The upper jaw has no throat below it, so its own girth would paint its side white: colour it by height.
    roof = np.interp(d, [0.55, 2.4, 4.4, 10.6], [1.05, 2.75, 4.10, 7.35])
    snout = ramp((h - mouth(d)) / (roof - mouth(d)), [0.0, 0.18, 0.40, 0.60, 0.80, 1.0], [(218, 226, 224), (204, 215, 214), (166, 182, 182), (116, 134, 136), (74, 92, 95), (55, 71, 74)])
    before = step(5.6, 4.2, d) * step(0.15, 0.0, mouth(d) - h)
    head = np.where((ring < MOUTH_RING)[..., None], snout, mix(head, snout, before))
    fleck = noise(bd * 0.6, bt * 15, 12)
    head *= (1 + 0.10 * (fleck - 0.5) + 0.035 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    head *= np.interp(k, *FACET_EASE)[..., None]
    # the scales of the back run on over the nape
    net, _ = scales(xs, ys)
    head *= (1 + 0.14 * net * step(12.5, 17, d + 3 * (noise(bd * 0.5, bt * 14, 16) - 0.5)) * step(0.27, 0.20, t) * step(3.2, 2.6, k))[..., None]

    edge, _ = paintkit.polyline_distance(d, h, PREOPERCLE_EDGE)
    cover = ring > PREOPERCLE
    side = step(0.16, 0.24, t)
    sheen = step(0.42, 0.62, noise(bd * 0.45, bh * 0.5, 14))
    # Bare silver plates: a golden green gleam behind the eye and on the gill cover, blue grey on the cheek below.
    head = mix(head, (226, 230, 186), 0.42 * sheen * side * step(1.0, 0.4, np.hypot((d - 13.3) / 3.0, (h - 4.0) / 3.0)))
    head = mix(head, (150, 172, 178), 0.38 * (~cover) * step(1.0, 0.45, np.hypot((d - 12.6) / 4.2, (h + 1.8) / 3.0)))
    head = mix(head, (228, 233, 194), 0.46 * sheen * cover * step(1.0, 0.4, np.hypot((d - 19.4) / 3.0, (h - 4.6) / 3.6)))
    head = mix(head, (156, 178, 184), 0.30 * cover * step(1.0, 0.4, np.hypot((d - 19.8) / 2.6, (h + 1.4) / 3.8)))
    # relief: a pale rim on the preopercle and the dark crease behind it
    head = mix(head, WHITE, 0.26 * side * (~cover) * step(0.80, 0.35, edge))
    head = mix(head, (110, 126, 130), 0.30 * side * (~cover) * step(0.35, 0.12, np.abs(edge - 1.35)) * step(-6.5, -4.5, h))
    crease = step(PREOPERCLE + 1.50, PREOPERCLE + 0.95, ring) * cover
    head = mix(head, (96, 112, 118), 0.40 * crease * side * step(0.94, 0.66, t))
    # the edge of the gill cover: a dusky band along its upper rear, a pale rim, the folds of its membrane below
    rear = GILL_RING - ring
    head = mix(head, DARK, 0.52 * step(0.50, 0.14, rear + 0.16 * (noise(bd * 0.7, bh * 0.7, 15) - 0.5)) * step(1.7, 2.5, k) * step(4.4, 3.3, k) * cover)
    head = mix(head, (212, 222, 220), 0.62 * step(0.10, 0.05, rear) * step(2.0, 2.6, k) * step(6.8, 6.2, k))
    head *= (1 - 0.12 * step(0.10, 0.04, np.abs(rear - 0.40)) * step(4.6, 5.2, k) * step(6.9, 6.5, k))[..., None]

    # behind the corner of the mouth the colours of the lower jaw run on
    below = step(8.6, 6.4, d) * step(0.0, -0.3, h - mouth(d)) * (ring >= MOUTH_RING)
    head = mix(head, (240, 246, 244), 0.7 * below)
    # Upper jaw: a pale lip and the dark cleft.
    cleft = mouth(d)
    ahead = (ring < MOUTH_RING) & (k > 2.9)
    head = mix(head, (228, 235, 232), 0.55 * ahead * (h < cleft + 0.70))
    head = mix(head, (112, 118, 122), 0.50 * ahead * step(0.34, 0.12, h - cleft))
    head = mix(head, (92, 96, 100), 0.60 * (d > 5.9) * (d < 6.8) * (np.abs(h - cleft) < 0.13) * (k > 3))
    # a dark stroke over the gill cover, from the nape towards the eye
    head = mix(head, DARK, 0.20 * line(d, h, [(11.8, 6.0), (14.6, 7.0), (18.0, 8.3)], 0.15, 0.6))

    # The eye sits in a dusky ring. Nostrils.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) * P / EYE["radius"]
    head = mix(head, (82, 98, 102), 0.55 * step(1.42, 1.18, socket) * (k > 2.3))
    for at, size in (((3.75, 2.05), 0.27), ((3.05, 1.72), 0.18)):
        head = mix(head, (32, 38, 42), 0.85 * (np.hypot(d - at[0], h - at[1]) < size) * (k > 1.5))
    return head


def paint_jaw(attrs):
    """White with a greyish lip and tip."""
    d, k = (attrs[..., 2] + LENGTH / 2) / P, attrs[..., 3]
    colour = ramp(k, [1.0, 1.35, 2.0, 3.0, 4.0], [(208, 217, 216), (227, 236, 235), (236, 244, 244), (243, 249, 249), (247, 251, 250)])
    colour = mix(colour, (148, 160, 162), 0.55 * step(3.2, 0.9, d) * step(3.6, 1.4, k))
    colour = mix(colour, (176, 187, 188), 0.40 * step(0.16, 0.05, np.abs(k - 1.62)) * step(1.3, 2.8, d))  # fold under the lip
    colour *= (1 + 0.05 * (noise(d * 0.75, k * 4, 7) - 0.5))[..., None]
    return mix(colour, (142, 142, 144), 0.50 * step(1.22, 1.05, k))


def paint_maxilla(attrs):
    """A pale silver plate, darker along its edges."""
    d, h = attrs[..., 0], attrs[..., 1]
    high = np.interp(d, [2.5, 5.0, 7.1], [-0.05, -0.80, -1.75])
    low = np.interp(d, [2.5, 4.9, 6.7, 7.1], [-0.70, -1.95, -3.25, -1.75])
    across = np.clip((h - low) / np.maximum(high - low, 1e-2), 0, 1)
    colour = ramp(across, [0.0, 0.2, 0.6, 0.85, 1.0], [(200, 209, 208), (226, 234, 231), (212, 222, 221), (182, 195, 196), (132, 146, 150)])
    return mix(colour, (126, 139, 143), 0.50 * step(6.6, 7.0, d))


def paint_inside(name):
    """The mouth from within: a pale rim, flesh, dark towards the gullet."""
    v, u = np.mgrid[0:INSIDE[1], 0:INSIDE[0]]
    along, across = (u - 0.5) / (INSIDE[0] - 2), (v - 0.5) / (INSIDE[1] - 2)
    colour = ramp(along, [0.0, 0.35, 0.68, 0.95], [(228, 192, 186), (214, 156, 150), (158, 88, 88), (70, 32, 38)])
    rim = np.interp(along, [0.0, 0.2, 0.55, 0.9], [0.30, 0.52, 0.78, 0.98])
    colour = mix(colour, (238, 226, 220), 0.75 * step(0.20, 0.08, rim - across))
    if name == "tongue":
        colour = mix(colour, (232, 206, 200), 0.6 * step(0.30, 0.18, across) * step(0.25, 0.35, along) * step(0.85, 0.65, along))
    # The lips: whatever shows through the cleft of the closed mouth has their colour.
    lip = np.maximum(step(0.17, 0.10, rim - across) * step(1.0, 0.9, along), step(0.34, 0.24, along))
    return mix(colour, ramp(along, [0.0, 0.25, 0.6, 0.9], [(140, 150, 152), (136, 142, 144), (150, 154, 155), (158, 162, 162)]), lip)


def paint_eye(attrs):
    """Yellow iris, dusky above, with a bright ring round the pupil and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.5, 0.9], [(222, 214, 134), (214, 196, 92), (176, 160, 78), (108, 106, 74)])
    colour = mix(colour, (112, 108, 72), 0.50 * step(0.72, 0.92, radius))
    pupil = np.hypot(a + 0.02, b)
    colour = np.where((pupil < 0.62)[..., None], (244, 232, 158), colour)
    colour = np.where((pupil < 0.53)[..., None], (12, 14, 20), colour)
    colour = np.where((radius > 0.93)[..., None], (62, 72, 76), colour)
    colour = np.where((np.maximum(np.abs(a + 0.19), np.abs(b - 0.21)) < 0.085)[..., None], (248, 250, 250), colour)
    return colour, radius <= 1.0


def fin_map(p, q, rays):
    """The map of a fin that also knows the place of each point itself."""
    result = paintkit.FinMap(p, q, rays)
    result.p, result.q = p, q
    return result


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.008):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def paint_caudal(m):
    """Dusky olive grey with a dark hind margin and dark outer edges; at the root the tones of the flank run out, on some rays further than on others."""
    share = np.clip(np.where(m.inside, 1 - m.position, (3.45 - m.q / P) / 6.7), 0, 1)
    flank = mix(ramp(share, *BACK_TO_BELLY), (120, 134, 136), 0.34)
    # The fin stands upright: it gets less light than the back before it and more than the belly.
    flank *= np.interp(share, [0.0, 0.12, 0.30, 0.62, 0.80, 1.0], [1.45, 1.28, 1.06, 1.0, 0.94, 0.90])[..., None]
    net, _ = scales(np.floor(m.p * DENSITY).astype(int), np.floor(m.q * DENSITY).astype(int))
    flank *= (1 + 0.11 * net * step(0.28, 0.05, m.along))[..., None]
    grey = ramp(m.along, [0.0, 0.5, 1.0], [(142, 157, 155), (136, 150, 149), (122, 136, 136)])
    grey *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, 33) - 0.5))[..., None]
    end = 0.10 + 0.20 * paintkit.cell_random(m.cell, 0, 42) + 0.05 * np.abs(m.across - 0.5)
    colour = mix(flank, grey, step(end - 0.12, end + 0.16, m.along))
    colour = rays_of(m, colour, (76, 89, 92), 0.50 * step(0.02, 0.30, m.along))
    outer = np.abs(m.position - 0.5) * 2
    colour = mix(colour, (44, 53, 57), 0.70 * step(0.91, 0.985, outer) * step(0.05, 0.40, m.along))
    # the margin is as broad on the short rays of the fork as on the long ones of the lobes
    length = np.interp(outer, [0.0, 0.3, 0.7, 1.0], [5.4, 8.6, 15.0, 9.0])
    colour = mix(colour, (38, 46, 50), 0.80 * step(2.5, 0.6, (1 - m.along) * length))
    return colour, m.inside & (m.along <= 1 - 0.012 * np.sin(np.pi * m.across))


def tail_cut(mask, attrs, tail_rays):
    """Where the skin on the wedge of the tail is cut away, in a ragged line along the rays."""
    d, h = (attrs[..., 2] + LENGTH / 2) / P, (attrs[..., 1] - y(0)) / P
    fan = fin_map(d * P, h * P, tail_rays)
    limit = TAIL_CUT[0] + (TAIL_CUT[1] - TAIL_CUT[0]) * paintkit.cell_random(fan.cell, np.floor(fan.across * 2), 43)
    return mask & (d > limit)


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


DORSAL = ([0.0, 0.4, 1.0], [(132, 147, 149), (154, 168, 169), (124, 138, 140)])


def paint_spines(m):
    """Front part of the dorsal fin: grey membrane, a little notched behind each of the pale spines. The last ray is the first soft one."""
    colour = ramp(m.along, *DORSAL)
    colour *= (1 + 0.09 * (noise(m.position * 22, m.along * 4, 21) - 0.5) - 0.18 * step(0.13, 0.0, m.along))[..., None]
    colour *= (1 - 0.12 * step(0.35, 0.0, m.across) * (m.along > 0.1) * (m.cell < SPINES - 1))[..., None]
    colour = mix(colour, (70, 82, 86), 0.55 * step(0.74, 0.92, m.along))
    spines = (m.ray < np.interp(m.along, [0.0, 1.0], [0.015, 0.008])) & (m.along <= 1.0) & (m.position < (SPINES - 0.5) / SPINES)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.7, 1.0], [(186, 198, 198), (178, 190, 191), (134, 147, 150)]), colour)
    limit = np.where(m.cell < SPINES - 1, np.interp(m.across, [0.0, 0.2, 0.6, 1.0], [0.97, 0.91, 0.87, 0.93]), 0.97)
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft(m, stops, ray, seed, edge=None, spines=0, depth=0.02, branch=0.5):
    """A soft-rayed fin, optionally with a darker edge and pale spines at its front end (the last rays)."""
    colour = ramp(m.along, *stops)
    colour *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, seed) - 0.5) - 0.18 * step(0.13, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray, 0.50, branch)
    if edge:
        colour = mix(colour, edge, 0.70 * step(0.70, 0.95, m.along))
    if spines:
        front = (m.ray < 0.012) & (m.position > 1 - (spines - 0.5) / (m.count - 1))
        colour = np.where(front[..., None], (224, 232, 231), colour)
    return colour, m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_pectoral(m):
    """Yellowish, paler to its edge, with the black blotch at the root of the upper rays."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [(212, 206, 156), (232, 216, 128), (234, 224, 156), (222, 224, 192)])
    colour *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, 34) - 0.5))[..., None]
    colour = mix(colour, (172, 162, 98), 0.42 * (m.ray < 0.008))
    colour = mix(colour, (112, 118, 84), 0.45 * step(0.14, 0.0, m.position) * step(0.1, 0.4, m.along))
    colour = mix(colour, (30, 35, 40), 0.88 * step(0.30, 0.17, m.along + 0.12 * m.position + 0.06 * (paintkit.cell_random(m.cell, 0, 44) - 0.5)))
    return colour, m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


FIN_PAINTERS = {
    "dorsal_1": paint_spines,
    "dorsal_2": lambda m: paint_soft(m, DORSAL, (86, 100, 104), 31, edge=(70, 82, 86), branch=2),
    "anal": lambda m: paint_soft(m, ([0.0, 0.4, 1.0], [(230, 237, 236), (214, 223, 223), (194, 205, 206)]), (164, 178, 182), 32, spines=3),
    "caudal": paint_caudal,
    "pectoral": paint_pectoral,
    "pelvic": lambda m: paint_soft(m, ([0.0, 1.0], [(218, 225, 224), (208, 217, 218)]), (172, 185, 189), 35, branch=2),
}


def paint(model, parts):
    faces = model.faces()
    tail_rays = parts["caudal"].rays
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs, tail_rays)), ("jaw", lambda mask, attrs: paint_jaw(attrs)), ("maxilla", lambda mask, attrs: paint_maxilla(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
        if name == "skin":
            cut = tail_cut(mask, attrs, tail_rays)
            skin = mask
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # with the cut skin goes the bleeding round it
    alpha &= ~cut & (skin | ~paintkit.bleed(colour, cut, 3)[1])
    for name in ("palate", "tongue"):
        px, py = LAYOUT[name]
        colour[py:py + INSIDE[1], px:px + INSIDE[0]], alpha[py:py + INSIDE[1], px:px + INSIDE[0]] = paint_inside(name), True
    for name, plain in (("gills", (70, 70, 75)), ("fold", (122, 108, 110))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(fin_map(p, q, parts[name].rays))
        inside = True if name == "dorsal_1" else within(p, q, parts[name])
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def folded_soft(share):
    """The soft half of the dorsal fin laid down to a share of its height. Its base falls towards the tail and would
    leave the back when it is only made lower, so the bone turns down with it."""
    fall = (float(top(JOINTS[0])) - float(top(75.2))) / (75.2 - JOINTS[0])
    return (-np.degrees(np.arctan(fall) - np.arctan(fall * share)), 0, 0), (1, share, 1)


def animations():
    clips = {}

    # Between two bursts of swimming: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.5, 50), ("tail", 2.8, 100), ("caudal_fin", 4.4, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 3, l + 80), s * (-6 + 13 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: 2.2 beats a second. The head stays calm, the wave grows in the rear half. A cruising shoal keeps the spines low.
    swim = animkit.Clip(0.4545, 14)
    animkit.yaw_wave(swim, [("body", -1.4, 0), ("rear", 4.8, 55), ("tail", 9.0, 110), ("caudal_fin", 12.5, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (15 + 2 * animkit.sine(phase, 1, 90 * s)), 0))
        swim.hold(f"pelvic_{side}", "rotation", (8, sign * 6, 0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.55, 1))
    turn, size = folded_soft(0.80)
    swim.hold("dorsal_fin_2", "rotation", turn).hold("dorsal_fin_2", "scale", size)
    clips["swim"] = swim

    # Fleeing: six powerful beats a second, the dorsal fin laid down, the paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.5, 55), ("tail", 15.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 18, 0))
        dart.hold(f"pelvic_{side}", "rotation", (18.3, sign * 13.7, sign * -72.9))  # flat under the belly
    dart.hold("dorsal_fin_1", "scale", (1, 0.22, 1))
    turn, size = folded_soft(0.55)
    dart.hold("dorsal_fin_2", "rotation", turn).hold("dorsal_fin_2", "scale", size)
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts in which head and tail lift and slap back,
    # then a pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.4, 30)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.51 + 0.30 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (10 + 10 * max(0.0, curl(phase))), 0))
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
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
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
