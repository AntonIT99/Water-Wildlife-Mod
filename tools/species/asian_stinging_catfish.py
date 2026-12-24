"""Asian stinging catfish, singhi (Heteropneustes fossilis): model, texture and animations.

    python tools/species/asian_stinging_catfish.py            writes the three asset files
    python tools/species/asian_stinging_catfish.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to the end of the
tail fin. Shapes are given in percent of that length: `d` behind the snout, heights above the lowest point of the belly.
Outline and fins are measured on a photograph of a live fish exactly from the side, turned level; widths on photographs
from above. The four pairs of barbels are stretched forwards and sideways, as the living fish holds them.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "asian_stinging_catfish"
WIDTH, HEIGHT = 512, 256
LENGTH = 3.2
U = LENGTH / 100    # one percent of the length
BELLY = 0.2
DENSITY = 150       # texels per unit: a texel is about 0.4 mm of fish
EYE_DENSITY = 230


def z(d):
    return np.asarray(d, float) * U - LENGTH / 2


def h(y):
    return BELLY + np.asarray(y, float) * U


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the flesh behind the gill cover: height of back and belly, half width. The back is nearly straight; the
# belly rises above the long anal fin. Behind the head the body soon becomes a blade.
OUTLINE = Profile(("top", "bot", "w"), [
    (18, 12.35, 1.80, 6.05),
    (27, 12.90, 0.90, 5.35),
    (39, 13.05, 0.15, 4.35),
    (52, 13.05, 0.05, 3.20),
    (65, 13.00, 1.30, 2.30),
    (78, 12.90, 4.20, 1.50),
    (90, 12.70, 7.10, 0.75),
])
JOINTS = (39, 65, 90)               # body | rear | tail | caudal fin
AXIS = 9.9                          # height of the middle of the tail fin
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the share of the half
# width and of the depth below the back.
BODY_SHAPE = np.array([(0.44, 0.035), (0.86, 0.190), (1.00, 0.450), (0.86, 0.760), (0.46, 0.960)])
TAIL_SHAPE = np.array([(0.48, 0.040), (0.88, 0.180), (1.00, 0.410), (0.84, 0.710), (0.44, 0.940)])
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
LIP = 4         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width and height of every point. Small, broader than high, flat on top. Ring 0 is no
# cross-section but the profile of the snout on the plane of symmetry: from there it sweeps round to the sides.
HEAD = [
    [(1.60, 0.0, 9.05), (0.90, 0.0, 8.75), (0.25, 0.0, 8.25), (0.00, 0.0, 7.60), (0.35, 0.0, 6.95), (1.60, 0.0, 7.05), (2.40, 0.0, 7.10)],
    [(1.95, 0.0, 9.20), (1.75, 1.45, 8.95), (1.25, 2.40, 8.35), (0.95, 2.80, 7.60), (1.20, 2.65, 6.90), (1.90, 1.40, 7.00), (2.50, 0.0, 7.05)],
    # corner of the mouth: the last points are the throat behind the lower jaw
    [(4.50, 0.0, 10.15), (4.50, 2.00, 9.90), (4.35, 3.45, 8.90), (4.20, 4.00, 7.40), (4.10, 3.70, 6.25), (4.20, 2.20, 5.15), (4.20, 0.0, 4.85)],
    [(9.00, 0.0, 11.25), (9.00, 2.45, 10.95), (9.00, 4.40, 9.70), (9.00, 5.20, 7.60), (8.80, 4.80, 5.60), (8.30, 2.85, 3.90), (8.00, 0.0, 3.55)],
    [(13.80, 0.0, 11.90), (13.80, 2.70, 11.55), (13.90, 5.05, 10.20), (14.00, 6.05, 7.60), (13.60, 5.70, 5.00), (12.40, 3.30, 2.95), (11.80, 0.0, 2.55)],
    # the edge of the gill cover, swept forward to the throat
    [(18.20, 0.0, 12.35), (18.20, 2.75, 11.90), (18.60, 5.30, 10.40), (18.90, 6.40, 7.50), (18.00, 6.05, 4.60), (15.60, 3.50, 2.40), (14.20, 0.0, 2.10)],
]
STEP = (0.0, 0.0, 0.35, 0.60, 0.50, 0.12, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(ds):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    points = []
    for i, d in enumerate(np.broadcast_to(np.asarray(ds, float), (POINTS,))):
        shape = BODY_SHAPE + (TAIL_SHAPE - BODY_SHAPE) * np.clip((d - 40) / 25, 0, 1)
        fx, fy = [(0.0, 0.0), *shape, (0.0, 1.0)][i]
        points.append((fx * OUTLINE("w", d) * U, h(top(d) - fy * (top(d) - bot(d))), z(d)))
    return np.array(points)


def rings():
    head = [np.array([(x * U, h(y), z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([np.array(STEP) * U, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.003, 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge between the rays of the fin
    end = section(JOINTS[2]) * (0, 1, 1)
    end[:, 1] = h(AXIS) + (end[:, 1] - h(AXIS)) * 0.95
    end[:, 2] += np.array((0.9, 1.5, 2.2, 2.6, 2.2, 1.5, 0.9)) * U
    return [
        *head,
        shoulder,
        section([27.0, 27.0, 27.4, 27.8, 27.0, 24.6, 23.6]),
        section(JOINTS[0]),
        section(52),
        section(JOINTS[1]),
        section(78),
        section(JOINTS[2]),
        end,
    ]


MOUTH_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 8, 10, 12
EYE = dict(d=6.35, y=9.05, radius=0.038)
EYE_RIM = 1.15
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "anal": (3, 116), "dorsal": (252, 116), "caudal": (308, 116), "pectoral": (374, 116), "pelvic": (442, 116),
          "jaw": (262, 180), "eye": (304, 180), "mouth": (332, 184), "gills": (342, 184), "barbel": (360, 184)}
PATCH = 6           # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


# Free edge of the long anal fin, from the first ray to the last. Its rounded end stays free of the tail fin.
ANAL_EDGE = [(41.6, -0.9), (43.2, -2.9), (45.6, -4.1), (49, -4.7), (54, -4.8), (60, -4.6), (66, -4.1), (72, -3.1), (77, -1.8), (81.5, -0.1), (85.5, 1.9), (88.2, 3.7), (89.6, 5.2), (89.8, 6.4),
             (89.2, 7.4)]


class Sheet:
    """A long fin on the midline, cut into upright strips instead of along its rays. The body bends about upright axes,
    so a fin that is cut in two exactly at such a joint keeps touching along the cut."""

    def __init__(self, rays, edge, columns, embed, pad):
        self.rays, self.columns = np.asarray(rays, float), np.asarray(columns, float) * U
        fine = np.linspace(self.columns[0], self.columns[-1], 400)
        edge = np.array([(d * U, float(h(y))) for d, y in edge])
        order = edge[:int(np.argmax(edge[:, 0])) + 1]
        reach = np.interp(fine, [self.columns[0], *order[:, 0]], [float(h(bot(self.columns[0] / U))), *order[:, 1]]) - pad
        outer = np.interp(self.columns, fine, reach)
        for _ in range(16):  # push the straight edges out until the rounded outline lies inside them
            over = np.interp(fine, self.columns, outer) - reach
            for i in range(len(self.columns) - 1):
                more = over[(fine >= self.columns[i]) & (fine <= self.columns[i + 1])].max()
                if more > 1e-6:
                    outer[i:i + 2] -= 0.6 * more
        self.outer = outer
        self.inner = h(bot(self.columns / U)) + embed
        self.low, self.high = np.array([self.columns[0], outer.min()]), np.array([self.columns[-1], self.inner.max()])

    size, pixel = Fin.size, Fin.pixel

    def add_to(self, mesh, first, last):
        for i in range(len(self.columns) - 1):
            if first * U - 1e-6 <= self.columns[i] and self.columns[i + 1] <= last * U + 1e-6:
                a, b = i, i + 1
                # The hind piece reaches a little under the front one, or a hairline would open where they sway.
                lap = 0.5 * U / (self.columns[b] - self.columns[a]) if first > 0 and abs(self.columns[a] - first * U) < 1e-6 else 0.0
                start, inner, outer = (line[a] - lap * (line[b] - line[a]) for line in (self.columns, self.inner, self.outer))
                quad = [(start, inner), (self.columns[b], self.inner[b]), (self.columns[b], self.outer[b]), (start, outer)]
                mesh.add([(0.0, y, d - LENGTH / 2) for d, y in quad], [self.pixel(pq, DENSITY, LAYOUT["anal"]) for pq in quad], outward=(-1, 0, 0),
                         island="anal", attrs=quad)


def fins():
    """The fins in their own planes, in units. For the fins on the midline that plane is (d, height)."""
    def upright(bases, edge, contour):
        return [((b * U, float(h(edge(b)))), (t[0] * U, float(h(t[1])))) for b, t in zip(bases, along_contour(contour, len(bases)))]

    # Dorsal: tiny, a few soft rays and no spine, a rounded fan that stands on its own above the pelvic fins.
    dorsal = upright(np.linspace(33.6, 38.4, 10), top, [(36.6, 18.0), (38.2, 19.0), (40.0, 19.4), (41.8, 18.9), (43.0, 17.5), (43.2, 15.5)])
    anal = upright(np.linspace(40.8, 88.6, 60), bot, ANAL_EDGE)
    # Tail fin: small and rounded.
    contour = [(91.6, 5.9), (93.6, 4.9), (96.0, 4.8), (98.2, 5.8), (99.5, 7.6), (100.0, 9.9), (99.5, 12.2), (98.2, 14.0), (96.0, 15.0), (93.6, 14.9), (91.6, 13.9)]
    caudal = [((90.6 * U, float(h(AXIS + q))), (t[0] * U, float(h(t[1])))) for q, t in zip(np.linspace(-2.5, 2.5, 17), along_contour(contour, 17))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    def paired(root, contour, count):
        return [((0.0, q * U), (t[0] * U, t[1] * U)) for q, t in zip(np.linspace(root, -root, count), along_contour(contour, count))]
    # The first ray of the pectoral is the venomous spine: straight, stout, as long as the fin and ending in a sharp point.
    pectoral = paired(1.25, [(10.3, 1.7), (10.2, 0.2), (9.5, -1.7), (8.2, -3.3), (6.4, -4.2), (4.4, -4.0), (3.0, -3.1)], 12)
    pelvic = paired(0.9, [(5.6, 1.9), (6.7, 1.3), (7.0, 0.0), (6.5, -1.6), (5.2, -2.8), (3.5, -2.8)], 10)
    pad = 0.5 * U
    return {
        "dorsal": Fin(dorsal, [0, 3, 6, 9], pad=pad, embed=0.04),
        "anal": Sheet(anal, ANAL_EDGE, [40.0, 44.5, 54, JOINTS[1], 78, 86, 90.3], embed=0.05, pad=0.6 * U),
        "caudal": Fin(caudal, [0, 4, 8, 12, 16], pad=pad, embed=0.05),
        "pectoral": Fin(pectoral, [0, 3, 7, 11], pad=pad, embed=0.05),
        "pelvic": Fin(pelvic, [0, 4, 9], pad=pad, embed=0.04),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.4 * U, h(4.3), z(19.0)])
PECTORAL_ALONG = unit([0.72, -0.10, 0.68])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 0.55, -0.70]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.7 * U, h(0.9), z(34.8)])
PELVIC_ALONG = unit([0.46, -0.58, 0.67])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.30, -0.45, -0.80]), PELVIC_ALONG))

# The lower jaw, ring by ring as d, half width, height: floor of the mouth, lip, side of the chin, middle of the chin.
# Ring 0 is again the profile on the plane of symmetry.
JAW = [
    [(2.00, 0.0, 6.50), (0.75, 0.0, 6.85), (1.05, 0.0, 6.05), (2.10, 0.0, 5.50)],
    [(2.10, 0.0, 6.40), (1.45, 2.45, 6.80), (1.75, 2.10, 5.85), (2.50, 0.0, 5.30)],
    [(4.90, 0.0, 6.00), (4.60, 3.85, 6.20), (4.60, 3.30, 5.15), (4.60, 0.0, 4.60)],
]
JAW_PIVOT = np.array([0.0, h(6.3), z(4.5)])
GAPE = 25           # degrees, gulping air at the surface

# Barbels of the right side: points (d, x, height) from root to tip, width at root and tip, and into how many pieces the
# curve is cut. They are a little stouter than the real ones, or they would vanish.
BARBELS = {
    "maxillary": ([(1.5, 2.5, 7.5), (-1.6, 5.4, 8.2), (-4.4, 9.6, 8.9), (-5.2, 14.6, 8.6), (-3.6, 19.6, 7.2), (-0.4, 23.4, 5.2)], (0.036, 0.012), 4),
    "nasal": ([(1.9, 1.5, 8.7), (-0.6, 2.6, 11.4), (-3.8, 4.6, 13.8), (-6.8, 7.6, 15.2), (-8.6, 11.0, 15.4)], (0.028, 0.011), 3),
    "chin_outer": ([(2.4, 2.2, 5.9), (-0.4, 4.0, 4.2), (-3.4, 7.0, 2.8), (-5.4, 11.2, 1.7), (-5.6, 15.6, 0.5)], (0.030, 0.011), 3),
    "chin_inner": ([(1.9, 1.0, 5.8), (-1.2, 1.7, 3.8), (-4.8, 3.0, 2.2), (-8.0, 5.2, 0.9), (-10.0, 8.0, -0.4)], (0.026, 0.011), 3),
}
BARBEL_ROW = {name: 8 * i for i, name in enumerate(BARBELS)}


def curve(points, count):
    """A smooth curve through the given points, cut into even pieces: places in units, and the length up to each."""
    line = np.array([(x * U, h(y), z(d)) for d, x, y in points])
    ends = np.vstack([2 * line[0] - line[1], line, 2 * line[-1] - line[-2]])
    fine = []
    for i in range(1, len(ends) - 2):
        a, b, c, e = ends[i - 1:i + 3]
        t = np.linspace(0, 1, 12, endpoint=False)[:, None]
        fine.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3))
    fine = np.vstack([*fine, line[-1:]])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))])
    at = np.linspace(0, arc[-1], count + 1)
    return np.stack([np.interp(at, arc, fine[:, i]) for i in range(3)], axis=1), at


def add_barbel(mesh, name, side, crossed=True, pieces=None, wide=1.0, mirrored=False):
    """Two crossed strips, or from afar a single one."""
    points, widths, count = BARBELS[name]
    points, arc = curve(points, pieces or count)
    share = arc / arc[-1]
    flip, x, y = np.array([side, 1, 1]), LAYOUT["barbel"][0] + 2, LAYOUT["barbel"][1] + BARBEL_ROW[name] + 4
    course = np.gradient(points, axis=0)
    for strip in range(2 if crossed else 1):
        rows = []
        for i, point in enumerate(points):
            ahead = unit(course[i])
            level = unit(np.cross(ahead, (0.05, 1, 0.1)))
            across = unit(level + np.cross(level, ahead) * (1, -1)[strip])  # both aslant catch the same light
            width = np.interp(share[i], [0, 1], widths) * wide
            rows.append([(point + s * width / 2 * across, (x + arc[i] * DENSITY, y + 2 * s), (share[i], s, list(BARBELS).index(name))) for s in (-1, 1)])
        for (a, b), (c, e) in zip(rows, rows[1:]):
            quad = [a, c, e, b]
            mesh.add([p * flip for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(0.3 * side, 1, -0.2), island="barbel", attrs=[k for _, _, k in quad],
                     mirrored=mirrored or side < 0 or strip > 0)


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the
    texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density
    # The uppermost point keeps the row of its neighbour behind it: anywhere else the first quad would fold over itself.
    loft.flat[0][0][1] = loft.flat[1][0][1]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(h((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(h(7)), 0))
    body = model.bone("body", "root", (0, float(h(7)), float(z(PIVOT))))
    for name, parent, joint in zip(CHAIN[1:], CHAIN, JOINTS):
        model.bone(name, parent, middle(joint))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, float(h(top(33.8))), float(z(33.8))))
    model.bone("anal_fin", "rear", (0, ANAL_AXIS, float(z(41))))
    model.bone("anal_fin_2", "tail", (0, ANAL_AXIS, float(z(JOINTS[1]))))
    root = lambda name: np.array([BARBELS[name][0][0][1] * U, float(h(BARBELS[name][0][0][2])), float(z(BARBELS[name][0][0][0]))])
    for name, parent, origin in (("pectoral", "body", PECTORAL_ORIGIN), ("pelvic", "body", PELVIC_ORIGIN), ("barbel", "body", root("maxillary")),
                                 ("nasal_barbel", "body", root("nasal")), ("chin_barbels", "jaw", (root("chin_outer") + root("chin_inner")) / 2)):
        model.bone(f"{name}_left", parent, origin * (-1, 1, 1))
        model.bone(f"{name}_right", parent, origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - np.floor(loft.bounds()[0])

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.12 if i == 0 else 0.04 if i < 3 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = model.mesh(next(name for name, (first, last) in STRETCHES.items() if first <= i < last))
        if i < MOUTH_RING and k >= LIP:     # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                # the edge of the gill cover
            if 1 <= k <= 4:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends. The gap
    # grows with the distance from the middle, and so does the reach of every point. The thin tail root needs none.
    for name, bend, sectors in (("rear", 20, range(POINTS - 1)), ("tail", 20, range(POINTS - 2))):
        ring = loft.rings[STRETCHES[name][0]]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        turn = np.radians(bend)
        reach = 0.05 * ring[:, 0].max() + 1.2 * np.sin(turn) * ring[:, 0]
        narrow = (1 - 1.2 * np.sin(turn) ** 2) / np.cos(turn) - 0.015
        sleeve = Loft([(ring - centre) * (narrow, 0.965, 1) + centre - reach[:, None] * (0, 0, 1), ring], DENSITY, anchor=WIDEST)
        sleeve.flat[0] = sleeve.flat[1] - reach[:, None] * (DENSITY, 0)  # it shows exactly the skin that lies over it
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=sectors):
            skin(model.mesh(name), points, flat, attrs, side, centre, borrowed=True)

    # Lower jaw: a shallow trough of its own, so that the mouth can open.
    chin = Loft([[(x * U, float(h(y)), float(z(d))) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - np.floor(chin.bounds()[0])
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(h(6.0)), float(np.mean([p[2] for p in points])) + (0.08 if i == 0 else 0.02)),
                    island="jaw", attrs=attrs, mirrored=side < 0)

    # Eyes: small low domes on the side of the head, looking where that face looks.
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

    angles = np.radians(np.arange(6) * 60)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.008) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.016) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 6], inner[(j + 1) % 6], inner[j]] for j in range(6)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 5))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    for name, side in (("right", 1), ("left", -1)):
        add_barbel(model.mesh(f"barbel_{name}"), "maxillary", side)
        add_barbel(model.mesh(f"nasal_barbel_{name}"), "nasal", side)
        for which in ("chin_outer", "chin_inner"):
            add_barbel(model.mesh(f"chin_barbels_{name}"), which, side)

    parts = fins()
    midline = dict(origin=(0, 0, float(z(0))), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    parts["anal"].add_to(model.mesh("anal_fin"), 0, JOINTS[1])
    parts["anal"].add_to(model.mesh("anal_fin_2"), JOINTS[1], 100)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.3, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, STRETCHES, mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.010)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=FAR_TOLERANCE)
    # From afar a single, slightly wider strip is enough for a barbel, and one pair under the chin.
    for name, side in (("right", 1), ("left", -1)):
        for bone, which, pieces in (("barbel", "maxillary", 2), ("nasal_barbel", "nasal", 1), ("chin_barbels", "chin_outer", 1)):
            far = model.far[f"{bone}_{name}"] = Mesh()
            add_barbel(far, which, side, crossed=False, pieces=pieces, wide=1.3, mirrored=True)
    return model, parts


CHAIN = ("body", "rear", "tail", "caudal_fin")
STRETCHES = {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, 13)}
PIVOT = 22                      # place of the body's pivot
ANAL_AXIS = float(h(1.0))       # both pieces of the anal fin sway about one height, so that they stay one fin
FAR_TOLERANCE = 0.0085


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it; d and heights are
# turned into percent of the length again.

# From the back (0) to the belly (1): dark purplish brown, never black, warmer on the flank, a dull mauve below.
GROUND = ([0.0, 0.10, 0.24, 0.40, 0.56, 0.72, 0.87, 1.0],
          [(50, 41, 42), (60, 48, 48), (78, 58, 57), (92, 66, 65), (108, 79, 76), (128, 97, 90), (144, 115, 106), (152, 126, 116)])
STRIPE = (158, 130, 106)
SHEEN = (150, 146, 160)


def window(x, low, high, soft):
    """1 between low and high, fading out over `soft` around both."""
    return step(low - soft, low + soft, x) * step(high + soft, high - soft, x)


def tail_root(d, y):
    """The end of the tail and the root of its fin. Both share it, so that no edge shows."""
    colour = ramp(d, [86, 90, 93, 97, 100], [(88, 65, 62), (85, 64, 58), (87, 68, 57), (92, 74, 59), (80, 64, 53)])
    return colour * (1 + 0.12 * (noise(d * 0.6, y * 0.6, 36) - 0.5))[..., None]


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    x, y, d = x / U, (y - BELLY) / U, (d + LENGTH / 2) / U

    wave = 0.07 * (noise(d * 0.13, t * 4, 1) - 0.5)
    # behind the vent the flesh stands on the dark anal fin: no pale belly there
    pale = np.interp(d, [38, 48], [1.0, 0.70])
    colour = ramp(np.clip((t + wave) * pale, 0, 1), *GROUND)
    # Clouds of a redder and an olive tone keep the dark skin from looking flat.
    colour = mix(colour, (118, 70, 62), 0.34 * step(0.45, 0.80, noise(d * 0.15, t * 6, 11)) * window(t, 0.22, 0.80, 0.10))
    colour = mix(colour, (78, 72, 54), 0.38 * step(0.50, 0.82, noise(d * 0.19 + 7, t * 6, 12)) * step(0.55, 0.25, t))
    colour *= (1 + 0.10 * (noise(d * 0.75, t * 14, 9) - 0.5))[..., None]

    # The muscles shimmer through the scaleless skin as fine, slanting chevrons.
    fold = np.abs(t - 0.43)
    phase = (d - 13 * fold) / 1.65
    colour *= (1 - 0.075 * step(0.30, 0.12, np.abs(phase - np.round(phase))) * step(24, 34, d) * step(89, 84, d) * window(t, 0.16, 0.90, 0.07))[..., None]

    # Two faint pale lines: the upper, broader one from the nape, the lower one along the lateral line, broken into dots.
    upper = np.interp(d, [19, 28, 40, 60, 80, 90], [0.27, 0.25, 0.25, 0.27, 0.31, 0.36])
    lower = np.interp(d, [19, 24, 34, 60, 80, 90], [0.38, 0.40, 0.42, 0.45, 0.49, 0.52])
    uneven = 0.65 + 0.6 * (noise(d * 0.5, t * 20, 21) - 0.3)
    colour = mix(colour, STRIPE, np.clip(0.42 * step(0.036, 0.014, np.abs(t - upper)) * uneven * step(18.5, 23, d) * np.interp(d, [35, 85], [1.0, 0.35]), 0, 1))
    dots = 0.6 + 0.4 * (np.mod(d, 1.7) < 0.95)
    colour = mix(colour, STRIPE, 0.48 * step(0.019, 0.008, np.abs(t - lower)) * dots * step(19.5, 22, d) * np.interp(d, [40, 88], [1.0, 0.5]))

    # Wet skin: a soft bluish gleam along the shoulder of the back, broken as on the living fish.
    gleam = step(0.055, 0.010, np.abs(t - 0.155 - 0.012 * np.sin(d * 0.35))) * step(0.18, 0.60, noise(d * 0.17, 0 * t, 31))
    colour = mix(colour, SHEEN, 0.26 * gleam * step(14, 22, d) * step(88, 76, d))

    # Form, painted softly and the same on both sides.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.34, 0.55, 0.74, 0.88, 1.0], [0.90, 0.96, 1.05, 1.06, 1.00, 0.93, 0.95, 1.0])[..., None]
    colour *= (1 - 0.22 * step(0.045, 0.012, t) * window(d, 33.4, 38.4, 0.5))[..., None]
    colour *= (1 - 0.18 * step(0.94, 0.985, t) * step(40, 42, d) * step(90, 88, d))[..., None]
    # Shadow behind the gill cover, and the root of the pectoral fin.
    cover = np.interp(y, [2.1, 2.4, 4.6, 7.5, 10.4, 11.9], [14.2, 15.6, 18.0, 18.9, 18.6, 18.2])
    colour *= (1 - 0.40 * (ring >= GILL_RING + 1) * step(1.5, 0.0, d - cover) * step(11.4, 9.8, y))[..., None]
    colour = mix(colour, (132, 92, 74), 0.5 * (ring >= GILL_RING + 1) * step(1.2, 0.5, np.hypot((d - 19.6) / 1.4, (y - 4.3) / 1.0)))
    colour = mix(colour, tail_root(d, y), step(86, 91.5, d))
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, t), colour)


def line(d, y, points, half, soft):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


# Middles of the bony plates that roof the head: d, distance from the midline.
PLATES = np.array([(6.6, 0.0), (8.6, 2.6), (10.8, 0.0), (12.6, 3.0), (15.0, 0.8), (16.8, 3.2), (18.6, 0.0)])


def paint_head(x, y, d, k, ring, t):
    """Skin over bare bone: olive brown above, a warm cheek, a pale throat."""
    head = ramp(t, [0.0, 0.12, 0.28, 0.42, 0.56, 0.70, 0.84, 1.0],
                [(60, 50, 43), (68, 56, 47), (84, 66, 57), (99, 73, 65), (115, 84, 76), (132, 100, 90), (148, 120, 108), (156, 130, 118)])
    head = mix(head, ramp(t, *GROUND), 0.75 * step(12, 18, d))
    head *= (1 + 0.14 * (noise(d * 0.55, t * 9, 41) - 0.5) + 0.07 * (noise(d * 1.5, t * 24, 42) - 0.5))[..., None]
    # The plates: each a little lighter in its middle, dark sutures between them, and the edge of the whole roof.
    roof = step(4.0, 5.5, d) * step(18.2, 16.0, d) * step(0.27, 0.23, t)
    away = np.hypot(d[..., None] - PLATES[:, 0], (x[..., None] - PLATES[:, 1]) * 1.1)
    order = np.sort(away, axis=-1)
    plate = np.argmin(away, axis=-1)
    head *= (1 + roof * (0.07 * step(2.4, 0.3, order[..., 0]) + 0.05 * (cell_random(plate, plate * 0, 5) - 0.5) - 0.09 * step(0.50, 0.10, order[..., 1] - order[..., 0])))[..., None]
    head *= (1 - 0.08 * step(0.034, 0.010, np.abs(t - 0.262)) * step(5.5, 8, d))[..., None]
    # The muscle of the cheek, the fold before the gill cover and its pale hem.
    head *= (1 + 0.10 * step(3.4, 0.8, np.hypot(d - 10.6, (y - 7.4) * 1.3)) + 0.12 * step(3.0, 0.6, np.hypot(d - 15.8, (y - 7.4) * 1.0)))[..., None]
    head *= (1 - 0.12 * line(d, y, [(13.0, 9.6), (13.5, 8.0), (13.0, 5.8), (11.8, 4.2)], 0.10, 1.0) * (k > 1.8))[..., None]
    head = mix(head, (150, 112, 98), 0.32 * step(GILL_RING - 0.24, GILL_RING - 0.06, ring) * window(k, 1.9, 5.2, 0.3))
    # Snout and lip: darker above, a fleshy, paler rim along the mouth, and the dark tube of the nostril.
    head = mix(head, (84, 66, 54), 0.40 * step(4.2, 1.5, d) * step(3.4, 2.6, k))
    head = mix(head, (140, 104, 90), 0.55 * step(3.45, 3.85, k) * (k <= 4.01) * (ring <= MOUTH_RING))
    head = mix(head, (40, 31, 28), 0.7 * step(0.62, 0.30, np.hypot(d - 3.5, x - 1.75)) * (k < 2.2))
    # A ring of smooth, lighter skin around the eye.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) * U / EYE["radius"]
    head = mix(head, (116, 92, 74), 0.45 * step(1.95, 1.35, socket) * (k > 1.4))
    return head


def paint_jaw(attrs):
    """Pale like the throat, with the fleshy lip of the upper jaw."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.35, 1.8, 2.4, 3.0], [(148, 108, 92), (140, 106, 92), (138, 106, 94), (150, 120, 107), (156, 130, 116)])
    return colour * (1 + 0.08 * (noise(d * 24, x * 24, 6) - 0.5))[..., None]


def paint_eye(attrs):
    """A large pupil in a grey-blue iris with a pale inner ring."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.where((radius < 0.84)[..., None], ramp(b, [-0.8, 0.8], [(132, 126, 118), (96, 92, 92)]), np.array((82, 65, 55), float))
    colour = np.where((radius < 0.58)[..., None], (18, 16, 20), colour)
    colour = np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.26)) < 0.15)[..., None], (152, 156, 158), colour)
    return colour


def paint_barbel(attrs):
    """Dark brown, a little lighter towards the tip, with faint bands."""
    s, across = attrs[..., 0], attrs[..., 1]
    colour = ramp(s, [0.0, 0.10, 0.5, 1.0], [(100, 76, 65), (78, 61, 54), (82, 65, 57), (112, 90, 76)])
    return colour * (1 + 0.10 * across + 0.05 * np.sin(s * 40))[..., None]


def within(p, q, base, tips):
    """Whether points lie inside the outline of a fin: rays drawn out beyond a rounded edge cross each other."""
    outline = np.concatenate([base, tips[::-1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint_soft(m, p, q, fin, stops, light, seed):
    """A soft-rayed fin: colours from the root to the edge, lighter rays, thin membranes, a slightly notched edge."""
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], stops)
    colour = mix(colour, light, 0.40 * step(0.012, 0.004, m.ray) * step(0.05, 0.25, m.along))
    colour *= (1 + 0.14 * (noise(m.position * 8, m.along * 4, seed) - 0.5) - 0.16 * step(0.14, 0.0, m.along))[..., None]
    alpha = (m.inside & (m.along <= 1 - 0.012 * np.sin(np.pi * m.across))) & within(p, q, fin.inner, fin.rays[:, 1])
    return colour, alpha


def paint_anal(m, p, q, fin):
    """The colour of the flank runs on into it; towards the edge it turns olive and ends in a dark hem."""
    d, y = p / U, (q - BELLY) / U
    colour = ramp(m.along, [0.0, 0.18, 0.50, 0.80, 1.0], [(100, 73, 69), (92, 69, 63), (88, 69, 59), (80, 64, 55), (60, 48, 45)])
    colour = mix(colour, (114, 92, 76), 0.36 * step(0.014, 0.005, m.ray) * step(0.08, 0.28, m.along) * step(0.98, 0.82, m.along))
    colour *= (1 + 0.16 * (noise(d * 0.28, m.along * 2.4, 51) - 0.5) - 0.14 * step(0.10, 0.0, m.along))[..., None]
    hem = paintkit.polyline_distance(p, q, fin.rays[:, 1])[0]
    colour = mix(colour, (56, 45, 42), 0.75 * step(0.030, 0.012, hem))
    base = np.stack([fin.columns, fin.inner], axis=1)
    return colour, within(p, q, base, fin.rays[:, 1]) & ((m.along <= 1 - 0.02 * np.sin(np.pi * m.across)) | (m.along < 0.05) | ~m.inside)


def paint_caudal(m, p, q, fin):
    d, y = p / U, (q - BELLY) / U
    colour = tail_root(d, y)
    colour = mix(colour, (132, 110, 82), 0.42 * step(0.015, 0.006, m.ray) * step(0.12, 0.35, m.along) * step(1.0, 0.85, m.along))
    hem = paintkit.polyline_distance(p, q, fin.rays[:, 1])[0]
    colour = mix(colour, (68, 55, 46), 0.55 * step(0.030, 0.012, hem))
    return colour, (m.inside & (m.along <= 1 - 0.012 * np.sin(np.pi * m.across))) & within(p, q, fin.inner, fin.rays[:, 1])


def paint_pectoral(m, p, q, fin):
    """Dusky membrane behind the venomous spine, which is stout at its root, reddish brown and ends in a pale point."""
    colour, alpha = paint_soft(m, p, q, fin, [(108, 80, 68), (106, 84, 67), (116, 95, 73), (94, 76, 62)], (142, 118, 90), 71)
    base, tip = fin.rays[0]
    away, along = paintkit.segment_distance(p, q, base - 0.05 * unit(tip - base), tip + 0.35 * U * unit(tip - base))
    bone = away <= np.interp(along, [0.0, 0.6, 1.0], [0.026, 0.019, 0.006])
    colour = np.where(bone[..., None], ramp(along, [0.0, 0.5, 0.85, 1.0], [(118, 84, 68), (138, 98, 76), (168, 130, 102), (204, 174, 142)]), colour)
    shade = (away > np.interp(along, [0, 1], [0.024, 0.008])) & (away < np.interp(along, [0, 1], [0.036, 0.016]))
    colour = np.where((shade & ~bone)[..., None], colour * 0.72, colour)
    return colour * 0.84, alpha | bone  # it lies level and catches the light from above


FIN_PAINTERS = {
    "dorsal": lambda m, p, q, fin: paint_soft(m, p, q, fin, [(76, 60, 53), (94, 76, 60), (112, 93, 70), (92, 75, 59)], (140, 118, 88), 61),
    "anal": paint_anal,
    "caudal": paint_caudal,
    "pectoral": paint_pectoral,
    "pelvic": lambda m, p, q, fin: paint_soft(m, p, q, fin, [(98, 74, 64), (90, 71, 58), (98, 80, 62), (80, 65, 54)], (120, 99, 76), 76),
}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 84, 80)), ("gills", (58, 34, 34))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    colour[mask] = paint_eye(attrs)[mask]
    alpha |= mask
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        # A single texel that sticks out of the edge would flicker from afar.
        near = sum(np.roll(np.pad(fin_alpha & mask, 1), shift, (0, 1))[1:-1, 1:-1].astype(int) for shift in ((0, 1), (0, -1), (1, 0), (-1, 0)))
        fin_alpha = fin_alpha & (near >= 2)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def travelling_wave(clip, reach, waves, root=True):
    """Bends the chain of bones along a wave that runs from the head to the tail. `reach` gives how far the middle of
    the body swings to the side at places (d, both in percent), `waves` how many waves the body holds. Every joint is put on the
    curve, which keeps four stiff pieces looking like one smooth body."""
    places, widths = np.array(reach, float).T

    def sway(d, phase):
        return np.interp(d, places, widths) * np.sin(2 * np.pi * (waves * d / 100 - phase))

    def pose(phase):
        """Sideways shift of the body's pivot, and the direction of every bone in degrees."""
        ahead, last = 5.0, JOINTS[0]
        slope = (sway(last, phase) - sway(ahead, phase)) / (last - ahead)
        at, where, directions = sway(last, phase), last, [np.degrees(np.arctan(slope))]
        for d in (*JOINTS[1:], 99.0):
            turn = np.arcsin(np.clip((sway(d, phase) - at) / (d - where), -0.9, 0.9))
            directions.append(np.degrees(turn))
            at, where = at + (d - where) * np.sin(turn), d
        return sway(ahead, phase) + slope * (PIVOT - ahead), directions

    if root:
        clip.track("root", "position", lambda phase: (-pose(phase)[0] * U, 0, 0))
    clip.rotate("body", lambda phase: (0, -pose(phase)[1][0], 0))
    for i, bone in enumerate(CHAIN[1:], 1):
        clip.rotate(bone, lambda phase, i=i: (0, pose(phase)[1][i - 1] - pose(phase)[1][i], 0))


def animations():
    clips = {}
    sides = (("right", 1), ("left", -1))
    sine = animkit.sine

    # Hovering low over the ground: the barbels feel around, the anal fin ripples, the tail sways.
    idle = animkit.Clip(3.0, 36)
    travelling_wave(idle, [(0, 0.2), (39, 0.4), (65, 1.2), (100, 3.4)], 0.8, root=False)
    idle.track("root", "position", lambda phase: (0, 0.02 * sine(phase, 1, 30), 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, 4 * sine(phase, 2, 0)))
    idle.rotate("anal_fin_2", lambda phase: (0, 0, 4 * sine(phase, 2, 20)))
    idle.rotate("dorsal_fin_1", lambda phase: (0, 0, 3 * sine(phase, 1, 60)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, sine(phase, 2, 0)) ** 1.5, 0, 0))
    for side, s in sides:
        lag = 0 if s > 0 else 140
        idle.rotate(f"pectoral_{side}", lambda phase, s=s, l=lag: (3 * sine(phase, 3, l + 80), s * (4 + 7 * sine(phase, 3, l)), s * (3 + 6 * sine(phase, 3, l + 60))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=s, l=lag: (0, 0, s * (2 + 4 * sine(phase, 2, l + 30))))
        idle.rotate(f"barbel_{side}", lambda phase, s=s, l=lag: (0, s * (8 * sine(phase, 1, l) + 3 * sine(phase, 2, l)), s * 6 * sine(phase, 1, l + 70)))
        idle.rotate(f"nasal_barbel_{side}", lambda phase, s=s, l=lag: (6 * sine(phase, 1, l + 50), s * 7 * sine(phase, 2, l + 20), 0))
        idle.rotate(f"chin_barbels_{side}", lambda phase, s=s, l=lag: (5 * sine(phase, 1, l + 40), s * 8 * sine(phase, 1, l + 110), 0))
    clips["idle"] = idle

    # Cruising: two beats a second. The head stays nearly still, the wave grows through the rear two thirds.
    swim = animkit.Clip(0.5, 14)
    travelling_wave(swim, [(0, 0.9), (20, 0.6), (39, 1.6), (65, 3.8), (90, 6.2), (100, 7.2)], 0.80)
    swim.rotate("anal_fin", lambda phase: (0, 0, 3 * sine(phase, 1, 150)))
    swim.rotate("anal_fin_2", lambda phase: (0, 0, 3 * sine(phase, 1, 170)))
    for side, s in sides:
        swim.rotate(f"pectoral_{side}", lambda phase, s=s: (0, s * (16 + 3 * sine(phase, 1, 90 * s)), s * 3 * sine(phase, 1, 40)))
        swim.hold(f"pelvic_{side}", "rotation", (4, s * 8, s * 4))
        swim.rotate(f"barbel_{side}", lambda phase, s=s: (0, s * 26 + 4 * sine(phase, 1, 120), s * 2 * sine(phase, 1, 60 * s)))
        swim.rotate(f"nasal_barbel_{side}", lambda phase, s=s: (-24, s * 14 + 4 * sine(phase, 1, 120), 0))
        swim.rotate(f"chin_barbels_{side}", lambda phase, s=s: (10, s * 26 + 4 * sine(phase, 1, 150), 0))
    clips["swim"] = swim

    # Fleeing: six hard beats a second, spines, fins and barbels laid back.
    dart = animkit.Clip(0.16, 10)
    travelling_wave(dart, [(0, 1.7), (20, 1.1), (39, 2.2), (65, 4.5), (90, 6.8), (100, 8.0)], 0.85)
    dart.hold("dorsal_fin_1", "scale", (1, 0.50, 1))
    dart.hold("anal_fin", "scale", (1, 0.80, 1))
    dart.hold("anal_fin_2", "scale", (1, 0.80, 1))
    for side, s in sides:
        dart.hold(f"pectoral_{side}", "rotation", (0, s * 36, s * -4))
        dart.hold(f"pelvic_{side}", "rotation", (12, s * 22, s * 6))
        dart.rotate(f"barbel_{side}", lambda phase, s=s: (0, s * 64 + 3 * sine(phase, 1, 120), 0))
        dart.rotate(f"nasal_barbel_{side}", lambda phase, s=s: (-55, s * 30 + 3 * sine(phase, 1, 120), 0))
        dart.rotate(f"chin_barbels_{side}", lambda phase, s=s: (14, s * 80 + 3 * sine(phase, 1, 150), 0))
    clips["dart"] = dart

    # Out of the water, on its left side: the long body curls and slaps down, then it lies and gasps.
    flop = animkit.Clip(1.6, 32)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -float(h(7)) + 6.6 * U + 0.16 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -19), ("tail", -19), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, sine(phase, 2, 40)), 0, 0))
    # The barbels lie limp in front of the head; those of the lower, left side point straight ahead to stay above the ground.
    for side, s, long, short, chin in (("right", 1, 48, 12, 30), ("left", -1, 80, 38, 56)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=s: (0, s * (50 if s < 0 else 32 - 8 * max(0.0, curl(phase))), 0))
        flop.hold(f"pelvic_{side}", "rotation", (8, s * 26, 0))
        flop.rotate(f"barbel_{side}", lambda phase, s=s, a=long: (0, -s * a + 3 * curl(phase), 0))
        flop.rotate(f"nasal_barbel_{side}", lambda phase, s=s, a=short: (0, -s * a + 3 * curl(phase), 0))
        flop.rotate(f"chin_barbels_{side}", lambda phase, s=s, a=chin: (0, -s * a + 3 * curl(phase), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others when the fish gulps air or snaps.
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


def check_bends(clips):
    """The sleeves inside the joints are cut for 20 degrees."""
    for name, clip in clips.items():
        for bone in CHAIN[1:]:
            if "rotation" in clip.bones.get(bone, {}):
                most = max(abs(value[1]) for value in clip.bones[bone]["rotation"].values())
                assert most <= 20.5, f"{bone} turns by {most} degrees in {name}"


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
    motions = animations()
    check_bends(motions)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, motions)
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
