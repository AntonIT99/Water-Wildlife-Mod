"""Queen triggerfish (Balistes vetula): model, texture and animations.

    python tools/species/queen_triggerfish.py            writes the three asset files
    python tools/species/queen_triggerfish.py --layout   writes a texture that shows the layout instead

An adult of 32 cm total length at real size: 16 units to the block, so 5.12 units from the lips to the tips
of the tail. Lengths below are `d`, units behind the tip of the lips; heights are `h`, units above the line on which
the jaws meet, or `y` above the entity's origin. Proportions are measured from photographs exactly from the side:
the body without fins is 46 % of the total length deep, the eye sits at 19 % just under the profile, the
first dorsal spine at 24 %, the stalk of the tail is thinnest at 73 %; the trailing tips of the tail
make up the last 11 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "queen_triggerfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 80        # texels per unit: a texel is about 0.8 mm of fish
EYE_DENSITY = 120
LENGTH = 5.12
MOUTH = 1.33        # height of the line where the jaws meet


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: back and belly as heights above the mouth, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.100, -0.105, 0.095),
    (0.07, 0.185, -0.185, 0.150),
    (0.18, 0.265, -0.260, 0.175),
    (0.36, 0.405, -0.365, 0.220),
    (0.58, 0.590, -0.505, 0.264),
    (0.80, 0.775, -0.640, 0.306),
    (1.00, 0.920, -0.755, 0.340),
    (1.16, 1.010, -0.840, 0.362),
    (1.46, 1.130, -0.975, 0.394),
    (1.80, 1.205, -1.075, 0.410),
    (2.10, 1.225, -1.115, 0.402),
    (2.30, 1.210, -1.060, 0.388),
    (2.55, 1.135, -0.830, 0.356),
    (2.85, 0.975, -0.665, 0.300),
    (3.15, 0.770, -0.470, 0.232),
    (3.42, 0.570, -0.235, 0.164),
    (3.60, 0.455, -0.045, 0.122),
    (3.72, 0.415, 0.040, 0.098),
    (3.84, 0.440, 0.018, 0.076),
    (4.02, 0.590, -0.130, 0.052),
])
MOUTH_CORNER = 0.18
JOINTS = (2.55, 3.42, 3.72)       # body | rear | tail | caudal fin
AXIS = 0.23                       # height of the middle of the tail stalk
HEAD_SHAPE = [(0.40, 0.012), (0.74, 0.044), (0.92, 0.175), (1.00, 0.50), (0.87, 0.755), (0.49, 0.93)]
BODY_SHAPE = [(0.30, 0.018), (0.60, 0.074), (0.865, 0.215), (1.00, 0.455), (0.86, 0.71), (0.46, 0.915)]
REAR_SHAPE = [(0.33, 0.030), (0.66, 0.115), (0.90, 0.27), (1.00, 0.47), (0.85, 0.70), (0.44, 0.92)]
# Where faces grow fewer towards the tail, the points left out lie on the lines between the others: no slit opens.
TAIL_SHAPE = [(0.39, 0.075), (0.78, 0.15), (0.89, 0.325), (1.00, 0.50), (0.82, 0.79), (0.41, 0.895)]
END_SHAPE = [(0.45, 0.05), (0.90, 0.10), (0.913, 0.30), (0.9256, 0.50), (0.95, 0.88), (0.475, 0.94)]
POINTS = 8      # of a half ring
SLENDER = (0, 2, 4, 5, 7)   # the points that count on the tail stalk; the others lie on the lines between them
WIDEST = 4      # index of the widest point: the texture is anchored there


def top(d):
    return MOUTH + OUTLINE("top", d)


def bot(d):
    return MOUTH + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(d, shape):
    """Half ring at the length `d`."""
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, b = half_width(d) * scale, bot(d)
    return [(w, MOUTH, z(d)), (0.92 * w, b + 0.45 * (MOUTH - b), z(d)), (0.56 * w, b + 0.10 * (MOUTH - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, t = half_width(d), top(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - MOUTH), z(d)) for fx, fy in sides), (w * 0.98, MOUTH, z(d)),
                     (0.6 * w, MOUTH - 0.002, z(d)), (0.3 * w, MOUTH - 0.003, z(d)), (0, MOUTH - 0.003, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.10], [0.034, 0.0]) * ring[:, 0] / half_width(d)
    return ring




def curve(points, steps=6):
    """A smooth line through the given points (Catmull-Rom)."""
    p = np.asarray(points, float)
    p = np.concatenate([p[:1], p, p[-1:]])
    t = (np.arange(steps) / steps)[:, None]
    line = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3) for a, b, c, e in zip(p, p[1:], p[2:], p[3:])]
    return [tuple(q) for q in np.concatenate([*line, p[-2:-1]])]


def stroke(px, py, points, half, soft=0.004):
    """How much a line of the given half width covers each place. The width may change along the line."""
    distance, along = paintkit.polyline_distance(px, py, curve(points))
    if np.ndim(half):
        half = np.interp(along, np.linspace(0, 1, len(half)), half)
    return step(half + soft, half - soft, distance)


def within(px, py, line):
    """Signed distance to a closed outline, positive inside."""
    line = np.asarray(line, float)
    inside = np.zeros(np.shape(px), bool)
    for (ax, ay), (bx, by) in zip(line, np.roll(line, -1, axis=0)):
        if ay != by:
            inside ^= ((ay > py) != (by > py)) & (px < (bx - ax) * (py - ay) / (by - ay) + ax)
    distance, _ = paintkit.polyline_distance(px, py, [tuple(p) for p in np.concatenate([line, line[:1]])])
    return np.where(inside, distance, -distance)


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.025), (0.78, 0.105), (0.96, 0.27), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    # the flesh of the tail stalk ends in a blunt edge on the fin
    end = section(4.02, END_SHAPE) * (0.16, 1, 1)     # not quite closed: a face in the plane of the fin would flicker
    end[:, 1] = MOUTH + AXIS + (end[:, 1] - MOUTH - AXIS) * 0.97
    return [
        snout(0.00, [(0.48, 0.05), (0.84, 0.22), (0.98, 0.60)]),
        snout(0.07, [(0.46, 0.05), (0.82, 0.20), (0.98, 0.52)]),
        corner,
        *(section(d, HEAD_SHAPE) for d in (0.36, 0.58, 0.80, 1.16)),
        *(section(d, BODY_SHAPE) for d in (1.46, 1.80, 2.10, 2.30, JOINTS[0])),
        section(2.85, REAR_SHAPE),
        section(3.15, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], END_SHAPE),
        end,
    ]


CORNER_RING, EYE_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 5, 11, 14, 15
EYE = dict(d=0.985, h=0.715, radius=0.118)
EYE_SIZE = int(np.ceil(EYE["radius"] * 2 * EYE_DENSITY)) + 4

# Where each part lies on the texture: its top left corner. The fins of the midline nestle against the skin.
LAYOUT = {"skin": (2, 32), "caudal": (406, 2), "dorsal_2": (264, 2), "anal": (266, 138), "pectoral": (2, 2), "dorsal_1": (2, 202), "eye": (62, 2),
          "jaw": (470, 200), "mouth": (440, 200), "pelvic": (400, 216)}
PATCH = 6  # side of the plain patches for the inside of the mouth


class Sheet:
    """A flat fin on the midline in the plane (d, h). `outline` is its true edge, which the texture cuts out;
    `columns` are lines (base, tip) between which its faces hang, a little beyond the edge. Drawn-out tips need
    this: the rays of a `Fin` could not follow them."""

    def __init__(self, outline, columns):
        self.outline = curve(outline)
        self.columns = [tuple(map(tuple, column)) for column in columns]
        every = np.array([point for column in self.columns for point in column])
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def pixel(self, point, corner):
        return corner[0] + (point[0] - self.low[0]) * DENSITY, corner[1] + (self.high[1] - point[1]) * DENSITY

    def add_to(self, mesh, corner, island, only=None):
        for i, (a, b) in enumerate(zip(self.columns, self.columns[1:])):
            if only is None or i in only:
                quad = [a[0], b[0], b[1], a[1]]
                mesh.add([(0, MOUTH + h, z(d)) for d, h in quad], [self.pixel(p, corner) for p in quad], outward=(-1, 0, 0), island=island, attrs=quad)

    def foot(self, first, last):
        """The line about which a stretch of the fin swings, in space."""
        (d1, h1), (d2, h2) = self.columns[first][0], self.columns[last][0]
        return np.array([0, MOUTH + h1, z(d1)]), np.array([0, MOUTH + h2, z(d2)])


# The wave runs over two bones: front faces, hind faces and the column at which the hind ones start. Both show
# the strip between, so that no slit opens.
FRONT, HIND, SPLIT = (0, 1, 2), (2, 3), 2
SPINE = [(0.0, -0.02), (0.045, 0.22), (0.115, 0.42), (0.205, 0.585)]      # the first spine, curved back


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, h)."""
    # Soft dorsal: rises steeply, its front rays are drawn out into a trailing thread.
    dorsal = Sheet([(2.24, 1.12), (2.34, 1.32), (2.48, 1.53), (2.66, 1.72), (2.84, 1.845), (3.02, 1.89), (3.24, 1.885), (3.45, 1.81), (3.445, 1.79), (3.24, 1.855), (3.09, 1.835),
                    (3.00, 1.73), (2.985, 1.57), (3.06, 1.38), (3.21, 1.17), (3.40, 0.94), (3.58, 0.73), (3.715, 0.56), (3.72, 0.44), (3.68, 0.36), (3.0, 0.75), (2.55, 1.02)],
                   [((2.20, 1.13), (2.72, 1.88)), ((2.55, 1.04), (3.02, 1.965)), ((2.95, 0.84), (3.50, 1.88)), ((3.30, 0.58), (3.56, 1.20)), ((3.70, 0.35), (3.80, 0.52))])
    anal = Sheet([(2.57, -0.74), (2.69, -0.89), (2.84, -1.05), (2.99, -1.18), (3.13, -1.275), (3.145, -1.16), (3.20, -1.00), (3.31, -0.80), (3.46, -0.57), (3.62, -0.33), (3.74, -0.13),
                  (3.75, -0.01), (3.70, 0.09), (3.3, -0.25), (2.9, -0.55)],
                 [((2.53, -0.73), (3.01, -1.285)), ((2.85, -0.57), (3.18, -1.325)), ((3.12, -0.40), (3.36, -0.88)), ((3.40, -0.15), (3.60, -0.48)), ((3.71, 0.12), (3.82, -0.04))])
    # Tail fin: a hollow edge between two long trailing tips; both halves are alike.
    upper = [(3.86, 0.20), (4.02, 0.365), (4.18, 0.585), (4.38, 0.785), (4.60, 0.925), (4.83, 1.025), (5.115, 1.120), (5.115, 1.100), (4.85, 0.985), (4.69, 0.880), (4.56, 0.715), (4.50, 0.50), (4.505, 0.25)]
    caudal = Sheet([(d, AXIS + e) for d, e in upper] + [(4.515, AXIS)] + [(d, AXIS - e) for d, e in upper[::-1]],
                   [((d, AXIS + a), (e, AXIS + b)) for d, a, e, b in ((5.14, -1.135, 5.14, -1.085), (4.66, -1.00, 4.70, -0.84), (4.18, -0.66, 4.57, -0.62), (3.86, -0.21, 4.57, -0.22),
                                                                      (3.86, 0.21, 4.57, 0.22), (4.18, 0.66, 4.57, 0.62), (4.66, 1.00, 4.70, 0.84), (5.14, 1.135, 5.14, 1.085))])

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.3, 0.2, 0.6, 1], [0.32, 0.43, 0.505, 0.555, 0.565, 0.50])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-42, -4, 30]))
        base = np.array([0.0, 0.115 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))

    # There are no pelvic fins, only the end of the pelvic bone: a short rough spine with a flap of skin.
    flap = Sheet([(1.98, -1.08), (2.12, -1.135), (2.36, -1.175), (2.42, -1.10), (2.52, -0.88), (2.50, -0.80), (2.2, -1.0)], [((1.94, -1.03), (1.98, -1.14)), ((2.30, -0.97), (2.37, -1.21)), ((2.52, -0.78), (2.56, -0.88))])
    return {"dorsal_2": dorsal, "anal": anal, "caudal": caudal, "pectoral": Fin(pectoral, [0, 3, 6, 9, 13], embed=0.07), "pelvic": flap}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right pectoral fin and of the first dorsal: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.362, MOUTH - 0.070, z(1.40)])
PECTORAL_ALONG = unit([0.42, 0.10, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, -0.20]), PECTORAL_ALONG))
TRIGGER = 1.24      # length at which the first spine stands
FOLDED = 55         # degrees by which it leans back at rest
TRIGGER_ORIGIN = np.array([0, float(top(TRIGGER)) - 0.012, z(TRIGGER)])
# The first dorsal fin as if raised: p runs level, q upwards. Its foot climbs with the back.
TRIGGER_OUTLINE = [(-0.012, -0.02), (0.035, 0.24), (0.10, 0.44), (0.205, 0.60), (0.225, 0.585), (0.215, 0.44), (0.27, 0.31), (0.40, 0.215), (0.52, 0.215), (0.585, 0.285), (0.61, 0.23), (0.74, 0.165), (0.40, 0.02)]
TRIGGER_HULL = [(-0.035, -0.04), (0.07, 0.62), (0.25, 0.62), (0.78, 0.12)]


def strips(loft, segments, points):
    """As `Loft.quads`, but with faces that span from one of the given points of a ring to the next."""
    for i in segments:
        for k, m in zip(points, points[1:]):
            corners = [(i, k), (i + 1, k), (i + 1, m), (i, m)]
            for side in (1, -1):
                yield (i, k, side, [loft.rings[a][b] * (side, 1, 1) for a, b in corners], [loft.flat[a][b] for a, b in corners],
                       [(*loft.rings[a][b], b, a, loft.girth[a][b]) for a, b in corners])



def build():
    model = Model(NAME, WIDTH, HEIGHT)
    parts = fins()
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, MOUTH + 0.04, 0))
    body = model.bone("body", "root", (0, MOUTH + 0.04, z(1.95)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, MOUTH - 0.015, z(0.21)))
    model.bone("dorsal_fin_1", "body", TRIGGER_ORIGIN)
    for name, part in (("dorsal_fin_2", "dorsal_2"), ("anal_fin", "anal")):
        model.bone(name, "rear", parts[part].foot(0, SPLIT)[0])
        model.bone(f"{name}_rear", "rear", parts[part].foot(SPLIT, -1)[0])
    model.bone("pectoral_left", "body", PECTORAL_ORIGIN * (-1, 1, 1))
    model.bone("pectoral_right", "body", PECTORAL_ORIGIN)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low

    def patch(name, count):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = float(np.mean([p[2] for p in points])) + LENGTH / 2
        return 0.0, float(top(d) + bot(d)) / 2, z(d)

    for i, k, side, points, flat, attrs in (*strips(loft, [0], (0, 1, 2, 3, WIDEST, POINTS - 1)), *loft.quads(range(1, FIRST_TAIL)),
                                            *strips(loft, [FIRST_TAIL], SLENDER), *strips(loft, [FIRST_CAUDAL], (0, 2, 5, POINTS - 1))):
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, MOUTH + 0.3, z(0.16)), island="mouth")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # The hind section reaches into the one before it, moving with its own bone: that fills the gap which opens when
    # the joint bends. The overlap follows the skin above it and leans inwards by half the greatest bend only. So it
    # always faces a way between those of its two neighbours, and no line of another brightness shows; that it stands
    # out by a hair in the strongest bend does not matter. It wears the skin that lies over it at rest.
    for index, mesh, points, reach, inset in ((FIRST_REAR, rear, range(POINTS), 0.095, 0.0070), (FIRST_TAIL, tail, SLENDER, 0.070, 0.0085), (FIRST_CAUDAL, caudal, SLENDER, 0.045, 0.0075)):
        ring, before = loft.rings[index], loft.rings[index - 1]
        share = reach / (ring[0, 2] - before[0, 2])
        front = ring + share * (before - ring)
        centre = np.array([0, (front[0, 1] + front[-1, 1]) / 2, front[0, 2]])
        smaller = 1 - np.array([inset / front[:, 0].max(), 2 * inset / np.ptp(front[:, 1]), 0])
        overlap = Loft([(front - centre) * smaller + centre, ring], DENSITY, anchor=WIDEST)
        overlap.flat = [loft.flat[index] + share * (loft.flat[index - 1] - loft.flat[index]), loft.flat[index]]
        for _, k, side, points, flat, attrs in strips(overlap, [0], points):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # The blunt end of the stalk, a hair wide, is closed: seen from behind it would let the eye into the body.
    ring, flat = loft.rings[-1], loft.flat[-1]
    end = [(2, 1), (5, 1), (5, -1), (2, -1)]
    caudal.add([ring[j] * (side, 1, 1) for j, side in end], [flat[j] + corner - (1, 0) for j, _ in end], outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.030):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.016, 0.96, tongue=0.003), jaw_ring(0.080), jaw_ring(0.200, 1.015) - (0, 0.005, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, MOUTH - 0.06, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)

    def front(point):
        """The front of the lower lip lies on the texture as seen from the front, to the left of its side."""
        edge = chin.rings[0][1]
        return chin.flat[0][1] + chin_corner + (0.5 - (edge[0] - point[0]) * DENSITY, (edge[1] - point[1]) * DENSITY)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [front(chin.rings[0][j]) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

    # Fins.
    for name, mesh in (("caudal", caudal), ("pelvic", body)):
        parts[name].add_to(mesh, LAYOUT[name], name)
    for name, bone in (("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin")):
        parts[name].add_to(model.mesh(bone), LAYOUT[name], name, FRONT)
        parts[name].add_to(model.mesh(f"{bone}_rear"), LAYOUT[name], name, HIND)
    sine, cosine = np.sin(np.radians(FOLDED)), np.cos(np.radians(FOLDED))
    x, y = LAYOUT["dorsal_1"]
    model.mesh("dorsal_fin_1").add([TRIGGER_ORIGIN + (0, q * cosine - p * sine, p * cosine + q * sine) for p, q in TRIGGER_HULL],
                                   [(x + (p + 0.05) * DENSITY, y + (0.63 - q) * DENSITY) for p, q in TRIGGER_HULL], outward=(-1, 0, 0), island="dorsal_1", attrs=TRIGGER_HULL)
    for side in ("right", "left"):
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral", outward=(1, 0.2, 0),
                                 mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.012)
    # From afar the lower lip has its own colour. The front of the lips is closed, and as large as their thickest
    # part, since the ring there is left out.
    lip = [chin.flat[a][b] + chin_corner for a, b in ((0, 1), (1, 1), (1, 2), (0, 2))]
    head, rim = model.far["body"], set()
    for face in head.faces:
        if max(point[2] for point in face.points) < z(MOUTH_CORNER + 0.01) and max(point[1] for point in face.points) < MOUTH + 0.001:
            face.uvs = [tuple(uv) for uv in lip[:len(face.uvs)]]
        face.points = [(1.35 * px, MOUTH + 1.45 * (py - MOUTH), pz) if pz < z(0.06) else (px, py, pz) for px, py, pz in face.points]
        rim |= {point for point in face.points if point[2] < z(0.06) and point[0] >= 0}
    rim = sorted(rim, key=lambda point: -point[1])
    for a, b in zip(rim, rim[1:]):
        head.add([a, np.multiply(a, (-1, 1, 1)), np.multiply(b, (-1, 1, 1)), b], lip, outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a domed turret with eight sides on the upper edge of the head, which reaches the profile of
    the forehead. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((EYE_RING, 2), (EYE_RING + 1, 2), (EYE_RING + 1, 3), (EYE_RING, 3))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, MOUTH + EYE["h"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height, sink=0.0):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + (height - sink * max(0.0, np.sin(angle))) * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    # The upper half of the foot stands beyond the edge of the roof and reaches down to it.
    foot, dome = circle(1.0, -0.014, 0.050), circle(0.74, 0.052)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            middle = spot - 0.08 * normal
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], inside=middle * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.030)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game gives a flank at most two thirds of its light, so the colours here are brighter than on a photograph.

BLUE = (92, 180, 255)       # the bands of the head
EDGE = (104, 160, 255)       # edges of the fins
RING = (124, 176, 255)      # round the stalk of the tail
ORANGE = (255, 202, 102)
YELLOW = (246, 226, 116)
LILAC = (188, 180, 254)
INK = (34, 36, 40)

# The marks of the head as lines (d, h).
UPPER_BAND = [(0.20, 0.345), (0.34, 0.345), (0.52, 0.315), (0.72, 0.235), (0.90, 0.110), (1.05, -0.050), (1.155, -0.230), (1.195, -0.420), (1.170, -0.640)]
UPPER_HALF = [0.026, 0.036, 0.041, 0.043, 0.044, 0.045, 0.044, 0.038, 0.018]
LOWER_BAND = [(0.055, 0.135), (0.14, 0.085), (0.24, 0.040), (0.40, 0.000), (0.58, -0.070), (0.75, -0.170), (0.88, -0.300), (0.965, -0.455)]
LOWER_HALF = [0.018, 0.022, 0.024, 0.026, 0.027, 0.027, 0.025, 0.014]
LIP_LINE = [(0.235, 0.045), (0.245, -0.040), (0.225, -0.130), (0.170, -0.215), (0.120, -0.260)]
# Fine lines that radiate from the eye, blue with yellow edges.
EYE_LINES = [[(0.44, 0.500), (0.62, 0.545), (0.80, 0.555), (0.98, 0.530), (1.12, 0.440), (1.22, 0.310)],
             [(0.62, 0.660), (0.74, 0.685), (0.85, 0.705)],
             [(1.075, 0.610), (1.19, 0.510), (1.28, 0.390), (1.325, 0.270)],
             [(1.110, 0.665), (1.24, 0.590), (1.36, 0.460), (1.43, 0.310)],
             [(1.120, 0.735), (1.22, 0.755), (1.31, 0.700)],
             [(1.090, 0.805), (1.17, 0.880), (1.215, 0.975)],
             [(1.030, 0.835), (1.070, 0.915), (1.075, 1.010)],
             [(0.945, 0.835), (0.935, 0.900), (0.905, 0.980)],
             [(0.875, 0.775), (0.835, 0.805), (0.780, 0.830)]]
GILL = [(1.375, 0.265), (1.345, 0.160), (1.325, 0.050), (1.330, -0.050)]


def crossed(d, h, size):
    """The net of the scales: how close each place is to the lines that slant down and back, and to those that slant up."""
    down, up = (d * 0.80 + h * 0.60) / size, (d * 0.74 - h * 0.67) / size
    return np.abs(np.cos(np.pi * down)) ** 5, np.abs(np.cos(np.pi * up)) ** 5


def smooth(t):
    return t * t * (3 - 2 * t)


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - MOUTH
    grain = paintkit.cell_random(np.floor(d * DENSITY / 2), np.floor(h * DENSITY / 2), 3)
    cloud = noise(d * 3.4, t * 7, 1)
    ragged = 0.10 * (noise(d * 9, h * 9, 5) - 0.5)

    # Ground: greenish olive above, darkest on the back.
    colour = ramp(t, [0.0, 0.10, 0.24, 0.40, 0.60], [(96, 108, 86), (118, 128, 98), (158, 166, 124), (182, 190, 146), (190, 194, 156)])
    colour = mix(colour, (166, 184, 174), 0.50 * step(0.45, 0.05, np.hypot(d - 1.72, (h - 0.80) * 0.8)))
    # Yellow-green below the soft dorsal fin.
    golden = step(0.62, 0.10, np.hypot((d - 2.72) * 0.72 + (h - 0.60) * 0.45, ((h - 0.60) + (d - 2.72) * 0.55) * 1.9))
    colour = mix(colour, (206, 214, 92), 0.80 * smooth(golden))

    # Violet blue on the lower flank and all over the hind end.
    border = np.interp(d, [1.40, 1.75, 2.15, 2.60, 3.00, 3.35, 3.60], [0.12, 0.20, 0.26, 0.36, 0.46, 0.52, 0.60])
    violet = smooth(step(0.17, -0.17, h - border + 1.4 * ragged)) * step(1.32, 1.72, d)
    lilac = ramp(d, [1.5, 2.2, 3.0, 3.7], [(208, 190, 244), LILAC, (164, 174, 255), (140, 176, 255)])
    colour = mix(colour, lilac, violet)

    # Yellow belly, orange on the lower half of the head.
    line = np.interp(d, [0.0, 0.24, 0.40, 0.58, 0.75, 0.90, 1.10, 1.40, 1.80, 2.20, 2.55], [0.12, 0.04, 0.0, -0.07, -0.17, -0.27, -0.36, -0.44, -0.62, -0.86, -1.10])
    soft = np.interp(d, [0.8, 1.2, 1.8], [0.03, 0.14, 0.26])
    warm = smooth(step(soft, -soft, h - line + ragged))
    yellow = ramp(d, [0.15, 0.75, 1.25, 1.70, 2.3], [(255, 194, 92), ORANGE, (252, 214, 104), YELLOW, (232, 226, 150)])
    colour = mix(colour, yellow, warm)
    colour = mix(colour, (250, 214, 92), 0.45 * step(0.80, 1.0, t) * step(1.9, 0.9, d))
    # Between the two bands the olive is warmer.
    between = (h < np.interp(d, [p[0] for p in UPPER_BAND[:-1]], [p[1] for p in UPPER_BAND[:-1]])) * step(1.25, 1.0, d)
    colour = mix(colour, (214, 198, 118), 0.60 * between * (1 - warm))

    # The rough scales are large, each with a dark edge; on the upper flank those edges join to slanting lines.
    down, up = crossed(d, h, 0.105)
    body = step(1.25, 1.55, d) * step(3.75, 3.55, d)
    upper = body * (1 - violet) * (1 - warm)
    colour = mix(colour, (72, 78, 60), (0.42 * down + 0.17 * up) * upper)
    colour = mix(colour, (112, 104, 206), (0.24 * down + 0.17 * up) * violet * body * (1 - warm))
    colour = mix(colour, (186, 152, 78), (0.22 * down + 0.22 * up) * warm * body)
    down, up = crossed(d, h, 0.066)
    colour = mix(colour, (116, 104, 70), 0.10 * (down + up) * (1 - body) * (d > 0.3) * (d < 1.6))
    colour *= (1 + 0.07 * (cloud - 0.5) + 0.03 * (grain - 0.5))[..., None]

    # Blue along the ridge of the back and at the foot of the fins, and the ring round the stalk of the tail.
    ridge = step(0.050, 0.020, np.abs(x)) * (h > 0.3)
    colour = mix(colour, (52, 62, 58), 0.65 * ridge * step(1.24, 1.30, d) * step(1.98, 1.90, d))      # the groove of the folded spines
    colour = mix(colour, EDGE, 0.75 * step(0.085, 0.055, np.abs(x)) * step(0.045, 0.060, np.abs(x)) * (h > 0.3) * step(1.30, 1.40, d) * step(2.2, 2.1, d))
    colour = mix(colour, (96, 122, 246), 0.90 * step(0.095, 0.045, OUTLINE("top", d) - h) * step(0.105, 0.070, np.abs(x)) * step(2.18, 2.34, d) * step(3.75, 3.55, d))
    colour = mix(colour, (120, 150, 255), 0.85 * step(0.075, 0.025, h - OUTLINE("bot", d)) * step(0.105, 0.070, np.abs(x)) * step(2.52, 2.64, d) * step(3.75, 3.65, d))
    colour = tail_base(colour, d, h)
    colour = mix(colour, RING, smooth(step(3.55, 3.66, d) * step(3.84, 3.79, d + 0.2 * ragged)))
    return np.where((ring <= 7)[..., None], paint_head(colour, d, h, ring, t), colour)


def tail_base(colour, d, h):
    """The scaly foot of the tail fin, on the skin and on the fin alike: yellowish, with violet rows of scales."""
    spots = noise(d * 17, h * 13, 7) + 0.22 * np.sin(2 * np.pi * (d * 8 + 0.3 * noise(d * 5, h * 7, 8)))
    foot = mix(np.broadcast_to(np.array((206, 196, 160), float), colour.shape), (152, 160, 250), step(0.36, 0.56, spots))
    return mix(colour, foot, step(3.77, 3.83, d))


def paint_head(colour, d, h, ring, t):
    # Soft relief: a fuller cheek, a shaded brow and the hollow before the eye, the socket round it.
    colour = mix(colour, (190, 188, 136), 0.35 * step(0.34, 0.05, np.hypot(d - 0.82, (h - 0.36) * 1.5)) * (h > 0.1))
    away = np.hypot(d - EYE["d"], h - EYE["h"])
    colour = mix(colour, (92, 104, 84), 0.50 * step(0.21, 0.13, away))
    colour = mix(colour, (104, 112, 82), 0.45 * step(0.05, 0.0, np.abs(h - 0.71 - 0.4 * (d - 0.80))) * step(0.56, 0.70, d) * (d < 0.90))

    # Gill slit, a short dark crease above the foot of the pectoral fin, and a pale fold before it.
    slit, along = paintkit.polyline_distance(d, h, curve(GILL))
    colour = mix(colour, (188, 196, 158), 0.5 * step(0.075, 0.03, slit) * (d < 1.36))
    colour = mix(colour, (78, 82, 66), 0.75 * step(0.024, 0.008, slit) * step(0, 0.25, along) * step(1.05, 0.8, along))
    pit = np.hypot((d - 1.40) / 0.13, (h + 0.09) / 0.17)
    colour = mix(colour, (112, 108, 176), 0.55 * step(1.1, 0.6, pit))

    for points in EYE_LINES:
        distance, along = paintkit.polyline_distance(d, h, curve(points))
        shown = np.minimum(1, 6 * np.minimum(along + 0.08, 1.08 - along)) * (away > 0.115) * step(0.05, 0.13, t)      # they fade out on the crown
        colour = mix(colour, (218, 204, 104), 0.60 * step(0.040, 0.022, distance) * shown)
        colour = mix(colour, (64, 112, 214), 0.90 * step(0.018, 0.010, distance) * shown)

    # The two bright bands, with a ragged edge.
    tooth = 0.007 * np.sin(2 * np.pi * (d * 13 + h * 5))
    for points, half in ((UPPER_BAND, UPPER_HALF), (LOWER_BAND, LOWER_HALF)):
        colour = mix(colour, (84, 88, 84), 0.45 * stroke(d, h + 0.012, points, np.array(half) + 0.017, 0.012))
        distance, along = paintkit.polyline_distance(d, h, curve(points))
        width = np.interp(along, np.linspace(0, 1, len(half)), half) + tooth
        colour = mix(colour, BLUE, step(width + 0.006, width - 0.006, distance))
        colour = mix(colour, (156, 216, 255), 0.65 * step(0.6 * width, 0.2 * width, distance))
    # Behind the end of the upper band the skin shimmers violet.
    colour = mix(colour, (150, 136, 236), 0.55 * step(0.17, 0.04, np.hypot((d - 1.34) * 0.8, (h + 0.38) * 0.55)) * step(1.20, 1.26, d))

    # Thick lips of greyish green; a blue line rings them behind.
    lip = step(0.205, 0.190, d + 0.30 * np.maximum(0, -h - 0.10))
    colour = mix(colour, ramp(h, [-0.18, -0.02, 0.06, 0.20], [(144, 156, 132), (164, 174, 150), (150, 162, 136), (118, 130, 104)]), lip * (h < 0.215))
    colour = mix(colour, BLUE, stroke(d, h, LIP_LINE, [0.020, 0.020, 0.020, 0.018, 0.014]))
    colour = mix(colour, BLUE, stroke(d, h, LOWER_BAND[:3], [0.016, 0.020, 0.022]))
    return mix(colour, (66, 66, 62), 0.85 * step(0.175, 0.135, d) * (ring > 0.02) * (h < 0.014) * (h > -0.02))


def paint_jaw(attrs):
    d, h = attrs[..., 2] + LENGTH / 2, attrs[..., 1] - MOUTH
    colour = ramp(h, [-0.26, -0.16, -0.05], [(136, 148, 124), (152, 164, 140), (164, 174, 150)])
    behind = d + 0.45 * np.maximum(0, -h - 0.10)
    colour = mix(colour, ORANGE, step(0.195, 0.205, behind) * (h < -0.05))
    colour = mix(colour, BLUE, step(0.172, 0.180, behind) * step(0.212, 0.204, behind) * (h < -0.05))
    return mix(colour, (84, 82, 76), 0.75 * (h > -0.020))


def paint_eye(attrs):
    """A golden iris in a pale blue ring; the pupil is large and dark."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-1.0, 0.0, 1.0], [(188, 208, 226), (150, 168, 164), (112, 124, 96)])
    colour = np.where((radius < 0.73)[..., None], ramp(b, [-0.7, 0.7], [(250, 176, 66), (214, 138, 40)]), colour)
    colour = np.where((radius < 0.50)[..., None], (252, 214, 96), colour)
    colour = np.where((radius < 0.42)[..., None], (16, 22, 34), colour)
    return np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.17)) < 0.075)[..., None], (206, 226, 236), colour)


def sheet_of(fin, a):
    """For a fin of the midline: its place (d, h), how deep inside its edge each texel lies, and what it covers."""
    d, h = a[..., 0], a[..., 1]
    inside = within(d, h, fin.outline)
    return d, h, inside, inside > -0.004


def striped(colour, position, count, ray, strength):
    """Fine rays over a membrane; `position` counts from 0 to 1 across them."""
    return mix(colour, ray, strength * step(0.35, 0.80, np.cos(2 * np.pi * position * count)))


DUSKY = (112, 136, 160)


def paint_dorsal(fin, a):
    d, h, inside, alpha = sheet_of(fin, a)
    foot = h - OUTLINE("top", d)
    lean = (d - 0.88 * np.maximum(foot, 0) - 2.24) / 1.48       # the rays lean back
    colour = ramp(foot, [0.0, 0.10, 0.35, 0.75], [(112, 126, 196), (104, 126, 146), DUSKY, (104, 130, 158)])
    colour = striped(colour, lean, 22, (156, 174, 184), 0.42)
    front = step(0.10, 0.02, lean)
    colour = mix(colour, (72, 88, 116), 0.6 * step(0.090, 0.050, inside) * (1 - front))
    colour = mix(colour, EDGE, step(0.046, 0.034, inside) * (foot > 0.05))
    thread = step(3.02, 3.12, d) * step(1.70, 1.78, h)
    return mix(colour, (44, 58, 104), 0.85 * thread), alpha


def paint_anal(fin, a):
    d, h, inside, alpha = sheet_of(fin, a)
    foot = OUTLINE("bot", d) - h
    lean = (d - 0.72 * np.maximum(foot, 0) - 2.58) / 1.14
    colour = ramp(foot, [0.0, 0.10, 0.40, 0.75], [(118, 136, 210), (98, 118, 150), DUSKY, (90, 112, 152)])
    colour = striped(colour, lean, 19, (152, 168, 188), 0.38)
    colour = mix(colour, (66, 82, 118), 0.65 * step(0.125, 0.080, inside) * (lean > 0.08))
    return mix(colour, EDGE, step(0.066, 0.052, inside) * (foot > 0.03)), alpha


def paint_caudal(fin, a):
    d, h, inside, alpha = sheet_of(fin, a)
    e = np.abs(h - AXIS)
    # The scaly foot ends in a blue arc; beyond it the fin is dusky with fanned rays and an olive band before the hollow edge.
    fan = np.arctan2(h - AXIS, d - 3.30)
    colour = ramp(d, [4.05, 4.25, 4.5, 5.1], [(116, 130, 150), (120, 138, 154), (112, 130, 150), (72, 84, 118)])
    colour = striped(colour, fan, 17, (156, 166, 164), 0.40)
    hollow = np.interp(e, [0, 0.25, 0.50, 0.715, 0.88, 0.985, 1.10], [4.515, 4.505, 4.50, 4.56, 4.69, 4.85, 5.115]) - d
    colour = mix(colour, (196, 194, 84), 0.80 * step(0.175, 0.140, hollow) * step(0.055, 0.080, hollow) * step(1.0, 0.9, e))
    colour = mix(colour, tail_base(colour, np.maximum(d, 3.84), h), step(4.115, 4.095, d + 0.20 * e))
    colour = mix(colour, RING, step(0.034, 0.024, np.abs(d + 0.20 * e - 4.125)))
    colour = mix(colour, EDGE, step(0.052, 0.040, inside) * (d > 4.0))
    outer = step(0.026, 0.014, inside) * (hollow > 0.10) * (d > 4.08)
    colour = mix(colour, (40, 58, 124), 0.75 * outer)
    return mix(colour, (46, 60, 118), 0.75 * step(4.78, 4.95, d)), alpha


def paint_pectoral(m):
    m.along, m.ray, m.inside, m.across = (values[:, 0] for values in (m.along, m.ray, m.inside, m.across))
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(138, 150, 226), (182, 186, 206), (214, 210, 182), (226, 216, 176)])
    ray = m.ray < 0.0085
    colour = mix(colour, mix(np.broadcast_to(np.array((90, 130, 246), float), colour.shape), (190, 178, 142), step(0.40, 0.75, m.along)), 0.80 * ray)
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_trigger(a):
    """The spines, the first one stout with a blue front edge, and a brown web between them."""
    p, q = a[..., 0], a[..., 1]
    inside = within(p, q, curve(TRIGGER_OUTLINE))
    colour = ramp(q - 0.22 * p, [0.0, 0.25, 0.55], [(132, 122, 82), (118, 108, 74), (92, 84, 66)])
    colour = mix(colour, (64, 58, 48), 0.7 * step(0.030, 0.015, inside) * (p > 0.2))
    spine, _ = paintkit.polyline_distance(p, q, curve(SPINE))
    colour = mix(colour, (70, 72, 66), step(0.052, 0.044, spine))
    front = p - np.interp(q, [s[1] for s in SPINE], [s[0] for s in SPINE])
    return mix(colour, EDGE, 0.9 * (front < 0.006) * (spine < 0.05)), inside > -0.004


def paint_flap(fin, a):
    d, h, inside, alpha = sheet_of(fin, a)
    colour = ramp(d, [2.0, 2.3, 2.5], [(226, 208, 104), (200, 196, 140), (150, 158, 228)])
    colour = striped(colour, d + 0.5 * h, 14, (140, 128, 108), 0.35)
    return mix(colour, (112, 116, 160), 0.7 * step(0.030, 0.015, inside) * (d > 2.05)), alpha


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs[mask]), True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (120, 72, 66), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    painters = {"dorsal_1": lambda fin, a: paint_trigger(a), "dorsal_2": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pelvic": paint_flap,
                "pectoral": lambda fin, a: paint_pectoral(paintkit.FinMap(a[:, None, 0], a[:, None, 1], fin.rays))}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(parts.get(name), attrs[mask])
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def hinge(axis, degrees, pitch=0.0):
    """Keyframe of a turn about any axis, after a pitch about X: positive degrees move what stands
    above the axis to the animal's left."""
    (ax, ay, az), angle = unit(axis), np.radians(degrees)
    cross = np.array([[0, -az, ay], [az, 0, -ax], [-ay, ax, 0]])
    turn = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
    c, s = np.cos(np.radians(-pitch)), np.sin(np.radians(-pitch))
    turn = turn @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return (-np.degrees(np.arctan2(turn[2, 1], turn[2, 2])), np.degrees(np.arcsin(turn[2, 0])), np.degrees(np.arctan2(turn[1, 0], turn[0, 0])))


def wave_fins(clip, cycles, amplitude, lag):
    """The engine of a triggerfish: soft dorsal and anal fin swing to the same side together, each turning
    about its own foot, and the hind halves follow the front ones, so that the wave runs backwards."""
    parts = fins()
    for bone, part, sign in (("dorsal_fin_2", "dorsal_2", 1), ("anal_fin", "anal", -1)):
        for name, columns, delay, share in ((bone, (0, SPLIT), 0, 0.95), (f"{bone}_rear", (SPLIT, -1), lag, 1.0)):
            start, end = parts[part].foot(*columns)
            clip.rotate(name, lambda phase, a=end - start, l=delay, s=sign * share * amplitude: hinge(a, s * animkit.sine(phase, cycles, l)))


def animations():
    clips = {}

    # Hovering: the two fins wave slowly, the pectorals flutter, the fish breathes, and once in a while it
    # lifts its first spine a little.
    idle = animkit.Clip(3.0, 72)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 0.5, 40), ("tail", 1.4, 90), ("caudal_fin", 2.6, 140)])
    wave_fins(idle, 3, 18, 20)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-6 + 13 * animkit.sine(phase, 5, l)), s * 9 * animkit.sine(phase, 5, l + 80)))
    idle.rotate("jaw", lambda phase: (4.5 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (18 * np.sin(np.pi * phase) ** 4, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.1 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: the same wave, faster and wider. The body stays stiff and the tail only steers.
    swim = animkit.Clip(2.0, 80)
    animkit.yaw_wave(swim, [("body", 0.5, 0), ("rear", -0.6, 30), ("tail", 1.5, 90), ("caudal_fin", 3.0, 140)])
    wave_fins(swim, 4, 25, 20)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (3 + 10 * animkit.sine(phase, 4, l)), s * 7 * animkit.sine(phase, 4, l + 80)))
    swim.hold("dorsal_fin_1", "rotation", (-10, 0, 0))
    clips["swim"] = swim

    # Fleeing: now the tail does the work. The spines lie in their groove, all other fins are held close.
    dart = animkit.Clip(0.18, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 9.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 165)])
    dart.hold("dorsal_fin_1", "rotation", (-14, 0, 0))
    parts = fins()
    for bone, part, sign in (("dorsal_fin_2", "dorsal_2", 1), ("anal_fin", "anal", -1)):
        # Both halves lean back into the body as one piece: the hind one follows the turn about the foot of the front one.
        start, end = parts[part].foot(0, SPLIT)
        angle, (_, up, back) = np.radians(11 * sign), end - start
        follow = (0, np.cos(angle) * up - np.sin(angle) * back - up, np.sin(angle) * up + np.cos(angle) * back - back)
        for name, shift in ((bone, (0, 0, 0)), (f"{bone}_rear", follow)):
            dart.hold(name, "rotation", (-11 * sign, 0, 0)).hold(name, "position", tuple(np.add(shift, (0, -0.04 * sign, 0))))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 23, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side with the first spine locked upright. Two bursts in which head
    # and tail curl up off the ground and slap back, then a pause with a twitch; gasping all the while.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.94 + 0.28 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -13), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("dorsal_fin_1", "rotation", (FOLDED - 4, 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (22, 0, 0))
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
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
