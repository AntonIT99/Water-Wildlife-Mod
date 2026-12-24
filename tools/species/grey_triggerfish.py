"""Grey triggerfish (Balistes capriscus): model, texture and animations.

    python tools/species/grey_triggerfish.py            writes the three asset files
    python tools/species/grey_triggerfish.py --layout   writes a texture that shows the layout instead

An adult of 36 cm total length at real size: 16 units to the block, so 5.76 units from the lips to the lobes of
the tail; the threads in which these end reach a little further. Lengths below are `d`, units behind the tip of the
lips; heights are `h`, units above the line on which the jaws meet, or `y` above the entity's origin. The outline is
the mean of four photographs exactly from the side, laid over each other at the mouth and the stalk of the tail:
the body without fins is 39 % of the total length deep, the eye sits at 16 % high on the head, the first dorsal spine
at 22 %, the soft dorsal fin starts at 43 %, the stalk of the tail is thinnest at 74 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "grey_triggerfish"
WIDTH, HEIGHT = 256, 192
DENSITY = 43        # texels per unit: a texel is about 1.5 mm of fish
EYE_DENSITY = 62
LENGTH = 5.76
MOUTH = 1.33        # height of the line where the jaws meet


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: back and belly as heights above the mouth, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.100, -0.110, 0.100),
    (0.08, 0.200, -0.205, 0.160),
    (0.20, 0.330, -0.300, 0.192),
    (0.42, 0.560, -0.470, 0.246),
    (0.70, 0.808, -0.675, 0.306),
    (1.02, 1.050, -0.832, 0.372),
    (1.34, 1.198, -0.922, 0.430),
    (1.66, 1.262, -0.968, 0.462),
    (2.00, 1.282, -0.980, 0.470),
    (2.35, 1.280, -0.915, 0.456),
    (2.62, 1.240, -0.790, 0.428),
    (3.00, 1.105, -0.635, 0.368),
    (3.42, 0.850, -0.445, 0.290),
    (3.80, 0.600, -0.160, 0.214),
    (4.02, 0.510, 0.015, 0.166),
    (4.25, 0.474, 0.088, 0.126),
    (4.40, 0.494, 0.070, 0.096),
    (4.55, 0.555, 0.015, 0.062),
])
MOUTH_CORNER = 0.20
JOINTS = (2.62, 3.80, 4.25)       # body | rear | tail | caudal fin
AXIS = 0.285                      # height of the middle of the tail stalk
HEAD_SHAPE = [(0.38, 0.012), (0.71, 0.050), (0.91, 0.185), (1.00, 0.50), (0.87, 0.755), (0.49, 0.93)]
BODY_SHAPE = [(0.29, 0.016), (0.58, 0.068), (0.86, 0.215), (1.00, 0.480), (0.87, 0.73), (0.48, 0.92)]
REAR_SHAPE = [(0.32, 0.028), (0.64, 0.110), (0.89, 0.27), (1.00, 0.48), (0.86, 0.71), (0.45, 0.92)]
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
    ring[:, 2] += np.interp(d, [0.0, 0.12], [0.040, 0.0]) * ring[:, 0] / half_width(d)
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
    end = section(4.55, END_SHAPE) * (0.16, 1, 1)     # not quite closed: a face in the plane of the fin would flicker
    end[:, 1] = MOUTH + AXIS + (end[:, 1] - MOUTH - AXIS) * 0.97
    return [
        snout(0.00, [(0.48, 0.05), (0.84, 0.22), (0.98, 0.60)]),
        snout(0.08, [(0.46, 0.05), (0.82, 0.20), (0.98, 0.52)]),
        corner,
        *(section(d, HEAD_SHAPE) for d in (0.42, 0.70, 1.02, 1.34)),
        *(section(d, BODY_SHAPE) for d in (1.66, 2.00, 2.35, JOINTS[0])),
        section(3.00, REAR_SHAPE),
        section(3.42, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(4.04, TAIL_SHAPE),
        section(JOINTS[2], END_SHAPE),
        end,
    ]


CORNER_RING, EYE_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 10, 13, 15
EYE = dict(d=0.910, h=0.735, radius=0.128)
EYE_SIZE = int(np.ceil(EYE["radius"] * 2 * EYE_DENSITY)) + 4

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_2": (2, 118), "caudal": (76, 118), "anal": (158, 125), "pectoral": (205, 2), "pelvic": (205, 42), "dorsal_1": (205, 63),
          "eye": (236, 2), "mouth": (248, 21), "jaw": (240, 22)}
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
SPINE = [(0.0, -0.02), (0.050, 0.27), (0.125, 0.52), (0.225, 0.740)]      # the first spine, curved back


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, h)."""
    # Soft dorsal: tall and pointed, the hind edge a little hollow.
    dorsal = Sheet([(2.47, 1.23), (2.62, 1.40), (2.80, 1.60), (3.00, 1.78), (3.20, 1.91), (3.36, 1.985), (3.46, 2.000), (3.50, 1.86), (3.56, 1.63), (3.67, 1.32), (3.81, 1.00), (3.96, 0.70), (4.04, 0.52),
                    (4.00, 0.42), (3.4, 0.72), (2.8, 1.05)],
                   [((2.42, 1.20), (3.02, 1.87)), ((2.76, 1.05), (3.50, 2.075)), ((3.18, 0.86), (3.68, 1.50)), ((3.60, 0.60), (3.90, 0.93)), ((4.02, 0.38), (4.09, 0.50))])
    anal = Sheet([(2.72, -0.72), (2.84, -0.90), (3.00, -1.06), (3.20, -1.20), (3.38, -1.29), (3.53, -1.320), (3.60, -1.18), (3.68, -0.94), (3.80, -0.66), (3.93, -0.36), (4.04, -0.08), (4.05, 0.04),
                  (4.00, 0.12), (3.5, -0.28), (3.0, -0.56)],
                 [((2.67, -0.68), (3.10, -1.235)), ((3.00, -0.56), (3.57, -1.395)), ((3.34, -0.42), (3.78, -0.85)), ((3.68, -0.12), (3.96, -0.41)), ((4.02, 0.14), (4.10, 0.02))])
    # Tail fin: a hollow edge between two lobes drawn out to threads; both halves are alike, but the upper thread is longer.
    outer = [(4.42, 0.200), (4.56, 0.320), (4.74, 0.460), (4.95, 0.580), (5.20, 0.680), (5.48, 0.750), (5.76, 0.785)]
    inner = [(5.76, 0.735), (5.60, 0.690), (5.48, 0.620), (5.415, 0.500), (5.405, 0.300)]
    outline = [(d, AXIS + e) for d, e in outer] + [(6.02, AXIS + 0.800), (6.22, AXIS + 0.795), (6.22, AXIS + 0.765), (6.02, AXIS + 0.762)] + [(d, AXIS + e) for d, e in inner] + [(5.44, AXIS)]
    outline += [(d, AXIS - e) for d, e in inner[::-1]] + [(5.98, AXIS - 0.764), (6.10, AXIS - 0.767), (6.10, AXIS - 0.797), (5.98, AXIS - 0.800)] + [(d, AXIS - e) for d, e in outer[::-1]]
    caudal = Sheet(outline, [((d, AXIS + a), (e, AXIS + b)) for d, a, e, b in ((6.13, -0.825, 6.13, -0.735), (5.36, -0.785, 5.56, -0.600), (4.80, -0.560, 5.47, -0.480), (4.40, -0.190, 5.48, -0.180),
                                                                               (4.40, 0.190, 5.48, 0.180), (4.80, 0.560, 5.47, 0.480), (5.36, 0.785, 5.56, 0.600), (6.25, 0.830, 6.25, 0.730))])

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral fin is small and round.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.3, 0.2, 0.6, 1], [0.32, 0.44, 0.53, 0.575, 0.565, 0.46])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-46, -4, 36]))
        base = np.array([0.0, 0.125 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))

    # There are no pelvic fins, only the end of the pelvic bone: a short rough spine with a flap of skin.
    flap = Sheet([(2.08, -0.92), (2.22, -1.015), (2.42, -1.045), (2.50, -0.98), (2.64, -0.79), (2.58, -0.72), (2.3, -0.85)], [((2.02, -0.90), (2.08, -1.03)), ((2.38, -0.82), (2.47, -1.09)), ((2.64, -0.70), (2.69, -0.79))])
    return {"dorsal_2": dorsal, "anal": anal, "caudal": caudal, "pectoral": Fin(pectoral, [0, 3, 6, 9, 13], embed=0.07), "pelvic": flap}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right pectoral fin and of the first dorsal: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.418, MOUTH + 0.110, z(1.38)])
PECTORAL_ALONG = unit([0.42, -0.02, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, -0.20]), PECTORAL_ALONG))
TRIGGER = 1.29      # length at which the first spine stands
FOLDED = 48         # degrees by which it leans back at rest
TRIGGER_ORIGIN = np.array([0, float(top(TRIGGER)) - 0.014, z(TRIGGER)])
# The first dorsal fin as if raised: p runs level, q upwards. Its foot climbs with the back.
TRIGGER_OUTLINE = [(-0.016, -0.02), (0.035, 0.29), (0.105, 0.54), (0.215, 0.755), (0.243, 0.740), (0.225, 0.54), (0.29, 0.38), (0.42, 0.250), (0.56, 0.255), (0.655, 0.335), (0.68, 0.26), (0.84, 0.175), (0.45, 0.02)]
TRIGGER_HULL = [(-0.045, -0.05), (0.07, 0.775), (0.275, 0.775), (0.89, 0.13)]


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
    body = model.bone("body", "root", (0, MOUTH + 0.04, z(2.05)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, MOUTH - 0.015, z(0.23)))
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
                                            *strips(loft, range(FIRST_TAIL, FIRST_CAUDAL), SLENDER), *strips(loft, [FIRST_CAUDAL], (0, 2, 5, POINTS - 1))):
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:      # palate and back of the mouth
            mesh.add(points, patch("mouth", 4), inside=(0, MOUTH + 0.3, z(0.18)), island="mouth")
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
    chin = Loft([jaw_ring(0.016, 0.96, tongue=0.003), jaw_ring(0.090), jaw_ring(0.220, 1.015) - (0, 0.005, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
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
                                   [(x + (p + 0.06) * DENSITY, y + (0.80 - q) * DENSITY) for p, q in TRIGGER_HULL], outward=(-1, 0, 0), island="dorsal_1", attrs=TRIGGER_HULL)
    for side in ("right", "left"):
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral", outward=(1, 0.2, 0),
                                 mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.012)
    # From afar the lower lip has its own colour. The front of the lips is closed, and as large as their thickest
    # part, since the ring there is left out.
    lip = [chin.flat[a][b] + chin_corner + (0, 3.5 * (b == 1)) for a, b in ((0, 1), (1, 1), (1, 2), (0, 2))]    # below the dark line of the mouth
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

BLUE = (164, 194, 222)      # dots of the back and marks of the fins
EDGE = (122, 154, 200)      # edges of the fins
DARK = (78, 80, 76)         # the bars
GILL = [(1.300, 0.500), (1.275, 0.400), (1.275, 0.280), (1.310, 0.160)]


def crossed(d, h, size):
    """The net of the scales, which slants down and up: the place within it, counted in scales."""
    return (d * 0.80 + h * 0.60) / size, (d * 0.74 - h * 0.67) / size


def net(d, h, size):
    """How close each place is to the seams between the scales."""
    return sum(np.abs(np.cos(np.pi * way)) ** 4 for way in crossed(d, h, size)) / 2


def smooth(t):
    return t * t * (3 - 2 * t)


def dots(d, h, size, share, seed):
    """Rounded dots, one on some of the scales; now and then two neighbours run together to a short worm."""
    u, v = crossed(d, h, size)
    column, row = np.floor(u), np.floor(v)
    here = paintkit.cell_random(column, row, seed) < share
    x = u - column - 0.5 + 0.30 * (paintkit.cell_random(column, row, seed + 2) - 0.5)
    y = v - row - 0.5
    joined = paintkit.cell_random(column, np.floor(row / 2), seed + 1) < 0.45
    toward = np.where(row % 2 == 0, 1, -1) * y > 0
    y = np.where(joined & toward, 0, y)
    return here * step(0.48, 0.16, np.hypot(x, y))


def bars(d, h):
    """The three broad, vague bars across the back, which fade on the flank, and the pale saddles between them."""
    ragged = 0.16 * (noise(d * 4, h * 4, 5) - 0.5) + 0.07 * (noise(d * 10, h * 10, 6) - 0.5)
    dark = np.zeros(np.shape(d))
    for centre, half, foot, slant, strength in ((1.60, 0.23, 0.05, 0.02, 0.95), (2.70, 0.29, 0.10, -0.06, 0.90), (3.58, 0.21, 0.20, -0.10, 0.72)):
        side = np.abs(d + slant * (h - 0.8) - centre) + ragged
        dark = np.maximum(dark, strength * smooth(step(half + 0.10, half - 0.12, side)) * smooth(step(foot - 0.20, foot + 0.45, h + ragged)))
    pale = np.zeros(np.shape(d))
    for centre, half in ((2.14, 0.22), (3.16, 0.13)):
        pale = np.maximum(pale, smooth(step(half + 0.10, half - 0.12, np.abs(d - centre) + ragged)))
    return dark, pale * smooth(step(-0.20, 0.35, h))


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - MOUTH
    cloud = noise(d * 3.2, t * 7, 1)
    ragged = 0.12 * (noise(d * 6, h * 6, 5) - 0.5)

    # Ground: grey with a hint of olive, darkest on the back and nearly white on the belly.
    colour = ramp(t + 0.4 * ragged, [0.0, 0.10, 0.24, 0.42, 0.62, 0.80, 1.0],
                  [(112, 113, 102), (132, 134, 122), (170, 173, 161), (192, 196, 187), (215, 218, 211), (228, 230, 224), (236, 236, 230)])
    trunk = step(1.20, 1.45, d)
    dark, pale = bars(d, h)
    colour = mix(colour, (212, 215, 204), 0.66 * pale * trunk)
    colour = mix(colour, DARK, 0.68 * dark)
    # The stalk of the tail is darker again above and pale below.
    colour = mix(colour, (120, 122, 114), 0.40 * step(3.95, 4.20, d) * step(0.20, 0.40, h))

    # Dark blotch behind and below the pectoral fin, which breaks up into flecks downwards.
    blotch = np.hypot((d - 1.72) / 0.42, (h + 0.06) / 0.40) + 1.6 * ragged
    colour = mix(colour, (84, 88, 88), 0.72 * smooth(step(1.10, 0.45, blotch)))
    around = smooth(step(1.0, 0.35, np.hypot((d - 1.80) / 0.80, (h + 0.32) / 0.46)))
    colour = mix(colour, (112, 116, 118), 0.62 * around * dots(d, h, 0.108, 0.72, 21))

    # Plates of the skin: a fine net, only hinted, stronger on the trunk.
    colour = mix(colour, colour * 0.72, 0.50 * net(d, h, 0.115) * (0.45 + 0.55 * trunk) * step(4.7, 4.4, d) * step(0.18, 0.30, d))

    # Small pale blue dots on the upper body, clearest on the dark bars.
    upper = step(-0.05, 0.35, h + ragged) * step(1.30, 1.50, d) * step(0.02, 0.07, t)
    colour = mix(colour, BLUE, (0.44 + 0.22 * dark) * upper * dots(d, h, 0.108, 0.66, 11))
    colour *= (1 + 0.08 * (cloud - 0.5))[..., None]

    # A dark groove for the folded spines, and dark skin along the feet of the soft fins, with a pale line below it.
    ridge = step(0.055, 0.025, np.abs(x)) * (h > 0.3)
    colour = mix(colour, (70, 72, 68), 0.70 * ridge * step(1.24, 1.30, d) * step(2.18, 2.08, d))
    below = OUTLINE("top", d) - h
    colour = mix(colour, (72, 78, 86), 0.70 * step(0.085, 0.035, below) * step(2.40, 2.55, d) * step(4.05, 3.90, d))
    # The darkest spot of all lies at the front end of the soft dorsal fin.
    colour = mix(colour, (56, 58, 60), 0.80 * smooth(step(0.20, 0.06, np.hypot((d - 2.52) * 0.8, below))))
    above = h - OUTLINE("bot", d)
    colour = mix(colour, (146, 158, 172), 0.55 * step(0.080, 0.030, above) * step(2.70, 2.82, d) * step(4.05, 3.90, d))
    colour = tail_base(colour, d, h)
    return np.where((ring <= 6)[..., None], paint_head(colour, d, h, ring, t), colour)


def tail_base(colour, d, h):
    """The scaly foot of the tail fin, on the skin and on the fin alike."""
    foot = np.broadcast_to(np.array((142, 146, 140), float), colour.shape)
    foot = mix(foot, (176, 178, 168), 0.6 * step(0.25, 0.0, h))
    foot = mix(foot, (104, 112, 122), 0.55 * net(d, h, 0.115))
    foot = mix(foot, BLUE, 0.55 * dots(d, h, 0.108, 0.60, 11))
    return mix(colour, foot, smooth(step(4.34, 4.52, d)))


def paint_head(colour, d, h, ring, t):
    before = step(1.38, 1.05, d)
    # Forehead and snout a shade browner and darker, the cheek fuller and lighter.
    colour = mix(colour, (134, 128, 112), 0.55 * before * smooth(step(0.42, 0.10, t)))
    colour = mix(colour, (196, 197, 182), 0.45 * step(0.42, 0.05, np.hypot(d - 0.86, (h - 0.10) * 1.2)))
    away = np.hypot(d - EYE["d"], h - EYE["h"])
    colour = mix(colour, (96, 100, 94), 0.55 * step(0.235, 0.140, away))
    # The groove before the eye, with the nostrils above it.
    groove, along = paintkit.polyline_distance(d, h, [(0.56, 0.560), (0.78, 0.680)])
    colour = mix(colour, (88, 88, 78), 0.65 * step(0.040, 0.012, groove) * step(-0.05, 0.4, along))
    # Faint blue lines run from the eye.
    for line in ([(1.03, 0.62), (1.13, 0.46), (1.17, 0.28)], [(1.06, 0.76), (1.20, 0.66), (1.27, 0.55)], [(0.80, 0.60), (0.60, 0.43), (0.42, 0.33)]):
        distance, along = paintkit.polyline_distance(d, h, curve(line))
        colour = mix(colour, (134, 170, 206), 0.50 * step(0.030, 0.010, distance) * step(1.0, 0.7, along))

    # Gill slit: a short dark crease above the foot of the pectoral fin, a pale fold before it.
    slit, along = paintkit.polyline_distance(d, h, curve(GILL))
    colour = mix(colour, (206, 210, 200), 0.55 * step(0.085, 0.035, slit) * (d < 1.29))
    colour = mix(colour, (58, 60, 58), 0.85 * step(0.034, 0.012, slit) * step(-0.05, 0.2, along) * step(1.05, 0.85, along))

    # Thick pale lips.
    lip = step(0.215, 0.185, d + 0.30 * np.maximum(0, -h - 0.10))
    colour = mix(colour, ramp(h, [-0.22, -0.02, 0.08, 0.24], [(214, 206, 194), (222, 212, 200), (206, 196, 184), (156, 150, 136)]), lip * (h < 0.27))
    colour = mix(colour, (122, 118, 106), 0.55 * step(0.026, 0.008, np.abs(d - 0.225 + 0.12 * h)) * (h > -0.05) * (h < 0.27))
    return mix(colour, (76, 70, 64), 0.85 * step(0.215, 0.170, d) * (ring > 0.02) * (h < 0.022) * (h > -0.022))


def paint_jaw(attrs):
    d, h = attrs[..., 2] + LENGTH / 2, attrs[..., 1] - MOUTH
    colour = ramp(h, [-0.30, -0.18, -0.05], [(214, 210, 198), (216, 208, 196), (226, 214, 202)])
    behind = d + 0.45 * np.maximum(0, -h - 0.10)
    colour = mix(colour, (158, 152, 140), 0.6 * step(0.032, 0.010, np.abs(behind - 0.205)) * (h < -0.05))
    return mix(colour, (84, 76, 70), 0.75 * (h > -0.014))


def paint_eye(attrs):
    """A dark socket, a grey blue iris with a thin pale ring, and a large dark pupil."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-1.0, 0.0, 1.0], [(148, 158, 158), (116, 128, 132), (88, 98, 102)])
    colour = np.where((radius < 0.76)[..., None], ramp(b, [-0.7, 0.7], [(144, 168, 180), (70, 124, 186)]), colour)
    colour = np.where((radius < 0.56)[..., None], (226, 214, 176), colour)
    colour = np.where((radius < 0.43)[..., None], (18, 24, 34), colour)
    return np.where((np.maximum(np.abs(a + 0.19), np.abs(b - 0.19)) < 0.080)[..., None], (206, 222, 232), colour)


def sheet_of(fin, a):
    """For a fin of the midline: its place (d, h), how deep inside its edge each texel lies, and what it covers."""
    d, h = a[..., 0], a[..., 1]
    inside = within(d, h, fin.outline)
    return d, h, inside, inside > -0.006


def marbled(colour, lean, foot, count, strength):
    """Blue marks along the rays of a fin: lines that waver near its front, and break up into rows of dots behind."""
    ray = np.floor(lean * count + 0.5)
    across = np.cos(2 * np.pi * (lean * count + 0.42 * (noise(lean * 9, foot * 7, 31) - 0.5)))
    broken = np.cos(2 * np.pi * (foot / 0.19 + paintkit.cell_random(ray, 0, 32)))
    solid = np.maximum(step(0.36, 0.10, lean), step(-0.5, 0.35, broken))
    colour = mix(colour, (76, 88, 108), 0.40 * step(-0.2, -0.9, across))
    return mix(colour, BLUE, strength * step(0.10, 1.0, across) * solid)


def paint_dorsal(fin, a):
    d, h, inside, alpha = sheet_of(fin, a)
    foot = h - OUTLINE("top", d)
    lean = (d - 0.72 * np.maximum(foot, 0) - 2.46) / 1.56       # the rays lean back
    colour = ramp(foot, [0.0, 0.10, 0.40, 1.0], [(84, 92, 104), (116, 130, 146), (112, 126, 144), (98, 114, 140)])
    colour = marbled(colour, lean, foot, 13, 0.54 * step(0.05, 0.12, foot))
    return mix(colour, EDGE, 0.80 * step(0.045, 0.020, inside) * (foot > 0.05)), alpha


def paint_anal(fin, a):
    d, h, inside, alpha = sheet_of(fin, a)
    foot = OUTLINE("bot", d) - h
    lean = (d - 0.72 * np.maximum(foot, 0) - 2.72) / 1.30
    colour = ramp(foot, [0.0, 0.10, 0.40, 0.90], [(132, 144, 154), (122, 138, 152), (112, 128, 146), (96, 112, 140)])
    colour = marbled(colour, lean, foot, 11, 0.54 * step(0.04, 0.10, foot))
    return mix(colour, EDGE, 0.80 * step(0.045, 0.020, inside) * (foot > 0.03)), alpha


def paint_caudal(fin, a):
    d, h, inside, alpha = sheet_of(fin, a)
    fan = np.arctan2(h - AXIS, d - 3.75)
    colour = ramp(d, [4.6, 4.9, 5.3, 5.8], [(112, 122, 134), (106, 118, 134), (100, 114, 136), (84, 96, 120)])
    across = np.cos(2 * np.pi * fan * 8.5)
    colour = mix(colour, (72, 84, 104), 0.42 * step(-0.2, -0.9, across))
    colour = mix(colour, BLUE, 0.46 * step(0.15, 0.95, across) * step(-0.7, 0.1, np.cos(2 * np.pi * (d / 0.19 + paintkit.cell_random(np.floor(fan * 8.5 + 0.5), 0, 9)))) * step(5.75, 5.40, d))
    colour = mix(colour, tail_base(colour, np.maximum(d, 4.52), h), smooth(step(4.86, 4.68, d + 0.15 * np.abs(h - AXIS))))
    return mix(colour, EDGE, (0.70 - 0.45 * step(0.55, 0.40, np.abs(h - AXIS))) * step(0.045, 0.020, inside) * step(4.6, 4.8, d) * step(5.80, 5.60, d)), alpha


def paint_pectoral(m):
    m.along, m.ray, m.inside, m.across = (values[:, 0] for values in (m.along, m.ray, m.inside, m.across))
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(108, 112, 112), (86, 94, 104), (92, 102, 118), (112, 126, 148)])
    colour = mix(colour, (150, 180, 214), 0.62 * step(0.022, 0.006, m.ray) * step(0.05, 0.30, m.along) * ((m.cell[:, 0] + (m.across > 0.5)) % 2 == 0))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_trigger(a):
    """The spines, the first one stout and rough, with a dusky web between them."""
    p, q = a[..., 0], a[..., 1]
    inside = within(p, q, curve(TRIGGER_OUTLINE))
    colour = ramp(q - 0.22 * p, [0.0, 0.25, 0.70], [(112, 116, 112), (96, 104, 112), (84, 96, 112)])
    colour = mix(colour, EDGE, 0.45 * step(0.040, 0.015, inside) * (p > 0.25))
    spine, along = paintkit.polyline_distance(p, q, curve(SPINE))
    return mix(colour, ramp(along, [0, 0.5, 1], [(150, 148, 134), (178, 174, 162), (206, 198, 188)]), step(0.056, 0.036, spine)), inside > -0.006


def paint_flap(fin, a):
    d, h, inside, alpha = sheet_of(fin, a)
    colour = ramp(d, [2.1, 2.4, 2.6], [(206, 204, 194), (172, 176, 172), (146, 154, 160)])
    colour = mix(colour, (124, 128, 130), 0.40 * step(0.2, 0.9, np.cos(2 * np.pi * (d + 0.5 * h) * 9)))
    return mix(colour, (104, 112, 124), 0.6 * step(0.040, 0.015, inside) * (d > 2.15)), alpha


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
    flop.track("root", "position", lambda phase: (0, -0.90 + 0.28 * max(0.0, -curl(phase)), 0))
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
