"""Titan triggerfish (Balistoides viridescens): model, texture and animations.

    python tools/species/titan_triggerfish.py            writes the asset files, those of the young included
    python tools/species/titan_triggerfish.py --layout   writes a texture that shows the layout instead

An adult of 50 cm total length at real size: 16 units to the block, so 8 units from the lips to the tips of
the tail. Lengths below are `d`, units behind the tip of the lips; heights are `h`, units above the line on
which the jaws meet, or `y` above the entity's origin. Proportions are measured from photographs of living fish
from the side: the body without fins is 43 % of the total length deep, the eye sits at 26 % high on the head,
the first dorsal spine stands at 32 %, the stalk of the tail is thinnest at 80 %, a good way above the mouth.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "titan_triggerfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 50        # texels per unit: a texel is about a millimetre and a quarter of fish
EYE_DENSITY = 72
LENGTH = 8.0
MOUTH = 1.70        # height of the line where the jaws meet


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: back and belly as heights above the mouth, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.330, -0.390, 0.270),
    (0.18, 0.475, -0.560, 0.375),
    (0.34, 0.500, -0.625, 0.372),
    (0.50, 0.600, -0.700, 0.425),
    (0.80, 0.810, -0.850, 0.452),
    (1.20, 1.130, -1.030, 0.520),
    (1.60, 1.440, -1.170, 0.590),
    (2.00, 1.680, -1.290, 0.650),
    (2.40, 1.840, -1.385, 0.700),
    (2.80, 1.930, -1.445, 0.730),
    (3.20, 1.955, -1.465, 0.740),
    (3.60, 1.935, -1.440, 0.725),
    (4.00, 1.860, -1.350, 0.685),
    (4.40, 1.720, -1.180, 0.620),
    (4.80, 1.510, -0.945, 0.540),
    (5.20, 1.240, -0.660, 0.445),
    (5.60, 0.965, -0.360, 0.350),
    (6.00, 0.760, -0.110, 0.268),
    (6.30, 0.670, -0.025, 0.218),
    (6.56, 0.660, -0.010, 0.172),
    (6.95, 0.735, -0.085, 0.095),
])
MOUTH_CORNER = 0.50
JOINTS = (4.24, 6.00, 6.56)       # body | rear | tail | caudal fin
AXIS = 0.325                      # height of the middle of the tail stalk
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face. The head
# is a tall wedge: a narrow forehead between the eyes, widest low down in the cheeks.
HEAD_SHAPE = [(0.30, 0.018), (0.58, 0.080), (0.82, 0.235), (1.00, 0.53), (0.91, 0.765), (0.54, 0.94)]
BODY_SHAPE = [(0.27, 0.018), (0.55, 0.075), (0.84, 0.225), (1.00, 0.49), (0.88, 0.745), (0.50, 0.925)]
REAR_SHAPE = [(0.32, 0.030), (0.64, 0.110), (0.90, 0.27), (1.00, 0.48), (0.86, 0.71), (0.46, 0.92)]
# Where faces grow fewer towards the tail, the points left out lie on the lines between the others: no slit opens.
TAIL_SHAPE = [(0.39, 0.075), (0.78, 0.15), (0.89, 0.325), (1.00, 0.50), (0.82, 0.79), (0.41, 0.895)]
END_SHAPE = [(0.45, 0.05), (0.90, 0.10), (0.913, 0.30), (0.9256, 0.50), (0.95, 0.88), (0.475, 0.94)]
POINTS = 8      # of a half ring
SLENDER = (0, 2, 4, 5, 7)   # the points that count on the tail stalk; the others lie on the lines between them
WIDEST = 4      # index of the widest point: the texture is anchored there


GAPE = 0.055     # each lip is this far from the closed line at the front: the teeth show, as in most living ones


def top(d):
    return MOUTH + OUTLINE("top", d)


def bot(d):
    return MOUTH + OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(d, shape):
    """Half ring at the length `d`."""
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for fx, fy in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def parted(d):
    """How far the lips stand from the line of the mouth."""
    return GAPE * max(0.0, 1 - d / MOUTH_CORNER)


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, b, lip = half_width(d) * scale, bot(d), MOUTH - parted(d)
    return [(w, lip, z(d)), (0.94 * w, b + 0.45 * (lip - b), z(d)), (0.58 * w, b + 0.10 * (lip - b), z(d)), (0, b, z(d))]


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate.
    `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, t, lip = half_width(d), top(d), MOUTH + parted(d)
    ring = np.array([(0, t, z(d)), *((fx * w, t - fy * (t - lip), z(d)) for fx, fy in sides), (w * 0.98, lip, z(d)),
                     (0.6 * w, lip - 0.005, z(d)), (0.3 * w, lip - 0.007, z(d)), (0, lip - 0.007, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.48], [0.150, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.38, 0.030), (0.72, 0.130), (0.93, 0.37), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    # the flesh of the tail stalk ends in a blunt edge on the fin
    end = section(6.95, END_SHAPE) * (0.16, 1, 1)     # not quite closed: a face in the plane of the fin would flicker
    end[:, 1] = MOUTH + AXIS + (end[:, 1] - MOUTH - AXIS) * 0.90
    return [
        snout(0.00, [(0.46, 0.05), (0.82, 0.24), (0.98, 0.62)]),
        snout(0.18, [(0.46, 0.05), (0.83, 0.22), (1.00, 0.56)]),
        snout(0.34, [(0.42, 0.04), (0.78, 0.18), (0.97, 0.48)]),
        corner,
        section(1.00, HEAD_SHAPE),
        section(1.55, HEAD_SHAPE),
        section(2.12, HEAD_SHAPE),
        section(2.66, BODY_SHAPE),
        section(3.20, BODY_SHAPE),
        section(3.76, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(4.80, REAR_SHAPE),
        section(5.40, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], END_SHAPE),
        end,
    ]


CORNER_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 10, 13, 14
EYE = dict(d=2.10, h=1.360, radius=0.205)
EYE_SIZE = int(np.ceil(EYE["radius"] * 2 * EYE_DENSITY)) + 4

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (366, 2), "dorsal_2": (366, 118), "anal": (240, 156), "pectoral": (452, 2), "dorsal_1": (2, 208), "eye": (62, 216),
          "jaw": (110, 185), "mouth": (160, 212), "fold": (160, 224), "teeth": (170, 212), "pelvic": (190, 212)}
PATCH = 6  # side of the plain patches for the inside of the mouth

SOFT_DORSAL, SOFT_ANAL = 26, 24
# The wave runs over two bones. The hind one starts at the column `split`; both show the strip behind it, so that
# no slit opens between them.
DORSAL_COLUMNS, DORSAL_SPLIT = [0, 2, 5, 8, 12, 16, 20, 25], 4
ANAL_COLUMNS, ANAL_SPLIT = [0, 2, 5, 8, 12, 15, 19, 23], 4


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    i = np.arange(SOFT_DORSAL)
    return lean(np.linspace(4.30, 5.98, SOFT_DORSAL), np.interp(i, [0, 2, 5, 9, 14, 20, 25], [0.72, 1.00, 1.12, 1.06, 0.88, 0.60, 0.34]),
                np.interp(i, [0, 5, 14, 25], [32, 38, 48, 66]))


def anal_rays():
    i = np.arange(SOFT_ANAL)
    return lean(np.linspace(4.46, 5.99, SOFT_ANAL), np.interp(i, [0, 2, 5, 9, 14, 19, 23], [0.66, 0.93, 1.03, 1.00, 0.84, 0.58, 0.34]),
                np.interp(i, [0, 5, 14, 23], [26, 32, 44, 62]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # A broad fan: a gently rounded edge between corners that are drawn out a little.
    spread = np.linspace(-1, 1, 17)
    far = np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 1.0], [LENGTH, 7.975, 7.90, 7.89, 7.96])
    high = MOUTH + AXIS + np.sign(spread) * np.interp(np.abs(spread), [0, 0.3, 0.6, 0.8, 1.0], [0, 0.310, 0.600, 0.785, 0.960])
    caudal = [((6.68 + 0.08 * (1 - abs(t)), MOUTH + AXIS + 0.345 * t), (d, y)) for t, d, y in zip(spread, far, high)]

    # The first dorsal fin, drawn as if raised: p runs along the back, q upwards from it.
    trigger = [((0.0, 0.0), (0.13, 0.80)), ((0.27, 0.0), (0.42, 0.50)), ((0.52, 0.0), (0.64, 0.25)), ((0.92, 0.0), (0.92, 0.05))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.3, 0.2, 0.6, 1], [0.56, 0.70, 0.79, 0.83, 0.82, 0.72])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-44, -4, 32]))
        base = np.array([0.0, 0.200 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))

    # There are no pelvic fins, only the end of the pelvic bone: a short rough spine with a flap of skin.
    pelvic = [((3.34, bot(3.34)), (3.84, MOUTH - 1.555)), ((3.62, bot(3.62)), (4.00, MOUTH - 1.480)), ((3.96, bot(3.96)), (4.12, MOUTH - 1.340))]
    return {
        "dorsal_1": Fin(trigger, [0, 3], pad=0.05, embed=0.05),
        "dorsal_2": Fin(dorsal_rays(), DORSAL_COLUMNS, pad=0.05, embed=0.13),
        "anal": Fin(anal_rays(), ANAL_COLUMNS, pad=0.05, embed=0.13),
        "caudal": Fin(caudal, [0, 4, 8, 12, 16], pad=0.05, embed=0.10),
        "pectoral": Fin(pectoral, [0, 3, 6, 10, 13], pad=0.05, embed=0.09),
        "pelvic": Fin(pelvic, [0, 2], pad=0.03, embed=0.10),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right pectoral fin and of the first dorsal: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.700, MOUTH - 0.260, z(2.92)])
PECTORAL_ALONG = unit([0.50, 0.14, 0.85])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, -0.20]), PECTORAL_ALONG))
TRIGGER = 2.62      # length at which the first spine stands
FOLDED = 58         # degrees by which it leans back at rest: half folded
TRIGGER_ORIGIN = np.array([0, float(top(TRIGGER)) - 0.030, z(TRIGGER)])


def strips(loft, segments, points):
    """As `Loft.quads`, but with faces that span from one of the given points of a ring to the next."""
    for i in segments:
        for k, m in zip(points, points[1:]):
            corners = [(i, k), (i + 1, k), (i + 1, m), (i, m)]
            for side in (1, -1):
                yield (i, k, side, [loft.rings[a][b] * (side, 1, 1) for a, b in corners], [loft.flat[a][b] for a, b in corners],
                       [(*loft.rings[a][b], b, a, loft.girth[a][b]) for a, b in corners])


def base_line(fin, columns):
    """First and last point of a fin's base between two of its columns, in space."""
    (d1, y1), (d2, y2) = fin.rays[fin.columns[columns[0]], 0], fin.rays[fin.columns[columns[1]], 0]
    return np.array([0, y1, z(d1)]), np.array([0, y2, z(d2)])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    parts = fins()
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, MOUTH - 0.05, 0))
    body = model.bone("body", "root", (0, MOUTH + 0.15, z(3.00)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, MOUTH - 0.03, z(0.56)))
    model.bone("dorsal_fin_1", "body", TRIGGER_ORIGIN)
    for name, part, split in (("dorsal_fin_2", "dorsal_2", DORSAL_SPLIT), ("anal_fin", "anal", ANAL_SPLIT)):
        model.bone(name, "rear", base_line(parts[part], (0, split))[0])
        model.bone(f"{name}_rear", "rear", base_line(parts[part], (split, -1))[0])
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
            mesh.add(points, patch("mouth", 4), inside=(0, MOUTH + 0.2, z(0.4)), island="mouth")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # The edge of the throat shows below the dropped jaw: it is a fold of skin there, not red as the mouth.
    edge = loft.rings[CORNER_RING][WIDEST:]
    inner = [(0.76 * px, MOUTH + 0.76 * (py - MOUTH), pz - 0.062) for px, py, pz in edge]
    for j in range(len(edge) - 1):
        for side in (1, -1):
            body.add([np.multiply(p, (side, 1, 1)) for p in (edge[j], edge[j + 1], inner[j + 1], inner[j])], patch("fold", 4), outward=(0, 0, -1), island="fold")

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
    for index, mesh, points, reach, inset in ((FIRST_REAR, rear, range(POINTS), 0.150, 0.0113), (FIRST_TAIL, tail, SLENDER, 0.113, 0.0137), (FIRST_CAUDAL, caudal, SLENDER, 0.075, 0.0125)):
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
    def jaw_ring(d, scale=1.0, tongue=0.05):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.005, z(d)), *below], d)
    chin = Loft([jaw_ring(0.03, 0.96, tongue=0.005), jaw_ring(0.22), jaw_ring(0.535, 1.015) - (0, 0.007, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, MOUTH - 0.20, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)

    def front(point):
        """The front of the lower lip lies on the texture as seen from the front, to the left of its side."""
        edge = chin.rings[0][1]
        return chin.flat[0][1] + chin_corner + (0.5 - (edge[0] - point[0]) * DENSITY, (edge[1] - point[1]) * DENSITY)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [front(chin.rings[0][j]) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=side < 0)

    # Strong teeth behind both lips: a band around the front of each jaw, which the other lip hides when the mouth is shut.
    tx, ty = LAYOUT["teeth"]
    for mesh, lip, size, first, row in ((body, MOUTH + parted(0.07) + 0.02, -0.125, 0.070, 0), (jaw, MOUTH - parted(0.07) - 0.03, 0.115, 0.085, 7)):
        w = 0.62 * half_width(first)
        line = [(-w, first + 0.13), (-0.45 * w, first), (0.45 * w, first), (w, first + 0.13)]
        for index, ((xa, da), (xb, db)) in enumerate(zip(line, line[1:])):
            uvs = [(tx + 5 * index, ty + row), (tx + 5 * index + 5, ty + row), (tx + 5 * index + 5, ty + row + 5), (tx + 5 * index, ty + row + 5)]
            mesh.add([(xa, lip, z(da)), (xb, lip, z(db)), (xb, lip + size, z(db)), (xa, lip + size, z(da))], uvs, outward=(0, 0, -1), island="teeth")

    far_eye = add_eyes(body, loft)

    # Fins.
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, mesh in (("caudal", caudal), ("pelvic", body)):
        parts[name].add_to(mesh, corner=LAYOUT[name], island=name, **midline)
    for name, bone, split in (("dorsal_2", "dorsal_fin_2", DORSAL_SPLIT), ("anal", "anal_fin", ANAL_SPLIT)):
        for index, quad in enumerate(parts[name].quads()):
            for mesh in [bone] * (index <= split) + [f"{bone}_rear"] * (index >= split):
                model.mesh(mesh).add([(0, y, z(d)) for d, y in quad], [parts[name].pixel(pq, DENSITY, LAYOUT[name]) for pq in quad],
                                     outward=(-1, 0, 0), island=name, attrs=[tuple(pq) for pq in quad])
    lean_back = np.radians(FOLDED)
    parts["dorsal_1"].add_to(model.mesh("dorsal_fin_1"), TRIGGER_ORIGIN, (0, -np.sin(lean_back), np.cos(lean_back)), (0, np.cos(lean_back), np.sin(lean_back)),
                             DENSITY, LAYOUT["dorsal_1"], "dorsal_1", outward=(-1, 0, 0))
    for side in ("right", "left"):
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral", outward=(1, 0.2, 0),
                                 mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.014)
    # From afar a closed muzzle of a few faces takes the place of the lips: the thinning above leaves out their thickest part.
    head, reach = model.far["body"], z(MOUTH_CORNER) + 0.002
    head.faces = [face for face in head.faces if face.island == "eye" or max(point[2] for point in face.points) > reach]
    edge = sorted({point for face in head.faces for point in face.points if point[2] < reach and point[0] >= 0}, key=lambda point: -point[1])
    upper = [loft.flat[a][b] + corner for a, b in ((1, 1), (2, 1), (2, 3), (1, 3))]
    lower = [chin.flat[a][b] + chin_corner for a, b in ((0, 1), (1, 1), (1, 2), (0, 2))]
    below = [chin.flat[a][b] + chin_corner for a, b in ((1, 2), (2, 2), (2, 3), (1, 3))]
    front = [(0.74 * px, MOUTH + 0.74 * (py - MOUTH), z(0.02) + 0.12 * px + 0.30 * abs(py - MOUTH)) for px, py, _ in edge]
    for i in range(len(edge) - 1):
        uvs = upper if edge[i + 1][1] > MOUTH - 0.05 else lower if edge[i][1] > MOUTH - 0.05 else below
        for side in (1, -1):
            head.add([np.multiply(p, (side, 1, 1)) for p in (front[i], edge[i], edge[i + 1], front[i + 1])], uvs, inside=(0, MOUTH, z(0.4)), island="skin", mirrored=True)
        head.add([front[i], np.multiply(front[i], (-1, 1, 1)), np.multiply(front[i + 1], (-1, 1, 1)), front[i + 1]], uvs, outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a domed turret with eight sides, high on the head. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((CORNER_RING + 2, 2), (CORNER_RING + 3, 2), (CORNER_RING + 3, 3), (CORNER_RING + 2, 3))]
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
    foot, dome = circle(1.0, -0.022, 0.055), circle(0.70, 0.105)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            middle = spot - 0.14 * normal
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], inside=middle * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(0.98, 0.055)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# `u` is the height on the unrolled skin: as seen from the side on the flank, but following the curve of
# back and belly, so that scales stay square there. The outlines below are shares of the length of the fish,
# (length, height). The game gives a flank at most two thirds of its light, so the colours here are brighter
# than on a photograph.

DARK = (70, 56, 66)
GOLD = (228, 192, 58)
OCHRE = (250, 180, 48)
SLATE = (84, 88, 106)
CHEEK = [(0.075, 0.066), (0.110, 0.104), (0.165, 0.126), (0.235, 0.126), (0.285, 0.098), (0.305, 0.045), (0.312, -0.010), (0.330, -0.060), (0.355, -0.100), (0.315, -0.094),
         (0.280, -0.064), (0.255, -0.036), (0.200, -0.006), (0.140, 0.028), (0.100, 0.046)]
# The moustache: slate skin over the upper lip that runs down and back below the cheek.
MOUSTACHE = [(0.020, 0.090), (0.070, 0.068), (0.105, 0.052), (0.150, 0.028), (0.205, 0.000), (0.255, -0.028), (0.288, -0.046), (0.250, -0.046), (0.215, -0.044), (0.165, -0.034), (0.120, -0.020), (0.085, -0.004), (0.060, 0.000), (0.020, 0.000)]
FOLD = [(0.050, 0.075), (0.066, 0.046), (0.086, 0.024), (0.112, 0.000), (0.145, -0.022), (0.185, -0.038)]
# The dark band from the nape through the eye to the foot of the pectoral fin, which it surrounds.
BAND = [(0.225, 0.300), (0.232, 0.200), (0.245, 0.142), (0.290, 0.100), (0.308, 0.045), (0.316, -0.010), (0.332, -0.058), (0.365, -0.078), (0.420, -0.070), (0.452, -0.020), (0.430, 0.040), (0.385, 0.090),
        (0.350, 0.140), (0.330, 0.190), (0.322, 0.300)]
SCALE = (0.200, 0.250)      # length and height of a scale, in units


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


def scales(d, u):
    """The rows of scales cross each other slantwise. Returns, for every place, how near it is to the edge of its scale
    (0 in the middle, 1 on the edge), the same for the edges that run down and back alone, and a random number of the scale."""
    d, u = d + 0.045 * (noise(d * 3.1, u * 3.1, 21) - 0.5), u + 0.055 * (noise(d * 2.7, u * 2.7, 22) - 0.5)     # no two rows are quite alike
    a, b = d / SCALE[0] - u / SCALE[1], d / SCALE[0] + u / SCALE[1]
    down, up = 2 * np.abs(a - np.floor(a) - 0.5), 2 * np.abs(b - np.floor(b) - 0.5)
    return np.maximum(down, up), up, paintkit.cell_random(np.floor(a), np.floor(b), 6)


def speckle(d, u, pitch, radius, seed):
    """Round spots of uneven size, one in every cell of a brick pattern, each a little off its middle."""
    found = np.zeros(np.shape(d))
    row = np.floor(u / (0.87 * pitch))
    for r in (row - 1, row, row + 1):
        shift = 0.5 * (r % 2)
        column = np.floor(d / pitch - shift)
        for c in (column - 1, column, column + 1):
            px = (c + 0.5 + shift + 0.42 * (paintkit.cell_random(c, r, seed) - 0.5)) * pitch
            py = (r + 0.5 + 0.42 * (paintkit.cell_random(c, r, seed + 1) - 0.5)) * 0.87 * pitch
            size = radius * (0.70 + 0.55 * paintkit.cell_random(c, r, seed + 2))
            found = np.maximum(found, step(size + 0.010, size - 0.010, np.hypot(d - px, u - py)))
    return found


def skin_places(attrs):
    """Length and height in units, height on the unrolled skin, length and height as shares of the fish, share of the girth, ring."""
    ys = np.mgrid[0:HEIGHT, 0:WIDTH][0]
    low, _ = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
    d, h = attrs[..., 2] + LENGTH / 2, attrs[..., 1] - MOUTH
    u = -((ys + 0.5 - LAYOUT["skin"][1]) + low[1]) / DENSITY - MOUTH
    return d, h, u, d / LENGTH, h / LENGTH, attrs[..., 5], attrs[..., 4]


def area(D, H, line, soft=0.012, wobble=0.0):
    """How much a smooth outline covers each place, with a soft and slightly ragged edge."""
    edge = wobble * (noise(D * 90, H * 90, 7) - 0.5)
    return step(-soft / 2, soft / 2, within(D, H, curve([*line, line[0]])[:-1]) + edge)


def paint_skin(attrs):
    d, h, u, D, H, t, ring = skin_places(attrs)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grain = paintkit.cell_random(xs // 2, ys // 2, 3)
    edge, slant, chance = scales(d, u)
    root = step(0.635, 0.675, D + 0.10 * np.abs(H - 0.04))      # towards the whitish stalk of the tail

    # Flank: every scale dark in its middle, with a yellow edge; the edges that run down and back are the strongest.
    middle = ramp(t, [0.0, 0.12, 0.35, 0.6, 0.85, 1.0], [(66, 54, 66), (78, 66, 58), (98, 82, 52), (110, 94, 54), (126, 108, 62), (122, 108, 84)])
    rim = ramp(t, [0.0, 0.08, 0.2, 0.5, 0.8, 1.0], [(92, 76, 72), (146, 122, 62), (214, 180, 56), GOLD, (224, 192, 76), (188, 170, 118)])
    net = np.maximum(step(0.24, 0.72, slant), 0.85 * step(0.44, 0.84, edge))
    colour = mix(middle, rim, net)
    colour *= (0.95 + 0.08 * chance + 0.05 * (grain - 0.5))[..., None]

    # Stalk of the tail: whitish, with yellow lines along rows of small dark bumps.
    stalk = ramp(t, [0.0, 0.2, 0.6, 1.0], [(214, 208, 204), (246, 240, 206), (252, 248, 226), (232, 232, 236)])
    row = (H - 0.04) / 0.019 / np.interp(D, [0.62, 0.80], [1.9, 1.0])
    line = np.abs(row - np.round(row))
    stalk = mix(stalk, (238, 206, 92), 0.75 * step(0.24, 0.10, line) * step(0.80, 0.77, D) * (np.abs(row) < 2.4))
    bump = np.hypot((D / 0.019 - np.floor(D / 0.019) - 0.5) * 1.0, (np.abs(row - np.floor(row) - 0.5)) * 1.2)
    stalk = mix(stalk, (168, 156, 138), 0.65 * step(0.34, 0.18, bump) * step(0.79, 0.77, D) * (np.abs(row) < 3))
    stalk = mix(stalk, rim, 0.35 * net * step(0.72, 0.64, D))
    colour = mix(colour, stalk, root)

    # Lower face and throat: pale lavender, with a small dark dash on every scale.
    dot = step(0.52, 0.26, np.maximum(1.25 * slant, edge)) * (0.75 + 0.25 * chance)
    throat = mix(ramp(t, [0.4, 0.7, 1.0], [(252, 249, 255), (246, 244, 255), (230, 228, 244)]), (150, 146, 168), 0.62 * dot * step(0.07, 0.13, D))
    behind = np.interp(H, [-0.19, -0.14, -0.09, -0.04], [0.420, 0.385, 0.350, 0.315])
    lower = step(behind + 0.022, behind - 0.022, D + 0.02 * (chance - 0.5)) * step(0.02, -0.01, H)
    colour = mix(colour, throat, lower)

    # Top of the head: purplish brown with small yellow spots, paler towards the snout.
    crown = ramp(D, [0.03, 0.10, 0.20, 0.30], [(176, 164, 178), (148, 128, 140), (104, 84, 96), (82, 66, 78)])
    spotty = speckle(d, u, 0.115, 0.036, 31)
    crown = mix(crown, (232, 176, 74), 0.80 * spotty * step(0.055, 0.09, D))
    colour = mix(colour, crown, step(0.335, 0.305, D) * step(-0.01, 0.01, H))
    band = area(D, H, BAND, 0.022, 0.012)
    dark = mix(ramp(t, [0, 0.3, 0.7], [(84, 68, 80), DARK, (74, 60, 66)]), (128, 104, 92), 0.42 * net * step(0.30, 0.36, D))
    dark = mix(dark, (196, 152, 76), 0.55 * spotty * (H > 0.17) * step(0.31, 0.28, D))
    colour = mix(colour, dark, band)

    # The ochre cheek, dotted with dark, and the slate moustache below it.
    cheek = ramp(D, [0.08, 0.15, 0.24, 0.34], [(222, 184, 132), (246, 182, 74), OCHRE, (246, 184, 44)])
    cheek = mix(cheek, (142, 104, 62), 0.50 * dot)
    colour = mix(colour, cheek, area(D, H, CHEEK, 0.012, 0.010))
    slate = mix(ramp(D, [0.02, 0.12, 0.26], [(86, 80, 98), SLATE, (112, 116, 128)]), (150, 160, 172), 0.35 * dot * (D > 0.11))
    colour = mix(colour, slate, area(D, H, MOUSTACHE, 0.008, 0.005))
    colour = mix(colour, (206, 204, 222), 0.90 * stroke(D, H, FOLD, [0.0035, 0.0055, 0.006, 0.0055, 0.003], 0.0025))

    # Dark along the feet of the soft fins and the end of the stalk, where pale blue worms run through it.
    foot = np.minimum(OUTLINE("top", d) - h, h - OUTLINE("bot", d)) / LENGTH
    colour = mix(colour, (70, 60, 78), 0.85 * step(0.020, 0.008, foot) * step(0.50, 0.55, D) * step(0.765, 0.735, D))
    worms = mix(np.broadcast_to((72, 72, 96), colour.shape), (176, 190, 214), step(0.50, 0.66, noise(d * 17, u * 17, 11)))
    colour = mix(colour, worms, step(0.795, 0.825, D + 0.12 * np.abs(H - 0.04)))
    return paint_features(colour, d, h, D, H, ring, (112, 100, 116), (58, 46, 56), (74, 62, 78))


def paint_features(colour, d, h, D, H, ring, light, crease, lip):
    """Relief of the head: groove before the eye, gill slit, upper lip."""
    groove, _ = paintkit.polyline_distance(D, H, [(0.196, 0.150), (0.236, 0.166)])
    colour = mix(colour, light, 0.6 * step(0.011, 0.005, groove))
    colour = mix(colour, crease, 0.95 * step(0.0055, 0.0025, groove))
    slit, along = paintkit.polyline_distance(D, H, curve([(0.343, 0.040), (0.338, 0.015), (0.341, -0.020), (0.352, -0.056)]))
    colour = mix(colour, light, 0.6 * step(0.010, 0.004, np.abs(slit - 0.008)) * (D < 0.345))
    colour = mix(colour, crease, 0.95 * step(0.0055, 0.0025, slit))
    # The upper lip is a thick roll with a crease behind it.
    behind = 0.046 - 0.10 * H
    upper = (H > -0.004) & (ring <= 2.2)
    colour = mix(colour, lip, step(behind + 0.003, behind - 0.003, D) * upper)
    colour = mix(colour, light, 0.55 * step(0.012, 0.004, np.abs(H - 0.020)) * (D < behind - 0.004) * upper)
    return mix(colour, crease, 0.8 * step(0.005, 0.002, np.abs(D - behind - 0.003)) * upper)


def paint_young_skin(attrs):
    """Pale yellowish white, strewn with small black dots, dark saddles on the back and a dark bar from the eye to the pectoral fin."""
    d, h, u, D, H, t, ring = skin_places(attrs)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    edge, slant, chance = scales(d, u)
    colour = ramp(t, [0.0, 0.2, 0.5, 0.75, 1.0], [(226, 222, 196), (246, 240, 196), (255, 249, 196), (255, 253, 218), (252, 250, 240)])
    colour = mix(colour, (255, 236, 178), step(0.05, 0.16, D) * step(0.34, 0.26, D) * 0.6)
    colour = mix(colour, (222, 218, 206), 0.25 * step(0.70, 0.95, edge) * step(0.05, 0.12, D))
    # Saddles: under the first dorsal fin and, much larger, under the second.
    for line in ([(0.300, 0.300), (0.330, 0.215), (0.400, 0.205), (0.430, 0.300)],
                 [(0.500, 0.300), (0.510, 0.205), (0.560, 0.160), (0.630, 0.115), (0.690, 0.085), (0.725, 0.080), (0.750, 0.300)]):
        colour = mix(colour, (74, 70, 68), 0.92 * area(D, H, line, 0.020, 0.030))
    dots = speckle(d, u, 0.155, 0.037, 41) * step(0.30, 0.36, D + 0.45 * np.maximum(H - 0.10, 0)) * step(0.80, 0.70, t)
    colour = mix(colour, (62, 58, 56), 0.88 * dots * step(0.82, 0.78, D))
    colour = mix(colour, (78, 72, 66), 0.90 * area(D, H, [(0.232, 0.140), (0.250, 0.206), (0.290, 0.200), (0.312, 0.130), (0.350, 0.080), (0.372, 0.020), (0.360, -0.040), (0.336, -0.030), (0.322, 0.030), (0.290, 0.090)], 0.016, 0.020))
    colour *= (1 + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 3) - 0.5))[..., None]
    return paint_features(colour, d, h, D, H, ring, (250, 240, 210), (150, 134, 108), (240, 226, 206))


def paint_jaw(attrs, young=False):
    """The lower lip, fleshy pink, over the pale chin."""
    d, h = attrs[..., 2] + LENGTH / 2, attrs[..., 1] - MOUTH
    chin, lip, crease = ((240, 236, 226), (246, 230, 214), (206, 188, 166)) if young else ((246, 243, 253), (248, 220, 228), (182, 156, 172))
    seam = -0.215 + 0.10 * np.clip(d / 0.5, 0, 1)
    colour = np.broadcast_to(np.array(chin, float), (*h.shape, 3))
    colour = mix(colour, lip, step(seam - 0.02, seam + 0.02, h))
    return mix(colour, crease, 0.7 * step(0.040, 0.012, np.abs(h - seam)))


def paint_teeth():
    """Two rows of strong, slightly yellow teeth, 15 by 5 texels each, the tips towards the other jaw."""
    colour, alpha = np.empty((12, 15, 3)), np.ones((12, 15), bool)
    colour[:] = (246, 238, 214)
    gaps = np.array([2, 6, 8, 12])
    colour[:, gaps] = (150, 118, 104)
    for top_row in (0, 7):
        alpha[top_row + 3:top_row + 5, gaps] = False
        colour[top_row] = (214, 186, 172)
    alpha[5:7] = False
    return colour, alpha


def paint_eye(attrs, young=False):
    """A turret of white skin crossed by dark wavy lines, a small golden brown iris and a black pupil. The young have a large golden eye."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a - 0.06, b), np.arctan2(b, a - 0.06)
    if young:
        colour = np.broadcast_to(np.array((112, 104, 84), float), (*a.shape, 3))
        colour = np.where((radius < 0.78)[..., None], (214, 188, 98), colour)
        colour = np.where((radius < 0.64)[..., None], (150, 124, 62), colour)
    else:
        colour = ramp(b, [-1.0, 0.2, 1.0], [(226, 226, 226), (246, 246, 240), (255, 255, 250)])
        rays = np.abs(np.mod(angle * 11 / (2 * np.pi) + 0.32 * np.sin(radius * 8), 1) - 0.5)
        colour = mix(colour, (64, 58, 70), 0.9 * step(0.18, 0.08, rays) * (radius > 0.52))
        colour = np.where((radius < 0.52)[..., None], (74, 62, 56), colour)
        colour = np.where((radius < 0.44)[..., None], (170, 142, 66), colour)
    colour = np.where((radius < (0.42 if young else 0.31))[..., None], (12, 12, 18), colour)
    return np.where((np.maximum(np.abs(a + 0.06), np.abs(b - 0.14)) < 0.07)[..., None], (220, 230, 238), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def scalloped(m, depth=0.02):
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * np.clip(m.across, 0, 1)))


def margin(m, start, tooth):
    """A broad dark edge whose inner side is drawn out along every ray."""
    return step(start - 0.03, start + 0.03, m.along + tooth * (0.5 - np.minimum(np.abs(m.across), np.abs(1 - m.across)) * 2))


def paint_soft(m, young):
    """Soft dorsal and anal fin: dark at the foot, yellowish orange, with a broad black margin."""
    if young:
        colour = ramp(m.along, [0.0, 0.5, 1.0], [(222, 214, 160), (236, 228, 178), (244, 238, 204)])
        return rays_of(m, colour, (196, 182, 126), 0.012, 0.6, branch=2), scalloped(m, 0.03)
    colour = ramp(m.along, [0.0, 0.12, 0.30, 0.55, 0.8], [(74, 62, 78), (96, 82, 78), (196, 160, 82), (244, 196, 88), (252, 212, 112)])
    colour = rays_of(m, colour, (186, 142, 64), 0.012, 0.55, branch=2)
    colour = mix(colour, (52, 42, 54), margin(m, 0.80, 0.22))
    return colour, scalloped(m, 0.03)


def paint_caudal(m, young):
    """A dark foot, a broad yellowish orange field and a broad black margin, also along the outermost rays."""
    outer = np.abs(m.position * 2 - 1)
    if young:
        colour = ramp(m.along, [0.0, 0.3, 1.0], [(212, 204, 158), (232, 226, 184), (242, 238, 212)])
        return rays_of(m, colour, (190, 178, 130), 0.012, 0.6, branch=0.5), scalloped(m, 0.02)
    colour = ramp(m.along, [0.16, 0.34, 0.60, 0.78], [(214, 164, 88), (238, 186, 96), (250, 202, 108), (252, 214, 130)])
    colour = rays_of(m, colour, (188, 138, 74), 0.012, 0.55, branch=0.5)
    ragged = 0.05 * (paintkit.cell_random(np.floor(m.position * 32), 0, 4) - 0.5)
    colour = mix(colour, (58, 50, 66), step(0.27 + ragged, 0.21 + ragged, m.along))
    colour = mix(colour, (50, 41, 54), np.maximum(margin(m, 0.83, 0.08), step(0.90, 0.96, outer)))
    return colour, scalloped(m, 0.02)


def paint_pectoral(m, young):
    """Yellow with a dark foot and a margin of dark teeth."""
    if young:
        colour = ramp(m.along, [0.0, 0.3, 1.0], [(150, 134, 92), (232, 222, 164), (244, 238, 200)])
        return rays_of(m, colour, (194, 180, 122), 0.012, 0.6, branch=2), scalloped(m, 0.04)
    colour = ramp(m.along, [0.0, 0.10, 0.22, 0.55, 0.8], [(92, 72, 66), (150, 118, 72), (204, 172, 68), (236, 202, 78), (244, 212, 100)])
    colour = rays_of(m, colour, (166, 134, 54), 0.012, 0.55, branch=2)
    return mix(colour, (56, 46, 50), margin(m, 0.84, 0.28)), scalloped(m, 0.04)


def paint_trigger(m, a, young):
    """The first spine is thick and rough in front; behind it hangs the web of the two smaller ones."""
    web, bone, light = (((196, 186, 146), (226, 218, 178), (232, 224, 190)), (112, 104, 78), (150, 140, 106)) if young else (((92, 78, 88), (74, 62, 76), (60, 50, 64)), (86, 74, 88), (128, 112, 126))
    colour = rays_of(m, ramp(m.along, [0.0, 0.4, 1.0], web), bone, 0.018, 0.8, branch=2)
    spine = paintkit.segment_distance(a[..., 0], a[..., 1], (0.0, -0.05), (0.13, 0.80))[0]
    colour = np.where((spine < 0.055)[..., None], bone, colour)
    colour = np.where((spine < 0.022)[..., None], light, colour)
    return colour, (m.inside & (m.along <= 1 - 0.16 * np.sin(np.pi * np.clip(m.across, 0, 1)))) | ((spine < 0.042) & (a[..., 1] < 0.81))


def paint_pelvic(m, young):
    colour = ramp(m.along, [0.0, 1.0], [(236, 230, 204), (214, 204, 164)] if young else [(150, 134, 118), (92, 78, 92)])
    return rays_of(m, colour, (170, 158, 122) if young else (74, 62, 76), 0.012, 0.6, branch=2), m.inside & (m.along <= 1)


def paint(model, parts, young=False):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    painters = {"skin": paint_young_skin if young else paint_skin, "jaw": lambda attrs: paint_jaw(attrs, young), "eye": lambda attrs: paint_eye(attrs, young)}
    for island, painter in painters.items():
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (92, 50, 54), True
    x, y = LAYOUT["fold"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (190, 172, 148) if young else (162, 148, 168), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    x, y = LAYOUT["teeth"]
    colour[y:y + 12, x:x + 15], alpha[y:y + 12, x:x + 15] = paint_teeth()
    for name, painter in {"dorsal_2": paint_soft, "anal": paint_soft, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic, "dorsal_1": paint_trigger}.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        fin_colour, fin_alpha = painter(fin, attrs, young) if name == "dorsal_1" else painter(fin, young)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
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
    for bone, part, split, sign in (("dorsal_fin_2", "dorsal_2", DORSAL_SPLIT, 1), ("anal_fin", "anal", ANAL_SPLIT, -1)):
        for name, columns, delay, share in ((bone, (0, split), 0, 0.95), (f"{bone}_rear", (split, -1), lag, 1.0)):
            start, end = base_line(parts[part], columns)
            clip.rotate(name, lambda phase, a=end - start, l=delay, s=sign * share * amplitude: hinge(a, s * animkit.sine(phase, cycles, l)))


def animations():
    clips = {}

    # Hovering: the two fins wave slowly, the pectorals flutter, the fish breathes, and once in a while it
    # lifts its first spine a little.
    idle = animkit.Clip(3.0, 72)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 0.5, 40), ("tail", 1.6, 90), ("caudal_fin", 3.0, 140)])
    wave_fins(idle, 3, 20, 28)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 14 * animkit.sine(phase, 6, l)), s * 10 * animkit.sine(phase, 6, l + 80)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-6 + 16 * np.sin(np.pi * phase) ** 4, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.07 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: the same wave, faster and wider. The body stays stiff and the tail only steers.
    swim = animkit.Clip(2.4, 80)
    animkit.yaw_wave(swim, [("body", 0.5, 0), ("rear", -0.6, 30), ("tail", 1.6, 90), ("caudal_fin", 3.5, 140)])
    wave_fins(swim, 4, 28, 28)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 11 * animkit.sine(phase, 4, l)), s * 7 * animkit.sine(phase, 4, l + 80)))
    swim.hold("dorsal_fin_1", "rotation", (-24, 0, 0))
    clips["swim"] = swim

    # Fleeing: now the tail does the work. The spines lie in their groove, all other fins are held close.
    dart = animkit.Clip(0.2, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 9.0, 50), ("tail", 17.0, 105), ("caudal_fin", 21.0, 165)])
    dart.hold("dorsal_fin_1", "rotation", (-24, 0, 0))
    parts = fins()
    for bone, part, split, sign in (("dorsal_fin_2", "dorsal_2", DORSAL_SPLIT, 1), ("anal_fin", "anal", ANAL_SPLIT, -1)):
        # Both halves lean back into the body as one piece: the hind one follows the turn about the foot of the front one.
        start, end = base_line(parts[part], (0, split))
        angle, (_, up, back) = np.radians(9 * sign), end - start
        follow = (0, np.cos(angle) * up - np.sin(angle) * back - up, np.sin(angle) * up + np.cos(angle) * back - back)
        for name, shift in ((bone, (0, 0, 0)), (f"{bone}_rear", follow)):
            dart.hold(name, "rotation", (-9 * sign, 0, 0)).hold(name, "position", tuple(np.add(shift, (0, -0.11 * sign, 0))))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 24, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side with the first spine locked upright. Two bursts in which head
    # and tail curl up off the ground and slap back, then a pause with a twitch; gasping all the while.
    flop = animkit.Clip(1.4, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.78 + 0.40 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -13), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("dorsal_fin_1", "rotation", (FOLDED - 6, 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (24, 0, 0))
    clips["gape"] = gape

    # Warning a diver off its nest: first spine locked upright, head tilted down, teeth bared, the fins
    # working hard to hold it on the spot.
    threat = animkit.Clip(2.4, 72)
    animkit.yaw_wave(threat, [("body", 1.2, 0), ("rear", -1.0, 40), ("tail", 3.0, 90), ("caudal_fin", 5.0, 140)])
    wave_fins(threat, 4, 24, 28)
    threat.rotate("root", lambda phase: (17 + 2.0 * animkit.sine(phase, 1), 3.5 * animkit.sine(phase, 1, 60), 0))
    threat.rotate("dorsal_fin_1", lambda phase: (FOLDED - 4 + 2 * animkit.sine(phase, 1, 90), 0, 0))
    threat.rotate("jaw", lambda phase: (6 + 3 * animkit.sine(phase, 2), 0, 0))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        threat.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-14 + 14 * animkit.sine(phase, 5, l)), s * 9 * animkit.sine(phase, 5, l + 80)))
    clips["threat"] = threat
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.08)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(fish, fin_parts, young=True))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
