"""Clown triggerfish (Balistoides conspicillum): model, texture and animations.

    python tools/species/clown_triggerfish.py            writes the three asset files
    python tools/species/clown_triggerfish.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the lips to the
end of the tail. Lengths below are `d`, units behind the tip of the lips; heights are `h`, units above
the line on which the jaws meet, or `y` above the entity's origin. Proportions are the mean of several
photographs of living fish from the side, since near ones are distorted: the body without fins is 41 % of
the total length deep, deepest in the belly behind the middle of the trunk, the eye sits at 24 % high on
the head, the first dorsal spine at 28 %, the stalk of the tail is thinnest at 83 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "clown_triggerfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 85        # texels per unit: a texel is about three quarters of a millimetre of fish
EYE_DENSITY = 120
LENGTH = 4.8
MOUTH = 1.28        # height of the line where the jaws meet


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: back and belly as heights above the mouth, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.105, -0.105, 0.105),
    (0.07, 0.190, -0.178, 0.160),
    (0.16, 0.248, -0.232, 0.180),
    (0.32, 0.335, -0.320, 0.208),
    (0.55, 0.470, -0.465, 0.245),
    (0.80, 0.622, -0.630, 0.288),
    (1.05, 0.760, -0.775, 0.330),
    (1.25, 0.828, -0.875, 0.354),
    (1.50, 0.868, -0.975, 0.372),
    (1.80, 0.882, -1.050, 0.378),
    (2.10, 0.870, -1.078, 0.370),
    (2.40, 0.832, -1.045, 0.350),
    (2.65, 0.772, -0.962, 0.322),
    (2.90, 0.680, -0.828, 0.284),
    (3.15, 0.545, -0.665, 0.236),
    (3.40, 0.385, -0.500, 0.184),
    (3.60, 0.245, -0.378, 0.144),
    (3.80, 0.152, -0.290, 0.112),
    (3.98, 0.120, -0.258, 0.083),
    (4.18, 0.132, -0.270, 0.052),
])
MOUTH_CORNER = 0.16
JOINTS = (2.65, 3.60, 3.98)       # body | rear | tail | caudal fin
AXIS = -0.069                     # height of the middle of the tail stalk
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face. The head
# has a broad roof with steep sides, on whose upper edge the eyes sit; the trunk hangs in a full belly.
HEAD_SHAPE = [(0.34, 0.016), (0.68, 0.070), (0.90, 0.200), (1.00, 0.48), (0.88, 0.745), (0.52, 0.93)]
BODY_SHAPE = [(0.28, 0.018), (0.57, 0.072), (0.85, 0.215), (1.00, 0.475), (0.89, 0.735), (0.52, 0.925)]
REAR_SHAPE = [(0.32, 0.030), (0.64, 0.110), (0.90, 0.27), (1.00, 0.48), (0.86, 0.71), (0.46, 0.92)]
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
                     (0.6 * w, MOUTH - 0.003, z(d)), (0.3 * w, MOUTH - 0.004, z(d)), (0, MOUTH - 0.004, z(d))])
    return rounded(ring, d)


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 0.15], [0.050, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.025), (0.78, 0.105), (0.96, 0.27), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    # the flesh of the tail stalk ends in a blunt edge on the fin
    end = section(4.18, END_SHAPE) * (0.16, 1, 1)     # not quite closed: a face in the plane of the fin would flicker
    end[:, 1] = MOUTH + AXIS + (end[:, 1] - MOUTH - AXIS) * 0.88
    return [
        snout(0.00, [(0.48, 0.05), (0.84, 0.22), (0.98, 0.60)]),
        snout(0.07, [(0.46, 0.05), (0.82, 0.20), (0.98, 0.52)]),
        corner,
        section(0.52, HEAD_SHAPE),
        section(0.90, HEAD_SHAPE),
        section(1.32, HEAD_SHAPE),
        section(1.66, BODY_SHAPE),
        section(2.02, BODY_SHAPE),
        section(2.36, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.12, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], END_SHAPE),
        end,
    ]


CORNER_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 9, 11, 12
EYE = dict(d=1.135, h=0.515, radius=0.102)
EYE_SIZE = int(np.ceil(EYE["radius"] * 2 * EYE_DENSITY)) + 4

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (374, 2), "dorsal_2": (374, 130), "anal": (246, 176), "pectoral": (456, 2), "dorsal_1": (2, 164), "eye": (62, 204),
          "jaw": (100, 202), "mouth": (130, 206), "pelvic": (146, 206)}
PATCH = 6  # side of the plain patches for the inside of the mouth

SOFT_DORSAL, SOFT_ANAL = 26, 22
# The wave runs over two bones. The hind one starts at the column `split`; both show the strip behind it, so that
# no slit opens between them.
DORSAL_COLUMNS, DORSAL_SPLIT = [0, 2, 5, 10, 13, 19, 25], 3
ANAL_COLUMNS, ANAL_SPLIT = [0, 2, 5, 9, 12, 16, 21], 3


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    i = np.arange(SOFT_DORSAL)
    return lean(np.linspace(2.71, 3.75, SOFT_DORSAL), np.interp(i, [0, 2, 5, 10, 17, 22, 25], [0.330, 0.445, 0.475, 0.420, 0.335, 0.255, 0.165]),
                np.interp(i, [0, 5, 14, 25], [44, 47, 53, 66]))


def anal_rays():
    i = np.arange(SOFT_ANAL)
    return lean(np.linspace(2.86, 3.74, SOFT_ANAL), np.interp(i, [0, 2, 4, 9, 14, 19, 21], [0.280, 0.385, 0.425, 0.390, 0.325, 0.240, 0.165]),
                np.interp(i, [0, 5, 14, 21], [36, 41, 50, 64]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # A broad fan with a rounded edge and pointed corners.
    spread = np.linspace(-1, 1, 17)
    far = np.interp(np.abs(spread), [0, 0.3, 0.55, 0.8, 1.0], [LENGTH, 4.792, 4.760, 4.700, 4.610])
    high = MOUTH - 0.030 + np.sign(spread) * np.interp(np.abs(spread), [0, 0.3, 0.55, 0.8, 1.0], [0, 0.205, 0.380, 0.545, 0.655])
    caudal = [((4.02 + 0.05 * (1 - abs(t)), MOUTH + AXIS + 0.168 * t), (d, y)) for t, d, y in zip(spread, far, high)]

    # The first dorsal fin, drawn as if raised: p runs along the back, q upwards from it.
    trigger = [((0.0, 0.0), (0.085, 0.560)), ((0.150, 0.0), (0.235, 0.330)), ((0.290, 0.0), (0.350, 0.170)), ((0.520, 0.0), (0.505, 0.030))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.3, 0.2, 0.6, 1], [0.26, 0.335, 0.385, 0.415, 0.42, 0.37])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-42, -4, 30]))
        base = np.array([0.0, 0.092 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))

    # There are no pelvic fins, only the end of the pelvic bone: a short rough spine with a flap of skin.
    pelvic = [((2.30, bot(2.30)), (2.560, MOUTH - 1.095)), ((2.44, bot(2.44)), (2.640, MOUTH - 1.060)), ((2.58, bot(2.58)), (2.690, MOUTH - 0.990))]
    return {
        "dorsal_1": Fin(trigger, [0, 3], pad=0.035, embed=0.03),
        "dorsal_2": Fin(dorsal_rays(), DORSAL_COLUMNS, pad=0.035, embed=0.09),
        "anal": Fin(anal_rays(), ANAL_COLUMNS, pad=0.035, embed=0.09),
        "caudal": Fin(caudal, [0, 4, 8, 12, 16], pad=0.035, embed=0.08),
        "pectoral": Fin(pectoral, [0, 4, 9, 13], pad=0.035, embed=0.06),
        "pelvic": Fin(pelvic, [0, 2], pad=0.018, embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right pectoral fin and of the first dorsal: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.352, MOUTH - 0.300, z(1.40)])
PECTORAL_ALONG = unit([0.46, 0.10, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, -0.20]), PECTORAL_ALONG))
TRIGGER = 1.36      # length at which the first spine stands
FOLDED = 74         # degrees by which it leans back at rest
TRIGGER_ORIGIN = np.array([0, float(top(TRIGGER)) - 0.018, z(TRIGGER)])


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
    body = model.bone("body", "root", (0, MOUTH - 0.05, z(1.90)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, MOUTH - 0.015, z(0.19)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, MOUTH + 0.2, z(0.15)), island="mouth")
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
    for index, mesh, points, reach, inset in ((FIRST_REAR, rear, range(POINTS), 0.090, 0.0068), (FIRST_TAIL, tail, SLENDER, 0.068, 0.0082), (FIRST_CAUDAL, caudal, SLENDER, 0.045, 0.0075)):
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
    def jaw_ring(d, scale=1.0, tongue=0.027):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.003, z(d)), *below], d)
    chin = Loft([jaw_ring(0.015, 0.96, tongue=0.003), jaw_ring(0.072), jaw_ring(0.177, 1.015) - (0, 0.004, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.012)
    # From afar the lower lip is orange too. The front of the lips is closed, and as large as their thickest
    # part, since the ring there is left out.
    lip = [chin.flat[a][b] + chin_corner for a, b in ((0, 1), (1, 1), (1, 2), (0, 2))]
    head, rim = model.far["body"], set()
    for face in head.faces:
        if max(point[2] for point in face.points) < z(MOUTH_CORNER + 0.015) and max(point[1] for point in face.points) < MOUTH + 0.001:
            face.uvs = [tuple(uv) for uv in lip[:len(face.uvs)]]
        face.points = [(1.35 * px, MOUTH + 1.45 * (py - MOUTH), pz) if pz < z(0.06) else (px, py, pz) for px, py, pz in face.points]
        rim |= {point for point in face.points if point[2] < z(0.06) and point[0] >= 0}
    rim = sorted(rim, key=lambda point: -point[1])
    for a, b in zip(rim, rim[1:]):
        head.add([a, np.multiply(a, (-1, 1, 1)), np.multiply(b, (-1, 1, 1)), b], lip, outward=(0, 0, -1), island="skin", mirrored=True)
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
    foot, dome = circle(1.0, -0.012, 0.030), circle(0.72, 0.050)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            middle = spot - 0.075 * normal
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], inside=middle * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.030)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# `u` is the height on the unrolled skin: as seen from the side on the flank, but following the curve of
# back and belly, so that spots stay round there. The game gives a flank at most two thirds of its light,
# so the colours here are brighter than on a photograph.

BLACK = (31, 28, 38)
WHITE = (255, 253, 248)
YELLOW = (250, 206, 38)
NET = (238, 202, 56)
ORANGE = (255, 178, 24)
BAND = (252, 250, 206)

# White spots: length, unrolled height, half axes, tilt in degrees. Three rows behind the
# white throat; the last ones stretch along the anal fin.
SPOTS = [
    (1.650, -0.330, 0.150, 0.160, 0),
    (2.090, -0.330, 0.205, 0.195, 0), (2.645, -0.345, 0.185, 0.205, -12), (3.125, -0.262, 0.140, 0.150, -20),
    (1.415, -0.610, 0.150, 0.135, 10),
    (1.840, -0.745, 0.215, 0.185, 0), (2.385, -0.740, 0.180, 0.150, 28), (2.865, -0.600, 0.120, 0.090, 40), (3.270, -0.480, 0.150, 0.052, 38),
    (1.080, -0.960, 0.135, 0.085, -14), (1.440, -0.900, 0.150, 0.110, -8), (2.130, -1.060, 0.150, 0.085, 5), (2.610, -0.900, 0.120, 0.060, 35),
    (1.240, -1.140, 0.130, 0.070, -10), (1.700, -1.140, 0.160, 0.085, -5), (2.440, -1.140, 0.100, 0.050, 20),
]
# The white throat, on which black seams and a few dots are left between the spots that flow together there.
THROAT = [(0.345, -0.345), (0.480, -0.375), (0.640, -0.385), (0.790, -0.345), (0.900, -0.245), (1.010, -0.215), (1.120, -0.245), (1.210, -0.130), (1.310, -0.105), (1.335, -0.250),
          (1.300, -0.430), (1.225, -0.560), (1.205, -0.720), (1.080, -0.810), (0.940, -0.850), (0.820, -1.200), (0.300, -1.000), (0.300, -0.500)]
SEAMS = [([(1.030, -0.190), (1.020, -0.320), (1.060, -0.450), (1.040, -0.580), (0.985, -0.670)], [0.020, 0.012, 0.018, 0.013, 0.005]), ([(1.050, -0.450), (1.180, -0.415), (1.350, -0.430)], [0.012, 0.016, 0.024]),
         ([(0.640, -0.715), (0.760, -0.725), (0.880, -0.780), (0.990, -0.860)], [0.005, 0.013, 0.016, 0.022]), ([(0.830, -0.330), (0.870, -0.440)], [0.018, 0.006])]
DOTS = [(0.600, -0.500), (0.715, -0.555), (0.800, -0.620)]
# The pale bar across the snout before the eye, as a line (d, h) that runs down and back from the ridge.
BAR = [(0.490, 0.430), (0.590, 0.385), (0.700, 0.325), (0.800, 0.250), (0.885, 0.150)]
BAR_HALF = [0.040, 0.050, 0.056, 0.058, 0.050]
SADDLE = [(1.06, 1.60), (1.10, 0.80), (1.24, 0.66), (1.31, 0.50), (1.33, 0.34), (1.41, 0.21), (1.56, 0.15), (1.80, 0.19), (2.05, 0.16), (2.30, 0.17), (2.46, 0.22), (2.53, 0.40),
          (2.52, 0.60), (2.44, 0.82), (2.36, 1.60)]
CELL = 0.108        # width of a mesh of the yellow net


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


def spot(d, u, place, seed=0):
    """Signed distance to the edge of a spot, positive inside; its outline is a little uneven."""
    d0, u0, a, b, tilt = place
    c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    along, across = (d - d0) * c + (u - u0) * s, (u - u0) * c - (d - d0) * s
    angle = np.arctan2(across / b, along / a)
    edge = 1 + 0.045 * np.sin(3 * angle + 2.1 * seed) + 0.030 * np.sin(5 * angle + 4.7 * seed)
    return (edge - np.hypot(along / a, across / b)) * min(a, b)


def net(d, u):
    """Distance from the nearest thread of a net with uneven meshes: half the way between the centres of two of them."""
    row = np.floor(u / (0.87 * CELL))
    first, second = np.full(np.shape(d), np.inf), np.full(np.shape(d), np.inf)
    for down in (-2, -1, 0, 1, 2):
        r = row + down
        column = np.floor(d / CELL - 0.5 * (r % 2))
        for aside in (-1, 0, 1, 2):
            c = column + aside
            px = (c + 0.5 * (r % 2) + 0.58 * (paintkit.cell_random(c, r, 5) - 0.5)) * CELL
            py = (r + 0.5 + 0.58 * (paintkit.cell_random(c, r, 9) - 0.5)) * 0.87 * CELL
            distance = np.hypot(d - px, u - py)
            second = np.where(distance < first, first, np.minimum(second, distance))
            first = np.minimum(first, distance)
    return (second - first) / 2


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - MOUTH
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    low, _ = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
    u = -((ys + 0.5 - LAYOUT["skin"][1]) + low[1]) / DENSITY - MOUTH
    grain = paintkit.cell_random(xs // 2, ys // 2, 3)
    patches = np.round(noise(d * 4, t * 9, 1) * 4) / 4

    # Ground: a warm black, a little lighter and bluer along the middle of the flank, brownish on the head.
    colour = ramp(t, [0.0, 0.15, 0.40, 0.60, 0.85, 1.0], [(36, 33, 42), (34, 31, 41), (43, 40, 54), (36, 33, 44), (28, 25, 34), (25, 22, 30)])
    colour = mix(colour, (45, 36, 44), 0.7 * step(1.25, 0.85, d))
    colour *= (1 + 0.16 * (patches - 0.5) + 0.07 * (grain - 0.5))[..., None]
    # Rows of small plates, a hint of them on the trunk.
    scale = np.maximum(np.abs(np.sin(np.pi * (d * 8 + u * 6.5))), np.abs(np.sin(np.pi * (d * 8 - u * 6.5))))
    colour *= (1 + 0.16 * step(0.90, 1.0, scale) * step(1.35, 1.6, d) * step(3.5, 3.2, d))[..., None]

    # Faint clouds where other spots shine through on the rear flank.
    for place in ((2.36, 0.02, 0.10, 0.08, 0), (2.95, 0.10, 0.10, 0.11, 0)):
        colour = mix(colour, (92, 112, 132), 0.40 * step(-0.02, 0.09, spot(d, u, place)))

    # The saddle: a yellow net over black, denser with yellow on the nape, that breaks off with open meshes at its edge.
    wobble = 0.05 * (noise(d * 11, u * 11, 7) - 0.5)
    inside = within(d, u, SADDLE) + wobble
    thread = np.interp(d, [1.05, 1.30, 1.7, 2.5], [0.021, 0.0175, 0.0145, 0.0135])
    gold = ramp(u, [0.15, 0.45, 0.9], [(222, 178, 44), NET, (240, 206, 62)])
    colour = mix(colour, gold, step(thread + 0.005, thread - 0.005, net(d, u)) * step(-0.004, 0.045, inside))
    # The groove for the folded spines.
    colour = mix(colour, (26, 23, 32), step(0.052, 0.030, np.abs(x)) * (d > 1.36) * (d < 2.0) * (h > 0.3))

    # White spots, with the faintest shade of the plates in them.
    white = ramp(t, [0.4, 0.7, 0.9, 1.0], [WHITE, (254, 251, 247), (246, 243, 244), (238, 235, 240)])
    white *= (1 - 0.035 * step(0.88, 1.0, scale) - 0.020 * (grain - 0.5))[..., None]
    throat = step(-0.004, 0.006, within(d, u, curve([*THROAT, THROAT[0]])[:-1]))
    for points, half in SEAMS:
        throat *= 1 - stroke(d, u, points, half, 0.005)
    for px, py in DOTS:
        throat *= step(0.012, 0.022, np.hypot(d - px, u - py))
    colour = mix(colour, white, throat)
    for seed, place in enumerate(SPOTS):
        colour = mix(colour, white, step(-0.004, 0.006, spot(d, u, place, seed)))

    colour = paint_tail_base(colour, d, h, k)
    # A thin yellow line along the foot of the soft fins, where their yellow bases join the skin.
    foot = OUTLINE("top", d) - h
    colour = mix(colour, (232, 160, 30), 0.9 * step(0.018, 0.008, np.abs(x)) * (foot < 0.05) * step(2.80, 2.95, d) * step(3.78, 3.70, d))
    colour = mix(colour, (232, 160, 30), 0.9 * step(0.018, 0.008, np.abs(x)) * (h - OUTLINE("bot", d) < 0.05) * step(2.88, 2.96, d) * step(3.76, 3.70, d))
    return np.where((ring <= 6)[..., None], paint_head(colour, d, h, u, ring), colour)


def paint_tail_base(colour, d, h, k):
    """The stalk of the tail: yellow with white dots above, white below, rows of small black spines between; a white patch before and behind."""
    field = within(d, h, curve([(3.50, 0.10), (3.60, 0.30), (3.80, 0.30), (3.99, 0.30), (4.03, 0.05), (4.01, -0.12), (3.82, -0.13), (3.62, -0.11), (3.52, -0.04), (3.50, 0.10)])[:-1])
    colour = mix(colour, YELLOW, step(-0.004, 0.006, field))
    for i, (px, py) in enumerate([(3.60, 0.09), (3.70, 0.14), (3.71, 0.04), (3.80, 0.09), (3.81, -0.005), (3.90, 0.06), (3.91, -0.035), (3.985, 0.025), (3.62, 0.005), (3.985, -0.055)]):
        colour = mix(colour, (255, 252, 232), step(0.027, 0.016, np.hypot(d - px, h - py)) * (field > 0.01))
    below = within(d, h, curve([(3.53, -0.17), (3.66, -0.125), (3.84, -0.125), (4.01, -0.115), (4.02, -0.19), (3.86, -0.245), (3.68, -0.30), (3.56, -0.27), (3.53, -0.17)])[:-1])
    colour = mix(colour, WHITE, step(-0.004, 0.006, below))
    for place in ((3.445, 0.050, 0.062, 0.100, 28), (4.115, -0.045, 0.036, 0.062, 0)):
        colour = mix(colour, WHITE, step(-0.004, 0.006, spot(d, h, place)))
    for row, (start, end) in ((-0.088, (3.60, 4.02)), (-0.178, (3.64, 3.99))):
        for px in np.arange(start, end, 0.070):
            colour = mix(colour, BLACK, step(0.020, 0.011, np.hypot(d - px, h - row - 0.02 * (px - 3.8))))
    return colour


def paint_head(colour, d, h, u, ring):
    """Relief first, then the pale bar before the eye, then the lips."""
    cheek = step(0.36, 0.05, np.hypot(d - 0.80, (h + 0.02) * 1.2))
    colour = mix(colour, (62, 51, 62), 0.45 * cheek * (np.max(colour, axis=-1) < 90))
    # Gill slit: short and steep, just before the pectoral fin.
    slit, along = paintkit.polyline_distance(d, h, curve([(1.36, 0.06), (1.35, -0.06), (1.355, -0.18), (1.375, -0.30)]))
    colour = mix(colour, (84, 72, 84), 0.65 * step(0.034, 0.016, np.abs(slit - 0.028)) * (d < 1.36) * step(0, 0.2, along) * (np.max(colour, axis=-1) < 90))
    colour = mix(colour, (12, 10, 16), 0.9 * step(0.020, 0.008, slit))
    # A lighter rim around the socket of the eye, which would be lost in the black.
    socket = np.hypot(d - EYE["d"], h - EYE["h"])
    colour = mix(colour, (66, 58, 72), 0.55 * step(0.185, 0.130, socket) * (h < 0.62) * (np.max(colour, axis=-1) < 90))

    colour = mix(colour, BAND, stroke(d, h, BAR, BAR_HALF, 0.006))

    # Thick orange lips, a fine black line behind them, then a white one, pale blue at its hind edge.
    edge = 0.205 + 0.050 * np.cos(np.clip(h / 0.25, -1, 1) * np.pi / 2)
    line = (d > edge + 0.018) & (d < edge + 0.056)
    colour = np.where((d < edge + 0.030)[..., None], BLACK, colour)
    colour = mix(colour, (246, 249, 255), line)
    colour = mix(colour, (150, 186, 236), 0.60 * line * (d > edge + 0.042))
    lip = step(edge + 0.004, edge - 0.004, d)
    colour = mix(colour, ramp(h, [-0.22, -0.05, 0.08, 0.25], [(236, 146, 20), (250, 166, 22), ORANGE, (255, 192, 44)]), lip)
    colour = mix(colour, (214, 122, 22), 0.45 * lip * step(0.030, 0.006, edge - d))
    return mix(colour, (70, 34, 28), 0.92 * step(0.175, 0.150, d) * (ring > 0.02) * (h < 0.013) * (h > -0.015))


def paint_jaw(attrs):
    d, h = attrs[..., 2] + LENGTH / 2, attrs[..., 1] - MOUTH
    colour = ramp(h, [-0.23, -0.12, -0.03], [(232, 140, 20), (248, 162, 22), (255, 176, 26)])
    return mix(colour, (96, 46, 28), 0.85 * (h > -0.017))


def paint_eye(attrs):
    """Dark as the head: a large black pupil in a brown iris with a thin golden ring."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-1.0, 0.0, 1.0], [(48, 40, 50), (58, 49, 60), (70, 61, 74)])
    colour = np.where((radius < 0.69)[..., None], (78, 62, 54), colour)
    colour = np.where((radius < 0.52)[..., None], (150, 122, 78), colour)
    colour = np.where((radius < 0.44)[..., None], (10, 10, 16), colour)
    return np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.20)) < 0.085)[..., None], (214, 226, 238), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def scalloped(m, depth=0.02):
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_soft(m, foot):
    """Soft dorsal and anal fin: clear in life, here a pale lavender blue, with a scalloped yellow band at the foot."""
    colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(186, 184, 208), (200, 203, 226), (212, 217, 236), (228, 232, 244)])
    colour = rays_of(m, colour, (164, 166, 200), 0.0075, 0.55, branch=2)
    band = foot * (0.86 + 0.14 * np.cos(2 * np.pi * m.across))
    colour = mix(colour, (252, 178, 28), m.along < band)
    colour = mix(colour, (222, 136, 20), 0.6 * (m.along < 0.06))
    return colour, scalloped(m, 0.03)


def paint_dorsal(m, a):
    return paint_soft(m, np.interp(m.position, [0, 0.12, 0.35, 0.9, 1], [0.05, 0.12, 0.25, 0.27, 0.30]))


def paint_anal(m, a):
    return paint_soft(m, np.interp(m.position, [0, 0.10, 0.35, 0.9, 1], [0.16, 0.24, 0.30, 0.30, 0.32]))


def paint_caudal(m, a):
    """Black with a broad pale band that follows the edge and ends before the outermost rays, and a fine white hem."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 1.0], [(36, 32, 42), (30, 27, 36)])
    colour = rays_of(m, colour, (52, 47, 60), 0.0075, 0.7, branch=2)
    ragged = 0.030 * (paintkit.cell_random(np.floor(m.position * 32), 0, 4) - 0.5)
    band = (m.along > 0.40 + 0.06 * outer + ragged) & (m.along < 0.755 - 0.02 * outer + ragged) & (outer < 0.90)
    pale = ramp(m.along, [0.38, 0.52, 0.75], [(222, 216, 158), (248, 246, 208), (255, 253, 232)])
    pale = rays_of(m, pale, (206, 202, 160), 0.0075, 0.65, branch=2)
    colour = np.where(band[..., None], pale, colour)
    colour = mix(colour, (226, 232, 240), 0.9 * (m.along > 0.968))
    return colour, scalloped(m, 0.012)


def paint_pectoral(m, a):
    """Clear with whitish rays, on a yellow foot with a black line."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(206, 204, 206), (222, 224, 230), (238, 241, 246)])
    colour = rays_of(m, colour, (172, 176, 192), 0.0075, 0.55, branch=2)
    colour = np.where((m.along < 0.17)[..., None], (232, 176, 50), colour)
    colour = np.where((m.along < 0.09)[..., None], (40, 34, 42), colour)
    return colour, scalloped(m, 0.04)


def paint_trigger(m, a):
    """Black spines with a black web, yellow at the foot between the first two."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(44, 39, 50), (36, 32, 42), (28, 25, 34)])
    colour = mix(colour, (236, 192, 62), step(0.30, 0.16, m.along) * (m.cell == 0) * (m.across > 0.15))
    spine = paintkit.segment_distance(a[..., 0], a[..., 1], (0.0, -0.03), (0.085, 0.560))[0]
    colour = np.where((spine < 0.036)[..., None], (50, 44, 56), colour)
    colour = np.where((spine < 0.014)[..., None], (74, 66, 80), colour)
    return colour, (m.inside & (m.along <= 1 - 0.18 * np.sin(np.pi * np.clip(m.across, 0, 1)))) | ((spine < 0.027) & (a[..., 1] < 0.565))


def paint_pelvic(m, a):
    colour = ramp(m.along, [0.0, 1.0], [(28, 25, 34), (52, 46, 58)])
    return rays_of(m, colour, (76, 68, 80), 0.0075, 0.6, branch=2), m.inside & (m.along <= 1)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (112, 60, 58), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    painters = {"dorsal_1": paint_trigger, "dorsal_2": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), attrs)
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
    idle.rotate("dorsal_fin_1", lambda phase: (4 + 14 * np.sin(np.pi * phase) ** 4, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.045 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: the same wave, faster and wider. The body stays stiff and the tail only steers.
    swim = animkit.Clip(2.0, 80)
    animkit.yaw_wave(swim, [("body", 0.5, 0), ("rear", -0.6, 30), ("tail", 1.6, 90), ("caudal_fin", 3.5, 140)])
    wave_fins(swim, 4, 28, 28)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 11 * animkit.sine(phase, 4, l)), s * 7 * animkit.sine(phase, 4, l + 80)))
    swim.hold("dorsal_fin_1", "rotation", (-12, 0, 0))
    clips["swim"] = swim

    # Fleeing: now the tail does the work. The spines lie in their groove, all other fins are held close.
    dart = animkit.Clip(0.18, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 9.0, 50), ("tail", 17.0, 105), ("caudal_fin", 21.0, 165)])
    dart.hold("dorsal_fin_1", "rotation", (-12, 0, 0))
    parts = fins()
    for bone, part, split, sign in (("dorsal_fin_2", "dorsal_2", DORSAL_SPLIT, 1), ("anal_fin", "anal", ANAL_SPLIT, -1)):
        # Both halves lean back into the body as one piece: the hind one follows the turn about the foot of the front one.
        start, end = base_line(parts[part], (0, split))
        angle, (_, up, back) = np.radians(9 * sign), end - start
        follow = (0, np.cos(angle) * up - np.sin(angle) * back - up, np.sin(angle) * up + np.cos(angle) * back - back)
        for name, shift in ((bone, (0, 0, 0)), (f"{bone}_rear", follow)):
            dart.hold(name, "rotation", (-9 * sign, 0, 0)).hold(name, "position", tuple(np.add(shift, (0, -0.065 * sign, 0))))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 24, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side with the first spine locked upright. Two bursts in which head
    # and tail curl up off the ground and slap back, then a pause with a twitch; gasping all the while.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.83 + 0.27 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -13), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("dorsal_fin_1", "rotation", (FOLDED - 6, 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.08)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
