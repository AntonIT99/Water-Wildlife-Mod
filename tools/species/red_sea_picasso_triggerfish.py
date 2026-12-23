"""Red Sea Picasso triggerfish (Rhinecanthus assasi): model, texture and animations.

    python tools/species/red_sea_picasso_triggerfish.py            writes the three asset files
    python tools/species/red_sea_picasso_triggerfish.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the lips to the
end of the tail. Lengths below are `d`, units behind the tip of the lips; heights are `h`, units above
the line on which the jaws meet, or `y` above the entity's origin. Proportions are measured from
photographs of living fish exactly from the side: the body without fins is 43 % of the total length
deep, the eye sits at 26 % just under the profile, the first dorsal spine at 34 %, the stalk of the
tail is thinnest at 82 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "red_sea_picasso_triggerfish"
WIDTH, HEIGHT = 512, 256
DENSITY = 128       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 176
LENGTH = 3.2
MOUTH = 0.79        # height of the line where the jaws meet


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: back and belly as heights above the mouth, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.072, -0.074, 0.074),
    (0.045, 0.132, -0.126, 0.112),
    (0.105, 0.162, -0.150, 0.117),
    (0.20, 0.210, -0.200, 0.134),
    (0.36, 0.288, -0.284, 0.160),
    (0.50, 0.362, -0.345, 0.180),
    (0.66, 0.462, -0.410, 0.200),
    (0.83, 0.572, -0.468, 0.219),
    (0.96, 0.652, -0.508, 0.233),
    (1.12, 0.704, -0.552, 0.246),
    (1.30, 0.728, -0.596, 0.252),
    (1.46, 0.728, -0.628, 0.249),
    (1.58, 0.722, -0.638, 0.241),
    (1.74, 0.694, -0.545, 0.219),
    (1.90, 0.634, -0.436, 0.188),
    (2.06, 0.556, -0.340, 0.153),
    (2.22, 0.460, -0.246, 0.119),
    (2.36, 0.362, -0.160, 0.091),
    (2.50, 0.268, -0.076, 0.066),
    (2.62, 0.212, -0.022, 0.050),
    (2.76, 0.218, -0.030, 0.034),
])
MOUTH_CORNER = 0.105
JOINTS = (1.74, 2.36, 2.62)       # body | rear | tail | caudal fin
AXIS = 0.095                      # height of the middle of the tail stalk
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give the flank its roundness under the game's one normal per face. The head
# has a broad roof with steep sides, on whose upper edge the eyes sit; the belly narrows to a keel.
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


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.025), (0.78, 0.105), (0.96, 0.27), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    # the flesh of the tail stalk ends in a blunt edge on the fin
    end = section(2.76, END_SHAPE) * (0.16, 1, 1)     # not quite closed: a face in the plane of the fin would flicker
    end[:, 1] = MOUTH + AXIS + (end[:, 1] - MOUTH - AXIS) * 0.88
    return [
        snout(0.00, [(0.48, 0.05), (0.84, 0.22), (0.98, 0.60)]),
        snout(0.045, [(0.46, 0.05), (0.82, 0.20), (0.98, 0.52)]),
        corner,
        section(0.36, HEAD_SHAPE),
        section(0.66, HEAD_SHAPE),
        section(0.98, HEAD_SHAPE),
        section(1.18, BODY_SHAPE),
        section(1.40, BODY_SHAPE),
        section(1.58, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.05, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], END_SHAPE),
        end,
    ]


CORNER_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 9, 11, 12
EYE = dict(d=0.835, h=0.497, radius=0.077)
EYE_SIZE = int(np.ceil(EYE["radius"] * 2 * EYE_DENSITY)) + 4

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (374, 2), "dorsal_2": (374, 112), "anal": (266, 178), "pectoral": (2, 188), "dorsal_1": (70, 202), "eye": (128, 212),
          "jaw": (174, 208), "mouth": (194, 214), "pelvic": (208, 214)}
PATCH = 6  # side of the plain patches for the inside of the mouth

SOFT_DORSAL, SOFT_ANAL = 25, 22
# The wave runs over two bones. The hind one starts at the column `split`; both show the strip behind it, so that
# no slit opens between them.
DORSAL_COLUMNS, DORSAL_SPLIT = [0, 4, 10, 13, 18, 24], 2
ANAL_COLUMNS, ANAL_SPLIT = [0, 3, 9, 12, 16, 21], 2


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    i = np.arange(SOFT_DORSAL)
    return lean(np.linspace(1.755, 2.475, SOFT_DORSAL), np.interp(i, [0, 2, 5, 10, 16, 21, 24], [0.150, 0.225, 0.268, 0.272, 0.245, 0.200, 0.130]),
                np.interp(i, [0, 5, 14, 24], [40, 44, 53, 68]))


def anal_rays():
    i = np.arange(SOFT_ANAL)
    return lean(np.linspace(1.905, 2.500, SOFT_ANAL), np.interp(i, [0, 2, 4, 9, 14, 19, 21], [0.140, 0.215, 0.252, 0.258, 0.235, 0.185, 0.120]),
                np.interp(i, [0, 5, 14, 21], [30, 38, 50, 66]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Edge almost straight, the corners a little rounded.
    spread = np.linspace(-1, 1, 15)
    far = np.interp(np.abs(spread), [0, 0.5, 0.75, 0.9, 1.0], [LENGTH, 3.196, 3.178, 3.145, 3.085])
    high = MOUTH + 0.035 + np.sign(spread) * np.interp(np.abs(spread), [0, 0.5, 0.75, 0.9, 1.0], [0, 0.190, 0.290, 0.345, 0.368])
    caudal = [((2.66 + 0.04 * (1 - abs(t)), MOUTH + AXIS + 0.098 * t), (d, y)) for t, d, y in zip(spread, far, high)]

    # The first dorsal fin, drawn as if raised: p runs along the back, q upwards from it.
    trigger = [((0.0, 0.0), (0.055, 0.300)), ((0.095, 0.0), (0.150, 0.195)), ((0.180, 0.0), (0.220, 0.105)), ((0.345, 0.0), (0.335, 0.020))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.3, 0.2, 0.6, 1], [0.215, 0.285, 0.335, 0.375, 0.390, 0.350])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-38, -4, 26]))
        base = np.array([0.0, 0.066 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))

    # There are no pelvic fins, only the end of the pelvic bone: a short rough spine with a flap of skin.
    pelvic = [((1.47, bot(1.47)), (1.655, MOUTH - 0.672)), ((1.56, bot(1.56)), (1.700, MOUTH - 0.660)), ((1.65, bot(1.65)), (1.720, MOUTH - 0.612))]
    return {
        "dorsal_1": Fin(trigger, [0, 3], embed=0.02),
        "dorsal_2": Fin(dorsal_rays(), DORSAL_COLUMNS, embed=0.06),
        "anal": Fin(anal_rays(), ANAL_COLUMNS, embed=0.06),
        "caudal": Fin(caudal, [0, 3, 7, 11, 14], embed=0.08),
        "pectoral": Fin(pectoral, [0, 4, 9, 13], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2], pad=0.012, embed=0.04),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right pectoral fin and of the first dorsal: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.228, MOUTH - 0.030, z(1.000)])
PECTORAL_ALONG = unit([0.44, 0.10, 0.89])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, -0.20]), PECTORAL_ALONG))
TRIGGER = 1.09      # length at which the first spine stands
FOLDED = 70         # degrees by which it leans back at rest
TRIGGER_ORIGIN = np.array([0, float(top(TRIGGER)) - 0.012, z(TRIGGER)])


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
    model.bone("root", None, (0, MOUTH + 0.04, 0))
    body = model.bone("body", "root", (0, MOUTH + 0.04, z(1.25)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, MOUTH - 0.01, z(0.125)))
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
            mesh.add(points, patch("mouth", 4), inside=(0, MOUTH + 0.2, z(0.10)), island="mouth")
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
    for index, mesh, points, reach, inset in ((FIRST_REAR, rear, range(POINTS), 0.060, 0.0045), (FIRST_TAIL, tail, SLENDER, 0.045, 0.0055), (FIRST_CAUDAL, caudal, SLENDER, 0.030, 0.0050)):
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
    def jaw_ring(d, scale=1.0, tongue=0.018):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(0.010, 0.96, tongue=0.002), jaw_ring(0.048), jaw_ring(0.118, 1.015) - (0, 0.003, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth", 4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, MOUTH - 0.04, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)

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
    # From afar the lower lip is yellow too. The front of the lips is closed, and as large as their thickest
    # part, since the ring there is left out.
    lip = [chin.flat[a][b] + chin_corner for a, b in ((0, 1), (1, 1), (1, 2), (0, 2))]
    head, rim = model.far["body"], set()
    for face in head.faces:
        if max(point[2] for point in face.points) < z(MOUTH_CORNER + 0.01) and max(point[1] for point in face.points) < MOUTH + 0.001:
            face.uvs = [tuple(uv) for uv in lip[:len(face.uvs)]]
        face.points = [(1.35 * px, MOUTH + 1.45 * (py - MOUTH), pz) if pz < z(0.04) else (px, py, pz) for px, py, pz in face.points]
        rim |= {point for point in face.points if point[2] < z(0.04) and point[0] >= 0}
    rim = sorted(rim, key=lambda point: -point[1])
    for a, b in zip(rim, rim[1:]):
        head.add([a, np.multiply(a, (-1, 1, 1)), np.multiply(b, (-1, 1, 1)), b], lip, outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a domed turret with eight sides on the upper edge of the head, which reaches the profile of
    the forehead. Returns a flat square that stands for the right one from afar."""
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
    foot, dome = circle(1.0, -0.010, 0.038), circle(0.72, 0.040)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            middle = spot - 0.05 * normal
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], inside=middle * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.022)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game gives a flank at most two thirds of its light, so the colours here are brighter than on a photograph.

TAN = (214, 194, 160)
WHITE = (255, 251, 247)
BLUE = (164, 178, 255)      # a pale lilac blue, which the shade on the flank deepens
CROWN_BLUE = (112, 138, 250)      # the roof gets the full light
INK = (30, 25, 30)
YELLOW = (242, 226, 60)
LIP = (255, 232, 72)
ORANGE = (255, 164, 36)
STALK = (220, 197, 168)      # skin and fin meet in this colour

# The marks of the head as lines (d, h). On the roof they run straight across, so that both sides meet.
BAR = [(0.840, 0.60), (0.842, 0.45), (0.859, 0.30), (0.879, 0.15), (0.895, 0.04), (0.912, -0.04), (0.934, -0.13), (0.952, -0.225)]
BAR_HALF = [0.045, 0.050, 0.050, 0.048, 0.042, 0.030, 0.020, 0.008]
BLUE_FRONT = [(0.712, 0.62), (0.716, 0.50), (0.732, 0.42), (0.734, 0.32), (0.735, 0.20), (0.750, 0.08), (0.784, -0.03), (0.842, -0.13), (0.922, -0.212)]
BLUE_INNER = [(0.748, 0.475), (0.782, 0.405), (0.803, 0.30), (0.826, 0.18), (0.849, 0.06), (0.878, -0.04), (0.911, -0.13), (0.935, -0.195)]
BLUE_BEHIND = [(0.963, 0.75), (0.963, 0.63), (0.938, 0.55), (0.912, 0.44), (0.912, 0.32), (0.929, 0.20), (0.941, 0.10), (0.940, 0.01)]
CHEEK_LINE = [(0.128, 0.24), (0.134, 0.165), (0.162, 0.095), (0.225, 0.030), (0.32, -0.020), (0.45, -0.062), (0.60, -0.105), (0.75, -0.152), (0.86, -0.193), (0.925, -0.222)]
CHEEK_HALF = [0.022, 0.024, 0.029, 0.030, 0.027, 0.022, 0.018, 0.0145, 0.011, 0.007]
CROWN = (0.690, 0.985)      # front and back of the bars between the eyes: four blue with three black between them
CROWN_BLACK = ((0.724, 0.778), (0.810, 0.864), (0.896, 0.952))

# The three rows of small spines on the tail stalk.
ROWS = [([(1.99, 0.190), (2.08, 0.222), (2.20, 0.234), (2.32, 0.222), (2.44, 0.190)], 0.0170),
        ([(1.875, 0.072), (1.97, 0.103), (2.10, 0.122), (2.25, 0.130), (2.42, 0.122), (2.56, 0.104), (2.68, 0.086)], 0.0190),
        ([(1.945, -0.012), (2.03, -0.026), (2.15, -0.024), (2.30, -0.006), (2.46, 0.014), (2.64, 0.032)], 0.0175)]
FIELD = [(1.870, 0.085), (1.925, 0.150), (1.955, 0.225), (2.06, 0.272), (2.20, 0.284), (2.34, 0.264), (2.46, 0.212), (2.58, 0.158), (2.70, 0.090), (2.64, 0.020), (2.46, -0.006),
         (2.30, -0.026), (2.15, -0.044), (2.02, -0.044), (1.93, -0.014)]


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


def paint_skin(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - MOUTH
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grain = paintkit.cell_random(xs // 2, ys // 2, 3)
    patches = np.round(noise(d * 6, t * 9, 1) * 4) / 4

    # Ground: sandy above, more olive and golden along the flank, rosy behind the pectoral fin.
    tan = ramp(t, [0.0, 0.08, 0.20, 0.36, 0.50, 0.65], [(172, 143, 94), (182, 152, 99), (193, 162, 107), (206, 177, 116), (220, 195, 134), (236, 218, 182)])
    golden = step(0.62, 0.10, np.hypot((d - 1.72) * 0.85, (h - 0.12) * 1.5))
    tan = mix(tan, (214, 192, 104), 0.72 * golden)
    dusky = step(0.36, 0.05, np.hypot((d - 1.90) * 0.9, (h - 0.36) * 1.6))
    tan = mix(tan, (150, 122, 84), 0.50 * dusky)
    rosy = step(0.34, 0.06, np.hypot((d - 1.17) * 0.9, (h - 0.02) * 1.1))
    tan = mix(tan, (212, 164, 146), 0.62 * rosy)

    # White belly: a crisp border along the line of the cheek, a soft one behind the gill slit.
    line = np.interp(d, [p[0] for p in CHEEK_LINE], [p[1] for p in CHEEK_LINE])
    border = np.where(d < 0.925, line, np.interp(d, [0.925, 1.10, 1.40, 1.75, 1.95, 2.3, 2.7], [-0.215, -0.200, -0.155, -0.125, -0.085, -0.035, 0.02]))
    soft = np.interp(d, [0.90, 1.05, 1.6, 2.1, 2.5], [0.006, 0.090, 0.165, 0.110, 0.06])
    pale = step(soft, -soft, h - border)
    pale = pale * pale * (3 - 2 * pale)
    white = ramp(t, [0.45, 0.70, 0.88, 1.0], [WHITE, (253, 249, 248), (244, 240, 246), (232, 228, 238)])
    colour = mix(tan, white, pale)
    colour *= (1 + 0.050 * (patches - 0.5) + 0.028 * (grain - 0.5))[..., None]

    # Fine rows of scales, only a hint of them.
    scale = np.sin(2 * np.pi * (d * 11 + h * 9)) * np.sin(2 * np.pi * (d * 11 - h * 9))
    colour *= (1 + 0.010 * scale * (d > 1.0) * (d < 2.0))[..., None]
    # Pale streaks that slant down and back behind the pectoral fin.
    for start in (1.13, 1.20, 1.27, 1.34):
        streak = stroke(d, h, [(start, 0.155 - 0.5 * (start - 1.13)), (start + 0.10, 0.0 - 0.3 * (start - 1.13)), (start + 0.25, -0.20)], 0.0045, 0.005)
        colour = mix(colour, (255, 244, 230), 0.62 * streak * (1 - pale))

    colour = paint_vent(colour, d, h)
    colour = paint_tail_base(colour, d, h, t)

    # Orange ridge from the bars of the crown to the soft dorsal, with the dark groove of the folded spines in it.
    ridge = np.abs(x)
    orange = step(0.112, 0.060, ridge + 0.018 * (patches - 0.5)) * step(0.985, 1.05, d) * step(1.76, 1.52, d) * (h > 0.3)
    colour = mix(colour, (255, 166, 36), 0.88 * orange)
    groove = step(0.022, 0.012, ridge) * (d > 1.075) * (d < 1.46) * (h > 0.3)
    colour = mix(colour, (112, 74, 50), 0.85 * groove)
    # A dark brown line along the foot of the soft dorsal, and a fainter one along the anal fin.
    foot = OUTLINE("top", d) - h
    colour = mix(colour, (104, 66, 48), 0.80 * step(0.052, 0.022, foot) * step(1.72, 1.82, d) * step(2.50, 2.40, d))
    colour = mix(colour, (214, 196, 206), 0.6 * step(0.035, 0.012, h - OUTLINE("bot", d)) * step(1.90, 1.98, d) * step(2.54, 2.46, d))

    return np.where((ring <= 6)[..., None], paint_head(colour, d, h, k, ring, t), colour)


def paint_vent(colour, d, h):
    """A lengthwise oval just before the anal fin, along the edge of the belly: orange in front, black behind."""
    c, n = np.cos(np.radians(26)), np.sin(np.radians(26))
    along, across = (d - 1.775) * c + (h + 0.440) * n, (h + 0.440) * c - (d - 1.775) * n
    oval = np.hypot(along / 0.138, across / 0.062)
    spot = step(1.07, 0.93, oval)
    colour = mix(colour, ORANGE, spot)
    colour = mix(colour, (246, 134, 16), 0.5 * spot * step(-0.05, 0.03, along))
    return mix(colour, INK, step(1.10, 0.92, np.hypot((along - 0.090) / 0.098, (across + 0.052) / 0.066)) * step(1.12, 1.0, oval))


def paint_tail_base(colour, d, h, t):
    """Three rows of black spines on a white field, and the root of the tail fin behind them."""
    back = ramp(t, [0.0, 0.20, 0.38], [(190, 160, 114), (196, 168, 124), STALK])      # the upper side gets the full light
    colour = mix(colour, back, 0.9 * step(2.46, 2.66, d))
    field = within(d, h, curve([*FIELD, FIELD[0]])[:-1])
    colour = mix(colour, (255, 252, 226), step(-0.006, 0.004, field))
    teeth = 0.0030 * np.sin(2 * np.pi * d * 21)        # the rows are made of single scales
    for points, half in ROWS:
        distance, along = paintkit.polyline_distance(d, h, curve(points))
        width = (half + teeth) * np.interp(along, [0, 0.10, 0.85, 1], [0.55, 1, 1, 0.6])
        colour = mix(colour, INK, step(width + 0.004, width - 0.004, distance))
    return colour


def paint_head(colour, d, h, k, ring, t):
    """The mask: relief first, then the coloured bars with their blue edges, then the lips."""
    # Soft relief: a fuller cheek, darker in front of the eye.
    cheek = step(0.30, 0.05, np.hypot(d - 0.52, (h - 0.06) * 1.3))
    colour = mix(colour, (236, 218, 186), 0.40 * cheek * (h > np.interp(d, [p[0] for p in CHEEK_LINE], [p[1] for p in CHEEK_LINE])) * (d < 0.74))
    colour = mix(colour, (226, 212, 96), 0.45 * step(0.075, 0.018, 0.735 - d) * (d < 0.80) * step(0.46, 0.36, h) * (h > -0.12))       # a breath of yellow before the first blue line

    # Between the first two blue lines the skin is yellow, and so it is behind the last one.
    lane = within(d, h, [(0.745, 0.44), *BLUE_INNER[1:], *BLUE_FRONT[:2:-1]])
    colour = mix(colour, YELLOW, step(-0.004, 0.004, lane))
    behind = np.interp(-h, [-p[1] for p in BLUE_BEHIND], [p[0] for p in BLUE_BEHIND])
    colour = mix(colour, YELLOW, 0.85 * step(0.062, 0.030, d - behind) * (d > behind) * step(0.47, 0.38, h) * step(0.07, 0.15, h))

    # Gill slit and the fold of skin before the pectoral fin.
    slit, along = paintkit.polyline_distance(d, h, curve([(0.968, 0.20), (0.958, 0.08), (0.952, -0.02), (0.968, -0.12), (0.985, -0.20)]))
    colour *= (1 - 0.34 * step(0.022, 0.004, slit) * step(0, 0.2, along) * step(1, 0.85, along))[..., None]

    # The brown line of the cheek runs over the snout and joins that of the other side; it darkens backwards.
    line = stroke(d, h, CHEEK_LINE, CHEEK_HALF)
    colour = mix(colour, ramp(d, [0.12, 0.26, 0.45, 0.9], [(150, 92, 34), (112, 58, 28), (70, 34, 30), (52, 26, 28)]), line)

    colour = mix(colour, INK, stroke(d, h, BAR, BAR_HALF) * (h < 0.52))
    # Around the eye the skin is blue in front and black behind, up to the edge of the roof.
    behind = np.interp(-h, [-p[1] for p in BLUE_BEHIND], [p[0] for p in BLUE_BEHIND])
    beside = (h > 0.425) & (d > 0.712) & (d < behind) & (np.hypot(d - EYE["d"], h - EYE["h"]) < 0.16)
    colour = np.where(beside[..., None], np.where((d < 0.766)[..., None], BLUE, INK), colour)
    colour = mix(colour, BLUE, stroke(d, h, BLUE_FRONT, [0.0115, 0.0115, 0.0105, 0.0100, 0.0100, 0.0100, 0.0095, 0.0090, 0.007]) * (d > 0.69))
    colour = mix(colour, BLUE, stroke(d, h, BLUE_INNER, [0.0085, 0.0085, 0.0080, 0.0080, 0.0080, 0.0075, 0.0065, 0.004]))
    colour = mix(colour, BLUE, stroke(d, h, BLUE_BEHIND, [0.0115, 0.0115, 0.0105, 0.0100, 0.0095, 0.0085, 0.0065, 0.002]))

    # Bars across the crown, on the roof between the eyes.
    crown = np.broadcast_to(np.array(CROWN_BLUE, float), colour.shape)
    for front, back in CROWN_BLACK:
        crown = mix(crown, INK, step(front - 0.003, front + 0.004, d) * step(back + 0.004, back - 0.003, d))
    colour = mix(colour, crown, (k < 2.03) * step(CROWN[0] - 0.003, CROWN[0] + 0.004, d) * step(CROWN[1] + 0.003, CROWN[1] - 0.004, d))

    # Blue behind the lips, fading into the white of the chin; the lips themselves are thick and yellow.
    edge = 0.088 + 0.012 * step(0.10, -0.02, h)
    over = np.interp(d, [p[0] for p in CHEEK_LINE], [p[1] for p in CHEEK_LINE])
    before = (d < 0.112) | ((h < over - 0.022) & (d < 0.60))
    colour = mix(colour, (120, 164, 255), before * step(0.30, 0.105, d) * step(-0.13, 0.02, h) * 0.95)
    lip = step(edge + 0.004, edge - 0.003, d)
    yellow = ramp(h, [-0.13, -0.02, 0.05, 0.13], [(236, 208, 48), (244, 208, 60), LIP, (255, 238, 104)])
    colour = mix(colour, yellow, lip)
    colour = mix(colour, (196, 150, 40), 0.55 * lip * step(0.014, 0.004, np.abs(d - edge)))
    return mix(colour, (168, 84, 48), 0.85 * step(0.092, 0.070, d) * (ring > 0.02) * (h < 0.0085) * (h > -0.01))


def paint_jaw(attrs):
    d, h, k = attrs[..., 2] + LENGTH / 2, attrs[..., 1] - MOUTH, attrs[..., 3]
    colour = ramp(h, [-0.16, -0.10, -0.03], [(214, 186, 48), (240, 214, 58), LIP])
    chin = step(0.098, 0.104, d + 0.25 * np.maximum(0, -h - 0.075))
    colour = mix(colour, mix(np.broadcast_to(np.array((253, 249, 248), float), colour.shape), (120, 164, 255), 0.95 * step(-0.13, 0.02, h)), chin)      # as the skin behind it
    colour = mix(colour, (200, 158, 46), 0.45 * (1 - chin) * step(0.083, 0.095, d + 0.25 * np.maximum(0, -h - 0.075)))
    return mix(colour, (190, 104, 54), 0.70 * (h > -0.0115) * (1 - chin))


def paint_eye(attrs):
    """Orange turret with a dark ring around a pupil that is drawn out forwards."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-1.0, -0.2, 0.5, 1.0], [(238, 110, 10), (255, 136, 14), (255, 154, 28), (255, 170, 44)])
    colour = mix(colour, (188, 74, 6), 0.8 * step(0.86, 0.95, radius) * step(0.9, 0.2, b))
    pupil = np.hypot((a + 0.06) / 1.25, b)
    colour = np.where((pupil < 0.45)[..., None], (166, 62, 8), colour)
    colour = np.where((pupil < 0.335)[..., None], (18, 26, 24), colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.17)) < 0.085)[..., None], (214, 236, 226), colour)


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def scalloped(m, depth=0.02):
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_dorsal(m, a):
    """Clear in life: here a pale grey with yellow in front and along the edge, dark at the foot."""
    colour = ramp(m.along, [0.0, 0.12, 0.35, 1.0], [(150, 112, 88), (196, 176, 150), (228, 220, 196), (232, 226, 206)])
    colour = mix(colour, (222, 214, 104), 0.75 * step(0.55, 0.0, m.position) * step(0.05, 0.5, m.along) + 0.35 * step(0.80, 1.0, m.along) * step(1.0, 0.5, m.position))
    return rays_of(m, colour, (204, 192, 158), 0.0046, 0.30, branch=2), scalloped(m)


def paint_anal(m, a):
    colour = ramp(m.along, [0.0, 0.25, 1.0], [(238, 230, 232), (232, 222, 220), (236, 228, 214)])
    return rays_of(m, colour, (208, 194, 192), 0.0046, 0.30, branch=2), scalloped(m)


def paint_caudal(m, a):
    colour = ramp(m.along, [0.0, 0.22, 0.50, 1.0], [STALK, STALK, (230, 216, 204), (226, 217, 208)])
    outer = np.abs(m.position * 2 - 1)
    colour = mix(colour, (232, 196, 150), 0.45 * step(0.70, 1.0, outer) + 0.30 * step(0.90, 1.0, m.along))
    colour = mix(colour, (210, 194, 184), 0.20 * (np.sin(m.position * np.pi * 7) > 0.55) * step(0.10, 0.35, m.along) * step(0.95, 0.75, m.along))
    return rays_of(m, colour, (200, 182, 170), 0.0048, 0.30, branch=2), scalloped(m, 0.015)


def paint_pectoral(m, a):
    colour = ramp(m.along, [0.0, 0.18, 0.5, 1.0], [(236, 202, 176), (240, 218, 200), (238, 226, 214), (240, 232, 222)])
    return rays_of(m, colour, (210, 188, 172), 0.0046, 0.34, branch=2), scalloped(m, 0.03)


def paint_trigger(m, a):
    """The spines, brown to black, with a dark web between them that shimmers blue at its foot."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(74, 70, 92), (46, 40, 52), (34, 28, 32)])
    spine = paintkit.segment_distance(a[..., 0], a[..., 1], (0.0, -0.02), (0.055, 0.300))[0]
    colour = np.where((spine < 0.026)[..., None], (122, 84, 58), colour)
    colour = np.where((spine < 0.010)[..., None], (162, 118, 82), colour)
    return colour, (m.inside & (m.along <= 1 - 0.18 * np.sin(np.pi * np.clip(m.across, 0, 1)))) | ((spine < 0.018) & (a[..., 1] < 0.302))


def paint_pelvic(m, a):
    colour = ramp(m.along, [0.0, 1.0], [(238, 234, 240), (250, 244, 240)])
    return rays_of(m, colour, (202, 192, 196), 0.005, 0.6, branch=2), m.inside & (m.along <= 1)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (132, 70, 62), True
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
    wave_fins(idle, 3, 17, 20)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 14 * animkit.sine(phase, 6, l)), s * 10 * animkit.sine(phase, 6, l + 80)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (4 + 14 * np.sin(np.pi * phase) ** 4, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: the same wave, faster and wider. The body stays stiff and the tail only steers.
    swim = animkit.Clip(2.0, 80)
    animkit.yaw_wave(swim, [("body", 0.5, 0), ("rear", -0.6, 30), ("tail", 1.6, 90), ("caudal_fin", 3.5, 140)])
    wave_fins(swim, 5, 23, 20)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 11 * animkit.sine(phase, 5, l)), s * 7 * animkit.sine(phase, 5, l + 80)))
    swim.hold("dorsal_fin_1", "rotation", (-12, 0, 0))
    clips["swim"] = swim

    # Fleeing: now the tail does the work. The spines lie in their groove, all other fins are held close.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 9.0, 50), ("tail", 17.0, 105), ("caudal_fin", 21.0, 165)])
    dart.hold("dorsal_fin_1", "rotation", (-12, 0, 0))
    parts = fins()
    for bone, part, split, sign in (("dorsal_fin_2", "dorsal_2", DORSAL_SPLIT, 1), ("anal_fin", "anal", ANAL_SPLIT, -1)):
        # Both halves lean back into the body as one piece: the hind one follows the turn about the foot of the front one.
        start, end = base_line(parts[part], (0, split))
        angle, (_, up, back) = np.radians(9 * sign), end - start
        follow = (0, np.cos(angle) * up - np.sin(angle) * back - up, np.sin(angle) * up + np.cos(angle) * back - back)
        for name, shift in ((bone, (0, 0, 0)), (f"{bone}_rear", follow)):
            dart.hold(name, "rotation", (-9 * sign, 0, 0)).hold(name, "position", tuple(np.add(shift, (0, -0.045 * sign, 0))))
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
    flop.track("root", "position", lambda phase: (0, -0.56 + 0.18 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -13), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("dorsal_fin_1", "rotation", (FOLDED - 6, 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 6 * max(0.0, curl(phase))), 0))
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
