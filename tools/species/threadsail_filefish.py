"""Threadsail filefish (Stephanolepis cirrhifer): model, textures and animations.

    python tools/species/threadsail_filefish.py            writes geometry, animations and the textures of both sexes
    python tools/species/threadsail_filefish.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the lips to the
end of the tail. Lengths below are `d`, units behind the tip of the lips; heights are `h`, units above
the line on which the jaws meet, or `y` above the entity's origin. Proportions are measured from
photographs of fresh and living fish exactly from the side: with the flap of the belly the body is
50 % of the total length deep, the eye sits at 25 % high on the flank, the spine at 28 %, the back
is highest at 48 %, where the soft dorsal fin begins, and the stalk of the tail is thinnest at 75 %.

Both sexes share body and pattern. In the male the second ray of the soft dorsal fin is drawn out into a
thread, which hangs on the bone `dorsal_fin_2_male`; its streaks are darker and its fins yellower.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "threadsail_filefish"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
DENSITY = 124       # texels per unit: a texel is about half a millimetre of fish
EYE_DENSITY = 150
LENGTH = 3.2
MOUTH = 1.10        # height of the line where the jaws meet


def z(d):
    return d - LENGTH / 2


# Outline of head and trunk: back and belly as heights above the mouth, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.00, 0.046, -0.044, 0.037),
    (0.05, 0.086, -0.083, 0.057),
    (0.11, 0.119, -0.117, 0.069),
    (0.18, 0.158, -0.164, 0.084),
    (0.32, 0.240, -0.292, 0.112),
    (0.48, 0.342, -0.455, 0.142),
    (0.64, 0.466, -0.600, 0.170),
    (0.80, 0.586, -0.712, 0.192),
    (0.91, 0.652, -0.768, 0.204),
    (1.12, 0.668, -0.822, 0.213),
    (1.30, 0.690, -0.826, 0.212),
    (1.44, 0.712, -0.782, 0.206),
    (1.55, 0.728, -0.728, 0.199),
    (1.75, 0.648, -0.628, 0.178),
    (1.92, 0.524, -0.538, 0.154),
    (2.08, 0.386, -0.414, 0.124),
    (2.24, 0.240, -0.248, 0.092),
    (2.34, 0.166, -0.154, 0.074),
    (2.44, 0.150, -0.120, 0.061),
    (2.54, 0.168, -0.136, 0.050),
    (2.64, 0.184, -0.152, 0.034),
])
MOUTH_CORNER = 0.11
JOINTS = (1.75, 2.26, 2.48)       # body | rear | tail | caudal fin
AXIS = 0.015                      # height of the middle of the tail stalk
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side, each looking a
# clearly different way, give this thin fish its volume under the game's one normal per face: a wedge
# rises to the back, the cheeks and the flank are full about the pectoral fin, and the belly narrows to a keel.
HEAD_SHAPE = [(0.27, 0.014), (0.60, 0.120), (0.87, 0.300), (1.00, 0.52), (0.79, 0.745), (0.36, 0.930)]
BODY_SHAPE = [(0.25, 0.016), (0.60, 0.110), (0.88, 0.275), (1.00, 0.49), (0.79, 0.745), (0.36, 0.930)]
REAR_SHAPE = [(0.30, 0.026), (0.64, 0.125), (0.90, 0.285), (1.00, 0.49), (0.82, 0.715), (0.38, 0.925)]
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
    ring[:, 2] += np.interp(d, [0.0, 0.10], [0.030, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.025), (0.78, 0.105), (0.96, 0.27), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    # the flesh of the tail stalk ends in a blunt edge on the fin
    end = section(2.64, END_SHAPE) * (0.16, 1, 1)     # not quite closed: a face in the plane of the fin would flicker
    end[:, 1] = MOUTH + AXIS + (end[:, 1] - MOUTH - AXIS) * 0.76
    return [
        snout(0.00, [(0.48, 0.05), (0.84, 0.22), (0.98, 0.60)]),
        snout(0.05, [(0.46, 0.05), (0.82, 0.20), (0.98, 0.52)]),
        corner,
        section(0.18, HEAD_SHAPE),
        section(0.48, HEAD_SHAPE),
        section(0.80, HEAD_SHAPE),
        section(1.10, BODY_SHAPE),
        section(1.33, BODY_SHAPE),
        section(1.55, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.02, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], END_SHAPE),
        end,
    ]


CORNER_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 9, 11, 12
EYE = dict(d=0.800, h=0.372, radius=0.108)
EYE_SIZE = int(np.ceil(EYE["radius"] * 2 * EYE_DENSITY)) + 4

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (404, 2), "dorsal_2": (396, 114), "anal": (333, 2), "dorsal_1": (424, 196), "pelvic": (350, 193),
          "pectoral": (355, 87), "eye": (-2, -2), "jaw": (5, 25), "thread": (2, 181), "mouth": (1, 52)}
PATCH = 6  # side of the plain patches for the inside of the mouth

SOFT_DORSAL, SOFT_ANAL = 33, 31
# The wave runs over two bones. The hind one starts at the column `split`; both show the strip behind it, so that
# no slit opens between them.
DORSAL_COLUMNS, DORSAL_SPLIT = [0, 3, 10, 17, 25, 32], 2
ANAL_COLUMNS, ANAL_SPLIT = [0, 3, 10, 16, 24, 30], 2


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def dorsal_rays():
    i = np.arange(SOFT_DORSAL)
    return lean(np.linspace(1.565, 2.300, SOFT_DORSAL), np.interp(i, [0, 1, 3, 6, 12, 20, 27, 32], [0.270, 0.345, 0.385, 0.385, 0.345, 0.285, 0.215, 0.120]),
                np.interp(i, [0, 4, 12, 22, 32], [6, 15, 30, 47, 66]))


def anal_rays():
    i = np.arange(SOFT_ANAL)
    return lean(np.linspace(1.690, 2.310, SOFT_ANAL), np.interp(i, [0, 1, 3, 6, 12, 19, 26, 30], [0.190, 0.245, 0.285, 0.295, 0.275, 0.235, 0.180, 0.110]),
                np.interp(i, [0, 4, 12, 21, 30], [8, 14, 26, 42, 62]), down=True)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # A fan with a round edge and bulging sides: the outermost rays end on them.
    spread = np.array([-1.0, -0.95, -0.88, -0.78, -0.62, -0.42, -0.21, 0.0, 0.21, 0.42, 0.62, 0.78, 0.88, 0.95, 1.0])
    stations = [0, 0.21, 0.42, 0.62, 0.78, 0.88, 0.95, 1.0]
    far = np.interp(np.abs(spread), stations, [LENGTH, 3.194, 3.172, 3.130, 3.070, 2.990, 2.880, 2.760])
    high = MOUTH + AXIS + np.sign(spread) * np.interp(np.abs(spread), stations, [0, 0.110, 0.220, 0.320, 0.400, 0.446, 0.425, 0.315])
    caudal = [((2.56 + 0.04 * (1 - abs(t)), MOUTH + AXIS + 0.128 * t), (d, y)) for t, d, y in zip(spread, far, high)]

    # The spine above the eye with the web behind it, drawn as if raised: p runs along the back, q upwards from it.
    spine = [((0.0, 0.0), (0.060, SPINE_LENGTH)), ((0.090, 0.0), (0.075, 0.170)), ((0.225, 0.0), (0.200, 0.018))]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 12):
        length = np.interp(t, [-1, -0.7, -0.3, 0.2, 0.6, 1], [0.165, 0.225, 0.265, 0.285, 0.275, 0.215])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-40, -2, 34]))
        base = np.array([0.0, 0.058 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))

    # There are no pelvic fins, only the end of the pelvic bone: a short rough stub, which spreads a flap of skin below the belly.
    flap = [((d, bot(d) + 0.02), (d + along, MOUTH + h)) for d, along, h in
            ((1.02, 0.02, -0.800), (1.14, 0.05, -0.858), (1.26, 0.09, -0.892), (1.36, 0.14, -0.897), (1.46, 0.095, -0.815), (1.61, 0.01, -0.712))]
    return {
        "dorsal_1": Fin(spine, [0, 1, 2], pad=0.014, embed=0.03),
        "dorsal_2": Fin(dorsal_rays(), DORSAL_COLUMNS, embed=0.06),
        "anal": Fin(anal_rays(), ANAL_COLUMNS, embed=0.06),
        "caudal": Fin(caudal, [0, 2, 7, 12, 14], embed=0.08),
        "pectoral": Fin(pectoral, [0, 4, 8, 11], embed=0.05),
        "pelvic": Fin(flap, [0, 3, 5], pad=0.012, embed=0.02),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right pectoral fin and of the spine: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.205, MOUTH - 0.105, z(0.985)])
PECTORAL_ALONG = unit([0.42, 0.08, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.10, 1, -0.20]), PECTORAL_ALONG))
SPINE = 0.905           # length at which the spine stands
SPINE_LENGTH = 0.400
RAISED, FOLDED = 0, 73  # degrees by which it leans back when it stands, as it is modelled, and when it lies on the back
SPINE_ORIGIN = np.array([0, float(top(SPINE)) - 0.012, z(SPINE)])
# The thread of the male, from the tip of the second soft ray backwards, as (d, h), and its width there.
THREAD = [(1.622, 0.930, 0.030), (1.668, 1.100, 0.030), (1.800, 1.212, 0.029), (2.070, 1.250, 0.027), (2.430, 1.160, 0.025), (2.820, 0.940, 0.020)]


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
    model.bone("root", None, (0, MOUTH, 0))
    body = model.bone("body", "root", (0, MOUTH, z(1.25)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, MOUTH - 0.01, z(0.125)))
    model.bone("dorsal_fin_1", "body", SPINE_ORIGIN)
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
    chin = Loft([jaw_ring(0.006, 0.96, tongue=0.002), jaw_ring(0.050), jaw_ring(MOUTH_CORNER + 0.012, 1.02) - (0, 0.003, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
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
    parts["dorsal_1"].add_to(model.mesh("dorsal_fin_1"), SPINE_ORIGIN, (0, 0, 1), (0, 1, 0), DENSITY, LAYOUT["dorsal_1"], "dorsal_1", outward=(-1, 0, 0))
    for side in ("right", "left"):
        parts["pectoral"].add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral", outward=(1, 0.2, 0),
                                 mirror=side == "left", mirrored=side == "left")
    add_spine(model.mesh("dorsal_fin_1"), parts["dorsal_1"])
    add_thread(model)

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal", "pelvic"), without=("jaw",), tolerance=0.015)
    # From afar the lower lip is pale too. The front of the lips is closed, and as large as their thickest
    # part, since the ring there is left out.
    lip = [chin.flat[a][b] + chin_corner + (0, 3 * (b == 1)) for a, b in ((0, 1), (1, 1), (1, 2), (0, 2))]
    head, rim = model.far["body"], set()
    for face in head.faces:
        if max(point[2] for point in face.points) < z(MOUTH_CORNER + 0.01) and max(point[1] for point in face.points) < MOUTH + 0.001:
            face.uvs = [tuple(uv) for uv in lip[:len(face.uvs)]]
        face.points = [(1.2 * px, MOUTH + 1.3 * (py - MOUTH), pz) if pz < z(0.04) else (px, py, pz) for px, py, pz in face.points]
        rim |= {point for point in face.points if point[2] < z(0.04) and point[0] >= 0}
    rim = sorted(rim, key=lambda point: -point[1])
    for a, b in zip(rim, rim[1:]):
        head.add([a, np.multiply(a, (-1, 1, 1)), np.multiply(b, (-1, 1, 1)), b], lip, outward=(0, 0, -1), island="skin", mirrored=True)
    return model, parts


def add_spine(mesh, fin):
    """Gives the spine a body: a slender pyramid with three sides around the front edge of its flat sheet, whose texels it shows."""
    front, tip, half = np.array([-0.022, -0.03]), np.array([0.060, SPINE_LENGTH + 0.004]), 0.026
    corners = [(0.0, front), (half, front + (0.056, 0)), (-half, front + (0.056, 0))]
    space = [SPINE_ORIGIN + (x, q, p) for x, (p, q) in corners]
    top_end = SPINE_ORIGIN + (0, tip[1], tip[0])
    texel = [fin.pixel(pq, DENSITY, LAYOUT["dorsal_1"]) for pq in ((-0.004, 0.0), (0.024, 0.0), (0.024, 0.0), (0.058, SPINE_LENGTH - 0.02))]
    middle = np.mean([*space, top_end], axis=0)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        mesh.add([space[a], space[b], top_end], [texel[a], texel[b] if a != 1 else texel[0], texel[3]], inside=middle, island="dorsal_1", mirrored=True)


def add_thread(model):
    """The front of the male's soft dorsal fin: as the female's, with the thread on its second ray."""
    mesh = model.male["dorsal_fin_2"] = Mesh()
    mesh.faces += model.mesh("dorsal_fin_2").faces
    line = np.array(curve([point[:2] for point in THREAD], 1))
    width = np.array([point[2] for point in THREAD]) / 2
    along = np.gradient(line, axis=0)
    across = np.stack([-along[:, 1], along[:, 0]], axis=1) / np.linalg.norm(along, axis=1, keepdims=True) * width[:, None]
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))]) * 56    # half the usual density: it is all one colour
    x, y = LAYOUT["thread"]
    for i in range(len(line) - 1):
        points = [(0, MOUTH + h, z(d)) for d, h in (line[i] + across[i], line[i + 1] + across[i + 1], line[i + 1] - across[i + 1], line[i] - across[i])]
        mesh.add(points, [(x + way[i], y), (x + way[i + 1], y), (x + way[i + 1], y + 3), (x + way[i], y + 3)], outward=(-1, 0, 0), island="thread",
                 attrs=[(way[i], 0), (way[i + 1], 0), (way[i + 1], 1), (way[i], 1)])


def flank_width(loft, d, y):
    """Half width of the skin at a place on the flank, as its flat faces really run."""
    at = d - LENGTH / 2
    for before, after in zip(loft.rings[CORNER_RING:], loft.rings[CORNER_RING + 1:]):
        if before[0, 2] <= at <= after[0, 2]:
            ring = before + (at - before[0, 2]) / (after[0, 2] - before[0, 2]) * (after - before)
            return float(np.interp(-y, -ring[:, 1], ring[:, 0]))
    raise ValueError("no skin there")


def add_eyes(body, loft):
    """Eyes: a domed turret with eight sides, high on the flank. Returns a flat square that stands for the right one from afar."""
    def skin(a, b):
        d, y = EYE["d"] + a, MOUTH + EYE["h"] + b
        return np.array([flank_width(loft, d, y), y, z(d)])
    reach = 0.8 * EYE["radius"]
    normal = unit(np.cross(skin(0, reach) - skin(0, -reach), skin(reach, 0) - skin(-reach, 0)))
    normal = normal if normal[0] > 0 else -normal
    spot = np.mean([skin(a, b) for a, b in ((reach, 0), (-reach, 0), (0, reach), (0, -reach))], axis=0)
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        """At `height` above the plane of the eye; without one, on the skin itself."""
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            if height is None:
                place = skin(a, b) - 0.006 * normal
            else:
                place = spot + (height - (normal[1] * b + normal[2] * a) / normal[0], b, a)
            points.append((place, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(1.0, None), circle(0.78, 0.032)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            middle = spot - 0.05 * normal
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], inside=middle * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(0.98, 0.024)[::2]]


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game gives a flank at most two thirds of its light, so the colours here are brighter than on a photograph.

# Per sex: colour and strength of the dark streaks, and how yellow the fins are.
SEXES = {"female": dict(streak=(112, 86, 70), strength=0.84, fin=(246, 230, 144), rays=(190, 162, 92)),
         "male": dict(streak=(86, 62, 54), strength=0.94, fin=(255, 226, 96), rays=(204, 164, 56))}

# The streaks of the flank as spindles: middle (d, h), half length, half height, and slope in degrees, rising forwards.
# They run in loose rows from the gill opening to the stalk of the tail.
STREAKS = [
    (1.02, 0.555, 0.055, 0.040, 40), (1.10, 0.455, 0.150, 0.036, 10), (1.24, 0.590, 0.090, 0.036, 8), (1.42, 0.610, 0.085, 0.040, -4), (1.585, 0.600, 0.070, 0.040, -20),
    (1.36, 0.505, 0.105, 0.030, 0), (1.555, 0.505, 0.100, 0.046, -8), (1.74, 0.480, 0.072, 0.044, -22), (1.90, 0.390, 0.070, 0.034, -34),
    (1.09, 0.335, 0.095, 0.028, 0), (1.32, 0.400, 0.085, 0.032, -2), (1.64, 0.372, 0.140, 0.052, -8), (1.42, 0.292, 0.150, 0.046, -2), (1.12, 0.232, 0.130, 0.042, 2),
    (1.64, 0.205, 0.130, 0.050, -14), (1.94, 0.232, 0.145, 0.046, -15), (1.08, 0.110, 0.095, 0.036, 6), (1.35, 0.150, 0.120, 0.028, -4), (1.845, 0.120, 0.085, 0.026, -16),
    (1.20, 0.012, 0.070, 0.034, 0), (1.40, 0.005, 0.135, 0.040, 0), (1.625, 0.045, 0.085, 0.032, -2), (1.82, 0.030, 0.105, 0.068, 0), (2.10, 0.015, 0.130, 0.042, -4),
    (2.13, 0.170, 0.055, 0.028, -14), (1.38, -0.140, 0.115, 0.045, 2), (1.75, -0.120, 0.160, 0.060, -8), (2.045, -0.135, 0.105, 0.046, 2), (1.18, -0.215, 0.050, 0.036, 0),
    (1.58, -0.245, 0.135, 0.040, 4), (1.93, -0.280, 0.120, 0.040, 16), (2.21, -0.120, 0.050, 0.034, 6), (1.76, -0.385, 0.105, 0.034, 12), (1.40, -0.335, 0.100, 0.026, 6)]
# Two dusky bands sweep down from the eye before the gill opening, and small dots lie on the cheek.
CHEEK_BANDS = [([(0.800, 0.250), (0.745, 0.140), (0.725, 0.010), (0.745, -0.130)], 0.020), ([(0.700, 0.260), (0.640, 0.150), (0.612, 0.010), (0.622, -0.110)], 0.014)]
SLIT = [(0.985, 0.165), (0.935, 0.085), (0.895, -0.020), (0.905, -0.110)]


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


def rays_of(m, colour, ray_colour, thickness, strength=1.0, branch=0.55):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def scalloped(m, depth=0.02):
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * np.clip(m.across, 0, 1)))


TAIL_ROOT = (232, 208, 164)
LIP_ROOT, LIP_TIP = (246, 230, 188), (230, 184, 160)


def lip_colour(d, h):
    """From the beige of the head to dull flesh at the tip, for both lips."""
    return mix(np.broadcast_to(np.array(LIP_ROOT, float), (*d.shape, 3)), LIP_TIP, step(0.125, 0.015, d)) * (1 - 0.12 * step(0.04, 0.11, h))[..., None]


def flesh_of_tail(d, h):
    """How much of the fleshy root of the tail fin covers a place: its hind edge is round and fades out over skin and fin alike."""
    return step(2.76, 2.55, d + 5.0 * (h - AXIS) ** 2)


def paint_skin(attrs, sex):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - MOUTH
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grain = paintkit.cell_random(xs // 2, ys // 2, 3)
    patches = np.round(noise(d * 7, t * 10, 1) * 4) / 4

    # Ground: olive brown on the back, sandy olive on the flank, a yellowish belly.
    colour = ramp(t, [0.0, 0.10, 0.28, 0.50, 0.70, 0.88, 1.0],
                  [(158, 134, 96), (180, 156, 112), (218, 196, 146), (246, 230, 178), (255, 246, 186), (255, 246, 180), (240, 226, 158)])
    snout = step(1.00, 0.35, d)
    colour = mix(colour, ramp(t, [0.0, 0.25, 0.55, 1.0], [(158, 134, 92), (204, 178, 124), (242, 220, 158), (250, 236, 168)]), 0.8 * snout)
    # Paler clouds among the streaks, a rosy grey tint towards the back.
    clouds = step(0.55, 0.80, noise(d * 5.5 + 3, h * 9, 11)) * step(0.95, 1.15, d)
    colour = mix(colour, (255, 248, 222), 0.50 * clouds)
    colour = mix(colour, (214, 188, 164), 0.35 * step(0.15, 0.55, h) * step(1.0, 1.3, d))
    colour *= (1 + 0.070 * (patches - 0.5) + 0.045 * (grain - 0.5))[..., None]

    colour = paint_streaks(colour, d, h, SEXES[sex])

    # Dark feet of the soft fins, and the saddle on the stalk of the tail; the root of the tail fin behind it is pale.
    foot = np.minimum(OUTLINE("top", d) - h, 9)
    colour = mix(colour, (92, 70, 56), 0.62 * step(0.060, 0.020, foot) * step(1.52, 1.62, d) * step(2.36, 2.26, d))
    colour = mix(colour, (120, 98, 66), 0.50 * step(0.045, 0.012, h - OUTLINE("bot", d)) * step(1.66, 1.74, d) * step(2.36, 2.26, d))
    colour = mix(colour, TAIL_ROOT, step(2.34, 2.52, d))
    fin = fins()["caudal"].rays
    beyond = d > 2.50
    tail = paint_caudal(paintkit.FinMap(np.where(beyond, d, 0.0), np.where(beyond, y, 0.0), fin), None, SEXES[sex])[0]
    colour = np.where(beyond[..., None], mix(tail, TAIL_ROOT, flesh_of_tail(d, h)), colour)
    colour = colour * (1 - 0.20 * step(2.47, 2.63, d))[..., None]     # its end catches more light than the flat fin it runs into
    saddle = step(0.100, 0.015, np.abs(d - 2.405 - 0.12 * np.abs(h - AXIS))) * step(-0.10, -0.02, h)
    colour = mix(colour, SEXES[sex]["streak"], 0.62 * saddle)
    return np.where((ring <= 7)[..., None], paint_head(colour, d, h, ring, t, SEXES[sex]), colour)


def paint_streaks(colour, d, h, sex):
    """Irregular dark streaks: broken spindles with a frayed edge, each around a darker core."""
    frayed = 0.75 * (noise(d * 24, h * 46, 5) - 0.5) + 0.85 * (noise(d * 10, h * 30, 6) - 0.5)
    inside = np.full(d.shape, 9.0)
    for middle, height, length, thick, slope in STREAKS:
        c, s = np.cos(np.radians(slope)), -np.sin(np.radians(slope))
        along, across = (d - middle) * c - (height - h) * s, (h - height) * c - (d - middle) * s
        inside = np.minimum(inside, np.hypot(along / (1.12 * length), across / (0.86 * thick)))
    thin = step(0.56, 0.68, noise(d * 5.0, h * 23 + 1.5 * d, 9))     # thin lines that tie the streaks into rows
    thin = thin * step(1.00, 1.15, d) * step(2.35, 2.15, d) * step(-0.62, -0.35, h)
    colour = mix(colour, sex["streak"], 0.30 * thin)
    colour = mix(colour, sex["streak"], 0.40 * step(1.45, 1.05, inside + frayed))
    return mix(colour, sex["streak"], sex["strength"] * step(1.06, 0.88, inside + frayed))


def paint_head(colour, d, h, ring, t, sex):
    """Relief of the cheek, gill opening, dusky bands and the lips with the pale skin behind them."""
    cheek = step(0.34, 0.05, np.hypot(d - 0.55, (h + 0.10) * 1.0))
    colour = mix(colour, (255, 240, 184), 0.36 * cheek)
    colour = mix(colour, (140, 116, 80), 0.30 * step(0.16, 0.02, np.abs(h - np.interp(d, [0.2, 0.8], [0.13, 0.33]))) * step(0.70, 0.45, d) * step(0.18, 0.30, d))     # the hollow before the eye
    colour = mix(colour, (124, 102, 72), 0.40 * step(1.40, 1.05, np.hypot((d - EYE["d"]), (h - EYE["h"])) / EYE["radius"]))       # the eye lies in a shallow socket
    for line, half in CHEEK_BANDS:
        colour = mix(colour, sex["streak"], 0.40 * stroke(d, h, line, [0.5 * half, half, half, 0.3 * half], 0.012))
    mottles = step(0.55, 0.85, noise(d * 13, h * 15, 14)) * step(0.35, 0.55, d) * step(1.0, 0.85, d)
    colour = mix(colour, sex["streak"], 0.17 * mottles)

    # The gill opening is a short oblique slit just above the base of the pectoral fin, with a raised pale edge before it.
    colour = mix(colour, (236, 222, 172), 0.55 * stroke(d + 0.034, h, SLIT, [0.006, 0.014, 0.014, 0.006], 0.008))
    colour = mix(colour, (62, 44, 38), 0.92 * stroke(d, h, SLIT, [0.006, 0.016, 0.018, 0.007], 0.006))

    # Pale skin behind the lips, wider below. The snout runs on into the lips, which turn to a dull flesh tone only at the tip.
    band = d - np.interp(h, [-0.25, 0.0, 0.12, 0.17], [0.330, 0.230, 0.205, 0.190])
    colour = mix(colour, LIP_ROOT, 0.75 * step(0.090, -0.070, band))
    colour = mix(colour, lip_colour(d, h), step(0.160, 0.110, d))
    # Teeth like a beak, two pairs of plates, show between the lips.
    teeth = (h < 0.026) & (h > -0.02) & (d < 0.055)
    colour = np.where(teeth[..., None], (255, 250, 230), colour)
    return mix(colour, (120, 66, 58), 0.80 * step(0.105, 0.085, d) * (d >= 0.055) * (h < 0.010) * (h > -0.01))


def paint_jaw(attrs, sex):
    d, h = attrs[..., 2] + LENGTH / 2, attrs[..., 1] - MOUTH
    colour = lip_colour(d, h)
    teeth = (h > -0.024) & (d < 0.052)
    colour = np.where(teeth[..., None], (250, 240, 214), colour)
    return np.where(((h > -0.010) & ((d >= 0.052) | teeth))[..., None], (150, 92, 80), colour)


def paint_eye(attrs, sex):
    """A turret of skin in olive brown with an amber iris around a round, blue black pupil."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-1.0, 0.0, 1.0], [(226, 200, 146), (186, 160, 112), (128, 104, 74)])
    colour = np.where((radius < 0.70)[..., None], (92, 68, 44), colour)
    colour = np.where((radius < 0.64)[..., None], ramp(b, [-0.6, 0.0, 0.6], [(238, 190, 92), (222, 160, 62), (184, 124, 48)]), colour)
    colour = np.where((radius < 0.40)[..., None], (18, 22, 30), colour)
    return np.where((np.maximum(np.abs(a + 0.16), np.abs(b - 0.18)) < 0.085)[..., None], (206, 226, 232), colour)


def paint_soft(m, sex, ground, spine_dark):
    """Soft dorsal and anal fin: a clear membrane with a yellowish tint, between strong unbranched rays, dark at the foot."""
    colour = mix(ramp(m.along, [0.0, 0.15, 0.6, 1.0], [spine_dark, ground, ground, ground]), sex["fin"], 0.35 + 0.45 * step(0.5, 1.0, m.along))
    return rays_of(m, colour, sex["rays"], 0.0052, 0.62, branch=2), scalloped(m, 0.03)


def paint_dorsal(m, a, sex):
    return paint_soft(m, sex, (250, 242, 196), (150, 122, 84))


def paint_anal(m, a, sex):
    return paint_soft(m, sex, (252, 238, 190), (176, 148, 102))


def paint_caudal(m, a, sex):
    """Yellowish, with two dusky cross bands that break up between the rays, and dusky rays."""
    colour = ramp(m.along, [0.0, 0.18, 0.45, 1.0], [(255, 228, 182), (252, 228, 178), (250, 238, 186), (246, 230, 164)])
    colour = mix(colour, sex["fin"], (0.35 + 0.35 * (paintkit.cell_random(m.cell, 1, 22) > 0.5)) * step(0.15, 0.5, m.along))
    ragged = 0.07 * (paintkit.cell_random(m.cell, 0, 21) - 0.5)
    bands = step(0.10, 0.05, np.abs(m.along - 0.33 - ragged)) + step(0.13, 0.07, np.abs(m.along - 0.78 + ragged))
    colour = mix(colour, (150, 122, 80), 0.55 * np.clip(bands, 0, 1))
    colour = mix(colour, sex["fin"], 0.6 * step(0.94, 0.97, m.along))
    colour = mix(colour, rays_of(m, colour, (160, 130, 80), 0.0056, 0.66, branch=0.5), step(0.02, 0.30, m.along))
    if a is not None:
        colour = mix(colour, TAIL_ROOT, flesh_of_tail(a[..., 0], a[..., 1] - MOUTH))
    return colour, scalloped(m, 0.02)


def paint_pectoral(m, a, sex):
    colour = mix(ramp(m.along, [0.0, 0.20, 1.0], [(232, 208, 154), (250, 238, 188), (255, 246, 200)]), sex["fin"], 0.35)
    return rays_of(m, colour, sex["rays"], 0.0050, 0.55, branch=2), scalloped(m, 0.04)


def paint_spine(m, a, sex):
    """One strong spine, sandy with darker rings and small barbs along its hind edge; behind its foot a little web."""
    p, q = a[..., 0], a[..., 1]
    distance, way = paintkit.segment_distance(p, q, (0.010, -0.03), (0.060, SPINE_LENGTH))
    colour = np.where((np.sin(way * 21) > 0.35)[..., None], (150, 126, 88), (222, 206, 164))
    behind = p > 0.010 + 0.050 * (q + 0.03) / (SPINE_LENGTH + 0.03)
    barbs = 0.010 * (np.floor(q * DENSITY) % 6 < 2) * behind * (q > 0.05)
    spine = distance < np.interp(way, [0, 1], [0.024, 0.009]) + barbs
    web = m.inside & (m.along <= 1 - 0.10 * np.sin(np.pi * np.clip(m.across, 0, 1))) & (q < 0.175 - 0.8 * np.clip(p - 0.03, 0, 0.2))
    return np.where(spine[..., None], colour, ramp(q, [0.0, 0.16], [(156, 132, 92), (206, 190, 140)])), spine | web


def paint_flap(m, a, sex):
    """The flap of the belly is rough skin like the rest, darker, and ends in the stub of the pelvic bone."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(214, 200, 140), (196, 176, 120), (172, 148, 102)])
    colour *= (1 + 0.10 * (paintkit.cell_random(xs // 2, ys // 2, 4) - 0.5))[..., None]
    stub = np.hypot(a[..., 0] - 1.485, a[..., 1] - MOUTH + 0.880)
    colour = mix(colour, (232, 216, 170), 0.9 * step(0.040, 0.025, stub))
    return colour, m.inside & (m.along <= 1)


def paint(model, parts, sex):
    faces = [*model.faces(), *model.male["dorsal_fin_2"].faces]
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for island, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, island, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, sex)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (150, 88, 80), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The flesh of the stalk ends in a round edge, cut out of its straight one; below it the fin shows the same colour.
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    at, height = attrs[..., 2] + LENGTH / 2, attrs[..., 1] - MOUTH - AXIS
    beyond = mask & (at > 2.50) & (at + 5.0 * height ** 2 > 2.635)
    alpha &= ~(beyond | (paintkit.grow(beyond, 4) & ~mask))
    painters = {"dorsal_1": paint_spine, "dorsal_2": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_flap}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), attrs, SEXES[sex])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    mask, _ = paintkit.bake(faces, "thread", WIDTH, HEIGHT)
    mask = paintkit.grow(mask, 1)
    colour[mask], alpha[mask] = SEXES["male"]["fin"], True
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
    """The engine of a filefish: soft dorsal and anal fin swing to the same side together, each turning
    about its own foot, and the hind halves follow the front ones, so that the wave runs backwards."""
    parts = fins()
    for bone, part, split, sign in (("dorsal_fin_2", "dorsal_2", DORSAL_SPLIT, 1), ("anal_fin", "anal", ANAL_SPLIT, -1)):
        for name, columns, delay, share in ((bone, (0, split), 0, 0.95), (f"{bone}_rear", (split, -1), lag, 1.0)):
            start, end = base_line(parts[part], columns)
            clip.rotate(name, lambda phase, a=end - start, l=delay, s=sign * share * amplitude: hinge(a, s * animkit.sine(phase, cycles, l)))


def animations():
    clips = {}
    lying = (RAISED - FOLDED, 0, 0)

    # Hovering with the spine up: the two fins ripple slowly, the pectorals flutter, the fish breathes and rocks a little.
    idle = animkit.Clip(3.0, 72)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 0.5, 40), ("tail", 1.6, 90), ("caudal_fin", 3.0, 140)])
    wave_fins(idle, 3, 14, 24)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-8 + 14 * animkit.sine(phase, 6, l)), s * 10 * animkit.sine(phase, 6, l + 80)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (-5 + 5 * animkit.sine(phase, 1, 60), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: the same ripple, faster and wider. The body stays nearly stiff, the tail only steers, the spine is laid down.
    swim = animkit.Clip(2.0, 80)
    animkit.yaw_wave(swim, [("body", 0.5, 0), ("rear", -0.6, 30), ("tail", 1.8, 90), ("caudal_fin", 3.8, 140)])
    wave_fins(swim, 4, 20, 24)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (2 + 11 * animkit.sine(phase, 4, l)), s * 7 * animkit.sine(phase, 4, l + 80)))
    swim.hold("dorsal_fin_1", "rotation", lying)
    clips["swim"] = swim

    # Fleeing: now the tail does the work, and all other fins are held close.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 9.0, 50), ("tail", 17.0, 105), ("caudal_fin", 20.0, 165)])
    dart.hold("dorsal_fin_1", "rotation", lying)
    parts = fins()
    for bone, part, split, sign in (("dorsal_fin_2", "dorsal_2", DORSAL_SPLIT, 1), ("anal_fin", "anal", ANAL_SPLIT, -1)):
        # Both halves lean back into the body as one piece: the hind one follows the turn about the foot of the front one.
        start, end = base_line(parts[part], (0, split))
        angle, (_, up, back) = np.radians(9 * sign), end - start
        follow = (0, np.cos(angle) * up - np.sin(angle) * back - up, np.sin(angle) * up + np.cos(angle) * back - back)
        for name, shift in ((bone, (0, 0, 0)), (f"{bone}_rear", follow)):
            dart.hold(name, "rotation", (-9 * sign, 0, 0)).hold(name, "position", tuple(np.add(shift, (0, -0.045 * sign, 0))))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 15, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side with the spine up. Two bursts in which head and tail curl
    # up off the ground and slap back, then a pause with a twitch; gasping all the while.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.24 - MOUTH + 0.18 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -13), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("dorsal_fin_1", "rotation", (-3, 0, 0))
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    own = len(fish.male["dorsal_fin_2"].faces) - len(fish.mesh("dorsal_fin_2").faces)
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar, {own} more on a male")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, form)))
    check_layout(fish)
