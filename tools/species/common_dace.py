"""Common dace (Leuciscus leuciscus): model, texture and animations.

    python tools/species/common_dace.py            writes the three asset files
    python tools/species/common_dace.py --layout   writes a texture that shows the layout instead

An adult of 20 cm total length at real size: 16 units to the block, so 3.2 units from the snout to the
tips of the tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in percent
of the total length, as measured from a photograph of a living fish exactly from the side and checked
against fish lying on a ruler; the belly is at y = 0.2. The gill cover ends at 21 %, the body is 21 %
deep, the dorsal fin begins right above the pelvic fins, at 43 %, the scales end at 84 % and the tail is
forked to 90 %. The hollow edges of dorsal and anal fin tell it from the chub.

It swims in large shoals, so it gets few faces. They are spent on the round body and the outline of the
fins; scales, gill cover and lateral line are painted. The lateral line has 52 scales, of 47 to 54 in life.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "common_dace"
WIDTH, HEIGHT = 512, 256
LENGTH = 3.2
U = LENGTH / 100            # one percent of the length
DENSITY = 4.6 / U           # texels per unit: a texel is less than half a millimetre of fish
EYE_DENSITY = 7.6 / U
SNOUT = 0.552


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.5, -1.5, 1.70),
    (2.4, 3.2, -3.5, 2.75),
    (5.2, 4.6, -5.1, 3.60),
    (9.0, 5.9, -6.6, 4.35),
    (14.5, 7.7, -8.1, 5.05),
    (20.0, 9.0, -9.2, 5.50),
    (25.0, 9.8, -9.9, 5.80),
    (31.0, 10.3, -10.5, 6.00),
    (37.0, 10.5, -10.8, 6.00),
    (43.0, 10.3, -10.9, 5.75),
    (50.0, 9.2, -10.4, 5.20),
    (57.0, 7.7, -9.5, 4.40),
    (64.0, 6.3, -7.6, 3.50),
    (71.0, 5.2, -5.5, 2.60),
    (77.0, 4.4, -4.4, 1.90),
    (82.0, 4.2, -4.2, 1.40),
    (85.0, 4.4, -4.4, 1.15),
])
MOUTH_CORNER = 5.2
JOINTS = (43.0, 70.5, 81.5)       # body | rear | tail | caudal fin; the dorsal fin stands on the rear, so its joint lies before it
AXIS = 0.0                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The body is a slightly flattened tube:
# seven facets a side, each looking a clearly different way. The widest point lies low, so that the
# silver of the flank leans back and catches light from above instead of turning grey.
BODY_SHAPE = [(0.32, 0.030), (0.62, 0.118), (0.815, 0.265), (1.00, 0.625), (0.93, 0.815), (0.58, 0.950)]
REAR_SHAPE = [(0.34, 0.036), (0.64, 0.130), (0.830, 0.280), (1.00, 0.610), (0.90, 0.800), (0.54, 0.940)]
TAIL_SHAPE = [(0.46, 0.050), (0.78, 0.170), (0.95, 0.330), (1.00, 0.57), (0.92, 0.760), (0.58, 0.915)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.005, 0.015, 0.020, 0.013, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: a small mouth just below the tip of the snout, slanting down."""
    return -0.5 - d * 2.7 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.88 * w, y(b + 0.42 * (m - b)), z(d)), (0.52 * w, y(b + 0.10 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [0.026, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.001, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.98, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.020), (0.77, 0.075), (0.96, 0.200), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([14.5, 14.5, 14.5, 14.5, 14.5, 14.0, 12.0, 10.4], [(0.37, 0.022), (0.71, 0.082), (0.93, 0.195), (1.0, 0.70), (0.87, 0.85), (0.50, 0.96)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    at = 9.2
    eye = section([at, at, at, at, at, 9.0, 8.2, 7.4], [(0.40, 0.02), (0.75, 0.08), (0.96, 0.2), (1.0, 0.7), (0.88, 0.84), (0.50, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (14.5 - MOUTH_CORNER)
    gill = section([18.4, 18.4, 18.7, 19.8, 21.2, 20.8, 18.4, 15.0], [(0.34, 0.028), (0.67, 0.108), (0.89, 0.255), (1.0, 0.62), (0.94, 0.81), (0.58, 0.95)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.97
    fork[:, 2] += np.array([2.2, 2.6, 3.2, 3.8, 3.8, 3.2, 2.6, 2.2]) * U
    return [
        snout(0.0, [(0.50, 0.10), (0.84, 0.32), (0.99, 0.66)]),
        snout(2.4, [(0.46, 0.05), (0.80, 0.20), (0.97, 0.48)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([29.0, 29.0, 29.0, 29.0, 29.0, 29.0, 28.0, 26.0], BODY_SHAPE),
        section(36.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(56.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 9, 11, 12
EYE = dict(d=9.1, h=-0.40, radius=2.35 * U)
EYE_RIM = 1.06   # the eye itself ends here
SOCKET = 1.24    # and the raised rim of the socket here
EYE_SIZE = 2 * int(np.ceil(EYE["radius"] * SOCKET * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (406, 2), "dorsal": (2, 134), "anal": (102, 134), "pectoral": (194, 134), "pelvic": (284, 134),
          "eye": (374, 134), "jaw": (424, 126), "mouth": (460, 134), "gills": (470, 134)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 43.5, 56.5
ANAL_START, ANAL_END = 58.5, 70.0


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


# Free edges of dorsal and anal fin, from the tip of the longest ray to that of the last: both are hollow.
DORSAL_EDGE = [(56.6, 20.4), (57.1, 17.4), (57.3, 15.0), (57.7, 13.1), (58.4, 11.7), (59.2, 10.7), (60.1, 9.9), (61.3, 9.3)]
ANAL_EDGE = [(67.6, -17.4), (68.0, -14.8), (68.4, -12.6), (69.1, -10.9), (70.1, -9.6), (71.3, -8.7), (72.7, -8.0), (74.2, -7.5)]


def edge(points, count):
    """Tips of all rays: two short ones that lean on the longest in front, then `count` along the free edge."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    along = np.linspace(0, way[-1], count)
    tips = [(np.interp(w, way, points[:, 0]), np.interp(w, way, points[:, 1])) for w in along]
    first = (DORSAL_START, top(DORSAL_START)) if points[0, 1] > 0 else (ANAL_START, bot(ANAL_START))
    return [tuple(f + share * (t - f) for f, t in zip(first, tips[0])) for share in (0.42, 0.78)] + tips


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # The front rays are more than twice as long as the last, and the free edge between their tips is hollow.
    bases = np.concatenate([[DORSAL_START, 44.7], np.linspace(45.8, DORSAL_END, 9)])
    dorsal = between(bases, edge(DORSAL_EDGE, 9))
    bases = np.concatenate([[ANAL_START, 59.6], np.linspace(60.6, ANAL_END, 9)])
    anal = between(bases, edge(ANAL_EDGE, 9), down=True)

    # Tail fin: deeply forked, both lobes pointed, the lower one a little longer.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.94, 1.0]
    far = np.interp(np.abs(spread), share, [89.8, 90.6, 93.0, 95.7, 97.8, 99.3, 100.0, 99.6])
    wide = np.interp(np.abs(spread), share, [0, 0.9, 2.7, 5.1, 7.5, 9.4, 10.6, 11.2])
    caudal = [(((82.3 + 0.8 * (1 - abs(t))) * U, y(AXIS + 4.0 * t)), (d * U, y(AXIS + np.sign(t) * w * (1.06 if t < 0 else 1.0)))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 12):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [5.0, 7.2, 9.8, 12.2, 14.4, 15.4, 14.6]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-25, -9, 3]))
        base = np.array([0.3 * t, 1.2 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(9.0, 3.0), (12.4, 3.1), (12.2, 1.9), (11.4, 0.7), (10.4, -0.4), (9.2, -1.4), (7.9, -2.2), (6.6, -2.8), (5.4, -3.2)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.3, -1.3, 9), pelvic_tips)]
    more = dict(pad=0.016, embed=0.04)
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 10], **more),
        "anal": Fin(anal, [0, 2, 5, 10], **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], pad=0.016, embed=0.09),
        "pectoral": Fin(pectoral, [0, 4, 11], **more),
        "pelvic": Fin(pelvic, [0, 2, 8], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.75 * U, y(-6.2), z(21.8)])
PECTORAL_ALONG = unit([0.36, -0.20, 0.91])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.3 * U, y(-10.3), z(41.2)])
PELVIC_ALONG = unit([0.28, -0.44, 0.85])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(0)), 0))
    body = model.bone("body", "root", (0, float(y(0)), float(z(36))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(-3.3)), float(z(5.6))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(DORSAL_START))), float(z(DORSAL_START))))
    model.bone("anal_fin", "rear", (0, float(y(bot(ANAL_START))), float(z(ANAL_START))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    for flat, ring in zip(loft.flat[:CORNER_RING], loft.rings):
        flat[:, 1] += (ring[WIDEST, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, v = LAYOUT[name]
        return [(x + 1.5, v + 1.5), (x + PATCH - 1.5, v + 1.5), (x + PATCH - 1.5, v + PATCH - 1.5), (x + 1.5, v + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(points):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / U
        return 0.0, float(y((top(d) + bot(d)) / 2)), float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            # a little inside the lips and the lower jaw, or its corners would show through the skin
            mesh.add([p * (0.90, 1, 1) + (0, 0.002 if j == WIDEST else 0.004, 0) for p, j in zip(points, (k, k, k + 1, k + 1))], patch("mouth"), inside=(0, y(8), z(2)), island="mouth")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    # It is short and narrows only as much as the joint can turn, so that it catches the light as the skin does.
    for index, mesh, reach, turn in ((FIRST_REAR, rear, 0.065, 0.21), (FIRST_TAIL, tail, 0.045, 0.31), (FIRST_CAUDAL, caudal, 0.035, 0.34)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (1 - reach * turn / ring[:, 0].max(), 0.97, 1) + centre - (0, 0, reach)
        flats = [loft.unroll(inner), loft.flat[index]]
        for a, b in zip(range(POINTS), range(1, POINTS)):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.016):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below], d)
    chin = Loft([jaw_ring(0.7, 0.96, tongue=0.002), jaw_ring(5.6, 1.015) - (0, 0.003, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-3.0), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.012)
    close_far(model)
    return model, parts


def close_far(model):
    """The far skin is a tube: closes it at the snout and, for the view from behind, at the ends of the tail's scales."""
    head = model.far["body"]
    front = z(MOUTH_CORNER) - 0.03
    for face in list(head.faces):
        if face.island != "skin" or max(p[0] for p in face.points) <= 0:
            continue
        rim = [(p, uv) for p, uv in zip(face.points, face.uvs) if p[2] < front]
        if len(rim) == 2 and min(p[2] for p in face.points) < front < max(p[2] for p in face.points):
            (a, uv_a), (b, uv_b) = rim
            head.add([a, b, (-b[0], *b[1:]), (-a[0], *a[1:])], [(u + 1, v) for u, v in (uv_a, uv_b, uv_b, uv_a)],
                     outward=(0, 0, -1), island="skin", mirrored=True)
    wall = [face for face in model.mesh("caudal_fin").faces
            if face.island == "skin" and np.ptp([p[2] for p in face.points]) < 1e-6 and min(p[0] for p in face.points) < 0 < max(p[0] for p in face.points)]
    model.far["caudal_fin"].faces += wall


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 3), (CHEEK_RING, 3), (CHEEK_RING, 4), (CORNER_RING, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, y(EYE["h"]), z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(SOCKET, -0.006), circle(0.78, 0.024)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.016)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The silver is painted almost white: a flank that faces east or west shows little more than half of it.
# From the back to the belly: the scales themselves, and the net of their edges.
PLATE = ([0.00, 0.08, 0.15, 0.22, 0.30, 0.42, 0.58, 0.78, 1.00],
         [(74, 83, 74), (86, 97, 86), (116, 129, 114), (174, 187, 172), (226, 234, 224), (243, 248, 245), (248, 252, 254), (252, 254, 255), (255, 255, 253)])
NET = ([0.00, 0.08, 0.15, 0.22, 0.30, 0.42, 0.58, 0.78, 1.00],
       [(46, 54, 47), (50, 58, 50), (58, 67, 58), (74, 84, 74), (104, 114, 102), (140, 150, 142), (176, 185, 184), (212, 218, 218), (242, 244, 241)])
# On the head by the corners of the rings instead of by girth: the dark crown ends above the eye.
HEAD = ([0.0, 1.0, 2.0, 2.6, 3.0, 3.35, 4.0, 5.2, 7.0],
        [(70, 77, 66), (76, 84, 70), (90, 98, 82), (120, 127, 106), (186, 193, 174), (234, 239, 230), (246, 250, 250), (252, 254, 253), (255, 255, 252)])
LATERAL_LINE = ([20.0, 23.0, 27.0, 33.0, 40.0, 48.0, 57.0, 66.0, 75.0, 84.0],
                [1.6, -0.4, -2.4, -4.0, -4.6, -4.2, -3.0, -1.6, -0.5, 0.0])
FIRST_SCALE = 19.0                              # where the columns of scales are counted from
COLUMNS = ((40, 6), (14, 5))                    # scales along it and their length in texels, shorter towards the tail
ROW = ([18, 40, 57, 72, 84], [1.95, 2.05, 1.80, 1.30, 1.15])   # distance of the rows of scales


def rows(d, ring, t):
    """Number of the scale row at a place, 0 on the lateral line and negative above it: the rows run
    parallel to that line and end one by one on back and belly, as they do on the fish."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = y(np.interp((points[:, 2] + LENGTH / 2) / U, *LATERAL_LINE))
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / U)
    index = np.arange(len(girth))
    return (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth) / np.interp(d, *ROW)


def scales(xs, row):
    """The scale each texel belongs to: `rim`, the texels to its rear edge, `u` 0..1 from where it comes
    out from under its neighbours to that edge, `v` its distance from the middle of the row, and the
    numbers of row and column. Scales are rounded behind and each covers the one after it. Their
    columns are whole texels long, which keeps the net regular."""
    edges = np.concatenate([[0], np.cumsum(np.concatenate([[size] * count for count, size in COLUMNS]))])
    x = xs - np.floor(LAYOUT["skin"][0] + FIRST_SCALE * U * DENSITY)
    place = np.interp(x, edges, np.arange(len(edges)))
    place = np.where(x < 0, x / COLUMNS[0][1], np.where(x > edges[-1], len(edges) - 1 + (x - edges[-1]) / COLUMNS[-1][1], place))
    size = np.where(place < COLUMNS[0][0], COLUMNS[0][1], COLUMNS[1][1])
    best = None
    for offset in (0, 1):
        j = np.floor(row) + offset
        v = row - j
        shift = 0.5 * (j % 2)
        reach = 1 - 0.62 * np.abs(v / 0.8) ** 1.7
        i = np.ceil(place - shift - reach + 1e-6)
        found = np.stack([i + shift, (i + shift + reach - place) * size, np.abs(v), j, i])
        best = found if best is None else np.where(found[0] < best[0], found, best)
    _, rim, v, j, i = best
    return rim, np.clip(1 - rim / size, 0, 1), v, j, i


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, (h - SNOUT) / U
    xs = np.mgrid[0:HEIGHT, 0:WIDTH][1]
    row = rows(d, ring, t)
    rim, u, v, j, i = scales(xs, row)
    chance = paintkit.cell_random(i, j + 40, 5)

    colour = ramp(t, *PLATE)
    # a faint brass along the upper flank, a cool blue below it, both in large soft patches and scale by scale
    brass = step(0.15, 0.25, t) * step(0.60, 0.40, t) * np.interp(noise(d * 0.13, t * 4, 8) + 0.3 * (chance - 0.5), [0.25, 0.75], [0.25, 1.0])
    colour = mix(colour, (242, 230, 184), 0.50 * brass)
    colour = mix(colour, (210, 238, 248), 0.40 * step(0.40, 0.55, t) * step(0.88, 0.72, t) * np.interp(noise(d * 0.15 + 3, t * 4, 9), [0.3, 0.7], [0, 1]))
    # Each scale is a bright plate that darkens where it comes out from under the others, with a fine dark edge.
    dark = ramp(t, *NET)
    colour *= (1 + 0.08 * (chance - 0.5) * step(1.0, 0.8, t))[..., None]
    colour = mix(colour, (255, 255, 252), 0.55 * step(0.30, 0.55, u) * step(0.45, 0.20, v) * step(0.12, 0.27, t))
    colour = mix(colour, dark, 0.26 * step(0.32, 0.05, u))
    colour = mix(colour, dark, np.interp(t, [0.1, 0.3, 0.6], [0.72, 0.56, 0.46]) * (rim <= 1.0))
    # lateral line: a slightly darker dash on each scale of its row
    on_line = (np.abs(row * np.interp(d, *ROW)) < 0.24) & (j == 0) & (d > 21) & (d < 83)
    colour = mix(colour, (128, 130, 112), 0.52 * on_line * (rim > 1.0) * (rim < 4.0))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.84, 0.93, 1.0], [0.86, 0.94, 1.0, 1.02, 1.01, 1.0, 0.97, 0.98, 1.0])[..., None]
    colour *= (1 + 0.04 * (noise(d * 0.3, t * 7, 1) - 0.5))[..., None]
    # the scales on the root of the tail turn towards the light behind; without this they would stand out as a pale patch
    colour *= (1 - 0.17 * step(FIRST_CAUDAL - 0.05, FIRST_CAUDAL + 0.05, ring))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.18 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.06 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover, and the orange skin at the root of the pectoral fin
    colour *= (1 - 0.30 * step(GILL_RING + 1.17, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.6))[..., None]
    colour = mix(colour, (244, 176, 80), 0.72 * step(1.1, 0.7, np.hypot((d - 21.9) / 1.4, (h + 6.1) / 1.5)))
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t), colour)


def paint_head(h, d, k, ring, t):
    """Smooth and without scales: a grey-olive crown, a silver cheek and gill cover with a little gold."""
    fleck = noise(d * 0.6, t * 13, 2)
    head = ramp(k + 0.28 * (fleck - 0.5), *HEAD)
    head *= (1 + 0.06 * (noise(d * 0.8, t * 15, 3) - 0.5))[..., None]
    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle, which swings forward below.
    heights = [-7.7, -7.0, -5.8, -4.0, -1.0, 2.0, 4.4]
    lengths = [9.6, 11.6, 13.0, 13.8, 14.1, 14.0, 13.7]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 6.0)
    cheek = ~behind & (d > 5.5) & (h < 2)
    head *= (1 + cheek * sides * (0.04 * step(3.2, 0.6, np.hypot(d - 11.4, h + 3.6)) - 0.12 * step(1.0, 0.1, crease)))[..., None]
    fade = step(5.2, 3.4, h)
    head = mix(head, (255, 253, 238), 0.75 * fade * behind * sides * step(0.15, 0.5, crease) * step(2.4, 0.9, crease))
    # mother-of-pearl: blue below, gold above, in clear patches
    sheen = np.round(step(0.35, 0.75, noise(d * 0.42, h * 0.45, 4)) * 3) / 3
    head = mix(head, (196, 220, 242), 0.46 * step(2.4, 0.4, h) * sheen * sides * (d > 5.5))
    gold = np.exp(-((h - 2.7) / 1.5) ** 2) * step(10.6, 12.6, d) * sides
    head = mix(head, (250, 226, 156), 0.62 * gold * np.interp(noise(d * 0.5, h * 0.7, 21), [0.25, 0.7], [0.35, 1.0]))
    head = mix(head, (124, 116, 84), 0.60 * sides * (crease < 0.16) * step(5.0, 3.6, h))
    # seam between gill cover and the bone below it, pale skin along the free edge with a fine line before it
    seam, _ = paintkit.polyline_distance(d, h, [(13.4, -5.6), (16.0, -7.2), (19.6, -7.3)])
    head = mix(head, (168, 166, 140), 0.55 * (seam < 0.16) * sides)
    head = mix(head, (238, 226, 184), 0.60 * (ring > GILL_RING - 0.11) * (k > 3.0) * (k < 6.7))
    head = mix(head, (144, 138, 108), 0.52 * (np.abs(ring - GILL_RING + 0.15) < 0.028) * (k > 3.0) * (k < 6.5))
    # the bright bone below the front of the eye
    head = mix(head, (255, 252, 232), 0.55 * step(1.0, 0.5, np.hypot((d - 5.9) / 1.3, (h + 1.5) / 1.0)))

    # Lips around the small mouth, a fold behind them, a nostril in front of the eye.
    cleft = mouth(d)
    head = mix(head, (92, 94, 78), 0.85 * step(5.6, 1.2, d) * step(cleft + 0.6, cleft + 1.6, h))    # the darker snout
    top_lip = cleft + np.interp(d, [0, 5.4], [1.1, 0.6])
    lip = (h > cleft - 0.6) & (d < 5.6) & (h < top_lip)
    head = mix(head, (198, 178, 156), 0.72 * lip)
    head = mix(head, (112, 106, 88), 0.55 * (d < 5.8) * (h >= top_lip) * (h < top_lip + 0.26))
    head = mix(head, (92, 66, 58), 0.80 * (d < 5.5) * (h > cleft - 0.6) * (h < cleft + 0.24))
    return mix(head, (44, 46, 38), 0.80 * (np.hypot((d - 4.9) / 0.42, (h - 1.5) / 0.30) < 1))


def paint_jaw(attrs):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(206, 186, 166), (222, 210, 192), (238, 234, 222), (249, 248, 241), (253, 252, 247)])
    colour = mix(colour, (170, 158, 136), 0.42 * (np.abs(k - 1.62) < 0.10) * step(1.0, 2.0, d))      # fold under the lower lip
    colour = mix(colour, (96, 94, 80), 0.9 * step(2.0, 0.9, d))    # dusky like the snout, or the tip would look like a tooth
    return mix(colour, (104, 78, 68), 0.45 * (k < 1.10))


def paint_eye(attrs):
    """Large and pale yellow: a silvery gold iris, dusky above, with a bright ring around the round pupil and
    one highlight; around it the raised rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.4, 0.2, 0.9], [(255, 249, 214), (250, 238, 182), (240, 222, 146), (196, 178, 114)])
    colour = mix(colour, (190, 176, 112), 0.40 * step(0.70, 0.92, radius))
    colour = np.where((radius < 0.58)[..., None], (255, 240, 164), colour)
    colour = np.where((radius < 0.48)[..., None], (13, 14, 18), colour)
    colour = np.where((radius > 0.95)[..., None], (74, 74, 58), colour)
    rim = ramp(b, [-1.3, -0.4, 0.4, 1.2], [(238, 243, 240), (216, 221, 212), (156, 160, 140), (92, 98, 82)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.105)[..., None], (250, 251, 248), colour)


THIN = 0.62 / DENSITY   # half the thickness of a drawn ray


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length; where they
    stand closer than the texels can tell apart, they are left out."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(2.0 / DENSITY, 4.0 / DENSITY, m.gap))


def cut(m, dip=0.02, first=0):
    """Outline of a fin with soft rays: slightly scalloped between them, but smooth before the ray `first`,
    where the short rays in front lean on the longest."""
    return m.inside & ((m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)) * (m.cell >= first)) | (m.ray < THIN) & (m.along <= 1.01))


# Clear fins cannot be drawn see-through. An upright sheet gets little light, so they are painted pale.
def paint_dorsal(m):
    """Grey, a little yellowish at the base, with a darker front edge and tip."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(186, 188, 160), (198, 202, 182), (186, 192, 180), (160, 167, 158)])
    colour *= (1 + 0.07 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.14 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (124, 131, 116), 0.58, branch=0.60, first=2)
    return mix(colour, (122, 128, 112), 0.75 * ((m.ray < 1.0 / DENSITY) & (m.cell + m.across < 2.4))), cut(m, first=2)


def paint_anal(m):
    """Pale yellowish with a breath of orange in front, almost clear behind."""
    colour = ramp(m.position, [0.0, 0.3, 0.6, 1.0], [(255, 212, 152), (252, 214, 162), (244, 224, 186), (234, 226, 202)])
    colour = mix(colour, (244, 238, 222), 0.60 * step(0.55, 1.0, m.along))
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (206, 166, 112), 0.55, branch=0.60, first=2)
    return mix(colour, (255, 236, 204), 0.70 * ((m.ray < 1.0 / DENSITY) & (m.cell + m.across < 2.4))), cut(m, first=2)


def paint_pelvic(m):
    """The warmest of the fins, yet pale: orange in front, whitish at the tip and behind. This sheet faces
    upwards and gets more light than the flank and the anal fin."""
    colour = ramp(m.position, [0.0, 0.3, 0.65, 1.0], [(206, 158, 108), (206, 168, 122), (202, 182, 150), (194, 187, 168)])
    colour = mix(colour, (206, 200, 184), 0.65 * step(0.55, 1.0, m.along))
    colour *= (1 + 0.06 * (noise(m.position * 24, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (166, 130, 90), 0.50, branch=0.60, first=1)
    return 0.90 * mix(colour, (222, 194, 158), 0.70 * ((m.ray < 1.0 / DENSITY) & (m.cell == 0))), cut(m, 0.03)


def paint_pectoral(m):
    """Pale yellowish, orange at the root."""
    colour = ramp(m.along, [0.0, 0.16, 0.45, 1.0], [(210, 150, 80), (200, 166, 108), (192, 174, 128), (184, 178, 152)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (144, 118, 74), 0.48, branch=0.60, first=1)
    return mix(colour, (140, 114, 74), 0.65 * ((m.ray < 1.0 / DENSITY) & (m.cell + m.across < 0.5))), cut(m, 0.03)


def paint_caudal(m):
    """Grey with a yellowish root and a dusky rear edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 0.9, 1.0], [(202, 198, 160), (200, 200, 172), (188, 192, 174), (160, 166, 154), (134, 141, 132)])
    colour *= (1 + 0.06 * (noise(m.position * 36, m.along * 6, 13) - 0.5))[..., None]
    colour = rays_of(m, colour, (128, 134, 114), 0.52, branch=0.50)
    return mix(colour, (128, 134, 118), 0.55 * step(0.88, 0.97, np.abs(m.position * 2 - 1))), cut(m)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(attrs)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (176, 122, 108)), ("gills", (112, 104, 86))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal"][1] - 1, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.45 + 0.50 * tongues))
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        rays = parts[name].rays
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], rays))
        if name in ("dorsal", "anal"):      # nothing before the straight front edge, where the short rays lean on the longest
            (p0, q0), (p1, q1) = rays[0, 0], rays[2, 1]
            before = ((attrs[..., 1] - q0) * (p1 - p0) - (attrs[..., 0] - p0) * (q1 - q0)) / np.hypot(p1 - p0, q1 - q0) * np.sign(q1 - q0)
            fin_alpha &= before < 0.25 / DENSITY
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_2", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_2", "position", (0, -sink, 0))


def animations():
    clips = {}

    # Hovering in the current: the tail keeps working gently while the pectoral fins scull in turn.
    idle = animkit.Clip(2.4, 60)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.0, 50), ("tail", 3.8, 100), ("caudal_fin", 5.4, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-9 + 13 * animkit.sine(phase, 5, l)), s * 7 * animkit.sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one and a half lengths a second: two beats a second that run through the slender rear half.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 6.0, 50), ("tail", 11.0, 105), ("caudal_fin", 14.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (7 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (6, 0, sign * 3))
    fold_dorsal(swim, 5, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.5, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 9, sign * 6))
    fold_dorsal(dart, 22, 0.02)
    dart.hold("anal_fin", "position", (0, 0.04, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.36 + 0.19 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 5 * max(0.0, curl(phase))), 0))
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
    for face in model.faces():
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    count = paintkit.coverage(model.faces(), WIDTH, HEIGHT)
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
