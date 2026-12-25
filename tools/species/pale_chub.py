"""Pale chub (Zacco platypus), the oikawa of Japan: model, two textures and animations.

    python tools/species/pale_chub.py            writes the four asset files
    python tools/species/pale_chub.py --layout   writes a texture that shows the layout instead

An adult of 13 cm total length at real size: 16 units to the block, so 2.08 units from the snout to the
tips of the tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in percent
of the total length, as measured from photographs of living fish in a glass box exactly from the side; the
belly is at y = 0.2. The gill cover ends at 20 %, the slim body is 19 % deep and half as wide, the
dorsal fin begins just before the pelvic fins, at 41 %, the scales end at 82 % and the tail is forked to 89 %.
The lateral line has 44 large scales, of 42 to 46 in life, and hangs low on the flank.

Females, and males outside the breeding season, are silver with an olive back and a breath of pink bars. The
breeding male has a texture of his own: a blue-green flank cut by rosy bars, a dark head with white tubercles, and
rays in the anal fin that grow until they pass the root of the tail. That fin is the bone `anal_fin_male`; both anal
fins have their own place on both textures.

It swims in shoals, so it gets few faces. They are spent on the round body and the outline of the fins; scales,
gill cover, bars and lateral line are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "pale_chub"
WIDTH, HEIGHT = 512, 256
LENGTH = 2.08
U = LENGTH / 100            # one percent of the length
DENSITY = 4.6 / U           # texels per unit: a texel is about a quarter of a millimetre of fish
EYE_DENSITY = 7.6 / U
SNOUT = 0.402


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.9, -1.2, 1.55),
    (2.4, 3.2, -3.1, 2.50),
    (5.4, 4.2, -4.8, 3.35),
    (9.0, 5.2, -6.2, 4.00),
    (14.5, 6.5, -7.8, 4.65),
    (20.0, 7.7, -8.8, 5.00),
    (25.0, 8.4, -9.4, 5.25),
    (31.0, 9.0, -9.7, 5.35),
    (37.0, 9.3, -9.7, 5.30),
    (42.0, 9.2, -9.6, 5.10),
    (50.0, 8.1, -9.3, 4.70),
    (57.0, 7.0, -8.6, 4.10),
    (64.0, 5.9, -7.1, 3.30),
    (71.0, 4.9, -5.3, 2.50),
    (77.0, 4.2, -4.3, 1.85),
    (82.0, 3.9, -3.9, 1.35),
    (85.0, 4.1, -4.1, 1.10),
])
MOUTH_CORNER = 5.4
JOINTS = (40.7, 69.0, 80.0)       # body | rear | tail | caudal fin; the dorsal fin stands on the rear, so its joint lies before it
AXIS = 0.0                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back. Seven facets a side, each looking a clearly different way. The
# back is rounder than the belly, and the widest point lies low, so that the flank leans back and catches light from above.
BODY_SHAPE = [(0.36, 0.034), (0.68, 0.125), (0.870, 0.275), (1.00, 0.590), (0.90, 0.800), (0.54, 0.945)]
REAR_SHAPE = [(0.36, 0.038), (0.67, 0.135), (0.860, 0.285), (1.00, 0.580), (0.87, 0.790), (0.50, 0.935)]
TAIL_SHAPE = [(0.46, 0.050), (0.78, 0.170), (0.95, 0.330), (1.00, 0.57), (0.92, 0.760), (0.58, 0.915)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = np.array([0.0, 0.0, 0.0, 0.16, 0.47, 0.62, 0.40, 0.0]) * U  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: it starts at the tip of the snout and slants down to below the front of the eye."""
    return 0.2 - d * 3.2 / MOUTH_CORNER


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
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [0.8 * U, 0.0]) * ring[:, 0] / half_width(d)
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.03 * U, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.98, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.44, 0.020), (0.80, 0.070), (0.97, 0.160), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    behind = 13.9
    cheek = section([behind, behind, behind, behind, behind, 13.4, 11.4, 9.8], [(0.39, 0.024), (0.74, 0.084), (0.95, 0.180), (1.0, 0.68), (0.87, 0.84), (0.50, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    at = 8.4
    eye = section([at, at, at, at, at, 8.2, 7.4, 6.8], [(0.41, 0.02), (0.77, 0.075), (0.96, 0.17), (1.0, 0.7), (0.88, 0.84), (0.50, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (behind - MOUTH_CORNER)
    gill = section([17.6, 17.6, 17.9, 19.0, 20.3, 19.9, 17.6, 14.4], [(0.37, 0.030), (0.70, 0.114), (0.91, 0.255), (1.0, 0.61), (0.93, 0.80), (0.56, 0.945)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.12 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.97
    fork[:, 2] += np.array([2.0, 2.4, 3.0, 3.5, 3.5, 3.0, 2.4, 2.0]) * U
    return [
        snout(0.0, [(0.50, 0.10), (0.84, 0.32), (0.99, 0.66)]),
        snout(2.4, [(0.48, 0.05), (0.82, 0.20), (0.97, 0.46)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([28.0, 28.0, 28.0, 28.0, 28.0, 28.0, 27.0, 25.0], BODY_SHAPE),
        section(34.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(55.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 9, 11, 12
EYE = dict(d=8.35, h=0.1, radius=2.40 * U)
EYE_RIM = 1.06   # the eye itself ends here
SOCKET = 1.22    # and the raised rim of the socket here
EYE_SIZE = 2 * int(np.ceil(EYE["radius"] * SOCKET * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (404, 2), "eye": (460, 114), "jaw": (404, 116), "mouth": (440, 116), "gills": (450, 116),
          "dorsal": (2, 130), "anal": (86, 130), "anal_male": (190, 130), "pectoral": (372, 164), "pelvic": (372, 202)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 41.0, 52.0
ANAL_START, ANAL_END = 57.5, 71.5


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


# Free edges of dorsal and anal fin, from the tip of the longest ray to that of the last.
DORSAL_EDGE = [(50.6, 20.4), (52.8, 19.3), (54.3, 17.3), (55.2, 15.0), (55.7, 12.8), (56.1, 10.8), (56.6, 9.0), (57.2, 7.7)]
ANAL_EDGE = [(66.0, -14.9), (69.0, -14.6), (71.4, -13.5), (73.2, -12.0), (74.6, -10.4), (75.8, -8.8), (76.8, -7.4), (77.8, -6.3)]
# Those of the breeding male: free at their ends, the middle ones longest, reaching past the root of the tail.
MALE_ANAL = [(62.5, -13.2), (68.0, -17.2), (74.8, -19.6), (81.4, -20.3), (87.0, -19.2), (90.2, -16.6), (89.6, -13.4), (86.2, -10.6), (82.6, -8.2), (79.6, -6.2)]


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
    bases = np.concatenate([[DORSAL_START, 42.0], np.linspace(43.0, DORSAL_END, 8)])
    dorsal = between(bases, edge(DORSAL_EDGE, 8))
    bases = np.concatenate([[ANAL_START, 58.5], np.linspace(59.5, ANAL_END, 9)])
    anal = between(bases, edge(ANAL_EDGE, 9), down=True)
    anal_male = between(np.linspace(ANAL_START, ANAL_END, len(MALE_ANAL)), MALE_ANAL, down=True)

    # Tail fin: deeply forked, both lobes pointed, the lower one a little longer.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.94, 1.0]
    far = np.interp(np.abs(spread), share, [88.8, 89.7, 92.3, 95.3, 97.7, 99.3, 100.0, 99.5])
    wide = np.interp(np.abs(spread), share, [0, 0.9, 2.6, 4.9, 7.0, 8.8, 9.9, 10.5])
    caudal = [(((80.8 + 0.8 * (1 - abs(t))) * U, y(AXIS + 3.7 * t)), (d * U, y(AXIS + np.sign(t) * w * (1.05 if t < 0 else 1.0)))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 11):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [4.6, 6.6, 9.2, 11.8, 14.2, 15.4, 14.8]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-25, -9, 3]))
        base = np.array([0.3 * t, 1.15 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(8.8, 2.7), (12.2, 2.8), (12.2, 1.6), (11.5, 0.4), (10.4, -0.7), (9.1, -1.7), (7.7, -2.4), (6.4, -2.9), (5.2, -3.2)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.2, -1.2, 9), pelvic_tips)]
    more = dict(pad=0.5 * U, embed=1.25 * U)
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 9], **more),
        "anal": Fin(anal, [0, 2, 5, 10], **more),
        "anal_male": Fin(anal_male, [0, 3, 5, 9], **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], pad=0.5 * U, embed=2.8 * U),
        "pectoral": Fin(pectoral, [0, 4, 10], **more),
        "pelvic": Fin(pelvic, [0, 2, 8], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.35 * U, y(-6.2), z(21.0)])
PECTORAL_ALONG = unit([0.36, -0.20, 0.91])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9 * U, y(-9.1), z(41.8)])
PELVIC_ALONG = unit([0.28, -0.40, 0.87])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(0)), 0))
    body = model.bone("body", "root", (0, float(y(0)), float(z(33))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(-3.2)), float(z(5.8))))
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
            mesh.add([p * (0.90, 1, 1) + (0, (0.06 if j == WIDEST else 0.12) * U, 0) for p, j in zip(points, (k, k, k + 1, k + 1))], patch("mouth"), inside=(0, y(8), z(2)), island="mouth")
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
    for index, mesh, reach, turn in ((FIRST_REAR, rear, 2.0 * U, 0.21), (FIRST_TAIL, tail, 1.4 * U, 0.31), (FIRST_CAUDAL, caudal, 1.1 * U, 0.34)):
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
    def jaw_ring(d, scale=1.0, tongue=0.5 * U):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.03 * U, z(d)), *below], d)
    chin = Loft([jaw_ring(0.7, 0.96, tongue=0.06 * U), jaw_ring(5.8, 1.015) - (0, 0.1 * U, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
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
    model.male["anal_fin"] = Mesh()
    parts["anal_male"].add_to(model.male["anal_fin"], corner=LAYOUT["anal_male"], island="anal_male", **midline)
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
    front = z(MOUTH_CORNER) - 0.9 * U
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

    foot, dome = circle(SOCKET, -0.2 * U), circle(0.78, 0.75 * U)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.5 * U)[::2]]


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# `male` is the breeding male; everything else is painted by the other look, which females always have.

# From the back to the belly: the scales themselves, and the net of their edges. The silver is painted almost
# white: a flank that faces east or west shows little more than half of it.
GIRTH = [0.00, 0.08, 0.16, 0.24, 0.32, 0.42, 0.56, 0.72, 0.86, 1.00]
PLATE = {
    False: [(98, 98, 62), (112, 112, 72), (138, 138, 96), (178, 178, 140), (218, 220, 192), (240, 243, 236), (247, 249, 252), (252, 253, 255), (255, 255, 254), (255, 255, 252)],
    True: [(76, 76, 46), (84, 86, 52), (92, 102, 70), (76, 128, 128), (56, 150, 172), (46, 162, 184), (62, 178, 182), (186, 204, 198), (255, 212, 198), (255, 226, 214)]}
NET = {
    False: [(58, 58, 34), (62, 62, 38), (72, 72, 46), (92, 92, 64), (126, 126, 98), (160, 162, 150), (190, 194, 200), (220, 223, 228), (242, 243, 242), (246, 246, 242)],
    True: [(38, 38, 26), (40, 42, 28), (42, 50, 40), (32, 66, 78), (26, 84, 106), (24, 94, 116), (34, 112, 124), (170, 158, 152), (240, 198, 184), (246, 218, 206)]}
# On the head by the corners of the rings instead of by girth: the dark crown ends above the eye.
HEAD_CORNERS = [0.0, 1.0, 2.0, 2.6, 3.0, 3.35, 4.0, 5.2, 7.0]
HEAD = {
    False: [(92, 90, 58), (98, 96, 62), (112, 110, 74), (140, 138, 102), (196, 196, 168), (236, 238, 230), (246, 249, 250), (252, 254, 253), (255, 255, 252)],
    True: [(62, 58, 44), (66, 62, 46), (72, 68, 54), (82, 76, 66), (100, 90, 82), (128, 108, 98), (166, 126, 112), (206, 122, 98), (226, 128, 100)]}
LATERAL_LINE = ([19.0, 22.0, 26.0, 32.0, 40.0, 48.0, 57.0, 66.0, 74.0, 82.0],
                [1.2, -1.4, -3.6, -5.2, -5.9, -5.7, -4.6, -2.8, -1.2, -0.2])
FIRST_SCALE = 18.0                              # where the columns of scales are counted from
COLUMNS = ((26, 7), (18, 6))                    # scales along it and their length in texels, shorter towards the tail
ROW = ([17, 40, 57, 72, 82], [2.05, 2.15, 1.85, 1.35, 1.20])   # distance of the rows of scales

# Bars of the flank: length behind the snout, width, height at which they end above, and how far they lean back upwards.
# They widen downwards into the pink belly, some join there, and no two are alike. On a female the same ones are only a breath.
BARS = [(26.0, 0.9, 3.0, 0.05), (28.6, 0.7, 0.8, -0.10), (32.0, 1.5, 3.6, 0.02), (34.8, 0.7, -0.6, 0.30), (38.6, 0.9, 1.6, 0.08), (43.6, 1.6, 3.5, -0.04),
        (46.4, 0.7, -1.0, 0.25), (51.6, 2.1, 2.8, 0.06), (58.0, 1.2, 1.4, -0.05), (63.6, 2.2, 2.6, 0.08), (71.4, 1.4, 1.6, 0.05)]


def bars(d, h):
    """How much of a bar lies at a place, 0 to 1."""
    found = np.zeros(np.shape(d))
    for number, (at, width, upper, lean) in enumerate(BARS):
        middle = at + lean * (h + 4) + 1.3 * (noise(h * 0.42, 0 * h + number * 7, 41) - 0.5)
        half = 0.5 * width * np.interp(upper - h, [0, 2, 5, 9], [0.45, 0.95, 1.25, 2.1]) * (0.70 + 0.7 * noise(h * 0.7, 0 * h + number * 5, 42))
        found = np.maximum(found, step(half + 0.22, half - 0.12, np.abs(d - middle)) * step(upper + 0.4, upper - 0.8, h))
    return found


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


def paint_skin(attrs, male):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, (h - SNOUT) / U
    xs = np.mgrid[0:HEIGHT, 0:WIDTH][1]
    row = rows(d, ring, t)
    rim, u, v, j, i = scales(xs, row)
    chance = paintkit.cell_random(i, j + 40, 5)
    bar = bars(d, h) * step(0.90, 0.70, t)      # they melt into the belly
    dark = ramp(t, GIRTH, NET[male])
    flank = step(0.20, 0.32, t)

    colour = ramp(t, GIRTH, PLATE[male])
    if male:
        # blue behind the head and on the upper flank, green in the middle, yellowish on the tail stalk
        green = step(26, 34, d) * step(0.34, 0.52, t) * step(0.72, 0.62, t)
        colour = mix(colour, (50, 172, 148), 0.75 * green * np.interp(noise(d * 0.2, t * 3, 8), [0.3, 0.7], [0.25, 1.0]))
        shoulder = step(25.8, 24.2, d) * step(0.24, 0.34, t) * step(0.74, 0.66, t)
        colour = mix(colour, (30, 92, 142), 0.75 * shoulder)
        stalk = step(55, 68, d) * flank * step(0.80, 0.68, t)
        colour = mix(colour, (188, 178, 82), 0.62 * stalk * step(0.42, 0.62, noise(d * 0.17 + 4, t * 1.5, 12)))
        pink = ramp(h, [-9, -5, 0, 4], [(255, 200, 182), (255, 172, 150), (255, 164, 138), (240, 160, 128)])
        colour, dark = mix(colour, pink, 0.95 * bar), mix(dark, pink * 0.80, 0.90 * bar)
    else:
        # a faint brass along the upper flank, violet and blue mother-of-pearl below it, in large soft patches
        brass = step(0.18, 0.28, t) * step(0.50, 0.38, t) * np.interp(noise(d * 0.13, t * 4, 8) + 0.3 * (chance - 0.5), [0.25, 0.75], [0.2, 1.0])
        colour = mix(colour, (240, 230, 184), 0.42 * brass)
        pearl = noise(d * 0.15 + 3, t * 4, 9) + 0.25 * (chance - 0.5)
        colour = mix(colour, (214, 232, 255), 0.62 * step(0.34, 0.46, t) * step(0.88, 0.72, t) * step(0.36, 0.66, pearl))
        colour = mix(colour, (238, 222, 252), 0.50 * step(0.34, 0.46, t) * step(0.88, 0.72, t) * step(0.48, 0.24, pearl))
        colour = mix(colour, (255, 188, 176), 0.55 * bar * step(0.80, 0.62, t) * step(0.22, 0.34, t))
        dark = mix(dark, (222, 158, 142), 0.45 * bar * flank)
    # Each scale is a bright plate that darkens where it comes out from under the others, with a fine dark edge.
    colour *= (1 + 0.09 * (chance - 0.5) * step(1.0, 0.8, t))[..., None]
    shine = (142, 214, 226) if male else (255, 255, 252)
    colour = mix(colour, shine, (0.26 * (1 - bar) * step(0.74, 0.60, t) if male else 0.50) * step(0.30, 0.55, u) * step(0.45, 0.20, v) * step(0.14, 0.30, t))
    colour = mix(colour, dark, 0.26 * step(0.32, 0.05, u))
    lines = np.interp(t, GIRTH, [0.80, 0.80, 0.76, 0.66, 0.54, 0.46, 0.40, 0.34, 0.26, 0.20]) * (0.85 if male else 1.0)
    colour = mix(colour, dark, lines * (rim <= 1.0))
    if not male:    # the dark dot in the angle between the scales of the upper flank
        colour = mix(colour, (84, 84, 58), 0.45 * (rim <= 2.0) * (v < 0.22) * step(0.16, 0.22, t) * step(0.44, 0.34, t))
    # lateral line: a slightly darker dash on each scale of its row
    on_line = (np.abs(row * np.interp(d, *ROW)) < 0.24) & (j == 0) & (d > 20) & (d < 81)
    colour = mix(colour, (120, 112, 104) if male else (142, 140, 122), 0.42 * on_line * (rim > 1.0) * (rim < 5.0))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.84, 0.93, 1.0], [0.88, 0.95, 1.0, 1.02, 1.01, 1.0, 0.97, 0.98, 1.0])[..., None]
    colour *= (1 + 0.04 * (noise(d * 0.3, t * 7, 1) - 0.5))[..., None]
    # the scales on the root of the tail turn towards the light behind; without this they would stand out as a pale patch
    colour = mix(colour, (190, 186, 122), 0.45 * step(FIRST_CAUDAL - 0.25, FIRST_CAUDAL + 0.3, ring))
    colour *= (1 - 0.08 * step(FIRST_CAUDAL - 0.05, FIRST_CAUDAL + 0.05, ring))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.18 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.06 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover, and the orange skin at the root of the pectoral fin
    colour *= (1 - 0.28 * step(GILL_RING + 1.17, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.6))[..., None]
    colour = mix(colour, (250, 136, 66) if male else (240, 184, 112), 0.65 * step(1.1, 0.7, np.hypot((d - 21.1) / 1.3, (h + 6.1) / 1.5)))
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t, male), colour)


# White tubercles of the breeding male: a row from the snout along the jaw and below the eye, and some on the snout.
TUBERCLES = [(1.5, 0.85), (2.9, 0.0), (4.4, -0.9), (7.0, -4.3), (8.9, -4.9), (10.8, -4.7), (12.2, -3.4), (2.4, 2.0), (4.0, 2.75)]


def paint_head(h, d, k, ring, t, male):
    """Smooth and without scales: an olive crown, a silver cheek and gill cover; dark with a reddish throat on the male."""
    fleck = noise(d * 0.6, t * 13, 2)
    head = ramp(k + 0.28 * (fleck - 0.5), HEAD_CORNERS, HEAD[male])
    head *= (1 + 0.06 * (noise(d * 0.8, t * 15, 3) - 0.5))[..., None]
    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle, which swings forward below.
    heights = [-7.4, -6.7, -5.6, -3.9, -1.0, 2.0, 4.2]
    lengths = [9.4, 11.2, 12.5, 13.2, 13.5, 13.4, 13.1]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 5.4)
    cheek = ~behind & (d > 6) & (h < 2)
    fade = step(4.8, 3.0, h)
    if male:
        # the gill cover is paler than the dark face, with a rosy and violet sheen
        cover = behind * sides * fade * step(0.0, 0.8, crease)
        head = mix(head, (218, 170, 144), 0.72 * cover)
        head = mix(head, (150, 140, 190), 0.45 * cover * step(0.45, 0.7, noise(d * 0.42, h * 0.45, 4)))
        head = mix(head, (92, 108, 138), 0.40 * cheek * sides * step(0.4, 0.7, noise(d * 0.45, h * 0.5, 6)))
        head = mix(head, (70, 54, 48), 0.65 * sides * (crease < 0.16) * fade)
    else:
        head *= (1 + cheek * sides * (0.03 * step(3.2, 0.6, np.hypot(d - 11.2, h + 3.4)) - 0.11 * step(1.0, 0.1, crease)))[..., None]
        head = mix(head, (255, 254, 246), 0.75 * fade * behind * sides * step(0.15, 0.5, crease) * step(2.4, 0.9, crease))
        # mother-of-pearl: blue below, gold above, in clear patches
        sheen = np.round(step(0.35, 0.75, noise(d * 0.42, h * 0.45, 4)) * 3) / 3
        head = mix(head, (204, 220, 248), 0.42 * step(2.4, 0.4, h) * sheen * sides * (d > 6))
        gold = np.exp(-((h - 2.6) / 1.3) ** 2) * step(11.0, 12.6, d) * sides
        head = mix(head, (246, 226, 168), 0.50 * gold)
        head = mix(head, (134, 126, 96), 0.55 * sides * (crease < 0.16) * step(4.6, 3.2, h))
    # seam between gill cover and the bone below it, pale skin along the free edge with a fine line before it
    seam, _ = paintkit.polyline_distance(d, h, [(12.8, -5.4), (15.4, -6.9), (18.8, -7.0)])
    head = mix(head, (128, 74, 62) if male else (172, 170, 150), 0.50 * (seam < 0.16) * sides)
    head = mix(head, (240, 186, 150) if male else (240, 232, 204), 0.60 * (ring > GILL_RING - 0.11) * (k > 3.0) * (k < 6.7))
    head = mix(head, (92, 62, 54) if male else (146, 142, 120), 0.52 * (np.abs(ring - GILL_RING + 0.15) < 0.028) * (k > 3.0) * (k < 6.5))

    # Lips, a fold behind them, a nostril in front of the eye.
    cleft = mouth(d)
    head = mix(head, (48, 54, 66) if male else (128, 116, 84), 0.80 * step(5.6, 1.2, d) * step(cleft + 0.6, cleft + 1.6, h))    # the darker snout
    top_lip = cleft + np.interp(d, [0, 5.6], [1.1, 0.6])
    lip = (h > cleft - 0.6) & (d < 5.8) & (h < top_lip)
    head = mix(head, (62, 62, 72) if male else ramp(d, [0.8, 3.6], [(204, 116, 88), (214, 192, 170)]), 0.75 * lip)   # a red spot on the tip of her lip
    head = mix(head, (40, 38, 40) if male else (118, 106, 82), 0.55 * (d < 6.0) * (h >= top_lip) * (h < top_lip + 0.26))
    head = mix(head, (34, 26, 28) if male else (98, 68, 56), 0.80 * (d < 5.7) * (h > cleft - 0.6) * (h < cleft + 0.24))
    head = mix(head, (30, 28, 26) if male else (52, 50, 36), 0.80 * (np.hypot((d - 4.2) / 0.42, (h - 1.9) / 0.30) < 1))
    if male:
        for at, height in TUBERCLES:
            head = mix(head, (244, 240, 230), 0.92 * (np.maximum(np.abs(d - at), np.abs(h - height)) < 0.22) * sides)
    return head


def paint_jaw(attrs, male):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    tones = [(66, 62, 70), (88, 76, 78), (130, 88, 80), (196, 110, 88), (222, 124, 98)] if male else [(212, 190, 168), (226, 214, 196), (240, 236, 224), (249, 248, 241), (253, 252, 247)]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], tones)
    colour = mix(colour, (44, 40, 46) if male else (174, 160, 138), 0.42 * (np.abs(k - 1.62) < 0.10) * step(1.0, 2.0, d))      # fold under the lower lip
    colour = mix(colour, (52, 50, 58) if male else (178, 128, 104), 0.8 * step(2.2, 0.9, d))    # dusky like the snout, or the tip would look like a tooth
    if male:
        for at in (2.0, 3.4, 4.8):
            colour = mix(colour, (244, 240, 230), 0.92 * (np.abs(d - at) < 0.22) * (np.abs(k - 1.95) < 0.13))
    return mix(colour, (34, 26, 28) if male else (112, 82, 70), 0.45 * (k < 1.10))


def paint_eye(attrs, male):
    """Large: a silver iris with a gold ring around the round pupil and the red spot above it that both sexes
    have, larger and glowing on the male; around it the raised rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    if male:
        colour = ramp(b, [-0.95, -0.3, 0.2, 0.9], [(206, 176, 140), (220, 162, 96), (232, 112, 48), (196, 62, 30)])
        rim = ramp(b, [-1.3, -0.4, 0.4, 1.2], [(166, 130, 116), (138, 114, 104), (96, 86, 76), (66, 60, 48)])
    else:
        colour = ramp(b, [-0.95, -0.4, 0.2, 0.9], [(255, 252, 238), (248, 246, 226), (238, 226, 178), (176, 164, 112)])
        colour = mix(colour, (222, 98, 48), 0.80 * (np.hypot(a / 0.42, (b - 0.66) / 0.20) < 1))
        rim = ramp(b, [-1.3, -0.4, 0.4, 1.2], [(240, 244, 242), (222, 226, 218), (170, 170, 144), (112, 110, 76)])
    colour = mix(colour, colour * 0.72, step(0.74, 0.94, radius))
    colour = np.where((radius < 0.57)[..., None], (255, 214, 120) if male else (255, 238, 170), colour)
    colour = np.where((radius < 0.47)[..., None], (13, 14, 18), colour)
    colour = np.where((radius > 0.95)[..., None], (44, 38, 34) if male else (84, 82, 62), colour)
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
def paint_dorsal(m, male):
    """Clear, with dark dashes on the membranes in the middle of the fin and an orange front edge, rosy and bolder on the male."""
    if male:
        colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(214, 168, 140), (244, 196, 170), (246, 206, 186), (232, 212, 204)])
    else:
        colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(196, 194, 160), (212, 212, 188), (214, 216, 200), (200, 204, 192)])
    colour *= (1 + 0.07 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.14 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (188, 126, 100) if male else (150, 152, 128), 0.55, branch=0.70, first=2)
    height = np.interp(m.position, [0.2, 1.0], [0.60, 0.42])
    reach = (0.24 if male else 0.16) * (0.75 + 0.5 * paintkit.cell_random(m.cell, 0 * m.cell, 3))
    dash = (np.abs(m.across - 0.5) < 0.34 * (1 - ((m.along - height) / reach) ** 2)) & (m.cell >= 2)     # pointed at both ends
    colour = mix(colour, (62, 46, 46) if male else (92, 90, 74), (0.80 if male else 0.66) * dash)
    front = (m.cell + m.across < 2.5) & (m.cell + m.across > (0.0 if male else 1.0))
    colour = mix(colour, (242, 92, 44) if male else (222, 142, 92), (0.85 if male else 0.60) * front * step(0.85, 0.70, m.along))
    return colour, cut(m, 0.05 if male else 0.03, first=2)


def paint_anal(m, male):
    """The usual anal fin: whitish and clear, with a breath of yellow at its base."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(248, 238, 214), (244, 242, 230), (238, 240, 236)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (202, 196, 172), 0.60, branch=0.60, first=2)
    return mix(colour, (255, 250, 236), 0.70 * ((m.ray < 1.0 / DENSITY) & (m.cell + m.across < 2.4))), cut(m, 0.04, first=2)


def paint_anal_male(m, male):
    """That of the breeding male: orange-pink rays, free at their ends, with a blue-green gleam on the membranes."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(246, 132, 84), (252, 152, 112), (255, 178, 146), (255, 208, 184)])
    colour = mix(colour, (138, 196, 194), 0.55 * step(0.34, 0.16, np.abs(m.across - 0.5)) * step(0.10, 0.30, m.along) * step(0.80, 0.55, m.along) * (m.cell >= 1))
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 11) - 0.5))[..., None]
    colour = mix(colour, (226, 84, 46), 0.80 * (m.ray < THIN))
    colour = mix(colour, (240, 78, 40), 0.70 * (m.cell == 0))
    return colour, cut(m, 0.30, first=0)


def paint_pelvic(m, male):
    """This sheet faces upwards and gets more light than the flank and the anal fin."""
    if male:
        colour = ramp(m.position, [0.0, 0.3, 0.65, 1.0], [(222, 112, 62), (222, 138, 94), (218, 164, 132), (210, 180, 158)])
    else:
        colour = ramp(m.position, [0.0, 0.5, 1.0], [(210, 200, 172), (208, 206, 188), (204, 205, 194)])
    colour *= (1 + 0.06 * (noise(m.position * 24, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (190, 90, 54) if male else (170, 164, 138), 0.50, branch=0.60, first=1)
    return 0.92 * colour, cut(m, 0.04)


def paint_pectoral(m, male):
    """Clear with a brownish front edge; orange on the male, strongest in front."""
    if male:
        colour = ramp(m.position, [0.0, 0.25, 0.6, 1.0], [(226, 96, 44), (224, 138, 78), (214, 166, 122), (204, 178, 146)])
    else:
        colour = ramp(m.along, [0.0, 0.16, 0.45, 1.0], [(214, 176, 118), (208, 194, 154), (204, 200, 176), (200, 200, 184)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (186, 92, 52) if male else (164, 150, 116), 0.48, branch=0.60, first=1)
    return mix(colour, (214, 66, 32) if male else (166, 118, 76), 0.75 * ((m.ray < 1.0 / DENSITY) & (m.cell + m.across < 0.6))), cut(m, 0.04)


def paint_caudal(m, male):
    """Olive yellow on both sexes, dusky at the root and along the rear edge."""
    colour = ramp(m.along, [0.0, 0.2, 0.7, 0.92, 1.0], [(168, 164, 98), (208, 202, 126), (214, 210, 140), (192, 190, 132), (158, 158, 112)])
    if male:
        colour = mix(colour, (150, 184, 150), 0.35 * step(0.75, 0.3, m.along))
        colour = mix(colour, (232, 176, 120), 0.35 * step(0.55, 0.95, np.abs(m.position * 2 - 1)))
    colour *= (1 + 0.06 * (noise(m.position * 36, m.along * 6, 13) - 0.5))[..., None]
    return rays_of(m, colour, (156, 152, 88), 0.55, branch=2), cut(m)      # its rays stand too close to draw their branches


def every_face(model):
    """The faces of both sexes, seen from near: they share one layout."""
    return model.faces() + [face for mesh in model.male.values() for face in mesh.faces]


def paint(model, parts, male):
    faces = every_face(model)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(attrs, male)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, male)[mask], True
    for name, plain in (("mouth", (186, 126, 112)), ("gills", (96, 68, 60) if male else (120, 114, 96))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["jaw"][1] - 2, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.45 + 0.50 * tongues))
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "anal_male": paint_anal_male, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        rays = parts[name].rays
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], rays), male)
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
    idle = animkit.Clip(2.2, 56)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.1, 50), ("tail", 4.0, 100), ("caudal_fin", 5.6, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-9 + 13 * animkit.sine(phase, 5, l)), s * 7 * animkit.sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.018 * animkit.sine(phase, 1, 30), 0))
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
    fold_dorsal(dart, 22, 0.013)
    dart.hold("anal_fin", "position", (0, 0.02, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 5.35 * U - SNOUT + 0.12 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 5 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = every_face(model)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    for face in every_face(model):
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture: {uvs}"
    count = paintkit.coverage(every_face(model), WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    his = sum(len(fish.male.get(name, bone.mesh).faces) for name, bone in fish.bones.items())
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar, male {his}")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for look, file in ((False, NAME), (True, f"{NAME}_male")):
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, look)))
    if args.layout:
        for part in sorted({face.island for face in every_face(fish)}):
            every = np.concatenate([face.uvs for face in every_face(fish) if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
