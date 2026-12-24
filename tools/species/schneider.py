"""Schneider or spirlin (Alburnoides bipunctatus): model, texture and animations.

    python tools/species/schneider.py            writes the three asset files
    python tools/species/schneider.py --layout   writes a texture that shows the layout instead

An adult of 10 cm total length at real size: 16 units to the block, so 1.6 units from the snout to the
tips of the tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in percent
of the total length, as measured from photographs of two fish exactly from the side, a living one in a
glass tank and a deeper, freshly dead one; the belly is at y = 0.05. The body is 23 % deep and 10.5 % wide,
the pelvic fins stand at 37 %, the dorsal fin begins behind them at 45.5 %, and the anal fin under its end.

Its mark is the lateral line: every scale of it bears a dark dot above and one below the pale pore, like a
double seam, which gave the fish its name, the tailor. It sags to 70 % of the depth of the body; the
dusky band lies above it, along the middle of the flank.

It swims in shoals and is small, so it gets few faces: scales, gill cover and seam are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "schneider"
WIDTH, HEIGHT = 512, 256
LENGTH = 1.6
U = LENGTH / 100            # one percent of the length
DENSITY = 4.6 / U           # texels per unit: a texel is 0.2 mm of fish
EYE_DENSITY = 7.6 / U
SNOUT = 0.05 + 12.9 * U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.3, -1.2, 1.25),
    (0.5, 1.9, -1.8, 1.60),
    (3.0, 3.6, -3.9, 2.85),
    (6.4, 4.8, -5.7, 3.70),
    (11.0, 5.9, -7.6, 4.40),
    (16.0, 7.4, -9.6, 4.85),
    (20.0, 8.4, -10.8, 5.05),
    (26.0, 9.5, -12.1, 5.25),
    (32.0, 10.2, -12.8, 5.30),
    (37.0, 10.5, -12.9, 5.20),
    (44.0, 10.4, -12.4, 4.85),
    (50.0, 9.4, -11.6, 4.40),
    (56.0, 8.2, -10.0, 3.80),
    (64.0, 6.5, -7.2, 2.90),
    (72.0, 5.0, -5.1, 2.10),
    (77.0, 4.4, -4.3, 1.65),
    (81.0, 4.3, -4.3, 1.30),
    (85.0, 4.5, -4.5, 1.05),
])
MOUTH_CORNER = 3.0
JOINTS = (44.0, 72.0, 81.0)       # body | rear | tail | caudal fin; the dorsal fin stands on the rear, so its joint lies before it
AXIS = 0.0                        # height of the middle of the tail
# Cross-sections: for the five points between the middle of the back and the middle of the belly, the
# share of the half width and of the depth below the back. Six facets a side: round back, high flank that
# leans back a little to catch light from above, and a belly that curves in.
BODY_SHAPE = [(0.45, 0.045), (0.81, 0.200), (1.00, 0.570), (0.91, 0.790), (0.52, 0.950)]
KEEL_SHAPE = [(0.47, 0.050), (0.81, 0.210), (1.00, 0.560), (0.84, 0.780), (0.38, 0.935)]
TAIL_SHAPE = [(0.56, 0.070), (0.92, 0.260), (1.00, 0.540), (0.72, 0.880), (0.72, 0.880)]
POINTS = 7      # of a half ring
WIDEST = 3      # index of the widest point: the texture is anchored there
STEP = tuple(share * U for share in (0, 0, 0, 0.60, 0.68, 0.40, 0))  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: small, at the very tip of the snout, sloping down a little."""
    return 0.1 - d * 1.7 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.86 * w, y(b + 0.42 * (m - b)), z(d)), (0.50 * w, y(b + 0.10 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost ring back, so that the lips are round when seen from above."""
    ring = np.array(ring, float)
    back = np.interp(d, [0.0, MOUTH_CORNER], [0.6 * U, 0.0]) * ring[:, 0] / half_width(d)
    ring[:, 2] += back
    ring[:, 1] += back * (mouth(1) - mouth(0))      # along the line of the mouth, or the jaws would overlap
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives two points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.0007, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.98, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.56, 0.030), (0.95, 0.170), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek = section([11.4, 11.4, 11.4, 11.4, 11.0, 9.6, 8.2], [(0.52, 0.035), (0.92, 0.155), (1.0, 0.66), (0.84, 0.84), (0.46, 0.957)])
    # The ring through the eye bends forehead and throat only; between the points 2 and 3 the cheek
    # stays flat, so that the eye can sit on it.
    at = 6.6
    eye = section([at, at, at, at, 6.4, 5.8, 5.2], [(0.53, 0.032), (0.95, 0.15), (1.0, 0.7), (0.86, 0.84), (0.46, 0.957)])
    for k in (2, 3):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (11.4 - MOUTH_CORNER)
    gill = section([15.6, 15.7, 16.6, 18.7, 18.0, 15.4, 12.8], [(0.48, 0.040), (0.86, 0.190), (1.0, 0.560), (0.90, 0.785), (0.50, 0.950)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.002, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.97
    fork[:, 2] += np.array([2.4, 2.8, 3.3, 3.3, 2.8, 2.8, 2.4]) * U
    return [
        snout(0.0, [(0.62, 0.14), (0.98, 0.55)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([29.5, 29.5, 29.5, 29.5, 29.5, 29.0, 28.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(56.0, KEEL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 7, 9, 10
EYE = dict(d=6.7, h=0.0, radius=2.65 * U)
EYE_RIM = 1.06   # the eye itself ends here
SOCKET = 1.20    # and the raised rim of the socket here
EYE_SIZE = 2 * int(np.ceil(EYE["radius"] * SOCKET * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (400, 2), "dorsal": (2, 160), "anal": (84, 160), "pectoral": (184, 160), "pelvic": (270, 160),
          "eye": (340, 160), "jaw": (396, 160), "mouth": (440, 160), "gills": (450, 160)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 45.5, 54.5
ANAL_START, ANAL_END = 54.0, 69.0


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


# Free edges of dorsal and anal fin, from the tip of the longest ray to that of the last.
DORSAL_EDGE = [(57.6, 19.2), (59.0, 18.7), (59.8, 16.6), (60.1, 14.2), (60.4, 12.0), (60.7, 10.2), (61.2, 8.9)]
ANAL_EDGE = [(63.6, -17.4), (65.2, -17.0), (66.3, -14.9), (67.5, -12.4), (69.0, -10.2), (70.9, -8.4), (73.0, -7.0)]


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
    bases = np.concatenate([[DORSAL_START, 46.3], np.linspace(47.0, DORSAL_END, 9)])
    dorsal = between(bases, edge(DORSAL_EDGE, 9))
    # 15 branched rays, of 13 to 18 in life
    bases = np.concatenate([[ANAL_START, 54.8], np.linspace(55.6, ANAL_END, 15)])
    anal = between(bases, edge(ANAL_EDGE, 15), down=True)

    # Tail fin: forked to half its length, the lobes nearly equal and a little rounded.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.94, 1.0]
    far = np.interp(np.abs(spread), share, [90.2, 91.0, 93.4, 96.1, 98.3, 99.7, 100.0, 98.4])
    wide = np.interp(np.abs(spread), share, [0, 0.9, 2.7, 4.9, 7.0, 8.9, 10.0, 10.5])
    caudal = [(((81.4 + 0.8 * (1 - abs(t))) * U, y(AXIS + 4.0 * t)), ((d - 0.4 * max(t, 0)) * U, y(AXIS + np.sign(t) * w * (1.05 if t < 0 else 1.0)))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 12):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [4.4, 6.4, 8.9, 11.1, 12.9, 13.7, 13.2]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-25, -9, 2]))
        base = np.array([0.3 * t, 1.2 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(7.6, 2.7), (10.2, 2.9), (10.5, 1.8), (10.1, 0.6), (9.3, -0.6), (8.2, -1.6), (7.0, -2.4), (5.7, -2.9), (4.6, -3.2)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.2, -1.2, 9), pelvic_tips)]
    more = dict(pad=0.6 * U, embed=1.35 * U)
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 10], **more),
        "anal": Fin(anal, [0, 2, 7, 16], **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], pad=0.6 * U, embed=2.7 * U),
        "pectoral": Fin(pectoral, [0, 11], **more),
        "pelvic": Fin(pelvic, [0, 8], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.05 * U, y(-7.5), z(19.4)])
PECTORAL_ALONG = unit([0.36, -0.20, 0.91])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.9 * U, y(-12.1), z(37.4)])
PELVIC_ALONG = unit([0.28, -0.46, 0.85])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(AXIS)), 0))
    body = model.bone("body", "root", (0, float(y(AXIS)), float(z(40))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(-1.7)), float(z(3.2))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(top(DORSAL_START))), float(z(DORSAL_START))))
    model.bone("anal_fin", "rear", (0, float(y(bot(ANAL_START))), float(z(ANAL_START))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The slope of the mouth is taken out of the texture, so that its line runs along a row of texels.
    loft.flat[0][:, 1] += (loft.rings[0][WIDEST, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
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
            mesh.add([p * (0.90, 1, 1) + (0, 0.002 if j == WIDEST else 0.004, 0) for p, j in zip(points, (k, k, k + 1, k + 1))], patch("mouth"), inside=(0, y(12), z(2)), island="mouth")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.90, 1) + centre - (0, 0, 0.016 + 0.40 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        chosen = [0, 2, 4, 6]     # fewer facets are enough where hardly anybody looks
        for a, b in zip(chosen, chosen[1:]):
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
    def jaw_ring(d, scale=1.0, tongue=0.007):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.0007, z(d)), *below], d)
    chin = Loft([jaw_ring(0.35, 0.96, tongue=0.0007), jaw_ring(3.3, 1.012) - (0, 0.001, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-1.7), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.015)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING, 2), (CHEEK_RING, 2), (CHEEK_RING, 3), (CORNER_RING, 3))])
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

    foot, dome = circle(SOCKET, -0.003), circle(0.80, 0.011)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.007)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The silver is painted almost white: a flank that faces east or west shows little more than half of it.
# From the back to the belly: the scales themselves, and the net of their edges. The back is olive brown and
# passes softly into silver with a greenish gold sheen.
PLATE = ([0.00, 0.08, 0.16, 0.23, 0.30, 0.38, 0.48, 0.62, 0.78, 1.00],
         [(92, 84, 48), (106, 96, 54), (130, 118, 70), (170, 158, 104), (212, 206, 160), (234, 232, 202), (243, 244, 226), (250, 250, 240), (254, 253, 249), (255, 254, 251)])
NET = ([0.00, 0.08, 0.16, 0.23, 0.30, 0.38, 0.48, 0.62, 0.78, 1.00],
       [(54, 50, 30), (60, 55, 32), (74, 68, 40), (98, 92, 58), (134, 130, 96), (160, 158, 130), (178, 178, 158), (206, 206, 194), (232, 230, 222), (248, 246, 240)])
# On the head by the corners of the rings instead of by girth: the dark crown ends right above the eye.
HEAD = ([0.0, 1.0, 1.6, 2.0, 2.25, 2.7, 4.0, 6.0],
        [(88, 80, 46), (98, 89, 51), (118, 108, 64), (164, 154, 106), (218, 212, 176), (242, 241, 226), (252, 251, 245), (255, 254, 250)])
# It drops behind the gill cover, sags to 70 % of the depth and rises again to just below the middle of the tail.
LATERAL_LINE = ([16.0, 18.0, 20.0, 23.0, 27.0, 32.0, 38.0, 44.0, 52.0, 60.0, 68.0, 76.0, 85.0],
                [3.0, 1.4, -0.2, -2.3, -4.2, -5.5, -6.0, -5.7, -4.5, -3.0, -1.9, -1.4, -1.2])
BAND = ([18.0, 30.0, 45.0, 60.0, 72.0, 85.0], [2.6, 1.6, 1.7, 1.5, 1.2, 1.0])       # height of the middle of the dusky band
FIRST_SCALE = 16.0                              # where the columns of scales are counted from
COLUMNS = ((26, 7), (22, 6))                    # scales along it and their length in texels: 48, of 44 to 51 in life
ROW = ([16, 36, 57, 72, 82], [2.00, 2.15, 1.75, 1.35, 1.25])   # distance of the rows of scales


def rows(d, ring, t):
    """Number of the scale row at a place, 0 on the lateral line and negative above it: the rows run
    parallel to that line and end one by one on back and belly, as they do on the fish."""
    at_line, girth, skin = [], [], np.stack(rings())
    # sampled closely, as the seam curves between two rings far apart
    index = np.arange(0, len(skin) - 0.99, 0.05)
    for place in index:
        i = min(int(place), len(skin) - 2)
        points = skin[i] + (place - i) * (skin[i + 1] - skin[i])
        share = Loft.share(points)
        line = y(np.interp((points[:, 2] + LENGTH / 2) / U, *LATERAL_LINE))
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / U)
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
    x, h, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = (d + LENGTH / 2) / U, (h - SNOUT) / U
    xs = np.mgrid[0:HEIGHT, 0:WIDTH][1]
    row = rows(d, ring, t)
    rim, u, v, j, i = scales(xs, row)
    chance = paintkit.cell_random(i, j + 40, 5)

    # Each scale takes its tone partly from its own middle, so that the edge of the back follows the scales.
    girth = np.interp(d, [16, 36, 57, 72, 82], [20.0, 26.5, 20.0, 11.0, 9.5])
    tone = np.clip(t - 0.6 * (row - j) * np.interp(d, *ROW) / girth, 0, 1) + 0.014 * (chance - 0.5)
    tone = np.where(t < 0.05, t, tone)
    colour, dark = ramp(tone, *PLATE), ramp(tone, *NET)
    # greenish gold in large soft patches over the upper flank, a breath of rose above the belly
    colour = mix(colour, (226, 222, 138), 0.40 * step(0.20, 0.28, t) * step(0.62, 0.40, t) * np.interp(noise(d * 0.11, t * 3, 8), [0.25, 0.7], [0.3, 1.0]))
    colour = mix(colour, (252, 222, 210), 0.30 * step(0.62, 0.72, t) * step(0.92, 0.80, t) * noise(d * 0.12 + 3, t * 4, 19))
    # Each scale is a bright plate that darkens where it comes out from under the others, with a fine edge.
    colour *= (1 + 0.06 * (chance - 0.5) * step(1.0, 0.8, t))[..., None]
    colour = mix(colour, (255, 252, 226), np.interp(t, [0.05, 0.2, 0.35, 0.8], [0.10, 0.22, 0.45, 0.40]) * step(0.35, 0.6, u) * step(0.45, 0.20, v))
    colour = mix(colour, dark, 0.22 * step(0.32, 0.05, u))
    colour = mix(colour, dark, np.interp(t, [0.1, 0.25, 0.4, 0.7], [0.60, 0.50, 0.34, 0.24]) * (rim <= 1.0))

    # The dusky band: violet grey, built from a dot on every scale in front, closing towards the tail.
    middle, half = np.interp(d, *BAND), np.interp(d, [18, 45, 72, 82], [3.0, 2.5, 1.7, 1.5])
    off = np.abs(h - 0.35 * (j - row) * -np.interp(d, *ROW) - middle) / half
    band = step(1.15, 0.65, off) * step(17.5, 24, d) * step(83.0, 81.0, d)
    colour = mix(colour, (232, 206, 112), 0.55 * np.exp(-((h - middle - half - 0.5) / 0.55) ** 2) * step(22, 32, d) * step(82, 76, d))
    colour = mix(colour, (100, 92, 108), band * np.interp(d, [18, 32, 48, 66, 80], [0.34, 0.46, 0.60, 0.72, 0.78]))
    dots = (u > 0.05) & (u < 0.55) & (v < 0.26) & (j < 0)
    colour = mix(colour, (58, 50, 64), dots * step(1.9, 0.9, off) * step(18, 21, d) * step(82, 78, d) * np.interp(d, [20, 45, 80], [0.50, 0.46, 0.30]))

    # The seam: on each scale of the lateral line a dark stitch above and one below the pale pore.
    away = np.abs(row * np.interp(d, *ROW) * DENSITY * U)
    seam = step(17.0, 18.5, d) * step(82, 74, d)
    colour = mix(colour, (252, 249, 232), 0.75 * seam * (away < 3.9))
    second = COLUMNS[0][0] * COLUMNS[0][1]
    place = xs - np.floor(LAYOUT["skin"][0] + FIRST_SCALE * U * DENSITY)
    size = np.where(place < second, COLUMNS[0][1], COLUMNS[1][1])
    along = np.where(place < second, place, place - second) % size
    colour = mix(colour, (38, 34, 38), seam * np.interp(d, [20, 60, 80], [0.92, 0.85, 0.5]) * (away >= 1.0) * (away < 3.0) * (along < size - 3))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.04, 0.12, 0.30, 0.50, 0.68, 0.84, 0.93, 1.0], [0.88, 0.96, 1.0, 1.02, 1.02, 1.0, 0.975, 0.98, 1.0])[..., None]
    colour *= (1 + 0.03 * (noise(d * 0.3, t * 7, 1) - 0.5))[..., None]
    # the scales on the root of the tail turn towards the light behind; without this they would stand out as a pale patch
    colour *= (1 - np.interp(t, [0.25, 0.5], [0.0, 0.17]) * step(FIRST_CAUDAL - 0.05, FIRST_CAUDAL + 0.05, ring))[..., None]
    # a dark line where the dorsal fin stands on the body
    colour *= (1 - 0.18 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END))[..., None]
    # shadow behind the gill cover, and orange skin at the roots of pectoral, pelvic and anal fin
    colour *= (1 - 0.30 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 1.4) * (k < 5.6))[..., None]
    colour = mix(colour, (255, 158, 74), 0.85 * step(1.0, 0.65, np.hypot((d - 19.8) / 1.5, (h + 7.3) / 1.5)))
    colour = mix(colour, (255, 190, 120), 0.65 * step(1.15, 0.5, np.hypot((d - 38.0) / 1.9, (x / U - 2.1) / 1.1)) * (h < -9))
    colour = mix(colour, (255, 178, 98), 0.80 * step(1.5, 0.3, h - bot(d)) * step(52.5, 54.5, d) * step(66, 59, d))
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t), colour)


def paint_head(h, d, k, ring, t):
    """Smooth and without scales: an olive crown, cheek and gill cover like polished silver."""
    fleck = noise(d * 0.6, t * 13, 2)
    head = ramp(k + 0.20 * (fleck - 0.5), *HEAD)
    head *= (1 + 0.05 * (noise(d * 0.8, t * 15, 3) - 0.5))[..., None]
    # dark pigment on the crown, in small clusters
    cluster = paintkit.cell_random(np.floor(d * 4.6 / 2), np.floor(t * 60), 21) + 0.6 * (noise(d * 0.9, t * 22, 23) - 0.5)
    head = mix(head, (62, 56, 32), 0.30 * (cluster > 0.80) * step(2.0, 1.7, k))
    head = mix(head, (188, 172, 98), 0.22 * (cluster < 0.10) * step(2.1, 1.8, k))
    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle, which swings forward below.
    heights = [-6.4, -5.6, -4.4, -2.6, -0.4, 2.6]
    lengths = [8.4, 9.8, 11.0, 11.7, 12.0, 11.8]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 3.8)
    cheek = ~behind & (d > 3.6) & (h < 2.6)
    head *= (1 - cheek * sides * 0.12 * step(1.0, 0.1, crease))[..., None]
    head = mix(head, (255, 255, 250), 0.80 * behind * sides * step(0.15, 0.5, crease) * step(2.4, 0.9, crease) * step(3.4, 2.2, h))
    # mother-of-pearl: gold above, a cool breath below, in clear patches
    sheen = np.round(step(0.35, 0.75, noise(d * 0.45, h * 0.5, 4)) * 3) / 3
    head = mix(head, (206, 220, 214), 0.40 * step(1.6, 0.0, h) * sheen * sides * (d > 3.6))
    head = mix(head, (232, 208, 120), 0.50 * np.exp(-((h - 2.7) / 1.0) ** 2) * step(9.6, 11.6, d) * sides)
    head = mix(head, (112, 100, 92), 0.26 * step(1.1, 0.8, np.hypot((d - 14.2) / 1.5, (h - 1.3) / 1.7)))     # the dusky spot where the band runs on over the gill cover
    head = mix(head, (134, 128, 104), 0.50 * sides * (crease < 0.16) * step(3.4, 2.4, h))
    # seam between gill cover and the bone below it, a dark free edge as in life
    seam, _ = paintkit.polyline_distance(d, h, [(11.0, -4.6), (13.6, -5.6), (17.2, -5.0)])
    head = mix(head, (170, 164, 146), 0.60 * (seam < 0.16) * sides)
    head = mix(head, (122, 108, 78), 0.62 * (ring > GILL_RING - 0.09) * (k > 1.6) * (k < 4.0))
    head = mix(head, (236, 230, 206), 0.60 * (ring <= GILL_RING - 0.09) * (ring > GILL_RING - 0.20) * (k > 2.2) * (k < 5.7))

    # The small mouth: a dusky snout above it, thin lips, a nostril in front of the eye.
    cleft = mouth(d)
    head = mix(head, (112, 102, 62), 0.75 * step(3.9, 1.6, d) * step(cleft + 0.6, cleft + 1.4, h))
    lip = ring <= CORNER_RING + 0.08     # the lips follow the lower edge of the upper jaw, which is point 3 of its rings
    above = (WIDEST - k) * np.interp(ring, [0, CORNER_RING], [0.5, 3.6])
    head = mix(head, (206, 196, 168), 0.75 * lip * (above < 1.2) * (k < 3.1))
    head = mix(head, (62, 54, 42), 0.80 * lip * (above < 0.6) * (k < 3.1))
    return mix(head, (46, 42, 28), 0.80 * (np.hypot((d - 2.9) / 0.36, (h - 1.6) / 0.27) < 1))


def paint_jaw(attrs):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(206, 198, 172), (228, 223, 204), (244, 241, 230), (252, 250, 244), (254, 252, 247)])
    colour = mix(colour, (118, 106, 74), 0.80 * step(2.2, 1.3, d))    # the dusky tip
    return mix(colour, (84, 74, 60), 0.75 * (k < 1.16))


def paint_eye(attrs):
    """Large: a black round pupil in a thin golden ring, the iris silver with gold, dusky olive above, with one
    highlight; around it the raised rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.4, 0.25, 0.65, 0.95], [(250, 248, 232), (244, 240, 214), (222, 212, 160), (172, 156, 94), (112, 100, 56)])
    colour = mix(colour, (150, 142, 108), 0.45 * step(0.74, 0.94, radius))
    colour = np.where((radius < 0.57)[..., None], (246, 216, 112), colour)
    colour = np.where((radius < 0.47)[..., None], (13, 12, 14), colour)
    colour = np.where((radius > 0.95)[..., None], (134, 125, 90), colour)
    rim = ramp(b, [-1.3, -0.4, 0.3, 0.8, 1.2], [(246, 244, 232), (232, 228, 208), (196, 188, 148), (128, 118, 72), (98, 89, 52)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.20)) < 0.10)[..., None], (252, 252, 248), colour)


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
    """Clear, with a yellowish olive tint and a darker front edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.8, 1.0], [(198, 182, 124), (226, 218, 172), (226, 222, 190), (202, 199, 172)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.14 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (126, 116, 82), 0.58, branch=0.60, first=2)
    return mix(colour, (112, 100, 66), 0.75 * ((m.ray < 1.0 / DENSITY) & (m.cell + m.across < 2.4))), cut(m, first=2)


def paint_anal(m):
    """Orange at the root, strongest in front, clear and yellowish beyond."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(236, 222, 176), (232, 224, 186), (222, 218, 192), (204, 202, 182)])
    colour = mix(colour, (255, 156, 62), 0.90 * step(np.interp(m.position, [0, 1], [0.52, 0.22]), 0.08, m.along) * np.interp(m.position, [0, 0.6, 1], [1, 0.85, 0.35]))
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (166, 150, 104), 0.50, branch=0.60, first=2)
    return mix(colour, (246, 236, 206), 0.60 * ((m.ray < 1.0 / DENSITY) & (m.cell + m.across < 2.4))), cut(m, first=2)


def paint_pelvic(m):
    """Clear, orange at the root. This sheet faces upwards and gets more light than the flank."""
    colour = ramp(m.along, [0.0, 0.22, 0.45, 1.0], [(238, 122, 36), (230, 148, 72), (200, 188, 152), (190, 188, 168)])
    colour *= (1 + 0.05 * (noise(m.position * 24, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (150, 136, 100), 0.42, branch=0.60, first=1)
    return 0.92 * mix(colour, (218, 206, 170), 0.55 * ((m.ray < 1.0 / DENSITY) & (m.cell == 0) & (m.along > 0.3))), cut(m, 0.03)


def paint_pectoral(m):
    """Clear and yellowish, bright orange at the root, with a dusky front ray."""
    colour = ramp(m.along, [0.0, 0.13, 0.30, 1.0], [(236, 104, 24), (232, 130, 48), (196, 182, 134), (180, 176, 150)])
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (146, 134, 96), 0.36, branch=0.60, first=1)
    return mix(colour, (124, 110, 72), 0.65 * ((m.ray < 1.0 / DENSITY) & (m.cell + m.across < 0.5) & (m.along > 0.2))), cut(m, 0.03)


def paint_caudal(m):
    """Yellowish olive at the root, clear grey towards a slightly dusky edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 0.9, 1.0], [(214, 198, 130), (226, 214, 158), (224, 220, 184), (204, 201, 176), (170, 167, 146)])
    colour *= (1 + 0.06 * (noise(m.position * 36, m.along * 6, 13) - 0.5))[..., None]
    colour = rays_of(m, colour, (140, 128, 86), 0.50, branch=0.50)
    return mix(colour, (128, 118, 82), 0.50 * step(0.88, 0.97, np.abs(m.position * 2 - 1))), cut(m)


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
    for name, plain in (("mouth", (176, 140, 124)), ("gills", (110, 88, 72))):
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

    # Hovering below the surface, never quite still: the tail keeps working while the pectoral fins scull in turn.
    idle = animkit.Clip(2.0, 60)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.0, 50), ("tail", 3.8, 100), ("caudal_fin", 5.4, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-9 + 13 * animkit.sine(phase, 5, l)), s * 7 * animkit.sine(phase, 5, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-5 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.015 * animkit.sine(phase, 1, 30), 0))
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
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 13, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 9, sign * 6))
    fold_dorsal(dart, 24, 0.012)
    dart.hold("anal_fin", "position", (0, 0.020, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 5.3 * U - SNOUT - AXIS * U + 0.09 * max(0.0, -curl(phase)), 0))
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
