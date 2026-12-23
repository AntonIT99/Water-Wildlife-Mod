"""Common bleak (Alburnus alburnus): model, texture and animations.

    python tools/species/common_bleak.py            writes the three asset files
    python tools/species/common_bleak.py --layout   writes a texture that shows the layout instead

An adult of 14 cm total length at real size: 16 units to the block, so 2.24 units from the lower jaw
to the tips of the tail. Lengths `d` behind the tip of the lower jaw and heights `h` above it are given
in percent of the total length, as measured from a photograph of a fresh fish exactly from the side with
every fin spread, and checked against a living one beside a ruler; the belly is at y = 0.2. The back is
almost straight and the belly hangs below it, so the mouth lies near the top of the head and opens
steeply upwards. The body is 19 % deep and 9 % wide, the pelvic fins stand at 36 %, the dorsal fin begins
far behind them at 47 %, just before the long anal fin, and the belly between those fins is a sharp keel.

It swims in large shoals, so it gets few faces. They are spent on the round flank, the keel and the
outline of the fins; scales, gill cover and lateral line are painted. The lateral line has 50 scales, of
45 to 55 in life.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "common_bleak"
WIDTH, HEIGHT = 512, 256
LENGTH = 2.24
U = LENGTH / 100            # one percent of the length
DENSITY = 4.6 / U           # texels per unit: a texel is 0.3 mm of fish
EYE_DENSITY = 7.6 / U
SNOUT = 0.565


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.7, -0.6, 1.05),
    (0.9, 1.4, -1.8, 1.60),
    (3.2, 2.2, -4.5, 2.60),
    (6.2, 2.7, -6.9, 3.25),
    (11.0, 2.9, -9.8, 3.85),
    (16.0, 3.0, -12.3, 4.25),
    (20.0, 3.1, -13.9, 4.45),
    (25.0, 3.1, -15.2, 4.60),
    (30.0, 3.1, -16.0, 4.65),
    (36.0, 3.1, -16.3, 4.60),
    (41.0, 3.0, -16.0, 4.45),
    (46.5, 2.7, -15.4, 4.15),
    (52.5, 1.9, -14.3, 3.70),
    (58.0, 1.0, -12.6, 3.15),
    (65.0, -0.2, -10.5, 2.45),
    (72.5, -1.6, -9.2, 1.75),
    (77.0, -2.3, -9.1, 1.35),
    (81.5, -2.4, -9.4, 1.05),
    (85.0, -2.2, -9.6, 0.90),
])
MOUTH_CORNER = 3.2
UPPER_JAW = 0.9                   # the lower jaw reaches this far beyond the upper one
JOINTS = (46.5, 72.5, 81.0)       # body | rear | tail | caudal fin; the dorsal fin stands on the rear, so its joint lies before it
AXIS = -5.9                       # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The back is broad and round, the flank
# flat; the widest point lies low, so that the silver leans back and catches light from above.
BODY_SHAPE = [(0.34, 0.028), (0.61, 0.105), (0.78, 0.245), (1.00, 0.66), (0.95, 0.82), (0.58, 0.950)]
# behind the pelvic fins the flanks meet below in an edge
KEEL_SHAPE = [(0.35, 0.032), (0.62, 0.115), (0.79, 0.255), (1.00, 0.63), (0.82, 0.79), (0.38, 0.920)]
TAIL_SHAPE = [(0.62, 0.080), (0.62, 0.080), (0.94, 0.280), (1.00, 0.54), (0.76, 0.86), (0.76, 0.860)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.004, 0.012, 0.015, 0.010, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: short, and rising steeply to the tip of the lower jaw."""
    return 0.5 - d * 3.1 / MOUTH_CORNER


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
    back = np.interp(d, [0.0, MOUTH_CORNER], [0.012, 0.0]) * ring[:, 0] / half_width(d)
    ring[:, 2] += back
    ring[:, 1] += back * (mouth(1) - mouth(0))      # along the steep line of the mouth, or the jaws would overlap
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.001, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.98, y(m), z(d)), middle, middle, middle], d)


def rings():
    # The crown is flat and the eye reaches almost up to it: point 3, where the cheek ends above, lies high.
    corner = section(MOUTH_CORNER, [(0.42, 0.015), (0.77, 0.055), (0.96, 0.150), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([11.0, 11.0, 11.0, 11.0, 11.0, 10.6, 9.2, 7.8], [(0.38, 0.015), (0.72, 0.060), (0.93, 0.150), (1.0, 0.66), (0.86, 0.83), (0.46, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    at = 6.4
    eye = section([at, at, at, at, at, 6.2, 5.7, 5.1], [(0.40, 0.015), (0.75, 0.055), (0.96, 0.15), (1.0, 0.7), (0.87, 0.84), (0.46, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (11.0 - MOUTH_CORNER)
    gill = section([14.4, 14.4, 14.7, 15.6, 16.8, 16.2, 13.8, 11.4], [(0.36, 0.022), (0.68, 0.085), (0.88, 0.210), (1.0, 0.59), (0.93, 0.79), (0.54, 0.945)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.003, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.97
    fork[:, 2] += np.array([2.4, 2.8, 2.8, 3.3, 3.3, 2.8, 2.8, 2.4]) * U
    return [
        snout(UPPER_JAW, [(0.50, 0.08), (0.84, 0.28), (0.99, 0.62)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 24.0, 22.0], BODY_SHAPE),
        section(36.0, BODY_SHAPE),
        section(JOINTS[0], KEEL_SHAPE),
        section(58.0, KEEL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 4, 8, 10, 11
EYE = dict(d=6.5, h=-0.75, radius=2.5 * U)
EYE_RIM = 1.06   # the eye itself ends here
SOCKET = 1.22    # and the raised rim of the socket here
EYE_SIZE = 2 * int(np.ceil(EYE["radius"] * SOCKET * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (400, 2), "dorsal": (2, 134), "anal": (80, 134), "pectoral": (196, 134), "pelvic": (286, 134),
          "eye": (350, 134), "jaw": (404, 134), "mouth": (440, 134), "gills": (450, 134)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 47.3, 56.6
ANAL_START, ANAL_END = 53.0, 71.5


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


# Free edges of dorsal and anal fin, from the tip of the longest ray to that of the last: the anal fin's is hollow.
DORSAL_EDGE = [(55.4, 11.0), (56.7, 10.6), (57.5, 8.8), (57.9, 7.0), (58.3, 5.4), (58.9, 3.8), (59.7, 2.4)]
ANAL_EDGE = [(59.2, -20.8), (60.9, -20.4), (62.1, -18.4), (63.6, -15.8), (65.4, -13.7), (67.6, -12.1), (70.0, -10.9), (72.4, -10.0), (74.6, -9.5)]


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
    # Short, high and far back.
    bases = np.concatenate([[DORSAL_START, 48.2], np.linspace(49.0, DORSAL_END, 9)])
    dorsal = between(bases, edge(DORSAL_EDGE, 9))
    # Long, 18 rays, high in front only.
    bases = np.concatenate([[ANAL_START, 53.8], np.linspace(54.7, ANAL_END, 16)])
    anal = between(bases, edge(ANAL_EDGE, 16), down=True)

    # Tail fin: deeply forked, both lobes pointed, the lower one longer and hanging lower.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.94, 1.0]
    far = np.interp(np.abs(spread), share, [90.0, 90.7, 92.8, 95.3, 97.5, 99.2, 100.0, 99.4])
    wide = np.interp(np.abs(spread), share, [0, 0.8, 2.5, 4.6, 6.6, 8.2, 9.2, 9.6])
    caudal = [(((81.4 + 0.8 * (1 - abs(t))) * U, y(AXIS + 3.4 * t)), ((d - 0.9 * max(t, 0)) * U, y(AXIS + np.sign(t) * w * (1.16 if t < 0 else 0.93)))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []      # long and pointed
    for t in np.linspace(1, -1, 12):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [4.0, 5.8, 8.2, 10.8, 13.2, 14.8, 14.6]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-24, -9, 1]))
        base = np.array([0.3 * t, 1.1 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(7.6, 2.6), (10.2, 2.7), (10.2, 1.6), (9.6, 0.5), (8.8, -0.5), (7.8, -1.4), (6.6, -2.1), (5.4, -2.6), (4.4, -2.9)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.15, -1.15, 9), pelvic_tips)]
    more = dict(pad=0.013, embed=0.030)
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 10], **more),
        "anal": Fin(anal, [0, 2, 6, 11, 17], **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], pad=0.013, embed=0.06),
        "pectoral": Fin(pectoral, [0, 4, 11], **more),
        "pelvic": Fin(pelvic, [0, 2, 5, 8], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([3.85 * U, y(-8.6), z(17.3)])
PECTORAL_ALONG = unit([0.34, -0.24, 0.91])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.55 * U, y(-15.7), z(36.3)])
PELVIC_ALONG = unit([0.26, -0.46, 0.85])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(AXIS)), 0))
    body = model.bone("body", "root", (0, float(y(AXIS)), float(z(37))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(-2.8)), float(z(3.5))))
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
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.70, 0.90, 1) + centre - (0, 0, 0.022 + 0.40 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        chosen = [0, 1, 3, 4, 5, 7] if index == FIRST_REAR else [0, 1, 4, 5, 7]     # fewer facets are enough where hardly anybody looks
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
    def jaw_ring(d, scale=1.0, tongue=0.010):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below], d)
    chin = Loft([jaw_ring(0.0, 0.97, tongue=0.001), jaw_ring(3.5, 1.012) - (0, 0.0015, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-1.9), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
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
    return model, parts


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

    foot, dome = circle(SOCKET, -0.004), circle(0.80, 0.015)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.010)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The silver is painted almost white: a flank that faces east or west shows little more than half of it.
# The blue-green back ends in a sharp edge; below it the silver shimmers green and blue, then turns almost white.
# From the back to the belly: the scales themselves, and the net of their edges, which is faint on the silver.
PLATE = ([0.00, 0.07, 0.135, 0.175, 0.205, 0.25, 0.36, 0.58, 0.78, 1.00],
         [(50, 64, 60), (57, 76, 70), (67, 90, 82), (88, 118, 107), (196, 220, 211), (234, 246, 242), (243, 251, 249), (250, 253, 255), (253, 254, 255), (255, 255, 253)])
NET = ([0.00, 0.07, 0.135, 0.175, 0.205, 0.25, 0.36, 0.58, 0.78, 1.00],
       [(30, 40, 39), (33, 45, 43), (37, 52, 49), (46, 65, 60), (112, 138, 130), (160, 182, 177), (164, 182, 180), (190, 202, 206), (222, 229, 231), (244, 246, 246)])
# On the head by the corners of the rings instead of by girth: the dark crown ends right above the eye.
HEAD = ([0.0, 1.0, 2.0, 2.6, 2.9, 3.15, 3.6, 5.0, 7.0],
        [(48, 62, 57), (53, 70, 63), (64, 83, 73), (84, 106, 92), (140, 164, 150), (222, 233, 226), (246, 251, 251), (252, 254, 254), (255, 255, 253)])
# It drops steeply behind the gill cover and runs low along the belly, as in all bleaks.
LATERAL_LINE = ([15.0, 17.0, 20.0, 24.0, 29.0, 36.0, 44.0, 52.0, 60.0, 68.0, 76.0, 84.0],
                [-0.2, -2.0, -5.0, -7.4, -8.9, -9.7, -9.6, -8.9, -7.8, -6.7, -6.0, -5.9])
FIRST_SCALE = 15.0                              # where the columns of scales are counted from
COLUMNS = ((38, 6), (16, 5))                    # scales along it and their length in texels, shorter towards the tail
ROW = ([16, 36, 57, 72, 82], [1.75, 1.90, 1.60, 1.20, 1.10])   # distance of the rows of scales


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

    # Each scale takes its tone mostly from its own middle, so that the edge of the back follows the scales.
    girth = np.interp(d, [16, 36, 57, 72, 82], [18.5, 23.0, 17.0, 10.0, 8.5])
    tone = np.clip(t - 0.7 * (row - j) * np.interp(d, *ROW) / girth, 0, 1) + 0.016 * (chance - 0.5)
    tone = np.where(t < 0.05, t, tone)
    colour, dark = ramp(tone, *PLATE), ramp(tone, *NET)
    back = step(0.21, 0.17, tone)
    # the back is metallic: blue in one patch, green in the next
    colour = mix(colour, colour * (0.84, 0.98, 1.20), 0.8 * back * step(0.45, 0.75, noise(d * 0.14, t * 5, 9)))
    colour = mix(colour, (126, 160, 154), 0.38 * back * step(0.03, 0.08, t) * step(0.35, 0.55, u) * step(0.50, 0.20, v) * (0.4 + 0.6 * chance))
    # the shimmer below its edge: green, and lower down a breath of blue and of mother-of-pearl, in large soft patches
    colour = mix(colour, (172, 236, 214), 0.42 * step(0.20, 0.25, t) * step(0.44, 0.30, t) * np.interp(noise(d * 0.11, t * 3, 8), [0.25, 0.7], [0.35, 1.0]))
    colour = mix(colour, (200, 230, 252), 0.45 * step(0.34, 0.46, t) * step(0.80, 0.62, t) * np.interp(noise(d * 0.13 + 3, t * 4, 19), [0.35, 0.7], [0, 1]))
    # Each scale is a bright plate that darkens where it comes out from under the others, with a fine edge.
    colour *= (1 + 0.07 * (chance - 0.5) * step(1.0, 0.8, t))[..., None]
    colour = mix(colour, (255, 255, 255), 0.75 * step(0.30, 0.55, u) * step(0.45, 0.20, v) * step(0.22, 0.32, t))
    colour = mix(colour, dark, 0.20 * step(0.32, 0.05, u))
    colour = mix(colour, dark, np.interp(t, [0.1, 0.25, 0.4, 0.7], [0.62, 0.50, 0.40, 0.34]) * (rim <= 1.0))
    # lateral line: a slightly darker dash on each scale of its row
    on_line = (np.abs(row * np.interp(d, *ROW)) < 0.24) & (j == 0) & (d > 17) & (d < 81)
    colour = mix(colour, (120, 138, 138), 0.38 * on_line * (rim > 1.0) * (rim < 4.0))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.04, 0.12, 0.30, 0.50, 0.68, 0.84, 0.93, 1.0], [0.88, 0.96, 1.0, 1.02, 1.02, 1.0, 0.975, 0.98, 1.0])[..., None]
    colour *= (1 + 0.03 * (noise(d * 0.3, t * 7, 1) - 0.5))[..., None]
    # the scales on the root of the tail turn towards the light behind; without this they would stand out as a pale patch
    colour *= (1 - 0.17 * step(FIRST_CAUDAL - 0.05, FIRST_CAUDAL + 0.05, ring))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.18 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.08 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover, and the faintly orange skin at the root of the pectoral fin
    colour *= (1 - 0.30 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.6))[..., None]
    colour = mix(colour, (240, 214, 176), 0.45 * step(1.1, 0.7, np.hypot((d - 17.4) / 1.3, (h + 8.5) / 1.4)))
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t), colour)


def paint_head(h, d, k, ring, t):
    """Smooth and without scales: a green-grey crown, cheek and gill cover like polished silver."""
    fleck = noise(d * 0.6, t * 13, 2)
    head = ramp(k + 0.25 * (fleck - 0.5), *HEAD)
    head *= (1 + 0.05 * (noise(d * 0.8, t * 15, 3) - 0.5))[..., None]
    sides = step(0.93, 0.82, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle, which swings forward below.
    heights = [-8.6, -7.6, -6.2, -4.4, -2.0, 0.6]
    lengths = [8.4, 9.6, 10.4, 10.8, 11.0, 10.9]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 1.6)
    cheek = ~behind & (d > 3.6) & (h < 1)
    head *= (1 - cheek * sides * 0.12 * step(1.0, 0.1, crease))[..., None]
    head = mix(head, (255, 255, 255), 0.80 * behind * sides * step(0.15, 0.5, crease) * step(2.2, 0.9, crease) * step(1.4, 0.4, h))
    # mother-of-pearl: blue and green, in clear patches
    sheen = np.round(step(0.35, 0.75, noise(d * 0.45, h * 0.5, 4)) * 3) / 3
    head = mix(head, (186, 222, 238), 0.48 * step(1.0, -0.6, h) * sheen * sides * (d > 3.6))
    head = mix(head, (188, 232, 206), 0.50 * np.exp(-((h - 0.6) / 0.9) ** 2) * step(10.4, 11.6, d) * sides)
    head = mix(head, (118, 134, 130), 0.48 * sides * (crease < 0.16) * step(1.0, 0.2, h))
    # seam between gill cover and the bone below it, pale skin along the free edge with a fine line before it
    seam, _ = paintkit.polyline_distance(d, h, [(10.2, -6.2), (12.6, -6.9), (15.6, -6.0)])
    head = mix(head, (150, 166, 164), 0.60 * (seam < 0.16) * sides)
    head = mix(head, (234, 240, 236), 0.60 * (ring > GILL_RING - 0.13) * (k > 3.0) * (k < 6.7))
    head = mix(head, (126, 142, 138), 0.45 * (np.abs(ring - GILL_RING + 0.18) < 0.035) * (k > 3.0) * (k < 6.5))

    # The short mouth: a dusky snout above it, thin lips, a nostril in front of the eye.
    cleft = mouth(d)
    head = mix(head, (84, 104, 96), 0.80 * step(3.9, 1.6, d) * step(cleft + 0.5, cleft + 1.3, h))
    lip = ring <= CORNER_RING + 0.08     # the lips follow the lower edge of the upper jaw, which is point 4 of its rings
    above = (4 - k) * np.interp(ring, [0, CORNER_RING], [0.7, 3.8])
    head = mix(head, (196, 200, 190), 0.75 * lip * (above < 1.4) * (k < 4.1))
    head = mix(head, (58, 62, 60), 0.85 * lip * (above < 0.75) * (k < 4.1))
    return mix(head, (30, 42, 40), 0.80 * (np.hypot((d - 3.3) / 0.36, (h - 1.25) / 0.25) < 1))


def paint_jaw(attrs):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(186, 188, 178), (218, 224, 220), (240, 245, 244), (251, 253, 252), (253, 254, 252)])
    colour = mix(colour, (96, 110, 104), 0.80 * step(1.5, 0.3, d))    # the dusky tip
    return mix(colour, (76, 78, 74), 0.75 * (k < 1.16))


def paint_eye(attrs):
    """Very large and silver: a black round pupil in a thin bright ring, the iris dusky above, with one
    highlight; around it the raised rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.4, 0.25, 0.65, 0.95], [(255, 255, 255), (252, 254, 252), (240, 244, 236), (190, 196, 172), (122, 132, 112)])
    colour = mix(colour, (176, 184, 176), 0.40 * step(0.74, 0.94, radius))
    colour = np.where((radius < 0.55)[..., None], (255, 250, 214), colour)
    colour = np.where((radius < 0.46)[..., None], (11, 13, 17), colour)
    colour = np.where((radius > 0.95)[..., None], (118, 132, 128), colour)
    rim = ramp(b, [-1.3, -0.4, 0.3, 0.8, 1.2], [(242, 248, 248), (224, 232, 230), (170, 184, 176), (84, 108, 98), (56, 82, 76)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.20)) < 0.10)[..., None], (250, 252, 252), colour)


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
    """Colourless grey with a darker front edge and tip."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(182, 192, 180), (206, 214, 206), (200, 209, 204), (172, 183, 180)])
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.14 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (120, 132, 126), 0.58, branch=0.60, first=2)
    return mix(colour, (104, 116, 110), 0.75 * ((m.ray < 1.0 / DENSITY) & (m.cell + m.across < 2.4))), cut(m, first=2)


def paint_anal(m):
    """Clear and whitish, a little greyer towards the edge."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(232, 238, 236), (226, 233, 231), (216, 224, 223), (196, 206, 206)])
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (166, 178, 178), 0.52, branch=0.60, first=2)
    return mix(colour, (244, 248, 247), 0.70 * ((m.ray < 1.0 / DENSITY) & (m.cell + m.across < 2.4))), cut(m, first=2)


def paint_pelvic(m):
    """Clear, with a breath of orange at the root. This sheet faces upwards and gets more light than the flank."""
    colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(196, 182, 160), (192, 190, 180), (190, 196, 194), (180, 188, 188)])
    colour *= (1 + 0.05 * (noise(m.position * 24, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (146, 154, 152), 0.48, branch=0.60, first=1)
    return 0.92 * mix(colour, (212, 216, 212), 0.70 * ((m.ray < 1.0 / DENSITY) & (m.cell == 0))), cut(m, 0.03)


def paint_pectoral(m):
    """Clear grey, faintly orange at the root, with a dusky front ray."""
    colour = ramp(m.along, [0.0, 0.14, 0.40, 1.0], [(196, 174, 140), (188, 182, 162), (182, 188, 180), (170, 180, 178)])
    colour *= (1 + 0.05 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (140, 150, 144), 0.36, branch=0.60, first=1)
    return mix(colour, (112, 122, 114), 0.65 * ((m.ray < 1.0 / DENSITY) & (m.cell + m.across < 0.5))), cut(m, 0.03)


def paint_caudal(m):
    """Grey with a dusky rear edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 0.9, 1.0], [(196, 205, 190), (206, 215, 202), (198, 208, 200), (168, 180, 175), (128, 142, 140)])
    colour *= (1 + 0.06 * (noise(m.position * 36, m.along * 6, 13) - 0.5))[..., None]
    colour = rays_of(m, colour, (132, 146, 138), 0.52, branch=0.50)
    return mix(colour, (112, 126, 120), 0.55 * step(0.88, 0.97, np.abs(m.position * 2 - 1))), cut(m)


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
    for name, plain in (("mouth", (150, 146, 136)), ("gills", (104, 112, 108))):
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
    idle.track("root", "position", lambda phase: (0, 0.020 * animkit.sine(phase, 1, 30), 0))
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
    fold_dorsal(dart, 22, 0.014)
    dart.hold("anal_fin", "position", (0, 0.028, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 4.7 * U - SNOUT - AXIS * U + 0.13 * max(0.0, -curl(phase)), 0))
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
