"""Gudgeon (Gobio gobio): model, texture and animations.

    python tools/species/gudgeon.py            writes the three asset files
    python tools/species/gudgeon.py --layout   writes a texture that shows the layout instead

An adult of 12 cm total length at real size: 16 units to the block, so 1.92 units from the snout to
the tips of the tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in
percent of the total length, as measured from photographs of living fish exactly from the side; the
belly is at y = 0.2. The scales end at 84.5 %, the body is 17 % deep and 13 % wide: a round, slender
spindle with an almost flat belly, a long blunt snout above a small mouth, and one barbel at each corner
of that mouth. The dorsal fin begins at 41 %, a little before the pelvic fins at 44 %.

It is small and lives in groups, so it gets few faces. They are spent on the round cross-section, the
snout and the outline of the fins; scales, gill cover and lateral line are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "gudgeon"
WIDTH, HEIGHT = 512, 256
LENGTH = 1.92
U = LENGTH / 100            # one percent of the length
DENSITY = 4 / U             # texels per unit: four to the percent, so a texel is 0.3 mm of fish
EYE_DENSITY = 270
SNOUT = 0.2 + 5.8 * U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 0.95, -2.90, 2.30),
    (1.5, 2.75, -3.80, 3.55),
    (4.4, 4.50, -4.60, 4.50),
    (7.0, 5.60, -4.95, 4.90),
    (10.6, 6.90, -5.20, 5.35),
    (16.0, 8.40, -5.55, 5.90),
    (20.0, 9.25, -5.70, 6.25),
    (24.0, 10.00, -5.80, 6.45),
    (29.0, 10.75, -5.80, 6.55),
    (35.0, 11.20, -5.75, 6.50),
    (40.8, 11.30, -5.55, 6.20),
    (49.0, 9.05, -5.20, 5.40),
    (57.0, 6.90, -4.80, 4.35),
    (64.0, 5.45, -4.15, 3.35),
    (71.0, 4.30, -3.60, 2.50),
    (78.0, 3.65, -3.35, 1.80),
    (82.0, 3.55, -3.45, 1.45),
    (86.0, 3.70, -3.60, 1.20),
])
MOUTH_CORNER = 4.4
JOINTS = (57.0, 71.0, 82.0)       # body | rear | tail | caudal fin; the dorsal fin ends just before the first
AXIS = 0.05                       # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Seven facets a side keep the body round
# under the game's one normal per face; the last one is level, for the fish rests on it.
BODY_SHAPE = [(0.37, 0.035), (0.70, 0.135), (0.92, 0.300), (1.00, 0.53), (0.91, 0.77), (0.60, 0.955)]
REAR_SHAPE = [(0.38, 0.040), (0.70, 0.145), (0.91, 0.310), (1.00, 0.52), (0.90, 0.74), (0.57, 0.930)]
TAIL_SHAPE = [(0.62, 0.080), (0.62, 0.080), (0.97, 0.310), (1.00, 0.52), (0.72, 0.89), (0.72, 0.890)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.003, 0.010, 0.012, 0.008, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: on the underside of the snout, slanting down to its corner."""
    return -2.0 - d * 1.35 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.88 * w, y(b + 0.42 * (m - b)), z(d)), (0.56 * w, y(b + 0.08 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [0.024, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.001, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.94, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.030), (0.77, 0.110), (0.97, 0.300), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek_at = 15.0
    cheek = section([cheek_at, cheek_at, cheek_at, cheek_at, cheek_at, 14.6, 13.0, 11.6], [(0.38, 0.030), (0.72, 0.105), (0.93, 0.230), (1.0, 0.66), (0.90, 0.84), (0.58, 0.965)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    at = 9.6
    eye = section([at, at, at, at, at, 9.4, 8.6, 7.8], [(0.40, 0.030), (0.74, 0.105), (0.95, 0.23), (1.0, 0.7), (0.90, 0.85), (0.57, 0.965)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (cheek_at - MOUTH_CORNER)
    gill = section([20.0, 20.0, 20.3, 21.6, 24.0, 23.2, 19.8, 16.4], [(0.37, 0.033), (0.70, 0.125), (0.91, 0.275), (1.0, 0.56), (0.92, 0.79), (0.60, 0.955)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.003, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.97
    fork[:, 2] += np.array([2.4, 2.8, 2.8, 3.4, 3.4, 2.8, 2.8, 2.4]) * U
    return [
        snout(0.0, [(0.45, 0.06), (0.82, 0.26), (1.00, 0.62)]),
        snout(1.5, [(0.44, 0.05), (0.80, 0.20), (1.00, 0.55)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 29.0, 27.0], BODY_SHAPE),
        section(40.8, BODY_SHAPE),
        section(49.0, BODY_SHAPE),
        section(JOINTS[0], REAR_SHAPE),
        section(64.0, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 10, 12, 13
EYE = dict(d=10.3, h=3.05, radius=2.55 * U)
EYE_RIM = 1.06   # the eye itself ends here
SOCKET = 1.26    # and the raised rim of the socket here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (358, 2), "eye": (446, 2), "jaw": (484, 2), "mouth": (486, 46), "gills": (496, 46), "barbel": (446, 50),
          "dorsal": (2, 142), "anal": (86, 142), "pectoral": (150, 142), "pelvic": (234, 142)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 41.2, 52.4
ANAL_START, ANAL_END = 60.6, 67.0


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # Short and high: two short rays lean on the longest, and the slightly hollow rear edge falls almost upright from its tip.
    bases = np.concatenate([[DORSAL_START, 42.0], np.linspace(42.9, DORSAL_END, 8)])
    dorsal = between(bases, [(45.6, 15.0), (50.8, 18.2), (55.0, 20.1), (55.6, 18.6), (55.5, 16.6), (55.4, 14.6), (55.4, 12.8), (55.6, 11.2), (56.0, 9.8), (56.6, 8.7)])
    bases = np.concatenate([[ANAL_START, 61.2], np.linspace(61.9, ANAL_END, 7)])
    anal = between(bases, [(63.4, -8.6), (66.0, -11.4), (68.0, -12.9), (69.3, -12.2), (69.8, -10.9), (70.2, -9.5), (70.5, -8.2), (70.9, -7.1), (71.5, -6.1)], down=True)

    # Tail fin: clearly forked, both lobes pointed, the lower one a little stronger.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.94, 1.0]
    far = np.interp(np.abs(spread), share, [92.4, 93.0, 94.6, 96.5, 98.2, 99.5, 100.2, 99.6])
    wide = np.interp(np.abs(spread), share, [0, 1.2, 3.1, 5.2, 7.1, 8.7, 9.7, 10.0])
    caudal = [(((82.6 + 0.8 * (1 - abs(t))) * U, y(AXIS + 3.1 * t)), (d * U, y(AXIS + np.sign(t) * w * (1.08 if t < 0 else 1.0)))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 12):  # a broad, rounded fan
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [7.0, 9.6, 12.2, 13.8, 14.6, 14.2, 12.6]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -9, 7]))
        base = np.array([0.3 * t, 1.35 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(8.8, 3.0), (11.0, 2.8), (11.6, 1.4), (11.4, -0.2), (10.4, -1.7), (8.8, -2.8), (6.8, -3.3)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.2, -1.2, 7), pelvic_tips)]
    more = dict(pad=0.012, embed=0.028)
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 9], **more),
        "anal": Fin(anal, [0, 2, 4, 8], **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], pad=0.012, embed=0.05),
        "pectoral": Fin(pectoral, [0, 3, 7, 11], pad=0.012, embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 6], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The fish stands on
# the bottom with them, so they are held low, far out to the sides and nearly level.
PECTORAL_ORIGIN = np.array([5.35 * U, y(-3.5), z(23.6)])
PECTORAL_ALONG = unit([0.72, -0.16, 0.66])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 0.74, -0.50]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.1 * U, y(-5.0), z(44.4)])
PELVIC_ALONG = unit([0.52, -0.26, 0.82])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, 0.74, -0.30]), PELVIC_ALONG))

# The right barbel from the corner of the mouth to its tip below the eye: length, distance from the middle,
# height, and its width there.
BARBEL = [(3.9, 4.0, -3.2, 1.25), (6.6, 5.1, -5.7, 0.95), (10.6, 5.5, -7.5, 0.50)]


def add_barbel(mesh, side, mirrored, stations=(0, 1, 2), wide=1.0):
    """One strip that lies aslant, so that it shows from the side as well as from above and in front."""
    points = np.array([(x * U, y(h), z(d)) for d, x, h, _ in BARBEL])
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    across = unit([0.62, 0.70, 0.35])
    left, middle, rows = LAYOUT["barbel"][0] + 2, LAYOUT["barbel"][1] + 4, []
    for i in stations:
        half = BARBEL[i][3] / 2 * U * wide
        rows.append([((points[i] + s * half * across) * (side, 1, 1), (left + arc[i] * DENSITY, middle + 2.5 * s), (arc[i] / arc[-1], s)) for s in (-1, 1)])
    for (a, b), (c, d) in zip(rows, rows[1:]):
        quad = [a, c, d, b]
        mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0.6, 0), island="barbel", attrs=[k for _, _, k in quad], mirrored=mirrored)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(2.0)), 0))
    body = model.bone("body", "root", (0, float(y(2.0)), float(z(38))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(-3.3)), float(z(4.7))))
    # The dorsal fin stands wholly on the stiff front part, before the first joint, and has to stay with it.
    model.bone("dorsal_fin_2", "body", (0, float(y(top(DORSAL_START))), float(z(DORSAL_START))))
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
        return 0.0, float(y((top(d) + max(bot(d), mouth(d) if d < MOUTH_CORNER else -99)) / 2)), float(z(d))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:     # palate and back of the mouth
            # a little inside the lips and the lower jaw, or its corners would show through the skin
            mesh.add([p * (0.90 if a else 1, 1, 1) + (0, 0.001 if j == WIDEST else 0.003, 0) for p, j, a in zip(points, (k, k, k + 1, k + 1), (i, 1, 1, i))], patch("mouth"), inside=(0, y(6), z(2)), island="mouth")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout.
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

    # Lower jaw: a wedge of its own that begins behind the tip of the snout, which hangs over it.
    def jaw_ring(d, scale=1.0, tongue=0.008, deep=1.0):
        lip, *below = chin_points(d, scale)
        below = [(px, lip[1] + deep * (py - lip[1]), pz) for px, py, pz in below]
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below], d)
    chin = Loft([jaw_ring(1.0, 0.80, tongue=0.001, deep=0.55), jaw_ring(4.7, 1.012) - (0, 0.0015, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-2.6), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)
    for side in (1, -1):
        add_barbel(body, side, mirrored=side < 0)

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
    for side in (1, -1):    # from afar one face is enough for a barbel, a little wider
        add_barbel(model.far["body"], side, mirrored=True, stations=(0, 2), wide=1.4)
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
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

# From the back to the belly, by the share of the girth: the scales themselves, and the net of their edges.
PLATE = ([0.00, 0.08, 0.16, 0.24, 0.33, 0.43, 0.52, 0.62, 0.78, 1.00],
         [(92, 75, 45), (106, 86, 50), (142, 114, 66), (192, 156, 92), (228, 194, 126), (232, 214, 178), (226, 222, 220), (238, 234, 230), (248, 243, 234), (252, 248, 240)])
NET = ([0.00, 0.08, 0.16, 0.24, 0.33, 0.43, 0.52, 0.62, 0.78, 1.00],
       [(44, 35, 21), (48, 38, 23), (58, 45, 27), (80, 61, 35), (116, 89, 54), (138, 122, 106), (152, 148, 156), (190, 184, 186), (232, 226, 218), (248, 244, 236)])
LATERAL_LINE = ([20.0, 24.0, 30.0, 37.0, 46.0, 55.0, 64.0, 72.0, 86.0],
                [3.0, 2.3, 1.6, 1.25, 1.0, 0.75, 0.5, 0.3, 0.1])
FIRST_SCALE = 20.0                              # where the columns of scales are counted from
COLUMNS = ((26, 6), (18, 5))                    # scales along it and their length in texels, shorter towards the tail
ROW = ([20, 40, 57, 72, 82], [2.0, 2.05, 1.75, 1.35, 1.25])   # distance of the rows of scales
# The row on the flank: place, half length and half height of each blotch, no two of them alike.
BLOTCHES = [(27.4, 2.0, 1.8), (34.8, 2.5, 2.0), (42.4, 2.0, 2.2), (50.0, 2.6, 2.1), (57.6, 2.1, 1.9), (64.8, 2.4, 1.8), (72.2, 2.1, 1.7), (79.8, 2.6, 2.1)]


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
    above = -row * np.interp(d, *ROW)           # height over the lateral line, measured round the body

    plate, net = ramp(t, *PLATE), ramp(t, *NET)
    plate *= (1 + 0.12 * (chance - 0.5) * step(1.0, 0.7, t))[..., None]
    # Each scale of the back and upper flank has a sandy glint before its rear edge.
    glint = step(0.15, 0.45, u) * step(0.50, 0.24, v) * step(0.60, 0.45, t)
    plate = mix(plate, mix(plate, (246, 224, 168), 0.50), 0.55 * glint)
    # The small dark spots of the back take whole scales, a few of them side by side.
    spots = step(0.52, 0.68, 0.6 * noise(i * 0.45, j * 0.7, 21) + 0.4 * chance) * step(0.38, 0.28, t)
    plate = mix(plate, (56, 43, 26), 0.66 * spots)
    # A golden stripe runs above the row of blotches.
    gold = np.exp(-((above - 3.0) / 0.75) ** 2) * step(20, 26, d) * step(84, 76, d) * (0.70 + 0.30 * noise(d * 0.35, 3, 9))
    plate = mix(plate, (255, 224, 112), 0.92 * gold)
    net = mix(net, (196, 152, 66), 0.75 * gold)
    # Silver with a cool sheen below it.
    sheen = step(0.44, 0.52, t) * step(0.74, 0.60, t) * (0.35 + 0.65 * noise(d * 0.25, t * 6, 8))
    plate = mix(plate, (206, 220, 244), 0.60 * sheen)

    edge = np.maximum(np.where(rim <= 1.0, 1.0, 0.0), 0.55 * step(0.30, 0.05, u))
    strength = np.interp(t, [0.0, 0.40, 0.55, 0.72, 0.85], [0.80, 0.80, 0.60, 0.40, 0.20])
    colour = mix(plate, net, strength * edge)
    # Along the lateral line lies a dusky violet band, and in it the row of blue-black blotches with ragged edges.
    band = step(2.0, 1.0, np.abs(above - 0.4)) * step(23, 29, d)
    colour = mix(colour, (132, 122, 146), np.interp(d, [24, 45, 70], [0.20, 0.24, 0.32]) * band)
    ragged = 0.60 * (noise(d * 0.9, above * 1.0, 17) - 0.5) + 0.30 * (chance - 0.5)
    blotch = np.zeros(d.shape)
    for at, long, tall in BLOTCHES:
        blotch = np.maximum(blotch, step(1.12, 0.66, np.hypot((d - at) / long, (above - 0.45) / tall) + ragged))
    ink = mix(np.zeros_like(colour) + (50, 52, 76), (76, 86, 122), 0.70 * step(0.15, 0.5, u) * step(0.50, 0.2, v))
    colour = mix(colour, ink, 0.90 * blotch)
    # lateral line: each of its scales has a dark mark above and below the pale pore
    pore = (j == 0) & (rim > 1.2) & (rim < 3.6) & (d > 23) & (d < 84)
    colour = mix(colour, (52, 46, 58), 0.62 * pore * (v > 0.17) * (v < 0.42) * (1 - blotch))
    colour = mix(colour, (212, 206, 204), 0.45 * pore * (v <= 0.17) * (1 - 0.85 * blotch))
    # fine dark specks below it
    speck = (paintkit.cell_random(i, j, 23) > 0.72) & (rim > 0.9) & (rim < 2.2) & (v < 0.24) & (above < -1.6) & (t < 0.80)
    colour = mix(colour, (168, 156, 150), 0.50 * speck)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.84, 0.93, 1.0], [0.90, 0.96, 1.0, 1.02, 1.0, 0.98, 0.95, 0.98, 1.0])[..., None]
    colour *= (1 + 0.06 * (noise(d * 0.3, t * 7, 1) - 0.5))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.20 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.08 * (t > 0.980) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover, and the orange-yellow skin at the root of the pectoral fin
    colour *= (1 - 0.40 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.6))[..., None]
    colour = mix(colour, (240, 186, 96), 0.70 * step(1.1, 0.75, np.hypot((d - 24.4) / 1.3, (h + 3.3) / 1.5)))
    # The scales run out on the root of the tail fin, whose colour they take on.
    ends = FIRST_CAUDAL - 0.10 + 0.32 * paintkit.cell_random(j, 7, 19)
    root = ramp(t, [0.0, 0.25, 0.45, 0.60, 1.0], [(120, 100, 62), (186, 154, 98), (128, 112, 100), (196, 178, 146), (206, 188, 152)])
    colour = mix(colour, root, 0.90 * step(ends, ends + 0.22, ring) * (1 - 0.6 * blotch))
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t), colour)


def paint_head(h, d, k, ring, t):
    """Smooth and without scales: a mottled sandy crown, a pale golden cheek with dark smudges, a white throat."""
    head = ramp(k + 0.30 * (noise(d * 0.6, t * 13, 2) - 0.5), [0.0, 1.0, 2.0, 2.7, 3.2, 3.7, 4.0, 5.0, 7.0],
                [(102, 82, 48), (110, 88, 52), (138, 109, 64), (188, 151, 92), (232, 199, 134), (244, 220, 176), (246, 230, 202), (252, 244, 230), (252, 248, 240)])
    mottle = step(0.52, 0.66, noise(d * 0.62 + 5, t * 17, 3))
    head = mix(head, (66, 51, 30), 0.60 * mottle * step(3.0, 2.3, k) * step(1.0, 3.0, d))
    freckle = step(0.66, 0.74, noise(d * 1.5 + 9, t * 40, 33))      # small dark freckles between the larger patches
    head = mix(head, (74, 58, 36), 0.45 * freckle * (1 - mottle) * step(3.6, 2.9, k) * step(1.0, 3.0, d))

    sides = step(0.84, 0.76, t)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights = [-5.2, -4.4, -3.0, -1.0, 1.6, 5.2]
    lengths = [11.4, 13.4, 14.9, 15.7, 15.9, 15.5]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 6.2)
    cheek = ~behind & (d > 5.0) & (h < 1)
    fade = step(6.4, 4.6, h)
    head *= (1 - cheek * sides * 0.16 * step(1.0, 0.1, crease))[..., None]
    head = mix(head, (255, 232, 150), 0.60 * fade * behind * sides * step(0.15, 0.5, crease) * step(1.9, 0.8, crease))
    head = mix(head, (226, 226, 232), 0.50 * fade * behind * sides * step(2.6, 1.2, np.hypot((d - 20.0) / 1.2, h + 1.6)))
    head = mix(head, (128, 96, 56), 0.62 * sides * (crease < 0.17) * step(5.6, 4.4, h))

    def smudge(at, height, long, tall, slope=0.0):
        away = np.hypot((d - at) / long, (h - height + slope * (d - at)) / tall) + 0.55 * (noise(d * 1.2, h * 1.2, 27) - 0.5)
        return step(1.10, 0.72, away)
    dark = 0.86 * smudge(6.2, 0.75, 2.9, 0.95, slope=-0.36)                  # the streak from the eye to the snout
    dark = np.maximum(dark, 0.60 * smudge(10.6, -1.35, 2.3, 0.70, slope=0.12))  # below the eye
    dark = np.maximum(dark, 0.80 * smudge(18.9, 1.7, 2.0, 1.5, slope=0.55))    # on the gill cover
    dark = np.maximum(dark, 0.64 * smudge(14.6, 4.6, 1.0, 1.3))               # behind the eye
    dark = np.maximum(dark, 0.55 * smudge(19.2, 6.2, 2.4, 0.7))               # above the gill slit
    head = mix(head, (56, 46, 38), dark * sides)

    # seam between gill cover and the bone below it, golden skin along the free edge
    seam, _ = paintkit.polyline_distance(d, h, [(15.2, -3.2), (18.4, -4.5), (21.8, -4.3)])
    head = mix(head, (186, 160, 120), 0.50 * (seam < 0.15) * sides)
    head = mix(head, (255, 224, 140), 0.65 * (ring > GILL_RING - 0.13) * (k > 2.8) * (k < 5.4))
    head = mix(head, (134, 104, 62), 0.55 * (np.abs(ring - GILL_RING + 0.17) < 0.028) * (k > 2.8) * (k < 5.4))

    # The pale upper lip above the mouth with a fold over it, the nostril before the eye.
    cleft = mouth(d)
    lip = (h > cleft - 0.6) & (d < 5.0) & (h < cleft + np.interp(d, [0, 4.6], [1.15, 0.9]))
    head = mix(head, (244, 214, 176), 0.75 * lip)
    fold = (d < 5.4) & ~lip & (h > cleft) & (h < cleft + np.interp(d, [0, 4.6], [1.15, 0.9]) + 0.28)
    head = mix(head, (120, 90, 60), 0.50 * fold)
    head = mix(head, (104, 66, 50), 0.75 * (d < 4.6) * (h > cleft - 0.8) * (h < cleft + 0.26))
    # the nostril: a dark hole with a low pale flap of skin behind it
    head = mix(head, (214, 178, 118), 0.55 * (np.hypot((d - 6.15) / 0.55, (h - 2.75) / 0.75) < 1))
    return mix(head, (62, 48, 32), 0.80 * (np.hypot((d - 5.35) / 0.55, (h - 2.6) / 0.45) < 1))


def paint_jaw(attrs):
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.6, 2.2, 3.0, 4.0], [(232, 200, 164), (242, 220, 190), (248, 234, 214), (252, 244, 232), (252, 248, 240)])
    colour = mix(colour, (170, 132, 100), 0.35 * (np.abs(k - 2.0) < 0.12) * (d > 1.6))
    colour = mix(colour, (150, 116, 88), 0.75 * step(1.9, 1.3, d))      # the front of the lip looks into the light
    return mix(colour, (120, 80, 60), 0.50 * (k < 1.12))


def paint_barbel(attrs):
    along = attrs[..., 0]
    return ramp(along, [0.0, 0.25, 1.0], [(226, 184, 118), (244, 210, 146), (250, 232, 192)])


def paint_eye(attrs):
    """A dark bronze iris with a thin golden ring around the round pupil, brighter gold below, and one
    highlight; around it the raised rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.5, 0.0, 0.5, 0.95], [(250, 214, 120), (226, 176, 88), (172, 130, 72), (118, 88, 50), (140, 108, 64)])
    colour = mix(colour, (84, 60, 38), 0.55 * step(0.25, 0.75, np.abs(a)) * (radius < 0.92))
    colour = np.where((radius < 0.60)[..., None], (255, 222, 122), colour)
    colour = np.where((radius < 0.48)[..., None], (12, 12, 16), colour)
    rim = ramp(b, [-1.3, -0.4, 0.3, 0.8, 1.3], [(248, 228, 188), (238, 210, 154), (204, 170, 112), (132, 106, 64), (108, 87, 52)])
    colour = np.where((radius > 1.0)[..., None], rim, colour)
    colour = mix(colour, (70, 54, 36), 0.70 * (radius > 0.92) * (radius <= 1.05))
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.10)[..., None], (250, 250, 240), colour)


THIN = 0.0026   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length; where they
    stand closer than the texels can tell apart, they are left out."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.6 / DENSITY, 3.0 / DENSITY, m.gap))


def cut(m, dip=0.022):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


def dots(m, places, half=0.045, wide=0.0072, every=1):
    """Rows of dark dots: each dash sits on a ray, a little further out from one ray to the next."""
    ray = np.where(m.across < 0.5, m.cell, m.cell + 1)
    along = m.along + 0.05 * (paintkit.cell_random(ray, 3, 41) - 0.5) + 0.06 * (ray // every % 2)
    found = np.zeros(m.along.shape, bool)
    for place in places:
        found |= np.abs(along - place) < half
    return found & (m.ray < wide) & (ray > 0) & (ray % every == 0)


# Clear fins cannot be drawn see-through, so they get a pale sandy yellow between that of the flank and the water.
CLEAR = [(224, 196, 134), (246, 226, 172), (244, 230, 186), (228, 216, 180)]
RAY = (166, 134, 82)
DOT = (78, 58, 40)


def paint_dorsal(m):
    colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], CLEAR)
    colour = rays_of(m, colour, RAY, 0.50, branch=0.62, first=2)
    colour = mix(colour, (150, 118, 70), 0.60 * ((m.ray < 0.0050) & (m.cell + m.across < 2.4)))       # the strong front edge
    return mix(colour, DOT, 0.80 * dots(m, (0.24, 0.46, 0.68, 0.88))), cut(m)


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], [(238, 218, 178), (242, 222, 176), (238, 220, 180), (222, 208, 176)])
    colour = rays_of(m, colour, RAY, 0.45, branch=0.60, first=2)
    return mix(colour, (150, 122, 84), 0.40 * dots(m, (0.45, 0.72))), cut(m)


def paint_pectoral(m):
    """Yellow at the root, dusky dashes along the rays. It faces upwards and gets more light than the flank."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(198, 152, 80), (190, 156, 96), (180, 156, 108), (170, 153, 116)])
    colour = rays_of(m, colour, (134, 102, 56), 0.50, branch=0.60, first=1)
    colour = mix(colour, (146, 112, 62), 0.55 * ((m.ray < 0.0050) & (m.cell + m.across < 0.5)))
    return mix(colour, (96, 74, 48), 0.60 * dots(m, (0.36, 0.60, 0.82), wide=0.0052, every=2)), cut(m, 0.03)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(200, 170, 114), (192, 168, 120), (184, 166, 126), (174, 160, 128)])
    colour = rays_of(m, colour, (146, 114, 68), 0.45, branch=0.60, first=1)
    return mix(colour, (112, 88, 58), 0.42 * dots(m, (0.50, 0.76), wide=0.0052)), cut(m, 0.03)


def paint_caudal(m):
    """Three to four upright rows of dark dots, and the last blotch of the flank fading out on its root."""
    outer = np.abs(m.position * 2 - 1)
    colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], CLEAR)
    colour = mix(colour, (164, 130, 80), 0.45 * step(0.88, 0.98, outer))
    colour = rays_of(m, colour, RAY, 0.42, branch=0.50)
    colour = mix(colour, (72, 60, 56), 0.60 * step(0.36, 0.20, m.along) * step(0.30, 0.12, outer))
    return mix(colour, DOT, 0.74 * dots(m, (0.34, 0.54, 0.74, 0.92), half=0.045, wide=0.0052, every=2)), cut(m, 0.02)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(attrs)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye), ("barbel", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (214, 160, 128)), ("gills", (92, 66, 44))):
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
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_2", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_2", "position", (0, -sink, 0))


def animations():
    clips = {}

    # Hovering close over the bottom: calm strokes of the wide pectoral fins in turn, the tail sways slowly.
    idle = animkit.Clip(2.6, 52)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.8, 50), ("tail", 3.2, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (6 + 9 * animkit.sine(phase, 3, l)), s * (2 + 8 * animkit.sine(phase, 3, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 2, l), 0, s * 4 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.012 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: a little over two beats a second. The round front stays stiff, the long tail stalk swings.
    swim = animkit.Clip(0.45, 14)
    animkit.yaw_wave(swim, [("body", -1.7, 0), ("rear", 6.0, 50), ("tail", 9.5, 105), ("caudal_fin", 12.5, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (20 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (5, sign * 10, 0))
    fold_dorsal(swim, 6, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 10.0, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (10, sign * 45, sign * 40))
        dart.hold(f"pelvic_{side}", "rotation", (10, sign * 30, sign * 30))
    fold_dorsal(dart, 24, 0.012)
    dart.hold("anal_fin", "position", (0, 0.025, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.215 + 0.10 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (10, s * (45 - 5 * max(0.0, curl(phase))), s * 40))
        flop.hold(f"pelvic_{side}", "rotation", (10, sign * 30, sign * 30))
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
