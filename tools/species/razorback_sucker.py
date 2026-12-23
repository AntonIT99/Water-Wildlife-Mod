"""Razorback sucker (Xyrauchen texanus): model, textures and animations.

    python tools/species/razorback_sucker.py            writes the four asset files
    python tools/species/razorback_sucker.py --layout   writes a texture that shows the layout instead

An adult of 50 cm total length at real size: 16 units to the block, so 8 units from the snout to the tips
of the tail. Lengths `d` behind the tip of the snout and heights `h` above the belly are given in percent
of the total length, as measured from photographs of living fish from the side. The head is low and
wedge-shaped; at 15 % the bony keel rises behind it, by 8 % of the length within 10 %, and runs to the dorsal
fin at 41 %. There the back is a blade above a broad, flat belly; towards the tail stalk it becomes round.

The scales are small in front and grow towards the tail; the front of the keel has none. The mouth is a
sucker on the underside of the snout: a fleshy upper lip, and a lower lip of two lobes with a groove between.

One model carries two textures. The usual one, which females always wear, has an olive-brown back, coppery flanks and
a pale belly. The other is the male in breeding dress, after Colorado Parks and Wildlife: black from the back down to
the lateral line, brilliant orange below, and a dark pink to reddish band between the two.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "razorback_sucker"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
LENGTH = 8.0
U = LENGTH / 100            # one percent of the length
DENSITY = 4.5 / U           # texels per unit: a texel is 1.1 mm of fish
EYE_DENSITY = 130
GROUND = 5.4                # the belly floats this high, so that the tip of the anal fin just clears the ground


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return (np.asarray(h) + GROUND) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 6.55, 3.60, 1.95),
    (1.2, 8.05, 2.40, 3.05),
    (3.2, 9.05, 1.20, 3.65),
    (6.3, 10.00, 0.55, 4.25),
    (10.0, 11.20, 0.60, 4.85),
    (14.6, 12.60, 0.45, 5.55),
    (16.0, 14.00, 0.35, 5.75),
    (18.0, 16.80, 0.25, 6.05),
    (21.0, 19.70, 0.12, 6.45),
    (25.0, 21.20, 0.03, 6.75),
    (31.0, 21.55, 0.00, 6.90),
    (41.0, 20.70, 0.00, 6.55),
    (50.0, 18.70, 0.10, 5.60),
    (59.5, 16.10, 0.75, 4.35),
    (67.0, 13.85, 1.85, 3.35),
    (74.0, 12.20, 2.75, 2.55),
    (79.0, 11.60, 3.20, 2.10),
    (84.0, 11.75, 3.25, 1.70),
    (88.0, 12.00, 3.10, 1.30),
])
MOUTH_CORNER = 6.3
JOINTS = (59.5, 74.0, 84.0)       # body | rear | tail | caudal fin; the whole dorsal fin stands before the first
AXIS = 7.5                        # height of the middle of the tail
# Cross-sections: for the seven points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. Along the keel the two sides meet in an edge
# and are a little hollow; KEEL says how much of that shape a place has, which leads over to the round back.
ROUND_SHAPE = np.array([(0.37, 0.040), (0.68, 0.145), (0.88, 0.290), (0.98, 0.44), (1.00, 0.60), (0.92, 0.80), (0.60, 0.960)])
KEEL_SHAPE = np.array([(0.085, 0.030), (0.29, 0.190), (0.60, 0.370), (0.87, 0.54), (1.00, 0.72), (0.97, 0.88), (0.69, 0.985)])
TAIL_SHAPE = np.array([(0.50, 0.060), (0.78, 0.170), (0.93, 0.310), (1.00, 0.46), (0.99, 0.60), (0.86, 0.78), (0.54, 0.935)])
KEEL = ([14.6, 16.0, 18.0, 21.0, 32.0, 41.0, 50.0, 59.5], [0.10, 0.45, 0.80, 1.0, 1.0, 0.72, 0.30, 0.0])
ROUND_TAIL = ([62.0, 74.0], [0.0, 1.0])
POINTS = 9      # of a half ring
WIDEST = 5      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.018, 0.042, 0.056, 0.056, 0.036, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the lips meet: from below the tip of the snout down to its corner."""
    return 4.25 - d * 2.25 / MOUTH_CORNER


def shape_at(d, k):
    """The point `k` of the cross-section of the trunk at `d`."""
    if k in (0, POINTS - 1):
        return 0.0, float(k > 0)
    plain = ROUND_SHAPE[k - 1] + np.interp(d, *ROUND_TAIL) * (TAIL_SHAPE[k - 1] - ROUND_SHAPE[k - 1])
    return tuple(plain + np.interp(d, *KEEL) * (KEEL_SHAPE[k - 1] - plain))


def section(ds, shape=None):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    shares = [shape_at(d, k) for k, d in enumerate(ds)] if shape is None else [(0.0, 0.0), *shape, (0.0, 1.0)]
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, shares)])


def chin_points(d):
    """Lower edge of the head below the corner of the mouth."""
    w, m, b = half_width(d), mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.90 * w, y(b + 0.42 * (m - b)), z(d)), (0.58 * w, y(b + 0.06 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 3.2, MOUTH_CORNER], [0.110, 0.070, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw. It ends in the upper lip, which stands out over the skin above it, and
    behind that all points meet in the middle of the palate. `sides` gives four points as shares of the
    half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m + 0.25), z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.42, 0.025), (0.76, 0.080), (0.93, 0.170), (0.985, 0.52), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek_at = 14.6     # on top the nape, where the keel begins; on the sides the hind edge of the cheek
    cheek = section([14.6, 14.6, 14.6, 14.6, 15.0, 15.0, 14.4, 13.0, 11.8], [(0.40, 0.035), (0.74, 0.105), (0.93, 0.220), (0.99, 0.46), (1.0, 0.68), (0.92, 0.85), (0.62, 0.970)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 5 the cheek
    # stays flat, so that the eye can sit on it.
    at = 10.0
    eye = section([at, at, at, at, at, at, 9.8, 9.2, 8.6], [(0.41, 0.030), (0.755, 0.092), (0.95, 0.20), (1.0, 0.5), (1.0, 0.7), (0.92, 0.85), (0.60, 0.970)])
    for k in (3, 4, 5):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (cheek_at - MOUTH_CORNER)
    gill = section([17.4, 17.4, 17.8, 19.6, 22.5, 23.9, 23.2, 20.4, 17.2])
    gill[3:8, 1] = y(np.array([12.0, 9.5, 6.2, 2.8, 0.6]))      # the free edge of the gill cover bows out evenly
    gill[3:8, 0] = np.array([4.75, 5.90, 6.35, 5.90, 4.00]) * U
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.012, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2]) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.97
    fork[:, 2] += np.array([1.6, 2.3, 2.8, 3.1, 3.3, 3.2, 2.8, 2.3, 1.6]) * U
    return [
        snout(0.0, [(0.46, 0.08), (0.80, 0.28), (0.95, 0.54), (0.96, 0.80)]),
        snout(1.2, [(0.45, 0.05), (0.78, 0.17), (0.93, 0.38), (0.95, 0.72)]),
        snout(3.2, [(0.44, 0.035), (0.77, 0.115), (0.93, 0.27), (0.96, 0.66)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([20.6, 20.6, 21.2, 23.2, 25.6, 27.0, 26.8, 24.6, 22.0]),
        section([25.0, 25.0, 25.6, 27.4, 29.4, 30.6, 30.6, 29.4, 28.0]),
        section([32.0, 32.0, 32.4, 33.6, 34.8, 35.6, 35.6, 35.0, 34.0]),
        section(41.0),
        section(50.0),
        section(JOINTS[0]),
        section(67.0),
        section(JOINTS[1]),
        section(JOINTS[2]),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 6, 13, 15, 16
EYE = dict(d=9.7, h=7.35, radius=1.24 * U)
EYE_RIM = 1.06   # the eye itself ends here
SOCKET = 1.28    # and the raised rim of the socket here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (402, 2), "eye": (402, 118), "jaw": (442, 118), "mouth": (484, 118), "gills": (494, 118),
          "dorsal": (2, 131), "anal": (122, 131), "pectoral": (226, 131), "pelvic": (322, 131)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 41.5, 59.0
ANAL_START, ANAL_END = 64.6, 73.0


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # A long base with 14 soft rays: high in front, with a hollow edge that falls to a low hem.
    bases = np.concatenate([[DORSAL_START, 42.4], np.linspace(43.4, DORSAL_END, 13)])
    dorsal = between(bases, [(45.0, 25.4), (48.4, 29.2), (50.8, 30.7), (52.6, 30.4), (53.9, 29.0), (55.2, 27.3), (56.3, 25.7), (57.4, 24.3), (58.6, 23.0),
                             (59.8, 21.8), (61.0, 20.7), (62.2, 19.7), (63.3, 18.8), (64.4, 18.0), (65.4, 17.3)])
    # Short base, very long rays: laid back, the fin nearly reaches the tail fin.
    bases = np.concatenate([[ANAL_START, 65.4], np.linspace(66.4, ANAL_END, 6)])
    anal = between(bases, [(71.6, -2.2), (77.4, -4.8), (80.8, -5.3), (82.4, -4.2), (82.6, -2.6), (81.8, -1.0), (80.4, 0.4), (78.8, 1.5)], down=True)

    # Tail fin: forked, broad lobes with blunt points.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.94, 1.0]
    far = np.interp(np.abs(spread), share, [93.0, 93.7, 95.3, 97.3, 99.0, 99.9, 99.5, 97.2])
    wide = np.interp(np.abs(spread), share, [0, 1.5, 3.9, 6.5, 8.8, 10.4, 11.0, 10.6])
    caudal = [(((84.4 + 0.9 * (1 - abs(t))) * U, y(AXIS + 3.9 * t)), (d * U, y(AXIS + np.sign(t) * w * (1.04 if t < 0 else 1.0)))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # a large fan, longest near its front edge
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [7.4, 10.0, 12.9, 15.2, 16.6, 16.4, 14.4]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -9, 5]))
        base = np.array([0.4 * t, 1.55 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(9.6, 3.6), (12.2, 3.6), (13.0, 2.2), (13.0, 0.5), (12.2, -1.3), (10.8, -2.8), (8.8, -3.9), (6.8, -4.2)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.6, -1.6, 8), pelvic_tips)]
    more = dict(pad=0.030, embed=0.09)
    return {
        "dorsal": Fin(dorsal, [0, 2, 4, 9, 14], pad=0.030, embed=0.10),
        "anal": Fin(anal, [0, 2, 4, 7], **more),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12, 15, 18], pad=0.030, embed=0.18),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], pad=0.030, embed=0.14),
        "pelvic": Fin(pelvic, [0, 2, 4, 7], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The fish cruises just above
# the bottom with them spread low and wide, nearly level.
PECTORAL_ORIGIN = np.array([5.75 * U, y(2.6), z(24.0)])
PECTORAL_ALONG = unit([0.66, -0.21, 0.72])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.50, 0.66, -0.56]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.4 * U, y(0.75), z(48.0)])
PELVIC_ALONG = unit([0.46, -0.24, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, 0.70, -0.34]), PELVIC_ALONG))


def lower_lip():
    """Rings of the lower lip, which is the jaw: a pad that hangs under the head. Its last four points are the
    edge, the side, the bottom of a lobe and the groove between the lobes, which lies higher."""
    lips = np.array([ring[WIDEST] for ring in rings()[:CORNER_RING + 1]])    # the edge of the upper lip, on which it closes

    def ring(d, wide, side, lobe, groove, edge=None, tongue=-0.15):
        w = half_width(d) * wide
        if edge is None:
            at = rounded([(w, 0, z(d))], d)[0, 2]
            edge = np.interp(at, lips[:, 2], lips[:, 1]) / U - GROUND - 0.06
        return rounded([(0, y(edge + tongue), z(d)), (w, y(edge), z(d)), (1.03 * w, y(side), z(d)), (0.60 * w, y(lobe), z(d + 0.35)), (0, y(groove), z(d - 0.5))], d)
    return [
        ring(1.7, 0.80, 3.05, 2.30, 2.55, tongue=0.30),
        ring(3.7, 1.02, 1.75, 0.60, 1.15),
        ring(6.3, 1.06, 0.80, -0.30, 0.30),
        ring(8.3, 0.94, 1.55, 0.75, 0.95, edge=1.90),      # sunk into the throat, so that the lobes end round
    ]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(8.0)), 0))
    body = model.bone("body", "root", (0, float(y(8.0)), float(z(36))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(1.7)), float(z(7.4))))
    # The dorsal fin stands wholly on the stiff front part and stays with it, however long it is.
    model.bone("dorsal_fin_1", "body", (0, float(y(top(DORSAL_START))), float(z(DORSAL_START))))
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
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                    # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 6]):
            flat = [loft.flat[0][min(j, WIDEST)] + (1, -0.6 * (j >= WIDEST)) for j in corners]
            body.add([tip[j] * (side, 1, 1) for j in corners], [uv + corner for uv in flat], outward=(0, 0, -1), island="skin",
                     attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.74, 0.92, 1) + centre - (0, 0, 0.07 + 0.42 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        chosen = [0, 1, 2, 4, 6, 7, 8] if index == FIRST_REAR else [0, 1, 3, 5, 6, 8]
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

    # The lower lip.
    chin = Loft(lower_lip(), DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([ring[1:, 1].mean() for ring in chin.rings[i:i + 2]])) + 0.02, np.mean([p[2] for p in points]))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.011)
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

    foot, dome = circle(SOCKET, -0.012), circle(0.80, 0.042)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.030)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it; `form` is
# "female" or "male". The game halves the light on a flank that faces east or west and gives the back all of
# it, so the back is painted close to what it shall look like and the flank far lighter.

# From the back to the belly, by the height as a share of the depth: the scales, the net of their edges and
# the pale spot in the middle of each.
STOPS = [0.00, 0.12, 0.25, 0.38, 0.50, 0.62, 0.72, 0.82, 0.92, 1.00]
PLATE = {"female": [(82, 71, 49), (97, 82, 57), (125, 101, 72), (162, 124, 92), (208, 152, 106), (244, 184, 108), (255, 200, 100), (255, 208, 112), (252, 222, 156), (246, 232, 194)],
         "male": [(38, 34, 30), (42, 37, 33), (48, 42, 38), (56, 46, 44), (104, 48, 50), (206, 78, 70), (255, 144, 48), (255, 164, 44), (255, 168, 50), (248, 160, 58)]}
NET = {"female": [(34, 31, 22), (39, 35, 24), (48, 41, 28), (64, 50, 34), (94, 63, 46), (150, 98, 56), (206, 144, 68), (232, 176, 88), (240, 206, 138), (238, 222, 182)],
       "male": [(14, 13, 13), (15, 14, 14), (17, 15, 15), (20, 16, 17), (38, 18, 22), (112, 36, 38), (196, 84, 26), (222, 112, 22), (232, 130, 30), (236, 142, 46)]}
SPOT = {"female": [(148, 134, 92), (156, 141, 97), (178, 154, 108), (204, 174, 122), (228, 194, 132), (246, 214, 140), (254, 226, 148), (253, 231, 168), (252, 235, 184), (252, 238, 200)],
        "male": [(74, 67, 58), (78, 70, 60), (86, 76, 66), (98, 80, 72), (150, 74, 72), (236, 110, 92), (255, 172, 78), (255, 180, 72), (255, 180, 76), (252, 176, 84)]}
LATERAL_LINE = ([22.0, 27.0, 34.0, 42.0, 52.0, 62.0, 72.0, 88.0],
                [10.6, 10.0, 9.4, 8.9, 8.4, 8.0, 7.6, 7.5])
FIRST_SCALE = 17.0                                # where the columns of scales are counted from
COLUMNS = ((26, 4), (20, 5), (22, 6))             # scales along it and their length in texels: small in front, large on the tail
ROW = ([18, 34, 50, 66, 84], [1.02, 1.08, 1.26, 1.44, 1.40])   # distance of the rows of scales


def depth_share(h, d):
    return np.clip((top(d) - h) / (top(d) - bot(d)), 0, 1)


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
    lengths = np.concatenate([[size] * count for count, size in COLUMNS])
    edges = np.concatenate([[0], np.cumsum(lengths)])
    x = xs - np.floor(LAYOUT["skin"][0] + FIRST_SCALE * U * DENSITY)
    place = np.interp(x, edges, np.arange(len(edges)))
    place = np.where(x < 0, x / lengths[0], np.where(x > edges[-1], len(lengths) + (x - edges[-1]) / lengths[-1], place))
    size = lengths[np.clip(place.astype(int), 0, len(lengths) - 1)]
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


def paint_skin(attrs, form):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, h / U - GROUND
    f = depth_share(h, d)
    male = form == "male"
    xs = np.mgrid[0:HEIGHT, 0:WIDTH][1]
    rim, u, v, j, i = scales(xs, rows(d, ring, t))
    chance = paintkit.cell_random(i, j + 40, 5)

    # The dark of the back reaches further down on the tail stalk, the yellow of the belly ends there.
    wander = 0.07 * (noise(d * 0.16, h * 0.10, 12) - 0.5)
    tone = np.clip(f + wander - np.interp(d, [20, 40, 62, 78, 88], [0.0, 0.0, 0.03, 0.09, 0.09]) * step(1.0, 0.75, f), 0, 1)
    plate, net = ramp(tone, STOPS, PLATE[form]), ramp(tone, STOPS, NET[form])
    plate *= (1 + 0.10 * (chance - 0.5) * step(1.0, 0.8, f))[..., None]
    if not male:    # a coppery rose tinge on the middle of the flank, in large soft patches
        rose = step(0.22, 0.42, f) * step(0.70, 0.56, f) * step(20, 30, d) * step(80, 60, d) * (0.45 + 0.55 * noise(d * 0.13 + 2, h * 0.16, 8))
        plate = mix(plate, (206, 134, 104), 0.42 * rose)
    # Every scale has a pale spot in its middle, small and faint in front, large and clear on the tail.
    size = np.interp(d, [20, 45, 70], [0.0, 0.55, 1.0])
    spot = step(0.16, 0.36, u) * step(0.52, 0.26, v) * step(0.86, 0.66, f)
    plate = mix(plate, ramp(tone, STOPS, SPOT[form]), (0.38 + 0.30 * size) * spot)

    edge = np.maximum(np.where(rim <= 1.0, 1.0, 0.0), 0.55 * step(0.30, 0.05, u))
    strength = np.interp(f, [0.0, 0.45, 0.66, 0.82, 0.94, 1.0], [0.72, 0.70, 0.58, 0.46, 0.30, 0.16]) * np.interp(d, [22, 45, 65], [0.80, 0.92, 1.0])
    colour = mix(plate, net, strength * edge)
    pore = (j == 0) & (d > 24) & (d < 85) & (rim > 1.0) & (v < 0.24)
    colour = mix(colour, (18, 14, 14) if male else (66, 50, 36), 0.16 * pore)

    # The front of the keel is bare skin over bone: smooth, with a pale worn edge.
    bare = step(4.6, 3.0, (d - 15.0) * 0.62 + (top(d) - h) * 0.55 + 1.2 * (noise(d * 0.7, h * 0.7, 15) - 0.5)) * (h > 11.5)
    low, high, worn = ((38, 35, 31), (52, 47, 41), (92, 82, 68)) if male else ((104, 94, 62), (126, 113, 78), (166, 146, 96))
    colour = mix(colour, mix(np.zeros_like(colour) + low, high, noise(d * 0.5, h * 0.4, 16)), 0.92 * bare)
    crest = step(1.5, 0.3, top(d) - h) * step(14.4, 16.5, d) * step(33, 24, d)
    colour = mix(colour, worn, 0.55 * crest)
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(f, [0.0, 0.10, 0.30, 0.55, 0.75, 0.90, 1.0], [0.95, 0.98, 1.0, 1.02, 1.0, 0.95, 1.0])[..., None]
    colour *= (1 + 0.07 * (noise(d * 0.25, h * 0.3, 1) - 0.5))[..., None]
    # below its widest line the flank turns away from the light; this softens the edge there
    colour *= np.interp(k, [3.6, 4.6, 5.0, 5.05, 6.0], [1.0, 0.93, 0.90, 1.05, 1.03])[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.22 * (t < 0.024) * (d > DORSAL_START) * (d < DORSAL_END) - 0.03 * (t > 0.975) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover, and the yellow skin at the root of the pectoral fin
    colour *= (1 - 0.40 * step(GILL_RING + 1.32, GILL_RING + 1.0, ring) * (k > 2.4) * (k < 7.6))[..., None]
    colour = mix(colour, (250, 148, 54) if male else (240, 190, 104), 0.70 * step(1.1, 0.75, np.hypot((d - 24.9) / 1.5, (h - 2.7) / 1.8)))
    # The scales run out on the root of the tail fin, whose colour they take on.
    ends = FIRST_CAUDAL - 0.05 + 0.32 * paintkit.cell_random(j, 7, 19)
    root = ramp(f, [0.0, 0.3, 0.6, 1.0], [(52, 45, 38), (64, 52, 42), (132, 82, 48), (196, 118, 52)] if male else [(108, 92, 60), (158, 130, 84), (196, 156, 92), (228, 176, 98)])
    colour = mix(colour, root, 0.85 * step(ends, ends + 0.25, ring))
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, f, form), colour)


# From the throat over the border up to the crown.
HEAD = {"female": [(246, 226, 180), (254, 220, 140), (252, 206, 104), (226, 178, 90), (172, 142, 82), (142, 124, 80), (112, 101, 68), (86, 79, 54), (78, 72, 50)],
        "male": [(248, 164, 64), (255, 160, 46), (255, 146, 40), (204, 98, 44), (104, 66, 48), (66, 54, 46), (52, 46, 40), (42, 38, 33), (38, 35, 31)]}


def paint_head(h, d, k, ring, f, form):
    """Smooth and without scales: a dark crown and gill cover above a yellow or orange cheek and throat. The
    border runs from the upper lip below the eye to the lower corner of the gill cover."""
    male = form == "male"
    border = np.interp(d, [0.0, 3.0, 8.0, 14.0, 19.0, 24.0], [5.6, 5.5, 5.0, 4.7, 4.5, 4.4])
    over = h - border + 1.3 * (noise(d * 0.45, h * 0.45, 2) - 0.5) + 0.5 * (noise(d * 1.3, h * 1.3, 4) - 0.5)
    head = ramp(over, [-5.0, -3.0, -1.2, 0.0, 1.0, 2.4, 4.0, 6.0, 8.5], HEAD[form])
    head = mix(head, (26, 23, 21) if male else (62, 57, 40), 0.34 * step(0.56, 0.70, noise(d * 0.55 + 5, h * 0.6, 3)) * step(0.6, 2.4, over))
    head = mix(head, (222, 104, 40) if male else (188, 150, 84), 0.40 * step(0.55, 0.72, noise(d * 0.7 + 9, h * 0.7, 33)) * step(-0.2, -1.4, over) * step(0.95, 0.85, f))
    # the snout is a little lighter and browner than the crown
    head = mix(head, (92, 66, 48) if male else (150, 112, 70), 0.45 * step(4.6, 0.6, d) * step(-0.4, 0.8, over))

    sides = step(0.95, 0.86, f)     # on the level throat a height says nothing about the place
    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights = [0.8, 2.2, 4.4, 7.0, 9.4]
    lengths = [12.6, 14.4, 15.5, 15.7, 15.2]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 11.6)
    head *= (1 - 0.16 * ~behind * (d > 9) * (h < 9.8) * sides * step(1.5, 0.2, crease))[..., None]
    lift = np.where((over > 0)[..., None], (112, 92, 76) if male else (190, 164, 110), (255, 190, 96) if male else (255, 236, 170))
    head = mix(head, lift, 0.42 * behind * sides * step(0.15, 0.6, crease) * step(3.0, 1.0, crease) * step(11.4, 9.4, h))
    head = mix(head, (24, 18, 16) if male else (66, 54, 34), 0.62 * sides * (crease < 0.17) * step(9.6, 8.6, h))
    # seam between gill cover and the bone below it
    seam, _ = paintkit.polyline_distance(d, h, [(15.0, 3.3), (18.2, 2.2), (21.4, 2.4)])
    head = mix(head, (184, 84, 34) if male else (176, 132, 72), 0.50 * (seam < 0.16) * sides)
    # golden skin along the free edge of the gill cover
    head = mix(head, (222, 128, 58) if male else (250, 204, 118), (0.55 if male else 0.70) * (ring > GILL_RING - 0.13) * (k > 3.15) * (k < 7.3))
    head = mix(head, (36, 26, 22) if male else (92, 70, 42), 0.55 * (np.abs(ring - GILL_RING + 0.17) < 0.030) * (k > 2.9) * (k < 7.0))
    # the edge of the keel begins on the nape
    head = mix(head, (84, 74, 62) if male else (150, 132, 88), 0.45 * step(1.4, 0.3, top(d) - h) * step(14.6, 16.4, d))

    # The fleshy upper lip with a fold over it.
    cleft = mouth(d)
    height = np.interp(d, [0, 3.2, 6.0], [1.05, 1.25, 0.8])
    front = (d < 6.9) & (h > cleft - 0.8)
    lip = front & (h < cleft + height)
    head = mix(head, (250, 196, 152), 0.88 * lip)
    head = mix(head, (255, 222, 186), 0.45 * lip * step(0.55, 0.9, (h - cleft) / height))
    head = mix(head, (122, 84, 52), 0.60 * front * ~lip * (h < cleft + height + 0.30))
    head = mix(head, (150, 82, 66), 0.70 * front * (d < 6.4) * (h < cleft + 0.24))
    # The nostril: a large dark hole close before the eye, with a pale flap of skin on it.
    head = mix(head, (112, 96, 80) if male else (176, 152, 104), 0.45 * (np.hypot((d - 7.15) / 0.80, (h - 8.45) / 0.70) < 1))
    return mix(head, (14, 12, 11) if male else (32, 27, 20), 0.88 * (np.hypot((d - 7.35) / 0.58, (h - 8.40) / 0.45) < 1))


def paint_jaw(attrs, form):
    """The lower lip: pale pink flesh with rows of small bumps, and a dark groove between its two lobes."""
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(232, 164, 130), (252, 198, 158), (254, 208, 170), (252, 212, 178), (240, 192, 158)])
    bump = (paintkit.cell_random(xs // 2, ys // 2, 9) - 0.5) * 0.05 + 0.035 * (((xs // 2 + ys // 2) % 2) - 0.5)
    colour *= (1 + bump * step(1.3, 1.8, k))[..., None]
    colour = mix(colour, (156, 92, 72), 0.70 * (k > 3.84))
    colour = mix(colour, (252, 178, 84) if form == "male" else (250, 222, 170), step(6.9, 8.0, d) * 0.8)     # behind, it runs out into the throat
    colour = mix(colour, (170, 110, 84), 0.45 * (np.abs(d - 7.0) < 0.22) * (k > 1.4))
    colour *= (1 - 0.32 * step(3.4, 2.4, d))[..., None]      # the front looks forwards, into the light
    return mix(colour, (150, 82, 66), 0.55 * (k < 1.14))


def paint_eye(attrs, form):
    """A dark bronze iris with a thin golden ring around the pupil, and one highlight; around it the rim
    of the socket in the colour of the cheek."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.5, 0.0, 0.5, 0.95], [(236, 198, 122), (214, 168, 98), (178, 136, 80), (124, 98, 60), (104, 84, 54)])
    colour = mix(colour, (92, 70, 44), 0.45 * step(0.25, 0.75, np.abs(a)) * (radius < 0.92))
    colour = np.where((radius < 0.60)[..., None], (250, 212, 130), colour)
    colour = np.where((radius < 0.48)[..., None], (12, 12, 15), colour)
    rim = ramp(b, [-1.3, -0.4, 0.3, 0.8, 1.3], [(112, 82, 60), (92, 72, 56), (76, 62, 50), (60, 52, 44), (50, 44, 38)] if form == "male" else
               [(206, 176, 112), (182, 156, 100), (146, 128, 84), (112, 101, 68), (96, 88, 60)])
    colour = np.where((radius > 1.0)[..., None], rim, colour)
    colour = mix(colour, (20, 17, 15) if form == "male" else (44, 38, 26), 0.75 * (radius > 0.90) * (radius <= 1.05))
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.11)[..., None], (246, 246, 236), colour)


THIN = 0.0100   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length; where they
    stand closer than the texels can tell apart, they are left out."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.6 / DENSITY, 3.0 / DENSITY, m.gap))


def cut(m, dip=0.03):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


def paint_dorsal(m, form):
    """Dusky like the back, darkest at the upper edge."""
    male = form == "male"
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(72, 60, 50), (92, 72, 54), (78, 60, 48), (48, 40, 36)] if male else [(150, 126, 82), (158, 134, 88), (136, 114, 78), (98, 82, 60)])
    colour *= (1 + 0.10 * (noise(m.position * 14, m.along * 3, 7) - 0.5))[..., None]
    colour = rays_of(m, colour, (150, 98, 52) if male else (84, 68, 46), 0.50 if male else 0.62, branch=0.62, first=2)
    return mix(colour, (44, 36, 32) if male else (86, 70, 48), 0.60 * ((m.ray < 0.020) & (m.cell + m.across < 2.4))), cut(m, 0.015)


def paint_anal(m, form):
    """Yellow-orange, duskier between the front rays."""
    male = form == "male"
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(250, 156, 58), (240, 142, 48), (206, 108, 42), (150, 74, 38)] if male else [(238, 184, 96), (240, 176, 84), (226, 152, 70), (196, 126, 64)])
    colour = mix(colour, (84, 54, 40) if male else (150, 104, 62), (0.62 if male else 0.38) * step(0.60, 0.05, m.position) * step(0.15, 0.6, m.along))
    colour = rays_of(m, colour, (124, 66, 34) if male else (150, 100, 50), 0.55, branch=0.50, first=1)
    return mix(colour, (120, 70, 42) if male else (160, 110, 60), 0.50 * ((m.ray < 0.020) & (m.cell + m.across < 1.4))), cut(m)


def paint_pectoral(m, form):
    """It faces upwards and gets more light than the flank: dusky with an orange hind edge."""
    male = form == "male"
    colour = ramp(m.along, [0.0, 0.2, 0.65, 0.9, 1.0], [(188, 104, 46), (102, 70, 46), (74, 56, 42), (92, 62, 40), (150, 86, 40)] if male else
                  [(196, 146, 76), (158, 126, 70), (142, 114, 66), (156, 116, 60), (188, 128, 58)])
    colour = mix(colour, (204, 112, 42) if male else (204, 146, 70), 0.55 * step(0.55, 1.0, m.position))
    colour = rays_of(m, colour, (44, 33, 27) if male else (92, 72, 42), 0.55, branch=0.55, first=1)
    return mix(colour, (176, 116, 62) if male else (186, 150, 92), 0.60 * ((m.ray < 0.022) & (m.cell + m.across < 0.5))), cut(m, 0.03)


def paint_pelvic(m, form):
    male = form == "male"
    colour = ramp(m.along, [0.0, 0.25, 0.75, 1.0], [(212, 124, 48), (182, 104, 44), (132, 78, 42), (148, 80, 38)] if male else [(204, 156, 80), (184, 138, 68), (168, 122, 60), (180, 122, 58)])
    colour = rays_of(m, colour, (76, 48, 32) if male else (128, 90, 46), 0.52, branch=0.55, first=1)
    return mix(colour, (216, 144, 72) if male else (222, 178, 104), 0.55 * ((m.ray < 0.022) & (m.cell + m.across < 0.5))), cut(m, 0.03)


def paint_caudal(m, form):
    """Dusky above, turning to orange on the lower lobe."""
    male = form == "male"
    upper = ramp(m.along, [0.0, 0.25, 0.75, 1.0], [(78, 62, 50), (96, 72, 54), (86, 64, 50), (56, 45, 40)] if male else [(172, 138, 86), (184, 146, 88), (168, 128, 78), (124, 94, 62)])
    lower = ramp(m.along, [0.0, 0.25, 0.75, 1.0], [(206, 118, 50), (210, 114, 44), (178, 90, 40), (112, 62, 38)] if male else [(232, 176, 94), (244, 176, 84), (236, 156, 72), (200, 118, 58)])
    colour = mix(upper, lower, step(0.62, 0.30, m.position))
    colour = rays_of(m, colour, (50, 38, 32) if male else (108, 80, 48), 0.50, branch=0.45)
    return mix(colour, (54, 42, 36) if male else (112, 86, 54), 0.45 * step(0.88, 0.98, np.abs(m.position * 2 - 1))), cut(m, 0.02)


def paint(model, parts, form):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(attrs, form)[skin]
    alpha |= skin
    k, ring = attrs[..., 3], attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs, form)[mask], True
    for name, plain in (("mouth", (206, 134, 108)), ("gills", (52, 34, 28) if form == "male" else (84, 62, 38))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in uneven tongues between the rays of the fin that lies beneath, but not on
    # its upper and lower edge, where one would look between them into the empty body.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal"][1] - 1, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0] - 1] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~(skin & (k > 1.4) & (k < 6.6) & (ring > FIRST_CAUDAL + 0.55 + 0.42 * tongues))
    painters = {"dorsal": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays), form)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink, 0))


def animations():
    clips = {}

    # Hovering close over the bottom: calm strokes of the wide pectoral fins in turn, the tail sways slowly.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 2.0, 50), ("tail", 3.4, 100), ("caudal_fin", 4.8, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (5 + 9 * animkit.sine(phase, 3, l)), s * (2 + 8 * animkit.sine(phase, 3, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 2, l), 0, s * 4 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))     # it breathes, and the lips feel for food
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.035 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two beats a second. The deep front stays stiff, the stout tail stalk swings.
    swim = animkit.Clip(0.5, 14)
    animkit.yaw_wave(swim, [("body", -1.8, 0), ("rear", 6.0, 50), ("tail", 9.5, 105), ("caudal_fin", 12.5, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (14 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (4, sign * 8, 0))
    fold_dorsal(swim, 5, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 10.0, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (-15, sign * 40, sign * 10))
        dart.hold(f"pelvic_{side}", "rotation", (-10, sign * 28, sign * 10))
    fold_dorsal(dart, 16, 0.10)
    dart.hold("anal_fin", "position", (0, 0.06, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, float(-y(8.0)) + 6.9 * U + 0.40 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (-15, s * (40 - 5 * max(0.0, curl(phase))), s * 10))
        flop.hold(f"pelvic_{side}", "rotation", (-10, sign * 28, sign * 10))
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for form, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, form)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
