"""Humpback chub (Gila cypha): model, texture and animations.

    python tools/species/humpback_chub.py            writes the three asset files
    python tools/species/humpback_chub.py --layout   writes a texture that shows the layout instead

An adult of 32 cm total length at real size: 16 units to the block, so 5.12 units from the snout to the tips
of the tail. Lengths `d` behind the tip of the snout and heights `h` above the belly are given in percent
of the total length, as measured from photographs from the side. The head is small, low and flat on top; its fleshy
snout hangs over a level mouth. At 15 % the hump rises from the nape almost like a step, and the body is deepest below it,
well before the dorsal fin. From there it tapers evenly to a tail stalk of 4 % of the length, thin as a pencil, with
a large, deeply forked fin. The slope of the base of the anal fin leads on into the upper edge of the tail fin.

The skin looks smooth: its scales are tiny and deeply embedded, and show only as rows of faint pale dots on the flank.
Male and female look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "humpback_chub"
WIDTH, HEIGHT = 512, 256
LENGTH = 5.12
U = LENGTH / 100            # one percent of the length
DENSITY = 4.5 / U           # texels per unit: a texel is 0.7 mm of fish
EYE_DENSITY = 200
GROUND = 5.2                # the belly floats this high, so that the tip of the anal fin just clears the ground


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return (np.asarray(h) + GROUND) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 9.70, 7.60, 1.45),
    (1.6, 10.75, 6.90, 2.45),
    (4.0, 11.50, 5.50, 3.10),
    (7.4, 12.30, 4.00, 3.70),
    (10.0, 13.00, 3.25, 4.15),
    (15.2, 14.50, 2.05, 4.85),
    (16.0, 17.30, 1.90, 4.95),
    (17.2, 19.40, 1.65, 5.15),
    (19.6, 21.30, 1.20, 5.45),
    (24.0, 22.90, 0.55, 5.90),
    (31.0, 23.40, 0.05, 6.15),
    (36.0, 23.00, 0.00, 6.10),
    (43.0, 21.80, 0.15, 5.65),
    (51.0, 19.30, 1.00, 4.70),
    (58.5, 16.90, 2.70, 3.70),
    (65.0, 15.00, 5.55, 2.85),
    (72.0, 13.55, 8.35, 1.95),
    (84.0, 13.10, 8.95, 1.20),
    (88.0, 13.10, 8.95, 1.00),
])
MOUTH_CORNER = 7.4
JOINTS = (58.5, 72.0, 84.0)       # body | rear | tail | caudal fin; the whole dorsal fin stands before the first
AXIS = 11.0                       # height of the middle of the tail
# Cross-sections: for the seven points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The hump is a thick ridge of flesh, narrower than
# the shoulders below it; HUMP says how much of that shape a place has. The tail stalk is oval.
ROUND_SHAPE = np.array([(0.38, 0.035), (0.70, 0.135), (0.89, 0.280), (0.98, 0.43), (1.00, 0.59), (0.91, 0.79), (0.58, 0.955)])
HUMP_SHAPE = np.array([(0.33, 0.025), (0.60, 0.110), (0.79, 0.270), (0.94, 0.44), (1.00, 0.62), (0.93, 0.82), (0.60, 0.965)])
TAIL_SHAPE = np.array([(0.48, 0.060), (0.78, 0.180), (0.94, 0.320), (1.00, 0.47), (0.98, 0.61), (0.84, 0.79), (0.52, 0.940)])
HUMP = ([15.2, 17.0, 31.0, 43.0, 55.0], [0.2, 1.0, 1.0, 0.5, 0.0])
ROUND_TAIL = ([60.0, 72.0], [0.0, 1.0])
POINTS = 9      # of a half ring
WIDEST = 5      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.014, 0.030, 0.038, 0.038, 0.024, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the lips meet: nearly level, from below the tip of the snout to its corner."""
    return 7.95 - d * 1.75 / MOUTH_CORNER


def shape_at(d, k):
    """The point `k` of the cross-section of the trunk at `d`."""
    if k in (0, POINTS - 1):
        return 0.0, float(k > 0)
    plain = ROUND_SHAPE[k - 1] + np.interp(d, *ROUND_TAIL) * (TAIL_SHAPE[k - 1] - ROUND_SHAPE[k - 1])
    return tuple(plain + np.interp(d, *HUMP) * (HUMP_SHAPE[k - 1] - plain))


def section(ds, shape=None):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    shares = [shape_at(d, k) for k, d in enumerate(ds)] if shape is None else [(0.0, 0.0), *shape, (0.0, 1.0)]
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, shares)])


def chin_points(d, wide=1.0, lift=0.0):
    """Lower edge of the head below the mouth, from the lip to the middle of the throat."""
    w, m, b = half_width(d) * wide, mouth(d), bot(d) + lift
    return [(w, y(m), z(d)), (0.90 * w, y(b + 0.42 * (m - b)), z(d)), (0.56 * w, y(b + 0.07 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 4.0, MOUTH_CORNER], [0.060, 0.045, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw. It ends in the upper lip, which stands out over the skin above it, and
    behind that all points meet in the middle of the palate. `sides` gives four points as shares of the
    half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m + 0.25), z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.44, 0.025), (0.79, 0.090), (0.95, 0.200), (0.995, 0.48), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = chin_points(MOUTH_CORNER)
    cheek_at = 15.2     # on top the nape, at the foot of the hump; on the sides the hind edge of the cheek
    cheek = section([15.2, 15.2, 15.2, 15.2, 15.6, 15.6, 15.0, 14.0, 13.0], [(0.42, 0.030), (0.77, 0.095), (0.94, 0.210), (0.99, 0.44), (1.0, 0.66), (0.91, 0.84), (0.60, 0.965)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 5 the cheek
    # stays flat, so that the eye can sit on it.
    at = 10.6
    eye = section([at, at, at, at, at, at, 10.4, 10.0, 9.6], [(0.43, 0.025), (0.78, 0.090), (0.95, 0.20), (1.0, 0.5), (1.0, 0.7), (0.91, 0.85), (0.58, 0.965)])
    for k in (3, 4, 5):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (cheek_at - MOUTH_CORNER)
    # The front of the hump bends back on either side towards the upper end of the gill opening.
    gill = section([16.0, 16.2, 17.2, 19.2, 21.4, 22.3, 21.6, 19.4, 17.0])
    gill[3:8, 1] = y(np.array([12.9, 10.4, 7.2, 4.1, 2.0]))     # the free edge of the gill cover bows out evenly
    gill[3:8, 0] = np.array([4.45, 5.30, 5.60, 5.10, 3.40]) * U
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.008, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2]) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.97
    fork[:, 2] += np.array([1.2, 1.8, 2.3, 2.6, 2.8, 2.6, 2.3, 1.8, 1.2]) * U
    return [
        snout(0.0, [(0.46, 0.08), (0.80, 0.28), (0.96, 0.54), (0.96, 0.80)]),
        snout(1.6, [(0.45, 0.05), (0.79, 0.17), (0.95, 0.38), (0.98, 0.72)]),
        snout(4.0, [(0.44, 0.035), (0.79, 0.125), (0.95, 0.29), (0.99, 0.66)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([18.8, 19.0, 20.2, 22.2, 24.4, 25.4, 25.0, 23.6, 22.0]),
        section([23.6, 23.8, 24.8, 26.6, 28.6, 29.6, 29.6, 28.8, 27.8]),
        section([31.0, 31.0, 31.6, 32.8, 34.0, 34.8, 34.8, 34.4, 33.6]),
        section(43.0),
        section(JOINTS[0]),
        section(64.8),
        section(JOINTS[1]),
        section(JOINTS[2]),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 6, 12, 14, 15
EYE = dict(d=10.3, h=10.15, radius=1.20 * U)
EYE_RIM = 1.06   # the eye itself ends here
SOCKET = 1.26    # and the raised rim of the socket here
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (402, 2), "eye": (402, 122), "jaw": (442, 122), "mouth": (488, 122), "gills": (498, 122),
          "dorsal": (2, 152), "anal": (112, 152), "pectoral": (206, 152), "pelvic": (312, 152)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 43.0, 58.0
ANAL_START, ANAL_END = 59.0, 70.4


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # 9 soft rays behind the short ones that stiffen the front: a high point and a hollow hind edge.
    bases = np.concatenate([[DORSAL_START, 43.7, 44.6], np.linspace(46.0, DORSAL_END, 8)])
    dorsal = between(bases, [(46.6, 26.4), (50.4, 30.4), (53.8, 32.7), (55.2, 31.2), (55.9, 29.0), (56.5, 26.9), (57.3, 24.8), (58.4, 22.9), (59.8, 21.3), (61.3, 20.0), (63.0, 18.9)])
    # Its hind edge falls almost straight down to the point.
    bases = np.concatenate([[ANAL_START, 59.6], np.linspace(60.6, ANAL_END, 8)])
    anal = between(bases, [(64.8, -1.6), (69.0, -4.2), (71.4, -5.0), (72.2, -3.9), (72.2, -2.1), (72.2, -0.2), (72.4, 1.7), (72.9, 3.6), (73.8, 5.4), (75.0, 6.9)], down=True)

    # Tail fin: large and deeply forked, with pointed lobes.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.12, 0.34, 0.56, 0.76, 0.89, 1.0]
    far = np.interp(np.abs(spread), share, [91.2, 92.6, 95.4, 97.8, 99.4, 100.0, 96.6])
    wide = np.interp(np.abs(spread), share, [0, 1.2, 3.6, 6.4, 9.2, 11.9, 10.6])
    caudal = [(((83.6 + 0.9 * (1 - abs(t))) * U, y(AXIS + 2.2 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):  # long and curved like a sickle, longest at its front edge
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [4.4, 5.6, 7.6, 10.4, 14.2, 17.4, 15.4]) * U
        angle = np.radians(np.interp(t, [-1, 0, 0.8, 1], [-34, -17, -6, -1]))
        base = np.array([0.35 * t, 1.30 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(8.8, 2.3), (11.4, 1.7), (11.4, 0.4), (10.5, -0.9), (9.4, -2.0), (8.1, -2.9), (6.7, -3.5), (5.3, -3.7)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.3, -1.3, 8), pelvic_tips)]
    more = dict(pad=0.020, embed=0.06)
    return {
        "dorsal": Fin(dorsal, [0, 2, 4, 7, 10], pad=0.020, embed=0.07),
        "anal": Fin(anal, [0, 2, 5, 9], **more),
        "caudal": Fin(caudal, [0, 1, 4, 9, 14, 17, 18], pad=0.020, embed=0.13),
        "pectoral": Fin(pectoral, [0, 2, 6, 12], pad=0.020, embed=0.09),
        "pelvic": Fin(pelvic, [0, 2, 7], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. The fish holds them out
# low like the wings of a glider, on which the current presses it down.
PECTORAL_ORIGIN = np.array([5.05 * U, y(4.0), z(22.6)])
PECTORAL_ALONG = unit([0.60, -0.27, 0.76])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.50, 0.66, -0.56]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([3.0 * U, y(1.0), z(43.5)])
PELVIC_ALONG = unit([0.42, -0.36, 0.83])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, 0.70, -0.34]), PELVIC_ALONG))


def lower_jaw():
    """Rings of the lower jaw: narrow, shorter than the snout, and closing on the edge of the upper lip."""
    lips = np.array([ring[WIDEST] for ring in rings()[:CORNER_RING + 1]])

    def ring(d, wide, tongue, lift=0.0, drop=0.05):
        points = rounded([(0, 0, z(d)), *chin_points(d, wide, lift)], d)
        edge = np.interp(points[1, 2], lips[:, 2], lips[:, 1]) - drop * U
        points[1, 1], points[0, 1] = edge, edge + tongue * U
        return points
    return [
        ring(1.5, 0.80, 0.10, 0.25),
        ring(4.0, 0.98, -0.10),
        ring(MOUTH_CORNER, 1.01, -0.15, -0.05),
        ring(9.0, 0.90, -0.2, 0.75, drop=0.4),      # sunk into the throat
    ]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(11.5)), 0))
    body = model.bone("body", "root", (0, float(y(11.5)), float(z(36))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(5.9)), float(z(8.4))))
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
        inner = (ring - centre) * (0.84 if index == FIRST_REAR else 0.76, 0.94, 1) + centre - (0, 0, 0.045 + 0.42 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        chosen = range(POINTS) if index == FIRST_REAR else [0, 2, 4, 6, 8]
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for a, b in ((0, 2), (2, 4), (4, 6), (6, 8)):
        corners = [(a, 1), (b, 1), (b, -1), (a, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # The lower jaw.
    chin = Loft(lower_jaw(), DENSITY, anchor=1)
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([ring[1:, 1].mean() for ring in chin.rings[i:i + 2]])) + 0.012, np.mean([p[2] for p in points]))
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
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0125)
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

    foot, dome = circle(SOCKET, -0.008), circle(0.80, 0.024)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.018)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. The game
# halves the light on a flank that faces east or west and gives the back all of it, so the back is painted
# close to what it shall look like and the flank far lighter.

# From the back to the belly, by the height as a share of the depth: the skin and the pale dots of its scales.
STOPS = [0.00, 0.12, 0.25, 0.38, 0.50, 0.62, 0.72, 0.82, 0.92, 1.00]
SKIN = [(70, 84, 88), (86, 101, 103), (126, 143, 142), (176, 191, 186), (212, 220, 208), (238, 238, 226), (250, 246, 236), (254, 251, 244), (253, 250, 244), (248, 245, 238)]
DOTS = [(94, 109, 112), (118, 134, 134), (178, 191, 182), (220, 229, 215), (243, 244, 229), (252, 249, 236), (253, 250, 240), (254, 251, 244), (253, 250, 244), (248, 245, 238)]
LATERAL_LINE = ([21.0, 27.0, 34.0, 43.0, 52.0, 62.0, 72.0, 85.0], [12.6, 11.2, 10.3, 9.9, 10.1, 10.5, 10.8, 11.0])
ORANGE = (238, 150, 84)


def depth_share(h, d):
    return np.clip((top(d) - h) / (top(d) - bot(d)), 0, 1)


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, h / U - GROUND
    f = depth_share(h, d)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # The dark of the back reaches further down on the tail stalk; on the hump it lies like a saddle.
    wander = 0.09 * (noise(d * 0.13, h * 0.10, 12) - 0.5)
    tone = np.clip(f + wander - np.interp(d, [16, 24, 40, 62, 78, 88], [-0.04, 0.0, 0.0, 0.03, 0.08, 0.08]) * step(1.0, 0.75, f), 0, 1)
    colour = ramp(tone, STOPS, SKIN)
    # Cool and warm sheens on the silver, in large soft patches: brass above the middle, rose below it.
    colour = mix(colour, (228, 214, 164), 0.34 * step(0.26, 0.42, f) * step(0.64, 0.50, f) * step(20, 28, d) * step(84, 64, d) * (0.35 + 0.65 * noise(d * 0.12 + 2, h * 0.16, 8)))
    colour = mix(colour, (252, 216, 198), 0.36 * step(0.48, 0.62, f) * step(0.84, 0.72, f) * step(20, 28, d) * step(80, 62, d) * (0.30 + 0.70 * noise(d * 0.14 + 7, h * 0.18, 18)))
    colour = mix(colour, (168, 192, 206), 0.30 * step(0.10, 0.24, f) * step(0.48, 0.34, f) * step(0.45, 0.75, noise(d * 0.11 + 4, h * 0.14, 28)))

    # Tiny scales deep in the skin: rows of faint dots on the flank, none on the hump, the belly and the tail stalk.
    row = ys // 3
    column = (xs + 2 * (row % 2)) // 4
    dot = ((xs + 2 * (row % 2)) % 4 < 2) & (ys % 3 == 0)
    shown = step(0.13, 0.30, f) * step(0.72, 0.56, f) * step(20, 27, d) * step(82, 66, d) * (0.65 + 0.35 * paintkit.cell_random(column, row, 5))
    colour = mix(colour, ramp(tone, STOPS, DOTS), 0.55 * shown * dot)
    line = np.interp(d, *LATERAL_LINE)
    colour = mix(colour, (142, 146, 130), 0.26 * (np.abs(h - line) < 0.13) * (d > 22) * (d < 84))

    # Bare flesh of the hump: smooth, with a soft gleam along its shoulder.
    colour = mix(colour, (124, 141, 146), 0.34 * step(0.03, 0.10, f) * step(0.24, 0.13, f) * step(16.5, 20, d) * step(42, 30, d))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= (1 + 0.05 * (noise(d * 0.25, h * 0.3, 1) - 0.5))[..., None]
    # below its widest line the flank turns away from the light; this softens the edge there
    colour *= np.interp(k, [3.6, 4.6, 5.0, 5.05, 6.0], [1.0, 0.95, 0.92, 1.03, 1.02])[..., None]
    # a dark line where the dorsal fin stands on the body
    colour *= (1 - 0.18 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END))[..., None]
    # shadow behind the gill cover, and the orange wash round the roots of the paired fins and the anal fin
    colour *= (1 - 0.24 * step(GILL_RING + 1.30, GILL_RING + 1.0, ring) * step(2.5, 3.2, k) * (k < 7.6))[..., None]
    wash = np.maximum.reduce([step(1.3, 0.3, np.hypot((d - 24.6) / 2.6, (h - 4.4) / 2.0)), 0.5 * step(1.3, 0.3, np.hypot((d - 44.5) / 2.8, (h - 1.4) / 1.6)),
                              0.45 * step(1.8, 0.0, h - bot(d)) * step(57, 60, d) * step(73, 69, d)])
    colour = mix(colour, ORANGE, 0.62 * wash)
    colour = mix(colour, (240, 190, 140), 0.40 * step(0.74, 0.80, f) * step(0.94, 0.86, f) * step(24, 30, d) * step(60, 50, d) * step(0.40, 0.65, noise(d * 0.22, h * 0.5, 41)))
    # The skin runs out on the root of the tail fin, whose colour it takes on.
    ends = FIRST_CAUDAL - 0.05 + 0.32 * paintkit.cell_random(ys // 3, 7, 19)
    colour = mix(colour, ramp(f, [0.0, 0.3, 0.6, 1.0], [(128, 138, 136), (172, 182, 174), (206, 208, 196), (222, 218, 204)]), 0.50 * step(ends, ends + 0.25, ring))
    # The front of the hump belongs to the back; a shadow lies in the fold where it rises from the head.
    front = step(3.0, 2.4, k) * (ring > CHEEK_RING)
    head = mix(paint_head(h, d, k, ring, f), colour * (1 - 0.30 * step(CHEEK_RING + 0.45, CHEEK_RING, ring))[..., None], front)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_head(h, d, k, ring, f):
    """Smooth: a slate crown above silver cheeks with a brassy sheen, and a white throat."""
    border = np.interp(d, [0.0, 4.0, 8.0, 14.0, 20.0], [9.0, 9.7, 10.3, 11.2, 11.4])
    over = h - border + 1.0 * (noise(d * 0.45, h * 0.45, 2) - 0.5) + 0.4 * (noise(d * 1.3, h * 1.3, 4) - 0.5)
    head = ramp(over, [-9.0, -6.0, -3.5, -1.4, 0.0, 1.0, 2.2, 3.6],
                [(252, 249, 243), (253, 248, 240), (246, 243, 232), (226, 228, 218), (186, 198, 196), (138, 153, 158), (104, 120, 127), (86, 101, 109)])
    sides = step(0.95, 0.86, f)     # on the level throat a height says nothing about the place
    head = mix(head, (222, 196, 138), 0.42 * step(0.48, 0.68, noise(d * 0.40 + 5, h * 0.45, 3)) * step(0.4, -0.8, over) * step(8, 11, d) * sides)
    head = mix(head, (150, 172, 188), 0.38 * step(0.50, 0.70, noise(d * 0.45 + 11, h * 0.5, 6)) * step(0.8, -0.2, over) * step(-4.0, -2.0, over))

    # Cheek, then the gill cover behind the edge of the preopercle: relief from soft light and shade.
    heights = [3.4, 4.8, 7.0, 9.4, 11.4]
    lengths = [12.2, 14.6, 15.9, 16.2, 15.8]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 12.4)
    head *= (1 - 0.13 * ~behind * (d > 10) * (h < 11.6) * sides * step(1.5, 0.2, crease))[..., None]
    head = mix(head, (252, 244, 222), 0.50 * behind * sides * step(0.15, 0.6, crease) * step(3.2, 1.0, crease) * step(12.2, 10.6, h))
    head = mix(head, (104, 106, 98), 0.55 * sides * (crease < 0.16) * step(11.6, 10.4, h))
    seam, _ = paintkit.polyline_distance(d, h, [(15.4, 5.0), (18.0, 4.0), (20.6, 4.2)])
    head = mix(head, (170, 160, 142), 0.45 * (seam < 0.15) * sides)
    # pale, slightly rosy skin along the free edge of the gill cover
    head = mix(head, (240, 216, 196), 0.55 * (ring > GILL_RING - 0.13) * (k > 3.15) * (k < 7.3))
    head = mix(head, (112, 108, 100), 0.45 * (np.abs(ring - GILL_RING + 0.17) < 0.030) * (k > 2.9) * (k < 7.0))

    # The fleshy, pale edge of the snout above the mouth.
    cleft = mouth(d)
    height = np.interp(d, [0, 4.0, 7.4], [0.85, 0.90, 0.55])
    front = (d < 7.9) & (h > cleft - 0.8)
    lip = front & (h < cleft + height)
    head = mix(head, (246, 218, 200), 0.80 * lip)
    head = mix(head, (142, 132, 124), 0.42 * front * ~lip * (d > 1.0) * (h < cleft + height + 0.26))
    head = mix(head, (134, 94, 86), 0.70 * front * (d < 7.7) * (h < cleft + 0.22))
    # The nostril: a dark hole close before the eye, with a pale flap of skin on it.
    head = mix(head, (200, 200, 190), 0.40 * (np.hypot((d - 7.35) / 0.80, (h - 10.75) / 0.60) < 1))
    return mix(head, (48, 48, 50), 0.80 * (np.hypot((d - 7.6) / 0.50, (h - 10.70) / 0.36) < 1))


def paint_jaw(attrs):
    """The lower jaw: a pale rosy lip, white below."""
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(238, 206, 188), (246, 224, 208), (250, 238, 226), (250, 244, 236), (248, 244, 238)])
    colour = mix(colour, (178, 150, 138), 0.40 * (np.abs(k - 1.62) < 0.10) * (d > 2.6))
    colour *= (1 - 0.38 * step(2.6, 1.7, d))[..., None]      # the front looks forwards, into the light
    return mix(colour, (134, 94, 86), 0.50 * (k < 1.13))


def paint_eye(attrs):
    """A silver iris with a brassy ring around the pupil, and one highlight; around it the rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.5, 0.0, 0.5, 0.95], [(244, 238, 216), (232, 224, 198), (204, 200, 178), (156, 158, 146), (122, 128, 124)])
    colour = np.where((radius < 0.66)[..., None], (240, 212, 142), colour)
    colour = np.where((radius < 0.54)[..., None], (14, 15, 18), colour)
    rim = ramp(b, [-1.3, -0.4, 0.3, 0.8, 1.3], [(226, 222, 208), (208, 206, 192), (178, 182, 174), (140, 150, 150), (122, 134, 136)])
    colour = np.where((radius > 1.0)[..., None], rim, colour)
    colour = mix(colour, (62, 66, 66), 0.70 * (radius > 0.90) * (radius <= 1.05))
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.24)) < 0.12)[..., None], (246, 248, 246), colour)


THIN = 0.0064   # half the thickness of a drawn ray, a little more than half a texel


def rays_of(m, colour, ray_colour, strength=1.0, branch=0.55, first=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length; where they
    stand closer than the texels can tell apart, they are left out."""
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= first)
    return mix(colour, ray_colour, strength * ((m.ray < THIN) | twig) * step(1.6 / DENSITY, 3.0 / DENSITY, m.gap))


def cut(m, dip=0.03):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


def grey_fin(m, light, dark, orange, reach, front=1.0, branch=0.55, first=1):
    """A clear grey fin with darker rays and an orange wash from its root as far as `reach`."""
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [light, light, np.add(light, dark) / 2, np.add(np.multiply(light, 0.4), np.multiply(dark, 0.6))])
    colour *= (1 + 0.07 * (noise(m.position * 14, m.along * 3, 7) - 0.5))[..., None]
    colour = rays_of(m, colour, dark, 0.50, branch=branch, first=first)
    colour = mix(colour, ORANGE, orange * step(reach, 0.05, m.along + 0.20 * np.abs(m.position - 0.4)))
    return mix(colour, np.multiply(dark, 0.9), front * 0.5 * ((m.ray < 0.013) & (m.cell + m.across < 1.4)))


def paint_dorsal(m):
    return grey_fin(m, (206, 212, 202), (134, 144, 144), 0.10, 0.5, branch=0.60, first=2), cut(m, 0.015)


def paint_anal(m):
    return grey_fin(m, (248, 236, 220), (196, 184, 168), 0.78, 0.85, front=0.6), cut(m, 0.02)


def paint_pectoral(m):
    """It faces upwards and gets more light than the flank."""
    return grey_fin(m, (190, 184, 168), (124, 126, 122), 0.75, 0.65, branch=0.60), cut(m, 0.03)


def paint_pelvic(m):
    return grey_fin(m, (204, 194, 176), (146, 142, 134), 0.85, 0.80), cut(m, 0.03)


def paint_caudal(m):
    colour = grey_fin(m, (212, 215, 204), (146, 154, 152), 0.0, 0.5, front=0.0, branch=2.0, first=0)
    return mix(colour, (128, 137, 138), 0.45 * step(0.88, 0.98, np.abs(m.position * 2 - 1))), cut(m, 0.02)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(attrs)[skin]
    alpha |= skin
    k, ring = attrs[..., 3], attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (204, 146, 134)), ("gills", (92, 72, 68))):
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
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink, 0))


def animations():
    clips = {}

    # Hovering in the current: calm strokes of the long pectoral fins in turn, the tail sways slowly.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 2.0, 50), ("tail", 3.6, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (5 + 10 * animkit.sine(phase, 3, l)), s * (2 + 9 * animkit.sine(phase, 3, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 2, l), 0, s * 4 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))     # it breathes
    idle.rotate("dorsal_fin_1", lambda phase: (0, 0, 1.5 * animkit.sine(phase, 1, 60)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.022 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two beats a second. The deep front stays stiff, the thin tail stalk drives the large fin.
    swim = animkit.Clip(0.5, 14)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.0, 50), ("tail", 9.5, 105), ("caudal_fin", 13.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (12 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (4, sign * 6, 0))
    fold_dorsal(swim, 4, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 9.0, 50), ("tail", 16.0, 105), ("caudal_fin", 20.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (-12, sign * 34, sign * 8))
        dart.hold(f"pelvic_{side}", "rotation", (-10, sign * 24, sign * 10))
    fold_dorsal(dart, 17, 0.06)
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
    flop.track("root", "position", lambda phase: (0, float(-y(11.5)) + 6.2 * U + 0.25 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (-12, s * (34 - 5 * max(0.0, curl(phase))), s * 8))
        flop.hold(f"pelvic_{side}", "rotation", (-10, sign * 24, sign * 10))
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
