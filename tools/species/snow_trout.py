"""Common snowtrout (Schizothorax richardsonii): model, texture and animations.

    python tools/species/snow_trout.py            writes the three asset files
    python tools/species/snow_trout.py --layout   writes a texture that shows the layout instead

A carp relative of Himalayan torrents, of 30 cm total length at real size: 16 units to the block, so 4.8 units from
the snout to the tips of the tail. Lengths `d` behind the tip of the snout and heights `h` above it are given in percent
of the total length, as measured from photographs of fish lying on their side and from the plate in Day's Fishes of
India; the belly is at y = 0.2. The gill cover ends at 17.5 %, the body is 17 % deep and nearly round, the dorsal fin
begins at 40.5 %, a little before the pelvic fins, the short anal fin at 62 %, and the scales end at 82 %.

A fish of strong currents that scrapes algae off the rocks: a low, blunt, round snout with the mouth across its underside,
the lower jaw with a hard cutting edge and a fleshy plate of papillae behind it, two pairs of short barbels. The scales are
so small, about a hundred along the side, that the skin looks smooth: they are painted as a fine grain only.
"""
import argparse
import copy

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "snow_trout"
WIDTH, HEIGHT = 512, 256
LENGTH = 4.8
U = LENGTH / 100            # one percent of the length
DENSITY = 4.6 / U           # texels per unit: a texel is about 0.65 mm of fish
EYE_DENSITY = 10.0 / U
SNOUT = 0.555               # height of the tip of the snout


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return SNOUT + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.3, -1.5, 1.65),
    (1.1, 2.75, -2.2, 2.95),
    (2.8, 3.8, -3.3, 3.60),
    (4.6, 4.8, -3.9, 3.95),
    (6.6, 5.7, -4.2, 4.25),
    (10.5, 7.2, -4.7, 4.85),
    (15.4, 8.5, -5.4, 5.35),
    (19.0, 9.2, -6.0, 5.70),
    (25.0, 9.8, -6.8, 6.15),
    (33.0, 10.0, -7.3, 6.30),
    (40.0, 9.8, -7.4, 6.10),
    (51.0, 8.4, -6.8, 5.40),
    (60.5, 7.0, -5.8, 4.50),
    (69.5, 5.8, -4.1, 3.40),
    (76.0, 5.2, -3.3, 2.50),
    (82.0, 5.0, -3.2, 1.70),
    (85.0, 5.2, -3.4, 1.40),
])
MOUTH_CORNER = 4.6
JAW_TIP = 2.0                     # the cutting edge of the lower jaw, behind the tip of the snout
JOINTS = (40.0, 69.5, 81.0)       # body | rear | tail | caudal fin; the dorsal fin stands on the rear, so its joint lies before it
AXIS = 0.9                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back. The body is almost a cylinder: seven
# facets a side, each looking a clearly different way.
BODY_SHAPE = [(0.36, 0.032), (0.68, 0.125), (0.885, 0.290), (1.00, 0.640), (0.90, 0.830), (0.55, 0.957)]
REAR_SHAPE = [(0.37, 0.036), (0.69, 0.135), (0.885, 0.300), (1.00, 0.625), (0.89, 0.815), (0.53, 0.948)]
TAIL_SHAPE = [(0.46, 0.050), (0.79, 0.170), (0.95, 0.330), (1.00, 0.57), (0.92, 0.760), (0.58, 0.915)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.008, 0.024, 0.029, 0.019, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the lower edge of the upper jaw: the round underside of the snout, then the nearly level mouth."""
    return np.interp(d, [0.0, 1.1, 2.8, MOUTH_CORNER], [-1.45, -2.05, -2.45, -2.5])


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
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above. The very
    first ring stays flat, or the faces that close it would be bent."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, 1.1, MOUTH_CORNER], [0.0, 0.018, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.002, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.98, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.44, 0.020), (0.80, 0.070), (0.97, 0.165), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    cheek = section([10.5, 10.5, 10.5, 10.5, 10.5, 10.1, 8.9, 7.6], [(0.40, 0.022), (0.76, 0.085), (0.945, 0.190), (1.0, 0.66), (0.88, 0.83), (0.52, 0.955)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    at = EYE["d"]
    eye = section([at, at, at, at, at, at, 6.3, 6.0], [(0.42, 0.02), (0.78, 0.078), (0.96, 0.18), (1.0, 0.7), (0.88, 0.84), (0.50, 0.955)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (10.5 - MOUTH_CORNER)
    gill = section([13.8, 13.8, 14.1, 15.2, 17.5, 17.2, 15.1, 12.2], [(0.37, 0.028), (0.70, 0.110), (0.905, 0.260), (1.0, 0.61), (0.92, 0.81), (0.56, 0.95)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.006, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 0.97
    fork[:, 2] += np.array([1.6, 2.0, 2.7, 3.4, 3.4, 2.7, 2.0, 1.6]) * U
    return [
        snout(0.0, [(0.50, 0.07), (0.84, 0.30), (1.0, 0.64)]),
        snout(1.1, [(0.50, 0.05), (0.84, 0.21), (1.0, 0.52)]),
        snout(2.8, [(0.46, 0.035), (0.81, 0.15), (0.98, 0.38)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([24.5, 24.5, 24.5, 24.5, 24.5, 24.5, 23.5, 21.5], BODY_SHAPE),
        section(32.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(51.0, REAR_SHAPE),
        section(60.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(75.5, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 6, 10, 13, 15
EYE = dict(d=6.7, h=2.05, radius=1.50 * U)
EYE_RIM = 1.06   # the eye itself ends here
SOCKET = 1.24    # and the raised rim of the socket here
EYE_SIZE = 2 * int(np.ceil(EYE["radius"] * SOCKET * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (408, 2), "dorsal": (2, 134), "anal": (92, 134), "pectoral": (182, 134), "pelvic": (274, 134),
          "eye": (362, 134), "jaw": (412, 126), "mouth": (448, 134), "gills": (458, 134), "nose": (468, 134), "stump": (478, 134),
          "barbel_snout": (440, 150), "barbel_mouth": (440, 158)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 40.6, 52.2
ANAL_START, ANAL_END = 62.0, 68.0

# The right barbels from root to tip: distance from the middle, height, place along the length, width there.
# They are short, hardly longer than the eye is wide.
BARBELS = {"barbel_snout": [(2.35, -1.5, 1.7, 0.75), (3.0, -2.9, 2.1, 0.62), (3.2, -4.2, 3.3, 0.40)],
           "barbel_mouth": [(3.55, -2.4, 4.5, 0.85), (4.25, -3.9, 5.3, 0.70), (4.45, -5.2, 6.9, 0.42)]}


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


# Free edges of dorsal and anal fin, from the tip of the longest ray to that of the last. The dorsal fin is slightly
# hollow; the anal fin is narrow and long and laid back, with a rounded end.
DORSAL_EDGE = [(49.8, 19.3), (50.8, 17.4), (51.7, 15.6), (52.6, 14.1), (53.5, 12.9), (54.5, 11.9), (55.5, 11.2), (56.6, 10.7)]
ANAL_EDGE = [(71.6, -13.9), (73.0, -12.8), (73.9, -11.6), (74.4, -10.4), (74.6, -9.2), (74.5, -8.1), (74.1, -7.1), (73.5, -6.2)]


def edge(points, count):
    """Tips of all rays: two short ones that lean on the longest in front, then `count` along the free edge."""
    points = np.asarray(points, float)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    along = np.linspace(0, way[-1], count)
    tips = [(np.interp(w, way, points[:, 0]), np.interp(w, way, points[:, 1])) for w in along]
    first = (DORSAL_START, top(DORSAL_START)) if points[0, 1] > 0 else (ANAL_START, bot(ANAL_START))
    return [tuple(f + share * (t - f) for f, t in zip(first, tips[0])) for share in (0.36, 0.72)] + tips


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    # The last unbranched ray of the dorsal fin is a strong bony spine; eight branched rays follow it.
    bases = np.concatenate([[DORSAL_START, 41.4], np.linspace(42.3, DORSAL_END, 9)])
    dorsal = between(bases, edge(DORSAL_EDGE, 9))
    bases = np.concatenate([[ANAL_START, 62.6], np.linspace(63.2, ANAL_END, 6)])
    anal = between(bases, edge(ANAL_EDGE, 6), down=True)

    # Tail fin: forked, with broad lobes, the upper one pointed and the lower one a little blunter.
    spread = np.linspace(-1, 1, 19)
    share = [0, 0.15, 0.35, 0.55, 0.72, 0.86, 0.94, 1.0]
    caudal = []
    for t in spread:
        s = abs(t)
        far = np.interp(s, share, [91.0, 92.2, 94.9, 97.5, 99.2, 100.0, 99.9, 98.3] if t > 0 else [91.0, 92.2, 94.7, 97.0, 98.5, 99.2, 98.8, 96.9])
        wide = np.interp(s, share, [0, 1.4, 3.8, 6.4, 8.6, 10.2, 11.0, 11.4])
        caudal.append((((81.8 + 1.0 * (1 - s)) * U, y(AXIS + 3.8 * t)), (far * U, y(AXIS + np.sign(t) * wide))))

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 12):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [5.2, 7.6, 10.4, 12.7, 14.1, 14.4, 13.2]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-27, -10, 3]))
        base = np.array([0.3 * t, 1.2 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 9):
        length = np.interp(t, [-1, -0.6, -0.1, 0.4, 0.8, 1], [5.6, 8.2, 10.6, 12.0, 12.1, 10.8]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -7, 11]))
        base = np.array([0.0, 1.15 * t]) * U
        pelvic.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    more = dict(pad=0.024, embed=0.06)
    return {
        "dorsal": Fin(dorsal, [0, 2, 5, 10], **more),
        "anal": Fin(anal, [0, 2, 4, 7], **more),
        "caudal": Fin(caudal, [0, 3, 6, 12, 15, 18], pad=0.024, embed=0.13),
        "pectoral": Fin(pectoral, [0, 4, 11], **more),
        "pelvic": Fin(pelvic, [0, 3, 8], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it. They are held out low and
# rather level, as a fish does that the current presses against the rocks.
PECTORAL_ORIGIN = np.array([4.60 * U, y(-3.7), z(17.3)])
PECTORAL_ALONG = unit([0.44, -0.17, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.68, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.6 * U, y(-6.8), z(43.6)])
PELVIC_ALONG = unit([0.34, -0.30, 0.89])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.66, -0.75, 0]), PELVIC_ALONG))


def add_barbel(mesh, name, side, mirrored, stations=(0, 1, 2), wide=1.0):
    """One strip that lies aslant, so that it shows from the side as well as from above and in front."""
    points = np.array([station[:3] for station in BARBELS[name]])
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    across = unit([0.55, 0.35, 0.76])
    left, middle, rows = LAYOUT[name][0] + 2, LAYOUT[name][1] + 3, []
    for i in stations:
        half = BARBELS[name][i][3] / 2 * wide
        ends = [points[i] + s * half * across for s in (-1, 1)]
        rows.append([((side * p[0] * U, float(y(p[1])), float(z(p[2]))), (left + arc[i] * DENSITY * U, middle + 2 * s), (arc[i] / arc[-1], s)) for p, s in zip(ends, (-1, 1))])
    for (a, b), (c, d) in zip(rows, rows[1:]):
        quad = [a, c, d, b]
        mesh.add([p for p, _, _ in quad], [uv for _, uv, _ in quad], outward=(side, 0.6, 0), island=name, attrs=[k for _, _, k in quad], mirrored=mirrored)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(0)), 0))
    body = model.bone("body", "root", (0, float(y(0)), float(z(34))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(-2.7)), float(z(5.0))))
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
        if i < CORNER_RING - 1 and k >= WIDEST:  # underside of the nose, before the mouth
            mesh.add(points, patch("nose"), outward=(0, -1, -0.3), island="nose")
        elif i < CORNER_RING and k >= WIDEST:   # palate and back of the mouth
            # a little inside the lips and the lower jaw, or its corners would show through the skin
            mesh.add([p * (0.90, 1, 1) + (0, 0.003 if j == WIDEST else 0.007, 0) for p, j in zip(points, (k, k, k + 1, k + 1))], patch("mouth"), inside=(0, y(8), z(2)), island="mouth")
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
    for index, mesh, reach, turn in ((FIRST_REAR, rear, 0.108, 0.21), (FIRST_TAIL, tail, 0.070, 0.31), (FIRST_CAUDAL, caudal, 0.052, 0.34)):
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
    ring = loft.rings[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        caudal.add([ring[j] * (side, 1, 1) for j, side in ((k, 1), (k + 1, 1), (k + 1, -1), (k, -1))], patch("stump"), outward=(0, 0, 1), island="stump")

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.024):
        lip, *below = chin_points(d, scale)
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.002, z(d)), *below], d)
    chin = Loft([jaw_ring(JAW_TIP, 0.97, tongue=0.004), jaw_ring(5.0, 1.015) - (0, 0.005, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-2.2), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)
    for name in BARBELS:
        for side in (1, -1):
            add_barbel(body, name, side, mirrored=side < 0)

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

    # From afar the front of the nose is flat, or the few points left of its curve would form a beak.
    blunt = copy.copy(loft)
    blunt.rings = [loft.rings[0] * (1, 1, 0) + (0, 0, z(0.4)), *loft.rings[1:]]
    model.add_far(blunt, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0092)
    close_far(model)
    for side in (1, -1):    # from afar one face is enough for the longer pair of barbels
        add_barbel(model.far["body"], "barbel_mouth", side, mirrored=True, stations=(0, 2), wide=1.3)
    return model, parts


def close_far(model):
    """The far skin is a tube: closes it at the snout and, for the view from behind, at the ends of the tail's scales."""
    head = model.far["body"]
    front = z(MOUTH_CORNER) - 0.05
    for face in list(head.faces):
        if face.island != "skin" or max(p[0] for p in face.points) <= 0:
            continue
        rim = [(p, uv) for p, uv in zip(face.points, face.uvs) if p[2] < front]
        if len(rim) == 2 and min(p[2] for p in face.points) < front < max(p[2] for p in face.points):
            (a, uv_a), (b, uv_b) = rim
            head.add([a, b, (-b[0], *b[1:]), (-a[0], *a[1:])], [(u + 1, v) for u, v in (uv_a, uv_b, uv_b, uv_a)],
                     outward=(0, 0, -1), island="skin", mirrored=True)
    wall = [face for face in model.mesh("caudal_fin").faces
            if face.island == "stump"]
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

    foot, dome = circle(SOCKET, -0.012), circle(0.78, 0.032)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.024)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the back to the belly by share of the girth. A flank that faces east or west shows little more than half of
# what is painted, so the silver is almost white.
SKIN = ([0.00, 0.08, 0.16, 0.24, 0.31, 0.38, 0.47, 0.58, 0.74, 1.00],
        [(62, 64, 48), (72, 74, 54), (94, 93, 67), (126, 121, 88), (168, 161, 124), (208, 201, 168), (233, 230, 208), (244, 243, 230), (251, 250, 243), (255, 253, 248)])
# On the head by the corners of the rings instead of by girth: the dark crown ends above the eye.
HEAD = ([0.0, 1.0, 2.0, 2.7, 3.0, 3.3, 4.0, 5.2, 7.0],
        [(78, 76, 55), (88, 85, 61), (112, 106, 75), (150, 138, 98), (200, 186, 138), (240, 228, 184), (253, 246, 218), (255, 250, 236), (255, 252, 245)])
LATERAL_LINE = ([15.0, 18.0, 22.0, 28.0, 38.0, 50.0, 62.0, 74.0, 85.0],
                [3.4, 2.6, 1.9, 1.3, 0.9, 0.8, 0.9, 1.0, 1.0])
COLUMN = 4                                      # length of a scale in texels
ROW = ([18, 40, 57, 72, 84], [0.72, 0.74, 0.68, 0.60, 0.56])   # distance of the rows of scales


def girths(d, ring, t):
    """How far round the body a place lies below the lateral line, in percent of the length."""
    at_line, girth = [], []
    for points in rings():
        share = Loft.share(points)
        line = y(np.interp((points[:, 2] + LENGTH / 2) / U, *LATERAL_LINE))
        at_line.append(np.interp(0.0, points[:, 1][::-1] - line[::-1], share[::-1]))
        girth.append(np.sum(np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))) / U)
    index = np.arange(len(girth))
    return (t - np.interp(ring, index, at_line)) * np.interp(ring, index, girth)


def speckles(d, s, size, chance, low, high, seed):
    """Small irregular spots, at most one to each cell of `size`: 1 inside, 0 outside, soft over the last bit."""
    cx, cy = np.floor(d / size), np.floor(s / size)
    best = np.zeros(np.shape(d))
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            a, b = cx + i, cy + j
            there = paintkit.cell_random(a, b, seed) < chance
            x = (a + 0.2 + 0.6 * paintkit.cell_random(a, b, seed + 1)) * size
            v = (b + 0.2 + 0.6 * paintkit.cell_random(a, b, seed + 2)) * size
            radius = low + (high - low) * paintkit.cell_random(a, b, seed + 3)
            long = 1.0 + 0.7 * paintkit.cell_random(a, b, seed + 4)
            best = np.maximum(best, there * step(radius + 0.12, radius - 0.08, np.hypot((d - x) / long, v - s)))
    return best


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, (h - SNOUT) / U
    xs = np.mgrid[0:HEIGHT, 0:WIDTH][1]
    s = girths(d, ring, t)
    row = s / np.interp(d, *ROW)
    j = np.floor(row + 0.5)
    x = xs + 2 * (j % 2)
    u, v, i = (x % COLUMN) / (COLUMN - 1), np.abs(row - j), x // COLUMN
    chance = paintkit.cell_random(i, j + 60, 5)

    # the edge of the dark back is uneven, in large soft clouds
    colour = ramp(np.clip(t + 0.035 * (noise(d * 0.16, t * 5, 6) - 0.5), 0, 1), *SKIN)
    brass = step(0.14, 0.24, t) * step(0.62, 0.42, t) * np.interp(noise(d * 0.12, t * 4, 8), [0.25, 0.75], [0.35, 1.0])
    colour = mix(colour, (232, 206, 124), 0.40 * brass)
    colour = mix(colour, (222, 236, 240), 0.35 * step(0.46, 0.58, t) * step(0.86, 0.72, t) * np.interp(noise(d * 0.13 + 3, t * 4, 9), [0.3, 0.7], [0, 1]))
    # minute scales: only a grain. On the back each shows as a small brassy glint, on the flank as a faint shade.
    grain = step(1.02, 0.80, t)
    glint = (u > 0.3) * (u < 0.9) * (v < 0.34)
    colour = mix(colour, (216, 198, 136), 0.24 * glint * step(0.02, 0.12, t) * step(0.42, 0.26, t) * (0.40 + 0.6 * chance))
    colour *= (1 + grain * np.interp(t, [0.0, 0.2, 0.45, 0.8], [0.060, 0.060, 0.045, 0.025]) * (glint * 1.0 - 0.9 * (u < 0.2) - 0.5 * (v > 0.4) + 0.5 * (chance - 0.5)))[..., None]
    # fine dark speckles on back and upper flank, and a looser row of dashes along the lateral line
    where = step(5.4, 2.2, s) * step(16.5, 20.0, d) * step(0.02, 0.10, t)
    crowd = np.interp(noise(d * 0.17, s * 0.28 + 5, 44), [0.30, 0.62], [0.30, 1.0])      # they stand in loose crowds
    spots = np.maximum(speckles(d, s, 1.55, 0.50, 0.12, 0.34, 41), speckles(d + 0.7, s, 3.4, 0.42, 0.24, 0.46, 47)) * where * crowd
    colour = mix(colour, (58, 59, 47), 0.60 * spots * np.interp(s, [-3.0, 0.0, 3.5], [0.90, 0.85, 0.30]))
    dashes = speckles(d * 0.62, s + 0.35, 1.05, 0.62, 0.16, 0.32, 57) * step(1.4, 0.7, np.abs(s + 0.35)) * step(19, 24, d) * step(83, 78, d)
    colour = mix(colour, (66, 70, 60), 0.50 * dashes)
    # the line itself is fine and pale
    colour = mix(colour, (236, 226, 188), 0.55 * (np.abs(s) < 0.17) * (d > 17.8) * (d < 82))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.30, 0.50, 0.68, 0.84, 0.93, 1.0], [0.88, 0.95, 1.0, 1.02, 1.01, 1.0, 0.97, 0.98, 1.0])[..., None]
    colour *= (1 + 0.05 * (noise(d * 0.3, t * 7, 1) - 0.5))[..., None]
    # yellowish before the root of the tail fin
    colour = mix(colour, (232, 206, 118), 0.38 * step(73, 82, d) * step(0.12, 0.3, t))
    # the scales on the root of the tail turn towards the light behind; without this they would stand out as a pale patch
    colour *= (1 - 0.09 * step(FIRST_CAUDAL - 0.05, FIRST_CAUDAL + 0.05, ring))[..., None]
    # a dark line where the fins stand on the body
    colour *= (1 - 0.18 * (t < 0.022) * (d > DORSAL_START) * (d < DORSAL_END) - 0.06 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # shadow behind the gill cover, and the orange skin at the root of the pectoral fin
    colour *= (1 - 0.30 * step(GILL_RING + 1.17, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.6))[..., None]
    colour = mix(colour, (238, 164, 96), 0.65 * step(1.1, 0.7, np.hypot((d - 17.8) / 1.3, (h + 3.6) / 1.5)))
    return np.where((ring <= GILL_RING)[..., None], paint_head(h, d, k, ring, t), colour)


def paint_head(h, d, k, ring, t):
    """Smooth and without scales: an olive crown, a gill cover of pale gold and a fleshy, brownish snout."""
    fleck = noise(d * 0.6, t * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), *HEAD)
    head *= (1 + 0.06 * (noise(d * 0.8, t * 15, 3) - 0.5))[..., None]
    sides = step(0.95, 0.84, t)     # on the level throat a height says nothing about the place
    # small dark dots on the crown
    dots = speckles(d, t * 22, 1.7, 0.55, 0.16, 0.34, 71) * step(3.1, 2.4, k) * (d > 3.4)
    head = mix(head, (54, 54, 42), 0.45 * dots)
    # Cheek, then the gill cover behind the edge of the preopercle, which swings forward below.
    heights = [-4.6, -4.2, -3.2, -1.6, 0.6, 2.8, 4.6]
    lengths = [6.8, 8.2, 9.4, 10.2, 10.6, 10.6, 10.3]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & (h < 5.6)
    cheek = ~behind & (d > 4.7) & (h < 2.8)
    head *= (1 + cheek * sides * (0.04 * step(3.0, 0.6, np.hypot(d - 8.4, h + 1.2)) - 0.12 * step(1.0, 0.1, crease)))[..., None]
    fade = step(5.0, 3.4, h)
    head = mix(head, (255, 248, 220), 0.70 * fade * behind * sides * step(0.15, 0.5, crease) * step(2.4, 0.9, crease))
    # brass over the gill cover, a breath of rose where the blood shines through
    gold = step(10.4, 11.6, d) * step(5.4, 4.0, h) * step(-4.0, -1.0, h) * sides
    head = mix(head, (255, 228, 158), 0.50 * gold * np.interp(noise(d * 0.45, h * 0.55, 21), [0.25, 0.7], [0.30, 1.0]))
    rose = step(2.6, 0.8, np.hypot((d - 13.4) / 1.2, h - 0.6)) * sides
    head = mix(head, (255, 216, 184), 0.25 * rose)
    head = mix(head, (255, 246, 214), 0.45 * cheek * sides * step(0.4, 0.7, noise(d * 0.5, h * 0.5, 4)))
    head = mix(head, (150, 132, 88), 0.55 * sides * (crease < 0.16) * step(4.8, 3.6, h))
    # seam between gill cover and the bone below it, pale skin along the free edge with a fine line before it
    seam, _ = paintkit.polyline_distance(d, h, [(9.8, -2.9), (12.2, -3.8), (15.8, -4.0)])
    head = mix(head, (188, 170, 126), 0.50 * (seam < 0.16) * sides)
    head = mix(head, (244, 222, 170), 0.60 * (ring > GILL_RING - 0.11) * (k > 3.0) * (k < 6.7))
    head = mix(head, (166, 146, 102), 0.50 * (np.abs(ring - GILL_RING + 0.15) < 0.028) * (k > 3.0) * (k < 6.5))
    # the bright bone below the eye, reaching forward to the corner of the mouth
    bone, _ = paintkit.polyline_distance(d, h, [(4.2, -0.9), (6.4, -0.8), (8.4, 0.1)])
    head = mix(head, (255, 247, 222), 0.50 * step(0.9, 0.35, bone))

    # The snout: thick flesh, brownish above and rosy towards the lip, with a groove before the bone of the cheek.
    back = np.interp(h, [-2.6, -1.0, 1.0, 3.6], [3.5, 3.1, 2.9, 3.0])
    flesh = ramp(h, [-2.4, -1.2, 0.3, 1.8, 3.2], [(250, 212, 178), (244, 208, 166), (222, 192, 146), (168, 148, 106), (110, 102, 72)])
    head = mix(head, flesh, 0.92 * step(back + 0.35, back - 0.35, d))
    head = mix(head, (136, 114, 80), 0.36 * (np.abs(d - back - 0.10) < 0.13) * step(-2.4, -1.4, h) * step(2.4, 1.4, h))
    # the rim of the upper lip over the mouth
    cleft = mouth(d)
    head = mix(head, (238, 178, 146), 0.80 * (d < 4.9) * (h < cleft + 0.70) * (h > cleft - 0.3))
    head = mix(head, (122, 72, 56), 0.80 * (d > 1.7) * (d < 4.8) * (h < cleft + 0.24) * (h > cleft - 0.3))
    # nostril: a dark pit with a pale flap before it
    head = mix(head, (222, 200, 150), 0.55 * (np.hypot((d - 3.65) / 0.34, (h - 2.35) / 0.36) < 1))
    return mix(head, (40, 38, 28), 0.72 * (np.hypot((d - 4.1) / 0.34, (h - 2.35) / 0.27) < 1))


def paint_jaw(attrs):
    """The hard, pale cutting edge of the lower jaw in front, then the broad fleshy lip with its papillae, then smooth throat."""
    d, k = (attrs[..., 2] + LENGTH / 2) / U, attrs[..., 3]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(240, 190, 160), (246, 216, 190), (250, 234, 214), (252, 244, 230), (253, 247, 236)])
    plate = (d > 2.45) & (d < 3.9)
    colour = mix(colour, (236, 172, 144), 0.75 * plate)
    colour = mix(colour, (252, 212, 186), 0.45 * plate * ((xs + ys) % 2 == 0))
    colour = mix(colour, (232, 214, 160), 0.85 * step(2.60, 2.35, d))
    colour = mix(colour, (164, 108, 82), 0.50 * (np.abs(d - 4.0) < 0.14))
    return mix(colour, (122, 72, 56), 0.45 * (k < 1.10))


def paint_barbel(attrs):
    """Fleshy, paler towards the tip."""
    return ramp(attrs[..., 0], [0.0, 0.5, 1.0], [(196, 152, 112), (216, 172, 132), (236, 200, 164)])


def paint_eye(attrs):
    """A golden iris that turns orange towards the pupil, dusky above, and one highlight; around it the raised rim of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.4, 0.2, 0.9], [(252, 236, 180), (248, 222, 142), (230, 192, 106), (160, 132, 78)])
    colour = mix(colour, (142, 114, 66), 0.40 * step(0.70, 0.92, radius))
    colour = np.where((radius < 0.64)[..., None], (252, 186, 84), colour)
    colour = np.where((radius < 0.50)[..., None], (14, 13, 15), colour)
    colour = np.where((radius > 0.95)[..., None], (70, 62, 40), colour)
    rim = ramp(b, [-1.3, -0.4, 0.4, 1.2], [(246, 236, 206), (228, 212, 172), (164, 148, 104), (100, 94, 64)])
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


# An upright sheet gets little light, the paired fins get much, so the same orange is painted in two strengths.
def paint_dorsal(m):
    """Olive grey with a rusty tip, and in front the strong bony spine with teeth along its rear edge."""
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], [(176, 168, 132), (184, 174, 140), (186, 158, 122), (190, 136, 98)])
    colour *= (1 + 0.07 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.14 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, (112, 98, 72), 0.60, branch=0.60, first=2)
    behind = m.across * m.gap * DENSITY     # texels behind the spine
    spine = (m.cell + m.across < 2.0) | ((m.cell == 2) & (behind < 1.0))
    teeth = (m.cell == 2) & (behind >= 1.0) & (behind < 2.1) & (np.floor(m.along * 22) % 2 == 0) & (m.along > 0.12) & (m.along < 0.86)
    colour = mix(colour, (82, 74, 54), 0.80 * spine)
    return mix(colour, (92, 82, 60), 0.75 * teeth), cut(m, first=2)


def paint_anal(m):
    """Yellowish at the root, orange-red towards the edge, paler along the front ray."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(255, 230, 182), (255, 206, 144), (254, 178, 116), (250, 186, 138)])
    colour *= (1 + 0.07 * (noise(m.position * 30, m.along * 5, 11) - 0.5))[..., None]
    colour = rays_of(m, colour, (206, 112, 66), 0.45, branch=0.60, first=2)
    return mix(colour, (252, 214, 168), 0.65 * ((m.ray < 1.0 / DENSITY) & (m.cell + m.across < 2.4))), cut(m, first=2)


def paint_pelvic(m):
    """As the anal fin; this sheet faces upwards and gets more light."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(206, 172, 122), (204, 148, 90), (196, 124, 74), (192, 136, 98)])
    colour *= (1 + 0.07 * (noise(m.position * 24, m.along * 5, 12) - 0.5))[..., None]
    colour = rays_of(m, colour, (150, 86, 50), 0.40, branch=0.60, first=1)
    return mix(colour, (224, 180, 134), 0.65 * ((m.ray < 1.0 / DENSITY) & (m.cell == 0))), cut(m, 0.03)


def paint_pectoral(m):
    """Orange, yellowish towards the inner edge; the front rays are dusky."""
    colour = ramp(m.along, [0.0, 0.2, 0.55, 1.0], [(224, 160, 92), (218, 148, 84), (208, 134, 78), (190, 134, 92)])
    colour = mix(colour, (226, 184, 122), 0.45 * step(0.45, 1.0, m.position))
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, 14) - 0.5))[..., None]
    colour = rays_of(m, colour, (148, 88, 50), 0.38, branch=0.60, first=1)
    return mix(colour, (116, 92, 62), 0.70 * step(0.20, 0.05, m.position)), cut(m, 0.012)


def paint_caudal(m):
    """Olive grey with rust in both lobes, stronger in the lower one, and a dusky rear edge. Position 0 is the lowest ray."""
    low, outer = step(0.62, 0.30, m.position), step(0.12, 0.40, np.abs(m.position - 0.5))
    colour = ramp(m.along, [0.0, 0.3, 0.7, 0.9, 1.0], [(196, 178, 126), (180, 166, 126), (166, 148, 116), (140, 122, 98), (104, 92, 78)])
    rust = ramp(m.along, [0.0, 0.3, 0.7, 0.9, 1.0], [(214, 168, 110), (224, 150, 94), (220, 128, 78), (184, 102, 66), (118, 78, 60)])
    colour = mix(colour, rust, outer * (0.42 + 0.48 * low) * step(0.0, 0.25, m.along))
    colour *= (1 + 0.06 * (noise(m.position * 36, m.along * 6, 13) - 0.5))[..., None]
    colour = rays_of(m, colour, mix(np.array((104, 92, 68.0)) * np.ones_like(colour), (148, 78, 46), low), 0.52, branch=0.50)
    # the outermost rays of both lobes are dark
    return mix(colour, (100, 84, 60), 0.55 * step(0.040, 0.012, 0.5 - np.abs(m.position - 0.5))), cut(m, 0.010)


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(attrs)[skin]
    alpha |= skin
    ring = attrs[..., 4]
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye), ("barbel_snout", paint_barbel), ("barbel_mouth", paint_barbel)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (178, 112, 92)), ("gills", (112, 96, 68)), ("nose", (246, 212, 184)), ("stump", (138, 124, 88))):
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

    # Holding its place close to the rocks: pectorals spread out and trimming, the tail working gently against the current.
    idle = animkit.Clip(2.6, 60)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 2.2, 50), ("tail", 4.0, 100), ("caudal_fin", 5.6, 150)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-13 + 9 * animkit.sine(phase, 4, l)), s * 6 * animkit.sine(phase, 4, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.028 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.2 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 1.2 lengths a second: two beats a second that run through the rear half.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.4, 50), ("tail", 10.0, 105), ("caudal_fin", 13.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (5 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (5, 0, sign * 3))
    fold_dorsal(swim, 5, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.5, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 23, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (10, sign * 13, sign * 6))
    fold_dorsal(dart, 22, 0.030)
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
    flop.track("root", "position", lambda phase: (0, -0.23 + 0.28 * max(0.0, -curl(phase)), 0))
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
