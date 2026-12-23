"""Ruffe (Gymnocephalus cernua): model, texture and animations.

    python tools/species/ruffe.py            writes the three asset files
    python tools/species/ruffe.py --layout   writes a texture that shows the layout instead

An adult of 12 cm total length at real size: 16 units to the block, so 1.92 units from the snout to
the tips of the tail. Lengths `d` behind the tip of the snout and heights `h` over the axis of the tail
stalk are given in percent of the total length, as measured from photographs of living fish exactly from
the side; the belly is at y = 0.2. The body is 21 % deep and 14 % wide, the scales end at 84 %.

What makes the fish is the single long dorsal fin, thirteen spines with a deeply notched membrane and
the soft rays right behind them, and an eye of almost a tenth of the length in a big blunt head. The
fin belongs to two bones; both parts end in the same upright line, on the axis about which the hind one
turns, and fold towards the same height, so that they stay joined in every pose.

It is small, so its faces go to the round cross-section, the head and the outline of the fins; scales,
the pits of the mucus channels on the cheek and the seams of the gill cover are painted.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "ruffe"
WIDTH, HEIGHT = 512, 216
LENGTH = 1.92
U = LENGTH / 100            # one percent of the length
TEXELS = 4                  # to the percent: one is 0.3 mm of fish
DENSITY = TEXELS / U
EYE_DENSITY = 5.4 / U
AXIS_Y = 0.2 + 11.0 * U


def z(d):
    return np.asarray(d) * U - LENGTH / 2


def y(h):
    return AXIS_Y + np.asarray(h) * U


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, -2.00, -6.90, 2.10),
    (2.0, 0.10, -7.70, 3.50),
    (4.0, 1.65, -8.35, 4.40),
    (7.2, 3.90, -9.05, 5.35),
    (10.8, 5.75, -9.55, 6.00),
    (14.2, 6.90, -9.95, 6.35),
    (17.5, 7.70, -10.25, 6.60),
    (21.0, 8.45, -10.50, 6.80),
    (24.3, 9.35, -10.75, 6.95),
    (28.0, 10.20, -11.00, 7.00),
    (34.0, 10.40, -10.90, 7.00),
    (41.0, 9.90, -10.40, 6.70),
    (50.0, 8.15, -9.45, 5.90),
    (59.5, 6.15, -7.60, 4.60),
    (66.5, 4.45, -5.15, 3.50),
    (73.0, 3.45, -3.65, 2.60),
    (78.2, 3.35, -2.95, 1.95),
    (82.0, 3.90, -3.05, 1.55),
    (87.0, 4.60, -3.40, 1.20),
])
MOUTH_CORNER = 7.2
JOINTS = (59.5, 73.0, 82.0)       # body | rear | tail | caudal fin; the first is also where the two parts of the dorsal fin meet
AXIS = 0.5                        # height of the middle of the tail
# Cross-sections: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.36, 0.045), (0.70, 0.160), (0.93, 0.325), (1.00, 0.53), (0.86, 0.79), (0.50, 0.955)]
REAR_SHAPE = [(0.38, 0.045), (0.71, 0.160), (0.92, 0.320), (1.00, 0.52), (0.86, 0.77), (0.52, 0.945)]
TAIL_SHAPE = [(0.50, 0.070), (0.76, 0.190), (0.95, 0.340), (1.00, 0.51), (0.84, 0.76), (0.56, 0.920)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.008, 0.017, 0.018, 0.010, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d) * U


def mouth(d):
    """Height of the line where the jaws meet: low on the head, slanting down to its corner."""
    return -5.0 - np.asarray(d) * 2.4 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as
    the edge of the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), y(top(d) - fy * (top(d) - bot(d))), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    w, m, b = half_width(d) * scale, mouth(d), bot(d)
    return [(w, y(m), z(d)), (0.86 * w, y(b + 0.42 * (m - b)), z(d)), (0.52 * w, y(b + 0.07 * (m - b)), z(d)), (0, y(b), z(d))]


def rounded(ring, d):
    """Sweeps the sides of the foremost rings back, so that the snout is round when seen from above."""
    ring = np.array(ring, float)
    ring[:, 2] += np.interp(d, [0.0, MOUTH_CORNER], [0.026, 0.0]) * (ring[:, 0] / half_width(d)) ** 2
    return ring


def snout(d, sides):
    """Half ring of the upper jaw: it ends at the mouth, and behind that all points meet in the middle of
    the palate. `sides` gives three points as shares of the half width and of the height above the mouth."""
    w, m, t = half_width(d), mouth(d), top(d)
    middle = (0, y(m) - 0.001, z(d))
    return rounded([(0, y(t), z(d)), *((fx * w, y(t - fy * (t - m)), z(d)) for fx, fy in sides), (w * 0.96, y(m), z(d)), middle, middle, middle], d)


def rings():
    corner = section(MOUTH_CORNER, [(0.38, 0.025), (0.74, 0.120), (0.95, 0.330), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[4:] = chin_points(MOUTH_CORNER)
    at = 21.0
    cheek = section([at, at, at, at, at, 20.4, 18.0, 16.0], [(0.36, 0.040), (0.69, 0.115), (0.90, 0.235), (1.0, 0.665), (0.86, 0.86), (0.50, 0.970)])
    # The ring through the eye bends forehead and throat only; between the points 3 and 4 the cheek
    # stays flat, so that the eye can sit on it.
    at = 14.0
    eye = section([at, at, at, at, at, 13.6, 12.4, 11.4], [(0.38, 0.035), (0.72, 0.105), (0.93, 0.22), (1.0, 0.7), (0.87, 0.86), (0.50, 0.965)])
    for k in (3, 4):
        eye[k] = corner[k] + (cheek[k] - corner[k]) * (at - MOUTH_CORNER) / (21.0 - MOUTH_CORNER)
    gill = section([27.6, 27.6, 28.0, 29.2, 30.2, 28.8, 25.2, 21.6], [(0.36, 0.045), (0.70, 0.155), (0.92, 0.310), (1.0, 0.55), (0.88, 0.80), (0.50, 0.960)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a flat, blunt edge on the fin
    fork = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fork[:, 1] = y(AXIS) + (fork[:, 1] - y(AXIS)) * 1.04
    fork[:, 2] += np.array([2.6, 3.0, 3.4, 3.8, 3.8, 3.4, 3.0, 2.6]) * U
    return [
        snout(0.0, [(0.45, 0.05), (0.82, 0.25), (1.00, 0.62)]),
        snout(2.6, [(0.42, 0.04), (0.78, 0.19), (0.98, 0.50)]),
        corner,
        eye,
        cheek,
        gill,
        shoulder,
        section([40.5, 40.5, 40.5, 40.5, 40.5, 40.5, 39.5, 38.0], BODY_SHAPE),
        section(50.0, BODY_SHAPE),
        section(JOINTS[0], REAR_SHAPE),
        section(66.5, REAR_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fork,
    ]


CORNER_RING, CHEEK_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 5, 9, 11, 12
EYE = dict(d=13.8, h=-0.95, long=4.25 * U, tall=3.75 * U)
EYE_RIM = 1.0    # the eye itself ends here
SOCKET = 1.20    # and the raised rim of the socket here

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (452, 2), "jaw": (404, 2), "mouth": (436, 2), "gills": (436, 10), "spike": (436, 18),
          "spines": (2, 118), "soft": (228, 118), "caudal": (136, 118), "anal": (292, 118), "pectoral": (360, 118), "pelvic": (360, 166)}
PATCH = 6       # side of the plain patches for the inside of the mouth, the gill slit and the spine

# The dorsal fin: where its rays stand on the back and where they end. Thirteen spines, then the soft rays.
SPINE_BASES = np.concatenate([[28.7, 30.3], np.linspace(32.6, 58.4, 11)])
SPINE_TIPS = [(28.7, 17.2), (31.8, 22.4), (37.2, 27.2), (42.2, 26.4), (45.8, 24.8), (48.7, 23.0), (51.3, 21.3), (53.6, 19.5), (55.6, 17.8), (57.4, 16.2), (59.1, 14.7), (60.7, 13.4), (62.1, 12.3)]
SOFT_BASES = np.linspace(60.2, 72.4, 12)
SOFT_TIPS = [(63.4, 12.5), (64.7, 13.0), (66.0, 13.3), (67.2, 13.2), (68.3, 12.7), (69.2, 11.9), (70.0, 10.8), (70.7, 9.6), (71.4, 8.3), (72.0, 7.1), (72.7, 5.9), (73.4, 4.8)]
ANAL_START, ANAL_END = 58.0, 65.6
# Upper edge of the sheets the dorsal fin is cut from; both have the corner on the joint.
SPINES_EDGE = [(27.6, 18.2), (31.6, 23.8), (37.0, 28.0), (43.0, 27.2), (50.0, 22.9), (JOINTS[0], 15.0)]
SOFT_EDGE = [(JOINTS[0], 15.0), (67.8, 13.9), (71.6, 10.0), (74.2, 4.6)]
FIN_ROOT = 1.6                  # how deep the sheets reach into the back
FOLD_HEIGHT = 1.9               # height towards which both parts fold: that of the lowest corner, which so never leaves the back


def between(bases, tips, down=False):
    """Rays from the outline of the body at `bases` to the given points, all in the plane of the fin."""
    return [((float(d * U), float(y((bot if down else top)(d)))), (tip[0] * U, float(y(tip[1])))) for d, tip in zip(bases, tips)]


class Sheet:
    """A part of the dorsal fin: upright strips under a given edge, in the plane (length behind the snout, y)."""

    def __init__(self, edge, rays):
        self.rays = np.asarray(rays, float)
        self.upper = np.array([(d * U, float(y(h))) for d, h in edge])
        self.lower = np.array([(d * U, float(y(top(min(d, 73.5)) - FIN_ROOT))) for d, _ in edge])
        every = np.concatenate([self.upper, self.lower])
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def add_to(self, mesh, corner, island):
        # The joint falls on the edge of a texel and both parts share their rows, so the picture runs on across it.
        joint, level = (JOINTS[0] * U - self.low[0]) * DENSITY, (self.high[1] - AXIS_Y) * DENSITY
        corner = np.array(corner) + (np.ceil(joint) - joint, np.ceil(level) - level)
        for i in range(len(self.upper) - 1):
            quad = [self.lower[i], self.lower[i + 1], self.upper[i + 1], self.upper[i]]
            uvs = [(corner[0] + (p - self.low[0]) * DENSITY, corner[1] + (self.high[1] - q) * DENSITY) for p, q in quad]
            mesh.add([(0, q, p + z(0)) for p, q in quad], uvs, outward=(-1, 0, 0), island=island, attrs=[tuple(pq) for pq in quad])


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (length behind the snout, y), in units."""
    dorsal = between(SPINE_BASES, SPINE_TIPS) + between(SOFT_BASES, SOFT_TIPS)
    bases = np.concatenate([[ANAL_START, 59.0], np.linspace(60.0, ANAL_END, 6)])
    anal = between(bases, [(61.2, -11.6), (65.6, -13.6), (69.2, -14.4), (71.0, -13.2), (71.6, -11.4), (71.8, -9.6), (71.8, -7.8), (71.8, -6.2)], down=True)

    # Tail fin: slightly forked, both lobes rounded.
    spread = np.linspace(-1, 1, 17)
    share = [0, 0.2, 0.4, 0.6, 0.8, 0.92, 1.0]
    far = np.interp(np.abs(spread), share, [95.4, 96.4, 98.0, 99.4, 100.0, 99.6, 98.4])
    wide = np.interp(np.abs(spread), share, [0, 1.9, 4.1, 6.4, 8.7, 9.9, 10.3])
    caudal = [(((82.4 + 0.8 * (1 - abs(t))) * U, y(AXIS + 2.9 * t)), (d * U, y(AXIS + np.sign(t) * w))) for t, d, w in zip(spread, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 10):  # a broad, rounded fan
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [7.5, 10.0, 12.4, 13.8, 14.0, 12.8, 10.6]) * U
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -5, 13]))
        base = np.array([0.0, 1.3 * t]) * U
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(10.5, 3.5), (14.4, 3.3), (15.8, 1.7), (15.3, -0.4), (13.6, -2.4), (11.0, -3.8), (7.6, -4.2)]
    pelvic = [((0.0, q * U), (a * U, b * U)) for q, (a, b) in zip(np.linspace(1.2, -1.2, 7), pelvic_tips)]
    more = dict(pad=0.010, embed=0.030)
    return {
        "spines": Sheet(SPINES_EDGE, dorsal),
        "soft": Sheet(SOFT_EDGE, dorsal),
        "anal": Fin(anal, [0, 2, 4, 7], **more),
        "caudal": Fin(caudal, [0, 3, 8, 13, 16], pad=0.010, embed=0.045),
        "pectoral": Fin(pectoral, [0, 3, 6, 9], pad=0.010, embed=0.045),
        "pelvic": Fin(pelvic, [0, 2, 6], **more),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([5.9 * U, y(-5.6), z(31.0)])
PECTORAL_ALONG = unit([0.60, -0.30, 0.74])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 0.84, -0.20]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.9 * U, y(-10.0), z(31.6)])
PELVIC_ALONG = unit([0.40, -0.52, 0.74])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.55, -0.35, -0.70]), PELVIC_ALONG))


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(y((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(y(0)), 0))
    body = model.bone("body", "root", (0, float(y(0)), float(z(38))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(y(mouth(MOUTH_CORNER))), float(z(MOUTH_CORNER + 0.3))))
    # Same height for both parts, or they would come apart where they meet when they fold.
    model.bone("dorsal_fin_1", "body", (0, float(y(FOLD_HEIGHT)), float(z(SPINE_BASES[0]))))
    model.bone("dorsal_fin_2", "rear", (0, float(y(FOLD_HEIGHT)), float(z(JOINTS[0]))))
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
        inner = (ring - centre) * (0.72, 0.92, 1) + centre - (0, 0, 0.018 + 0.40 * ring[:, 0].max())
        flats = [loft.unroll(inner), loft.flat[index]]
        chosen = [0, 1, 3, 4, 5, 7]
        for a, b in zip(chosen, chosen[1:]):
            for side in (1, -1):
                corners = [(0, a), (1, a), (1, b), (0, b)]
                skin(mesh, [(inner, ring)[i][j] * (side, 1, 1) for i, j in corners], [flats[i][j] for i, j in corners],
                     [(*ring[j], j, index, loft.girth[index][j]) for _, j in corners], side, centre, borrowed=True)

    # The spine at the rear end of the gill cover.
    root, spike = loft.rings[GILL_RING][3], loft.rings[GILL_RING][4]
    seat = [root + (spike - root) * s + (0.001, 0, -0.004) for s in (0.50, 0.92)]
    point = np.array([seat[1][0] + 0.010, y(-1.0), z(32.0)])
    for side in (1, -1):
        body.add([p * (side, 1, 1) for p in (*seat, point)], patch("spike", 3), outward=(side, 0, 0), island="spike", mirrored=side < 0)

    # Lower jaw: a thin wedge of its own that begins behind the tip of the snout, which hangs over it.
    def jaw_ring(d, scale=1.0, tongue=0.008, deep=1.0):
        lip, *below = chin_points(d, scale)
        below = [(px, lip[1] + deep * (py - lip[1]), pz) for px, py, pz in below]
        return rounded([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.001, z(d)), *below], d)
    chin = Loft([jaw_ring(0.5, 0.90, tongue=0.001, deep=0.72), jaw_ring(MOUTH_CORNER + 0.3, 1.012) - (0, 0.0015, 0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    for flat, ring in zip(chin.flat, chin.rings):
        flat[:, 1] += (ring[1, 1] - y(mouth(MOUTH_CORNER))) * DENSITY
    chin_corner = np.array(LAYOUT["jaw"]) - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, y(-5), np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] + chin_corner + (1, 0.6) for j in corners], outward=(0, 0, -1),
                island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    parts["spines"].add_to(model.mesh("dorsal_fin_1"), LAYOUT["spines"], "spines")
    parts["soft"].add_to(model.mesh("dorsal_fin_2"), LAYOUT["soft"], "soft")
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("anal", "anal_fin"), ("caudal", "caudal_fin")):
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
    eye_corner = np.array(LAYOUT["eye"]) + np.ceil(np.array([EYE["long"], EYE["tall"]]) * SOCKET * EYE_DENSITY)

    def circle(share, height):
        points = []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = share * np.cos(angle), share * np.sin(angle)
            long, tall = a * EYE["long"], b * EYE["tall"]
            points.append((spot + long * back + tall * up + height * normal, eye_corner + EYE_DENSITY * np.array([long, -tall]), (a, b)))
        return points

    foot, dome = circle(SOCKET, -0.006), circle(0.78, 0.020)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.12, 0.012)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game halves the light on a flank that faces east or west and gives the back all of it, so the back
# is painted close to what it shall look like and the flank far lighter.

# From the back to the belly, by the share of the girth.
SKIN = ([0.00, 0.10, 0.20, 0.30, 0.42, 0.54, 0.66, 0.78, 0.88, 1.00],
        [(98, 76, 31), (114, 90, 37), (160, 126, 49), (218, 176, 67), (248, 206, 86), (254, 214, 94), (255, 218, 108), (255, 223, 134), (252, 228, 166), (244, 224, 182)])
INK = ([0.0, 0.2, 0.35, 0.6, 0.8], [(44, 34, 17), (56, 43, 21), (84, 65, 32), (112, 88, 44), (156, 128, 76)])
LATERAL_LINE = ([20.0, 30.0, 40.0, 50.0, 60.0, 67.0, 75.0, 86.0], [4.9, 4.6, 4.3, 3.5, 2.5, 1.7, 0.9, 0.5])
FIRST_SCALE = 20.0                              # where the columns of scales are counted from
COLUMNS = ((26, 6), (24, 5))                    # scales along it and their length in texels, shorter towards the tail
ROW = ([20, 40, 60, 73, 84], [1.60, 1.60, 1.45, 1.30, 1.25])   # distance of the rows of scales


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
    numbers of row and column. Their columns are whole texels long, which keeps the net regular."""
    edges = np.concatenate([[0], np.cumsum(np.concatenate([[size] * count for count, size in COLUMNS]))])
    x = xs - np.floor(LAYOUT["skin"][0] + FIRST_SCALE * TEXELS)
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


BLOTCH_CELL = (5.6, 4.4)        # percent of the length: one large blotch and three dots to each cell


def blotches():
    """How dark each texel of the skin is. The blotches are lumps with ragged edges in loose, shifted rows,
    no two alike, with small dots strewn between them. Worked out on the unrolled skin, which nothing stretches."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH] / TEXELS
    ragged = 0.55 * (noise(xs * 1.5, ys * 1.5, 17) - 0.5) + 0.35 * (noise(xs * 3.1, ys * 3.1, 18) - 0.5)
    found = np.zeros((HEIGHT, WIDTH))
    long, tall = BLOTCH_CELL

    def put(x, v, across, up, value, frayed):
        near = (np.abs(xs - x) < across * 1.6) & (np.abs(ys - v) < up * 1.6)
        away = np.hypot((xs[near] - x) / across, (ys[near] - v) / up) + frayed * ragged[near]
        found[near] = np.maximum(found[near], value * step(1.04, 0.86, away))
    for row in range(int(HEIGHT / TEXELS / tall)):
        for column in range(-1, int(WIDTH / TEXELS / long)):
            chance = [float(paintkit.cell_random(column, row, seed)) for seed in range(3, 14)]
            left, up = (column + (row % 2) / 2) * long, row * tall
            if chance[0] > 0.12:
                x, v, big = left + 1.0 + 1.4 * chance[1], up + 0.8 + 1.0 * chance[2], 0.72 + 0.55 * chance[3]
                put(x, v, 1.25 * big, 0.85 * big, 1.0, 1.0)
                if chance[4] > 0.45:     # a second lump hangs on it
                    put(x + 1.2 * big, v + (0.8 if chance[4] > 0.7 else -0.7) * big, 0.85 * big, 0.65 * big, 0.95, 1.0)
            put(left + 3.8 + chance[5], up + 0.5 + chance[6], 0.46, 0.40, 0.75, 0.4)
            put(left + 1.0 + 1.6 * chance[7], up + 3.3 + 0.6 * chance[8], 0.42, 0.38, 0.70, 0.4)
            put(left + 3.9 + 1.2 * chance[9], up + 2.7 + 1.0 * chance[10], 0.52, 0.42, 0.80, 0.4)
    return found


def specks(d, h, seed, cell=0.85):
    """Fine dark dots of one or two texels, one to a cell at most."""
    i, j = np.floor(d / cell), np.floor(h / cell)
    x, v = (0.15 + 0.7 * paintkit.cell_random(i, j, seed + n) for n in (0, 1))
    return (np.hypot(d / cell - i - x, h / cell - j - v) < 0.22 / cell) & (paintkit.cell_random(i, j, seed + 2) > 0.45)


def paint_skin(attrs):
    h, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d, h = (d + LENGTH / 2) / U, (h - AXIS_Y) / U
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    row = rows(d, ring, t)
    rim, u, v, j, i = scales(xs, row)
    chance = paintkit.cell_random(i, j + 40, 5)
    colour = ramp(t, *SKIN)
    colour *= (1 + 0.10 * (chance - 0.5) * step(0.95, 0.7, t) + 0.12 * (noise(d * 0.16, t * 5, 1) - 0.5))[..., None]
    # Scales: a golden glint before the rear edge of each, and a fine olive line at that edge.
    glint = step(0.15, 0.45, u) * step(0.50, 0.24, v) * step(0.86, 0.6, t)
    colour = mix(colour, mix(colour, (255, 232, 132), 0.5), 0.45 * glint)
    edge = np.maximum(np.where(rim <= 1.0, 1.0, 0.0), 0.5 * step(0.30, 0.05, u))
    colour = mix(colour, colour * (0.68, 0.66, 0.56), np.interp(t, [0.0, 0.3, 0.6, 0.8, 0.9], [0.75, 0.62, 0.46, 0.26, 0.0]) * edge)
    # The blotches, dark on the back and fading out towards the belly.
    dark = blotches()
    colour = mix(colour, ramp(t, *INK), np.interp(t, [0.0, 0.15, 0.45, 0.60, 0.72, 0.84], [0.70, 0.80, 0.74, 0.58, 0.34, 0.0]) * dark * (1 - 0.16 * glint))
    # small dark specks where the lower flank turns pale
    lower = step(0.60, 0.68, t) * step(0.92, 0.84, t)
    colour = mix(colour, (140, 108, 62), 0.40 * lower * specks(xs / TEXELS, ys / TEXELS, 51, 1.1))
    # lateral line: one pale dash to each of its scales, with a darker one below
    pore = (j == 0) & (d > 29) & (d < 84)
    colour = mix(colour, (255, 236, 156), 0.36 * pore * (v < 0.17) * (rim > 1.2) * (rim < 4.6) * (1 - 0.5 * dark))
    colour = mix(colour, (112, 86, 42), 0.22 * pore * (v >= 0.17) * (v < 0.36) * (1 - dark))
    # soft form, the same on both sides
    colour *= np.interp(t, [0.0, 0.10, 0.30, 0.50, 0.70, 0.86, 1.0], [0.94, 1.0, 1.02, 1.0, 0.98, 0.95, 0.97])[..., None]
    # dark spots in the roots of the dorsal fin, shadow behind the gill cover, yellow skin at the root of the pectoral fin
    colour *= (1 - 0.24 * (t < 0.03) * (d > 28) * (d < 73))[..., None]
    colour *= (1 - 0.30 * step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (k > 2.6) * (k < 6.4))[..., None]
    colour = mix(colour, (246, 206, 112), 0.55 * step(1.1, 0.7, np.hypot((d - 32.0) / 1.7, (h + 5.7) / 1.8)))
    # The scales run out on the root of the tail fin with a ragged edge, whose colour they take on.
    ends = FIRST_CAUDAL - 0.10 + 0.32 * paintkit.cell_random(j, 7, 19)
    colour = mix(colour, (222, 180, 84), 0.62 * step(ends, ends + 0.25, ring) * (1 - 0.5 * dark))
    # The nape has no gill cover to end at: there the scales set in one by one.
    nape = step(2.7, 2.3, k) * step(24.0, 27.5, d + 2.5 * (chance - 0.5))
    return np.where((ring <= GILL_RING)[..., None], mix(paint_head(h, d, k, ring, t), colour, nape), colour)


def paint_head(h, d, k, ring, t):
    """Smooth: a brown crown with dark flecks, a cheek of old gold with the pits of the mucus channels, a
    gill cover that glitters green and gold, a rosy throat strewn with fine dots."""
    head = ramp(k, [0.0, 1.0, 2.0, 3.0, 3.6, 4.2, 5.0, 6.0, 7.0],
                [(98, 74, 32), (110, 84, 36), (150, 116, 50), (204, 160, 72), (228, 182, 86), (238, 190, 104), (242, 198, 134), (244, 212, 170), (240, 216, 186)])
    head *= (1 + 0.14 * (noise(d * 0.45, t * 14, 2) - 0.5))[..., None]
    head = mix(head, (140, 100, 48), 0.40 * step(9, 1, d) * (k < 4))       # the snout is darker
    flecks = blotches() * step(0.56, 0.48, t)
    head = mix(head, ramp(t, *INK), 0.62 * flecks * step(1.0, 3.0, d))
    sides = (k > 2.3) & (k < 6.2)
    head = mix(head, (112, 80, 40), 0.24 * specks(d, h, 61) * (k > 1.5) * (k < 4.2) * (1 - flecks))
    head = mix(head, (128, 80, 56), 0.36 * specks(d, h, 71) * (k >= 4.0) * (k < 6.3) * (d > 5))     # fine dots of cheek and throat

    # Edge of the preopercle behind the cheek, a soft shadow before it, and the gill cover behind it.
    heights = [-10.2, -8.6, -7.0, -4.0, -1.0, 2.0, 4.6]
    lengths = [15.6, 18.6, 20.4, 21.6, 22.0, 21.8, 21.0]
    crease, _ = paintkit.polyline_distance(d, h, list(zip(lengths, heights)))
    behind = (d > np.interp(h, heights, lengths)) & sides
    fade = step(5.4, 3.6, h)
    head *= (1 - 0.16 * ~behind * sides * fade * step(1.4, 0.2, crease))[..., None]
    head = mix(head, (250, 214, 104), 0.50 * behind * step(4.2, 1.8, h) * step(-8.4, -6.5, h))
    head = mix(head, (112, 80, 42), 0.70 * (crease < 0.17) * sides * fade)
    head = mix(head, (255, 230, 150), 0.45 * behind * fade * (crease > 0.2) * (crease < 0.5))
    # Glitter in patches: yellow-green in the middle of the gill cover, mint along its upper and front edge.
    grain = paintkit.cell_random(np.floor(d * TEXELS / 2), np.floor(h * TEXELS / 2), 12)
    patch = lambda at, height, long, tall: step(1.10, 0.75, np.hypot((d - at) / long, (h - height) / tall) + 0.6 * (noise(d * 0.9, h * 0.9, 15) - 0.5))
    head = mix(head, (214, 226, 84), behind * patch(25.2, -2.6, 2.3, 2.2) * (0.42 + 0.30 * grain))
    mint = np.maximum(patch(24.6, 1.5, 2.6, 0.9), np.maximum(patch(22.9, -3.0, 0.8, 1.6), 0.8 * patch(27.4, -1.2, 0.9, 1.2)))
    head = mix(head, (132, 212, 150), behind * mint * (0.26 + 0.44 * (grain > 0.45)))
    head = mix(head, (220, 134, 108), 0.40 * behind * step(-4.6, -5.8, h) * step(-9.2, -7.6, h))      # blood shining through
    ridge, _ = paintkit.segment_distance(d, h, (23.6, -0.9), (30.0, 0.1))                              # the ridge that ends in the spine
    head = mix(head, (255, 234, 142), 0.60 * behind * (ridge < 0.20))
    head *= (1 - 0.18 * behind * (ridge > 0.20) * (ridge < 0.62) * (h < -0.4))[..., None]

    # Pits of the mucus channels: a row under the eye and one along the preopercle, shaded hollows with a pale lower lip.
    for at, height, size in ((8.7, -4.5, 0.75), (11.2, -5.9, 0.85), (14.2, -6.4, 0.85), (17.2, -5.9, 0.80), (19.5, -3.9, 0.70), (20.2, -1.2, 0.60),
                             (18.2, -7.6, 0.75), (15.4, -8.7, 0.75), (12.2, -8.6, 0.70), (9.4, -7.8, 0.60)):
        hollow = np.hypot((d - at) / (1.25 * size), (h - height) / (0.85 * size))
        head = mix(head, (134, 94, 56), 0.44 * step(1.05, 0.55, hollow) * (k > 2) * (k < 6.6))
        head = mix(head, (255, 226, 166), 0.34 * (hollow > 1.0) * (hollow < 1.40) * (h < height - 0.25) * (k < 6.6))
    # free edge of the gill cover: a thin dark line, then pale skin
    head = mix(head, (255, 226, 148), 0.62 * (ring > GILL_RING - 0.12) * (k > 2.6) * (k < 6.2))
    head = mix(head, (130, 94, 50), 0.45 * (np.abs(ring - GILL_RING + 0.15) < 0.028) * (k > 2.6) * (k < 6.2))
    # upper lip above the mouth with a fold over it, two nostrils before the eye
    cleft = mouth(d)
    height = np.interp(d, [0, 7.2], [1.35, 0.95])
    head = mix(head, (232, 190, 124), 0.70 * (d < 7.6) * (h > cleft - 0.6) * (h < cleft + height))
    head = mix(head, (112, 78, 42), 0.55 * (d < 7.8) * (h >= cleft + height) * (h < cleft + height + 0.27))
    head = mix(head, (92, 56, 38), 0.80 * (d < 7.0) * (h > cleft - 0.8) * (h < cleft + 0.26))
    for at, above in ((7.4, -0.6), (4.9, -1.2)):
        hole = np.hypot((d - at) / 0.52, (h - above) / 0.52)
        head = mix(head, (224, 184, 106), 0.70 * (hole >= 0.75) * (hole < 1.5))
        head = mix(head, (54, 38, 22), 0.80 * (hole < 0.75))
    return head


def paint_jaw(attrs):
    d, h, k = (attrs[..., 2] + LENGTH / 2) / U, (attrs[..., 1] - AXIS_Y) / U, attrs[..., 3]
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0], [(236, 192, 132), (242, 206, 156), (244, 214, 178), (240, 216, 186)])
    colour = mix(colour, (120, 72, 52), 0.42 * specks(d, h, 81) * (k < 3.4))
    for at in (3.2, 5.4):
        colour = mix(colour, (140, 100, 62), 0.42 * step(1.05, 0.5, np.hypot((d - at) / 0.8, (k - 2.35) / 0.42)))
    colour = mix(colour, (138, 104, 62), 0.85 * step(2.6, 1.6, d))      # the front of the lip looks into the light
    return mix(colour, (112, 70, 46), 0.60 * (k < 1.14))


def paint_eye(attrs):
    """Glassy and very dark with a purple shine; a thin pale ring round the pupil, gold only at the lower
    rim, one highlight; around it the raised rim of the socket."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.98, -0.72, -0.50, -0.05, 0.40, 0.98], [(255, 212, 96), (222, 172, 74), (126, 78, 112), (92, 58, 132), (50, 33, 72), (44, 32, 34)])
    colour = mix(colour, (134, 88, 172), 0.45 * step(0.45, 0.80, np.abs(a)) * step(0.45, 0.10, np.abs(b + 0.10)))   # the purple shine on both sides
    colour = mix(colour, (36, 24, 34), 0.75 * (radius > 0.90) * (b > -0.35))
    pupil = np.hypot(a / 0.46, (b + 0.03) / 0.43)
    ring = ramp(b, [-0.5, 0.5], [(250, 222, 160), (196, 160, 122)])
    colour = np.where((pupil < 1.22)[..., None], ring, colour)
    colour = np.where((pupil < 1.0)[..., None], (13, 12, 26), colour)
    colour = mix(colour, (44, 42, 84), 0.55 * (pupil < 0.80) * step(-0.05, -0.30, b))       # depth of the glass
    light = np.maximum(np.abs(a + 0.17), np.abs(b - 0.17)) < 0.075
    colour = np.where(light[..., None], (236, 236, 250), colour)
    rim = ramp(b, [-1.2, -0.4, 0.3, 0.8, 1.2], [(244, 200, 112), (226, 180, 88), (200, 158, 70), (150, 117, 52), (118, 92, 41)])
    rim = mix(rim, (104, 76, 38), 0.50 * (radius < 1.06))
    return np.where((radius > 1.0)[..., None], rim, colour)


THIN = 0.62 / DENSITY   # half the thickness of a drawn ray
# Clear fins cannot be drawn see-through, so they get a pale yellow between that of the flank and the water.
CLEAR = [(248, 208, 92), (250, 218, 120), (246, 222, 150), (228, 208, 156)]
RAY = (178, 138, 68)
DOT = (58, 43, 29)
SPINES = len(SPINE_BASES)


def paint_dorsal(p, q, rays):
    """Both parts in one: spines with a membrane that falls from the tip of each to the next, then soft rays."""
    m = paintkit.FinMap(p, q, rays)
    rays = np.asarray(rays)
    d, over = p / U, (q - y(top(p / U))) / U         # height over the back
    spiny = m.cell < SPINES - 1
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], CLEAR)
    # Dusky towards the upper edge, between the spines more than on them.
    colour = mix(colour, (138, 116, 92), 0.55 * spiny * step(0.52, 0.92, m.along + 0.10 * (noise(d * 1.2, q / U * 1.2, 33) - 0.5)))
    # From the tip of each spine the membrane falls to about two thirds of that height on the next one.
    long = np.hypot(*(rays[:, 1] - rays[:, 0]).T)
    drop = np.clip(1 - 0.72 * long[:-1] / long[1:], 0.27, 0.55)
    drop[0] = 0.70      # the first membrane is a small pointed flag
    across = np.clip(m.across, 0, 1)
    fall = 1.0 - drop[np.clip(m.cell, 0, None)] * across ** 0.72
    alpha = m.inside & (m.along <= np.where(spiny, fall, 1 - 0.03 * np.sin(np.pi * across)))
    colour = mix(colour, (96, 76, 56), 0.50 * spiny * (m.along > fall - 0.055))        # its dark hem
    # Dots in rows along the back, one to each membrane, smaller where the spines stand close.
    for i in range(1, SPINES - 1):
        lean = unit(rays[i, 1] - rays[i, 0])
        for n, share in enumerate(np.arange(2.7, long[i] / U * 0.72, 3.3) / (long[i] / U)):
            near, far = (rays[i + s, 0] + (rays[i + s, 1] - rays[i + s, 0]) * share for s in (0, 1))
            spot, gap = (near + far) / 2, np.hypot(*(far - near)) / U
            along, side = ((p - spot[0]) * lean[0] + (q - spot[1]) * lean[1]) / U, ((p - spot[0]) * lean[1] - (q - spot[1]) * lean[0]) / U
            chance = float(paintkit.cell_random(i, n, 29))
            size = min(0.56, 0.32 * gap) * (0.80 + 0.35 * chance)
            colour = mix(colour, DOT, (0.74 + 0.16 * chance) * step(1.12, 0.88, np.hypot(side / size, along / (1.30 * size))))
    colour = mix(colour, (70, 54, 40), 0.80 * (m.cell == 0) * step(-0.05, 0.25, m.along))    # the first membrane is almost black
    ray = np.full(p.shape, np.inf)
    for base, tip in rays[:SPINES]:
        ray = np.minimum(ray, paintkit.segment_distance(p, q, base, tip)[0])
    spine = ray < 1.05 * THIN
    colour = mix(colour, mix(np.zeros_like(colour) + (156, 116, 56), (84, 64, 46), step(0.70, 0.95, m.along)), 0.80 * spine)
    alpha |= spine
    # The soft part: rays that split in two, with short dark dashes on them in slanting rows.
    soft = m.inside & ~spiny
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > 0.60)
    colour = mix(colour, RAY, 0.50 * soft * ((m.ray < THIN) | twig))
    number = np.where(m.across < 0.5, m.cell, m.cell + 1)
    for place in (0.24, 0.46, 0.68, 0.90):
        colour = mix(colour, DOT, 0.60 * soft * (np.abs(m.along - place - 0.06 * (number % 2)) < 0.040) * (m.ray < 0.27 * U))
    return colour, alpha | (over < 0.25) & (d > 28.2) & (d < 73.2)


def soft_fin(m, stops, ray, strength, branch=0.55, dip=0.025):
    """A clear fin: rays over a membrane, split in two beyond `branch` of their length, and a slightly scalloped edge."""
    colour = ramp(m.along, [0.0, 0.3, 0.75, 1.0], stops)
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside
    colour = mix(colour, ray, strength * ((m.ray < THIN) | twig) * step(1.6 / DENSITY, 3.0 / DENSITY, m.gap))
    return colour, m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.02)


def dashes(m, places, half=0.036, wide=0.34 * U, every=1):
    """Rows of dark dashes: each sits on a ray, a little further out from one ray to the next."""
    number = np.where(m.across < 0.5, m.cell, m.cell + 1)
    along = m.along + 0.05 * (paintkit.cell_random(number, 3, 41) - 0.5) + 0.05 * (number % 2)
    found = np.zeros(m.along.shape, bool)
    for place in places:
        found |= np.abs(along - place) < half
    return found & (m.ray < wide) & (number % every == 0)


def paint_caudal(m):
    """Fine dashes in upright, slightly bent rows; the edge is dusky."""
    colour, alpha = soft_fin(m, CLEAR, RAY, 0.45, branch=0.50)
    colour = mix(colour, (176, 150, 112), 0.40 * step(0.82, 1.0, m.along))
    return mix(colour, DOT, 0.56 * dashes(m, (0.32, 0.48, 0.64, 0.80, 0.95), half=0.026, wide=0.26 * U)), alpha


def paint_anal(m):
    colour, alpha = soft_fin(m, [(250, 220, 124), (248, 224, 142), (244, 224, 160), (228, 212, 166)], (180, 142, 74), 0.60)
    colour = mix(colour, (150, 116, 60), 0.55 * (m.ray < 1.3 * THIN) * (m.cell + m.across < 1.4))       # the two spines in front
    return mix(colour, (140, 112, 68), 0.36 * dashes(m, (0.55, 0.80))), alpha


def paint_pectoral(m):
    """It faces upwards and gets more light than the flank."""
    colour, alpha = soft_fin(m, [(196, 156, 74), (198, 164, 94), (194, 170, 116), (180, 164, 126)], (136, 104, 54), 0.55)
    return mix(colour, (104, 80, 46), 0.45 * dashes(m, (0.42, 0.62, 0.82), half=0.028)), alpha


def paint_pelvic(m):
    colour, alpha = soft_fin(m, [(200, 168, 96), (190, 166, 110), (180, 162, 120), (162, 150, 122)], (142, 112, 64), 0.55)
    return mix(colour, (112, 90, 58), 0.30 * dashes(m, (0.60, 0.82), half=0.028)), alpha


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    for name, plain in (("mouth", (150, 98, 74)), ("gills", (140, 98, 58)), ("spike", (232, 192, 104))):
        x, v = LAYOUT[name]
        colour[v:v + PATCH, x:x + PATCH], alpha[v:v + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    painters = {"anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
    for name in ("spines", "soft", *painters):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painters[name](paintkit.FinMap(p, q, parts[name].rays)) if name in painters else paint_dorsal(p, q, parts[name].rays)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, share):
    """Lowers both parts of the dorsal fin alike, which keeps them joined."""
    for bone in ("dorsal_fin_1", "dorsal_fin_2"):
        clip.hold(bone, "scale", (1, share, 1))


def animations():
    clips = {}

    # Hovering close over the bottom: calm strokes of the pectoral fins in turn, the tail sways slowly.
    idle = animkit.Clip(2.8, 56)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.8, 50), ("tail", 3.2, 100), ("caudal_fin", 4.6, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (4 + 11 * animkit.sine(phase, 3, l)), s * (2 + 9 * animkit.sine(phase, 3, l + 80))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2 * animkit.sine(phase, 2, l), 0, s * 4 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 3)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.012 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: two beats a second, slowly over the ground. The stout front stays stiff.
    swim = animkit.Clip(0.5, 14)
    animkit.yaw_wave(swim, [("body", -1.7, 0), ("rear", 5.5, 50), ("tail", 9.0, 105), ("caudal_fin", 12.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (16 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (10, sign * 6, 0))
    fold_dorsal(swim, 0.90)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.1667, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 10.0, 50), ("tail", 16.0, 105), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 36, sign * 10))
        dart.hold(f"pelvic_{side}", "rotation", (26, sign * 18, sign * 8))
    fold_dorsal(dart, 0.44)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -(AXIS_Y - 7.0 * U) + 0.10 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -19), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (36 - 5 * max(0.0, curl(phase))), s * 10))
        flop.hold(f"pelvic_{side}", "rotation", (26, sign * 18, sign * 8))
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
            print(part, np.round(every.min(axis=0), 1), np.round(every.max(axis=0), 1))
    check_layout(fish)
