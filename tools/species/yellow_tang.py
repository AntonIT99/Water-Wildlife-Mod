"""Yellow tang (Zebrasoma flavescens): model, texture and animations.

    python tools/species/yellow_tang.py            writes the asset files
    python tools/species/yellow_tang.py --layout   writes a texture that shows the layout instead

An adult of 15 cm total length at real size: 16 units to the block, so 2.4 units from the snout to the
tips of the tail. All proportions below are percent of the total length, measured on photographs of
living fish exactly from the side: `d` behind the tip of the snout and `h` above the height at which the
jaws meet. The body without fins is 52 % deep and only 11.5 % wide, the snout is long and concave above
and below, the eye sits at 13 %, right below the forehead, and the spine of the tail lies between 72 and
77 %. Dorsal and anal fin are sails: spread, they make the outline almost a disc. Fin rays: dorsal V, 24;
anal III, 20. As the fish has one colour, its form comes from the facets, soft shading and fine lines.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "yellow_tang"
WIDTH, HEIGHT = 512, 256
DENSITY = 116       # texels per unit
EYE_DENSITY = 190
LENGTH = 2.4
PERCENT = LENGTH / 100
MOUTH_HEIGHT = 0.668    # of h = 0 above the ground; the belly is then at 0.2


def z(d):
    return d * PERCENT - LENGTH / 2


def up(h):
    return MOUTH_HEIGHT + h * PERCENT


# Outline of head and trunk without fins: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.0, -1.2, 1.00),
    (2.8, 2.7, -2.9, 1.70),
    (6.0, 5.4, -3.1, 2.30),
    (9.0, 12.4, -3.8, 3.00),
    (12.0, 20.6, -6.2, 3.70),
    (15.0, 26.2, -9.6, 4.30),
    (18.0, 29.8, -12.6, 4.80),
    (22.0, 31.8, -15.4, 5.25),
    (26.0, 32.6, -17.4, 5.55),
    (30.0, 33.0, -18.5, 5.75),
    (36.0, 33.0, -19.3, 5.75),
    (41.0, 32.4, -19.4, 5.55),
    (47.0, 31.0, -18.4, 5.15),
    (52.0, 29.0, -16.6, 4.65),
    (61.0, 23.6, -10.8, 3.55),
    (69.0, 16.6, -3.4, 2.50),
    (75.5, 12.3, 3.0, 1.80),
    (80.0, 11.8, 3.8, 1.20),
    (84.5, 11.8, 3.8, 0.42),
])
AXIS = 7.8                      # height of the middle of the tail
MOUTH_CORNER = 2.8
JOINTS = (52.0, 69.0, 80.0)     # body | rear | tail | caudal fin
POINTS = 7                      # of a half ring, from the ridge of the back to the keel
WIDEST = 3                      # the widest point; the texture is anchored there, and the upper jaw ends there
# Between back and belly: share of the half width and of the depth. Six facets a side, each looking a clearly
# different way, give the thin disc its roundness under the game's one normal per face.
BODY_SHAPE = [(0.40, 0.030), (0.80, 0.165), (1.00, 0.45), (0.82, 0.75), (0.42, 0.94)]
REAR_SHAPE = [(0.42, 0.040), (0.82, 0.180), (1.00, 0.46), (0.82, 0.74), (0.44, 0.94)]
TAIL_SHAPE = [(0.50, 0.050), (0.88, 0.200), (1.00, 0.50), (0.88, 0.80), (0.50, 0.95)]
SLENDER = (0, 2, 3, 4, 6)       # the points that count on the tail stalk


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """The line where the jaws meet: a small mouth at the very end of the snout, sloping down."""
    return -0.1 - 0.34 * d


def ring_of(points):
    """Half ring from (d, h, share of the half width) of each point: rings of the head sweep back and forth."""
    return np.array([(share * half_width(d) * PERCENT, up(h), z(d)) for d, h, share in points])


def section(d, shape):
    return ring_of([(d, top(d) - f * (top(d) - bot(d)), share) for share, f in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def rings():
    # The flesh runs out into the tail fin in a thin, narrow edge.
    blunt = section(84.5, TAIL_SHAPE)
    blunt[:, 1] = up(AXIS) + (blunt[:, 1] - up(AXIS)) * 0.52
    return [
        # upper jaw: the last points of the first ring are the palate
        ring_of([(-0.1, 1.15, 0), (0.1, 0.95, 0.62), (0.5, 0.45, 1.15), (0.9, mouth(0.9), 1.10), (0.7, mouth(0.7), 0.6), (0.5, mouth(0.5), 0.3), (0.3, mouth(0.3), 0)]),
        ring_of([(2.8, 2.75, 0), (2.8, 2.45, 0.55), (2.8, 1.3, 0.95), (2.8, mouth(2.8), 1.0), (2.8, -1.9, 0.86), (2.8, -2.6, 0.5), (2.8, -2.9, 0)]),
        ring_of([(6.6, 6.0, 0), (6.4, 5.4, 0.50), (6.1, 3.9, 0.90), (5.8, 1.3, 1.0), (5.6, -1.2, 0.90), (5.5, -2.7, 0.5), (5.5, -3.1, 0)]),
        # The eye lies on one flat facet between the points 2 and 3 of the next two rings.
        ring_of([(11.4, 19.3, 0), (10.9, 18.2, 0.42), (10.1, 15.4, 0.84), (8.6, 7.6, 1.08), (8.2, 2.6, 1.00), (8.4, -2.0, 0.55), (8.6, -3.7, 0)]),
        ring_of([(16.2, 27.7, 0), (16.5, 26.5, 0.40), (17.1, 21.4, 0.86), (16.6, 8.2, 1.04), (14.8, 0.6, 0.94), (13.8, -5.4, 0.50), (13.6, -8.0, 0)]),
        # hind edge of the gill cover, and the skin behind it, which lies deeper
        ring_of([(21.2, 31.5, 0), (21.3, 30.0, 0.40), (21.4, 23.0, 0.84), (20.2, 9.4, 1.05), (18.3, -0.6, 0.93), (17.2, -8.2, 0.48), (17.0, -11.7, 0)]),
        ring_of([(25.4, 32.6, 0), (25.2, 31.0, 0.40), (24.3, 23.5, 0.81), (21.6, 9.4, 0.97), (19.9, -1.0, 0.875), (19.2, -9.8, 0.46), (19.2, -13.5, 0)]),
        ring_of([(31.5, 33.0, 0), (31.5, 31.4, 0.40), (31.0, 24.4, 0.80), (30.0, 9.4, 1.0), (29.0, -5.4, 0.82), (28.4, -14.8, 0.42), (28.0, -18.0, 0)]),
        section(41.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(61.0, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(75.5, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        blunt,
    ]


CORNER_RING, EYE_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 3, 5, 9, 11, 13
EYE = dict(d=13.3, h=15.0, radius=2.45 * PERCENT)
SOCKET = 1.22                   # the raised rim of the socket reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2
SPINE = dict(d=71.6, end=77.2, h=7.9)       # the folded white spine of the tail stalk

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_1": (244, 2), "dorsal_2": (244, 72), "caudal": (400, 2), "anal": (364, 104), "pectoral": (244, 176),
          "eye": (310, 200), "pelvic": (346, 206), "jaw": (410, 206), "mouth": (434, 206)}
PATCH = 6                       # side of the plain patch for the inside of the mouth

SPINES, SOFT = 5, 24            # rays of the dorsal fin
SHARED = 14                     # both parts of it show the two membranes behind this ray, so no slit opens between them
# Where a ray begins on the outline of the body, and where it ends. The rays lie far back.
DORSAL = ([20, 22, 25, 29, 35, 41, 47, 53, 59, 65, 71, 76],
          [(21.6, 33.6), (27.5, 37.6), (34, 41.0), (42, 44.0), (51, 46.0), (60, 46.4), (67, 44.2), (72.6, 39.6), (76.6, 33.2), (79.2, 26), (80.6, 19), (81, 14.6)])
ANAL = ([39, 42, 46, 51, 56, 60, 64, 67.5, 70.5, 73.5, 76],
        [(41.5, -20.8), (47.5, -23.0), (55, -24.6), (63, -25.0), (70, -23.8), (75.4, -20.4), (79.4, -15.4), (81.8, -9.8), (82.8, -4.8), (82.4, -0.6), (80.8, 2.2)])


def sail(table, count, down=False):
    bases, tips = np.asarray(table[0], float), np.asarray(table[1], float)
    at, every = np.linspace(0, 1, len(bases)), np.linspace(0, 1, count)
    d = np.interp(every, at, bases)
    ends = np.stack([np.interp(every, at, tips[:, i]) for i in (0, 1)], axis=1)
    return [((z(b), up(bot(b) if down else top(b))), (z(p), up(q))) for b, (p, q) in zip(d, ends)]


def dorsal_rays():
    return sail(DORSAL, SPINES + SOFT)


def anal_rays():
    return sail(ANAL, 23, down=True)


# The tail fin ends almost straight. Outer edge: half height at each length. Trailing edge: length at each half height.
TAIL_OUTER = ([78, 80, 82, 85, 90, 94, 97, 100], [3.9, 4.1, 4.8, 6.4, 9.7, 12.4, 14.2, 15.0])
TAIL_INNER = ([0, 5, 10, 13, 14.4, 15.0], [98.6, 98.8, 99.4, 100, 100, 99.4])


class Tail(Fin):
    """The tail fin: one quad for each half, out of which the alpha of the texture cuts the outline."""

    def __init__(self):
        self.parts = [[(z(d), up(AXIS + sign * h)) for d, h in ((78, 0), (100.4, 0), (100.4, 15.8), (78, 4.6))] for sign in (1, -1)]
        every = np.concatenate(self.parts)
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def quads(self):
        return self.parts


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (z, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    pectoral = []       # paired fins: p runs along the fin, q across it; the upper rays are the longest
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.17, 0.22, 0.28, 0.34, 0.41, 0.46, 0.46])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-52, -12, 20]))
        base = np.array([0.008 * t, 0.052 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    tips = [(0.36, 0.014), (0.345, -0.012), (0.30, -0.038), (0.25, -0.056), (0.20, -0.064), (0.15, -0.062)]
    pelvic = [((p, q), tip) for p, q, tip in zip(np.linspace(0, 0.08, 6), np.linspace(0.022, -0.022, 6), tips)]
    first, second = dorsal[:SHARED + 3], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 4, 9, SHARED + 2], pad=0.015, embed=0.04),
        "dorsal_2": Fin(second, [0, 4, 8, len(second) - 1], pad=0.015, embed=0.04),
        "anal": Fin(anal, [0, 5, 10, 15, 22], pad=0.015, embed=0.07),
        "caudal": Tail(),
        "pectoral": Fin(pectoral, [0, 5, 13], pad=0.015, embed=0.03),
        "pelvic": Fin(pelvic, [0, 5], pad=0.012, embed=0.03),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.124, up(1.6), z(23.6)])
PECTORAL_ALONG = unit([0.40, 0.26, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.05, 1, -0.3]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.040, up(-16.6), z(27.0)])
PELVIC_ALONG = unit([0.10, -0.20, 0.97])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.42, -0.90, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


LAP = 0.050     # so far the skin of a front part reaches over the hind one at a joint


def tucked(point):
    """A point of the hind part's first ring, moved in a hair under the skin that laps over it."""
    x, y, along = point
    d = (along + LENGTH / 2) / PERCENT
    middle = up(float(top(d) + bot(d)) / 2)
    return np.array([x * 0.965, middle + (y - middle) * 0.990, along])


def strips(loft, segments, points):
    """As `Loft.quads`, but with faces that span from one of the given points of a ring to the next."""
    for i in segments:
        for k, m in zip(points, points[1:]):
            corners = [(i, k), (i + 1, k), (i + 1, m), (i, m)]
            for side in (1, -1):
                yield (i, k, side, [loft.rings[a][b] * (side, 1, 1) for a, b in corners], [loft.flat[a][b] for a, b in corners],
                       [(*loft.rings[a][b], b, a, loft.girth[a][b]) for a, b in corners])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, up(float(top(d) + bot(d)) / 2), z(d))
    centre = up(7.0)
    model.bone("root", None, (0, centre, 0))
    body = model.bone("body", "root", (0, centre, z(35)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, up(-1.4), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, up(float(top(20))), z(20)))
    model.bone("dorsal_fin_2", "rear", (0, up(float(top(JOINTS[0]))), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, up(float(bot(JOINTS[0]))), z(JOINTS[0])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(count):
        x, y = LAYOUT["mouth"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, borrowed=False):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / PERCENT
        mesh.add(points, [uv + corner for uv in flat], inside=(0, up(float(top(d) + bot(d)) / 2), z(d)), island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    parts = (*strips(loft, [0], (0, 1, 2, WIDEST, POINTS - 1)), *loft.quads(range(1, FIRST_TAIL)), *strips(loft, range(FIRST_TAIL, len(loft.rings) - 1), SLENDER))
    for i, k, side, points, flat, attrs in parts:
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i in (FIRST_REAR, FIRST_TAIL):
            points = [tucked(p) if a[4] == i else p for p, a in zip(points, attrs)]
        if i < CORNER_RING and k >= WIDEST:      # palate and back of the mouth
            mesh.add(points, patch(4), inside=(0, up(1.5), z(3)), island="mouth")
        else:
            skin(mesh, points, flat, attrs, side)

    # Behind these joints the front part laps a little over the hind one, which begins a hair deeper: a bend then opens
    # no gap, and what comes out from under the edge is the same painted skin.
    for index, mesh, points in ((FIRST_REAR, body, range(POINTS)), (FIRST_TAIL, rear, SLENDER)):
        share = LAP / (loft.rings[index + 1][0, 2] - loft.rings[index][0, 2])
        lap = Loft([loft.rings[index], loft.rings[index] * (1 - share) + loft.rings[index + 1] * share], DENSITY, anchor=WIDEST)
        lap.flat = [loft.flat[index], loft.flat[index] * (1 - share) + loft.flat[index + 1] * share]
        for _, k, side, corners, flat, attrs in strips(lap, [0], points):
            skin(mesh, corners, flat, attrs, side, borrowed=True)

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 6]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, WIDEST)] + corner + (1, -0.6 * (j >= WIDEST)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=side < 0)

    # The last joint is too thin for a lap. A sleeve inside it, moving with the fin, fills the gap instead.
    ring = loft.rings[FIRST_CAUDAL]
    hub = np.array([0, ring[:, 1].mean(), ring[0, 2]])
    sleeve = Loft([(ring - hub) * (0.70, 0.90, 1) + hub - (0, 0, 0.055), ring], DENSITY, anchor=WIDEST)
    sleeve.flat = [loft.flat[FIRST_CAUDAL] - (0.055 * DENSITY, 0), loft.flat[FIRST_CAUDAL]]
    for _, k, side, points, flat, attrs in strips(sleeve, [0], (0, 2, 4, 6)):
        skin(caudal, points, flat, attrs, side, borrowed=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale, drop):
        w, m, b = half_width(d) * PERCENT * scale, mouth(d) - drop, float(np.interp(d, [0, 2.0, 3.0], [-1.5, -2.9, -2.95]))
        return np.array([(0, up(m - 0.1), z(d)), (w, up(m), z(d + 0.5)), (0.72 * w, up(b * 0.8 + m * 0.2), z(d + 0.4)), (0, up(b), z(d + 0.1))])
    chin = Loft([jaw_ring(0.4, 1.0, 0.05), jaw_ring(2.6, 1.05, 0.12)], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch(4), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, up(-1.2), z(2)), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in chin.rings[0]], [uv + chin_corner + (1, 0) for uv in chin.flat[0]], outward=(0, 0, -1), island="jaw",
                attrs=[(*p, j, 0, chin.girth[0][j]) for j, p in enumerate(chin.rings[0])], mirrored=side < 0)

    far_eye = add_eyes(body, loft)

    sheets = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        sheets[name].add_to(model.mesh(bone), density=DENSITY, corner=on_grid(name, sheets[name]), island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        outward = (1, 0.2, 0) if name == "pectoral" else (0.3, -1, 0)     # the pelvic fins are lit as the belly they lie on
        for side in ("right", "left"):
            sheets[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=outward,
                                mirror=side == "left", mirrored=side == "left")
    add_spines(tail, corner)

    kept = [i for i in range(len(loft.rings)) if i not in (GILL_RING, 8, 10, FIRST_TAIL + 1)]
    small = Loft([loft.rings[i] for i in kept], DENSITY, anchor=WIDEST)
    small.flat = [loft.flat[i] for i in kept]
    rear_at, tail_at, caudal_at = (kept.index(i) for i in (FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL))
    model.add_far(small, corner, {"body": (0, rear_at), "rear": (rear_at, tail_at), "tail": (tail_at, caudal_at), "caudal_fin": (caudal_at, len(kept) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0135)
    return model, sheets


def add_spines(tail, corner):
    """The folded scalpel on each side of the tail stalk: a low ridge, hinged behind, with its point forward."""
    h = SPINE["h"]
    side_of = lambda d: float(half_width(d)) * PERCENT
    points = [(side_of(72.4) - 0.003, h, 72.4), (side_of(76.6) - 0.003, h + 1.0, 76.6), (side_of(76.4) + 0.015, h, 76.4), (side_of(76.6) - 0.003, h - 1.0, 76.6)]
    tip, upper, ridge, lower = [(x, up(y), z(d)) for x, y, d in points]
    place = lambda p: (corner[0] + p[2] * DENSITY, corner[1] - p[1] * DENSITY)
    for side in (1, -1):
        for face, outward in (((tip, upper, ridge), (side, 0.5, 0)), ((tip, ridge, lower), (side, -0.5, 0)), ((upper, ridge, lower), (0, 0, 1))):
            tail.add([np.multiply(p, (side, 1, 1)) for p in face], [place(p) for p in face], outward=outward, island="skin", mirrored=True)


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome that rises from the rim of the socket, on the flat of the head and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    cheek = [loft.rings[a][b] for a, b in ((EYE_RING, 2), (EYE_RING + 1, 2), (EYE_RING + 1, 3), (EYE_RING, 3))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, up(EYE["h"]), z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    over = np.cross(back, normal)
    over = over if over[1] > 0 else -over
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * over + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, dome = circle(SOCKET, -0.004), circle(0.90, 0.015)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.0, 0.012)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game gives a flank at most two thirds of its light, so the yellow is as bright as it can be, and shadows
# turn towards ochre instead of the olive that darker yellow would be.

BACK = ([0.0, 0.10, 0.24, 0.45, 0.70, 1.0], [(248, 206, 8), (252, 212, 10), (255, 217, 14), (255, 222, 18), (255, 226, 30), (255, 234, 64)])
OCHRE, DEEP = (226, 158, 6), (196, 124, 8)
PALE = (255, 240, 84)
FIN, FIN_RAY, FIN_EDGE = (255, 227, 30), (242, 184, 10), (255, 240, 84)
WHITE = (255, 255, 255)

# Hind edge of the gill cover, from behind the eye down and forward under the cheek, and the edge of the cheek before it.
GILL_EDGE = [(18.6, 15.8), (19.9, 12.8), (20.2, 9.4), (19.6, 5.8), (17.9, 2.4), (15.2, -0.4), (12.2, -2.2), (9.4, -2.9)]
FOLD = [(16.4, 9.8), (16.0, 6.6), (14.4, 3.4), (11.8, 1.0)]


def curve(points, steps=6):
    """A smooth line through the given points (Catmull-Rom)."""
    p = np.asarray(points, float)
    p = np.concatenate([p[:1], p, p[-1:]])
    t = (np.arange(steps) / steps)[:, None]
    line = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - e) * t ** 2 + (3 * b - a - 3 * c + e) * t ** 3) for a, b, c, e in zip(p, p[1:], p[2:], p[3:])]
    return np.concatenate([*line, p[-2:-1]])


def smooth(edge0, edge1, x):
    t = step(edge0, edge1, x)
    return t * t * (3 - 2 * t)


def place_of(attrs):
    """Percent of the length behind the snout, and above the mouth."""
    return (attrs[..., 2] + LENGTH / 2) / PERCENT, (attrs[..., 1] - MOUTH_HEIGHT) / PERCENT


def tail_colours(d, h):
    """Colour and rays of the tail fin, the same on the skin of the stalk and on the fin, so that no edge shows
    where the flesh ends. The rays fan out from the stalk."""
    fan = (h - AXIS) / np.interp(d, *TAIL_OUTER)
    colour = mix(np.broadcast_to(np.array(BACK[1][3], float), (*np.shape(d), 3)), FIN, step(80, 88, d))
    line = np.abs((fan * 7 + 0.5) % 1 - 0.5)                  # distance to the next ray, as a share of the gap
    colour = mix(colour, FIN_RAY, 0.55 * step(0.26, 0.10, line) * step(81, 87, d))
    twig = np.abs((fan * 14 + 0.5) % 1 - 0.5)
    colour = mix(colour, FIN_RAY, 0.30 * step(0.24, 0.12, twig) * step(90, 93, d))
    return mix(colour, OCHRE, 0.35 * step(0.72, 1.0, np.abs(fan)) * step(81, 86, d))


def paint_skin(mask, attrs):
    k, ring, t = (attrs[..., i] for i in (3, 4, 5))
    d, h = place_of(attrs)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(t, *BACK)
    # broad soft clouds, so that no large face is one flat colour
    cloud = noise(d * 0.075 + 3, h * 0.085, 31) - 0.5
    colour = colour * (1 + np.stack([0.0 * cloud, 0.075 * cloud, 0.3 * cloud], axis=-1))
    # Form: the flank bulges, and the skin sinks along the roots of the fins.
    colour = mix(colour, PALE, 0.34 * smooth(1.0, 0.1, np.hypot((d - 40) / 27, (h - 9) / 15)))
    colour = mix(colour, PALE, 0.22 * smooth(3.4, 0.6, np.abs(h - AXIS)) * step(44, 58, d) * step(80, 74, d))
    ridge, keel = top(d) - h, h - bot(d)
    colour = mix(colour, OCHRE, 0.30 * smooth(4.2, 0.4, ridge) * step(18, 24, d) * step(80, 76, d))
    colour = mix(colour, OCHRE, 0.34 * smooth(3.4, 0.3, keel) * step(38, 44, d) * step(80, 76, d))
    # The tiny scales give a fine rough skin: short upright strokes, in rows.
    row = ys // 2
    scale = paintkit.cell_random((xs + (row % 2) * 2) // 3, row, 12)
    colour = colour * (1 + (np.array([0.01, 0.055, 0.14]) * ((scale - 0.5) * step(15, 24, d))[..., None]))
    # Muscles show as faint chevrons on the hind part of the flank.
    chevron = np.sin(2 * np.pi * (d + 0.42 * np.abs(h - AXIS)) / 5.2)
    colour = mix(colour, OCHRE, 0.10 * np.clip(chevron, 0, 1) * step(30, 44, d) * step(72, 62, d) * step(3, 8, np.minimum(ridge, keel)))

    colour = paint_head(colour, d, h, ring)

    # Shadowed pit from which the pectoral fin springs, a little reddish as in life.
    pit = np.hypot((d - 23.4) / 2.0, (h - 1.6) / 3.4)
    colour = mix(colour, (240, 150, 40), 0.62 * step(1.2, 0.5, pit))

    # The white spine that gives surgeonfish their name, folded into its groove.
    along = (d - SPINE["d"]) / (SPINE["end"] - SPINE["d"])
    off = np.abs(h - SPINE["h"])
    groove = np.hypot((d - 74.4) / 4.0, off / 1.75)
    colour = mix(colour, DEEP, 0.55 * step(1.08, 0.80, groove))
    blade = (along > 0) & (along < 1) & (off < 1.15 * np.sqrt(np.clip(along * 1.6, 0, 1)))
    colour = np.where(blade[..., None], WHITE, colour)
    return mix(colour, tail_colours(d, h), step(79.0, 82.0, d))


def paint_head(colour, d, h, ring):
    """Cheek, gill cover, lips and nostrils."""
    line = curve(GILL_EDGE)
    edge, along = paintkit.polyline_distance(d, h, [tuple(p) for p in line])
    order = np.argsort(line[:, 1])
    inside = (d < np.interp(h, line[order, 1], line[order, 0])) & (h > -3.2)
    shown = step(0.0, 0.14, along) * step(1.0, 0.86, along)
    colour = mix(colour, PALE, 0.30 * smooth(6.5, 1.0, np.hypot(d - 13.6, (h - 6.0) * 0.8)))        # the cheek bulges
    colour = mix(colour, OCHRE, 0.26 * smooth(3.4, 0.3, np.abs(h - 0.55 * top(d) - 0.5)) * step(2.5, 4.5, d) * step(10.5, 7.5, d))     # hollow side of the snout
    fold, part = paintkit.polyline_distance(d, h, [tuple(p) for p in curve(FOLD)])
    colour = mix(colour, OCHRE, 0.60 * step(0.95, 0.25, fold) * step(0.0, 0.2, part) * step(1.0, 0.8, part))
    colour = mix(colour, PALE, 0.75 * shown * inside * step(1.45, 0.85, edge))
    colour = mix(colour, DEEP, 0.80 * shown * ~inside * step(1.70, 0.35, edge))
    colour = mix(colour, DEEP, 0.75 * (np.hypot(d - 10.4, h - 11.0) < 0.42))                         # nostril
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) * PERCENT / EYE["radius"]
    colour = mix(colour, OCHRE, 0.55 * step(1.72, 1.30, socket))

    cleft = mouth(d)
    lip = (ring < 1) & (h < cleft + np.interp(d, [0, 1.6, 2.9], [2.2, 1.5, 0.5]))
    colour = mix(colour, (255, 206, 60), 0.85 * lip)
    colour = mix(colour, OCHRE, 0.55 * ((ring < 1.1) & ~lip & (h < cleft + np.interp(d, [0, 1.6, 2.9], [3.0, 2.3, 1.2]))))
    return mix(colour, (150, 84, 14), 0.85 * (ring < 1.02) * (h < cleft + 0.38) * (h > cleft - 0.5))


def paint_jaw(attrs):
    d, h = place_of(attrs)
    k = attrs[..., 3]
    colour = ramp(k, [1.0, 1.7, 3.0], [(255, 208, 62), (255, 214, 40), (255, 228, 50)])
    colour = mix(colour, OCHRE, 0.5 * step(0.35, 0.1, np.abs(k - 1.75)))
    return mix(colour, (150, 84, 14), 0.5 * (k < 1.15))


def paint_eye(attrs):
    """A large black pupil, a golden iris, and round it the fine dark and yellow rings of the socket."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.85], [(255, 206, 60), (246, 180, 34), (214, 140, 20)])
    colour = np.where((radius < 0.58)[..., None], (255, 222, 120), colour)
    colour = np.where((radius < 0.46)[..., None], (14, 11, 12), colour)
    colour = np.where((radius > 0.86)[..., None], (150, 92, 12), colour)
    rim = ramp(b, [-1.3, -0.4, 0.5, 1.3], [(255, 232, 70), (255, 222, 40), (250, 206, 22), (244, 194, 14)])
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.11)[..., None], (246, 248, 255), colour)


def paint_sail(m, spines, seed):
    """Dorsal and anal fin: close, dark rays on a clear yellow membrane, orange at the root and with a fine bright margin."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(248, 200, 12), (255, 218, 20), FIN, (255, 235, 44)])
    drift = noise(m.position * 9, m.along * 3, seed) - 0.5
    colour = colour * (1 + np.stack([0 * drift, 0.06 * drift, 0.2 * drift], axis=-1))
    strength = np.where(m.cell < spines - 1, 0.80, 0.62)
    colour = mix(colour, FIN_RAY, strength * step(0.0085, 0.0040, m.ray))
    # soft rays split in two towards their tips
    twig = np.abs(m.across - 0.5) * m.gap
    colour = mix(colour, FIN_RAY, 0.36 * step(0.0080, 0.0040, twig) * step(0.55, 0.70, m.along) * (m.cell >= spines) * (m.gap > 0.034))
    limit = 1 - np.where(m.cell < spines - 1, 0.06, 0.015) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return mix(colour, FIN_EDGE, 0.8 * step(0.945, 0.965, m.along)), limit


def paint_dorsal(m, first, last):
    colour, limit = paint_sail(m, SPINES, 7)
    return colour, (m.cell >= first) & (m.cell <= last) & (m.along <= limit)


def paint_anal(m):
    colour, limit = paint_sail(m, 3, 11)
    return colour, m.inside & (m.along <= limit)


def paint_paired(m, root):
    colour = ramp(m.along, [0.0, 0.3, 1.0], [root, (255, 222, 34), (255, 238, 72)])
    colour = mix(colour, FIN_RAY, 0.65 * step(0.0080, 0.0040, m.ray) * step(0.010, 0.020, m.gap))
    colour = np.where(((m.cell == 0) & (m.across < 0.6))[..., None], (246, 192, 20), colour)         # the strong first ray
    return colour, m.inside & (m.along <= 1 - 0.06 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_caudal(attrs):
    d = (attrs[..., 0] + LENGTH / 2) / PERCENT
    h = (attrs[..., 1] - MOUTH_HEIGHT) / PERCENT
    height = np.abs(h - AXIS)
    behind = np.interp(height, *TAIL_INNER) - d
    colour = mix(tail_colours(d, h), FIN_EDGE, 0.85 * step(1.2, 0.7, behind))
    return colour, (height < np.interp(d, *TAIL_OUTER)) & (behind > 0)


def paint(model, sheets):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_skin(mask, attrs)[mask], True
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (186, 104, 84), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED + 1), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)), "anal": paint_anal,
                "pelvic": lambda m: paint_paired(m, (255, 214, 40)), "pectoral": lambda m: paint_paired(m, (250, 184, 40))}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else sheets[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    mask, attrs = paintkit.bake(faces, "caudal", WIDTH, HEIGHT)
    fin_colour, fin_alpha = paint_caudal(attrs)
    colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = (JOINTS[0] - 20) * PERCENT
    clip.hold("dorsal_fin_1", "position", (0, -front, 0)).hold("dorsal_fin_1", "rotation", (float(np.degrees(np.arctan2(front - rear, reach))), 0, 0))
    clip.hold("dorsal_fin_2", "position", (0, -rear, 0))


def animations():
    clips = {}

    # Hovering: the pectoral fins row in turn, up and down, the body hardly moves, it breathes.
    idle = animkit.Clip(2.4, 48)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 1.1, 50), ("tail", 2.4, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 150)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-12 + 12 * animkit.sine(phase, 3, l + 90)), s * (2 + 22 * animkit.sine(phase, 3, l))))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * (-3 + 3 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (5.0 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Patrolling: surgeonfish row with their pectoral fins, which beat like wings; the tail follows with a
    # moderate wave of the same beat.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("rear", 2.2, 50), ("tail", 5.0, 105), ("caudal_fin", 8.0, 165)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (-18 + 14 * animkit.sine(phase, 2, s * 30 + 90)), s * (4 + 34 * animkit.sine(phase, 2, s * 30))))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    swim.track("root", "position", lambda phase: (0, 0.010 * animkit.sine(phase, 2, 100), 0))
    fold_dorsal(swim, 0.03, 0.06)
    clips["swim"] = swim

    # Fleeing: now the tail does the work. Dorsal and anal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.0, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, 0)).hold(f"pectoral_{side}", "position", (-sign * 0.014, 0, 0))
        dart.hold(f"pelvic_{side}", "rotation", (11, sign * 5, sign * 7))
    fold_dorsal(dart, 0.08, 0.18)
    dart.hold("anal_fin", "position", (0, 0.09, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.15 - up(7.0) + 0.14 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -19), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_sheets = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_sheets)))
    check_layout(fish)
