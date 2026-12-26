"""Gem tang (Zebrasoma gemmatum): model, texture and animations.

    python tools/species/gem_tang.py            writes the asset files
    python tools/species/gem_tang.py --layout   writes a texture that shows the layout instead

An adult of 18 cm total length at real size: 16 units to the block, so 2.88 units from the snout to the
tips of the tail. All proportions below are percent of the total length, measured on photographs of
living fish from the side: `d` behind the tip of the snout and `h` above the height at which the jaws meet.
The body without fins is 46 % deep and 12 % wide, the snout is a short pointed cone, hollow above and
almost straight below, the eye sits at 13 % and well below the forehead. The tail stalk is deep for a
Zebrasoma, black, and its spine lies in a black sheath; the yellow begins behind it, still on the flesh.
Fin rays: dorsal IV, 27-28; anal III, 24-25. The white dots lie in rows along the fish that run on into the
fins; they are placed one by one on the texels, two texels wide on head and nape and single ones on the fins.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "gem_tang"
WIDTH, HEIGHT = 512, 256
DENSITY = 100       # texels per unit
EYE_DENSITY = 170
LENGTH = 2.88
PERCENT = LENGTH / 100
MOUTH_HEIGHT = 0.704    # of h = 0 above the ground; the belly is then at 0.2


def z(d):
    return d * PERCENT - LENGTH / 2


def up(h):
    return MOUTH_HEIGHT + h * PERCENT


# Outline of head and trunk without fins: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 1.0, -1.3, 1.10),
    (2.8, 2.6, -2.8, 1.85),
    (6.0, 5.6, -3.9, 2.60),
    (9.0, 11.6, -5.2, 3.35),
    (12.0, 18.8, -7.4, 4.00),
    (15.0, 23.4, -10.2, 4.60),
    (18.0, 26.0, -12.8, 5.10),
    (22.0, 27.6, -15.0, 5.60),
    (26.0, 28.3, -16.4, 5.90),
    (30.0, 28.6, -17.1, 6.05),
    (36.0, 28.6, -17.5, 6.05),
    (41.0, 28.0, -17.4, 5.85),
    (47.0, 26.8, -16.5, 5.45),
    (52.0, 25.0, -14.9, 4.90),
    (61.0, 20.2, -10.0, 3.80),
    (65.0, 17.5, -6.8, 3.28),
    (69.0, 14.4, -3.6, 2.75),
    (75.5, 11.2, 1.8, 2.00),
    (80.0, 11.4, 1.8, 1.30),
    (84.0, 12.0, 1.2, 0.45),
])
AXIS = 6.6                      # height of the middle of the tail
MOUTH_CORNER = 2.8
JOINTS = (52.0, 69.0, 80.0)     # body | rear | tail | caudal fin
POINTS = 7                      # of a half ring, from the ridge of the back to the keel
WIDEST = 3                      # the widest point; the texture is anchored there, and the upper jaw ends there
# Between back and belly: share of the half width and of the depth. Six facets a side, each looking a clearly
# different way, give the thin disc its roundness under the game's one normal per face.
BODY_SHAPE = [(0.40, 0.030), (0.80, 0.165), (1.00, 0.46), (0.82, 0.76), (0.42, 0.94)]
REAR_SHAPE = [(0.42, 0.040), (0.82, 0.180), (1.00, 0.47), (0.82, 0.75), (0.44, 0.94)]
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
    return -0.1 - 0.36 * d


def ring_of(points):
    """Half ring from (d, h, share of the half width) of each point: rings of the head sweep back and forth."""
    return np.array([(share * half_width(d) * PERCENT, up(h), z(d)) for d, h, share in points])


def section(d, shape):
    return ring_of([(d, top(d) - f * (top(d) - bot(d)), share) for share, f in [(0.0, 0.0), *shape, (0.0, 1.0)]])


def rings():
    # The flesh runs out into the tail fin in a thin, narrow edge.
    blunt = section(84.0, TAIL_SHAPE)
    blunt[:, 1] = up(AXIS) + (blunt[:, 1] - up(AXIS)) * 0.62
    return [
        # upper jaw: the last points of the first ring are the palate
        ring_of([(-0.1, 1.15, 0), (0.1, 0.95, 0.62), (0.5, 0.45, 1.15), (0.9, mouth(0.9), 1.10), (0.7, mouth(0.7), 0.6), (0.5, mouth(0.5), 0.3), (0.3, mouth(0.3), 0)]),
        ring_of([(2.8, 2.65, 0), (2.8, 2.35, 0.55), (2.8, 1.2, 0.95), (2.8, mouth(2.8), 1.0), (2.8, -1.9, 0.86), (2.8, -2.55, 0.5), (2.8, -2.8, 0)]),
        ring_of([(6.7, 6.5, 0), (6.5, 5.8, 0.50), (6.1, 4.0, 0.90), (5.8, 1.0, 1.0), (5.6, -1.7, 0.90), (5.5, -3.3, 0.5), (5.5, -3.8, 0)]),
        ring_of([(9.0, 11.2, 0), (8.7, 10.2, 0.46), (8.0, 8.2, 0.87), (7.3, 3.2, 1.03), (7.0, -0.8, 0.94), (6.9, -3.9, 0.52), (7.0, -4.4, 0)]),
        # The eye lies on one flat facet between the points 2 and 3 of the next two rings.
        ring_of([(11.6, 17.9, 0), (11.1, 16.8, 0.42), (10.1, 13.6, 0.84), (8.9, 5.6, 1.06), (8.4, 0.4, 0.98), (8.4, -4.0, 0.55), (8.6, -5.1, 0)]),
        ring_of([(16.3, 24.6, 0), (16.6, 23.4, 0.40), (17.2, 18.8, 0.86), (16.8, 5.6, 1.04), (15.0, -2.0, 0.94), (13.9, -7.4, 0.50), (13.6, -9.0, 0)]),
        # hind edge of the gill cover, and the skin behind it, which lies deeper
        ring_of([(21.0, 27.2, 0), (21.0, 25.8, 0.40), (20.8, 20.0, 0.84), (19.6, 6.6, 1.05), (18.0, -3.0, 0.93), (17.1, -10.0, 0.48), (17.0, -12.0, 0)]),
        ring_of([(25.2, 28.2, 0), (25.0, 26.7, 0.40), (24.0, 20.4, 0.81), (21.2, 6.6, 0.97), (19.7, -3.4, 0.875), (19.2, -11.5, 0.46), (19.2, -13.5, 0)]),
        ring_of([(31.5, 28.6, 0), (31.5, 27.1, 0.40), (31.0, 21.0, 0.80), (30.0, 7.2, 1.0), (29.0, -6.4, 0.82), (28.4, -14.4, 0.42), (28.0, -16.8, 0)]),
        section(36.0, BODY_SHAPE),
        section(41.0, BODY_SHAPE),
        section(47.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(61.0, REAR_SHAPE),
        section(65.0, REAR_SHAPE),
        section(JOINTS[1], REAR_SHAPE),
        section(75.5, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        blunt,
    ]


CORNER_RING, EYE_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 1, 4, 6, 12, 15, 17
BROW = range(1, GILL_RING)     # between these rings the forehead has a texture of its own
EYE = dict(d=13.4, h=12.2, radius=2.15 * PERCENT)
SOCKET = 1.24                   # the raised rim of the socket reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2
SPINE = dict(d=69.8, end=75.6, h=6.5)       # the folded spine of the tail stalk

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_1": (250, 2), "dorsal_2": (250, 66), "caudal": (406, 2), "anal": (366, 100), "pectoral": (250, 184),
          "brow": (4, 150), "eye": (322, 206), "pelvic": (356, 212), "jaw": (420, 212), "mouth": (444, 212)}
PATCH = 6                       # side of the plain patch for the inside of the mouth

SPINES, SOFT = 4, 28            # rays of the dorsal fin
SHARED = 15                     # both parts of it show the two membranes behind this ray, so no slit opens between them
# Where a ray begins on the outline of the body, and where it ends. The rays lie far back.
DORSAL = ([17, 20, 24, 29, 35, 41, 47, 53, 59, 65, 71, 75.5],
          [(18.6, 27.6), (24, 32.4), (31.4, 36.8), (40.5, 40.8), (50, 42.4), (59, 42.0), (66, 39.4), (71.6, 34.8), (75.6, 28.6), (78.4, 21.8), (79.8, 15.6), (79.6, 12.4)])
ANAL = ([38, 41, 45, 50, 55, 59.5, 63.5, 67, 70, 73, 75.5],
        [(40.5, -19.2), (47, -21.6), (55, -23.6), (63.5, -24.0), (70.5, -22.4), (76, -18.8), (80, -13.8), (82.4, -8.4), (83, -3.8), (82, -0.6), (79.8, 1.2)])


def sail(table, count, down=False):
    bases, tips = np.asarray(table[0], float), np.asarray(table[1], float)
    at, every = np.linspace(0, 1, len(bases)), np.linspace(0, 1, count)
    d = np.interp(every, at, bases)
    ends = np.stack([np.interp(every, at, tips[:, i]) for i in (0, 1)], axis=1)
    return [((z(b), up(bot(b) if down else top(b))), (z(p), up(q))) for b, (p, q) in zip(d, ends)]


def dorsal_rays():
    return sail(DORSAL, SPINES + SOFT)


def anal_rays():
    return sail(ANAL, 28, down=True)


# The tail fin is cut almost straight, with drawn-out corners. Outer edge: half height at each length. Trailing edge: length at each half height.
TAIL_OUTER = ([78, 80, 82, 85, 90, 94, 97, 100], [4.6, 5.0, 5.7, 7.2, 10.0, 12.2, 13.5, 14.2])
TAIL_INNER = ([0, 5, 9, 12, 13.6, 14.2], [97.2, 97.5, 98.2, 99.3, 100, 100])


class Tail(Fin):
    """The tail fin: one quad for each half, out of which the alpha of the texture cuts the outline."""

    def __init__(self):
        self.parts = [[(z(d), up(AXIS + sign * h)) for d, h in ((78, 0), (100.4, 0), (100.4, 15.0), (78, 5.4))] for sign in (1, -1)]
        every = np.concatenate(self.parts)
        self.low, self.high = every.min(axis=0), every.max(axis=0)

    def quads(self):
        return self.parts


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (z, y)."""
    dorsal, anal = dorsal_rays(), anal_rays()
    pectoral = []       # paired fins: p runs along the fin, q across it; the upper rays are the longest
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.20, 0.26, 0.33, 0.41, 0.49, 0.55, 0.54])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-52, -12, 20]))
        base = np.array([0.010 * t, 0.062 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    tips = [(0.43, 0.016), (0.41, -0.015), (0.36, -0.046), (0.30, -0.067), (0.24, -0.077), (0.18, -0.075)]
    pelvic = [((p, q), tip) for p, q, tip in zip(np.linspace(0, 0.095, 6), np.linspace(0.026, -0.026, 6), tips)]
    first, second = dorsal[:SHARED + 3], dorsal[SHARED:]
    return {
        "dorsal_1": Fin(first, [0, 3, 7, 11, SHARED + 2], pad=0.015, embed=0.04),
        "dorsal_2": Fin(second, [0, 3, 6, 9, 12, len(second) - 1], pad=0.015, embed=0.04),
        "anal": Fin(anal, [0, 4, 8, 13, 18, 22, 27], pad=0.015, embed=0.08),
        "caudal": Tail(),
        "pectoral": Fin(pectoral, [0, 5, 13], pad=0.015, embed=0.03),
        "pelvic": Fin(pelvic, [0, 5], pad=0.012, embed=0.03),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.150, up(-1.6), z(23.2)])
PECTORAL_ALONG = unit([0.40, 0.26, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.05, 1, -0.3]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.050, up(-15.4), z(26.4)])
PELVIC_ALONG = unit([0.10, -0.20, 0.97])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.42, -0.90, 0]), PELVIC_ALONG))


def on_grid(name, fin):
    """Corner of a fin on the texture, shifted by less than a texel so that all fins of the midline
    share one grid. Where the two parts of the dorsal fin overlap they then show the same texels."""
    x, y = LAYOUT[name]
    return np.array([x + (fin.low[0] * DENSITY) % 1, y + 1 - (fin.high[1] * DENSITY) % 1])


LAP = 0.060     # so far the skin of a front part reaches over the hind one at a joint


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


def skin_corner():
    return np.array(LAYOUT["skin"]) - Loft(rings(), DENSITY, anchor=WIDEST).bounds()[0]


def brow_flat(loft):
    """The forehead stands so steep that the unrolled skin would smear its dots. Its two upper sectors are laid out along
    the ridge instead: for each ring the places of its points 0, 1 and 2, in texels."""
    flat, along = [], 0.0
    for i in range(BROW.start, BROW.stop + 1):
        ring = loft.rings[i][:3]
        if i > BROW.start:
            along += float(np.mean(np.linalg.norm(ring - loft.rings[i - 1][:3], axis=1)))
        steps = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ring[:, :2], axis=0).T))])
        flat.append(np.array([(along, across) for across in steps]) * DENSITY + LAYOUT["brow"])
    return flat


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, up(float(top(d) + bot(d)) / 2), z(d))
    centre = up(6.0)
    model.bone("root", None, (0, centre, 0))
    body = model.bone("body", "root", (0, centre, z(35)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, up(-1.4), z(MOUTH_CORNER)))
    model.bone("dorsal_fin_1", "body", (0, up(float(top(17))), z(17)))
    model.bone("dorsal_fin_2", "rear", (0, up(float(top(JOINTS[0]))), z(JOINTS[0])))
    model.bone("anal_fin", "rear", (0, up(float(bot(JOINTS[0]))), z(JOINTS[0])))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft, corner = Loft(rings(), DENSITY, anchor=WIDEST), skin_corner()

    def patch(count):
        x, y = LAYOUT["mouth"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, borrowed=False):
        d = (float(np.mean([p[2] for p in points])) + LENGTH / 2) / PERCENT
        mesh.add(points, [uv + corner for uv in flat], inside=(0, up(float(top(d) + bot(d)) / 2), z(d)), island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    parts = (*strips(loft, [0], (0, 1, 2, WIDEST, POINTS - 1)), *loft.quads(range(1, FIRST_TAIL)), *strips(loft, range(FIRST_TAIL, len(loft.rings) - 1), SLENDER))
    brow, model.under = brow_flat(loft), Mesh()
    for i, k, side, points, flat, attrs in parts:
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i in (FIRST_REAR, FIRST_TAIL):
            points = [tucked(p) if a[4] == i else p for p, a in zip(points, attrs)]
        if i < CORNER_RING and k >= WIDEST:      # palate and back of the mouth
            mesh.add(points, patch(4), inside=(0, up(1.5), z(3)), island="mouth")
        elif i in BROW and k < 2:
            a = i - BROW.start
            centre_of = (0, up(float(top(30) + bot(30)) / 2), z(30))
            skin(model.under, points, flat, attrs, side)        # from afar the plain skin is seen here
            mesh.add(points, [brow[a][k], brow[a + 1][k], brow[a + 1][k + 1], brow[a][k + 1]], inside=centre_of, island="brow", attrs=attrs, mirrored=side < 0)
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
    sleeve = Loft([(ring - hub) * (0.70, 0.90, 1) + hub - (0, 0, 0.066), ring], DENSITY, anchor=WIDEST)
    sleeve.flat = [loft.flat[FIRST_CAUDAL] - (0.066 * DENSITY, 0), loft.flat[FIRST_CAUDAL]]
    for _, k, side, points, flat, attrs in strips(sleeve, [0], (0, 2, 4, 6)):
        skin(caudal, points, flat, attrs, side, borrowed=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale, drop):
        w, m, b = half_width(d) * PERCENT * scale, mouth(d) - drop, float(np.interp(d, [0, 2.0, 3.0], [-1.5, -2.75, -2.85]))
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

    kept = [i for i in range(len(loft.rings)) if i not in (3, GILL_RING, 9, 11, 14, FIRST_TAIL + 1)]
    small = Loft([loft.rings[i] for i in kept], DENSITY, anchor=WIDEST)
    small.flat = [loft.flat[i] for i in kept]
    rear_at, tail_at, caudal_at = (kept.index(i) for i in (FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL))
    model.add_far(small, corner, {"body": (0, rear_at), "rear": (rear_at, tail_at), "tail": (tail_at, caudal_at), "caudal_fin": (caudal_at, len(kept) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.0160)
    return model, sheets


def add_spines(tail, corner):
    """The folded scalpel on each side of the tail stalk: a low ridge, hinged behind, with its point forward."""
    h = SPINE["h"]
    side_of = lambda d: float(half_width(d)) * PERCENT
    start, end = SPINE["d"] + 0.6, SPINE["end"] - 0.4
    points = [(side_of(start) - 0.003, h, start), (side_of(end) - 0.003, h + 1.0, end), (side_of(end - 0.2) + 0.018, h, end - 0.2), (side_of(end) - 0.003, h - 1.0, end)]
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

    foot, dome = circle(SOCKET, -0.004), circle(0.90, 0.017)
    faces = [[foot[j], foot[(j + 1) % 8], dome[(j + 1) % 8], dome[j]] for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.0, 0.012)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# The game gives a flank at most two thirds of its light, so the ground is a little lighter than on a photograph:
# black would hide the facets.

BACK = ([0.0, 0.12, 0.30, 0.55, 0.80, 1.0], [(42, 41, 49), (52, 49, 52), (58, 52, 51), (54, 48, 49), (50, 48, 55), (54, 55, 66)])
SHADE, SHEEN, WARM = (20, 19, 25), (82, 77, 74), (78, 56, 42)
FIN, FIN_RAY, FIN_EDGE = (42, 42, 52), (56, 56, 67), (22, 23, 32)
YELLOW, LEMON, UMBER, MARGIN = (240, 196, 22), (255, 226, 74), (122, 88, 12), (112, 136, 158)
DOT, DOT_COOL, DOT_TAIL = (255, 253, 240), (222, 232, 242), (255, 253, 220)

# Hind edge of the gill cover, from behind the eye down and forward under the cheek, and the edge of the cheek before it.
GILL_EDGE = [(17.8, 13.0), (19.2, 10.2), (19.7, 6.6), (19.2, 3.0), (17.6, -0.8), (15.0, -4.0), (12.2, -6.0), (9.6, -6.4)]
FOLD = [(16.2, 7.4), (15.8, 4.0), (14.2, 0.6), (11.6, -2.0)]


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


def scatter():
    """The dots: (d, h, kind) of each, percent of the length. The rows run along the fish and draw together towards
    the tail, as the lines of the scales do. Kind 0 is a round dot of the head or nape, 1 a short dash of the flank,
    2 a fine dot of the hind parts and fins."""
    dots, chance = [], np.random.default_rng(41)
    # Head and nape: round dots, less strictly in rows, as those of a honeycomb.
    for j in range(-17, 32):
        for i in range(0, 26):
            d = 0.4 + 1.98 * (i + 0.5 * (j % 2)) + chance.uniform(-0.28, 0.28)
            h = 1.66 * j + 0.10 * d + chance.uniform(-0.20, 0.20)
            if d < np.interp(h, [-16, -8, 0, 14, 20, 26, 32], [15, 17, 18.6, 19, 24, 27, 25]):
                dots.append((d, h, 0))
    front = np.array([dot[:2] for dot in dots])
    for j in range(-34, 48):
        d = 8 + chance.uniform(0, 2)
        while d < 84:
            close = 1 - 0.27 * ((d - 40) / 38) ** 2 * (d > 40)
            h = AXIS + 1.46 * (j + 0.5) * close + 0.45 * np.sin(d * 0.21 + j * 0.35)
            fine = d > np.interp(h, [-20, -8, 6, 18, 30], [40, 60, 68, 66, 56]) or h > float(top(d)) + 5 or h < float(bot(d)) - 4
            if np.min(np.hypot(front[:, 0] - d, front[:, 1] - h)) > 1.45:
                dots.append((d, h, 2 if fine else 0 if float(top(d)) + 1.5 > h > 17 + 0.10 * (50 - d) and d < 58 else 1))
            d += (1.60 if fine else 1.80) + chance.uniform(-0.22, 0.22)
    return dots


DOTS = scatter()


def stamp(colour, xs, ys, kind, tint, strength):
    """Puts one dot on the texels: two by two with softer lower corners, two in a row, or a single one."""
    shapes = {0: [(0, 0, 1.0), (1, 0, 0.86), (0, 1, 0.72), (1, 1, 0.55)], 1: [(0, 0, 1.0), (1, 0, 0.80)], 2: [(0, 0, 0.95)]}
    for dx, dy, share in shapes[kind]:
        x, y = xs + dx, ys + dy
        if 0 <= x < WIDTH and 0 <= y < HEIGHT:
            colour[y, x] = mix(colour[y, x], tint, share * strength)


def paint_dots(colour, place, allowed):
    """Lays the dots on one part. `place` turns percent of the length into texels, `allowed` says how strong a dot is at a texel."""
    for n, (d, h, kind) in enumerate(DOTS):
        x, y = (int(np.floor(v)) for v in place(d, h))
        if 0 <= x < WIDTH and 0 <= y < HEIGHT and allowed[y, x] > 0.08:
            tint = mix(np.array(DOT, float), DOT_COOL, float(step(0, -14, h)))
            stamp(colour, x, y, kind, tint, allowed[y, x] * (0.84 + 0.16 * float(paintkit.cell_random(n, 5, 3))))
    return colour


def tail_colours(d, h):
    """Colour and rays of the tail fin, the same on the skin of the stalk and on the fin, so that no edge shows
    where the flesh ends. The rays fan out from the stalk, and the membranes between them are dark."""
    fan = (h - AXIS) / np.interp(d, *TAIL_OUTER)
    colour = mix(np.broadcast_to(np.array(YELLOW, float), (*np.shape(d), 3)), LEMON, 0.55 * smooth(0.95, 0.1, np.abs(fan)) * step(92, 80, d))
    colour = mix(colour, (222, 172, 16), 0.75 * step(85.5, 83.0, d))
    line = np.abs((fan * 6.5 + 0.5) % 1 - 0.5)                # distance to the next membrane, as a share of the gap
    colour = mix(colour, UMBER, 0.62 * step(0.24, 0.10, line) * step(82.5, 86, d) * step(99, 94, d))
    twig = np.abs((fan * 13 + 0.5) % 1 - 0.5)
    colour = mix(colour, UMBER, 0.26 * step(0.24, 0.12, twig) * step(89, 92, d))
    return mix(colour, UMBER, 0.40 * step(0.80, 1.0, np.abs(fan)) * step(81, 86, d))


def paint_ground(attrs):
    """Everything on the skin but the dots, and how strongly the dots show."""
    ring, t = attrs[..., 4], attrs[..., 5]
    d, h = place_of(attrs)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(t, *BACK)
    cloud = noise(d * 0.09 + 3, h * 0.10, 31) - 0.5
    colour = colour * (1 + 0.22 * cloud[..., None])
    # Form: a sheen along the shoulder, where the flank turns to the back, and shadow along the roots of the fins.
    crest = np.interp(d, [10, 20, 40, 55, 70], [15, 19.5, 20.5, 17, 10.5])
    colour = mix(colour, SHEEN, 0.55 * smooth(6.0, 0.8, np.abs(h - crest)) * step(14, 24, d) * step(72, 56, d))
    colour = mix(colour, WARM, 0.40 * smooth(1.0, 0.2, np.hypot((d - 29) / 16, (h - 5) / 9)))
    ridge, keel = top(d) - h, h - bot(d)
    colour = mix(colour, SHADE, 0.42 * smooth(3.4, 0.4, ridge) * step(18, 24, d) * step(80, 76, d))
    colour = mix(colour, SHADE, 0.45 * smooth(3.2, 0.3, keel) * step(38, 44, d) * step(80, 76, d))
    # The tiny scales give a fine rough skin: short upright strokes, in rows.
    row = ys // 2
    scale = paintkit.cell_random((xs + (row % 2) * 2) // 3, row, 12)
    colour = colour * (1 + (0.13 * (scale - 0.5) * step(15, 24, d))[..., None])

    colour, dimmed = paint_head(colour, d, h, ring)
    pit = np.hypot((d - 23.0) / 2.0, (h + 1.6) / 3.2)
    colour = mix(colour, WARM, 0.75 * step(1.2, 0.5, pit))

    # The stalk is black, and so is the sheath of the spine that gives surgeonfish their name.
    black = smooth(1.15, 0.55, np.hypot((d - 74.5) / 8.5, (h - AXIS) / 6.0))
    colour = mix(colour, SHADE, 0.85 * black)
    off = np.abs(h - SPINE["h"])
    along = (d - SPINE["d"]) / (SPINE["end"] - SPINE["d"])
    groove = (along > -0.10) & (along < 1.06) & (off < 1.9 * np.sqrt(np.clip(along * 1.5 + 0.15, 0, 1)))
    blade = (along > 0) & (along < 1) & (off < 1.1 * np.sqrt(np.clip(along * 1.6, 0, 1)))
    colour = np.where(groove[..., None], (13, 13, 18), colour)
    colour = np.where(blade[..., None], (46, 48, 58), colour)

    yellow = d > 77.2 + 0.055 * (h - AXIS) ** 2
    colour = np.where(yellow[..., None], tail_colours(d, h), colour)

    return colour, dimmed * (1 - 0.95 * step(0.30, 0.75, black)) * ~yellow * (ring > 0.35)


def paint_skin(mask, attrs, corner):
    d, h = place_of(attrs)
    colour, allowed = paint_ground(attrs)
    seam = np.abs(attrs[..., 4] - GILL_RING - 0.05) < 0.16          # a dot cut off by the end of the forehead would be a line
    allowed = np.where(mask & ~(seam & (attrs[..., 3] < 2)), allowed, 0.0)
    place = lambda a, b: (corner[0] + z(a) * DENSITY, corner[1] - up(b) * DENSITY)
    colour = paint_dots(colour, place, allowed)
    return tail_dots(colour, place, mask & (d > 77.6 + 0.055 * (h - AXIS) ** 2))


def paint_brow(mask, attrs):
    """The forehead: the same skin, with dots in rows across it."""
    colour, allowed = paint_ground(attrs)
    allowed = np.where(mask, allowed, 0.0)
    left, upper = LAYOUT["brow"]
    for i in range(17):
        for j in range(4):
            x, y = left + 2 + int(round(5.6 * i)) + 3 * (j % 2), upper + (0, 5, 10, 15)[j]
            if j == 0:          # on the ridge itself, where the other side continues the dot
                shapes = [(0, 0, 0.9), (1, 0, 0.8)]
            else:
                shapes = [(0, 0, 1.0), (1, 0, 0.86), (0, 1, 0.72), (1, 1, 0.55)]
            if all(allowed[y + b, x + a] > 0.5 for a, b, _ in shapes):
                for a, b, share in shapes:
                    colour[y + b, x + a] = mix(colour[y + b, x + a], DOT, 0.92 * share)
    return colour


def tail_dots(colour, place, allowed):
    """Pale dots on the yellow flesh at the root of the tail, which run out in lines along the rays."""
    for i in range(12):
        d = 78.0 + 1.55 * i
        half = float(np.interp(d, *TAIL_OUTER))
        count = 6 if i < 6 else 7
        for j in range(-count, count + 1):
            fan = (j + 0.5 * (i % 2)) / 6.5 if i < 4 else (j + 0.5) / 6.5
            if abs(fan) > 0.92 or (i > 5 and paintkit.cell_random(i, j, 9) < 0.2 * (i - 5)):
                continue
            x, y = (int(np.floor(v)) for v in place(d, AXIS + fan * half))
            if 0 <= x < WIDTH and 0 <= y < HEIGHT and allowed[y, x]:
                colour[y, x] = mix(colour[y, x], DOT_TAIL, 0.85 if i < 5 else 0.6)
    return colour


def paint_head(colour, d, h, ring):
    """Cheek, gill cover, lips and nostrils; also how strongly the dots show there."""
    line = curve(GILL_EDGE)
    edge, along = paintkit.polyline_distance(d, h, [tuple(p) for p in line])
    order = np.argsort(line[:, 1])
    inside = (d < np.interp(h, line[order, 1], line[order, 0])) & (h > -6.6)
    shown = step(0.0, 0.14, along) * step(1.0, 0.86, along)
    colour = mix(colour, WARM, 0.42 * smooth(8.0, 1.0, np.hypot(d - 13.0, (h - 3.0) * 0.8)))         # the cheek bulges and is browner
    colour = mix(colour, SHADE, 0.32 * smooth(3.0, 0.3, np.abs(h - 0.55 * top(d) - 0.5)) * step(2.5, 4.5, d) * step(10.5, 7.5, d))     # hollow side of the snout
    fold, part = paintkit.polyline_distance(d, h, [tuple(p) for p in curve(FOLD)])
    colour = mix(colour, SHADE, 0.50 * step(0.95, 0.25, fold) * step(0.0, 0.2, part) * step(1.0, 0.8, part))
    colour = mix(colour, SHEEN, 0.60 * shown * inside * step(1.55, 0.85, edge))
    crease = shown * ~inside * step(1.55, 0.45, edge)
    colour = mix(colour, (12, 12, 16), 0.85 * crease)
    colour = mix(colour, (12, 12, 16), 0.85 * (np.hypot(d - 10.3, h - 9.6) < 0.42))                   # nostril
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) * PERCENT / EYE["radius"]
    colour = mix(colour, SHADE, 0.65 * step(1.70, 1.30, socket))

    cleft = mouth(d)
    lip = (ring < 1) & (h < cleft + np.interp(d, [0, 1.6, 2.9], [2.2, 1.5, 0.5]))
    colour = mix(colour, (112, 116, 128), 0.85 * lip)
    colour = mix(colour, (12, 12, 16), 0.85 * (ring < 1.02) * (h < cleft + 0.38) * (h > cleft - 0.5))
    return colour, (1 - 0.85 * crease) * step(1.36, 1.60, socket) * ~lip


def paint_jaw(attrs):
    k = attrs[..., 3]
    colour = ramp(k, [1.0, 1.7, 3.0], [(100, 104, 116), (74, 76, 88), (52, 53, 64)])
    colour = mix(colour, SHADE, 0.5 * step(0.35, 0.1, np.abs(k - 1.75)))
    return mix(colour, (12, 12, 16), 0.6 * (k < 1.15))


def paint_eye(attrs):
    """A large black pupil in a thin golden ring; the rest of the iris and the socket are nearly black."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = np.broadcast_to(np.array((40, 36, 40), float), (*radius.shape, 3))
    gold = ramp(b, [-0.8, 0.0, 0.8], [(250, 196, 70), (236, 164, 40), (196, 122, 28)])
    colour = np.where((radius < 0.80)[..., None], gold, colour)
    colour = np.where((radius < 0.53)[..., None], (9, 9, 15), colour)
    rim = ramp(b, [-1.3, -0.4, 0.5, 1.3], [(62, 58, 62), (50, 46, 50), (36, 34, 40), (28, 27, 34)])
    colour = np.where((radius > 1.02)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.11)[..., None], (236, 240, 250), colour)


def paint_sail(m, spines, seed):
    """Dorsal and anal fin: a dark membrane with slightly lighter rays and a black margin."""
    colour = ramp(m.along, [0.0, 0.25, 0.8, 1.0], [(46, 43, 49), (48, 46, 54), FIN, (32, 33, 43)])
    colour = colour * (1 + 0.20 * (noise(m.position * 9, m.along * 3, seed) - 0.5)[..., None])
    strength = np.where(m.cell < spines - 1, 0.90, 0.62)
    colour = mix(colour, FIN_RAY, strength * step(0.0095, 0.0045, m.ray))
    limit = 1 - np.where(m.cell < spines - 1, 0.06, 0.015) * np.sin(np.pi * np.clip(m.across, 0, 1))
    return mix(colour, FIN_EDGE, 0.85 * step(0.945, 0.965, m.along)), limit


def sail_dots(colour, m, mask, name, sheet):
    """The rows of the flank run on into the fin and grow faint before its margin."""
    x, y = on_grid(name, sheet)
    place = lambda a, b: (x + (z(a) - sheet.low[0]) * DENSITY, y + (sheet.high[1] - up(b)) * DENSITY)
    return paint_dots(colour, place, np.where(mask, step(0.93, 0.58, m.along), 0.0))


def paint_dorsal(m, first, last):
    colour, limit = paint_sail(m, SPINES, 7)
    return colour, (m.cell >= first) & (m.cell <= last) & (m.along <= limit)


def paint_anal(m):
    colour, limit = paint_sail(m, 3, 11)
    return colour, m.inside & (m.along <= limit)


def paint_pectoral(m):
    """Dark at the root, with olive-yellow rays that grow paler outwards."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(50, 42, 38), (48, 46, 42), (66, 64, 52)])
    colour = mix(colour, (150, 132, 62), np.interp(m.along, [0.1, 0.4, 1], [0.2, 0.55, 0.68]) * step(0.0095, 0.0045, m.ray) * step(0.010, 0.020, m.gap))
    colour = np.where(((m.cell == 0) & (m.across < 0.6))[..., None], (44, 42, 46), colour)          # the strong first ray
    return colour, m.inside & (m.along <= 1 - 0.06 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(46, 42, 46), FIN, (28, 29, 38)])
    colour = mix(colour, (70, 72, 84), 0.65 * step(0.0095, 0.0045, m.ray))
    return colour, m.inside & (m.along <= 1 - 0.06 * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_caudal(attrs, sheet):
    d = (attrs[..., 0] + LENGTH / 2) / PERCENT
    h = (attrs[..., 1] - MOUTH_HEIGHT) / PERCENT
    height = np.abs(h - AXIS)
    behind = np.interp(height, *TAIL_INNER) - d
    colour = mix(tail_colours(d, h), MARGIN, 0.80 * step(0.75, 0.45, behind))
    shape = (height < np.interp(d, *TAIL_OUTER)) & (behind > 0)
    x, y = on_grid("caudal", sheet)
    return tail_dots(colour, lambda a, b: (x + (z(a) - sheet.low[0]) * DENSITY, y + (sheet.high[1] - up(b)) * DENSITY), shape), shape


def paint(model, sheets):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "brow", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_brow(mask, attrs)[mask], True
    mask, attrs = paintkit.bake([*faces, *model.under.faces], "skin", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = paint_skin(mask, attrs, skin_corner())[mask], True
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask], alpha[mask] = painter(attrs)[mask], True
    x, y = LAYOUT["mouth"]
    colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = (116, 74, 70), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    whole = dorsal_rays()
    painters = {"dorsal_1": lambda m: paint_dorsal(m, 0, SHARED + 1), "dorsal_2": lambda m: paint_dorsal(m, SHARED, len(whole)), "anal": paint_anal,
                "pelvic": paint_pelvic, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fan = paintkit.FinMap(attrs[..., 0], attrs[..., 1], whole if name.startswith("dorsal") else sheets[name].rays)
        fin_colour, fin_alpha = painter(fan)
        if name in ("dorsal_1", "dorsal_2", "anal"):
            fin_colour = sail_dots(fin_colour, fan, mask & fin_alpha, name, sheets[name])
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    mask, attrs = paintkit.bake(faces, "caudal", WIDTH, HEIGHT)
    fin_colour, fin_alpha = paint_caudal(attrs, sheets["caudal"])
    colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, front, rear):
    """Lays the dorsal fin down by letting it sink into the back: by `front` at the first spines, by
    `rear` at the joint, where both parts have to stay level with each other."""
    reach = (JOINTS[0] - 17) * PERCENT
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
    idle.track("root", "position", lambda phase: (0, 0.024 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.5 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Patrolling: surgeonfish row with their pectoral fins, which beat like wings; the tail follows with a
    # moderate wave of the same beat.
    swim = animkit.Clip(1.0, 32)
    animkit.yaw_wave(swim, [("body", -0.9, 0), ("rear", 2.2, 50), ("tail", 5.0, 105), ("caudal_fin", 8.0, 165)], cycles=2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (-18 + 14 * animkit.sine(phase, 2, s * 30 + 90)), s * (4 + 34 * animkit.sine(phase, 2, s * 30))))
        swim.hold(f"pelvic_{side}", "rotation", (8, 0, sign * 5))
    swim.track("root", "position", lambda phase: (0, 0.012 * animkit.sine(phase, 2, 100), 0))
    fold_dorsal(swim, 0.03, 0.07)
    clips["swim"] = swim

    # Fleeing: now the tail does the work. Dorsal and anal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.0, 0), ("rear", 8.0, 50), ("tail", 15.0, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 20, 0)).hold(f"pectoral_{side}", "position", (-sign * 0.017, 0, 0))
        dart.hold(f"pelvic_{side}", "rotation", (11, sign * 5, sign * 7))
    fold_dorsal(dart, 0.09, 0.20)
    dart.hold("anal_fin", "position", (0, 0.10, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while.
    flop = animkit.Clip(1.2, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.18 - up(6.0) + 0.17 * max(0.0, -curl(phase)), 0))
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
