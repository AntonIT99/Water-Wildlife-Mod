"""Hogfish (Lachnolaimus maximus): model, two textures and animations.

    python tools/species/hogfish.py            writes the four asset files
    python tools/species/hogfish.py --layout   writes textures that show the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the lips to the corners of the
tail fin. Everything below is given in hundredths of that length, as measured from photographs of living fish seen from
the side: `d` behind the tip of the snout, `y` above the lowest point of the belly, `x` from the middle. Only the
finished model is brought to size, by `place`. D XIV,11; A III,10.

The body is very high and flat, the forehead runs down straight to a long pointed snout. The first three spines of the
dorsal fin are streamers: below, they are rays of the fin like all others, above the membrane each is a ribbon of its own.
Females and young adults are pearly with red-brown mottling and a black spot at the end of the dorsal fin; the
old male wears a dark mask and back. Both share one shape and one layout.
"""
import argparse

import numpy as np
from PIL import Image, ImageDraw

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "hogfish"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
UNIT = 0.056        # units in one hundredth of the length
GROUND = 0.30       # height of the belly in units: the tips of the pelvic fins reach down to about 0
DENSITY = 4.2       # texels per hundredth: a texel is about 0.8 mm of fish
EYE_DENSITY = 6.5
AXIS = 19.8         # height of the middle of the tail stalk


def place(point):
    """From hundredths of the length to the units of the model."""
    x, y, d = point
    return x * UNIT, GROUND + y * UNIT, (d - 50) * UNIT


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 11.3, 9.2, 1.4),
    (3.6, 14.6, 7.9, 2.6),
    (6.0, 17.0, 7.0, 3.3),
    (9.5, 20.6, 5.7, 4.2),
    (15.5, 26.9, 3.7, 5.5),
    (21.0, 32.2, 2.0, 6.4),
    (25.0, 35.0, 1.0, 6.8),
    (30.0, 36.6, 0.3, 7.0),
    (36.0, 37.2, 0.0, 7.0),
    (44.0, 37.4, 0.0, 6.6),
    (50.0, 37.1, 0.2, 6.0),
    (57.0, 35.2, 1.7, 4.9),
    (63.5, 31.6, 5.4, 3.8),
    (70.0, 27.4, 10.8, 2.7),
    (75.0, 26.1, 13.2, 2.1),
    (80.0, 27.0, 12.7, 1.6),
    (84.0, 28.8, 11.0, 1.1),
])

MOUTH_CORNER = 9.5
JOINTS = (50.0, 70.0, 80.0)       # body | rear | tail | caudal fin
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the half
# width and of the depth below the back. High and flat, with a narrow back; seven facets a side.
BODY_SHAPE = [(0.32, 0.028), (0.68, 0.130), (0.94, 0.320), (1.00, 0.550), (0.89, 0.780), (0.52, 0.945)]
TAIL_SHAPE = [(0.40, 0.040), (0.76, 0.160), (0.97, 0.340), (1.00, 0.530), (0.86, 0.760), (0.50, 0.930)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = np.array([0.0, 0.0, 0.10, 0.50, 0.72, 0.66, 0.30, 0.0])  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: it slants down from the tip of the snout."""
    return 10.2 - d * 2.5 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the edge of
    the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin(d, w, low):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    m = mouth(d)
    return [(w, m, d), (0.90 * w, low + 0.45 * (m - low), d), (0.55 * w, low + 0.10 * (m - low), d), (0, low, d)]


def bow(ring, w, depth):
    """Draws the sides of a ring back, so that the front of the mouth is round when seen from above."""
    ring = np.asarray(ring, float)
    ring[:, 2] += depth * (ring[:, 0] / w) ** 2
    return ring


def snout(d, depth, shape):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m = half_width(d), mouth(d)
    rise = top(d) - m
    return bow([(0, top(d), d), *((fx * w, m + fy * rise, d) for fx, fy in shape), (w, m, d),
                (0.66 * w, m - 0.04, d), (0.33 * w, m - 0.05, d), (0, m - 0.05, d)], w, depth)


GILL_SWEEP = [21.0, 21.2, 22.4, 24.6, 25.4, 23.6, 20.4, 18.0]  # the rear edge of the gill cover


def rings():
    corner = section([8.4, 8.4, 8.4, 8.5, *[MOUTH_CORNER] * 4], [(0.36, 0.035), (0.70, 0.115), (0.92, 0.215), (1.0, 0.0), (0.6, 0.0), (0.3, 0.0)])
    corner[4:] = chin(MOUTH_CORNER, half_width(MOUTH_CORNER), bot(MOUTH_CORNER))
    gill = section(GILL_SWEEP, [(0.33, 0.028), (0.70, 0.130), (0.95, 0.320), (1.0, 0.560), (0.90, 0.780), (0.52, 0.945)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.where(STEP > 0, -0.12, 0)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 1.16
    fan[:, 2] += (2.4, 2.7, 3.1, 3.4, 3.5, 3.2, 2.8, 2.4)
    return [
        snout(0.0, 0.9, [(0.46, 0.90), (0.82, 0.62), (1.0, 0.28)]),
        snout(3.6, 0.7, [(0.38, 0.95), (0.73, 0.79), (0.96, 0.52)]),
        corner,
        # the eye sits on the flat between this ring and the one before
        section([15.0, 15.0, 15.2, 15.7, 16.0, 15.6, 14.4, 13.4], [(0.34, 0.030), (0.69, 0.115), (0.93, 0.245), (1.0, 0.550), (0.90, 0.780), (0.52, 0.945)]),
        gill,
        shoulder,
        section([28.0, 28.0, 28.6, 30.4, 31.0, 30.4, 29.0, 28.0], BODY_SHAPE),
        section([37.0, 37.0, 37.4, 38.6, 39.0, 38.6, 38.0, 37.0], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(57.0, BODY_SHAPE),
        section(63.5, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(75.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 4, 8, 11, 13
EYE_QUAD = 2    # the segment that carries the eye
EYE = dict(d=11.9, y=17.3, radius=1.85)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_2": (358, 2), "caudal": (426, 99), "pectoral": (354, 114), "pelvic": (356, 178), "anal": (214, 186),
          "dorsal_1": (46, 209), "jaw": (2, 182), "eye": (2, 212), "mouth": (180, 208), "gills": (190, 208), "crease": (200, 208), "teeth": (180, 218), "wall": (190, 218),
          "streamer_0": (46, 182), "streamer_1": (46, 191), "streamer_2": (46, 200)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the teeth

DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 25.3, 69.5, 52.5, 69.3
DORSAL_SPLIT = 10               # this spine ends the front part of the fin and begins the rear part
# The three streamers above the membrane, each from the tip of its ray in the fin to its own tip.
STREAMERS = [[(26.2, 41.0), (28.4, 48.0), (32.2, 54.8), (37.6, 61.0), (44.6, 66.4)],
             [(30.0, 42.0), (33.6, 48.6), (38.4, 55.2), (44.4, 61.6), (51.4, 67.6)],
             [(33.3, 42.0), (37.8, 47.6), (43.4, 53.2), (49.6, 58.6), (56.6, 63.6)]]
STREAMER_WIDTH = [1.45, 1.15, 0.95, 0.75, 0.42]
SOFT_TIPS = [(56.6, 42.0), (59.6, 42.3), (63.0, 43.2), (66.0, 44.3), (69.5, 45.6), (73.0, 47.0), (77.0, 49.0), (82.0, 52.2),
             (77.0, 46.4), (75.4, 42.8), (74.5, 39.2), (73.7, 35.7), (72.9, 32.2), (71.7, 29.0)]
ANAL_TIPS = [(55.6, -1.3), (58.0, -1.8), (61.0, -2.2), (64.5, -2.4), (68.5, -2.5), (73.0, -2.6), (77.5, -2.9), (83.0, -3.3),
             (78.4, 0.2), (77.2, 2.8), (76.3, 5.2), (75.2, 7.5), (73.8, 9.8)]


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, [52.5, 55.0, 57.4], np.linspace(58.7, DORSAL_END, 11)])
    lengths = np.interp(np.arange(3, DORSAL_SPLIT + 1), [3, 5, 10], [6.8, 6.3, 6.3])
    lean = np.radians(np.interp(np.arange(3, DORSAL_SPLIT + 1), [3, 10], [36, 38]))
    tips = [line[0] for line in STREAMERS]
    tips += [(d + n * np.sin(a), top(d) + n * np.cos(a)) for d, n, a in zip(bases[3:], lengths, lean)]
    return [((d, float(top(d))), tip) for d, tip in zip(bases, tips + SOFT_TIPS)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    anal = [((d, float(bot(d))), tip) for d, tip in zip(np.linspace(ANAL_START, ANAL_END, len(ANAL_TIPS)), ANAL_TIPS)]

    # Tail fin: hollow behind, with drawn-out corners.
    spread = np.linspace(-1, 1, 15)
    at = [0, 0.43, 0.572, 0.715, 0.858, 1.0]
    tips = np.interp(np.abs(spread), at, [89.4, 89.8, 90.5, 91.9, 94.6, 100.0])
    heights = np.sign(spread) * np.interp(np.abs(spread), at, [0, 6.2, 8.6, 11.3, 14.4, 18.0])
    caudal = [((82.0, AXIS + 7.9 * t), (tip, AXIS + height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.2, 0.6, 0.85, 1], [7.0, 8.8, 11.2, 13.4, 14.5, 14.5, 13.6])
        angle = np.radians(-6 + 27 * t)
        base = np.array([0.3 * t, 2.1 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(13.6, 2.0), (13.8, 0.4), (12.6, -1.2), (10.8, -2.6), (8.8, -3.6), (6.6, -4.2)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.5, -1.5, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 1, 2, 3, 6, 10], pad=0.4, embed=1.0),
        # it begins one ray early, under the front part: folded, the two parts sink by different shares and would gape
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT - 1:], [0, 4, 7, 8, 9, 12, 15], pad=0.4, embed=1.0),
        "anal": Fin(anal, [0, 3, 6, 7, 8, 12], pad=0.4, embed=1.0),
        "caudal": Fin(caudal, [0, 1, 2, 4, 7, 10, 12, 13, 14], pad=0.4, embed=1.2),
        "pectoral": Fin(pectoral, [0, 2, 5, 8, 12], pad=0.4, embed=1.3),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], pad=0.4, embed=1.2),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([6.0, 8.8, 28.6])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, 0.02, 0.90], [-0.06, 1, 0.0])
PELVIC_ORIGIN = np.array([1.7, 0.95, 32.0])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.17, -0.40, 0.90], [0.62, 0.72, 0.2])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 35.3, 38.0)
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.7, DORSAL_END)
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.7, ANAL_END)
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def fold_at(face, corner):
    """Turns the order of a quad's corners so that it is split into triangles through the given one."""
    first = min(range(4), key=lambda i: np.linalg.norm(np.subtract(face.points[i], corner)))
    face.points, face.uvs = face.points[first:] + face.points[:first], face.uvs[first:] + face.uvs[:first]


def patch(name):
    x, y = LAYOUT[name]
    return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]


def streamer(mesh, number, kept):
    """A ribbon along the given points of a streamer, tapering to its tip."""
    line = np.asarray(STREAMERS[number], float)
    line[0] -= 0.5 * unit(line[1] - line[0])    # starts a little inside the fin
    way = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    across = np.gradient(line, axis=0)
    across = np.stack([-across[:, 1], across[:, 0]], axis=1) / np.hypot(*across.T)[:, None]
    x, y = LAYOUT[f"streamer_{number}"]
    for a, b in zip(kept, kept[1:]):
        corners = [(a, -0.5), (b, -0.5), (b, 0.5), (a, 0.5)]
        spots = [line[i] + s * STREAMER_WIDTH[i] * across[i] for i, s in corners]
        mesh.add([(0, q, p) for p, q in spots], [(x + 0.5 + way[i] * DENSITY, y + 3.5 + s * STREAMER_WIDTH[i] * DENSITY) for i, s in corners],
                 outward=(-1, 0, 0), island=f"streamer_{number}", attrs=[(way[i] / way[-1], s) for i, s in corners])


def build():
    """The model, its fins and the faces the textures are painted from."""
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, 18.0, 50))
    body = model.bone("body", "root", (0, 18.0, 35))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 7.6, 10.0))
    model.bone("dorsal_fin_1", "body", DORSAL_1_PIVOT)
    model.bone("dorsal_fin_2", "rear", DORSAL_2_PIVOT)
    model.bone("anal_fin", "rear", ANAL_PIVOT)
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    SKIN_CORNER[:] = corner

    def axis(i, points):
        """The middle of the body at this ring; one height for all could turn faces of a low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:            # palate and back of the mouth
            # the back wall runs a little inside the lower jaw, and folds inwards, so that it never shows through it
            points = [p if ring < CORNER_RING or j == WIDEST else p * (0.86, 1, 1) + (0, 0.5, 0) for p, (*_, j, ring, _) in zip(points, attrs)]
            wall = mesh.add(points, patch("mouth"), inside=(0, 13.0, 2.0), island="mouth")
            if wall and len(wall.points) == 4:
                fold_at(wall, points[1])
        elif i == GILL_RING:    # the step under the edge of the gill cover, in its own shadow; on the nape there is none
            name = "gills" if 3 <= k <= 4 else "crease"
            mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(i, points), island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    lips = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in range(POINTS)]   # the palate has no skin to show
    for side in (1, -1):
        for a, b, c in ((1, 2, 3), (3, 4, 7)):
            corners = [0, a, b, c]
            body.add([tip[j] * (side, 1, 1) for j in corners], [lips[j] for j in corners], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 3.2), (FIRST_TAIL, tail, 2.2), (FIRST_CAUDAL, caudal, 1.4)):
        chosen = [0, 2, 3, 4, 5, 7]     # fewer corners will do
        ring, flat = loft.rings[index][chosen], loft.flat[index][chosen] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.80, 0.92, 1) + centre - (0, 0, depth)
        for k in range(len(ring) - 1):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] + (3, 0), flat[k], flat[k + 1], flat[k + 1] + (3, 0)], inside=centre, island="skin", mirrored=True)

    # The skin over the tail fin ends ragged: a wall behind it keeps one from looking into the fish.
    ring = loft.rings[FIRST_CAUDAL]
    for a, b in ((0, 2), (2, 3), (3, 4), (4, 5), (5, 7)):
        corners = [(a, 1), (b, 1), (b, -1), (a, -1)]
        caudal.add([ring[j] * (side, 1, 1) + (0, 0, 0.25) for j, side in corners], patch("wall"), outward=(0, 0, 1), island="wall")

    # Lower jaw: a rounded wedge of its own, so that the mouth can open. It stands back a little under the upper lip.
    def jaw_ring(d, w, low, depth, tongue=0.3):
        lip, *below = chin(d, w, low)
        return bow([(0, lip[1] - tongue, d), (lip[0], lip[1] - 0.04, d), *below[0:]], w, depth)
    lower = Loft([jaw_ring(0.4, 1.35, 8.7, 0.9, tongue=0.04), jaw_ring(3.8, 2.56, 7.3, 0.7),
                  jaw_ring(MOUTH_CORNER + 0.2, half_width(MOUTH_CORNER) * 1.02, bot(MOUTH_CORNER) - 0.1, 0.0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    jaw_corner = np.array(LAYOUT["jaw"]) - lower.bounds()[0]
    for i, k, side, points, flat, attrs in lower.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + jaw_corner for uv in flat], inside=(0, float(np.mean([p[1] for p in points])) + 0.8, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        jaw.add([lower.rings[0][j] * (side, 1, 1) for j in (0, 1, 2, 3)], [lower.flat[0][max(j, 1)] + jaw_corner + (1, 0) for j in (0, 1, 2, 3)],
                outward=(0, 0, -1), island="jaw", mirrored=True)
        jaw.add([lower.rings[0][j] * (side, 1, 1) for j in (0, 3, 4)], [lower.flat[0][max(j, 1)] + jaw_corner + (1, 0) for j in (0, 3, 4)],
                outward=(0, 0, -1), island="jaw", mirrored=True)

    # The front teeth stand forward out of the closed mouth: a pair above, a pair below. Each is a thin triangle, turned
    # half to the side, so that it is seen from the front and from the flank.
    for mesh, x, y, d, size, way in ((body, 0.55, 10.35, 0.15, 1.10, (0.10, -0.80, -0.55)), (jaw, 0.85, 9.6, 0.65, 0.95, (0.10, 0.72, -0.68))):
        for side in (1, -1):
            root, across = np.array([x, y, d]), unit([0.62, 0.0, 0.78])
            points = [root - across * size * 0.30, root + across * size * 0.30, root + unit(way) * size]
            mesh.add([p * (side, 1, 1) for p in points], patch("teeth")[:3], outward=(side, 0, -0.8), island="teeth")

    # Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks.
    cheek = [loft.rings[a][b] for a, b in ((EYE_QUAD, 3), (EYE_QUAD + 1, 3), (EYE_QUAD + 1, 4), (EYE_QUAD, 4))]
    centre, normal, _, _ = frame_of(cheek)
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], EYE["d"]])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.35) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.64, a, 0.52) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, EYE["y"], EYE["d"]), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    # Swung out to row, a pectoral fin shows its inner side from above, so that is the side the game shades it by.
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name,
                               outward=(1 if name == "pelvic" else -1, 0.2, 0), mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=[eye_point(EYE["radius"], a, 0.30)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.018)
    # The streamers: finer from near than from afar.
    front = model.far["dorsal_fin_1"] = Mesh()
    front.faces += model.mesh("dorsal_fin_1").faces
    for number in range(len(STREAMERS)):
        streamer(front, number, (0, 2, 4))
        streamer(model.mesh("dorsal_fin_1"), number, range(5))

    # Everything is in place: from hundredths of the length to units.
    meshes = [bone.mesh for bone in model.bones.values()] + [*model.far.values()]
    for face in {id(face): face for mesh in meshes for face in mesh.faces}.values():
        face.points = [place(point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = place(bone.pivot)
    return model, parts, model.faces()


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and more saturated
# than they are to appear. `t` is the way round the half girth: 0 in the middle of the back, 1 on the belly.

SCALE_COLUMN, SCALE_ROW, SCALE_RADIUS = 5.6, 4.2, 5.3   # texels
PREOPERCLE = [(17.2, 17.6), (18.6, 14.0), (18.8, 10.4), (17.4, 7.0), (14.4, 5.2)]  # its edge, downwards
FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.84, 0.87, 0.93, 1.04, 1.04, 1.01, 0.97, 0.98, 0.98])
CAUDAL_BASE = {"female": (240, 212, 200), "male": (92, 50, 48)}
BROWN, MAROON = (170, 82, 58), (84, 42, 42)
SPOT = (67.2, 28.9)             # the black spot at the end of the dorsal fin, half on the back and half on the fin
# Lower edge of the male's mask: from the mouth past the eye and up the nape, then along the back below the dorsal fin.
MASK_EDGE = [(6.0, 8.0), (8.4, 10.4), (10.6, 14.0), (12.8, 15.6), (15.0, 18.6), (18.4, 22.4), (22.6, 26.0), (25.0, 31.6), (28.0, 34.2), (36.0, 34.6), (46.0, 33.6), (54.0, 31.6), (62.0, 28.4), (68.0, 25.8), (74.0, 25.0), (80.0, 26.2), (84.0, 28.0)]


def scales(d, y, xs, ys):
    """The scales. Each lies over the one behind it, so its free edge is an arc open to the front. Returns how near a
    texel is to that edge (0..1), a random number per scale, and the middle of what shows of the scale."""
    squeeze = np.interp(d, [50.0, 74.0], [1.0, 0.80])
    v = (ys + 0.5 - (SKIN_CORNER[1] - AXIS * DENSITY)) / (SCALE_ROW * squeeze)
    u = (xs + 0.5) / SCALE_COLUMN
    front, away, chance, line = np.full(u.shape, np.inf), np.ones(u.shape), np.zeros(u.shape), np.array(v)
    for i in range(-1, 3):
        row = np.floor(v) + i
        for j in range(-1, 3):
            column = np.floor(u) + j
            middle = column + 0.5 * (row % 2)
            distance = np.hypot((u - middle) * SCALE_COLUMN, (v - row) * SCALE_ROW) / SCALE_RADIUS
            over = (distance < 1) & (middle < front)
            front, away, line = np.where(over, middle, front), np.where(over, distance, away), np.where(over, row, line)
            chance = np.where(over, cell_random(column, row, 5), chance)
    centre = np.where(np.isfinite(front), front, u) + 0.27
    return away, chance, (centre * SCALE_COLUMN - SKIN_CORNER[0]) / DENSITY, y + (v - line) * SCALE_ROW * squeeze / DENSITY * 0.93


def mottle(d, y):
    """How dark the red-brown clouds are at a place: ragged upright bars, broken by pale gaps."""
    bars = 0.5 + 0.5 * np.sin(2 * np.pi * (d + 0.18 * y + 5.0 * (noise(d / 8, y / 8, 31) - 0.5)) / 9.5)
    cloud = 0.40 * bars + 0.38 * noise(d / 3.0, y / 4.6, 32) + 0.22 * noise(d / 1.3, y / 1.9, 33)
    return step(0.50, 0.64, cloud)


def masked(d, y, wander):
    """Where the male is dark: 1 above the edge of the mask, 0 below it."""
    edge = np.interp(d, *zip(*MASK_EDGE))
    return step(-0.25, 0.25, y - edge + wander) * (d > MASK_EDGE[0][0])


def maroon(d, y, t):
    """The colour of the mask: finely wormed with a lighter brown on the head."""
    along, across = d + 0.8 * y, y - 0.8 * d        # turned, so that the grid of the noise does not show
    worms = np.abs(0.6 * noise(along / 1.5, across / 1.0, 51) + 0.4 * noise(d / 0.9, y / 0.9, 52) - 0.5)
    colour = mix(np.broadcast_to(np.array(MAROON, float), (*d.shape, 3)), (62, 30, 34), step(0.10, 0.0, t))
    return mix(colour, (136, 84, 70), 0.55 * step(0.070, 0.025, worms) * step(27.0, 23.0, d) * step(9.0, 12.5, d))


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    away, chance, centre, height = scales(d, y, xs, ys)
    # one height for the whole scale, so that a scale is dark or not
    _, which = np.unique(np.stack([centre[mask], chance[mask]]).round(4), axis=1, return_inverse=True)
    which = which.ravel()
    height[mask] = (np.bincount(which, height[mask]) / np.bincount(which))[which]
    pale = step(1.00, 0.70, away)
    flat = step(1.0, 0.88, t)       # the scales fade out on the belly
    into = step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    if form == "female":
        edge = ramp(t, [0.0, 0.14, 0.32, 0.55, 0.75, 1.0], [(186, 142, 130), (206, 168, 158), (228, 196, 186), (234, 208, 200), (238, 214, 208), (248, 236, 232)])
        heart = ramp(t, [0.0, 0.14, 0.32, 0.55, 0.75, 1.0], [(222, 190, 176), (240, 214, 204), (255, 242, 235), (255, 248, 244), (255, 248, 246), (255, 250, 248)])
        colour = mix(edge, heart, 0.92 * pale * flat + 0.60 * (1 - flat))
        clouds = mottle(centre, height) * step(0.97, 0.76, t) * np.where(chance > 0.80, 0.25, 0.75 + 0.40 * chance)     # single scales in them stay pale
        colour = mix(colour, mix(np.broadcast_to(np.array(BROWN, float), colour.shape), (214, 126, 98), 0.8 * pale), 0.62 * clouds)
        colour = mix(colour, (150, 78, 66), 0.34 * step(0.16, 0.04, t))
        colour = mix(colour, CAUDAL_BASE[form], 0.75 * step(0.2, 0.9, into))
    else:
        edge = ramp(t, [0.0, 0.14, 0.32, 0.55, 0.75, 1.0], [(172, 166, 168), (190, 186, 188), (214, 215, 222), (224, 227, 234), (234, 231, 231), (246, 242, 240)])
        heart = ramp(t, [0.0, 0.14, 0.32, 0.55, 0.75, 1.0], [(214, 208, 208), (232, 228, 228), (250, 250, 253), (252, 254, 255), (255, 253, 251), (255, 252, 250)])
        colour = mix(edge, heart, 0.92 * pale * flat + 0.60 * (1 - flat))
        dark = masked(centre, height, 0.8 * (chance - 0.5))
        colour = mix(colour, maroon(d, y, t) * (0.90 + 0.16 * pale)[..., None], 0.95 * dark)
        # the black bar in the middle of the flank
        colour = mix(colour, (44, 32, 36), 0.92 * (np.abs(centre - 41.0) < 2.1 + 0.8 * (chance - 0.5)) * (np.abs(height - 17.6) < 1.0))
        colour = mix(colour, CAUDAL_BASE[form], 0.95 * step(0.10, 0.30, into + 0.14 * (cell_random(np.floor(y * 1.3), 0, 26) - 0.5)))
    colour *= (1 + 0.05 * (chance - 0.5))[..., None]
    colour *= (1 + 0.05 * (noise(d / 5, t * 8, 1) - 0.5))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # the lateral line follows the back
    lateral = np.interp(d, [24.0, 34.0, 48.0, 60.0, 68.0, 82.0], [25.4, 27.4, 26.8, 23.8, 21.2, 20.2])
    colour *= (1 - 0.10 * (np.abs(y - lateral) < 0.16) * (d > 25.5) * (d < 82))[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.13 * (t < 0.016) * (d > DORSAL_START) * (d < DORSAL_END + 1) - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 1))[..., None]
    if form == "female":
        colour = mix(colour, (28, 20, 24), 0.95 * (np.hypot((d - SPOT[0]) / 2.0, (y - SPOT[1]) / 2.0) + 0.35 * (cell_random(xs // 2, ys // 2, 9) - 0.5) < 1.0))
    # the root of the pectoral fin in a soft hollow
    root = np.hypot((d - PECTORAL_ORIGIN[2]) / 1.0, (y - PECTORAL_ORIGIN[1]) / 1.4)
    colour = mix(colour, {"female": (232, 176, 120), "male": (120, 66, 58)}[form], 0.60 * step(3.0, 1.4, root))
    # the end of the stalk slants back and catches more light than the fin behind it
    colour *= (1 - 0.10 * step(0.0, 0.3, into) * step(0.42, 0.12, t))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    cut = (into > 0.36 + 0.55 * cell_random(np.floor(y * 1.4), 0, 24)) & mask
    SKIN_CUT[:] = cut | paintkit.grow(cut, 4) & ~mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.20 * step(GILL_RING + 1.22, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 2.4) * (k < 6.2))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, y, d, k, ring, t, colour), colour)


def paint_head(form, y, d, k, ring, t, trunk):
    """Smooth in front; on the nape the scales of the trunk begin."""
    female = form == "female"
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    wander = noise(d / 1.6, y / 1.6, 41) - 0.5
    if female:
        head = ramp(t, [0.0, 0.14, 0.34, 0.56, 0.76, 1.0], [(176, 114, 100), (196, 136, 120), (240, 196, 182), (255, 226, 216), (255, 238, 232), (255, 244, 240)])
        # a dusky band from the dorsal fin over the eye to the snout, and soft clouds on the cheek
        bar, _ = polyline_distance(d, y, [(2.0, 12.6), (7.0, 16.0), (12.0, 18.6), (18.0, 24.2), (24.0, 32.0)])
        head = mix(head, (166, 88, 72), 0.55 * step(2.6, 0.6, bar + 1.4 * wander))
        head = mix(head, (222, 138, 112), 0.34 * step(0.50, 0.68, noise(d / 2.4, y / 1.8, 47)) * step(3.0, 6.0, d) * step(5.0, 8.0, y))
        head = mix(head, (255, 214, 150), 0.12 * step(0.56, 0.72, noise(d / 1.1, y / 1.1, 48)) * step(4.0, 8.0, d))
    else:
        head = ramp(t, [0.0, 0.14, 0.34, 0.56, 0.76, 1.0], [(190, 180, 182), (214, 206, 208), (240, 236, 238), (250, 248, 249), (252, 251, 251), (250, 249, 249)])
    head *= np.interp(t, *FORM)[..., None]

    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    edge, _ = polyline_distance(d, y, PREOPERCLE)
    ahead = d < np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    lateral = (y < 17.8) & (y > 5.0)
    head *= (1 + 0.05 * np.clip(1 - np.hypot(d - 14.6, (y - 10.6) * 1.1) / 4.4, 0, 1) - 0.09 * lateral * ahead * step(1.2, 0.15, edge))[..., None]
    head *= (1 - 0.09 * lateral * (edge < 0.17))[..., None]
    light = (255, 244, 238) if female else (255, 255, 255)
    head = mix(head, light, 0.40 * lateral * ~ahead * (edge > 0.17) * (edge < 0.55))
    # The nape is scaled like the trunk
    behind = np.interp(y, [18.0, 22.0, 27.0, 32.0], [22.0, 19.6, 18.0, 18.0])
    head = mix(head, trunk, step(behind - 1.6, behind + 1.4, d + 2.0 * wander) * step(17.0, 19.0, y + wander))
    head *= (1 - 0.13 * step(GILL_RING - 0.26, GILL_RING - 0.08, ring) * (k > 2.0) * (k < 6.4))[..., None]
    head = mix(head, light, 0.42 * (ring > GILL_RING - 0.07) * (k > 2.2) * (k < 6.2))
    if not female:
        head = mix(head, maroon(d, y, t), 0.96 * np.maximum(masked(d, y, 0.7 * wander), (d <= MASK_EDGE[0][0]) * step(1.2, 1.8, d + wander)) * (y > lip + 1.0))

    # The socket: a soft shadow round the eye.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.16 * step(1.45, 1.05, socket))[..., None]
    # The thick upper lip: a roll over the mouth, set off by a line; the cleft; a nostril before the eye.
    roll = lip + np.interp(d, [0.0, 3.0, 6.0, 8.6, 10.0], [1.5, 1.7, 1.4, 0.9, 0.3])
    upper_lip = (d < 10.0) & (y > lip) & (y < roll)
    head = mix(head, (244, 184, 172) if female else (238, 206, 204), 0.80 * upper_lip * step(0.0, 0.7, y - lip))
    head *= (1 - 0.12 * (d < 10.0) * step(0.30, 0.05, np.abs(y - roll - 0.12)))[..., None]
    head = mix(head, (112, 56, 54), 0.80 * (d < MOUTH_CORNER + 0.7) * (y > lip - 0.3) * (y < lip + 0.16))
    head = mix(head, (92, 46, 44), 0.65 * (np.hypot(d - 8.4, y - 17.0) < 0.26))
    return head


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    if form == "female":
        colour = ramp(k, [1.0, 1.5, 2.2, 4.0], [(248, 194, 184), (252, 208, 200), (255, 232, 226), (255, 240, 236)])
    else:
        colour = ramp(k, [1.0, 1.5, 2.2, 4.0], [(244, 214, 212), (248, 230, 228), (250, 247, 247), (250, 248, 248)])
    colour *= (1 - 0.08 * step(0.30, 0.14, np.abs(k - 1.7)) * step(9.4, 6.8, d))[..., None]     # the lower lip ends in a fold
    return mix(colour, (132, 66, 64), 0.50 * (k < 1.12))


def paint_eye(form, attrs):
    """A red iris with a golden ring round the pupil and one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(240, 92, 62), (220, 58, 44), (186, 42, 38)])
    rim = (152, 84, 66) if form == "female" else (108, 48, 44)
    colour = mix(colour, (255, 204, 110), 0.90 * (radius < 0.56))
    colour = np.where((radius < 0.44)[..., None], (14, 22, 28), colour)
    colour = np.where((radius > 0.90)[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.34), np.abs(b - 0.38)) < 0.16)[..., None], (244, 248, 255), colour)
    return colour, radius <= 1.03


THIN = 0.125    # half the width of a ray one texel thick


def rays_of(fin_map, colour, ray_colour, strength=0.45, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < THIN
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < THIN) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


def streamer_colour(form, way):
    """Along a streamer, from the back (below 0) to its tip (1): pale below, orange above."""
    if form == "female":
        return ramp(way, [-0.25, 0.0, 0.35, 0.7, 1.0], [(206, 138, 104), (236, 176, 112), (255, 196, 96), (255, 152, 60), (255, 108, 48)])
    return ramp(way, [-0.25, 0.0, 0.35, 0.7, 1.0], [(72, 38, 40), (110, 66, 48), (196, 140, 76), (244, 184, 96), (248, 160, 72)])


def dots(m, rows, seed, share=0.5):
    """Rows of red-brown dots along the rays of a female's fin, from ray to ray at slightly different places."""
    row = m.along * rows + 0.35 * cell_random(np.rint(m.cell + m.across), 0, seed)
    near = np.minimum(m.across, 1 - m.across) * m.gap < 0.42
    return near * (np.abs(row % 1 - 0.5) < 0.27) * (cell_random(np.rint(m.cell + m.across), np.floor(row), seed) > 1 - share)


def paint_dorsal(form, m, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number, along = first + m.cell + m.across, m.along
    soft = step(12.5, 14.5, number)
    if form == "female":
        colour = ramp(along, [0.0, 0.45, 1.0], [(222, 172, 156), (246, 224, 212), (252, 232, 220)])
        colour = mix(colour, (186, 92, 70), 0.62 * dots(m, 7.0, 21, 0.75) * soft)
        colour = mix(colour, (196, 104, 78), 0.45 * step(0.30, 0.05, along))
        colour = mix(colour, (214, 118, 74), 0.55 * step(0.80, 0.98, along) * step(17.6, 16.4, number))
        ray = (178, 98, 78)
    else:
        colour = ramp(along, [0.0, 0.30, 0.55, 1.0], [(66, 34, 38), (92, 54, 54), (186, 166, 160), (216, 204, 196)])
        colour = mix(colour, ramp(along, [0.0, 0.14, 0.30, 1.0], [(72, 44, 50), (120, 112, 124), (226, 226, 230), (240, 240, 242)]), soft)
        colour = mix(colour, MAROON, 0.70 * step(0.84, 0.96, along) * step(17.6, 16.8, number))
        ray = (122, 96, 98)
    colour = colour * (1 + 0.06 * (noise(number * 1.6, along * 5, 7) - 0.5) - 0.10 * step(0.14, 0.0, along))[..., None]
    colour = mix(colour, ray, 0.45 * (m.ray < THIN) + 0.20 * (np.abs(m.across - 0.5) * m.gap < THIN) * (along > 0.55) * soft)
    # the three streamers begin as thick spines
    thick = (m.ray < 0.62) & (number < 2.7)
    colour = np.where(thick[..., None], streamer_colour(form, 0.25 * (along - 1)), colour)
    if form == "female":        # the black spot laps over the foot of the fin
        colour = np.where((np.hypot(m.p - SPOT[0], m.q - SPOT[1]) + 0.7 * (cell_random(np.floor(m.p * 2.1), np.floor(m.q * 2.1), 9) - 0.5) < 2.0)[..., None], (30, 22, 26), colour)
    notch = np.interp(number, [0, 2, 3, 9, 12, 13.5], [0.10, 0.12, 0.42, 0.40, 0.22, 0.03])  # the membrane dips behind each spine
    dip = np.where(m.across < 0.72, m.across / 0.72, (1 - m.across) / 0.28)
    return colour, m.inside & (along <= 1 - notch * dip) | thick & (along > 0) & (along < 1.02)


def paint_anal(form, m):
    number, along = m.cell + m.across, m.along
    if form == "female":
        colour = ramp(along, [0.0, 0.40, 1.0], [(238, 198, 184), (252, 230, 220), (244, 216, 204)])
        colour = mix(colour, (186, 92, 70), 0.62 * dots(m, 6.0, 22, 0.75))
        colour = mix(colour, (150, 72, 60), 0.62 * step(0.70, 0.98, along) * step(7.8, 7.2, number))
        ray = (182, 102, 84)
    else:
        colour = ramp(along, [0.0, 0.35, 1.0], [(236, 234, 236), (232, 232, 236), (222, 222, 228)])
        colour = mix(colour, (52, 28, 32), 0.95 * step(0.60, 0.72, along + 0.10 * step(5.0, 7.0, number)) * step(7.9, 7.3, number))
        ray = (150, 142, 148)
    colour = colour * (1 + 0.06 * (noise(m.position * 24, along * 5, 11) - 0.5) - 0.10 * step(0.12, 0.0, along))[..., None]
    colour = rays_of(m, colour, ray, 0.42, branch=0.6, first_spines=3)
    return colour, m.inside & (along <= 1 - np.where(m.cell < 3, 0.16, 0.03) * np.sin(np.pi * m.across))


def paint_caudal(form, m):
    outer = np.abs(m.position - 0.5) * 2
    if form == "female":
        colour = ramp(m.along, [0.0, 0.35, 1.0], [CAUDAL_BASE[form], (250, 230, 220), (250, 232, 224)])
        # a broken band over the root, dots behind it, and dark dashes along the upper and lower edge
        band = step(0.34, 0.50, noise(m.position * 17, m.along * 5, 25)) * step(0.02, 0.14, m.along) * step(0.50, 0.40, m.along + 0.16 * (cell_random(np.rint(m.cell + m.across), 1, 24) - 0.5))
        colour = mix(colour, (178, 86, 64), 0.66 * np.maximum(band * (outer < 0.86), dots(m, 9.0, 23, 0.7) * (m.along > 0.5) * (outer < 0.80)))
        dash = (outer > 0.84) * (np.abs(m.along * 4.2 % 1 - 0.5) < 0.27)
        colour = mix(colour, (150, 68, 54), 0.74 * np.maximum(dash, step(0.80, 0.86, m.along) * (outer > 0.84)))
        ray = (186, 110, 92)
    else:
        # a dark crescent over the root that runs out into both corners; behind it the fin is pale
        inner = 0.50 + 0.12 * cell_random(np.floor(m.position * 28), 0, 27) * (outer < 0.6) + 0.60 * step(0.52, 0.70, outer)
        colour = ramp(m.along, [0.0, 0.5, 1.0], [(226, 226, 230), (236, 236, 240), (214, 216, 224)])
        colour = mix(colour, ramp(m.along, [0.0, 0.3, 1.0], [CAUDAL_BASE[form], (64, 34, 36), (46, 26, 30)]), step(inner + 0.02, inner - 0.02, m.along))
        colour = mix(colour, (120, 104, 108), 0.55 * step(0.95, 1.0, m.along))
        ray = (132, 122, 130)
    colour = colour * (1 + 0.06 * (noise(m.position * 30, m.along * 6, 12) - 0.5))[..., None]
    return rays_of(m, colour, ray, 0.40, branch=0.42), m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


def paint_pectoral(form, m):
    colour = ramp(m.along, [0.0, 0.20, 0.60, 1.0], [(238, 178, 92), (250, 206, 74), (255, 222, 82), (252, 230, 130)])
    if form == "male":
        colour = mix(colour, (104, 52, 46), 0.85 * step(0.20, 0.10, m.along))
    return rays_of(m, colour, (206, 148, 34), 0.50, branch=0.5), m.inside & (m.along <= 1 - 0.045 * (1 - np.abs(2 * m.across - 1)))


def paint_pelvic(form, m):
    if form == "female":
        colour = ramp(m.along, [0.0, 0.4, 1.0], [(244, 206, 194), (236, 184, 164), (206, 134, 112)])
        colour = mix(colour, (112, 56, 50), 0.70 * (np.abs(m.along * 2.6 % 1 - 0.62) < 0.24) * (m.along > 0.12))
        ray = (150, 84, 70)
    else:
        colour = ramp(m.along, [0.0, 0.25, 0.5, 1.0], [(214, 208, 210), (120, 104, 110), (58, 38, 44), (44, 28, 34)])
        ray = (146, 134, 140)
    return rays_of(m, colour, ray, 0.40, first_spines=1), m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda form, m: paint_dorsal(form, m, 0), "dorsal_2": lambda form, m: paint_dorsal(form, m, DORSAL_SPLIT - 1),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"female": (("mouth", (150, 74, 72)), ("gills", (158, 84, 76)), ("crease", (206, 146, 134)), ("teeth", (255, 252, 240)), ("wall", (186, 132, 118))),
         "male": (("mouth", (140, 74, 74)), ("gills", (134, 96, 96)), ("crease", (178, 160, 162)), ("teeth", (255, 252, 240)), ("wall", (74, 40, 40)))}


def outline(fin, name):
    """The texels between the bases and the tips of a fin's rays."""
    edge = np.concatenate([fin.rays[:, 0], fin.rays[::-1, 1]])
    picture = Image.new("1", (WIDTH, HEIGHT))
    ImageDraw.Draw(picture).polygon([tuple(p - 0.5) for p in fin.pixel(edge, DENSITY, LAYOUT[name])], fill=1)
    return np.array(picture)


def paint(form, faces, parts):
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(form, mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(form, attrs)[mask]
    alpha |= mask
    for name, plain in PLAIN[form]:
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    for number in range(len(STREAMERS)):
        mask, attrs = paintkit.bake(faces, f"streamer_{number}", WIDTH, HEIGHT)
        colour[mask] = (streamer_colour(form, attrs[..., 0]) * (1 - 0.14 * (attrs[..., 1] > 0.12))[..., None])[mask]
        alpha |= mask
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    alpha &= ~SKIN_CUT
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(form, attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_map = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        fin_map.p, fin_map.q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(form, fin_map)
        # between the longest ray and the short one beside it the map leaves gaps: they take the colour of their surroundings
        gaps = outline(parts[name], name) & mask & (~fin_map.inside | (name == "caudal"))
        if name in ("dorsal_2", "anal", "caudal"):      # a drawn-out corner stays whole down to its tip
            for base, tip in sorted(parts[name].rays, key=lambda ray: -np.hypot(*(ray[1] - ray[0])))[:2 if name == "caudal" else 1]:
                gaps |= mask & (paintkit.segment_distance(attrs[..., 0], attrs[..., 1], base, tip)[0] < 0.26)
        fin_colour, _ = paintkit.bleed(fin_colour, fin_alpha & mask, 12)
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha | gaps)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations

def fin_turn(side, along, across):
    """The rotation, in Bedrock's degrees, that brings a pectoral fin from its place in the model into the
    plane given by its direction and the direction across it, both for the right side.

    The game turns a bone about X, then Y, then Z. A paddling fin has to swing out, beat and tilt at once,
    so the three angles are worked out from the pose instead of guessed one by one."""
    frame = lambda a, b: np.stack([a, b, np.cross(a, b)], axis=1)
    turn = frame(*fin_axes(along, across)) @ frame(PECTORAL_ALONG, PECTORAL_ACROSS).T
    x, y, roll = np.arctan2(turn[2, 1], turn[2, 2]), np.arcsin(-turn[2, 0]), np.arctan2(turn[1, 0], turn[0, 0])
    sign = 1 if side == "right" else -1
    return tuple(np.degrees([-x, -y * sign, roll * sign]))


def paddle(clip, cycles, swing, beat, tilt, lift=0.0, offset=0.0):
    """Both pectoral fins beat up and down together, as a wrasse rows: `swing` is how far they stand out
    from the flank, `beat` the height of the stroke. The fin tilts as it turns round, so that it pushes
    backwards on the way down and on the way up."""
    for side in ("right", "left"):
        lag = offset if side == "left" else 0.0

        def pose(phase, side=side, lag=lag):
            up = np.radians(lift + beat * animkit.sine(phase, cycles, lag))
            out = np.radians(swing + 8 * animkit.sine(phase, cycles, lag + 180))
            tip = np.radians(46 + tilt * animkit.sine(phase, cycles, lag + 90))
            along = (np.sin(out) * np.cos(up), np.sin(up), np.cos(out) * np.cos(up))
            return fin_turn(side, along, (0, np.cos(tip), -np.sin(tip)))
        clip.rotate(f"pectoral_{side}", pose)


def animations():
    clips = {}

    def fold(clip, spiny, below, soft=None):
        """Lowers the dorsal and anal fins to the given shares of their height."""
        clip.hold("dorsal_fin_1", "scale", (1, spiny, 1))
        if soft is None:    # the hind part shrinks towards a lower pivot: this share brings the ray the two parts share to one height
            tip = dorsal_rays()[DORSAL_SPLIT][1][1]
            soft = (DORSAL_1_PIVOT[1] + (tip - DORSAL_1_PIVOT[1]) * spiny - DORSAL_2_PIVOT[1]) / (tip - DORSAL_2_PIVOT[1])
        clip.hold("dorsal_fin_2", "scale", (1, round(float(soft), 3), 1))
        clip.hold("anal_fin", "scale", (1, below, 1))

    # Hovering: the pectoral fins row slowly, one a little after the other; the tail only sways, the fish breathes.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.2, 50), ("tail", 2.2, 100), ("caudal_fin", 3.8, 150)])
    paddle(idle, 3, 46, 22, 18, lift=0, offset=60)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-3 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_1", lambda phase: (1.2 * animkit.sine(phase, 1, 60), 0, 0.8 * animkit.sine(phase, 1, 20)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: it rows with its pectoral fins, two strokes a second, while a gentle wave runs into the tail.
    # The streamers trail half lowered.
    swim = animkit.Clip(1.0, 40)
    animkit.yaw_wave(swim, [("body", -1.0, 0), ("rear", 2.6, 60), ("tail", 4.6, 115), ("caudal_fin", 6.8, 175)], cycles=2)
    paddle(swim, 2, 56, 38, 26, lift=2)
    swim.track("root", "position", lambda phase: (0, -0.022 * animkit.sine(phase, 2, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 3, sign * 4))
    fold(swim, 0.70, 0.90)
    clips["swim"] = swim

    # Fleeing: now the tail drives, the dorsal fin lies in its groove, paired fins are pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 10.0, 55), ("tail", 14.5, 112), ("caudal_fin", 18.0, 172)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.05, 0.04, 1), (-0.06, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 7, sign * 6))
    fold(dart, 0.16, 0.60, soft=0.52)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and slap
    # back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank rests on the
    # ground, and lifts a little whenever the fish arches.
    flop = animkit.Clip(1.3, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    lying = 7.0 * UNIT - (GROUND + 18.0 * UNIT)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, lying + 0.36 * max(0.0, -curl(phase)) + 0.12 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 11), ("rear", -17), ("tail", -19), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side in ("right", "left"):
        flop.rotate(f"pectoral_{side}", lambda phase, s=side: fin_turn(s, (0.14 + 0.35 * max(0.0, curl(phase)) if s == "right" else -0.06, 0.05, 1), (-0.1, 1, 0)))
    fold(flop, 0.60, 0.8)
    clips["flop"] = flop
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (24, 0, 0))
    clips["gape"] = gape
    return clips


def layout_picture(faces):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(faces):
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts, every = build()
    print(f"{len(fish.faces())} faces, from afar {fish.far_faces()}")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for colour_form, file in TEXTURES.items():
        picture = layout_picture(every) if args.layout else paint(colour_form, every, fin_parts)
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *picture)
    if args.layout:
        for part, fin in fin_parts.items():
            print(part, LAYOUT[part], fin.size(DENSITY))
        skin_low, skin_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", skin_high - skin_low, "eye", EYE_SIZE)
    check_layout(every)
