"""Asian sheepshead wrasse or kobudai (Semicossyphus reticulatus): model, three textures and animations.

    python tools/species/asian_sheepshead_wrasse.py            writes the five asset files
    python tools/species/asian_sheepshead_wrasse.py --layout   writes textures that show the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the lips to the corners of
the tail fin. Everything below is given in hundredths of that length: `d` behind the tip of the snout, `y` above
the lowest point of the belly, `x` from the middle. Only the finished model is brought to size, by `place`. The
outline follows the plates of the Fauna Japonica and fish photographed exactly from the side. D XII,10; A III,12.

All begin as reddish brown females with a pointed head, and turn into males with a huge soft cushion on the forehead
and a swollen chin. The game changes only the texture between the sexes, so the skin is the female's, and both
bulges of the male are shells over it, `brow` and `chin`, which begin at the skin's own corners. The female's
texture leaves them out, and so does that of the young, which are red with a white line and black fins. The chin moves with the jaw; its hind end runs inside the throat, and sinks deeper into it
when the mouth opens.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "asian_sheepshead_wrasse"
TEXTURES = {"female": NAME, "male": f"{NAME}_male", "young": f"{NAME}_young"}
WIDTH, HEIGHT = 512, 512
UNIT = 0.096        # units in one hundredth of the length
GROUND = 0.52       # height of the belly in units: the lowest fin tips reach down to about 0
DENSITY = 5.0       # texels per hundredth: a texel is 1.2 mm of fish
EYE_DENSITY = 7.5
AXIS = 15.7         # height of the middle of the tail stalk


def place(point):
    """From hundredths of the length to the units of the model."""
    x, y, d = point
    return x * UNIT, GROUND + y * UNIT, (d - 50) * UNIT


# Outline of head and trunk of the female: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 13.6, 9.0, 2.9),
    (2.4, 16.0, 6.7, 4.2),
    (5.0, 18.3, 5.2, 5.1),
    (8.0, 20.6, 4.0, 5.9),
    (10.0, 22.1, 3.4, 6.3),
    (12.0, 23.5, 2.9, 6.6),
    (15.0, 25.4, 2.3, 7.0),
    (20.0, 28.2, 1.5, 7.6),
    (25.0, 30.2, 0.9, 7.9),
    (30.0, 31.5, 0.4, 8.1),
    (36.0, 32.2, 0.05, 8.1),
    (44.0, 32.2, 0.0, 7.8),
    (51.0, 31.3, 0.4, 7.2),
    (57.0, 29.7, 1.6, 6.5),
    (62.0, 27.9, 3.0, 5.8),
    (67.0, 25.8, 4.9, 5.0),
    (72.0, 23.8, 6.9, 4.2),
    (76.0, 22.6, 8.4, 3.6),
    (80.0, 22.1, 9.2, 3.0),
    (85.0, 22.2, 9.2, 2.3),
    (88.0, 22.4, 9.0, 1.7),
])
MOUTH_CORNER = 9.6
JOINTS = (51.0, 72.0, 85.0)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back: a thick oval with a broad back and a full belly.
BODY_SHAPE = [(0.43, 0.036), (0.78, 0.145), (0.97, 0.315), (1.00, 0.52), (0.89, 0.745), (0.55, 0.940)]
TAIL_SHAPE = [(0.46, 0.050), (0.80, 0.170), (0.97, 0.325), (1.00, 0.50), (0.93, 0.68), (0.60, 0.885)]
POINTS = 8      # of a half ring
BROW_LINE = 3   # index of the point that runs along the head above the eye: the bulb of the male rises from it
WIDEST = 4      # index of the widest point: the texture is anchored there
STEP = (0.0, 0.0, 0.14, 0.66, 0.78, 0.68, 0.36, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: low on the head, slanting down a little."""
    return 10.6 - d * 1.5 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the edge of
    the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


LIP = 1.9   # height of the thick lower lip


def under(d, w, low):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth: the
    edge of the lip, its lower fold, and the jaw below it."""
    m = mouth(d)
    fold = min(LIP, 0.52 * (m - low))
    return [(w, m, d), (0.95 * w, m - fold, d), (0.60 * w, low + 0.13 * (m - low), d), (0, low, d)]


def bow(ring, w, depth):
    """Draws the sides of a ring back, so that the front of the mouth is round when seen from above."""
    ring = np.asarray(ring, float)
    ring[:, 2] += depth * (ring[:, 0] / w) ** 2
    return ring


def snout(ds, depth, shape):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate."""
    ds = np.broadcast_to(np.asarray(ds, float), (WIDEST + 1,))
    points = [(0, top(ds[0]), ds[0])]
    points += [(fx * half_width(d), mouth(d) + fy * (top(d) - mouth(d)), d) for d, (fx, fy) in zip(ds[1:], shape)]
    d = ds[WIDEST]
    w, m = half_width(d), mouth(d)
    return bow([*points, (w, m, d), (0.6 * w, m - 0.04, d), (0.3 * w, m - 0.06, d), (0, m - 0.06, d)], w, depth)


GILL_SWEEP = [24.6, 25.0, 26.4, 28.6, 29.4, 28.0, 24.0, 19.6]  # the rear edge of the gill cover


def rings():
    corner = section([10.4, 10.4, 10.5, 10.8, *[MOUTH_CORNER] * 4], [(0.42, 0.024), (0.76, 0.080), (0.95, 0.165), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0)])
    corner[WIDEST:] = under(MOUTH_CORNER, half_width(MOUTH_CORNER), bot(MOUTH_CORNER))
    gill = section(GILL_SWEEP, [(0.43, 0.036), (0.77, 0.140), (0.965, 0.290), (1.0, 0.51), (0.89, 0.740), (0.55, 0.935)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.12)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 1.04
    fan[:, 2] += (1.6, 2.2, 2.8, 3.0, 3.0, 2.8, 2.2, 1.6)
    return [
        snout(0.0, 1.5, [(0.50, 0.90), (0.86, 0.66), (1.0, 0.32)]),
        snout(2.4, 1.1, [(0.44, 0.93), (0.78, 0.72), (0.98, 0.38)]),
        # this ring leans back along the lower edge of the male's bulb, level with it all round the snout
        snout([5.0, 5.4, 6.4, 7.8, 5.2], 0.4, [(0.43, 0.97), (0.76, 0.89), (0.94, 0.77)]),
        corner,
        # the eye sits on the flat between this ring and the one before
        section([15.6, 15.6, 15.8, 16.2, 16.8, 16.6, 15.6, 14.4], [(0.42, 0.024), (0.76, 0.085), (0.95, 0.180), (1.0, 0.49), (0.90, 0.735), (0.55, 0.935)]),
        section([21.8, 21.6, 21.3, 21.2, 22.6, 21.6, 19.2, 16.8], [(0.42, 0.030), (0.77, 0.110), (0.96, 0.225), (1.0, 0.50), (0.90, 0.735), (0.55, 0.935)]),
        gill,
        shoulder,
        section([37.4, 37.4, 37.6, 38.0, 38.0, 37.6, 36.6, 35.6], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(58.0, BODY_SHAPE),
        section(65.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(78.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


BROW_RING, CORNER_RING, NAPE_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 5, 6, 9, 12, 14
EYE_QUAD = 3    # the segment that carries the eye
EYE = dict(d=13.3, y=18.4, radius=1.75)
EYE_RIM = 1.18  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# The male's bulges. Each is a fan of arcs, from a foot on the skin over the side of the bulge to its middle line. The
# arcs in between are given by their feet and by where they meet the middle line, (d, y), and by how
# wide they are, as a share of the foot's width.
# The one on the forehead is a cushion level with the back: its front stands nearly upright over the snout, and behind it
# a fold leads over to the nape, which it fills up until it sinks into the skin before the dorsal fin.
# Per arc: foot (ring of the skin, point of the half ring), middle line, width, and three lumps from the ridge to the side.
BROW = [
    ((2.35, 3.05), (3.2, 20.6), 1.03, (0.0, 0.0, 0.0)),
    ((2.70, 3.05), (2.5, 24.2), 1.04, (0.0, 0.3, 0.1)),
    ((3.05, 3.05), (3.6, 28.6), 1.05, (0.25, 0.1, 0.25)),
    ((3.50, 3.05), (7.4, 32.3), 1.03, (0.0, 0.4, 0.0)),
    ((4.05, 3.05), (12.8, 33.2), 1.02, (0.15, 0.1, 0.15)),
    ((4.50, 3.05), (16.6, 31.9), 0.99, (0.0, -0.1, -0.1)),
    ((4.95, 3.03), (19.4, 32.4), 0.98, (0.0, 0.25, 0.0))]
BROW_END = [(7.70, 0.0), (7.66, 0.75), (7.60, 1.5), (7.30, 1.95), (5.98, 2.9)]   # the last arc lies under the skin
BROW_ARC = np.array([(0.48, 0.97), (0.88, 0.80), (1.01, 0.42)])
NAPE_ARC = np.array([(0.47, 0.93), (0.81, 0.66), (0.98, 0.31)])      # as round as the trunk behind it
CHIN_FEET = (0.0, 0.5, 1.0, 2.0, 2.75)                         # in rings of the lower jaw, along the fold under the lip
CHIN_RIDGE = [(0.0, 6.0), (0.5, 2.7), (3.0, -0.3), (6.8, -1.6), (12.6, -0.6)]
CHIN_SWELL = (1.03, 1.06, 1.07, 1.03, 0.94)
CHIN_FOOT = (3.55, 5.15)                                       # the last foot but one: ring and point of the skin
CHIN_LAST = [(4.95, 7.0), (4.95, 6.6), (4.9, 6.2), (4.8, 5.85), (4.7, 5.45)]    # the last arc lies under the skin of the throat
# Where the points of an arc lie: the share of its half width, and of the way from the foot to the middle line.
ARC = [(0.42, 0.945), (0.79, 0.72), (1.0, 0.36)]
ARC_POINTS = len(ARC) + 2


def arc(foot, ridge, swell, shape=ARC, lumps=(0, 0, 0)):
    """One arc of a bulge, from its middle line down to its foot."""
    foot, ridge = np.asarray(foot, float), np.array([0.0, ridge[1], ridge[0]])
    points = [ridge]
    for (wide, way), lump in zip(shape, lumps):
        point = foot + (ridge - foot) * way
        point[0] = foot[0] * swell * wide
        point += lump * unit(point - (0, foot[1], point[2]))
        points.append(point)
    return np.array([*points, foot])


def between(lines, at, k):
    a, b = int(np.floor(at)), int(np.ceil(at))
    return lines[a][k] + (lines[b][k] - lines[a][k]) * (at - a)


def on_skin(skin, ring, k):
    """A point of the skin between two rings and between two points of them."""
    a, b = int(np.floor(k)), int(np.ceil(k))
    return between(skin, ring, a) * (1 - k + a) + between(skin, ring, b) * (k - a)


def brow_arcs(skin):
    """The bulge on the forehead. It begins at an edge of the skin; its other feet stand a little inside it."""
    first = skin[BROW_RING]
    edge = np.array([first[0], first[1], first[2], (first[2] + first[BROW_LINE]) / 2, first[BROW_LINE]])
    inner = [arc(on_skin(skin, *foot) - (0, 0.15, 0), ridge, swell, BROW_ARC + (NAPE_ARC - BROW_ARC) * nape, lumps)
             for (foot, ridge, swell, lumps), nape in zip(BROW, (0, 0, 0, 0, 0, 0.5, 1))]
    return [edge, *inner, np.array([on_skin(skin, *spot) * (0.97, 1, 1) - (0, 0.35, 0) for spot in BROW_END])]


def chin_arcs(skin, jaw, front):
    """The swollen chin. It begins below the lower lip, at the edge from `front` to the first ring of the jaw, and ends
    inside the throat."""
    feet = [between(jaw, at, 2) for at in CHIN_FEET]
    first = np.array([front + (feet[0] - front) * share for share in (0, 0.42, 0.79, 0.92, 1)])
    feet = [*feet[1:], on_skin(skin, *CHIN_FOOT) * (0.98, 1, 1) + (0, 0.1, 0)]
    last = np.array([on_skin(skin, *spot) * (0.95, 1, 1) + (0, 0.45, 0) for spot in CHIN_LAST])
    return [first, *(arc(foot, ridge, swell) for foot, ridge, swell in zip(feet, CHIN_RIDGE, CHIN_SWELL)), last]


# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 212), "dorsal_1": (100, 212), "dorsal_2": (100, 272), "anal": (270, 212), "pectoral": (410, 212), "pelvic": (270, 310),
          "brow": (2, 372), "chin": (184, 400), "jaw": (300, 400), "eye": (380, 400),
          "mouth": (420, 400), "gills": (430, 400), "crease": (440, 400), "teeth": (450, 400)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the teeth


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 30.5, 74.0, 56.0, 73.5
DORSAL_RAYS = 23                # XII,10 and the double last ray
SPINES = 12
DORSAL_SPLIT = 9                # this spine ends the front part of the fin and begins the rear part


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    # a row of short spines, then a higher lobe that ends in a rounded point
    lengths = np.interp(np.arange(DORSAL_RAYS), [0, 1, 3, 9, 11, 12, 14, 17, 19, 20, 21, 22], [3.4, 4.6, 5.3, 5.3, 5.7, 6.8, 8.6, 10.2, 10.6, 9.9, 8.2, 5.8])
    angles = np.interp(np.arange(DORSAL_RAYS), [0, 4, 11, 14, 18, 20, 22], [18, 27, 38, 44, 50, 54, 62])
    return lean(bases, lengths, angles)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 1.2, ANAL_START + 2.5], np.linspace(ANAL_START + 3.8, ANAL_END, 11)])
    lengths = np.interp(np.arange(14), [0, 1, 2, 3, 5, 8, 10, 11, 12, 13], [2.2, 3.8, 5.4, 6.9, 8.6, 10.2, 10.2, 9.3, 7.6, 5.4])
    angles = np.interp(np.arange(14), [0, 3, 6, 10, 13], [44, 45, 44, 45, 52])
    anal = lean(bases, lengths, angles, down=True)

    # Tail fin: cut nearly straight behind, its corners slightly pointed.
    spread = np.linspace(-1, 1, 15)
    tips = np.interp(np.abs(spread), [0, 0.4, 0.7, 0.88, 1.0], [98.0, 98.1, 98.5, 99.0, 100.0])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.4, 0.7, 0.88, 1.0], [0, 5.3, 9.3, 11.8, 13.6])
    caudal = [((86.4, AXIS + 6.0 * t), (tip, AXIS + height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a broad fan.
    pectoral = []
    for t in np.linspace(1, -1, 14):
        length = np.interp(t, [-1, -0.7, -0.3, 0.2, 0.6, 0.85, 1], [9.0, 11.2, 13.4, 15.2, 16.2, 16.0, 14.8])
        angle = np.radians(-6 + 31 * t)
        base = np.array([0.3 * t, 2.1 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(14.6, 2.6), (14.0, 0.6), (12.4, -1.4), (10.6, -2.9), (8.8, -4.0), (7.0, -4.6)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.5, -1.5, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 1, 3, 6, 9], pad=0.45, embed=1.1),
        # it begins one ray early, under the front part: folded, the two parts sink by different shares and would gape
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT - 1:], [0, 3, 6, 9, 12, 14], pad=0.45, embed=1.1),
        "anal": Fin(anal, [0, 3, 6, 9, 11, 13], pad=0.45, embed=1.1),
        "caudal": Fin(caudal, [0, 2, 5, 9, 12, 14], pad=0.45, embed=2.0),
        "pectoral": Fin(pectoral, [0, 2, 5, 9, 13], pad=0.45, embed=1.4),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], pad=0.45, embed=1.3),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([7.2, 11.6, 31.6])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, 0.06, 0.90], [-0.06, 1, 0.0])
PELVIC_ORIGIN = np.array([2.0, 0.95, 32.0])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.20, -0.36, 0.92], [0.75, 0.62, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 30.9, 41.0)
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.7, DORSAL_END)
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.7, ANAL_END)
JAW_PIVOT = (0, 8.6, 10.6)
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by paint_skin(): texels of the skin that are cut away


def patch(name, count=4):
    x, y = LAYOUT[name]
    return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]


def fold_at(face, corner):
    """Turns the order of a quad's corners so that it is split into triangles through the given one."""
    first = min(range(4), key=lambda i: np.linalg.norm(np.subtract(face.points[i], corner)))
    face.points, face.uvs = face.points[first:] + face.points[:first], face.uvs[first:] + face.uvs[:first]


def add_bulge(mesh, far, arcs, island, core, far_lines, far_points):
    """Lays a bulge over the skin. It is unrolled from the feet outwards, each point as far from the one before it as
    on the fish, in the direction seen from the side; so its blunt front keeps its texels square. `core` is a point
    inside it. `far` gets the few faces that show it from afar."""
    flat = []
    for line in arcs:
        uv = [np.array([line[-1][2], -line[-1][1]])]
        for outer, inner in zip(line[-2::-1], line[:0:-1]):
            seen = np.array([outer[2] - inner[2], inner[1] - outer[1]])
            uv.append(uv[-1] + seen / max(np.linalg.norm(seen), 1e-9) * np.linalg.norm(outer - inner))
        flat.append(np.array(uv[::-1]) * DENSITY)
    corner = np.array(LAYOUT[island]) + 1 - np.concatenate(flat).min(axis=0)
    # how far each corner looks up: the painter evens out the light of the game with it, so that the facets show less
    grid = np.array(arcs)
    grid = np.concatenate([grid[:, 1:2] * (-1, 1, 1), grid], axis=1)
    across, back = np.gradient(grid, axis=1)[:, 1:], np.gradient(grid, axis=0)[:, 1:]
    normal = np.cross(back, across)
    rise = np.abs(normal[..., 1]) / np.maximum(np.linalg.norm(normal, axis=-1), 1e-9) * np.sign((grid[:, 1:] - core)[..., 1])
    for target, lines, points in ((mesh, range(len(arcs)), range(ARC_POINTS)), (far, far_lines, far_points)):
        for a, b in zip(lines, lines[1:]):
            for k, m in zip(points, points[1:]):
                corners = [(a, k), (b, k), (b, m), (a, m)]
                for side in (1, -1):
                    target.add([arcs[i][j] * (side, 1, 1) for i, j in corners], [flat[i][j] + corner for i, j in corners], inside=core, island=island,
                               mirrored=side < 0 or target is far, attrs=[(*arcs[i][j], j / (ARC_POINTS - 1), i / (len(arcs) - 1), rise[i, j]) for i, j in corners])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, 15.7, 50))
    body = model.bone("body", "root", (0, 15.7, 36))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", DORSAL_1_PIVOT)
    model.bone("dorsal_fin_2", "rear", DORSAL_2_PIVOT)
    model.bone("anal_fin", "rear", ANAL_PIVOT)
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    SKIN_CORNER[:] = corner

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring; one height for all could turn faces of a low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= WIDEST:       # palate and back of the mouth
            # the back wall runs a little inside the lower jaw, and folds inwards, so that it never shows through it
            points = [p if ring < CORNER_RING or j == WIDEST else p * (0.86, 1, 1) + (0, 0.7, 0) for p, (*_, j, ring, _) in zip(points, attrs)]
            wall = mesh.add(points, patch("mouth"), inside=(0, 13.6, 3.0), island="mouth")
            if wall and len(wall.points) == 4:
                fold_at(wall, points[1])
        elif i == GILL_RING and k > 1:  # the step under the edge of the gill cover, in its own shadow; on the nape there is none
            name = "gills" if 2 <= k <= 4 else "crease"
            mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    lips = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in range(POINTS)]   # the palate has no skin to show
    for side in (1, -1):
        for a, b, c in ((1, 2, 3), (3, 4, 5), (5, 6, 7)):
            corners = [0, a, b, c]
            body.add([tip[j] * (side, 1, 1) for j in corners], [lips[j] for j in corners], outward=(0, 0, -1),
                     island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 3.4), (FIRST_TAIL, tail, 2.4), (FIRST_CAUDAL, caudal, 1.5)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.80, 0.92, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=WIDEST)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The skin over the tail fin ends ragged: a wall behind it keeps one from looking into the fish.
    ring, flat = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL] + corner + (2, 0)
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) + (0, 0, 0.25) for j, side in corners], [flat[j] for j, _ in corners], outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a deep, rounded wedge of its own, so that the mouth can open. It stands back a little under the upper lip.
    def jaw_ring(d, w, low, depth, tongue=0.5):
        lip, *below = under(d, w, low)
        return bow([(0, lip[1] - tongue, d), (lip[0], lip[1] - 0.22 * (d < 9), d), *below], w, depth)
    lower = Loft([jaw_ring(0.7, 2.9, 7.6, 1.5, tongue=0.22), jaw_ring(2.6, 4.2, 6.0, 1.1), jaw_ring(5.6, 5.25, 4.6, 0.6),
                  jaw_ring(MOUTH_CORNER + 0.2, half_width(MOUTH_CORNER) * 1.02, bot(MOUTH_CORNER) - 0.1, 0.0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    jaw_corner = np.array(LAYOUT["jaw"]) + 1 - lower.bounds()[0]
    for i, k, side, points, flat, attrs in lower.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + jaw_corner for uv in flat], inside=(0, 8.6, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    # Its front: the lip above, the chin below. The edge between the two is where the male's chin begins.
    chin = lower.rings[0]
    front = np.array([0.0, chin[2][1], chin[0][2]])
    painted = [lower.flat[0][max(j, 1)] + jaw_corner + (1, 0) for j in range(5)]
    for side in (1, -1):
        for corners in ([chin[0], chin[1], chin[2], front], [front, chin[2], chin[3], chin[4]]):
            uvs = [painted[1], painted[1], painted[2], painted[2]] if corners[-1] is front else [painted[2], painted[2], painted[3], painted[4]]
            jaw.add([p * (side, 1, 1) for p in corners], uvs, outward=(0, 0, -1), island="jaw", mirrored=True)

    # Strong canine teeth stand out in front of the lips: two pairs above, one pair below.
    for mesh, x, height, d, length, wide in ((body, 0.58, mouth(0) + 0.35, -0.04, -1.45, 0.40), (body, 1.95, mouth(0) + 0.30, 0.66, -0.95, 0.34), (jaw, 1.28, mouth(0) - 0.85, 0.72, 1.30, 0.36)):
        for side in (1, -1):
            root = np.array([x, height, d])
            point = root + (0.16, length, -0.30 if mesh is body else -0.80)
            mesh.add([(root + (-wide, 0, 0)) * (side, 1, 1), (root + (wide, 0, 0.12)) * (side, 1, 1), point * (side, 1, 1)], patch("teeth", 3), outward=(0, 0.4, -1) if mesh is body else (0, 1, -0.2), island="teeth")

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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.30) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.62) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], inside=(0, EYE["y"], EYE["d"]), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    # Swung out to row, a pectoral fin shows its inner side from above, so that is the side the game shades it by.
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1 if name == "pelvic" else -1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=[eye_point(EYE["radius"], a, 0.45)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0145)
    # From straight ahead one would look into the snout: a lip closes it.
    for side in (1, -1):
        model.far["body"].add([np.array(point) * (side, 1, 1) for point in (tip[0], tip[2], tip[4], (0, 7.2, 1.0))], [lips[j] for j in (0, 2, 4, 7)], outward=(0, 0, -1), island="skin", mirrored=True)

    # From afar the lower jaw borrows the skin behind the mouth, which is pale for a short way only: stay within it.
    behind, pale = loft.flat[CORNER_RING + 1] + corner, loft.flat[CORNER_RING] + corner + (9, 0)
    for face in model.far["body"].faces:
        if max(d for _, _, d in face.points) < MOUTH_CORNER + 0.01:
            face.uvs = [next((tuple(pale[j]) for j in range(WIDEST, POINTS) if np.allclose(uv, behind[j])), uv) for uv in face.uvs]

    # The male's bulges, near and far. From afar the closed jaw belongs to the body, and so does the chin.
    distant = Mesh()
    add_bulge(body, distant, brow_arcs(loft.rings), "brow", (0, 21.0, 13.5), (0, 1, 3, 4, 7, 8), (0, 2, 4))
    add_bulge(jaw, distant, chin_arcs(loft.rings, lower.rings, front), "chin", (0, 6.0, 8.0), (0, 2, 4, 6), (0, 2, 4))
    model.far["body"].faces += distant.faces

    # Everything is in place: from hundredths of the length to units.
    faces = {id(face): face for face in [*model.faces(), *(face for mesh in model.far.values() for face in mesh.faces)]}
    for face in faces.values():
        face.points = [place(point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = place(bone.pivot)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and
# more saturated than they are to appear. `h` is the height on the side of the fish as a share of its
# depth there: 0 on the back, 1 on the belly.

SCALE_COLUMN, SCALE_ROW, SCALE_RADIUS = 7.4, 5.2, 5.5   # texels: about 40 large scales from the gill cover to the tail fin
PREOPERCLE = [(20.6, 21.0), (21.8, 17.5), (22.4, 13.5), (22.2, 9.6), (21.2, 6.6), (19.4, 4.4)]  # its edge, downwards

FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.92, 0.96, 1.0, 1.04, 1.02, 0.98, 0.94, 0.97, 1.0])


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def scales(d, xs, ys):
    """The net of large scales. Each lies over the one behind it, so its free edge is an arc open to the front.
    Returns how near a texel is to that edge (0..1), a random number per scale and the middle of the scale."""
    squeeze = np.interp(d, [55.0, 78.0], [1.0, 0.80])
    v = (ys + 0.5 - (SKIN_CORNER[1] - AXIS * DENSITY)) / (SCALE_ROW * squeeze)
    u = xs / SCALE_COLUMN
    front, away, chance = np.full(u.shape, np.inf), np.ones(u.shape), np.zeros(u.shape)
    for i in range(-1, 3):
        row = np.floor(v) + i
        shift = 0.5 * (row % 2)
        for j in range(-1, 3):
            column = np.floor(u) + j
            middle = column + shift
            distance = np.hypot((u - middle) * SCALE_COLUMN, (v - row) * SCALE_ROW) / SCALE_RADIUS
            over = (distance < 1) & (middle < front)
            front, away = np.where(over, middle, front), np.where(over, distance, away)
            chance = np.where(over, cell_random(column, row, 5), chance)
    return step(0.64, 0.95, away), chance


# The young: brick red, with one white line from the eye along the middle of the flank into the tail fin. The line is drawn
# in side-view coordinates, so it runs on over the gill cover and the joints. It is a little wider than in life, or it
# would be lost from afar.
YOUNG_LINE = ([14.6, 22.0, 32.0, 50.0, 66.0, 80.0, 88.0], [17.2, 17.9, 18.3, 18.0, 16.9, 16.0, 15.7])
YOUNG_LINE_HALF = ([14.6, 22.0, 34.0, 60.0, 78.0, 87.0], [1.15, 1.55, 1.85, 1.80, 1.50, 1.20])
YOUNG_BLACK, YOUNG_WHITE = np.array((30, 24, 32), float), np.array((255, 250, 244), float)


def young_marks(colour, y, d, h, t, rim):
    """What is drawn over the red of the young: the orange-yellow face and the white line with its dark seam."""
    face = step(17.0, 5.0, d + 0.45 * (y - 9.0))
    colour = mix(colour, colour * 0.45 + np.array((255, 178, 34)) * ramp(h, [0.0, 0.5, 1.0], [(0.50, 0.46, 0.5), (0.58, 0.52, 0.6), (0.58, 0.47, 0.9)]), 0.92 * face)
    away = np.abs(y - np.interp(d, *YOUNG_LINE))
    half = np.interp(d, *YOUNG_LINE_HALF) + 0.22 * (noise(d * 0.9, y * 0.9, 61) - 0.5)
    there = (d > EYE["d"] + 0.8) & (d < 87.4)
    colour = colour * (1 - np.array([0.30, 0.42, 0.40]) * (there * step(half + 1.5, half + 0.2, away) * step(15.0, 22.0, d))[..., None])
    white = YOUNG_WHITE * (np.interp(t, *FORM) * (1 - 0.07 * rim))[..., None]
    return np.where((there & (away < half))[..., None], white, colour)


def flesh(form, h):
    """The ground colour of the trunk from the back to the belly."""
    if form == "young":
        return ramp(h, [0.0, 0.14, 0.32, 0.52, 0.70, 0.86, 1.0], [(158, 42, 26), (182, 48, 28), (224, 62, 32), (242, 74, 36), (248, 88, 42), (252, 108, 52), (250, 122, 62)])
    if form == "male":
        return ramp(h, [0.0, 0.14, 0.32, 0.52, 0.72, 0.88, 1.0], [(152, 101, 100), (176, 117, 114), (222, 149, 144), (242, 167, 159), (246, 179, 170), (244, 190, 181), (238, 196, 188)])
    return ramp(h, [0.0, 0.14, 0.32, 0.52, 0.70, 0.86, 1.0], [(108, 62, 48), (134, 74, 56), (192, 104, 78), (230, 132, 98), (244, 160, 124), (250, 192, 160), (248, 210, 184)])


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = share(d, y)
    rim, chance = scales(d, xs, ys)
    colour = flesh(form, h)
    if form == "male":
        colour = mix(colour, (236, 142, 130), 0.35 * step(58.0, 84.0, d))        # redder towards the tail
        edge, spread = np.array([0.24, 0.30, 0.28]), 0.08
        colour = colour * (1 + 0.07 * (1 - rim) * step(1.0, 0.84, t))[..., None]   # the middle of each scale is pale
    elif form == "young":
        colour = mix(colour, (206, 40, 30), 0.40 * step(50.0, 84.0, d))         # a deeper red towards the tail
        edge, spread = np.array([0.22, 0.38, 0.34]), 0.08
    else:
        colour = mix(colour, (208, 92, 66), 0.40 * step(56.0, 84.0, d))
        # what is left of the young fish's white line: from the eye along the flank to the tail
        line = np.interp(d, [20.0, 32.0, 50.0, 66.0, 84.0], [20.2, 21.0, 20.4, 17.6, 15.8])
        colour = mix(colour, (250, 206, 170), 0.40 * step(1.15, 0.45, np.abs(y - line) + 0.35 * noise(d * 0.6, y, 9)) * step(26.0, 31.0, d) * step(82.0, 62.0, d))
        edge, spread = np.array([0.32, 0.36, 0.34]), 0.09
    colour = colour * (1.03 - edge * (rim * step(1.0, 0.84, t))[..., None])
    colour *= (1 + spread * (chance - 0.5) * step(1.0, 0.80, t))[..., None]
    colour *= (1 + 0.06 * (noise(d / 5, t * 8, 1) - 0.5))[..., None]
    # the lateral line follows the back and drops under the end of the dorsal fin
    lateral = np.interp(d, [28.0, 37.0, 55.0, 66.0, 74.0, 85.0], [25.2, 26.6, 24.8, 21.0, 17.0, 15.8])
    colour *= (1 - 0.13 * (np.abs(y - lateral) < 0.12) * (xs % 7 < 4) * (d > 28.5) * (d < 85))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.13 * (t < 0.020) * (d > DORSAL_START) * (d < DORSAL_END + 1) - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 1))[..., None]
    # the root of the pectoral fin: a flush of red in a soft hollow
    root = np.hypot((d - 31.8) / 1.0, (y - 11.6) / 1.35)
    flush, depth = {"male": ((232, 108, 84), 0.55), "female": ((170, 74, 56), 0.55), "young": ((78, 22, 20), 0.85)}[form]
    colour = mix(colour, flush, depth * step(3.4, 1.4, root))
    # the stalk runs out over the bases of the fin's rays
    into = step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    if form == "young":     # the black of the fin begins on the stalk, at one upright line
        colour = np.where((d > 84.6)[..., None], CAUDAL_BASE[form], colour)
    else:
        colour = mix(colour, CAUDAL_BASE[form], 0.90 * step(0.0, 0.6, into))
    # it slants back and catches more light than the fin behind it, its upper edge most of all
    colour *= ((1 - 0.05 * step(0.0, 0.3, into)) * (1 - 0.18 * into * step(0.42, 0.12, t)))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    SKIN_CUT[:] = (into > 0.30 + 0.6 * cell_random(np.floor(y * 1.6), 0, 24)) & mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.24 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 2.8) * (k < 6.4))[..., None]
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(form, y, d, k, ring, t, h, xs, ys, colour), colour)
    return young_marks(colour, y, d, h, t, rim * (ring > GILL_RING)) if form == "young" else colour


HEAD_TONES = {
    "male": [(166, 110, 112), (186, 124, 126), (222, 150, 150), (240, 166, 164), (246, 184, 180), (246, 202, 198)],
    "female": [(114, 66, 51), (138, 80, 60), (196, 118, 90), (230, 154, 122), (246, 188, 158), (250, 216, 194)],
    "young": [(168, 48, 24), (194, 58, 26), (232, 78, 32), (246, 92, 36), (252, 112, 42), (252, 132, 50)]}
PALE = {"male": np.array((255, 230, 226), float), "female": np.array((250, 218, 200), float),
        "young": np.array((255, 156, 62), float)}     # chin and throat
LIPS = {"male": (246, 190, 184), "female": (240, 176, 158), "young": (255, 190, 64)}


def paint_head(form, y, d, k, ring, t, h, xs, ys, trunk):
    """A smooth head without scales in front; on the nape the scales of the trunk begin."""
    fleck = cell_random(xs // 2, ys // 2, 3) - 0.5
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    wander = noise(d / 1.6, y / 1.6, 41) - 0.5
    head = ramp(h, [0.0, 0.14, 0.34, 0.56, 0.76, 1.0], HEAD_TONES[form])
    head *= (1 + 0.025 * fleck + 0.07 * (noise(d / 2.6, y / 2.6, 47) - 0.5))[..., None]
    head *= np.interp(t, *FORM)[..., None]
    if form == "female":
        # a pale streak from the eye back over the gill cover, where the line of the flank begins
        streak, _ = paintkit.polyline_distance(d, y, [(15.4, 18.9), (20.0, 20.0), (27.0, 20.8)])
        head = mix(head, (250, 206, 170), 0.34 * step(1.0, 0.35, streak))

    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE)
    ahead = d < np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    lateral = (y < 21.2) & (y > 4.0)
    head *= (1 + 0.08 * np.clip(1 - np.hypot(d - 16.5, (y - 12.0) * 1.1) / 5.0, 0, 1) - 0.12 * lateral * ahead * step(1.3, 0.15, edge))[..., None]
    head *= (1 - 0.26 * lateral * (edge < 0.17))[..., None]
    pale = {"male": (255, 204, 196), "female": (248, 190, 160), "young": (255, 128, 58)}[form]
    head = mix(head, pale, 0.32 * lateral * ~ahead * (edge > 0.17) * (edge < 0.52))
    head *= (1 + 0.06 * np.clip(1 - np.hypot(d - 25.6, (y - 13.6) * 0.55) / 3.6, 0, 1))[..., None]   # the gill cover is a low cushion
    head *= (1 - 0.14 * step(GILL_RING - 0.36, GILL_RING - 0.12, ring) * (k > 1.8) * (k < 6.4))[..., None]
    head = mix(head, pale, 0.42 * (ring > GILL_RING - 0.09) * (k > 2.0) * (k < 6.0))

    # The nape is scaled like the trunk
    behind = np.interp(y, [21.0, 24.0, 27.0, 30.0], [26.5, 24.0, 22.0, 20.0])
    head = mix(head, trunk, step(behind - 1.6, behind + 0.8, d + 2.0 * wander) * step(20.8, 22.4, y))

    # The pale chin runs on from the lower jaw over the throat and fades into the cheek.
    border = np.interp(d, [9.0, 13.0, 17.0, 20.0], [8.8, 7.4, 5.2, 2.4]) + 1.3 * wander
    border = np.where(d < MOUTH_CORNER + 0.5, lip - 0.3, border)
    white = (d > 6.0) * step(23.0, 17.5, d) * step(border + 1.1, border - 0.9, y)
    head = mix(head, PALE[form] * np.interp(h, [0.75, 1.0], [1.0, 0.95])[..., None], 0.92 * white)

    # The socket: a soft shadow round the eye.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.22 * step(1.55, 1.05, socket))[..., None]
    # The thick upper lip: a pale roll over the mouth, set off by a line; two nostrils before the eye.
    roll = lip + np.interp(d, [0.0, 2.0, 6.0, 9.0, 10.4], [3.5, 2.9, 2.1, 1.4, 0.3])
    upper_lip = (d < 10.4) & (y > lip) & (y < roll)
    head = mix(head, LIPS[form], 0.80 * upper_lip * step(0.0, 0.7, y - lip))
    head *= (1 - 0.20 * (d < 10.4) * (np.abs(y - roll - 0.12) < 0.13))[..., None]
    head = mix(head, (92, 40, 40), 0.75 * (d < MOUTH_CORNER + 0.9) * (y > lip - 0.3) * (y < lip + 0.14))
    for spot_d, spot_y in ((9.6, 17.6), (10.6, 18.3)):
        head = mix(head, (110, 56, 56) if form == "male" else (70, 34, 28), 0.70 * (np.hypot(d - spot_d, y - spot_y) < 0.20))
    return head


def paint_brow(attrs):
    """The cushion on the forehead: smooth skin in the tone of the head, violet grey at the sides, softly mottled. Behind it
    lies a fold, and then the scales of the nape begin."""
    x, y, d, j, line, rise = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(rise, [-0.6, -0.1, 0.25, 0.6, 1.0], [(255, 192, 192), (252, 184, 185), (228, 159, 161), (178, 120, 122), (156, 104, 107)])
    colour = mix(colour, (222, 166, 180), 0.26 * step(0.15, 0.6, j) * step(1.0, 0.7, j) * step(20.0, 12.0, d))
    # soft clouds of several sizes, which cross the edges of the facets
    along, up = d + 0.35 * x, y - 0.8 * x
    clouds = 0.55 * noise(along / 3.2 + 3, up / 3.0, 81) + 0.45 * noise(along / 1.4, up / 1.3 + 7, 82)
    colour = colour * (1 - np.array([0.10, 0.12, 0.07]) * step(0.46, 0.76, clouds)[..., None])
    colour = colour * (1 + np.array([0.05, 0.05, 0.05]) * step(0.46, 0.22, clouds)[..., None])
    # the nape behind the fold
    wander = noise(d / 1.6, y / 1.6, 41) - 0.5
    rim, chance = scales(np.full(d.shape, 40.0), xs, ys)
    nape = ramp(rise, [0.0, 0.3, 0.6, 1.0], [(236, 160, 154), (222, 149, 144), (184, 122, 119), (156, 104, 102)])
    nape *= (1.03 - np.array([0.24, 0.30, 0.28]) * rim[..., None]) * (1 + 0.08 * (chance - 0.5))[..., None]
    colour = mix(colour, nape, step(19.5, 23.0, d + 2.0 * wander))
    # the fold, and a shorter wrinkle before it
    crease = np.abs(line * 8 - 6.0 - 0.10 * np.sin(j * 7)) / (1 + 0.6 * j)
    colour *= (1 - 0.30 * step(0.30, 0.0, crease) * step(1.0, 0.7, j))[..., None]
    colour *= (1 - 0.10 * step(0.09, 0.0, line))[..., None]     # the shadow of the overhang
    return colour


def paint_chin(attrs):
    """The swollen chin: whitish pink, a little rosier where it leaves the lip; it runs out into the pale throat."""
    x, y, d, j, line = (attrs[..., i] for i in range(5))
    colour = PALE["male"] * ramp(j, [0.0, 0.5, 0.8, 1.0], [(0.95, 0.95, 0.95), (1.0, 1.0, 1.0), (1.02, 1.02, 1.02), (0.90, 0.88, 0.88)])
    colour = mix(colour, (232, 166, 160), 0.34 * step(0.5, 1.0, noise(d / 3.4, y / 3.4, 83)))
    colour = colour * (1 - 0.14 * step(0.90, 1.0, j) - 0.12 * step(0.10, 0.0, line))[..., None]
    colour = mix(colour, PALE["male"] * 0.96, step(8.0, 13.5, d))
    # towards its end its upper side must not catch more light than the last faces, which sink into the throat
    arc_number = line * (len(CHIN_RIDGE) + 1)
    return colour * (1 - 0.20 * step(1.5, 4.6, arc_number) * (arc_number < 5) * step(0.72, 0.76, j))[..., None]


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = PALE[form] * ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0], [(1.0, 0.98, 0.98), (1.02, 1.01, 1.01), (0.95, 0.94, 0.94), (0.97, 0.96, 0.96), (0.95, 0.94, 0.94)])
    colour *= (1 - 0.14 * (np.abs(k - 1.94) < 0.10) * step(10.0, 7.0, d))[..., None]     # the lower lip ends in a fold
    colour = mix(colour, LIPS[form], 0.45 * (k < 1.84) * step(9.0, 4.0, d))
    return mix(colour, (150, 84, 80), 0.45 * (k < 1.10))


def paint_eye(form, attrs):
    """A golden ring round a dark blue pupil in a brownish iris, with one highlight."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    tones = {"male": [(226, 190, 150), (206, 160, 120), (158, 112, 90)], "female": [(222, 150, 90), (196, 112, 64), (134, 70, 46)],
             "young": [(255, 240, 206), (255, 196, 62), (255, 150, 40)]}[form]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], tones)
    colour = mix(colour, (250, 222, 140), 0.90 * (radius < 0.64))
    colour = np.where((radius < 0.48)[..., None], (18, 26, 44), colour)
    colour = np.where((radius > 0.90)[..., None], {"male": (112, 62, 60), "female": (84, 42, 34), "young": (246, 124, 40)}[form], colour)
    colour = np.where((np.maximum(np.abs(a + 0.34), np.abs(b - 0.38)) < 0.15)[..., None], (244, 248, 255), colour)
    return colour, radius <= 1.05


CAUDAL_BASE = {"male": (206, 116, 104), "female": (170, 70, 52), "young": YOUNG_BLACK}
THIN = 0.106    # half the width of a ray one texel thick


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


def paint_dorsal(form, m, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number, along = first + m.cell + m.across, m.along
    soft = step(11.0, 14.0, number)
    if form == "male":
        colour = ramp(along, [0.0, 0.40, 0.80, 1.0], [(222, 142, 122), (214, 138, 122), (180, 112, 108), (150, 92, 94)])
        colour = mix(colour, (140, 84, 88), 0.42 * soft * step(0.35, 0.9, along))
        ray, strength = np.array((132, 76, 76), float), 0.50
    else:
        colour = ramp(along, [0.0, 0.40, 0.80, 1.0], [(168, 86, 62), (186, 100, 74), (160, 80, 62), (116, 58, 48)])
        # the outer half of the soft part is nearly black, with a narrow pale hem
        colour = mix(colour, (66, 36, 36), 0.78 * soft * step(0.30, 0.65, along))
        colour = mix(colour, (208, 160, 140), 0.60 * soft * step(0.93, 0.97, along))
        ray, strength = np.array((96, 46, 38), float), 0.50
    colour = colour * (1 + 0.08 * (noise(number * 1.6, along * 5, 7) - 0.5) - 0.14 * step(0.14, 0.0, along))[..., None]
    colour = mix(colour, ray, strength * (m.ray < THIN))
    notch = np.interp(number, [0, 2, 9, 11, 12.5], [0.38, 0.38, 0.34, 0.24, 0.03])  # the membrane dips deeply behind each spine
    dip = np.where(m.across < 0.62, m.across / 0.62, (1 - m.across) / 0.38)
    return colour, m.inside & (along <= 1 - notch * dip)


def paint_anal(form, m):
    if form == "male":
        colour = ramp(m.along, [0.0, 0.40, 0.85, 1.0], [(236, 164, 142), (228, 146, 126), (188, 114, 106), (156, 96, 96)])
        ray = (150, 84, 80)
    else:
        colour = ramp(m.along, [0.0, 0.35, 0.70, 0.90, 1.0], [(214, 134, 104), (184, 100, 78), (84, 44, 42), (64, 36, 38), (64, 36, 38)])
        colour = mix(colour, (222, 184, 168), 0.75 * step(0.91, 0.95, m.along) * step(0.12, 0.3, m.position))
        ray = (110, 54, 46)
    colour = colour * (1 + 0.06 * (noise(m.position * 24, m.along * 5, 11) - 0.5) - 0.10 * step(0.12, 0.0, m.along))[..., None]
    colour = rays_of(m, colour, ray, THIN, 0.45, branch=0.6, first_spines=3)
    return colour, m.inside & (m.along <= 1 - np.where(m.cell < 3, 0.20, 0.04) * np.sin(np.pi * m.across))


def paint_caudal(form, m):
    outer = np.abs(m.position - 0.5) * 2
    if form == "male":
        colour = ramp(m.along, [0.0, 0.40, 0.80, 1.0], [CAUDAL_BASE[form], (214, 128, 118), (196, 118, 114), (166, 102, 104)])
        ray, strength = (136, 76, 80), 0.60
    else:
        colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [CAUDAL_BASE[form], (168, 72, 54), (124, 54, 46), (84, 42, 40)])
        colour = mix(colour, (206, 150, 132), 0.60 * step(0.955, 0.975, m.along))
        ray, strength = (92, 40, 36), 0.50
    colour = colour * (1 - 0.14 * step(0.82, 1.0, outer) + 0.08 * (noise(m.position * 30, m.along * 6, 12) - 0.5))[..., None]
    return rays_of(m, colour, ray, THIN * 1.15, strength, branch=0.42), m.inside & (m.along <= 1 - 0.015 * np.sin(np.pi * m.across))


def paint_pectoral(form, m):
    if form == "male":
        colour = ramp(m.along, [0.0, 0.18, 0.50, 0.80, 1.0], [(226, 122, 100), (230, 136, 112), (220, 138, 122), (192, 122, 116), (160, 102, 102)])
        ray = (158, 86, 80)
    else:
        colour = ramp(m.along, [0.0, 0.18, 0.55, 1.0], [(158, 78, 58), (168, 88, 67), (158, 86, 69), (122, 66, 56)])
        ray = (112, 54, 44)
    colour = mix(colour, ray, 0.50 * step(0.14, 0.02, m.position) * step(0.05, 0.35, m.along))
    return rays_of(m, colour, ray, THIN, 0.50, branch=0.5), m.inside & (m.along <= 1 - 0.045 * (1 - np.abs(2 * m.across - 1)))


def paint_pelvic(form, m):
    if form == "male":
        colour = ramp(m.along, [0.0, 0.4, 1.0], [(240, 172, 154), (234, 146, 124), (186, 108, 100)])
        ray = (156, 90, 84)
    else:
        colour = ramp(m.along, [0.0, 0.35, 0.70, 1.0], [(228, 164, 136), (200, 122, 96), (112, 58, 50), (76, 42, 40)])
        ray = (112, 58, 48)
    return rays_of(m, colour, ray, THIN, 0.45, first_spines=1), m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def young_black(m, ray=0.5):
    """The black fins of the young: a trace of paler rays keeps them from being a flat hole."""
    colour = YOUNG_BLACK * (1.10 - 0.16 * m.along + 0.20 * (noise(m.position * 24, m.along * 5, 63) - 0.5))[..., None]
    return rays_of(m, colour, (66, 52, 62), THIN, ray, branch=0.6)


def paint_young_dorsal(m, first):
    """Red with a dusky band in front, black behind the last spines, a white hem along all of it."""
    _, alpha = paint_dorsal("female", m, first)
    number = first + m.cell + m.across
    colour = ramp(m.along, [0.0, 0.45, 0.80, 1.0], [(206, 54, 32), (222, 66, 38), (120, 34, 30), (96, 30, 30)])
    colour = mix(colour, (120, 32, 26), 0.50 * (m.ray < THIN))
    colour = np.where((number + 1.2 * m.along > 11.6)[..., None], young_black(m), colour)
    return np.where((m.along > np.where(number > 11, 0.90, 0.86))[..., None], YOUNG_WHITE, colour), alpha


def paint_young_anal(m):
    colour = np.where((m.along < 0.16 - 0.10 * m.position)[..., None], (232, 84, 46), young_black(m))
    hem = (m.along > 0.90) | (m.cell + m.across < 1.6)      # the first spine is white too
    return np.where(hem[..., None], YOUNG_WHITE, colour), paint_anal("female", m)[1]


def paint_young_caudal(m):
    hem = (m.along > 0.945) | (np.abs(m.position - 0.5) > 0.472)
    return np.where(hem[..., None], YOUNG_WHITE, young_black(m)), paint_caudal("female", m)[1]


def paint_young_pectoral(m):
    """In life clear as glass with reddish rays. Nothing can be half transparent here, so it has the colour of the flank.
    It is trimmed too: at full length the resting fin would lie across the white line."""
    colour = ramp(m.along, [0.0, 0.10, 0.20, 0.60, 1.0], [(84, 24, 20), (110, 30, 22), (226, 74, 38), (240, 98, 54), (246, 126, 78)])
    alpha = m.inside & (m.along <= np.interp(m.position, [0.0, 0.5, 1.0], [0.56, 0.68, 0.84]) - 0.03 * (1 - np.abs(2 * m.across - 1)))
    return rays_of(m, colour, (188, 52, 30), THIN, 0.55, branch=0.4), alpha


def paint_young_pelvic(m):
    colour = np.where((m.along < 0.22)[..., None], (234, 92, 48), young_black(m))
    return np.where(((m.along > 0.88) | (m.position < 0.10))[..., None], YOUNG_WHITE, colour), paint_pelvic("female", m)[1]


YOUNG_FIN_PAINTERS = {"dorsal_1": lambda form, m: paint_young_dorsal(m, 0), "dorsal_2": lambda form, m: paint_young_dorsal(m, DORSAL_SPLIT - 1),
                      "anal": lambda form, m: paint_young_anal(m), "caudal": lambda form, m: paint_young_caudal(m),
                      "pectoral": lambda form, m: paint_young_pectoral(m), "pelvic": lambda form, m: paint_young_pelvic(m)}
FIN_PAINTERS = {"dorsal_1": lambda form, m: paint_dorsal(form, m, 0), "dorsal_2": lambda form, m: paint_dorsal(form, m, DORSAL_SPLIT - 1),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"male": (("mouth", (150, 78, 76)), ("gills", (128, 66, 62)), ("crease", (190, 122, 114)), ("teeth", (255, 250, 228))),
         "female": (("mouth", (136, 68, 62)), ("gills", (84, 42, 34)), ("crease", (164, 98, 76)), ("teeth", (255, 248, 222))),
         "young": (("mouth", (150, 62, 44)), ("gills", (110, 28, 20)), ("crease", (184, 52, 30)), ("teeth", (255, 248, 222)))}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    painters = [("skin", lambda mask, attrs: paint_skin(form, mask, attrs)), ("jaw", lambda mask, attrs: paint_jaw(form, attrs))]
    if form == "male":
        painters += [("brow", lambda mask, attrs: paint_brow(attrs)), ("chin", lambda mask, attrs: paint_chin(attrs))]
    for name, painter in painters:
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in PLAIN[form]:
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    alpha &= ~SKIN_CUT
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(form, attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in (YOUNG_FIN_PAINTERS if form == "young" else FIN_PAINTERS).items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(form, paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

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

    def fold(clip, spiny, below):
        """Lowers the dorsal and anal fins to the given shares of their height."""
        clip.hold("dorsal_fin_1", "scale", (1, spiny, 1))
        # the hind part shrinks towards a lower pivot: this share brings the ray the two parts share to one height
        tip = dorsal_rays()[DORSAL_SPLIT][1][1]
        soft = (DORSAL_1_PIVOT[1] + (tip - DORSAL_1_PIVOT[1]) * spiny - DORSAL_2_PIVOT[1]) / (tip - DORSAL_2_PIVOT[1])
        clip.hold("dorsal_fin_2", "scale", (1, round(float(soft), 3), 1))
        clip.hold("anal_fin", "scale", (1, below, 1))

    # Hovering: the pectoral fins row slowly, one a little after the other; the tail only sways, the fish breathes.
    idle = animkit.Clip(3.0, 60)
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.3, 50), ("tail", 2.2, 100), ("caudal_fin", 3.6, 150)])
    paddle(idle, 3, 46, 22, 18, lift=-2, offset=60)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.7 lengths a second: the heavy fish rows with its broad pectoral fins, 1.6 strokes a second, each
    # lifting it a hair, while a faint wave of the same beat runs through the trailing hind body.
    swim = animkit.Clip(1.25, 40)
    animkit.yaw_wave(swim, [("body", -0.6, 0), ("rear", 2.2, 60), ("tail", 3.8, 115), ("caudal_fin", 5.4, 175)], cycles=2)
    paddle(swim, 2, 58, 38, 24, lift=2)
    swim.track("root", "position", lambda phase: (0, -0.030 * animkit.sine(phase, 2, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (12, sign * 4, sign * 4))
    fold(swim, 0.50, 0.80)
    clips["swim"] = swim

    # Fleeing: now the tail drives, the dorsal fin lies in its groove, paired fins are pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 10.5, 55), ("tail", 15.0, 112), ("caudal_fin", 18.0, 172)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.17, -0.10, 1), (-0.04, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (16, sign * 9, sign * 6))
    fold(dart, 0.15, 0.45)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and slap
    # back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank rests on the
    # ground, and lifts a little whenever the fish arches.
    flop = animkit.Clip(1.3, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    lying = 8.1 * UNIT - (GROUND + 15.7 * UNIT)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, lying + 0.45 * max(0.0, -curl(phase)) + 0.15 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 11), ("rear", -17), ("tail", -19), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side in ("right", "left"):
        flop.rotate(f"pectoral_{side}", lambda phase, s=side: fin_turn(s, (0.17 + 0.35 * max(0.0, curl(phase)) if s == "right" else 0.02, -0.10, 1), (-0.05, 1, 0)))
    fold(flop, 0.55, 0.8)
    clips["flop"] = flop
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    names = sorted({face.island for face in faces})
    for index, name in enumerate(names):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.2)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for colour_form, file in TEXTURES.items():
        picture = layout_picture(fish) if args.layout else paint(colour_form, fish, fin_parts)
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *picture)
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.floor(every.min(axis=0)), np.ceil(every.max(axis=0)))
        check_layout(fish)
