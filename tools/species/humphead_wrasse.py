"""Humphead wrasse or Napoleonfish (Cheilinus undulatus): model, textures and animations.

    python tools/species/humphead_wrasse.py            writes the asset files, with a second texture for the young
    python tools/species/humphead_wrasse.py --layout   writes a texture that shows the layout instead

An adult of 120 cm total length at real size: 16 units to the block, so 19.2 units from the lower lip to the
edge of the tail fin. Everything below is given in hundredths of that length, as measured from the photographs:
`d` behind the tip of the lower lip, `y` above the lowest point of the belly, `x` from the middle. Only the
finished model is brought to size, by `place`. The outline follows an adult with a moderate hump seen exactly
from the side, corrected by three others; the width comes from a fish that faces the camera. Fin counts are the
species' usual ones (D IX,10; A III,8). Males and females look alike.

The fish is known by its fine lines: a maze on the head, combs of dark spindles on the scales. On the living
animal the finest are a millimetre wide. Here the maze keeps its real spacing, of about seven texels, and the
combs are reduced to the one strong bar and the one thin line of each scale, so that they do not flicker.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json

NAME = "humphead_wrasse"
WIDTH, HEIGHT = 512, 512
UNIT = 0.192        # units in one hundredth of the length
GROUND = 1.08       # height of the belly in units: the pelvic fins reach down to about 0
DENSITY = 5.6       # texels per hundredth: a texel is about two millimetres of fish
EYE_DENSITY = 8.0
AXIS = 15.3         # height of the middle of the tail stalk


def place(point):
    """From hundredths of the length to the units of the model."""
    x, y, d = point
    return x * UNIT, GROUND + y * UNIT, (d - 50) * UNIT


# Outline of head and trunk: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 16.4, 10.4, 2.6),
    (1.2, 17.6, 9.2, 3.3),
    (3.2, 19.1, 7.7, 4.6),
    (5.4, 20.6, 6.5, 5.6),
    (7.6, 22.1, 5.5, 6.2),
    (10.5, 24.1, 4.3, 6.8),
    (12.6, 25.9, 3.6, 7.1),
    (13.2, 28.0, 3.4, 7.2),
    (14.0, 30.2, 3.2, 7.3),
    (16.6, 32.3, 2.6, 7.5),
    (20.5, 33.5, 1.9, 7.8),
    (26.0, 34.5, 1.1, 8.1),
    (31.0, 35.2, 0.5, 8.3),
    (37.0, 35.8, 0.1, 8.4),
    (42.0, 36.0, 0.0, 8.3),
    (47.0, 35.6, 0.0, 8.0),
    (52.0, 34.4, 0.2, 7.4),
    (58.0, 31.9, 0.9, 6.5),
    (62.0, 29.7, 2.2, 5.7),
    (66.0, 27.3, 4.0, 5.0),
    (71.0, 24.6, 6.1, 4.1),
    (75.0, 23.2, 7.4, 3.5),
    (80.0, 22.6, 8.1, 2.8),
    (85.5, 22.8, 7.9, 2.1),
    (88.5, 23.0, 7.7, 1.6),
])
MOUTH_CORNER = 7.6
JOINTS = (52.0, 72.0, 85.5)       # body | rear | tail | caudal fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back. The head is a wedge, narrow at the hump and broad at the jaws; the
# trunk a thick oval, eight facets a side.
HEAD_SHAPE = [(0.27, 0.018), (0.46, 0.085), (0.65, 0.23), (0.87, 0.42), (1.00, 0.63), (0.90, 0.83), (0.54, 0.96)]
BODY_SHAPE = [(0.35, 0.026), (0.65, 0.105), (0.88, 0.25), (0.985, 0.41), (1.00, 0.57), (0.90, 0.76), (0.57, 0.935)]
TAIL_SHAPE = [(0.38, 0.030), (0.70, 0.120), (0.91, 0.26), (0.995, 0.41), (1.00, 0.55), (0.91, 0.73), (0.60, 0.91)]
POINTS = 9      # of a half ring
LIP = 5         # index of the point that ends at the mouth; the texture is anchored there
STEP = (0.0, 0.0, 0.0, 0.25, 0.62, 0.70, 0.62, 0.34, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the line where the jaws meet: it slants down to the corners, which makes the sullen face."""
    return 14.7 - d * 3.1 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin(d, w, low):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    m = mouth(d)
    return [(w, m, d), (0.92 * w, low + 0.42 * (m - low), d), (0.56 * w, low + 0.09 * (m - low), d), (0, low, d)]


def bow(ring, w, depth):
    """Draws the sides of a ring back, so that the front of the mouth is round when seen from above."""
    ring = np.asarray(ring, float)
    ring[:, 2] += depth * (ring[:, 0] / w) ** 2
    return ring


def snout(d, depth, shape):
    """Half ring of the upper jaw: it ends at the mouth, and its last four points are the palate."""
    w, m = half_width(d), mouth(d)
    rise = top(d) - m
    return bow([(0, top(d), d), *((fx * w, m + fy * rise, d) for fx, fy in shape), (w, m, d),
                (0.6 * w, m - 0.04, d), (0.3 * w, m - 0.06, d), (0, m - 0.06, d)], w, depth)


GILL_SWEEP = [26.6, 26.8, 27.6, 28.8, 28.4, 24.8, 21.0, 17.6, 15.6]  # the rear edge of the gill cover slants far forward below


def rings():
    corner = section([8.6, 8.6, 8.4, 8.0, 7.7, *[MOUTH_CORNER] * 4], [(0.36, 0.022), (0.62, 0.11), (0.82, 0.27), (0.95, 0.44), (1, 0), (1, 0), (1, 0)])
    corner[LIP:] = chin(MOUTH_CORNER, half_width(MOUTH_CORNER), bot(MOUTH_CORNER))
    gill = section(GILL_SWEEP, [(0.33, 0.024), (0.61, 0.10), (0.84, 0.24), (0.965, 0.41), (1.0, 0.595), (0.90, 0.79), (0.55, 0.945)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.12)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 1.04
    fan[:, 2] += (1.2, 1.7, 2.2, 2.6, 2.8, 2.8, 2.6, 2.0, 1.2)
    return [
        snout(1.2, 1.7, [(0.38, 0.95), (0.68, 0.80), (0.88, 0.55), (0.98, 0.27)]),
        snout(3.2, 1.3, [(0.36, 0.96), (0.64, 0.83), (0.85, 0.60), (0.97, 0.30)]),
        snout(5.4, 0.6, [(0.36, 0.96), (0.62, 0.85), (0.83, 0.63), (0.96, 0.33)]),
        corner,
        # the profile breaks here: below lies the straight snout, above the hump
        section([12.6, 12.6, 12.5, 12.2, 11.8, 11.4, 10.9, 10.2, 9.8], HEAD_SHAPE),
        section([14.0, 14.1, 14.4, 15.0, 14.8, 14.0, 12.9, 11.6, 10.8], HEAD_SHAPE),
        section([16.6, 16.7, 17.1, 18.2, 18.2, 17.0, 15.3, 13.1, 12.0], HEAD_SHAPE),
        section([20.4, 20.6, 21.2, 22.4, 22.4, 20.4, 17.8, 15.0, 13.6], HEAD_SHAPE),
        gill,
        shoulder,
        section([36.0, 36.0, 36.4, 37.0, 37.0, 35.6, 33.6, 31.4, 30.0], BODY_SHAPE),
        section([44.0, 44.0, 44.2, 44.6, 44.6, 44.0, 43.0, 42.0, 41.4], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(59.0, BODY_SHAPE),
        section(65.5, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(78.5, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 8, 12, 15, 17
EYE = dict(d=14.9, y=24.9, radius=1.2)
EYE_NORMAL = (0.93, 0.22, -0.29)
EYE_RIM = 1.62  # the eye stands on a low cone of skin that reaches this far beyond it
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 2), "dorsal_2": (2, 250), "dorsal_1": (2, 346), "anal": (2, 398), "caudal": (240, 250), "pectoral": (240, 412), "pelvic": (340, 250),
          "jaw": (340, 278), "lip_upper": (390, 300), "lip_lower": (390, 340), "eye": (390, 390), "mouth": (440, 390), "gills": (440, 400), "crease": (440, 410), "stalk": (440, 420)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


# ---------------------------------------------------------------------------------------------
# Lips: two thick rolls that run round the mouth. Each is a strip along a path, `out` from the jaw and up.

LIP_PATH = [(0.0, 1.9), (1.8, 2.15), (3.5, 3.3), (5.0, 5.2), (6.05, 7.2), (6.5, 9.2)]   # half breadth and length, from the middle to behind the corner
LIP_OUT = [(0.0, -1.0), (0.42, -0.90), (0.80, -0.60), (0.92, -0.38), (0.98, -0.2), (1.0, 0.0)]
# For every place of the path: how far the roll stands out, and its height.
UPPER_OUT, UPPER_HIGH = (1.45, 1.42, 1.25, 1.05, 0.78, 0.12), (2.9, 2.9, 2.8, 2.6, 2.0, 0.7)
LOWER_OUT, LOWER_HIGH = (1.90, 1.84, 1.55, 1.20, 0.84, 0.12), (4.6, 4.5, 4.1, 3.5, 2.5, 0.7)
UPPER_ROLL = [(-0.30, 0.0), (0.50, 0.0), (0.93, 0.20), (1.0, 0.52), (0.66, 0.84), (-0.45, 1.0)]   # shares of the two, from the mouth to the face
LOWER_ROLL = [(-0.30, 0.02), (0.52, 0.02), (0.95, 0.18), (1.0, 0.48), (0.62, 0.82), (-0.75, 1.10)]


def lip_grid(outs, highs, roll, sign):
    """Points [place on the path][place on the roll] of the right half of a lip."""
    grid = []
    for (x, d), (ox, od), out, high in zip(LIP_PATH, LIP_OUT, outs, highs):
        grid.append([(x + ox * out * a if x else 0.0, mouth(d) + sign * high * b, d + od * out * a) for a, b in roll])
    return np.array(grid)


def unrolled(grid):
    """Texture coordinates of a strip, in hundredths: along its bulge and across it."""
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(grid[:, 3], axis=0), axis=1))])
    across = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(grid[1], axis=0), axis=1))])
    return np.array([[(a, b) for b in across] for a in along])


# ---------------------------------------------------------------------------------------------
# Fins.

DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 33.5, 74.5, 53.0, 71.0
DORSAL_RAYS = 19                # IX,10
SPINES = 9
DORSAL_SPLIT = 7                # this spine ends the front part of the fin and begins the rear part


def dorsal_rays():
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    # low spines, then soft rays that lean ever further back to the point of the lobe
    tips = [(35.4, 37.3), (38.6, 38.3), (41.8, 38.9), (44.8, 39.2), (47.8, 39.3), (50.8, 39.2), (53.8, 38.8), (56.8, 38.3),
            (60.0, 37.7), (63.2, 37.1), (66.4, 36.5), (69.6, 35.8), (73.0, 34.9), (76.4, 33.8), (80.0, 32.3), (84.2, 30.4), (89.2, 27.9), (85.0, 26.0), (80.0, 24.7)]
    return [((d, float(top(d))), tip) for d, tip in zip(bases, tips)]


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal = dorsal_rays()
    bases = np.concatenate([[ANAL_START, ANAL_START + 1.5, ANAL_START + 3.0], np.linspace(ANAL_START + 4.6, ANAL_END, 8)])
    tips = [(55.6, -1.6), (58.4, -2.8), (61.6, -3.7), (65.4, -4.2), (69.6, -4.3), (74.2, -3.8), (79.2, -2.8), (84.4, -1.4), (90.2, 0.6), (85.2, 2.6), (79.4, 4.6)]
    anal = [((d, float(bot(d))), tip) for d, tip in zip(bases, tips)]

    # Tail fin: a broad fan with rounded corners and a gently rounded edge.
    spread = np.linspace(-1, 1, 15)
    tips = np.interp(np.abs(spread), [0, 0.29, 0.57, 0.72, 0.86, 1.0], [100.0, 99.7, 98.7, 97.4, 94.9, 90.8])
    heights = np.sign(spread) * np.interp(np.abs(spread), [0, 0.29, 0.57, 0.72, 0.86, 1.0], [0, 4.4, 8.8, 11.1, 12.9, 11.5])
    caudal = [((86.6, AXIS + 6.9 * t), (tip, AXIS + height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a short, broad wing.
    pectoral = []
    for t in np.linspace(1, -1, 12):
        length = np.interp(t, [-1, -0.7, -0.3, 0.2, 0.6, 0.85, 1], [7.6, 9.4, 11.8, 14.0, 15.3, 15.6, 15.0])
        angle = np.radians(-6 + 30 * t)
        base = np.array([0.35 * t, 2.1 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(17.4, 1.6), (15.0, -0.4), (12.4, -2.0), (9.8, -3.2), (7.4, -3.9), (5.4, -4.0)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.5, -1.5, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 1, 4, 7], pad=0.35, embed=2.6),  # deep, as the simple skin seen from afar lies lower
        # it begins one ray early, under the front part: folded, the two parts sink by different shares and would gape
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT - 1:], [0, 3, 6, 8, 10, 11, 12], pad=0.35, embed=1.3),
        "anal": Fin(anal, [0, 2, 4, 6, 8, 9, 10], pad=0.35, embed=1.3),
        "caudal": Fin(caudal, [0, 1, 3, 5, 7, 9, 11, 13, 14], pad=0.35, embed=2.0),
        "pectoral": Fin(pectoral, [0, 2, 5, 8, 11], pad=0.35, embed=1.5),
        "pelvic": Fin(pelvic, [0, 1, 3, 5], pad=0.35, embed=1.5),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fin_axes(along, across):
    """Two unit vectors at right angles: the fin's direction, and the direction across it nearest to `across`."""
    along = unit(along)
    return along, unit(np.asarray(across, float) - along * np.dot(along, across))


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([7.55, 13.0, 27.2])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, 0.04, 0.90], [-0.06, 1, 0.0])
PELVIC_ORIGIN = np.array([2.3, 1.0, 30.0])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.20, -0.34, 0.92], [0.80, 0.55, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 34.6, 42.0)
DORSAL_2_PIVOT = (0, float(top(DORSAL_END)) - 0.7, DORSAL_END)
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.7, ANAL_END)
SKIN_CORNER = np.zeros(2)  # set by build(): what to add to a coordinate of the unrolled skin
SKIN_CUT = np.zeros((HEIGHT, WIDTH), bool)  # set by cut_stalk(): texels of the skin that are cut away


def surface_x(loft, y, d):
    """Half breadth of the head at a place seen from the side."""
    for i in range(CORNER_RING, GILL_RING):
        for k in range(POINTS - 1):
            quad = [loft.rings[a][b] for a, b in ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1))]
            s, t = paintkit.inverse_bilinear(np.array([d]), np.array([y]), *[(p[2], p[1]) for p in quad])
            if 0 <= s[0] <= 1 and 0 <= t[0] <= 1:
                a, b, c, e = (p[0] for p in quad)
                return float(a + s[0] * (b - a) + t[0] * (e - a) + s[0] * t[0] * (a - b + c - e))
    raise ValueError("this place is not on the head")


def fold_at(face, corner):
    """Turns the order of a quad's corners so that it is split into triangles through the given one."""
    first = min(range(4), key=lambda i: np.linalg.norm(np.subtract(face.points[i], corner)))
    face.points, face.uvs = face.points[first:] + face.points[:first], face.uvs[first:] + face.uvs[:first]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, 17.0, 50))
    body = model.bone("body", "root", (0, 17.0, 36))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 10.8, 9.0))
    model.bone("dorsal_fin_1", "body", DORSAL_1_PIVOT)
    model.bone("dorsal_fin_2", "rear", DORSAL_2_PIVOT)
    model.bone("anal_fin", "rear", ANAL_PIVOT)
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=LIP)
    low, _ = loft.bounds()
    corner = np.array(LAYOUT["skin"]) - low
    SKIN_CORNER[:] = corner

    def patch(name):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring; one height for all could turn faces of a low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= LIP:            # palate and back of the mouth
            # the back wall runs a little inside the lower jaw, and folds inwards, so that it never shows through it
            points = [p if ring < CORNER_RING or j == LIP else p * (0.86, 1, 1) + (0, 0.7, 0) for p, (*_, j, ring, _) in zip(points, attrs)]
            wall = mesh.add(points, patch("mouth"), inside=(0, 17.0, 3.0), island="mouth")
            if wall and len(wall.points) == 4:
                fold_at(wall, points[1])
        elif i == GILL_RING and k > 1:  # the step under the edge of the gill cover, in its own shadow; on the nape there is none
            name = "gills" if 3 <= k <= 6 else "crease"
            mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout, most of it behind the upper lip.
    tip = loft.rings[0]
    front = [loft.flat[0][min(j, LIP)] + corner + (1, 0) for j in range(POINTS)]   # the palate has no skin to show
    for side in (1, -1):
        for corners in ((0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 7), (0, 7, 8)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [front[j] for j in corners], outward=(0, 0, -1), island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 3.6), (FIRST_TAIL, tail, 2.6), (FIRST_CAUDAL, caudal, 1.8)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.80, 0.92, 1) + centre - (0, 0, depth), ring], DENSITY, anchor=LIP)
        for _, k, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The skin over the tail fin ends ragged: a wall behind it keeps one from looking into the fish.
    ring = loft.rings[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) + (0, 0, 0.25) for j, side in corners], patch("stalk"), outward=(0, 0, 1), island="stalk")

    # Lower jaw: a deep, rounded wedge of its own, so that the mouth can open.
    def jaw_ring(d, w, low, depth, tongue=0.5):
        lip, *below = chin(d, w, low)
        return bow([(0, lip[1] - tongue, d), (lip[0], lip[1] - 0.04, d), *below], w, depth)
    lower = Loft([jaw_ring(1.7, 2.6, 10.9, 1.6, tongue=0.06), jaw_ring(3.0, 4.1, 8.3, 1.3), jaw_ring(5.2, 5.4, 6.6, 0.6),
                  jaw_ring(MOUTH_CORNER + 0.2, half_width(MOUTH_CORNER) * 1.02, bot(MOUTH_CORNER) - 0.1, 0.0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    jaw_corner = np.array(LAYOUT["jaw"]) + 1 - lower.bounds()[0]
    for i, k, side, points, flat, attrs in lower.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + jaw_corner for uv in flat], inside=(0, 11.0, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4])):
        jaw.add([lower.rings[0][j] * (side, 1, 1) for j in corners], [lower.flat[0][max(j, 1)] + jaw_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", mirrored=True)

    # The lips.
    coarse = {}
    for name, mesh, outs, highs, roll, sign in (("lip_upper", body, UPPER_OUT, UPPER_HIGH, UPPER_ROLL, 1), ("lip_lower", jaw, LOWER_OUT, LOWER_HIGH, LOWER_ROLL, -1)):
        grid = lip_grid(outs, highs, roll, sign)
        flat = unrolled(grid) * DENSITY + LAYOUT[name] + 1

        def add_lip(target, places, across, borrowed, name=name, grid=grid, flat=flat, highs=highs, sign=sign):
            for a, b in zip(places, places[1:]):
                for j, m in zip(across, across[1:]):
                    corners = [(a, j), (b, j), (b, m), (a, m)]
                    heart = grid[[a, b], 0].mean(axis=0) + (0, sign * np.mean([highs[a], highs[b]]) * 0.45, 0) - (0.6 * grid[[a, b], 0, 0].mean() / 6, 0, 0)
                    heart[2] += 1.0
                    for side in (1, -1):
                        target.add([grid[p, q] * (side, 1, 1) for p, q in corners], [flat[p, q] for p, q in corners], inside=heart * (side, 1, 1), island=name,
                                   attrs=[(*grid[p, q], q, p) for p, q in corners], mirrored=borrowed or side < 0)
        add_lip(mesh, range(len(LIP_PATH)), range(len(roll)), False)
        coarse[name] = add_lip

    # Eyes: they stand out from the head, each on a low cone of skin.
    normal = unit(EYE_NORMAL)
    spot = np.array([surface_x(loft, EYE["y"], EYE["d"]), EYE["y"], EYE["d"]])
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.40) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.84, a, 0.75) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], inside=(spot - 3 * normal) * flip, island="eye",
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
                  mouth=CORNER_RING, lip=LIP, eye=[eye_point(EYE["radius"] * 1.1, a, 0.55)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",),
                  tolerance=0.0175)
    # Without its lips the fish would not be itself, even from afar.
    for name, add_lip in coarse.items():
        add_lip(model.far["body"], (0, 2, 5), (1, 3, 5), True)

    # Everything is in place: from hundredths of the length to units.
    faces = {id(face): face for face in [*model.faces(), *(face for mesh in model.far.values() for face in mesh.faces)]}
    for face in faces.values():
        face.points = [place(point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = place(bone.pivot)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and
# more saturated than they are to appear. `h` is the height on the side of the fish as a share of its
# depth there: 0 on the back, 1 on the belly.

ramp, mix, step, noise, polyline_distance = paintkit.ramp, paintkit.mix, paintkit.step, paintkit.noise, paintkit.polyline_distance

BLUE, DEEP_BLUE, MAZE = np.array((92, 158, 172), float), np.array((66, 128, 148), float), np.array((190, 142, 78), float)
OCHRE, PALE_BLUE, LINE = np.array((186, 156, 74), float), np.array((150, 206, 212), float), np.array((34, 44, 44), float)
YELLOW, RIM = np.array((214, 180, 84), float), np.array((250, 240, 170), float)
PREOPERCLE = [(20.6, 23.5), (20.2, 19.0), (18.8, 15.0), (16.2, 11.0), (12.6, 7.6), (9.6, 6.6)]  # its edge, downwards
EYE_LINES = [[(16.6, 25.2), (18.6, 25.0), (20.6, 25.4), (22.4, 26.3), (23.6, 27.2)], [(16.4, 23.9), (18.4, 23.3), (20.6, 23.3), (22.8, 24.0), (24.4, 25.0)]]
SNOUT_LINES = [[(13.6, 23.7), (12.2, 21.9), (10.9, 19.6), (10.0, 17.2)], [(13.1, 24.7), (11.4, 23.0), (9.4, 21.2)]]
BAR_COLUMN, BAR_ROW = 12.2, 25.0    # texels: a dark spindle for each scale, 22 or so from the gill cover to the tail fin

FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.88, 0.93, 0.99, 1.04, 1.03, 0.98, 0.93, 0.95, 0.97])


def share(d, y):
    return np.clip((top(d) - y) / (top(d) - bot(d)), 0, 1)


def labyrinth(period, seed, rounds=7, sharp=0.34):
    """A maze of lines of even breadth, -1..1, over the whole texture: what grows when each texel takes after its near
    neighbours and against those half a period off, as pigment cells do."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    field = paintkit.cell_random(xs, ys, seed) - 0.5
    pitch = np.hypot(np.fft.fftfreq(HEIGHT)[:, None], np.fft.fftfreq(WIDTH)[None, :]) * period
    ring = np.exp(-((pitch - 1) / sharp) ** 2)
    for _ in range(rounds):
        field = np.real(np.fft.ifft2(np.fft.fft2(field) * ring))
        field = np.tanh(2.0 * field / field.std())
    return field


def combs(xs, ys, d):
    """The scales' dark bars: upright spindles in columns that wander a little, those of one column between those of the
    next. Returns the strength of the bars and of the thin line half way between two columns."""
    u = xs / BAR_COLUMN + 0.42 * (noise(xs / 30, ys / 17, 21) - 0.5) + 0.22 * (noise(xs / 11, ys / 8, 22) - 0.5) + 0.0045 * (ys - 120)
    column = np.floor(u)
    f = u - column - 0.5
    v = ys / BAR_ROW + 0.5 * (column % 2) + 0.35 * paintkit.cell_random(column, 0, 23) + 0.25 * (noise(ys / 20, column * 3.7, 24) - 0.5)
    chance = paintkit.cell_random(column, np.floor(v), 25)
    s = np.abs(v - np.floor(v) - 0.5) * 2
    size = np.interp(d, [36.0, 46.0, 58.0, 76.0, 85.0], [0.55, 0.9, 1.15, 1.0, 0.8])
    half = 0.35 + (1.25 + 0.7 * chance) * (1 - s ** 2) * size
    bar = step(half + 0.55, half - 0.35, np.abs(f) * BAR_COLUMN)
    thin = step(1.15, 0.35, (0.5 - np.abs(f)) * BAR_COLUMN)
    return bar, thin


def cut_stalk(mask, y, ring):
    """Cuts the end of the stalk into a ragged edge over the fin, and returns how far it has run out there."""
    into = step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
    SKIN_CUT[:] = (into > 0.35 + 0.55 * paintkit.cell_random(np.floor(y * 1.3), 0, 24)) & mask
    return into


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    h = share(d, y)
    # olive on the back, green turquoise on the flank, a breath of rose on breast and belly
    colour = ramp(h, [0.0, 0.12, 0.30, 0.52, 0.74, 0.90, 1.0], [(122, 130, 90), (140, 156, 108), (166, 198, 152), (180, 222, 190), (190, 228, 206), (214, 228, 216), (222, 222, 210)])
    colour = mix(colour, (238, 214, 206), 0.50 * step(0.62, 0.90, h) * step(50.0, 36.0, d))
    colour = mix(colour, (164, 172, 122), 0.45 * step(62.0, 84.0, d))
    colour *= (1 + 0.10 * (noise(d / 5, h * 5, 1) - 0.5))[..., None]

    # the combs, fading out towards breast, belly and nape
    bar, thin = combs(xs + 0.5, ys + 0.5, d)
    start = np.interp(h, [0.0, 0.25, 0.6, 1.0], [40.0, 35.0, 37.0, 48.0])
    there = step(start - 2.0, start + 9.0, d) * step(1.0, 0.86, h) * step(0.0, 0.07, h)
    colour = mix(colour, (228, 242, 206), 0.32 * there * (1 - bar) * (1 - thin))
    colour = mix(colour, (112, 130, 96), 0.42 * there * thin * (1 - bar))
    colour = mix(colour, ramp(h, [0.0, 0.35, 1.0], [(52, 58, 44), (52, 78, 68), (62, 88, 82)]), 0.86 * there * bar)

    # large plain scales on the shoulder and the breast: only their hind edges show
    plain = (1 - there) * step(26.0, 30.0, d)
    column, row = xs / 13.0, ys / 13.0
    shift = 0.5 * (np.floor(row) % 2)
    fx, fy = (column + shift) % 1 - 0.5, row % 1 - 0.5
    arc = np.abs(fx - 0.34 + 1.3 * fy * fy) * 13.0
    colour *= (1 - 0.13 * plain * step(1.5, 0.4, arc) * 0.8)[..., None]
    colour *= (1 + 0.09 * plain * (paintkit.cell_random(np.floor(column + shift - 0.34), np.floor(row), 5) - 0.5))[..., None]

    # yellow skin with a fine dark maze round the root of the pectoral fin and up the edge of the gill cover
    edge = ring - GILL_RING - 1
    warm = np.maximum(step(5.6, 2.2, np.hypot((d - 28.6) / 1.0, (y - 14.2) / 1.25)), step(0.75, 0.10, edge) * step(9.5, 13.0, y) * step(26.5, 22.5, y))
    colour = mix(colour, YELLOW, 0.72 * warm)
    colour = mix(colour, (104, 88, 44), 0.55 * warm * step(-0.1, 0.35, labyrinth(5.6, 31)))
    colour = mix(colour, (222, 146, 84), 0.70 * step(2.6, 1.2, np.hypot((d - 27.6) / 1.0, (y - 13.0) / 1.2)))

    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.20 * (t < 0.018) * (d > DORSAL_START) * (d < DORSAL_END + 1) - 0.16 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 1))[..., None]
    # the stalk runs out over the bases of the fin's rays
    into = cut_stalk(mask, y, ring)
    colour = mix(colour, CAUDAL_BASE, 0.85 * step(0.0, 0.7, into))
    colour *= (1 - 0.18 * into * step(0.42, 0.12, t))[..., None]
    # shadow under the edge of the gill cover
    colour *= (1 - 0.34 * step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 2.8) * (k < 7.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(y, d, k, ring, t, h, xs, ys, colour), colour)


def paint_head(y, d, k, ring, t, h, xs, ys, trunk):
    """Blue-green, with an orange maze that is bold on the snout and dissolves into flecks on the cheek; above it the
    ochre hump, on which the blue breaks up into drops."""
    head = ramp(h, [0.0, 0.25, 0.50, 0.75, 1.0], [(82, 128, 126), (80, 144, 158), (100, 168, 184), (136, 196, 204), (180, 208, 206)])
    head *= (1 + 0.08 * (noise(d / 3, y / 3, 41) - 0.5))[..., None]

    # the maze: its lines grow thin away from the snout, until only flecks are left
    maze = labyrinth(6.8, 7)
    reach = np.clip(1 - np.maximum(np.maximum(d - 11.5, 0) / 13.0, 0) - np.maximum(15.0 - y, 0) / 8.0, 0, 1)
    level = np.interp(reach, [0.0, 0.35, 1.0], [0.95, 0.40, 0.05])
    head = mix(head, MAZE, np.interp(reach, [0.0, 0.25, 0.7, 1.0], [0.0, 0.24, 0.46, 0.68]) * step(level - 0.15, level + 0.30, maze))

    # the hump: ochre above, olive behind; blue lines climb up its front, blue drops lie on its side
    border = np.interp(d, [11.0, 13.0, 15.5, 19.0, 23.0, 27.0], [25.0, 26.2, 27.4, 27.4, 26.4, 25.0]) + 1.6 * (noise(d / 2.2, y / 2.2, 42) - 0.5)
    hump = step(border - 0.9, border + 0.9, y)
    ochre = ramp(d, [12.0, 17.0, 22.0, 27.0], [(196, 158, 74), (184, 156, 78), (152, 146, 86), (128, 138, 92)]) * np.interp(h, [0.0, 0.25], [1.0, 1.10])[..., None]
    head = mix(head, ochre, 0.94 * hump)
    climb = hump * step(20.0, 16.0, d) * step(border + 4.2, border + 0.5, y)
    head = mix(head, PALE_BLUE, 0.62 * climb * step(0.05, 0.45, labyrinth(8.5, 12)))
    cell = 9.0
    cx, cy = np.floor(xs / cell), np.floor(ys / cell)
    px, py = (cx + 0.3 + 0.4 * paintkit.cell_random(cx, cy, 13)) * cell, (cy + 0.3 + 0.4 * paintkit.cell_random(cx, cy, 14)) * cell
    drop = (np.hypot((xs + 0.5 - px) * 0.8, ys + 0.5 - py) < 0.8 + 1.0 * paintkit.cell_random(cx, cy, 15)) & (paintkit.cell_random(cx, cy, 16) < 0.62)
    head = mix(head, PALE_BLUE, 0.72 * hump * drop * step(15.0, 16.5, d) * step(25.0, 22.5, d) * (1 - climb) * step(0.02, 0.05, h))

    # the nape passes into the trunk
    head = mix(head, trunk, step(23.0, 28.0, d + 1.5 * (noise(d / 1.6, y / 1.6, 43) - 0.5)) * step(20.5, 23.5, y))
    head *= np.interp(t, *FORM)[..., None]

    head = head_form(head, d, y, k, ring)
    head = mix(head, (158, 204, 208), 0.35 * (ring > GILL_RING - 0.34) * (ring < GILL_RING - 0.16) * (k > 3.2) * (k < 7.2))

    # Lines of the eye: two run back, black with a pale border; dusky streaks slant down to the snout.
    for index, line in enumerate(EYE_LINES):
        away, _ = polyline_distance(d, y, line)
        head = mix(head, PALE_BLUE, 0.45 * step(0.62, 0.45, away))
        head = mix(head, LINE, 0.95 * step(0.31, 0.20, away))
    for line, breadth, strength in zip(SNOUT_LINES, (0.62, 0.36), (0.66, 0.42)):
        away, along = polyline_distance(d, y, line)
        head = mix(head, (44, 62, 72), strength * step(1.0, 0.45, away / (breadth * np.interp(along, [0, 0.4, 1], [0.8, 1.0, 0.45]))))
    # a soft hollow round the eye, and two nostrils before it
    head *= (1 - 0.22 * step(2.9, 1.9, np.hypot(d - EYE["d"], y - EYE["y"])))[..., None]
    for spot_d, spot_y in ((11.0, 21.9), (11.9, 22.7)):
        head = mix(head, (26, 40, 48), 0.75 * (np.hypot(d - spot_d, y - spot_y) < 0.27))

    return mouth_lines(head, d, y)


def head_form(head, d, y, k, ring):
    """The cheek bulges and falls away to the preopercle, whose edge is a fold; the gill cover is a low cushion."""
    edge, _ = polyline_distance(d, y, PREOPERCLE)
    ahead = d < np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    lateral = (y < 23.5) & (k < 7.6)
    head *= (1 + 0.11 * np.clip(1 - np.hypot(d - 14.5, (y - 15.5) * 1.1) / 6.0, 0, 1) - 0.14 * lateral * ahead * step(1.6, 0.2, edge))[..., None]
    head *= (1 - 0.22 * lateral * (edge < 0.17))[..., None]
    head *= (1 + 0.09 * np.clip(1 - np.hypot(d - 23.6, (y - 17.5) * 0.6) / 3.6, 0, 1))[..., None]
    head *= (1 - 0.30 * step(GILL_RING - 0.16, GILL_RING - 0.03, ring) * (k > 2.8) * (k < 7.5))[..., None]
    return head


def mouth_lines(head, d, y):
    """The groove above the upper lip, the fold behind the corner of the mouth, and the cleft itself."""
    line = mouth(np.minimum(d, MOUTH_CORNER + 1.4))
    groove = np.abs(y - line - np.interp(d, [1.0, 5.4, 7.6, 9.2], [2.9, 2.5, 1.9, 0.6]))
    head *= (1 - 0.36 * (d < 9.6) * step(0.7, 0.15, groove))[..., None]
    head *= (1 - 0.30 * step(0.40, 0.12, polyline_distance(d, y, [(9.3, 11.6), (9.6, 10.2), (9.0, 8.2)])[0]))[..., None]
    return mix(head, (30, 36, 44), 0.8 * (d < MOUTH_CORNER + 0.6) * (np.abs(y - line) < 0.22))


def paint_jaw(attrs):
    """The chin below the lip: plain blue-green, paler towards the throat."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0], [(76, 132, 144), (98, 160, 172), (140, 196, 202), (176, 206, 204)])
    colour *= (1 - 0.34 * step(4.2, 2.6, d))[..., None]     # in the shadow of the lip
    return colour * (1 + 0.08 * (noise(d / 2, y / 2 + x, 44) - 0.5))[..., None]


def paint_lip(attrs, upper):
    """Flesh with a sheen on the roll, faint flecks, dark where the lips meet."""
    x, y, d, across, along = (attrs[..., i] for i in range(5))
    colour = ramp(across, [0.0, 0.9, 1.35, 2.3, 3.2, 4.2, 5.0], [(48, 66, 74), (78, 112, 118), (122, 172, 172), (150, 200, 194), (130, 184, 184), (100, 154, 162), (62, 108, 122)])
    colour = mix(colour, (192, 172, 116), 0.42 * step(0.55, 0.72, noise(along * 5.2, across * 2.4 + (0 if upper else 9), 45)) * step(1.0, 1.6, across) * step(4.8, 4.0, across))
    return colour * (1 - 0.14 * step(4.0, 5.0, along))[..., None]


def paint_eye(attrs):
    """Small for the animal: an amber iris in a ring of blue skin."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(214, 174, 96), (190, 140, 70), (144, 102, 56)])
    colour = mix(colour, (236, 206, 130), 0.80 * (radius < 0.66))
    colour = np.where((radius < 0.50)[..., None], (14, 18, 26), colour)
    colour = np.where((radius > 0.93)[..., None], (40, 60, 66), colour)
    skin = ramp(b / EYE["radius"], [-1.4, 0.0, 1.4], [(112, 172, 180), (102, 156, 160), (142, 148, 100)])
    skin = mix(skin, (66, 104, 112), 0.6 * step(1.30, 1.06, radius))
    colour = np.where((radius > 1.06)[..., None], skin, colour)
    colour = np.where((np.maximum(np.abs(a + 0.25), np.abs(b - 0.28)) < 0.13)[..., None], (246, 250, 252), colour)
    return colour, np.ones(radius.shape, bool)


CAUDAL_BASE = np.array((146, 156, 108), float)
THIN = 0.095    # half the width of a ray one texel thick


def lined(m, p, q, fin, colour, dark, strength, period=1.05, seed=0):
    """The fine wavy lines that cross the rays of all the unpaired fins, one behind the other from base to edge."""
    lengths = np.linalg.norm(fin.rays[:, 1] - fin.rays[:, 0], axis=1)
    reach = m.along * np.interp(np.clip(m.position, 0, 1) * (len(lengths) - 1), np.arange(len(lengths)), lengths)
    wave = reach / period + 0.16 * np.cos(2 * np.pi * m.across) + 0.7 * (noise(p / 3.2, q / 3.2, seed) - 0.5)
    return mix(colour, dark, strength * step(-0.25, 0.45, np.sin(2 * np.pi * wave)))


def rays_of(m, colour, ray_colour, strength, branch=0.55):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = m.ray < THIN
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


def edge_of(p, q, fin):
    """Distance from the free edge of a fin."""
    return polyline_distance(p, q, fin.rays[:, 1])[0]


def paint_dorsal(m, p, q, fin, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number = first + m.cell + m.across
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(162, 172, 124), (168, 182, 140), (146, 176, 160)])
    colour = lined(m, p, q, fin, colour, (66, 80, 66), 0.55, seed=51)
    colour = rays_of(m, colour, (66, 76, 58), 0.40)
    colour *= (1 - 0.18 * step(0.10, 0.0, m.along))[..., None]
    # a blue edge, broad along the spines, fading on the lobe
    edge = edge_of(p, q, fin)
    colour = mix(colour, (118, 200, 236), np.interp(number, [0, 11, 16, 18], [0.88, 0.80, 0.50, 0.2]) * step(np.interp(number, [0, 12], [1.25, 0.8]) + 0.25, 0.5, edge))
    notch = np.interp(number, [0, 8, 9.5, 14, 16, 18], [0.16, 0.12, 0.03, 0.02, 0.0, 0.0])
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across))


def paint_anal(m, p, q, fin):
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(176, 186, 140), (168, 182, 142), (142, 174, 164)])
    colour = lined(m, p, q, fin, colour, (68, 82, 68), 0.54, seed=52)
    colour = rays_of(m, colour, (72, 84, 66), 0.45)
    colour = mix(colour, (118, 200, 236), 0.80 * step(1.1, 0.5, edge_of(p, q, fin)) * step(0.95, 0.6, m.position))
    return colour, m.inside & (m.along <= 1 - np.where(m.cell < 2, 0.10, 0.015) * np.sin(np.pi * m.across))


def paint_caudal(m, p, q, fin):
    colour = ramp(m.along, [0.0, 0.35, 0.80, 1.0], [CAUDAL_BASE, (164, 172, 118), (146, 152, 104), (108, 112, 80)])
    colour = lined(m, p, q, fin, colour, (68, 72, 52), 0.50, seed=53)
    colour = rays_of(m, colour, (58, 52, 36), 0.62, branch=0.40)
    # a dusky band, then the clear, pale yellow margin, a little ragged
    edge = edge_of(p, q, fin) + 0.35 * (noise(q * 1.1, 0 * q, 54) - 0.5)
    colour = mix(colour, (54, 56, 44), 0.60 * step(2.9, 1.4, edge))
    colour = np.where((edge < 0.88)[..., None], RIM * (1 - 0.14 * (m.ray < THIN))[..., None], colour)
    return colour, m.inside & (m.along <= 1 - 0.012 * np.sin(np.pi * m.across))


def paint_pectoral(m, p, q, fin):
    """Orange at the root, dusky in front and across the middle, blue-green and clear towards the edge."""
    colour = ramp(m.along, [0.0, 0.20, 0.42, 0.72, 1.0], [(232, 164, 92), (226, 166, 100), (156, 148, 110), (112, 148, 148), (138, 188, 194)])
    colour = mix(colour, (52, 62, 60), 0.62 * step(0.30, 0.06, m.position) * step(0.12, 0.42, m.along))
    colour *= (1 + 0.10 * (noise(m.position * 9, m.along * 4, 55) - 0.5))[..., None]
    colour = rays_of(m, colour, ramp(m.along, [0.0, 0.4, 1.0], [(168, 92, 52), (74, 76, 64), (60, 98, 108)]), 0.55, branch=0.45)
    colour = mix(colour, (184, 206, 178), 0.70 * (edge_of(p, q, fin) < 0.38))
    return colour, m.inside & (m.along <= 1 - 0.035 * np.sin(np.pi * m.across))


def paint_pelvic(m, p, q, fin):
    colour = ramp(m.along, [0.0, 0.25, 0.65, 1.0], [(222, 186, 146), (178, 192, 178), (136, 186, 206), (116, 172, 204)])
    colour = rays_of(m, colour, (74, 104, 122), 0.50)
    colour = mix(colour, (176, 208, 212), 0.75 * step(0.14, 0.04, m.position) * step(0.1, 0.3, m.along))
    return colour, m.inside & (m.along <= 1 - 0.04 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": lambda *a: paint_dorsal(*a, 0), "dorsal_2": lambda *a: paint_dorsal(*a, DORSAL_SPLIT - 1),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


# ---------------------------------------------------------------------------------------------
# The young, up to about 25 cm: pale greenish yellow with an upright black dash on every scale. The dashes stand at
# places of the side view and not of the texture, so they run on over the joints, over the back and out on the fins.
# They are fewer and bolder than in life: a fish this small is seen small, where finer ones would melt into grey.

YOUNG_COLUMN, YOUNG_ROW = 3.9, 6.0      # hundredths of the length between two dashes
YOUNG_DARK = np.array((32, 27, 26), float)
YOUNG_EYE_LINES = [[(16.5, 25.7), (19.0, 26.0), (22.0, 27.2), (25.0, 29.0)], [(16.4, 24.1), (19.0, 23.2), (22.0, 23.3), (25.6, 24.8)]]
YOUNG_SNOUT_LINES = [[(13.6, 23.9), (12.2, 21.8), (10.7, 19.0), (9.6, 16.0)], [(13.3, 25.6), (10.8, 23.6), (8.2, 20.6), (6.6, 17.8)]]


def young_coat(d, y, size=1.0):
    """Colour at a place of the side view, on the body and on the fins that grow out of it."""
    h = (top(d) - y) / (top(d) - bot(d))
    colour = ramp(h, [-0.3, 0.0, 0.15, 0.40, 0.70, 0.92, 1.0, 1.3], [(250, 246, 140), (220, 222, 134), (230, 240, 156), (236, 255, 172), (242, 255, 186), (255, 255, 208), (255, 255, 206), (250, 246, 150)])
    # broad bars, hardly darker than the ground, on which the dashes are stronger
    broad = 0.5 + 0.5 * np.sin(2 * np.pi * (d + 1.2 * (noise(d / 5, y / 6, 61) - 0.5)) / 13.0)
    colour *= (1 - 0.09 * broad + 0.05 * (noise(d / 4, y / 4, 62) - 0.5))[..., None]
    middle, depth = (top(d) + bot(d)) / 2, top(d) - bot(d)
    u = (d + 0.08 * (y - middle)) / YOUNG_COLUMN + 0.22 * (noise(d / 6, y / 5, 63) - 0.5)
    column = np.floor(u)
    v = (y - middle) / (YOUNG_ROW * np.interp(depth, [10.0, 34.0], [0.62, 1.0])) + 0.5 * (column % 2) + 0.22 * paintkit.cell_random(column, 0, 64)
    chance = paintkit.cell_random(column, np.floor(v), 65)
    off = np.abs(v - np.floor(v) - 0.5) * 2
    size = size * np.interp(h, [0.55, 0.80, 0.95], [1.0, 0.72, 0.42]) * (0.86 + 0.28 * broad) * (0.84 + 0.30 * chance)
    half = 0.98 * size * (1 - (off / np.clip(0.90 * size, 0.05, 0.93)) ** 2)
    dash = step(-0.10, 0.14, half - np.abs(u - column - 0.5) * YOUNG_COLUMN)
    return mix(colour, ramp(h, [0.0, 0.50, 0.80, 1.0], [YOUNG_DARK, (44, 32, 26), (112, 58, 32), (178, 92, 46)]), 0.95 * dash)


def young_fade(d):
    """The dashes end before the edge of the stalk, so that none is cut where it runs out over the tail fin."""
    return step(86.0, 83.0, d)


def paint_young_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    # the dashes begin behind the head, higher up a little earlier; cheek and gill cover carry only small dots
    behind = step(20.0, 25.0, d + 0.35 * (y - 22.0))
    colour = young_coat(d, y, np.interp(behind, [0, 1], [0.42, 1.0]) * step(9.0, 13.0, d) * young_fade(d))
    colour *= np.interp(t, *FORM)[..., None]
    colour *= (1 - 0.16 * (t < 0.018) * (d > DORSAL_START) * (d < DORSAL_END + 1) - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 1))[..., None]
    cut_stalk(mask, y, ring)
    colour *= (1 - 0.22 * step(GILL_RING + 1.14, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 2.8) * (k < 7.4))[..., None]

    head = head_form(colour, d, y, k, ring)
    for line in YOUNG_EYE_LINES + YOUNG_SNOUT_LINES:
        away, along = polyline_distance(d, y, line)
        breadth = np.interp(along, [0.0, 0.5, 1.0], [0.52, 0.50, 0.30]) * step(0.05, 0.15, t)     # over the forehead they would run into one black wedge
        head = mix(head, (250, 250, 226), 0.60 * (breadth > 0.2) * step(breadth + 0.75, breadth + 0.45, away))    # a pale border keeps them clear of the dots
        head = mix(head, YOUNG_DARK, 0.96 * (breadth > 0.2) * step(breadth + 0.10, breadth - 0.10, away))
    head = mouth_lines(head, d, y)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def paint_young_jaw(attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 2.0, 3.0, 4.0], [(206, 208, 158), (230, 234, 194), (246, 246, 224), (250, 248, 232)])
    return colour * (1 - 0.24 * step(4.2, 2.6, d))[..., None]


def paint_young_lip(attrs, upper):
    """Pale, crossed by two dark smudges that carry on the lines of the snout."""
    across, along = attrs[..., 3], attrs[..., 4]
    colour = ramp(across, [0.0, 0.9, 1.35, 2.3, 3.2, 4.2, 5.0], [(92, 84, 66), (150, 146, 110), (222, 222, 176), (246, 244, 206), (238, 236, 192), (214, 214, 164), (170, 170, 124)])
    smudge = np.maximum(step(0.34, 0.20, np.abs(along - 1.1)), step(0.34, 0.20, np.abs(along - 2.9)))
    return mix(colour, YOUNG_DARK, (0.72 if upper else 0.45) * smudge * step(0.9, 1.4, across))


def paint_young_eye(attrs):
    """A pale iris with orange round the pupil, in a dark ring where the lines of the head meet."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(250, 244, 206), (246, 234, 176), (222, 206, 142)])
    colour = np.where((radius < 0.66)[..., None], (240, 150, 58), colour)
    colour = np.where((radius < 0.48)[..., None], (16, 16, 24), colour)
    colour = np.where((radius > 0.92)[..., None], YOUNG_DARK, colour)
    skin = mix(ramp(b / EYE["radius"], [-1.4, 0.0, 1.4], [(242, 246, 212), (232, 238, 190), (214, 218, 150)]), YOUNG_DARK, 0.5 * step(1.24, 1.06, radius))
    colour = np.where((radius > 1.08)[..., None], skin, colour)
    colour = np.where((np.maximum(np.abs(a + 0.25), np.abs(b - 0.28)) < 0.13)[..., None], (246, 250, 252), colour)
    return colour, np.ones(radius.shape, bool)


def paint_young_fin(name, m, p, q, fin):
    """The pattern of the body goes on over the unpaired fins; the paired ones are clear yellow. All keep their adult outline."""
    alpha = FIN_PAINTERS[name](m, p, q, fin)[1]
    if name in ("pectoral", "pelvic"):
        colour = ramp(m.along, [0.0, 0.3, 1.0], [(238, 240, 186), (244, 238, 160), (250, 246, 200)])
        colour = rays_of(m, colour, (206, 190, 104), 0.50, branch=0.45)
        if name == "pelvic":    # orange-brown spots in rows across the rays
            colour = mix(colour, (198, 104, 48), 0.80 * step(0.45, 0.70, np.sin(2 * np.pi * (3.0 * m.along + 0.5 * (m.cell % 2)))) * step(0.42, 0.28, np.abs(m.across - 0.5)))
        return colour, alpha
    colour = young_coat(p, q, young_fade(p) if name == "caudal" else 1.0)
    edge = edge_of(p, q, fin)
    if name == "caudal":
        # two dark bands with a ragged edge, the hinder the stronger, and a clear pale yellow margin
        ragged = edge + 1.0 * (noise(q / 1.5, p / 2.5, 66) - 0.5)
        colour = mix(colour, (252, 246, 176), step(3.4, 1.8, edge))
        colour = mix(colour, YOUNG_DARK, 0.92 * step(2.1, 2.4, ragged) * step(4.9, 4.6, ragged))
        colour = mix(colour, YOUNG_DARK, 0.80 * step(6.0, 6.3, ragged) * step(7.6, 7.3, ragged))
    else:
        colour = mix(colour, (252, 244, 164), 0.90 * step(1.1, 0.7, edge))
    return rays_of(m, colour, (176, 172, 104), 0.28), alpha


# ---------------------------------------------------------------------------------------------


def within(p, q, fin):
    """Whether points lie inside the outline of a fin; the rays of a pointed fin cross when drawn out beyond it."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def paint(model, parts, young=False):
    """The texture of the adult, or of the young: the same parts at the same places in other colours."""
    skin, jaw, lip, iris = (paint_young_skin, paint_young_jaw, paint_young_lip, paint_young_eye) if young else (paint_skin, paint_jaw, paint_lip, paint_eye)
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", skin), ("jaw", lambda mask, a: jaw(a)), ("lip_upper", lambda mask, a: lip(a, True)), ("lip_lower", lambda mask, a: lip(a, False))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (116, 74, 74)), ("gills", (62, 58, 48)), ("crease", (176, 176, 130) if young else (112, 112, 82)), ("stalk", (196, 200, 150) if young else tuple(0.72 * CAUDAL_BASE))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, _ = iris(attrs)
    colour[mask], alpha[mask] = eye[mask], True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    alpha &= ~SKIN_CUT
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        m = paintkit.FinMap(p, q, fin.rays)
        fin_colour, fin_alpha = paint_young_fin(name, m, p, q, fin) if young else painter(m, p, q, fin)
        if name == "dorsal_1":  # its root goes on below the back, which lies a little lower in the simple skin
            fin_alpha = fin_alpha | (q < top(p))
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & within(p, q, fin))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fin_turn(side, along, across):
    """The rotation, in Bedrock's degrees, that brings a pectoral fin from its place in the model into the
    plane given by its direction and the direction across it, both for the right side.

    The game turns a bone about X, then Y, then Z. A rowing fin has to swing out, beat and tilt at once,
    so the three angles are worked out from the pose instead of guessed one by one."""
    frame = lambda a, b: np.stack([a, b, np.cross(a, b)], axis=1)
    turn = frame(*fin_axes(along, across)) @ frame(PECTORAL_ALONG, PECTORAL_ACROSS).T
    x, y, roll = np.arctan2(turn[2, 1], turn[2, 2]), np.arcsin(-turn[2, 0]), np.arctan2(turn[1, 0], turn[0, 0])
    sign = 1 if side == "right" else -1
    return tuple(np.degrees([-x, -y * sign, roll * sign]))


def paddle(clip, cycles, swing, beat, tilt, lift=0.0, offset=0.0):
    """The pectoral fins beat up and down, as a wrasse rows: `swing` is how far they stand out from the flank,
    `beat` the height of the stroke. The fin tilts as it turns round, so that it pushes backwards on the way
    down and on the way up. `offset` is how much later the left one beats."""
    for side in ("right", "left"):
        lag = offset if side == "left" else 0.0

        def pose(phase, side=side, lag=lag):
            up = np.radians(lift + beat * animkit.sine(phase, cycles, lag))
            out = np.radians(swing + 8 * animkit.sine(phase, cycles, lag + 180))
            tip = np.radians(44 + tilt * animkit.sine(phase, cycles, lag + 90))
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

    # Hovering: the pectoral fins scull slowly, one after the other; the tail only sways, the fish breathes.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", 0.4, 0), ("rear", 1.0, 50), ("tail", 1.8, 100), ("caudal_fin", 3.2, 150)])
    paddle(idle, 2, 42, 18, 16, lift=-4, offset=70)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * (-2 + 3 * animkit.sine(phase, 1, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, animkit.sine(phase, 1, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 1.2 * animkit.sine(phase, 1, 100)))
    idle.track("root", "position", lambda phase: (0, 0.10 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: 0.8 strokes a second of the pectoral fins carry the heavy fish, each lifting it a hair. The body
    # stays nearly stiff; a faint wave of the same beat runs out in the tail fin.
    swim = animkit.Clip(1.25, 30)
    animkit.yaw_wave(swim, [("body", -0.4, 0), ("rear", 1.4, 60), ("tail", 2.6, 115), ("caudal_fin", 4.4, 175)])
    paddle(swim, 1, 56, 36, 24, lift=2)
    swim.track("root", "position", lambda phase: (0, -0.07 * animkit.sine(phase, 1, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (10, sign * 5, sign * 4))
    fold(swim, 0.70, 0.90)
    clips["swim"] = swim

    # Fleeing: now the tail drives, three beats a second; the dorsal fin is lowered, the paired fins are pressed on.
    dart = animkit.Clip(0.34, 12)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 9.5, 55), ("tail", 14.0, 112), ("caudal_fin", 17.0, 172)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.05, -0.02, 1), (-0.08, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 9, sign * 6))
    fold(dart, 0.35, 0.65)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two heavy bursts in which head and tail curl up off the ground and
    # slap back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank rests on
    # the ground, and lifts a little whenever the fish arches.
    flop = animkit.Clip(1.8, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    lying = 8.4 * UNIT - (GROUND + 17.0 * UNIT)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, lying + 0.9 * max(0.0, -curl(phase)) + 0.3 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -14), ("tail", -17), ("caudal_fin", -15)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side in ("right", "left"):
        flop.rotate(f"pectoral_{side}", lambda phase, s=side: fin_turn(s, (0.14 + 0.35 * max(0.0, curl(phase)) if s == "right" else 0.02, -0.05, 1), (-0.1, 1, 0)))
    fold(flop, 0.6, 0.85)
    clips["flop"] = flop
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (24, 0, 0))
    clips["gape"] = gape
    return clips


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 2, 0.25)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(fish, fin_parts, young=True))
