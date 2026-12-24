"""Mexican hogfish (Bodianus diplotaenia): model, three textures and animations.

    python tools/species/mexican_hogfish.py            writes the five asset files
    python tools/species/mexican_hogfish.py --layout   writes textures that show the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the lips to the corners of
the female's tail fin. Everything below is given in hundredths of that length, as measured from photographs of living
fish seen from the side: `d` behind the tip of the snout, `y` above the lowest point of the belly, `x` from the
middle. Only the finished model is brought to size, by `place`. D XII,10; A III,12.

All begin as reddish females with two broken stripes and a pointed head. The old male is another shape: a hump over
the eyes, a higher back behind it, and filaments at the tips of the dorsal, anal, tail and pelvic fins. What differs
hangs on bones of its own: `nape` holds the upper side of head and trunk and `caudal_rays` the sheet of the tail fin,
so that the lower head, the flanks, the eyes and the jaw are there only once. Each of them has a version for the male
(`nape_male`), which ends in the very same corners where it meets the rest. Both textures use the same layout, and
each is painted from the shape of its own sex.

The young are bright yellow with two broken dark stripes. Their texture lies on
the female's shape and layout; only the long tips of her fins are cut off.
"""
import argparse

import numpy as np
from PIL import Image, ImageDraw

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, polyline_distance, ramp, step

NAME = "mexican_hogfish"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
UNIT = 0.064        # units in one hundredth of the length
GROUND = 0.29       # height of the belly in units: the tips of the anal and pelvic fins reach down to about 0
DENSITY = 4.5       # texels per hundredth: a texel is about 0.9 mm of fish
EYE_DENSITY = 7.0
AXIS = 14.2         # height of the middle of the tail stalk


def place(point):
    """From hundredths of the length to the units of the model."""
    x, y, d = point
    return x * UNIT, GROUND + y * UNIT, (d - 50) * UNIT


# Outline of head and trunk of the female: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.0, 14.9, 12.7, 1.5),
    (2.6, 16.9, 10.8, 2.7),
    (5.8, 19.2, 8.7, 3.7),
    (10.0, 22.2, 6.2, 4.8),
    (13.0, 24.1, 4.8, 5.4),
    (17.0, 25.9, 3.3, 6.0),
    (21.0, 27.3, 2.2, 6.4),
    (26.0, 28.7, 1.1, 6.8),
    (31.0, 29.6, 0.4, 7.0),
    (37.0, 30.1, 0.0, 7.0),
    (44.0, 30.1, 0.0, 6.8),
    (51.0, 29.3, 0.4, 6.3),
    (58.0, 27.7, 1.8, 5.5),
    (65.0, 25.3, 4.4, 4.5),
    (72.0, 22.5, 6.8, 3.4),
    (78.0, 21.0, 7.7, 2.6),
    (84.0, 20.7, 7.6, 1.9),
    (87.0, 20.9, 7.4, 1.4),
])
# The back of the male: how much higher it is behind the hump, and the hump itself, ring by ring from the mouth on:
# the three upper points of the half ring as (x, y, d). Their neighbour below is the female's.
RISE = ([20.0, 24.0, 30.0, 37.0, 44.0, 51.0], [2.6, 2.4, 2.0, 1.7, 1.0, 0.0])
RISE_SHARE = (1.0, 0.92, 0.55)
HUMP = {3: [(0.0, 22.8, 7.5), (1.9, 22.3, 7.6), (3.6, 20.4, 7.8)],
        4: [(0.0, 27.0, 9.8), (2.5, 26.2, 9.9), (4.7, 23.2, 10.1)],
        5: [(0.0, 29.3, 14.2), (2.9, 28.5, 14.3), (5.4, 25.4, 14.8)]}

MOUTH_CORNER = 10.0
JOINTS = (51.0, 72.0, 84.0)       # body | rear | tail | caudal fin
# Cross-sections: for the points between the middle of the back and the middle of the belly, the share of the half
# width and of the depth below the back. An oval, high and moderately flat; eight facets a side.
BODY_SHAPE = [(0.38, 0.032), (0.71, 0.125), (0.92, 0.275), (1.00, 0.46), (0.96, 0.645), (0.77, 0.83), (0.42, 0.96)]
TAIL_SHAPE = [(0.40, 0.040), (0.74, 0.140), (0.94, 0.290), (1.00, 0.47), (0.96, 0.640), (0.78, 0.81), (0.44, 0.94)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
CREST = 3       # the sectors above this point belong to the bone `nape`
STEP = (0.0, 0.0, 0.10, 0.50, 0.70, 0.72, 0.62, 0.30, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def rise(d):
    return np.interp(d, *RISE)


def mouth(d):
    """Height of the line where the jaws meet: it slants down from the tip of the snout."""
    return 13.7 - d * 3.5 / MOUTH_CORNER


def section(ds, shape):
    """Half ring. Each point may sit at its own length `d`, which lets a ring sweep backwards, as the edge of
    the gill cover does."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin(d, w, low):
    """Lower edge of the head below the mouth, shared by the lower jaw and the ring at the corner of the mouth."""
    m = mouth(d)
    return [(w, m, d), (0.95 * w, low + 0.55 * (m - low), d), (0.76 * w, low + 0.22 * (m - low), d), (0.42 * w, low + 0.04 * (m - low), d), (0, low, d)]


def bow(ring, w, depth):
    """Draws the sides of a ring back, so that the front of the mouth is round when seen from above."""
    ring = np.asarray(ring, float)
    ring[:, 2] += depth * (ring[:, 0] / w) ** 2
    return ring


def snout(d, depth, shape):
    """Half ring of the upper jaw: it ends at the mouth, and its last points are the palate."""
    w, m = half_width(d), mouth(d)
    rise_ = top(d) - m
    return bow([(0, top(d), d), *((fx * w, m + fy * rise_, d) for fx, fy in shape), (w, m, d),
                (0.75 * w, m - 0.03, d), (0.5 * w, m - 0.05, d), (0.25 * w, m - 0.05, d), (0, m - 0.05, d)], w, depth)


GILL_SWEEP = [24.0, 24.4, 25.8, 28.0, 29.2, 29.0, 27.0, 23.4, 20.0]  # the rear edge of the gill cover


def rings(form="female"):
    corner = section([10.8, 10.7, 10.4, 10.2, *[MOUTH_CORNER] * 5], [(0.40, 0.030), (0.75, 0.105), (0.97, 0.205), (1.0, 0.0), (0.8, 0.0), (0.44, 0.0), (0.2, 0.0)])
    corner[4:] = chin(MOUTH_CORNER, half_width(MOUTH_CORNER), bot(MOUTH_CORNER))
    gill = section(GILL_SWEEP, [(0.38, 0.032), (0.71, 0.125), (0.925, 0.270), (1.0, 0.46), (0.96, 0.645), (0.77, 0.83), (0.42, 0.96)])
    shoulder = gill - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.12)], axis=1)
    # the tail stalk flattens sideways and runs out thin over the base of the fin
    fan = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    fan[:, 1] = AXIS + (fan[:, 1] - AXIS) * 1.01
    fan[:, 2] += (1.6, 2.1, 2.6, 2.9, 3.0, 2.9, 2.6, 2.1, 1.6)
    every = [
        snout(0.0, 0.9, [(0.48, 0.92), (0.84, 0.66), (1.0, 0.30)]),
        snout(2.6, 0.8, [(0.42, 0.93), (0.77, 0.72), (0.97, 0.38)]),
        snout(5.8, 0.5, [(0.40, 0.95), (0.75, 0.79), (0.97, 0.50)]),
        snout(8.0, 0.3, [(0.40, 0.96), (0.75, 0.84), (0.97, 0.61)]),
        corner,
        # the eye sits on the flat between this ring and the one before
        section([16.0, 16.0, 16.3, 16.9, 17.2, 17.2, 16.8, 15.6, 14.6], [(0.39, 0.030), (0.73, 0.110), (0.95, 0.225), (1.0, 0.46), (0.95, 0.655), (0.76, 0.84), (0.42, 0.96)]),
        section([20.4, 20.4, 21.0, 22.2, 23.0, 23.0, 21.8, 19.4, 17.6], [(0.38, 0.032), (0.72, 0.118), (0.935, 0.245), (1.0, 0.46), (0.955, 0.65), (0.765, 0.835), (0.42, 0.96)]),
        gill,
        shoulder,
        section([36.0, 36.0, 36.2, 36.6, 36.8, 36.6, 36.0, 35.0, 34.4], BODY_SHAPE),
        section(44.0, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(58.0, BODY_SHAPE),
        section(65.0, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(78.0, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        fan,
    ]
    if form == "male":
        for i, points in HUMP.items():
            every[i][:CREST] = points
        for i in range(max(HUMP) + 1, FIRST_REAR):
            every[i][:CREST, 1] += rise(every[i][:CREST, 2]) * RISE_SHARE
    return every


CORNER_RING, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 4, 7, 11, 14, 16
FIRST_NAPE = 2  # the segment with which the hump begins
EYE_QUAD = 4    # the segment that carries the eye
EYE = dict(d=13.5, y=17.9, radius=1.80)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner. Where the sexes differ, both use the same place.
LAYOUT = {"skin": (2, 2), "caudal": (399, 2), "pectoral": (399, 142), "pelvic": (399, 212), "jaw": (2, 150), "eye": (2, 190),
          "mouth": (2, 222), "gills": (12, 222), "crease": (22, 222), "teeth": (2, 234), "dorsal_1": (36, 228), "dorsal_2": (50, 175), "anal": (238, 192)}
PATCH = 6  # side of the plain patches for the inside of the mouth, the gill slit and the teeth


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END = 27.0, 72.5, 55.0, 72.0
DORSAL_RAYS = 23                # XII,10 and the double last ray
DORSAL_SPLIT = 9                # this spine ends the front part of the fin and begins the rear part


def dorsal_rays(form="female"):
    front = np.linspace(DORSAL_START, JOINTS[0], DORSAL_SPLIT + 1)
    bases = np.concatenate([front, np.linspace(JOINTS[0], DORSAL_END, DORSAL_RAYS - DORSAL_SPLIT)[1:]])
    number = np.arange(DORSAL_RAYS)
    # a low row of spines, then a lobe drawn out to a point far behind the end of the fin's base
    if form == "male":
        lengths = np.interp(number, [0, 1, 3, 9, 11, 14, 16, 17, 18, 19, 20, 21, 22], [1.3, 2.3, 3.2, 3.6, 4.0, 6.2, 9.4, 13.2, 23.0, 11.4, 7.8, 5.4, 3.8])
        angles = np.interp(number, [0, 3, 11, 14, 17, 18, 20, 22], [20, 40, 58, 66, 71, 74, 66, 62])
    else:
        lengths = np.interp(number, [0, 1, 3, 9, 11, 14, 16, 17, 18, 19, 20, 21, 22], [1.3, 2.3, 3.2, 3.6, 4.0, 6.0, 8.8, 11.6, 16.0, 11.8, 8.4, 6.0, 4.2])
        angles = np.interp(number, [0, 3, 11, 14, 17, 18, 20, 22], [20, 40, 57, 63, 66, 68, 62, 58])
    return lean(bases, lengths, angles)


def fins(form="female"):
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    male = form == "male"
    dorsal = dorsal_rays(form)
    bases = np.concatenate([[ANAL_START, ANAL_START + 1.3, ANAL_START + 2.7], np.linspace(ANAL_START + 4.0, ANAL_END, 11)])
    number = np.arange(14)
    if male:
        lengths = np.interp(number, [0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13], [2.0, 3.4, 4.6, 5.6, 8.8, 11.4, 15.0, 24.0, 11.4, 7.8, 5.4, 3.8])
        angles = np.interp(number, [0, 3, 6, 9, 11, 13], [52, 60, 62, 64, 54, 48])
    else:
        lengths = np.interp(number, [0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13], [2.0, 3.4, 4.6, 5.6, 8.4, 10.2, 12.4, 16.6, 11.8, 8.2, 5.8, 4.0])
        angles = np.interp(number, [0, 3, 6, 9, 11, 13], [52, 59, 60, 59, 50, 44])
    anal = lean(bases, lengths, angles, down=True)

    # Tail fin: hollow behind, its corners drawn out, in the male into filaments.
    spread = np.linspace(-1, 1, 15)
    at = [0, 0.43, 0.57, 0.715, 0.858, 1.0]
    tips = np.interp(np.abs(spread), at, [96.0, 96.0, 96.6, 98.6, 102.6, 108.0] if male else [95.6, 95.8, 96.2, 96.9, 98.2, 100.0])
    heights = np.sign(spread) * np.interp(np.abs(spread), at, [0, 4.6, 6.4, 8.4, 10.4, 12.2] if male else [0, 4.7, 6.4, 8.2, 10.1, 12.2])
    caudal = [((86.0, AXIS + 6.3 * t), (tip, AXIS + height)) for t, tip, height in zip(spread, tips, heights)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it. The pectoral is a broad
    # wing: a long leading edge, from which the hind edge slants back to the base.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.2, 0.6, 0.85, 1], [6.8, 8.2, 10.2, 12.4, 13.8, 14.1, 13.6])
        angle = np.radians(-8 + 25 * t)
        base = np.array([0.3 * t, 1.75 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic_tips = [(21.4, 1.0), (15.2, 0.3), (12.0, -1.1), (9.8, -2.3), (8.0, -3.2), (6.2, -3.8)] if male else [(16.4, 1.7), (14.4, 0.3), (12.0, -1.1), (9.8, -2.3), (8.0, -3.2), (6.2, -3.8)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(1.3, -1.3, 6), pelvic_tips)]
    return {
        "dorsal_1": Fin(dorsal[:DORSAL_SPLIT + 1], [0, 1, 3, 6, 9], pad=0.4, embed=1.0),
        # it begins one ray early, under the front part: folded, the two parts sink by different shares and would gape
        "dorsal_2": Fin(dorsal[DORSAL_SPLIT - 1:], [0, 3, 6, 8, 10, 11, 12, 14], pad=0.4, embed=1.0),
        "anal": Fin(anal, [0, 3, 6, 8, 9, 10, 11, 13], pad=0.4, embed=1.0),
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
PECTORAL_ORIGIN = np.array([6.2, 9.6, 30.6])
PECTORAL_ALONG, PECTORAL_ACROSS = fin_axes([0.42, -0.06, 0.90], [-0.06, 1, 0.0])
PELVIC_ORIGIN = np.array([1.7, 0.75, 32.5])
PELVIC_ALONG, PELVIC_ACROSS = fin_axes([0.16, -0.24, 0.95], [0.75, 0.62, 0.1])
# The hind part of the dorsal fin and the anal fin stand on a sloping base. They fold by shrinking towards a
# pivot at the hind end of that base, so that a lowered fin sinks into the body and never lifts off it.
DORSAL_1_PIVOT = (0, 28.8, 39.0)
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


def build():
    """The model, the fins of each sex, and the faces each texture is painted from."""
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, 15.0, 50))
    body = model.bone("body", "root", (0, 15.0, 36))
    nape = model.bone("nape", "body", (0, 15.0, 36))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    model.bone("caudal_rays", "caudal_fin", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 10.0, 10.8))
    model.bone("dorsal_fin_1", "body", DORSAL_1_PIVOT)
    model.bone("dorsal_fin_2", "rear", DORSAL_2_PIVOT)
    model.bone("anal_fin", "rear", ANAL_PIVOT)
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)
    model.male["nape"] = Mesh()

    lofts = {form: Loft(rings(form), DENSITY, anchor=WIDEST) for form in TEXTURES}
    loft = lofts["female"]
    corner = np.array(LAYOUT["skin"]) - np.min([one.bounds()[0] for one in lofts.values()], axis=0)
    SKIN_CORNER[:] = corner
    shown = {form: Mesh() for form in TEXTURES}     # the skin of one side, for the painters

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring; one height for all could turn faces of a low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for form, one in lofts.items():
        for i, k, side, points, flat, attrs in one.quads():
            crest = FIRST_NAPE <= i < FIRST_REAR and k < CREST
            mesh = nape if crest else body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
            if form == "male":
                mesh = model.male["nape"] if crest else Mesh()   # all but the nape is there already
            if i < CORNER_RING and k >= WIDEST:            # palate and back of the mouth
                # the back wall runs a little inside the lower jaw, and folds inwards, so that it never shows through it
                points = [p if ring < CORNER_RING or j == WIDEST else p * (0.86, 1, 1) + (0, 0.6, 0) for p, (*_, j, ring, _) in zip(points, attrs)]
                wall = mesh.add(points, patch("mouth"), inside=(0, 15.0, 2.0), island="mouth")
                if wall and len(wall.points) == 4:
                    fold_at(wall, points[1])
            elif i == GILL_RING and k > 1:  # the step under the edge of the gill cover, in its own shadow; on the nape there is none
                name = "gills" if 3 <= k <= 5 else "crease"
                mesh.add(points, patch(name), outward=(0, 0, 1), island=name)
            else:
                skin(mesh, points, flat, attrs, side, axis(i, points))
                if side > 0:
                    skin(shown[form], points, flat, attrs, side, axis(i, points))

    # Front of the snout: the upper lip.
    tip = loft.rings[0]
    lips = [loft.flat[0][min(j, WIDEST)] + corner + (1, 0) for j in range(POINTS)]   # the palate has no skin to show
    for side in (1, -1):
        for a, b, c in ((1, 2, 3), (3, 4, 8)):
            corners = [0, a, b, c]
            body.add([tip[j] * (side, 1, 1) for j in corners], [lips[j] for j in corners], outward=(0, 0, -1),
                     island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh, depth in ((FIRST_REAR, rear, 3.4), (FIRST_TAIL, tail, 2.4), (FIRST_CAUDAL, caudal, 1.4)):
        ring = loft.rings[index][[0, 2, 3, 4, 5, 6, 8]]     # fewer corners will do
        flat = loft.flat[index][[0, 2, 3, 4, 5, 6, 8]] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        inner = (ring - centre) * (0.80, 0.92, 1) + centre - (0, 0, depth)
        for k in range(len(ring) - 1):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] + (3, 0), flat[k], flat[k + 1], flat[k + 1] + (3, 0)], inside=centre, island="skin", mirrored=True)

    # The skin over the tail fin ends ragged: a wall behind it keeps one from looking into the fish.
    ring, flat = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL] + corner + (2, 0)
    for a, b in ((0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 8)):
        corners = [(a, 1), (b, 1), (b, -1), (a, -1)]
        caudal.add([ring[j] * (side, 1, 1) + (0, 0, 0.25) for j, side in corners], [flat[j] for j, _ in corners], outward=(0, 0, 1), island="skin", mirrored=True)

    # Lower jaw: a rounded wedge of its own, so that the mouth can open. It stands back a little under the upper lip.
    def jaw_ring(d, w, low, depth, tongue=0.4):
        lip, *below = chin(d, w, low)
        return bow([(0, lip[1] - tongue, d), (lip[0], lip[1] - 0.04, d), *below], w, depth)
    lower = Loft([jaw_ring(0.3, 1.45, 12.1, 0.9, tongue=0.04), jaw_ring(2.8, 2.66, 10.2, 0.8), jaw_ring(6.0, 3.62, 8.3, 0.4),
                  jaw_ring(MOUTH_CORNER + 0.2, half_width(MOUTH_CORNER) * 1.02, bot(MOUTH_CORNER) - 0.1, 0.0)], DENSITY, anchor=1)  # a hair wider than the head there: covers the back of the mouth
    jaw_corner = np.array(LAYOUT["jaw"]) - lower.bounds()[0]
    for i, k, side, points, flat, attrs in lower.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + jaw_corner for uv in flat], inside=(0, float(np.mean([p[1] for p in points])) + 0.8, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    for side, corners in ((1, [0, 1, 2, 3]), (1, [0, 3, 4, 5]), (-1, [0, 1, 2, 3]), (-1, [0, 3, 4, 5])):
        jaw.add([lower.rings[0][j] * (side, 1, 1) for j in corners], [lower.flat[0][max(j, 1)] + jaw_corner + (1, 0) for j in corners], outward=(0, 0, -1),
                island="jaw", mirrored=True)

    # The canines stand forward out of the closed mouth: two pairs above, one below. Each is a thin triangle, turned
    # half to the side, so that it is seen from the front and from the flank.
    for mesh, x, y, d, size, way in ((body, 0.50, 13.85, 0.05, 1.35, (0.10, -0.86, -0.50)), (body, 1.25, 13.55, 0.75, 0.95, (0.15, -0.95, -0.25)), (jaw, 0.85, 13.1, 0.55, 1.15, (0.10, 0.75, -0.65))):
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

    # Fins. Those that differ between the sexes hang on the bone itself for the female and on `male` for the male.
    parts = {form: fins(form) for form in TEXTURES}
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_rays")):
        parts["female"][name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
        model.male[bone] = Mesh()
        parts["male"][name].add_to(model.male[bone], corner=LAYOUT[name], island=name, **midline)
    for face in model.male["dorsal_fin_1"].faces:   # it stands on the higher back
        face.points = [(x, y + float(rise(d)), d) for x, y, d in face.points]
    # Swung out to row, a pectoral fin shows its inner side from above, so that is the side the game shades it by.
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            bone = f"{name}_{side}"
            more = dict(outward=(1 if name == "pelvic" else -1, 0.2, 0), mirror=side == "left", mirrored=side == "left")
            parts["female"][name].add_to(model.mesh(bone), origin, along, across, DENSITY, LAYOUT[name], name, **more)
            if name == "pelvic":
                model.male[bone] = Mesh()
                parts["male"][name].add_to(model.male[bone], origin, along, across, DENSITY, LAYOUT[name], name, **more)

    # From afar one skin serves both sexes: the male's nape lies over it, and hides it wherever the two differ.
    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=WIDEST, eye=[eye_point(EYE["radius"], a, 0.30)[:2] for a in np.radians([45, 135, 225, 315])], without=("jaw", "nape"), tolerance=0.0095)

    # From afar the lower jaw borrows the skin behind the mouth, which is as pale as the jaw for a short way only.
    behind, pale = loft.flat[CORNER_RING + 1] + corner, loft.flat[CORNER_RING] + corner + (8, 0)
    for face in model.far["body"].faces:
        if max(d for _, _, d in face.points) < MOUTH_CORNER + 0.01:
            face.uvs = [next((tuple(pale[j]) for j in range(WIDEST, POINTS) if np.allclose(uv, behind[j])), uv) for uv in face.uvs]

    # Everything is in place: from hundredths of the length to units.
    meshes = [bone.mesh for bone in model.bones.values()] + [*model.far.values(), *model.male.values()]
    for face in {id(face): face for mesh in meshes for face in mesh.faces}.values():
        face.points = [place(point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = place(bone.pivot)
    faces = {}
    for form in TEXTURES:
        seen = [face for name, bone in model.bones.items() for face in (model.male.get(name, bone.mesh) if form == "male" else bone.mesh).faces]
        # the painters need the skin of one side, all of one piece
        faces[form] = [face for face in seen if face.island != "skin"] + shown[form].faces
    return model, parts, faces


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
#
# The game lights the back fully and the flanks at about half, so the flanks are painted lighter and more saturated
# than they are to appear. `t` is the way round the half girth: 0 in the middle of the back, 1 on the belly.

SCALE_COLUMN, SCALE_ROW, SCALE_RADIUS = 9.4, 5.6, 6.9   # texels: about 27 large scales in a row from the gill cover to the tail fin
UPPER_STRIPE = [(17.0, 21.5), (22.0, 22.6), (30.0, 24.1), (40.0, 24.9), (50.0, 24.6), (60.0, 23.1), (68.0, 21.3), (75.0, 19.9), (84.0, 18.9)]
LOWER_STRIPE = [(15.5, 17.0), (22.0, 17.2), (32.0, 17.6), (45.0, 17.1), (58.0, 16.2), (70.0, 15.3), (80.0, 14.5), (84.0, 14.2)]
PREOPERCLE = [(20.6, 18.8), (21.8, 15.4), (22.2, 11.8), (21.6, 8.4), (19.8, 5.8), (17.0, 4.4)]  # its edge, downwards
FORM = ([0.0, 0.05, 0.16, 0.30, 0.48, 0.66, 0.80, 0.91, 1.0], [0.90, 0.95, 1.0, 1.04, 1.02, 0.98, 0.94, 0.98, 1.0])
CAUDAL_BASE = {"female": (250, 196, 58), "male": (190, 212, 212), "young": (255, 214, 30)}
# The stripes of the young run on from the snout to the tail in one piece, over the head and all joints.
YOUNG_UPPER = [(15.6, 20.6), (20.0, 22.0), *UPPER_STRIPE[2:]]
YOUNG_LOWER = [(1.5, 15.0), (6.0, 16.2), (13.5, 17.9), (20.0, 17.5), *LOWER_STRIPE[2:]]
YOUNG_DARK = (62, 18, 20)
YOUNG_FIN_LENGTH = {"dorsal_2": 10.0, "anal": 9.5, "pelvic": 11.5}      # the lobes are still short and round


def scales(d, y, xs, ys):
    """The large scales. Each lies over the one behind it, so its free edge is an arc open to the front. Returns how
    near a texel is to that edge (0..1), how far it is from the middle of what shows of the scale (1 at its border),
    a random number per scale, and that middle."""
    squeeze = np.interp(d, [55.0, 78.0], [1.0, 0.86])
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
    oval = np.hypot((u - centre) * SCALE_COLUMN / 4.3, (v - line) * SCALE_ROW / 5.0)
    return away, oval, chance, (centre * SCALE_COLUMN - SKIN_CORNER[0]) / DENSITY, y + (v - line) * SCALE_ROW * squeeze / DENSITY * 0.93


def stripes(centre, height, chance):
    """The two broken stripes of the female, scale by scale: whole scales are black, and here and there one is not."""
    dark = np.zeros(centre.shape)
    for number, (line, start) in enumerate(((UPPER_STRIPE, 19.0), (LOWER_STRIPE, 17.0))):
        off = np.abs(height - np.interp(centre, *zip(*line)))
        wide = np.interp(centre, [start, 26.0, 60.0, 84.0], [0.55, 0.95, 1.0, 0.95])
        # gaps between the dashes, closer together towards the tail
        gap = np.interp(centre, [20.0, 60.0, 84.0], [8.6, 7.4, 5.2])
        beat = (centre + 4.0 * number) / gap
        whole = np.abs(beat - np.round(beat)) * gap > np.interp(centre, [20.0, 50.0, 84.0], [0.5, 0.9, 1.25])
        dark = np.maximum(dark, (off < wide + 0.55 * (chance - 0.5)) * whole * (centre > start) * (centre < 85.5))
    return dark


def young_stripes(colour, d, y):
    """The two stripes of the young, drawn as lines and not by whole scales: these would be coarse on so small a fish.
    A little broader than in life, so that they are still there when the fish is seen small."""
    ragged = noise(d / 0.9, y / 0.9, 61) - 0.5
    for number, line in enumerate((YOUNG_UPPER, YOUNG_LOWER)):
        off = np.abs(y - np.interp(d, *zip(*line)) - 0.5 * (noise(d / 3.5, 0 * d, 62 + number) - 0.5))
        # the upper one thins out below the end of the dorsal fin, the lower one stays strong
        wide = np.interp(d, [2.0, 12.0, 26.0, 60.0, 70.0, 84.0], [(0.55, 0.60, 1.05, 1.05, 0.75, 0.60), (0.50, 0.75, 1.25, 1.20, 1.00, 0.80)][number])
        # dashes of uneven length, rounded at their ends; the lower stripe is nearly whole in front, both come apart towards the tail
        beat = np.interp(d, [0.0, 16.0, 60.0, 84.0], [0.0, 2.0, 8.6, 13.2]) + 0.4 * number
        nearest = np.round(beat)
        length = np.interp(d, [0.0, 16.0, 60.0, 84.0], [8.0, 7.3, 5.9, 5.0])
        shift = 0.44 * (cell_random(nearest, number, 63) - 0.5)
        gap = np.interp(d, [20.0, 45.0, 66.0, 84.0], [(0.45, 0.75, 1.25, 1.70), (0.05, 0.35, 0.65, 1.15)][number]) * (0.6 + 0.8 * cell_random(nearest, number, 64))
        inside = np.abs(beat - nearest - shift) * length - gap       # how far into a dash, along the stripe
        taper = np.where((d < 16.0) & (number == 1), 1.0, np.sqrt(step(-0.1, 1.3, inside + 0.9 * ragged)))
        dark = (off + 0.75 * ragged < wide * taper) & (taper > 0) & (d > line[0][0]) & (d < 85.0)
        colour = mix(colour, YOUNG_DARK, 0.94 * dark)
    return colour


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    away, oval, chance, centre, height = scales(d, y, xs, ys)
    # one height for the whole scale, so that a scale is in a stripe or not
    _, which = np.unique(np.stack([centre[mask], chance[mask]]).round(4), axis=1, return_inverse=True)
    which = which.ravel()
    height[mask] = (np.bincount(which, height[mask]) / np.bincount(which))[which]
    flat = step(1.0, 0.90, t)       # the scales fade out on the belly
    if form == "female":
        pale = step(1.05, 0.55, oval)     # a broad net round small pale hearts
        edge = ramp(t, [0.0, 0.14, 0.32, 0.55, 0.75, 1.0], [(168, 62, 70), (184, 68, 76), (216, 84, 92), (232, 88, 100), (238, 104, 116), (244, 160, 166)])
        heart = ramp(t, [0.0, 0.14, 0.32, 0.55, 0.75, 1.0], [(222, 142, 136), (238, 172, 160), (255, 214, 198), (255, 206, 200), (255, 196, 200), (250, 192, 196)])
        # the breast is the reddest; towards the tail the red gives way to yellow
        heart = mix(heart, (255, 150, 156), 0.55 * step(46.0, 32.0, d) * step(0.40, 0.62, t) * step(1.0, 0.85, t))
        yellow = step(58.0, 82.0, 0.6 * centre + 0.4 * d + 3.0 * (t - 0.5))
        edge = mix(edge, ramp(t, [0.0, 0.3, 1.0], [(176, 104, 34), (214, 134, 42), (226, 154, 60)]), yellow)
        heart = mix(heart, ramp(t, [0.0, 0.3, 1.0], [(232, 176, 60), (255, 214, 92), (255, 224, 122)]), yellow)
        colour = mix(edge, heart, 0.92 * pale * flat + 0.45 * (1 - flat))
        colour *= (1 + 0.06 * (chance - 0.5))[..., None]
        dark = stripes(centre, height, chance)
        black = mix(np.broadcast_to(np.array((46, 28, 36), float), colour.shape), (92, 58, 66), 0.55 * pale)
        colour = mix(colour, black, 0.94 * dark)
        into = step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
        colour = mix(colour, CAUDAL_BASE[form], 0.90 * step(0.0, 0.55, into))
        # two black marks at the base of the tail fin
        for mark_d, mark_y in ((84.2, AXIS + 1.3), (84.4, AXIS - 4.0)):
            colour = mix(colour, (44, 30, 34), 0.94 * (np.hypot((d - mark_d) / 1.55, (y - mark_y) / 1.0) + 0.45 * (cell_random(xs // 2, ys // 2, 9) - 0.5) < 1.0))
    elif form == "young":
        # Golden yellow, more orange on the back, with faint rows of scales. On the flanks it is warmer than in life:
        # lemon yellow turns olive in the half light the game gives them.
        pale = step(1.05, 0.55, oval)
        edge = ramp(t, [0.0, 0.14, 0.32, 0.55, 0.75, 1.0], [(226, 146, 14), (238, 160, 16), (246, 172, 16), (248, 178, 18), (250, 184, 28), (255, 206, 72)])
        heart = ramp(t, [0.0, 0.14, 0.32, 0.55, 0.75, 1.0], [(250, 188, 28), (255, 204, 32), (255, 216, 34), (255, 220, 40), (255, 222, 58), (255, 226, 100)])
        colour = mix(edge, heart, 0.92 * pale * flat + 0.60 * (1 - flat))
        colour *= (1 + 0.04 * (chance - 0.5))[..., None]
        into = step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
        colour = mix(colour, CAUDAL_BASE[form], 0.90 * step(0.0, 0.55, into))
        colour = young_stripes(colour, d, y)
    else:
        pale = step(1.00, 0.72, away)     # a narrow net of scale edges
        edge = ramp(t, [0.0, 0.14, 0.32, 0.55, 0.75, 1.0], [(80, 90, 97), (90, 101, 108), (120, 132, 138), (134, 139, 150), (148, 145, 160), (178, 174, 188)])
        heart = ramp(t, [0.0, 0.14, 0.32, 0.55, 0.75, 1.0], [(124, 150, 148), (146, 174, 172), (188, 220, 214), (206, 228, 224), (222, 222, 232), (224, 220, 232)])
        # a breath of purple in front, greener behind
        heart = mix(heart, (226, 178, 184), 0.60 * step(48.0, 28.0, d) * step(0.10, 0.45, t))
        edge = mix(edge, (150, 104, 116), 0.50 * step(46.0, 28.0, d))
        heart = mix(heart, (190, 226, 216), 0.45 * step(55.0, 78.0, d))
        colour = mix(edge, heart, 0.90 * pale * flat + 0.45 * (1 - flat))
        colour *= (1 + 0.06 * (chance - 0.5))[..., None]
        # the bright yellow bar, made of whole scales, so its edges are uneven
        bar = 43.2 + 0.10 * (15.0 - height)
        wide = np.interp(height, [5.0, 8.0, 14.0, 21.0, 24.5], [0.7, 1.25, 1.25, 0.95, 0.6])
        colour = mix(colour, mix(np.broadcast_to(np.array((255, 206, 28), float), colour.shape), (255, 228, 70), pale), 0.95 * (np.abs(0.35 * centre + 0.65 * d - bar) < wide + 0.5 * (chance - 0.5)) * (y > 5.6 + chance) * (y < 24.4 - chance))
        into = step(FIRST_CAUDAL + 0.05, FIRST_CAUDAL + 0.95, ring)
        colour = mix(colour, CAUDAL_BASE[form], 0.85 * step(0.0, 0.6, into))
    colour *= (1 + 0.05 * (noise(d / 5, t * 8, 1) - 0.5))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # a dark line where each fin stands on the body
    colour *= (1 - 0.13 * (t < 0.020) * (d > DORSAL_START) * (d < DORSAL_END + 1) - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END + 1))[..., None]
    # the root of the pectoral fin in a soft hollow
    root = np.hypot((d - PECTORAL_ORIGIN[2]) / 1.0, (y - PECTORAL_ORIGIN[1]) / 1.3)
    colour = mix(colour, {"female": (232, 96, 96), "male": (170, 96, 88), "young": (248, 160, 40)}[form], 0.55 * step(3.2, 1.4, root))
    # the end of the stalk slants back and catches more light than the fin behind it, its upper edge most of all
    colour *= ((1 - 0.10 * step(0.0, 0.3, into)) * (1 - 0.16 * into * step(0.42, 0.12, t)))[..., None]
    # ... and ends ragged: each strip between two rays stops at its own length
    cut = (into > 0.36 + 0.55 * cell_random(np.floor(y * 1.6), 0, 24)) & mask
    SKIN_CUT[:] = cut | paintkit.grow(cut, 4) & ~mask
    # shadow under the edge of the gill cover
    colour *= (1 - 0.24 * step(GILL_RING + 1.16, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 2.6) * (k < 7.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, y, d, k, ring, t, xs, ys, colour), colour)


def paint_head(form, y, d, k, ring, t, xs, ys, trunk):
    """Smooth in front; on the nape the scales of the trunk begin."""
    female, young = form == "female", form == "young"
    lip = mouth(np.minimum(d, MOUTH_CORNER))
    wander = noise(d / 1.6, y / 1.6, 41) - 0.5
    if female:
        head = ramp(t, [0.0, 0.14, 0.34, 0.56, 0.76, 1.0], [(204, 92, 86), (222, 106, 98), (255, 140, 128), (255, 158, 154), (255, 178, 178), (255, 202, 200)])
        # wavy lines: cream coloured ones run back over snout and forehead, fine orange ones over the cheek
        waves = np.sin(4.0 * (y - 0.62 * d) + 6.0 * noise(d / 1.9, y / 1.9, 47) + 2.2 * noise(d / 0.8, y / 0.8, 48))
        upper = step(-0.8, 0.8, y - np.interp(d, [0.0, 13.0, 20.0, 28.0], [15.6, 18.6, 18.6, 19.5])) * step(1.5, 4.0, d)
        head = mix(head, (255, 214, 158), 0.72 * step(0.10, 0.65, waves) * upper)
        head = mix(head, (196, 52, 58), 0.38 * step(-0.30, -0.80, waves) * upper)
        ripple = np.sin(3.3 * (y + 0.30 * d) + 6.0 * noise(d / 1.5, y / 1.5, 49))
        head = mix(head, (232, 104, 92), 0.42 * step(0.25, 0.85, ripple) * (1 - upper) * step(1.5, 4.0, d) * step(5.0, 8.0, y))
        head = mix(head, (255, 214, 204), 0.40 * step(-0.35, -0.90, ripple) * (1 - upper))
    elif young:
        head = ramp(t, [0.0, 0.14, 0.34, 0.56, 0.76, 1.0], [(238, 140, 24), (250, 158, 28), (255, 188, 36), (255, 202, 46), (255, 212, 80), (255, 222, 130)])
        head = mix(head, (252, 92, 92), 0.90 * step(8.0, 3.0, d + 1.2 * wander))      # the pinkish red snout
    else:
        head = ramp(t, [0.0, 0.14, 0.34, 0.56, 0.76, 1.0], [(160, 88, 74), (178, 98, 82), (222, 130, 112), (226, 142, 130), (226, 160, 156), (232, 196, 196)])
        head = mix(head, (208, 164, 96), 0.65 * step(13.0, 3.0, d + 0.30 * (y - 14)))                  # the snout is more yellow
        head = mix(head, (196, 84, 78), 0.55 * step(9.0, 14.0, d) * step(21.0, 24.5, y))            # the hump the reddest
        # fine freckles on cheek and gill cover
        head *= (1 - 0.11 * step(0.56, 0.74, noise(d / 0.62, y / 0.62, 47)) * step(13.0, 17.0, d) * step(3.0, 6.0, y))[..., None]
    head *= np.interp(t, *FORM)[..., None]

    # Form: the cheek bulges below and behind the eye and falls away to the edge of the preopercle and of the gill cover.
    edge, _ = polyline_distance(d, y, PREOPERCLE)
    ahead = d < np.interp(y, [p[1] for p in PREOPERCLE[::-1]], [p[0] for p in PREOPERCLE[::-1]])
    lateral = (y < 19.0) & (y > 4.2)
    head *= (1 + 0.07 * np.clip(1 - np.hypot(d - 17.0, (y - 12.0) * 1.1) / 5.0, 0, 1) - 0.11 * lateral * ahead * step(1.2, 0.15, edge))[..., None]
    head *= (1 - 0.22 * lateral * (edge < 0.16))[..., None]
    light = (255, 206, 200) if female else (255, 240, 130) if young else (232, 196, 190)
    head = mix(head, light, 0.32 * lateral * ~ahead * (edge > 0.16) * (edge < 0.50))
    head *= (1 + 0.05 * np.clip(1 - np.hypot(d - 25.4, (y - 13.0) * 0.55) / 3.4, 0, 1))[..., None]   # the gill cover is a low cushion

    # The nape is scaled like the trunk, down to the height of the eye
    behind = np.interp(y, [18.0, 21.0, 24.0, 28.0], [25.5, 21.0, 18.5, 17.5] if female or young else [27.5, 25.0, 22.5, 20.5])
    head = mix(head, trunk, step(behind - (1.2 if female else 3.5), behind + (1.2 if female else 2.5), d + 2.0 * wander) * step(17.4, 19.0, y + wander))
    if female:
        # the stripes begin on the head: from the tip of the snout through the eye, and one more behind and above it
        bar, _ = polyline_distance(d, y, [(0.6, 14.9), (6.0, 16.2), (12.0, 17.6)])
        head = mix(head, (176, 38, 50), 0.80 * step(0.75, 0.45, bar + 0.4 * wander))
        ragged = 1.0 * wander + 0.7 * (noise(d / 0.6, y / 0.6, 53) - 0.5)
        bar, _ = polyline_distance(d, y, [(15.4, 17.2), (21.0, 17.0), (29.5, 17.4)])
        head = mix(head, (70, 32, 42), 0.88 * (bar + ragged < 0.66) * (np.abs((d - 19.2) % 4.2) > 0.65))
        bar, _ = polyline_distance(d, y, [(16.0, 20.6), (20.0, 22.0), (27.0, 23.5)])
        head = mix(head, (70, 32, 42), 0.86 * (bar + ragged < 0.62) * (np.abs((d - 18.0) % 3.8) > 0.6))
        # and a red one runs from the corner of the mouth over the cheek
        bar, _ = polyline_distance(d, y, [(7.0, 11.9), (11.5, 9.9), (16.0, 8.2), (20.0, 6.4)])
        head = mix(head, (198, 48, 66), 0.72 * step(0.60, 0.34, bar + 0.5 * wander) * (d > 7.0))
        head = mix(head, (255, 230, 226), 0.55 * step(9.0, 6.0, y + 0.25 * (d - 10) + 1.2 * wander) * step(24.0, 17.0, d))
        # the bright yellow lid over the eye
        lid = np.hypot(d - EYE["d"], y - EYE["y"])
        head = mix(head, (255, 214, 40), 0.95 * (lid < 2.45) * (y - EYE["y"] > 0.9))
    elif young:
        head = young_stripes(head, d, y)
    else:
        # the white of the lower jaw runs on over the throat, with an uneven border
        border = np.interp(d, [9.0, 12.0, 16.0, 20.0, 23.0], [10.0, 9.4, 8.2, 6.2, 3.0]) + 1.6 * wander
        border = np.where(d < MOUTH_CORNER + 0.4, lip - 0.3, border)
        head = mix(head, np.array((250, 248, 250), float), 0.95 * (d > 6.0) * step(border + 0.45, border - 0.45, y) * step(23.5, 20.5, d + wander))
    head *= (1 - 0.14 * step(GILL_RING - 0.30, GILL_RING - 0.10, ring) * (k > 1.8) * (k < 7.4))[..., None]
    head = mix(head, light, 0.42 * (ring > GILL_RING - 0.08) * (k > 2.0) * (k < 7.0))

    # The socket: a soft shadow round the eye.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head *= (1 - 0.18 * step(1.45, 1.05, socket) * (1 if not female else (y < EYE["y"] + 0.8)))[..., None]
    # The thick upper lip: a roll over the mouth, set off by a line; the cleft; two nostrils before the eye.
    roll = lip + np.interp(d, [0.0, 2.6, 6.0, 9.0, 10.6], [1.25, 1.5, 1.4, 1.0, 0.3])
    upper_lip = (d < 10.6) & (y > lip) & (y < roll)
    head = mix(head, (255, 176, 170) if female else (255, 112, 116) if young else (224, 172, 132), 0.62 * upper_lip * step(0.0, 0.7, y - lip))
    head *= (1 - 0.24 * (d < 10.6) * (np.abs(y - roll - 0.12) < 0.13))[..., None]
    head = mix(head, (110, 32, 44) if female or young else (74, 40, 40), 0.85 * (d < MOUTH_CORNER + 0.7) * (y > lip - 0.3) * (y < lip + 0.16))
    for spot_d, spot_y in ((9.6, 18.9), (10.6, 19.4)):
        head = mix(head, (110, 40, 40) if female else (84, 48, 40), 0.65 * (np.hypot(d - spot_d, y - spot_y) < 0.20))
    return head


def paint_jaw(form, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    if form == "female":
        colour = ramp(k, [1.0, 1.5, 2.0, 3.0, 4.0, 5.0], [(255, 178, 172), (255, 186, 182), (252, 200, 198), (254, 212, 208), (252, 214, 210), (252, 214, 211)])
        colour = mix(colour, (208, 66, 82), 0.62 * step(0.30, 0.12, np.abs(k - 2.0)) * step(1.0, 3.0, d))   # a red line along it
    elif form == "young":
        colour = ramp(k, [1.0, 2.0, 3.0, 5.0], [(255, 214, 120), (255, 222, 116), (255, 228, 122), (255, 232, 140)])
        colour = mix(colour, (252, 104, 104), 0.90 * step(7.0, 2.5, d))
    else:
        colour = ramp(k, [1.0, 2.0, 3.0, 5.0], [(255, 253, 254), (250, 249, 252), (240, 240, 245), (234, 234, 240)])
    colour *= (1 - 0.07 * step(0.30, 0.14, np.abs(k - 1.46)) * step(9.6, 7.0, d))[..., None]     # the lower lip ends in a fold
    return mix(colour, (132, 60, 66), 0.55 * (k < 1.10))


def paint_eye(form, attrs):
    """A bright iris with a paler ring round the pupil and one highlight; the female's upper rim is part of the yellow lid."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    if form == "female":
        colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(240, 96, 78), (226, 62, 56), (206, 50, 48)])
        ring, rim = (255, 206, 96), (150, 44, 48)
        colour = np.where(((radius > 0.72) & (b > 0.30 * EYE["radius"]))[..., None], (255, 212, 48), colour)
    elif form == "young":
        colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(255, 92, 60), (244, 62, 44), (226, 52, 40)])
        ring, rim = (255, 206, 84), (176, 34, 36)
    else:
        colour = ramp(b / EYE["radius"], [-0.9, 0.0, 0.9], [(208, 168, 98), (184, 138, 74), (140, 98, 58)])
        ring, rim = (244, 214, 128), (88, 58, 48)
    colour = mix(colour, ring, 0.90 * (radius < 0.56))
    colour = np.where((radius < 0.44)[..., None], (14, 18, 24), colour)
    colour = np.where(((radius > 0.90) & ((b < 0.30 * EYE["radius"]) | (form != "female")))[..., None], rim, colour)
    colour = np.where((np.maximum(np.abs(a + 0.34), np.abs(b - 0.38)) < 0.15)[..., None], (244, 248, 255), colour)
    return colour, radius <= 1.03


THIN = 0.118    # half the width of a ray one texel thick


def rays_of(fin_map, colour, ray_colour, thickness, strength=1.0, branch=0.55, first_spines=0):
    """Draws the rays over a membrane. Soft rays split in two beyond `branch` of their length."""
    lines = fin_map.ray < thickness
    twig = (np.abs(fin_map.across - 0.5) * fin_map.gap < thickness) & (fin_map.along > branch) & fin_map.inside & (fin_map.cell >= first_spines)
    return mix(colour, ray_colour, strength * (lines + 0.45 * twig * ~lines))


def paint_dorsal(form, m, first):
    """One fin on two sheets: `first` is the number of the ray the sheet begins with."""
    number, along = first + m.cell + m.across, m.along
    if form == "female":
        colour = ramp(along, [0.0, 0.45, 0.80, 1.0], [(236, 104, 106), (255, 122, 128), (246, 118, 146), (200, 138, 214)])
        lobe = ramp(along, [0.0, 0.30, 0.65, 1.0], [(240, 146, 84), (255, 204, 70), (255, 230, 72), (255, 232, 110)])
        colour = mix(colour, lobe, step(14.6, 17.2, number + 0.8 * along))
        ray = mix(np.broadcast_to(np.array((184, 70, 78), float), colour.shape), (212, 146, 48), step(14.6, 17.2, number))
        # the violet front margin runs out along the longest ray
        colour = mix(colour, (176, 108, 160), 0.70 * step(0.85, 1.0, along) * step(18.6, 17.4, number) * (number > 13))
    else:
        colour = ramp(along, [0.0, 0.45, 0.80, 1.0], [(166, 148, 156), (178, 172, 188), (172, 192, 214), (194, 230, 255)])
        lobe = ramp(along, [0.0, 0.35, 0.75, 1.0], [(170, 164, 174), (186, 196, 206), (180, 208, 228), (206, 234, 255)])
        colour = mix(colour, lobe, step(13.0, 16.0, number))
        colour = mix(colour, (90, 100, 124), 0.55 * step(18.4, 19.0, number) * step(0.45, 0.9, along))      # dusky inside the lobe
        colour = mix(colour, (184, 216, 242), 0.70 * (np.abs(number - 17.75) < 0.42) * step(0.35, 0.6, along))        # the pale filament
        ray = np.array((108, 108, 126), float)
    colour = colour * (1 + 0.06 * (noise(number * 1.6, along * 5, 7) - 0.5) - 0.12 * step(0.14, 0.0, along))[..., None]
    colour = mix(colour, ray, 0.45 * (m.ray < THIN))
    notch = np.interp(number, [0, 2, 9, 11, 12.5], [0.30, 0.30, 0.24, 0.16, 0.02])  # the membrane dips behind each spine
    dip = np.where(m.across < 0.62, m.across / 0.62, (1 - m.across) / 0.38)
    return colour, m.inside & (along <= 1 - notch * dip)


def paint_anal(form, m):
    number, along = m.cell + m.across, m.along
    if form == "female":
        colour = ramp(along, [0.0, 0.40, 0.85, 1.0], [(248, 150, 150), (240, 116, 124), (214, 96, 134), (176, 108, 186)])
        colour = mix(colour, ramp(along, [0.0, 0.4, 1.0], [(250, 188, 116), (255, 214, 72), (250, 222, 96)]), step(8.4, 10.0, number + 0.4 * along))
        ray = mix(np.broadcast_to(np.array((184, 72, 84), float), colour.shape), (204, 138, 46), step(8.4, 10.0, number))
        colour = mix(colour, (186, 110, 182), 0.75 * step(6.6, 7.8, number) * step(9.2, 8.8, number) * step(0.35, 0.7, along))
    else:
        colour = ramp(along, [0.0, 0.35, 0.80, 1.0], [(214, 206, 214), (192, 196, 208), (176, 196, 218), (200, 232, 255)])
        colour = mix(colour, (92, 98, 120), 0.55 * step(9.3, 10.0, number) * step(0.35, 0.8, along))
        colour = mix(colour, (184, 214, 242), 0.70 * (np.abs(number - 8.75) < 0.42) * step(0.35, 0.6, along))
        ray = (96, 98, 116)
    colour = colour * (1 + 0.06 * (noise(m.position * 24, along * 5, 11) - 0.5) - 0.10 * step(0.12, 0.0, along))[..., None]
    colour = rays_of(m, colour, ray, THIN, 0.42, branch=0.6, first_spines=3)
    return colour, m.inside & (along <= 1 - np.where(m.cell < 3, 0.14, 0.03) * np.sin(np.pi * m.across))


def paint_caudal(form, m):
    outer = np.abs(m.position - 0.5) * 2
    if form == "female":
        colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [CAUDAL_BASE[form], (255, 218, 64), (255, 232, 74), (250, 226, 100)])
        colour = mix(colour, (226, 120, 62), 0.60 * step(0.86, 0.97, outer) * step(1.0, 0.45, m.along))     # reddish along its edges
        ray = (208, 148, 34)
    else:
        colour = ramp(m.along, [0.0, 0.35, 0.72, 1.0], [CAUDAL_BASE[form], (184, 204, 214), (160, 176, 198), (176, 200, 222)])
        colour = mix(colour, (82, 80, 104), 0.70 * step(0.62, 0.84, m.along) * step(0.80, 0.62, outer))                 # a dusky band before the hind edge
        colour = mix(colour, (190, 218, 242), 0.80 * step(0.84, 0.93, outer) * step(0.05, 0.35, m.along))      # pale blue filaments
        ray = (92, 98, 118)
    colour = colour * (1 + 0.06 * (noise(m.position * 30, m.along * 6, 12) - 0.5))[..., None]
    return rays_of(m, colour, ray, THIN, 0.42, branch=0.42), m.inside & (m.along <= 1 - 0.02 * np.sin(np.pi * m.across))


def paint_pectoral(form, m):
    if form == "female":
        colour = ramp(m.along, [0.0, 0.18, 0.55, 1.0], [(236, 104, 100), (250, 146, 134), (255, 184, 164), (252, 206, 184)])
        colour = mix(colour, (206, 74, 78), 0.45 * step(0.12, 0.02, m.position))
        ray = (206, 100, 94)
    else:
        colour = ramp(m.along, [0.0, 0.20, 0.55, 1.0], [(170, 86, 78), (196, 104, 90), (190, 124, 116), (142, 118, 130)])
        dark = np.maximum(step(0.22, 0.04, m.position) * step(0.10, 0.40, m.along), 0.75 * step(0.80, 1.0, m.along) * step(0.80, 0.30, m.position))
        colour = mix(colour, (62, 56, 78), 0.80 * dark)
        ray = (116, 62, 66)
    return rays_of(m, colour, ray, THIN, 0.45, branch=0.5), m.inside & (m.along <= 1 - 0.045 * (1 - np.abs(2 * m.across - 1)))


def paint_pelvic(form, m):
    if form == "female":
        colour = ramp(m.along, [0.0, 0.4, 1.0], [(250, 150, 150), (240, 104, 110), (236, 116, 112)])
        colour = mix(colour, (214, 156, 214), 0.80 * step(0.20, 0.06, m.position))
        ray = (190, 66, 78)
    else:
        colour = ramp(m.along, [0.0, 0.4, 1.0], [(196, 190, 198), (134, 138, 156), (104, 110, 134)])
        colour = mix(colour, (184, 216, 244), 0.85 * step(0.20, 0.06, m.position))
        ray = (84, 86, 108)
    return rays_of(m, colour, ray, THIN, 0.42, first_spines=1), m.inside & (m.along <= 1 - 0.05 * np.sin(np.pi * m.across))


def paint_young_fin(name, m):
    """Clear yellow; the front of the dorsal and the anal fin edged with orange, as is the rim of the tail fin near its root."""
    colour = ramp(m.along, [0.0, 0.35, 1.0], [CAUDAL_BASE["young"] if name == "caudal" else (250, 192, 30), (255, 218, 38), (255, 228, 66)])
    if name in ("dorsal_1", "anal"):
        colour = mix(colour, (255, 140, 36), 0.70 * step(0.55, 0.95, m.along) * (step(0.75, 0.45, m.position) if name == "anal" else 1))
    if name == "caudal":
        colour = mix(colour, (250, 160, 36), 0.55 * step(0.86, 0.97, np.abs(m.position - 0.5) * 2) * step(0.8, 0.3, m.along))
    colour = colour * (1 + 0.05 * (noise(m.position * 24, m.along * 5, 14) - 0.5) - 0.08 * step(0.12, 0.0, m.along) * (name != "caudal"))[..., None]
    return rays_of(m, colour, (226, 158, 20), THIN, 0.40, branch=0.45)


FIN_PAINTERS = {"dorsal_1": lambda form, m: paint_dorsal(form, m, 0), "dorsal_2": lambda form, m: paint_dorsal(form, m, DORSAL_SPLIT - 1),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"female": (("mouth", (150, 66, 72)), ("gills", (150, 52, 60)), ("crease", (206, 106, 108)), ("teeth", (255, 252, 240))),
         "male": (("mouth", (140, 74, 74)), ("gills", (110, 58, 58)), ("crease", (166, 118, 116)), ("teeth", (255, 252, 240))),
         "young": (("mouth", (170, 70, 68)), ("gills", (190, 92, 24)), ("crease", (226, 156, 30)), ("teeth", (250, 112, 108)))}     # no fangs to be seen yet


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
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)
    alpha &= ~SKIN_CUT
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(form, attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_map = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        fin_colour, fin_alpha = painter("female" if form == "young" else form, fin_map)
        # between a filament and the short ray beside it the map leaves gaps: they take the colour of their surroundings
        gaps = outline(parts[name], name) & mask & (~fin_map.inside | (name == "caudal"))
        if name in ("dorsal_2", "anal", "caudal"):      # a filament stays whole down to its tip
            for base, tip in sorted(parts[name].rays, key=lambda ray: -np.hypot(*(ray[1] - ray[0])))[:2 if name == "caudal" else 1]:
                gaps |= mask & (paintkit.segment_distance(attrs[..., 0], attrs[..., 1], base, tip)[0] < 0.24)
        if form == "young":     # the female's fin in other colours, without its long tip
            fin_colour, rays = paint_young_fin(name, fin_map), np.asarray(parts[name].rays)
            if name in YOUNG_FIN_LENGTH:
                lengths = np.hypot(*(rays[:, 1] - rays[:, 0]).T)
                fin_alpha &= fin_map.along * np.interp(fin_map.cell + fin_map.across, np.arange(len(lengths)), lengths) <= YOUNG_FIN_LENGTH[name]
                # nor the gaps out there; those near the body are filled as ever
                gaps &= paintkit.polyline_distance(attrs[..., 0], attrs[..., 1], rays[:, 0])[0] < 0.4 * YOUNG_FIN_LENGTH[name]
        fin_colour, _ = paintkit.bleed(fin_colour, fin_alpha & mask, 12)
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha | gaps)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The bones of the male hang on those of the female and move with them.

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
    animkit.yaw_wave(idle, [("body", 0.5, 0), ("rear", 1.2, 50), ("tail", 2.0, 100), ("caudal_fin", 3.4, 150)])
    paddle(idle, 3, 46, 22, 18, lift=-4, offset=60)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-3 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -1.5 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.045 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at 0.8 lengths a second: it rows with its pectoral fins, two strokes a second, each lifting it a
    # hair, and holds the hind body almost straight.
    swim = animkit.Clip(1.0, 40)
    animkit.yaw_wave(swim, [("body", -0.4, 0), ("rear", 1.2, 60), ("tail", 2.2, 115), ("caudal_fin", 3.4, 175)], cycles=1)
    paddle(swim, 2, 58, 40, 26, lift=2)
    swim.track("root", "position", lambda phase: (0, -0.026 * animkit.sine(phase, 2, 60), 0))
    for side, sign in (("right", 1), ("left", -1)):
        swim.hold(f"pelvic_{side}", "rotation", (7, sign * 3, sign * 4))
    fold(swim, 0.60, 0.85)
    clips["swim"] = swim

    # Fleeing: now the tail drives, the dorsal fin lies in its groove, paired fins are pressed on.
    dart = animkit.Clip(0.17, 8)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 10.5, 55), ("tail", 15.0, 112), ("caudal_fin", 18.0, 172)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", fin_turn(side, (0.05, -0.10, 1), (-0.06, 1, 0)))
        dart.hold(f"pelvic_{side}", "rotation", (11, sign * 7, sign * 6))
    fold(dart, 0.25, 0.50)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and slap
    # back, then a pause with a twitch; gasping all the while. The root is lowered so that the flank rests on the
    # ground, and lifts a little whenever the fish arches.
    flop = animkit.Clip(1.3, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    lying = 7.0 * UNIT - (GROUND + 15.0 * UNIT)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, lying + 0.40 * max(0.0, -curl(phase)) + 0.13 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 11), ("rear", -17), ("tail", -19), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side in ("right", "left"):
        flop.rotate(f"pectoral_{side}", lambda phase, s=side: fin_turn(s, (0.14 + 0.35 * max(0.0, curl(phase)) if s == "right" else -0.06, -0.05, 1), (-0.1, 1, 0)))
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
    fish, fin_parts, form_faces = build()
    own = sum(len(mesh.faces) for mesh in fish.male.values())
    near, simple = (sum(len(mesh.faces) for mesh in group) for group in ([fish.mesh(name) for name in fish.far], fish.far.values()))
    print(f"{len(fish.faces())} faces and {own} of the male's own; from afar {fish.far_faces()}, the {simple} on *_far bones instead of {near}")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for colour_form, file in TEXTURES.items():
        picture = layout_picture(form_faces[colour_form]) if args.layout else paint(colour_form, form_faces[colour_form], fin_parts[colour_form])
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *picture)
        if args.layout:
            for part, fin in fin_parts[colour_form].items():
                print(colour_form, part, fin.size(DENSITY))
            loft_low, loft_high = Loft(rings(colour_form), DENSITY, anchor=WIDEST).bounds()
            print("skin", loft_high - loft_low, "eye", EYE_SIZE)
    if not args.layout:     # the young share the female's shape, so also her layout
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint("young", form_faces["female"], fin_parts["female"]))
    for colour_form in TEXTURES:
        check_layout(form_faces[colour_form])
