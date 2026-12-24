"""Chum salmon (Oncorhynchus keta): the silver fish of the open sea and the male in his "calico" spawning dress. Model, two
textures and animations.

    python tools/species/chum_salmon.py            writes the four asset files
    python tools/species/chum_salmon.py --layout   writes textures that show the layout instead

An adult of 65 cm total length at real size: 16 units to the block, so 10.4 units from the snout to the corners of the
tail fin. Everything below is given in hundredths of that length: `d` behind the tip of the snout, `y` above the lowest
point of the belly, `x` from the middle. Only the finished model is brought to size, by `place`. The proportions are
measured on a male lying exactly side on, on fish seen under water and on a silver one held up by an angler: head 21 % of
the length, 23 % in the male, tail stalk 6.5 %, dorsal fin from 46 %, a long anal fin from 68 %, pectoral fin 14 %.

The spawning male has a higher nape, a longer, hooked snout and jaws that gape in front, set with the large teeth the fish
is also called dog salmon for. So the front of the body, as far as the first joint, is built twice: `body_male` and
`jaw_male` replace the usual ones. Both lie in the same place on the texture, as he has a texture of his own.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "chum_salmon"
WIDTH, HEIGHT = 512, 256
UNIT = 0.104        # units in one hundredth of the length
GROUND = 0.35       # height of the belly in units: the tip of the anal fin reaches down to about 0
DENSITY = 4.8       # texels per hundredth: a texel is 1.35 mm of fish
EYE_DENSITY = 8.5
AXIS = 10.2         # height of the middle of the tail


def place(point):
    """From hundredths of the length to the units of the model."""
    x, y, d = point
    return x * UNIT, GROUND + y * UNIT, (d - 50) * UNIT


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (16.0, 16.0, 2.00, 4.40),
    (21.0, 17.0, 1.20, 4.75),
    (27.5, 17.95, 0.50, 5.02),
    (35.0, 18.6, 0.10, 5.15),
    (42.0, 18.8, 0.00, 5.08),
    (49.5, 18.4, 0.20, 4.80),
    (57.0, 17.2, 0.85, 4.25),
    (65.0, 15.9, 1.95, 3.50),
    (72.5, 14.75, 3.70, 2.65),
    (79.5, 13.75, 6.05, 1.90),
    (84.5, 13.4, 6.95, 1.45),
    (88.5, 13.55, 6.85, 1.05),
    (94.0, 13.6, 6.80, 0.80),
])
# How much higher the male's back is in front of the dorsal fin.
NAPE = Profile(("more",), [(15.0, 0.6), (21.0, 1.1), (27.5, 1.5), (35.0, 1.55), (42.0, 1.05), (49.5, 0.35), (57.0, 0.0)])
JOINTS = (57.0, 79.5, 88.5)       # body | rear | tail | caudal fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back.
BODY_SHAPE = [(0.36, 0.028), (0.68, 0.110), (0.900, 0.270), (1.00, 0.50), (0.945, 0.700), (0.75, 0.865), (0.41, 0.965)]
TAIL_SHAPE = [(0.42, 0.040), (0.75, 0.140), (0.94, 0.300), (1.00, 0.50), (0.94, 0.70), (0.74, 0.860), (0.41, 0.960)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate


def snout(d, top_y, *rows):
    """A ring of the upper jaw: the middle of the back, then points as (x, y) down to the lip. The palate closes it below."""
    wide, lip = rows[-1]
    sweep = (0.0, 0.0, 0.08, 0.18, 0.25, 0.25, 0.25, 0.25, 0.25)
    points = [(0.0, top_y), *rows, (0.66 * wide, lip - 0.03), (0.33 * wide, lip - 0.03), (0.0, lip - 0.03)]
    return [(d + s, x, y) for s, (x, y) in zip(sweep, points)]


class Usual:
    """The head of the silver fish, ring by ring: d, half width x and height y of every point. Point 3 is the edge of the
    skull over the eye; between points 3 and 4 lies the flat that carries the eye, between 4 and 5 the upper jaw bone."""
    head = [
        [(0.00, 0.00, 10.7), (0.03, 0.38, 10.62), (0.12, 0.72, 10.4), (0.28, 0.94, 10.05), (0.40, 1.00, 9.7), (0.45, 0.95, 9.25), (0.42, 0.62, 9.2), (0.38, 0.31, 9.2), (0.35, 0.0, 9.2)],
        snout(1.80, 12.1, (0.92, 12.0), (1.62, 11.6), (2.00, 10.9), (2.12, 9.80), (2.00, 8.75)),
        snout(5.60, 13.35, (1.45, 13.2), (2.45, 12.65), (2.95, 11.65), (3.20, 8.70), (3.08, 7.30)),
        [(9.80, 0.00, 14.5), (9.80, 1.65, 14.33), (9.80, 2.85, 13.7), (9.85, 3.50, 12.5), (9.90, 3.92, 8.20), (9.90, 3.78, 6.1), (9.90, 3.00, 4.75), (9.90, 1.70, 4.2), (9.90, 0.0, 4.05)],
        # edge of the preopercle, sweeping forward to the throat
        [(14.6, 0.00, 15.7), (14.6, 1.90, 15.5), (14.9, 3.40, 14.75), (15.2, 4.15, 13.2), (15.4, 4.55, 8.8), (15.0, 4.38, 5.7), (14.0, 3.50, 3.6), (13.1, 1.90, 2.9), (12.7, 0.0, 2.75)],
        # rear edge of the gill cover
        [(18.9, 0.00, 16.75), (19.0, 2.00, 16.55), (19.5, 3.60, 15.6), (20.4, 4.55, 13.8), (21.0, 4.95, 9.4), (20.5, 4.75, 5.8), (18.9, 3.70, 3.1), (17.3, 2.00, 2.1), (16.5, 0.0, 1.95)],
    ]
    corner = 3      # the ring at the corner of the mouth, just behind the eye
    eye = dict(d=7.75, y=10.55, radius=1.12)
    # the lower jaw: d, half width of the lip, height of the lip and of the lower edge
    jaw = [(0.50, 0.92, 9.15, 8.45), (2.10, 1.95, 8.65, 7.30), (5.90, 2.97, 7.22, 5.65), (10.2, 3.92, 6.02, 3.80)]


class Male:
    """The spawning male: longer in front of the eye, the snout hooked, his jaws arched apart behind the knob of the lower one."""
    head = [
        [(0.42, 0.00, 11.0), (0.36, 0.34, 10.92), (0.30, 0.60, 10.7), (0.25, 0.76, 10.3), (0.25, 0.76, 9.8), (0.40, 0.62, 9.05), (0.42, 0.40, 9.0), (0.42, 0.20, 9.0), (0.42, 0.0, 9.0)],
        snout(2.00, 12.75, (0.90, 12.65), (1.55, 12.2), (1.86, 11.6), (1.95, 11.0), (1.84, 10.25)),
        snout(5.60, 14.1, (1.32, 13.95), (2.28, 13.4), (2.78, 12.45), (3.00, 10.7), (2.90, 9.10)),
        snout(8.40, 14.85, (1.55, 14.7), (2.62, 14.05), (3.22, 12.9), (3.50, 9.40), (3.36, 7.75)),
        [(12.8, 0.00, 16.0), (12.8, 1.78, 15.8), (12.8, 3.08, 15.05), (12.85, 3.76, 13.6), (12.9, 4.18, 8.7), (12.9, 4.02, 6.3), (12.9, 3.20, 4.7), (12.9, 1.80, 4.05), (12.9, 0.0, 3.9)],
        [(17.0, 0.00, 17.2), (17.0, 2.00, 17.0), (17.3, 3.60, 16.1), (17.6, 4.40, 14.4), (17.8, 4.80, 9.4), (17.4, 4.60, 5.9), (16.4, 3.68, 3.5), (15.4, 1.98, 2.7), (15.0, 0.0, 2.55)],
        [(21.2, 0.00, 18.35), (21.3, 2.08, 18.12), (21.8, 3.80, 17.05), (22.8, 4.78, 14.95), (23.6, 5.18, 9.9), (23.0, 4.96, 6.0), (21.3, 3.85, 3.0), (19.6, 2.08, 1.9), (18.8, 0.0, 1.75)],
    ]
    corner = 4
    eye = dict(d=10.6, y=10.95, radius=1.02)
    jaw = [(0.30, 0.62, 8.95, 7.75), (1.70, 1.15, 9.25, 6.95), (2.90, 1.78, 8.25, 6.45), (5.60, 2.58, 8.00, 5.75), (8.70, 3.25, 7.30, 5.00), (13.2, 4.08, 6.20, 3.87)]


STEP = (0.0, 0.0, 0.0, 0.34, 0.50, 0.46, 0.30, 0.12, 0.0)   # how far the gill cover stands out from the shoulder
# Counted from the edge of the gill cover, which has the number 0 on both heads:
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 9, 10


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(ds, shape, more=0.0):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep. `more` is 1 for the male."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    ring = []
    for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)]):
        back = top(d) + more * NAPE("more", d)
        ring.append((fx * OUTLINE("w", d) * (1 + 0.02 * more * NAPE("more", d)), back - fy * (back - bot(d)), d))
    return np.array(ring)


def points_of(rows):
    return np.array([(x, y, d) for d, x, y in rows], float)


def rings(sex):
    head = [points_of(ring) for ring in sex.head]
    away, more = np.array(STEP), float(sex is Male)
    shoulder = head[-1] - np.stack([away, np.zeros(POINTS), np.where(away > 0, -0.10, 0)], axis=1)
    # the flesh of the tail stalk ends in a blunt, rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.7, 1.5, 2.5, 3.2, 3.5, 3.2, 2.5, 1.5, 0.7)
    return [
        *head,
        shoulder,
        section([27.5, 27.5, 27.7, 28.1, 28.4, 28.0, 27.2, 26.4, 26.1], BODY_SHAPE, more),
        section(35.0, BODY_SHAPE, more),
        section(42.0, BODY_SHAPE, more),
        section(49.5, BODY_SHAPE, more),
        section(JOINTS[0], BODY_SHAPE),
        section(65.0, BODY_SHAPE),
        section(72.5, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


EYE_RIM = 1.24  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(Usual.eye["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 127), "dorsal": (90, 127), "anal": (90, 186), "pectoral": (184, 127), "pelvic": (184, 186), "jaw": (290, 127), "adipose": (290, 186),
          "eye": (330, 186), "mouth": (384, 127), "gills": (394, 127), "teeth_up": (384, 142), "teeth_low": (384, 156)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = float(bot(d) if down else top(d))
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END, ADIPOSE_START, ADIPOSE_END = 46.2, 56.4, 68.0, 79.4, 75.6, 78.0


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.7], np.linspace(DORSAL_START + 1.5, DORSAL_END, 11)])
    dorsal = lean(bases, [3.0, 6.2, 9.0, 10.0, 9.7, 8.9, 8.0, 7.2, 6.4, 5.7, 5.1, 4.6, 4.1], np.interp(np.arange(13), [0, 2, 12], [41, 43, 56]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.6], np.linspace(ANAL_START + 1.3, ANAL_END, 13)])
    anal = lean(bases, [2.8, 5.6, 8.0, 8.7, 8.4, 7.7, 7.0, 6.3, 5.7, 5.2, 4.7, 4.3, 3.9, 3.6, 3.3], np.interp(np.arange(15), [0, 2, 14], [36, 39, 54]), down=True)
    # The adipose fin: a slender fleshy lobe, narrow at its foot and rounded behind.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (76.8, 15.9)), (foot(76.2), (78.2, 16.7)), (foot(76.8), (79.9, 16.9)),
               (foot(77.3), (81.2, 16.4)), (foot(77.7), (81.5, 15.6)), (foot(ADIPOSE_END), (80.5, 14.7))]

    # Tail fin: broad, with a moderate fork and pointed corners.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.92, 1.0], [96.0, 96.15, 96.7, 97.7, 99.1, 100.0, 99.0])
    wide = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.92, 1.0], [0, 2.2, 4.6, 7.2, 9.7, 11.1, 11.6]) * np.sign(spread)
    caudal = [((88.6 + 0.9 * (1 - s), AXIS + 3.3 * t), (d, AXIS + h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [4.4, 6.2, 8.6, 11.0, 13.2, 14.1, 13.2])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-28, -10, 2]))
        base = np.array([0.3 * t, 1.15 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [4.6, 6.3, 7.9, 9.0, 9.2, 8.2])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -8, 9]))
        pelvic.append(((0.0, 0.95 * t), (length * np.cos(angle), 0.95 * t + length * np.sin(angle))))
    sheet = dict(pad=0.35)
    return {
        "dorsal": Fin(dorsal, [0, 2, 6, 12], embed=0.9, **sheet),
        "anal": Fin(anal, [0, 2, 6, 14], embed=0.9, **sheet),
        "adipose": Fin(adipose, [0, 2, 5], embed=0.7, **sheet),
        "caudal": Fin(caudal, [0, 3, 7, 13, 17, 20], embed=1.6, **sheet),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], embed=1.4, **sheet),
        "pelvic": Fin(pelvic, [0, 3, 9], embed=1.0, **sheet),
    }


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([3.30, 3.85, 20.4])
PECTORAL_ALONG = unit([0.42, -0.10, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.90, 0.95, 51.5])
PELVIC_ALONG = unit([0.34, -0.26, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))
DORSAL_PIVOT = (0, float(top(DORSAL_END)) - 0.4, DORSAL_END)    # it folds by shrinking towards the end of its base
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.4, ANAL_END)
JAW_PIVOT = (0, 6.15, 11.8)     # between the corners of both mouths


def unrolled(sex):
    """The skin with its place on the texture. The slope of the mouth is taken out there, so that the line where the
    jaws meet runs along a row of texels."""
    loft = Loft(rings(sex), DENSITY, anchor=WIDEST)
    for flat in loft.flat[:sex.corner]:
        flat[:, 1] += loft.flat[sex.corner][LIP, 1] - flat[LIP, 1]
    return loft


def patch(name, count=4):
    x, y = LAYOUT[name]
    return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]


def add_skin(sex, loft, corner, mesh_of):
    """The skin of the segments for which `mesh_of` names a mesh, with the front of the snout. The ring in the attributes is
    counted from the edge of the gill cover."""
    gill = len(sex.head) - 1

    def axis(i, points):
        """The middle of the body between these rings: one height for all would turn faces of the low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = mesh_of(i - gill)
        if mesh is None:
            continue
        attrs = [(*a[:4], a[4] - gill, a[5]) for a in attrs]
        if i < sex.corner and k >= LIP:     # palate and back of the mouth
            if i == sex.corner - 1:
                mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
            elif k == LIP and side > 0:     # the flat palate needs no more than one face from lip to lip
                mesh.add([points[0], points[1], points[1] * (-1, 1, 1), points[0] * (-1, 1, 1)], patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == gill:                     # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(i, points), island="skin", attrs=attrs, mirrored=side < 0)
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 8]):
            mesh_of(-gill).add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (1.5, -0.6 * (j >= LIP)) for j in corners], outward=(0, 0, -1),
                               island="skin", mirrored=True)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, 9.0, 50))
    body = model.bone("body", "root", (0, 9.0, 35))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", DORSAL_PIVOT)
    model.bone("anal_fin", "rear", ANAL_PIVOT)
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft, his = unrolled(Usual), unrolled(Male)
    corner = np.array(LAYOUT["skin"]) - np.minimum(loft.bounds()[0], his.bounds()[0])
    add_skin(Usual, loft, corner, lambda i: body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal)
    model.male.update(body=Mesh(), jaw=Mesh())
    add_skin(Male, his, corner, lambda i: model.male["body"] if i < FIRST_REAR else None)
    gill = len(Usual.head) - 1

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends. It shows
    # the skin that lies over it.
    for index, mesh, few in ((FIRST_REAR, rear, list(range(POINTS))), (FIRST_TAIL, tail, [0, 2, 4, 6, 8]), (FIRST_CAUDAL, caudal, [0, 2, 4, 6, 8])):
        ring, flat = loft.rings[gill + index][few], loft.flat[gill + index][few] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        depth = 0.6 + 0.45 * ring[:, 0].max()
        inner = (ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, depth)
        for k in range(len(few) - 1):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (depth * DENSITY, 0), flat[k], flat[k + 1], flat[k + 1] - (depth * DENSITY, 0)], inside=centre, island="skin", mirrored=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat = loft.rings[gill + FIRST_CAUDAL], loft.flat[gill + FIRST_CAUDAL] + corner + (1, 0)
    distant = Mesh()
    for mesh, points in ((caudal, (0, 2, 4, 6, 8)), (distant, (0, WIDEST, 8))):
        for k, m in zip(points, points[1:]):
            corners = [(k, 1), (m, 1), (m, -1), (k, -1)]
            mesh.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] for j, _ in corners], outward=(0, 0, 1), island="skin", mirrored=True)

    add_jaw(jaw, Usual)
    low = add_jaw(model.male["jaw"], Male)
    far_eye = add_eyes(body, loft, Usual)
    add_eyes(model.male["body"], his, Male)
    # His teeth stand on the lips: on the snout, and on the edge of the lower jaw round its knob.
    lips = his.rings
    add_teeth(model.male["body"], "teeth_up", [lips[i][LIP] for i in range(4)], -1)
    add_teeth(model.male["jaw"], "teeth_low", low[:4], 1)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "rear"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, gill + FIRST_REAR), "rear": (gill + FIRST_REAR, gill + FIRST_TAIL), "tail": (gill + FIRST_TAIL, gill + FIRST_CAUDAL),
                                 "caudal_fin": (gill + FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=Usual.corner, lip=LIP, eye=far_eye, keep=("caudal", "adipose"), without=("jaw",), tolerance=0.0072)
    model.far["caudal_fin"].faces += distant.faces

    # Everything is in place: from hundredths of the length to units.
    meshes = [*(bone.mesh for bone in model.bones.values()), *model.far.values(), *model.male.values()]
    faces = {id(face): face for mesh in meshes for face in mesh.faces}
    for face in faces.values():
        face.points = [place(point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = place(bone.pivot)
    return model, parts


def add_jaw(mesh, sex):
    """The lower jaw: a wedge of its own, so that the mouth can open. Returns the points of its lip."""
    points = []
    for d, w, lip, low in sex.jaw:
        ring = np.array([(0, lip - (0.06 if d < 1 else 0.35), d), (w, lip, d), (0.82 * w, low + 0.33 * (lip - low), d), (0.45 * w, low + 0.07 * (lip - low), d), (0, low, d)])
        ring[:, 2] += np.interp(d, [sex.jaw[0][0], 5.0], [0.45, 0.0]) * ring[:, 0] / w      # round when seen from above
        ring[:, 2] += np.interp(d, [sex.jaw[0][0], 3.5], [1.0, 0.0]) * (lip - ring[:, 1]) / (lip - low)      # and with a receding chin
        points.append(ring)
    loft = Loft(points, DENSITY, anchor=1)
    for flat in loft.flat:
        flat[:, 1] -= flat[1, 1]
    corner = np.array(LAYOUT["jaw"]) + 1 - np.concatenate([flat[1:] for flat in loft.flat]).min(axis=0)
    for i, k, side, points, flat, attrs in loft.quads():
        centre = np.mean([np.mean(ring[:, 1]) for ring in loft.rings[i:i + 2]])
        if k == 0:
            mesh.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=(0, centre, np.mean([p[2] for p in points])), island="jaw", attrs=attrs, mirrored=side < 0)
    front = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            mesh.add([front[j] * (side, 1, 1) for j in corners], [loft.flat[0][max(j, 1)] + corner + (1, 0) for j in corners], outward=(0, 0, -1), island="jaw", mirrored=True)


    return [ring[1] for ring in loft.rings]


TOOTH, TOOTH_ROWS = 1.2, 7      # how far the teeth stand out of the lip, and the rows of texels they have


def add_teeth(mesh, island, edge, way):
    """A strip of teeth along an edge given from the front backwards. `way` is 1 for teeth that stand up."""
    x, y = LAYOUT[island]
    along = 0.0
    for a, b in zip(edge, edge[1:]):
        length = float(np.linalg.norm(b - a)) * DENSITY
        points = [a - (0.10, 0.25 * way, 0), b - (0.10, 0.25 * way, 0), b + (0, TOOTH * way, -0.1), a + (0, TOOTH * way, -0.1)]
        low, high = (y + TOOTH_ROWS, y) if way > 0 else (y, y + TOOTH_ROWS)
        for side in (1, -1):
            mesh.add([p * (side, 1, 1) for p in points], [(x + along, low), (x + along + length, low), (x + along + length, high), (x + along, high)], outward=(side, 0, 0),
                     island=island, mirrored=side < 0, attrs=[(along / DENSITY, 0), ((along + length) / DENSITY, 0), ((along + length) / DENSITY, 1), (along / DENSITY, 1)])
        along += length


def add_eyes(body, loft, sex):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns a flat square that
    stands for the right one from afar."""
    eye, last = sex.eye, sex.corner
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((last - 1, 3), (last, 3), (last, 4), (last - 1, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, eye["y"], eye["d"]])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height, angles=np.arange(8) * 45 + 22.5):
        radius, points = eye["radius"] * share, []
        for angle in np.radians(angles):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    outer, inner = circle(EYE_RIM, -0.10), circle(0.72, 0.36)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
    faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(1.1, 0.4, (45, 135, 225, 315))]


# ---------------------------------------------------------------------------------------------
# Textures. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. The game lights the
# back fully and the flanks at less than half, so the flanks are painted much lighter than they are to appear.

# The trunk from the back (0) round to the belly (1).
TRUNK = {
    "usual": ([0.00, 0.10, 0.19, 0.27, 0.35, 0.45, 0.60, 0.74, 0.88, 1.00],
              [(38, 76, 94), (46, 92, 110), (76, 128, 142), (134, 180, 190), (198, 224, 232), (234, 245, 252), (244, 251, 255), (247, 252, 255), (247, 251, 254), (240, 245, 247)]),
    "male": ([0.00, 0.10, 0.20, 0.32, 0.44, 0.56, 0.68, 0.80, 0.90, 1.00],
             [(70, 76, 44), (84, 92, 52), (124, 134, 78), (172, 182, 112), (206, 212, 142), (222, 222, 156), (212, 210, 148), (176, 174, 128), (136, 136, 112), (122, 122, 106)])}
HEAD_TONES = ([0.00, 0.12, 0.24, 0.38, 0.54, 0.70, 0.86, 1.00], {
    "usual": [(34, 70, 84), (42, 84, 98), (78, 120, 130), (158, 186, 192), (216, 229, 235), (240, 246, 250), (252, 253, 254), (246, 247, 246)],
    "male": [(60, 66, 38), (72, 80, 44), (110, 120, 64), (162, 168, 92), (200, 200, 114), (206, 204, 128), (186, 186, 138), (156, 158, 134)]})
PREOPERCLE_EDGE = [(14.5, 14.0), (15.3, 11.8), (15.6, 9.0), (15.2, 6.4), (14.2, 4.5), (12.8, 3.6)]     # downwards
FORM = ([0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 0.82, 0.92, 1.0], [0.93, 0.97, 1.0, 1.02, 1.02, 0.99, 0.95, 0.95, 0.98])
# The "calico" bars of the male: middle, half width, upper and lower end, how much of them is claret and not slate, strength.
BARS = [(32.6, 0.50, 11.6, 8.2, 0.10, 0.8), (35.0, 0.70, 11.9, 7.2, 0.25, 0.9), (38.2, 0.55, 11.8, 6.4, 0.45, 0.9), (41.6, 1.55, 12.8, 6.6, 0.80, 1.0), (44.9, 0.85, 15.4, 5.2, 0.95, 1.0),
        (47.6, 0.50, 10.0, 5.4, 1.0, 0.9), (51.3, 0.70, 15.0, 7.4, 0.85, 1.0), (54.6, 1.45, 16.4, 5.4, 0.95, 1.0), (57.6, 0.45, 11.6, 6.4, 1.0, 0.85), (60.7, 1.00, 14.4, 7.6, 0.40, 1.0),
        (64.4, 1.60, 14.2, 6.4, 0.55, 1.0), (67.9, 0.50, 12.6, 8.4, 0.30, 0.9), (71.2, 1.20, 13.0, 7.8, 0.10, 1.0), (75.2, 0.60, 12.6, 9.0, 0.0, 0.85), (79.0, 0.95, 12.0, 9.2, 0.0, 0.70)]


def calico(colour, d, y, t):
    """Irregular upright bars over a dark stripe behind the head, with rose and cream between them. No edge of them is
    straight: streaks of scales run out of them upwards and downwards."""
    ragged = noise(d / 1.0, y / 1.5, 51) - 0.5
    streaks = noise(d / 0.55, y / 5.0, 52) - 0.5
    # cream where the bars are widest apart, and a rose blush that is strongest along their lower ends
    colour = mix(colour, (244, 236, 208), 0.60 * step(36.0, 44.0, d) * step(72.0, 60.0, d) * step(5.4, 7.6, y) * step(12.6, 10.6, y))
    rose = noise(d / 3.0, y / 2.2, 53)
    colour = mix(colour, (226, 100, 112), 0.72 * step(37.0, 43.0, d) * step(72.0, 64.0, d) * step(3.0, 4.6, y) * step(9.6, 6.4, y + 2.4 * (rose - 0.5) + 2.0 * streaks))
    # clouds of purple reach up to the back over the bars
    over = np.max([strength * claret * step(half + 1.6, half - 0.2, np.abs(d - at - 0.10 * (10.4 - y))) for at, half, _, _, claret, strength in BARS], axis=0)
    colour = mix(colour, (142, 70, 84), 0.50 * over * step(0.30, 0.62, rose + 0.6 * streaks) * step(10.0, 12.0, y) * step(18.4, 15.6, y))
    # the stripe that starts at the gill cover and breaks up into bars
    middle = np.interp(d, [22.0, 30.0, 43.0], [10.7, 10.5, 10.2]) + 0.8 * ragged
    broken = step(0.10, 0.45, noise(d / 1.3, y / 2.0, 54) + np.interp(d, [24.0, 40.0], [0.45, -0.05]))
    colour = mix(colour, (70, 70, 60), 0.74 * step(1.75, 0.85, np.abs(y - middle) + 1.2 * streaks) * step(45.0, 38.0, d) * broken)
    for at, half, high, low, claret, strength in BARS:
        lean_back = at + 0.14 * (10.4 - y)
        wide = half * (1 + 1.3 * ragged) * np.interp(y, [low, low + 1.2, high - 1.2, high], [0.70, 1.05, 1.05, 0.75])
        ends = step(low - 0.7, low + 0.4, y + 3.4 * streaks) * step(high + 0.7, high - 0.6, y + 3.4 * streaks)
        inside = step(wide + 0.20, wide - 0.16, np.abs(d - lean_back + 1.3 * ragged)) * ends
        ink = np.array((62, 58, 64)) * (1 - claret) + np.array((116, 34, 62)) * claret
        faded = np.interp(y, [low, 9.0, 12.0, high], [0.74, 0.90, 0.80, 0.45])       # they fade out towards the back
        colour = mix(colour, ink, strength * faded * inside)
    return colour


def paint_trunk(form, d, t, y, xs, ys):
    """The scaled part of the body. A chum salmon has no black spots, neither on its back nor on its tail."""
    wander = noise(d / 3.4, t * 7, 21) - 0.5
    colour = ramp(t + (0.022 if form == "usual" else 0.05) * wander, *TRUNK[form])
    if form == "usual":
        # a breath of violet over the silver, and of sea green where it meets the back
        colour = mix(colour, (230, 230, 253), 0.34 * step(0.40, 0.48, t) * step(0.66, 0.56, t))
        colour = mix(colour, (150, 208, 206), 0.34 * step(0.20, 0.27, t) * step(0.40, 0.33, t))
    else:
        colour = mix(colour, (226, 208, 120), 0.45 * step(70.0, 86.0, d) * step(0.18, 0.40, t))     # the tail stalk is yellowish
        cloud = noise(d / 3.0, y / 2.6, 33) * 0.65 + noise(d / 1.3, y / 1.2, 34) * 0.35
        colour = mix(colour, (92, 98, 60), 0.34 * step(0.50, 0.76, cloud) * step(0.10, 0.22, t) * step(0.60, 0.40, t))
        colour = calico(colour, d, y, t)
    # Scales are only a few texels long here: rows of slightly lighter and darker ones, no more.
    row = ys // 2
    inside = step(0.97, 0.84, t) * step(0.05, 0.20, t)
    shimmer = 0.6 * (cell_random((xs + 2 * (row % 2)) // 3, row, 23) - 0.5) + 0.45 * ((row % 2) - 0.5) - 0.40 * ((xs + 2 * (row % 2)) % 3 == 2)
    colour = colour * (1 + 0.085 * shimmer * inside + 0.05 * (noise(d / 2.6, t * 9, 1) - 0.5))[..., None]
    return colour * np.interp(t, *FORM)[..., None]


def on_usual_head(form, d):
    """The place on the usual head that answers to a place on this one: the same painter serves both."""
    return np.interp(d, [0.3, 10.6, 12.9, 17.8, 23.6, 28.4], [0.0, 7.75, 9.9, 15.4, 21.0, 26.0]) if form == "male" else d


def paint_head(form, x, y, d, t):
    """Smooth and without scales: a dark crown, silver or olive cheeks. `d` is the place on the usual head."""
    male = form == "male"
    cloud = noise(d / 2.3, y / 2.0, 2) * 0.65 + noise(d / 1.0, y / 0.9, 3) * 0.35
    head = ramp(t + 0.05 * (cloud - 0.5), HEAD_TONES[0], HEAD_TONES[1][form])
    side = step(0.20, 0.32, t) * step(0.82, 0.70, t)
    head = mix(head, (228, 216, 112) if male else (255, 255, 255), 0.45 * step(0.50, 0.72, cloud) * side * step(9.0, 13.5, d))
    head = mix(head, (104, 112, 76) if male else (164, 192, 202), (0.46 if male else 0.32) * step(0.48, 0.28, cloud) * side)
    # the snout is darker
    head = mix(head, (62, 66, 44) if male else (54, 80, 90), (0.62 if male else 0.55) * step(7.0, 1.6, d) * step(0.64, 0.42, t))

    # Relief: the edge of the preopercle with its crease, light on the plate behind it, and the seam under the gill cover.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    limit = np.interp(y, [p[1] for p in PREOPERCLE_EDGE[::-1]], [p[0] for p in PREOPERCLE_EDGE[::-1]])
    flank = (y < 14.0) & (y > 3.7)
    head *= (1 - 0.15 * flank * (d < limit) * step(1.4, 0.1, edge))[..., None]
    head = mix(head, (232, 230, 164) if male else (255, 255, 255), 0.35 * flank * (d >= limit) * (edge > 0.14) * (edge < 0.45))
    head = mix(head, (70, 74, 44) if male else (110, 132, 142), 0.55 * flank * (edge < 0.15))
    seam, _ = paintkit.polyline_distance(d, y, [(15.8, 6.7), (17.8, 5.6), (20.3, 5.2)])
    head = mix(head, (88, 92, 58) if male else (134, 154, 164), 0.55 * (seam < 0.12))
    head *= (1 + 0.07 * np.clip(1 - np.hypot((d - 12.6) / 2.4, (y - 8.6) / 2.3), 0, 1))[..., None]      # muscle of the cheek

    # The throat runs on from the lower jaw under the cheek: white in the silver fish, dusky in the male.
    border = np.interp(d, [6.5, 9.9, 11.8, 13.9, 17.0, 20.0], [6.2, 6.0, 5.2, 4.3, 3.3, 2.2]) + 0.6 * (cloud - 0.5)
    head = mix(head, (160, 162, 122) if male else (249, 252, 254), 0.80 * step(border + 0.6, border - 0.6, y) * step(19.5, 14.5, d))

    # The upper jaw bone: a plate from the snout to behind the eye, dark above and below.
    cleft = np.interp(d, *lip_line(form))
    upper = np.interp(d, [1.0, 2.4, 5.6, 8.4, 9.9, 10.9], [0.5, 0.65, 0.95, 1.20, 1.0, 0.0])
    plate = (y > cleft - 0.35) & (y < cleft + upper) & (d < 10.8)
    fold = ~plate & (y > cleft - 0.55) & (y < cleft + upper + 0.24) & (d < 11.1) & (d > 1.6)
    head = mix(head, (204, 204, 164) if male else (240, 246, 248), 0.65 * plate * step(1.0, 2.2, d))
    head = mix(head, (68, 72, 46) if male else (92, 114, 122), 0.55 * fold)
    head = mix(head, (78, 62, 52), 0.60 * (d < 9.9) * (d > 0.6) * (np.abs(y - cleft) < 0.12))
    # two nostrils in front of the eye
    nostril = 12.35 if male else 11.1
    head = mix(head, (28, 32, 32), 0.85 * (np.abs(d - 4.3) < 0.30) * (np.abs(y - nostril) < 0.20))
    # the socket: a soft shadow round the eye
    eye = Male.eye if male else Usual.eye
    socket = np.hypot(d - Usual.eye["d"], y - eye["y"]) / eye["radius"]
    return head * (1 - 0.20 * step(1.70, 1.15, socket))[..., None]


def lip_line(form):
    """Height of the lip along the upper jaw, against the place on the usual head."""
    sex = Male if form == "male" else Usual
    line = np.array([ring[LIP] for ring in sex.head[:sex.corner + 1]])
    return on_usual_head(form, line[:, 0]), line[:, 2]


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = paint_trunk(form, d, t, y, xs, ys)
    # shadow behind the gill cover, and a dark line where the fins stand on the body
    colour *= (1 - 0.30 * step(1.22, 1.0, ring) * (k > 2.2) * (k < 7.4))[..., None]
    colour *= (1 - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END) - 0.12 * (t < 0.015) * (d > DORSAL_START) * (d < DORSAL_END))[..., None]
    # the lateral line, nearly straight along the middle of the flank
    line = np.interp(d, [22.0, 32.0, 52.0, 72.0, 89.0], [11.9, 11.2, 10.7, 10.3, 10.2])
    colour *= (1 - (0.15 if form == "usual" else 0.12) * (np.abs(y - line) < 0.10) * (xs % 4 < 3) * (d > 22.0))[..., None]
    colour = mix(colour, CAUDAL_BASE[form], 0.75 * step(83.0, 91.0, d) * step(0.10, 0.34, t))        # the flesh of the stalk takes on the colour of the fin
    if form == "male":      # a dusky blotch where the scales end on the fin
        colour = mix(colour, (84, 88, 66), 0.55 * step(87.0, 89.5, d) * step(3.0, 1.6, np.abs(y - AXIS)))

    u = on_usual_head(form, d)
    head = paint_head(form, x, y, u, t)
    head = mix(head, (222, 222, 160) if form == "male" else (252, 254, 255), 0.45 * (ring > -0.07) * (k > 1.9) * (k < 7.4))     # the pale hem of the gill cover
    head *= (1 - 0.16 * step(-0.30, -0.08, ring) * (ring < -0.07) * (k > 1.9) * (k < 7.4))[..., None]
    on_head = (ring <= 0) & ((u + 0.5 * (noise(y * 1.5, x * 2, 9) - 0.5) < 16.6 + 0.9 * x) | (k > 2))
    return np.where(on_head[..., None], head, colour)


def paint_jaw(form, mask, attrs):
    """The pale lower jaw, dusky along the lip and at its tip; that of the male is grey with a whitish lip and knob."""
    y, d, k = attrs[..., 1], attrs[..., 2], attrs[..., 3]
    if form == "male":
        colour = ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(236, 232, 208), (214, 212, 176), (174, 176, 132), (158, 160, 124), (150, 152, 124)])
        colour = mix(colour, (92, 96, 66), 0.40 * step(0.50, 0.80, noise(d / 2.0, k * 1.6, 6)) * step(2.0, 4.0, d) * step(1.3, 1.8, k))
        colour = mix(colour, (232, 224, 190), 0.75 * step(3.0, 1.4, d))
        return mix(colour, (96, 82, 70), 0.30 * (k < 1.10) * step(2.0, 3.0, d))
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(204, 217, 223), (236, 242, 246), (250, 252, 253), (252, 253, 253), (246, 247, 246)])
    colour = mix(colour, (112, 136, 144), 0.55 * step(4.0, 0.8, d) * step(3.0, 1.2, k))
    return mix(colour, (92, 78, 70), 0.42 * (k < 1.12) * step(1.2, 2.2, d))


def paint_eye(form, attrs):
    """A large black pupil in a narrow bright ring, the iris silver or pale yellow, dusky above."""
    radius_of = (Male if form == "male" else Usual).eye["radius"]
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / radius_of
    tones = [(250, 244, 188), (242, 232, 166), (222, 208, 140), (146, 138, 88)] if form == "male" else [(253, 252, 240), (242, 242, 226), (208, 214, 200), (116, 138, 142)]
    colour = ramp(b / radius_of, [-0.9, -0.2, 0.4, 0.9], tones)
    colour = np.where(((radius > 0.54) & (radius < 0.68))[..., None], (255, 248, 206), colour)
    colour = np.where((radius <= 0.54)[..., None], (12, 13, 17), colour)
    colour = np.where((radius > 0.95)[..., None], (58, 60, 38) if form == "male" else (62, 82, 90), colour)
    colour = np.where((np.maximum(np.abs(a + 0.26), np.abs(b - 0.29)) < 0.12)[..., None], (250, 252, 252), colour)
    return colour, radius <= 1.14


def paint_teeth(mask, attrs, front):
    """Pointed teeth in a row, those at the tip of the jaw much larger."""
    along, out = attrs[..., 0], attrs[..., 1]
    place = along / 0.90
    size = np.interp(along, [0.0, front, front + 0.7, 9.0], [1.0, 1.0, 0.62, 0.42]) * (0.80 + 0.20 * cell_random(np.floor(place), 0, 71))
    shape = np.abs(place % 1 - 0.5) < 0.42 * (1.12 - out / np.maximum(size, 1e-6))
    return ramp(out, [0.0, 0.4, 1.0], [(214, 206, 176), (246, 242, 222), (255, 254, 244)]), mask & shape & (out < size)


CAUDAL_BASE = {"usual": (170, 192, 200), "male": (196, 194, 128)}
THIN = 0.105    # half the width of a ray one texel thick


def rays_of(m, colour, ray, strength, branch=0.55):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    lines = m.ray < THIN
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= 2)
    return mix(colour, ray, strength * (lines + 0.5 * twig * ~lines))


def cut(m, dip=0.03):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)))


def grain(m, seed):
    return (1 + 0.09 * (noise(m.position * 22, m.along * 5, seed) - 0.5))[..., None]


def white_tip(m, colour, inner, reach):
    """The white tip of the anal and pelvic fins, the mark of the species: on the longest rays near the leading edge."""
    rest = m.along + 0.05 * (cell_random(m.cell, 0, 17) - 0.5)
    return mix(colour, (255, 255, 252), 0.95 * step(inner - 0.05, inner + 0.05, rest) * step(reach + 0.05, reach - 0.05, m.position))


def paint_dorsal(form, m):
    tones, ray = (([(82, 122, 134), (112, 146, 156), (128, 154, 162), (92, 114, 124)], (62, 88, 100)) if form == "usual"
                  else ([(128, 134, 82), (168, 170, 112), (156, 150, 104), (104, 98, 72)], (84, 84, 56)))
    return rays_of(m, ramp(m.along, [0.0, 0.35, 0.75, 1.0], tones), ray, 0.42) * grain(m, 7), cut(m)


def paint_adipose(form, m):
    tones = [(84, 122, 134), (104, 138, 148), (84, 110, 120)] if form == "usual" else [(128, 134, 82), (148, 150, 94), (112, 112, 74)]
    return ramp(m.along, [0.0, 0.5, 1.0], tones), m.inside & (m.along <= 1.0)


def paint_anal(form, m):
    tones, ray = (([(244, 249, 251), (206, 220, 227), (164, 182, 192), (136, 156, 168)], (116, 138, 150)) if form == "usual"
                  else ([(158, 156, 108), (112, 112, 84), (84, 84, 70), (74, 72, 64)], (56, 56, 48)))
    return white_tip(m, rays_of(m, ramp(m.along, [0.0, 0.3, 0.7, 1.0], tones), ray, 0.42) * grain(m, 11), 0.80 if form == "male" else 0.74, 0.34), cut(m)


def paint_caudal(form, m):
    """Without spots. Silver streaks lie along the rays of the fish from the sea; the male's fin is olive with a dusky hem."""
    outer = np.abs(m.position * 2 - 1)
    reach = m.along + 0.08 * (cell_random(m.cell, 0, 13) - 0.5) - 0.06 * step(0.6, 1.0, outer)
    if form == "usual":
        colour = ramp(reach, [0.0, 0.25, 0.55, 0.85, 1.0], [CAUDAL_BASE[form], (148, 172, 182), (116, 142, 154), (92, 116, 128), (62, 80, 92)])
        length = 0.62 + 0.26 * cell_random(m.cell, 1, 19)
        colour = mix(colour, (232, 244, 250), 0.72 * (m.ray < 0.17) * step(length + 0.08, length - 0.10, m.along) * step(0.04, 0.16, m.along))
        colour = mix(colour, (224, 238, 246), 0.42 * (np.abs(m.across - 0.5) * m.gap < THIN) * (m.along > 0.45) * step(0.86, 0.72, m.along) * m.inside)
    else:
        colour = ramp(reach, [0.0, 0.25, 0.55, 0.85, 1.0], [CAUDAL_BASE[form], (186, 184, 124), (164, 160, 110), (128, 126, 90), (84, 82, 64)])
        colour = rays_of(m, colour, (98, 98, 68), 0.42, branch=0.42)
    colour = mix(colour, (62, 80, 92) if form == "usual" else (96, 92, 66), 0.35 * step(0.88, 0.97, outer))
    return colour * grain(m, 12), cut(m, 0.015)


def paint_pectoral(form, m):
    tones, ray = (([(204, 222, 230), (138, 164, 176), (92, 118, 132), (68, 90, 104)], (56, 78, 92)) if form == "usual"
                  else ([(168, 166, 112), (116, 116, 84), (84, 84, 68), (66, 66, 56)], (50, 50, 42)))
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], tones)
    colour = mix(colour, (228, 237, 242) if form == "usual" else (176, 168, 112), 0.42 * step(0.45, 1.0, m.position) * step(0.05, 0.2, m.along))
    return rays_of(m, colour, ray, 0.30, branch=2), cut(m)


def paint_pelvic(form, m):
    tones, ray = (([(224, 234, 239), (196, 210, 217), (160, 178, 188), (138, 158, 168)], (112, 132, 142)) if form == "usual"
                  else ([(172, 168, 118), (124, 122, 88), (90, 88, 72), (76, 74, 64)], (56, 56, 48)))
    return white_tip(m, rays_of(m, ramp(m.along, [0.0, 0.3, 0.7, 1.0], tones), ray, 0.40), 0.78, 0.55), cut(m)


FIN_PAINTERS = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"usual": {"mouth": (206, 186, 184), "gills": (96, 84, 92)}, "male": {"mouth": (178, 152, 144), "gills": (70, 50, 40)}}


def faces_of(model, form):
    return [face for name, bone in model.bones.items() for face in (model.male.get(name, bone.mesh) if form == "male" else bone.mesh).faces]


def paint(form, model, parts):
    faces = faces_of(model, form)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin = ring = k = None
    for name, painter in (("skin", paint_skin), ("jaw", paint_jaw)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(form, mask, attrs)[mask]
        alpha |= mask
        if name == "skin":
            skin, k, ring = mask, attrs[..., 3], attrs[..., 4]
    for name, plain in PLAIN[form].items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)

    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    alpha &= ~(~skin & (xs > np.nonzero(skin)[1].max() - 24) & (ys < LAYOUT["caudal"][1] - 2))
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.50 + 0.45 * cell_random(ys // 2, 0, 31)) & (k > 1) & (k < POINTS - 2))

    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, disc = paint_eye(form, attrs)
    colour[mask], alpha[mask] = eye[mask], disc[mask]
    if form == "male":
        for name, front in (("teeth_up", 2.6), ("teeth_low", 2.0)):
            mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
            ivory, there = paint_teeth(mask, attrs, front)
            colour[mask], alpha[mask] = ivory[mask], there[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(form, paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold(clip, dorsal, anal):
    """Lowers the fins on back and belly to the given shares of their height."""
    clip.hold("dorsal_fin_1", "scale", (1, dorsal, 1)).hold("anal_fin", "scale", (1, anal, 1))


def animations():
    clips = {}

    # Holding its place in the current: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.8, 42)
    animkit.yaw_wave(idle, [("body", 0.7, 0), ("rear", 2.2, 50), ("tail", 3.6, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-9 + 12 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (2.6 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.06 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising: just under two even beats a second with the rear third, while the front stays calm.
    swim = animkit.Clip(0.52, 12)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 5.4, 45), ("tail", 9.5, 100), ("caudal_fin", 12.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (7 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold(swim, 0.90, 0.95)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.175, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 10.0, 45), ("tail", 15.5, 100), ("caudal_fin", 18.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (-4, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (13, sign * 12, sign * 8))
    fold(dart, 0.50, 0.70)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and slap back,
    # then a pause with a twitch; gasping all the while. The root is lowered so that the flank rests on the ground, and
    # lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    lying = 5.2 * UNIT - (GROUND + 9.0 * UNIT)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, lying + 0.65 * max(0.0, -curl(phase)) + 0.12 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -19), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 12 + 6 * max(0.0, curl(phase)), 0))
    flop.hold("pectoral_left", "rotation", (-4, -24, 6)).hold("pelvic_left", "rotation", (14, -16, -12))     # pressed between body and ground
    fold(flop, 0.75, 0.85)
    clips["flop"] = flop

    # Snapping at prey: only the jaw.
    clips["gape"] = animkit.Clip(1.0, 4).hold("jaw", "rotation", (30, 0, 0))
    return clips


def layout_picture(faces):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(faces):
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar, male {len(faces_of(fish, 'male'))}")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for look in ("usual", "male") for face in faces_of(fish, look) if face.island == part])
            print(part, np.floor(every.min(axis=0)), np.ceil(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.15)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for form, file in (("usual", NAME), ("male", f"{NAME}_male")):
        some = faces_of(fish, form)
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(some) if args.layout else paint(form, fish, fin_parts)))
        check_layout(some)
