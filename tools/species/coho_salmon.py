"""Coho salmon (Oncorhynchus kisutch) in spawning dress, as it comes up the rivers in autumn: model, two textures and
animations.

    python tools/species/coho_salmon.py            writes the four asset files
    python tools/species/coho_salmon.py --layout   writes textures that show the layout instead

An adult of 65 cm total length at real size: 16 units to the block, so 10.4 units from the snout to the corners of the
tail fin. Everything below is given in hundredths of that length: `d` behind the tip of the snout, `y` above the lowest
point of the belly, `x` from the middle. Only the finished model is brought to size, by `place`. The proportions are
measured on spawning males and paler fish held exactly side on: depth 22 % of the length, 24 % in the male, head 23 and
25 %, a thick tail stalk of 8.5 %, dorsal fin from 46.5 %, anal fin from 66 %, and a tail fin with an almost straight edge.

The spawning male has a slight hump, and a long snout with a bulbous hook that hangs down in front of the knob of his lower
jaw, so that his mouth never closes. The front of the body, as far as the first joint, is therefore built twice:
`body_male` and `jaw_male` replace the usual ones. Both lie in the same place on the texture, as he has one of his own.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "coho_salmon"
WIDTH, HEIGHT = 512, 256
UNIT = 0.104        # units in one hundredth of the length
GROUND = 0.48       # height of the belly in units: the tip of the anal fin reaches down to about 0
DENSITY = 4.5       # texels per hundredth: a texel is 1.4 mm of fish
EYE_DENSITY = 8.5
AXIS = 11.3         # height of the middle of the tail
MIDDLE = 11.0       # height about which the whole fish turns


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
    (17.0, 17.4, 2.05, 4.60),
    (22.5, 19.2, 1.15, 5.10),
    (28.5, 20.7, 0.50, 5.45),
    (36.0, 21.9, 0.10, 5.60),
    (43.5, 22.3, 0.00, 5.50),
    (51.0, 21.9, 0.25, 5.22),
    (58.0, 20.7, 1.10, 4.68),
    (66.0, 18.9, 2.75, 3.88),
    (73.5, 17.2, 4.95, 3.00),
    (80.5, 15.95, 6.65, 2.20),
    (85.0, 15.5, 7.10, 1.72),
    (88.5, 15.6, 7.00, 1.28),
    (94.0, 15.7, 6.90, 0.90),
])
# How much higher the male's back is in front of the dorsal fin.
NAPE = Profile(("more",), [(15.0, 0.5), (22.5, 1.35), (28.5, 1.85), (36.0, 1.95), (43.5, 1.50), (51.0, 0.60), (58.0, 0.0)])
JOINTS = (58.0, 80.5, 88.5)       # body | rear | tail | caudal fin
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
    """The head of the female, ring by ring: d, half width x and height y of every point. Point 3 is the edge of the
    skull over the eye; between points 3 and 4 lies the flat that carries the eye, between 4 and 5 the upper jaw bone."""
    head = [
        [(0.00, 0.00, 11.9), (0.03, 0.42, 11.8), (0.12, 0.82, 11.5), (0.28, 1.06, 11.1), (0.40, 1.12, 10.7), (0.45, 1.06, 10.2), (0.42, 0.70, 10.15), (0.38, 0.35, 10.15), (0.35, 0.0, 10.15)],
        snout(1.90, 13.4, (1.02, 13.27), (1.80, 12.8), (2.22, 11.95), (2.36, 10.75), (2.22, 9.60)),
        snout(6.20, 14.95, (1.60, 14.78), (2.70, 14.15), (3.25, 13.0), (3.50, 9.65), (3.38, 8.10)),
        [(10.8, 0.00, 16.3), (10.8, 1.80, 16.1), (10.8, 3.15, 15.4), (10.85, 3.85, 14.0), (10.9, 4.25, 9.1), (10.9, 4.10, 6.8), (10.9, 3.25, 5.2), (10.9, 1.85, 4.45), (10.9, 0.0, 4.25)],
        # edge of the preopercle, sweeping forward to the throat
        [(15.8, 0.00, 17.6), (15.8, 2.08, 17.4), (16.1, 3.70, 16.55), (16.4, 4.50, 14.8), (16.6, 4.90, 9.7), (16.2, 4.72, 6.3), (15.1, 3.80, 3.95), (14.1, 2.05, 3.1), (13.7, 0.0, 2.95)],
        # rear edge of the gill cover
        [(20.6, 0.00, 18.75), (20.7, 2.18, 18.5), (21.2, 3.90, 17.45), (22.2, 4.90, 15.4), (22.8, 5.34, 10.4), (22.3, 5.12, 6.3), (20.7, 4.00, 3.2), (19.0, 2.15, 2.0), (18.1, 0.0, 1.85)],
    ]
    corner = 3      # the ring at the corner of the mouth, just behind the eye
    eye = dict(d=8.55, y=11.8, radius=1.10)
    # the lower jaw: d, half width of the lip, height of the lip and of the lower edge
    jaw = [(0.60, 1.00, 10.05, 9.15), (2.30, 2.15, 9.50, 7.90), (6.50, 3.27, 8.02, 6.25), (11.2, 4.25, 6.72, 4.00)]


class Male:
    """The spawning male: longer in front of the eye, the snout a bulb whose hook hangs down before the lower jaw. Behind it
    the lip arches up, and the lower jaw rises to a knob, so that both meet only at their tips."""
    head = [
        [(0.24, 0.00, 12.6), (0.27, 0.42, 12.5), (0.36, 0.80, 12.2), (0.46, 1.02, 11.7), (0.50, 1.02, 11.0), (0.85, 0.80, 9.85), (0.90, 0.52, 9.8), (0.90, 0.26, 9.8), (0.90, 0.0, 9.8)],
        snout(2.30, 14.05, (1.05, 13.9), (1.78, 13.45), (2.08, 12.6), (2.02, 11.1), (1.50, 8.95)),
        snout(4.30, 15.0, (1.20, 14.85), (2.05, 14.3), (2.45, 13.5), (2.50, 12.7), (2.30, 11.70)),
        snout(7.40, 16.05, (1.50, 15.85), (2.60, 15.2), (3.10, 14.1), (3.32, 12.0), (3.15, 10.35)),
        snout(10.5, 17.0, (1.75, 16.8), (2.95, 16.05), (3.60, 14.7), (3.90, 10.4), (3.74, 8.65)),
        [(14.4, 0.00, 18.1), (14.4, 1.95, 17.85), (14.4, 3.40, 17.0), (14.45, 4.10, 15.3), (14.5, 4.50, 9.7), (14.5, 4.35, 7.0), (14.5, 3.45, 5.1), (14.5, 1.95, 4.35), (14.5, 0.0, 4.15)],
        [(18.9, 0.00, 19.35), (18.9, 2.15, 19.1), (19.2, 3.85, 18.15), (19.6, 4.70, 16.1), (19.8, 5.10, 10.3), (19.4, 4.90, 6.4), (18.3, 3.90, 3.85), (17.2, 2.10, 2.95), (16.8, 0.0, 2.80)],
        [(23.1, 0.00, 20.55), (23.2, 2.25, 20.3), (23.7, 4.10, 19.15), (24.7, 5.10, 16.7), (25.4, 5.50, 10.9), (24.8, 5.25, 6.5), (23.1, 4.10, 3.15), (21.3, 2.20, 1.9), (20.4, 0.0, 1.75)],
    ]
    corner = 5
    eye = dict(d=12.3, y=12.2, radius=1.00)
    jaw = [(2.70, 0.80, 8.25, 6.75), (3.80, 1.30, 9.05, 6.05), (5.10, 1.85, 7.95, 5.65), (7.90, 2.75, 7.45, 5.15), (11.0, 3.55, 6.95, 4.75), (14.8, 4.40, 6.60, 4.05)]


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
        section(np.array([29.7, 29.7, 29.9, 30.3, 30.6, 30.2, 29.4, 28.5, 28.2]) - 1.4 * (1 - more), BODY_SHAPE, more),
        section(36.0, BODY_SHAPE, more),
        section(43.5, BODY_SHAPE, more),
        section(51.0, BODY_SHAPE, more),
        section(JOINTS[0], BODY_SHAPE),
        section(66.0, BODY_SHAPE),
        section(73.5, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


EYE_RIM = 1.24  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(Usual.eye["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 136), "dorsal": (78, 136), "anal": (78, 192), "pectoral": (176, 136), "pelvic": (176, 192), "jaw": (260, 136), "adipose": (260, 192),
          "eye": (304, 192), "mouth": (384, 136), "gills": (394, 136), "teeth_up": (384, 148), "teeth_low": (384, 160)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = float(bot(d) if down else top(d))
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END, ADIPOSE_START, ADIPOSE_END = 46.4, 57.2, 65.8, 77.6, 75.4, 78.8


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.7], np.linspace(DORSAL_START + 1.5, DORSAL_END, 11)])
    dorsal = lean(bases, [3.2, 6.6, 9.8, 10.9, 10.8, 10.2, 9.3, 8.3, 7.4, 6.6, 5.9, 5.3, 4.7], np.interp(np.arange(13), [0, 2, 12], [36, 38, 46]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.6], np.linspace(ANAL_START + 1.3, ANAL_END, 13)])
    anal = lean(bases, [2.8, 5.5, 7.7, 8.4, 8.1, 7.5, 6.9, 6.5, 5.9, 5.4, 5.0, 4.6, 4.3, 4.0, 3.6], np.interp(np.arange(15), [0, 2, 14], [33, 36, 50]), down=True)
    # The adipose fin: a stout fleshy lobe with a broad foot, rounded behind.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (77.0, 18.1)), (foot(76.3), (78.6, 19.0)), (foot(77.1), (80.6, 19.3)),
               (foot(77.8), (82.1, 18.7)), (foot(78.4), (82.4, 17.7)), (foot(ADIPOSE_END), (81.4, 16.7))]

    # Tail fin: broad and strong, its edge almost straight.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.92, 1.0], [97.8, 97.95, 98.45, 99.1, 99.75, 100.0, 98.8])
    wide = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.92, 1.0], [0, 2.3, 4.7, 7.2, 9.6, 10.9, 11.3]) * np.sign(spread)
    caudal = [((88.6 + 0.9 * (1 - s), AXIS + 3.9 * t), (d, AXIS + h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [4.6, 6.4, 8.4, 10.4, 12.2, 13.0, 12.2])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-28, -10, 2]))
        base = np.array([0.3 * t, 1.25 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [5.0, 6.7, 8.3, 9.4, 9.6, 8.6])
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
PECTORAL_ORIGIN = np.array([3.70, 4.15, 22.6])
PECTORAL_ALONG = unit([0.42, -0.10, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.10, 1.05, 51.0])
PELVIC_ALONG = unit([0.34, -0.26, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))
DORSAL_PIVOT = (0, float(top(DORSAL_END)) - 0.4, DORSAL_END)    # it folds by shrinking towards the end of its base
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.4, ANAL_END)
JAW_PIVOT = (0, 6.8, 13.0)     # between the corners of both mouths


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
    model.bone("root", None, (0, MIDDLE, 50))
    body = model.bone("body", "root", (0, MIDDLE, 35))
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
    add_teeth(model.male["body"], "teeth_up", [lips[i][LIP] for i in range(5)], -1)
    add_teeth(model.male["jaw"], "teeth_low", low[:5], 1)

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


TOOTH, TOOTH_ROWS = 1.05, 6      # how far the teeth stand out of the lip, and the rows of texels they have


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
    "usual": ([0.00, 0.09, 0.18, 0.27, 0.36, 0.47, 0.60, 0.74, 0.88, 1.00],
              [(82, 80, 44), (98, 94, 54), (138, 126, 76), (186, 154, 106), (230, 172, 132), (250, 176, 146), (252, 182, 156), (244, 192, 164), (224, 200, 174), (208, 192, 170)]),
    "male": ([0.00, 0.10, 0.19, 0.26, 0.33, 0.41, 0.53, 0.66, 0.78, 0.88, 1.00],
             [(54, 54, 38), (66, 62, 44), (100, 74, 56), (152, 74, 68), (214, 68, 76), (248, 68, 84), (255, 72, 88), (255, 68, 80), (252, 62, 74), (206, 64, 72), (124, 74, 76)])}
HEAD_TONES = ([0.00, 0.12, 0.24, 0.38, 0.54, 0.70, 0.86, 1.00], {
    "usual": [(80, 78, 44), (94, 92, 54), (134, 128, 78), (196, 178, 122), (228, 202, 158), (232, 206, 176), (224, 206, 182), (212, 198, 178)],
    "male": [(52, 54, 34), (62, 64, 38), (96, 94, 54), (134, 122, 80), (128, 114, 104), (106, 96, 98), (88, 80, 84), (82, 74, 76)]})
PREOPERCLE_EDGE = [(15.6, 15.8), (16.4, 13.6), (16.7, 10.2), (16.3, 7.1), (15.2, 4.9), (13.8, 3.9)]     # downwards
FORM = ([0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 0.82, 0.92, 1.0], [0.93, 0.97, 1.0, 1.02, 1.02, 0.99, 0.95, 0.95, 0.98])
SPOT = {"usual": (40, 38, 24), "male": (24, 22, 18)}


def spots(xs, ys, cell, chance, radius, seed):
    """Small irregular spots, one at most in each cell of texels. `chance` may differ from place to place."""
    found = np.zeros(np.shape(xs), bool)
    cx, cy = xs // cell, ys // cell
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            a, b = cx + i, cy + j
            px = (a + 0.15 + 0.70 * cell_random(a, b, seed)) * cell
            py = (b + 0.15 + 0.70 * cell_random(a, b, seed + 1)) * cell
            size = radius * (0.70 + 0.60 * cell_random(a, b, seed + 2))
            found |= (np.hypot((xs - px) * 1.2, ys - py) < size) & (cell_random(a, b, seed + 4) < chance)
    return found


def paint_trunk(form, d, t, y, xs, ys):
    """The scaled part of the body: small dark spots above the lateral line only."""
    wander = noise(d / 3.4, t * 7, 21) - 0.5
    colour = ramp(t + 0.045 * wander, *TRUNK[form])
    cloud = noise(d / 2.2, y / 6.0, 33) * 0.7 + noise(d / 1.2, y / 2.8, 34) * 0.3
    if form == "male":
        # deep crimson on the shoulders, brighter towards the tail; darker, uneven bars like shadows in the red
        colour = mix(colour, (206, 40, 70), 0.42 * step(46.0, 28.0, d) * step(0.26, 0.40, t) * step(0.86, 0.72, t))
        colour = mix(colour, (255, 92, 92), 0.45 * step(52.0, 74.0, d) * step(0.24, 0.40, t) * step(0.90, 0.74, t))
        colour = mix(colour, (164, 34, 58), 0.40 * step(0.52, 0.76, cloud) * step(0.30, 0.42, t) * step(0.90, 0.76, t))
    else:
        # a rosy band along the flank, washed with bronze
        colour = mix(colour, (246, 140, 128), 0.45 * step(0.34, 0.46, t) * step(0.74, 0.60, t) * step(26.0, 38.0, d))
        colour = mix(colour, (182, 142, 86), 0.42 * step(0.50, 0.76, cloud) * step(0.26, 0.38, t) * step(0.90, 0.76, t))
    # Scales are only a few texels long here: rows of slightly lighter and darker ones, no more.
    row = ys // 2
    inside = step(0.97, 0.84, t) * step(0.05, 0.20, t)
    shimmer = 0.6 * (cell_random((xs + 2 * (row % 2)) // 3, row, 23) - 0.5) + 0.45 * ((row % 2) - 0.5) - 0.40 * ((xs + 2 * (row % 2)) % 3 == 2)
    colour = colour * (1 + 0.085 * shimmer * inside + 0.05 * (noise(d / 2.6, t * 9, 1) - 0.5))[..., None]
    colour = mix(colour, SPOT[form], 0.66 * spots(xs, ys, 6, 0.74 * step(0.35, 0.16, t) * step(90.0, 84.0, d), 1.10, 51))
    return colour * np.interp(t, *FORM)[..., None]


def on_usual_head(form, d):
    """The place on the usual head that answers to a place on this one: the same painter serves both."""
    return np.interp(d, [0.25, 12.3, 14.4, 19.8, 25.4, 30.4], [0.0, 8.55, 10.8, 16.6, 22.8, 27.5]) if form == "male" else d


def paint_head(form, x, y, d, t, xs, ys):
    """Smooth and without scales. The male: olive crown, blackish cheeks and jaws, the gill cover red. `d` is the place on
    the usual head."""
    male = form == "male"
    cloud = noise(d / 2.3, y / 2.0, 2) * 0.65 + noise(d / 1.0, y / 0.9, 3) * 0.35
    head = ramp(t + 0.05 * (cloud - 0.5), HEAD_TONES[0], HEAD_TONES[1][form])
    side = step(0.20, 0.32, t) * step(0.82, 0.70, t)
    if male:
        head = mix(head, (176, 150, 84), 0.42 * step(0.46, 0.70, cloud) * step(0.22, 0.30, t) * step(0.52, 0.42, t) * step(6.0, 9.0, d))
        red = step(0.25, 0.33, t + 0.05 * (cloud - 0.5)) * step(0.70, 0.60, t + 0.06 * (cloud - 0.5))
        behind = step(-0.1, 0.1, d - np.interp(y, [p[1] for p in PREOPERCLE_EDGE[::-1]], [p[0] for p in PREOPERCLE_EDGE[::-1]]))
        head = mix(head, (250, 66, 80), 0.88 * red * behind)
        head = mix(head, (214, 72, 78), 0.62 * step(0.29, 0.35, t) * step(0.50, 0.42, t) * step(11.8, 14.2, d) * (1 - behind))
        head = mix(head, (152, 134, 150), 0.45 * step(0.50, 0.72, cloud) * step(0.42, 0.52, t) * step(0.86, 0.74, t) * (1 - behind))      # a violet sheen
    else:
        head = mix(head, (255, 172, 150), 0.58 * step(12.0, 18.0, d) * side)
        head = mix(head, (232, 214, 170), 0.45 * step(0.50, 0.72, cloud) * side)
        head = mix(head, (142, 134, 98), 0.36 * step(0.48, 0.28, cloud) * side)
    # the snout is darker
    head = mix(head, (48, 48, 36) if male else (98, 92, 58), (0.70 if male else 0.55) * step(8.0, 2.0, d) * step(0.74, 0.50, t))
    head = mix(head, SPOT[form], 0.55 * spots(xs, ys, 7, 0.60 * step(0.24, 0.14, t) * step(5.0, 8.0, d), 1.05, 61))

    # Relief: the edge of the preopercle with its crease, light on the plate behind it, and the seam under the gill cover.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    limit = np.interp(y, [p[1] for p in PREOPERCLE_EDGE[::-1]], [p[0] for p in PREOPERCLE_EDGE[::-1]])
    flank = (y < 15.8) & (y > 4.0)
    head *= (1 - 0.15 * flank * (d < limit) * step(1.4, 0.1, edge))[..., None]
    head = mix(head, (255, 140, 140) if male else (246, 226, 200), 0.34 * flank * (d >= limit) * (edge > 0.14) * (edge < 0.45))
    head = mix(head, (54, 40, 38) if male else (108, 92, 66), 0.55 * flank * (edge < 0.15))
    seam, _ = paintkit.polyline_distance(d, y, [(17.0, 7.3), (19.2, 6.1), (22.0, 5.6)])
    head = mix(head, (52, 40, 42) if male else (128, 106, 82), 0.55 * (seam < 0.13))
    head *= (1 + 0.09 * np.clip(1 - np.hypot((d - 13.6) / 2.5, (y - 9.4) / 2.5), 0, 1))[..., None]      # muscle of the cheek

    # The throat runs on from the lower jaw under the cheek: pale in the female, nearly black in the male.
    border = np.interp(d, [7.0, 10.9, 12.8, 15.1, 18.2, 21.5], [6.9, 6.7, 5.7, 4.7, 3.5, 2.3]) + 0.6 * (cloud - 0.5)
    head = mix(head, (92, 84, 88) if male else (222, 206, 186), 0.80 * step(border + 0.6, border - 0.6, y) * step(21.0, 15.5, d))

    # The upper jaw bone: a plate from the snout to behind the eye.
    cleft = np.interp(d, *lip_line(form))
    if male:
        # black, with the white gum below it, a pale streak behind it and the pinkish white inside of the hook
        thick = np.interp(d, [2.6, 5.0, 8.0, 10.4, 11.6], [0.8, 1.5, 1.9, 1.7, 0.4])
        plate = (y > cleft - 0.35) & (y < cleft + thick) & (d < 11.6) & (d > 2.6)
        head = mix(head, (46, 42, 44), 0.80 * plate)
        streak, _ = paintkit.polyline_distance(d, y, [(7.6, 11.4), (9.6, 9.6), (11.5, 7.9)])
        head = mix(head, (226, 214, 206), 0.80 * (streak < 0.19))
        head = mix(head, (250, 240, 232), 0.90 * (d > 2.2) * (d < 10.9) * (y < cleft + np.interp(d, [2.2, 4.0, 10.0, 10.9], [0.5, 0.62, 0.5, 0.2])))
        head = mix(head, (236, 186, 176), 0.72 * (d <= 2.2) * (d > 0.7) * step(cleft + 0.9, cleft + 0.4, y))
    else:
        upper = np.interp(d, [1.0, 2.6, 6.2, 9.2, 10.9, 11.9], [0.5, 0.70, 1.05, 1.30, 1.1, 0.0])
        plate = (y > cleft - 0.35) & (y < cleft + upper) & (d < 11.8)
        fold = ~plate & (y > cleft - 0.55) & (y < cleft + upper + 0.25) & (d < 12.1) & (d > 1.6)
        head = mix(head, (226, 206, 176), 0.60 * plate * step(1.0, 2.4, d))
        head = mix(head, (104, 90, 62), 0.55 * fold)
        head = mix(head, (70, 54, 46), 0.60 * (d < 10.9) * (d > 0.6) * (np.abs(y - cleft) < 0.13))
    # the nostril in front of the eye: a dark hole in a small pale flap
    at, high = (6.2, 14.2) if male else (4.8, 12.5)
    head = mix(head, (188, 180, 158) if male else (206, 192, 156), 0.62 * (np.abs(d - at) < 0.36) * (np.abs(y - high) < 0.42))
    head = mix(head, (26, 24, 20), 0.88 * (np.abs(d - at) < 0.16) * (np.abs(y - high) < 0.24))
    # the socket: a soft shadow round the eye
    eye = Male.eye if male else Usual.eye
    socket = np.hypot(d - Usual.eye["d"], y - eye["y"]) / eye["radius"]
    return head * (1 - 0.22 * step(1.70, 1.15, socket))[..., None]


def lip_line(form):
    """Height of the lip along the upper jaw, against the place on the usual head."""
    sex = Male if form == "male" else Usual
    line = np.array([ring[LIP] for ring in sex.head[:sex.corner + 1]])
    return on_usual_head(form, line[:, 0]), line[:, 2]


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    male = form == "male"
    colour = paint_trunk(form, d, t, y, xs, ys)
    # shadow behind the gill cover, and a dark line where the fins stand on the body
    colour *= (1 - 0.32 * step(1.22, 1.0, ring) * (k > 2.2) * (k < 7.4))[..., None]
    colour *= (1 - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END) - 0.12 * (t < 0.015) * (d > DORSAL_START) * (d < DORSAL_END))[..., None]
    # the lateral line, nearly straight along the middle of the flank
    line = np.interp(d, [24.0, 34.0, 54.0, 74.0, 89.0], [13.9, 13.2, 12.4, 11.6, 11.3])
    colour *= (1 - 0.14 * (np.abs(y - line) < 0.11) * (xs % 4 < 3) * (d > 24.0))[..., None]
    # the flesh of the stalk passes into the dusky base of the fin
    colour = mix(colour, CAUDAL_BASE[form], 0.70 * step(82.0, 90.0, d) * step(0.10, 0.32, t))

    colour *= (1 - 0.09 * (ring > FIRST_CAUDAL))[..., None]       # where it ends, the flesh turns towards the light

    u = on_usual_head(form, d)
    head = paint_head(form, x, y, u, t, xs, ys)
    head = mix(head, (255, 172, 168) if male else (250, 230, 208), 0.45 * (ring > -0.07) * (k > 1.9) * (k < 7.0))     # the pale hem of the gill cover
    head *= (1 - 0.18 * step(-0.30, -0.08, ring) * (ring < -0.07) * (k > 1.9) * (k < 7.4))[..., None]
    on_head = (ring <= 0) & ((u + 0.5 * (noise(y * 1.5, x * 2, 9) - 0.5) < 18.0 + 0.9 * x) | (k > 2))
    return np.where(on_head[..., None], head, colour)


def paint_jaw(form, mask, attrs):
    """The female's lower jaw is pale and dusky at its tip; the male's is black, with a broad white gum along its edge."""
    y, d, k = attrs[..., 1], attrs[..., 2], attrs[..., 3]
    if form == "male":
        colour = ramp(k, [1.0, 1.55, 2.0, 3.0, 4.0], [(78, 70, 74), (64, 58, 62), (76, 68, 72), (90, 82, 86), (92, 84, 88)])
        gum = np.interp(d, [2.7, 3.8, 5.5, 13.0, 14.8], [1.45, 1.55, 1.62, 1.50, 1.05])
        colour = mix(colour, (252, 244, 236), 0.92 * (k < gum))
        return mix(colour, (238, 190, 180), 0.50 * (k < gum) * step(5.0, 3.4, d))
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(196, 180, 154), (224, 208, 184), (228, 212, 192), (222, 206, 186), (212, 198, 180)])
    colour = mix(colour, (128, 114, 78), 0.55 * step(4.4, 0.8, d) * step(3.0, 1.2, k))
    return mix(colour, (88, 70, 58), 0.42 * (k < 1.12) * step(1.2, 2.2, d))


def paint_eye(form, attrs):
    """A large black pupil in a narrow bright ring, the iris bronze and dusky above."""
    radius_of = (Male if form == "male" else Usual).eye["radius"]
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / radius_of
    tones = [(196, 176, 134), (184, 162, 118), (150, 130, 90), (84, 74, 52)] if form == "male" else [(232, 214, 162), (220, 200, 144), (190, 170, 114), (122, 108, 70)]
    colour = ramp(b / radius_of, [-0.9, -0.2, 0.4, 0.9], tones)
    colour = np.where(((radius > 0.54) & (radius < 0.68))[..., None], (246, 226, 172), colour)
    colour = np.where((radius <= 0.54)[..., None], (12, 13, 17), colour)
    colour = np.where((radius > 0.95)[..., None], (40, 38, 32) if form == "male" else (76, 68, 44), colour)
    colour = np.where((np.maximum(np.abs(a + 0.26), np.abs(b - 0.29)) < 0.12)[..., None], (250, 252, 252), colour)
    return colour, radius <= 1.14


def paint_teeth(mask, attrs, front, bare):
    """Pointed teeth in a row: large ones up to `front`, on the hook and on the knob, none on the steep edge behind them as far
    as `bare`, then small ones."""
    along, out = attrs[..., 0], attrs[..., 1]
    place = along / 0.90
    size = np.interp(along, [0.0, front, front + 0.1, bare, bare + 0.1, bare + 9.0], [1.0, 1.0, 0.0, 0.0, 0.55, 0.38]) * (0.80 + 0.20 * cell_random(np.floor(place), 0, 71))
    shape = np.abs(place % 1 - 0.5) < 0.42 * (1.12 - out / np.maximum(size, 1e-6))
    return ramp(out, [0.0, 0.4, 1.0], [(226, 214, 190), (248, 244, 228), (255, 254, 246)]), mask & shape & (out < size)


CAUDAL_BASE = {"usual": (206, 158, 128), "male": (214, 84, 86)}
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


def white_edge(m, colour, strength):
    """The narrow whitish leading edge of the fins below."""
    return mix(colour, (244, 226, 214), strength * step(0.10, 0.05, m.position) * step(0.10, 0.3, m.along))


def paint_dorsal(form, m):
    tones, ray = (([(112, 100, 62), (146, 128, 84), (166, 134, 98), (134, 106, 80)], (84, 74, 48)) if form == "usual"
                  else ([(110, 70, 58), (140, 92, 76), (152, 98, 84), (104, 72, 66)], (74, 50, 44)))
    colour = rays_of(m, ramp(m.along, [0.0, 0.35, 0.75, 1.0], tones), ray, 0.42)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = mix(colour, SPOT[form], 0.55 * spots(xs, ys, 7, 0.62 * step(0.50, 0.30, m.along), 1.10, 71))
    return colour * grain(m, 7), cut(m)


def paint_adipose(form, m):
    tones = [(112, 100, 60), (136, 116, 74), (116, 94, 66)] if form == "usual" else [(108, 68, 56), (142, 76, 68), (98, 62, 58)]
    return ramp(m.along, [0.0, 0.5, 1.0], tones), m.inside & (m.along <= 1.0)


def paint_anal(form, m):
    tones, ray = (([(228, 160, 138), (214, 142, 122), (182, 122, 106), (148, 104, 92)], (134, 88, 76)) if form == "usual"
                  else ([(240, 70, 80), (206, 62, 72), (136, 58, 64), (90, 60, 62)], (88, 38, 44)))
    return white_edge(m, rays_of(m, ramp(m.along, [0.0, 0.3, 0.7, 1.0], tones), ray, 0.42) * grain(m, 11), 0.45), cut(m)


def paint_caudal(form, m):
    """Dusky. Only the upper lobe carries spots, and few of them: the mark that tells the species from the chinook."""
    outer = np.abs(m.position * 2 - 1)
    reach = m.along + 0.08 * (cell_random(m.cell, 0, 13) - 0.5) - 0.05 * step(0.6, 1.0, outer)
    if form == "usual":
        colour = ramp(reach, [0.0, 0.22, 0.55, 0.85, 1.0], [CAUDAL_BASE[form], (184, 146, 112), (156, 128, 96), (130, 108, 82), (92, 78, 60)])
        colour = rays_of(m, colour, (100, 84, 62), 0.42, branch=0.42)
    else:
        colour = ramp(reach, [0.0, 0.16, 0.42, 0.85, 1.0], [CAUDAL_BASE[form], (160, 78, 78), (112, 80, 80), (94, 76, 78), (66, 56, 58)])
        colour = rays_of(m, colour, (56, 46, 48), 0.45, branch=0.42)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    upper = step(UPPER_LOBE - 0.04, UPPER_LOBE + 0.04, m.position)
    colour = mix(colour, SPOT[form], 0.66 * spots(xs, ys, 7, 0.62 * upper * step(0.10, 0.22, m.along) * step(0.86, 0.74, m.along), 1.15, 91))
    return colour * grain(m, 12), cut(m, 0.015)


UPPER_LOBE = 0.62      # position of the first ray of the tail fin that carries spots, counted from the lowest one


def paint_pectoral(form, m):
    tones, ray = (([(204, 168, 126), (168, 136, 96), (140, 112, 80), (116, 92, 68)], (96, 76, 54)) if form == "usual"
                  else ([(116, 78, 72), (84, 66, 64), (68, 56, 56), (56, 46, 48)], (42, 36, 38)))
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], tones)
    return white_edge(m, rays_of(m, colour, ray, 0.34, branch=2), 0.40), cut(m)


def paint_pelvic(form, m):
    tones, ray = (([(214, 160, 134), (190, 142, 116), (158, 120, 98), (132, 102, 84)], (118, 86, 68)) if form == "usual"
                  else ([(206, 68, 76), (146, 58, 64), (92, 54, 58), (70, 52, 56)], (56, 38, 42)))
    return white_edge(m, rays_of(m, ramp(m.along, [0.0, 0.3, 0.7, 1.0], tones), ray, 0.40), 0.60), cut(m)


FIN_PAINTERS = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"usual": {"mouth": (120, 100, 98), "gills": (76, 56, 50)}, "male": {"mouth": (74, 64, 66), "gills": (66, 26, 30)}}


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
        for name, front, bare in (("teeth_up", 2.2, 5.0), ("teeth_low", 2.0, 3.2)):
            mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
            ivory, there = paint_teeth(mask, attrs, front, bare)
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
    lying = 5.6 * UNIT - (GROUND + MIDDLE * UNIT)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, lying + 0.65 * max(0.0, -curl(phase)) + 0.12 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -19), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 12 + 6 * max(0.0, curl(phase)), 0))
    flop.hold("pectoral_left", "rotation", (-4, -24, 6)).hold("pelvic_left", "rotation", (14, -16, -12))     # pressed between body and ground
    fold(flop, 0.75, 0.85)
    clips["flop"] = flop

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
