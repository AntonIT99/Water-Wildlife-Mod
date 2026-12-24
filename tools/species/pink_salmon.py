"""Pink salmon or humpy (Oncorhynchus gorbuscha) in spawning dress: the female and the humpbacked male. Model, two textures and
animations.

    python tools/species/pink_salmon.py            writes the four asset files
    python tools/species/pink_salmon.py --layout   writes textures that show the layout instead

An adult of 52 cm total length at real size: 16 units to the block, so 8.32 units from the snout to the corners of the
tail fin. Everything below is given in hundredths of that length: `d` behind the tip of the snout, `y` above the lowest
point of the belly, `x` from the middle. Only the finished model is brought to size, by `place`. The proportions are
measured on males and females photographed flat from the side and on fish seen under water: head 22 % of the length, 26 %
in the male; depth 23 %, in the male 34 % with the hump; tail stalk 7 %; dorsal fin from 46 %, anal fin from 67 %.

The spawning male is another animal from the snout to the adipose fin: long hooked jaws, a steep, thin-edged hump that
rises right behind the skull, and a dorsal fin that stands on its slope. So `body_male`, `jaw_male`, `rear_male` and
`dorsal_fin_1_male` replace the usual ones. Both skins lie in the same place on the texture, as he has a texture of his
own, and they meet in the same ring at the tail stalk. The hump is part of his skin, not a fin put onto it: it widens
evenly into the flank.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "pink_salmon"
WIDTH, HEIGHT = 512, 256
UNIT = 0.0832       # units in one hundredth of the length
GROUND = 0.32       # height of the belly in units: the tips of the pelvic and anal fins reach down to about 0
DENSITY = 4.5       # texels per hundredth: a texel is 1.2 mm of fish
EYE_DENSITY = 8.5
AXIS = 12.4         # height of the middle of the tail


def place(point):
    """From hundredths of the length to the units of the model."""
    x, y, d = point
    return x * UNIT, GROUND + y * UNIT, (d - 50) * UNIT


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of the back, of the male's back and of the belly, half width.
OUTLINE = Profile(("top", "male", "bot", "w"), [
    (16.0, 18.7, 18.9, 2.60, 4.55),
    (21.0, 20.3, 20.3, 1.50, 5.00),
    (23.5, 20.9, 21.5, 1.10, 5.18),
    (28.5, 21.9, 27.6, 0.50, 5.40),
    (32.5, 22.5, 31.6, 0.18, 5.50),
    (37.0, 22.9, 33.7, 0.05, 5.52),
    (42.0, 23.0, 33.9, 0.00, 5.48),
    (47.5, 22.5, 32.7, 0.12, 5.28),
    (54.0, 21.4, 28.9, 0.72, 4.85),
    (60.5, 19.6, 24.3, 1.95, 4.20),
    (67.0, 17.8, 20.7, 3.90, 3.40),
    (73.5, 16.6, 17.8, 6.30, 2.55),
    (79.5, 15.95, 15.95, 8.45, 1.85),
    (84.0, 15.85, 15.85, 8.90, 1.45),
    (88.0, 16.0, 16.0, 8.85, 1.05),
    (94.0, 16.0, 16.0, 8.80, 0.80),
])
JOINTS = (60.5, 79.5, 88.0)       # body | rear | tail | caudal fin
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back.
BODY_SHAPE = [(0.36, 0.028), (0.68, 0.110), (0.900, 0.270), (1.00, 0.50), (0.945, 0.700), (0.75, 0.865), (0.41, 0.965)]
HUMP_SHAPE = [(0.150, 0.030), (0.34, 0.170), (0.70, 0.390), (1.00, 0.64), (0.955, 0.790), (0.75, 0.905), (0.41, 0.976)]
TAIL_SHAPE = [(0.42, 0.040), (0.75, 0.140), (0.94, 0.300), (1.00, 0.50), (0.94, 0.70), (0.74, 0.860), (0.41, 0.960)]
HUMP = 10.9     # how much higher than the usual back the hump is at its top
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
    """The female's head, ring by ring: d, half width x and height y of every point. Point 3 is the edge of the
    skull over the eye; between points 3 and 4 lies the flat that carries the eye, between 4 and 5 the upper jaw bone."""
    back = "top"
    head = [
        [(0.00, 0.00, 12.8), (0.03, 0.40, 12.72), (0.12, 0.76, 12.46), (0.28, 1.00, 12.08), (0.40, 1.06, 11.6), (0.45, 1.00, 11.05), (0.42, 0.65, 11.0), (0.38, 0.32, 11.0), (0.35, 0.0, 11.0)],
        snout(1.90, 14.2, (0.95, 14.08), (1.68, 13.65), (2.08, 12.9), (2.20, 11.7), (2.08, 10.45)),
        snout(5.90, 15.95, (1.50, 15.78), (2.55, 15.15), (3.08, 14.05), (3.34, 10.8), (3.22, 9.00)),
        [(10.3, 0.00, 17.3), (10.3, 1.70, 17.1), (10.3, 2.95, 16.4), (10.35, 3.65, 15.1), (10.4, 4.10, 10.2), (10.4, 3.95, 7.7), (10.4, 3.15, 6.0), (10.4, 1.80, 5.25), (10.4, 0.0, 5.05)],
        # edge of the preopercle, sweeping forward to the throat
        [(15.3, 0.00, 18.8), (15.3, 1.95, 18.55), (15.6, 3.50, 17.7), (15.9, 4.32, 15.8), (16.1, 4.76, 10.6), (15.7, 4.58, 6.9), (14.7, 3.66, 4.5), (13.8, 2.00, 3.55), (13.4, 0.0, 3.35)],
        # rear edge of the gill cover
        [(20.0, 0.00, 20.1), (20.1, 2.06, 19.85), (20.6, 3.72, 18.7), (21.5, 4.75, 16.4), (22.2, 5.16, 11.2), (21.7, 4.96, 6.9), (20.0, 3.88, 3.75), (18.3, 2.08, 2.4), (17.5, 0.0, 2.15)],
    ]
    corner = 3      # the ring at the corner of the mouth, just behind the eye
    eye = dict(d=8.1, y=12.75, radius=1.20)
    # the lower jaw: d, half width of the lip, height of the lip and of the lower edge
    jaw = [(0.55, 0.95, 10.95, 10.1), (2.20, 2.02, 10.35, 8.75), (6.20, 3.08, 8.92, 6.85), (10.7, 4.08, 7.6, 4.75)]
    # the rings of the trunk behind the shoulder, the first of them swept like the gill cover
    first = [28.0, 28.0, 28.2, 28.6, 28.9, 28.5, 27.7, 26.9, 26.6]
    trunk = (35.0, 42.0, 51.5)


class Male:
    """The spawning male: the snout twice as long in front of the eye and bent down into a hook, his jaws arched apart."""
    back = "male"
    head = [
        [(0.55, 0.00, 15.3), (0.45, 0.42, 15.2), (0.30, 0.72, 14.85), (0.12, 0.88, 14.3), (0.02, 0.86, 13.4), (0.20, 0.64, 12.1), (0.35, 0.42, 12.05), (0.40, 0.20, 12.05), (0.40, 0.0, 12.05)],
        snout(2.70, 16.4, (0.95, 16.28), (1.60, 15.85), (1.90, 15.2), (1.98, 14.3), (1.86, 13.1)),
        snout(6.40, 17.2, (1.30, 17.03), (2.20, 16.5), (2.68, 15.6), (2.88, 13.7), (2.78, 12.05)),
        snout(10.0, 17.95, (1.60, 17.75), (2.68, 17.05), (3.25, 15.8), (3.52, 12.6), (3.38, 10.5)),
        [(15.0, 0.00, 18.9), (15.0, 1.80, 18.65), (15.0, 3.12, 17.85), (15.05, 3.85, 16.3), (15.1, 4.28, 11.0), (15.1, 4.12, 8.3), (15.1, 3.28, 5.9), (15.1, 1.85, 4.8), (15.1, 0.0, 4.55)],
        [(19.2, 0.00, 20.0), (19.2, 2.00, 19.7), (19.5, 3.60, 18.6), (19.8, 4.44, 16.7), (20.0, 4.86, 11.0), (19.6, 4.68, 7.0), (18.6, 3.74, 4.3), (17.5, 2.02, 3.2), (17.0, 0.0, 3.0)],
        [(23.0, 0.00, 21.5), (23.1, 2.06, 21.1), (23.7, 3.74, 19.7), (24.7, 4.80, 17.2), (25.5, 5.26, 11.5), (24.7, 5.06, 6.9), (22.7, 3.94, 3.4), (20.9, 2.10, 1.95), (20.1, 0.0, 1.70)],
    ]
    corner = 4
    eye = dict(d=12.6, y=14.0, radius=1.06)
    jaw = [(0.75, 0.70, 11.35, 9.75), (2.10, 1.25, 11.65, 9.05), (3.50, 1.90, 11.10, 8.65), (6.60, 2.68, 10.75, 7.70), (10.4, 3.36, 9.70, 6.30), (15.4, 4.24, 8.15, 4.45)]
    first = [28.4, 28.4, 28.6, 29.2, 29.8, 29.4, 28.2, 27.2, 26.8]
    trunk = (32.5, 37.0, 42.0, 47.5, 54.0)


STEP = (0.0, 0.0, 0.0, 0.34, 0.50, 0.46, 0.30, 0.12, 0.0)   # how far the gill cover stands out from the shoulder


def first_rear(sex):
    """Number of the ring at the joint of body and rear, counted from the edge of the gill cover, which has the number 0."""
    return 3 + len(sex.trunk)


REARS = 3       # segments of the skin between that joint and the tail
FIRST_REAR = first_rear(Usual)
FIRST_TAIL, FIRST_CAUDAL = FIRST_REAR + REARS, FIRST_REAR + REARS + 1


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def male_top(d):
    return OUTLINE("male", d)


def section(ds, shape, back="top"):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep. The higher the hump is
    there, the more the section narrows towards the back."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    ring = []
    for d, usual, hump in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)], [(0.0, 0.0), *HUMP_SHAPE, (0.0, 1.0)]):
        high = OUTLINE(back, d)
        share = np.clip((high - top(d)) / HUMP, 0, 1) ** 0.8
        fx, fy = (a + share * (b - a) for a, b in zip(usual, hump))
        ring.append((fx * OUTLINE("w", d), high - fy * (high - bot(d)), d))
    return np.array(ring)


def points_of(rows):
    return np.array([(x, y, d) for d, x, y in rows], float)


def rings(sex):
    head = [points_of(ring) for ring in sex.head]
    away = np.array(STEP)
    shoulder = head[-1] - np.stack([away, np.zeros(POINTS), np.where(away > 0, -0.10, 0)], axis=1)
    # the flesh of the tail stalk ends in a blunt, rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.7, 1.5, 2.5, 3.2, 3.5, 3.2, 2.5, 1.5, 0.7)
    return [
        *head,
        shoulder,
        section(sex.first, BODY_SHAPE, sex.back),
        *(section(d, BODY_SHAPE, sex.back) for d in sex.trunk),
        section(JOINTS[0], BODY_SHAPE, sex.back),
        section(67.0, BODY_SHAPE, sex.back),
        section(73.5, TAIL_SHAPE, sex.back),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


EYE_RIM = 1.24  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(Usual.eye["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (440, 2), "dorsal": (2, 174), "anal": (92, 174), "pelvic": (172, 174), "jaw": (230, 174), "mouth": (300, 174), "gills": (310, 174),
          "teeth_up": (300, 186), "teeth_low": (300, 196), "pectoral": (432, 120), "adipose": (432, 152), "eye": (480, 152)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, edge, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = float(edge(d))
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END, ADIPOSE_START, ADIPOSE_END = 46.5, 58.2, 66.6, 78.8, 74.6, 77.8


def dorsal_and_adipose(back, lengths, angles):
    """The two fins that stand on the back, `back`: a function for its height."""
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.7], np.linspace(DORSAL_START + 1.5, DORSAL_END, 11)])
    dorsal = lean(bases, lengths, np.interp(np.arange(13), [0, 2, 12], angles), back)
    # The adipose fin: a fleshy lobe, large in this species, narrow at its foot and rounded behind.
    foot = lambda d, x=0.0, y=0.0: (d + x, float(back(d)) + y)
    adipose = [(foot(74.6), foot(74.6, 1.5, 1.9)), (foot(75.4), foot(75.4, 2.5, 3.0)), (foot(76.1), foot(76.1, 3.9, 3.5)),
               (foot(76.8), foot(76.8, 5.1, 2.9)), (foot(77.4), foot(77.4, 5.2, 1.9)), (foot(77.8), foot(77.8, 4.2, 0.8))]
    return Fin(dorsal, [0, 2, 6, 12], embed=1.3, pad=0.35), Fin(adipose, [0, 2, 5], embed=0.8, pad=0.35)


def fins(sex):
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    dorsal, adipose = (dorsal_and_adipose(top, [3.0, 6.2, 9.2, 10.4, 10.2, 9.5, 8.7, 7.9, 7.2, 6.5, 5.9, 5.4, 4.9], (38, 41, 56)) if sex is Usual
                       else dorsal_and_adipose(male_top, [3.0, 6.4, 9.6, 11.2, 11.1, 10.2, 9.1, 8.1, 7.2, 6.4, 5.7, 5.1, 4.6], (50, 52, 70)))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.6], np.linspace(ANAL_START + 1.3, ANAL_END, 13)])
    anal = lean(bases, [2.9, 6.0, 8.9, 9.7, 9.5, 8.8, 8.0, 7.3, 6.6, 6.0, 5.5, 5.0, 4.6, 4.2, 3.9], np.interp(np.arange(15), [0, 2, 14], [38, 41, 58]), bot, down=True)

    # Tail fin: broad and only slightly forked.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.92, 1.0], [96.4, 96.6, 97.1, 98.0, 99.2, 100.0, 98.9])
    wide = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.92, 1.0], [0, 2.2, 4.5, 7.0, 9.4, 10.8, 11.2]) * np.sign(spread)
    caudal = [((88.1 + 0.9 * (1 - s), AXIS + 3.5 * t), (d, AXIS + h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [4.4, 6.2, 8.5, 10.8, 12.8, 13.6, 12.7])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-29, -11, 2]))
        base = np.array([0.3 * t, 1.2 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [4.8, 6.6, 8.3, 9.4, 9.6, 8.6])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -8, 9]))
        pelvic.append(((0.0, 1.0 * t), (length * np.cos(angle), 1.0 * t + length * np.sin(angle))))
    sheet = dict(pad=0.35)
    return {
        "dorsal": dorsal,
        "anal": Fin(anal, [0, 2, 6, 14], embed=0.9, **sheet),
        "adipose": adipose,
        "caudal": Fin(caudal, [0, 3, 7, 13, 17, 20], embed=1.6, **sheet),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], embed=1.5, **sheet),
        "pelvic": Fin(pelvic, [0, 3, 9], embed=1.0, **sheet),
    }


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([3.80, 4.70, 22.9])
PECTORAL_ALONG = unit([0.42, -0.12, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.36, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.95, 1.10, 52.5])
PELVIC_ALONG = unit([0.34, -0.30, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))
DORSAL_PIVOT = (0, float(top(DORSAL_END)) - 0.4, DORSAL_END)    # it folds by shrinking towards the end of its base
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.4, ANAL_END)
JAW_PIVOT = (0, 7.9, 12.8)      # between the corners of both mouths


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


def add_sleeve(mesh, loft, corner, index, few):
    """A sleeve inside a joint, moving with the hind part: it fills the gap that opens when the joint bends. It shows
    the skin that lies over it."""
    ring, flat = loft.rings[index][few], loft.flat[index][few] + corner
    centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
    depth = 0.6 + 0.45 * ring[:, 0].max()
    inner = (ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, depth)
    for k in range(len(few) - 1):
        for side in (1, -1):
            mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                     [flat[k] - (depth * DENSITY, 0), flat[k], flat[k + 1], flat[k + 1] - (depth * DENSITY, 0)], inside=centre, island="skin", mirrored=True)


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, 11.0, 50))
    body = model.bone("body", "root", (0, 11.0, 36))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", DORSAL_PIVOT)
    model.bone("anal_fin", "rear", ANAL_PIVOT)
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)
    model.male.update({name: Mesh() for name in ("body", "jaw", "rear", "dorsal_fin_1")})

    loft, his = unrolled(Usual), unrolled(Male)
    corner = np.array(LAYOUT["skin"]) - np.minimum(loft.bounds()[0], his.bounds()[0])
    add_skin(Usual, loft, corner, lambda i: body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal)
    joint = first_rear(Male)
    add_skin(Male, his, corner, lambda i: model.male["body"] if i < joint else model.male["rear"] if i < joint + REARS else None)
    gill = len(Usual.head) - 1
    whole, half = list(range(POINTS)), [0, 2, 4, 6, 8]
    add_sleeve(rear, loft, corner, gill + FIRST_REAR, whole)
    add_sleeve(model.male["rear"], his, corner, len(Male.head) - 1 + joint, whole)
    add_sleeve(tail, loft, corner, gill + FIRST_TAIL, half)
    add_sleeve(caudal, loft, corner, gill + FIRST_CAUDAL, half)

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
    add_teeth(model.male["body"], "teeth_up", [his.rings[i][LIP] for i in range(4)], -1)
    add_teeth(model.male["jaw"], "teeth_low", low[:4], 1)

    # Fins. Only those on the back are other ones in the male.
    parts, own = fins(Usual), fins(Male)
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, mesh in (("dorsal", model.mesh("dorsal_fin_1")), ("adipose", rear), ("anal", model.mesh("anal_fin")), ("caudal", caudal)):
        parts[name].add_to(mesh, corner=LAYOUT[name], island=name, **midline)
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "rear")):
        own[name].add_to(model.male[bone], corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, gill + FIRST_REAR), "rear": (gill + FIRST_REAR, gill + FIRST_TAIL), "tail": (gill + FIRST_TAIL, gill + FIRST_CAUDAL),
                                 "caudal_fin": (gill + FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=Usual.corner, lip=LIP, eye=far_eye, keep=("caudal", "adipose"), without=("jaw",), tolerance=0.0076)
    model.far["caudal_fin"].faces += distant.faces

    # Everything is in place: from hundredths of the length to units.
    meshes = [*(bone.mesh for bone in model.bones.values()), *model.far.values(), *model.male.values()]
    faces = {id(face): face for mesh in meshes for face in mesh.faces}
    for face in faces.values():
        face.points = [place(point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = place(bone.pivot)
    return model, {"usual": parts, "male": own}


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


TOOTH, TOOTH_ROWS = 0.85, 5     # how far the teeth stand out of the lip, and the rows of texels they have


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

INK = {"usual": (38, 42, 26), "male": (40, 36, 34)}     # of the spots
FEMALE_TRUNK = ([0.00, 0.08, 0.17, 0.26, 0.36, 0.46, 0.56, 0.66, 0.80, 1.00],
                [(84, 86, 58), (94, 97, 64), (130, 131, 91), (180, 177, 128), (210, 205, 156), (225, 219, 178), (239, 232, 204), (250, 246, 230), (255, 251, 240), (249, 245, 234)])
# The male from the belly (0) up to the ridge of the hump (1), by height and not by girth, as the hump is all back.
MALE_TRUNK = ([0.00, 0.24, 0.31, 0.38, 0.47, 0.58, 0.72, 0.88, 0.95, 1.00],
              [(248, 244, 236), (252, 247, 238), (240, 228, 184), (216, 190, 180), (190, 160, 168), (152, 133, 137), (126, 113, 113), (106, 95, 92), (74, 66, 61), (58, 52, 47)])
HEAD_TONES = ([0.00, 0.12, 0.24, 0.38, 0.54, 0.70, 0.86, 1.00], {
    "usual": [(76, 80, 52), (86, 90, 58), (124, 127, 82), (182, 180, 120), (212, 207, 150), (232, 230, 190), (250, 249, 240), (247, 246, 240)],
    "male": [(54, 52, 44), (64, 62, 50), (94, 92, 68), (138, 134, 94), (170, 164, 112), (190, 182, 138), (226, 218, 190), (238, 232, 216)]})
PREOPERCLE_EDGE = [(15.2, 16.0), (16.0, 13.6), (16.3, 10.6), (15.9, 7.6), (14.9, 5.4), (13.5, 4.3)]     # downwards
FORM = ([0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 0.82, 0.92, 1.0], [0.93, 0.97, 1.0, 1.02, 1.02, 0.99, 0.95, 0.95, 0.98])


def back_spots(form):
    """The large oval spots: place along the fish and down from the middle of the back, half length, half width, tilt and
    strength. Scattered without a grid, but never closer than their own size, and smaller towards the flank."""
    dice = np.random.default_rng(11 if form == "usual" else 5)
    spots = []
    for _ in range(4000):
        d = dice.uniform(12.5 if form == "usual" else 26.5, 88.0)
        reach = float(np.interp(d, [12, 20, 40, 60, 80, 88], [2.6, 5.4, 7.8, 7.0, 4.8, 4.2]) if form == "usual"
                      else np.interp(d, [22, 28, 38, 48, 60, 80, 88], [4.0, 9.0, 16.5, 15.0, 8.8, 4.8, 4.4]))
        s = dice.uniform(0.25, reach)
        s = s if s > 1.15 else 0.0      # both sides show the same texels: on the middle of the back or clear of it
        near = (1.95 if form == "usual" else 2.2) + 0.8 * s / reach + dice.uniform(0.0, 0.7)
        if any(np.hypot((d - a) / 1.15, s - b) < near for a, b, *_ in spots):
            continue
        size = dice.uniform(0.84, 1.16) * (1 - 0.40 * (s / reach) ** 1.5) * (0.72 if d < 21 else 1.0) * (1.0 if form == "usual" else 0.92)
        spots.append((d, s, 0.95 * size, 0.52 * size, dice.uniform(-0.25, 0.70), 0.90 - 0.42 * (s / reach) ** 1.5))
    return spots


def paint_spots(colour, spots, d, s, ink):
    for at, down, long, wide, tilt, strength in spots:
        a, b = d - at, s - down
        along, across = a * np.cos(tilt) + b * np.sin(tilt), b * np.cos(tilt) - a * np.sin(tilt)
        colour = mix(colour, ink, strength * step(1.18, 0.88, np.hypot(along / long, across / wide)))
    return colour


def paint_trunk(form, d, t, y, xs, ys):
    """The scaled part of the body, without the spots."""
    wander = noise(d / 3.4, t * 7, 21) - 0.5
    cloud = noise(d / 3.2, y / 2.4, 33) * 0.65 + noise(d / 1.3, y / 1.2, 34) * 0.35
    if form == "usual":
        colour = ramp(t + 0.04 * wander, *FEMALE_TRUNK)
        # dusky bars, broad and washed out, over the greenish yellow of the flank
        bar = np.cos(2 * np.pi * (d / 6.3 + 0.35 * (noise(d / 5, y / 6, 37) - 0.5) + 0.03 * y))
        colour = mix(colour, (140, 140, 96), 0.42 * step(-0.1, 0.8, bar) * step(0.18, 0.28, t) * step(0.62, 0.48, t) * step(24.0, 30.0, d))
        # a breath of rose where the flank turns white
        colour = mix(colour, (232, 192, 196), 0.34 * step(0.44, 0.52, t + 0.05 * wander) * step(0.70, 0.60, t) * step(0.30, 0.60, cloud))
        colour = mix(colour, (178, 176, 118), 0.45 * step(72.0, 84.0, d) * step(0.20, 0.36, t) * step(0.86, 0.62, t))
    else:
        high = np.clip((y - bot(d)) / (male_top(d) - bot(d)), 0, 1)
        hind = np.interp(d, [44.0, 60.0, 72.0, 82.0], [0.0, 0.07, 0.15, 0.24])        # behind, the white of the belly runs out
        colour = ramp(np.clip(high + hind * (1 - high) + 0.05 * wander, 0, 1), *MALE_TRUNK)
        # the flank above the belly: yellowish in front, lilac behind
        band = step(0.26, 0.33, high) * step(0.56, 0.46, high)
        colour = mix(colour, (226, 208, 138), 0.50 * band * step(48.0, 32.0, d))
        colour = mix(colour, (206, 158, 176), 0.42 * band * step(38.0, 54.0, d))
        # blotches of a greenish brown, washed into it, with ragged lower ends that reach into the white
        streaks = noise(d / 1.6, y / 5.0, 52)
        blotch = step(0.46, 0.66, 0.6 * cloud + 0.4 * noise(d / 4.6, y / 7.0, 53)) * step(0.20, 0.36, high + 0.16 * (streaks - 0.5)) * step(0.80, 0.52, high)
        colour = mix(colour, (134, 126, 86), 0.52 * blotch)
        colour = mix(colour, (112, 110, 80), 0.26 * step(0.42, 0.74, noise(d / 5.0, y / 5.0, 35)) * step(0.50, 0.66, high))    # olive clouds on the hump
    # Scales are very small in this species, hardly a texel: only a fine, uneven shimmer.
    inside = step(0.97, 0.84, t) * step(0.03, 0.14, t)
    shimmer = 0.6 * (cell_random((xs + ys % 2) // 2, ys, 23) - 0.5) + 0.35 * ((ys % 2) - 0.5)
    colour = colour * (1 + 0.075 * shimmer * inside + 0.05 * (noise(d / 2.6, t * 9, 1) - 0.5))[..., None]
    return colour * np.interp(t, *FORM)[..., None]


def on_usual_head(form, d, y):
    """The place on the usual head that answers to a place on this one: the same painter serves both."""
    if form == "usual":
        return d, y
    return np.interp(d, [0.3, 12.6, 15.0, 19.9, 25.5, 29.8], [0.0, 8.1, 10.3, 16.0, 22.2, 28.9]), y - np.interp(d, [0.0, 6.5, 12.6, 20.0, 25.0], [2.3, 2.1, 1.25, 0.6, 0.3])


def paint_head(form, x, y, d, t):
    """Smooth and without scales: an olive crown, greenish yellow cheeks and a pale throat. `d` and `y` are places on the usual head."""
    male = form == "male"
    cloud = noise(d / 2.3, y / 2.0, 2) * 0.65 + noise(d / 1.0, y / 0.9, 3) * 0.35
    head = ramp(t + 0.05 * (cloud - 0.5), HEAD_TONES[0], HEAD_TONES[1][form])
    side = step(0.20, 0.32, t) * step(0.82, 0.70, t)
    head = mix(head, (200, 188, 108) if male else (232, 224, 154), 0.42 * step(0.50, 0.72, cloud) * side * step(8.5, 12.0, d))
    head = mix(head, (92, 92, 66) if male else (156, 162, 110), (0.50 if male else 0.40) * step(0.48, 0.28, cloud) * side)
    # the snout is darker, and so is the gill cover of the male
    head = mix(head, (58, 58, 46) if male else (84, 90, 54), (0.72 if male else 0.55) * step(8.0, 1.6, d) * step(0.66, 0.42, t))
    head = mix(head, (104, 92, 86) if male else (188, 178, 160), (0.50 if male else 0.30) * step(16.2, 18.0, d) * step(5.0, 7.5, y) * step(0.16, 0.26, t))

    # Relief: the edge of the preopercle with its crease, light on the plate behind it, and the seam under the gill cover.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    limit = np.interp(y, [p[1] for p in PREOPERCLE_EDGE[::-1]], [p[0] for p in PREOPERCLE_EDGE[::-1]])
    flank = (y < 16.0) & (y > 4.4)
    head *= (1 - 0.15 * flank * (d < limit) * step(1.4, 0.1, edge))[..., None]
    head = mix(head, (214, 206, 150) if male else (250, 248, 220), 0.38 * flank * (d >= limit) * (edge > 0.15) * (edge < 0.48))
    head = mix(head, (78, 72, 54) if male else (136, 136, 98), 0.55 * flank * (edge < 0.15))
    seam, _ = paintkit.polyline_distance(d, y, [(16.6, 7.8), (18.8, 6.6), (21.4, 6.2)])
    head = mix(head, (78, 70, 56) if male else (144, 144, 108), 0.50 * (seam < 0.12))
    head *= (1 + 0.07 * np.clip(1 - np.hypot((d - 13.2) / 2.5, (y - 10.2) / 2.6), 0, 1))[..., None]     # muscle of the cheek

    # The throat runs on from the lower jaw under the cheek: white in both.
    border = np.interp(d, [6.5, 10.4, 12.3, 14.6, 17.8, 21.0], [7.6, 7.3, 6.4, 5.3, 4.1, 2.8]) + 0.6 * (cloud - 0.5)
    head = mix(head, (238, 232, 214) if male else (252, 251, 246), 0.85 * step(border + 0.6, border - 0.6, y) * step(20.5, 15.5, d))

    # The upper jaw bone: a plate from the snout to behind the eye, dark above and below.
    cleft = np.interp(d, *lip_line(form))
    upper = np.interp(d, [1.0, 2.4, 5.9, 8.8, 10.4, 11.4], [0.5, 0.7, 1.05, 1.30, 1.1, 0.0])
    plate = (y > cleft - 0.35) & (y < cleft + upper) & (d < 11.3)
    fold = ~plate & (y > cleft - 0.55) & (y < cleft + upper + 0.26) & (d < 11.6) & (d > 1.6)
    head = mix(head, (212, 204, 166) if male else (240, 238, 212), 0.68 * plate * step(1.0, 2.2, d))
    head = mix(head, (60, 58, 44) if male else (112, 116, 76), 0.55 * fold)
    head = mix(head, (70, 56, 50), 0.60 * (d < 10.4) * (d > 0.6) * (np.abs(y - cleft) < 0.12))
    # two nostrils in front of the eye
    head = mix(head, (28, 28, 24), 0.85 * (np.abs(d - 4.4) < 0.30) * (np.abs(y - 13.4) < 0.22))
    # the socket: a soft shadow round the eye
    socket = np.hypot(d - Usual.eye["d"], y - Usual.eye["y"]) / Usual.eye["radius"]
    return head * (1 - 0.20 * step(1.70, 1.15, socket))[..., None]


def lip_line(form):
    """Height of the lip along the upper jaw, against the place on the usual head."""
    sex = Male if form == "male" else Usual
    line = np.array([ring[LIP] for ring in sex.head[:sex.corner + 1]])
    return on_usual_head(form, line[:, 0], line[:, 2])


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = paint_trunk(form, d, t, y, xs, ys)
    # shadow behind the gill cover, and a dark line where the fins stand on the body
    colour *= (1 - 0.30 * step(1.22, 1.0, ring) * (k > 2.2) * (k < 7.4))[..., None]
    colour *= (1 - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END) - 0.12 * (t < 0.015) * (d > DORSAL_START) * (d < DORSAL_END))[..., None]
    # the lateral line, nearly straight along the middle of the flank
    line = np.interp(d, [23.0, 33.0, 54.0, 74.0, 89.0], [14.6, 13.8, 13.0, 12.5, 12.4])
    colour *= (1 - 0.13 * (np.abs(y - line) < 0.11) * (xs % 4 < 3) * (d > 23.0))[..., None]
    colour = mix(colour, CAUDAL_BASE[form], 0.65 * step(83.0, 91.0, d) * step(0.10, 0.34, t))        # the flesh of the stalk takes on the colour of the fin

    colour *= (1 - 0.05 * (d > JOINTS[2]))[..., None]       # those faces look straight sideways and out of the row of the others

    u, v = on_usual_head(form, d, y)
    head = paint_head(form, x, v, u, t)
    # the hem of the gill cover, rosy in the male, and pale lilac in the female
    head = mix(head, (232, 138, 140) if form == "male" else (236, 208, 206), (0.80 if form == "male" else 0.38) * (ring > -0.13) * (k > 1.9) * (k < 6.4))
    head *= (1 - 0.18 * step(-0.36, -0.14, ring) * (ring < -0.13) * (k > 1.9) * (k < 7.4))[..., None]
    on_head = (ring <= 0) & ((u + 0.5 * (noise(y * 1.5, x * 2, 9) - 0.5) < 17.4 + 0.9 * x) | (k > 2))
    colour = np.where(on_head[..., None], head, colour)

    # The spots are counted down from the middle of the back, the first texel of every column.
    down = (ys - np.where(mask.any(axis=0), mask.argmax(axis=0), 0)) / DENSITY
    spotted = paint_spots(colour, back_spots(form), d, down, INK[form])
    return np.where((~on_head | (k < 2.6))[..., None], spotted, colour)


def paint_jaw(form, mask, attrs):
    """The pale lower jaw, dusky along the lip and at its tip."""
    y, d, k = attrs[..., 1], attrs[..., 2], attrs[..., 3]
    if form == "male":
        colour = ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(198, 184, 150), (228, 218, 186), (240, 234, 214), (242, 237, 222), (236, 230, 216)])
        colour = mix(colour, (112, 106, 78), 0.45 * step(0.50, 0.78, noise(d / 2.0, k * 1.6, 6)) * step(3.0, 5.0, d) * step(2.6, 1.4, k))
        colour = mix(colour, (76, 72, 62), 0.60 * step(4.2, 1.4, d) * step(3.2, 1.6, k))
        return mix(colour, (70, 62, 52), 0.45 * (k < 1.12) * step(1.4, 2.4, d))
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(212, 210, 176), (238, 236, 214), (250, 249, 242), (252, 251, 247), (247, 246, 241)])
    colour = mix(colour, (126, 128, 88), 0.50 * step(4.0, 0.8, d) * step(3.0, 1.2, k))
    return mix(colour, (92, 78, 66), 0.42 * (k < 1.12) * step(1.2, 2.2, d))


def paint_eye(form, attrs):
    """A large black pupil in a narrow bright ring, the iris pale brass, in the male darker and brown."""
    radius_of = (Male if form == "male" else Usual).eye["radius"]
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / radius_of
    tones = [(226, 204, 140), (206, 176, 112), (170, 138, 86), (104, 88, 58)] if form == "male" else [(252, 248, 220), (242, 236, 196), (220, 212, 160), (140, 142, 98)]
    colour = ramp(b / radius_of, [-0.9, -0.2, 0.4, 0.9], tones)
    colour = np.where(((radius > 0.54) & (radius < 0.68))[..., None], (246, 226, 164) if form == "male" else (255, 250, 214), colour)
    colour = np.where((radius <= 0.54)[..., None], (12, 13, 17), colour)
    colour = np.where((radius > 0.95)[..., None], (50, 48, 36) if form == "male" else (86, 90, 58), colour)
    colour = np.where((np.maximum(np.abs(a + 0.27), np.abs(b - 0.30)) < 0.12)[..., None], (250, 252, 252), colour)
    return colour, radius <= 1.14


def paint_teeth(mask, attrs, front):
    """Small pointed teeth in a row, those at the tip of the jaw larger."""
    along, out = attrs[..., 0], attrs[..., 1]
    size = np.interp(along, [0.0, front, front + 0.7, 9.0], [1.0, 1.0, 0.62, 0.42]) * (0.80 + 0.20 * cell_random(np.floor(along / 0.90), 0, 71))
    shape = np.abs(along / 0.90 % 1 - 0.5) < 0.42 * (1.12 - out / np.maximum(size, 1e-6))
    return ramp(out, [0.0, 0.4, 1.0], [(214, 206, 176), (246, 242, 222), (255, 254, 244)]), mask & shape & (out < size)


CAUDAL_BASE = {"usual": (186, 180, 128), "male": (196, 166, 140)}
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


def fin_spots(m, colour, ink, apart, rows, long, wide, length, seed, strength=0.92):
    """Oval spots in staggered rows across the rays, each lying along them. `apart` is in rays, `rows` in shares of their length."""
    place = m.cell + m.across
    for number, along in enumerate(rows):
        spaced = apart / (0.45 + 0.55 * along)      # the rays run together towards the foot of the fin
        for column in range(int(m.count / spaced) + 2):
            wild = [float(cell_random(column, number, seed + n)) - 0.5 for n in range(3)]
            centre = spaced * (column + 0.5 * (number % 2) + 0.75 * wild[0])
            size = 1 + 0.40 * wild[2]
            off = np.hypot((m.along - along - 0.10 * wild[1]) * length / (long * size), (place - centre) * m.gap / (wide * size))
            colour = mix(colour, ink, strength * m.inside * step(1.18, 0.88, off))
    return colour


def paint_dorsal(form, m):
    tones, ray = (([(142, 146, 92), (166, 168, 118), (150, 150, 112), (104, 106, 82)], (98, 102, 66)) if form == "usual"
                  else ([(126, 114, 102), (144, 130, 108), (128, 116, 98), (150, 124, 108)], (78, 72, 62)))
    colour = rays_of(m, ramp(m.along, [0.0, 0.35, 0.75, 1.0], tones), ray, 0.42) * grain(m, 7)
    return fin_spots(m, colour, INK[form], 3.4, (0.22, 0.50, 0.76), 0.70, 0.34, 8.0, 61, 0.38), cut(m)


def paint_adipose(form, m):
    """Spotted, with a dark edge."""
    tones = [(126, 132, 78), (146, 150, 92), (118, 122, 76)] if form == "usual" else [(128, 116, 106), (142, 130, 108), (108, 100, 84)]
    colour = ramp(m.along, [0.0, 0.5, 1.0], tones)
    colour = fin_spots(m, colour, INK[form], 2.2, (0.35, 0.68), 0.62, 0.42, 4.5, 67, 0.85)
    return mix(colour, INK[form], 0.75 * step(0.84, 0.92, m.along)), m.inside & (m.along <= 1.0)


def paint_anal(form, m):
    tones, ray = (([(238, 234, 208), (196, 192, 142), (156, 154, 110), (128, 128, 94)], (112, 112, 78)) if form == "usual"
                  else ([(182, 156, 142), (122, 110, 94), (88, 82, 72), (104, 96, 66)], (60, 56, 50)))
    colour = rays_of(m, ramp(m.along, [0.0, 0.3, 0.7, 1.0], tones), ray, 0.42)
    return mix(colour, (206, 196, 140), 0.45 * step(0.12, 0.02, m.position)) * grain(m, 11), cut(m)


def paint_caudal(form, m):
    """The mark of the species: large black ovals on both lobes, on olive yellow, on amber in the male."""
    outer = np.abs(m.position * 2 - 1)
    tones = ([CAUDAL_BASE[form], (190, 186, 126), (186, 182, 118), (160, 158, 100), (118, 118, 76)] if form == "usual"
             else [CAUDAL_BASE[form], (198, 172, 112), (206, 178, 92), (186, 156, 74), (128, 106, 56)])
    colour = rays_of(m, ramp(m.along + 0.08 * (cell_random(m.cell, 0, 13) - 0.5), [0.0, 0.25, 0.55, 0.85, 1.0], tones), (124, 122, 78) if form == "usual" else (136, 110, 62), 0.36, branch=0.42)
    colour = mix(colour, (110, 110, 72) if form == "usual" else (120, 98, 58), 0.40 * step(0.90, 0.98, outer)) * grain(m, 12)
    return fin_spots(m, colour, INK[form], 2.5, (0.17, 0.35, 0.52, 0.68, 0.84), 0.82, 0.42, 10.5, 41), cut(m, 0.015)


def paint_pectoral(form, m):
    tones, ray = (([(206, 200, 148), (164, 162, 108), (120, 122, 84), (92, 96, 70)], (84, 88, 60)) if form == "usual"
                  else ([(170, 154, 116), (126, 118, 82), (92, 88, 68), (72, 70, 58)], (56, 54, 44)))
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], tones)
    colour = mix(colour, (222, 214, 160) if form == "usual" else (178, 162, 100), 0.42 * step(0.45, 1.0, m.position) * step(0.05, 0.2, m.along))
    return rays_of(m, colour, ray, 0.30, branch=2), cut(m)


def paint_pelvic(form, m):
    tones, ray = (([(240, 236, 212), (204, 200, 150), (166, 164, 116), (138, 138, 100)], (116, 116, 80)) if form == "usual"
                  else ([(196, 178, 146), (148, 136, 92), (102, 96, 70), (82, 78, 60)], (62, 58, 48)))
    colour = rays_of(m, ramp(m.along, [0.0, 0.3, 0.7, 1.0], tones), ray, 0.40)
    return mix(colour, (232, 226, 190) if form == "usual" else (200, 184, 122), 0.40 * step(0.16, 0.04, m.position)), cut(m)


FIN_PAINTERS = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"usual": {"mouth": (200, 178, 170), "gills": (142, 120, 108)}, "male": {"mouth": (150, 132, 128), "gills": (122, 74, 70)}}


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
            skin, k, ring = mask, attrs[..., 3], np.where(attrs[..., 2] > JOINTS[2] - 1, attrs[..., 4], 0)
    for name, plain in PLAIN[form].items():
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)

    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    alpha &= ~(~skin & (xs > np.nonzero(skin)[1].max() - 24) & (ys < LAYOUT["dorsal"][1] - 2))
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
        fin_colour, fin_alpha = painter(form, paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[form][name].rays))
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

    # Cruising: two even beats a second with the rear third, while the front stays calm.
    swim = animkit.Clip(0.50, 12)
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
    fold(dart, 0.72, 0.70)     # no lower: the foot of the male's fin sinks into the hump with it
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and slap back,
    # then a pause with a twitch; gasping all the while. The root is lowered so that the flank rests on the ground, and
    # lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    lying = 5.5 * UNIT - (GROUND + 11.0 * UNIT)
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
