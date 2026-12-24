"""Atlantic salmon (Salmo salar): the silver fish fresh from the sea and the male in spawning dress. Model, two
textures and animations.

    python tools/species/atlantic_salmon.py            writes the four asset files
    python tools/species/atlantic_salmon.py --layout   writes textures that show the layout instead

An adult of 75 cm total length at real size: 16 units to the block, so 12 units from the snout to the corners of the
tail fin. Everything below is given in hundredths of that length: `d` behind the tip of the snout, `y` above the lowest
point of the belly, `x` from the middle. Only the finished model is brought to size, by `place`. The proportions are
measured on a pair swimming exactly side on and on two fish held up by anglers: head 19 % of the length, greatest depth
18 % in front of the dorsal fin, tail stalk 7 %.

The spawning male has a longer snout and a hooked lower jaw, the kype, whose knob stands up in front of the snout. So the
front of the body, as far as the first joint, is built twice: `body_male` and `jaw_male` replace the usual ones. Both lie in
the same place on the texture, as he has a texture of his own.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "atlantic_salmon"
WIDTH, HEIGHT = 512, 256
UNIT = 0.12         # units in one hundredth of the length
GROUND = 0.30       # height of the belly in units
DENSITY = 5.2       # texels per hundredth: a texel is 1.4 mm of fish
EYE_DENSITY = 8.5
AXIS = 8.95         # height of the middle of the tail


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
    (14.0, 15.8, 2.40, 4.20),
    (19.0, 16.9, 1.50, 4.70),
    (25.0, 17.8, 0.65, 5.05),
    (32.0, 18.3, 0.12, 5.25),
    (39.5, 18.4, 0.00, 5.20),
    (47.5, 17.8, 0.18, 4.90),
    (55.0, 16.8, 0.70, 4.35),
    (63.0, 15.55, 1.65, 3.60),
    (70.5, 14.3, 3.10, 2.80),
    (77.5, 13.1, 4.85, 2.05),
    (82.5, 12.45, 5.45, 1.60),
    (86.5, 12.5, 5.40, 1.10),
    (92.0, 12.6, 5.30, 0.80),
])
JOINTS = (55.0, 77.5, 86.5)       # body | rear | tail | caudal fin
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
        [(0.00, 0.00, 9.85), (0.03, 0.35, 9.78), (0.12, 0.66, 9.58), (0.28, 0.85, 9.25), (0.40, 0.92, 8.95), (0.45, 0.88, 8.55), (0.42, 0.58, 8.5), (0.38, 0.29, 8.5), (0.35, 0.0, 8.5)],
        snout(1.55, 11.3, (0.85, 11.2), (1.50, 10.8), (1.85, 10.1), (1.98, 9.10), (1.88, 8.12)),
        snout(5.10, 13.05, (1.35, 12.9), (2.30, 12.35), (2.80, 11.35), (3.02, 8.45), (2.90, 7.05)),
        [(8.80, 0.00, 14.3), (8.80, 1.60, 14.13), (8.80, 2.75, 13.5), (8.85, 3.35, 12.3), (8.90, 3.72, 8.15), (8.90, 3.58, 6.2), (8.90, 2.85, 4.95), (8.90, 1.60, 4.45), (8.90, 0.0, 4.3)],
        # edge of the preopercle, sweeping forward to the throat
        [(12.9, 0.00, 15.45), (12.9, 1.85, 15.25), (13.1, 3.25, 14.5), (13.4, 3.98, 13.0), (13.6, 4.35, 8.6), (13.3, 4.20, 5.8), (12.4, 3.35, 3.9), (11.6, 1.80, 3.2), (11.2, 0.0, 3.05)],
        # rear edge of the gill cover
        [(16.8, 0.00, 16.40), (16.9, 1.95, 16.20), (17.3, 3.50, 15.3), (18.1, 4.40, 13.5), (18.7, 4.82, 9.2), (18.2, 4.62, 5.8), (16.7, 3.60, 3.3), (15.2, 1.95, 2.35), (14.4, 0.0, 2.2)],
    ]
    corner = 3      # the ring at the corner of the mouth, just behind the eye
    eye = dict(d=6.95, y=9.95, radius=1.02)
    # the lower jaw: d, half width of the lip, height of the lip and of the lower edge
    jaw = [(0.55, 0.85, 8.45, 7.75), (1.85, 1.84, 8.05, 6.90), (5.40, 2.80, 6.98, 5.65), (9.2, 3.62, 6.12, 4.27)]


class Male:
    """The spawning male: longer in front of the eye, his jaws arched apart behind the knob of the lower one."""
    head = [
        [(0.35, 0.00, 10.1), (0.37, 0.35, 10.03), (0.42, 0.62, 9.82), (0.52, 0.78, 9.5), (0.60, 0.80, 9.1), (0.72, 0.72, 8.62), (0.75, 0.48, 8.6), (0.75, 0.24, 8.6), (0.75, 0.0, 8.6)],
        snout(2.00, 11.3, (0.85, 11.2), (1.48, 10.8), (1.78, 10.2), (1.86, 9.65), (1.76, 8.95)),
        snout(5.00, 12.55, (1.20, 12.42), (2.05, 11.95), (2.50, 11.1), (2.70, 9.50), (2.60, 8.05)),
        snout(7.60, 13.45, (1.42, 13.3), (2.42, 12.7), (2.95, 11.65), (3.20, 8.45), (3.08, 7.00)),
        [(11.6, 0.00, 14.75), (11.6, 1.68, 14.57), (11.6, 2.90, 13.9), (11.65, 3.52, 12.6), (11.7, 3.90, 8.0), (11.7, 3.75, 5.95), (11.7, 3.00, 4.7), (11.7, 1.70, 4.15), (11.7, 0.0, 4.0)],
        [(15.0, 0.00, 15.75), (15.0, 1.90, 15.55), (15.2, 3.40, 14.8), (15.4, 4.15, 13.2), (15.6, 4.52, 8.6), (15.3, 4.35, 5.6), (14.4, 3.50, 3.6), (13.6, 1.90, 2.85), (13.2, 0.0, 2.7)],
        [(18.4, 0.00, 16.65), (18.5, 2.00, 16.45), (18.9, 3.60, 15.5), (19.7, 4.52, 13.6), (20.3, 4.95, 9.2), (19.8, 4.75, 5.6), (18.3, 3.72, 3.05), (16.8, 2.02, 2.05), (16.0, 0.0, 1.95)],
    ]
    corner = 4
    eye = dict(d=9.60, y=10.0, radius=1.02)
    jaw = [(0.00, 0.60, 8.55, 7.35), (1.35, 1.12, 8.75, 6.45), (2.55, 1.62, 7.50, 6.05), (5.00, 2.40, 7.42, 5.55), (8.00, 3.05, 6.88, 4.95), (12.0, 3.80, 5.87, 3.97)]


STEP = (0.0, 0.0, 0.0, 0.34, 0.50, 0.46, 0.30, 0.12, 0.0)   # how far the gill cover stands out from the shoulder
# Counted from the edge of the gill cover, which has the number 0 on both heads:
FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 9, 10


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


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
        section([25.0, 25.0, 25.2, 25.6, 25.8, 25.5, 24.7, 24.0, 23.7], BODY_SHAPE),
        section(32.0, BODY_SHAPE),
        section(39.5, BODY_SHAPE),
        section(47.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(63.0, BODY_SHAPE),
        section(70.5, TAIL_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


EYE_RIM = 1.24  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(Usual.eye["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 126), "dorsal": (86, 131), "anal": (86, 192), "pectoral": (182, 131), "pelvic": (182, 178), "jaw": (268, 131), "adipose": (268, 176),
          "eye": (312, 176), "mouth": (346, 131), "gills": (356, 131)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = float(bot(d) if down else top(d))
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END, ADIPOSE_START, ADIPOSE_END = 41.0, 51.2, 66.5, 73.6, 73.4, 75.9


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.7], np.linspace(DORSAL_START + 1.5, DORSAL_END, 11)])
    dorsal = lean(bases, [2.6, 5.4, 8.0, 8.9, 8.7, 8.1, 7.4, 6.7, 6.0, 5.4, 4.9, 4.4, 4.0], np.interp(np.arange(13), [0, 2, 12], [42, 44, 60]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.6], np.linspace(ANAL_START + 1.2, ANAL_END, 9)])
    anal = lean(bases, [2.6, 5.2, 7.6, 8.2, 7.8, 7.0, 6.2, 5.4, 4.7, 4.1, 3.6], np.interp(np.arange(11), [0, 2, 10], [32, 35, 55]), down=True)
    # The adipose fin: a fleshy lobe, narrow at its foot and rounded behind.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (74.7, 15.0)), (foot(74.0), (76.1, 15.8)), (foot(74.6), (77.7, 16.0)),
               (foot(75.1), (79.0, 15.5)), (foot(75.5), (79.3, 14.6)), (foot(ADIPOSE_END), (78.3, 13.7))]

    # Tail fin: a slight, even fork with pointed corners.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.92, 1.0], [96.1, 96.25, 96.7, 97.6, 99.0, 100.0, 98.4])
    wide = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.92, 1.0], [0, 2.1, 4.4, 6.8, 9.1, 10.3, 10.3]) * np.sign(spread)
    caudal = [((86.7 + 0.9 * (1 - s), AXIS + 3.5 * t), (d, AXIS + h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [4.2, 5.8, 7.6, 9.4, 11.0, 11.6, 10.8])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -11, 3]))
        base = np.array([0.3 * t, 1.15 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [4.4, 5.9, 7.2, 8.0, 8.1, 7.2])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -8, 9]))
        pelvic.append(((0.0, 0.95 * t), (length * np.cos(angle), 0.95 * t + length * np.sin(angle))))
    sheet = dict(pad=0.35)
    return {
        "dorsal": Fin(dorsal, [0, 2, 6, 12], embed=0.9, **sheet),
        "anal": Fin(anal, [0, 2, 5, 10], embed=0.9, **sheet),
        "adipose": Fin(adipose, [0, 2, 5], embed=0.7, **sheet),
        "caudal": Fin(caudal, [0, 3, 7, 13, 17, 20], embed=1.6, **sheet),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], embed=1.4, **sheet),
        "pelvic": Fin(pelvic, [0, 3, 9], embed=1.0, **sheet),
    }


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([3.05, 3.80, 17.7])
PECTORAL_ALONG = unit([0.42, -0.10, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([1.95, 0.85, 47.0])
PELVIC_ALONG = unit([0.34, -0.26, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))
DORSAL_PIVOT = (0, float(top(DORSAL_END)) - 0.4, DORSAL_END)    # it folds by shrinking towards the end of its base
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.4, ANAL_END)
JAW_PIVOT = (0, 6.1, 10.6)      # between the corners of both mouths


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
            if k == LIP or i == sex.corner - 1:
                mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
            elif k == LIP + 1:              # the flat palate needs no more than one strip here
                mesh.add([points[0], points[1], loft.rings[i + 1][-1], loft.rings[i][-1]], patch("mouth"), outward=(0, -1, -0.3), island="mouth")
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
    add_jaw(model.male["jaw"], Male)
    far_eye = add_eyes(body, loft, Usual)
    add_eyes(model.male["body"], his, Male)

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
                  mouth=Usual.corner, lip=LIP, eye=far_eye, keep=("caudal", "adipose"), without=("jaw",), tolerance=0.007)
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
    """The lower jaw: a wedge of its own, so that the mouth can open."""
    points = []
    for d, w, lip, low in sex.jaw:
        ring = np.array([(0, lip - (0.06 if d < 1 else 0.35), d), (w, lip, d), (0.82 * w, low + 0.33 * (lip - low), d), (0.45 * w, low + 0.07 * (lip - low), d), (0, low, d)])
        ring[:, 2] += np.interp(d, [sex.jaw[0][0], 5.0], [0.45, 0.0]) * ring[:, 0] / w      # round when seen from above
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
    "usual": ([0.00, 0.10, 0.20, 0.29, 0.38, 0.48, 0.60, 0.74, 0.88, 1.00],
              [(58, 84, 90), (66, 96, 102), (92, 126, 132), (148, 178, 184), (206, 226, 234), (236, 246, 254), (244, 251, 255), (246, 252, 255), (246, 251, 254), (240, 245, 247)]),
    "male": ([0.00, 0.10, 0.20, 0.30, 0.42, 0.54, 0.66, 0.78, 0.90, 1.00],
             [(68, 60, 38), (80, 69, 42), (118, 98, 58), (172, 138, 82), (214, 168, 100), (240, 186, 112), (254, 200, 122), (255, 204, 126), (238, 192, 130), (206, 172, 126)])}
HEAD_TONES = ([0.00, 0.12, 0.24, 0.38, 0.54, 0.70, 0.86, 1.00], {
    "usual": [(54, 74, 76), (62, 86, 88), (94, 120, 122), (166, 186, 190), (218, 228, 234), (240, 245, 249), (252, 253, 254), (246, 247, 246)],
    "male": [(58, 54, 32), (70, 64, 36), (112, 98, 50), (168, 146, 72), (214, 180, 84), (232, 196, 96), (228, 204, 136), (218, 206, 168)]})
PREOPERCLE_EDGE = [(12.9, 14.0), (13.55, 11.8), (13.75, 9.0), (13.4, 6.4), (12.4, 4.6), (11.2, 3.7)]     # downwards
FORM = ([0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 0.82, 0.92, 1.0], [0.93, 0.97, 1.0, 1.02, 1.02, 0.99, 0.95, 0.95, 0.98])
# Spots are stamps of a few texels: the crosses and half moons of a salmon, and rounder ones for head and spawning male.
CROSSES = [".#..#. ###### .####. ##..## #...#.", "##.#. .###. .##.. ####. #..#.", ".#.## .###. ###.. #.##. ...#.", "#..# ###. .### #.##", ".##. ###. .### .#..", ".#..# ..### .##.. ##.#.", "##.. .### ###. .#.#"]
ROUND = [".##. #### #### .##.", ".## ### ##.", ".##. #### .###", "### ### .#.", ".##.. ##### .####"]


def spots_of(form):
    """Where the spots lie: d, share of the girth, colour, stamp. A loose, jittered grid, the same at every run."""
    spots = []
    rng = np.random.default_rng(75 if form == "usual" else 21)
    rows = ([(0.11, 5.0, 0.60), (0.18, 4.6, 0.80), (0.25, 4.6, 0.80), (0.32, 5.2, 0.65), (0.39, 6.4, 0.40)] if form == "usual"
            else [(0.10, 4.2, 0.80), (0.17, 3.8, 0.90), (0.24, 3.6, 0.92), (0.31, 3.6, 0.92), (0.38, 3.8, 0.88), (0.45, 4.2, 0.75), (0.53, 5.0, 0.55), (0.61, 6.4, 0.35)])
    for index, (t, gap, chance) in enumerate(rows):
        for d in np.arange(21.5 + gap * 0.5 * (index % 2), 84.0, gap):
            here = d + rng.uniform(-0.32, 0.32) * gap, t + rng.uniform(-0.024, 0.024)
            keep = rng.random() < chance * np.interp(d, [20, 45, 84], [1.0, 0.9, 0.62])
            stamp, red = rng.integers(0, 100), rng.random() < np.interp(t, [0.2, 0.34, 0.6], [0.12, 0.50, 0.85])
            if keep:
                spots.append((*here, "red" if form == "male" and red else "black", stamp))
    return spots


def cheek_spots(form):
    """Round ones on the gill cover, as d and y on the head."""
    if form == "usual":
        return [(15.4, 11.9, "black", 0), (17.0, 10.1, "black", 1), (12.0, 12.2, "black", 3)]
    return [(16.4, 12.3, "black", 0), (17.4, 10.8, "red", 2), (15.6, 9.7, "red", 1), (17.2, 8.6, "red", 3), (12.4, 12.4, "black", 2), (15.6, 7.4, "red", 0), (12.0, 10.6, "red", 1), (15.0, 11.6, "black", 3)]


def stamps(colour, form, where, mask, u, v, spots, shapes, stretch):
    """Presses the spots into the skin; u and v are the coordinates in which their places are given."""
    ys, xs = np.nonzero(mask)
    ink = {"usual": {"black": (34, 42, 48)}, "male": {"black": (44, 32, 26), "red": (206, 62, 34)}}[form]
    halo = {"usual": (250, 252, 254), "male": (244, 208, 150)}[form]
    for a, b, tone, index in spots:
        away = np.hypot(u[ys, xs] - a, (v[ys, xs] - b) * stretch)
        nearest = int(np.argmin(away))
        if away[nearest] > 0.6:
            continue
        shape = np.array([[c == "#" for c in row] for row in shapes[index % len(shapes)].split()])
        if index % 2:
            shape = shape[:, ::-1]
        y0, x0 = ys[nearest] - shape.shape[0] // 2, xs[nearest] - shape.shape[1] // 2
        full = np.zeros(mask.shape, bool)
        full[y0:y0 + shape.shape[0], x0:x0 + shape.shape[1]] = shape
        ring = paintkit.grow(full, 1) & ~full & where
        colour[ring] = mix(colour[ring], halo, 0.10 if form == "usual" else 0.36 if b > 0.27 else 0.16)
        full &= where
        colour[full] = mix(colour[full], ink[tone], 0.86)
    return colour


def paint_trunk(form, d, t, y, xs, ys):
    """The scaled part of the body."""
    wander = noise(d / 3.4, t * 7, 21) - 0.5
    colour = ramp(t + (0.030 if form == "usual" else 0.06) * wander, *TRUNK[form])
    if form == "usual":
        # a breath of violet over the silver, and of green where it meets the back
        colour = mix(colour, (232, 230, 252), 0.32 * step(0.42, 0.50, t) * step(0.66, 0.56, t))
        colour = mix(colour, (170, 206, 200), 0.30 * step(0.24, 0.30, t) * step(0.42, 0.35, t))
    else:
        # marbled: dark clouds from the back, coppery red ones on the flank and towards the tail
        cloud = noise(d / 3.0, y / 2.6, 33) * 0.65 + noise(d / 1.3, y / 1.2, 34) * 0.35
        colour = mix(colour, (104, 82, 50), 0.46 * step(0.50, 0.76, cloud) * step(0.12, 0.24, t) * step(0.74, 0.52, t))
        copper = noise(d / 3.6, y / 2.2, 43) * 0.65 + noise(d / 1.4, y / 1.1, 44) * 0.35
        colour = mix(colour, (232, 112, 58), 0.50 * step(0.46, 0.72, copper) * step(0.26, 0.40, t) * step(0.94, 0.78, t))
        colour = mix(colour, (228, 116, 62), 0.30 * step(52.0, 82.0, d) * step(0.22, 0.40, t))
    # Scales are only a few texels long here: rows of slightly lighter and darker ones, no more.
    row = ys // 2
    inside = step(0.97, 0.84, t) * step(0.05, 0.20, t)
    shimmer = 0.6 * (cell_random((xs + 2 * (row % 2)) // 3, row, 23) - 0.5) + 0.45 * ((row % 2) - 0.5) - 0.40 * ((xs + 2 * (row % 2)) % 3 == 2)
    colour = colour * (1 + 0.085 * shimmer * inside + 0.05 * (noise(d / 2.6, t * 9, 1) - 0.5))[..., None]
    return colour * np.interp(t, *FORM)[..., None]


def on_usual_head(form, d):
    """The place on the usual head that answers to a place on this one: the same painter serves both."""
    return np.interp(d, [0.3, 9.6, 11.7, 15.6, 20.3, 26.0], [0.0, 6.95, 8.9, 13.6, 18.7, 24.4]) if form == "male" else d


def paint_head(form, x, y, d, t):
    """Smooth and without scales: a dark crown, silver or brassy cheeks and a pale throat."""
    male = form == "male"
    cloud = noise(d / 2.3, y / 2.0, 2) * 0.65 + noise(d / 1.0, y / 0.9, 3) * 0.35
    head = ramp(t + 0.05 * (cloud - 0.5), HEAD_TONES[0], HEAD_TONES[1][form])
    side = step(0.20, 0.32, t) * step(0.82, 0.70, t)
    head = mix(head, (250, 208, 84) if male else (255, 255, 255), 0.45 * step(0.50, 0.72, cloud) * side * step(8.0, 12.0, d))
    head = mix(head, (118, 92, 50) if male else (170, 192, 200), (0.46 if male else 0.34) * step(0.48, 0.28, cloud) * side)
    # the snout is darker
    head = mix(head, (76, 66, 38) if male else (72, 90, 94), 0.55 * step(6.0, 1.5, d) * step(0.62, 0.40, t))
    if male:    # the worn, whitish tip of his snout
        head = mix(head, (232, 218, 188), 0.75 * step(1.7, 0.7, d) * step(10.6, 9.9, y))

    # Relief: the edge of the preopercle with its crease, light on the plate behind it, and the seam under the gill cover.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    limit = np.interp(y, [p[1] for p in PREOPERCLE_EDGE[::-1]], [p[0] for p in PREOPERCLE_EDGE[::-1]])
    flank = (y < 14.0) & (y > 3.8)
    head *= (1 - 0.15 * flank * (d < limit) * step(1.3, 0.1, edge))[..., None]
    head = mix(head, (250, 232, 170) if male else (255, 255, 255), 0.35 * flank * (d >= limit) * (edge > 0.14) * (edge < 0.45))
    head = mix(head, (84, 66, 38) if male else (110, 130, 138), 0.55 * flank * (edge < 0.15))
    seam, _ = paintkit.polyline_distance(d, y, [(13.9, 6.7), (15.8, 5.7), (18.0, 5.4)])
    head = mix(head, (104, 82, 48) if male else (134, 152, 160), 0.55 * (seam < 0.12))
    head *= (1 + 0.07 * np.clip(1 - np.hypot((d - 11.2) / 2.2, (y - 8.4) / 2.2), 0, 1))[..., None]      # muscle of the cheek

    # The pale throat runs on from the lower jaw under the cheek.
    border = np.interp(d, [6.0, 8.9, 10.5, 12.4, 15.0, 18.0], [6.2, 6.1, 5.3, 4.5, 3.6, 2.4]) + 0.6 * (cloud - 0.5)
    head = mix(head, (240, 218, 172) if male else (248, 252, 254), 0.80 * step(border + 0.6, border - 0.6, y) * step(17.5, 13.0, d))

    # The upper jaw bone: a plate from the snout to the hind edge of the eye, dark above and below.
    cleft = np.interp(d, *lip_line(form))
    upper = np.interp(d, [1.0, 2.4, 5.0, 7.6, 8.8, 9.5], [0.5, 0.65, 0.95, 1.20, 1.0, 0.0])
    plate = (y > cleft - 0.35) & (y < cleft + upper) & (d < 9.5)
    fold = ~plate & (y > cleft - 0.55) & (y < cleft + upper + 0.24) & (d < 9.8) & (d > 1.6)
    head = mix(head, (222, 200, 140) if male else (240, 245, 247), 0.65 * plate * step(1.0, 2.2, d))
    head = mix(head, (88, 70, 40) if male else (98, 116, 122), 0.55 * fold)
    head = mix(head, (84, 62, 52), 0.60 * (d < 8.9) * (d > 0.6) * (np.abs(y - cleft) < 0.12))
    # two nostrils in front of the eye
    head = mix(head, (30, 34, 32), 0.85 * (np.abs(d - 3.75) < 0.28) * (np.abs(y - 10.35) < 0.20))
    # the socket: a soft shadow round the eye
    eye = Usual.eye
    socket = np.hypot(d - eye["d"], y - eye["y"]) / eye["radius"]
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
    line = np.interp(d, [20.0, 30.0, 50.0, 70.0, 87.0], [10.9, 10.3, 9.7, 9.1, 8.95])
    colour *= (1 - (0.15 if form == "usual" else 0.20) * (np.abs(y - line) < 0.10) * (xs % 4 < 3) * (d > 20.0))[..., None]
    colour = mix(colour, CAUDAL_BASE[form], 0.75 * step(80.0, 89.5, d) * step(0.10, 0.34, t))        # the flesh of the stalk takes on the colour of the fin
    trunk = mask & (ring >= 1) & (d < 85)
    colour = stamps(colour, form, trunk, trunk, d, t, spots_of(form), CROSSES if form == "usual" else ROUND + CROSSES[2:4], 24.0)

    u = on_usual_head(form, d)
    head = paint_head(form, x, y, u, t)
    head = mix(head, (240, 222, 168) if form == "male" else (252, 254, 255), 0.45 * (ring > -0.07) * (k > 1.9) * (k < 7.4))     # the pale hem of the gill cover
    head *= (1 - 0.16 * step(-0.30, -0.08, ring) * (ring < -0.07) * (k > 1.9) * (k < 7.4))[..., None]
    cheek = mask & (ring <= 0)
    head = stamps(head, form, cheek, cheek & (k > 1), u, y, cheek_spots(form), ROUND, 1.0)
    on_head = (ring <= 0) & ((u + 0.5 * (noise(y * 1.5, x * 2, 9) - 0.5) < 14.6 + 0.9 * x) | (k > 2))
    return np.where(on_head[..., None], head, colour)


def paint_jaw(form, mask, attrs):
    """The pale lower jaw, dusky along the lip and at its tip; that of the male ends in a whitish knob."""
    y, d, k = attrs[..., 1], attrs[..., 2], attrs[..., 3]
    if form == "male":
        colour = ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(206, 184, 132), (236, 212, 156), (244, 224, 178), (240, 224, 186), (230, 214, 178)])
        colour = mix(colour, (128, 104, 62), 0.40 * step(0.50, 0.80, noise(d / 2.0, k * 1.6, 6)) * step(2.0, 4.0, d))
        colour = mix(colour, (244, 232, 210), 0.80 * step(3.0, 1.6, d))
        rim = 0.7
    else:
        colour = ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(206, 216, 220), (236, 241, 244), (250, 252, 252), (252, 253, 252), (246, 247, 246)])
        colour = mix(colour, (128, 146, 150), 0.55 * step(3.6, 0.8, d) * step(3.0, 1.2, k))
        rim = 1.2
    return mix(colour, (92, 74, 64), 0.42 * (k < 1.12) * step(rim, rim + 1, d))


def paint_eye(form, attrs):
    """A large black pupil in a narrow bright ring, the iris silver or brass, dusky above."""
    radius_of = Usual.eye["radius"]
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / radius_of
    tones = [(250, 224, 158), (238, 206, 132), (204, 168, 98), (128, 104, 62)] if form == "male" else [(252, 250, 236), (240, 238, 218), (206, 208, 190), (126, 140, 138)]
    colour = ramp(b / radius_of, [-0.9, -0.2, 0.4, 0.9], tones)
    colour = np.where(((radius > 0.52) & (radius < 0.66))[..., None], (255, 240, 186), colour)
    colour = np.where((radius <= 0.52)[..., None], (12, 13, 17), colour)
    colour = np.where((radius > 0.95)[..., None], (66, 56, 36) if form == "male" else (70, 86, 90), colour)
    colour = np.where((np.maximum(np.abs(a + 0.24), np.abs(b - 0.27)) < 0.12)[..., None], (250, 252, 252), colour)
    return colour, radius <= 1.14


CAUDAL_BASE = {"usual": (156, 176, 184), "male": (196, 140, 92)}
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


def paint_dorsal(form, m):
    tones, ray = (([(98, 122, 128), (124, 146, 152), (134, 152, 158), (104, 120, 128)], (72, 90, 98)) if form == "usual"
                  else ([(116, 96, 62), (140, 116, 80), (134, 108, 80), (92, 76, 62)], (78, 62, 44)))
    colour = rays_of(m, ramp(m.along, [0.0, 0.35, 0.75, 1.0], tones), ray, 0.42)
    # a few dark spots near its foot
    for place, high, size in ((0.22, 0.26, 0.05), (0.42, 0.40, 0.045), (0.62, 0.24, 0.05), (0.80, 0.42, 0.04)):
        colour = mix(colour, (40, 46, 50) if form == "usual" else (54, 40, 32), 0.70 * (np.hypot(m.position - place, (m.along - high) * 0.55) < size))
    return colour * grain(m, 7), cut(m)


def paint_adipose(form, m):
    tones = [(96, 122, 128), (112, 136, 142), (92, 112, 118)] if form == "usual" else [(118, 96, 58), (138, 106, 64), (168, 96, 56)]
    return ramp(m.along, [0.0, 0.5, 1.0], tones), m.inside & (m.along <= 1.0)


def paint_anal(form, m):
    tones, ray, front = (([(246, 249, 250), (226, 234, 238), (196, 208, 214), (174, 188, 196)], (142, 158, 168), (255, 255, 255)) if form == "usual"
                         else ([(206, 150, 96), (164, 122, 88), (118, 94, 78), (98, 80, 72)], (74, 58, 50), (236, 214, 184)))
    colour = mix(ramp(m.along, [0.0, 0.3, 0.7, 1.0], tones), front, 0.65 * step(0.16, 0.05, m.position) * step(0.15, 0.4, m.along))
    return rays_of(m, colour, ray, 0.42) * grain(m, 11), cut(m)


def paint_caudal(form, m):
    """Dusky and without spots, darkest along the hind edge."""
    outer = np.abs(m.position * 2 - 1)
    reach = m.along + 0.08 * (cell_random(m.cell, 0, 13) - 0.5) - 0.06 * step(0.6, 1.0, outer)
    tones, ray = (([CAUDAL_BASE[form], (160, 178, 186), (134, 152, 162), (110, 128, 138), (78, 92, 102)], (88, 104, 114)) if form == "usual"
                  else ([CAUDAL_BASE[form], (172, 122, 84), (142, 106, 80), (114, 88, 70), (80, 64, 54)], (82, 62, 48)))
    colour = rays_of(m, ramp(reach, [0.0, 0.25, 0.55, 0.85, 1.0], tones), ray, 0.42, branch=0.42)
    colour = mix(colour, tones[-1], 0.35 * step(0.86, 0.97, outer))
    return colour * grain(m, 12), cut(m, 0.015)


def paint_pectoral(form, m):
    tones, ray = (([(206, 220, 226), (150, 168, 176), (112, 130, 140), (90, 106, 116)], (70, 86, 96)) if form == "usual"
                  else ([(190, 146, 86), (132, 106, 72), (98, 82, 64), (78, 66, 56)], (58, 48, 42)))
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], tones)
    colour = mix(colour, (232, 238, 242) if form == "usual" else (196, 158, 108), 0.42 * step(0.45, 1.0, m.position) * step(0.05, 0.2, m.along))
    return rays_of(m, colour, ray, 0.30, branch=2), cut(m)


def paint_pelvic(form, m):
    tones, ray, front = (([(222, 230, 234), (196, 206, 212), (160, 174, 182), (136, 152, 162)], (112, 128, 138), (228, 234, 238)) if form == "usual"
                         else ([(212, 156, 98), (160, 120, 84), (112, 90, 74), (90, 74, 66)], (68, 54, 46), (238, 218, 190)))
    colour = mix(ramp(m.along, [0.0, 0.3, 0.7, 1.0], tones), front, 0.60 * step(0.14, 0.04, m.position) * step(0.2, 0.5, m.along))
    return rays_of(m, colour, ray, 0.40), cut(m)


FIN_PAINTERS = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
PLAIN = {"usual": {"mouth": (212, 186, 182), "gills": (104, 84, 88)}, "male": {"mouth": (196, 156, 140), "gills": (74, 44, 34)}}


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
    idle = animkit.Clip(3.0, 42)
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
    swim = animkit.Clip(0.55, 12)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 5.4, 45), ("tail", 9.5, 100), ("caudal_fin", 12.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (7 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold(swim, 0.90, 0.95)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.19, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 10.0, 45), ("tail", 15.5, 100), ("caudal_fin", 18.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (-4, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (12, sign * 12, sign * 8))
    fold(dart, 0.50, 0.70)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and slap back,
    # then a pause with a twitch; gasping all the while. The root is lowered so that the flank rests on the ground, and
    # lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.2, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    lying = 5.25 * UNIT - (GROUND + 9.0 * UNIT)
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
