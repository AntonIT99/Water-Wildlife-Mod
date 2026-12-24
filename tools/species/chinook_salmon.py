"""Chinook salmon (Oncorhynchus tshawytscha), the largest of the Pacific salmon: model, two textures and animations.

    python tools/species/chinook_salmon.py            writes the four asset files
    python tools/species/chinook_salmon.py --layout   writes textures that show the layout instead

An adult of 85 cm total length at real size: 16 units to the block, so 13.6 units from the snout to the corners of the
tail fin. Everything below is given in hundredths of that length: `d` behind the tip of the male's snout, `y` above the
lowest point of the belly, `x` from the middle. Only the finished model is brought to size, by `place`. The proportions
are measured on silver fish from the sea and on spawning males, photographed from the side.

Both sexes share one model, and the game changes only the texture between them. The skin is that of the silver fish from
the sea. What a spawning male has instead is laid out beside it and left out of the other texture: the longer, slightly
hooked snout, which takes the place of the other one from the front of the eye; the lower jaw with its knob; and the
teeth. His texture leaves out the short snout and its jaw.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "chinook_salmon"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
UNIT = 0.136        # units in one hundredth of the length
GROUND = 0.60       # height of the belly in units: the lowest fin tips reach down to about 0
DENSITY = 4.6       # texels per hundredth: a texel is 1.8 mm of fish
EYE_DENSITY = 8.0
AXIS = 11.95        # height of the middle of the tail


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
    (20.0, 19.0, 4.2, 5.30),
    (26.0, 20.6, 2.4, 5.90),
    (31.0, 21.7, 1.15, 6.25),
    (37.5, 22.6, 0.25, 6.45),
    (44.5, 23.0, 0.00, 6.35),
    (51.5, 22.6, 0.25, 5.95),
    (58.5, 21.4, 1.25, 5.25),
    (68.5, 18.9, 4.10, 3.95),
    (79.5, 16.55, 7.50, 2.30),
    (84.0, 15.95, 8.00, 1.75),
    (88.0, 15.75, 8.15, 1.25),
    (92.5, 15.8, 8.10, 0.90),
])
JOINTS = (58.5, 79.5, 88.0)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back.
BODY_SHAPE = [(0.40, 0.030), (0.72, 0.115), (0.910, 0.265), (1.00, 0.50), (0.920, 0.725), (0.58, 0.925)]
TAIL_SHAPE = [(0.42, 0.040), (0.75, 0.150), (0.93, 0.310), (1.00, 0.50), (0.93, 0.70), (0.60, 0.90)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Point 3 is the edge of the skull over the eye;
# between points 3 and 4 lies the flat that carries the eye, between 4 and 5 the upper jaw bone.
HEAD = [
    # tip of the short snout
    [(2.6, 0.00, 12.9), (2.7, 0.95, 12.8), (2.9, 1.60, 12.45), (3.2, 1.95, 11.95), (3.4, 2.05, 11.5), (3.4, 2.00, 10.9), (3.1, 1.1, 10.85), (2.9, 0.0, 10.85)],
    [(5.4, 0.00, 14.4), (5.4, 1.40, 14.25), (5.5, 2.40, 13.75), (5.6, 2.95, 13.0), (5.7, 3.20, 11.8), (5.7, 3.15, 10.35), (5.7, 1.6, 10.3), (5.7, 0.0, 10.3)],
    # front and rear edge of the eye; the second is the corner of the mouth, whose last points are the lower jaw
    [(9.4, 0.00, 15.9), (9.4, 1.80, 15.75), (9.4, 3.10, 15.1), (9.45, 3.80, 14.0), (9.5, 4.20, 11.4), (9.5, 4.10, 9.45), (9.5, 2.1, 9.4), (9.5, 0.0, 9.4)],
    [(14.8, 0.00, 17.6), (14.8, 2.15, 17.4), (14.8, 3.75, 16.6), (14.8, 4.60, 15.0), (14.8, 5.10, 10.4), (14.8, 4.95, 8.0), (14.8, 3.75, 5.5), (14.8, 0.0, 4.15)],
    # edge of the preopercle, sweeping forward to the throat
    [(19.6, 0.00, 18.95), (19.6, 2.40, 18.7), (20.0, 4.30, 17.8), (20.4, 5.30, 15.8), (20.6, 5.85, 11.2), (20.2, 5.60, 7.3), (18.4, 4.1, 4.4), (17.2, 0.0, 3.6)],
    # rear edge of the gill cover
    [(25.0, 0.00, 20.4), (25.2, 2.60, 20.1), (25.8, 4.60, 18.9), (26.7, 5.80, 16.5), (27.4, 6.35, 11.4), (26.8, 6.05, 6.8), (24.2, 4.0, 3.1), (22.0, 0.0, 2.9)],
]
STEP = (0.0, 0.0, 0.0, 0.42, 0.58, 0.52, 0.30, 0.0)  # how far the gill cover stands out from the shoulder
CORNER_D, GILL_D = 14.8, 27.4


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the female's upper jaw, where the jaws meet."""
    return np.interp(d, [3.4, 5.7, 9.5, CORNER_D], [10.9, 10.35, 9.45, 8.0])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def points_of(rows):
    return np.array([(x, y, d) for d, x, y in rows], float)


def rings():
    head = [points_of(ring) for ring in HEAD]
    away = np.array(STEP)
    shoulder = head[-1] - np.stack([away, np.zeros(POINTS), np.where(away > 0, -0.10, 0)], axis=1)
    # the flesh of the tail stalk ends in a blunt, rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.8, 1.6, 2.7, 3.4, 3.7, 3.2, 2.1, 0.9)
    return [
        *head,
        shoulder,
        section([31.0, 31.0, 31.2, 31.7, 32.2, 31.7, 30.4, 29.4], BODY_SHAPE),
        section(37.5, BODY_SHAPE),
        section(44.5, BODY_SHAPE),
        section(51.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(68.5, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


SNOUT_RING, CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 4, 5, 11, 13, 14
EYE = dict(d=12.1, y=12.75, radius=1.24)
EYE_RIM = 1.22  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# --- What only a spawning male has ---

# The snout from the front of the eye: it bends down in a hook before the lower jaw. As the skin, without a palate.
KYPE = [
    [(0.15, 0.00, 12.9), (0.10, 0.65, 12.7), (0.05, 1.10, 12.2), (0.00, 1.25, 11.5), (0.10, 1.05, 10.6), (0.40, 0.60, 9.5)],
    [(2.30, 0.00, 13.9), (2.30, 1.00, 13.75), (2.35, 1.70, 13.3), (2.40, 2.05, 12.6), (2.45, 2.10, 11.8), (2.50, 1.90, 10.8)],
    [(5.50, 0.00, 14.8), (5.50, 1.45, 14.65), (5.60, 2.45, 14.1), (5.70, 3.00, 13.2), (5.80, 3.25, 11.8), (5.80, 3.10, 10.35)],
]
# The lower jaws: d, half width of the lip, height of the lip and of the lower edge. The male's ends in a knob.
JAW_MALE = [(0.95, 0.75, 9.95, 8.0), (2.2, 1.55, 10.05, 7.2), (5.6, 2.90, 10.25, 6.4), (9.6, 3.95, 9.4, 5.5), (CORNER_D + 0.7, 5.05, 7.80, 3.95)]
JAW_FEMALE = [(3.5, 1.85, 10.8, 9.3), (6.2, 3.05, 10.2, 7.3), (9.6, 4.10, 9.35, 5.55), (CORNER_D + 0.7, 5.05, 7.80, 3.95)]


# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (420, 2), "dorsal": (2, 160), "anal": (92, 160), "pectoral": (190, 160), "pelvic": (280, 160), "adipose": (340, 160),
          "jaw": (2, 222), "kype": (174, 200), "jaw_male": (100, 222), "eye": (380, 160), "teeth_up": (228, 222), "teeth_low": (228, 234),
          "mouth": (300, 222), "mouth_female": (310, 222), "mouth_male": (320, 222), "gills": (330, 222)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, back, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = float(back(d))
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END, ADIPOSE_START, ADIPOSE_END = 46.0, 57.6, 66.8, 78.8, 75.6, 78.4


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.8], np.linspace(DORSAL_START + 1.7, DORSAL_END, 11)])
    lengths = [2.8, 6.0, 8.6, 9.3, 9.1, 8.6, 8.0, 7.4, 6.8, 6.2, 5.7, 5.3, 4.9]
    angles = np.interp(np.arange(13), [0, 2, 12], [38, 41, 62])
    bases_anal = np.concatenate([[ANAL_START, ANAL_START + 0.7], np.linspace(ANAL_START + 1.5, ANAL_END, 14)])
    anal = lean(bases_anal, [2.4, 5.4, 8.0, 8.9, 8.7, 8.0, 7.3, 6.6, 6.0, 5.5, 5.0, 4.6, 4.2, 3.9, 3.6, 3.3], np.interp(np.arange(16), [0, 2, 15], [28, 31, 52]), bot, down=True)
    # The adipose fin: a fleshy lobe, narrow at its foot and rounded behind.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (76.6, 18.6)), (foot(76.3), (77.9, 19.4)), (foot(77.0), (79.4, 19.6)),
               (foot(77.6), (80.5, 19.1)), (foot(78.0), (80.8, 18.2)), (foot(ADIPOSE_END), (80.2, 17.3))]

    # Tail fin: broad and powerful, with a moderate fork.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.92, 1.0], [95.6, 95.9, 96.7, 97.9, 99.3, 100.0, 97.9])
    wide = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.92, 1.0], [0, 2.2, 4.6, 7.1, 9.5, 10.9, 11.1]) * np.sign(spread)
    caudal = [((88.2 + 0.9 * (1 - s), AXIS + 3.8 * t), (d, AXIS + h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [4.6, 6.4, 8.6, 10.7, 12.5, 13.2, 12.6])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -11, 3]))
        base = np.array([0.3 * t, 1.35 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [4.8, 6.6, 8.0, 9.0, 9.1, 8.1])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -8, 9]))
        pelvic.append(((0.0, 1.05 * t), (length * np.cos(angle), 1.05 * t + length * np.sin(angle))))
    sheet = dict(pad=0.35)
    return {
        "dorsal": Fin(lean(bases, lengths, angles, top), [0, 2, 6, 12], embed=0.9, **sheet),
        "anal": Fin(anal, [0, 2, 6, 15], embed=0.9, **sheet),
        "adipose": Fin(adipose, [0, 2, 5], embed=0.7, **sheet),
        "caudal": Fin(caudal, [0, 3, 7, 13, 17, 20], embed=1.6, **sheet),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], embed=1.1, **sheet),
        "pelvic": Fin(pelvic, [0, 3, 9], embed=1.0, **sheet),
    }


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.90, 5.2, 28.2])
PECTORAL_ALONG = unit([0.40, -0.18, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.5, 1.25, 52.5])
PELVIC_ALONG = unit([0.30, -0.28, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))
# The dorsal fin folds by shrinking towards the hind end of its base, so that it sinks into the back.
DORSAL_PIVOT = (0, float(top(DORSAL_END)) - 0.4, DORSAL_END)
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.4, ANAL_END)
JAW_PIVOT = (0, 7.6, CORNER_D + 0.2)


def unrolled(points):
    """The skin with its place on the texture. The slope of the mouth is taken out there, so that the line where the
    jaws meet runs along a row of texels."""
    loft = Loft(points, DENSITY, anchor=WIDEST)
    for flat in loft.flat[:CORNER_RING]:
        flat[:, 1] += loft.flat[CORNER_RING][LIP, 1] - flat[LIP, 1]
    return loft


def patch(name, count=4):
    x, y = LAYOUT[name]
    return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), d)
    model.bone("root", None, (0, 11.5, 50))
    body = model.bone("body", "root", (0, 11.5, 36))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", DORSAL_PIVOT)
    model.bone("anal_fin", "rear", ANAL_PIVOT)
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = unrolled(rings())
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def axis(i, points):
        """The middle of the body between these rings: one height for all would turn faces of the low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= LIP:     # palate and back of the mouth
            name = "mouth_female" if i < SNOUT_RING else "mouth"
            mesh.add(points, patch(name), outward=(0, -1, -0.3), island=name)
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(i, points), island="skin", attrs=attrs, mirrored=side < 0)

    # Front of the female's snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (1.5, -0.6 * (j >= LIP)) for j in corners], outward=(0, 0, -1),
                     island="skin", mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends. It shows
    # the skin that lies over it.
    for index, mesh, few in ((FIRST_REAR, rear, list(range(POINTS))), (FIRST_TAIL, tail, [0, 2, 4, 5, 7]), (FIRST_CAUDAL, caudal, [0, 2, 4, 5, 7])):
        ring, flat = loft.rings[index][few], loft.flat[index][few] + corner
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        depth = 0.6 + 0.45 * ring[:, 0].max()
        inner = (ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, depth)
        for k in range(len(few) - 1):
            for side in (1, -1):
                mesh.add([p * (side, 1, 1) for p in (inner[k], ring[k], ring[k + 1], inner[k + 1])],
                         [flat[k] - (depth * DENSITY, 0), flat[k], flat[k + 1], flat[k + 1] - (depth * DENSITY, 0)], inside=centre, island="skin", mirrored=True)

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL] + corner + (1, 0)
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] for j, _ in corners], outward=(0, 0, 1), island="skin", mirrored=True)
    distant = Mesh()
    for k, m in ((0, WIDEST), (WIDEST, POINTS - 1)):
        corners = [(k, 1), (m, 1), (m, -1), (k, -1)]
        distant.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] for j, _ in corners], outward=(0, 0, 1), island="skin", mirrored=True)
    stump = distant.faces

    add_jaw(jaw, JAW_FEMALE, "jaw", "mouth_female")
    jaw_far = add_jaw(jaw, JAW_MALE, "jaw_male", "mouth_male")
    kype_far = add_kype(body, loft.rings)
    far_eye = add_eyes(body, loft)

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

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("caudal", "adipose"), without=("jaw",), tolerance=0.013)
    for name, faces in (("body", kype_far), ("body", jaw_far), ("caudal_fin", stump)):
        model.far[name].faces += faces

    # Everything is in place: from hundredths of the length to units.
    faces = {id(face): face for face in [*model.faces(), *(face for mesh in model.far.values() for face in mesh.faces)]}
    for face in faces.values():
        face.points = [place(point) for point in face.points]
    for bone in model.bones.values():
        bone.pivot = place(bone.pivot)
    return model, parts


def add_jaw(mesh, rows, island, inner):
    """A lower jaw: a wedge of its own, so that the mouth can open. Returns the few faces that show the male's from afar."""
    points = []
    for d, w, lip, low in rows:
        ring = np.array([(0, lip - 0.35, d), (w, lip, d), (0.80 * w, low + 0.31 * (lip - low), d), (0, low, d)])
        ring[:, 2] -= np.interp(d, [rows[0][0], 9.0], [0.45, 0.0]) * (1 - ring[:, 0] / w)   # round when seen from above
        points.append(ring)
    loft = Loft(points, DENSITY, anchor=1)
    for flat in loft.flat:
        flat[:, 1] -= flat[1, 1]
    corner = np.array(LAYOUT[island]) + 1 - np.concatenate([flat[1:] for flat in loft.flat]).min(axis=0)
    for i, k, side, points, flat, attrs in loft.quads():
        centre = np.mean([np.mean(ring[:, 1]) for ring in loft.rings[i:i + 2]])
        if k == 0:
            mesh.add(points, patch(inner), outward=(0, 1, 0), island=inner)
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=(0, centre, np.mean([p[2] for p in points])), island=island, attrs=attrs, mirrored=side < 0)
    front = loft.rings[0]
    for side in (1, -1):
        mesh.add([front[j] * (side, 1, 1) for j in range(4)], [loft.flat[0][max(j, 1)] + corner + (1, 0) for j in range(4)], outward=(0, 0, -1), island=island, mirrored=True)
    if island != "jaw_male":
        return None
    # Teeth on the edge of the jaw, cut out of a strip that leans outwards a little.
    add_teeth(mesh, "teeth_low", [ring[1] for ring in loft.rings[:4]], 1)
    distant = Mesh()        # from afar: one side each from the lip to the lower edge
    for a, b in ((0, 2), (2, 4)):
        for side in (1, -1):
            distant.add([loft.rings[i][j] * (side, 1, 1) for i, j in ((a, 1), (b, 1), (b, 3), (a, 3))], [loft.flat[i][j] + corner for i, j in ((a, 1), (b, 1), (b, 3), (a, 3))],
                        outward=(side, -0.5, 0), island=island, mirrored=True)
    return distant.faces


def add_teeth(mesh, island, edge, way):
    """A strip of teeth along an edge given from the front backwards. `way` is 1 for teeth that stand up."""
    x, y = LAYOUT[island]
    along = 0.0
    for a, b in zip(edge, edge[1:]):
        length = float(np.linalg.norm(b - a)) * DENSITY
        for side in (1, -1):
            points = [a - (0.12, 0.25 * way, 0), b - (0.12, 0.25 * way, 0), b + (-0.02, TOOTH * way, -0.1), a + (-0.02, TOOTH * way, -0.1)]
            low, high = (y + TOOTH_ROWS, y) if way > 0 else (y, y + TOOTH_ROWS)
            mesh.add([p * (side, 1, 1) for p in points], [(x + along, low), (x + along + length, low), (x + along + length, high), (x + along, high)],
                     outward=(side, 0, 0), island=island, mirrored=side < 0, attrs=[(along / DENSITY, 0), ((along + length) / DENSITY, 0), ((along + length) / DENSITY, 1), (along / DENSITY, 1)])
        along += length


TOOTH, TOOTH_ROWS = 1.15, 7     # how far the teeth stand out of the lip, and the rows of texels they have


def add_kype(mesh, skin):
    """The male's snout in place of the female's. Returns the few faces that show it from afar."""
    lines = [*(points_of(rows) for rows in KYPE), skin[SNOUT_RING][:LIP + 1]]
    loft = Loft(lines, DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["kype"]) + 1 - loft.bounds()[0]
    faces = []
    for i, k, side, points, flat, attrs in loft.quads():
        inside = (0, np.mean([np.mean(ring[:, 1]) for ring in lines[i:i + 2]]), np.mean([p[2] for p in points]) + (0.6 if i == 0 else 0))
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="kype", attrs=attrs, mirrored=side < 0)
    for a, b in zip(lines, lines[1:]):      # the palate
        mesh.add([a[LIP] * (-1, 1, 1), b[LIP] * (-1, 1, 1), b[LIP], a[LIP]], patch("mouth_male"), outward=(0, -1, 0.1), island="mouth_male")
    front = lines[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5]):
            mesh.add([front[j] * (side, 1, 1) for j in corners], [loft.flat[0][j] + corner + (1, 0) for j in corners], outward=(0, 0, -1), island="kype", mirrored=True)
    mesh.add([front[0], front[LIP], front[LIP] * (-1, 1, 1)], [loft.flat[0][j] + corner + (1, 0) for j in (0, LIP, LIP)], outward=(0, 0, -1), island="kype", mirrored=True)
    add_teeth(mesh, "teeth_up", [line[LIP] for line in lines[:4]], -1)

    far = Mesh()
    for a, b in ((0, 2), (2, 3)):
        for k, m in ((0, 3), (3, 5)):
            for side in (1, -1):
                far.add([lines[i][j] * (side, 1, 1) for i, j in ((a, k), (b, k), (b, m), (a, m))], [loft.flat[i][j] + corner for i, j in ((a, k), (b, k), (b, m), (a, m))],
                        outward=(side, 0.5, 0), island="kype", mirrored=True)
    return far.faces


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome on the flat of the cheek, looking where that face looks. Returns a flat square that
    stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING - 1, 3), (CORNER_RING, 3), (CORNER_RING, 4), (CORNER_RING - 1, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], EYE["d"]])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height, angles=np.arange(8) * 45 + 22.5):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(angles):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    outer, inner = circle(EYE_RIM, -0.12), circle(0.70, 0.46)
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
    # from the sea: blue-green back, silver flanks, white belly
    "female": ([0.00, 0.08, 0.17, 0.26, 0.35, 0.46, 0.60, 0.76, 0.90, 1.00],
               [(40, 64, 72), (50, 79, 86), (84, 114, 124), (142, 166, 180), (198, 212, 224), (228, 236, 245), (240, 246, 252), (248, 251, 254), (250, 252, 253), (246, 248, 248)]),
    # spawning: dark olive brown above, maroon red on the flanks
    "male": ([0.00, 0.08, 0.17, 0.27, 0.38, 0.50, 0.64, 0.78, 0.90, 1.00],
             [(54, 44, 32), (64, 48, 34), (92, 58, 42), (128, 64, 50), (164, 70, 60), (182, 76, 66), (178, 78, 68), (156, 78, 68), (134, 82, 72), (120, 86, 76)])}
HEAD_TONES = ([0.00, 0.12, 0.26, 0.40, 0.56, 0.72, 0.86, 1.00], {
    "female": [(40, 62, 66), (50, 76, 80), (92, 118, 122), (150, 170, 174), (196, 210, 216), (222, 232, 238), (238, 244, 247), (240, 244, 245)],
    "male": [(50, 46, 28), (62, 56, 34), (104, 92, 52), (146, 122, 68), (164, 130, 78), (156, 124, 82), (150, 132, 98), (150, 138, 112)]})
PREOPERCLE_EDGE = [(19.6, 17.4), (20.5, 15.0), (20.8, 11.8), (20.4, 8.4), (19.2, 6.0), (17.4, 4.9)]     # downwards
FORM = ([0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 0.82, 0.92, 1.0], [0.94, 0.97, 1.0, 1.0, 1.0, 0.98, 0.95, 0.96, 0.98])
SPOT = {"female": (22, 30, 34), "male": (26, 18, 16)}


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
            wide = 0.80 + 0.45 * cell_random(a, b, seed + 3)
            found |= (np.hypot((xs - px) / wide, (ys - py) * wide) < size) & (cell_random(a, b, seed + 4) < chance)
    return found


def paint_trunk(form, d, y, t, xs, ys):
    """The scaled part of the body."""
    wander = noise(d / 3.4, t * 7, 21) - 0.5
    colour = ramp(t + 0.05 * wander, *TRUNK[form])
    if form == "male":
        # brighter towards the tail, olive bronze on the shoulders
        colour = mix(colour, (204, 82, 66), 0.42 * step(56.0, 82.0, d) * step(0.24, 0.42, t))
        colour = mix(colour, (142, 100, 60), 0.50 * step(42.0, 28.0, d) * step(0.10, 0.25, t))
        blotch = noise(d / 2.6, y / 5.5, 33) * 0.7 + noise(d / 1.2, y / 2.6, 34) * 0.3
        colour = mix(colour, (112, 50, 44), 0.38 * step(0.52, 0.76, blotch) * step(0.22, 0.38, t) * step(0.96, 0.84, t))
    else:
        # a breath of purple where the back passes into the silver
        colour = mix(colour, (176, 160, 206), 0.32 * step(0.14, 0.24, t) * step(0.42, 0.30, t) * step(0.30, 0.65, noise(d / 5.0, t * 5, 35)))
    # Scales are only a few texels long here: rows of slightly lighter and darker ones, no more.
    row = ys // 2
    inside = step(0.97, 0.84, t) * step(0.05, 0.20, t)
    shimmer = 0.6 * (cell_random((xs + 2 * (row % 2)) // 3, row, 23) - 0.5) + 0.45 * ((row % 2) - 0.5) - 0.40 * ((xs + 2 * (row % 2)) % 3 == 2)
    colour = colour * (1 + 0.085 * shimmer * inside + 0.05 * (noise(d / 2.6, t * 9, 1) - 0.5))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    # The many small black spots on the back, fewer towards the middle of the flank.
    chance = np.interp(t, [0.0, 0.14, 0.24, 0.34, 0.44], [0.62, 0.80, 0.66, 0.30, 0.0]) * step(0.005, 0.03, t) + 0.10 * step(70.0, 86.0, d) * (t < 0.40)
    return mix(colour, SPOT[form], 0.80 * spots(xs, ys, 6, chance, 1.45, 51))


def paint_head(form, x, y, d, t, xs, ys):
    """Smooth and without scales: a dark crown, metallic cheeks and a pale throat."""
    cloud = noise(d / 2.3, y / 2.0, 2) * 0.65 + noise(d / 1.0, y / 0.9, 3) * 0.35
    head = ramp(t + 0.06 * (cloud - 0.5), HEAD_TONES[0], HEAD_TONES[1][form])
    male = form == "male"
    # clouds on cheek and gill cover: brassy green on silver, or gold on olive
    side = step(0.18, 0.30, t) * step(0.82, 0.70, t)
    head = mix(head, (196, 156, 78) if male else (196, 206, 176), 0.42 * step(0.52, 0.72, cloud) * side * step(12.0, 17.0, d))
    head = mix(head, (84, 66, 42) if male else (134, 156, 164), 0.40 * step(0.46, 0.28, cloud) * side)
    # the snout is darker
    head = mix(head, (46, 42, 28) if male else (54, 74, 78), 0.66 * step(8.5, 3.0, d) * step(0.70, 0.45, t))

    # Relief: the edge of the preopercle with its crease, light on the plate behind it, and the seam under the gill cover.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    limit = np.interp(y, [p[1] for p in PREOPERCLE_EDGE[::-1]], [p[0] for p in PREOPERCLE_EDGE[::-1]])
    flank = (y < 17.5) & (y > 4.4)
    dark = (62, 50, 32) if male else (108, 128, 136)
    head *= (1 - 0.16 * flank * (d < limit) * step(1.6, 0.1, edge))[..., None]
    head = mix(head, (204, 178, 112) if male else (246, 250, 252), 0.34 * flank * (d >= limit) * (edge > 0.18) * (edge < 0.55))
    head = mix(head, dark, 0.55 * flank * (edge < 0.18))
    seam, _ = paintkit.polyline_distance(d, y, [(20.9, 8.2), (23.0, 7.0), (26.6, 6.7)])
    head = mix(head, dark, 0.50 * (seam < 0.14))
    # muscle of the cheek
    head *= (1 + 0.08 * np.clip(1 - np.hypot((d - 17.2) / 3.2, (y - 11.0) / 3.4), 0, 1))[..., None]

    # The pale throat runs on from the lower jaw under the cheek.
    border = np.interp(d, [9.0, 14.8, 16.2, 18.4, 21.5, 25.0], [9.0, 8.4, 7.2, 5.8, 4.5, 3.0]) + 0.7 * (cloud - 0.5)
    head = mix(head, (168, 160, 138) if male else (246, 249, 250), 0.85 * step(border + 0.6, border - 0.6, y) * step(25.5, 19.5, d) * (d > 9.5))

    # Small spots on the crown.
    chance = np.interp(t, [0.0, 0.18, 0.30, 0.40], [0.55, 0.50, 0.25, 0.0]) * step(9.0, 13.0, d)
    head = mix(head, SPOT[form], 0.70 * spots(xs, ys, 7, chance, 1.25, 61))

    # The upper jaw bone: a plate from the snout to behind the eye, dark above and below.
    cleft = np.interp(d, [0.1, 0.40, 2.5, 5.8, 9.5, CORNER_D], [10.6, 9.5, 10.8, 10.35, 9.45, 8.0]) if male else mouth(d)
    upper = np.interp(d, [2.0, 4.0, 8.0, 13.0, 15.4, 16.6], [0.7, 0.85, 1.2, 1.55, 1.2, 0.0])
    plate = (y > cleft - 0.35) & (y < cleft + upper) & (d < 16.5)
    fold = ~plate & (y > cleft - 0.7) & (y < cleft + upper + 0.28) & (d < 16.9) & (d > 2.6)
    head = mix(head, (150, 132, 90) if male else (200, 212, 216), 0.70 * plate * step(2.4, 5.0, d))
    head = mix(head, (54, 46, 32) if male else (84, 104, 112), 0.60 * fold)
    # the black gums show along the mouth
    head = mix(head, (28, 26, 28), 0.85 * (d < 15.6) * (d > 2.6) * (np.abs(y - cleft - 0.02) < 0.13))
    # two nostrils in front of the eye
    head = mix(head, (20, 24, 26), 0.85 * (np.abs(d - 7.9) < 0.34) * (np.abs(y - 13.35) < 0.24))
    # the socket: a soft shadow round the eye
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    return head * (1 - 0.26 * step(1.75, 1.10, socket))[..., None]


def nape(x):
    """How far back the smooth skin of the head reaches between the gill covers: a point on the middle of the nape."""
    return 21.4 + 0.97 * x


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = paint_trunk(form, d, y, t, xs, ys)
    # shadow behind the gill cover, and a dark line where the fins stand on the body
    colour *= (1 - 0.32 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.6))[..., None]
    colour *= (1 - 0.12 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END))[..., None]
    # the lateral line, nearly straight along the middle of the flank
    line = np.interp(d, [27.4, 34.0, 50.0, 70.0, 88.0], [15.2, 14.3, 13.3, 12.4, AXIS])
    colour *= (1 - 0.13 * (np.abs(y - line) < 0.11) * (xs % 4 < 3) * (d > 27.4) * (d < 87.5))[..., None]
    # the flesh of the stalk runs out over the base of the fin
    colour = mix(colour, CAUDAL_BASE[form], 0.70 * step(84.0, 91.0, d) * step(0.10, 0.25, t))
    colour *= (1 - 0.10 * (ring > FIRST_CAUDAL))[..., None]       # where it ends, the flesh turns towards the light
    head = paint_head(form, x, y, d, t, xs, ys)
    head = mix(head, (176, 150, 100) if form == "male" else (240, 246, 250), 0.45 * (ring > GILL_RING - 0.07) * (k > 1.9) * (k < 6.4))   # the pale hem of the gill cover
    head *= (1 - 0.18 * step(GILL_RING - 0.30, GILL_RING - 0.08, ring) * (ring < GILL_RING - 0.07) * (k > 1.9) * (k < 6.4))[..., None]
    on_head = (ring <= GILL_RING) & ((d + 0.5 * (noise(y * 1.5, x * 2, 9) - 0.5) < nape(x)) | (k > 2))
    return np.where(on_head[..., None], head, colour)


def paint_kype(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(k, range(6), [0.0, 0.10, 0.20, 0.30, 0.50, 0.62])   # as on the ring where the snout joins the skin
    head = paint_head(form, x, y, d, girth, xs, ys)
    return head * (1 - 0.20 * step(2.0, 0.6, d))[..., None]                # its blunt front gets more light than its sides


def paint_jaw(form, mask, attrs):
    """The lower jaw, with the black gums along its lip."""
    d, k = attrs[..., 2], attrs[..., 3]
    if form == "male":
        colour = ramp(k, [1.0, 1.35, 2.0, 3.0], [(120, 104, 72), (150, 132, 94), (170, 156, 122), (160, 148, 122)])
        colour = mix(colour, (84, 74, 52), 0.50 * step(5.0, 1.0, d) * step(2.4, 1.2, k))
        colour = mix(colour, (168, 160, 138), 0.8 * step(10.0, 14.4, d) * step(1.2, 1.8, k))
    else:
        colour = ramp(k, [1.0, 1.35, 2.0, 3.0], [(150, 168, 174), (206, 218, 224), (238, 244, 247), (244, 247, 248)])
        colour = mix(colour, (96, 114, 120), 0.50 * step(8.0, 3.6, d) * step(2.6, 1.2, k))
        colour = mix(colour, (246, 249, 250), 0.8 * step(10.0, 14.4, d) * step(1.2, 1.8, k))        # it runs on into the pale throat
    colour = colour * (1 - 0.34 * step(rows_front(form) + 0.9, rows_front(form) + 0.2, d))[..., None]
    return mix(colour, (28, 26, 28), 0.85 * (k < (1.17 if form == "male" else 1.09)))


def rows_front(form):
    return (JAW_MALE if form == "male" else JAW_FEMALE)[0][0]


def paint_eye(form, attrs):
    """A black pupil in a narrow bright ring; the iris is pale gold, dark above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, -0.2, 0.4, 0.9], [(240, 230, 190), (234, 214, 156), (206, 178, 116), (120, 108, 78)])
    colour = np.where(((radius > 0.50) & (radius < 0.63))[..., None], (252, 240, 200), colour)
    colour = np.where((radius <= 0.50)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.93)[..., None], (44, 40, 28) if form == "male" else (58, 74, 80), colour)
    colour = np.where((np.maximum(np.abs(a + 0.30), np.abs(b - 0.32)) < 0.14)[..., None], (250, 250, 246), colour)
    return colour, radius <= 1.12


def paint_teeth(mask, attrs, cells, front):
    """Pointed teeth in a row, those at the tip of the jaw much larger."""
    along, out = attrs[..., 0], attrs[..., 1]
    place = along / cells
    size = np.interp(along, [0.0, front, front + 0.6, 6.0], [1.0, 0.8, 0.30, 0.0]) * (0.80 + 0.20 * cell_random(np.floor(place), 0, 71))
    shape = np.abs(place % 1 - 0.5) < 0.44 * (1.12 - out / np.maximum(size, 1e-6))
    colour = ramp(out, [0.0, 0.4, 1.0], [(214, 204, 176), (246, 242, 224), (255, 254, 246)])
    return colour, mask & shape & (out < size)


CAUDAL_BASE = {"male": (186, 78, 62), "female": (196, 210, 216)}
THIN = 0.115    # half the width of a ray one texel thick


def rays_of(m, colour, ray, strength, branch=0.55):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    lines = m.ray < THIN
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= 2)
    return mix(colour, ray, strength * (lines + 0.5 * twig * ~lines))


def cut(m, dip=0.035):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)))


def spotted(form, colour, m, cell, chance, radius, seed):
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    return mix(colour, SPOT[form], 0.82 * spots(xs, ys, cell, chance * (m.along < 0.95), radius, seed))


def paint_dorsal(form, m):
    if form == "male":
        colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(120, 62, 50), (146, 78, 62), (162, 100, 80), (150, 104, 84)])
        colour = rays_of(m, colour, (92, 48, 40), 0.42)
    else:
        colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(102, 130, 136), (124, 148, 154), (142, 162, 168), (110, 130, 138)])
        colour = rays_of(m, colour, (66, 90, 98), 0.42)
    colour = spotted(form, colour, m, 7, 0.66, 1.45, 71)
    return colour * (1 + 0.08 * (noise(m.position * 22, m.along * 5, 7) - 0.5) - 0.12 * step(0.12, 0.0, m.along))[..., None], cut(m)


def paint_adipose(form, m):
    tones = [(112, 60, 46), (128, 72, 56), (134, 84, 66)] if form == "male" else [(80, 112, 118), (96, 128, 134), (106, 138, 144)]
    return spotted(form, ramp(m.along, [0.0, 0.5, 1.0], tones), m, 7, 0.8, 1.45, 81), m.inside & (m.along <= 1.0)


def paint_anal(form, m):
    if form == "male":
        colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(178, 74, 62), (150, 66, 58), (116, 58, 54), (92, 52, 50)])
        ray = (78, 38, 38)
    else:
        colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(236, 242, 246), (212, 222, 228), (176, 190, 198), (128, 144, 154)])
        ray = (120, 138, 148)
    colour = mix(colour, (190, 148, 128) if form == "male" else (246, 249, 250), 0.50 * step(0.14, 0.05, m.position) * step(0.15, 0.4, m.along))      # its pale front edge
    return rays_of(m, colour, ray, 0.45) * (1 + 0.08 * (noise(m.position * 22, m.along * 5, 11) - 0.5))[..., None], cut(m)


def paint_caudal(form, m):
    """Silver runs out along the rays; black spots lie on both lobes."""
    reach = m.along + 0.14 * (cell_random(m.cell, 0, 13) - 0.5)
    if form == "male":
        colour = ramp(reach, [0.0, 0.25, 0.55, 0.85, 1.05], [CAUDAL_BASE[form], (170, 80, 62), (146, 92, 66), (124, 90, 64), (92, 72, 56)])
        ray = (94, 58, 46)
    else:
        colour = ramp(reach, [0.0, 0.25, 0.50, 0.80, 1.05], [CAUDAL_BASE[form], (180, 196, 204), (146, 166, 174), (118, 140, 148), (78, 98, 108)])
        ray = (84, 106, 116)
    colour = rays_of(m, colour, ray, 0.42, branch=0.42)
    colour = spotted(form, colour, m, 7, 0.74 * step(0.10, 0.22, m.along), 1.5, 91)
    return colour * (1 + 0.08 * (noise(m.position * 30, m.along * 6, 12) - 0.5))[..., None], cut(m, 0.015)


def paint_pectoral(form, m):
    """Dusky over a pale root; the hind rays are paler."""
    if form == "male":
        colour = ramp(m.along, [0.0, 0.12, 0.35, 0.8, 1.0], [(150, 112, 78), (122, 88, 64), (92, 66, 54), (72, 54, 48), (58, 46, 44)])
        colour = mix(colour, (164, 130, 88), 0.40 * step(0.45, 1.0, m.position) * step(0.05, 0.2, m.along))
        return rays_of(m, colour, (46, 36, 34), 0.35, branch=2), cut(m)
    colour = ramp(m.along, [0.0, 0.12, 0.35, 0.8, 1.0], [(196, 208, 214), (150, 168, 176), (104, 126, 136), (80, 100, 110), (62, 80, 90)])
    colour = mix(colour, (208, 218, 222), 0.48 * step(0.45, 1.0, m.position) * step(0.05, 0.2, m.along))
    return rays_of(m, colour, (56, 74, 84), 0.32, branch=2), cut(m)


def paint_pelvic(form, m):
    tones = [(160, 78, 64), (128, 66, 58), (98, 58, 52), (76, 50, 48)] if form == "male" else [(172, 182, 188), (144, 158, 166), (118, 134, 143), (96, 113, 123)]
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], tones)
    return rays_of(m, colour, (64, 40, 38) if form == "male" else (96, 114, 124), 0.40), cut(m)


FIN_PAINTERS = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
ONLY = {"male": ("kype", "jaw_male", "teeth_up", "teeth_low", "mouth_male"), "female": ("jaw", "mouth_female")}
PLAIN = {"male": {"mouth": (62, 52, 54), "mouth_male": (74, 62, 62), "gills": (62, 32, 30)}, "female": {"mouth": (62, 56, 62), "mouth_female": (76, 70, 76), "gills": (96, 74, 78)}}


def paint(form, model, parts):
    faces = model.faces()
    other = ONLY["male" if form == "female" else "female"]
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ring = None
    for name, painter in (("skin", paint_skin), ("kype", paint_kype), ("jaw", paint_jaw), ("jaw_male", paint_jaw)):
        if name in other:
            continue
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
    on_strip = (ys < LAYOUT["dorsal"][1] - 2) & (xs < LAYOUT["caudal"][0] - 1)
    alpha &= ~(~skin & (xs > np.nonzero(skin)[1].max() - 24) & on_strip)
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.50 + 0.45 * cell_random(ys // 2, 0, 31)) & (k > 1) & (k < POINTS - 2))
    if form == "male":      # the short snout is not his
        alpha &= ~((xs < LAYOUT["skin"][0] + (HEAD[SNOUT_RING][0][0] - HEAD[0][0][0]) * DENSITY + 1) & on_strip & (~skin | (ring < SNOUT_RING - 0.02)))

    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, disc = paint_eye(form, attrs)
    colour[mask], alpha[mask] = eye[mask], disc[mask]
    if form == "male":
        for name, cells, front in (("teeth_up", 1.10, 2.8), ("teeth_low", 1.10, 1.9)):
            mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
            ivory, there = paint_teeth(mask, attrs, cells, front)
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
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one length a second: nearly two even beats a second with the rear third, while the front stays calm.
    swim = animkit.Clip(0.56, 12)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 5.2, 45), ("tail", 9.5, 100), ("caudal_fin", 12.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (7 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold(swim, 0.92, 0.95)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.2, 8)
    animkit.yaw_wave(dart, [("body", -3.4, 0), ("rear", 10.0, 45), ("tail", 15.5, 100), ("caudal_fin", 18.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (-4, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 12, sign * 8))
    fold(dart, 0.58, 0.70)
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the ground and slap back,
    # then a pause with a twitch; gasping all the while. The root is lowered so that the flank rests on the ground, and
    # lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.1, 26)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    lying = 6.3 * UNIT - (GROUND + 11.5 * UNIT)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, lying + 0.55 * max(0.0, -curl(phase)) + 0.10 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -19), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 12 + 6 * max(0.0, curl(phase)), 0))
    flop.hold("pectoral_left", "rotation", (-4, -24, 6)).hold("pelvic_left", "rotation", (14, -16, -12))     # pressed between body and ground
    fold(flop, 0.75, 0.85)
    clips["flop"] = flop

    # Snapping at prey, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (26, 0, 0))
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.floor(every.min(axis=0)), np.ceil(every.max(axis=0)))
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.15)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for sex, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(sex, fish, fin_parts)))
    check_layout(fish)
