"""Sockeye salmon (Oncorhynchus nerka) in spawning dress, as it comes up the rivers: model, two textures and animations.

    python tools/species/sockeye_salmon.py            writes the four asset files
    python tools/species/sockeye_salmon.py --layout   writes textures that show the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the snout to the corners of the
tail fin. Everything below is given in hundredths of that length: `d` behind the tip of the male's snout, `y` above the
lowest point of the belly, `x` from the middle. Only the finished model is brought to size, by `place`. The proportions
are measured on a pair photographed side by side exactly from the side, and on fish seen under water.

Female and male share one model, and the game changes only the texture between them. The skin is the female's. What the
male has instead is laid out beside it and left out of her texture: the keeled hump, a shell that begins at the skin's
own corners; the long hooked snout, which takes the place of hers from the front of the eye; the lower jaw with its
knob; the teeth; and a dorsal fin that stands higher, on the hump. His texture leaves out her snout, jaw and dorsal fin.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "sockeye_salmon"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
UNIT = 0.096        # units in one hundredth of the length
GROUND = 0.42       # height of the belly in units: the lowest fin tips reach down to about 0
DENSITY = 5.0       # texels per hundredth: a texel is 1.2 mm of fish
EYE_DENSITY = 8.0
AXIS = 10.4         # height of the middle of the tail


def place(point):
    """From hundredths of the length to the units of the model."""
    x, y, d = point
    return x * UNIT, GROUND + y * UNIT, (d - 50) * UNIT


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the female's trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (20.0, 16.8, 3.0, 4.50),
    (26.0, 17.7, 1.6, 4.95),
    (31.0, 18.4, 0.75, 5.20),
    (37.5, 18.9, 0.15, 5.30),
    (44.5, 19.0, 0.00, 5.20),
    (51.5, 18.5, 0.40, 4.85),
    (58.0, 17.6, 1.30, 4.25),
    (67.5, 15.9, 3.50, 3.15),
    (78.0, 14.4, 6.30, 1.95),
    (83.0, 14.1, 6.70, 1.50),
    (87.5, 14.4, 6.45, 1.05),
    (92.0, 14.4, 6.45, 0.80),
])
JOINTS = (58.0, 78.0, 87.5)       # body | rear | tail | caudal fin
# Cross-sections: for the six points between the middle of the back and the middle of the belly, the share of
# the half width and of the depth below the back.
BODY_SHAPE = [(0.38, 0.030), (0.70, 0.120), (0.900, 0.275), (1.00, 0.52), (0.915, 0.740), (0.57, 0.930)]
TAIL_SHAPE = [(0.42, 0.040), (0.75, 0.150), (0.93, 0.310), (1.00, 0.50), (0.93, 0.70), (0.60, 0.90)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Point 3 is the edge of the skull over the eye;
# between points 3 and 4 lies the flat that carries the eye, between 4 and 5 the upper jaw bone.
HEAD = [
    # tip of the female's snout
    [(3.0, 0.00, 11.6), (3.1, 0.90, 11.5), (3.3, 1.55, 11.15), (3.6, 1.90, 10.7), (3.8, 2.00, 10.3), (3.8, 1.95, 9.75), (3.5, 1.1, 9.7), (3.3, 0.0, 9.7)],
    [(5.3, 0.00, 13.3), (5.3, 1.30, 13.2), (5.5, 2.25, 12.7), (5.7, 2.75, 11.9), (5.9, 2.95, 10.6), (5.9, 2.90, 9.2), (5.9, 1.5, 9.15), (5.9, 0.0, 9.15)],
    # front and rear edge of the eye; the second is the corner of the mouth, whose last points are the lower jaw
    [(9.0, 0.00, 14.7), (9.0, 1.65, 14.55), (9.0, 2.85, 13.9), (9.05, 3.45, 12.9), (9.1, 3.80, 10.2), (9.1, 3.70, 8.35), (9.1, 1.9, 8.3), (9.1, 0.0, 8.3)],
    [(14.3, 0.00, 16.0), (14.3, 1.95, 15.85), (14.3, 3.35, 15.1), (14.3, 4.05, 13.7), (14.3, 4.50, 9.0), (14.3, 4.35, 6.9), (14.3, 3.3, 5.0), (14.3, 0.0, 3.9)],
    # edge of the preopercle, sweeping forward to the throat
    [(19.0, 0.00, 16.85), (19.0, 2.15, 16.65), (19.4, 3.85, 15.85), (19.8, 4.70, 14.1), (20.0, 5.10, 9.8), (19.6, 4.90, 6.2), (17.8, 3.6, 3.7), (16.6, 0.0, 3.2)],
    # rear edge of the gill cover
    [(24.6, 0.00, 17.55), (24.8, 2.25, 17.3), (25.3, 4.00, 16.3), (26.2, 5.05, 14.3), (26.9, 5.42, 9.8), (26.3, 5.20, 5.8), (23.6, 3.5, 2.5), (21.4, 0.0, 2.3)],
]
STEP = (0.0, 0.0, 0.0, 0.42, 0.58, 0.52, 0.30, 0.0)  # how far the gill cover stands out from the shoulder
CORNER_D, GILL_D = 14.3, 26.9


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the female's upper jaw, where the jaws meet."""
    return np.interp(d, [3.8, 5.9, 9.1, CORNER_D], [9.75, 9.2, 8.35, 6.9])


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
        section([31.0, 31.0, 31.2, 31.6, 32.0, 31.6, 30.4, 29.4], BODY_SHAPE),
        section(37.5, BODY_SHAPE),
        section(44.5, BODY_SHAPE),
        section(51.5, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(67.5, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


SNOUT_RING, CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 3, 4, 5, 11, 13, 14
EYE = dict(d=11.7, y=11.75, radius=1.42)
EYE_RIM = 1.22  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# --- What only the male has ---

# The hump: a keel that rises right behind the skull, is highest halfway to the dorsal fin, carries that fin and runs out
# over the hind body. Per arc: ring of the skin, and the ridge (d, y). Two arcs share the ridge above the step behind the gill cover.
HUMP = [(PREOPERCLE, None), (GILL_RING, (24.4, 20.4)), (GILL_RING + 1, (24.4, 20.4)), (7, (30.2, 23.9)), (8, (37.0, 25.7)), (9, (44.3, 25.1)), (10, (51.4, 22.7)), (FIRST_REAR, (58.0, 19.8)),
        (12, None)]
FOOT = 3           # it stands on this point of each ring
# Where the points of an arc lie: the share of the foot's half width, and of the way from the foot up to the ridge.
HUMP_ARC = [(0.37, 0.930), (0.81, 0.570)]
HUMP_REAR = 7      # the arc at which the hind body takes over
RIDGE = Profile(("y",), [(d, y) for d, y in dict.fromkeys(ridge for _, ridge in HUMP if ridge)])

# The snout from the front of the eye: it arches over the gap between the jaws and ends in a hook. As the skin, without a palate.
KYPE = [
    [(0.15, 0.00, 11.9), (0.10, 0.55, 11.7), (0.05, 0.95, 11.2), (0.00, 1.10, 10.5), (0.10, 0.95, 9.6), (0.40, 0.55, 8.6)],
    [(2.10, 0.00, 13.1), (2.10, 0.85, 12.95), (2.15, 1.50, 12.5), (2.20, 1.80, 11.8), (2.25, 1.85, 10.9), (2.30, 1.65, 9.85)],
    [(5.20, 0.00, 13.95), (5.20, 1.25, 13.8), (5.30, 2.20, 13.25), (5.40, 2.65, 12.4), (5.50, 2.85, 10.8), (5.50, 2.75, 9.3)],
]
# His lower jaw: d, half width of the lip, height of the lip and of the lower edge. Its tip is a knob that rises into the arch.
JAW_MALE = [(0.75, 0.62, 8.85, 7.0), (1.9, 1.35, 7.75, 5.95), (5.3, 2.50, 7.55, 5.2), (9.2, 3.50, 7.75, 4.65), (CORNER_D + 0.3, 4.45, 6.75, 3.80)]
JAW_FEMALE = [(3.9, 1.80, 9.65, 8.2), (6.2, 2.85, 9.05, 6.8), (9.2, 3.65, 8.25, 5.45), (CORNER_D + 0.3, 4.45, 6.75, 3.80)]


def hump_arcs(skin):
    """Lines over the back from the ridge down to the foot. The first and the last lie in the skin itself."""
    arcs = []
    for ring, ridge in HUMP:
        if ridge is None:
            arcs.append(skin[ring][:FOOT + 1].copy())
            continue
        foot, crest = skin[GILL_RING if ring == GILL_RING + 1 else ring][FOOT], np.array([0.0, ridge[1], ridge[0]])
        line = [foot + (crest - foot) * (0, way, way) for _, way in HUMP_ARC]
        for point, (wide, _) in zip(line, HUMP_ARC):
            point[0] *= wide
        arcs.append(np.array([crest, *line, skin[ring][FOOT]]))
    return arcs


def male_top(d):
    """Height of the male's back, hump included."""
    return np.maximum(top(d), np.interp(d, [19.0, *RIDGE.at, 67.5], [16.85, *RIDGE.columns["y"], 15.9]))


# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "hump": (2, 126), "caudal": (250, 127), "dorsal": (424, 126), "dorsal_male": (330, 126), "anal": (330, 197), "pectoral": (424, 182), "pelvic": (424, 219),
          "adipose": (2, 206), "jaw": (448, 2), "jaw_male": (40, 206), "kype": (450, 34), "eye": (450, 86), "teeth_up": (120, 206), "teeth_low": (120, 218),
          "mouth": (180, 206), "mouth_female": (190, 206), "mouth_male": (200, 206), "gills": (210, 206), "hump_step": (220, 206)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def lean(bases, lengths, angles, back, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = float(back(d))
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


DORSAL_START, DORSAL_END, ANAL_START, ANAL_END, ADIPOSE_START, ADIPOSE_END = 45.0, 56.5, 65.5, 77.4, 73.6, 76.2


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.8], np.linspace(DORSAL_START + 1.7, DORSAL_END, 11)])
    lengths = [3.0, 6.2, 8.8, 9.4, 9.2, 8.7, 8.1, 7.5, 6.9, 6.4, 5.9, 5.5, 5.1]
    angles = np.interp(np.arange(13), [0, 2, 12], [36, 38, 60])
    bases_anal = np.concatenate([[ANAL_START, ANAL_START + 0.7], np.linspace(ANAL_START + 1.5, ANAL_END, 13)])
    anal = lean(bases_anal, [2.6, 5.4, 7.6, 8.2, 8.0, 7.4, 6.8, 6.2, 5.7, 5.2, 4.8, 4.4, 4.1, 3.8, 3.5], np.interp(np.arange(15), [0, 2, 14], [30, 33, 56]), bot, down=True)
    # The adipose fin: a fleshy lobe, narrow at its foot and rounded behind.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (74.6, 16.6)), (foot(74.2), (75.9, 17.5)), (foot(74.8), (77.4, 17.8)),
               (foot(75.4), (78.6, 17.3)), (foot(75.8), (78.9, 16.4)), (foot(ADIPOSE_END), (78.0, 15.5))]

    # Tail fin: broad, with a shallow fork.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.92, 1.0], [96.6, 96.8, 97.3, 98.2, 99.4, 100.0, 97.6])
    wide = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.92, 1.0], [0, 2.1, 4.4, 6.9, 9.3, 10.7, 10.9]) * np.sign(spread)
    caudal = [((87.7 + 0.9 * (1 - s), AXIS + 3.9 * t), (d, AXIS + h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [4.8, 6.6, 8.7, 10.6, 12.2, 12.8, 12.0])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-32, -12, 3]))
        base = np.array([0.3 * t, 1.25 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [4.8, 6.4, 7.8, 8.7, 8.8, 7.8])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -8, 9]))
        pelvic.append(((0.0, 1.0 * t), (length * np.cos(angle), 1.0 * t + length * np.sin(angle))))
    sheet = dict(pad=0.35)
    return {
        "dorsal": Fin(lean(bases, lengths, angles, top), [0, 2, 6, 12], embed=0.9, **sheet),
        "dorsal_male": Fin(lean(bases, lengths, angles, male_top), [0, 2, 6, 12], embed=1.4, **sheet),
        "anal": Fin(anal, [0, 2, 6, 14], embed=0.9, **sheet),
        "adipose": Fin(adipose, [0, 2, 5], embed=0.7, **sheet),
        "caudal": Fin(caudal, [0, 3, 7, 13, 17, 20], embed=1.6, **sheet),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], embed=1.1, **sheet),
        "pelvic": Fin(pelvic, [0, 3, 9], embed=1.0, **sheet),
    }


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([4.25, 4.1, 27.2])
PECTORAL_ALONG = unit([0.40, -0.16, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([2.1, 1.05, 50.0])
PELVIC_ALONG = unit([0.30, -0.30, 0.90])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))
# The dorsal fins fold by shrinking towards the hind end of their base, so that they sink into the back.
DORSAL_PIVOT = (0, float(top(DORSAL_END)) - 0.4, DORSAL_END)
ANAL_PIVOT = (0, float(bot(ANAL_END)) + 0.4, ANAL_END)
JAW_PIVOT = (0, 6.3, 14.6)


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
    model.bone("root", None, (0, 9.5, 50))
    body = model.bone("body", "root", (0, 9.5, 36))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", DORSAL_PIVOT)
    model.bone("adipose_fin", "rear", (0, float(top(ADIPOSE_START)), ADIPOSE_START))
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
    hump_far = add_hump(model, loft)
    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, 0), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_1"), ("dorsal_male", "dorsal_fin_1"), ("adipose", "adipose_fin"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.013)
    for name, faces in (*hump_far.items(), ("body", kype_far), ("body", jaw_far), ("caudal_fin", stump)):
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


def add_hump(model, loft):
    """Lays the hump over the back. Returns the few faces that show it from afar, by bone."""
    arcs = hump_arcs(loft.rings)
    skin = Loft(arcs, DENSITY, anchor=3)
    corner = np.array(LAYOUT["hump"]) + 1 - skin.bounds()[0]
    girth = [loft.girth[ring][FOOT] for ring, _ in HUMP]
    far = {"body": Mesh(), "rear": Mesh()}
    near = {name: model.mesh(name) for name in far}
    for target, lines, points in ((near, range(len(arcs)), (0, 1, 2, 3)), (far, (0, 3, 4, 5, 7, 8), (0, 2, 3))):
        for a, b in zip(lines, lines[1:]):
            for k, m in zip(points, points[1:]):
                corners = [(a, k), (b, k), (b, m), (a, m)]
                if (a, b, m) == (1, 2, FOOT):       # the step behind the gill cover
                    for side in (1, -1):
                        near["body"].add([arcs[i][j] * (side, 1, 1) for i, j in corners], patch("hump_step"), outward=(0, 0, 1), island="hump_step")
                    continue
                for side in (1, -1):
                    target["body" if a < HUMP_REAR else "rear"].add(
                        [arcs[i][j] * (side, 1, 1) for i, j in corners], [skin.flat[i][j] + corner for i, j in corners], outward=(side * (k > 0) * 1.0, 1, 0), island="hump",
                        mirrored=side < 0 or target is far, attrs=[(*arcs[i][j], j, i, girth[i] * skin.girth[i][j]) for i, j in corners])
    return {name: mesh.faces for name, mesh in far.items()}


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
    "male": ([0.00, 0.10, 0.22, 0.34, 0.48, 0.62, 0.74, 0.84, 0.92, 1.00],
             [(158, 24, 28), (178, 28, 30), (224, 44, 40), (250, 66, 54), (255, 78, 60), (255, 82, 62), (252, 86, 68), (236, 98, 84), (206, 116, 106), (188, 142, 132)]),
    "female": ([0.00, 0.10, 0.20, 0.30, 0.42, 0.54, 0.64, 0.73, 0.82, 0.90, 1.00],
               [(92, 74, 42), (106, 78, 44), (150, 86, 56), (210, 98, 70), (244, 108, 80), (250, 116, 88), (244, 132, 106), (226, 156, 136), (228, 202, 190), (238, 226, 218), (244, 240, 234)])}
HEAD_TONES = ([0.00, 0.12, 0.26, 0.42, 0.58, 0.72, 0.86, 1.00], {
    "male": [(66, 76, 38), (84, 96, 44), (126, 142, 62), (172, 186, 84), (186, 196, 96), (172, 180, 104), (206, 210, 180), (232, 236, 226)],
    "female": [(76, 82, 52), (96, 104, 62), (136, 148, 90), (176, 188, 122), (190, 200, 142), (190, 198, 158), (222, 226, 208), (240, 242, 234)]})
PREOPERCLE_EDGE = [(19.0, 15.6), (19.9, 13.4), (20.2, 10.4), (19.8, 7.4), (18.6, 5.2), (16.8, 4.2)]     # downwards
FORM = ([0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 0.82, 0.92, 1.0], [0.92, 0.96, 1.0, 1.02, 1.02, 0.99, 0.95, 0.97, 1.0])


def paint_trunk(form, d, y, t, xs, ys):
    """The scaled part of the body, on the skin and on the hump alike."""
    wander = noise(d / 3.4, t * 7, 21) - 0.5
    colour = ramp(t + 0.05 * wander, *TRUNK[form])
    if form == "male":
        # brighter and more orange towards the tail, wine red on the shoulders
        colour = mix(colour, (255, 92, 50), 0.60 * step(56.0, 82.0, d) * step(0.10, 0.30, t))
        colour = mix(colour, (222, 34, 52), 0.42 * step(50.0, 30.0, d) * step(0.10, 0.30, t) * step(0.80, 0.60, t))
        blotch = noise(d / 2.0, y / 5.5, 33) * 0.7 + noise(d / 1.1, y / 2.6, 34) * 0.3
        colour = mix(colour, (150, 44, 62), 0.34 * step(0.56, 0.78, blotch) * step(0.52, 0.66, t) * step(0.96, 0.84, t) * step(66.0, 50.0, d))
    else:
        colour = mix(colour, (248, 122, 78), 0.55 * step(60.0, 84.0, d) * step(0.18, 0.34, t) * step(0.86, 0.70, t))
        # dusky smears hang down where the red ends
        blotch = noise(d / 1.7, y / 6.0, 33) * 0.7 + noise(d / 1.0, y / 2.6, 34) * 0.3
        colour = mix(colour, (156, 92, 84), 0.34 * step(0.50, 0.74, blotch) * step(0.42, 0.56, t) * step(0.82, 0.68, t) * step(74.0, 60.0, d))
    # Scales are only a few texels long here: rows of slightly lighter and darker ones, no more.
    row = ys // 2
    inside = step(0.97, 0.84, t) * step(0.05, 0.20, t)
    shimmer = 0.6 * (cell_random((xs + 2 * (row % 2)) // 3, row, 23) - 0.5) + 0.45 * ((row % 2) - 0.5) - 0.40 * ((xs + 2 * (row % 2)) % 3 == 2)
    colour = colour * (1 + 0.085 * shimmer * inside + 0.06 * (noise(d / 2.6, t * 9, 1) - 0.5))[..., None]
    colour *= np.interp(t, *FORM)[..., None]
    return colour


def paint_head(form, x, y, d, t, xs, ys):
    """Smooth and without scales: a dark crown, olive cheeks with yellow clouds and a pale throat."""
    cloud = noise(d / 2.3, y / 2.0, 2) * 0.65 + noise(d / 1.0, y / 0.9, 3) * 0.35
    head = ramp(t + 0.06 * (cloud - 0.5), HEAD_TONES[0], HEAD_TONES[1][form])
    male = form == "male"
    # yellowish clouds on cheek and gill cover, bluish shadows between them
    side = step(0.18, 0.30, t) * step(0.82, 0.70, t)
    head = mix(head, (222, 206, 92) if male else (206, 208, 140), 0.50 * step(0.52, 0.72, cloud) * side * step(12.0, 17.0, d))
    head = mix(head, (92, 108, 84) if male else (120, 138, 128), 0.38 * step(0.46, 0.28, cloud) * side)
    # the snout is darker
    head = mix(head, (58, 64, 40) if male else (92, 100, 70), 0.62 * step(8.5, 2.5, d) * (t < 0.95))

    # Relief: the edge of the preopercle with its crease, light on the plate behind it, and the seam under the gill cover.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    limit = np.interp(y, [p[1] for p in PREOPERCLE_EDGE[::-1]], [p[0] for p in PREOPERCLE_EDGE[::-1]])
    flank = (y < 15.7) & (y > 3.6)
    head *= (1 - 0.18 * flank * (d < limit) * step(1.5, 0.1, edge))[..., None]
    head = mix(head, (232, 232, 160) if male else (232, 236, 202), 0.30 * flank * (d >= limit) * (edge > 0.16) * (edge < 0.50))
    head = mix(head, (66, 74, 42), 0.48 * flank * (edge < 0.16))
    seam, _ = paintkit.polyline_distance(d, y, [(20.3, 7.0), (22.6, 5.9), (26.0, 5.6)])
    head = mix(head, (92, 98, 66), 0.45 * (seam < 0.13))
    # muscle of the cheek
    head *= (1 + 0.09 * np.clip(1 - np.hypot((d - 16.6) / 3.0, (y - 9.6) / 3.0), 0, 1))[..., None]

    # The pale throat runs on from the lower jaw under the cheek.
    border = np.interp(d, [9.0, 14.3, 15.6, 17.8, 21.0, 25.0], [8.0, 7.3, 6.2, 5.0, 3.9, 2.4]) + 0.7 * (cloud - 0.5)
    head = mix(head, (250, 250, 244) if male else (246, 247, 240), 0.85 * step(border + 0.6, border - 0.6, y) * step(25.0, 19.0, d) * (d > 9.0))

    # The upper jaw bone: a plate from the snout to behind the eye, dark above and below.
    cleft = np.interp(d, [0.1, 0.40, 2.3, 5.5, 9.1, CORNER_D], [9.6, 8.6, 9.85, 9.3, 8.35, 6.9]) if male else mouth(d)
    upper = np.interp(d, [2.0, 4.0, 8.0, 13.0, 15.0, 15.9], [0.7, 0.8, 1.15, 1.45, 1.1, 0.0])
    plate = (y > cleft - 0.35) & (y < cleft + upper) & (d < 15.8)
    fold = ~plate & (y > cleft - 0.7) & (y < cleft + upper + 0.26) & (d < 16.2) & (d > 2.6)
    head = mix(head, (196, 200, 164) if male else (206, 212, 180), 0.70 * plate * step(1.4, 3.4, d))
    head = mix(head, (62, 70, 42), 0.58 * fold)
    head = mix(head, (70, 54, 50), 0.75 * (d < 15.0) * (d > (9.1 if male else 3.0)) * (np.abs(y - cleft) < 0.13))
    # two nostrils in front of the eye
    head = mix(head, (30, 32, 22), 0.85 * (np.abs(d - 7.5) < 0.31) * (np.abs(y - 12.35) < 0.21))
    # the socket: a soft shadow round the eye
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    return head * (1 - 0.24 * step(1.65, 1.10, socket))[..., None]


def nape(x):
    """How far back the green of the head reaches between the gill covers: a point on the middle of the nape."""
    return 21.4 + 0.97 * x


def paint_skin(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = paint_trunk(form, d, y, t, xs, ys)
    # shadow behind the gill cover, and a dark line where the fins stand on the body
    colour *= (1 - 0.34 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (k > 2.2) * (k < 6.6))[..., None]
    colour *= (1 - 0.14 * (t > 0.985) * (d > ANAL_START) * (d < ANAL_END) - 0.12 * (form == "female") * (t < 0.015) * (d > DORSAL_START) * (d < DORSAL_END))[..., None]
    # the lateral line, straight along the middle of the flank
    line = np.interp(d, [27.0, 34.0, 50.0, 70.0, 88.0], [13.4, 12.6, 11.9, 11.0, 10.4])
    colour *= (1 - 0.15 * (np.abs(y - line) < 0.10) * (xs % 4 < 3) * (d > 27.0) * (d < 87.0))[..., None]
    # the flesh of the stalk pales over the base of the fin
    colour = mix(colour, CAUDAL_BASE[form], 0.85 * step(81.0, 90.0, d))
    colour *= (1 - 0.13 * (ring > FIRST_CAUDAL))[..., None]       # where it ends, the flesh turns towards the light
    head = paint_head(form, x, y, d, t, xs, ys)
    head = mix(head, (214, 216, 170), 0.50 * (ring > GILL_RING - 0.07) * (k > 1.9) * (k < 6.4))   # the pale hem of the gill cover
    head *= (1 - 0.20 * step(GILL_RING - 0.30, GILL_RING - 0.08, ring) * (ring < GILL_RING - 0.07) * (k > 1.9) * (k < 6.4))[..., None]
    on_head = (ring <= GILL_RING) & ((d + 0.5 * (noise(y * 1.5, x * 2, 9) - 0.5) < nape(x)) | (k > 2))
    return np.where(on_head[..., None], head, colour)


def paint_hump(form, mask, attrs):
    x, y, d, j, line, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = paint_trunk(form, d, y, t, xs, ys)
    # its upper side catches the full light of the sky: darker there, the keel shows less as an edge
    shade = np.interp(j, [0.0, 0.9, 1.5, 1.98, 2.02, 2.5, 3.0], [1.0, 0.93, 0.86, 0.80, 1.0, 1.02, 1.0])
    colour *= (1 - (1 - shade) * step(66.0, 52.0, d))[..., None]
    colour *= (1 - 0.12 * (t < 0.012) * (d > DORSAL_START) * (d < DORSAL_END))[..., None]
    on_head = d + 0.5 * (noise(y * 1.5, x * 2, 9) - 0.5) < nape(x)
    head = paint_head(form, x, y, d, t, xs, ys)
    head = mix(head, (214, 216, 170), 0.50 * (d > nape(x) - 0.45) * (x > 3.0))      # the pale hem of the gill cover runs out here
    return np.where(on_head[..., None], head, colour)


def paint_kype(form, mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    girth = np.interp(k, range(6), [0.0, 0.10, 0.20, 0.30, 0.50, 0.62])   # as on the ring where the snout joins the skin
    head = paint_head(form, x, y, d, girth, xs, ys)
    return head * (1 - 0.30 * step(2.0, 0.6, d))[..., None]                # its blunt front gets more light than its sides


def paint_jaw(form, mask, attrs):
    """The whitish lower jaw, dusky along the lip."""
    d, k = attrs[..., 2], attrs[..., 3]
    if form == "male":
        colour = ramp(k, [1.0, 1.35, 2.0, 3.0], [(196, 200, 180), (240, 242, 232), (255, 255, 250), (246, 248, 244)])
        colour = mix(colour, (150, 158, 138), 0.55 * step(4.5, 1.0, d) * step(2.4, 1.2, k))
    else:
        colour = ramp(k, [1.0, 1.35, 2.0, 3.0], [(196, 202, 176), (226, 230, 212), (244, 246, 236), (244, 246, 240)])
        colour = mix(colour, (150, 158, 126), 0.55 * step(9.0, 4.0, d) * step(3.0, 1.2, k))
    colour = mix(colour, (188, 200, 196), 0.28 * step(0.45, 0.85, noise(d / 2.4, k * 1.6, 6)) * step(13.0, 9.0, d))
    colour = mix(colour, (247, 248, 242), 0.8 * step(10.0, 14.0, d) * step(1.2, 1.8, k))        # it runs on into the pale throat
    colour = colour * (1 - 0.24 * step(rows_front(form) + 0.9, rows_front(form) + 0.2, d))[..., None]
    return mix(colour, (84, 80, 70), 0.45 * (k < 1.13))


def rows_front(form):
    return (JAW_MALE if form == "male" else JAW_FEMALE)[0][0]


def paint_eye(form, attrs):
    """A large black pupil in a narrow golden ring, the iris pale brass, dark above."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.9, -0.2, 0.4, 0.9], [(250, 224, 170), (244, 208, 142), (222, 176, 104), (156, 122, 70)])
    colour = np.where(((radius > 0.50) & (radius < 0.62))[..., None], (255, 238, 186), colour)
    colour = np.where((radius <= 0.50)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.93)[..., None], (44, 46, 30), colour)
    colour = np.where((np.maximum(np.abs(a + 0.34), np.abs(b - 0.36)) < 0.15)[..., None], (250, 250, 246), colour)
    return colour, radius <= 1.12


def paint_teeth(mask, attrs, cells, front):
    """Pointed teeth in a row, those at the tip of the jaw much larger."""
    along, out = attrs[..., 0], attrs[..., 1]
    place = along / cells
    size = np.interp(along, [0.0, front, front + 0.6, 9.0], [1.0, 1.0, 0.60, 0.42]) * (0.80 + 0.20 * cell_random(np.floor(place), 0, 71))
    shape = np.abs(place % 1 - 0.5) < 0.44 * (1.12 - out / np.maximum(size, 1e-6))
    colour = ramp(out, [0.0, 0.4, 1.0], [(214, 204, 176), (246, 242, 224), (255, 254, 246)])
    return colour, mask & shape & (out < size)


CAUDAL_BASE = {"male": (255, 92, 54), "female": (242, 140, 100)}
THIN = 0.105    # half the width of a ray one texel thick


def rays_of(m, colour, ray, strength, branch=0.55):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    lines = m.ray < THIN
    twig = (np.abs(m.across - 0.5) * m.gap < THIN) & (m.along > branch) & m.inside & (m.cell >= 2)
    return mix(colour, ray, strength * (lines + 0.5 * twig * ~lines))


def cut(m, dip=0.035):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1)))


def paint_dorsal(form, m):
    if form == "male":
        colour = ramp(m.along, [0.0, 0.35, 0.75, 0.94, 1.0], [(236, 48, 42), (246, 66, 54), (248, 104, 84), (250, 158, 132), (250, 178, 152)])
        colour = rays_of(m, colour, (190, 40, 44), 0.42)
    else:
        colour = ramp(m.along, [0.0, 0.35, 0.75, 1.0], [(168, 96, 70), (196, 118, 94), (222, 156, 134), (236, 198, 178)])
        colour = rays_of(m, colour, (132, 84, 68), 0.42)
    colour = mix(colour, (250, 214, 196), 0.45 * step(0.12, 0.04, m.position) * step(0.3, 0.7, m.along))
    return colour * (1 + 0.10 * (noise(m.position * 22, m.along * 5, 7) - 0.5) - 0.12 * step(0.12, 0.0, m.along))[..., None], cut(m)


def paint_adipose(form, m):
    tones = [(250, 74, 46), (255, 96, 62), (255, 126, 92)] if form == "male" else [(214, 124, 88), (232, 148, 112), (238, 176, 146)]
    return ramp(m.along, [0.0, 0.5, 1.0], tones), m.inside & (m.along <= 1.0)


def paint_anal(form, m):
    if form == "male":
        colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(240, 62, 48), (218, 52, 54), (166, 50, 68), (132, 54, 76)])
        ray = (110, 34, 48)
    else:
        colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(228, 176, 156), (190, 116, 106), (146, 84, 86), (124, 84, 88)])
        ray = (96, 60, 66)
    colour = mix(colour, (242, 208, 196), 0.60 * step(0.14, 0.05, m.position) * step(0.15, 0.4, m.along))      # its pale front edge
    colour = rays_of(m, colour, ray, 0.45)
    return colour * (1 + 0.10 * (noise(m.position * 22, m.along * 5, 11) - 0.5))[..., None], cut(m)


def paint_caudal(form, m):
    """Red or orange at the root, pale olive yellow beyond, with a dusky hem and no spots."""
    outer = np.abs(m.position * 2 - 1)
    reach = m.along + 0.10 * (cell_random(m.cell, 0, 13) - 0.5) - 0.10 * step(0.6, 1.0, outer)
    if form == "male":
        colour = ramp(reach, [0.0, 0.22, 0.46, 0.72, 0.95, 1.05], [CAUDAL_BASE[form], (248, 100, 58), (226, 158, 88), (204, 192, 122), (176, 172, 116), (138, 138, 96)])
        ray = (146, 96, 60)
    else:
        colour = ramp(reach, [0.0, 0.18, 0.42, 0.72, 0.95, 1.05], [CAUDAL_BASE[form], (236, 160, 116), (218, 198, 146), (206, 206, 156), (184, 188, 140), (150, 154, 114)])
        ray = (146, 134, 92)
    colour = mix(colour, (222, 204, 112), 0.45 * step(0.84, 0.96, outer) * step(0.25, 0.5, m.along))
    colour = rays_of(m, colour, ray, 0.40, branch=0.42)
    return colour * (1 + 0.10 * (noise(m.position * 30, m.along * 6, 12) - 0.5))[..., None], cut(m, 0.015)


def paint_pectoral(form, m):
    """Blackish blue over a pale root; the hind rays are paler."""
    colour = ramp(m.along, [0.0, 0.12, 0.35, 0.8, 1.0], [(196, 180, 138), (148, 142, 118), (90, 96, 104), (68, 76, 92), (54, 60, 76)])
    colour = mix(colour, (196, 190, 156), (0.42 if form == "male" else 0.50) * step(0.45, 1.0, m.position) * step(0.05, 0.2, m.along))
    return rays_of(m, colour, (40, 46, 60), 0.28, branch=2), cut(m)


def paint_pelvic(form, m):
    tones = [(196, 92, 82), (138, 70, 78), (84, 60, 78), (66, 56, 74)] if form == "male" else [(214, 190, 172), (170, 150, 142), (118, 112, 118), (98, 96, 106)]
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], tones)
    colour = mix(colour, (222, 208, 190), 0.50 * step(0.12, 0.04, m.position) * step(0.2, 0.5, m.along))
    return rays_of(m, colour, (48, 44, 58), 0.40), cut(m)


FIN_PAINTERS = {"dorsal": paint_dorsal, "dorsal_male": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}
ONLY = {"male": ("hump", "kype", "jaw_male", "dorsal_male", "teeth_up", "teeth_low", "mouth_male", "hump_step"), "female": ("jaw", "dorsal", "mouth_female")}
PLAIN = {"male": {"mouth": (84, 62, 62), "mouth_male": (100, 78, 74), "gills": (74, 34, 32), "hump_step": (74, 34, 32)}, "female": {"mouth": (132, 100, 96), "mouth_female": (164, 132, 124), "gills": (92, 62, 54)}}


def paint(form, model, parts):
    faces = model.faces()
    other = ONLY["male" if form == "female" else "female"]
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ring = None
    for name, painter in (("skin", paint_skin), ("hump", paint_hump), ("kype", paint_kype), ("jaw", paint_jaw), ("jaw_male", paint_jaw)):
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
    x, y = LAYOUT["skin"]
    alpha &= ~(~skin & (xs > np.nonzero(skin)[1].max() - 24) & (xs < LAYOUT["jaw"][0] - 1) & (ys < LAYOUT["hump"][1] - 2))
    alpha &= ~(skin & (ring > FIRST_CAUDAL + 0.50 + 0.45 * cell_random(ys // 2, 0, 31)) & (k > 1) & (k < POINTS - 2))
    if form == "male":      # her snout is not his
        front = np.nonzero(skin & (ring < SNOUT_RING - 0.02))
        alpha &= ~((xs < LAYOUT["skin"][0] + (9.0 - 3.0) * DENSITY + 1) & (ys < LAYOUT["hump"][1] - 2) & (~skin | (ring < SNOUT_RING - 0.02)))
        assert len(front[0])

    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, disc = paint_eye(form, attrs)
    colour[mask], alpha[mask] = eye[mask], disc[mask]
    if form == "male":
        for name, cells, front in (("teeth_up", 0.80, 2.6), ("teeth_low", 0.80, 2.0)):
            mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
            ivory, there = paint_teeth(mask, attrs, cells, front)
            colour[mask], alpha[mask] = ivory[mask], there[mask]
    for name, painter in FIN_PAINTERS.items():
        if name in other:
            continue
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

    # Cruising at one length a second: two even beats a second with the rear third, while the front stays calm.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.3, 0), ("rear", 5.2, 45), ("tail", 9.5, 100), ("caudal_fin", 12.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (7 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold(swim, 0.92, 0.95)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.166, 8)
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
    lying = 5.3 * UNIT - (GROUND + 9.5 * UNIT)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, lying + 0.55 * max(0.0, -curl(phase)) + 0.10 * max(0.0, curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -19), ("caudal_fin", -17)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 8 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.rotate("pectoral_right", lambda phase: (0, 12 + 6 * max(0.0, curl(phase)), 0))
    flop.hold("pectoral_left", "rotation", (-4, -24, 6)).hold("pelvic_left", "rotation", (14, -16, -12))     # pressed between body and ground
    fold(flop, 0.75, 0.85)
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
