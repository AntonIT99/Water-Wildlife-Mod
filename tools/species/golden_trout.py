"""California golden trout (Oncorhynchus aguabonita): model, texture and animations.

    python tools/species/golden_trout.py            writes the asset files
    python tools/species/golden_trout.py --layout   writes a texture that shows the layout instead

An adult of 22 cm total length at real size: 16 units to the block, so 3.52 units from the snout to the
tips of the tail. All measures below are per cent of that length: `d` behind the tip of the snout, `y` above
the lowest point of the belly; `z`, `h` and `U` bring them into the model. Measured on photographs of living
fish lying on their side: head 22 % with a blunt snout, a large eye and a jaw that ends just behind it;
greatest depth 21 % (19 to 22) in front of the dorsal fin, tail stalk a stout 9 %; dorsal fin from 44 to 58 %,
pelvic fins at 47 %, anal fin from 65 to 74 %, tail barely forked. Both sexes look alike. Unlike in other
trout the dark parr marks of the young stay for life.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "golden_trout"
WIDTH, HEIGHT = 512, 256
LENGTH = 3.52
U = LENGTH / 100    # one per cent of the length
BELLY = 0.2         # height of the belly above the entity's origin
DENSITY = 4.6       # texels per per cent: a texel is about 0.5 mm of fish
EYE_DENSITY = 190   # texels per unit
FAR_STEP = 4        # the picture seen from afar holds one texel for so many of these, each way


def z(d):
    return (np.asarray(d, float) - 50) * U


def h(y):
    return BELLY + np.asarray(y, float) * U


def placed(points):
    """Points (x, y, d) in per cent, brought into the model."""
    points = np.asarray(points, float)
    return np.stack([points[:, 0] * U, h(points[:, 1]), z(points[:, 2])], axis=1)


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (16, 16.6, 1.10, 5.20),
    (24, 18.9, 0.55, 5.75),
    (31, 20.3, 0.15, 6.05),
    (40, 20.9, 0.00, 6.15),
    (47, 20.65, 0.05, 5.95),
    (54, 19.75, 0.35, 5.55),
    (60, 18.3, 0.90, 5.05),
    (69, 16.3, 2.40, 4.00),
    (78, 14.4, 4.15, 2.75),
    (83, 13.7, 4.50, 2.15),
    (87, 13.6, 4.45, 1.55),
    (92, 13.7, 4.40, 0.90),
])
JOINTS = (60, 78, 87)       # body | rear | tail | caudal fin
AXIS = 9.05                 # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. The upper flank leans back
# enough to catch light from above, so that the red band and the gold beside it shine.
BODY_SHAPE = [(0.37, 0.030), (0.67, 0.115), (0.86, 0.265), (1.00, 0.555), (0.97, 0.800), (0.64, 0.950)]
TAIL_SHAPE = [(0.42, 0.040), (0.75, 0.150), (0.92, 0.310), (1.00, 0.52), (0.93, 0.72), (0.60, 0.91)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Point 3 is the edge of the
# skull over the eye; between points 3 and 4 lies the flat that carries the eye, between 4 and 5 the
# upper jaw bone.
HEAD = [
    # tip of the snout, blunt and rounded
    [(0.00, 0.00, 8.75), (0.10, 0.95, 8.65), (0.30, 1.65, 8.35), (0.60, 2.05, 7.90), (0.80, 2.20, 7.35), (0.80, 2.15, 6.70),
     (0.45, 1.15, 6.66), (0.20, 0.00, 6.66)],
    [(1.35, 0.00, 10.45), (1.40, 1.45, 10.30), (1.60, 2.50, 9.80), (1.85, 3.05, 9.00), (2.10, 3.30, 7.75), (2.10, 3.20, 6.42),
     (2.10, 1.60, 6.40), (2.10, 0.00, 6.40)],
    # in front of the eye, and the corner of the mouth, whose last points are the lower jaw
    [(4.20, 0.00, 12.25), (4.20, 1.80, 12.08), (4.20, 3.10, 11.50), (4.25, 3.80, 10.50), (4.30, 4.25, 7.40), (4.30, 4.15, 5.95),
     (4.30, 2.10, 5.90), (4.30, 0.00, 5.90)],
    [(11.2, 0.00, 14.95), (11.2, 2.10, 14.75), (11.2, 3.80, 13.95), (11.2, 4.65, 12.40), (11.3, 5.20, 6.50), (11.3, 5.05, 4.30),
     (11.3, 3.80, 2.50), (11.3, 0.00, 1.70)],
    # edge of the preopercle, sweeping forward to the throat
    [(15.7, 0.00, 16.50), (15.7, 2.45, 16.28), (15.9, 4.40, 15.30), (16.3, 5.25, 13.20), (16.5, 5.65, 8.90), (16.1, 5.50, 5.00),
     (14.8, 4.00, 2.00), (13.6, 0.00, 1.20)],
    # rear edge of the gill cover
    [(20.4, 0.00, 17.80), (20.5, 2.65, 17.55), (21.0, 4.65, 16.45), (22.0, 5.70, 14.20), (22.8, 6.05, 9.60), (22.1, 5.85, 5.20),
     (19.6, 3.90, 1.45), (17.7, 0.00, 0.98)],
]
STEP = (0.0, 0.0, 0.20, 0.45, 0.60, 0.55, 0.25, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, [0.8, 2.1, 4.3, 11.3], [6.70, 6.42, 5.95, 4.30])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return placed([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), d) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def jaw_ring(d, scale=1.0, tongue=0.4, drop=0.0):
    """Half ring of the lower jaw: tongue, lip, side, lower side and lower edge. At the corner of the mouth it meets the head."""
    w = scale * np.interp(d, [0.8, 2.1, 4.3, 11.3], [2.15, 3.20, 4.15, 5.05])
    m, b = mouth(d), np.interp(d, [0.8, 2.1, 4.3, 11.3], [5.30, 4.45, 3.60, 1.70])
    ring = np.array([(0, m - tongue, d), (w, m - 0.06, d), (0.93 * w, b + 0.52 * (m - b), d), (0.70 * w, b + 0.12 * (m - b), d), (0, b, d)])
    ring[:, 1] -= drop
    ring[:, 2] -= np.interp(d, [0.8, 4.0], [0.6, 0.0]) * (1 - ring[:, 0] / w)   # round when seen from above
    return placed(ring)


def rings():
    head = [placed([(x, y, d) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([np.multiply(STEP, U), np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.1 * U, 0)], axis=1)
    # the flesh of the tail stalk ends in a blunt, rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = h(AXIS) + (end[:, 1] - h(AXIS)) * 0.96
    end[:, 2] += np.multiply((0.8, 1.6, 2.5, 3.3, 3.6, 3.1, 2.1, 1.0), U)
    return [
        *head,
        shoulder,
        section([28.6, 28.6, 28.8, 29.2, 29.6, 29.2, 28.0, 27.0], BODY_SHAPE),
        section(40, BODY_SHAPE),
        section(51, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(69, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 5, 10, 12, 13
EYE = dict(d=8.1, y=9.55, radius=2.25 * U)
EYE_RIM = 1.06   # the raised disc reaches this far beyond the eye itself
SOCKET = 1.22    # and the rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (426, 2), "eye": (426, 106), "jaw": (426, 150), "mouth": (480, 106), "gills": (488, 106),
          "dorsal": (2, 160), "anal": (102, 160), "pectoral": (178, 160), "pelvic": (254, 160), "adipose": (426, 212),
          "far_skin": (316, 160), "far_caudal": (404, 206), "far_dorsal": (316, 208)}
SPOTTED_FINS = {"caudal": "caudal_fin", "dorsal": "dorsal_fin_2"}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 44.0, 58.0
ANAL_START, ANAL_END = 65.2, 74.0
ADIPOSE_START, ADIPOSE_END = 72.6, 76.0


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Three unbranched rays lean on each other in front, the last of them nearly the longest of the fin.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.7], np.linspace(DORSAL_START + 1.5, DORSAL_END, 10)])
    dorsal = lean(bases, [3.6, 7.0, 9.8, 10.1, 9.6, 8.9, 8.2, 7.5, 6.9, 6.4, 6.0, 5.6],
                  np.interp(np.arange(12), [0, 2, 11], [36, 40, 57]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.6], np.linspace(ANAL_START + 1.3, ANAL_END, 9)])
    anal = lean(bases, [3.4, 6.7, 9.5, 9.9, 9.4, 8.6, 7.7, 6.8, 6.1, 5.5, 5.1],
                np.interp(np.arange(11), [0, 2, 10], [40, 43, 60]), down=True)
    # The adipose fin: a fleshy lobe, narrow at its foot and rounded behind.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (74.0, 16.9)), (foot(73.3), (75.5, 17.7)), (foot(74.0), (77.1, 17.95)),
               (foot(74.7), (78.6, 17.6)), (foot(75.4), (79.3, 16.5)), (foot(ADIPOSE_END), (78.4, 15.4))]

    # Tail fin: broad and slightly forked, its lobes rounded.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [97.0, 97.2, 97.8, 98.7, 99.6, 100.0, 98.4])
    wide = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [0, 1.85, 3.9, 6.1, 8.3, 9.3, 9.8]) * np.where(spread < 0, 0.99, 1.01)
    caudal = [((87.3 + 1.0 * (1 - s), AXIS + 4.1 * t), (d, AXIS + np.sign(t) * v)) for t, s, d, v in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [4.6, 6.6, 8.8, 10.8, 12.3, 12.7, 11.6])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-32, -12, 3]))
        base = np.array([0.4 * t, 1.25 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [4.8, 6.6, 8.1, 9.0, 9.1, 8.1])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-32, -9, 9]))
        pelvic.append(((0.0, 1.0 * t), (length * np.cos(angle), 1.0 * t + length * np.sin(angle))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 6, 11], pad=0.5, embed=1.0),
        "anal": Fin(anal, [0, 2, 5, 10], pad=0.5, embed=1.0),
        "adipose": Fin(adipose, [0, 2, 5], pad=0.5, embed=0.8),
        "caudal": Fin(caudal, [0, 3, 7, 13, 17, 20], pad=0.4, embed=1.8),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], pad=0.5, embed=1.2),
        "pelvic": Fin(pelvic, [0, 3, 9], pad=0.5, embed=1.2),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = placed([(4.45, 3.3, 21.6)])[0]
PECTORAL_ALONG = unit([0.40, -0.16, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = placed([(2.5, 1.25, 47.0)])[0]
PELVIC_ALONG = unit([0.32, -0.36, 0.88])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.62, -0.78, 0]), PELVIC_ALONG))


def unrolled(points, density):
    """The skin with its place on the texture. The slope of the mouth is taken out there, so that the
    line where the jaws meet runs along a row of texels."""
    loft = Loft(points, density, anchor=WIDEST)
    for flat in loft.flat[:CORNER_RING]:
        flat[:, 1] += loft.flat[CORNER_RING][LIP, 1] - flat[LIP, 1]
    return loft


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float(h((top(d) + bot(d)) / 2)), float(z(d)))
    model.bone("root", None, (0, float(h(10.4)), 0))
    body = model.bone("body", "root", (0, float(h(10.4)), float(z(37))))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, float(h(4.2)), float(z(11.7))))
    # The single dorsal fin stands on the front part of the body, before the joint to the rear.
    model.bone("dorsal_fin_2", "body", (0, float(h(top(DORSAL_START))), float(z(DORSAL_START))))
    model.bone("adipose_fin", "rear", (0, float(h(top(ADIPOSE_START))), float(z(ADIPOSE_START))))
    model.bone("anal_fin", "rear", (0, float(h(bot(ANAL_START))), float(z(ANAL_START))))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = unrolled(rings(), DENSITY / U)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]
    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body between these rings: one height for all would turn faces of the low snout inside out."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < CORNER_RING and k >= LIP:     # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:                 # the step behind the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 7]):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (1.5, -0.6 * (j >= LIP)) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 0.03 + 0.45 * ring[:, 0].max()), ring], DENSITY / U, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k, m in ((0, 2), (2, 4), (4, 6), (6, 7)):
        corners = [(k, 1), (m, 1), (m, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    chin = Loft([jaw_ring(0.9, 0.95, tongue=0.06), jaw_ring(2.2, 0.98), jaw_ring(4.3, 0.99), jaw_ring(11.6, 1.02, drop=0.08)], DENSITY / U, anchor=1)
    for flat in chin.flat:
        flat[:, 1] -= flat[1, 1]
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([h(mouth(p[2] / U + 50)) for p in points])) - 0.4 * U, np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][:, 0].max() + 2, 0) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, float(h(0)), float(z(0))), p_axis=(0, 0, U), q_axis=(0, U, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("adipose", "adipose_fin"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along * U, across * U, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    # The spots are smaller than a screen pixel from afar and would flicker there. The simple skin and
    # the spotted fins therefore show a coarse picture of their own, in which the spots are averaged out.
    small = unrolled(rings(), DENSITY / U / FAR_STEP)
    model.add_far(small, np.array(LAYOUT["far_skin"]) - small.bounds()[0],
                  {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(small.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, without=("jaw",), tolerance=0.008)
    for bone in ("body", "rear", "tail", "caudal_fin"):
        for face in model.far[bone].faces:
            face.island = "far_skin" if face.island == "skin" else face.island
    model.far["dorsal_fin_2"] = Mesh()
    for name, bone in SPOTTED_FINS.items():
        for face in model.mesh(bone).faces:
            if face.island == name:
                uvs = [tuple((np.array(uv) - LAYOUT[name]) / FAR_STEP + LAYOUT[f"far_{name}"]) for uv in face.uvs]
                model.far[bone].faces.append(Face(face.points, uvs, island=f"far_{name}", mirrored=True))
    return model, parts


def add_eyes(body, loft):
    """Eyes: a raised eight-sided disc inside the sloping rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING - 1, 3), (CORNER_RING, 3), (CORNER_RING, 4), (CORNER_RING - 1, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, float(h(EYE["y"])), float(z(EYE["d"]))])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def circle(share, height):
        radius, points = EYE["radius"] * share, []
        for angle in np.radians(np.arange(8) * 45 + 22.5):
            a, b = radius * np.cos(angle), radius * np.sin(angle)
            points.append((spot + a * back + b * up + height * normal, eye_corner + EYE_DENSITY * np.array([a, -b]), (a, b)))
        return points

    foot, rim = circle(SOCKET, -0.012), circle(EYE_RIM, 0.016)
    faces = [[foot[j], foot[(j + 1) % 8], rim[(j + 1) % 8], rim[j]] for j in range(8)]
    faces += [[rim[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.02)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the back (0) round to the belly (1). Painted much lighter than the living fish looks, because a
# flank that faces east or west shows only half of it.
BACK_TO_BELLY = ([0.00, 0.10, 0.20, 0.30, 0.38, 0.46, 0.56, 0.68, 0.76, 0.82, 0.89, 1.00],
                 [(86, 82, 34), (106, 100, 40), (140, 124, 46), (190, 162, 56), (234, 194, 66), (255, 214, 80), (255, 220, 88), (255, 214, 78), (255, 188, 62),
                  (255, 146, 56), (255, 114, 52), (255, 120, 68)])
BAND = (255, 74, 40)            # the cherry-red band along the lateral line
PARR = (92, 98, 66)             # the parr marks: greyish olive
INK = (30, 25, 16)              # the spots
LATERAL = ([20, 30, 40, 50, 60, 70, 80, 88], [12.0, 11.7, 11.4, 11.0, 10.4, 9.7, 9.2, 9.05])
# The parr marks: middle, half length, half height, and how far the middle lies above the lateral line.
PARR_MARKS = [(27.2, 1.5, 2.7, 1.0), (33.0, 2.0, 3.9, 0.2), (39.7, 1.8, 4.6, 0.3), (45.4, 2.1, 4.2, -0.5), (51.6, 1.8, 4.6, 0.3), (57.0, 2.0, 3.8, -0.3),
              (62.9, 1.7, 3.9, 0.3), (67.9, 1.9, 3.2, -0.2), (73.5, 1.6, 3.0, 0.3), (78.8, 1.7, 2.3, -0.1),
              # small ones between and below them
              (30.2, 0.8, 0.9, -4.6), (36.4, 0.9, 1.0, -5.0), (42.6, 0.7, 0.9, 4.9), (54.4, 0.7, 0.8, 4.7)]

# Spots as they are stamped into the texture: how black each texel is. Soft corners make them round.
STAMPS = [np.array(stamp) for stamp in (
    [[0.75, 0.60]],
    [[0.80, 0.70], [0.75, 0.55]],
    [[0.45, 0.80, 0.40], [0.80, 1.00, 0.75], [0.40, 0.75, 0.35]],
    [[0.50, 0.90, 0.60], [0.90, 1.00, 0.90], [0.60, 0.90, 0.35]],
    [[0.40, 0.85, 0.80, 0.30], [0.85, 1.00, 1.00, 0.75], [0.60, 0.95, 0.90, 0.40]],
    [[0.40, 0.85, 0.45], [0.90, 1.00, 0.90], [0.85, 1.00, 0.85], [0.35, 0.75, 0.40]],
    [[0.30, 0.85, 0.80, 0.25], [0.85, 1.00, 1.00, 0.80], [0.85, 1.00, 1.00, 0.80], [0.25, 0.80, 0.85, 0.30]])]


def spots(mask, d, y, t):
    """How black the spots make each texel. They are strewn over a grid whose every cell holds one at a
    random place. In front there are hardly any, and only near the back; on the tail stalk they are large
    and crowded and reach down to its lower side."""
    ink = np.zeros((HEIGHT, WIDTH))
    size = 7
    for row in range(HEIGHT // size + 1):
        for column in range(WIDTH // size + 1):
            chance, across, down, kind = (float(paintkit.cell_random(column, row, seed)) for seed in (241, 242, 243, 244))
            px = int(size * (column + 0.5 * (row % 2)) + across * (size - 3.4))
            py = int(size * row + down * (size - 3.4))
            if not (0 <= px < WIDTH - 5 and 0 <= py < HEIGHT - 5 and mask[py, px]):
                continue
            at, girth = d[py, px], t[py, px]
            back = float(step(56, 76, at))           # how much this place belongs to the tail
            if at < 23:                              # the head bears a few on its top
                share = 0.16 * float(step(0.30, 0.22, girth)) * float(step(7, 12, at))
            else:
                share = (0.05 + 0.20 * float(step(34, 56, at)) + 0.67 * back) * float(step(0.44 + 0.42 * back, 0.32 + 0.40 * back, girth))
            if chance >= share:
                continue
            stamp = STAMPS[int(np.clip(kind * 2.2 + 4.6 * back, 0, len(STAMPS) - 1))]
            rows, columns = stamp.shape
            ink[py:py + rows, px:px + columns] = np.maximum(ink[py:py + rows, px:px + columns], stamp)
    return ink


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    y, d = (y - BELLY) / U, d / U + 50
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(t + 0.035 * (noise(d * 0.15, t * 6, 21) - 0.5), *BACK_TO_BELLY)

    # The orange of the belly gives way to gold on the tail stalk.
    colour = mix(colour, (255, 206, 92), 0.85 * step(70, 80, d) * step(0.72, 0.88, t))

    # The red band: strongest in the middle of the fish, with soft edges, running out over the tail stalk.
    lateral = np.interp(d, *LATERAL)
    off = y - lateral - 0.5 * (noise(d * 0.13, 0 * d, 24) - 0.5)
    wide = np.interp(d, [20, 26, 45, 62, 74, 82], [1.5, 2.1, 2.5, 2.2, 1.6, 1.0]) * (0.88 + 0.24 * noise(d * 0.35, 0 * d + 3, 25))
    strength = np.interp(d, [20, 25, 32, 62, 72, 81], [0.55, 0.80, 0.95, 0.92, 0.65, 0.0])
    around = step(1.75, 0.55, np.abs(off) / wide)
    colour = mix(colour, (255, 150, 52), 0.55 * strength * step(2.5, 1.2, np.abs(off) / wide))      # orange where it meets the gold
    colour = mix(colour, BAND, strength * around)

    # The parr marks, soft ovals that let the band shine through where they cross it.
    parr = np.zeros(d.shape)
    for middle, long, high, above in PARR_MARKS:
        reach = np.hypot((d - middle) / long, (y - lateral - above) / high) + 0.34 * (noise(d * 0.45, y * 0.40, 26) - 0.5)
        parr = np.maximum(parr, step(1.18, 0.74, reach))
    colour = mix(colour, PARR, parr * np.where(np.abs(y - lateral) > 4.0, 0.7, 1.0) * (0.80 - 0.22 * strength * around))

    # Scales are only a few texels long here. Each catches the light a little differently, the bright ones as pale gold.
    line = ys // 3
    scale = (xs + 2 * (line % 2)) // 4
    glint = paintkit.cell_random(scale, line, 23)
    shimmer = 0.6 * (glint - 0.5) + 0.4 * ((line % 2) - 0.5) - 0.35 * ((xs + 2 * (line % 2)) % 4 == 3)
    sheen = step(0.97, 0.80, t) * step(0.08, 0.24, t)
    colour *= (1 + 0.095 * shimmer * sheen + 0.06 * (noise(d * 0.3, t * 9, 1) - 0.5))[..., None]
    colour = mix(colour, (255, 236, 140), 0.17 * (glint > 0.80) * sheen * (1 - 0.6 * parr) * (1 - 0.75 * strength * around))
    # Along the lateral line itself runs a fine pale thread.
    colour = mix(colour, (255, 190, 120), 0.34 * (np.abs(y - lateral) < 0.13) * (d > 23) * (d < 86))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 0.82, 0.92, 1.0], [0.86, 0.94, 1.0, 1.03, 1.02, 1.0, 0.95, 0.97, 1.0])[..., None]
    # The lowest facet gets less light than the flank above it: darkening towards their edge softens the step.
    colour *= np.interp(k, [4.2, 4.97, 5.03], [1.0, 0.88, 1.0])[..., None]
    colour *= (1 - 0.07 * (ring > FIRST_CAUDAL) * (t > 0.3))[..., None]     # the flesh turns towards the light where it ends
    # shadow behind the gill cover, and a dark line where the fins stand on the body
    colour *= (1 - 0.34 * step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 6.4))[..., None]
    colour *= (1 - 0.12 * (t < 0.014) * (d > DORSAL_START) * (d < DORSAL_END))[..., None]
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)
    return mix(colour, INK, 0.90 * spots(mask, d, y, t))


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: an olive crown, a brassy cheek, a red-orange gill cover and an orange throat."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 0.5, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), [0.0, 1.0, 2.0, 2.8, 3.3, 3.8, 4.4, 5.2, 6.0, 7.0],
                [(88, 82, 34), (104, 96, 38), (130, 118, 44), (172, 152, 54), (214, 186, 62), (246, 202, 70), (255, 206, 74), (255, 182, 64), (255, 134, 52), (255, 112, 56)])
    head = mix(head, (104, 94, 42), 0.60 * step(4.4, 0.4, d) * (y > mouth(d) + 0.7))     # the darker snout
    head *= (1 + 0.10 * (fleck - 0.5))[..., None]

    # Orange glows on the cheek, and red fills the plate of the gill cover.
    behind = ring > PREOPERCLE
    head = mix(head, (255, 150, 52), 0.55 * np.exp(-((d - 14.2) / 2.6) ** 2 - ((y - 7.4) / 3.0) ** 2))
    reach = np.hypot((d - 18.9) / 3.7, (y - 9.0 + 0.30 * (d - 18.9)) / 4.6) + 0.26 * (noise(block(d) * 0.45, block(y) * 0.45, 5) - 0.5)
    patch = step(1.15, 0.62, reach) * np.where(behind, 1.0, 0.45)
    head = mix(head, (255, 84, 42), patch * (0.90 + 0.24 * (noise(block(d) * 0.4, block(y) * 0.45, 4) - 0.5)))
    # The dusky blotch behind the eye, the foremost of the parr marks.
    blotch = np.hypot((d - 13.6) / 1.35, (y - 10.6) / 1.75) + 0.2 * (fleck - 0.5)
    head = mix(head, (98, 92, 58), 0.62 * step(1.2, 0.6, blotch))
    # Relief: the edge of the preopercle with its crease, light on the plate behind it.
    width = np.where(behind, ring - PREOPERCLE, (PREOPERCLE - ring) * 0.85) * 6.0      # about per cent of the length from that edge
    sides = (k > 2.4) * (k < 6.6)
    head *= (1 - 0.15 * sides * ~behind * step(1.3, 0.0, width))[..., None]
    head = mix(head, (255, 206, 130), 0.32 * sides * behind * step(0.25, 0.5, width) * step(1.5, 0.7, width))
    head = mix(head, (128, 66, 32), 0.50 * sides * behind * (width < 0.25))
    seam, _ = paintkit.polyline_distance(d, y, [(16.4, 5.5), (19.2, 4.6), (22.1, 4.7)])
    head = mix(head, (156, 84, 40), 0.45 * (seam < 0.15) * sides)
    # pale golden skin along the free edge of the gill cover
    head = mix(head, (255, 206, 96), 0.50 * (ring > GILL_RING - 0.08) * (k > 2.2) * (k < 6.6))
    head = mix(head, (150, 74, 36), 0.34 * (np.abs(ring - GILL_RING + 0.105) < 0.025) * (k > 2.8) * (k < 6.4))

    # The upper jaw bone: a plate from the snout to just behind the eye, dark above and below.
    cleft = mouth(d)
    upper = np.interp(d, [0.8, 2.4, 5.0, 9.2, 11.4, 12.0], [0.55, 0.70, 0.95, 1.30, 0.85, 0.0])
    plate = (y > cleft - 0.2) & (y < cleft + upper) & (d < 12.0)
    fold = ~plate & (y > cleft - 0.45) & (y < cleft + upper + 0.26) & (d < 12.3) & (d > 0.6)
    head = mix(head, (246, 206, 98), 0.80 * plate)
    head = mix(head, (118, 88, 34), 0.55 * fold)
    head = mix(head, (76, 46, 26), 0.80 * (d < 11.6) * (np.abs(y - cleft) < 0.17))
    # a nostril in front of the eye
    return mix(head, (34, 30, 22), 0.75 * (np.abs(d - 3.6) < 0.25) * (np.abs(y - 10.0) < 0.25))


def paint_jaw(attrs):
    """Brassy at the lip and orange-red on the throat."""
    d, k = attrs[..., 2] / U + 50, attrs[..., 3]
    colour = ramp(k, [1.0, 1.4, 2.0, 2.7, 4.0], [(240, 196, 96), (255, 206, 82), (255, 176, 62), (255, 130, 54), (255, 116, 60)])
    colour = mix(colour, (196, 156, 74), 0.55 * step(4.2, 0.8, d) * step(3.2, 1.6, k))
    colour *= (1 + 0.06 * (noise(d * 0.6, k * 5, 6) - 0.5) - 0.20 * step(2.5, 1.5, d))[..., None]      # its blunt front gets more light than its sides
    return mix(colour, (124, 82, 40), 0.45 * (k < 1.12))


def paint_eye(attrs):
    """A brass iris with a dusky upper part, a thin bright ring and a large black pupil."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.4, 0.1, 0.55, 0.95], [(250, 208, 96), (240, 192, 74), (206, 164, 60), (142, 118, 50), (92, 80, 40)])
    colour = mix(colour, (92, 76, 38), 0.45 * step(0.78, 0.95, radius))
    colour = np.where(((radius > 0.56) & (radius < 0.66))[..., None], (255, 228, 138), colour)
    colour = np.where((radius <= 0.56)[..., None], (12, 12, 15), colour)
    colour = np.where((radius > 0.94)[..., None], (50, 44, 28), colour)
    rim = ramp(b, [-1.2, -0.4, 0.4, 1.2], [(240, 200, 84), (214, 180, 70), (156, 136, 54), (112, 100, 42)])
    colour = np.where((radius > 1.04)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.27), np.abs(b - 0.29)) < 0.12)[..., None], (250, 250, 244), colour)


THIN = 0.12   # half the thickness of a drawn ray


def cut(m, dip=0.03):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.0)


def rows_of_spots(m, count, size, first, last, seed, missing=0.12):
    """Spots on the skin between the rays, one behind the other along each of them; neighbours are shifted."""
    shift = paintkit.cell_random(m.cell, 0, seed) * 0.5 + 0.5 * (m.cell % 2)
    place = m.along * count + shift
    there = paintkit.cell_random(m.cell, np.floor(place), seed + 1) > missing
    return m.inside & there & (np.abs(place % 1 - 0.5) < size) & (np.abs(m.across - 0.5) < 0.38) & (m.along > first) & (m.along < last)


def paint_dorsal(m):
    """Orange with rows of black spots and a white to yellowish tip in front."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(206, 156, 66), (246, 158, 74), (252, 150, 78), (240, 136, 74)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.14 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, (188, 92, 40), 0.40 * (m.ray < THIN) * (m.cell >= 2))
    colour = mix(colour, INK, 0.86 * rows_of_spots(m, 4.2, 0.22, 0.04, 0.88, 51, 0.24) * (m.cell >= 1))
    colour = np.where(((m.ray < 0.22) & (m.cell + m.across < 1.5))[..., None], (196, 146, 72), colour)
    return mix(colour, (255, 240, 206), 0.88 * step(0.84, 0.90, m.along) * step(0.52, 0.34, m.position)), cut(m)


def paint_adipose(m):
    """Yellowish olive, fleshy, without rays, with a black edge and few spots."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(176, 156, 58), (226, 196, 82), (236, 204, 96)])
    for p, q, size in ((75.6, 16.2, 0.42), (77.0, 16.7, 0.36)):
        colour = mix(colour, INK, 0.85 * (np.hypot(m.p - p, m.q - q) < size))
    return mix(colour, INK, 0.88 * step(0.82, 0.90, m.along)), m.inside & (m.along <= 1.0)


def white_tip(colour, m, first, last):
    """The white edge at the tip of the front rays, which fades backwards, with a dusky line inside it."""
    colour = mix(colour, (150, 62, 30), 0.35 * step(first - 0.10, first - 0.03, m.along) * step(last, last - 0.2, m.position))
    return mix(colour, (248, 236, 214), 0.92 * step(first - 0.02, first + 0.04, m.along) * step(last, last - 0.2, m.position))


def paint_anal(m):
    """Orange-red, with a white front edge and tip."""
    colour = ramp(m.position, [0.0, 0.25, 0.6, 1.0], [(255, 132, 62), (255, 120, 54), (255, 130, 60), (246, 154, 78)])
    colour = mix(colour, (250, 190, 74), 0.45 * step(0.30, 0.0, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, 11) - 0.5))[..., None]
    colour = mix(colour, (196, 72, 28), 0.42 * (m.ray < THIN) * (m.cell >= 1))
    colour = white_tip(colour, m, 0.86, 0.75)
    return np.where(((m.ray < 0.22) & (m.cell + m.across < 1.4) & (m.inside | (m.p < ANAL_START + 6)))[..., None], (255, 240, 216), colour), cut(m)


def paint_paired(seed, warmth):
    """Pectoral and pelvic fins: golden at the root, orange beyond, the pelvic fins the more so and tipped with white."""
    def painter(m):
        colour = mix(ramp(m.along, [0.0, 0.18, 0.5, 1.0], [(228, 176, 62), (240, 164, 58), (242, 146, 56), (232, 140, 66)]),
                     ramp(m.along, [0.0, 0.18, 0.5, 1.0], [(236, 150, 56), (246, 122, 46), (250, 104, 40), (242, 116, 54)]), warmth)
        colour *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, seed) - 0.5) - 0.10 * step(0.10, 0.0, m.along))[..., None]
        colour = mix(colour, (170, 78, 30), 0.38 * (m.ray < THIN) * step(0.06, 0.2, m.along))
        if warmth > 0.9:
            colour = white_tip(colour, m, 0.90, 0.75)
        edge = (255, 244, 222) if warmth > 0.9 else (255, 196, 116)
        colour = np.where(((m.ray < 0.20) & (m.cell + m.across < 0.5) & (m.inside | (m.q > 0)))[..., None], edge, colour)
        # The sheet faces upwards and gets full light, unlike the flank beside it.
        return 0.86 * colour, cut(m)
    return painter


def paint_caudal(m):
    """Golden olive turning to orange, with rows of black spots along the rays all over it."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 0.92, 1.0], [(250, 212, 80), (240, 196, 80), (240, 178, 80), (232, 158, 78), (190, 124, 66)])
    outer = np.abs(m.position * 2 - 1)
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.20 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    colour = mix(colour, (170, 122, 54), 0.45 * step(0.90, 0.98, outer))
    return mix(colour, INK, 0.84 * rows_of_spots(m, 4.6, 0.22, 0.08, 0.95, 61, 0.26) * ((outer < 0.88) | (m.along < 0.84))), cut(m, 0.0)


def averaged(colour, alpha, source, size):
    """A part of the texture reduced by FAR_STEP, painted texels only, and which texels hold enough of them."""
    x, y = source
    w, h = (int(np.ceil(s / FAR_STEP)) for s in size)
    small, share = np.zeros((h, w, 3)), np.zeros((h, w))
    for row in range(h):
        for column in range(w):
            box = np.s_[y + row * FAR_STEP:y + (row + 1) * FAR_STEP, x + column * FAR_STEP:x + (column + 1) * FAR_STEP]
            share[row, column] = alpha[box].mean()
            if share[row, column] > 0:
                small[row, column] = colour[box][alpha[box]].mean(axis=0)
    return small, share


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[skin] = paint_skin(skin, skin_attrs)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (190, 132, 116)), ("gills", (92, 44, 40))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True

    ys, xs = np.nonzero(skin)
    x, y = LAYOUT["skin"]
    small, share = averaged(colour, skin, LAYOUT["skin"], (xs.max() + 1 - x, ys.max() + 1 - y))
    small, _ = paintkit.bleed(small, share > 0, 3)
    far = np.zeros_like(alpha)
    x, y = LAYOUT["far_skin"]
    h, w = share.shape
    far[y:y + h, x:x + w] = share > 0
    colour[y:y + h, x:x + w] = small
    alpha |= far

    colour, alpha = paintkit.bleed(colour, alpha, 2)
    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["dorsal"][1] - 2, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["caudal"][0]] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.66 + 0.32 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    painters = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "pelvic": paint_paired(12, 1.0), "caudal": paint_caudal, "pectoral": paint_paired(14, 0.35)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        place.p, place.q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(place)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
        if name in SPOTTED_FINS:
            small, share = averaged(fin_colour, fin_alpha & mask, LAYOUT[name], parts[name].size(DENSITY))
            x, y = LAYOUT[f"far_{name}"]
            h, w = share.shape
            colour[y:y + h, x:x + w], alpha[y:y + h, x:x + w] = small, share > 0.45
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_2", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_2", "position", (0, -sink, 0))


def animations():
    clips = {}

    # Holding its place: the pectoral fins scull in turn, the tail sways slowly, the fish breathes.
    idle = animkit.Clip(2.4, 36)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 2.0, 50), ("tail", 3.4, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 13 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (2.6 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * animkit.sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising against the current: two even beats a second with the rear third, while the front stays calm.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 5.5, 45), ("tail", 10.5, 100), ("caudal_fin", 13.0, 160)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (7 + 4 * animkit.sine(phase, 1, l)), s * 3 * animkit.sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold_dorsal(swim, 6, 0.0)
    clips["swim"] = swim

    # Fleeing: the same wave, faster and wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 10.0, 45), ("tail", 16.0, 100), ("caudal_fin", 19.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 13, sign * 8))
    fold_dorsal(dart, 34, 0.03)
    dart.hold("anal_fin", "position", (0, 0.035, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.32 + 0.23 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop
    return clips


def all_faces(model):
    return model.faces() + [face for mesh in model.far.values() for face in mesh.faces]


def layout_picture(model):
    """Every part in its own colour, with a grid of 8 texels: shows the layout and any stretching."""
    faces = all_faces(model)
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    grid = 0.75 + 0.25 * (((xs // 8) + (ys // 8)) % 2)
    for index, name in enumerate(sorted({face.island for face in faces})):
        mask = paintkit.coverage([f for f in faces if f.island == name], WIDTH, HEIGHT) > 0
        colour[mask] = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55]) * grid[mask][:, None]
        alpha |= mask
    return colour, alpha


def check_layout(model):
    faces = all_faces(model)
    count = paintkit.coverage(faces, WIDTH, HEIGHT)
    for face in faces:
        uvs = np.asarray(face.uvs)
        assert uvs.min() >= 0 and uvs[:, 0].max() <= WIDTH and uvs[:, 1].max() <= HEIGHT, f"{face.island} leaves the texture"
    assert count.max() <= 1, f"{int((count > 1).sum())} texels are claimed by two parts"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in all_faces(fish)}):
            every = np.concatenate([face.uvs for face in all_faces(fish) if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
