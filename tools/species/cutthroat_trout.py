"""Cutthroat trout (Oncorhynchus clarkii) in the look of the Yellowstone cutthroat: model, texture and animations.

    python tools/species/cutthroat_trout.py            writes the asset files
    python tools/species/cutthroat_trout.py --layout   writes a texture that shows the layout instead

An adult of 32 cm total length at real size: 16 units to the block, so 5.12 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. Measured on photographs of Yellowstone cutthroats lying exactly
on their side: head 21 % of the total length with the jaw reaching to its middle, well behind the eye;
greatest depth 21 % in front of the dorsal fin, under an arched back and over a nearly straight belly;
tail stalk 9 %, dorsal fin from 46 to 57 %, anal fin from 66 to 76 %, tail slightly forked.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "cutthroat_trout"
WIDTH, HEIGHT = 512, 256
DENSITY = 90        # texels per unit: a texel is about 0.7 mm of fish
EYE_DENSITY = 150
FAR_STEP = 4        # the picture seen from afar holds one texel for so many of these, each way
LENGTH = 5.12


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.74, 1.076, 0.300, 0.285),
    (1.10, 1.176, 0.243, 0.308),
    (1.50, 1.246, 0.211, 0.322),
    (1.95, 1.280, 0.200, 0.326),
    (2.36, 1.272, 0.204, 0.316),
    (2.72, 1.226, 0.226, 0.294),
    (3.02, 1.170, 0.262, 0.264),
    (3.50, 1.078, 0.352, 0.206),
    (3.97, 0.984, 0.462, 0.144),
    (4.20, 0.956, 0.488, 0.114),
    (4.44, 0.956, 0.484, 0.076),
    (4.66, 0.956, 0.484, 0.048),
])
JOINTS = (3.02, 3.97, 4.44)       # body | rear | tail | caudal fin
AXIS = 0.720                      # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. The upper flank leans back
# enough to catch light from above, so that the gold of the flank shines.
BODY_SHAPE = [(0.35, 0.026), (0.66, 0.108), (0.875, 0.260), (1.00, 0.54), (0.935, 0.760), (0.60, 0.94)]
TAIL_SHAPE = [(0.42, 0.040), (0.75, 0.150), (0.93, 0.310), (1.00, 0.50), (0.93, 0.70), (0.60, 0.90)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Point 3 is the edge of the
# skull over the eye; between points 3 and 4 lies the flat that carries the eye, between 4 and 5 the
# upper jaw bone. It is long in this species and ends well behind the eye.
HEAD = [
    # tip of the snout
    [(0.000, 0.000, 0.716), (0.004, 0.042, 0.712), (0.014, 0.074, 0.698), (0.030, 0.093, 0.675), (0.042, 0.101, 0.651), (0.042, 0.098, 0.622),
     (0.022, 0.052, 0.620), (0.010, 0.000, 0.620)],
    [(0.072, 0.000, 0.806), (0.074, 0.067, 0.800), (0.082, 0.117, 0.774), (0.094, 0.144, 0.733), (0.104, 0.156, 0.672), (0.104, 0.152, 0.603),
     (0.104, 0.078, 0.601), (0.104, 0.000, 0.601)],
    # in front of the eye, and the corner of the mouth, whose last points are the lower jaw
    [(0.185, 0.000, 0.892), (0.185, 0.088, 0.885), (0.185, 0.150, 0.853), (0.187, 0.183, 0.796), (0.190, 0.209, 0.640), (0.190, 0.204, 0.577),
     (0.190, 0.106, 0.574), (0.190, 0.000, 0.574)],
    [(0.540, 0.000, 1.030), (0.540, 0.110, 1.021), (0.540, 0.192, 0.978), (0.542, 0.234, 0.892), (0.545, 0.268, 0.545), (0.545, 0.260, 0.470),
     (0.545, 0.196, 0.378), (0.545, 0.000, 0.342)],
    # edge of the preopercle, sweeping forward to the throat
    [(0.755, 0.000, 1.088), (0.755, 0.130, 1.077), (0.763, 0.234, 1.026), (0.782, 0.284, 0.915), (0.792, 0.306, 0.690), (0.772, 0.298, 0.500),
     (0.710, 0.214, 0.345), (0.650, 0.000, 0.312)],
    # rear edge of the gill cover
    [(0.985, 0.000, 1.147), (0.990, 0.142, 1.136), (1.012, 0.248, 1.082), (1.060, 0.308, 0.962), (1.100, 0.330, 0.716), (1.066, 0.318, 0.500),
     (0.945, 0.212, 0.296), (0.850, 0.000, 0.278)],
]
STEP = (0.0, 0.0, 0.010, 0.024, 0.032, 0.030, 0.014, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, [0.042, 0.104, 0.190, 0.545], [0.622, 0.603, 0.577, 0.470])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lip, side, lower side and lower edge of the lower jaw; at the corner of the mouth they meet the head.
    Between the two sides lies the fold with the red slash, steep enough to be seen from beside the fish."""
    w = scale * np.interp(d, [0.042, 0.104, 0.190, 0.545], [0.098, 0.152, 0.204, 0.260])
    m, b = mouth(d), np.interp(d, [0.042, 0.104, 0.190, 0.545], [0.552, 0.508, 0.462, 0.342])
    return [(w, m, z(d)), (0.94 * w, b + 0.54 * (m - b), z(d)), (0.77 * w, b + 0.09 * (m - b), z(d)), (0, b, z(d))]


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.005, 0)], axis=1)
    # the flesh of the tail stalk ends in a blunt, rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.04, 0.08, 0.13, 0.17, 0.185, 0.16, 0.11, 0.05)
    return [
        *head,
        shoulder,
        section([1.44, 1.44, 1.45, 1.47, 1.49, 1.47, 1.40, 1.34], BODY_SHAPE),
        section(1.92, BODY_SHAPE),
        section(2.36, BODY_SHAPE),
        section(2.72, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.50, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 5, 11, 13, 14
EYE = dict(d=0.312, y=0.728, radius=0.092)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.24    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (426, 2), "eye": (426, 118), "jaw": (426, 162), "mouth": (480, 118), "gills": (488, 118),
          "dorsal": (2, 160), "anal": (102, 160), "pectoral": (176, 160), "pelvic": (246, 160), "adipose": (426, 218),
          "far_skin": (306, 160), "far_caudal": (404, 206), "far_dorsal": (306, 208)}
SPOTTED_FINS = {"caudal": "caudal_fin", "dorsal": "dorsal_fin_2"}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 2.36, 2.94
ANAL_START, ANAL_END = 3.40, 3.90
ADIPOSE_START, ADIPOSE_END = 3.77, 3.93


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
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.035], np.linspace(DORSAL_START + 0.075, DORSAL_END, 10)])
    dorsal = lean(bases, [0.18, 0.35, 0.480, 0.490, 0.462, 0.424, 0.386, 0.350, 0.320, 0.294, 0.272, 0.254],
                  np.interp(np.arange(12), [0, 2, 11], [40, 44, 60]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.03], np.linspace(ANAL_START + 0.065, ANAL_END, 9)])
    anal = lean(bases, [0.16, 0.32, 0.450, 0.470, 0.452, 0.412, 0.366, 0.322, 0.286, 0.256, 0.236],
                np.interp(np.arange(11), [0, 2, 10], [38, 41, 58]), down=True)
    # The adipose fin: a fleshy lobe, narrow at its foot and rounded behind.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (3.830, 1.070)), (foot(3.800), (3.895, 1.112)), (foot(3.835), (3.970, 1.132)),
               (foot(3.870), (4.042, 1.116)), (foot(3.900), (4.066, 1.066)), (foot(ADIPOSE_END), (4.020, 1.016))]

    # Tail fin: broad and slightly forked, its lobes barely pointed.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [4.996, 5.006, 5.030, 5.064, 5.104, LENGTH, 5.030])
    wide = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [0, 0.092, 0.196, 0.310, 0.424, 0.476, 0.500]) * np.where(spread < 0, 0.99, 1.01)
    caudal = [((4.455 + 0.05 * (1 - s), AXIS + 0.212 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.22, 0.32, 0.42, 0.51, 0.585, 0.605, 0.55])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -11, 3]))
        base = np.array([0.02 * t, 0.062 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [0.25, 0.34, 0.42, 0.465, 0.47, 0.41])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -8, 9]))
        pelvic.append(((0.0, 0.052 * t), (length * np.cos(angle), 0.052 * t + length * np.sin(angle))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 6, 11]),
        "anal": Fin(anal, [0, 2, 5, 10]),
        "adipose": Fin(adipose, [0, 2, 5], embed=0.04),
        "caudal": Fin(caudal, [0, 3, 7, 13, 17, 20], embed=0.09),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], embed=0.06),
        "pelvic": Fin(pelvic, [0, 3, 9], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.226, 0.372, z(1.050)])
PECTORAL_ALONG = unit([0.40, -0.20, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.122, 0.272, z(2.500)])
PELVIC_ALONG = unit([0.32, -0.32, 0.89])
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
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.74, 0))
    body = model.bone("body", "root", (0, 0.74, z(1.90)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.462, z(0.565)))
    # The single dorsal fin stands on the front part of the body, before the joint to the rear.
    model.bone("dorsal_fin_2", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
    model.bone("adipose_fin", "rear", (0, float(top(ADIPOSE_START)), z(ADIPOSE_START)))
    model.bone("anal_fin", "rear", (0, float(bot(ANAL_START)), z(ANAL_START)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = unrolled(rings(), DENSITY)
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
        sleeve = Loft([(ring - centre) * (0.72, 0.90, 1) + centre - (0, 0, 0.03 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # The scales of the tail end in tongues with gaps between them; this wall keeps the view from behind closed.
    ring, flat, girth = loft.rings[FIRST_CAUDAL], loft.flat[FIRST_CAUDAL], loft.girth[FIRST_CAUDAL]
    for k in range(POINTS - 1):
        corners = [(k, 1), (k + 1, 1), (k + 1, -1), (k, -1)]
        caudal.add([ring[j] * (side, 1, 1) for j, side in corners], [flat[j] + corner for j, _ in corners], outward=(0, 0, 1),
                   island="skin", attrs=[(*ring[j], j, FIRST_CAUDAL, girth[j]) for j, _ in corners], mirrored=True)

    # Lower jaw: a wedge of its own, so that the mouth can open.
    def jaw_ring(d, scale=1.0, tongue=0.02):
        lip, *below = chin_points(d, scale)
        ring = np.array([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] - 0.003, z(d)), *below])
        ring[:, 2] -= np.interp(d, [0.042, 0.2], [0.030, 0.0]) * (1 - ring[:, 0] / lip[0])   # round when seen from above
        return ring
    chin = Loft([jaw_ring(0.046, 0.95, tongue=0.003), jaw_ring(0.112, 0.98), jaw_ring(0.190, 0.99), jaw_ring(0.560, 1.02) - (0, 0.004, 0)], DENSITY, anchor=1)
    for flat in chin.flat:
        flat[:, 1] -= flat[1, 1]
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([mouth(p[2] + LENGTH / 2) for p in points])) - 0.02, np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2, 3], [0, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][:, 0].max() + 2, 0) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    far_eye = add_eyes(body, loft)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal", "dorsal_fin_2"), ("adipose", "adipose_fin"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    # The spots are smaller than a screen pixel from afar and would flicker there. The simple skin and
    # the spotted fins therefore show a coarse picture of their own, in which the spots are averaged out.
    small = unrolled(rings(), DENSITY / FAR_STEP)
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
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((CORNER_RING - 1, 3), (CORNER_RING, 3), (CORNER_RING, 4), (CORNER_RING - 1, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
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

    foot, rim, dome = circle(SOCKET, -0.008), circle(EYE_RIM, 0.012), circle(0.66, 0.030)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.03)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the back (0) round to the belly (1). Painted much lighter than the living fish looks, because a
# flank that faces east or west shows only half of it.
BACK_TO_BELLY = ([0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.62, 0.74, 0.86, 1.00],
                 [(84, 68, 32), (102, 82, 38), (138, 112, 50), (184, 148, 66), (230, 190, 94), (255, 222, 120), (255, 230, 122), (255, 224, 100), (255, 222, 108), (255, 238, 180)])
BLUSH = (255, 172, 124)         # a breath of rose along the middle of the flank, never a band
GILL_COVER = (255, 96, 58)      # the orange-red patch on the gill cover
SLASH = (255, 98, 54)           # the mark that gives the species its name
INK = (34, 26, 16)              # the spots
BLUSH_MIDDLE = ([0.70, 1.20, 2.00, 3.00, 4.00, 4.70], [0.735, 0.755, 0.760, 0.742, 0.726, 0.720])

# Spots as they are stamped into the texture: how black each texel is. Soft corners make them round.
STAMPS = [np.array(stamp) for stamp in (
    [[0.85], [0.60]],
    [[0.75, 0.80]],
    [[0.80, 0.70], [0.75, 0.55]],
    [[0.85, 0.80], [0.90, 0.85], [0.40, 0.60]],
    [[0.40, 0.80, 0.70], [0.75, 0.95, 0.55]],
    [[0.50, 0.90, 0.60], [0.90, 1.00, 0.90], [0.60, 0.90, 0.35]],
    [[0.70, 0.95, 0.45], [0.95, 1.00, 0.85], [0.35, 0.80, 0.60]],
    [[0.35, 0.85, 0.80, 0.25], [0.85, 1.00, 1.00, 0.75], [0.60, 0.95, 0.90, 0.45]],
    [[0.40, 0.85, 0.45], [0.90, 1.00, 0.90], [0.85, 1.00, 0.85], [0.35, 0.75, 0.40]])]


def spots(mask, d, y, t):
    """How black the spots make each texel. They are strewn over a grid whose every cell holds one at a
    random place. In front there are few and only above the middle; towards the tail they become large and
    crowded and reach down to the belly."""
    ink = np.zeros((HEIGHT, WIDTH))
    size = 7
    for row in range(HEIGHT // size + 1):
        for column in range(WIDTH // size + 1):
            chance, across, down, kind = (float(paintkit.cell_random(column, row, seed)) for seed in (141, 142, 143, 144))
            px = int(size * (column + 0.5 * (row % 2)) + across * (size - 2.4))
            py = int(size * row + down * (size - 2.4))
            if not (0 <= px < WIDTH - 4 and 0 <= py < HEIGHT - 4 and mask[py, px]):
                continue
            at, girth = d[py, px], t[py, px]
            back = float(step(1.9, 3.9, at))           # how much this place belongs to the tail
            if at < 1.10:                              # the head bears a few on its top
                share = 0.30 * float(step(0.86, 0.94, y[py, px])) * float(step(0.35, 0.60, at))
            else:
                share = (0.40 + 0.56 * back) * float(step(0.64 + 0.34 * back, 0.36 + 0.42 * back, girth))
            if chance >= share:
                continue
            stamp = STAMPS[int(np.clip(1.6 + kind * 3.2 + 3.4 * back, 0, len(STAMPS) - 1))]
            h, w = stamp.shape
            ink[py:py + h, px:px + w] = np.maximum(ink[py:py + h, px:px + w], stamp)
    return ink


def slash(d, y):
    """How red the slash is behind the corner of the mouth, where it runs out under the cheek; `paint_jaw` paints the rest."""
    centre, half = np.interp(d, [0.54, 0.80], [0.400, 0.352]), np.interp(d, [0.54, 0.70, 0.84], [0.040, 0.032, 0.0])
    return step(half + 0.008, half - 0.004, np.abs(y - centre)) * (d > 0.5) * (d < 0.84)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(t + 0.035 * (noise(d * 3.0, t * 6, 21) - 0.5), *BACK_TO_BELLY)

    # Scales are only a few texels long here: rows of slightly lighter and darker ones, no more.
    line = ys // 3
    scale = (xs + 2 * (line % 2)) // 4
    shimmer = 0.6 * (paintkit.cell_random(scale, line, 23) - 0.5) + 0.4 * ((line % 2) - 0.5) - 0.35 * ((xs + 2 * (line % 2)) % 4 == 3)
    colour *= (1 + 0.080 * shimmer * step(0.97, 0.80, t) * step(0.10, 0.30, t) + 0.06 * (noise(d * 6, t * 9, 1) - 0.5))[..., None]

    # A blush along the lateral line, and warmer orange low on the flank between the paired fins.
    off = (y - np.interp(d, *BLUSH_MIDDLE) - 0.04 * (noise(d * 2.1, 0 * d, 24) - 0.5)) / 0.085
    colour = mix(colour, BLUSH, 0.42 * np.exp(-off ** 2) * np.interp(d, [1.0, 1.4, 3.0, 4.2], [0.6, 1.0, 0.8, 0.0]) * (0.7 + 0.6 * noise(d * 4, y * 14, 22)))
    colour = mix(colour, (255, 176, 58), 0.42 * step(0.66, 0.80, t) * step(0.99, 0.86, t) * np.interp(d, [1.0, 1.5, 3.2, 3.9], [0.4, 1.0, 1.0, 0.2]))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 0.82, 0.92, 1.0], [0.86, 0.94, 1.0, 1.03, 1.02, 0.98, 0.93, 0.97, 1.0])[..., None]
    # The belly facet gets less light than the flank above it: darkening towards their edge hides the step.
    colour *= np.interp(k, [4.25, 4.97, 5.03], [1.0, 0.87, 1.0])[..., None]
    colour *= (1 - 0.07 * (ring > FIRST_CAUDAL) * (t > 0.3))[..., None]     # the flesh turns towards the light where it ends
    # shadow behind the gill cover, and a dark line where the fins stand on the body
    colour *= (1 - 0.36 * step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 6.4))[..., None]
    colour *= (1 - 0.12 * (t < 0.014) * (d > DORSAL_START) * (d < DORSAL_END))[..., None]
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)
    colour = mix(colour, SLASH, slash(d, y) * (ring <= GILL_RING))
    return mix(colour, INK, 0.92 * spots(mask, d, y, t))


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: an olive-bronze crown, a golden cheek and the orange-red gill cover."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 10, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), [0.0, 1.0, 2.0, 2.8, 3.3, 3.8, 4.4, 5.2, 7.0],
                [(86, 69, 32), (104, 84, 38), (134, 109, 47), (176, 143, 60), (218, 182, 74), (248, 208, 84), (255, 220, 92), (255, 224, 106), (255, 234, 164)])
    head = mix(head, (104, 86, 40), 0.55 * step(0.22, 0.02, d) * (y > mouth(d) + 0.035))     # the darker snout
    head *= (1 + 0.09 * (fleck - 0.5))[..., None]

    # The patch fills the plate of the gill cover; above it and on the cheek the gold turns to orange.
    behind = ring > PREOPERCLE
    head = mix(head, (255, 186, 56), 0.70 * np.exp(-((d - 0.80) / 0.20) ** 2 - ((y - 0.80) / 0.20) ** 2))
    reach = np.hypot((d - 0.945) / 0.175, (y - 0.655 + 0.30 * (d - 0.945)) / 0.215) + 0.22 * (noise(block(d) * 9, block(y) * 9, 5) - 0.5)
    patch = step(1.12, 0.72, reach) * np.where(behind, 1.0, 0.55)
    head = mix(head, GILL_COVER, patch * (0.92 + 0.22 * (noise(block(d) * 8, block(y) * 9, 4) - 0.5)))
    # Relief: the edge of the preopercle with its crease, light on the plate behind it.
    width = np.where(behind, ring - PREOPERCLE, (PREOPERCLE - ring) * 0.95) * 0.34      # about units from that edge
    sides = (k > 2.4) * (k < 6.6)
    head *= (1 - 0.16 * sides * ~behind * step(0.070, 0.0, width))[..., None]
    head = mix(head, (255, 214, 190), 0.34 * sides * behind * step(0.012, 0.026, width) * step(0.080, 0.036, width))
    head = mix(head, (132, 62, 34), 0.50 * sides * behind * (width < 0.012))
    seam, _ = paintkit.polyline_distance(d, y, [(0.79, 0.520), (0.92, 0.468), (1.06, 0.470)])
    head = mix(head, (152, 98, 50), 0.45 * (seam < 0.0075) * sides)
    # pale skin along the free edge of the gill cover
    head = mix(head, (246, 190, 128), 0.45 * (ring > GILL_RING - 0.07) * (k > 2.6) * (k < 6.6))
    head = mix(head, (150, 78, 44), 0.36 * (np.abs(ring - GILL_RING + 0.095) < 0.025) * (k > 2.8) * (k < 6.4))

    # The upper jaw bone: a long pale plate from the snout to well behind the eye, dark above and below.
    cleft = mouth(d)
    upper = np.interp(d, [0.04, 0.12, 0.25, 0.46, 0.57, 0.60], [0.026, 0.034, 0.046, 0.062, 0.040, 0.0])
    plate = (y > cleft - 0.010) & (y < cleft + upper) & (d < 0.60)
    fold = ~plate & (y > cleft - 0.024) & (y < cleft + upper + 0.014) & (d < 0.615) & (d > 0.03)
    head = mix(head, (232, 196, 118), 0.80 * plate)
    head = mix(head, (110, 80, 34), 0.60 * fold)
    head = mix(head, (70, 44, 28), 0.80 * (d < 0.56) * (np.abs(y - cleft) < 0.0085))
    # a nostril in front of the eye
    return mix(head, (34, 30, 22), 0.80 * (np.abs(d - 0.150) < 0.012) * (np.abs(y - 0.764) < 0.012))


def paint_jaw(attrs):
    """Golden like the cheek, with the red slash in the fold along its lower side."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0, 4.0], [(236, 200, 112), (248, 212, 104), (255, 220, 104), (255, 230, 150), (255, 240, 190)])
    colour = mix(colour, (190, 156, 84), 0.55 * step(0.22, 0.04, d) * step(3.2, 1.6, k))
    colour *= (1 + 0.06 * (noise(d * 12, k * 5, 6) - 0.5) - 0.22 * step(0.13, 0.08, d))[..., None]      # its blunt front gets more light than its sides
    upper = np.interp(d, [0.16, 0.26, 0.56], [2.55, 2.00, 1.86])
    lower = np.interp(d, [0.16, 0.26, 0.56], [2.55, 3.05, 3.10])
    colour = mix(colour, (176, 84, 32), 0.55 * (k > upper - 0.10) * (k < upper) * (d > 0.18))
    colour = mix(colour, SLASH, (k > upper) * (k < lower) * (d > 0.16))
    return mix(colour, (120, 84, 44), 0.45 * (k < 1.12))


def paint_eye(attrs):
    """A brass iris with a darker upper part, a thin bright ring and a large black pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.4, 0.1, 0.55, 0.95], [(246, 212, 112), (238, 196, 84), (218, 172, 66), (170, 132, 52), (118, 92, 40)])
    colour = mix(colour, (104, 82, 42), 0.45 * step(0.78, 0.95, radius))
    colour = np.where(((radius > 0.52) & (radius < 0.61))[..., None], (252, 230, 158), colour)
    colour = np.where((radius <= 0.52)[..., None], (12, 12, 15), colour)
    colour = np.where((radius > 0.95)[..., None], (52, 44, 30), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.2], [(236, 198, 96), (216, 178, 80), (164, 136, 58), (116, 96, 42)])
    colour = np.where((radius > 1.05)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.026), np.abs(b - 0.028)) < 0.0105)[..., None], (250, 250, 244), colour)


THIN = 0.0062   # half the thickness of a drawn ray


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
    """Golden olive with rows of round black spots and a warm tip in front."""
    colour = ramp(m.along, [0.0, 0.4, 0.8, 1.0], [(168, 138, 60), (204, 168, 78), (216, 172, 86), (208, 148, 78)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.16 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, (124, 98, 42), 0.45 * (m.ray < THIN) * (m.cell >= 2))
    colour = mix(colour, INK, 0.84 * rows_of_spots(m, 3.9, 0.23, 0.04, 0.92, 51, 0.30) * (m.cell >= 1))
    colour = np.where(((m.ray < 0.011) & (m.cell + m.across < 1.5))[..., None], (166, 132, 58), colour)
    return mix(colour, (250, 196, 124), 0.70 * step(0.88, 0.95, m.along) * step(0.45, 0.25, m.position)), cut(m)


def paint_adipose(m):
    """Golden olive, fleshy, without rays, with round spots."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(170, 138, 58), (212, 174, 78), (222, 178, 84)])
    for p, q, size in ((3.900, 1.062, 0.024), (3.968, 1.092, 0.022), (3.985, 1.036, 0.024), (4.034, 1.078, 0.017)):
        colour = mix(colour, INK, 0.85 * (np.hypot(m.p - p, m.q - q) < size))
    return colour, m.inside & (m.along <= 1.0)


def paint_anal(m):
    """Orange over gold, with a pale front edge."""
    colour = ramp(m.position, [0.0, 0.25, 0.6, 1.0], [(255, 148, 72), (252, 134, 60), (244, 142, 66), (232, 158, 76)])
    colour = mix(colour, (222, 172, 76), 0.45 * step(0.35, 0.0, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, 11) - 0.5))[..., None]
    colour = mix(colour, (186, 78, 28), 0.42 * (m.ray < THIN) * (m.cell >= 1))
    return np.where(((m.ray < 0.011) & (m.cell + m.across < 1.4) & (m.inside | (m.p < ANAL_START + 0.3)))[..., None], (255, 206, 142), colour), cut(m)


def paint_paired(seed, warmth):
    """Pectoral and pelvic fins: golden at the root, orange beyond, the pelvic fins the more so."""
    def painter(m):
        colour = mix(ramp(m.along, [0.0, 0.18, 0.5, 1.0], [(196, 154, 66), (212, 156, 66), (218, 148, 70), (210, 144, 78)]),
                     ramp(m.along, [0.0, 0.18, 0.5, 1.0], [(214, 146, 58), (236, 122, 44), (244, 108, 38), (238, 122, 56)]), warmth)
        colour *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, seed) - 0.5) - 0.10 * step(0.10, 0.0, m.along))[..., None]
        colour = mix(colour, (160, 78, 30), 0.38 * (m.ray < THIN) * step(0.06, 0.2, m.along))
        colour = np.where(((m.ray < 0.010) & (m.cell + m.across < 0.5) & (m.inside | (m.q > 0)))[..., None], (246, 186, 116), colour)
        # The sheet faces upwards and gets full light, unlike the flank beside it.
        return 0.86 * colour, cut(m)
    return painter


def paint_caudal(m):
    """Golden olive with rows of black spots along the rays all over it, and a dusky orange rear edge."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 0.92, 1.0], [(232, 196, 96), (226, 186, 90), (220, 172, 86), (202, 140, 74), (156, 104, 56)])
    outer = np.abs(m.position * 2 - 1)
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.22 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    colour = mix(colour, (140, 104, 48), 0.45 * step(0.90, 0.98, outer))
    return mix(colour, INK, 0.82 * rows_of_spots(m, 4.8, 0.23, 0.08, 0.95, 61, 0.34) * ((outer < 0.88) | (m.along < 0.84))), cut(m, 0.0)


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
    idle = animkit.Clip(2.8, 42)
    animkit.yaw_wave(idle, [("body", 0.6, 0), ("rear", 2.0, 50), ("tail", 3.4, 100), ("caudal_fin", 5.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-10 + 13 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 2, l), 0, s * (-4 + 4 * animkit.sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (2.6 * max(0.0, animkit.sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * animkit.sine(phase, 1, 30), 0))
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
    fold_dorsal(dart, 34, 0.04)
    dart.hold("anal_fin", "position", (0, 0.05, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.41 + 0.34 * max(0.0, -curl(phase)), 0))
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
