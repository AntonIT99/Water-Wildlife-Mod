"""Brown trout (Salmo trutta), the form that stays in its stream: model, texture and animations.

    python tools/species/brown_trout.py            writes the asset files, with a second texture for the young
    python tools/species/brown_trout.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Outline and fins are measured on photographs of a living
fish from the side and of three others laid flat: head 21 % of the total length, greatest depth 22.5 %
just in front of the dorsal fin, tail stalk 10 %, dorsal fin from 43 to 55 %, adipose fin at 73 %. The
jaw is that of an ordinary adult, not the hook of an old male.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "brown_trout"
WIDTH, HEIGHT = 512, 256
DENSITY = 84        # texels per unit: a texel is about 0.7 mm of fish
EYE_DENSITY = 150
FAR_STEP = 4        # the picture seen from afar holds one texel for so many of these, each way
LENGTH = 5.6


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.80, 1.255, 0.395, 0.318),
    (1.16, 1.345, 0.290, 0.342),
    (1.57, 1.412, 0.225, 0.360),
    (2.00, 1.450, 0.200, 0.366),
    (2.42, 1.454, 0.206, 0.356),
    (2.85, 1.412, 0.240, 0.332),
    (3.30, 1.342, 0.302, 0.290),
    (3.80, 1.254, 0.408, 0.228),
    (4.32, 1.164, 0.558, 0.166),
    (4.60, 1.144, 0.590, 0.134),
    (4.86, 1.152, 0.588, 0.086),
    (5.10, 1.152, 0.588, 0.050),
])
JOINTS = (3.30, 4.32, 4.86)       # body | rear | tail | caudal fin
AXIS = 0.870                      # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.37, 0.028), (0.69, 0.112), (0.890, 0.265), (1.00, 0.52), (0.925, 0.735), (0.58, 0.93)]
TAIL_SHAPE = [(0.42, 0.040), (0.75, 0.150), (0.93, 0.310), (1.00, 0.50), (0.93, 0.70), (0.60, 0.90)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Point 3 is the edge of the
# skull over the eye; between points 3 and 4 lies the flat that carries the eye, between 4 and 5 the
# upper jaw bone, which reaches beyond the rear edge of the eye. The snout is blunt and broad.
HEAD = [
    # tip of the snout
    [(0.000, 0.000, 0.868), (0.004, 0.060, 0.863), (0.014, 0.106, 0.842), (0.028, 0.132, 0.808), (0.040, 0.140, 0.770), (0.040, 0.134, 0.733),
     (0.022, 0.068, 0.731), (0.010, 0.000, 0.731)],
    [(0.072, 0.000, 0.966), (0.074, 0.086, 0.959), (0.082, 0.150, 0.928), (0.096, 0.184, 0.876), (0.108, 0.198, 0.796), (0.108, 0.192, 0.720),
     (0.108, 0.096, 0.718), (0.108, 0.000, 0.718)],
    # front and rear edge of the eye; the second is the corner of the mouth, whose last points are the lower jaw
    [(0.250, 0.000, 1.070), (0.250, 0.110, 1.062), (0.250, 0.184, 1.028), (0.252, 0.224, 0.966), (0.258, 0.252, 0.768), (0.258, 0.246, 0.686),
     (0.258, 0.125, 0.683), (0.258, 0.000, 0.683)],
    [(0.560, 0.000, 1.184), (0.560, 0.128, 1.174), (0.560, 0.216, 1.130), (0.562, 0.264, 1.045), (0.574, 0.306, 0.706), (0.600, 0.297, 0.608),
     (0.600, 0.238, 0.497), (0.600, 0.000, 0.448)],
    # edge of the preopercle, sweeping forward to the throat
    [(0.820, 0.000, 1.262), (0.820, 0.150, 1.251), (0.830, 0.262, 1.200), (0.846, 0.316, 1.088), (0.856, 0.342, 0.840), (0.832, 0.330, 0.618),
     (0.750, 0.246, 0.442), (0.690, 0.000, 0.420)],
    # rear edge of the gill cover
    [(1.060, 0.000, 1.322), (1.065, 0.160, 1.310), (1.090, 0.278, 1.254), (1.140, 0.342, 1.126), (1.196, 0.366, 0.860), (1.160, 0.352, 0.606),
     (1.010, 0.238, 0.376), (0.900, 0.000, 0.364)],
]
STEP = (0.0, 0.0, 0.010, 0.024, 0.032, 0.030, 0.014, 0.0)  # how far the gill cover stands out from the shoulder
JAW_LINE = [0.040, 0.108, 0.258, 0.600]     # d of the points that shape both jaws


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, JAW_LINE, [0.733, 0.720, 0.686, 0.608])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lip, side and lower edge of the lower jaw; at the corner of the mouth they meet the head."""
    w = scale * np.interp(d, JAW_LINE, [0.134, 0.192, 0.246, 0.297])
    m, b = mouth(d), np.interp(d, JAW_LINE, [0.644, 0.600, 0.548, 0.448])
    return [(w, m, z(d)), (0.80 * w, b + 0.31 * (m - b), z(d)), (0, b, z(d))]


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.005, 0)], axis=1)
    # the flesh of the tail stalk ends in a blunt, rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.04, 0.09, 0.15, 0.19, 0.205, 0.18, 0.12, 0.05)
    return [
        *head,
        shoulder,
        section([1.55, 1.55, 1.56, 1.58, 1.60, 1.58, 1.50, 1.44], BODY_SHAPE),
        section(2.00, BODY_SHAPE),
        section(2.42, BODY_SHAPE),
        section(2.85, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.80, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 5, 11, 13, 14
EYE = dict(d=0.405, y=0.884, radius=0.103)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.22    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (434, 2), "eye": (434, 112), "jaw": (434, 158), "mouth": (480, 112), "gills": (488, 112),
          "dorsal": (2, 162), "anal": (92, 162), "pectoral": (164, 162), "pelvic": (237, 162), "adipose": (434, 216),
          "far_skin": (300, 162), "far_caudal": (410, 162), "far_dorsal": (300, 204)}
COARSE_FINS = {"caudal": "caudal_fin", "dorsal": "dorsal_fin_2"}     # fins whose spots or rays would flicker from afar
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 2.40, 3.08
ANAL_START, ANAL_END = 3.76, 4.21
ADIPOSE_START, ADIPOSE_END = 4.03, 4.25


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
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.04], np.linspace(DORSAL_START + 0.085, DORSAL_END, 11)])
    dorsal = lean(bases, [0.18, 0.35, 0.485, 0.525, 0.530, 0.515, 0.490, 0.462, 0.432, 0.402, 0.374, 0.346, 0.316],
                  np.interp(np.arange(13), [0, 2, 12], [40, 43, 60]))
    # The anal fin is deep and rounded, not pointed.
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.03], np.linspace(ANAL_START + 0.065, ANAL_END, 9)])
    anal = lean(bases, [0.16, 0.32, 0.440, 0.475, 0.480, 0.462, 0.430, 0.390, 0.345, 0.300, 0.255],
                np.interp(np.arange(11), [0, 2, 10], [36, 39, 60]), down=True)
    # The adipose fin: a large fleshy lobe, narrower at its foot and rounded behind.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (4.110, 1.292)), (foot(4.085), (4.205, 1.352)), (foot(4.130), (4.305, 1.374)),
               (foot(4.175), (4.395, 1.350)), (foot(4.215), (4.430, 1.288)), (foot(ADIPOSE_END), (4.385, 1.226))]

    # Tail fin: broad and cut off almost square, with hardly a notch and blunt corners.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [5.562, 5.566, 5.576, 5.590, LENGTH, 5.580, 5.450])
    wide = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [0, 0.102, 0.208, 0.318, 0.424, 0.472, 0.490])
    caudal = [((4.875 + 0.05 * (1 - s), AXIS + 0.246 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.28, 0.40, 0.52, 0.61, 0.665, 0.670, 0.600])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-32, -12, 3]))
        base = np.array([0.02 * t, 0.066 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [0.30, 0.41, 0.485, 0.52, 0.51, 0.44])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-31, -8, 9]))
        pelvic.append(((0.0, 0.054 * t), (length * np.cos(angle), 0.054 * t + length * np.sin(angle))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 6, 12]),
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
PECTORAL_ORIGIN = np.array([0.252, 0.440, z(1.140)])
PECTORAL_ALONG = unit([0.42, -0.20, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.140, 0.300, z(2.660)])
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
    model.bone("root", None, (0, 0.80, 0))
    body = model.bone("body", "root", (0, 0.80, z(2.00)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.595, z(0.620)))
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
        sleeve = Loft([(ring - centre) * (0.84, 0.93, 1) + centre - (0, 0, 0.03 + 0.45 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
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
        ring[:, 2] -= np.interp(d, [0.040, 0.25], [0.034, 0.0]) * (1 - ring[:, 0] / lip[0])   # round when seen from above
        return ring
    chin = Loft([jaw_ring(0.046, 0.95, tongue=0.003), jaw_ring(0.116, 0.98), jaw_ring(0.258, 0.99), jaw_ring(0.615, 1.02) - (0, 0.004, 0)], DENSITY, anchor=1)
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
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in range(4)], [chin.flat[0][max(j, 1)] * (0, 1) + (chin.flat[0][:, 0].max() + 2, 0) + chin_corner for j in range(4)],
                outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in range(4)], mirrored=True)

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

    # The rims of the spots are finer than a screen pixel from afar and would flicker there. The simple skin and
    # these fins therefore show a coarse picture of their own, in which the spots are only darker patches.
    small = unrolled(rings(), DENSITY / FAR_STEP)
    model.add_far(small, np.array(LAYOUT["far_skin"]) - small.bounds()[0],
                  {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(small.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, without=("jaw",), tolerance=0.008)
    for bone in ("body", "rear", "tail", "caudal_fin"):
        for face in model.far[bone].faces:
            face.island = "far_skin" if face.island == "skin" else face.island
    model.far["dorsal_fin_2"] = Mesh()
    for name, bone in COARSE_FINS.items():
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
# flank that faces east or west shows only half of it. Gold, with green kept close behind red: any
# less of it and the fish turns orange.
BACK_TO_BELLY = ([0.00, 0.10, 0.20, 0.29, 0.37, 0.46, 0.58, 0.70, 0.82, 0.91, 1.00],
                 [(92, 74, 28), (112, 91, 34), (146, 119, 42), (190, 156, 58), (226, 188, 76), (248, 210, 94), (255, 218, 98), (255, 221, 104), (255, 230, 140), (255, 242, 190), (255, 249, 218)])
INK = (30, 22, 18)              # the dark spots
RED = (255, 56, 28)             # and the red ones

# The young (parr) keep to an olive ground, silvery below, with a row of dark blue-grey marks along the flank. The
# marks are a little bolder than in life, because a fish this small is nearly always seen from afar.
YOUNG_BACK_TO_BELLY = ([0.00, 0.10, 0.20, 0.29, 0.37, 0.46, 0.58, 0.70, 0.82, 0.91, 1.00],
                       [(96, 80, 42), (114, 96, 50), (148, 126, 64), (194, 166, 84), (230, 200, 108), (248, 218, 130), (254, 230, 156), (255, 242, 194), (255, 249, 218), (255, 251, 232), (255, 252, 238)])
PARR = (54, 60, 74)
PARR_MARKS = [1.41 + 0.36 * i for i in range(10)]       # d of their middles
PARR_WIDTH = 0.108                                      # half of it: the gaps are narrower than the marks
PARR_HEIGHT = ([1.30, 2.00, 3.00, 4.00, 4.70], [0.250, 0.285, 0.235, 0.165, 0.130])     # half of it, too
LATERAL_LINE = ([1.20, 2.00, 3.30, 4.32, 5.10], [0.945, 0.915, 0.885, 0.872, 0.870])


def strewn(mask, x, d, y, t):
    """Where the spots lie: (column, row, radius, height by width, red) in texels. The red ones come first, in a
    loose double row along the lateral line and below it; the dark ones fill the room above and between
    them, never nearer to each other than their size and a little chance allow."""
    placed = []
    chance = lambda i, seed: float(paintkit.cell_random(i, 0, seed))
    x0, x1 = np.nonzero(mask.any(axis=0))[0][[0, -1]]
    y1 = np.nonzero(mask.any(axis=1))[0][-1]

    def free(px, py, radius, gap):
        return all(np.hypot(px - column, py - row) > gap + radius + r for column, row, r, _, _ in placed)

    def candidates(count, seed):
        for i in range(count):
            px, py = int(x0 + chance(i, seed) * (x1 - x0)), int(chance(i, seed + 1) * y1)
            # A spot across a joint would tear when the fish bends.
            if mask[py, px] and min(abs(d[py, px] - joint) for joint in JOINTS) * DENSITY > 4.5:
                yield i, px, py, d[py, px], y[py, px], t[py, px], chance(i, seed + 2)

    for i, px, py, at, height, girth, size in candidates(4000, 71):
        below = (np.interp(at, *LATERAL_LINE) - height) / np.interp(at, [3.2, 4.6], [1.0, 0.55])
        near = abs(below - (0.03 if chance(i, 74) < 0.55 else 0.20)) < 0.075
        if near and 1.42 < at < 4.72 and free(px, py, 3.2, 7.0 + 8.0 * chance(i, 76)):
            placed.append((px, py, 2.7 + 1.2 * size, 0.85 + 0.35 * chance(i, 75), True))

    for i, px, py, at, height, girth, size in candidates(9000, 41):
        if at < 1.17:           # the head: small spots on the crown, large ones behind the eye and on the gill cover
            if at < 0.30 or np.hypot(at - EYE["d"], height - EYE["y"]) < 0.185 or height < np.interp(at, [0.3, 0.6, 1.17], [0.98, 0.84, 0.70]):
                continue
            large = float(step(0.40, 0.62, at) * step(1.22, 1.10, height))
            radius, gap = 1.7 + 0.6 * size + large * (0.6 + 0.9 * size), 4.6 + 1.6 * large
        else:
            stalk = float(step(3.6, 4.6, at))
            if at > 4.98 or girth > 0.52 + 0.05 * stalk + 0.06 * float(step(2.6, 1.8, at)) + 0.07 * float(noise(at * 2.6, 0.5, 45)):
                continue
            flank = float(step(0.10, 0.30, girth))
            radius = 1.9 + 0.6 * size + flank * (0.2 + 1.1 * size) - 0.35 * stalk
            gap = 4.4 + 0.8 * flank + 3.6 * flank * float(noise(at * 2.2, girth * 7, 46)) + 4.0 * float(step(0.44, 0.60, girth))
        # On the ridge of the back a spot would run into its mirror image.
        if x[py, px] * DENSITY > radius + 1.6 and free(px, py, radius, gap):
            placed.append((px, py, radius, 0.80 + 0.60 * chance(i, 44), False))
    return placed


def parr_marks(d, y):
    """How much of a parr mark each place holds: upright ovals, uneven in height as in life, centred on the lateral line."""
    marks = np.zeros(d.shape)
    for i, middle in enumerate(PARR_MARKS):
        chance = lambda seed: float(paintkit.cell_random(i, 0, seed)) - 0.5
        tall = np.interp(middle, *PARR_HEIGHT) * (1 + 0.22 * chance(81))
        centre = np.interp(middle, *LATERAL_LINE) - 0.02 + 0.05 * chance(82)
        lean = 0.10 * chance(83)
        away = (np.abs((d - middle - lean * (y - centre)) / PARR_WIDTH) ** 2.6 + np.abs((y - centre) / tall) ** 2.6) ** (1 / 2.6)
        away += 0.34 * (noise(d * 11, y * 11, 85) - 0.5)        # a ragged edge, no button
        marks = np.maximum(marks, step(1.18, 0.82, away) * (0.94 + 0.10 * chance(86)))
    return marks


def young_spots(mask, x, d, y, t):
    """The young have small dark spots on the back only, and one red spot in most gaps between the parr marks."""
    placed = [(px, py, 0.80 * radius, tall, False) for i, (px, py, radius, tall, red) in enumerate(strewn(mask, x, d, y, t))
              if not red and t[py, px] < 0.33 and (d[py, px] < 1.17 or paintkit.cell_random(i, 0, 84) < 0.62)]
    for i, (a, b) in enumerate(zip(PARR_MARKS, PARR_MARKS[1:])):
        at = (a + b) / 2
        if i in (0, 5) or min(abs(at - joint) for joint in JOINTS) * DENSITY < 4.5:     # it would tear at a joint
            continue
        height = np.interp(at, *LATERAL_LINE) + (0.03 if i % 2 else -0.06)
        py, px = np.unravel_index(np.argmin(np.where(mask, np.hypot(d - at, y - height), np.inf)), mask.shape)
        placed.append((int(px), int(py), 2.3, 1.0, True))
    return placed


def paint_spots(colour, t, spots, coarse, halos=1.0):
    """Round spots, each on a pale halo: the skin around it is lighter than the rest. In the picture that is
    to be reduced they are a little larger and nearly without the halo, or the two would cancel out."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    halo, dark, red = (np.zeros((HEIGHT, WIDTH)) for _ in range(3))
    for px, py, radius, tall, is_red in spots:
        radius += 0.8 * coarse
        box = np.s_[max(py - 9, 0):py + 10, max(px - 9, 0):px + 10]
        away = np.hypot((xs[box] - px) * np.sqrt(tall), (ys[box] - py) / np.sqrt(tall)) - radius
        ring = step(2.7, 1.3, away) if is_red else 0.85 * step(2.2, 0.9, away)
        halo[box] = np.maximum(halo[box], ring)
        target = red if is_red else dark
        target[box] = np.maximum(target[box], step(0.45, -0.55, away))
    pale = np.clip(colour * 1.18 + (36, 34, 30), 0, 255)
    halo *= 0.25 if coarse else halos
    colour = mix(colour, pale, 0.80 * halo)
    colour = mix(colour, (255, 242, 184), 0.60 * halo * step(0.30, 0.42, t))
    return mix(mix(colour, RED, 0.96 * red), INK, 0.90 * dark)


def paint_skin(mask, attrs, spots, coarse=False, young=False):
    y, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(t + 0.040 * (noise(d * 2.6, t * 6, 21) - 0.5), *(YOUNG_BACK_TO_BELLY if young else BACK_TO_BELLY))

    # Scales are only a few texels long here: rows of slightly lighter and darker ones, no more.
    line = ys // 3
    scale = (xs + 2 * (line % 2)) // 4
    shimmer = 0.6 * (paintkit.cell_random(scale, line, 23) - 0.5) + 0.4 * ((line % 2) - 0.5) - 0.35 * ((xs + 2 * (line % 2)) % 4 == 3)
    colour *= (1 + 0.070 * shimmer * step(0.97, 0.80, t) * step(0.10, 0.30, t) + 0.05 * (noise(d * 6, t * 9, 1) - 0.5))[..., None]
    # A soft sheen where the flank is highest, behind the gill cover; deeper gold low on the sides.
    if young:
        # scales shimmer through the marks
        colour = mix(colour, np.array(PARR) * (1 + 0.45 * shimmer + 0.5 * (noise(d * 9, y * 12, 87) - 0.5))[..., None], (0.94 if coarse else 0.88) * parr_marks(d, y))
    else:
        colour = mix(colour, (255, 238, 170), 0.30 * np.exp(-((t - 0.43) / 0.085) ** 2) * np.interp(d, [1.1, 1.5, 3.0, 4.4], [0.6, 1.0, 0.8, 0.2]))
        colour = mix(colour, (255, 206, 78), 0.34 * np.exp(-((t - 0.71) / 0.12) ** 2) * (0.7 + 0.6 * (noise(d * 2.0, t * 4, 27) - 0.5)))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 0.82, 0.92, 1.0], [0.86, 0.94, 1.0, 1.03, 1.02, 0.98, 0.93, 0.97, 1.0])[..., None]
    # The belly facet gets less light than the flank above it: darkening towards their edge hides the step.
    colour *= np.interp(k, [4.25, 4.97, 5.03], [1.0, 0.87, 1.0])[..., None]
    colour *= (1 - 0.10 * (ring > FIRST_CAUDAL) * step(0.15, 0.35, t))[..., None]     # the flesh turns towards the light where it ends
    # a dark line where the dorsal fin stands on the back
    colour *= (1 - 0.12 * (t < 0.014) * (d > DORSAL_START) * (d < DORSAL_END))[..., None]
    colour = np.where((ring <= GILL_RING)[..., None], paint_young_head(mask, y, d, k, ring, t, xs, ys) if young else paint_head(mask, y, d, k, ring, t, xs, ys), colour)
    colour = paint_spots(colour, t, spots, coarse, 0.35 if young else 1.0)
    # shadow behind the gill cover
    return colour * (1 - 0.36 * step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 1.8) * (k < 6.4))[..., None]


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without scales: an olive-brown crown and a buttery yellow cheek and gill cover."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 10, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), [0.0, 1.0, 2.0, 2.8, 3.3, 3.8, 4.4, 5.2, 7.0],
                [(92, 74, 28), (108, 88, 33), (138, 114, 42), (172, 143, 55), (208, 172, 68), (238, 198, 82), (254, 212, 88), (255, 219, 102), (255, 243, 198)])
    head = mix(head, (104, 90, 44), step(0.26, 0.02, d) * np.where(y > mouth(d) + 0.035, 0.62, 0.34))     # the darker snout
    head = mix(head, (255, 210, 72), 0.38 * np.exp(-((d - 0.80) / 0.26) ** 2 - ((y - 0.66) / 0.17) ** 2))      # the deepest yellow
    head = mix(head, (232, 226, 190), 0.30 * np.exp(-((d - 1.02) / 0.15) ** 2 - ((y - 0.93) / 0.15) ** 2))    # a pearly gleam on the gill cover
    head *= (1 + 0.08 * (fleck - 0.5))[..., None]

    # Relief: the edge of the preopercle with its crease, light on the plate behind it.
    behind = ring > PREOPERCLE
    width = np.where(behind, ring - PREOPERCLE, (PREOPERCLE - ring) * 0.85) * 0.34      # about units from that edge
    sides = (k > 2.4) * (k < 6.6)
    head *= (1 - 0.15 * sides * ~behind * step(0.070, 0.0, width))[..., None]
    head = mix(head, (255, 240, 184), 0.34 * sides * behind * step(0.012, 0.026, width) * step(0.080, 0.036, width))
    head = mix(head, (112, 84, 36), 0.55 * sides * behind * (width < 0.012))
    seam, _ = paintkit.polyline_distance(d, y, [(0.84, 0.640), (0.98, 0.580), (1.13, 0.575)])
    head = mix(head, (150, 116, 52), 0.45 * (seam < 0.0075) * sides)
    # pale skin along the free edge of the gill cover
    head = mix(head, (255, 234, 170), 0.45 * (ring > GILL_RING - 0.07) * (k > 2.6) * (k < 6.6))
    head = mix(head, (120, 90, 40), 0.40 * (np.abs(ring - GILL_RING + 0.095) < 0.025) * (k > 2.8) * (k < 6.4))

    # The upper jaw bone: a long plate from the snout to behind the eye, wider and rounded at its end.
    away, along = paintkit.segment_distance(d, y, (0.10, 0.738), (0.612, 0.640))
    away -= np.interp(along, [0.0, 0.3, 0.75, 1.0], [0.004, 0.018, 0.036, 0.040])
    head = mix(head, (244, 204, 100), 0.65 * (away < 0))
    head = mix(head, (255, 232, 146), 0.40 * (away < 0) * (away > -0.022) * (y > 0.746 - 0.19 * d) * step(0.15, 0.4, along))
    head = mix(head, (112, 86, 34), 0.58 * (away >= 0) * (away < 0.0135))
    head = mix(head, (74, 48, 34), 0.80 * (d < 0.60) * (np.abs(y - mouth(d)) < 0.0085))
    # a nostril in front of the eye
    return mix(head, (34, 28, 18), 0.80 * (np.abs(d - 0.200) < 0.016) * (np.abs(y - 0.922) < 0.013))


def paint_young_head(mask, y, d, k, ring, t, xs, ys):
    """The head of the grown fish with less yellow in it, silvery below, and a dusky blotch on the gill cover."""
    head = paint_head(mask, y, d, k, ring, t, xs, ys)
    light = head.mean(axis=-1, keepdims=True)
    head = mix(head, light * (1.12, 1.08, 0.80), 0.55)
    head = mix(head, (255, 250, 222), 0.40 * step(3.9, 5.2, k) * (d > 0.55))
    return mix(head, PARR, 0.70 * step(1.15, 0.75, np.hypot((d - 1.03) / 0.070, (y - 0.935) / 0.105)))


def paint_jaw(attrs):
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0], [(228, 200, 116), (244, 214, 122), (254, 230, 148), (255, 244, 204)])
    colour = mix(colour, (182, 156, 88), 0.60 * step(0.26, 0.04, d) * step(3.2, 1.6, k))
    colour *= (1 + 0.06 * (noise(d * 12, k * 5, 6) - 0.5) - 0.26 * step(0.13, 0.08, d))[..., None]      # its blunt front gets more light than its sides
    return mix(colour, (120, 84, 52), 0.35 * (k < 1.14))


def paint_eye(attrs):
    """A golden iris, brown above, with a bright ring around a large black pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.4, 0.1, 0.55, 0.95], [(250, 206, 96), (240, 188, 76), (214, 160, 62), (156, 114, 48), (104, 78, 36)])
    colour = np.where(((radius > 0.56) & (radius < 0.67))[..., None], (255, 226, 126), colour)
    colour = np.where((radius <= 0.56)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.95)[..., None], (62, 48, 26), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.2], [(232, 198, 100), (204, 174, 86), (152, 130, 60), (112, 96, 44)])
    colour = np.where((radius > 1.04)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.026), np.abs(b - 0.028)) < 0.0105)[..., None], (250, 250, 244), colour)


THIN = 0.0062   # half the thickness of a drawn ray


def cut(m, dip=0.03):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.0)


# Spots of the dorsal fin: how far back and how far out, both 0..1, and their radius in units.
DORSAL_SPOTS = [(0.25, 0.24, 0.028), (0.21, 0.55, 0.026), (0.34, 0.42, 0.034), (0.31, 0.74, 0.024), (0.42, 0.12, 0.028), (0.47, 0.60, 0.033),
                (0.53, 0.33, 0.027), (0.44, 0.84, 0.022), (0.66, 0.50, 0.032), (0.63, 0.15, 0.025), (0.64, 0.80, 0.025), (0.79, 0.29, 0.030),
                (0.84, 0.64, 0.024), (0.93, 0.36, 0.022)]


def paint_dorsal(m, rays):
    """Olive-gold with some large dark spots, pale around them, and a pale tip in front."""
    colour = ramp(m.along, [0.0, 0.4, 0.8, 1.0], [(168, 142, 72), (204, 174, 94), (222, 188, 108), (214, 172, 104)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.16 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, (124, 100, 50), 0.42 * (m.ray < THIN) * (m.cell >= 2))
    for back, out, radius in DORSAL_SPOTS:
        place = back * (len(rays) - 1)
        i = int(place)
        base, tip = rays[i] + (place - i) * (rays[i + 1] - rays[i])
        away = np.hypot(m.p - (base + out * (tip - base))[0], m.q - (base + out * (tip - base))[1]) - radius
        colour = mix(colour, (250, 224, 156), 0.55 * step(0.026, 0.010, away) * m.inside)
        colour = mix(colour, INK, 0.88 * step(0.005, -0.006, away) * m.inside)
    colour = np.where(((m.ray < 0.011) & (m.cell + m.across < 1.5))[..., None], (166, 140, 72), colour)
    return mix(colour, (255, 234, 184), 0.70 * step(0.88, 0.95, m.along) * step(0.45, 0.25, m.position)), cut(m)


def paint_adipose(m):
    """Olive-gold and fleshy, without rays, with a broad red edge."""
    colour = ramp(m.along, [0.0, 0.35, 0.62, 0.80, 1.0], [(168, 142, 70), (214, 172, 86), (240, 138, 62), (246, 74, 34), (238, 52, 26)])
    return colour, m.inside & (m.along <= 1.0)


def paint_anal(m):
    """Amber yellow with a broad pale front edge and a dusky shade behind it."""
    colour = ramp(m.position, [0.0, 0.25, 0.6, 1.0], [(240, 186, 84), (246, 194, 86), (250, 204, 98), (244, 206, 112)])
    colour = mix(colour, (214, 180, 92), 0.45 * step(0.35, 0.0, m.along))
    colour = mix(colour, (184, 134, 60), 0.50 * step(0.30, 0.17, m.position) * step(0.1, 0.4, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, 11) - 0.5))[..., None]
    colour = mix(colour, (182, 124, 48), 0.42 * (m.ray < THIN) * (m.cell >= 1))
    return np.where(((m.ray < 0.016) & (m.cell + m.across < 1.8) & (m.inside | (m.p < ANAL_START + 0.3)))[..., None], (255, 246, 218), colour), cut(m)


def paint_paired(seed, pale):
    """Pectoral and pelvic fins: olive at the root, amber beyond. The pelvic fins have a pale front edge."""
    def painter(m):
        colour = ramp(m.along, [0.0, 0.18, 0.5, 1.0], [(184, 152, 74), (222, 178, 84), (240, 184, 78), (242, 178, 76)])
        colour = mix(colour, (232, 190, 96), 0.40 * step(0.55, 1.0, m.position))
        colour *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, seed) - 0.5) - 0.10 * step(0.10, 0.0, m.along))[..., None]
        colour = mix(colour, (176, 116, 46), 0.38 * (m.ray < THIN) * step(0.06, 0.2, m.along))
        edge = (m.ray < 0.016) & (m.cell + m.across < 0.6) & (m.inside | (m.q > 0))
        colour = np.where(edge[..., None], (255, 242, 208) if pale else (206, 160, 76), colour)
        # The sheet faces upwards and gets full light, unlike the flank beside it.
        return 0.84 * colour, cut(m)
    return painter


def paint_caudal(m):
    """Olive-amber without spots, darker towards its rear edge, a little red along the upper and lower one."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 0.92, 1.0], [(236, 196, 92), (226, 182, 82), (218, 170, 72), (200, 148, 62), (160, 112, 50)])
    outer = np.abs(m.position * 2 - 1)
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.15 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    return mix(colour, (214, 104, 50), 0.60 * step(0.84, 0.95, outer) * step(0.15, 0.4, m.along)), cut(m, 0.0)


def paler(painter, tint, share):
    """A fin of the young: that of the grown fish, thinner and paler."""
    def paint_fin(m):
        colour, alpha = painter(m)
        return mix(colour, tint, share), alpha
    return paint_fin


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


def paint(model, parts, young=False):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    spots = (young_spots if young else strewn)(skin, skin_attrs[..., 0], skin_attrs[..., 2] + LENGTH / 2, skin_attrs[..., 1], skin_attrs[..., 5])
    colour[skin] = paint_skin(skin, skin_attrs, spots, young=young)[skin]
    alpha |= skin
    for name, painter in (("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (206, 146, 122)), ("gills", (92, 44, 34))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True

    ys, xs = np.nonzero(skin)
    x, y = LAYOUT["skin"]
    small, share = averaged(paint_skin(skin, skin_attrs, spots, coarse=True, young=young), skin, LAYOUT["skin"], (xs.max() + 1 - x, ys.max() + 1 - y))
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
    painters = {"dorsal": lambda place: paint_dorsal(place, parts["dorsal"].rays), "adipose": paint_adipose, "anal": paint_anal, "pelvic": paint_paired(12, True), "caudal": paint_caudal, "pectoral": paint_paired(14, False)}
    if young:
        amber = (255, 222, 146)
        tints = {"dorsal": (amber, 0.55), "adipose": ((255, 146, 44), 0.80), "anal": (amber, 0.60), "pelvic": (amber, 0.40), "caudal": (amber, 0.65), "pectoral": ((255, 206, 112), 0.35)}
        painters = {name: paler(painter, *tints[name]) for name, painter in painters.items()}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        place.p, place.q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(place)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
        if name in COARSE_FINS:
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
    flop.track("root", "position", lambda phase: (0, -0.43 + 0.34 * max(0.0, -curl(phase)), 0))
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
    for suffix, young in (("", False), ("_young", True)):
        paintkit.save(ASSETS / f"textures/entity/{NAME}{suffix}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts, young)))
    if args.layout:
        for part in sorted({face.island for face in all_faces(fish)}):
            every = np.concatenate([face.uvs for face in all_faces(fish) if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
