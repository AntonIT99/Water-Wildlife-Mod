"""Rainbow trout (Oncorhynchus mykiss), the form that lives in clear cold rivers: model, texture and animations.

    python tools/species/rainbow_trout.py            writes the asset files, with a second texture for the young
    python tools/species/rainbow_trout.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Outline and fins are measured on a photograph of a living
fish swimming exactly from the side: head 21 % of the total length, greatest depth 22 % just in front
of the dorsal fin, tail stalk 9 %, dorsal fin from 43 to 55 %, adipose fin at 77 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "rainbow_trout"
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
    (0.80, 1.262, 0.360, 0.300),
    (1.16, 1.345, 0.272, 0.328),
    (1.57, 1.398, 0.214, 0.346),
    (2.00, 1.416, 0.200, 0.350),
    (2.42, 1.404, 0.222, 0.338),
    (2.85, 1.350, 0.272, 0.312),
    (3.30, 1.280, 0.326, 0.270),
    (3.84, 1.206, 0.404, 0.208),
    (4.36, 1.110, 0.552, 0.148),
    (4.60, 1.086, 0.574, 0.118),
    (4.86, 1.092, 0.564, 0.078),
    (5.10, 1.092, 0.564, 0.050),
])
JOINTS = (3.30, 4.36, 4.86)       # body | rear | tail | caudal fin
AXIS = 0.828                      # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. The upper flank leans back
# enough to catch light from above: the rose band lies there and has to shine.
BODY_SHAPE = [(0.36, 0.028), (0.67, 0.112), (0.870, 0.255), (1.00, 0.52), (0.925, 0.735), (0.58, 0.93)]
TAIL_SHAPE = [(0.42, 0.040), (0.75, 0.150), (0.93, 0.310), (1.00, 0.50), (0.93, 0.70), (0.60, 0.90)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Point 3 is the edge of the
# skull over the eye; between points 3 and 4 lies the flat that carries the eye, between 4 and 5 the
# upper jaw bone, which reaches to below the rear edge of the eye.
HEAD = [
    # tip of the snout
    [(0.000, 0.000, 0.752), (0.004, 0.044, 0.748), (0.014, 0.078, 0.732), (0.030, 0.098, 0.706), (0.042, 0.106, 0.678), (0.042, 0.102, 0.644),
     (0.022, 0.055, 0.642), (0.010, 0.000, 0.642)],
    [(0.070, 0.000, 0.866), (0.072, 0.070, 0.860), (0.080, 0.122, 0.832), (0.092, 0.150, 0.788), (0.102, 0.162, 0.716), (0.102, 0.158, 0.632),
     (0.102, 0.080, 0.630), (0.102, 0.000, 0.630)],
    # front and rear edge of the eye; the second is the corner of the mouth, whose last points are the lower jaw
    [(0.200, 0.000, 0.984), (0.200, 0.092, 0.977), (0.200, 0.156, 0.942), (0.202, 0.190, 0.880), (0.205, 0.217, 0.690), (0.205, 0.212, 0.608),
     (0.205, 0.110, 0.605), (0.205, 0.000, 0.605)],
    [(0.470, 0.000, 1.134), (0.470, 0.112, 1.125), (0.470, 0.196, 1.080), (0.472, 0.238, 0.985), (0.475, 0.276, 0.615), (0.475, 0.266, 0.548),
     (0.475, 0.213, 0.471), (0.475, 0.000, 0.436)],
    # edge of the preopercle, sweeping forward to the throat
    [(0.780, 0.000, 1.252), (0.780, 0.136, 1.241), (0.790, 0.246, 1.184), (0.810, 0.298, 1.060), (0.820, 0.324, 0.800), (0.790, 0.314, 0.580),
     (0.680, 0.228, 0.430), (0.600, 0.000, 0.400)],
    # rear edge of the gill cover
    [(1.050, 0.000, 1.322), (1.055, 0.150, 1.309), (1.080, 0.264, 1.248), (1.135, 0.326, 1.110), (1.190, 0.350, 0.840), (1.150, 0.338, 0.590),
     (0.990, 0.226, 0.360), (0.860, 0.000, 0.334)],
]
STEP = (0.0, 0.0, 0.010, 0.024, 0.032, 0.030, 0.014, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, [0.042, 0.102, 0.205, 0.475], [0.644, 0.632, 0.608, 0.548])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lip, side and lower edge of the lower jaw; at the corner of the mouth they meet the head."""
    w = scale * np.interp(d, [0.042, 0.102, 0.205, 0.475], [0.102, 0.158, 0.212, 0.266])
    m, b = mouth(d), np.interp(d, [0.042, 0.102, 0.205, 0.475], [0.578, 0.550, 0.516, 0.436])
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
        section(3.84, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 5, 11, 13, 14
EYE = dict(d=0.342, y=0.772, radius=0.108)
EYE_RIM = 1.08   # the dome reaches this far beyond the eye itself
SOCKET = 1.24    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (434, 2), "eye": (434, 112), "jaw": (434, 158), "mouth": (480, 112), "gills": (488, 112),
          "dorsal": (2, 160), "anal": (92, 160), "pectoral": (158, 160), "pelvic": (227, 160), "adipose": (434, 212),
          "far_skin": (290, 160), "far_caudal": (404, 160), "far_dorsal": (290, 200)}
SPOTTED_FINS = {"caudal": "caudal_fin", "dorsal": "dorsal_fin_2"}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 2.42, 3.07
ANAL_START, ANAL_END = 3.84, 4.30
ADIPOSE_START, ADIPOSE_END = 4.13, 4.29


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
    dorsal = lean(bases, [0.19, 0.37, 0.515, 0.545, 0.535, 0.508, 0.474, 0.438, 0.402, 0.368, 0.338, 0.312, 0.288],
                  np.interp(np.arange(13), [0, 2, 12], [38, 41, 62]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.03], np.linspace(ANAL_START + 0.065, ANAL_END, 9)])
    anal = lean(bases, [0.15, 0.30, 0.425, 0.440, 0.415, 0.372, 0.330, 0.292, 0.262, 0.238, 0.220],
                np.interp(np.arange(11), [0, 2, 10], [33, 36, 58]), down=True)
    # The adipose fin: a fleshy lobe, narrow at its foot and rounded behind.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (4.185, 1.200)), (foot(4.165), (4.250, 1.240)), (foot(4.200), (4.325, 1.256)),
               (foot(4.235), (4.392, 1.236)), (foot(4.265), (4.412, 1.188)), (foot(ADIPOSE_END), (4.370, 1.142))]

    # Tail fin: broad, with a shallow fork, almost straight when spread.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [5.530, 5.534, 5.546, 5.566, LENGTH, 5.590, 5.470])
    wide = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [0, 0.100, 0.210, 0.328, 0.442, 0.492, 0.520]) * np.where(spread < 0, 0.96, 1.03)
    caudal = [((4.875 + 0.05 * (1 - s), AXIS + 0.238 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.24, 0.34, 0.44, 0.53, 0.60, 0.625, 0.575])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -11, 3]))
        base = np.array([0.02 * t, 0.062 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [0.27, 0.36, 0.44, 0.485, 0.49, 0.43])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -8, 9]))
        pelvic.append(((0.0, 0.052 * t), (length * np.cos(angle), 0.052 * t + length * np.sin(angle))))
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
PECTORAL_ORIGIN = np.array([0.236, 0.432, z(1.130)])
PECTORAL_ALONG = unit([0.40, -0.20, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.130, 0.325, z(2.720)])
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
    jaw = model.bone("jaw", "body", (0, 0.535, z(0.500)))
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
    chin = Loft([jaw_ring(0.046, 0.95, tongue=0.003), jaw_ring(0.110, 0.98), jaw_ring(0.205, 0.99), jaw_ring(0.490, 1.02) - (0, 0.004, 0)], DENSITY, anchor=1)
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
BACK_TO_BELLY = ([0.00, 0.10, 0.20, 0.29, 0.37, 0.46, 0.58, 0.72, 0.86, 1.00],
                 [(94, 80, 38), (110, 95, 46), (138, 121, 64), (176, 160, 100), (212, 200, 150), (238, 227, 176), (253, 245, 190), (252, 245, 194), (255, 249, 210), (255, 253, 238)])
BAND = [(224, 138, 196), (248, 112, 146), (252, 104, 126), (255, 130, 142)]   # the rose band along the flank: lilac above, paler below, where the flank gets less light
GILL_COVER = (255, 88, 92)      # and the stronger patch of it on the gill cover
INK = (30, 27, 22)              # the spots
BAND_MIDDLE = ([0.70, 1.20, 2.00, 3.30, 4.40, 5.10], [0.820, 0.850, 0.868, 0.846, 0.840, 0.830])
BAND_WIDTH = ([1.10, 2.00, 3.30, 4.40, 5.00], [0.200, 0.200, 0.160, 0.095, 0.070])

# The young (parr) are silvery with an olive back and a row of dark, rounded marks along the lateral line. The marks
# are a little bolder than in life, because a fish this small is nearly always seen from afar.
YOUNG_BACK_TO_BELLY = ([0.00, 0.10, 0.20, 0.29, 0.37, 0.46, 0.58, 0.72, 0.86, 1.00],
                       [(94, 82, 52), (110, 98, 64), (142, 130, 90), (184, 173, 128), (222, 214, 168), (242, 236, 198), (248, 246, 216), (252, 251, 234), (254, 254, 243), (255, 255, 249)])
PARR = (56, 62, 74)
PARR_MARKS = [1.42 + 0.36 * i for i in range(10)]       # d of their middles
PARR_WIDTH = 0.108                                      # half of it
PARR_HEIGHT = ([1.30, 2.00, 3.00, 4.00, 4.70], [0.215, 0.245, 0.210, 0.150, 0.115])     # half of it, too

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


def spots(mask, d, y, t, young=False):
    """How black the spots make each texel. They are strewn over a grid whose every cell holds one at a
    random place; where there are fewer of them, cells stay empty."""
    ink = np.zeros((HEIGHT, WIDTH))
    size = 6
    for row in range(HEIGHT // size + 1):
        for column in range(WIDTH // size + 1):
            chance, across, down, kind = (float(paintkit.cell_random(column, row, seed)) for seed in (41, 42, 43, 44))
            px = int(size * (column + 0.5 * (row % 2)) + across * (size - 2.0))
            py = int(size * row + down * (size - 2.0))
            if not (0 <= px < WIDTH - 4 and 0 <= py < HEIGHT - 4 and mask[py, px]):
                continue
            at, girth = d[py, px], t[py, px]
            stalk = float(step(3.4, 4.5, at))          # denser, larger and further down towards the tail
            if at < 1.12:                              # the head: only its top, down to the level of the eye
                share = 0.64 * float(step(0.80, 0.96, y[py, px])) * float(step(0.10, 0.30, at))
            else:
                share = (0.92 + 0.08 * stalk) * float(step(0.62 + 0.24 * stalk, 0.40 + 0.22 * stalk, girth))
            if young:       # small ones, on the back alone
                share *= 0.62 * float(step(0.34, 0.26, girth))
            if chance >= share:
                continue
            index = int(np.clip(kind * 5.8 + 3.6 * stalk - 0.4, 0, len(STAMPS) - 1))
            stamp = STAMPS[min(index, 4) if young else index]
            h, w = stamp.shape
            ink[py:py + h, px:px + w] = np.maximum(ink[py:py + h, px:px + w], stamp)
    return ink


def parr_marks(d, y):
    """How much of a parr mark each place holds, centred on the lateral line; uneven as in life."""
    marks = np.zeros(d.shape)
    for i, middle in enumerate(PARR_MARKS):
        chance = lambda seed: float(paintkit.cell_random(i, 0, seed)) - 0.5
        tall = np.interp(middle, *PARR_HEIGHT) * (1 + 0.20 * chance(81))
        centre = np.interp(middle, *BAND_MIDDLE) - 0.0 + 0.04 * chance(82)
        lean = 0.10 * chance(83)
        away = (np.abs((d - middle - lean * (y - centre)) / PARR_WIDTH) ** 2.2 + np.abs((y - centre) / tall) ** 2.2) ** (1 / 2.2)
        away += 0.30 * (noise(d * 11, y * 11, 85) - 0.5)        # a ragged edge, no button
        marks = np.maximum(marks, step(1.16, 0.84, away) * (0.95 + 0.10 * chance(86)))
    return marks


def paint_skin(mask, attrs, young=False, coarse=False):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    colour = ramp(t + 0.035 * (noise(d * 3.0, t * 6, 21) - 0.5), *(YOUNG_BACK_TO_BELLY if young else BACK_TO_BELLY))

    # Scales are only a few texels long here: rows of slightly lighter and darker ones, no more.
    line = ys // 3
    scale = (xs + 2 * (line % 2)) // 4
    shimmer = 0.6 * (paintkit.cell_random(scale, line, 23) - 0.5) + 0.4 * ((line % 2) - 0.5) - 0.35 * ((xs + 2 * (line % 2)) % 4 == 3)
    colour *= (1 + 0.075 * shimmer * step(0.97, 0.80, t) * step(0.10, 0.30, t) + 0.05 * (noise(d * 6, t * 9, 1) - 0.5))[..., None]

    # The rose band: strongest from the gill cover to the dorsal fin, paler towards the tail. Its edges
    # wander and it is lost without a line above and below.
    middle = np.interp(d, *BAND_MIDDLE) + 0.050 * (noise(d * 1.7, 0 * d, 24) - 0.5) + 0.030 * (noise(d * 5.0, 0 * d, 25) - 0.5)
    off = (y - middle) / (np.interp(d, *BAND_WIDTH) * (np.where(y > middle, 0.78, 0.92) + 0.42 * noise(d * 2.3, 3 + (y > middle) * 5.0, 26)))
    band = np.exp(-np.abs(off) ** 2.0 * 1.05) * np.interp(d, [1.1, 2.9, 3.7, 4.5, 5.1], [1.0, 1.0, 0.82, 0.60, 0.36])
    band *= 0.90 + 0.26 * (noise(d * 5, y * 16, 22) - 0.5)
    if young:       # only a breath of rose, and no wider than the marks
        band *= 0.20
    colour = mix(colour, ramp(-off, [-1.0, -0.42, 0.0, 0.5], BAND), np.clip(band, 0, 1))
    colour = mix(colour, (255, 206, 222), (0.12 if young else 0.40) * np.exp(-((off - 0.12) / 0.24) ** 2) * step(4.4, 3.0, d))    # its silvery gleam
    if young:       # scales shimmer through the marks
        colour = mix(colour, np.array(PARR) * (1 + 0.45 * shimmer + 0.5 * (noise(d * 9, y * 12, 87) - 0.5))[..., None], (0.94 if coarse else 0.88) * parr_marks(d, y))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 0.82, 0.92, 1.0], [0.86, 0.94, 1.0, 1.03, 1.02, 0.98, 0.93, 0.97, 1.0])[..., None]
    # The belly facet gets less light than the flank above it: darkening towards their edge hides the step.
    colour *= np.interp(k, [4.25, 4.97, 5.03], [1.0, 0.87, 1.0])[..., None]
    colour *= (1 - 0.07 * (ring > FIRST_CAUDAL) * (t > 0.3))[..., None]     # the flesh turns towards the light where it ends
    # shadow behind the gill cover, and a dark line where the fins stand on the body
    colour *= (1 - 0.36 * step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (k > 1.8) * (k < 6.4))[..., None]
    colour *= (1 - 0.12 * (t < 0.014) * (d > DORSAL_START) * (d < DORSAL_END))[..., None]
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys, young), colour)
    return mix(colour, INK, 0.90 * spots(mask, d, y, t, young))


def paint_head(mask, y, d, k, ring, t, xs, ys, young=False):
    """Smooth and without scales: an olive crown, a brassy cheek and the red gill cover, which is silvery in the young."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 10, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), [0.0, 1.0, 2.0, 2.8, 3.3, 3.8, 4.4, 5.2, 7.0],
                [(94, 80, 38), (106, 91, 44), (128, 112, 58), (160, 144, 82), (196, 182, 122), (222, 210, 158), (244, 233, 184), (253, 245, 198), (255, 252, 234)])
    head = mix(head, (98, 92, 48), 0.60 * step(0.22, 0.02, d) * (y > mouth(d) + 0.035))     # the darker snout
    head *= (1 + 0.08 * (fleck - 0.5))[..., None]

    # The red patch lies on the gill cover and runs out over the cheek towards the eye.
    behind = ring > PREOPERCLE
    patch = np.exp(-(np.abs((y - 0.815) / 0.205) ** 3)) * np.interp(d, [0.50, 0.66, 0.80, 1.08, 1.20], [0.0, 0.50, 0.92, 0.92, 0.72])
    if young:
        head = mix(head, head.mean(axis=-1, keepdims=True) * (1.10, 1.09, 0.94), 0.60)
        head = mix(head, (252, 252, 238), 0.45 * step(3.6, 5.0, k) * (d > 0.40))
        head = mix(head, PARR, 0.62 * step(1.15, 0.75, np.hypot((d - 1.00) / 0.065, (y - 0.900) / 0.090)))
        patch *= 0.10
    head = mix(head, GILL_COVER, patch * (0.90 + 0.20 * (noise(block(d) * 8, block(y) * 9, 4) - 0.5)))
    # Relief: the edge of the preopercle with its crease, light on the plate behind it.
    width = np.where(behind, ring - PREOPERCLE, (PREOPERCLE - ring) * 0.95) * 0.34      # about units from that edge
    sides = (k > 2.4) * (k < 6.6)
    head *= (1 - 0.16 * sides * ~behind * step(0.070, 0.0, width))[..., None]
    head = mix(head, (255, 214, 190), 0.34 * sides * behind * step(0.012, 0.026, width) * step(0.080, 0.036, width))
    head = mix(head, (112, 96, 72) if young else (128, 60, 50), 0.50 * sides * behind * (width < 0.012))
    seam, _ = paintkit.polyline_distance(d, y, [(0.80, 0.615), (0.95, 0.560), (1.12, 0.560)])
    head = mix(head, (150, 96, 76), 0.45 * (seam < 0.0075) * sides)
    # pale skin along the free edge of the gill cover
    head = mix(head, (240, 232, 196) if young else (238, 176, 150), 0.45 * (ring > GILL_RING - 0.07) * (k > 2.6) * (k < 6.6))
    head = mix(head, (130, 116, 84) if young else (150, 74, 62), 0.36 * (np.abs(ring - GILL_RING + 0.095) < 0.025) * (k > 2.8) * (k < 6.4))

    # The upper jaw bone: a pale plate from the snout to below the rear edge of the eye, dark above and below.
    cleft = mouth(d)
    upper = np.interp(d, [0.04, 0.12, 0.25, 0.42, 0.50, 0.53], [0.030, 0.040, 0.058, 0.066, 0.040, 0.0])
    plate = (y > cleft - 0.010) & (y < cleft + upper) & (d < 0.53)
    fold = ~plate & (y > cleft - 0.024) & (y < cleft + upper + 0.013) & (d < 0.545) & (d > 0.03)
    head = mix(head, (208, 190, 136), 0.75 * plate)
    head = mix(head, (104, 88, 50), 0.48 * fold)
    head = mix(head, (70, 48, 40), 0.80 * (d < 0.50) * (np.abs(y - cleft) < 0.0085))
    # a nostril in front of the eye
    return mix(head, (34, 30, 22), 0.80 * (np.abs(d - 0.166) < 0.013) * (np.abs(y - 0.822) < 0.013))


def paint_jaw(attrs):
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0], [(228, 214, 160), (240, 229, 178), (250, 242, 200), (255, 251, 232)])
    colour = mix(colour, (196, 178, 128), 0.60 * step(0.22, 0.04, d) * step(3.2, 1.6, k))
    colour *= (1 + 0.06 * (noise(d * 12, k * 5, 6) - 0.5) - 0.26 * step(0.13, 0.08, d))[..., None]      # its blunt front gets more light than its sides
    return mix(colour, (120, 92, 68), 0.35 * (k < 1.14))


def paint_eye(attrs):
    """A brass iris with a darker upper part, a thin bright ring and a large black pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.4, 0.1, 0.55, 0.95], [(236, 208, 128), (226, 192, 104), (206, 168, 82), (164, 130, 62), (118, 94, 48)])
    colour = mix(colour, (104, 82, 42), 0.45 * step(0.78, 0.95, radius))
    colour = np.where(((radius > 0.52) & (radius < 0.61))[..., None], (252, 230, 158), colour)
    colour = np.where((radius <= 0.52)[..., None], (12, 12, 15), colour)
    colour = np.where((radius > 0.95)[..., None], (52, 44, 30), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.2], [(222, 208, 154), (200, 186, 126), (156, 144, 82), (112, 104, 54)])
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
    """Olive-gold with rows of black spots and a pale tip in front."""
    colour = ramp(m.along, [0.0, 0.4, 0.8, 1.0], [(156, 136, 78), (188, 166, 104), (200, 172, 118), (192, 156, 114)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.16 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, (116, 104, 56), 0.45 * (m.ray < THIN) * (m.cell >= 2))
    colour = mix(colour, INK, 0.82 * rows_of_spots(m, 4.6, 0.19, 0.06, 0.93, 51, 0.24) * (m.cell >= 1))
    colour = np.where(((m.ray < 0.011) & (m.cell + m.across < 1.5))[..., None], (150, 134, 78), colour)
    return mix(colour, (246, 226, 188), 0.70 * step(0.88, 0.95, m.along) * step(0.45, 0.25, m.position)), cut(m)


def paint_adipose(m):
    """Olive-gold, fleshy, without rays, with a black hem and one spot."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(160, 140, 78), (198, 172, 98), (208, 176, 102)])
    colour = mix(colour, INK, 0.75 * ((m.along > 0.86) & (m.position > 0.42) & (m.position < 0.92)))
    colour = mix(colour, INK, 0.75 * (np.hypot(m.p - 4.268, m.q - 1.196) < 0.021))
    return colour, m.inside & (m.along <= 1.0)


def paint_anal(m):
    """Orange-pink over olive, with a pale front edge."""
    colour = ramp(m.position, [0.0, 0.25, 0.6, 1.0], [(246, 158, 122), (242, 148, 112), (230, 154, 114), (214, 164, 116)])
    colour = mix(colour, (190, 164, 98), 0.45 * step(0.35, 0.0, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, 11) - 0.5))[..., None]
    colour = mix(colour, (176, 88, 58), 0.42 * (m.ray < THIN) * (m.cell >= 1))
    return np.where(((m.ray < 0.012) & (m.cell + m.across < 1.4) & (m.inside | (m.p < ANAL_START + 0.3)))[..., None], (255, 232, 208), colour), cut(m)


def paint_paired(seed):
    """Pectoral and pelvic fins: olive at the root, orange-pink beyond, the front edge pale."""
    def painter(m):
        colour = ramp(m.along, [0.0, 0.18, 0.5, 1.0], [(172, 146, 88), (198, 144, 94), (216, 134, 98), (216, 146, 112)])
        colour = mix(colour, (190, 146, 92), 0.40 * step(0.55, 1.0, m.position))
        colour *= (1 + 0.08 * (noise(m.position * 24, m.along * 5, seed) - 0.5) - 0.10 * step(0.10, 0.0, m.along))[..., None]
        colour = mix(colour, (166, 92, 64), 0.36 * (m.ray < THIN) * step(0.06, 0.2, m.along))
        colour = np.where(((m.ray < 0.014) & (m.cell + m.across < 0.5) & (m.inside | (m.q > 0)))[..., None], (250, 222, 192), colour)
        # The sheet faces upwards and gets full light, unlike the flank beside it.
        return 0.86 * colour, cut(m)
    return painter


def paint_caudal(m, spotted=True):
    """Olive-gold with a rosy tint, black spots in rows along the rays all over it, and a dusky rear edge."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 0.92, 1.0], [(206, 188, 134), (206, 180, 126), (210, 170, 124), (196, 148, 112), (150, 116, 88)])
    outer = np.abs(m.position * 2 - 1)
    colour = mix(colour, (236, 140, 116), 0.32 * step(0.75, 0.15, outer) * step(0.2, 0.5, m.along) * step(1.0, 0.7, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    colour *= (1 - 0.22 * (m.ray < THIN) * step(0.12, 0.35, m.along))[..., None]
    colour = mix(colour, (124, 110, 62), 0.45 * step(0.90, 0.98, outer))
    return mix(colour, INK, 0.78 * spotted * rows_of_spots(m, 6.4, 0.18, 0.10, 0.95, 61, 0.26) * ((outer < 0.88) | (m.along < 0.84))), cut(m, 0.0)


def paler(painter, tint, share):
    """A fin of the young: that of the grown fish, thinner and paler."""
    def paint_fin(m):
        colour, alpha = painter(m)
        return mix(colour, tint, share), alpha
    return paint_fin


def paint_young_dorsal(m):
    """Pale and dusky, with fewer spots than later, a dark front edge and a clear white tip."""
    colour = mix(paint_dorsal(m)[0], (226, 222, 184), 0.48)
    colour = mix(colour, INK, 0.55 * step(0.17, 0.05, m.position) * step(0.86, 0.80, m.along))
    return mix(colour, (255, 254, 240), 0.92 * step(0.78, 0.86, m.along) * step(0.62, 0.40, m.position)), cut(m)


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
    colour[skin] = paint_skin(skin, skin_attrs, young)[skin]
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
    small, share = averaged(paint_skin(skin, skin_attrs, True, coarse=True) if young else colour, skin, LAYOUT["skin"], (xs.max() + 1 - x, ys.max() + 1 - y))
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
    painters = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "pelvic": paint_paired(12), "caudal": paint_caudal, "pectoral": paint_paired(14)}
    if young:
        straw = (255, 224, 142)
        painters = {"dorsal": paint_young_dorsal, "adipose": paler(paint_adipose, (232, 222, 170), 0.35), "caudal": paler(lambda m: paint_caudal(m, spotted=False), (255, 236, 172), 0.62),
                    **{name: paler(painters[name], straw, 0.68) for name in ("anal", "pelvic", "pectoral")}}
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
    flop.track("root", "position", lambda phase: (0, -0.45 + 0.34 * max(0.0, -curl(phase)), 0))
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
