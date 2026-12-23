"""Lake char (Salvelinus umbla), the char of deep Alpine lakes: model, texture and animations.

    python tools/species/lake_char.py            writes the three asset files
    python tools/species/lake_char.py --layout   writes a texture that shows the layout instead

An adult of 35 cm total length at real size: 16 units to the block, so 5.6 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Outline and fins are measured on photographs of three living
fish from the side: head 22 % of the total length, greatest depth 19.5 % (15 to 17 % in lean fish, 22 % in a
male at spawning time), tail stalk 8 %, dorsal fin from 44 to 56 %, pelvic fins at 48 %, anal fin from 66 to
75 %, adipose fin at 74 %, tail forked by 5 %. The colours lie between the everyday and the spawning dress.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "lake_char"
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
    (0.80, 1.122, 0.345, 0.285),
    (1.16, 1.194, 0.282, 0.304),
    (1.56, 1.250, 0.232, 0.316),
    (2.00, 1.284, 0.205, 0.320),
    (2.42, 1.290, 0.200, 0.312),
    (2.85, 1.262, 0.214, 0.292),
    (3.32, 1.190, 0.262, 0.252),
    (3.86, 1.084, 0.358, 0.196),
    (4.42, 0.966, 0.458, 0.138),
    (4.66, 0.936, 0.476, 0.112),
    (4.90, 0.938, 0.474, 0.074),
    (5.12, 0.938, 0.474, 0.045),
])
JOINTS = (3.32, 4.42, 4.90)       # body | rear | tail | caudal fin
AXIS = 0.706                      # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.37, 0.026), (0.69, 0.110), (0.895, 0.265), (1.00, 0.51), (0.960, 0.735), (0.63, 0.925)]
TAIL_SHAPE = [(0.42, 0.040), (0.75, 0.150), (0.93, 0.310), (1.00, 0.50), (0.93, 0.70), (0.60, 0.90)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Point 3 is the edge of the
# skull over the eye; between points 3 and 4 lies the flat that carries the eye, between 4 and 5 the
# upper jaw bone, which ends just behind the eye. The head is a slim, pointed cone, the eye halfway up.
HEAD = [
    # tip of the snout
    [(0.000, 0.000, 0.782), (0.004, 0.046, 0.777), (0.012, 0.080, 0.762), (0.024, 0.100, 0.738), (0.034, 0.107, 0.712), (0.036, 0.103, 0.688),
     (0.020, 0.052, 0.686), (0.010, 0.000, 0.686)],
    [(0.105, 0.000, 0.872), (0.106, 0.072, 0.866), (0.110, 0.124, 0.842), (0.118, 0.153, 0.800), (0.126, 0.166, 0.734), (0.126, 0.161, 0.662),
     (0.126, 0.080, 0.660), (0.126, 0.000, 0.660)],
    # front and rear edge of the eye; the second is the corner of the mouth, whose last points are the lower jaw
    [(0.300, 0.000, 0.970), (0.300, 0.096, 0.963), (0.300, 0.162, 0.934), (0.302, 0.198, 0.880), (0.308, 0.224, 0.682), (0.308, 0.218, 0.604),
     (0.308, 0.110, 0.601), (0.308, 0.000, 0.601)],
    [(0.590, 0.000, 1.066), (0.590, 0.114, 1.057), (0.590, 0.192, 1.020), (0.592, 0.236, 0.946), (0.600, 0.272, 0.614), (0.612, 0.264, 0.504),
     (0.612, 0.206, 0.426), (0.612, 0.000, 0.394)],
    # edge of the preopercle, sweeping forward to the throat
    [(0.830, 0.000, 1.130), (0.830, 0.132, 1.121), (0.840, 0.230, 1.077), (0.856, 0.280, 0.976), (0.872, 0.304, 0.732), (0.850, 0.294, 0.528),
     (0.770, 0.218, 0.380), (0.710, 0.000, 0.360)],
    # rear edge of the gill cover
    [(1.060, 0.000, 1.176), (1.066, 0.142, 1.165), (1.096, 0.246, 1.114), (1.152, 0.304, 1.000), (1.222, 0.326, 0.740), (1.186, 0.312, 0.508),
     (1.040, 0.210, 0.330), (0.930, 0.000, 0.322)],
]
STEP = (0.0, 0.0, 0.009, 0.021, 0.028, 0.026, 0.012, 0.0)  # how far the gill cover stands out from the shoulder
JAW_LINE = [0.036, 0.126, 0.308, 0.612]     # d of the points that shape both jaws


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, JAW_LINE, [0.688, 0.662, 0.604, 0.504])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lip, side and lower edge of the lower jaw; at the corner of the mouth they meet the head."""
    w = scale * np.interp(d, JAW_LINE, [0.103, 0.161, 0.218, 0.264])
    m, b = mouth(d), np.interp(d, JAW_LINE, [0.618, 0.552, 0.474, 0.386])
    return [(w, m, z(d)), (0.80 * w, b + 0.31 * (m - b), z(d)), (0, b, z(d))]


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.005, 0)], axis=1)
    # the flesh of the tail stalk ends in a blunt, rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.03, 0.07, 0.12, 0.155, 0.17, 0.15, 0.10, 0.04)
    return [
        *head,
        shoulder,
        section([1.56, 1.56, 1.57, 1.59, 1.61, 1.59, 1.50, 1.44], BODY_SHAPE),
        section(2.00, BODY_SHAPE),
        section(2.42, BODY_SHAPE),
        section(2.85, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.86, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 5, 11, 13, 14
EYE = dict(d=0.448, y=0.752, radius=0.094)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.20    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (434, 2), "eye": (434, 112), "jaw": (434, 158), "mouth": (480, 112), "gills": (488, 112),
          "dorsal": (2, 162), "anal": (92, 162), "pectoral": (164, 162), "pelvic": (250, 162), "adipose": (434, 216),
          "far_skin": (316, 162), "far_caudal": (312, 200), "far_dorsal": (336, 200), "far_anal": (362, 200),
          "far_pectoral": (384, 200), "far_pelvic": (408, 200)}
# Fins with a coarse picture of their own: from afar their rays would flicker and the white edges be lost.
COARSE_FINS = {"caudal": ["caudal_fin"], "dorsal": ["dorsal_fin_2"], "anal": ["anal_fin"],
               "pectoral": ["pectoral_right", "pectoral_left"], "pelvic": ["pelvic_right", "pelvic_left"]}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 2.47, 3.14
ANAL_START, ANAL_END = 3.70, 4.22
ADIPOSE_START, ADIPOSE_END = 4.13, 4.31


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Three unbranched rays lean on each other in front. The hind edge falls steeply from the tall front corner.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.04], np.linspace(DORSAL_START + 0.085, DORSAL_END, 11)])
    dorsal = lean(bases, [0.20, 0.40, 0.555, 0.590, 0.580, 0.548, 0.508, 0.465, 0.420, 0.375, 0.330, 0.286, 0.240],
                  np.interp(np.arange(13), [0, 2, 12], [37, 39, 56]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.035], np.linspace(ANAL_START + 0.07, ANAL_END, 9)])
    anal = lean(bases, [0.20, 0.38, 0.520, 0.545, 0.525, 0.480, 0.430, 0.378, 0.325, 0.272, 0.220],
                np.interp(np.arange(11), [0, 2, 10], [40, 42, 52]), down=True)
    # The adipose fin: a small fleshy lobe.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (4.190, 1.085)), (foot(4.170), (4.270, 1.128)), (foot(4.205), (4.355, 1.140)),
               (foot(4.245), (4.425, 1.112)), (foot(4.280), (4.446, 1.062)), (foot(ADIPOSE_END), (4.410, 1.016))]

    # Tail fin: clearly forked, with lobes that are pointed but not sharp.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [5.318, 5.352, 5.418, 5.494, 5.570, LENGTH, 5.520])
    wide = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [0, 0.088, 0.190, 0.302, 0.422, 0.486, 0.508])
    caudal = [((4.925 + 0.05 * (1 - s), AXIS + 0.200 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.28, 0.41, 0.55, 0.67, 0.755, 0.785, 0.760])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-29, -11, 2]))
        base = np.array([0.02 * t, 0.060 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [0.27, 0.40, 0.495, 0.560, 0.578, 0.555])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-33, -9, 9]))
        pelvic.append(((0.0, 0.052 * t), (length * np.cos(angle), 0.052 * t + length * np.sin(angle))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 6, 12]),
        "anal": Fin(anal, [0, 2, 5, 10]),
        "adipose": Fin(adipose, [0, 2, 5], embed=0.04),
        "caudal": Fin(caudal, [0, 2, 6, 10, 14, 18, 20], embed=0.09),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], embed=0.10),
        "pelvic": Fin(pelvic, [0, 3, 9], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.200, 0.392, z(1.175)])
PECTORAL_ALONG = unit([0.40, -0.17, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.122, 0.286, z(2.720)])
PELVIC_ALONG = unit([0.32, -0.36, 0.87])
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
    body = model.bone("body", "root", (0, 0.74, z(2.00)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.490, z(0.630)))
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
    # It continues the skin in front of it, turned inwards by about as much as the joint bends in flight, so that
    # it lies level with that skin just when it shows and catches the same light.
    for index, mesh, reach, inset in ((FIRST_REAR, rear, 0.14, 0.024), (FIRST_TAIL, tail, 0.10, 0.022), (FIRST_CAUDAL, caudal, 0.07, 0.018)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        ahead = ring + (loft.rings[index - 1] - ring) * reach / (ring[0, 2] - loft.rings[index - 1][0, 2])
        front = (ahead - centre) * (1 - inset / ahead[:, 0].max(), 0.975, 1) + centre
        sleeve = Loft([front, ring], DENSITY, anchor=WIDEST)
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
    chin = Loft([jaw_ring(0.044, 0.95, tongue=0.003), jaw_ring(0.134, 0.98), jaw_ring(0.308, 0.99), jaw_ring(0.626, 1.02) - (0, 0.004, 0)], DENSITY, anchor=1)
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

    # Dots and rays are finer than a screen pixel from afar and would flicker there. The simple skin and
    # these fins therefore show a coarse picture of their own.
    small = unrolled(rings(), DENSITY / FAR_STEP)
    model.add_far(small, np.array(LAYOUT["far_skin"]) - small.bounds()[0],
                  {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(small.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, without=("jaw",), tolerance=0.008)
    for bone in ("body", "rear", "tail", "caudal_fin"):
        for face in model.far[bone].faces:
            face.island = "far_skin" if face.island == "skin" else face.island
    for name, bones in COARSE_FINS.items():
        for bone in bones:
            far = model.far.setdefault(bone, Mesh())
            for face in model.mesh(bone).faces:
                if face.island == name:
                    uvs = [tuple((np.array(uv) - LAYOUT[name]) / FAR_STEP + LAYOUT[f"far_{name}"]) for uv in face.uvs]
                    far.faces.append(Face(face.points, uvs, island=f"far_{name}", mirrored=True))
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

# From the back (0) down to where the belly begins (1). Painted much lighter than the living fish looks,
# because a flank that faces east or west shows only half of it.
BACK_TO_FLANK = ([0.00, 0.12, 0.26, 0.40, 0.55, 0.72, 0.88, 1.00],
                 [(88, 92, 70), (98, 103, 78), (118, 122, 92), (142, 143, 108), (158, 154, 118), (156, 146, 114), (152, 134, 106), (176, 136, 98)])
ORANGE = ([0.0, 0.35, 0.7, 1.0], [(255, 106, 28), (255, 112, 30), (255, 130, 46), (255, 148, 70)])   # from there round to its middle
# Where the orange begins, as a share of the way round from back to belly.
BELLY_EDGE = ([1.10, 1.50, 2.10, 3.00, 3.70, 4.15, 4.60, 5.00], [0.730, 0.640, 0.570, 0.545, 0.570, 0.650, 0.800, 0.910])
PALE = (255, 240, 210)          # the dots above the lateral line
PINK = (255, 166, 116)          # and those along and below it
LATERAL_LINE = ([1.20, 2.00, 3.30, 4.42, 5.10], [0.800, 0.780, 0.745, 0.712, 0.706])
WHITE = (255, 253, 246)


def strewn(mask, x, d, t):
    """Where the dots lie: (column, row, radius, height by width, pink) in texels, never nearer to each
    other than a distance that varies little, so that they are spread evenly but not in rows."""
    placed = []
    chance = lambda i, seed: float(paintkit.cell_random(i, 0, seed))
    x0, x1 = np.nonzero(mask.any(axis=0))[0][[0, -1]]
    y1 = np.nonzero(mask.any(axis=1))[0][-1]
    for i in range(14000):
        px, py = int(x0 + chance(i, 41) * (x1 - x0)), int(chance(i, 42) * y1)
        # A dot across a joint would tear when the fish bends, and one just before it would show twice.
        if not mask[py, px] or any(-7.0 < (d[py, px] - joint) * DENSITY < 3.5 for joint in JOINTS):
            continue
        at, girth, size = d[py, px], t[py, px], chance(i, 43)
        edge = np.interp(at, *BELLY_EDGE)
        # none on the head and the nape, and only a few reach down into the orange
        if not 1.30 < at < 4.99 or girth < np.interp(at, [1.3, 1.9, 2.5], [0.36, 0.26, 0.13]) or girth > edge - 0.005:
            continue
        low = float(step(0.34, 0.46, girth))
        stalk = float(step(3.7, 4.7, at))
        radius = 1.40 + 0.40 * size + low * (0.10 + 0.35 * size) - 0.12 * stalk
        gap = 5.3 + 1.5 * low - 0.8 * stalk + 1.4 * chance(i, 44)
        if x[py, px] * DENSITY > radius + 2.0 and all(np.hypot(px - column, py - row) > gap + radius + r for column, row, r, _, _ in placed):
            placed.append((px, py, radius, 0.85 + 0.35 * chance(i, 45), chance(i, 46) < low))
    return placed


def paint_dots(colour, dots, coarse):
    """Crisp round dots: pale ones, and pink ones with a thin pale rim."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    pale, pink = np.zeros((HEIGHT, WIDTH)), np.zeros((HEIGHT, WIDTH))
    for px, py, radius, tall, is_pink in dots:
        box = np.s_[max(py - 7, 0):py + 8, max(px - 7, 0):px + 8]
        away = np.hypot((xs[box] - px) * np.sqrt(tall), (ys[box] - py) / np.sqrt(tall)) - radius
        pale[box] = np.maximum(pale[box], (0.55 * step(1.6, 0.6, away)) if is_pink else step(0.55, -0.35, away))
        if is_pink:
            pink[box] = np.maximum(pink[box], step(0.45, -0.45, away))
    share = 0.75 if coarse else 1.0
    return mix(mix(colour, PALE, 0.92 * share * pale), PINK, 0.96 * share * pink)


def paint_skin(mask, attrs, dots, coarse=False):
    y, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    edge = np.interp(d, *BELLY_EDGE)
    s = t / edge
    colour = ramp(s + 0.05 * (noise(d * 2.6, t * 6, 21) - 0.5), *BACK_TO_FLANK)
    # Dark, blurred bars low on the side, uneven in width and strength and clearest behind the middle. They fade
    # out above the lateral line and reach down to the orange.
    wave = 0.5 + 0.5 * np.sin(2 * np.pi * (d / 0.27 + 0.55 * noise(d * 2.3, s * 2.0, 33)))
    bars = step(0.30, 0.85, wave) * (0.65 + 0.35 * noise(d * 3.1, 0.5, 34)) * step(0.56, 0.78, s) * np.interp(d, [1.3, 1.8, 2.8, 4.5, 4.9], [0.0, 0.6, 1.0, 1.0, 0.3])
    colour = mix(colour, (78, 80, 70), 0.62 * bars)
    # The scales are too small to see: a fine grain, no more.
    line = ys // 2
    grain = paintkit.cell_random((xs + line % 2) // 2, line, 23) - 0.5
    colour *= (1 + 0.055 * grain * step(0.08, 0.25, t) + 0.05 * (noise(d * 6, t * 9, 1) - 0.5))[..., None]
    colour *= (1 - 0.10 * (np.abs(y - np.interp(d, *LATERAL_LINE)) < 0.006) * (d > 1.25) * (k > 2.5))[..., None]

    # The orange of the belly, with a soft and slightly ragged border.
    ragged = 0.030 * (noise(d * 9, t * 14, 25) - 0.5) + 0.018 * (paintkit.cell_random(xs // 2, ys // 2, 26) - 0.5)
    belly = ramp(np.clip((t - edge) / np.maximum(1 - edge, 0.05), 0, 1), *ORANGE) * (1 + 0.06 * (noise(d * 7, t * 8, 28) - 0.5))[..., None]
    colour = mix(colour, belly, step(-0.045, 0.035, t - edge + ragged) * step(5.02, 4.70, d))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 1.0], [0.88, 0.95, 1.0, 1.03, 1.03, 1.0, 1.0])[..., None]
    colour *= (1 - 0.10 * (ring > FIRST_CAUDAL) * step(0.15, 0.35, t))[..., None]     # the flesh turns towards the light where it ends
    colour = paint_dots(colour, dots, coarse)
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)
    # shadow behind the gill cover
    return colour * (1 - 0.36 * step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 1.8) * (k < 6.4))[..., None]


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Smooth and without dots: a slate-green crown, an olive-yellow snout, cheek and gill cover, a pale throat."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 10, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), [0.0, 1.0, 2.0, 2.8, 3.3, 3.8, 4.4, 5.2, 6.0, 7.0],
                [(88, 92, 70), (96, 100, 76), (112, 115, 84), (132, 132, 94), (156, 148, 100), (180, 164, 106), (204, 182, 114), (226, 200, 130), (246, 214, 158), (255, 214, 164)])
    head = mix(head, (212, 192, 108), 0.62 * step(0.26, 0.04, d) * step(0.3, 2.0, k))      # the yellowish snout
    head = mix(head, (248, 212, 112), 0.72 * np.exp(-((d - 1.05) / 0.13) ** 2 - ((y - 0.74) / 0.20) ** 2))     # the golden plate of the gill cover
    head = mix(head, (112, 100, 70), 0.42 * np.exp(-((d - 0.68) / 0.10) ** 2 - ((y - 0.72) / 0.10) ** 2))      # a dusky cheek behind the eye
    head *= (1 + 0.08 * (fleck - 0.5))[..., None]

    # Relief: the edge of the preopercle with its crease, light on the plate behind it.
    behind = ring > PREOPERCLE
    width = np.where(behind, ring - PREOPERCLE, (PREOPERCLE - ring) * 0.75) * 0.34      # about units from that edge
    sides = (k > 2.4) * (k < 6.6)
    head *= (1 - 0.15 * sides * ~behind * step(0.070, 0.0, width))[..., None]
    head = mix(head, (250, 228, 158), 0.34 * sides * behind * step(0.012, 0.026, width) * step(0.080, 0.036, width))
    head = mix(head, (92, 78, 44), 0.55 * sides * behind * (width < 0.012))
    seam, _ = paintkit.polyline_distance(d, y, [(0.86, 0.545), (1.00, 0.480), (1.16, 0.470)])
    head = mix(head, (134, 110, 62), 0.45 * (seam < 0.0075) * sides)
    # pale skin along the free edge of the gill cover
    head = mix(head, (244, 222, 170), 0.45 * (ring > GILL_RING - 0.07) * (k > 2.6) * (k < 6.6))
    head = mix(head, (104, 86, 48), 0.40 * (np.abs(ring - GILL_RING + 0.095) < 0.025) * (k > 2.8) * (k < 6.4))

    # The upper jaw bone: a slim plate from the snout to just behind the eye, rounded at its end.
    away, along = paintkit.segment_distance(d, y, (0.10, 0.690), (0.618, 0.535))
    away -= np.interp(along, [0.0, 0.3, 0.75, 1.0], [0.004, 0.015, 0.030, 0.033])
    head = mix(head, (216, 194, 116), 0.65 * (away < 0))
    head = mix(head, (246, 226, 154), 0.40 * (away < 0) * (away > -0.020) * (y > 0.722 - 0.30 * d) * step(0.15, 0.4, along))
    head = mix(head, (84, 72, 42), 0.60 * (away >= 0) * (away < 0.0135))
    head = mix(head, (70, 48, 36), 0.80 * (d < 0.61) * (np.abs(y - mouth(d)) < 0.0085))
    # a nostril in front of the eye
    return mix(head, (40, 38, 28), 0.75 * (np.abs(d - 0.245) < 0.015) * (np.abs(y - 0.832) < 0.013))


def paint_jaw(attrs):
    """Pale yellow with an orange tip."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0], [(226, 200, 128), (240, 212, 140), (250, 224, 164), (255, 226, 180)])
    colour = mix(colour, (250, 158, 74), 0.70 * step(0.20, 0.05, d))
    colour *= (1 + 0.06 * (noise(d * 12, k * 5, 6) - 0.5) - 0.18 * step(0.12, 0.07, d))[..., None]      # its blunt front gets more light than its sides
    return mix(colour, (120, 84, 52), 0.35 * (k < 1.14))


def paint_eye(attrs):
    """A dusky iris with a bright golden ring around a large black pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.2, 0.4, 0.95], [(176, 160, 116), (150, 138, 98), (116, 112, 82), (84, 84, 64)])
    colour = np.where(((radius > 0.53) & (radius < 0.70))[..., None], (255, 226, 150), colour)
    colour = np.where((radius <= 0.53)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.95)[..., None], (50, 48, 34), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.2], [(186, 168, 112), (160, 150, 104), (124, 124, 88), (100, 104, 78)])
    colour = np.where((radius > 1.04)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.024), np.abs(b - 0.026)) < 0.0100)[..., None], (250, 250, 244), colour)


THIN = 0.0062   # half the thickness of a drawn ray


def cut(m, dip=0.03):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.0)


def white_edge(m, colour, alpha, count, coarse):
    """The white leading edge, the mark of every char: along the first ray and the tips of the `count` rays
    that end on that edge. Wider in the picture for afar, where it would else be thinner than a pixel."""
    front = [m.rays[0][0], *(ray[1] for ray in m.rays[:count])]
    away, _ = paintkit.polyline_distance(m.p, m.q, front)
    width = (0.095 if coarse else 0.056) * np.interp(np.hypot(m.p - front[0][0], m.q - front[0][1]), [0.05, 0.28], [0.45, 1.0])
    alpha = alpha | (away < 0.010) | (away < width) & m.inside & (m.along <= 1.0)     # an unbroken edge, not scalloped
    colour = mix(colour, (255, 196, 150), 0.6 * step(width + 0.014, width, away))
    return np.where((away < width)[..., None], WHITE, colour), alpha


def paint_dorsal(m, coarse):
    """Plain grey-green, a little lighter along the rays and towards the edge: no pattern."""
    colour = ramp(m.along, [0.0, 0.4, 0.8, 1.0], [(128, 130, 98), (146, 146, 110), (164, 162, 124), (186, 182, 146)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.14 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, (200, 194, 152), 0.34 * (m.ray < THIN) * (m.cell >= 2))
    return mix(colour, (240, 236, 214), 0.75 * step(0.84, 0.93, m.along) * step(0.55, 0.30, m.position)), cut(m)


def paint_adipose(m, coarse):
    """Fleshy, without rays, olive with a yellowish edge."""
    return ramp(m.along, [0.0, 0.4, 0.8, 1.0], [(126, 126, 92), (156, 148, 100), (196, 178, 112), (206, 186, 118)]), m.inside & (m.along <= 1.0)


def paint_red(seed, count, light=1.0):
    """Anal and paired fins: red-orange, deeper between the rays, with the white leading edge."""
    def painter(m, coarse):
        colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(246, 128, 62), (248, 104, 42), (246, 92, 34), (250, 122, 58)])
        colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, seed) - 0.5))[..., None]
        colour = mix(colour, (186, 58, 26), 0.40 * (m.ray < THIN) * step(0.06, 0.2, m.along))
        return white_edge(m, light * colour, cut(m), count, coarse)
    return painter


def paint_caudal(m, coarse):
    """Grey-green and dusky towards the fork, pale along the upper tip, orange along the lower edge."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 0.92, 1.0], [(160, 150, 112), (146, 140, 106), (134, 130, 100), (128, 122, 96), (150, 142, 114)])
    place = m.position * 2 - 1      # -1 at the lower edge, 1 at the upper one
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    colour = mix(colour, (190, 180, 138), 0.26 * (m.ray < THIN) * step(0.12, 0.35, m.along))
    colour = mix(colour, (255, 128, 48), 0.92 * step(-0.48, -0.80, place) * step(0.05, 0.35, m.along))
    colour = mix(colour, (244, 238, 214), 0.80 * step(0.50, 0.90, place) * step(0.35, 0.85, m.along))
    return mix(colour, (255, 214, 172), 0.75 * step(-0.90, -0.96, place) * step(0.45, 0.8, m.along)), cut(m, 0.0)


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
    dots = strewn(skin, skin_attrs[..., 0], skin_attrs[..., 2] + LENGTH / 2, skin_attrs[..., 5])
    colour[skin] = paint_skin(skin, skin_attrs, dots)[skin]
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
    small, share = averaged(paint_skin(skin, skin_attrs, dots, coarse=True), skin, LAYOUT["skin"], (xs.max() + 1 - x, ys.max() + 1 - y))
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
    painters = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_red(11, 4), "pelvic": paint_red(12, 2, 0.90), "caudal": paint_caudal,
                "pectoral": paint_red(14, 2, 0.90)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        place = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        place.p, place.q, place.rays = attrs[..., 0], attrs[..., 1], parts[name].rays
        fin_colour, fin_alpha = painter(place, False)
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
        if name in COARSE_FINS:
            fin_colour, fin_alpha = painter(place, True)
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
    flop.track("root", "position", lambda phase: (0, -0.40 + 0.34 * max(0.0, -curl(phase)), 0))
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
