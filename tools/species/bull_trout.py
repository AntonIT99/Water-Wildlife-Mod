"""Bull trout (Salvelinus confluentus), the hunting char of cold mountain rivers: model, texture and animations.

    python tools/species/bull_trout.py            writes the three asset files
    python tools/species/bull_trout.py --layout   writes a texture that shows the layout instead

An adult of 50 cm total length at real size: 16 units to the block, so 8 units from the snout to
the tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above
the entity's origin, with the belly at 0.2. Outline and fins are measured on photographs of living fish
from the side: head 24.5 % of the total length, broad and flat on top, with the eye close under the crown and
an upper jaw that reaches well behind it; greatest depth 18 %, tail stalk 8 %, dorsal fin from 46 to 57 %, pelvic
fins at 51 %, anal fin from 67 to 76 %, adipose fin at 75 %, tail forked by 3 %. The colours are those of an
ordinary adult of a river, not of a spawning male.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Face, Fin, Loft, Mesh, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "bull_trout"
WIDTH, HEIGHT = 512, 256
DENSITY = 59        # texels per unit: a texel is about 1 mm of fish
EYE_DENSITY = 128
FAR_STEP = 4        # the picture seen from afar holds one texel for so many of these, each way
LENGTH = 8.0


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.20, 1.365, 0.400, 0.385),
    (2.30, 1.575, 0.262, 0.440),
    (2.90, 1.640, 0.218, 0.455),
    (3.50, 1.660, 0.200, 0.450),
    (4.10, 1.638, 0.208, 0.425),
    (4.75, 1.560, 0.258, 0.372),
    (5.50, 1.424, 0.385, 0.285),
    (6.35, 1.290, 0.575, 0.186),
    (7.00, 1.268, 0.642, 0.108),
    (7.30, 1.268, 0.642, 0.064),
])
JOINTS = (4.75, 6.35, 7.00)       # body | rear | tail | caudal fin
AXIS = 0.955                      # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.37, 0.026), (0.69, 0.110), (0.895, 0.265), (1.00, 0.51), (0.960, 0.735), (0.63, 0.925)]
TAIL_SHAPE = [(0.42, 0.040), (0.75, 0.150), (0.93, 0.310), (1.00, 0.50), (0.93, 0.70), (0.60, 0.90)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Point 3 is the edge of the
# skull over the eye; between points 3 and 4 lies the flat that carries the eye, between 4 and 5 the
# upper jaw bone. The crown is broad and nearly level, so the eye sits high, right under its edge.
HEAD = [
    # tip of the snout, blunt and wide
    [(0.000, 0.000, 0.972), (0.004, 0.056, 0.968), (0.014, 0.100, 0.954), (0.028, 0.126, 0.928), (0.040, 0.137, 0.893), (0.044, 0.134, 0.860),
     (0.026, 0.068, 0.858), (0.012, 0.000, 0.858)],
    [(0.130, 0.000, 1.100), (0.130, 0.106, 1.095), (0.136, 0.181, 1.074), (0.148, 0.219, 1.024), (0.162, 0.239, 0.908), (0.162, 0.234, 0.834),
     (0.162, 0.117, 0.831), (0.162, 0.000, 0.831)],
    # front and rear edge of the eye
    [(0.430, 0.000, 1.204), (0.430, 0.140, 1.199), (0.430, 0.230, 1.180), (0.432, 0.268, 1.136), (0.440, 0.306, 0.872), (0.440, 0.298, 0.789),
     (0.440, 0.149, 0.786), (0.440, 0.000, 0.786)],
    [(0.765, 0.000, 1.280), (0.765, 0.158, 1.275), (0.765, 0.258, 1.254), (0.767, 0.300, 1.196), (0.780, 0.350, 0.820), (0.780, 0.342, 0.727),
     (0.780, 0.171, 0.724), (0.780, 0.000, 0.724)],
    # the corner of the mouth, well behind the eye; its last points are the lower jaw
    [(0.960, 0.000, 1.308), (0.960, 0.166, 1.302), (0.960, 0.274, 1.280), (0.964, 0.322, 1.226), (0.985, 0.374, 0.810), (0.990, 0.366, 0.688),
     (0.990, 0.290, 0.512), (0.990, 0.000, 0.448)],
    # edge of the preopercle, sweeping forward to the throat
    [(1.360, 0.000, 1.398), (1.360, 0.184, 1.391), (1.360, 0.311, 1.355), (1.366, 0.370, 1.256), (1.424, 0.414, 0.930), (1.374, 0.398, 0.652),
     (1.270, 0.302, 0.432), (1.170, 0.000, 0.402)],
    # rear edge of the gill cover
    [(1.745, 0.000, 1.470), (1.755, 0.200, 1.460), (1.800, 0.342, 1.410), (1.880, 0.412, 1.276), (1.965, 0.444, 0.930), (1.910, 0.424, 0.630),
     (1.700, 0.290, 0.358), (1.520, 0.000, 0.340)],
]
STEP = (0.0, 0.0, 0.012, 0.028, 0.038, 0.034, 0.016, 0.0)  # how far the gill cover stands out from the shoulder
JAW_LINE = [0.044, 0.162, 0.440, 0.990]     # d of the points that shape both jaws


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, JAW_LINE, [0.860, 0.834, 0.789, 0.688])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lip, side and lower edge of the lower jaw; at the corner of the mouth they meet the head."""
    w = scale * np.interp(d, JAW_LINE, [0.134, 0.234, 0.298, 0.366])
    m, b = mouth(d), np.interp(d, JAW_LINE, [0.732, 0.645, 0.550, 0.436])
    return [(w, m, z(d)), (0.80 * w, b + 0.31 * (m - b), z(d)), (0, b, z(d))]


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.005, 0)], axis=1)
    # the flesh of the tail stalk ends in a blunt, rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.05, 0.10, 0.17, 0.22, 0.24, 0.21, 0.15, 0.06)
    return [
        *head,
        shoulder,
        section([2.28, 2.28, 2.30, 2.34, 2.37, 2.33, 2.18, 2.08], BODY_SHAPE),
        section(2.90, BODY_SHAPE),
        section(3.50, BODY_SHAPE),
        section(4.10, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(5.50, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


EYE_RING, CORNER_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 5, 6, 12, 14, 15
EYE = dict(d=0.602, y=1.022, radius=0.112)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.20    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (434, 2), "eye": (434, 112), "jaw": (434, 158), "mouth": (480, 112), "gills": (488, 112),
          "dorsal": (2, 162), "anal": (92, 162), "pectoral": (164, 162), "pelvic": (250, 162), "adipose": (434, 216),
          "far_skin": (316, 162), "far_caudal": (312, 200), "far_dorsal": (336, 200), "far_anal": (362, 200),
          "far_pectoral": (384, 200), "far_pelvic": (408, 200)}
# Fins with a coarse picture of their own: from afar their rays would flicker and the white edges be lost.
COARSE_FINS = {"caudal": ["caudal_fin"], "dorsal": ["dorsal_fin_1"], "anal": ["anal_fin"],
               "pectoral": ["pectoral_right", "pectoral_left"], "pelvic": ["pelvic_right", "pelvic_left"]}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 3.68, 4.56
ANAL_START, ANAL_END = 5.36, 6.10
ADIPOSE_START, ADIPOSE_END = 5.86, 6.10


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # Three unbranched rays lean on each other in front. The fin is low and its hind edge almost straight.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.05], np.linspace(DORSAL_START + 0.11, DORSAL_END, 11)])
    dorsal = lean(bases, [0.26, 0.52, 0.725, 0.775, 0.755, 0.710, 0.655, 0.600, 0.545, 0.490, 0.440, 0.395, 0.350],
                  np.interp(np.arange(13), [0, 2, 12], [42, 44, 57]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.05], np.linspace(ANAL_START + 0.10, ANAL_END, 9)])
    anal = lean(bases, [0.26, 0.50, 0.690, 0.720, 0.685, 0.620, 0.550, 0.480, 0.415, 0.355, 0.300],
                np.interp(np.arange(11), [0, 2, 10], [42, 44, 54]), down=True)
    # The adipose fin: a fleshy paddle on a narrow foot.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (5.965, 1.448)), (foot(5.910), (6.080, 1.525)), (foot(5.960), (6.200, 1.556)),
               (foot(6.010), (6.300, 1.530)), (foot(6.055), (6.335, 1.460)), (foot(ADIPOSE_END), (6.270, 1.392))]

    # Tail fin: broad, only slightly forked, with blunt lobes.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [7.755, 7.770, 7.806, 7.862, 7.934, 7.985, LENGTH])
    wide = np.interp(share, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], [0, 0.142, 0.294, 0.456, 0.622, 0.708, 0.768])
    caudal = [((7.035 + 0.07 * (1 - s), AXIS + 0.285 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.36, 0.52, 0.69, 0.82, 0.925, 0.965, 0.940])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-33, -12, 3]))
        base = np.array([0.03 * t, 0.082 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [0.36, 0.50, 0.61, 0.690, 0.715, 0.690])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-34, -9, 9]))
        pelvic.append(((0.0, 0.070 * t), (length * np.cos(angle), 0.070 * t + length * np.sin(angle))))
    return {
        "dorsal": Fin(dorsal, [0, 2, 6, 12]),
        "anal": Fin(anal, [0, 2, 5, 10]),
        "adipose": Fin(adipose, [0, 2, 5], embed=0.06),
        "caudal": Fin(caudal, [0, 2, 6, 10, 14, 18, 20], embed=0.12),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], embed=0.14),
        "pelvic": Fin(pelvic, [0, 3, 9], embed=0.09),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.292, 0.452, z(1.885)])
PECTORAL_ALONG = unit([0.40, -0.17, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.172, 0.296, z(4.080)])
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
    model.bone("root", None, (0, 0.93, 0))
    body = model.bone("body", "root", (0, 0.93, z(2.90)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.665, z(1.010)))
    model.bone("dorsal_fin_1", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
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
    for index, mesh, reach, inset in ((FIRST_REAR, rear, 0.20, 0.034), (FIRST_TAIL, tail, 0.15, 0.030), (FIRST_CAUDAL, caudal, 0.10, 0.025)):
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
        ring = np.array([(0, lip[1] - tongue, z(d)), (lip[0], lip[1] + 0.004, z(d)), *below])
        ring[:, 2] -= np.interp(d, [0.060, 0.36], [0.028, 0.0]) * (1 - ring[:, 0] / lip[0])   # round when seen from above
        return ring
    chin = Loft([jaw_ring(0.050, 0.96, tongue=0.004), jaw_ring(0.172, 0.98), jaw_ring(0.440, 0.99), jaw_ring(1.010, 1.015) - (0, 0.006, 0)], DENSITY, anchor=1)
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
    for name, bone in (("dorsal", "dorsal_fin_1"), ("adipose", "adipose_fin"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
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
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, without=("jaw",), tolerance=0.007)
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
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((EYE_RING - 1, 3), (EYE_RING, 3), (EYE_RING, 4), (EYE_RING - 1, 4))])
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

    foot, rim, dome = circle(SOCKET, -0.010), circle(EYE_RIM, 0.016), circle(0.66, 0.038)
    faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for outer, inner in ((foot, rim), (rim, dome)) for j in range(8)]
    faces += [[dome[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
    for side in (1, -1):
        for face in faces:
            body.add([p * (side, 1, 1) for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * (side, 1, 1), island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)
    return [(point, uv) for point, uv, _ in circle(EYE_RIM, 0.035)[::2]]


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# From the back (0) round to the belly (1). Painted much lighter than the living fish looks, because a flank
# that faces east or west shows only half of it.
SKIN = ([0.00, 0.12, 0.26, 0.40, 0.52, 0.64, 0.74, 0.84, 0.92, 1.00],
        [(84, 84, 58), (98, 98, 67), (126, 126, 86), (158, 157, 109), (182, 179, 128), (204, 198, 150), (228, 218, 174), (249, 238, 204), (255, 247, 226), (255, 251, 238)])
PALE = (255, 244, 190)          # the spots of the back
AMBER = (255, 200, 98)          # those of the flank
PINK = (255, 188, 148)          # and the lowest ones
LATERAL_LINE = ([1.80, 2.90, 4.75, 6.35, 7.30], [1.120, 1.090, 1.020, 0.960, 0.955])
WHITE = (255, 253, 246)


def strewn(mask, x, d, t):
    """Where the spots lie: (column, row, radius, height by width, place between back and belly) in texels, never
    nearer to each other than a distance that varies a little, so that they are spread evenly but not in rows."""
    placed = []
    chance = lambda i, seed: float(paintkit.cell_random(i, 0, seed))
    x0, x1 = np.nonzero(mask.any(axis=0))[0][[0, -1]]
    y1 = np.nonzero(mask.any(axis=1))[0][-1]
    for i in range(20000):
        px, py = int(x0 + chance(i, 41) * (x1 - x0)), int(chance(i, 42) * y1)
        # A spot across a joint would tear when the fish bends, and one just before it would show twice.
        if not mask[py, px] or any(-6.0 < (d[py, px] - joint) * DENSITY < 3.0 for joint in JOINTS):
            continue
        at, girth, size = d[py, px], t[py, px], chance(i, 43)
        # none on the head and the pale belly
        if not 2.02 < at < 7.14 or not 0.045 < girth < 0.735 + 0.05 * chance(i, 47):
            continue
        low = float(step(0.22, 0.50, girth))
        radius = (0.95 + 0.50 * size + low * (0.20 + 0.60 * size)) * np.interp(girth, [0.62, 0.78], [1.0, 0.8]) * np.interp(at, [5.0, 7.0], [1.0, 0.85])
        gap = (3.5 + 1.4 * low + 3.4 * chance(i, 44) ** 2) * np.interp(at, [5.0, 7.0], [1.0, 0.78])
        if x[py, px] * DENSITY > radius + 1.5 and all(np.hypot(px - column, py - row) > gap + radius + r for column, row, r, _, _ in placed):
            placed.append((px, py, radius, 0.85 + 0.35 * chance(i, 45), girth + 0.16 * (chance(i, 46) - 0.5)))
    return placed


def paint_dots(colour, dots, coarse):
    """Round spots, each within a faintly darker ring: pale yellow above, amber on the flank, pinkish below."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    for px, py, radius, tall, place in dots:
        box = np.s_[max(py - 6, 0):py + 7, max(px - 6, 0):px + 7]
        away = np.hypot((xs[box] - px) * np.sqrt(tall), (ys[box] - py) / np.sqrt(tall)) - radius - 0.7 * coarse    # larger from afar, or averaging would lose them
        tone = ramp(np.array(place), [0.10, 0.30, 0.44, 0.60, 0.72], [mix(np.array(PALE), (190, 180, 120), 0.35), PALE, AMBER, AMBER, PINK])
        part = colour[box]
        if not coarse:
            part = mix(part, part * 0.86, step(1.7, 0.6, away))
        colour[box] = mix(part, tone, (0.90 if coarse else 0.94) * step(0.55, -0.40, away))
    return colour


def paint_skin(mask, attrs, dots, coarse=False):
    y, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    # The slim tail stalk is dark almost all the way round.
    shade = t * np.interp(d, [2.0, 4.5, 6.4, 7.1], [1.0, 1.0, 0.86, 0.84]) + 0.045 * (noise(d * 1.8, t * 6, 21) - 0.5)
    colour = ramp(shade, *SKIN)
    # Large, faint clouds, as darker bars low on the side.
    cloud = 0.5 + 0.5 * np.sin(2 * np.pi * (d / 0.46 + 0.7 * noise(d * 1.5, t * 3.0, 33)))
    colour = mix(colour, (112, 110, 68), 0.20 * step(0.45, 0.95, cloud) * step(0.30, 0.46, t) * step(0.80, 0.62, t) * np.interp(d, [1.9, 2.4, 6.0, 7.0], [0.0, 1.0, 1.0, 0.4]))
    # The scales are small: a fine grain in rows, no more.
    line = ys // 2
    grain = paintkit.cell_random((xs + line % 2) // 2, line, 23) - 0.5
    colour *= (1 + (0.075 * grain + 0.030 * ((line % 2) - 0.5)) * step(0.85, 0.70, t) + 0.05 * (noise(d * 4, t * 9, 1) - 0.5))[..., None]
    # The lateral line, a hair darker than the skin.
    colour *= (1 - 0.11 * (np.abs(y - np.interp(d, *LATERAL_LINE)) < 0.0085) * (d > 1.9) * (k > 2.5))[..., None]
    # a breath of warm yellow where the flank turns to the belly
    colour = mix(colour, (255, 214, 126), 0.30 * np.exp(-((t - 0.76) / 0.09) ** 2) * np.interp(d, [1.9, 2.6, 5.5, 7.0], [0.2, 1.0, 1.0, 0.5]))

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.32, 0.50, 0.68, 1.0], [0.88, 0.95, 1.0, 1.03, 1.03, 1.0, 1.0])[..., None]
    colour *= (1 - 0.10 * (ring > FIRST_CAUDAL) * step(0.15, 0.35, t))[..., None]     # the flesh turns towards the light where it ends
    colour = paint_dots(colour, dots, coarse)
    colour = np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)
    # shadow behind the gill cover
    return colour * (1 - 0.36 * step(GILL_RING + 1.13, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 1.8) * (k < 6.4))[..., None]


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Without spots: a dark olive crown, a brassy olive cheek clouded with darker olive, a pale throat."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 7, block(t) * 13, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), [0.0, 1.0, 2.0, 2.8, 3.3, 3.8, 4.4, 5.2, 6.0, 7.0],
                [(76, 72, 44), (82, 78, 47), (98, 93, 55), (122, 114, 68), (152, 140, 84), (180, 164, 102), (204, 186, 122), (232, 214, 160), (252, 238, 202), (255, 246, 222)])
    head = mix(head, (124, 112, 74), 0.45 * step(0.34, 0.10, d) * step(4.8, 3.6, k))       # a dusky snout
    head = mix(head, (198, 184, 132), 0.60 * step(0.070, 0.035, d))       # whose blunt front faces away from the light
    # Clouds of darker olive on the cheek and the upper gill cover.
    cloud = 0.55 * noise(d * 5.5 + y * 2, y * 7 - d * 2, 8) + 0.45 * noise(d * 13 - y * 5, y * 12 + d * 5, 18)
    head = mix(head, (104, 98, 60), 0.62 * step(0.44, 0.70, cloud) * step(2.6, 3.2, k) * step(5.0, 4.3, k) * (d > 0.75))
    head = mix(head, (232, 214, 144), 0.45 * np.exp(-((d - 1.72) / 0.16) ** 2 - ((y - 0.86) / 0.20) ** 2))     # a gleam on the gill cover
    head *= (1 + 0.08 * (fleck - 0.5))[..., None]

    # Relief: the edge of the preopercle with its crease, light on the plate behind it.
    curve = [(1.24, 1.240), (1.36, 1.130), (1.418, 0.980), (1.424, 0.840), (1.380, 0.690), (1.270, 0.560), (1.120, 0.460)]
    width, _ = paintkit.polyline_distance(d, y, curve)
    behind = d > np.interp(y, [c[1] for c in curve[::-1]], [c[0] for c in curve[::-1]])
    sides = (k > 2.95) * (k < 6.6)
    head *= (1 - 0.15 * sides * ~behind * step(0.100, 0.0, width))[..., None]
    head = mix(head, (246, 232, 176), 0.32 * sides * behind * step(0.012, 0.030, width) * step(0.115, 0.050, width))
    head = mix(head, (84, 74, 44), 0.50 * sides * (width < 0.0125))
    seam, _ = paintkit.polyline_distance(d, y, [(1.37, 0.660), (1.60, 0.560), (1.88, 0.555)])
    head = mix(head, (128, 112, 70), 0.45 * (seam < 0.0105) * sides)
    # pale skin along the free edge of the gill cover
    head = mix(head, (240, 226, 180), 0.45 * (ring > GILL_RING - 0.055) * (k > 2.6) * (k < 6.6))
    head = mix(head, (96, 84, 52), 0.40 * (np.abs(ring - GILL_RING + 0.075) < 0.020) * (k > 2.8) * (k < 6.4))

    # The upper jaw bone: a long, strong plate from the snout to well behind the eye, wider and rounded at its end.
    away, along = paintkit.segment_distance(d, y, (0.150, 0.874), (0.975, 0.722))
    away -= np.interp(along, [0.0, 0.3, 0.75, 1.0], [0.006, 0.026, 0.046, 0.054])
    head = mix(head, (218, 200, 136), 0.60 * (away < 0))
    head = mix(head, (250, 238, 190), 0.42 * (away < 0) * (away > -0.030) * (y > 0.905 - 0.186 * d) * step(0.15, 0.4, along))
    head = mix(head, (92, 82, 50), 0.52 * (away >= 0) * (away < 0.0175) * step(0.08, 0.30, along))
    head = mix(head, (66, 46, 36), 0.80 * (d < 0.985) * (np.abs(y - mouth(d)) < 0.0115))
    # a nostril in front of the eye
    return mix(head, (38, 34, 24), 0.75 * (np.abs(d - 0.335) < 0.021) * (np.abs(y - 1.062) < 0.018))


def paint_jaw(attrs):
    """Whitish below, dusky along the lip and at the strong tip."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.4, 2.0, 3.0], [(206, 188, 134), (234, 216, 166), (252, 238, 200), (255, 244, 218)])
    colour = mix(colour, (150, 128, 88), 0.65 * step(0.32, 0.07, d) * step(3.2, 1.6, k))
    colour *= (1 + 0.06 * (noise(d * 8, k * 5, 6) - 0.5) - 0.18 * step(0.17, 0.10, d))[..., None]      # its blunt front gets more light than its sides
    return mix(colour, (104, 80, 54), 0.40 * (k < 1.14))


def paint_eye(attrs):
    """An olive iris with a bright brassy ring around a large black pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius = np.hypot(a, b) / EYE["radius"]
    colour = ramp(b / EYE["radius"], [-0.95, -0.2, 0.4, 0.95], [(176, 160, 116), (150, 138, 98), (116, 112, 82), (84, 84, 64)])
    colour = np.where(((radius > 0.53) & (radius < 0.70))[..., None], (255, 226, 150), colour)
    colour = np.where((radius <= 0.53)[..., None], (12, 12, 16), colour)
    colour = np.where((radius > 0.95)[..., None], (50, 48, 34), colour)
    rim = ramp(b / EYE["radius"], [-1.3, -0.4, 0.4, 1.2], [(186, 168, 112), (160, 150, 104), (124, 124, 88), (100, 104, 78)])
    colour = np.where((radius > 1.04)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.024), np.abs(b - 0.026)) < 0.0100)[..., None], (250, 250, 244), colour)


THIN = 0.0088   # half the thickness of a drawn ray


def cut(m, dip=0.03):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.0)


def white_edge(m, colour, alpha, count, coarse, broad):
    """The white leading edge, the mark of every char: along the first ray and the tips of the `count` rays
    that end on that edge. Wider in the picture for afar, where it would else be thinner than a pixel."""
    front = [m.rays[0][0], *(ray[1] for ray in m.rays[:count])]
    away, _ = paintkit.polyline_distance(m.p, m.q, front)
    width = (0.125 if coarse else broad) * np.interp(np.hypot(m.p - front[0][0], m.q - front[0][1]), [0.07, 0.38], [0.45, 1.0])
    alpha = alpha | (away < 0.014) | (away < width) & m.inside & (m.along <= 1.0)     # an unbroken edge, not scalloped
    colour = mix(colour, (92, 84, 58), 0.45 * step(width + 0.045, width + 0.010, away))     # the web is darkest right behind it
    return np.where((away < width)[..., None], WHITE, colour), alpha


def paint_dorsal(m, coarse):
    """Plain olive grey, paler along the rays and at the front corner. No spots: that is how the fish is told from a brook trout."""
    colour = ramp(m.along, [0.0, 0.4, 0.8, 1.0], [(120, 116, 76), (142, 138, 92), (160, 155, 108), (180, 174, 128)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 5, 7) - 0.5) - 0.14 * step(0.12, 0.0, m.along))[..., None]
    colour = mix(colour, (204, 196, 146), 0.36 * (m.ray < THIN) * (m.cell >= 2))
    return mix(colour, (236, 230, 200), 0.70 * step(0.86, 0.94, m.along) * step(0.50, 0.25, m.position)), cut(m)


def paint_adipose(m, coarse):
    """Fleshy, without rays, olive with a paler edge."""
    return ramp(m.along, [0.0, 0.4, 0.8, 1.0], [(112, 108, 68), (138, 132, 84), (170, 162, 108), (192, 182, 126)]), m.inside & (m.along <= 1.0)


def paint_lower(seed, count, broad, light=1.0):
    """Anal and paired fins: olive at the root, amber further out, dusky between the rays, with the white leading edge."""
    def painter(m, coarse):
        colour = ramp(m.along, [0.0, 0.25, 0.6, 1.0], [(172, 156, 104), (188, 152, 92), (206, 152, 84), (222, 168, 100)])
        colour = mix(colour, (138, 116, 72), 0.55 * step(0.62, 0.15, m.position) * step(1.0, 0.5, m.along))
        colour *= (1 + 0.08 * (noise(m.position * 26, m.along * 5, seed) - 0.5))[..., None]
        colour = mix(colour, (118, 86, 50), 0.26 * (m.ray < THIN) * step(0.06, 0.2, m.along))
        return white_edge(m, light * colour, cut(m), count, coarse, broad)
    return painter


def paint_caudal(m, coarse):
    """Olive grey with paler rays, amber towards the lower lobe, whose lower edge is white."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 0.92, 1.0], [(150, 144, 94), (142, 136, 90), (136, 129, 86), (126, 119, 80), (150, 140, 100)])
    place = m.position * 2 - 1      # -1 at the lower edge, 1 at the upper one
    colour = mix(colour, (214, 160, 90), 0.50 * step(0.1, -0.7, place) * step(0.05, 0.4, m.along))
    colour *= (1 + 0.08 * (noise(m.position * 40, m.along * 6, 13) - 0.5))[..., None]
    colour = mix(colour, (196, 184, 130), 0.30 * (m.ray < THIN) * step(0.12, 0.35, m.along))
    edge, along = paintkit.segment_distance(m.p, m.q, *m.rays[0])
    width = (0.105 if coarse else 0.056) * np.interp(along, [0.05, 0.35], [0.4, 1.0])
    colour = mix(colour, (92, 84, 58), 0.40 * step(width + 0.045, width + 0.010, edge))
    return np.where((edge < width)[..., None], WHITE, colour), cut(m, 0.0)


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
    for name, plain in (("mouth", (222, 186, 166)), ("gills", (92, 44, 34))):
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
    painters = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_lower(11, 4, 0.070), "pelvic": paint_lower(12, 2, 0.062, 0.86), "caudal": paint_caudal,
                "pectoral": paint_lower(14, 2, 0.056, 0.86)}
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

GAPE = 30       # degrees: a wide mouth, opened far for a fish of up to half its own length

def fold_dorsal(clip, degrees, sink):
    """Lays the dorsal fin back about its front base and lets it sink into the back."""
    clip.hold("dorsal_fin_1", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_1", "position", (0, -sink, 0))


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
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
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
    fold_dorsal(dart, 30, 0.05)
    dart.hold("anal_fin", "position", (0, 0.07, 0))
    clips["dart"] = dart

    # Out of the water: lying on its left side. Two bursts in which head and tail curl up off the
    # ground and slap back, then a pause with a twitch; gasping all the while. The root is lowered
    # so that the flank rests on the ground, and lifts a little when the fish arches the other way.
    flop = animkit.Clip(1.0, 24)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.48 + 0.48 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 7 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
    clips["gape"] = gape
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
