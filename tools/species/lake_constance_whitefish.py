"""Lake Constance whitefish (Coregonus wartmanni), the Blaufelchen: model, texture and animations.

    python tools/species/lake_constance_whitefish.py            writes the three asset files
    python tools/species/lake_constance_whitefish.py --layout   writes a texture that shows the layout instead

An adult of 40 cm total length at real size: 16 units to the block, so 6.4 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. Outline and fins are weighed from Bloch's plate of 1783, a later
engraving and photographs of preserved fish of this species: a small pointed head of 17 % of the total
length, greatest depth 20.5 % before the middle of the body, a thin tail stalk of 6.5 %, the dorsal fin
from 39 to 50 %, the adipose fin at 74 %, the scales end at 87 % and the tail is forked to 92.5 %. The
mouth is small, toothless and at the very tip, and ends before the eye. The colours of the living fish
follow photographs of its close relative Coregonus lavaretus.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "lake_constance_whitefish"
WIDTH, HEIGHT = 512, 256
DENSITY = 76        # texels per unit: a texel is about 0.8 mm of fish
EYE_DENSITY = 150
LENGTH = 6.4


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.80, 1.222, 0.500, 0.262),
    (1.06, 1.302, 0.420, 0.298),
    (1.50, 1.405, 0.305, 0.336),
    (1.95, 1.475, 0.232, 0.356),
    (2.40, 1.512, 0.200, 0.360),
    (2.85, 1.505, 0.214, 0.350),
    (3.35, 1.458, 0.265, 0.322),
    (3.80, 1.392, 0.343, 0.280),
    (4.35, 1.288, 0.474, 0.214),
    (4.90, 1.166, 0.648, 0.136),
    (5.25, 1.128, 0.712, 0.096),
    (5.54, 1.136, 0.704, 0.066),
    (5.80, 1.136, 0.704, 0.040),
])
JOINTS = (3.80, 4.90, 5.54)       # body | rear | tail | caudal fin
ROOT = 0.860                      # height about which the whole fish turns
FLOP_DROP = -0.50                 # lowers it onto its flank when it lies on its side
AXIS = 0.920                      # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. An upright oval, widest a little
# below its middle, so that most of the flank looks slightly upwards.
BODY_SHAPE = [(0.34, 0.030), (0.64, 0.115), (0.860, 0.270), (1.00, 0.555), (0.965, 0.765), (0.62, 0.935)]
TAIL_SHAPE = [(0.40, 0.040), (0.71, 0.145), (0.90, 0.300), (1.00, 0.54), (0.94, 0.74), (0.60, 0.91)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Point 3 is the edge of the
# skull over the eye; between points 3 and 4 of the third and fourth ring lies the flat that carries the eye.
HEAD = [
    # tip of the snout
    [(0.000, 0.000, 0.932), (0.003, 0.034, 0.928), (0.010, 0.060, 0.915), (0.018, 0.076, 0.897), (0.024, 0.082, 0.878), (0.024, 0.078, 0.860),
     (0.014, 0.040, 0.858), (0.006, 0.000, 0.858)],
    [(0.100, 0.000, 0.985), (0.100, 0.050, 0.981), (0.102, 0.090, 0.964), (0.106, 0.114, 0.934), (0.110, 0.126, 0.884), (0.110, 0.121, 0.842),
     (0.110, 0.060, 0.840), (0.110, 0.000, 0.840)],
    # corner of the mouth and front edge of the eye; the last points are the lower jaw
    [(0.236, 0.000, 1.034), (0.236, 0.066, 1.029), (0.236, 0.118, 1.010), (0.236, 0.147, 0.978), (0.238, 0.167, 0.836), (0.238, 0.160, 0.795),
     (0.238, 0.126, 0.734), (0.238, 0.000, 0.710)],
    # rear edge of the eye
    [(0.500, 0.000, 1.125), (0.500, 0.088, 1.118), (0.500, 0.158, 1.089), (0.500, 0.198, 1.036), (0.504, 0.226, 0.792), (0.504, 0.214, 0.698),
     (0.490, 0.158, 0.625), (0.480, 0.000, 0.602)],
    # edge of the preopercle, sweeping forward to the throat
    [(0.720, 0.000, 1.199), (0.720, 0.108, 1.191), (0.728, 0.192, 1.154), (0.742, 0.240, 1.078), (0.756, 0.268, 0.846), (0.736, 0.256, 0.660),
     (0.670, 0.182, 0.558), (0.610, 0.000, 0.560)],
    # rear edge of the gill cover
    [(0.930, 0.000, 1.265), (0.935, 0.122, 1.255), (0.960, 0.216, 1.208), (1.012, 0.272, 1.108), (1.070, 0.300, 0.866), (1.034, 0.287, 0.634),
     (0.900, 0.194, 0.488), (0.800, 0.000, 0.498)],
]
STEP = (0.0, 0.0, 0.008, 0.020, 0.026, 0.025, 0.012, 0.0)  # how far the gill cover stands out from the shoulder
JAW_LINE = [0.024, 0.110, 0.238]     # d of the points that shape both jaws
JAW_END = 0.264                      # the lower jaw reaches a little under the skin of the throat, which closes the seam


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, JAW_LINE, [0.860, 0.842, 0.795])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lip, side and lower edge of the lower jaw; at the corner of the mouth they meet the head."""
    line = [*JAW_LINE, JAW_END]
    w = scale * np.interp(d, line, [0.078, 0.121, 0.160, 0.169])
    m, b = mouth(d), np.interp(d, line, [0.814, 0.770, 0.710, 0.698])
    return [(w, m, z(d)), (0.78 * w, b + 0.30 * (m - b), z(d)), (0, b, z(d))]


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
        section([1.42, 1.42, 1.43, 1.45, 1.48, 1.45, 1.36, 1.30], BODY_SHAPE),
        section(1.95, BODY_SHAPE),
        section(2.55, BODY_SHAPE),
        section(3.20, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(4.35, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, EYE_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 2, 4, 5, 11, 13, 14
EYE = dict(d=0.366, y=0.916, radius=0.104)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.20    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (462, 2), "jaw": (462, 46), "mouth": (462, 80), "gills": (472, 80),
          "caudal": (2, 131), "dorsal": (84, 134), "anal": (172, 134), "pectoral": (172, 200), "pelvic": (244, 134), "adipose": (312, 134)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 2.50, 3.22
ANAL_START, ANAL_END = 4.26, 4.84
ADIPOSE_START, ADIPOSE_END = 4.62, 4.84


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # High and pointed: the first long rays are nearly three times as long as the last ones.
    bases = np.concatenate([[DORSAL_START, DORSAL_START + 0.045], np.linspace(DORSAL_START + 0.09, DORSAL_END, 11)])
    dorsal = lean(bases, [0.26, 0.55, 0.800, 0.835, 0.775, 0.695, 0.615, 0.540, 0.472, 0.412, 0.362, 0.322, 0.290],
                  np.interp(np.arange(13), [0, 3, 12], [33, 35, 50]))
    bases = np.concatenate([[ANAL_START, ANAL_START + 0.035], np.linspace(ANAL_START + 0.07, ANAL_END, 9)])
    anal = lean(bases, [0.18, 0.36, 0.480, 0.495, 0.455, 0.405, 0.355, 0.310, 0.270, 0.236, 0.206],
                np.interp(np.arange(11), [0, 2, 10], [30, 33, 52]), down=True)
    # The adipose fin: a small fleshy flap, free at its rounded rear end.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (4.700, 1.268)), (foot(4.680), (4.790, 1.318)), (foot(4.735), (4.890, 1.326)),
               (foot(4.790), (4.965, 1.290)), (foot(ADIPOSE_END), (4.945, 1.222))]

    # Tail fin: deeply forked, with straight-edged, pointed lobes. The outermost rays support the front edge.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0], [5.930, 5.945, 6.025, 6.130, 6.265, 6.335, LENGTH, 6.060])
    wide = np.interp(share, [0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0], [0, 0.066, 0.200, 0.345, 0.515, 0.625, 0.755, 0.575])
    caudal = [((5.560 + 0.05 * (1 - s), AXIS + 0.200 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.24, 0.34, 0.48, 0.61, 0.72, 0.765, 0.70])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -12, 1]))
        base = np.array([0.02 * t, 0.062 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    pelvic = []
    for t in np.linspace(1, -1, 10):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [0.27, 0.40, 0.505, 0.575, 0.580, 0.50])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -8, 8]))
        pelvic.append(((0.0, 0.056 * t), (length * np.cos(angle), 0.056 * t + length * np.sin(angle))))
    return {
        "dorsal": Fin(dorsal, [0, 3, 7, 12]),
        "anal": Fin(anal, [0, 3, 6, 10]),
        "adipose": Fin(adipose, [0, 2, 4], embed=0.04),
        "caudal": Fin(caudal, [0, 1, 5, 10, 15, 19, 20], embed=0.08),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], embed=0.06),
        "pelvic": Fin(pelvic, [0, 3, 9], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.240, 0.590, z(1.060)])
PECTORAL_ALONG = unit([0.42, -0.24, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.150, 0.290, z(2.780)])
PELVIC_ALONG = unit([0.34, -0.36, 0.87])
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
    model.bone("root", None, (0, ROOT, 0))
    body = model.bone("body", "root", (0, ROOT, z(2.20)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.775, z(0.250)))
    # The single dorsal fin stands on the front part of the body, before the joint to the rear.
    model.bone("dorsal_fin_2", "body", (0, float(top(DORSAL_START)), z(DORSAL_START)))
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
            if (i, k) == (CORNER_RING - 1, LIP):    # bent: split so that both halves stay behind the lower jaw
                for half in ((0, 1, 3), (1, 2, 3)):
                    mesh.add([points[j] for j in half], patch("mouth", 3), outward=(0, -1, -0.3), island="mouth")
            else:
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
    # As long as the gap is wide at 20 degrees and nearly parallel to the skin, so that it is lit like it.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.98, 0.995, 1) + centre - (0, 0, 0.34 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST)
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
        ring[:, 2] -= np.interp(d, [0.024, 0.11], [0.022, 0.0]) * (1 - ring[:, 0] / lip[0])   # round when seen from above
        return ring
    chin = Loft([jaw_ring(0.034, 0.95, tongue=0.003), jaw_ring(0.114, 0.98), jaw_ring(JAW_END, 1.01) - (0, 0.002, 0)], DENSITY, anchor=1)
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
    for name, bone in (("dorsal", "dorsal_fin_2"), ("adipose", "rear"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            # both are lit from their upper side: hanging down as they do, the other one would always be dark
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.2, 1, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("caudal", "adipose"), without=("jaw",), tolerance=0.008)
    return model, parts


def add_eyes(body, loft):
    """Eyes: a low eight-sided dome inside the raised rim of the socket, on the flat of the cheek and
    looking where that face looks. Returns a flat square that stands for the right one from afar."""
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((EYE_RING, 3), (EYE_RING + 1, 3), (EYE_RING + 1, 4), (EYE_RING, 4))])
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

# From the back (0) round to the belly (1). The back is steel blue with a breath of green and runs softly
# into the silver. The silver is painted nearly white with the blue kept highest, because a flank that faces
# east or west shows only half of it and would otherwise look grey.
BACK_TO_BELLY = ([0.00, 0.07, 0.15, 0.21, 0.27, 0.33, 0.40, 0.52, 0.68, 0.82, 0.92, 1.00],
                 [(44, 80, 104), (32, 66, 92), (35, 73, 101), (56, 102, 134), (104, 154, 186), (160, 206, 236), (188, 227, 255), (192, 229, 255), (190, 228, 255),
                  (198, 232, 255), (212, 239, 255), (226, 245, 255)])
LATERAL_LINE = ([1.02, 1.60, 2.40, 3.80, 4.90, 5.80], [1.000, 0.975, 0.955, 0.932, 0.922, 0.920])
SCALE = (5, 4)      # texels: some 75 scales along the body


def paint_skin(mask, attrs):
    y, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Rows of scales, each row half a scale further on than the last. A scale has one tone, taken partly from its middle.
    # The rear edge of a scale is round: at its corners the next one shows.
    row, height = ys // SCALE[1], ys % SCALE[1]
    corner = (height == 0) | (height == SCALE[1] - 1)
    shifted = xs + (row % 2) * 2 + corner
    column, within = shifted // SCALE[0], shifted % SCALE[0]
    chance = paintkit.cell_random(column, row, 5)
    mid_x = np.clip(column * SCALE[0] + 2 - (row % 2) * 2, 0, WIDTH - 1)
    mid_y = np.clip(row * SCALE[1] + 1, 0, HEIGHT - 1)
    own = np.where(mask[mid_y, mid_x], t[mid_y, mid_x], t)
    tone = 0.4 * t + 0.6 * own
    colour = ramp(tone + 0.020 * (noise(d * 1.7, t * 4, 21) - 0.5), *BACK_TO_BELLY)
    dark = step(0.31, 0.19, tone)
    # large soft patches of green on the back, of rose and of ice blue on the silver
    colour = mix(colour, (34, 84, 92), 0.45 * dark * step(0.40, 0.75, noise(d * 1.9, t * 6, 9)))
    silver = step(0.32, 0.42, tone) * step(0.95, 0.80, t)
    colour = mix(colour, (232, 226, 252), 0.34 * silver * step(0.66, 0.52, t) * step(0.50, 0.80, noise(d * 1.5, t * 5, 12)))
    colour = mix(colour, (176, 220, 255), 0.36 * silver * step(0.50, 0.80, noise(d * 1.4 + 7, t * 6, 14)))

    scaled = step(0.97, 0.86, t) * step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL - 0.5, ring)
    rim = (within == SCALE[0] - 1) * np.where(corner, 1.0, 0.8)
    edge = 0.060 + 0.125 * np.exp(-((tone - 0.20) / 0.13) ** 2)     # the net of the scales shows best where the back turns silver
    colour *= (1 + scaled * (0.02 - edge * rim + np.where(dark > 0.5, 0.10, 0.035) * (chance - 0.5)))[..., None]
    colour = mix(colour, (255, 255, 255), scaled * 0.36 * chance * (rim == 0) * ~corner * step(0.26, 0.40, tone))
    # a bright band along the middle of the flank
    colour = mix(colour, (240, 250, 255), 0.45 * np.exp(-((t - 0.45) / 0.07) ** 2) * np.interp(d, [1.1, 1.6, 3.6, 5.2], [0.4, 1.0, 0.9, 0.3]))
    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.34, 0.60, 0.80, 0.92, 1.0], [0.92, 0.97, 1.0, 1.0, 1.0, 0.96, 0.98, 1.0])[..., None]
    # The belly facet gets less light than the flank above it: darkening towards their edge hides the step.
    colour *= np.interp(k, [4.3, 4.97, 5.03], [1.0, 0.94, 1.0])[..., None]

    # the lateral line: thin, straight, a pore to every scale
    line = np.abs(y - np.interp(d, *LATERAL_LINE)) < 0.0100
    colour = mix(colour, (104, 146, 176), (0.26 + 0.12 * (within < 3)) * line * (ring > GILL_RING + 1) * step(FIRST_CAUDAL + 0.4, FIRST_CAUDAL - 0.1, ring))
    # a dusky line where the fins stand on the body
    colour *= (1 - 0.16 * (t < 0.014) * (d > DORSAL_START) * (d < DORSAL_END) - 0.12 * (t > 0.984) * (d > ANAL_START) * (d < ANAL_END))[..., None]

    # The stalk runs out into the grey of the fin.
    into = step(FIRST_CAUDAL - 0.45, FIRST_CAUDAL + 0.95, ring)
    colour = mix(colour, CAUDAL_BASE, into * (0.42 + 0.30 * (noise(y * 34, d * 7, 23) < into)))
    colour *= (1 - 0.04 * (ring > FIRST_CAUDAL) * step(0.15, 0.35, t))[..., None]     # its flesh turns towards the light where it ends

    # shadow behind the gill cover
    colour *= (1 - 0.30 * step(GILL_RING + 1.17, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 1.8) * (k < 6.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(mask, y, d, k, ring, t, xs, ys), colour)


CAUDAL_BASE = (178, 206, 222)


def paint_head(mask, y, d, k, ring, t, xs, ys):
    """Without scales: a dark blue crown and snout, bright silver plates below with a breath of brass."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 11, block(t) * 14, 2)
    head = ramp(k + 0.26 * (fleck - 0.5), [0.0, 1.0, 2.0, 2.7, 3.1, 3.5, 4.0, 5.0, 7.0],
                [(44, 80, 104), (35, 69, 94), (40, 77, 103), (66, 109, 137), (122, 168, 196), (184, 220, 242), (202, 232, 252), (208, 236, 255), (236, 247, 255)])
    # the snout is dusky above the lip, the lip itself pale
    head = mix(head, (50, 82, 106), step(0.27, 0.03, d) * np.where(y > mouth(d) + 0.034, 0.80, 0.34))
    # brass on the cheek and high on the gill cover, a cold gleam in its middle
    head = mix(head, (255, 238, 184), 0.42 * np.exp(-((d - 0.60) / 0.13) ** 2 - ((y - 0.80) / 0.10) ** 2))
    head = mix(head, (250, 230, 170), 0.40 * np.exp(-((d - 0.87) / 0.12) ** 2 - ((y - 1.02) / 0.07) ** 2))
    head = mix(head, (238, 249, 255), 0.55 * np.exp(-((d - 0.90) / 0.11) ** 2 - ((y - 0.80) / 0.12) ** 2))
    head *= (1 + 0.06 * (fleck - 0.5))[..., None]

    # Relief: the edge of the preopercle with its crease, light on the plate behind it.
    behind = ring > PREOPERCLE
    width = np.where(behind, ring - PREOPERCLE, (PREOPERCLE - ring) * 0.85) * 0.30      # about units from that edge
    sides = step(2.6, 3.2, k) * (k < 6.6)
    head *= (1 - 0.15 * sides * ~behind * step(0.070, 0.0, width))[..., None]
    head = mix(head, (255, 255, 252), 0.55 * sides * behind * step(0.012, 0.026, width) * step(0.075, 0.036, width))
    head = mix(head, (96, 134, 160), 0.62 * sides * behind * (width < 0.013))
    seam, _ = paintkit.polyline_distance(d, y, [(0.755, 0.715), (0.88, 0.655), (1.00, 0.640)])
    head = mix(head, (132, 168, 190), 0.50 * (seam < 0.0072) * sides)
    # the free edge of the gill cover: pale, with a thin dark line inside
    head = mix(head, (255, 255, 252), 0.50 * (ring > GILL_RING - 0.09) * (k > 2.6) * (k < 6.6))
    head = mix(head, (92, 130, 158), 0.45 * (np.abs(ring - GILL_RING + 0.115) < 0.027) * (k > 2.8) * (k < 6.4))
    # The short bone of the upper jaw: from the snout down to below the front of the eye.
    away, along = paintkit.segment_distance(d, y, (0.05, 0.868), (0.262, 0.800))
    away -= np.interp(along, [0.0, 0.4, 0.8, 1.0], [0.006, 0.015, 0.024, 0.021])
    head = mix(head, (206, 226, 238), 0.60 * (away < 0))
    head = mix(head, (110, 146, 170), 0.50 * (away >= 0) * (away < 0.0130) * (d > 0.07))
    head = mix(head, (52, 70, 88), 0.80 * (d < 0.238) * (np.abs(y - mouth(d)) < 0.0090))
    head *= (1 - 0.22 * (ring < 0.02))[..., None]      # the front of the snout looks forward into the light
    # the double nostril half way to the eye
    return mix(head, (18, 42, 62), 0.80 * (np.abs(d - 0.165) < 0.0135) * (np.abs(y - 0.958) < 0.0120))


def paint_jaw(attrs):
    """The slim lower jaw: pale, dusky at its tip and along the lip."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0], [(180, 206, 224), (200, 224, 240), (212, 234, 248), (232, 245, 255)])
    colour = mix(colour, (84, 116, 138), 0.85 * step(0.13, 0.03, d) * step(3.2, 1.4, k))
    colour *= (1 + 0.05 * (noise(d * 18, k * 5, 6) - 0.5))[..., None]
    # its front looks forward into the light
    return mix(colour, (66, 88, 108), 0.55 * (k < 1.20)) * (1 - 0.34 * (attrs[..., 4] < 0.02))[..., None]


def paint_eye(attrs):
    """A silver iris, dusky above, and a large black pupil drawn out to a point towards the snout."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.95, -0.3, 0.3, 0.65, 0.95], [(242, 250, 252), (238, 246, 246), (226, 230, 218), (164, 180, 184), (92, 120, 140)])
    pupil = np.where(a < 0, np.hypot(a * 0.84, b * (1 + 0.45 * np.clip(-a, 0, 1))), radius)
    colour = np.where((pupil <= 0.60)[..., None], (255, 240, 190), colour)      # a thin golden ring around it
    colour = np.where((pupil <= 0.51)[..., None], (8, 12, 20), colour)
    colour = np.where((radius > 0.94)[..., None], (74, 102, 124), colour)
    rim = ramp(b, [-1.2, -0.4, 0.4, 1.2], [(206, 230, 242), (180, 208, 224), (112, 152, 178), (66, 110, 138)])
    colour = np.where((radius > 1.04)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.24), np.abs(b - 0.26)) < 0.10)[..., None], (250, 252, 255), colour)


THIN = 0.0066   # half the thickness of a drawn ray


def cut(m, dip=0.03):
    """Outline of a fin with soft rays: slightly scalloped between them."""
    return m.inside & (m.along <= 1 - dip * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (m.along <= 1.0)


def soft_rays(m, tones, ray, strength, seed, front=None, dip=0.03):
    """Membrane by its distance from the body, thin rays that split outside, and the leading edge."""
    colour = ramp(m.along + 0.05 * (noise(m.position * 9, m.along * 3, seed) - 0.5), *tones)
    colour *= (1 + 0.06 * (noise(m.position * 30, m.along * 5, seed + 1) - 0.5) - 0.12 * step(0.12, 0.0, m.along))[..., None]
    twig = (np.abs(m.across - 0.5) * m.gap < 0.5 * THIN) & (m.along > 0.60) & m.inside
    colour = mix(colour, ray, strength * ((m.ray < 0.8 * THIN) | twig) * step(0.03, 0.15, m.along))
    if front is not None:
        colour = mix(colour, front, 0.80 * step(1.7, 1.2, m.cell + m.across) * (m.cell >= 0))
    # the rays at the ends are as thick as a texel outside the membrane too: they take its colour there
    colour, _ = paintkit.bleed(colour, m.inside, 4)
    return colour, cut(m, dip)


def paint_dorsal(m):
    """The darkest fin beside the tail: smoky grey, blackish towards its edge and tip."""
    return soft_rays(m, ([0.0, 0.35, 0.68, 0.90, 1.0], [(196, 220, 234), (178, 204, 220), (132, 158, 178), (72, 94, 114), (54, 72, 90)]), (104, 130, 150), 0.42, 7, front=(92, 116, 136))


def paint_anal(m):
    return soft_rays(m, ([0.0, 0.45, 0.75, 1.0], [(214, 232, 242), (186, 208, 222), (124, 148, 166), (66, 86, 104)]), (122, 148, 166), 0.40, 9, front=(150, 176, 192))


def paint_adipose(m):
    """Fleshy, without rays: blue-grey with a dusky edge."""
    colour = ramp(m.along, [0.0, 0.4, 0.75, 1.0], [(84, 122, 148), (130, 164, 186), (118, 150, 172), (78, 104, 126)])
    return colour, m.inside & (m.along <= 1.0)


def paint_paired(seed, tones):
    """Pectoral and pelvic fins. Their sheets face upwards and get more light than the flank, so they are painted darker."""
    def painter(m):
        return soft_rays(m, tones, (96, 122, 140), 0.36, seed, front=(104, 128, 146))
    return painter


PECTORAL_TONES = ([0.0, 0.3, 0.7, 0.9, 1.0], [(186, 204, 214), (164, 184, 196), (128, 150, 164), (78, 98, 114), (60, 78, 94)])
PELVIC_TONES = ([0.0, 0.35, 0.68, 0.88, 1.0], [(196, 212, 220), (166, 186, 198), (114, 136, 152), (62, 80, 96), (50, 66, 82)])


def paint_caudal(m):
    """Grey with a broad blackish rear edge; the outer rays are dark all the way."""
    outer = np.abs(m.position * 2 - 1)
    colour, keep = soft_rays(m, ([0.0, 0.30, 0.62, 0.88, 1.0], [CAUDAL_BASE, (172, 198, 214), (138, 164, 182), (76, 98, 118), (54, 72, 90)]), (104, 130, 150), 0.36, 13, dip=0.0)
    return mix(colour, (84, 108, 128), 0.65 * step(0.80, 0.92, outer) * step(0.05, 0.25, m.along)), keep


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    for name, painter in (("skin", lambda attrs: paint_skin(skin, attrs)), ("jaw", paint_jaw), ("eye", paint_eye)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (150, 150, 162)), ("gills", (84, 70, 82))):
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)

    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["caudal"][1] - 2, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["eye"][0] - 2] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.66 + 0.32 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    painters = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "caudal": paint_caudal,
                "pelvic": paint_paired(17, PELVIC_TONES), "pectoral": paint_paired(19, PECTORAL_TONES)}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    def fold_dorsal(clip, degrees, sink):
        """Lays the dorsal fin back about its front base and lets it sink into the back."""
        clip.hold("dorsal_fin_2", "rotation", (-degrees, 0, 0)).hold("dorsal_fin_2", "position", (0, -sink, 0))

    # Hovering: a fish of the open water never quite stops. A light beat keeps running through the tail while
    # the pectoral fins scull in turn and the gills pump.
    idle = animkit.Clip(2.6, 52)
    animkit.yaw_wave(idle, [("body", -0.6, 0), ("rear", 1.8, 50), ("tail", 3.6, 100), ("caudal_fin", 5.4, 155)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-9 + 12 * sine(phase, 3, l)), s * 7 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l), 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (4.0 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * sine(phase, 2, 120)))
    idle.track("root", "position", lambda phase: (0, 0.03 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising in the shoal: two even beats a second with the rear third, the front stays calm.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 4.8, 50), ("tail", 9.5, 105), ("caudal_fin", 12.5, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (9 + 3 * sine(phase, 1, l)), s * 2.5 * sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold_dorsal(swim, 5, 0.0)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, dorsal fin folded, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.5, 50), ("tail", 15.5, 105), ("caudal_fin", 19.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 13, sign * 8))
    fold_dorsal(dart, 34, 0.05)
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
    flop.track("root", "position", lambda phase: (0, FLOP_DROP + 0.38 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 9 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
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
    faces = model.faces()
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
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
