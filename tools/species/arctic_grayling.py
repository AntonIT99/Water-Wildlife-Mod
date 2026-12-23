"""Arctic grayling (Thymallus arcticus): model, textures of female and male, and animations.

    python tools/species/arctic_grayling.py            writes the four asset files
    python tools/species/arctic_grayling.py --layout   writes textures that show the layout instead

An adult of 32 cm total length at real size: 16 units to the block, so 5.12 units from the snout to the
tips of the tail. Lengths below are `d`, units behind the tip of the snout; heights are `y` above the
entity's origin, with the belly at 0.2. Measured on the plate of Thymallus signifer by the U.S. Fish
Commission and on photographs of living fish: a small head of 18 % of the total length with a low snout and a
small mouth in the lower third of the body, an arched nape, greatest depth 19.5 % below the front of the
dorsal fin, tail stalk 7 %, dorsal fin from 28 to 53.5 %, adipose fin at 75 %, the scales end at 87 % and the
tail is forked to 92 %.

The sail differs between the sexes. Its rays grow longer towards the rear in the male, whose fin reaches
back to the adipose fin; in the female the front is the highest part and the edge slopes down from there. The
model carries the male's sail, and the female's texture cuts it down to hers.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "arctic_grayling"
TEXTURES = {"female": NAME, "male": f"{NAME}_male"}
WIDTH, HEIGHT = 512, 256
DENSITY = 96        # texels per unit: a texel is about 0.65 mm of fish
EYE_DENSITY = 150
LENGTH = 5.12


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.70, 1.030, 0.262, 0.220),
    (0.93, 1.118, 0.230, 0.250),
    (1.20, 1.178, 0.208, 0.272),
    (1.50, 1.200, 0.200, 0.284),
    (1.95, 1.196, 0.200, 0.288),
    (2.40, 1.170, 0.212, 0.280),
    (2.75, 1.133, 0.238, 0.262),
    (3.04, 1.094, 0.272, 0.238),
    (3.45, 1.024, 0.350, 0.190),
    (3.80, 0.955, 0.452, 0.142),
    (4.02, 0.918, 0.510, 0.112),
    (4.20, 0.900, 0.538, 0.086),
    (4.43, 0.902, 0.536, 0.060),
    (4.64, 0.902, 0.536, 0.036),
])
JOINTS = (3.04, 4.02, 4.43)       # body | rear | tail | caudal fin
ROOT = 0.700                      # height about which the whole fish turns
FLOP_DROP = -0.40                 # lowers it onto its flank when it lies on its side
AXIS = 0.719                      # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. Flat-sided with a full back, widest
# above the middle of the flank further down than up, so that most of the flank looks slightly upwards.
BODY_SHAPE = [(0.36, 0.028), (0.67, 0.110), (0.880, 0.265), (1.00, 0.540), (0.935, 0.785), (0.60, 0.942)]
TAIL_SHAPE = [(0.40, 0.040), (0.71, 0.145), (0.90, 0.300), (1.00, 0.54), (0.94, 0.74), (0.60, 0.91)]
POINTS = 8      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Point 3 is the edge of the
# skull over the eye; between points 3 and 4 of the third and fourth ring lies the flat that carries the eye.
HEAD = [
    # tip of the snout
    [(0.000, 0.000, 0.630), (0.003, 0.036, 0.626), (0.010, 0.063, 0.613), (0.018, 0.078, 0.592), (0.024, 0.083, 0.568), (0.024, 0.078, 0.548),
     (0.014, 0.036, 0.546), (0.006, 0.000, 0.546)],
    [(0.095, 0.000, 0.735), (0.095, 0.052, 0.729), (0.097, 0.090, 0.708), (0.100, 0.112, 0.672), (0.104, 0.122, 0.592), (0.104, 0.116, 0.540),
     (0.104, 0.055, 0.538), (0.104, 0.000, 0.538)],
    # corner of the mouth and front edge of the eye; the last points are the lower jaw
    [(0.215, 0.000, 0.825), (0.215, 0.062, 0.819), (0.215, 0.110, 0.799), (0.215, 0.137, 0.764), (0.217, 0.153, 0.590), (0.217, 0.146, 0.512),
     (0.217, 0.112, 0.430), (0.217, 0.000, 0.404)],
    # rear edge of the eye
    [(0.450, 0.000, 0.932), (0.450, 0.076, 0.925), (0.450, 0.137, 0.901), (0.450, 0.173, 0.858), (0.454, 0.198, 0.600), (0.454, 0.189, 0.470),
     (0.440, 0.140, 0.352), (0.430, 0.000, 0.326)],
    # edge of the preopercle, sweeping forward to the throat
    [(0.640, 0.000, 1.012), (0.640, 0.094, 1.004), (0.648, 0.167, 0.972), (0.660, 0.210, 0.900), (0.672, 0.232, 0.660), (0.655, 0.221, 0.470),
     (0.597, 0.158, 0.315), (0.545, 0.000, 0.292)],
    # rear edge of the gill cover
    [(0.830, 0.000, 1.084), (0.835, 0.105, 1.075), (0.857, 0.187, 1.036), (0.900, 0.236, 0.950), (0.950, 0.260, 0.690), (0.920, 0.249, 0.460),
     (0.800, 0.168, 0.284), (0.712, 0.000, 0.256)],
]
STEP = (0.0, 0.0, 0.007, 0.017, 0.022, 0.021, 0.010, 0.0)  # how far the gill cover stands out from the shoulder
JAW_LINE = [0.024, 0.104, 0.217]     # d of the points that shape both jaws
JAW_END = 0.243                      # the lower jaw reaches a little under the skin of the throat, which closes the seam


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, where the jaws meet."""
    return np.interp(d, JAW_LINE, [0.548, 0.540, 0.512])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def chin_points(d, scale=1.0):
    """Lip, side and lower edge of the lower jaw; at the corner of the mouth they meet the head."""
    line = [*JAW_LINE, JAW_END]
    w = scale * np.interp(d, line, [0.076, 0.115, 0.152, 0.159])
    m, b = mouth(d), np.interp(d, line, [0.502, 0.452, 0.394, 0.384])
    return [(w, m, z(d)), (0.78 * w, b + 0.30 * (m - b), z(d)), (0, b, z(d))]


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.where(np.array(STEP) > 0, -0.004, 0)], axis=1)
    # the flesh of the tail stalk ends in a blunt, rounded edge on the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.02, 0.06, 0.10, 0.125, 0.14, 0.12, 0.08, 0.03)
    return [
        *head,
        shoulder,
        section([1.17, 1.17, 1.18, 1.20, 1.22, 1.20, 1.13, 1.08], BODY_SHAPE),
        section(1.72, BODY_SHAPE),
        section(2.45, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.50, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


CORNER_RING, EYE_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 2, 2, 4, 5, 10, 12, 13
EYE = dict(d=0.326, y=0.722, radius=0.104)
EYE_RIM = 1.06   # the dome reaches this far beyond the eye itself
SOCKET = 1.20    # and the raised rim of the socket this far
EYE_SIZE = int(np.ceil(EYE["radius"] * SOCKET * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "eye": (462, 2), "jaw": (462, 42), "mouth": (462, 80), "gills": (472, 80),
          "caudal": (2, 140), "dorsal": (84, 140), "anal": (330, 140), "pectoral": (330, 212), "pelvic": (424, 140), "adipose": (424, 206)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_START, DORSAL_END = 1.43, 2.74
ANAL_START, ANAL_END = 3.38, 3.86
ADIPOSE_START, ADIPOSE_END = 3.79, 3.92

# Edge of the male's sail, front to rear: it rises over its whole length and hangs over behind its base.
SAIL = [(1.500, 1.235), (1.620, 1.350), (1.780, 1.462), (1.990, 1.590), (2.250, 1.705), (2.530, 1.785), (2.810, 1.825), (3.080, 1.830), (3.310, 1.795),
        (3.510, 1.725), (3.660, 1.630), (3.750, 1.520), (3.765, 1.415)]
SAIL_RAYS = 18
# How much of each of these rays the female has, by its place from the first (0) to the last (1).
FEMALE_SAIL = ([0.0, 0.12, 0.24, 0.36, 0.50, 0.64, 0.78, 0.90, 1.0], [1.0, 0.99, 0.90, 0.72, 0.545, 0.43, 0.365, 0.345, 0.34])


def lean(bases, lengths, angles, down=False):
    """Rays that start on the outline of the body and lean back by the given angles from upright."""
    rays = []
    for d, length, angle in zip(bases, lengths, np.radians(angles)):
        y = bot(d) if down else top(d)
        rays.append(((d, y), (d + length * np.sin(angle), y + length * np.cos(angle) * (-1 if down else 1))))
    return rays


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    edge = np.array(SAIL)
    way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(edge, axis=0).T))])
    places = np.linspace(0, way[-1], SAIL_RAYS)
    tips = np.stack([np.interp(places, way, edge[:, i]) for i in (0, 1)], axis=1)
    dorsal = [((d, float(top(d))), tuple(tip)) for d, tip in zip(np.linspace(DORSAL_START, DORSAL_END, SAIL_RAYS), tips)]

    bases = np.concatenate([[ANAL_START, ANAL_START + 0.03], np.linspace(ANAL_START + 0.06, ANAL_END, 9)])
    anal = lean(bases, [0.19, 0.36, 0.470, 0.484, 0.455, 0.420, 0.384, 0.350, 0.318, 0.290, 0.266],
                np.interp(np.arange(11), [0, 2, 10], [41, 43, 48]), down=True)
    # The adipose fin: a small fleshy flap, free at its rounded rear end.
    foot = lambda d: (d, float(top(d)))
    adipose = [(foot(ADIPOSE_START), (3.850, 1.005)), (foot(3.822), (3.925, 1.043)), (foot(3.855), (4.005, 1.050)),
               (foot(3.888), (4.065, 1.020)), (foot(ADIPOSE_END), (4.050, 0.966))]

    # Tail fin: forked, with broad, slightly rounded lobes. The outermost rays support the front edge.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    far = np.interp(share, [0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0], [4.755, 4.768, 4.832, 4.925, 5.040, 5.088, LENGTH, 4.930])
    wide = np.interp(share, [0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0], [0, 0.056, 0.165, 0.275, 0.390, 0.448, 0.508, 0.420])
    caudal = [((4.445 + 0.04 * (1 - s), AXIS + 0.165 * t), (d, AXIS + np.sign(t) * h)) for t, s, d, h in zip(spread, share, far, wide)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral = []
    for t in np.linspace(1, -1, 13):
        length = np.interp(t, [-1, -0.7, -0.3, 0.1, 0.5, 0.8, 1], [0.22, 0.31, 0.43, 0.54, 0.62, 0.645, 0.59])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-30, -12, 2]))
        base = np.array([0.02 * t, 0.055 * t])
        pectoral.append((tuple(base), tuple(base + length * np.array([np.cos(angle), np.sin(angle)]))))
    # The pelvic fins are large, longer than in other salmonids, and pointed in front.
    pelvic = []
    for t in np.linspace(1, -1, 11):
        length = np.interp(t, [-1, -0.5, 0, 0.5, 0.8, 1], [0.34, 0.47, 0.595, 0.700, 0.730, 0.660])
        angle = np.radians(np.interp(t, [-1, 0, 1], [-32, -9, 8]))
        pelvic.append(((0.0, 0.060 * t), (length * np.cos(angle), 0.060 * t + length * np.sin(angle))))
    return {
        "dorsal": Fin(dorsal, [0, 3, 6, 9, 12, 15, 17]),
        "anal": Fin(anal, [0, 3, 6, 10]),
        "adipose": Fin(adipose, [0, 2, 4], embed=0.04),
        "caudal": Fin(caudal, [0, 1, 5, 10, 15, 19, 20], embed=0.08),
        "pectoral": Fin(pectoral, [0, 3, 7, 12], embed=0.05),
        "pelvic": Fin(pelvic, [0, 3, 10], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.205, 0.400, z(0.985)])
PECTORAL_ALONG = unit([0.42, -0.24, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.62, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.120, 0.270, z(2.260)])
PELVIC_ALONG = unit([0.37, -0.24, 0.89])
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
    body = model.bone("body", "root", (0, ROOT, z(1.80)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.500, z(0.230)))
    # The sail stands on the front part of the body; its free rear end lies over the joint without touching it.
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
        # Towards the thin tail half of the points are enough for it.
        ring = loft.rings[index] if index == FIRST_REAR else loft.rings[index][[0, 2, 4, 6, 7]]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        sleeve = Loft([(ring - centre) * (0.98, 0.995, 1) + centre - (0, 0, 0.34 * ring[:, 0].max()), ring], DENSITY, anchor=WIDEST if index == FIRST_REAR else 2)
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
    chin = Loft([jaw_ring(0.034, 0.95, tongue=0.003), jaw_ring(0.107, 0.98), jaw_ring(JAW_END, 1.01) - (0, 0.002, 0)], DENSITY, anchor=1)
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

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=CORNER_RING, lip=LIP, eye=far_eye, keep=("caudal",), without=("jaw",), tolerance=0.008)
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
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it. A flank that
# faces east or west shows only half of its brightness, so the sides are painted much lighter than they look.

GIRTH = [0.00, 0.07, 0.15, 0.21, 0.27, 0.33, 0.40, 0.52, 0.68, 0.82, 0.92, 1.00]
BACK_TO_BELLY = {
    "female": [(86, 92, 82), (76, 82, 74), (92, 99, 90), (128, 137, 126), (166, 175, 164), (194, 203, 193), (208, 216, 208), (216, 223, 216), (222, 229, 224),
               (232, 237, 233), (242, 245, 240), (250, 250, 245)],
    "male": [(66, 70, 74), (54, 57, 66), (62, 65, 78), (88, 90, 106), (124, 122, 138), (156, 151, 170), (174, 168, 188), (184, 177, 197), (182, 177, 193),
             (184, 182, 194), (198, 195, 204), (212, 210, 210)]}
LATERAL_LINE = ([0.96, 1.50, 2.40, 3.40, 4.02, 4.64], [0.800, 0.775, 0.745, 0.726, 0.719, 0.719])
SCALE = (5, 5)      # texels: some 70 scales along the body, in rows that show as lines
# The few black spots of the front flank: d, y and size in texels.
SPOTS = [(1.02, 0.86, 3), (1.07, 0.72, 3), (1.13, 0.94, 2), (1.19, 0.79, 3), (1.22, 0.63, 2), (1.30, 0.88, 3), (1.34, 0.71, 3), (1.44, 0.80, 2),
         (1.47, 0.95, 3), (1.53, 0.67, 3), (1.60, 0.85, 3), (1.71, 0.75, 2), (1.75, 0.93, 3), (1.88, 0.83, 3), (1.97, 0.70, 2), (2.09, 0.90, 3), (2.24, 0.79, 2)]


def paint_skin(form, mask, attrs):
    y, d, k, ring, t = (attrs[..., i] for i in range(1, 6))
    d = d + LENGTH / 2
    male = form == "male"
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Rows of scales, each row half a scale further on than the last. A scale has one tone, taken partly from its middle.
    # The rear edge of a scale is round: at its corners the next one shows.
    row, height = ys // SCALE[1], ys % SCALE[1]
    corner = (height == 0) | (height == SCALE[1] - 1)
    shifted = xs + (row % 2) * 2 + corner
    column, within = shifted // SCALE[0], shifted % SCALE[0]
    chance = paintkit.cell_random(column, row, 5)
    mid_x = np.clip(column * SCALE[0] + 2 - (row % 2) * 2, 0, WIDTH - 1)
    mid_y = np.clip(row * SCALE[1] + 2, 0, HEIGHT - 1)
    own = np.where(mask[mid_y, mid_x], t[mid_y, mid_x], t)
    tone = 0.4 * t + 0.6 * own
    colour = ramp(tone + 0.022 * (noise(d * 2.0, t * 4, 21) - 0.5), GIRTH, BACK_TO_BELLY[form])
    dark = step(0.31, 0.19, tone)
    flank = step(0.20, 0.32, tone) * step(0.90, 0.74, t)
    patch = lambda x, y, seed: step(0.44, 0.74, noise(d * x + seed, t * y, seed))      # large soft fields of gloss
    if male:
        colour = mix(colour, (92, 82, 56), 0.50 * dark * patch(2.0, 6, 9))
        colour = mix(colour, (190, 164, 116), 0.62 * flank * step(0.62, 0.30, t) * patch(1.7, 5, 12))          # bronze
        colour = mix(colour, (120, 172, 158), 0.58 * flank * patch(1.6, 6, 14) * step(1.0, 1.7, d))            # green
        colour = mix(colour, (196, 160, 206), 0.42 * flank * patch(1.9, 5, 17) * step(2.6, 1.8, d))            # violet
    else:
        colour = mix(colour, (98, 92, 62), 0.36 * dark * patch(2.0, 6, 9))
        colour = mix(colour, (228, 216, 176), 0.42 * flank * patch(1.7, 5, 12))
        colour = mix(colour, (214, 212, 232), 0.34 * flank * patch(1.8, 6, 14))

    scaled = step(0.97, 0.88, t) * step(FIRST_CAUDAL + 0.1, FIRST_CAUDAL - 0.5, ring)
    rim = (within == SCALE[0] - 1) * np.where(corner, 1.0, 0.8)
    edge = (0.13 if male else 0.10) + 0.10 * np.exp(-((tone - 0.27) / 0.15) ** 2)
    colour *= (1 + scaled * (0.03 - edge * rim + np.where(dark > 0.5, 0.12, 0.05) * (chance - 0.5)))[..., None]
    colour = mix(colour, (222, 214, 238) if male else (255, 255, 252), scaled * 0.34 * chance * (rim == 0) * ~corner * step(0.22, 0.36, tone))
    # the long lines between the rows, golden here and there
    between = (height == SCALE[1] - 1) * scaled
    colour *= (1 - (0.17 if male else 0.10) * between)[..., None]
    gold = step(0.50, 0.70, noise(d * 2.6, row * 0.63, 27)) * step(0.24, 0.34, tone) * step(0.88, 0.76, t) * step(1.1, 1.7, d)
    colour = mix(colour, (206, 158, 82) if male else (222, 196, 138), (0.50 if male else 0.34) * between * gold)

    # Form, painted softly and the same on both sides, because the game lights each facet flat.
    colour *= np.interp(t, [0.0, 0.05, 0.16, 0.34, 0.60, 0.80, 0.92, 1.0], [0.92, 0.97, 1.0, 1.0, 1.0, 0.96, 0.98, 1.0])[..., None]
    # The belly facet gets less light than the flank above it: darkening towards their edge hides the step.
    colour *= np.interp(k, [4.3, 4.97, 5.03, 6.0, 7.0], [1.0, 0.93, 1.10, 1.08, 1.0])[..., None]

    # a brown stripe low on the side, from the pectoral to the pelvic fin
    stripe = np.exp(-((t - 0.880) / 0.016) ** 2) * step(1.05, 1.25, d) * step(2.40, 2.15, d)
    colour = mix(colour, (158, 116, 62), (0.62 if male else 0.26) * stripe)

    # the lateral line: thin, a pore to every scale
    line = np.abs(y - np.interp(d, *LATERAL_LINE)) < 0.0085
    colour = mix(colour, (96, 92, 112) if male else (134, 142, 138), (0.22 + 0.14 * (within < 3)) * line * (ring > GILL_RING + 1) * step(FIRST_CAUDAL + 0.4, FIRST_CAUDAL - 0.1, ring))

    # Black spots, each with a hollow at its rear like the edge of the scale it sits on.
    for spot_d, spot_y, size in SPOTS:
        spot = (np.abs(d - spot_d) < size / 2 / DENSITY) & (np.abs(y - spot_y) < size / 2 / DENSITY)
        colour = mix(colour, (26, 26, 34), (0.92 if male else 0.80) * spot * (ring > GILL_RING + 1))

    # a dusky line where the fins stand on the body
    colour *= (1 - 0.18 * (t < 0.014) * (d > DORSAL_START) * (d < DORSAL_END) - 0.12 * (t > 0.984) * (d > ANAL_START) * (d < ANAL_END))[..., None]

    # The stalk runs out into the grey of the fin.
    into = step(FIRST_CAUDAL - 0.60, FIRST_CAUDAL + 0.80, ring)
    colour = mix(colour, CAUDAL_TONES[form][0], into * (0.60 + 0.25 * (noise(y * 40, d * 9, 23) < into)))
    colour *= (1 - 0.10 * step(FIRST_CAUDAL - 0.05, FIRST_CAUDAL + 0.30, ring) * step(0.12, 0.30, t))[..., None]     # its flesh turns towards the light where it ends

    # shadow behind the gill cover
    colour *= (1 - 0.30 * step(GILL_RING + 1.20, GILL_RING + 1.0, ring) * (ring > GILL_RING) * (k > 1.8) * (k < 6.4))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(form, mask, y, d, k, ring, t, xs, ys), colour)


HEAD_TONES = {
    "female": [(88, 92, 82), (78, 83, 76), (92, 98, 90), (128, 134, 126), (170, 176, 170), (202, 208, 204), (214, 219, 216), (226, 230, 226), (246, 247, 242)],
    "male": [(66, 68, 70), (56, 58, 66), (68, 68, 78), (92, 88, 104), (128, 120, 146), (162, 152, 180), (178, 166, 194), (178, 169, 191), (204, 200, 204)]}


def paint_head(form, mask, y, d, k, ring, t, xs, ys):
    """Without scales: an olive grey crown, smooth plates below with rose and green on them, stronger in the male."""
    male = form == "male"
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    fleck = noise(block(d) * 13, block(t) * 14, 2)
    head = ramp(k + 0.30 * (fleck - 0.5), [0.0, 1.0, 2.0, 2.7, 3.1, 3.5, 4.0, 5.0, 7.0], HEAD_TONES[form])
    crown, line, light = ((60, 58, 66), (72, 64, 84), (214, 202, 224)) if male else ((92, 97, 90), (118, 124, 122), (252, 253, 248))
    # the snout is dusky above the lip
    head = mix(head, crown, step(0.24, 0.03, d) * np.where(y > mouth(d) + 0.030, 0.72, 0.20))
    # gloss: gold behind the eye, rose on the cheek, green high on the gill cover
    glow = lambda at_d, at_y, wide, high: np.exp(-((d - at_d) / wide) ** 2 - ((y - at_y) / high) ** 2)
    head = mix(head, (206, 170, 110) if male else (236, 222, 182), (0.50 if male else 0.36) * glow(0.52, 0.80, 0.08, 0.10))
    head = mix(head, (200, 140, 178) if male else (236, 214, 224), (0.55 if male else 0.40) * glow(0.56, 0.56, 0.12, 0.10))
    head = mix(head, (112, 178, 158) if male else (206, 228, 214), (0.66 if male else 0.40) * glow(0.79, 0.78, 0.09, 0.13))
    head = mix(head, (188, 150, 200) if male else (232, 226, 238), 0.45 * glow(0.80, 0.54, 0.08, 0.09))
    head *= (1 + 0.07 * (fleck - 0.5))[..., None]

    # Relief: the edge of the preopercle with its crease, light on the plate behind it.
    behind = ring > PREOPERCLE
    width = np.where(behind, ring - PREOPERCLE, (PREOPERCLE - ring) * 0.80) * 0.26      # about units from that edge
    sides = step(2.6, 3.2, k) * (k < 6.6)
    head *= (1 - 0.15 * sides * ~behind * step(0.060, 0.0, width))[..., None]
    head = mix(head, light, 0.50 * sides * behind * step(0.010, 0.022, width) * step(0.062, 0.030, width))
    head = mix(head, line, 0.60 * sides * behind * (width < 0.011))
    seam, _ = paintkit.polyline_distance(d, y, [(0.675, 0.520), (0.78, 0.468), (0.90, 0.458)])
    head = mix(head, line, 0.42 * (seam < 0.0060) * sides)
    # the free edge of the gill cover: pale, with a thin dark line inside
    head = mix(head, light, 0.50 * (ring > GILL_RING - 0.09) * (k > 2.6) * (k < 6.6))
    head = mix(head, line, 0.45 * (np.abs(ring - GILL_RING + 0.120) < 0.028) * (k > 2.8) * (k < 6.4))
    # The short bone of the upper jaw: from the snout down to below the front of the eye.
    away, along = paintkit.segment_distance(d, y, (0.045, 0.556), (0.240, 0.515))
    away -= np.interp(along, [0.0, 0.4, 0.8, 1.0], [0.006, 0.013, 0.021, 0.018])
    head = mix(head, light, 0.55 * (away < 0))
    head = mix(head, line, 0.50 * (away >= 0) * (away < 0.0105) * (d > 0.06))
    head = mix(head, (44, 40, 48), 0.80 * (d < 0.217) * (np.abs(y - mouth(d)) < 0.0075))
    head *= (1 - 0.22 * (ring < 0.02))[..., None]      # the front of the snout looks forward into the light
    # the double nostril half way to the eye
    return mix(head, (30, 30, 36), 0.80 * (np.abs(d - 0.150) < 0.0110) * (np.abs(y - 0.672) < 0.0110))


def paint_jaw(form, attrs):
    """The slim lower jaw with its whitish lip."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    tones = [(226, 218, 226), (188, 178, 194), (176, 168, 184), (196, 192, 198)] if form == "male" else [(240, 240, 236), (218, 222, 218), (226, 230, 226), (244, 246, 241)]
    colour = ramp(k, [1.0, 1.5, 2.0, 3.0], tones)
    colour *= (1 + 0.05 * (noise(d * 20, k * 5, 6) - 0.5))[..., None]
    # its front looks forward into the light
    return mix(colour, (104, 98, 108), 0.40 * (k < 1.16)) * (1 - 0.30 * (attrs[..., 4] < 0.02))[..., None]


def paint_eye(form, attrs):
    """A golden silver iris, dusky above, and a large pupil shaped like a pear, its stalk towards the snout."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    male = form == "male"
    colour = ramp(b, [-0.95, -0.3, 0.3, 0.65, 0.95], [(222, 206, 166), (226, 210, 164), (210, 190, 140), (150, 136, 106), (84, 82, 80)] if male else
                  [(240, 240, 228), (240, 236, 214), (226, 218, 184), (164, 164, 146), (98, 104, 100)])
    # round behind, narrowing forward into a short point
    pupil = np.where(a < 0.08, np.hypot((a - 0.08) * 0.72, b * (1 + 0.75 * np.clip(-a, 0, 1))), np.hypot(a - 0.08, b))
    colour = np.where((pupil <= 0.60)[..., None], (244, 208, 118), colour)      # a thin golden ring around it
    colour = np.where((pupil <= 0.50)[..., None], (10, 11, 16), colour)
    colour = np.where((radius > 0.94)[..., None], (62, 58, 66) if male else (92, 98, 96), colour)
    rim = ramp(b, [-1.2, -0.4, 0.4, 1.2], [(176, 164, 186), (158, 146, 170), (112, 104, 122), (76, 72, 84)] if male else
               [(224, 228, 224), (202, 207, 203), (148, 153, 146), (98, 102, 94)])
    colour = np.where((radius > 1.04)[..., None], rim, colour)
    return np.where((np.maximum(np.abs(a + 0.16), np.abs(b - 0.26)) < 0.10)[..., None], (250, 252, 255), colour)


def connected(mask):
    """The largest part of a mask that hangs together: takes away crumbs beside the edge of a fin."""
    left, best = mask.copy(), np.zeros_like(mask)
    while left.any():
        part = np.zeros_like(mask)
        part[tuple(np.argwhere(left)[0])] = True
        while True:
            wider = paintkit.grow(part, 1) & mask
            wider = paintkit.grow(wider, 1) & mask
            if (wider == part).all():
                break
            part = wider
        best = part if part.sum() > best.sum() else best
        left &= ~part
    return best


THIN = 0.0053   # half the thickness of a drawn ray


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


SAIL_LENGTHS = [np.hypot(tip[0] - base[0], tip[1] - base[1]) for base, tip in fins()["dorsal"].rays]


def paint_dorsal(form, m):
    """The sail: a dark membrane between dark rays, with rows of spots. Towards the rear edge they grow, and turn
    from orange to red and violet, each in a ring of turquoise. The outer edge is pink."""
    male = form == "male"
    place = np.clip(m.position, 0, 1)
    length = np.interp(place, np.linspace(0, 1, SAIL_RAYS), SAIL_LENGTHS)
    whole = np.ones_like(place) if male else np.interp(place, *FEMALE_SAIL)
    along = m.along / whole             # 1 at the edge of this sex's fin
    up = m.along * length               # units from the back

    tones = [(120, 118, 140), (88, 92, 128), (60, 66, 108), (46, 50, 92)] if male else [(158, 160, 154), (134, 138, 140), (112, 117, 126), (98, 102, 116)]
    colour = ramp(along + 0.05 * (noise(place * 9, along * 3, 7) - 0.5), [0.0, 0.30, 0.65, 1.0], tones)
    if male:
        colour = mix(colour, (112, 104, 92), 0.45 * step(0.40, 0.05, place) * step(1.0, 0.5, along))    # its front is plainer
    ray = (52, 54, 84) if male else (96, 98, 102)
    colour = mix(colour, ray, 0.55 * (m.ray < 0.9 * THIN) * step(0.02, 0.12, along))

    # Spots between the rays, in rows that follow the back; every other membrane is half a row further out.
    grown = step(0.05, 0.75, place) * step(0.0, 0.7, along)
    streak = step(0.72, 0.95, place) * step(0.35, 0.65, along)     # the last ones run together along the rays
    spacing = 0.096
    shifted = up / spacing + 0.5 * (m.cell % 2)
    number, off = np.floor(shifted), (shifted - np.floor(shifted) - 0.5) * spacing
    across = (m.across - 0.5) * m.gap
    uneven = 0.84 + 0.36 * paintkit.cell_random(m.cell, number, 41)
    wide = np.minimum(0.17 * m.gap + 0.006, 0.026) * uneven + 0.002 * grown
    tall = (0.019 + 0.010 * grown + 0.016 * streak) * uneven
    size = np.hypot(across / wide, off / tall)
    middle = (number + 0.5 - 0.5 * (m.cell % 2)) * spacing / np.maximum(length * whole, 1e-6)   # of the spot, as a share of the fin
    there = m.inside & (middle > 0.14) & (middle < 0.93)
    show = (0.30 + 0.70 * step(0.10, 0.50, place)) if male else 0.35 + 0.40 * step(0.05, 0.40, place)
    ring_size = 1.0 + 0.0130 / wide
    turquoise = mix(np.broadcast_to((84, 150, 178), colour.shape), (58, 214, 222), grown) if male else np.broadcast_to((146, 186, 190), colour.shape)
    core = ramp(np.clip(0.55 * place + 0.45 * along, 0, 1), [0.25, 0.55, 0.75, 0.95],
                [(224, 132, 88), (244, 108, 70), (238, 92, 116), (202, 104, 212)] if male else [(206, 146, 112), (212, 136, 104), (206, 124, 122), (186, 126, 168)])
    colour = mix(colour, turquoise, 0.92 * show * there * (size < ring_size))
    colour = mix(colour, core, (0.55 + 0.45 * show) * there * (size < 1.0))

    # the pink edge over a dusky band
    rim = (1 - along) * length * whole
    colour = mix(colour, (34, 34, 66) if male else (92, 92, 104), 0.55 * step(0.075, 0.040, rim))
    colour = mix(colour, (240, 128, 148) if male else (218, 164, 164), 0.90 * (rim < 0.027) * step(0.0, 0.06, place))
    colour *= (1 - 0.18 * step(0.10, 0.0, along))[..., None]
    colour, _ = paintkit.bleed(colour, m.inside, 4)
    keep = m.inside & (along <= 1 - 0.022 * np.sin(np.pi * np.clip(m.across, 0, 1))) | (m.ray < THIN) & (along <= 1.0) & (m.position >= 0)
    # the first rays are so short that places before them pass for places between them
    d, y = m.points[..., 0], m.points[..., 1]
    return colour, keep & ((d > 2.0) | (y < np.interp(d, [DORSAL_START, *(at for at, _ in SAIL)], [float(top(DORSAL_START)), *(height for _, height in SAIL)]) + THIN))


ANAL_TONES = {"female": [(206, 206, 184), (196, 194, 160), (182, 178, 144), (150, 148, 126)], "male": [(148, 144, 156), (138, 130, 132), (118, 108, 112), (84, 78, 92)]}


def paint_anal(form, m):
    male = form == "male"
    return soft_rays(m, ([0.0, 0.45, 0.75, 1.0], ANAL_TONES[form]), (94, 86, 98) if male else (150, 148, 126), 0.42, 9, front=(116, 108, 122) if male else (188, 188, 168))


def paint_adipose(form, m):
    """Fleshy, without rays: grey with a dusky edge."""
    colour = ramp(m.along, [0.0, 0.4, 0.75, 1.0], [(96, 94, 108), (118, 112, 126), (96, 92, 108), (62, 60, 74)] if form == "male" else
                  [(136, 140, 130), (166, 168, 156), (150, 152, 142), (104, 108, 102)])
    return colour, m.inside & (m.along <= 1.0)


def paint_pectoral(form, m):
    """Its sheet faces upwards and gets more light than the flank, so it is painted darker."""
    tones = [(134, 124, 110), (124, 110, 86), (108, 94, 74), (84, 73, 66)] if form == "male" else [(178, 172, 146), (168, 160, 126), (152, 144, 112), (120, 114, 96)]
    return soft_rays(m, ([0.0, 0.35, 0.75, 1.0], tones), (84, 72, 64) if form == "male" else (128, 121, 98), 0.32, 19, front=(92, 82, 76) if form == "male" else (134, 128, 108))


def paint_pelvic(form, m):
    """Dark, with long orange stripes that run between the rays and drift backwards; only hinted at in the female."""
    male = form == "male"
    tones = [(110, 100, 112), (78, 70, 92), (56, 50, 76), (42, 38, 62)] if male else [(168, 164, 146), (146, 142, 124), (124, 120, 110), (98, 95, 94)]
    colour, keep = soft_rays(m, ([0.0, 0.35, 0.75, 1.0], tones), (48, 42, 62) if male else (104, 100, 92), 0.40, 17, front=(70, 62, 82) if male else (118, 114, 104))
    lines = 5.0 * np.clip(m.position, 0, 1) + 0.75 * m.along
    stripe = np.abs(lines % 1.0 - 0.5) < np.interp(m.along, [0.12, 0.35, 0.85, 1.0], [0.06, 0.17, 0.19, 0.12])
    where = m.inside & (m.along > 0.14) & (m.along < 0.93) & (lines > 0.9)
    tone = ramp(m.along, [0.1, 0.5, 0.95], [(232, 164, 116), (244, 138, 78), (240, 128, 112)] if male else [(196, 176, 146), (204, 164, 126), (196, 150, 130)])
    return mix(colour, tone, (0.90 if male else 0.55) * stripe * where), keep


CAUDAL_TONES = {"female": [(196, 200, 188), (180, 182, 166), (160, 160, 146), (126, 126, 120), (108, 108, 106)],
                "male": [(146, 138, 158), (130, 120, 138), (112, 100, 120), (82, 74, 96), (66, 60, 82)]}


def paint_caudal(form, m):
    """Grey with a dusky rear edge, reddish violet in the male; the outer rays are dark all the way."""
    male = form == "male"
    outer = np.abs(m.position * 2 - 1)
    colour, keep = soft_rays(m, ([0.0, 0.30, 0.62, 0.88, 1.0], CAUDAL_TONES[form]), (86, 74, 96) if male else (130, 130, 120), 0.40, 13, dip=0.0)
    return mix(colour, (78, 70, 90) if male else (134, 136, 128), 0.60 * step(0.80, 0.92, outer) * step(0.05, 0.25, m.along)), keep


PLAIN = {"female": (("mouth", (168, 146, 144)), ("gills", (92, 80, 80))), "male": (("mouth", (146, 124, 130)), ("gills", (70, 60, 68)))}


def paint(form, model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    skin, skin_attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    for name, painter in (("skin", lambda attrs: paint_skin(form, skin, attrs)), ("jaw", lambda attrs: paint_jaw(form, attrs)), ("eye", lambda attrs: paint_eye(form, attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    for name, plain in PLAIN[form]:
        x, y = LAYOUT[name]
        colour[y:y + PATCH, x:x + PATCH], alpha[y:y + PATCH, x:x + PATCH] = plain, True
    colour, alpha = paintkit.bleed(np.clip(colour, 0, 255), alpha, 2)

    # The scales of the tail end in a rounded, uneven edge on the rays of the fin that lies beneath.
    tongues = paintkit.cell_random(np.mgrid[0:HEIGHT, 0:WIDTH][0] // 3, 0, 31)
    beyond = np.zeros_like(skin)
    beyond[:LAYOUT["caudal"][1] - 2, int(np.nonzero(skin)[1].max()) - 4:LAYOUT["eye"][0] - 2] = True
    alpha &= ~(beyond & ~skin)
    alpha &= ~((skin_attrs[..., 4] > FIRST_CAUDAL + 0.66 + 0.32 * tongues) & (skin_attrs[..., 3] > 1) & (skin_attrs[..., 3] < POINTS - 2))
    painters = {"dorsal": paint_dorsal, "adipose": paint_adipose, "anal": paint_anal, "caudal": paint_caudal, "pelvic": paint_pelvic, "pectoral": paint_pectoral}
    for name, painter in painters.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin = paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays)
        fin.points = attrs
        fin_colour, fin_alpha = painter(form, fin)
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & connected(fin_alpha & mask))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}
    sine = animkit.sine

    def fold_dorsal(clip, height, degrees=0.0):
        """Lays the sail down. Its rays lean back one after the other, each about its own foot, which looks
        like the whole fin getting lower and is done as that: turned as one sheet it would sink into the back."""
        clip.hold("dorsal_fin_1", "scale", (1, height, 1)).hold("dorsal_fin_1", "rotation", (degrees, 0, 0))

    # Holding its place in the current: a light beat keeps running through the tail while the pectoral fins
    # scull in turn, the gills pump and the sail sways a little.
    idle = animkit.Clip(2.6, 52)
    animkit.yaw_wave(idle, [("body", -0.6, 0), ("rear", 1.8, 50), ("tail", 3.6, 100), ("caudal_fin", 5.4, 155)], cycles=2)
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (-9 + 12 * sine(phase, 3, l)), s * 7 * sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * sine(phase, 2, l), 0, s * (-3 + 4 * sine(phase, 2, l + 60))))
    idle.rotate("jaw", lambda phase: (3.5 * max(0.0, sine(phase, 2)) ** 1.5, 0, 0))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * sine(phase, 2, 120)))
    idle.rotate("dorsal_fin_1", lambda phase: (0, 0, 2.0 * sine(phase, 1, 60)))
    idle.track("root", "position", lambda phase: (0, 0.03 * sine(phase, 1, 30), 0))
    idle.rotate("root", lambda phase: (1.0 * sine(phase, 1, 120), 0, 0))
    clips["idle"] = idle

    # Cruising at one length a second: two even beats a second with the rear third, the sail half lowered.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.2, 0), ("rear", 4.6, 50), ("tail", 9.0, 105), ("caudal_fin", 12.0, 165)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (0, s * (9 + 3 * sine(phase, 1, l)), s * 2.5 * sine(phase, 1, l + 80)))
        swim.hold(f"pelvic_{side}", "rotation", (7, 0, sign * 4))
    fold_dorsal(swim, 0.84)
    clips["swim"] = swim

    # Fleeing: six beats a second, wider, the sail laid down, paired fins pressed on.
    dart = animkit.Clip(0.16, 8)
    animkit.yaw_wave(dart, [("body", -3.2, 0), ("rear", 9.0, 50), ("tail", 15.0, 105), ("caudal_fin", 18.5, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 19, sign * -4))
        dart.hold(f"pelvic_{side}", "rotation", (15, sign * 13, sign * 8))
    fold_dorsal(dart, 0.32, -3.0)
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
    flop.track("root", "position", lambda phase: (0, FLOP_DROP + 0.30 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -16), ("tail", -20), ("caudal_fin", -19)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 9 * max(0.0, sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 6 * max(0.0, curl(phase))), 0))
    fold_dorsal(flop, 0.62)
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
    parser.add_argument("--layout", action="store_true", help="write pictures of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    for sex, file in TEXTURES.items():
        paintkit.save(ASSETS / f"textures/entity/{file}.png", *(layout_picture(fish) if args.layout else paint(sex, fish, fin_parts)))
    if args.layout:
        for part in sorted({face.island for face in fish.faces()}):
            every = np.concatenate([face.uvs for face in fish.faces() if face.island == part])
            print(part, np.round(every.min(axis=0)), np.round(every.max(axis=0)))
    check_layout(fish)
