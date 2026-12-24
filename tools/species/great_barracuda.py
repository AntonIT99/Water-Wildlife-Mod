"""Great barracuda (Sphyraena barracuda), adult and young: model, textures and animations.

    python tools/species/great_barracuda.py            writes the asset files, with a second texture for the young
    python tools/species/great_barracuda.py --layout   writes a texture that shows the layout instead

A big adult of 120 cm total length at real size: 16 units to the block, so 19.2 units from the tip of the
lower jaw to the tips of the tail. Lengths below are `d`, units behind that tip; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs of fish taken from
the side: gill cover ends at 23 % of the total length, eye 2.6 %, greatest depth 13 %, tail stalk 6.3 %,
first dorsal fin from 37 %, second dorsal fin from 62 % to 70 %, anal fin just behind and below it.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "great_barracuda"
WIDTH, HEIGHT = 512, 256
DENSITY = 29        # texels per unit: a texel is about 2 mm of fish
EYE_DENSITY = 56
TOOTH_DENSITY = 56
LENGTH = 19.2
AXIS = 1.31         # height of the tip of the jaw and of the middle of the tail


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (3.60, 2.420, 0.460, 0.860),
    (4.60, 2.520, 0.405, 0.950),
    (5.60, 2.620, 0.300, 1.000),
    (6.80, 2.705, 0.215, 1.030),
    (8.20, 2.735, 0.200, 1.040),
    (9.90, 2.700, 0.205, 1.010),
    (11.50, 2.560, 0.275, 0.920),
    (12.80, 2.330, 0.400, 0.790),
    (14.10, 2.070, 0.570, 0.610),
    (15.30, 1.935, 0.690, 0.430),
    (16.50, 1.915, 0.700, 0.265),
    (17.20, 1.915, 0.700, 0.265),
])
JOINTS = (9.90, 14.10, 16.50)   # body | rear | tail | caudal fin
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. A thick, round trunk.
BODY_SHAPE = [(0.38, 0.040), (0.71, 0.145), (0.92, 0.295), (1.00, 0.480), (0.94, 0.685), (0.74, 0.855), (0.41, 0.963)]
NECK_SHAPE = [(0.39, 0.032), (0.72, 0.120), (0.92, 0.260), (1.00, 0.430), (0.965, 0.645), (0.76, 0.840), (0.42, 0.960)]  # just behind the gill cover
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate
MOUTH = 3       # ring at the corner of the mouth

# The head, ring by ring: d, half width x and height y of every point. The rings before MOUTH are the
# upper jaw, a broad flat-topped wedge that ends behind the tip of the lower one. Between the points 3 and 4
# lies the flat that carries the eye.
HEAD = [
    [(0.290, 0.000, 1.600), (0.295, 0.095, 1.597), (0.310, 0.165, 1.582), (0.345, 0.210, 1.550), (0.370, 0.232, 1.495), (0.375, 0.226, 1.432),
     (0.350, 0.150, 1.436), (0.330, 0.075, 1.440), (0.320, 0.000, 1.440)],
    [(0.850, 0.000, 1.775), (0.850, 0.150, 1.770), (0.850, 0.255, 1.742), (0.850, 0.312, 1.690), (0.850, 0.352, 1.580), (0.850, 0.372, 1.425),
     (0.850, 0.245, 1.450), (0.850, 0.120, 1.465), (0.850, 0.000, 1.470)],
    [(1.450, 0.000, 1.965), (1.450, 0.200, 1.958), (1.450, 0.342, 1.922), (1.450, 0.410, 1.852), (1.450, 0.482, 1.610), (1.450, 0.520, 1.320),
     (1.450, 0.345, 1.350), (1.450, 0.170, 1.370), (1.450, 0.000, 1.375)],
    # corner of the mouth: the last points are the lower jaw
    [(2.000, 0.000, 2.130), (2.000, 0.240, 2.122), (2.000, 0.412, 2.085), (2.000, 0.490, 2.015), (2.000, 0.610, 1.620), (2.000, 0.655, 1.120),
     (2.000, 0.605, 0.880), (2.000, 0.395, 0.685), (2.000, 0.000, 0.622)],
    # front and rear edge of the eye
    [(2.130, 0.000, 2.170), (2.130, 0.250, 2.162), (2.130, 0.430, 2.130), (2.130, 0.512, 2.070), (2.130, 0.670, 1.590), (2.130, 0.700, 1.120),
     (2.130, 0.640, 0.840), (2.130, 0.420, 0.660), (2.130, 0.000, 0.598)],
    [(2.780, 0.000, 2.325), (2.780, 0.285, 2.317), (2.780, 0.500, 2.280), (2.780, 0.615, 2.200), (2.780, 0.805, 1.590), (2.780, 0.830, 1.150),
     (2.780, 0.745, 0.775), (2.780, 0.470, 0.575), (2.780, 0.000, 0.520)],
    # the bulge of the cheek, where the jaw muscles lie
    [(3.080, 0.000, 2.372), (3.085, 0.300, 2.361), (3.100, 0.545, 2.310), (3.120, 0.700, 2.195), (3.140, 0.905, 1.630), (3.130, 0.930, 1.170),
     (3.080, 0.830, 0.765), (2.980, 0.500, 0.552), (2.920, 0.000, 0.500)],
    # edge of the preopercle
    [(3.440, 0.000, 2.420), (3.460, 0.310, 2.405), (3.500, 0.580, 2.335), (3.560, 0.775, 2.165), (3.620, 0.935, 1.670), (3.600, 0.945, 1.220),
     (3.480, 0.835, 0.800), (3.270, 0.520, 0.545), (3.140, 0.000, 0.488)],
    # the gill cover: a dip behind the preopercle, then its rounded plate with a blunt point
    [(3.620, 0.000, 2.440), (3.640, 0.316, 2.424), (3.680, 0.590, 2.352), (3.745, 0.785, 2.175), (3.800, 0.925, 1.680), (3.780, 0.935, 1.220),
     (3.660, 0.830, 0.790), (3.440, 0.520, 0.530), (3.300, 0.000, 0.473)],
    [(4.180, 0.000, 2.485), (4.220, 0.345, 2.466), (4.340, 0.665, 2.375), (4.480, 0.910, 2.175), (4.600, 1.060, 1.780), (4.460, 1.080, 1.270),
     (4.200, 0.940, 0.780), (3.820, 0.570, 0.505), (3.580, 0.000, 0.445)],
]
STEP = (0.0, 0.008, 0.032, 0.062, 0.078, 0.080, 0.058, 0.020, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw, and its painted end behind the corner of the mouth."""
    return np.interp(d, [0.37, 0.85, 1.45, 2.00, 2.30], [1.432, 1.425, 1.320, 1.120, 0.980])


def section(ds, shape=None):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *(shape or BODY_SHAPE), (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.008)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.90
    end[:, 2] += (0.06, 0.14, 0.24, 0.36, 0.42, 0.36, 0.24, 0.14, 0.06)
    return [
        *head,
        shoulder,
        section([5.20, 5.20, 5.24, 5.32, 5.36, 5.28, 5.12, 4.88, 4.76], NECK_SHAPE),
        section(6.60),
        section(8.20),
        section(JOINTS[0]),
        section(11.50),
        section(12.80),
        section(JOINTS[1]),
        section(15.30),
        section(JOINTS[2]),
        end,
    ]


PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 7, 9, 14, 17, 19
EYE = dict(d=2.455, y=1.905, radius=0.262)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (414, 104), "dorsal_1": (4, 116), "dorsal_2": (58, 116), "anal": (128, 116), "pectoral": (198, 116),
          "pelvic": (268, 116), "jaw": (4, 170), "maxilla": (76, 170), "eye": (130, 170), "teeth_upper": (174, 170), "teeth_lower": (174, 194),
          "fangs_upper": (258, 170), "fangs_lower": (258, 194), "mouth": (294, 170), "gills": (310, 170)}
PATCH = 6      # side of the plain patch for the gill slit, and width of the one for the inside of the mouth
GUM = 20       # height of the latter
TEETH = 17     # texels a row of teeth is high


def along_contour(contour, count, start=0.0):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(start * arc[-1], arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # First dorsal: five spines, small for so large a fish.
    bases = np.linspace(7.10, 8.15, 5)
    first = [((b, float(top(b))), t) for b, t in zip(bases, [(7.92, 3.600), (8.20, 3.520), (8.38, 3.300), (8.48, 3.060), (8.50, 2.860)])]
    # Second dorsal and anal: a high front, a hollow rear edge, a drawn-out last ray.
    bases = np.linspace(12.00, 13.50, 10)
    rear = along_contour([(13.56, 3.180), (13.45, 2.850), (13.50, 2.560), (13.66, 2.390), (13.92, 2.270)], 8)
    second = [((b, float(top(b))), t) for b, t in zip(bases, [(13.00, 3.060), (13.66, 3.480), *rear])]
    bases = np.linspace(12.25, 13.75, 10)
    rear = along_contour([(13.80, -0.330), (13.70, -0.040), (13.76, 0.180), (13.92, 0.330), (14.16, 0.440)], 8)
    anal = [((b, float(bot(b))), t) for b, t in zip(bases, [(13.22, -0.280), (13.90, -0.620), *rear])]

    # Tail fin: long, drawn-out lobes; the rear edge bulges twice, with a notch in the middle between.
    front = [(16.90, 1.060), (17.65, 1.560), (18.45, 1.990)]
    rear = along_contour([(19.20, 2.300), (18.86, 1.900), (18.62, 1.600), (18.50, 1.330), (18.48, 1.020), (18.44, 0.720), (18.30, 0.420), (18.10, 0.180), (17.98, 0.0)], 13)
    upper = [*front, *map(tuple, rear)]
    lower = [(16.60 + (d - 16.60) * 0.965, -h * 0.98) for d, h in upper[:-1]]
    tips = [*upper, *lower[::-1]]
    spread = np.linspace(1, -1, len(tips))
    caudal = [((16.54, AXIS + 0.555 * s), (d, AXIS + h)) for s, (d, h) in zip(spread, tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(1.72, 0.260), (1.90, 0.150), (1.86, 0.000), (1.62, -0.200), (1.24, -0.360), (0.80, -0.430)], 11)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.170, -0.170, 11), pectoral_tips)]
    pelvic_tips = along_contour([(1.22, 0.330), (1.30, 0.200), (1.16, -0.040), (0.94, -0.250), (0.64, -0.360)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.130, -0.130, 7), pelvic_tips)]
    return {
        "dorsal_1": Fin(first, [0, 1, 2, 4], pad=0.045, embed=0.18),
        "dorsal_2": Fin(second, [0, 1, 3, 6, 9], pad=0.045, embed=0.18),
        "anal": Fin(anal, [0, 1, 3, 6, 9], pad=0.045, embed=0.18),
        "caudal": Fin(caudal, [0, 1, 3, 6, 10, 15, 20, 24, 27, 29, 30], pad=0.045, embed=0.25),
        "pectoral": Fin(pectoral, [0, 4, 10], pad=0.045, embed=0.16),
        "pelvic": Fin(pelvic, [0, 3, 6], pad=0.045, embed=0.13),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.955, 1.370, z(4.82)])
PECTORAL_ALONG = unit([0.40, -0.16, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.330, 0.310, z(6.15)])
PELVIC_ALONG = unit([0.30, -0.42, 0.85])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin, height of the tongue in the
# middle. Its blunt tip stands out in front of the upper jaw. The mouth is never quite shut: a narrow gap
# lets the teeth be seen.
JAW = [(0.000, 0.090, 1.335, 1.215, 1.345), (0.130, 0.185, 1.350, 1.090, 1.340), (0.370, 0.250, 1.300, 0.960, 1.330), (0.850, 0.375, 1.285, 0.825, 1.400),
       (1.450, 0.520, 1.225, 0.700, 1.330), (2.060, 0.675, 1.080, 0.595, 1.120)]
# The maxilla, a long blade along the upper lip that widens behind: d, half width and height of its upper and of its lower edge.
MAXILLA = [((0.80, 0.352, 1.520), (0.80, 0.385, 1.415)), ((1.45, 0.470, 1.560), (1.45, 0.555, 1.300)), ((1.98, 0.606, 1.450), (1.96, 0.700, 1.090)),
           ((2.22, 0.690, 1.330), (2.20, 0.750, 0.990)), ((2.38, 0.745, 1.190), (2.33, 0.762, 1.060))]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 1.45, 0))
    body = model.bone("body", "root", (0, 1.45, z(7.4)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 1.05, z(2.06)))
    model.bone("dorsal_fin_1", "body", (0, top(7.10), z(7.10)))
    model.bone("dorsal_fin_2", "rear", (0, top(12.0), z(12.0)))
    model.bone("anal_fin", "rear", (0, bot(12.25), z(12.25)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def gum(near, far):
        """The inside of the mouth between two shares of the way from its middle (0) to the lip (1)."""
        x, y = LAYOUT["mouth"]
        near, far = (y + 1.5 + share * (GUM - 3) for share in (near, far))
        return [(x + 1.5, near), (x + PATCH - 1.5, near), (x + PATCH - 1.5, far), (x + 1.5, far)]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """The middle of the body at this ring: the snout is not level with the rest."""
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH and k >= LIP:      # palate and back of the mouth
            mesh.add(points, gum((8 - k) / 3, (7 - k) / 3), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 7, 8), (1, 2, 6, 7), (2, 3, 4, 6), (4, 5, 6)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.10 + 0.40 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.85, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a trough of its own, so that the mouth can open, filled by the tongue.
    def jaw_ring(d, w, lip, chin, tongue):
        depth = lip - chin
        return [(0, tongue, z(d)), (w, lip, z(d)), (0.97 * w, chin + 0.50 * depth, z(d)), (0.66 * w, chin + 0.13 * depth, z(d)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - np.concatenate([flat[1:] for flat in chin.flat]).min(axis=0)
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0 and i < 2:            # the fleshy tip, in front of the upper jaw
            jaw.add(points, [chin.flat[0][3] + chin_corner + (n, 0) for n in (1, 2, 2, 1)], outward=(0, 1, 0), island="jaw", mirrored=True)
        elif k == 0:
            jaw.add(points, gum(0, 1), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:4], JAW[i + 1][2:4]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in range(5)][:4], [chin.flat[0][max(j, 1)] + chin_corner + (2, 0) for j in range(4)],
                outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in range(4)], mirrored=True)
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in (0, 3, 4)], [chin.flat[0][max(j, 1)] + chin_corner + (2, 0) for j in (0, 3, 4)], outward=(0, 0, -1), island="jaw", mirrored=True)

    # The maxilla lies on the cheek like a plate; its lower edge stands off and covers the corner of the mouth.
    mx, my = LAYOUT["maxilla"]
    for (upper_a, lower_a), (upper_b, lower_b) in zip(MAXILLA, MAXILLA[1:]):
        corners = [upper_a, upper_b, lower_b, lower_a]
        for side in (1, -1):
            body.add([(x * side, y, z(d)) for d, x, y in corners], [(mx + 2 + (d - 0.80) * DENSITY, my + 2 + (1.56 - y) * DENSITY) for d, _, y in corners], outward=(side, 0, 0),
                     island="maxilla", attrs=[(d, y, v) for (d, _, y), v in zip(corners, (0, 0, 1, 1))], mirrored=side < 0)

    # Teeth: sheets along each jaw and across its tip, cut out by the texture. Shut, their points lie in the other jaw.
    high = TEETH / TOOTH_DENSITY
    upper = [(0.88 * float(np.interp(d, [0.375, 0.85, 1.45, 2.0], [ring[LIP][0] for ring in loft.rings[:MOUTH + 1]])), float(mouth(d)) + 0.02, z(d)) for d in (0.42, 0.95, 1.62)]
    lower = [(float(np.interp(d, *np.array(JAW).T[[0, 1]])) * 0.84, float(np.interp(d, *np.array(JAW).T[[0, 2]])) - 0.02, z(d)) for d in (0.20, 0.85, 1.62)]
    for mesh, line_, sign, name in ((body, upper, -1, "upper"), (jaw, lower, 1, "lower")):
        tx, ty = LAYOUT[f"teeth_{name}"]
        for (a, b) in zip(line_, line_[1:]):
            for side in (1, -1):
                points = [(a[0] * side, a[1], a[2]), (b[0] * side, b[1], b[2]), (b[0] * side, b[1] + sign * high, b[2]), (a[0] * side, a[1] + sign * high, a[2])]
                us = [tx + (p[2] - line_[0][2]) * TOOTH_DENSITY for p in points]
                mesh.add(points, [(us[0], ty), (us[1], ty), (us[2], ty + TEETH), (us[3], ty + TEETH)], outward=(side, 0, 0), island=f"teeth_{name}", mirrored=True)
        tx, ty = LAYOUT[f"fangs_{name}"]
        x, y, depth = line_[0]
        half = x * TOOTH_DENSITY
        mesh.add([(-x, y, depth), (x, y, depth), (x, y + sign * high, depth), (-x, y + sign * high, depth)],
                 [(tx + 14 - half, ty), (tx + 14 + half, ty), (tx + 14 + half, ty + TEETH), (tx + 14 - half, ty + TEETH)], outward=(0, 0, -1), island=f"fangs_{name}", mirrored=True)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((4, 3), (5, 3), (5, 4), (4, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, EYE["y"], z(EYE["d"])])
    spot[0] = centre[0] - (normal[1] * (spot[1] - centre[1]) + normal[2] * (spot[2] - centre[2])) / normal[0]
    back = unit(np.array([0, 0, 1.0]) - normal * normal[2])
    up = np.cross(back, normal)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height):
        offset = radius * np.cos(angle) * back + radius * np.sin(angle) * up
        return spot + offset + height * normal, eye_corner + EYE_DENSITY * radius * np.array([np.cos(angle), -np.sin(angle)]), (radius * np.cos(angle), radius * np.sin(angle))

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.022) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.046) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("anal", "anal_fin"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",),
                  tolerance=0.0062)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.10, 0.18, 0.25, 0.32, 0.40, 0.52, 0.66, 0.80, 0.90, 1.00],
                 [(60, 80, 87), (66, 88, 96), (82, 105, 114), (150, 170, 179), (198, 213, 221), (210, 223, 231), (218, 230, 237), (233, 241, 246), (246, 251, 253), (252, 254, 254), (255, 255, 255)])
DARK = (32, 40, 46)
BAR = (84, 104, 115)
BLOTCH = (30, 34, 40)

# The lateral line: from the upper corner of the gill cover down to the middle of the tail.
LATERAL = ([4.60, 6.00, 8.00, 10.00, 12.00, 14.00, 16.60], [2.060, 2.040, 1.985, 1.880, 1.700, 1.470, 1.320])

BARS = 20


def bar_places():
    gaps = np.interp(np.arange(BARS - 1), [0, 6, 12, BARS - 2], [0.50, 0.60, 0.59, 0.48])
    places = 5.45 + np.concatenate([[0.0], np.cumsum(gaps)])
    return [p + 0.09 * (float(paintkit.cell_random(i, 0, 191)) - 0.5) for i, p in enumerate(places)]


def bars(d, y):
    """Strength 0..1 of the dark bars. They hang down from the dark back, broad at the top, across the lateral line
    and end a little below it."""
    line_y = np.interp(d, *LATERAL)
    result = np.zeros(np.shape(d))
    for i, place in enumerate(bar_places()):
        a, b, c = (float(paintkit.cell_random(i, s, 192)) for s in range(3))
        up = (y - line_y) / (np.interp(place, [5, 9, 13, 16], [0.62, 0.66, 0.60, 0.50]))   # 0 on the lateral line, 1 near the back
        foot = np.interp(place, [5.4, 7.0, 9.5, 13.0, 16.2], [0.25, 0.55, 0.66, 0.50, 0.28]) * (0.70 + 0.6 * b)
        middle = place + 0.20 * up + 0.10 * np.abs(up) * up + 0.03 * np.sin(3 * up + 6 * c)
        half = np.interp(up, [-0.8, -0.3, 0.1, 0.5, 0.95], [0.09, 0.150, 0.165, 0.180, 0.225]) * np.interp(place, [5.4, 7.0, 12.0, 16.2], [0.85, 1.0, 1.0, 0.85]) * (0.82 + 0.36 * a)
        strength = np.interp(place, [5.4, 6.6, 14.0, 16.2], [0.70, 1.0, 1.0, 0.80])
        shape = step(half + 0.040, half - 0.040, np.abs(d - middle)) * step(-foot - 0.14, -foot + 0.14, up)
        result = np.maximum(result, strength * shape)
    return result


# Irregular black blotches, low on the hind flank and on the root of the tail: d, y, half length, half height, tilt.
BLOTCHES = [(9.10, 0.92, 0.09, 0.08, 0.2), (9.92, 0.98, 0.12, 0.15, -0.3), (10.05, 0.70, 0.13, 0.13, 0.5), (10.95, 0.78, 0.17, 0.15, 0.6), (11.55, 0.98, 0.09, 0.08, 0.0), (11.98, 0.74, 0.12, 0.13, 0.3),
            (12.25, 0.92, 0.20, 0.13, 0.5), (13.25, 1.00, 0.10, 0.17, 0.3), (13.40, 0.78, 0.14, 0.09, 0.2), (14.45, 0.96, 0.24, 0.11, -0.4), (15.25, 1.04, 0.10, 0.12, 0.3), (15.42, 0.84, 0.16, 0.08, -0.2),
            (16.05, 1.52, 0.13, 0.08, 0.3), (16.22, 1.16, 0.10, 0.17, -0.3)]


def blotches(d, y):
    result = np.zeros(np.shape(d))
    rough = 0.9 * (noise(d * 6, y * 6, 61) - 0.5) + 0.7 * (noise(d * 13, y * 13, 62) - 0.5)
    for at, height, a, b, tilt in BLOTCHES:
        along, across = (d - at) + tilt * (y - height), (y - height) - 0.4 * tilt * (d - at)
        result = np.maximum(result, step(1.25, 0.95, np.hypot(along / a, across / b) + rough))
    return result


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    wave = 0.030 * (noise(d * 1.2, t * 3, 21) - 0.5) + 0.018 * (noise(d * 4, t * 6, 22) - 0.5)
    colour = ramp(np.clip(t + wave * step(0.02, 0.12, t), 0, 1), *BACK_TO_BELLY)

    # Form, painted softly and the same on both sides: shade gathers low on the flank, a sheen runs along the middle.
    colour *= np.interp(t, [0.0, 0.10, 0.25, 0.40, 0.52, 0.66, 0.78, 0.90, 1.0], [0.90, 0.98, 1.02, 1.03, 1.02, 0.97, 0.97, 1.0, 1.0])[..., None]
    # The step from the lit facet of the upper flank to the next would run along the whole fish as a line.
    colour *= np.interp(k, [1.98, 2.02, 2.98, 3.02, 4.0], [1.0, 1.02, 0.92, 1.05, 1.0])[..., None]

    # Bars hanging from the back, their edges broken by the scales they lie on; between them the scales shine.
    jag = 0.085 * (paintkit.cell_random(xs // 2, ys // 2, 27) - 0.5)
    bar = bars(d + jag, y + jag)
    dark = bar * step(0.05, 0.14, t)
    colour = mix(colour, BAR, 0.84 * dark)
    line_y = np.interp(d, *LATERAL)
    bright = step(5.0, 5.6, d) * step(0.19, 0.26, t) * step(line_y - 0.30, line_y - 0.02, y) * (1 - step(0.0, 0.25, bar))
    colour = mix(colour, (236, 245, 249), 0.38 * bright * step(0.10, 0.55, noise(d * 5, y * 6, 63) + 0.35 * paintkit.cell_random(xs // 2, ys // 2, 64)))

    # Scales: rows that run down and forward, hardly darker between them. A cool gleam here and there.
    scaled = step(0.95, 0.80, t)
    rows = ((xs + ys) / 3.0) % 1.0
    chance = paintkit.cell_random((xs + ys) // 3, (xs - ys) // 3, 25)
    colour *= (1 + scaled * (0.018 - 0.050 * (rows > 0.62) + 0.055 * (chance - 0.5)))[..., None]
    gleam = noise(d * 1.0, t * 5, 31)
    colour = mix(colour, (250, 253, 254), 0.35 * step(0.55, 0.85, gleam) * step(0.3, 0.45, t) * step(0.9, 0.7, t))
    colour = mix(colour, (152, 176, 188), 0.28 * step(0.42, 0.15, gleam) * step(0.3, 0.42, t) * step(0.72, 0.55, t))

    # The lateral line: a thin dark thread.
    visible = step(4.8, 5.2, d) * step(16.8, 16.2, d) * (k < 5)
    colour = mix(colour, (96, 114, 124), 0.55 * visible * (np.abs(y - line_y) < 0.020))

    colour = mix(colour, BLOTCH, 0.90 * blotches(d, y) * (k > 2.5) * step(0.93, 0.88, t))

    # Where fins stand on the body.
    colour *= (1 - 0.25 * (t < 0.03) * (((d > 7.05) & (d < 8.25)) | ((d > 11.95) & (d < 13.6))))[..., None]
    colour = mix(colour, (142, 154, 160), 0.55 * step(1.0, 0.4, np.hypot((d - 4.92) / 0.24, (y - 1.36) / 0.21)))
    # The scales thin out over the root of the dark tail fin.
    colour = mix(colour, (150, 165, 174), 0.75 * step(16.30, 16.95, d + 0.30 * (noise(d * 4, t * 14, 28) - 0.5)))
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.50 * step(0.26, 0.02, behind) * step(0.8, 1.8, k) * step(7.6, 6.4, k))[..., None]

    head = paint_head(x, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.024):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


# edge of the preopercle, from the upper cheek round to the throat
PREOPERCLE_EDGE = [(3.55, 2.15), (3.62, 1.67), (3.60, 1.22), (3.48, 0.80), (3.27, 0.55)]
SIDE = ([0.00, 0.12, 0.24, 0.36, 0.50, 0.66, 0.82, 1.00],
        [(62, 80, 86), (72, 92, 98), (102, 122, 129), (152, 171, 178), (186, 201, 208), (212, 223, 228), (236, 242, 245), (248, 251, 251)])


def paint_head(x, y, d, k, ring, t, xs, ys):
    """Dark steel crown, smooth grey-silver cheek without scales, a black edge to the gill cover."""
    head = ramp(t, *SIDE)
    # The upper jaw has no throat below it, so its own girth would paint its side white: colour it by height.
    snout = ramp((y - mouth(d)) / 0.60, [0.0, 0.25, 0.5, 0.8, 1.0], [(128, 146, 152), (118, 137, 143), (96, 115, 121), (72, 90, 96), (62, 79, 85)])
    head = np.where((ring < MOUTH)[..., None], snout, mix(head, snout, step(4.4, 3.0, ring) * step(0.0, 0.10, y - mouth(d))))
    fleck = noise(d * 6, y * 7, 32)
    head *= (1 + 0.09 * (fleck - 0.5) + 0.03 * (paintkit.cell_random(xs // 2, ys // 2, 33) - 0.5))[..., None]

    # Relief: the smooth cheek plate gleams; behind the edge of the preopercle lies a crease.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    cover = d > np.interp(y, [0.55, 0.80, 1.22, 1.67, 2.15], [3.27, 3.48, 3.60, 3.62, 3.55])
    flank = step(0.20, 0.30, t)
    head = mix(head, (224, 234, 239), 0.55 * step(1.0, 0.2, np.hypot((d - 3.12) / 0.42, (y - 1.32) / 0.36)))
    head = mix(head, (220, 231, 236), 0.50 * step(1.0, 0.2, np.hypot((d - 4.12) / 0.30, (y - 1.42) / 0.42)))
    head = mix(head, (126, 145, 153), 0.35 * step(1.0, 0.4, np.hypot((d - 2.95) / 0.62, (y - 0.90) / 0.11)))
    head = mix(head, (228, 237, 241), 0.25 * flank * ~cover * step(0.090, 0.045, edge))
    head *= (1 - 0.26 * flank * cover * step(0.085, 0.020, edge))[..., None]

    # The gill cover ends in a black membrane.
    head = mix(head, DARK, 0.92 * step(GILL_RING - 0.17, GILL_RING - 0.10, ring) * step(1.6, 2.2, k) * step(7.6, 7.0, k))
    # folds of the gill membrane under the throat
    fold = np.minimum.reduce([np.abs(ring - at) for at in (PREOPERCLE + 1.35, PREOPERCLE + 1.65)])
    head *= (1 - 0.12 * step(0.07, 0.03, fold) * step(5.4, 6.0, k) * step(7.9, 7.3, k))[..., None]

    # A deep groove runs above the maxilla, from the nostril down in front of the eye.
    head = mix(head, (40, 50, 54), 0.70 * line(d, y, [(0.72, 1.565), (1.45, 1.605), (1.95, 1.500), (2.24, 1.345), (2.38, 1.220)], 0.022))
    # behind the corner of the mouth the colours of the lower jaw run on
    below = step(2.75, 2.10, d) * step(0.02, -0.04, y - mouth(d)) * (ring >= MOUTH)
    head = mix(head, jaw_ramp(np.interp((mouth(d) - y) / 0.48, [0.0, 0.5, 0.87, 1.0], [1, 2, 3, 4])), 0.95 * below)
    head = mix(head, (52, 60, 62), 0.60 * (ring < MOUTH) * (y < mouth(d) + 0.036) * (k > 4))
    head = mix(head, (50, 60, 64), 0.65 * step(0.75, 0.32, d))  # the dark tip

    # The eye sits in a dark ring under a pale brow. Nostril.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (150, 168, 174), 0.45 * step(1.65, 1.40, socket) * (k > 3.0) * (y < EYE["y"]))
    head = mix(head, (46, 56, 61), 0.70 * step(1.32, 1.14, socket) * (k > 2.4))
    head = mix(head, (26, 32, 34), 0.85 * (np.hypot((d - 1.90) * 0.8, y - 1.86) < 0.036) * (k > 1.5))
    return head


def jaw_ramp(k):
    """Side of the lower jaw, from the lip (1) to the middle of the chin (4)."""
    return ramp(k, [1.0, 1.4, 2.0, 2.6, 3.2, 4.0], [(98, 115, 121), (126, 144, 150), (158, 175, 181), (202, 214, 219), (234, 241, 243), (248, 251, 251)])


def paint_jaw(attrs):
    """Grey with a dark lip and a dark, fleshy tip."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = jaw_ramp(k)
    colour = mix(colour, (88, 104, 110), 0.45 * step(0.26, 0.10, np.abs(k - 1.62)) * step(0.5, 0.9, d))  # the groove along the jaw
    colour = mix(colour, (56, 66, 70), 0.75 * step(1.0, 0.15, d + 0.10 * (k - 2)))
    colour *= (1 + 0.07 * (noise(d * 7, k * 5, 37) - 0.5))[..., None]
    return mix(colour, (50, 58, 60), 0.55 * (k < 1.14))


def paint_maxilla(attrs):
    """An olive-grey blade, lighter along its middle, with a dark lower and hind edge."""
    d, y, v = (attrs[..., i] for i in range(3))
    colour = ramp(v, [0.0, 0.18, 0.45, 0.75, 1.0], [(84, 101, 106), (122, 140, 145), (142, 159, 164), (118, 136, 141), (72, 87, 92)])
    colour *= (1 + 0.08 * (noise(d * 7, v * 4, 41) - 0.5))[..., None]
    colour = mix(colour, (66, 80, 85), 0.55 * step(1.10, 0.82, d))
    return mix(colour, (40, 49, 53), 0.70 * step(2.290, 2.330, d))


def paint_eye(attrs):
    """Dusky silver iris, a bright golden ring round a large pupil, a dark rim and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(184, 190, 182), (146, 152, 142), (90, 98, 94)])
    colour = np.where((radius < 0.72)[..., None], (226, 210, 146), colour)
    colour = np.where((radius < 0.61)[..., None], (10, 13, 20), colour)
    colour = np.where((radius > 0.91)[..., None], (38, 46, 50), colour)
    colour = np.where((np.maximum(np.abs(a + 0.19), np.abs(b - 0.24)) < 0.10)[..., None], (240, 246, 248), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.017):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & (m.gap > 0.11) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays cross when drawn out beyond it, so that
    a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


WHITE = (238, 243, 245)


def paint_spiny(m, p, q, fin):
    """First dorsal: five spines, dusky membrane cut in between their pale tips."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(62, 76, 84), (52, 62, 70), (46, 54, 62), (52, 60, 68)])
    colour = mix(colour, (112, 126, 134), 0.70 * (m.ray < 0.022))
    colour = mix(colour, (212, 220, 224), 0.85 * step(0.87, 0.95, m.along))
    return colour, m.inside & (m.along <= 1 - 0.14 * np.sin(np.pi * m.across))


def paint_soft(m, p, q, fin):
    """Second dorsal and anal: blackish, with a white tip and a pale trailing end."""
    colour = ramp(m.along, [0.0, 0.15, 0.4, 1.0], [(92, 108, 116), (58, 70, 78), (42, 50, 58), (40, 47, 55)])
    colour = rays_of(m, colour, (88, 100, 108), 0.40)
    reach = np.hypot(p - fin.rays[1, 1, 0], q - fin.rays[1, 1, 1])
    colour = mix(colour, WHITE, step(0.42, 0.28, reach + 0.10 * (noise(p * 9, q * 9, 51) - 0.5)))
    colour = mix(colour, (196, 206, 211), 0.70 * step(0.85, 1.0, m.position) * step(0.45, 0.80, m.along))
    return colour, m.inside & (m.along <= 1)


def paint_caudal(m, p, q, fin):
    """Blackish, paler where the scales end, with white tips to both lobes."""
    colour = ramp(m.along, [0.0, 0.28, 0.50, 1.0], [(66, 78, 86), (52, 62, 70), (42, 50, 58), (38, 45, 53)])
    # the silver of the scales runs out along the rays, furthest in the middle
    reach = 0.27 + 0.17 * (1 - np.abs(2 * m.position - 1)) + 0.14 * (noise(m.position * 26, 0 * p, 55) - 0.5)
    colour = mix(colour, (168, 182, 190), 0.90 * step(reach + 0.10, reach - 0.08, m.along))
    colour *= (1 + 0.10 * (noise(m.position * 30, m.along * 6, 53) - 0.5))[..., None]
    colour = rays_of(m, colour, (86, 98, 107), 0.32, branch=0.45)
    high = np.abs(q - AXIS)
    colour = mix(colour, WHITE, step(1.72, 1.86, high + 0.35 * (p - 18.9) + 0.12 * (noise(p * 6, q * 6, 54) - 0.5)))
    return colour, m.inside & (m.along <= 1)


def paint_paired(m, p, q, fin, dusk):
    """Pectoral fins dusky grey, pelvic fins pale with a dusky middle."""
    pale = ramp(m.along, [0.0, 0.3, 0.7, 1.0], [(226, 233, 236), (206, 215, 220), (188, 199, 205), (228, 235, 238)])
    dark = ramp(m.along, [0.0, 0.2, 0.7, 1.0], [(150, 164, 170), (116, 131, 138), (96, 110, 118), (112, 126, 134)])
    colour = mix(pale, dark, dusk)
    colour = rays_of(m, colour, mix(np.array((136, 150, 158.0)), (62, 74, 82), dusk), 0.45)
    colour = mix(colour, mix(np.array((240, 244, 246.0)), (66, 78, 86), dusk), 0.65 * step(0.10, 0.02, m.position))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": paint_spiny, "dorsal_2": paint_soft, "anal": paint_soft, "caudal": paint_caudal,
                "pectoral": lambda *a: paint_paired(*a, 1.0), "pelvic": lambda *a: paint_paired(*a, 0.0)}

# ---------------------------------------------------------------------------------------------
# The young, up to about 30 cm: golden brown above and pale below, with a row of dark blotches along the flank that a
# stripe from the snout through the eye joins, and saddles over the back above them. The marks are placed on the side
# view, (d, y), so that they run on over the joints and the edge of the gill cover, and meet over the back.

YOUNG_BACK_TO_BELLY = ([-1.00, -0.62, -0.34, -0.10, 0.25, 0.60, 1.00],
                       [(255, 251, 234), (254, 247, 222), (244, 228, 178), (228, 204, 130), (206, 178, 98), (172, 146, 76), (138, 115, 58)])
YOUNG_DARK = (56, 37, 24)
YOUNG_SADDLE = (88, 65, 34)
# The middle of the stripe: from the snout through the eye, then down to the middle of the tail.
YOUNG_STRIPE = ([0.20, 1.45, 2.45, 3.50, 4.60, 8.00, 12.00, 16.60], [1.500, 1.690, 1.860, 1.800, 1.720, 1.560, 1.420, 1.315])
YOUNG_BLOTCHES = 11


def young_place(d, y):
    """Height above (to 1, the ridge of the back) or below (to -1, the belly) the middle of the stripe."""
    at = [ring[0][0] for ring in HEAD]
    high = np.interp(d, [*at, *OUTLINE.at[2:]], [*(ring[0][2] for ring in HEAD), *(top(b) for b in OUTLINE.at[2:])])
    low = np.interp(d, [0.3, 0.85, 2.0, 4.18, *OUTLINE.at[2:]], [0.98, 0.82, 0.60, 0.445, *(bot(b) for b in OUTLINE.at[2:])])
    middle = np.interp(d, *YOUNG_STRIPE)
    return np.where(y > middle, (y - middle) / (high - middle), (y - middle) / (middle - low))


def young_marks(d, y):
    """Strength 0..1 of the dark blotches with their stripe, and of the browner saddles above them."""
    v, off = young_place(d, y), y - np.interp(d, *YOUNG_STRIPE)
    ragged = 0.30 * (noise(d * 3.4, y * 4, 71) - 0.5) + 0.16 * (noise(d * 8, y * 9, 76) - 0.5)
    half = np.interp(d, [0.2, 1.4, 2.4, 4.6, 6.0, 14.0, 16.4], [0.05, 0.12, 0.17, 0.17, 0.11, 0.10, 0.15])
    stripe = np.interp(d, [4.4, 5.6, 14.5, 16.0], [0.95, 0.72, 0.72, 0.95]) * step(half + 0.05, half - 0.03, np.abs(off + 0.3 * ragged))
    dark, saddle = stripe, np.zeros(np.shape(d))
    for i, place in enumerate(np.linspace(5.10, 15.45, YOUNG_BLOTCHES)):
        a, b, c = (float(paintkit.cell_random(i, s, 72)) for s in range(3))
        place += 0.22 * (float(paintkit.cell_random(i, 3, 72)) - 0.5)      # no two alike, or they look printed
        long_ = 0.28 + 0.13 * a
        tall = np.interp(place, [5.0, 8.0, 12.0, 15.5], [0.34, 0.42, 0.38, 0.27]) * (0.82 + 0.38 * b)
        # rounded blocks rather than discs: a disc is gone at the size at which the young are seen
        block = ((np.abs(d - place) / long_) ** 2.6 + (np.abs(off + 0.04) / tall) ** 2.6) ** (1 / 2.6)
        dark = np.maximum(dark, step(1.10, 0.90, block + ragged))
        middle = place + 0.22 * (c - 0.5) * np.clip(v, 0, 1) - 0.10 * np.clip(v, 0, 1)
        width = np.interp(v, [0.2, 0.6, 1.0], [0.25, 0.25, 0.33]) * (0.85 + 0.3 * a)
        saddle = np.maximum(saddle, step(width + 0.06, width - 0.05, np.abs(d - middle) + 0.5 * ragged) * step(0.05, 0.2, v))
    # the root of the tail is dark from top to bottom
    dark = np.maximum(dark, step(16.10, 16.35, d + ragged))
    return dark, saddle


def paint_young_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    v = young_place(d, y)
    colour = ramp(v + 0.12 * (noise(d * 1.3, y * 3, 73) - 0.5), *YOUNG_BACK_TO_BELLY)
    # The snout has no throat below it, only the lower jaw: its side belongs to the brown of the back.
    colour = mix(colour, (170, 137, 74), 0.75 * (ring < MOUTH) * step(-0.25, 0.10, v))

    dark, saddle = young_marks(d, y)
    head = step(4.9, 4.2, d)
    colour = mix(colour, YOUNG_SADDLE, 0.82 * saddle * (1 - head))
    colour = mix(colour, (118, 88, 46), 0.45 * head * step(0.35, 0.75, v) * step(0.35, 0.65, noise(d * 2.4, x * 3, 74)))
    colour = mix(colour, YOUNG_DARK, 0.93 * dark)

    # Fine scales behind the head and a soft gleam on the pale belly, so that no part is flat.
    chance = paintkit.cell_random((xs + ys) // 3, (xs - ys) // 3, 25)
    rows = ((xs + ys) / 3.0) % 1.0
    colour *= (1 + (1 - head) * (0.02 - 0.06 * (rows > 0.62) + 0.10 * (chance - 0.5)))[..., None]
    colour *= (1 + head * 0.10 * (noise(d * 6, y * 7, 32) - 0.5))[..., None]
    # Form: light on the shoulder of the back, shade low on the flank, and the steps between the facets eased.
    colour *= np.interp(t, [0.0, 0.12, 0.28, 0.45, 0.62, 0.74, 0.88, 1.0], [0.92, 1.02, 1.05, 1.03, 0.98, 0.95, 0.99, 1.0])[..., None]
    colour *= np.interp(k, [1.98, 2.02, 2.98, 3.02, 4.0], [1.0, 1.02, 0.94, 1.05, 1.0])[..., None]

    # Head: creases of the preopercle and the gill cover, a groove above the maxilla, the nostril.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    flank = (ring <= GILL_RING) * step(0.20, 0.30, t)
    colour *= (1 - 0.24 * flank * step(0.085, 0.020, edge))[..., None]
    colour = mix(colour, (112, 82, 46), 0.70 * step(GILL_RING - 0.15, GILL_RING - 0.08, ring) * (ring <= GILL_RING) * step(1.6, 2.2, k) * step(7.6, 7.0, k))
    colour = mix(colour, (66, 46, 28), 0.60 * line(d, y, [(0.72, 1.565), (1.45, 1.605), (1.95, 1.500), (2.24, 1.345), (2.38, 1.220)], 0.022))
    below = step(2.75, 2.10, d) * step(0.02, -0.04, y - mouth(d)) * (ring >= MOUTH)
    colour = mix(colour, young_jaw_ramp(np.interp((mouth(d) - y) / 0.48, [0.0, 0.5, 0.87, 1.0], [1, 2, 3, 4])), 0.95 * below)
    colour = mix(colour, YOUNG_DARK, 0.75 * step(0.95, 0.40, d))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    colour = mix(colour, (236, 206, 130), 0.55 * step(1.55, 1.35, socket) * (k > 3.0) * (y < EYE["y"] - 0.12))
    colour = mix(colour, YOUNG_DARK, 0.80 * step(1.28, 1.14, socket) * (k > 2.4))
    colour = mix(colour, YOUNG_DARK, 0.80 * (np.hypot((d - 1.90) * 0.8, y - 1.86) < 0.036) * (k > 1.5))
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    return colour * (1 - 0.35 * (behind >= 0) * step(0.26, 0.02, behind) * step(0.8, 1.8, k) * step(7.6, 6.4, k))[..., None]


def young_jaw_ramp(k):
    return ramp(k, [1.0, 1.4, 2.0, 2.6, 3.2, 4.0], [(116, 86, 48), (168, 134, 78), (222, 194, 132), (246, 230, 188), (253, 245, 220), (255, 251, 234)])


def paint_young_jaw(attrs):
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = young_jaw_ramp(k) * (1 + 0.07 * (noise(d * 7, k * 5, 37) - 0.5))[..., None]
    return mix(colour, YOUNG_DARK, 0.80 * step(0.95, 0.15, d + 0.10 * (k - 2)))


def paint_young_maxilla(attrs):
    """Brown like the snout above it, so that the blade does not stand out."""
    d, y, v = (attrs[..., i] for i in range(3))
    colour = ramp(v, [0.0, 0.18, 0.45, 0.75, 1.0], [(112, 82, 46), (178, 144, 82), (200, 166, 100), (166, 132, 74), (92, 66, 38)])
    return mix(colour, YOUNG_DARK, 0.65 * step(1.15, 0.82, d))


def paint_young_eye(attrs):
    """A pale golden ring round the pupil: the one bright spot in the dark stripe."""
    colour, alpha = paint_eye(attrs)
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    iris = (radius >= 0.55) & (radius <= 0.91)
    return np.where(iris[..., None], ramp(b, [-0.9, 0.0, 0.9], [(250, 232, 172), (242, 218, 146), (206, 172, 98)]), colour), alpha


def paint_young_fin(m, p, q, fin, painter):
    """Pale and nearly plain, cut out like the adult's fin; a little brown at the root of the unpaired ones."""
    alpha = painter(m, p, q, fin)[1]
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], [(204, 174, 112), (232, 208, 152), (244, 226, 180), (252, 238, 202)])
    return rays_of(m, colour, (170, 138, 86), 0.45), alpha


def paint_young_caudal(m, p, q, fin):
    """Pale, with the dark root of the tail reaching on to it in a rounded edge, and a dusky smear along each lobe."""
    colour, alpha = paint_young_fin(m, p, q, fin, paint_caudal)
    high = np.abs(q - AXIS)
    root = step(17.42, 17.22, p + 0.25 * high + 0.14 * (noise(q * 7, 0 * p, 75) - 0.5))
    colour = mix(colour, (132, 100, 58), 0.45 * step(18.6, 17.2, p) * step(0.35, 0.60, m.along + high))
    return mix(colour, YOUNG_DARK, 0.92 * root), alpha


YOUNG_FIN_PAINTERS = {name: (lambda *a, painter=painter: paint_young_fin(*a, painter)) for name, painter in FIN_PAINTERS.items()} | {"caudal": paint_young_caudal}


# Teeth: place of the middle in texels, width at the root, length. Fangs in front, a row of blades behind.
ROWS = {
    "teeth_upper": [(3, 6, 15), (11, 6, 16), (19, 6, 13), (26, 4, 9), (33, 5, 12), (40, 4, 9), (46, 4, 8), (52, 4, 7), (58, 4, 7), (64, 3, 6)],
    "teeth_lower": [(3, 5, 9), (11, 4, 7), (17, 4, 7), (23, 4, 8), (30, 5, 9), (37, 5, 10), (44, 5, 10), (51, 5, 9), (58, 4, 8), (65, 4, 8), (72, 3, 6)],
    "fangs_upper": [(6, 6, 15), (11, 3, 8), (17, 3, 8), (22, 6, 15)],
    "fangs_lower": [(7, 5, 9), (21, 5, 9)],
}


def paint_teeth(colour, alpha):
    """Rows of pointed teeth, ivory with a greyish root. The root lies at the top of the picture."""
    for name, row in ROWS.items():
        x0, y0 = LAYOUT[name]
        for at, wide, long_ in row:
            for y in range(long_):
                half = 0.5 * wide * (1 - y / long_) + 0.25
                for x in range(int(np.floor(at - wide)), int(np.ceil(at + wide)) + 1):
                    if abs(x - at) <= half and x >= 0:
                        colour[y0 + y, x0 + x] = mix(np.array((214, 210, 200.0)), (252, 251, 246), min(1.0, 0.3 + y / 4))
                        alpha[y0 + y, x0 + x] = True


def paint(model, parts, young=False):
    """The texture of the adult, or of the young: the same parts at the same places in other colours."""
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = (paint_young_skin if young else paint_skin)(mask, attrs)[mask]
    alpha |= mask
    for name, painter in (("jaw", paint_young_jaw if young else paint_jaw), ("maxilla", paint_young_maxilla if young else paint_maxilla)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (44, 40, 42), True
    # the inside of the mouth: a pale, greyish pink tongue and palate, darker towards the lips
    px, py = LAYOUT["mouth"]
    colour[py:py + GUM, px:px + PATCH] = ramp(np.linspace(0, 1, GUM), [0.0, 0.45, 0.75, 1.0], [(158, 118, 118), (118, 84, 88), (74, 54, 60), (48, 40, 45)])[:, None]
    alpha[py:py + GUM, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = (paint_young_eye if young else paint_eye)(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in (YOUNG_FIN_PAINTERS if young else FIN_PAINTERS).items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        p, q = attrs[..., 0], attrs[..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), p, q, parts[name])
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(p, q, parts[name]))[mask]
    paint_teeth(colour, alpha)
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. A barracuda is stiff: only the tail stalk and the tail fin beat.

def animations():
    clips = {}

    # Hanging motionless in the water: slow sculling, and once in a while the mouth opens a little and shuts again.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("rear", 0.3, 0), ("tail", 1.1, 50)])
    idle.rotate("caudal_fin", lambda phase: (0, 2.8 * animkit.sine(phase, 1, 110), 0))
    # The first dorsal fin is folded most of the time; here it rises half way once.
    idle.rotate("dorsal_fin_1", lambda phase: (-26 + 9 * animkit.sine(phase, 1, 60), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.0 * animkit.sine(phase, 2, 70)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.0 * animkit.sine(phase, 2, 200)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * animkit.sine(phase, 2, l + 80), s * (-4 + 10 * animkit.sine(phase, 2, l)), s * 7 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))

    def breath(phase):
        """Rises and falls once in the middle of the clip."""
        return np.sin(np.pi * np.clip((phase - 0.30) / 0.45, 0, 1)) ** 2
    idle.rotate("jaw", lambda phase: (8.0 * breath(phase), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: one and a half small beats a second.
    swim = animkit.Clip(0.6667, 16)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 1.8, 50), ("tail", 7.5, 105), ("caudal_fin", 10.5, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (11 + 1.5 * animkit.sine(phase, 1, 90 * s)), s * 3))
        swim.hold(f"pelvic_{side}", "rotation", (9, sign * 4, 0))
    swim.hold("dorsal_fin_1", "rotation", (-38, 0, 0))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 0, 2 * animkit.sine(phase, 1, 160)))
    swim.rotate("anal_fin", lambda phase: (0, 0, -2 * animkit.sine(phase, 1, 160)))
    clips["swim"] = swim

    # The strike: six beats a second, everything that brakes is folded away.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -1.8, 0), ("rear", 5.0, 50), ("tail", 14.0, 105), ("caudal_fin", 17.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (6, sign * 13, sign * 34))
        dart.hold(f"pelvic_{side}", "rotation", (22, sign * 14, 0))
    dart.hold("dorsal_fin_1", "rotation", (-52, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail slap, then a pause with a twitch.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.36 + 0.28 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (4 + 14 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("dorsal_fin_1", "rotation", (-30, 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (24, 0, 0))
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
        hue = np.array([(index * 67) % 200 + 55, (index * 131) % 200 + 55, (index * 197) % 200 + 55])
        colour[mask] = hue * grid[mask][:, None]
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 1, 0.08)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
        paintkit.save(ASSETS / f"textures/entity/{NAME}_young.png", *paint(fish, fin_parts, young=True))
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
