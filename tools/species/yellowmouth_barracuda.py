"""Yellowmouth barracuda (Sphyraena viridensis): model, texture and animations.

    python tools/species/yellowmouth_barracuda.py            writes the three asset files
    python tools/species/yellowmouth_barracuda.py --layout   writes a texture that shows the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the tip of the
lower jaw to the tips of the tail. Lengths below are `d`, units behind that tip; heights are `y` above
the entity's origin, with the belly at 0.2. Proportions are measured from photographs of living fish
taken from the side: head 26 % of the total length, eye 3 %, greatest depth 11.5 %, tail stalk 6 %,
first dorsal fin from 42 %, second dorsal and anal fin from 67 % to 74 %.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "yellowmouth_barracuda"
WIDTH, HEIGHT = 512, 256
DENSITY = 58        # texels per unit: a texel is about 1 mm of fish
EYE_DENSITY = 100
LENGTH = 9.6
AXIS = 0.80         # height of the tip of the jaw and of the middle of the tail


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.00, 1.162, 0.262, 0.318),
    (2.50, 1.222, 0.236, 0.348),
    (3.00, 1.262, 0.214, 0.364),
    (3.80, 1.300, 0.200, 0.376),
    (4.40, 1.306, 0.200, 0.378),
    (5.00, 1.302, 0.204, 0.372),
    (5.80, 1.284, 0.226, 0.348),
    (6.50, 1.246, 0.264, 0.306),
    (7.15, 1.184, 0.352, 0.248),
    (7.75, 1.114, 0.466, 0.186),
    (8.35, 1.090, 0.516, 0.120),
    (8.70, 1.090, 0.516, 0.120),
])
JOINTS = (5.00, 7.15, 8.35)   # body | rear | tail | caudal fin
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. An almost round torpedo.
BODY_SHAPE = [(0.37, 0.034), (0.69, 0.135), (0.91, 0.285), (1.00, 0.470), (0.94, 0.680), (0.73, 0.855), (0.40, 0.965)]
NECK_SHAPE = [(0.36, 0.032), (0.68, 0.125), (0.905, 0.262), (1.00, 0.415), (0.965, 0.640), (0.75, 0.845), (0.41, 0.963)]  # just behind the gill cover
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate
MOUTH = 3       # ring at the corner of the mouth

# The head, ring by ring: d, half width x and height y of every point. The rings before MOUTH are the
# upper jaw, a narrow wedge that ends behind the tip of the lower one. Between the points 3 and 4 lies
# the flat that carries the eye.
HEAD = [
    [(0.150, 0.000, 0.852), (0.152, 0.025, 0.851), (0.158, 0.044, 0.847), (0.168, 0.056, 0.840), (0.175, 0.062, 0.830), (0.175, 0.060, 0.815),
     (0.165, 0.040, 0.813), (0.155, 0.020, 0.813), (0.150, 0.000, 0.813)],
    [(0.420, 0.000, 0.902), (0.420, 0.040, 0.900), (0.420, 0.068, 0.891), (0.420, 0.085, 0.874), (0.420, 0.097, 0.848), (0.420, 0.101, 0.812),
     (0.420, 0.066, 0.811), (0.420, 0.033, 0.811), (0.420, 0.000, 0.811)],
    [(0.720, 0.000, 0.950), (0.720, 0.052, 0.947), (0.720, 0.090, 0.933), (0.720, 0.110, 0.904), (0.720, 0.132, 0.840), (0.720, 0.139, 0.738),
     (0.720, 0.092, 0.737), (0.720, 0.046, 0.737), (0.720, 0.000, 0.737)],
    # corner of the mouth: the last points are the lower jaw
    [(1.000, 0.000, 0.996), (1.000, 0.064, 0.992), (1.000, 0.110, 0.974), (1.000, 0.135, 0.934), (1.000, 0.168, 0.810), (1.000, 0.182, 0.630),
     (1.000, 0.168, 0.540), (1.000, 0.112, 0.470), (1.000, 0.000, 0.447)],
    # front and rear edge of the eye
    [(1.190, 0.000, 1.030), (1.190, 0.076, 1.026), (1.190, 0.130, 1.008), (1.190, 0.156, 0.978), (1.190, 0.208, 0.712), (1.190, 0.212, 0.590),
     (1.190, 0.190, 0.490), (1.190, 0.122, 0.414), (1.190, 0.000, 0.392)],
    [(1.560, 0.000, 1.092), (1.560, 0.088, 1.088), (1.560, 0.154, 1.068), (1.560, 0.190, 1.034), (1.560, 0.260, 0.712), (1.560, 0.262, 0.580),
     (1.560, 0.226, 0.446), (1.560, 0.142, 0.346), (1.560, 0.000, 0.318)],
    # edge of the preopercle
    [(1.930, 0.000, 1.152), (1.940, 0.102, 1.144), (1.960, 0.190, 1.110), (1.990, 0.256, 1.034), (2.020, 0.316, 0.815), (2.010, 0.318, 0.620),
     (1.950, 0.272, 0.430), (1.840, 0.162, 0.302), (1.780, 0.000, 0.276)],
    # the gill cover: a dip behind the preopercle, then its rounded plate with a blunt point
    [(2.030, 0.000, 1.166), (2.040, 0.104, 1.157), (2.060, 0.194, 1.122), (2.090, 0.258, 1.044), (2.120, 0.312, 0.822), (2.110, 0.316, 0.620),
     (2.050, 0.272, 0.426), (1.930, 0.164, 0.293), (1.860, 0.000, 0.266)],
    [(2.290, 0.000, 1.200), (2.310, 0.114, 1.190), (2.370, 0.220, 1.148), (2.450, 0.306, 1.060), (2.500, 0.366, 0.880), (2.420, 0.374, 0.655),
     (2.290, 0.322, 0.430), (2.090, 0.186, 0.280), (1.970, 0.000, 0.250)],
]
STEP = (0.0, 0.004, 0.016, 0.030, 0.036, 0.038, 0.028, 0.009, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the cleft of the mouth, and its painted end behind the corner."""
    return np.interp(d, [0.17, 0.42, 0.72, 1.00, 1.15], [0.815, 0.812, 0.738, 0.630, 0.560])


def section(ds, shape=None):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *(shape or BODY_SHAPE), (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.004)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.92
    end[:, 2] += (0.04, 0.08, 0.13, 0.19, 0.22, 0.19, 0.13, 0.08, 0.04)
    return [
        *head,
        shoulder,
        section([2.72, 2.72, 2.74, 2.78, 2.80, 2.76, 2.68, 2.56, 2.50], NECK_SHAPE),
        section(3.75),
        section(JOINTS[0]),
        section(5.85),
        section(6.55),
        section(JOINTS[1]),
        section(7.75),
        section(JOINTS[2]),
        end,
    ]


PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 6, 8, 12, 15, 17
EYE = dict(d=1.375, y=0.862, radius=0.146)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (2, 94), "dorsal_1": (96, 104), "dorsal_2": (150, 104), "anal": (214, 104), "pectoral": (282, 104),
          "pelvic": (340, 104), "jaw": (392, 104), "eye": (282, 160), "teeth": (330, 160), "mouth": (400, 160), "gills": (410, 160)}
PATCH = 6  # side of the plain patch for the gill slit, and width of the one for the inside of the mouth
GUM = 16   # height of the latter
TEETH = 7  # texels a row of teeth is high


def along_contour(contour, count, start=0.0):
    """Points at even distances along a contour: the tips of the rays of a fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(start * arc[-1], arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # First dorsal: five spines, the first two the longest.
    bases = np.linspace(4.06, 4.60, 5)
    first = [((b, float(top(b))), t) for b, t in zip(bases, [(4.52, 1.815), (4.655, 1.760), (4.735, 1.640), (4.785, 1.510), (4.800, 1.385)])]
    # Second dorsal and anal: a high front, a hollow rear edge, a drawn-out last ray.
    bases = np.linspace(6.48, 7.10, 11)
    second = [((b, float(top(b))), t) for b, t in zip(bases, [(6.86, 1.560), (7.20, 1.835), *along_contour([(7.185, 1.690), (7.170, 1.500), (7.215, 1.370), (7.290, 1.285), (7.400, 1.225)], 9)])]
    bases = np.linspace(6.42, 7.04, 11)
    anal = [((b, float(bot(b))), t) for b, t in zip(bases, [(6.76, -0.030), (7.12, -0.305), *along_contour([(7.110, -0.170), (7.100, 0.030), (7.150, 0.160), (7.225, 0.250), (7.335, 0.315)], 9)])]

    # Tail fin: deeply forked, with pointed lobes. The first rays end along the front edge and round it.
    front = [(8.58, 0.500), (8.90, 0.800), (9.25, 1.035)]
    rear = along_contour([(9.60, 1.220), (9.47, 0.900), (9.33, 0.600), (9.19, 0.330), (9.09, 0.150), (9.03, 0.050), (9.02, 0.0)], 12)
    upper = [*front, *map(tuple, rear)]
    lower = [(8.30 + (d - 8.30) * 0.985, -h * 0.97) for d, h in upper[:-1]]
    tips = [*upper, *lower[::-1]]
    spread = np.linspace(1, -1, len(tips))
    caudal = [((8.37, AXIS + 0.262 * s), (d, AXIS + h)) for s, (d, h) in zip(spread, tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(0.70, 0.120), (0.78, 0.075), (0.78, 0.010), (0.70, -0.070), (0.56, -0.140), (0.38, -0.175)], 11)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.070, -0.070, 11), pectoral_tips)]
    pelvic_tips = along_contour([(0.60, 0.150), (0.64, 0.090), (0.58, -0.020), (0.48, -0.120), (0.34, -0.170)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.060, -0.060, 7), pelvic_tips)]
    return {
        "dorsal_1": Fin(first, [0, 1, 2, 4], embed=0.09),
        "dorsal_2": Fin(second, [0, 1, 4, 7, 10], embed=0.09),
        "anal": Fin(anal, [0, 1, 4, 7, 10], embed=0.09),
        "caudal": Fin(caudal, [0, 1, 3, 8, 14, 20, 25, 27, 28], embed=0.12),
        "pectoral": Fin(pectoral, [0, 4, 10], embed=0.07),
        "pelvic": Fin(pelvic, [0, 3, 6], embed=0.06),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.335, 0.735, z(2.56)])
PECTORAL_ALONG = unit([0.38, -0.13, 0.91])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.45, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.135, 0.235, z(3.92)])
PELVIC_ALONG = unit([0.30, -0.42, 0.85])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.40, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin. Its pointed tip
# stands out in front of the upper jaw.
JAW = [(0.000, 0.020, 0.818, 0.786), (0.165, 0.062, 0.822, 0.715), (0.420, 0.096, 0.809, 0.622), (0.720, 0.140, 0.735, 0.528), (1.040, 0.187, 0.618, 0.434)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.75, 0))
    body = model.bone("body", "root", (0, 0.75, z(3.6)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, 0.62, z(1.03)))
    model.bone("dorsal_fin_1", "body", (0, top(4.06), z(4.06)))
    model.bone("dorsal_fin_2", "rear", (0, top(6.48), z(6.48)))
    model.bone("anal_fin", "rear", (0, bot(6.42), z(6.42)))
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
        for corners in ((0, 1, 7, 8), (1, 2, 3, 7), (3, 4, 5, 7)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 + 0.40 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.85, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw: a trough of its own, so that the mouth can open. Its floor rises to a tongue, which
    # closes the view through the slightly open mouth.
    def jaw_ring(d, w, lip, chin):
        depth = lip - chin
        return [(0, lip + 0.012, z(d)), (w, lip, z(d)), (w, chin + 0.50 * depth, z(d)), (0.62 * w, chin + 0.13 * depth, z(d)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0 and i == 0:           # the fleshy tip, in front of the upper jaw
            jaw.add(points, [chin.flat[0][3] + chin_corner + (n, 0) for n in (1, 2, 2, 1)], outward=(0, 1, 0), island="jaw", mirrored=True)
        elif k == 0:
            jaw.add(points, gum(0, 1), outward=(0, 1, 0), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        jaw.add([chin.rings[0][j] * (side, 1, 1) for j in range(5)][:4], [chin.flat[0][max(j, 1)] + chin_corner + (2, 0) for j in range(4)],
                outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in range(4)], mirrored=True)

    # Fangs: a sheet along each jaw, cut out by the texture. With the mouth shut each row is hidden in the other jaw.
    tx, ty = LAYOUT["teeth"]
    high = TEETH / DENSITY
    lips = [(0.84 * float(np.interp(d, [0.175, 0.42, 0.72, 1.0], [ring[LIP][0] for ring in loft.rings[:MOUTH + 1]])), float(mouth(d)) + 0.01, z(d)) for d in (0.27, 0.52, 0.80)]
    lower = [(float(np.interp(d, *np.array(JAW).T[[0, 1]])) * 0.78, float(np.interp(d, *np.array(JAW).T[[0, 2]])) - 0.012, z(d)) for d in (0.36, 0.60, 0.88)]
    for mesh, line_, sign in ((body, lips, -1), (jaw, lower, 1)):
        for (a, b) in zip(line_, line_[1:]):
            for side in (1, -1):
                points = [(a[0] * side, a[1], a[2]), (b[0] * side, b[1], b[2]), (b[0] * side, b[1] + sign * high, b[2]), (a[0] * side, a[1] + sign * high, a[2])]
                us = [tx + (p[2] - line_[0][2]) * DENSITY for p in points]
                mesh.add(points, [(us[0], ty), (us[1], ty), (us[2], ty + TEETH), (us[3], ty + TEETH)], outward=(side, 0, 0), island="teeth", mirrored=True)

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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.012) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.026) for a in angles]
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
                  tolerance=0.0078)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.07, 0.15, 0.24, 0.34, 0.46, 0.60, 0.74, 0.88, 1.00],
                 [(84, 96, 98), (98, 111, 112), (128, 142, 144), (194, 208, 216), (226, 239, 248), (222, 237, 249), (228, 241, 251), (236, 247, 255), (244, 251, 255), (250, 254, 255)])
DARK = (46, 54, 62)
BAR = (62, 73, 84)
SCALE = (3.0, 3.0)  # texels: about 130 scales along the lateral line

# The lateral line: straight, from the upper corner of the gill cover down to the middle of the tail.
LATERAL = ([2.40, 3.00, 3.60, 5.00, 6.40, 7.40, 8.60], [1.075, 1.056, 1.030, 0.962, 0.886, 0.836, 0.802])

# The bars: place on the lateral line, strength. Their distance is widest in the middle of the fish.
BARS = 21


def bar_places():
    gaps = np.interp(np.arange(BARS - 1), [0, 6, 12, BARS - 2], [0.235, 0.300, 0.285, 0.225])
    places = 2.74 + np.concatenate([[0.0], np.cumsum(gaps)])
    return [p + 0.045 * (float(paintkit.cell_random(i, 0, 91)) - 0.5) for i, p in enumerate(places)]


def bars(d, y):
    """Strength 0..1 of the dark bars. They lean back towards the top, are broadest on the lateral line
    and end a little below it; behind the second dorsal fin already on it."""
    line_y = np.interp(d, *LATERAL)
    result = np.zeros(np.shape(d))
    for i, place in enumerate(bar_places()):
        a, b, c = (float(paintkit.cell_random(i, s, 92)) for s in range(3))
        up = (y - line_y) / np.interp(place, [2.7, 4.5, 8.0], [0.20, 0.30, 0.24])   # 0 on the lateral line, 1 near the back
        foot = np.interp(place, [2.7, 3.4, 4.8, 6.4, 8.1], [0.10, 0.36, 0.42, 0.20, 0.12]) * (0.85 + 0.3 * b)
        lean = np.interp(place, [2.7, 3.6, 8.1], [0.06, 0.150, 0.125])
        middle = place + lean * (0.55 * up + 0.45 * np.abs(up) * up) + 0.010 * np.sin(3 * up + 6 * c)
        half = np.interp(up, [-0.4, 0.0, 0.5, 1.2], [0.052, 0.084, 0.068, 0.040]) * np.interp(place, [2.7, 3.6, 6.0, 8.1], [0.72, 1.0, 1.0, 0.80]) * (0.90 + 0.2 * a)
        strength = np.interp(place, [2.7, 3.3, 6.8, 8.1], [0.50, 1.0, 1.0, 0.62])
        shape = step(half + 0.020, half - 0.020, np.abs(d - middle)) * step(-foot - 0.10, -foot + 0.10, up) * step(1.35, 0.65, up)
        result = np.maximum(result, strength * shape)
    return result


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    wave = 0.030 * (noise(d * 2.4, t * 3, 1) - 0.5) + 0.016 * (noise(d * 8, t * 6, 2) - 0.5)
    colour = ramp(np.clip(t + wave * step(0.02, 0.12, t), 0, 1), *BACK_TO_BELLY)
    # an olive cast on the back
    colour = mix(colour, (112, 116, 84), 0.30 * step(0.20, 0.04, t))

    # Form, painted softly and the same on both sides. The game leaves whatever looks down in the dark, so
    # shade gathers in a band low on the flank instead of on the belly; a sheen runs along the middle.
    colour *= np.interp(t, [0.0, 0.10, 0.25, 0.40, 0.52, 0.66, 0.78, 0.90, 1.0], [0.88, 0.97, 1.02, 1.03, 1.02, 0.965, 0.96, 1.0, 1.0])[..., None]
    # The step from the lit facet of the upper flank to the next would run along the whole fish as a line.
    colour *= np.interp(k, [1.98, 2.02, 2.98, 3.02, 4.0], [1.0, 1.03, 0.90, 1.05, 1.0])[..., None]

    # Bars, their edges broken by the scales they lie on.
    jag = 0.022 * (paintkit.cell_random(xs // 2, ys // 2, 7) - 0.5)
    dark = bars(d + jag, y + jag)
    colour = mix(colour, BAR, 0.90 * dark)
    bright = step(0.12, 0.20, t) * step(0.52, 0.36, t) * (1 - step(0.0, 0.25, dark))
    colour = mix(colour, (250, 254, 255), 0.45 * bright)

    # Scales: rows that run down and forward, hardly darker between them. A cool and a rosy gleam here and there.
    scaled = step(0.95, 0.80, t)
    rows = ((xs + ys) / SCALE[0]) % 1.0
    chance = paintkit.cell_random((xs + ys) // 3, (xs - ys) // 3, 5)
    colour *= (1 + scaled * (0.018 - 0.050 * (rows > 0.62) + 0.045 * (chance - 0.5)))[..., None]
    gleam = noise(d * 2.0, t * 5, 11)
    colour = mix(colour, (236, 214, 222), 0.22 * step(0.60, 0.85, gleam) * step(0.3, 0.45, t) * step(0.9, 0.7, t))
    colour = mix(colour, (196, 222, 226), 0.22 * step(0.40, 0.15, gleam) * step(0.3, 0.45, t) * step(0.9, 0.7, t))

    # The lateral line: a thin dark thread with a light one above it.
    off = y - np.interp(d, *LATERAL)
    visible = step(2.4, 2.6, d) * step(8.6, 8.3, d) * (k < 5)
    colour = mix(colour, (120, 134, 146), 0.62 * visible * (np.abs(off) < 0.0105))

    # Where fins stand on the body.
    colour *= (1 - 0.22 * (t < 0.03) * (((d > 4.04) & (d < 4.64)) | ((d > 6.46) & (d < 7.14))))[..., None]
    colour = mix(colour, (206, 204, 184), 0.40 * step(0.06, 0.01, 1 - t) * step(6.3, 6.45, d) * step(7.2, 7.0, d))
    colour = mix(colour, (150, 160, 162), 0.50 * step(1.0, 0.4, np.hypot((d - 2.60) / 0.13, (y - 0.74) / 0.10)))
    # The scales end on the tail in a dusky, rounded edge.
    colour = mix(colour, (152, 151, 106), step(8.02, 8.40, d + 0.10 * (noise(d * 9, t * 14, 8) - 0.5)))
    # shadow under the edge of the gill cover
    behind = ring - (GILL_RING + 1)
    colour *= (1 - 0.42 * step(0.24, 0.02, behind) * step(0.8, 1.8, k) * step(7.6, 6.4, k))[..., None]

    head = paint_head(x, y, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def line(d, y, points, half, soft=0.012):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


# edge of the preopercle, from the upper cheek round to the throat
PREOPERCLE_EDGE = [(1.985, 1.06), (2.020, 0.815), (2.010, 0.62), (1.95, 0.43), (1.84, 0.31)]
SIDE = ([0.00, 0.12, 0.26, 0.42, 0.62, 0.82, 1.00],
        [(92, 102, 98), (108, 118, 114), (164, 176, 180), (218, 227, 232), (232, 239, 243), (246, 249, 250), (255, 255, 252)])


def paint_head(x, y, d, k, ring, t, xs, ys):
    """Steel-olive crown, smooth silver cheek without scales, three dark marks: behind the eye, on the edge of
    the preopercle and on the upper gill cover."""
    head = ramp(t, *SIDE)
    # The upper jaw has no throat below it, so its own girth would paint its side white: colour it by height.
    snout = ramp((y - mouth(d)) / 0.30, [0.0, 0.22, 0.45, 0.72, 1.0], [(226, 233, 235), (216, 224, 225), (186, 195, 192), (138, 147, 138), (112, 121, 112)])
    low = ramp((y - mouth(d)) / 0.10, [0.0, 0.4, 1.0], [(206, 214, 214), (164, 172, 168), (104, 114, 108)])
    snout = mix(low, snout, step(0.30, 0.75, d))
    head = np.where((ring < MOUTH)[..., None], snout, mix(head, snout, step(4.2, 3.0, ring) * (y > mouth(d) - 0.02)))
    fleck = noise(d * 13, y * 15, 12)
    head *= (1 + 0.07 * (fleck - 0.5) + 0.025 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    head = mix(head, (138, 144, 120), 0.35 * step(0.035, 0.010, x) * step(1.3, 0.9, d) * (k < 1.1))

    # Relief: the smooth cheek plate gleams; behind the edge of the preopercle lies a crease.
    edge, _ = paintkit.polyline_distance(d, y, PREOPERCLE_EDGE)
    cover = d > np.interp(y, [0.31, 0.43, 0.62, 0.815, 1.06], [1.84, 1.95, 2.01, 2.02, 1.985])
    flank = step(0.20, 0.30, t)
    head = mix(head, (255, 255, 255), 0.55 * step(1.0, 0.2, np.hypot((d - 1.76) / 0.20, (y - 0.70) / 0.17)))
    head = mix(head, (255, 255, 255), 0.45 * step(1.0, 0.2, np.hypot((d - 2.24) / 0.14, (y - 0.70) / 0.20)))
    head = mix(head, (176, 190, 200), 0.40 * step(1.0, 0.4, np.hypot((d - 1.66) / 0.34, (y - 0.47) / 0.055)))
    # the bones round the eye throw a faint line down to the jaw
    head = mix(head, (142, 156, 166), 0.50 * line(d, y, [(1.10, 0.80), (1.17, 0.70), (1.32, 0.655), (1.52, 0.67)], 0.006))
    head = mix(head, (240, 246, 248), 0.55 * flank * ~cover * step(0.050, 0.026, edge))
    head *= (1 - 0.34 * flank * cover * step(0.045, 0.010, edge))[..., None]

    # The dark marks.
    head = mix(head, DARK, 0.62 * line(d, y, [(1.605, 1.03), (1.625, 0.93), (1.60, 0.84)], 0.022, 0.030))
    head = mix(head, DARK, 0.78 * line(d, y, [(1.975, 1.07), (2.005, 0.94), (2.02, 0.80), (2.02, 0.70)], np.interp(y, [0.66, 0.85, 1.05], [0.010, 0.036, 0.030]), 0.024))
    head = mix(head, DARK, 0.42 * line(d, y, [(2.02, 0.72), (1.99, 0.56), (1.94, 0.44)], 0.010, 0.016))
    head = mix(head, DARK, 0.80 * step(GILL_RING - 0.36, GILL_RING - 0.10, ring) * step(0.80, 0.90, y) * step(1.16, 1.08, y))
    head = mix(head, (86, 98, 108), 0.70 * step(GILL_RING - 0.13, GILL_RING - 0.06, ring) * step(2.0, 2.6, k) * step(7.4, 6.6, k))
    # folds of the gill membrane under the throat
    fold = np.minimum.reduce([np.abs(ring - at) for at in (PREOPERCLE + 1.35, PREOPERCLE + 1.65)])
    head *= (1 - 0.10 * step(0.07, 0.03, fold) * step(5.4, 6.0, k) * step(7.9, 7.3, k))[..., None]

    # Upper jaw: a groove above the long maxilla, which widens to a blade in front of the eye. The cleft below it.
    cleft = mouth(d)
    plate_top = np.interp(d, [0.30, 0.55, 0.85, 1.05], [0.850, 0.862, 0.832, 0.740])
    head = mix(head, (66, 74, 72), 0.62 * step(0.30, 0.38, d) * step(1.08, 1.00, d) * step(0.019, 0.008, np.abs(y - plate_top)) * (y > cleft))
    head = mix(head, (92, 104, 108), 0.55 * line(d, y, [(1.05, 0.740), (1.09, 0.655), (1.04, 0.585)], 0.007))
    # behind the corner of the mouth the colours of the lower jaw run on
    below = step(1.45, 1.05, d) * step(0.0, -0.02, y - cleft) * (ring >= MOUTH)
    head = mix(head, jaw_ramp(1 + 3 * np.clip((cleft - y) / 0.185, 0, 1)), 0.85 * below)
    head = mix(head, (58, 56, 48), 0.82 * (d > 0.2) * (d < 1.05) * (y < cleft + 0.016) * (y > cleft - 0.012) * (k > 4))
    head = mix(head, (70, 78, 74), 0.55 * step(0.30, 0.15, d))  # the dark tip

    # The eye sits in a dark ring. Nostrils.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (58, 66, 70), 0.60 * step(1.30, 1.12, socket) * (k > 2.4))
    head = mix(head, (34, 38, 38), 0.85 * (np.hypot(d - 1.085, y - 0.925) < 0.017) * (k > 1.5))
    return head


def jaw_ramp(k):
    """Side of the lower jaw, from the lip (1) to the middle of the chin (4)."""
    return ramp(k, [1.0, 1.3, 2.0, 2.6, 3.2, 4.0], [(168, 178, 178), (206, 215, 218), (222, 230, 234), (240, 245, 247), (252, 253, 252), (255, 255, 252)])


def paint_jaw(attrs):
    """Silver with a yellowish lip and a dark, fleshy tip."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = jaw_ramp(k)
    colour = mix(colour, (134, 146, 152), 0.42 * step(0.30, 0.12, np.abs(k - 1.75)) * step(0.2, 0.4, d))  # the groove along the jaw
    colour = mix(colour, (204, 188, 118), 0.45 * step(1.45, 1.05, k))
    colour = mix(colour, (62, 68, 66), 0.88 * step(0.30, 0.06, d + 0.04 * (k - 2)))
    colour *= (1 + 0.05 * (noise(d * 14, k * 5, 7) - 0.5))[..., None]
    return mix(colour, (86, 78, 58), 0.45 * (k < 1.10))


def paint_eye(attrs):
    """Silver iris with a yellow tinge, a large pupil, a dark rim and one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(252, 253, 246), (244, 245, 228), (208, 208, 186)])
    colour = mix(colour, (170, 168, 134), 0.40 * step(0.74, 0.86, radius))
    colour = np.where((radius < 0.66)[..., None], (255, 250, 206), colour)
    colour = np.where((radius < 0.58)[..., None], (12, 14, 18), colour)
    colour = np.where((radius > 0.92)[..., None], (52, 58, 58), colour)
    colour = np.where((np.maximum(np.abs(a + 0.19), np.abs(b - 0.22)) < 0.09)[..., None], (246, 250, 250), colour)
    return colour, radius <= 1.0


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.0085):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & (m.gap > 0.055) & m.inside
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


def paint_spiny(m, p, q, fin):
    """First dorsal: five spines, dusky yellowish membrane cut in between their tips."""
    colour = ramp(m.along, [0.0, 0.3, 1.0], [(132, 136, 104), (182, 184, 130), (202, 202, 148)])
    colour = mix(colour, (78, 82, 66), 0.80 * (m.ray < 0.011))
    colour = mix(colour, (70, 74, 62), 0.45 * step(0.80, 0.98, m.along))
    return colour, m.inside & (m.along <= 1 - 0.12 * np.sin(np.pi * m.across))


def paint_soft(m, p, q, fin, light):
    """Second dorsal and anal: yellowish, dusky towards the tip and along the front edge."""
    body = [(128, 132, 98), (186, 184, 118), (212, 206, 132), (204, 198, 134)]
    colour = ramp(m.along, [0.0, 0.25, 0.7, 1.0], body)
    colour = mix(colour, (236, 236, 220), light)
    colour = rays_of(m, colour, mix(np.array((112, 112, 74.0)), (160, 162, 144), light), 0.45)
    reach = np.hypot(p - fin.rays[1, 1, 0], q - fin.rays[1, 1, 1])
    colour = mix(colour, (72, 74, 60), (0.60 - 0.45 * light) * step(0.34, 0.05, reach))
    colour = mix(colour, (76, 78, 62), (0.60 - 0.3 * light) * (paintkit.polyline_distance(p, q, [fin.rays[0, 0], fin.rays[0, 1], fin.rays[1, 1]])[0] < 0.020))
    return colour, m.inside & (m.along <= 1)


def paint_caudal(m, p, q, fin):
    """Dusky yellow-green with a thin black edge in front and behind."""
    colour = ramp(m.along, [0.0, 0.15, 0.45, 0.80, 1.0], [(150, 149, 104), (164, 162, 110), (206, 203, 142), (220, 214, 136), (196, 190, 114)])
    colour *= (1 + 0.08 * (noise(m.position * 30, m.along * 6, 31) - 0.5))[..., None]
    colour = rays_of(m, colour, (108, 108, 66), 0.45, branch=0.45)
    high = np.abs(q - AXIS)
    front = paintkit.polyline_distance(p, q, [fin.rays[0, 0], *fin.rays[:4, 1]])[0], paintkit.polyline_distance(p, q, [fin.rays[-1, 0], *fin.rays[:-5:-1, 1]])[0]
    rear = paintkit.polyline_distance(p, q, fin.rays[3:-3, 1])[0]
    edge = np.minimum(np.minimum(*front), rear)
    colour = mix(colour, (84, 84, 58), 0.45 * step(0.13, 0.03, edge))
    colour = mix(colour, (34, 36, 34), 0.90 * (edge < 0.030))
    colour = mix(colour, (72, 74, 56), 0.45 * step(0.75, 1.15, high))
    return colour, m.inside & (m.along <= 1)


def paint_paired(m, p, q, fin, dusk):
    """Pectoral fins dusky yellowish, pelvic fins pale."""
    colour = ramp(m.along, [0.0, 0.2, 0.7, 1.0], [(200, 202, 184), (206, 202, 164), (216, 212, 172), (226, 222, 190)])
    colour = mix(colour, (252, 252, 244), 0.72 * (1 - dusk))
    colour = rays_of(m, colour, (126, 126, 98), 0.25 + 0.25 * dusk)
    colour = mix(colour, (96, 98, 78), (0.20 + 0.45 * dusk) * step(0.10, 0.02, m.position))
    return colour, m.inside & (m.along <= 1 - 0.03 * np.sin(np.pi * m.across))


FIN_PAINTERS = {"dorsal_1": paint_spiny, "dorsal_2": lambda *a: paint_soft(*a, 0.0), "anal": lambda *a: paint_soft(*a, 0.55), "caudal": paint_caudal,
                "pectoral": lambda *a: paint_paired(*a, 1.0), "pelvic": lambda *a: paint_paired(*a, 0.0)}


def paint_teeth(colour, alpha):
    """A row of pointed teeth on a gum, long fangs among short ones. The gum lies at the top."""
    x0, y0 = LAYOUT["teeth"]
    for at, long_ in ((2, 2), (6, 5), (11, 3), (15, 5), (20, 3), (24, 4), (28, 2), (31, 2)):
        for row in range(long_ + 1):
            for column in range(max(1, int(np.ceil(3 * (1 - row / (long_ + 1)))) if long_ > 2 else 2 - row)):
                colour[y0 + row, x0 + at + column], alpha[y0 + row, x0 + at + column] = (250, 248, 234), True


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    mask, attrs = paintkit.bake(faces, "jaw", WIDTH, HEIGHT)
    colour[mask] = paint_jaw(attrs)[mask]
    alpha |= mask
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (70, 60, 58), True
    # the inside of the mouth: yellow along the lips, which gives the fish its name, and flesh-coloured within
    px, py = LAYOUT["mouth"]
    colour[py:py + GUM, px:px + PATCH] = ramp(np.linspace(0, 1, GUM), [0.0, 0.45, 0.75, 1.0], [(178, 116, 104), (204, 142, 114), (222, 178, 100), (224, 190, 98)])[:, None]
    alpha[py:py + GUM, px:px + PATCH] = True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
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

    # Hanging in the current: slow sculling, hardly any movement of the body.
    idle = animkit.Clip(3.0, 36)
    animkit.yaw_wave(idle, [("rear", 0.4, 0), ("tail", 1.4, 50)])
    idle.rotate("caudal_fin", lambda phase: (0, 3.2 * animkit.sine(phase, 1, 110), 0))
    # The first dorsal fin is folded most of the time; here it rises half way once.
    idle.rotate("dorsal_fin_1", lambda phase: (-24 + 9 * animkit.sine(phase, 1, 60), 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 2.5 * animkit.sine(phase, 2, 70)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -2.5 * animkit.sine(phase, 2, 200)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (6 * animkit.sine(phase, 2, l + 80), s * (-4 + 11 * animkit.sine(phase, 2, l)), s * 8 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (1.5 + 1.5 * animkit.sine(phase, 1, 0), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.025 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: three small, quick beats in two seconds.
    swim = animkit.Clip(0.6667, 16)
    animkit.yaw_wave(swim, [("body", -0.5, 0), ("rear", 1.8, 50), ("tail", 8.0, 105), ("caudal_fin", 11.0, 165)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (11 + 1.5 * animkit.sine(phase, 1, 90 * s)), s * 3))
        swim.hold(f"pelvic_{side}", "rotation", (9, sign * 4, 0))
    swim.hold("dorsal_fin_1", "rotation", (-38, 0, 0))
    swim.rotate("dorsal_fin_2", lambda phase: (0, 0, 2 * animkit.sine(phase, 1, 160)))
    swim.rotate("anal_fin", lambda phase: (0, 0, -2 * animkit.sine(phase, 1, 160)))
    clips["swim"] = swim

    # The strike: six beats a second, everything that brakes is folded away.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -1.8, 0), ("rear", 5.0, 50), ("tail", 15.0, 105), ("caudal_fin", 18.0, 165)])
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
    flop.track("root", "position", lambda phase: (0, -0.36 + 0.06 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -16), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("dorsal_fin_1", "rotation", (-30, 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 10 * max(0.0, curl(phase))), 0))
    clips["flop"] = flop

    # Striking and holding prey, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (28, 0, 0))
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
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(2, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *paint(fish, fin_parts))
    else:
        paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *layout_picture(fish))
        for part, fin in fin_parts.items():
            print(part, fin.size(DENSITY))
        loft_low, loft_high = Loft(rings(), DENSITY, anchor=WIDEST).bounds()
        print("skin", loft_high - loft_low, "eye", EYE_SIZE)
        check_layout(fish)
