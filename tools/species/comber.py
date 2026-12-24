"""Comber (Serranus cabrilla): model, texture and animations.

    python tools/species/comber.py            writes the three asset files
    python tools/species/comber.py --layout   writes a texture that shows the layout instead

An adult of 22 cm total length at real size: 16 units to the block, so 3.52 units from the tip of the
lower jaw to the tips of the tail fin. Lengths below are `d`, units behind that tip; heights are `y`
above the entity's origin, with the belly at 0.2. Proportions are measured on photographs of living
fish taken from the side: head 30 % of the total length, greatest depth 22 %, tail stalk 8 %, dorsal
fin from 31 to 74 %, anal fin from 54 to 69 %. The species is a simultaneous hermaphrodite, so there is
only one appearance.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "comber"
WIDTH, HEIGHT = 256, 192
DENSITY = 78        # texels per unit: a texel is about 0.8 mm of fish
EYE_DENSITY = 98
LENGTH = 3.52


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (0.70, 0.918, 0.276, 0.188),
    (1.00, 0.976, 0.232, 0.207),
    (1.36, 0.974, 0.200, 0.214),
    (1.68, 0.938, 0.228, 0.202),
    (2.00, 0.873, 0.286, 0.174),
    (2.25, 0.796, 0.336, 0.140),
    (2.50, 0.714, 0.376, 0.100),
    (2.76, 0.674, 0.394, 0.066),
    (2.96, 0.674, 0.394, 0.044),
    (3.20, 0.674, 0.394, 0.044),
])
JOINTS = (2.00, 2.50, 2.96)         # body | rear | tail | caudal fin
AXIS = 0.534                        # height of the middle of the tail
# Cross-sections of the trunk: for the six points between the middle of the back and the middle of the
# belly, the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.42, 0.036), (0.75, 0.145), (0.95, 0.320), (1.00, 0.530), (0.83, 0.750), (0.49, 0.930)]
TAIL_SHAPE = [(0.44, 0.045), (0.78, 0.165), (0.96, 0.335), (1.00, 0.530), (0.86, 0.735), (0.54, 0.915)]
POINTS = 8      # of a half ring
WIDEST = 4      # index at which the texture is anchored
LIP = 5         # index of the lower edge of the upper lip on its rings; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is no cross-section but the
# profile of the snout on the plane of symmetry: from there the snout and its lip sweep round to the
# sides. On rings 0 to 2 the points 4 and 5 are the crease above the lip and the lip's lower edge. Between
# points 2 and 3 lies the flat that carries the eye.
HEAD = [
    [(0.115, 0.000, 0.722), (0.090, 0.000, 0.708), (0.068, 0.000, 0.690), (0.052, 0.000, 0.672), (0.050, 0.000, 0.658),
     (0.038, 0.000, 0.624), (0.038, 0.000, 0.624), (0.100, 0.000, 0.632)],
    [(0.165, 0.000, 0.748), (0.160, 0.034, 0.741), (0.145, 0.060, 0.716), (0.122, 0.075, 0.674), (0.108, 0.079, 0.645),
     (0.092, 0.085, 0.602), (0.092, 0.085, 0.602), (0.130, 0.000, 0.610)],
    [(0.290, 0.000, 0.806), (0.290, 0.044, 0.798), (0.280, 0.080, 0.758), (0.265, 0.122, 0.600), (0.255, 0.130, 0.578),
     (0.240, 0.135, 0.536), (0.240, 0.135, 0.536), (0.260, 0.000, 0.552)],
    # behind the corner of the mouth, under the eye; the last points are the throat
    [(0.530, 0.000, 0.874), (0.530, 0.060, 0.864), (0.525, 0.108, 0.812), (0.515, 0.162, 0.572), (0.475, 0.162, 0.522),
     (0.395, 0.147, 0.466), (0.365, 0.084, 0.396), (0.350, 0.000, 0.382)],
    # the edge of the preopercle
    [(0.780, 0.000, 0.938), (0.780, 0.078, 0.925), (0.775, 0.148, 0.858), (0.775, 0.193, 0.690), (0.800, 0.200, 0.545),
     (0.765, 0.179, 0.408), (0.680, 0.108, 0.306), (0.600, 0.000, 0.290)],
    # the rear edge of the gill cover, with its blunt point
    [(1.000, 0.000, 0.979), (1.000, 0.086, 0.964), (0.985, 0.166, 0.892), (1.020, 0.207, 0.700), (1.060, 0.213, 0.540),
     (0.985, 0.192, 0.398), (0.875, 0.115, 0.274), (0.770, 0.000, 0.264)],
]
STEP = (0.0, 0.0, 0.0, 0.020, 0.024, 0.022, 0.0, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.1 * np.array(STEP)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.96
    end[:, 2] += (0.05, 0.07, 0.11, 0.13, 0.14, 0.13, 0.10, 0.05)
    return [
        *head,
        shoulder,
        section([1.33, 1.33, 1.34, 1.38, 1.40, 1.36, 1.28, 1.22], BODY_SHAPE),
        section(1.68, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(2.25, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


THROAT, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 5, 9, 11, 12
EYE = dict(d=0.405, y=0.676, radius=0.090)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 2), "caudal": (178, 88), "pectoral": (2, 122), "dorsal_1": (2, 88), "dorsal_2": (96, 88), "anal": (100, 121),
          "pelvic": (100, 147), "jaw": (60, 118), "eye": (2, 2), "mouth": (2, 184), "gills": (12, 184)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


SPINES = 10


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # One long dorsal fin in two parts, which share the last spine: ten spines, the third to fifth the
    # longest, then the soft part, which slopes down to the tail stalk.
    bases = np.linspace(1.09, 1.98, SPINES)
    lengths = [0.130, 0.205, 0.255, 0.265, 0.260, 0.250, 0.240, 0.230, 0.222, 0.220]
    angles = np.radians(np.linspace(38, 46, SPINES))
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    soft = along_contour([(2.21, 1.018), (2.34, 1.006), (2.47, 0.962), (2.60, 0.890), (2.695, 0.806), (2.715, 0.750), (2.67, 0.712)], 14)
    dorsal_2 = [dorsal_1[-1], *(((b, float(top(b))), tuple(t)) for b, t in zip(np.linspace(2.03, 2.58, 14), soft))]
    # three spines, eight soft rays
    bases = np.concatenate([[1.92, 1.95, 1.985], np.linspace(2.02, 2.40, 8)])
    tips = np.concatenate([[(1.990, 0.185), (2.075, 0.155), (2.150, 0.145)], along_contour([(2.225, 0.138), (2.340, 0.140), (2.450, 0.172), (2.540, 0.228), (2.575, 0.285), (2.545, 0.335)], 8)])
    anal = [((b, float(bot(b))), tuple(t)) for b, t in zip(bases, tips)]

    # Tail fin: slightly forked, the corners pointed.
    half = along_contour([(LENGTH - 0.105, 0.0), (LENGTH - 0.092, 0.100), (LENGTH - 0.055, 0.225), (LENGTH - 0.015, 0.320), (LENGTH, 0.365), (LENGTH - 0.055, 0.372), (LENGTH - 0.165, 0.330), (LENGTH - 0.300, 0.258)], 9)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((3.00, AXIS + 0.135 * s), t) for s, t in zip(np.linspace(-1, 1, 17), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    # The pectoral is a broad fan, the pelvic comes to a point near its front.
    tips = along_contour([(0.390, 0.180), (0.480, 0.172), (0.535, 0.120), (0.555, 0.040), (0.540, -0.050), (0.490, -0.130), (0.410, -0.185), (0.310, -0.200), (0.220, -0.170)], 11)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.062, -0.062, 11), tips)]
    tips = [(0.420, 0.070), (0.450, 0.040), (0.415, -0.010), (0.350, -0.055), (0.275, -0.088), (0.200, -0.098)]
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.035, -0.035, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 6, 9]),
        "dorsal_2": Fin(dorsal_2, [0, 3, 6, 9, 11, 14]),
        "anal": Fin(anal[::-1], [0, 2, 5, 8, 10]),
        "caudal": Fin(caudal, [0, 3, 6, 8, 10, 13, 16], embed=0.08),
        "pectoral": Fin(pectoral, [0, 2, 5, 8, 10], embed=0.05),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.05),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.186, 0.390, z(1.065)])
PECTORAL_ALONG = unit([0.58, -0.32, 0.74])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.25, 1, 0.10]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.080, 0.252, z(0.99)])
PELVIC_ALONG = unit([0.30, -0.42, 0.85])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.45, 0.88, 0]), PELVIC_ALONG))

# The lower jaw: a trough. Ring 0 is again the profile on the plane of symmetry. Points: middle of the
# floor, upper edge of the lip, its roll, side of the chin, middle of the chin.
JAW = [
    [(0.090, 0.000, 0.590), (0.012, 0.000, 0.628), (0.000, 0.000, 0.600), (0.024, 0.000, 0.560), (0.070, 0.000, 0.530)],
    [(0.130, 0.000, 0.564), (0.072, 0.077, 0.606), (0.062, 0.079, 0.566), (0.095, 0.060, 0.520), (0.130, 0.000, 0.494)],
    [(0.250, 0.000, 0.498), (0.235, 0.126, 0.541), (0.235, 0.131, 0.500), (0.240, 0.080, 0.446), (0.250, 0.000, 0.430)],
    [(0.430, 0.000, 0.452), (0.402, 0.138, 0.480), (0.400, 0.141, 0.440), (0.405, 0.086, 0.372), (0.405, 0.000, 0.350)],
]
JAW_PIVOT = np.array([0.0, 0.474, z(0.400)])


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, 0.58, z(1.3)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.09), z(1.09)))
    model.bone("dorsal_fin_2", "rear", (0, top(2.00), z(2.00)))
    model.bone("anal_fin", "rear", (0, bot(1.92), z(1.92)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.1 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < THROAT and k >= LIP:     # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:            # the edge of the gill cover
            if 1 < k < POINTS - 2:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(POINTS - 2)):
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=1)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            height = float(np.mean([(ring[1][2] + ring[4][2]) / 2 for ring in JAW[i:i + 2]]))
            inside = (0, height, float(np.mean([p[2] for p in points])) + (0.08 if i == 0 else 0))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 2), (3, 2), (3, 3), (2, 3))])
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.010) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.66, a, 0.030) for a in angles]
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
                  mouth=THROAT, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",))
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.
# On the flank the pattern follows the height `y`, as a photograph taken from the side shows it.

BACK = (140, 108, 82)
GROUND = (222, 198, 160)       # between the bars above the stripe
BAR = (166, 102, 72)           # the bars above
BLOTCH = (110, 60, 43)         # their dark lower ends, just above the stripe
STRIPE = (252, 246, 228)
LOW_BAR = (158, 82, 50)        # the squares below the stripe
ORANGE = (220, 122, 48)
BELLY = (250, 247, 244)
PALE_BLUE = (196, 224, 230)
CROWN = (136, 94, 70)
SCALE = (3.0, 3.0)             # texels: about 80 scales along the flank

# The nine bars: middle and half width, measured at the dark blotches above the stripe.
BARS = [(1.085, 0.062), (1.310, 0.080), (1.555, 0.074), (1.800, 0.080), (2.030, 0.070), (2.240, 0.062), (2.450, 0.070), (2.665, 0.066), (2.910, 0.085)]


def stripe_edges(d):
    """Upper and lower edge of the pale stripe from the gill cover to the tail."""
    return np.interp(d, [0.50, 0.71, 0.90, 1.10, 2.96], [0.572, 0.556, 0.534, 0.526, 0.528]), np.interp(d, [1.0, 1.4, 2.0, 2.4, 2.9], [0.428, 0.430, 0.446, 0.460, 0.470])


def low_edge(d):
    """Where the squares below the stripe end and the white belly begins."""
    return np.interp(d, [1.0, 1.4, 1.7, 2.0, 2.4, 2.9], [0.312, 0.312, 0.326, 0.350, 0.394, 0.410])


def line(d, y, points, half, soft=0.008):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def labyrinth(period, seed):
    """A field over the whole texture whose sign draws winding, branching stripes of even width, `period`
    texels apart, as the patterns on a fish's skin grow: every spot strengthens its surroundings at one distance."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    field = paintkit.cell_random(xs, ys, seed) - 0.5
    frequency = np.hypot(np.fft.fftfreq(HEIGHT)[:, None], np.fft.fftfreq(WIDTH)[None])
    band = np.exp(-((frequency * period - 1) / 0.42) ** 2)
    for _ in range(9):
        field = np.real(np.fft.ifft2(np.fft.fft2(field) * band))
        field = np.tanh(2.2 * field / field.std())
    return field


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Small rough scales, in rows shifted by half a scale. The marks follow them, which frays their edges.
    row = np.floor(ys / SCALE[1])
    along = xs / SCALE[0] + 0.5 * (row % 2)
    column = np.floor(along)
    single = paintkit.cell_random(column, row, 5) - 0.5
    rim = (along - column > 0.6).astype(float)
    fray = 0.034 * single + 0.026 * (noise(d * 9, y * 13, 50) - 0.5)

    upper, lower = stripe_edges(d)
    low = low_edge(d)
    crest = top(d)
    height = np.clip((y - upper) / np.maximum(crest - upper, 0.05), 0, 1)     # 0 at the stripe, 1 on the back
    # the ground above the stripe
    colour = ramp(height, [0.0, 0.35, 0.70, 0.92, 1.0], [(236, 218, 184), GROUND, (196, 164, 126), (158, 124, 94), BACK])
    colour = mix(colour, (232, 214, 180), 0.35 * step(0.55, 0.80, noise(d * 9, y * 9, 3)) * step(0.95, 0.7, height))

    # how far inside a bar; the bars lean a little and are broader above
    inside = np.full(mask.shape, -1.0)
    for middle, half in BARS:
        inside = np.maximum(inside, half + 0.012 * step(0.2, 0.7, height) - np.abs(d - middle - 0.03 * height))
    bars = step(-0.008, 0.010, inside + fray)
    colour = mix(colour, ramp(height, [0.0, 0.45, 0.85, 1.0], [BAR, (160, 100, 72), (132, 86, 64), (114, 76, 58)]), bars * (0.95 - 0.10 * height))
    # their lower ends are dark squares, set off by a thin paler line; behind, the dark reaches higher
    reach = np.interp(d, [1.0, 1.9, 2.3, 2.55, 2.9], [0.648, 0.650, 0.664, 0.640, 0.612])
    square = bars * step(reach + 0.008, reach - 0.008, y + 0.5 * fray)
    colour = mix(colour, (212, 180, 140), 0.62 * bars * step(0.018, 0.006, np.abs(y - reach - 0.014)) * step(2.35, 2.2, d))
    colour = mix(colour, np.array(BLOTCH) * (1 + 0.25 * single[..., None]), 0.95 * square)

    # Below the stripe: orange lines along the upper and lower edge, the bars go on as squares between them.
    under = mix(np.broadcast_to(np.array((244, 236, 222), float), colour.shape), ORANGE,
                0.72 * np.maximum(step(0.024, 0.012, np.abs(y - lower + 0.014 + 0.3 * fray)), step(0.026, 0.012, np.abs(y - low - 0.016 + 0.3 * fray))) * step(2.75, 2.3, d))
    under = mix(under, np.array(LOW_BAR) * (1 + 0.2 * single[..., None]), 0.90 * bars * step(1.12, 1.28, d))
    colour = np.where((y < lower + 0.3 * fray)[..., None], under, colour)
    colour = mix(colour, STRIPE, step(upper + 0.006, upper - 0.004, y + 0.25 * fray) * step(lower - 0.004, lower + 0.006, y - 0.25 * fray))
    belly = ramp(np.clip((low - y) / 0.10, 0, 1), [0.0, 0.3, 1.0], [(244, 236, 226), BELLY, (252, 250, 250)])
    colour = mix(colour, belly, step(low + 0.004, low - 0.008, y + 0.4 * fray))

    # The skin runs out over the base of the tail fin and takes on its colour.
    colour = mix(colour, (178, 128, 102), 0.85 * step(3.01, 3.07, d + 0.5 * fray))

    # Form, painted softly and the same on both sides. It also eases the steps between the facets.
    colour *= np.interp(k, [0.0, 1.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 6.03, 7.0], [0.93, 0.96, 1.00, 1.01, 1.01, 1.03, 1.02, 1.04, 1.03, 1.06, 1.04, 1.03, 1.0])[..., None]
    white = step(low, low - 0.03, y)
    colour *= (1 + (0.022 - 0.060 * rim + 0.07 * single) * (1 - 0.7 * white))[..., None]
    # the lateral line, arched like the back
    arch = np.interp(d, [1.0, 1.4, 1.9, 2.3, 2.6, 2.9], [0.800, 0.822, 0.762, 0.664, 0.582, 0.545])
    colour *= (1 - 0.12 * (np.abs(y - arch) < 0.0065) * (d > 1.05) * (rim < 0.5))[..., None]

    # Shadow behind the gill cover; the base of the pectoral fin is a small orange patch.
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (226, 124, 42), 0.85 * step(1.0, 0.7, np.hypot((d - 1.075) / 0.050, (y - 0.425) / 0.052)))
    colour *= (1 - 0.32 * step(0.16, 0.02, behind) * step(1.8, 2.6, k) * step(6.2, 5.4, k))[..., None]
    return np.where((ring <= GILL_RING)[..., None], paint_head(x, y, d, k, ring, colour), colour)


def paint_head(x, y, d, k, ring, trunk):
    """Brown above a line from the lip through the eye, with pale writing; below it a pale cheek with slanting orange lines."""
    edge = np.interp(d, [0.04, 0.12, 0.25, 0.40, 0.52, 0.71, 0.90, 1.05], [0.655, 0.640, 0.612, 0.590, 0.572, 0.556, 0.534, 0.526])
    edge = edge + 0.012 * (noise(d * 16, y * 6, 60) - 0.5)
    crown = step(-0.004, 0.010, y - edge)

    cheek = ramp(np.clip((y - 0.28) / 0.30, 0, 1), [0.0, 0.25, 0.6, 1.0], [(248, 244, 246), (232, 236, 240), (232, 238, 234), (246, 240, 220)])
    cheek = mix(cheek, PALE_BLUE, 0.80 * line(d, y, [(0.20, 0.590), (0.30, 0.566), (0.42, 0.530), (0.56, 0.462), (0.70, 0.402)], 0.012, 0.010))
    for tone, half, points in (((222, 104, 38), 0.013, [(0.400, 0.436), (0.50, 0.392), (0.60, 0.344), (0.665, 0.318)]),
                               (ORANGE, 0.014, [(0.430, 0.500), (0.58, 0.430), (0.70, 0.366), (0.80, 0.322), (0.865, 0.306)]),
                               ((228, 150, 66), 0.012, [(0.560, 0.512), (0.66, 0.486), (0.74, 0.462), (0.84, 0.418), (0.92, 0.386)])):
        cheek = mix(cheek, tone, 0.92 * line(d, y, points, half, 0.007))

    brown = mix(np.broadcast_to(np.array(CROWN, float), cheek.shape), (156, 100, 70), 0.6 * noise(d * 7, y * 7 + x * 6, 64))
    brown = mix(brown, (112, 60, 42), 0.70 * step(0.085, 0.05, y - edge))      # the dark band through the eye
    brown = mix(brown, (96, 68, 54), 0.55 * step(0.84, 0.96, y + 0.45 * np.maximum(0.45 - d, 0)))
    # short pale strokes, broken up into groups
    writing = step(0.35, 0.80, labyrinth(4.4, 62)) * step(0.46, 0.58, noise(d * 9, y * 9 + x * 9, 63)) * step(0.48, 0.58, d) * step(0.012, 0.03, y - edge)
    brown = mix(brown, (222, 194, 156), 0.55 * writing * step(0.98, 0.90, y))
    brown = mix(brown, (170, 128, 98), 0.45 * step(0.52, 0.66, noise(d * 16, y * 16 + x * 16, 65)) * step(0.02, 0.05, y - edge))
    brown = mix(brown, trunk, 0.80 * step(0.84, 1.02, d))
    head = mix(cheek, brown, crown)

    # Relief: a crease at the preopercle, the pale edge of the gill cover.
    behind = ring - PREOPERCLE
    side = step(1.9, 2.6, k) * step(6.8, 6.0, k)
    head *= (1 - 0.17 * side * (behind >= 0) * (behind < 0.09))[..., None]
    head = mix(head, (252, 242, 224), 0.30 * side * (behind < 0) * (behind > -0.07))
    head = mix(head, (244, 226, 196), 0.35 * step(GILL_RING - 0.10, GILL_RING - 0.04, ring) * step(2.2, 3.0, k) * step(6.8, 6.0, k))
    head *= np.interp(k, [0.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 5.97, 7.0], [0.97, 1.00, 1.01, 1.00, 1.02, 1.01, 1.03, 1.02, 1.04, 1.02, 1.0])[..., None]

    # The eye sits in a dark socket. Two nostrils before it.
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (92, 56, 42), 0.45 * step(1.40, 1.12, socket) * (k > 1.5) * crown)
    head = mix(head, (46, 28, 24), 0.85 * (np.hypot(d - 0.215, y - 0.694) < 0.0095) * (k > 1.2))
    head = mix(head, (46, 28, 24), 0.70 * (np.hypot(d - 0.175, y - 0.684) < 0.0075) * (k > 1.2))

    # Upper lip: a crease, then a pale roll, dark where it meets the lower one.
    lip = (ring < THROAT) * (k > 4.0) * step(THROAT - 0.05, THROAT - 0.4, ring)
    head = mix(head, ramp(k, [4.0, 4.25, 4.6, 4.85, 5.0], [(170, 128, 116), (222, 202, 206), (228, 214, 222), (196, 164, 164), (118, 76, 72)]), 0.92 * lip)
    # the maxilla ends in a pale blunt plate behind the corner of the mouth
    head *= (1 - 0.26 * line(d, y, [(0.30, 0.566), (0.40, 0.522), (0.428, 0.486), (0.405, 0.462)], 0.004, 0.008) * (k > 3.4) * (ring > 2))[..., None]
    return head


def paint_jaw(attrs):
    """Pale lilac lip and chin, dark where the mouth closes, with an orange line towards the throat."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    colour = ramp(k, [1.0, 1.2, 1.6, 2.0, 2.6, 4.0], [(126, 84, 82), (206, 186, 200), (226, 216, 230), (222, 212, 228), (236, 230, 238), (248, 245, 248)])
    return mix(colour, (222, 112, 48), 0.85 * step(0.34, 0.18, np.abs(k - 2.42)) * step(0.17, 0.24, d))


def paint_eye(attrs):
    """Copper ring round a large blue-black pupil, which comes to a point towards the snout, with a thin golden edge."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(232, 196, 150), (214, 140, 80), (150, 88, 56)])
    pupil = np.hypot(np.where(a < 0, a * 0.82, a), b)
    colour = np.where((pupil < 0.63)[..., None], (244, 208, 136), colour)
    colour = np.where((pupil < 0.52)[..., None], (18, 16, 32), colour)
    colour = mix(colour, (52, 50, 92), 0.6 * (pupil < 0.48) * step(0.05, -0.40, b))
    colour = np.where((radius > 0.95)[..., None], (104, 66, 50), colour)
    colour = np.where((np.maximum(np.abs(a + 0.17), np.abs(b - 0.22)) < 0.11)[..., None], (236, 242, 248), colour)
    return colour, radius <= 1.04


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.45, thickness=0.0075):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out
    beyond it, so that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


def edge_of(p, q, fin):
    """Distance from the free edge of a fin, in model units."""
    return paintkit.polyline_distance(p, q, fin.rays[:, 1])[0]


def rounded(m, depth=0.02):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def dotted(p, q, fin, colour, tones, cells, rows, strength, size=0.0125):
    """Rows of small round dots across a fin, one in every second membrane; the tones take turns by row."""
    rays = fin.rays
    for cell in cells:
        base, tip = rays[cell:cell + 2].mean(axis=0)
        for index, share in enumerate(rows):
            at = base + (tip - base) * (share + (0.06 if (cell // 2) % 2 else 0.0))
            colour = mix(colour, tones[index % len(tones)], strength * (np.hypot(p - at[0], q - at[1]) < size))
    return colour


DOT_BLUE, DOT_RED = (206, 230, 240), (206, 84, 48)
MEMBRANE = [(176, 132, 104), (208, 170, 142), (220, 188, 162), (214, 172, 142)]


def paint_spines(m, p, q, fin):
    """Ten pale spines; the clear, warm membrane is cut in behind each."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], MEMBRANE)
    root = p - 0.80 * (q - top(p))      # the bars of the back run a little way up the fin
    bars = np.max([step(-0.01, 0.01, half - np.abs(root - middle - 0.03)) for middle, half in BARS], axis=0)
    colour = mix(colour, (122, 80, 62), 0.55 * bars * step(0.60, 0.30, m.along))
    spines = (m.ray < np.interp(m.along, [0.0, 1.0], [0.0095, 0.0070])) & (m.along <= 1.0)
    colour = np.where(spines[..., None], ramp(m.along, [0.0, 0.5, 1.0], [(186, 144, 114), (226, 202, 172), (246, 236, 214)]), colour)
    colour *= (1 - 0.15 * step(0.12, 0.0, m.along))[..., None]
    limit = np.interp(m.across, [0.0, 0.18, 0.6, 1.0], [0.98, 0.92, 0.74, 0.78])
    return colour, (m.inside & (m.along <= limit)) | spines


def paint_soft_dorsal(m, p, q, fin):
    """As the spiny part, with rows of pale blue and orange-red dots."""
    colour = ramp(m.along, [0.0, 0.3, 0.7, 1.0], MEMBRANE)
    colour = rays_of(m, colour, (224, 192, 160), 0.50, branch=1.2)
    colour = dotted(p, q, fin, colour, (DOT_BLUE, DOT_RED), range(1, 14, 2), (0.24, 0.42, 0.60, 0.78), 0.90)
    colour *= (1 - 0.15 * step(0.12, 0.0, m.along))[..., None]
    return colour, rounded(m, 0.014)


def paint_anal(m, p, q, fin):
    """Clear and yellowish, whiter at the edge."""
    colour = ramp(m.along, [0.0, 0.35, 0.8, 1.0], [(236, 214, 186), (228, 192, 146), (226, 188, 140), (240, 224, 204)])
    colour = rays_of(m, colour, (246, 228, 196), 0.55, branch=1.2)
    return colour, rounded(m, 0.014)


def paint_caudal(m, p, q, fin):
    """Warm brown, darker towards the corners, with rows of dots and a thin pale edge."""
    colour = ramp(m.along, [0.0, 0.2, 0.6, 1.0], [(188, 140, 112), (208, 166, 140), (204, 160, 136), (188, 140, 118)])
    colour = rays_of(m, colour, (158, 110, 88), 0.45, branch=0.5)
    colour = dotted(p, q, fin, colour, (DOT_BLUE, DOT_BLUE, DOT_RED), range(1, 16, 2), (0.24, 0.42, 0.58, 0.74), 0.90)
    # the last bar runs out on the base of the fin
    colour = mix(colour, (104, 56, 42), 0.75 * step(1.0, 0.7, np.hypot((p - 3.05) / 0.10, (q - 0.575) / 0.045)))
    colour = mix(colour, (232, 214, 200), 0.75 * (edge_of(p, q, fin) < 0.012))
    return colour, rounded(m, 0.012)


def paint_pectoral(m, p, q, fin):
    """A clear fan: strong yellowish rays, the membrane between them open towards the edge."""
    colour = ramp(m.along, [0.0, 0.16, 0.45, 1.0], [(224, 140, 70), (234, 194, 136), (242, 218, 168), (244, 228, 190)])
    colour = rays_of(m, colour, ramp(m.along, [0.0, 0.5, 1.0], [(196, 126, 66), (204, 156, 92), (212, 176, 122)]), 0.70, branch=1.2)
    return colour, rounded(m, 0.09)


def paint_pelvic(m, p, q, fin):
    """Whitish with a yellow tinge."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(248, 240, 228), (240, 222, 190), (238, 220, 192)])
    colour = rays_of(m, colour, (218, 184, 136), 0.50)
    return colour, rounded(m, 0.02)


FIN_PAINTERS = {"dorsal_1": paint_spines, "dorsal_2": paint_soft_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (214, 146, 138)), ("gills", (120, 62, 54))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q, fin = mask[box], attrs[box][..., 0], attrs[box][..., 1], parts[name]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, fin.rays), p, q, fin)
        inside = True if name == "dorsal_1" else within(p, q, fin)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], (fin_alpha & inside)[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering just above the ground, the head a little up: the broad pectorals fan in turn, it breathes.
    idle = animkit.Clip(2.8, 36)
    idle.rotate("body", lambda phase: (-4 + 0.6 * animkit.sine(phase, 1, 90), 0.4 * animkit.sine(phase, 1, 0), 0))
    animkit.yaw_wave(idle, [("rear", 1.2, 50), ("tail", 2.2, 100), ("caudal_fin", 4.0, 150)])
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (7 * animkit.sine(phase, 3, l + 80), s * (-8 + 17 * animkit.sine(phase, 3, l)), s * 10 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (3 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (3.0 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.rotate("dorsal_fin_2", lambda phase: (0, 0, 3 * animkit.sine(phase, 1, 120)))
    idle.rotate("anal_fin", lambda phase: (0, 0, -3 * animkit.sine(phase, 1, 120)))
    idle.track("root", "position", lambda phase: (0, 0.02 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # A short glide: two beats a second of tail stalk and tail, the front stiff, the spines half laid back.
    swim = animkit.Clip(0.5, 12)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.5, 55), ("tail", 9.5, 110), ("caudal_fin", 12.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (22 + 3 * animkit.sine(phase, 1, 90 * s)), s * 4))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    swim.hold("dorsal_fin_1", "scale", (1, 0.72, 1))
    swim.hold("dorsal_fin_1", "rotation", (-2, 0, 0))
    clips["swim"] = swim

    # Fleeing: six beats a second, the spines laid down, the paired fins pressed to the body.
    dart = animkit.Clip(0.17, 10)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 11.0, 55), ("tail", 16.0, 110), ("caudal_fin", 19.0, 170)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (12, sign * 34, 0))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 18, 0))
    # the fin follows the slope of the back: scaled alone it would lift off behind, so it also turns down
    dart.hold("dorsal_fin_1", "scale", (1, 0.40, 1))
    dart.hold("dorsal_fin_1", "rotation", (-3, 0, 0))
    dart.hold("dorsal_fin_2", "scale", (1, 0.68, 1))
    dart.hold("dorsal_fin_2", "rotation", (-5, 0, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a
    # pause with a twitch, gasping all the while.
    flop = animkit.Clip(1.2, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.45) + 0.12 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.30 + 0.16 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -16), ("tail", -20), ("caudal_fin", -18)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 12 * max(0.0, curl(phase))), 0))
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
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    if not args.layout:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
