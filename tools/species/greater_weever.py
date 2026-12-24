"""Greater weever (Trachinus draco): model, textures of both sexes and animations.

    python tools/species/greater_weever.py            writes the asset files
    python tools/species/greater_weever.py --layout   writes a texture that shows the layout instead

An adult of 30 cm total length at real size: 16 units to the block, so 4.8 units from the tip of the lower
jaw to the edge of the tail fin. Lengths below are `d`, units behind that tip; heights are `y` above the
ground the fish lies on. Throat and belly touch the ground; behind them the belly line rises, so that the
long anal fin has room.

Proportions are measured on a photograph of a fish held up in exact side view, along its curved axis, and
checked on living ones: head to the edge of the gill cover 24 % of the total length, eye at 7.5 %, greatest
depth 15 %, tail stalk 5.5 %, first dorsal fin from 22 to 30 % and 7 % high, second from 32 to 84 %, anal fin from
35 to 84 %, tail fin from 86 %. On all photographs the lines of the flank run down and backwards.

Mature males carry a dark patch above the pectoral fin and below the lateral line, and more blue (Banon et al.
2021). They have a texture of their own on the same model; the usual texture is the female.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "greater_weever"
WIDTH, HEIGHT = 512, 256
DENSITY = 100       # texels per unit: a texel is about 0.6 mm of fish
EYE_DENSITY = 150
LENGTH = 4.8


def z(d):
    return d - LENGTH / 2


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.00, 0.750, 0.000, 0.242),
    (1.25, 0.756, 0.000, 0.240),
    (1.60, 0.758, 0.006, 0.234),
    (2.05, 0.756, 0.046, 0.216),
    (2.55, 0.750, 0.112, 0.188),
    (3.05, 0.741, 0.206, 0.152),
    (3.55, 0.727, 0.322, 0.110),
    (3.85, 0.716, 0.400, 0.078),
    (4.10, 0.712, 0.438, 0.055),
])
JOINTS = (2.05, 3.05, 4.10)         # body | rear | tail | caudal fin
AXIS = 0.575                        # height of the middle of the tail
# Cross-section of the trunk: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.32, 0.018), (0.66, 0.105), (0.92, 0.300), (1.00, 0.530), (0.85, 0.790), (0.46, 0.965)]
POINTS = 8      # of a half ring
WIDEST = 3      # index at which the texture is anchored
LIP = 5         # index of the edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is the profile of the snout on the
# plane of symmetry. The mouth opens steeply upwards, so the lip falls from the snout to the corner behind the eye's
# front edge.
HEAD = [
    [(0.200, 0.000, 0.698), (0.165, 0.000, 0.690), (0.130, 0.000, 0.678), (0.100, 0.000, 0.662), (0.076, 0.000, 0.642), (0.062, 0.000, 0.616),
     (0.120, 0.000, 0.606), (0.160, 0.000, 0.606)],
    [(0.235, 0.000, 0.710), (0.232, 0.062, 0.709), (0.205, 0.116, 0.690), (0.165, 0.146, 0.640), (0.140, 0.154, 0.588), (0.116, 0.158, 0.536),
     (0.170, 0.080, 0.550), (0.200, 0.000, 0.560)],
    [(0.340, 0.000, 0.722), (0.340, 0.066, 0.732), (0.305, 0.142, 0.716), (0.258, 0.188, 0.575), (0.236, 0.203, 0.475), (0.214, 0.208, 0.385),
     (0.250, 0.100, 0.410), (0.290, 0.000, 0.420)],
    # behind the corner of the mouth and the eye: the last points are the throat
    [(0.500, 0.000, 0.728), (0.500, 0.076, 0.740), (0.475, 0.150, 0.718), (0.440, 0.214, 0.550), (0.410, 0.234, 0.420), (0.340, 0.232, 0.270),
     (0.375, 0.140, 0.125), (0.400, 0.000, 0.092)],
    # edge of the preopercle, then the crease behind it
    [(0.740, 0.000, 0.742), (0.740, 0.092, 0.738), (0.730, 0.168, 0.696), (0.725, 0.236, 0.535), (0.720, 0.258, 0.390), (0.680, 0.250, 0.225),
     (0.620, 0.150, 0.062), (0.580, 0.000, 0.040)],
    [(0.765, 0.000, 0.743), (0.765, 0.093, 0.738), (0.755, 0.170, 0.695), (0.750, 0.226, 0.537), (0.745, 0.242, 0.392), (0.705, 0.236, 0.223),
     (0.640, 0.146, 0.056), (0.600, 0.000, 0.034)],
    # the gill cover: its bulge, then its edge
    [(0.980, 0.000, 0.749), (0.980, 0.096, 0.739), (0.970, 0.174, 0.692), (0.970, 0.244, 0.540), (0.990, 0.268, 0.390), (0.930, 0.256, 0.205),
     (0.840, 0.150, 0.026), (0.780, 0.000, 0.008)],
    [(1.120, 0.000, 0.753), (1.120, 0.097, 0.743), (1.110, 0.173, 0.692), (1.160, 0.240, 0.550), (1.215, 0.262, 0.405), (1.120, 0.252, 0.205),
     (1.000, 0.142, 0.014), (0.940, 0.000, 0.000)],
]
STEP = (0.0, 0.0, 0.010, 0.026, 0.034, 0.032, 0.012, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def half_width(d):
    return OUTLINE("w", d)


def section(ds):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * half_width(d), top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *BODY_SHAPE, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, y, z(d)) for d, x, y in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.004 * (np.array(STEP) > 0)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2]) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.05, 0.08, 0.13, 0.17, 0.17, 0.13, 0.08, 0.05)
    return [
        *head,
        shoulder,
        section([1.60, 1.60, 1.60, 1.63, 1.66, 1.60, 1.54, 1.52]),
        section(JOINTS[0]),
        section(2.55),
        section(JOINTS[1]),
        section(3.55),
        section(3.85),
        section(JOINTS[2]),
        end,
    ]


MOUTH_RINGS, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 7, 10, 12, 15
EYE = dict(d=0.374, y=0.648, radius=0.079)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "dorsal_2": (3, 128), "anal": (3, 166), "jaw": (440, -4), "dorsal_1": (448, 112), "caudal": (270, 128),
          "pectoral": (366, 128), "pelvic": (366, 212), "eye": (440, 80), "mouth": (480, 80), "gills": (488, 80), "spine": (480, 92)}
PATCH = 6  # side of the plain patches for the inside of the mouth and the gill slit

DORSAL_RAYS, ANAL_RAYS, PECTORAL_RAYS = 31, 33, 15
# Rays of the long fins. The second and the third stretch begin on the joints of the body.
DORSAL_AT = np.concatenate([np.linspace(1.56, JOINTS[0], 7), np.linspace(JOINTS[0], JOINTS[1], 14)[1:], np.linspace(JOINTS[1], 4.02, 12)[1:]])
ANAL_AT = np.concatenate([np.linspace(1.66, JOINTS[0], 6), np.linspace(JOINTS[0], JOINTS[1], 15)[1:], np.linspace(JOINTS[1], 4.02, 14)[1:]])
DORSAL_CUTS, ANAL_CUTS = (0, 1, 6, 12, 19, 24, 30), (0, 2, 5, 12, 19, 26, 32)
LONG_BONES = {"dorsal_2": ("dorsal_fin_2_front", "dorsal_fin_2", "dorsal_fin_3"), "anal": ("anal_fin_front", "anal_fin", "anal_fin_2")}


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # The black flag: six venomous spines, the second and third the longest.
    bases = np.linspace(1.10, 1.42, 6)
    lengths, angles = [0.31, 0.36, 0.34, 0.25, 0.16, 0.09], np.radians([4, 14, 24, 36, 46, 58])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]

    high = np.interp(DORSAL_AT, [1.56, 1.72, 2.2, 3.2, 3.8, 4.02], [0.115, 0.170, 0.180, 0.170, 0.150, 0.110])
    dorsal_2 = [((b, float(top(b))), (b + 0.42 * h, float(top(b)) + h)) for b, h in zip(DORSAL_AT, high)]
    # On the ground the front of the anal fin is laid back; behind, the rising belly gives it its full height.
    deep = np.minimum(np.interp(ANAL_AT, [1.66, 2.2, 2.8, 3.8, 4.02], [0.07, 0.115, 0.165, 0.160, 0.120]), bot(ANAL_AT) - 0.004)
    anal = [((b, float(bot(b)) + 0.012), (b + 0.06 + 0.30 * h, float(bot(b)) - h)) for b, h in zip(ANAL_AT, deep)]

    # Tail fin: cut nearly straight, the corners a little drawn out.
    half = along_contour([(LENGTH - 0.045, 0.0), (LENGTH - 0.035, 0.15), (LENGTH - 0.012, 0.29), (LENGTH, 0.385), (LENGTH - 0.03, 0.405)], 8)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((4.10, AXIS + 0.128 * s), t) for s, t in zip(np.linspace(-1, 1, 15), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0, 1], [18, -50]))
    reach = np.interp(share, [0.0, 0.12, 0.35, 0.60, 0.80, 1.0], [0.56, 0.62, 0.60, 0.53, 0.43, 0.30])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.105, -0.105, PECTORAL_RAYS), turn, reach)]
    tips = along_contour([(0.24, 0.135), (0.30, 0.10), (0.325, 0.02), (0.30, -0.06), (0.24, -0.11)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.045, -0.045, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 5], embed=0.04, pad=0.02),
        "dorsal_2": Fin(dorsal_2, DORSAL_CUTS, embed=0.03, pad=0.012),
        "anal": Fin(anal[::-1], [ANAL_RAYS - 1 - i for i in ANAL_CUTS[::-1]], embed=0.03, pad=0.012),
        "caudal": Fin(caudal, [0, 3, 7, 11, 14], embed=0.07, pad=0.02),
        "pectoral": Fin(pectoral, [0, 4, 9, 14], embed=0.04, pad=0.018),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.04, pad=0.015),
    }


# The right pectoral stands off the flank like an open fan; its lower rays touch the ground.
PECTORAL_ORIGIN = np.array([0.212, 0.235, z(1.240)])
PECTORAL_ALONG = unit([0.62, -0.08, 0.78])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.80, 0.60, 0.10]), PECTORAL_ALONG))
# The pelvics sit far forward, under the throat, and prop up the fish.
PELVIC_ORIGIN = np.array([0.110, 0.030, z(0.930)])
PELVIC_ALONG = unit([0.72, -0.045, 0.62])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.70, 0.22, -0.70]), PELVIC_ALONG))

# The lower jaw: a deep trough that closes the mouth from below and in front. Ring 0 is again the profile on the plane of
# symmetry. Points: middle of the floor, edge of the lip, its roll, side of the chin, middle of the chin.
JAW = [
    [(0.115, 0.000, 0.575), (0.050, 0.000, 0.624), (0.000, 0.000, 0.606), (0.008, 0.000, 0.480), (0.035, 0.000, 0.360)],
    [(0.150, 0.000, 0.520), (0.104, 0.144, 0.552), (0.050, 0.158, 0.518), (0.070, 0.138, 0.360), (0.100, 0.000, 0.235)],
    [(0.240, 0.000, 0.400), (0.205, 0.196, 0.400), (0.160, 0.210, 0.365), (0.190, 0.178, 0.205), (0.225, 0.000, 0.118)],
    [(0.440, 0.000, 0.220), (0.345, 0.216, 0.275), (0.335, 0.224, 0.235), (0.380, 0.168, 0.105), (0.430, 0.000, 0.080)],
]
JAW_PIVOT = np.array([0.0, 0.270, z(0.420)])
GAPE = 32  # degrees of a strike


def widen_front(loft):
    """Ring 0 lies on the plane of symmetry, ring 1 to the side of it at nearly the same length: give the front of the texture the width it has on the animal."""
    for k in range(len(loft.rings[0])):
        dx, _, dz = loft.rings[1][k] - loft.rings[0][k]
        loft.flat[0][k][0] = loft.flat[1][k][0] - np.hypot(dx, dz) * loft.density


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.38, 0))
    body = model.bone("body", "root", (0, 0.38, z(1.20)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, top(1.10), z(1.10)))
    # The long fins are cut at the joints of the body, so that each stretch bends with the part it stands on.
    starts = (1.56, JOINTS[0], JOINTS[1])
    for names, edge in ((LONG_BONES["dorsal_2"], top), (LONG_BONES["anal"], bot)):
        for name, parent, d in zip(names, ("body", "rear", "tail"), starts):
            model.bone(name, parent, (0, float(edge(d)), z(d)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    widen_front(loft)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def patch(name, count=4):
        x, y = LAYOUT[name]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.12 if i == 0 else 0.0)

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:  # palate and back of the mouth
            mesh.add(points, patch("mouth"), outward=(0, -1, -0.3), island="mouth")
        elif i == GILL_RING:              # the edge of the gill cover
            if k > 0:
                mesh.add(points, patch("gills"), outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(i, points), island="skin", attrs=attrs, mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(1, POINTS - 2)):
            mesh.add(points, [uv + corner for uv in flat], inside=centre, island="skin", attrs=attrs, mirrored=True)

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=2)
    widen_front(chin)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, patch("mouth"), outward=(0, 1, 0), island="mouth")
        else:
            inside = (0, float(np.mean([(ring[1][2] + ring[4][2]) / 2 for ring in JAW[i:i + 2]])), float(np.mean([p[2] for p in points])) + (0.12 if i == 0 else 0.03))
            jaw.add(points, [uv + chin_corner for uv in flat], inside=inside, island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin at the corner of the mouth: folded away inside the upper jaw, it unfolds when the jaw drops.
    turn = np.radians(GAPE - 4)
    lip = np.array([0.200, 0.395, z(0.218)])
    ahead, above = JAW_PIVOT[2] - lip[2], lip[1] - JAW_PIVOT[1]
    folded = np.array([0.170, JAW_PIVOT[1] + above * np.cos(turn) + ahead * np.sin(turn), JAW_PIVOT[2] - ahead * np.cos(turn) + above * np.sin(turn)])
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (np.array([0.214, 0.250, z(0.345)]), lip, folded)], patch("mouth", 3), outward=(side, 0, 0), island="mouth")

    # Eyes: an eight-sided dome high on the head, looking out and up.
    corners = [loft.rings[a][b] for a, b in ((2, 2), (3, 2), (3, 3), (2, 3))]
    centre, normal, _, _ = frame_of(corners)
    normal = normal if normal[0] > 0 else -normal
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
    outer = [eye_point(EYE["radius"] * EYE_RIM, a, -0.008) for a in angles]
    inner = [eye_point(EYE["radius"] * 0.72, a, 0.034) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    # The venomous spine of the gill cover, pointing backwards, and the small spine before the eye.
    sx, sy = LAYOUT["spine"]
    thorn = [(sx + 1, sy + 1), (sx + 1, sy + 7), (sx + 27, sy + 4)]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        body.add([np.array(p) * flip for p in ((0.236, 0.572, z(1.090)), (0.250, 0.522, z(1.090)), (0.276, 0.530, z(1.340)))], thorn,
                 outward=(side, 0.3, 0), island="spine", attrs=[(0, 0), (0, 1), (1, 0.5)], mirrored=side < 0)
        body.add([np.array(p) * flip for p in ((0.128, 0.686, z(0.250)), (0.104, 0.698, z(0.272)), (0.146, 0.736, z(0.262)))], thorn,
                 outward=(side * 0.3, 0.5, -1), island="spine", mirrored=True)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, 0, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, bones in LONG_BONES.items():
        for quad in parts[name].quads():
            d = float(np.mean([p for p, _ in quad[:2]]))
            mesh = model.mesh(bones[int(d > JOINTS[0]) + int(d > JOINTS[1])])
            mesh.add([(0, q, z(p)) for p, q in quad], [parts[name].pixel(pq, DENSITY, LAYOUT[name]) for pq in quad], outward=(-1, 0, 0), island=name, attrs=[tuple(pq) for pq in quad])
    for side in ("right", "left"):
        for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(0.6, 0.8, -0.1), mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["radius"] * 1.05, a, 0.040)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=0.0095)
    # The upturned chin makes the profile, so the jaw stays, as a wedge of a few faces.
    far = model.far["jaw"]
    for i, j in ((0, 1), (1, 3)):
        for k, m in ((1, 3), (3, 4)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                far.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                        outward=(side * 0.6, -0.5, -0.6), island="jaw", mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BACK_TO_BELLY = ([0.00, 0.12, 0.26, 0.40, 0.54, 0.68, 0.82, 1.00],
                 [(136, 112, 80), (152, 126, 90), (178, 152, 112), (208, 186, 148), (232, 218, 192), (246, 238, 224), (250, 246, 238), (250, 248, 244)])
BROWN = (82, 48, 32)
DARK = (54, 32, 26)
YELLOW = (226, 172, 58)
TURQUOISE = (104, 214, 206)
BLUE = (86, 160, 240)
PEARL = (252, 246, 238)
PERIOD = 0.066      # units from one oblique line to the next: about 45 along the flank


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def line(d, y, points, half, soft=0.008):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def lateral(d):
    """The lateral line, as a share of the girth: high on the front, on the middle of the tail."""
    return np.interp(d, [1.2, 1.7, 2.6, 3.4, 4.1], [0.235, 0.215, 0.235, 0.300, 0.450])


def paint_skin(mask, attrs, male):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    colour = ramp(np.clip(t + 0.05 * (noise(d * 3, t * 4, 1) - 0.5), 0, 1), *BACK_TO_BELLY)

    # The lines follow the rows of scales, down and backwards, flatter towards the tail. `row` numbers them.
    slope = np.interp(d, [1.0, 2.0, 3.0, 4.1], [0.46, 0.52, 0.70, 0.95])
    at = (d - slope * arc) / PERIOD
    row = np.floor(at)
    phase = at - row
    luck = lambda seed: cell_random(row, 0 * row, seed)
    colour *= (1 - 0.055 * (phase > 0.62) * step(0.97, 0.90, t))[..., None]  # the folds of skin between the rows

    middle = lateral(d)
    trunk = step(1.02, 1.16, d + 0.25 * (t < 0.3)) * step(4.29, 4.17, d + 0.07 * (luck(21) - 0.5))
    # Dark dashes in two bands, above and below the lateral line, each ending at its own height; below it they turn yellow.
    upper = (t > 0.012 + 0.05 * luck(3)) * (t < middle - 0.030 - 0.05 * luck(4)) * (luck(5) > 0.10)
    begin, end = middle + 0.050 + 0.045 * luck(6), middle + 0.235 + 0.10 * luck(7) - 0.05 * step(3.0, 4.0, d)
    lower = (t > begin) * (t < end) * (luck(8) > 0.08)
    stroke = phase < 0.40
    yellow = (t >= end - 0.02) * (t < end + 0.10 + 0.13 * luck(9)) * (luck(10) > 0.15)
    colour = mix(colour, YELLOW, 0.72 * yellow * stroke * trunk)
    colour = mix(colour, (190, 122, 50), 0.45 * lower * (phase >= 0.40) * (phase < 0.56) * trunk)  # a warm seam behind each
    group = step(0.42, 0.58, noise(d * 3.4, 0 * d, 12))
    colour = mix(colour, mix(np.array(BROWN, float), DARK, 0.5), (0.70 * upper + (0.72 + 0.16 * group) * lower) * stroke * trunk)
    # turquoise between the dark lines, in groups; a male has more of it
    shine = (phase > 0.58) * (phase < 0.95) * (t > begin - 0.01) * (t < end + 0.02) * (noise(d * 4.2 + 7, t * 3, 14) > (0.28 if male else 0.47))
    colour = mix(colour, TURQUOISE, (0.80 if male else 0.58) * shine * trunk)
    # the bright, broken line above the dark band
    bright = (np.abs(t - middle - 0.030 * (luck(17) - 0.5)) * girth < (0.024 if male else 0.018)) * (phase > 0.05) * (phase < (0.85 if male else 0.72))
    colour = mix(colour, TURQUOISE, (0.90 if male else 0.72) * bright * (noise(d * 5.5, 0 * d, 15) > (0.25 if male else 0.40)) * trunk * step(1.2, 1.34, d))
    if male:
        # The mark of a mature male: black scale rows run together, deepest above the pectoral
        # and tapering backwards, frayed at both ends and edged in turquoise.
        behind_gills = ring >= GILL_RING + 1
        along = d + 0.035 * (luck(18) - 0.5)
        places = [1.21, 1.25, 1.31, 1.38, 1.47, 1.57, 1.70]
        above = np.interp(along, places, [-0.03, 0.045, 0.085, 0.095, 0.072, 0.035, -0.03]) + 0.022 * (luck(22) - 0.5)
        below = np.interp(along, places, [-0.03, 0.080, 0.150, 0.170, 0.110, 0.045, -0.03]) + 0.050 * (luck(19) - 0.5)
        near = (arc > 0.395 - above - 0.042) * (arc < 0.395 + below + 0.012) * (above + below > -0.03) * (noise(d * 14, arc * 14, 20) > 0.30)
        colour = mix(colour, TURQUOISE, 0.80 * near * behind_gills)
        black = (arc > 0.395 - above) * (arc < 0.395 + below)
        colour = mix(colour, np.where((phase > 0.80)[..., None], (66, 44, 38), (34, 25, 28)), 0.93 * black * behind_gills)

    # Form, painted softly and the same on both sides.
    colour *= np.interp(k, [0.0, 0.8, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 7.0],
                        [0.96, 0.98, 0.99, 1.03, 1.00, 1.05, 1.03, 1.05, 1.02, 1.02, 0.98])[..., None]
    # a dark foot where the dorsal fins stand; the tail takes over the colours of its fin
    colour *= (1 - 0.15 * (arc < 0.012) * (d > 1.08) * (d < 4.02))[..., None]
    colour = mix(colour, (176, 160, 88), 0.85 * step(4.08, 4.27, d + 0.13 * (noise(d * 4, t * 15, 8) - 0.5)))  # in streaks, as the rays begin
    # the shadow under the gill cover and the fleshy base of the pectoral
    behind = ring - (GILL_RING + 1)
    base = step(1.0, 0.55, np.hypot((d - 1.26) / 0.11, (y - 0.27) / 0.15))
    colour = mix(colour, (246, 226, 188), 0.80 * base)
    colour = mix(colour, YELLOW, 0.60 * line(d, y, [(1.30, 0.37), (1.33, 0.27), (1.31, 0.18)], 0.012))
    colour *= (1 - 0.34 * step(0.16, 0.02, behind) * step(1.6, 2.4, k) * step(6.4, 5.6, k))[..., None]

    head = paint_head(x, y, d, k, ring, t, girth, male)
    # above the gill cover the pattern of the crown passes into that of the back
    keep = (ring <= GILL_RING) * np.maximum(step(1.12, 0.96, d), step(1.6, 2.5, k))
    return mix(colour, head, keep)


def paint_head(x, y, d, k, ring, t, girth, male):
    """Sandy brown crown with a dark net, pearly cheeks with yellow and turquoise bands, a brassy gill cover."""
    arc = t * girth
    fall = step(0.74, 0.0, y)
    head = ramp(fall + 0.06 * (noise(d * 6, y * 6, 21) - 0.5), [0.0, 0.10, 0.22, 0.36, 0.52, 0.72, 1.0],
                [(146, 118, 84), (156, 128, 92), (180, 150, 112), (214, 190, 156), (240, 226, 206), (250, 242, 232), (250, 246, 240)])
    # the crown: fine brown spots that run together into a net
    a, b = d * 19, (arc + 0.02) * 22
    net = np.abs(noise(a, b, 31) - 0.5) < 0.060
    spots = noise(a * 1.4 + 9, b * 1.4, 32) > 0.62
    crown = step(0.50, 0.57, y + 0.05 * (noise(d * 7, 0 * d, 33) - 0.5) + 0.04 * step(0.6, 1.0, d))
    head = mix(head, BROWN, (0.62 * spots + 0.34 * (net & ~spots)) * crown)

    cheek = step(2.4, 3.0, k)
    # bands from the eye down over cheek and gill cover; those of a male are brighter and broader
    more = 1.3 if male else 1.0
    wx, wy = d + 0.045 * (noise(d * 9, y * 9, 36) - 0.5), y + 0.045 * (noise(d * 9, y * 9, 37) - 0.5)
    broken = step(0.24, 0.42, noise(d * 13, y * 13, 38))
    for path, tint, strength, half in (
            ([(0.335, 0.525), (0.440, 0.525), (0.530, 0.555), (0.600, 0.600)], TURQUOISE, 0.55, 0.012),
            ([(0.290, 0.510), (0.330, 0.440), (0.390, 0.360), (0.450, 0.300)], YELLOW, 0.60, 0.010),
            ([(0.470, 0.480), (0.570, 0.470), (0.650, 0.505)], YELLOW, 0.50, 0.009),
            ([(0.660, 0.520), (0.665, 0.420), (0.635, 0.310)], YELLOW, 0.50, 0.009),
            ([(0.800, 0.590), (0.830, 0.500), (0.835, 0.400), (0.810, 0.300)], TURQUOISE, 0.52, 0.014),
            ([(0.860, 0.600), (0.940, 0.530), (0.970, 0.430), (0.940, 0.330)], YELLOW, 0.58, 0.010),
            ([(0.980, 0.580), (1.070, 0.490), (1.110, 0.400), (1.090, 0.310)], YELLOW, 0.52, 0.010),
            ([(1.060, 0.590), (1.150, 0.500)], TURQUOISE, 0.55, 0.013)):
        head = mix(head, tint, strength * more * cheek * broken * line(wx, wy, path, half * more))
    # brassy scales on the gill cover
    brass = step(1.0, 0.5, np.hypot((d - 0.93) / 0.17, (y - 0.42) / 0.16)) * (noise(d * 16, y * 16, 35) > 0.50)
    head = mix(head, (240, 206, 112), (0.25 if male else 0.55) * brass)

    # Relief: the edge of the preopercle, the fold under the eye, the rim of the gill cover.
    head = mix(head, PEARL, 0.45 * step(PREOPERCLE - 0.16, PREOPERCLE - 0.06, ring) * (ring < PREOPERCLE) * cheek)
    head *= (1 - 0.15 * (ring >= PREOPERCLE) * (ring < PREOPERCLE + 1.12) * cheek * step(6.6, 6.0, k))[..., None]
    head = mix(head, PEARL, 0.50 * step(GILL_RING - 0.14, GILL_RING - 0.05, ring) * step(2.6, 3.1, k))
    socket = np.hypot(d - EYE["d"], y - EYE["y"]) / EYE["radius"]
    head = mix(head, (214, 178, 134), 0.55 * step(1.65, 1.45, socket) * (k > 1.6))
    head = mix(head, (112, 76, 54), 0.60 * step(1.36, 1.24, socket) * (k > 1.6))
    head *= (1 - 0.28 * line(d, y, [(0.27, 0.560), (0.36, 0.520), (0.46, 0.535)], 0.006, 0.010) * (k > 2))[..., None]
    head = mix(head, (64, 42, 34), 0.85 * step(0.020, 0.012, np.hypot(d - 0.235, y - 0.640)) * (k > 1.4) * (ring > 0.9))  # nostril

    # The upper lip: a pale band above a dark, down-turned gape.
    jaw = ring < MOUTH_RINGS
    lip = jaw * (k > 3.9) * (k <= LIP + 0.01)
    head = mix(head, (214, 184, 160), 0.65 * lip)
    head = mix(head, (120, 78, 60), 0.70 * jaw * (np.abs(k - 3.9) < 0.12) * (ring > 0.4))
    return mix(head, (70, 40, 36), 0.90 * lip * step(LIP - 0.42, LIP - 0.22, k))


def paint_jaw(attrs):
    """Pearly chin; a rosy lip with a dark edge and a brown and yellow line below it."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(k, [1.0, 1.25, 1.6, 2.0, 2.2, 2.6, 3.0, 4.0],
                  [(96, 60, 52), (196, 160, 144), (232, 210, 196), (226, 202, 184), (240, 224, 210), (248, 238, 228), (250, 244, 236), (248, 244, 238)])
    colour = mix(colour, (198, 140, 66), 0.70 * step(0.14, 0.08, np.abs(k - 2.30)) * step(0.35, 0.6, ring))
    colour = mix(colour, (186, 156, 134), 0.40 * (noise(x * 22, y * 22, 41) > 0.62) * step(2.4, 2.1, k))
    return mix(colour, (204, 196, 214), 0.35 * step(0.12, 0.05, np.abs(k - 3.0)))


def paint_eye(attrs):
    """Golden orange iris with a bright ring round a dark pupil, darker above; one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius, angle = np.hypot(a, b), np.arctan2(b, a)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(236, 158, 62), (222, 130, 44), (150, 86, 42)])
    colour = mix(colour, (120, 66, 38), 0.45 * (noise((angle / np.pi + 1) * 5, 0 * a, 71) > 0.62) * (radius > 0.72))
    colour = np.where((radius < 0.68)[..., None], (255, 214, 112), colour)
    colour = np.where((radius < 0.52)[..., None], (18, 18, 24), colour)
    colour = np.where((radius > 0.97)[..., None], (106, 70, 50), colour)
    colour = np.where((np.maximum(np.abs(a + 0.18), np.abs(b - 0.24)) < 0.12)[..., None], (246, 246, 242), colour)
    return colour, radius <= 1.12


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.45, thickness=0.0065):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def rounded(m, depth=0.03):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_flag(m, male):
    """The warning: a jet-black membrane between the first four spines, a small clear one behind."""
    number = m.position * (m.count - 1)
    colour = np.where((number < 3.25)[..., None], (17, 15, 20), (204, 214, 212))
    spine = (m.ray < 0.0085) & (m.along <= 1.0)
    colour = np.where(spine[..., None], np.where((number < 3.25)[..., None], (74, 62, 54), (222, 216, 200)), colour)
    colour = np.where((spine & (m.along > 0.88))[..., None], (214, 200, 176), colour)
    return colour, (m.inside & (m.along <= 1 - 0.20 * np.sin(np.pi * m.across))) | spine


def paint_dorsal(m, male):
    """A clear foot, a broad olive-yellow band and turquoise tips."""
    colour = ramp(m.along, [0.0, 0.20, 0.34, 0.62, 0.78], [(186, 190, 168), (190, 192, 164), (164, 156, 66), (150, 140, 50), (128, 126, 52)])
    colour = mix(colour, (206, 200, 150), 0.50 * (m.across < 0.20))
    colour = mix(colour, (104, 206, 226), 0.90 * (m.along > 0.80) * (m.across < 0.72))
    return colour, rounded(m, 0.10)


def paint_anal(m, male):
    """Whitish at the foot, clear blue along the edge, each ray with a pale free tip; deeper blue on a male."""
    colour = ramp(m.along, [0.0, 0.25, 0.55, 0.85, 1.0], [(236, 234, 240), (206, 218, 244), (128, 178, 244), (84, 150, 240), (126, 186, 250)])
    colour = mix(colour, (232, 238, 250), 0.50 * (m.across < 0.22))
    if male:
        colour = mix(colour, (76, 138, 240), 0.35)
    return colour, rounded(m, 0.16)


def paint_caudal(m, male):
    """Olive-yellow with blue strokes between the rays, broken by yellow, and a dusky edge."""
    colour = ramp(m.along, [0.0, 0.3, 0.8, 1.0], [(186, 172, 104), (176, 158, 78), (158, 138, 66), (120, 108, 70)])
    lane = np.floor(m.position * 14)
    dash = m.along * 3.6 + 0.9 * cell_random(lane, 0 * lane, 51)
    blue = (np.abs(m.across - 0.5) < 0.30) & (dash - np.floor(dash) < (0.80 if male else 0.60)) & (np.abs(m.position - 0.5) < 0.43)
    colour = mix(colour, mix(np.array(TURQUOISE, float), BLUE, 0.6), (0.95 if male else 0.80) * blue)
    colour = rays_of(m, colour, (120, 104, 58), 0.35, 2)
    colour = mix(colour, (44, 40, 44), 0.82 * step(0.875, 0.925, m.along))
    return colour, rounded(m, 0.02)


def paint_pectoral(m, male):
    """Nearly clear: pale rays on a faintly blue-grey membrane."""
    colour = ramp(m.along, [0.0, 0.2, 0.7, 1.0], [(214, 190, 150), (168, 158, 138), (148, 150, 146), (158, 164, 166)])
    colour = rays_of(m, colour, (206, 198, 180), 0.65, 0.55, 0.009)
    notch = np.interp(m.position, [0.0, 0.5, 1.0], [0.04, 0.06, 0.18])
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across))


def paint_pelvic(m, male):
    """White rays, blue between them towards the edge."""
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(248, 244, 240), (206, 222, 246), (128, 186, 246)])
    return rays_of(m, colour, (246, 248, 252), 0.75, 0.6, 0.008), rounded(m, 0.14)


FIN_PAINTERS = {"dorsal_1": paint_flag, "dorsal_2": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts, male=False):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", lambda mask, attrs: paint_skin(mask, attrs, male)), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    for name, plain in (("mouth", (168, 98, 92)), ("gills", (150, 104, 88))):
        px, py = LAYOUT[name]
        colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = plain, True
    mask, attrs = paintkit.bake(faces, "spine", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = ramp(attrs[..., 0], [0.0, 0.5, 1.0], [(196, 158, 104), (232, 212, 170), (250, 244, 226)])[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q = mask[box], attrs[box][..., 0], attrs[box][..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays), male)
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Lying in wait on the sand: only the breath moves the jaw, the fans stir a little and the black flag twitches once.
    idle = animkit.Clip(3.6, 36)
    breath = lambda phase: max(0.0, animkit.sine(phase, 1)) ** 1.5
    twitch = lambda phase: np.sin(np.pi * (phase - 0.62) / 0.16) ** 2 * (0.62 < phase < 0.78)
    idle.rotate("jaw", lambda phase: (2.5 * breath(phase), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 2.0 * animkit.sine(phase, 1, 60), s * 2.0 * breath(phase)))
    idle.rotate("dorsal_fin_1", lambda phase: (6 * twitch(phase), 0, 0))
    clips["idle"] = idle

    # Swimming low over the ground: the wave runs through the long hind body.
    swim = animkit.Clip(1.0, 24)
    animkit.yaw_wave(swim, [("body", -4.0, 0), ("rear", 9.0, 55), ("tail", 14.0, 120), ("caudal_fin", 15.0, 175)], 2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (18 + 5 * animkit.sine(phase, 1)), s * (-20 + 5 * animkit.sine(phase, 1, 90))))
        swim.hold(f"pelvic_{side}", "rotation", (0, sign * 24, 0))
    swim.hold("dorsal_fin_1", "scale", (1, 0.75, 1))
    swim.track("root", "position", lambda phase: (0, 0.30 + 0.03 * animkit.sine(phase, 1, 40), 0))
    clips["swim"] = swim

    # Fleeing: six hard beats a second, pectorals pressed to the body, but the black flag stays up as the warning.
    dart = animkit.Clip(0.167, 12)
    animkit.yaw_wave(dart, [("body", -6.0, 0), ("rear", 13.0, 55), ("tail", 19.0, 120), ("caudal_fin", 19.0, 175)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 24, sign * -42))
        dart.hold(f"pectoral_{side}", "scale", (0.80, 0.85, 1))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 38, 0))
    for bone in LONG_BONES["dorsal_2"]:
        dart.hold(bone, "scale", (1, 0.65, 1))
    dart.hold("root", "position", (0, 0.30, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a pause, gasping.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -0.12 + 0.28 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 7), ("rear", -18), ("tail", -22), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (6 + 12 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    flop.hold("pectoral_left", "scale", (0.15, 1, 1))
    flop.hold("pelvic_left", "scale", (0.30, 1, 1))
    flop.rotate("pectoral_right", lambda phase: (0, 18 - 16 * max(0.0, curl(phase)), 0))
    clips["flop"] = flop

    # Holds the mouth open; the game blends it over the others for a strike.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (GAPE, 0, 0))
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted textures")
    args = parser.parse_args()
    fish, fin_parts = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            corners = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, corners.min(axis=0).round(1), corners.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(1, 1, 0.1)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
    if not args.layout:
        paintkit.save(ASSETS / f"textures/entity/{NAME}_male.png", *paint(fish, fin_parts, male=True))
