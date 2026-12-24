"""Atlantic stargazer (Uranoscopus scaber): model, texture and animations.

    python tools/species/atlantic_stargazer.py            writes the asset files
    python tools/species/atlantic_stargazer.py --layout   writes a texture that shows the layout instead

An adult of 25 cm total length at real size: 16 units to the block, so 4 units from the front of the lower jaw
to the edge of the tail fin. Lengths below are `d`, units behind that front; heights are `y` above the ground
the fish lies on. Head and belly rest on the ground; behind them the belly line rises to the tail.

Proportions are measured on photographs of living fish in side view and checked from above and in front: eye at
10 % of the total length, edge of the gill cover at 29 %, head 21 % high and 23 % wide, tail stalk 5.5 %, black first
dorsal fin from 34 to 42 %, second from 43 to 74 %, anal fin from 45 to 76 %, tail fin from 78 %.

The mouth stands upright: seen from the front, the upper lip is an arch, and the lower jaw a plate that closes it
like a drawbridge. The sexes look alike.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, write_json
from paintkit import cell_random, mix, noise, ramp, step

NAME = "atlantic_stargazer"
WIDTH, HEIGHT = 512, 256
DENSITY = 100       # texels per unit: a texel is about 0.6 mm of fish
EYE_DENSITY = 150
LENGTH = 4.0


def z(d):
    return d - LENGTH / 2


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.20, 0.830, 0.000, 0.440),
    (1.42, 0.808, 0.004, 0.404),
    (1.66, 0.780, 0.026, 0.350),
    (1.90, 0.744, 0.072, 0.290),
    (2.25, 0.692, 0.150, 0.212),
    (2.55, 0.650, 0.222, 0.158),
    (2.85, 0.610, 0.292, 0.108),
    (3.10, 0.582, 0.334, 0.074),
])
JOINTS = (1.90, 2.55, 3.10)         # body | rear | tail | caudal fin
AXIS = 0.455                        # height of the middle of the tail
# Cross-section of the trunk: for the six points between the middle of the back and the middle of the belly,
# the share of the half width and of the depth below the back.
BODY_SHAPE = [(0.32, 0.012), (0.66, 0.085), (0.93, 0.280), (1.00, 0.530), (0.86, 0.800), (0.48, 0.970)]
POINTS = 8      # of a half ring
WIDEST = 3      # index at which the texture is anchored
LIP = 5         # index of the edge of the upper lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height y of every point. Ring 0 is the profile of the snout on the
# plane of symmetry. The lip is an arch: from the top of the snout it falls almost straight down on both sides.
HEAD = [
    [(0.250, 0.000, 0.812), (0.215, 0.000, 0.812), (0.180, 0.000, 0.810), (0.145, 0.000, 0.806), (0.105, 0.000, 0.796), (0.070, 0.000, 0.768),
     (0.170, 0.000, 0.700), (0.260, 0.000, 0.660)],
    [(0.290, 0.000, 0.818), (0.280, 0.070, 0.826), (0.250, 0.130, 0.822), (0.200, 0.172, 0.800), (0.145, 0.190, 0.766), (0.094, 0.180, 0.712),
     (0.190, 0.110, 0.620), (0.290, 0.000, 0.600)],
    [(0.400, 0.000, 0.826), (0.390, 0.095, 0.846), (0.345, 0.190, 0.838), (0.270, 0.272, 0.760), (0.205, 0.296, 0.650), (0.140, 0.276, 0.520),
     (0.240, 0.160, 0.440), (0.330, 0.000, 0.420)],
    # behind the corner of the mouth and the eye: the last points are the throat
    [(0.590, 0.000, 0.838), (0.580, 0.115, 0.862), (0.550, 0.245, 0.848), (0.480, 0.368, 0.715), (0.385, 0.388, 0.500), (0.235, 0.306, 0.235),
     (0.330, 0.200, 0.064), (0.400, 0.000, 0.034)],
    # cheek, then the bulge of the gill cover and its edge
    [(0.720, 0.000, 0.846), (0.720, 0.124, 0.867), (0.700, 0.268, 0.850), (0.645, 0.405, 0.714), (0.570, 0.434, 0.488), (0.440, 0.374, 0.222),
     (0.455, 0.235, 0.028), (0.490, 0.000, 0.004)],
    [(0.860, 0.000, 0.852), (0.860, 0.130, 0.868), (0.840, 0.280, 0.842), (0.800, 0.418, 0.705), (0.760, 0.456, 0.475), (0.660, 0.414, 0.215),
     (0.600, 0.250, 0.022), (0.600, 0.000, 0.000)],
    [(1.130, 0.000, 0.842), (1.130, 0.140, 0.852), (1.120, 0.295, 0.812), (1.130, 0.424, 0.680), (1.190, 0.466, 0.455), (1.110, 0.424, 0.200),
     (0.960, 0.250, 0.014), (0.900, 0.000, 0.000)],
]
STEP = (0.0, 0.0, 0.008, 0.028, 0.040, 0.038, 0.014, 0.0)  # how far the gill cover stands out from the shoulder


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
    end[:, 2] += (0.04, 0.07, 0.11, 0.15, 0.15, 0.11, 0.07, 0.04)
    return [
        *head,
        shoulder,
        section([1.42, 1.42, 1.42, 1.44, 1.48, 1.42, 1.36, 1.34]),
        section(1.66),
        section(JOINTS[0]),
        section(2.25),
        section(JOINTS[1]),
        section(2.85),
        section(JOINTS[2]),
        end,
    ]


MOUTH_RINGS, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 6, 10, 12, 14

# The eyes sit on small turrets on top of the head and look up, a little outwards and forwards.
EYE = dict(spot=(0.200, 0.843, z(0.435)), radius=0.056, rim=0.092, height=0.050, look=unit([0.56, 0.80, -0.22]))
EYE_SIZE = int(np.ceil(EYE["rim"] * 2.3 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (3, 3), "dorsal_2": (3, 158), "anal": (3, 202), "jaw": (346, 3), "dorsal_1": (150, 158), "caudal": (408, 3),
          "pectoral": (410, 100), "pelvic": (346, 184), "eye": (346, 130), "mouth": (386, 130), "gills": (396, 130), "spine": (346, 170)}
PATCH = 6           # width of the plain patches for the inside of the mouth and the gill slit
DEPTHS = 26         # height of the patch of the mouth: from the pale lips at the top into the dark at the bottom

RAYS = 15           # of each long fin
PECTORAL_RAYS = 16
# Rays of the long fins. The second and the third stretch begin on the joints of the body.
DORSAL_AT = np.concatenate([np.linspace(1.72, JOINTS[0], 3), np.linspace(JOINTS[0], JOINTS[1], 8)[1:], np.linspace(JOINTS[1], 2.98, 6)[1:]])
ANAL_AT = np.concatenate([np.linspace(1.78, JOINTS[0], 3), np.linspace(JOINTS[0], JOINTS[1], 8)[1:], np.linspace(JOINTS[1], 3.03, 6)[1:]])
LONG_CUTS = (0, 2, 5, 9, 14)
LONG_BONES = {"dorsal_2": ("dorsal_fin_2_front", "dorsal_fin_2", "dorsal_fin_3"), "anal": ("anal_fin_front", "anal_fin", "anal_fin_2")}


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, y)."""
    # The small black flag, a rounded lobe.
    bases, lengths, angles = np.linspace(1.36, 1.60, 6), [0.150, 0.195, 0.205, 0.185, 0.140, 0.080], np.radians([20, 27, 35, 45, 56, 68])
    dorsal_1 = [((b, float(top(b))), (b + l * np.sin(a), float(top(b)) + l * np.cos(a))) for b, l, a in zip(bases, lengths, angles)]
    high = np.interp(DORSAL_AT, [1.72, 1.90, 2.15, 2.6, 2.98], [0.13, 0.215, 0.245, 0.205, 0.125])
    dorsal_2 = [((b, float(top(b))), (b + 0.55 * h, float(top(b)) + h * 0.92)) for b, h in zip(DORSAL_AT, high)]
    # Near the belly there is little room above the ground, so the front of the anal fin is laid back.
    deep = np.minimum(np.interp(ANAL_AT, [1.78, 2.2, 2.6, 3.03], [0.05, 0.14, 0.175, 0.13]), bot(ANAL_AT) - 0.004)
    anal = [((b, float(bot(b)) + 0.012), (b + 0.05 + 0.40 * h, float(bot(b)) - h)) for b, h in zip(ANAL_AT, deep)]

    # Tail fin: a broad fan, cut nearly straight.
    half = along_contour([(LENGTH - 0.012, 0.0), (LENGTH, 0.10), (LENGTH - 0.006, 0.24), (LENGTH - 0.030, 0.34), (LENGTH - 0.075, 0.395), (LENGTH - 0.135, 0.410)], 7)
    tips = [(r, AXIS - h) for r, h in half[:0:-1]] + [(r, AXIS + h) for r, h in half]
    caudal = [((3.10, AXIS + 0.112 * s), t) for s, t in zip(np.linspace(-1, 1, 13), tips)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    share = np.linspace(0, 1, PECTORAL_RAYS)
    turn = np.radians(np.interp(share, [0, 1], [26, -52]))
    reach = np.interp(share, [0.0, 0.10, 0.35, 0.65, 0.85, 1.0], [0.70, 0.78, 0.78, 0.68, 0.54, 0.38])
    pectoral = [((0.0, q), (r * np.cos(a), q + r * np.sin(a))) for q, a, r in zip(np.linspace(0.135, -0.135, PECTORAL_RAYS), turn, reach)]
    tips = along_contour([(0.24, 0.12), (0.31, 0.08), (0.33, 0.01), (0.30, -0.06), (0.23, -0.10)], 6)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.045, -0.045, 6), tips)]
    return {
        "dorsal_1": Fin(dorsal_1, [0, 1, 3, 5], embed=0.04, pad=0.02),
        "dorsal_2": Fin(dorsal_2, LONG_CUTS, embed=0.03, pad=0.012),
        "anal": Fin(anal[::-1], [RAYS - 1 - i for i in LONG_CUTS[::-1]], embed=0.03, pad=0.012),
        "caudal": Fin(caudal, [0, 3, 6, 9, 12], embed=0.07, pad=0.02),
        "pectoral": Fin(pectoral, [0, 3, 7, 11, 15], embed=0.05, pad=0.018),
        "pelvic": Fin(pelvic, [0, 2, 5], embed=0.04, pad=0.015),
    }


# The right pectoral is a large open fan behind the gill cover, its lower rays on the ground.
PECTORAL_ORIGIN = np.array([0.375, 0.285, z(1.235)])
PECTORAL_ALONG = unit([0.60, -0.03, 0.80])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [-0.75, 0.62, 0.10]), PECTORAL_ALONG))
# The pelvics sit far forward, under the throat.
PELVIC_ORIGIN = np.array([0.215, 0.030, z(0.640)])
PELVIC_ALONG = unit([0.72, -0.045, 0.62])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.70, 0.20, -0.70]), PELVIC_ALONG))

# The lower jaw: an upright plate, deep and broad. Ring 0 is again the profile on the plane of symmetry, the others
# follow at both sides to the corner of the mouth. Points: inside, edge of the lip, its roll, front, chin, throat.
JAW = [
    [(0.150, 0.000, 0.560), (0.085, 0.000, 0.760), (0.004, 0.000, 0.744), (0.000, 0.000, 0.500), (0.050, 0.000, 0.240), (0.200, 0.000, 0.060)],
    [(0.180, 0.000, 0.500), (0.106, 0.166, 0.702), (0.034, 0.178, 0.676), (0.034, 0.170, 0.440), (0.084, 0.144, 0.190), (0.250, 0.000, 0.034)],
    [(0.260, 0.000, 0.360), (0.162, 0.264, 0.508), (0.106, 0.280, 0.482), (0.116, 0.272, 0.330), (0.170, 0.218, 0.085), (0.330, 0.000, 0.006)],
    [(0.380, 0.000, 0.200), (0.262, 0.298, 0.290), (0.240, 0.311, 0.262), (0.345, 0.312, 0.205), (0.370, 0.212, 0.030), (0.500, 0.000, 0.002)],
]
JAW_PIVOT = np.array([0.0, 0.110, z(0.330)])
GAPE = 30  # degrees of a strike


def widen_front(loft, count):
    """The first rings run across the front of the head at nearly the same length, so there the texture advances by the
    true distance between the rings."""
    for i in range(count - 1, -1, -1):
        for k in range(len(loft.rings[0])):
            dx, _, dz = loft.rings[i + 1][k] - loft.rings[i][k]
            loft.flat[i][k][0] = loft.flat[i + 1][k][0] - np.hypot(dx, dz) * loft.density


def turned(point, degrees):
    """A point of the closed lower jaw after the jaw has opened by this angle."""
    a = np.radians(degrees)
    y, back = point[1] - JAW_PIVOT[1], point[2] - JAW_PIVOT[2]
    return np.array([point[0], JAW_PIVOT[1] + y * np.cos(a) + back * np.sin(a), JAW_PIVOT[2] + back * np.cos(a) - y * np.sin(a)])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, 0.40, 0))
    body = model.bone("body", "root", (0, 0.40, z(1.10)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", JAW_PIVOT)
    model.bone("dorsal_fin_1", "body", (0, float(top(1.36)), z(1.36)))
    # The long fins are cut at the joints of the body, so that each stretch bends with the part it stands on.
    for names, edge, first in ((LONG_BONES["dorsal_2"], top, 1.72), (LONG_BONES["anal"], bot, 1.78)):
        for name, parent, d in zip(names, ("body", "rear", "tail"), (first, JOINTS[0], JOINTS[1])):
            model.bone(name, parent, (0, float(edge(d)), z(d)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    for i in (0, 1):  # these rings sweep so far that their points also lie apart along the body
        steps = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(loft.rings[i], axis=0), axis=1))])
        loft.flat[i][:, 1] = (steps - steps[WIDEST] - loft.rings[i][WIDEST, 1]) * DENSITY
    widen_front(loft, 3)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def deep(depths):
        """Texture coordinates inside the mouth: 0 at the lips, 1 in the dark of the throat."""
        x, y = LAYOUT["mouth"]
        return [(x + 1.5 + (PATCH - 3) * (i in (1, 2)), y + 1.5 + (DEPTHS - 3) * depth) for i, depth in enumerate(depths)]

    def axis(i, points):
        """A point inside the body at this place. In the snout it lies further back, so that its front looks forward."""
        height = float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]]))
        return 0.0, height, float(np.mean([p[2] for p in points])) + (0.15 if i < 3 else 0.0)

    gx, gy = LAYOUT["gills"]
    gills = [(gx + 1.5, gy + 1.5), (gx + PATCH - 1.5, gy + 1.5), (gx + PATCH - 1.5, gy + PATCH - 1.5), (gx + 1.5, gy + PATCH - 1.5)]
    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
        if i < MOUTH_RINGS and k >= LIP:  # palate and back of the mouth
            depths = (0.0, 0.0, 0.62, 0.62) if k == LIP else (0.62, 0.62, 1.0, 1.0)
            mesh.add(points, deep(depths), outward=(0, -0.6, -1), island="mouth")
        elif i == GILL_RING:              # the edge of the gill cover
            if k > 0:
                mesh.add(points, gills, outward=(0, 0, 1), island="gills")
        else:
            mesh.add(points, [uv + corner for uv in flat], inside=axis(i, points), island="skin", attrs=attrs, mirrored=side < 0)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.03 + 0.42 * ring[:, 0].max()
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads(sectors=range(POINTS - 2)):
            mesh.add(points, [uv + corner for uv in flat], inside=centre, island="skin", attrs=attrs, mirrored=True)

    # Lower jaw.
    chin = Loft([[(x, y, z(d)) for d, x, y in ring] for ring in JAW], DENSITY, anchor=2)
    widen_front(chin, 3)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            jaw.add(points, deep((0.95, 0.95, 0.10, 0.10)), outward=(0, 0.6, 1), island="mouth")
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, 0.34, z(0.42)), island="jaw", attrs=attrs, mirrored=side < 0)
    # The skin between the jaw and the cheek: folded away inside the head, it unfolds when the jaw drops.
    edge = [chin.rings[3][k] for k in (1, 3)]
    folded = [turned(p, -(GAPE + 3)) * (0.95, 1, 1) for p in edge]
    for side in (1, -1):
        jaw.add([p * (side, 1, 1) for p in (edge[0], edge[1], folded[1], folded[0])], deep((0.12, 0.12, 0.40, 0.40)), outward=(side, 0, 0), island="mouth")

    # Eyes: a turret of eight sides, its lid as wide as the eye, and the eye itself on top.
    look, spot = EYE["look"], np.array(EYE["spot"])
    back = unit(np.array([0, 0, 1.0]) - look * look[2])
    up = np.cross(back, look)
    up = up if up[1] > 0 else -up
    eye_corner = np.array(LAYOUT["eye"]) + EYE_SIZE / 2

    def eye_point(radius, angle, height, shown=None):
        shown = radius if shown is None else shown
        across = np.array([np.cos(angle), np.sin(angle)])
        return spot + radius * across[0] * back + radius * across[1] * up + height * look, eye_corner + EYE_DENSITY * shown * across * (1, -1), tuple(shown * across)

    angles = np.radians(np.arange(8) * 45 + 22.5)
    outer = [eye_point(EYE["rim"] * 1.12, a, -0.030) for a in angles]
    inner = [eye_point(EYE["radius"], a, EYE["height"]) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], inside=(spot - 0.06 * look) * flip, island="eye", attrs=[a for _, _, a in face], mirrored=side < 0)

    # The strong spine above each pectoral fin, pointing back and up, and the smaller barb of the skull beside it.
    sx, sy = LAYOUT["spine"]
    for base, tip in (([(0.345, 0.742, 1.070), (0.428, 0.660, 1.085), (0.360, 0.695, 1.190)], (0.440, 0.862, 1.290)),
                      ([(0.215, 0.832, 0.985), (0.290, 0.798, 0.985), (0.255, 0.800, 1.080)], (0.272, 0.880, 1.105))):
        base, tip = [np.array((x, y, z(d))) for x, y, d in base], np.array((tip[0], tip[1], z(tip[2])))
        for side in (1, -1):
            flip = np.array([side, 1, 1])
            for a in range(3):
                body.add([p * flip for p in (base[a], base[(a + 1) % 3], tip)], [(sx + 1, sy + 1), (sx + 1, sy + 7), (sx + 27, sy + 4)],
                         inside=(np.mean(base, axis=0) * 0.7 + tip * 0.3) * flip, island="spine", attrs=[(0, 0), (0, 1), (1, 0.5)], mirrored=side < 0 or a > 0)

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
                  mouth=MOUTH_RINGS, lip=LIP, eye=[eye_point(EYE["rim"] * 0.85, a, 0.022)[:2] for a in np.radians([45, 135, 225, 315])],
                  keep=("caudal",), without=("jaw",), tolerance=0.0190)
    # The upright jaw makes the profile and the face, so it stays, with fewer faces.
    far = model.far["jaw"]
    for i, j in ((0, 1), (1, 3)):
        for k, m in ((1, 3), (3, 4), (4, 5)):
            corners = [(i, k), (j, k), (j, m), (i, m)]
            for side in (1, -1):
                far.add([chin.rings[a][b] * (side, 1, 1) for a, b in corners], [chin.flat[a][b] + chin_corner for a, b in corners],
                        inside=(0, 0.34, z(0.42)), island="jaw", mirrored=True)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

SAND = (186, 164, 130)
PALE = (206, 192, 164)
BROWN = (122, 98, 72)
DARK = (84, 66, 52)
RUST = (156, 112, 74)
WHITE = (240, 236, 226)


def girths():
    """Length of the skin from the middle of the back to the end of every half ring."""
    return np.array([np.sum(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))) for ring in rings()])


def line(d, y, points, half, soft=0.008):
    """Strength 0..1 of a line drawn on the side of the head."""
    return step(half + soft, half, paintkit.polyline_distance(d, y, points)[0])


def marbled(colour, a, b, brown, seed):
    """Brown ground broken by a net of pale worms and dots; `brown` 0..1 is how much of the brown there is."""
    worm = np.abs(noise(a, b, seed) - 0.5) < 0.085
    dots = noise(a * 1.7 + 5, b * 1.7, seed + 1) > 0.70
    blotch = step(0.40, 0.66, noise(a * 0.30, b * 0.30, seed + 2))
    colour = mix(colour, ramp(0.55 * blotch, [0, 1], [BROWN, DARK]), 0.80 * brown * step(0.30, 0.44, noise(a * 0.9 + 3, b * 0.9, seed + 3) + 0.32 * (brown - 0.5)))
    colour = mix(colour, RUST, 0.26 * brown * step(0.55, 0.75, noise(a * 0.24 + 7, b * 0.24, seed + 4)))
    return mix(colour, PALE, 0.46 * brown * (worm | dots))


def speckled(colour, a, b, share):
    """Fine brown pepper, denser the greater `share` 0..1 is: so the colour of the cheeks thins out towards the belly."""
    grain = noise(a * 42, b * 42, 81) * 0.75 + noise(a * 13, b * 13, 82) * 0.25
    return mix(colour, BROWN, 0.44 * step(0.78, 0.70, grain + 0.52 * (1 - share) - 0.10) * step(0.0, 0.2, share) * (noise(a * 38 + 9, b * 38, 83) > 0.42))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d = d + LENGTH / 2
    girth = np.interp(ring, np.arange(len(rings())), girths())
    arc = t * girth  # distance from the middle of the back along the skin

    # Trunk: sandy brown above, white below.
    colour = ramp(np.clip(t + 0.05 * (noise(d * 3, t * 4, 1) - 0.5), 0, 1), [0.0, 0.30, 0.46, 0.60, 0.74, 1.0],
                  [(158, 134, 102), (170, 148, 114), (198, 180, 150), (222, 210, 188), WHITE, (244, 242, 234)])
    brown = step(0.58, 0.40, t + 0.10 * (noise(d * 5, t * 6, 2) - 0.5))
    colour = marbled(colour, d * 14, arc * 22, brown, 11)
    # Along the flanks the brown gathers into broken stripes with pale ones between them, clearer towards the tail.
    lane = t * 11 + 0.9 * (noise(d * 3.2, t * 3, 5) - 0.5)
    number, within = np.floor(lane), lane - np.floor(lane)
    broken = noise(d * 7, number * 3.7, 6) > 0.30
    striped = step(1.35, 1.95, d) * step(0.70, 0.60, t) * step(0.06, 0.12, t)
    colour = mix(colour, (222, 210, 182), 0.55 * striped * (within > 0.55))
    colour = mix(colour, (96, 76, 58), 0.55 * striped * (within < 0.42) * broken * step(0.66, 0.50, t))
    # small scales in oblique rows
    row = (d - 0.55 * arc) / 0.05
    colour *= (1 - 0.06 * (row - np.floor(row) > 0.6) * step(1.25, 1.4, d) * step(0.85, 0.75, t))[..., None]
    # the tail takes over the colours of its fin
    colour = mix(colour, (150, 146, 128), 0.80 * step(3.10, 3.24, d + 0.10 * (noise(d * 4, t * 15, 8) - 0.5)))

    # Form, painted softly and the same on both sides.
    colour *= np.interp(k, [0.0, 0.9, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 7.0],
                        [0.95, 0.97, 0.99, 1.03, 1.00, 1.04, 1.02, 1.04, 1.01, 1.01, 0.97])[..., None]
    colour *= (1 - 0.18 * (arc < 0.012) * (d > 1.32) * (d < 3.0))[..., None]
    # shadow under the gill cover, fleshy base of the pectoral fin
    behind = ring - (GILL_RING + 1)
    base = step(1.0, 0.6, np.hypot((d - 1.27) / 0.10, (y - 0.27) / 0.18))
    colour = mix(colour, (236, 228, 212), 0.70 * base)
    colour *= (1 - 0.34 * step(0.22, 0.02, behind) * step(1.8, 2.6, k) * step(6.4, 5.6, k))[..., None]

    head = paint_head(x, y, d, k, ring, t, arc)
    # above the gill cover the plates of the skull pass into the back
    keep = (ring <= GILL_RING) * np.maximum(step(1.12, 1.02, d + 0.06 * (noise(arc * 9, 0 * d, 9) - 0.5)), step(2.2, 2.9, k))
    return mix(colour, head, keep)


def paint_head(x, y, d, k, ring, t, arc):
    """Rough brown plates on top, marbled cheeks that fade to white, a pale fringed lip."""
    head = ramp(y + 0.05 * (noise(d * 6, y * 6, 21) - 0.5), [0.0, 0.22, 0.34, 0.50, 0.68, 0.86],
                [(244, 242, 234), WHITE, (228, 216, 196), (206, 186, 156), (188, 164, 130), (170, 146, 112)])
    brown = step(0.26, 0.60, y + 0.10 * (noise(d * 5, y * 5, 22) - 0.5))
    head = marbled(head, d * 20, arc * 20, 0.85 * brown * step(0.38, 0.62, y), 31)
    head = speckled(head, d, arc, step(0.16, 0.56, y))

    # Bony plates: warty ridges that run back from the eyes, and the rough hind edge of the skull.
    crown = step(0.70, 0.79, y)
    warts = noise(d * 24, arc * 24, 41)
    head = mix(head, (208, 188, 154), 0.55 * crown * step(0.66, 0.74, warts))
    head = mix(head, DARK, 0.40 * crown * step(0.30, 0.22, warts))
    for path in ([(0.56, 0.23), (0.76, 0.18), (0.98, 0.20)], [(0.58, 0.31), (0.78, 0.36), (1.00, 0.34)], [(0.62, 0.06), (0.82, 0.05), (1.00, 0.08)]):
        near = paintkit.polyline_distance(d, arc, path)[0]
        head = mix(head, (204, 186, 154), 0.42 * crown * step(0.022, 0.012, near) * (noise(d * 16, arc * 16, 42) > 0.28))
        head = mix(head, DARK, 0.24 * crown * step(0.050, 0.036, near) * step(0.026, 0.030, near))
    edge = 1.02 + 0.05 * np.sin(arc * 17)
    head = mix(head, DARK, 0.55 * crown * step(0.026, 0.016, np.abs(d - edge)))
    # the soft pit between the eyes, into which the upper jaw slides
    head = mix(head, (70, 50, 40), 0.78 * step(0.066, 0.052, np.abs(x)) * step(0.262, 0.276, d) * step(0.455, 0.440, d) * crown)

    side = step(2.3, 2.9, k)
    # Relief: the fold behind the mouth, the preopercle, the rim of the gill cover.
    for path, half, strength in (([(0.330, 0.62), (0.325, 0.42), (0.360, 0.24), (0.430, 0.15)], 0.004, 0.09),
                                 ([(0.760, 0.68), (0.800, 0.48), (0.740, 0.26), (0.600, 0.13)], 0.004, 0.09)):
        head *= (1 - strength * side * line(d, y, path, half, 0.010))[..., None]
        head = mix(head, WHITE, 0.12 * side * line(d + 0.022, y, path, half, 0.010))
    head = mix(head, WHITE, 0.55 * step(GILL_RING - 0.13, GILL_RING - 0.05, ring) * step(2.6, 3.1, k))
    socket = np.hypot(d - 0.435, x - 0.205)
    head *= (1 - 0.26 * step(0.175, 0.125, socket) * (y > 0.70))[..., None]

    # The upper lip: a pale band all round the arch, with a dark, toothed edge.
    jaw = ring < MOUTH_RINGS + 0.02
    lip = jaw * (k > 4.15) * (k <= LIP + 0.01)
    head = mix(head, (222, 206, 178), 0.80 * lip)
    head = mix(head, (96, 68, 50), 0.42 * jaw * (np.abs(k - 4.10) < 0.07) * (ring > 0.15) * step(2.7, 2.0, ring))
    teeth = np.floor(ring * 13) % 2 == 0
    head = mix(head, (92, 64, 50), 0.80 * lip * (k > LIP - 0.30) * ~teeth)
    # the pale lobe at the lower end of the upper jaw
    return mix(head, (238, 222, 210), 0.65 * step(1.0, 0.7, np.hypot((d - 0.265) / 0.055, (y - 0.285) / 0.075)) * (k > 3.5))


def paint_jaw(attrs):
    """Marbled front, a pale, fringed lip, white chin."""
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    colour = ramp(y + 0.05 * (noise(x * 9, y * 9, 51) - 0.5), [0.02, 0.18, 0.36, 0.60, 0.78],
                  [(244, 242, 234), WHITE, (224, 208, 184), (200, 178, 144), (184, 158, 122)])
    brown = step(0.16, 0.52, y + 0.10 * (noise(x * 8, y * 8, 52) - 0.5))
    colour = marbled(colour, x * 20 + 4, y * 20, 0.72 * brown * step(0.34, 0.60, y), 61)
    colour = speckled(colour, x + 5, y, step(0.10, 0.50, y))
    # two folds run down from the corners of the plate
    fold = np.abs(np.abs(x) - np.interp(y, [0.05, 0.30, 0.62], [0.08, 0.15, 0.13]))
    colour *= (1 - 0.18 * step(0.020, 0.010, fold) * step(0.64, 0.56, y) * step(0.12, 0.20, y))[..., None]
    lip = (k < 2.20)
    colour = mix(colour, (220, 202, 172), 0.75 * lip)
    colour = mix(colour, (98, 70, 52), 0.55 * (np.abs(k - 2.26) < 0.07))
    teeth = np.floor(ring * 13 + 1) % 2 == 0
    return mix(colour, (92, 64, 50), 0.80 * (k < 1.55) * ~teeth)


def paint_eye(attrs):
    """A sandy turret; on it a small pale golden eye with a dark pupil."""
    a, b = attrs[..., 0], attrs[..., 1]
    radius, r = np.hypot(a, b), np.hypot(a, b) / EYE["radius"]
    colour = np.broadcast_to(np.array((164, 142, 110), float), a.shape + (3,))
    colour = mix(colour, (198, 172, 128), 0.60 * (noise(a * 60, b * 60, 71) > 0.52))
    colour = mix(colour, (104, 76, 54), 0.55 * (noise(a * 70 + 9, b * 70, 72) > 0.66))
    colour = np.where((r < 1.06)[..., None], (92, 68, 50), colour)
    colour = np.where((r < 0.88)[..., None], (206, 192, 150), colour)
    colour = np.where((r < 0.52)[..., None], (16, 18, 24), colour)
    colour = np.where((np.maximum(np.abs(a / EYE["radius"] + 0.20), np.abs(b / EYE["radius"] - 0.26)) < 0.13)[..., None], (240, 246, 246), colour)
    return colour, radius < EYE["rim"] * 1.2


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.45, thickness=0.0065):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def rounded(m, depth=0.03):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


def paint_flag(m):
    """Jet black, with a pale foot at the first spine."""
    colour = np.broadcast_to(np.array((20, 18, 22), float), m.along.shape + (3,))
    colour = mix(colour, (58, 50, 46), 0.8 * (m.ray < 0.007))
    colour = mix(colour, (212, 200, 172), 0.85 * (m.position < 0.10) * (m.along < 0.45))
    return colour, rounded(m, 0.04)


def paint_dorsal(m):
    """Pale, with rows of brown dots on the rays."""
    colour = ramp(m.along, [0.0, 0.25, 1.0], [(176, 156, 122), (204, 194, 168), (220, 216, 198)])
    colour = rays_of(m, colour, (232, 224, 202), 0.55, 2)
    band = m.along * 4.2
    colour = mix(colour, (112, 88, 64), 0.68 * (band - np.floor(band) > 0.52) * (np.abs(m.across - 0.5) > 0.20) * (m.along < 0.92))
    return colour, rounded(m, 0.10)


def paint_anal(m):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(238, 232, 220), (222, 224, 222), (206, 218, 232)])
    return rays_of(m, colour, (246, 246, 242), 0.7, 2), rounded(m, 0.16)


def paint_caudal(m):
    """Grey-brown and dusky between pale rays, with a bluish white edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.7, 0.9], [(160, 144, 116), (142, 138, 124), (124, 132, 134), (118, 134, 144)])
    colour = rays_of(m, colour, (164, 164, 150), 0.50, 0.50)
    colour = mix(colour, (208, 226, 244), 0.92 * step(0.905, 0.935, m.along))
    rim = np.minimum(m.position, 1 - m.position)
    return mix(colour, (196, 214, 232), 0.80 * (rim < 0.035)), rounded(m, 0.02)


def paint_pectoral(m):
    """Olive grey at the foot, bluish grey between pale rays, a white scalloped edge."""
    colour = ramp(m.along, [0.0, 0.18, 0.5, 0.9], [(224, 212, 188), (178, 168, 144), (140, 146, 144), (148, 162, 176)])
    colour = rays_of(m, colour, (214, 212, 198), 0.70, 0.55, 0.008)
    colour = mix(colour, (222, 232, 246), 0.88 * step(0.90, 0.93, m.along))
    notch = np.interp(m.position, [0.0, 0.5, 1.0], [0.03, 0.06, 0.12])
    return colour, m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across))


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(226, 218, 204), (208, 208, 204), (200, 212, 226)])
    return rays_of(m, colour, (232, 232, 226), 0.6, 0.6, 0.008), rounded(m, 0.14)


FIN_PAINTERS = {"dorsal_1": paint_flag, "dorsal_2": paint_dorsal, "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    for name, painter in (("skin", paint_skin), ("jaw", lambda mask, attrs: paint_jaw(attrs))):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(mask, attrs)[mask]
        alpha |= mask
    px, py = LAYOUT["mouth"]
    depth = np.linspace(0, 1, DEPTHS)[:, None] * np.ones(PATCH)
    colour[py:py + DEPTHS, px:px + PATCH] = ramp(depth, [0.0, 0.12, 0.40, 0.62, 1.0], [(222, 196, 180), (206, 164, 152), (128, 78, 74), (66, 36, 38), (30, 16, 20)])
    alpha[py:py + DEPTHS, px:px + PATCH] = True
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (142, 112, 92), True
    mask, attrs = paintkit.bake(faces, "spine", WIDTH, HEIGHT)
    colour[mask], alpha[mask] = ramp(attrs[..., 0], [0.0, 0.45, 1.0], [(142, 118, 88), (176, 154, 120), (232, 220, 194)])[mask], True
    colour, alpha = paintkit.bleed(colour, alpha, 3)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        ys, xs = np.nonzero(mask)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        mask, p, q = mask[box], attrs[box][..., 0], attrs[box][..., 1]
        fin_colour, fin_alpha = painter(paintkit.FinMap(p, q, parts[name].rays))
        colour[box][mask], alpha[box][mask] = fin_colour[mask], fin_alpha[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Lying in wait: only the breath moves the jaw, the fans stir a little and the black flag twitches once.
    idle = animkit.Clip(3.6, 36)
    breath = lambda phase: max(0.0, animkit.sine(phase, 1)) ** 1.5
    twitch = lambda phase: np.sin(np.pi * (phase - 0.62) / 0.16) ** 2 * (0.62 < phase < 0.78)
    idle.rotate("jaw", lambda phase: (2.0 * breath(phase), 0, 0))
    for side, sign in (("right", 1), ("left", -1)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * 2.0 * animkit.sine(phase, 1, 60), s * 2.0 * breath(phase)))
    idle.rotate("dorsal_fin_1", lambda phase: (8 * twitch(phase), 0, 0))
    clips["idle"] = idle

    # Swimming low over the ground: the heavy head hardly turns, the tail does the work, the fans carry the fish.
    swim = animkit.Clip(1.0, 24)
    animkit.yaw_wave(swim, [("body", -3.0, 0), ("rear", 8.0, 50), ("tail", 13.0, 105), ("caudal_fin", 15.0, 160)], 2)
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, s * (12 + 5 * animkit.sine(phase, 1)), s * (-10 + 7 * animkit.sine(phase, 1, 90))))
        swim.hold(f"pelvic_{side}", "rotation", (0, sign * 24, 0))
    swim.track("root", "position", lambda phase: (0, 0.30 + 0.03 * animkit.sine(phase, 1, 40), 0))
    clips["swim"] = swim

    # Fleeing: six hard beats a second, pectorals pressed to the body, dorsal fins folded.
    dart = animkit.Clip(0.167, 12)
    animkit.yaw_wave(dart, [("body", -5.0, 0), ("rear", 13.0, 50), ("tail", 19.0, 105), ("caudal_fin", 20.0, 160)])
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (0, sign * 30, sign * -40))
        dart.hold(f"pectoral_{side}", "scale", (0.80, 0.80, 1))
        dart.hold(f"pelvic_{side}", "rotation", (0, sign * 38, 0))
    for bone in ("dorsal_fin_1", *LONG_BONES["dorsal_2"]):
        dart.hold(bone, "scale", (1, 0.55, 1))
    dart.hold("root", "position", (0, 0.30, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two bursts in which head and tail lift and slap back, then a pause, gasping.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, 0.07 + 0.24 * max(0.0, -curl(phase)), 0))
    for bone, degrees in (("body", 6), ("rear", -17), ("tail", -21), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (5 + 11 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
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
    parser.add_argument("--layout", action="store_true", help="write a picture of the layout instead of the painted texture")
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
