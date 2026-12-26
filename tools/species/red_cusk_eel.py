"""Red cusk-eel, congrio colorado (Genypterus chilensis): model, texture and animations.

    python tools/species/red_cusk_eel.py            writes the three asset files
    python tools/species/red_cusk_eel.py --layout   writes a texture that shows the layout instead

An adult of 90 cm total length at real size: 16 units to the block, so 14.4 units from the snout to the tip of the
tail. Lengths below are `d`, units behind the snout; heights are `h`, units above the line y = AXIS. Proportions are
measured from photographs: head 20 % of the length, greatest depth 13.5 %, eye a little over a tenth of the head and above
the middle of the long mouth, pectoral fin a broad paddle of 8.5 %. The dorsal fin begins above the pectoral, the anal fin at
47 %; both run as one low hem round the pointed tail. The pelvic fins are two forked threads under the chin, with
which the fish feels its way over the bottom.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "red_cusk_eel"
WIDTH, HEIGHT = 512, 256
DENSITY = 43        # texels per unit: a texel is about 1.5 mm of fish
EYE_DENSITY = 80
LENGTH = 14.4
AXIS = 1.06         # the fish lies on the bottom


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the flesh behind the gill cover: height of back and belly, half width. Thick in front, tapering evenly.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.50, 0.735, -0.910, 0.760),
    (3.30, 0.830, -0.975, 0.785),
    (4.30, 0.900, -1.020, 0.800),
    (5.50, 0.900, -1.015, 0.775),
    (6.65, 0.840, -0.955, 0.705),
    (7.70, 0.770, -0.880, 0.615),
    (8.70, 0.690, -0.800, 0.520),
    (9.70, 0.610, -0.720, 0.425),
    (10.60, 0.530, -0.640, 0.345),
    (11.50, 0.440, -0.555, 0.270),
    (12.25, 0.355, -0.475, 0.205),
    (13.00, 0.265, -0.390, 0.145),
    (14.40, 0.050, -0.180, 0.020),
])
JOINTS = (5.50, 7.70, 9.70, 11.50, 13.00)      # body | trunk | rear | rear_2 | tail | tip
CHAIN = ("body", "trunk", "rear", "rear_2", "tail", "caudal_fin")
NECK = 3.0                                     # where the body turns
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back.
BODY_SHAPE = np.array([(0.37, 0.034), (0.69, 0.130), (0.91, 0.285), (1.00, 0.490), (0.955, 0.695), (0.76, 0.870), (0.41, 0.972)])
TAIL_SHAPE = np.array([(0.36, 0.045), (0.67, 0.160), (0.90, 0.315), (1.00, 0.495), (0.920, 0.680), (0.69, 0.850), (0.37, 0.962)])
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height h of every point. Rings 0 to 3 are the upper jaw, which overhangs
# the lower one. Between the points 3 and 4 of the rings 2 and 3 lies the flat that carries the eye.
HEAD = [
    # tip of the snout: broad and blunt from above
    [(0.000, 0.000, 0.020), (0.006, 0.115, 0.014), (0.034, 0.205, -0.014), (0.070, 0.258, -0.075), (0.095, 0.282, -0.170), (0.098, 0.272, -0.270),
     (0.080, 0.180, -0.262), (0.060, 0.090, -0.258), (0.050, 0.000, -0.258)],
    [(0.240, 0.000, 0.176), (0.240, 0.155, 0.169), (0.245, 0.285, 0.134), (0.250, 0.372, 0.050), (0.255, 0.418, -0.115), (0.255, 0.412, -0.295),
     (0.250, 0.275, -0.272), (0.250, 0.138, -0.260), (0.250, 0.000, -0.260)],
    # front and rear edge of the eye
    [(0.560, 0.000, 0.296), (0.560, 0.172, 0.290), (0.560, 0.318, 0.258), (0.560, 0.412, 0.192), (0.560, 0.536, -0.112), (0.560, 0.544, -0.352),
     (0.560, 0.365, -0.318), (0.560, 0.182, -0.302), (0.560, 0.000, -0.302)],
    [(1.080, 0.000, 0.450), (1.080, 0.208, 0.442), (1.080, 0.385, 0.405), (1.080, 0.498, 0.332), (1.080, 0.645, -0.125), (1.080, 0.662, -0.462),
     (1.080, 0.445, -0.415), (1.080, 0.222, -0.395), (1.080, 0.000, -0.395)],
    # corner of the mouth: the last points are the throat
    [(1.360, 0.000, 0.522), (1.360, 0.225, 0.513), (1.360, 0.420, 0.470), (1.360, 0.558, 0.368), (1.360, 0.692, -0.105), (1.360, 0.700, -0.515),
     (1.360, 0.615, -0.665), (1.360, 0.385, -0.755), (1.360, 0.000, -0.785)],
    # the swollen cheek, then the edge of the preopercle, sweeping forward to the throat
    [(1.780, 0.000, 0.608), (1.780, 0.252, 0.597), (1.785, 0.480, 0.546), (1.800, 0.645, 0.420), (1.820, 0.788, -0.080), (1.790, 0.785, -0.480),
     (1.740, 0.655, -0.715), (1.700, 0.382, -0.820), (1.680, 0.000, -0.850)],
    [(2.060, 0.000, 0.660), (2.065, 0.262, 0.648), (2.090, 0.505, 0.594), (2.130, 0.680, 0.452), (2.170, 0.812, -0.050), (2.130, 0.798, -0.470),
     (2.030, 0.655, -0.735), (1.920, 0.375, -0.846), (1.860, 0.000, -0.872)],
    # a dip behind it
    [(2.190, 0.000, 0.684), (2.195, 0.264, 0.672), (2.220, 0.502, 0.612), (2.260, 0.664, 0.462), (2.300, 0.784, -0.045), (2.260, 0.770, -0.460),
     (2.160, 0.638, -0.730), (2.050, 0.370, -0.852), (1.990, 0.000, -0.882)],
    # rear edge of the gill cover, rounded
    [(2.480, 0.000, 0.732), (2.500, 0.280, 0.720), (2.580, 0.548, 0.650), (2.740, 0.745, 0.475), (2.900, 0.848, -0.030), (2.870, 0.832, -0.430),
     (2.710, 0.685, -0.715), (2.470, 0.392, -0.880), (2.280, 0.000, -0.905)],
]
STEP = (0.0, 0.0, 0.030, 0.060, 0.080, 0.078, 0.060, 0.022, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the cleft of the mouth, slanting up to the tip."""
    return np.interp(d, [0.098, 0.255, 0.56, 1.08, 1.36, 1.44], [-0.270, -0.295, -0.352, -0.462, -0.525, -0.545])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), AXIS + top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, AXIS + h, z(d)) for d, x, h in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), -0.008 * (np.array(STEP) > 0)], axis=1)
    between = (BODY_SHAPE + TAIL_SHAPE) / 2
    # the flesh ends in a point on the middle of the hem
    end = section(JOINTS[4], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS - 0.065 + (end[:, 1] - AXIS + 0.065) * (0.80, 0.78, 0.66, 0.40, 0.0, 0.40, 0.66, 0.78, 0.80)
    end[:, 2] += (0.10, 0.20, 0.42, 0.72, 0.98, 0.72, 0.42, 0.20, 0.10)
    return [
        *head,
        shoulder,
        section([3.36, 3.36, 3.40, 3.46, 3.54, 3.50, 3.38, 3.24, 3.18], BODY_SHAPE),
        section(4.40, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(6.65, BODY_SHAPE),
        section(JOINTS[1], between),
        section(JOINTS[1], between),        # once more: here the second strip of the texture begins
        section(8.70, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        section(10.60, TAIL_SHAPE),
        section(JOINTS[3], TAIL_SHAPE),
        section(12.25, TAIL_SHAPE),
        section(JOINTS[4], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, GILL_RING = 4, 8
FIRST = {"trunk": 12, "rear": 15, "rear_2": 17, "tail": 19, "caudal_fin": 21}   # first ring of each bone behind the body
SECOND_STRIP = 15
EYE = dict(d=0.825, h=0.068, radius=0.182)
EYE_RIM = 1.14  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Height of the hem above the back and below the belly, as far as the last joint; the tip is one sheet of its own.
HEM = {"dorsal": ([3.95, 4.15, 4.50, 5.20, 7.00, 9.70, 13.00], [0.0, 0.085, 0.150, 0.200, 0.235, 0.265, 0.270]),
       "anal": ([6.75, 6.95, 7.30, 7.90, 9.70, 13.00], [0.0, 0.080, 0.150, 0.190, 0.225, 0.240])}
HEM_ROOM = 0.33     # height of its strip on the texture
HEM_ROOT = 0.09     # how deep it stands in the flesh
HEM_CUT = JOINTS[2] # behind this joint it goes on in a second strip of the texture
# Outline of the tip: d, height of its upper and lower edge.
TIP = Profile(("top", "bot"), [(13.00, 0.535, -0.630), (13.45, 0.465, -0.570), (13.80, 0.375, -0.485), (14.08, 0.260, -0.375), (14.28, 0.130, -0.250), (14.38, 0.010, -0.135), (14.40, -0.060, -0.065)])
TIP_SHEET = [(13.00, 0.570, -0.665), (13.75, 0.450, -0.560), (14.42, 0.110, -0.235)]

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "skin_2": (2, 132), "dorsal_1": (2, 233), "dorsal_2": (280, 152), "anal_1": (280, 172), "anal_2": (280, 192), "caudal": (440, 176),
          "jaw": (344, -16), "palate": (344, 53), "floor": (344, 86), "pectoral": (412, 2), "eye": (412, 48), "thread": (480, 2), "gills": (494, 2)}
PATCH = 6   # side of the plain patch for the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


class Sheet(Fin):
    """A fin whose sheet follows its rounded outline closely, instead of being pushed out along the rays."""

    def __init__(self, rays, columns, pad=0.030, embed=0.05):
        super().__init__(rays, columns, pad, embed)
        tip = self.rays[:, 1]
        way = np.gradient(tip, axis=0)
        normal = np.stack([-way[:, 1], way[:, 0]], axis=1) / np.linalg.norm(way, axis=1, keepdims=True)
        middle = len(tip) // 2
        if np.dot(normal[middle], tip[middle] - self.rays[middle, 0]) < 0:
            normal = -normal
        outer = tip + pad * normal
        outer[0] -= pad * self._unit(tip[1] - tip[0])
        outer[-1] += pad * self._unit(tip[-1] - tip[-2])
        for _ in range(20):
            for a, b in zip(self.columns, self.columns[1:]):
                away = np.array([-(outer[b] - outer[a])[1], (outer[b] - outer[a])[0]])
                away *= np.sign(np.dot(away, normal[a] + normal[b])) / np.linalg.norm(away)
                over = max(0.0, max(np.dot(tip[i] - outer[a], away) for i in range(a, b + 1)) + 0.8 * pad)
                outer[a] += over * normal[a]
                outer[b] += over * normal[b]
        self.outer = outer
        every = np.concatenate([self.inner[self.columns], outer[self.columns]])
        self.low, self.high = every.min(axis=0), every.max(axis=0)


def pectoral_fin():
    """A broad, rounded paddle on a fleshy root. p runs along the fin, q across it, the upper edge at +q."""
    tips = along_contour([(0.62, 0.345), (0.90, 0.355), (1.10, 0.290), (1.22, 0.150), (1.25, -0.020), (1.19, -0.190), (1.04, -0.320), (0.82, -0.385), (0.58, -0.375), (0.40, -0.320)], 15)
    return Sheet([((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.20, -0.20, 15), tips)], [0, 3, 7, 11, 14], embed=0.13)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Plane of the right pectoral fin: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.770, AXIS - 0.200, z(2.98)])
PECTORAL_ALONG = unit([0.40, -0.10, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.36, 1, 0]), PECTORAL_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.110, 0.140, -0.278, -0.430), (0.190, 0.285, -0.284, -0.520), (0.480, 0.435, -0.332, -0.632), (0.920, 0.575, -0.422, -0.735), (1.460, 0.688, -0.532, -0.835)]
# The right pelvic fin, a thread that forks near its root and trails over the ground: d, x, h and thickness.
THREAD_ROOT, THREAD_FORK = (0.560, 0.075, -0.600, 0.044), (0.640, 0.150, -0.815, 0.038)
THREAD_LONG = [(1.000, 0.265, -0.935, 0.032), (1.620, 0.340, -1.020, 0.0)]
THREAD_SHORT = [(0.950, 0.120, -1.030, 0.0)]


def hem_height(fold, d):
    return np.interp(d, *HEM[fold])


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(NECK)))
    for parent, name, joint in zip(CHAIN, CHAIN[1:], JOINTS):
        model.bone(name, parent, (0.0, AXIS + float((top(joint) + bot(joint)) / 2), z(joint)))
    jaw = model.bone("jaw", "body", (0, AXIS - 0.50, z(1.36)))
    for side, sign in (("left", -1), ("right", 1)):
        model.bone(f"pectoral_{side}", "body", PECTORAL_ORIGIN * (sign, 1, 1))
        # The threads hang on the chin, so they move with the lower jaw.
        model.bone(f"pelvic_{side}", "jaw", (sign * THREAD_ROOT[1], AXIS + THREAD_ROOT[2], z(THREAD_ROOT[0])))

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The skin lies on the texture in two strips, the hind one below the front one.
    front, hind = np.concatenate(loft.flat[:SECOND_STRIP]).min(axis=0), np.concatenate(loft.flat[SECOND_STRIP:]).min(axis=0)
    corner = np.array(LAYOUT["skin"]) - front
    shift = np.array(LAYOUT["skin_2"]) - hind - corner
    loft.flat = [flat + shift * (i >= SECOND_STRIP) for i, flat in enumerate(loft.flat)]

    def gills():
        x, y = LAYOUT["gills"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)]

    def inside_mouth(mesh, name, points, side, outward):
        """Palate and floor of the mouth, painted as seen from below or above; both halves show the same texels."""
        x, y = LAYOUT[name]
        mesh.add(points, [(x + 1 + (p[2] - z(0)) * DENSITY, y + 1 + abs(p[0]) * DENSITY) for p in points], outward=outward, island=name,
                 attrs=[(abs(p[0]), p[1] - AXIS, p[2] - z(0)) for p in points], mirrored=side < 0)

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads(segments=[i for i in range(len(loft.rings) - 1) if i != SECOND_STRIP - 1]):
        mesh = model.mesh(max((first, name) for name, first in {"body": 0, **FIRST}.items() if first <= i)[1])
        if i < MOUTH_RING and k >= LIP:     # palate and back of the mouth
            inside_mouth(mesh, "palate", points, side, (0, -1, -0.3))
        elif i == GILL_RING:                # the edge of the gill cover
            mesh.add(points, gills(), outward=(0, 0, 1), island="gills")
        else:
            skin(mesh, points, flat, attrs, side, axis(i, points))

    # Front of the snout.
    tip = loft.rings[0]
    for side in (1, -1):
        for corners in ((0, 1, 7, 8), (1, 2, 6, 7), (2, 3, 4, 5), (2, 5, 6)):
            body.add([tip[j] * (side, 1, 1) for j in corners], [loft.flat[0][min(j, LIP)] + corner + (2, 0) for j in corners], outward=(0, 0, -1),
                     island="skin", attrs=[(*tip[j], j, 0, loft.girth[0][j]) for j in corners], mirrored=True)

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the joint bends, so it
    # reaches further forward the wider the body is. It shows the skin behind the joint, mirrored.
    for name, index in FIRST.items():
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 + 0.40 * ring[:, 0].max()
        inner = (ring - centre) * (0.86, 0.94, 1) + centre - (0, 0, reach)
        around = range(POINTS) if index < FIRST["tail"] else (0, 2, 3, 4, 5, 6, 8)   # the slim tail needs fewer
        for k, m in zip(around, list(around)[1:]):
            uvs = [loft.flat[index][k] + (reach * DENSITY, 0), loft.flat[index][k], loft.flat[index][m], loft.flat[index][m] + (reach * DENSITY, 0)]
            for side in (1, -1):
                skin(model.mesh(name), [p * (side, 1, 1) for p in (inner[k], ring[k], ring[m], inner[m])], uvs, None, side, centre, borrowed=True)

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, lip, chin = lip - chin, AXIS + lip, AXIS + chin
        sweep = 0.07 if d < 0.15 else 0.035 if d < 0.2 else 0.0
        return [(0, lip - 0.020, z(d)), (w, lip, z(d + sweep)), (1.0 * w, chin + 0.55 * depth, z(d + sweep)), (0.72 * w, chin + 0.15 * depth, z(d + 0.5 * sweep)), (0, chin, z(d))]
    chin = Loft([jaw_ring(*ring) for ring in JAW], DENSITY, anchor=1)
    chin_corner = np.array(LAYOUT["jaw"]) - chin.bounds()[0]
    for i, k, side, points, flat, attrs in chin.quads():
        if k == 0:
            inside_mouth(jaw, "floor", points, side, (0, 1, 0))
        else:
            jaw.add(points, [uv + chin_corner for uv in flat], inside=(0, AXIS + float(np.mean([JAW[i][2:], JAW[i + 1][2:]])), np.mean([p[2] for p in points])),
                    island="jaw", attrs=attrs, mirrored=side < 0)
    for side in (1, -1):
        for corners in ([0, 1, 2], [0, 2, 3, 4]):
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [(chin.flat[0][0][0] + 4, chin.flat[0][1][1] + max(0, chin.rings[0][1][1] - chin.rings[0][j][1]) * DENSITY + 0.5) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

    # The pelvic fins: three-sided threads, so that they are seen from every side. All show one short strip of texture.
    tx, ty = LAYOUT["thread"]

    def thread(mesh, a, b, first, last, side):
        loops = []
        for d, x, h, r in (a, b):
            loops.append([np.array([x + r * np.cos(t), AXIS + h + 0.6 * r * np.sin(t), z(d) + 0.6 * r * np.sin(t)]) * (side, 1, 1) for t in np.radians((90, 210, 330))])
        middle = np.mean(loops[0] + loops[1], axis=0)
        for j in range(3):
            m = (j + 1) % 3
            v0, v1 = ty + 1 + 30 * first, ty + 1 + 30 * last
            mesh.add([loops[0][j], loops[0][m], loops[1][m], loops[1][j]], [(tx + 1, v0), (tx + 5, v0), (tx + 5, v1), (tx + 1, v1)], inside=middle,
                     island="thread", attrs=[(first,), (first,), (last,), (last,)], mirrored=True)

    for name, side in (("right", 1), ("left", -1)):
        mesh = model.mesh(f"pelvic_{name}")
        thread(mesh, THREAD_ROOT, THREAD_FORK, 0.0, 0.25, side)
        thread(mesh, THREAD_FORK, THREAD_LONG[0], 0.25, 0.55, side)
        thread(mesh, THREAD_LONG[0], THREAD_LONG[1], 0.55, 1.0, side)
        thread(mesh, THREAD_FORK, THREAD_SHORT[0], 0.40, 1.0, side)

    # Eyes: a low eight-sided dome on the flat under the edge of the skull, looking where that face looks.
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((2, 3), (3, 3), (3, 4), (2, 4))])
    if normal[0] < 0:
        normal = -normal
    spot = np.array([0.0, AXIS + EYE["h"], z(EYE["d"])])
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
    inner = [eye_point(EYE["radius"] * 0.70, a, 0.050) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    pectoral = pectoral_fin()
    for side in ("right", "left"):
        pectoral.add_to(model.mesh(f"pectoral_{side}"), PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS, DENSITY, LAYOUT["pectoral"], "pectoral", outward=(1, 0.2, 0),
                        mirror=side == "left", mirrored=side == "left")

    # The hem on back and belly, piece by piece with the bones. The pieces meet on the axes about which the joints turn, so they
    # stay together however far the fish bends; their pivots lie at one height, so that they also do when the hem is folded.
    ends = (0, *JOINTS)
    for fold, sign, edge in (("dorsal", 1, top), ("anal", -1, bot)):
        begin, count = HEM[fold][0][0], 0
        for index, parent in enumerate(CHAIN[:5]):
            low, high = max(ends[index], begin), ends[index + 1]
            if low >= high:
                continue
            count += 1
            name = f"dorsal_fin_{count}" if sign > 0 else "anal_fin" if count == 1 else f"anal_fin_{count}"
            mesh = model.bone(name, parent, (0, AXIS + float(edge(12.0)), z(low)))
            places = [low, HEM[fold][0][3], high] if low == begin else [low, high]
            island = f"{fold}_{2 if low >= HEM_CUT else 1}"
            x, y = LAYOUT[island]
            start = HEM_CUT if low >= HEM_CUT else begin
            for a, b in zip(places, places[1:]):
                quad = [(a, -HEM_ROOT), (b, -HEM_ROOT), (b, float(hem_height(fold, b)) + 0.03), (a, max(0.09, float(hem_height(fold, a)) + 0.03))]
                mesh.add([(0, AXIS + float(edge(d)) + sign * h, z(d)) for d, h in quad], [(x + 1 + (d - start) * DENSITY, y + 1 + (HEM_ROOM - h) * DENSITY) for d, h in quad],
                         outward=(-1, 0, 0), island=island, attrs=quad)
    x, y = LAYOUT["caudal"]
    for (a, a_top, a_bot), (b, b_top, b_bot) in zip(TIP_SHEET, TIP_SHEET[1:]):
        quad = [(a, a_bot), (b, b_bot), (b, b_top), (a, a_top)]
        model.mesh("caudal_fin").add([(0, AXIS + h, z(d)) for d, h in quad], [(x + 1 + (d - JOINTS[-1]) * DENSITY, y + 1 + (TIP_SHEET[0][1] - h) * DENSITY) for d, h in quad],
                                     outward=(-1, 0, 0), island="caudal", attrs=quad)

    model.add_far(loft, corner, {"body": (0, FIRST["trunk"]), "trunk": (FIRST["trunk"], SECOND_STRIP - 1), "rear": (SECOND_STRIP, FIRST["rear_2"]), "rear_2": (FIRST["rear_2"], FIRST["tail"]),
                                 "tail": (FIRST["tail"], FIRST["caudal_fin"]), "caudal_fin": (FIRST["caudal_fin"], len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw", "pelvic_left", "pelvic_right"), tolerance=0.0070)
    return model, pectoral


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

BLACK, BACK, FLANK, LOW = (50, 32, 30), (70, 43, 38), (112, 66, 54), (170, 96, 68)
SALMON, ORANGE, RED = (255, 142, 86), (255, 116, 62), (236, 74, 44)
CREAM = (222, 190, 152)
FIN_DARK, FIN_RED = (46, 27, 29), (112, 48, 42)


def border(d):
    """Share of the girth at which the dark of the side gives way to the orange below."""
    return np.interp(d, [0.0, 1.3, 1.8, 2.4, 2.9, 3.6, 5.0, 6.8, 8.5, 10.5, 12.0, 13.2], [0.60, 0.55, 0.50, 0.50, 0.54, 0.59, 0.62, 0.66, 0.74, 0.82, 0.92, 1.10])


def worms(u, v, seed):
    """Short, winding strokes: ridges of a noise, cut into pieces by a second one."""
    ridge = np.abs(0.75 * noise(u, v, seed) + 0.25 * noise(u * 2.3, v * 2.3, seed + 1) - 0.5)
    return ridge + 0.34 * step(0.60, 0.25, noise(u * 1.15 + 7, v * 1.15, seed + 2))


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - AXIS
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    # The upper jaw has no throat below it, so its own girth says nothing: it takes that of the ring behind the mouth.
    t = np.where(ring < MOUTH_RING, np.interp(k, np.arange(POINTS), Loft.share(np.array([(px, ph) for _, px, ph in HEAD[MOUTH_RING]]))), t)

    edge = border(d) + 0.050 * (noise(d * 2.2, t * 6, 1) - 0.5) + 0.050 * (noise(d * 7, t * 16, 2) - 0.5)
    down = t / edge
    colour = ramp(down, [0.0, 0.18, 0.45, 0.75, 0.96], [BLACK, BACK, (86, 53, 45), FLANK, LOW])
    colour = mix(colour, (120, 66, 48), 0.38 * step(0.50, 0.75, noise(d * 1.7, t * 5, 3)) * step(0.15, 0.5, down))      # rusty clouds
    colour = mix(colour, (44, 30, 30), 0.35 * step(0.55, 0.78, noise(d * 2.0 + 9, t * 6, 5)))
    below = step(0.94, 1.12, down)
    belly = ramp((t - edge) / np.maximum(1 - edge, 0.05), [0.0, 0.50, 1.0], [ORANGE, SALMON, (246, 160, 114)])
    belly = mix(belly, RED, 0.40 * step(0.52, 0.78, noise(d * 1.8 + 4, t * 7, 6)) * step(1.6, 1.0, down))
    colour = mix(colour, belly, below)

    # Pale flecks and winding strokes: closest on the flank behind the pectoral fin, few on the back and none on the head and tail.
    much = np.interp(d, [2.9, 3.4, 4.5, 8.0, 10.5, 12.5], [0.0, 0.55, 1.0, 1.0, 0.75, 0.0]) * np.interp(down, [0.12, 0.20, 0.40, 0.65, 0.95, 1.10], [0.0, 0.45, 0.80, 1.0, 1.0, 0.0])
    round_ = t * 1.55 * (OUTLINE("w", d) + (top(d) - bot(d)) / 2)       # the way from the middle of the back, in units
    strokes = worms(d * 6.6, round_ * 6.6, 14) < 0.105 * much * (0.55 + 0.9 * noise(d * 1.6, t * 5, 12))
    colour = mix(colour, CREAM, 0.72 * strokes)

    # Smooth, slimy skin: a fine grain and a wet sheen along the shoulder. Low on the flank it brightens, because the
    # game leaves every face that looks down in the dark.
    colour *= (1 + 0.08 * (noise(d * 4, t * 12, 9) - 0.5) + 0.035 * (paintkit.cell_random(xs // 2, ys // 2, 6) - 0.5))[..., None]
    colour = mix(colour, (150, 128, 126), 0.13 * step(0.10, 0.0, np.abs(t - 0.235)) * step(1.0, 1.5, d))
    colour *= np.interp(k, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [0.92, 0.98, 1.02, 1.05, 1.07, 1.08, 1.08, 1.04, 1.02])[..., None]
    # The lateral line: a faint groove, high on the side, that is lost on the tail.
    seam = np.abs(h - np.interp(d, [2.9, 3.6, 5.5, 8.0, 11.0], [0.40, 0.42, 0.36, 0.20, 0.04]))
    colour *= (1 - 0.20 * step(0.030, 0.012, seam) * step(2.9, 3.2, d) * step(11.0, 9.0, d))[..., None]

    # Where fins stand on the body, and the end of the tail, dark all round.
    colour = mix(colour, FIN_DARK, 0.45 * step(0.05, 0.01, t) * step(3.9, 4.3, d))
    colour = mix(colour, FIN_RED, 0.55 * step(0.07, 0.01, 1 - t) * step(6.8, 7.3, d))
    colour = mix(colour, (66, 38, 36), 0.80 * step(11.4, 13.4, d + 0.5 * (noise(d * 3, h * 5, 8) - 0.5)))
    colour = mix(colour, (96, 50, 42), 0.45 * step(1.0, 0.6, np.hypot((d - 3.05) / 0.22, (h + 0.20) / 0.27)))      # root of the pectoral fin
    # Shadow and pale membrane behind the gill cover.
    behind = np.where(ring > GILL_RING, ring - (GILL_RING + 1), 9.0)
    colour = mix(colour, SALMON, 0.40 * step(0.34, 0.16, behind) * step(3.2, 4.0, k) * step(7.5, 6.8, k))
    colour *= (1 - 0.45 * step(0.12, 0.02, behind) * step(1.4, 2.4, k) * step(7.8, 6.8, k))[..., None]

    return np.where((ring <= GILL_RING)[..., None], paint_head(colour, h, d, k, ring, t, down), colour)


# Edge of the preopercle, a shallow bent crease.
PREOPERCLE_EDGE = [(2.10, 0.36), (2.22, 0.16), (2.24, -0.10), (2.16, -0.44), (2.02, -0.70)]


def paint_head(colour, h, d, k, ring, t, down):
    """Dark crown and snout without flecks, orange cheek, red lips."""
    side = k > 1.5
    head = colour.copy()
    # the lower cheek glows through the dark in soft patches
    head = mix(head, (190, 96, 62), 0.50 * step(0.60, 0.92, down) * step(1.2, 0.95, down) * step(1.0, 1.5, d) * step(0.35, 0.65, noise(d * 3.4, h * 4.2, 31)))
    away, _ = paintkit.polyline_distance(d, h, PREOPERCLE_EDGE)
    head *= (1 - 0.20 * step(0.075, 0.015, away) * side)[..., None]
    # rear edge of the gill cover: a dark crease, then a pale membrane
    head *= (1 - 0.24 * step(0.10, 0.03, np.abs(ring - (GILL_RING - 0.19))) * step(2.0, 2.8, k) * step(7.4, 6.6, k))[..., None]
    head = mix(head, (222, 138, 106), 0.50 * step(GILL_RING - 0.12, GILL_RING - 0.06, ring) * step(2.6, 3.4, k) * step(7.6, 6.8, k))

    # The upper jaw: a thick red lip under a dark fold; the broad end of the jaw bone reaches behind the eye.
    cleft = mouth(d)
    lip = np.interp(d, [0.09, 0.30, 0.80, 1.30, 1.45], [0.075, 0.090, 0.110, 0.120, 0.080])
    upper = (k > 2.4) & (d < 1.46)
    head = mix(head, (142, 74, 56), 0.65 * step(lip + 0.19, lip + 0.04, h - cleft) * upper * step(0.45, 0.9, d))
    head = mix(head, (240, 92, 54), 0.96 * (h < cleft + lip) * (h > cleft - 0.03) * upper)
    head = mix(head, (250, 136, 92), 0.45 * (np.abs(h - cleft - 0.60 * lip) < 0.020) * upper)
    head = mix(head, (58, 26, 26), 0.55 * (np.abs(h - cleft - lip - 0.014) < 0.015) * upper * (d > 0.14))
    head = mix(head, (58, 18, 20), 0.85 * (h < cleft + 0.016) * (h > cleft - 0.020) * (d < 1.44) * (d > 0.12) * (k > 4))
    # the fold behind the corner of the mouth
    fold = paintkit.polyline_distance(d, h, [(1.40, -0.26), (1.485, -0.42), (1.46, -0.60)])[0]
    head = mix(head, (76, 34, 32), 0.55 * step(0.034, 0.012, fold) * (ring > MOUTH_RING - 0.6))

    # The eye lies in a dark ring. Nostrils: the front one a pale-rimmed pore, the hind one a slit before the eye.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    head = mix(head, (34, 24, 26), 0.55 * step(1.45, 1.18, socket) * side)
    for at_d, at_h, light in ((0.265, -0.020, True), (0.545, 0.115, False)):
        spot = np.maximum(np.abs(d - at_d), np.abs(h - at_h))
        head = mix(head, (170, 110, 92), 0.60 * light * (spot < 0.040) * side)
        head = mix(head, (22, 14, 16), 0.90 * (spot < 0.0165) * side)
    return head


def paint_jaw(attrs):
    """A thick red lip over an orange chin."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.55, 1.80, 2.1, 3.0, 4.0], [(250, 98, 56), (252, 108, 62), (206, 84, 56), (246, 138, 92), (248, 156, 110), (248, 170, 126)])
    colour = mix(colour, (240, 134, 94), 0.50 * (np.abs(k - 1.28) < 0.13))
    colour = mix(colour, (206, 84, 56), 0.65 * step(0.50, 0.15, d) * step(3.6, 2.2, k) * (k > 1.65))
    colour = mix(colour, (176, 82, 60), 0.35 * step(0.50, 0.75, noise(d * 4.0, k * 1.8, 33)) * (k > 1.7))
    colour *= (1 + 0.06 * (noise(d * 9, k * 4, 7) - 0.5))[..., None]
    colour *= np.interp(d, [0.16, 0.24], [0.74, 1.0])[..., None]       # the tip looks ahead, into the light
    return mix(colour, (64, 20, 22), 0.75 * (k < 1.12))


def paint_palate(attrs):
    """Red flesh behind a row of small teeth, growing dark towards the gullet."""
    x, d = attrs[..., 0], attrs[..., 2]
    colour = ramp(d, [0.10, 0.50, 0.90, 1.20, 1.36], [(226, 138, 116), (212, 112, 96), (170, 74, 68), (98, 38, 38), (54, 22, 24)])
    rim = np.interp(d, [0.05, 0.098, 0.255, 0.56, 1.08, 1.36], [0.12, 0.272, 0.412, 0.544, 0.662, 0.700]) - x
    colour = mix(colour, (246, 232, 214), 0.75 * (rim < 0.095) * (rim > 0.045) * (np.floor(d * DENSITY) % 3 == 0) * (d < 1.15))
    return mix(colour, (222, 92, 58), 0.90 * (rim < 0.045))     # the lip


def paint_floor(attrs):
    """A pale tongue on the darker floor of the lower jaw, teeth along the rim."""
    x, d = attrs[..., 0], attrs[..., 2]
    colour = ramp(d, [0.10, 0.50, 1.00, 1.44], [(218, 128, 106), (206, 108, 92), (150, 62, 58), (66, 26, 28)])
    colour = mix(colour, (236, 170, 150), 0.75 * step(1.05, 0.80, np.hypot((d - 0.82) / 0.42, x / 0.22)))
    rim = np.interp(d, [0.11, 0.18, 0.225, 0.48, 0.92, 1.44], [0.0, 0.14, 0.285, 0.435, 0.575, 0.676]) - x
    colour = mix(colour, (246, 232, 214), 0.75 * (rim < 0.105) * (rim > 0.055) * (np.floor(d * DENSITY) % 3 == 1) * (d < 1.20) * (d > 0.24))
    return mix(colour, (226, 96, 60), 0.92 * (rim < 0.055))


def paint_eye(attrs):
    """A silvery iris, golden towards the pupil, which is large and shines blue."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(196, 186, 176), (176, 164, 156), (132, 120, 120)])
    colour = np.where((radius < 0.72)[..., None], (214, 190, 150), colour)
    colour = np.where((radius < 0.62)[..., None], ramp(np.hypot(a - 0.05, b + 0.10), [0.0, 0.30, 0.62], [(44, 58, 104), (26, 34, 66), (12, 13, 26)]), colour)
    colour = np.where((radius > 0.93)[..., None], (40, 27, 28), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.25)) < 0.095)[..., None], (240, 244, 248), colour)
    return colour, radius <= 1.06


def hem_colour(share, d, fold, slant):
    """Dark skin over fine rays, reddish at its foot; the anal fin shows more of the red in front."""
    if fold == "dorsal":
        colour = ramp(share, [0.0, 0.45, 1.0], [(66, 38, 36), (54, 31, 32), (42, 25, 28)])
    else:
        front = ramp(share, [0.0, 0.40, 1.0], [(196, 90, 62), (134, 58, 48), (74, 36, 36)])
        colour = mix(front, ramp(share, [0.0, 0.45, 1.0], [(84, 44, 40), (62, 34, 34), (46, 27, 29)]), step(8.5, 12.0, d))
    colour = mix(colour, (96, 50, 46), 0.42 * (slant - np.floor(slant) < 0.34))
    return mix(colour, (30, 18, 21), 0.45 * step(0.80, 0.98, share))


def paint_hem(attrs, fold):
    d, h = attrs[..., 0], attrs[..., 1]
    high = hem_height(fold, d)
    colour = hem_colour(np.clip(h / np.maximum(high, 1e-3), 0, 1), d, fold, (d - 0.6 * h) / 0.118)
    return colour * (1 + 0.10 * (noise(d * 2.6, h * 6, 21) - 0.5))[..., None], h <= high


def paint_tip(attrs):
    """Where the hems of back and belly meet: their rays run together towards the point."""
    d, h = attrs[..., 0], attrs[..., 1]
    high, low = TIP("top", d), TIP("bot", d)
    above = h > -0.065
    share = np.where(above, (h + 0.065) / np.maximum(high + 0.065, 1e-3), (h + 0.065) / np.minimum(low + 0.065, -1e-3))
    flesh = np.interp(d, [13.0, 14.0], [0.55, 0.0])
    inner = np.clip((share - flesh) / (1 - flesh), 0, 1)
    slant = (d - 0.6 * np.where(above, h, -0.13 - h)) / 0.118
    dorsal, anal = hem_colour(inner, np.full(d.shape, 13.0), "dorsal", slant), hem_colour(inner, np.full(d.shape, 13.0), "anal", slant)
    return np.where(above[..., None], dorsal, anal), (h <= high) & (h >= low)


def paint_pectoral(m, p, q, fin):
    """Blackish with a sheen of wine red, on a root the colour of the flank."""
    colour = ramp(m.along, [0.0, 0.18, 0.40, 0.75, 1.0], [(130, 72, 56), (92, 48, 44), (60, 33, 35), (50, 28, 31), (72, 34, 36)])
    twig = (np.abs(m.across - 0.5) * m.gap < 0.010) & (m.along > 0.55) & (m.gap > 0.07)
    colour = mix(colour, (104, 56, 54), 0.50 * ((m.ray < 0.0115) | twig) * step(0.05, 0.25, m.along))
    return colour * (1 + 0.10 * (noise(m.position * 9, m.along * 4, 61) - 0.5))[..., None], m.inside & (m.along <= 1 - 0.025 * np.sin(np.pi * m.across))


def paint(model, pectoral):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    for name, painter in (("jaw", paint_jaw), ("palate", paint_palate), ("floor", paint_floor)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    tx, ty = LAYOUT["thread"]
    colour[ty:ty + 32, tx:tx + 6] = ramp(np.linspace(0, 1, 32), [0.0, 0.3, 1.0], [(224, 128, 92), (232, 156, 124), (240, 206, 184)])[:, None]
    alpha[ty:ty + 32, tx:tx + 6] = True
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (92, 38, 34), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for fold in HEM:
        for part in (1, 2):
            mask, attrs = paintkit.bake(faces, f"{fold}_{part}", WIDTH, HEIGHT)
            fin, cut = paint_hem(attrs, fold)
            colour[mask], alpha[mask] = fin[mask], cut[mask]
            # One more texel at both ends, or a slit would show where the strip goes on elsewhere.
            for way in (1, -1):
                fresh = np.roll(mask, way, axis=1) & ~mask
                colour[fresh], alpha[fresh] = np.roll(colour, way, axis=1)[fresh], np.roll(alpha, way, axis=1)[fresh]
    mask, attrs = paintkit.bake(faces, "caudal", WIDTH, HEIGHT)
    fin, cut = paint_tip(attrs)
    colour[mask], alpha[mask] = fin[mask], cut[mask]
    mask, attrs = paintkit.bake(faces, "pectoral", WIDTH, HEIGHT)
    p, q = attrs[..., 0], attrs[..., 1]
    fin, cut = paint_pectoral(paintkit.FinMap(p, q, pectoral.rays), p, q, pectoral)
    colour[mask], alpha[mask] = fin[mask], cut[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations. The body bends as one wave, so they are made from the curve it follows: `curve(share, phase)` is how far
# the middle line lies to the animal's right, in units, at a share of the length.

NODES = np.array([0.0, *JOINTS, LENGTH])


def headings(curve, phase):
    """Where each bone points, in degrees; positive turns the hind end to the left."""
    x = np.array([curve(d / LENGTH, phase) for d in NODES])
    return -np.degrees(np.arcsin(np.clip(np.diff(x) / np.diff(NODES), -0.95, 0.95)))


def follow(clip, curve):
    """Bends the chain of bones along a curve."""
    for i, name in enumerate(CHAIN):
        def turn(phase, i=i):
            way = headings(curve, phase)
            return 0.0, way[i] - (way[i - 1] if i else 0.0), 0.0
        clip.rotate(name, turn)
    return clip


def wave(head, tail, length, bend):
    """A travelling wave whose height grows from `head` to `tail`; all in shares of the length of the fish."""
    return lambda s, phase: LENGTH * (head + (tail - head) * s ** bend) * np.sin(2 * np.pi * (phase - s / length))


def animations():
    clips = {}

    # Lying on the bottom in a lasting, gentle S that hardly moves, pumping water over the gills. The threads feel the ground.
    idle = animkit.Clip(3.2, 48)
    follow(idle, lambda s, phase: LENGTH * 0.036 * np.clip((s - 0.10) / 0.5, 0, 1) * np.sin(2 * np.pi * (s - 0.12) + 0.26 * animkit.sine(phase, 1, 110 * s)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (5 * animkit.sine(phase, 2, l + 80), s * (-4 + 12 * animkit.sine(phase, 2, l)), s * 6 * animkit.sine(phase, 2, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (4 - 4 * animkit.sine(phase, 1, l), s * (-8 + 14 * animkit.sine(phase, 1, l + 60)), 0))
    idle.rotate("jaw", lambda phase: (1.8 - 1.8 * np.cos(2 * np.pi * 2 * phase), 0, 0))
    clips["idle"] = idle

    # Cruising, 0.6 lengths a second: a slow, eel-like wave, a little over one beat a second.
    swim = follow(animkit.Clip(0.92, 28), wave(0.008, 0.078, 0.78, 1.4))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (3, s * (12 + 3 * animkit.sine(phase, 1, 90 * s)), s * 3))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (12, s * (4 + 5 * animkit.sine(phase, 1, 60)), 0))
    clips["swim"] = swim

    # Fleeing: four and a half beats a second, the hem and the fins folded.
    dart = follow(animkit.Clip(0.22, 14), wave(0.012, 0.098, 0.88, 1.35))
    for index in range(1, 6):
        dart.hold(f"dorsal_fin_{index}", "scale", (1, 0.75, 1))
    for index in range(1, 5):
        dart.hold("anal_fin" if index == 1 else f"anal_fin_{index}", "scale", (1, 0.75, 1))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (3, sign * 21, sign * 2))
        dart.hold(f"pelvic_{side}", "rotation", (24, sign * 8, 0))
    clips["dart"] = dart

    # Out of the water, on its side: two heavy bursts, in which head and tail leave the ground, then a pause with a twitch.
    flop = animkit.Clip(1.8, 48)

    def beat(phase):
        burst = np.sin(np.pi * 4 * phase / 0.7) ** 2 * (phase < 0.7)
        return burst * (1.0 if phase < 0.35 else 0.75) + 0.10 * np.sin(np.pi * (phase - 0.7) / 0.3 * 2) ** 2 * (phase >= 0.7)

    def curve(s, phase):
        """Lying on the thickest part of the body; the tail lags behind the head."""
        late = (phase - 0.05 * max(0.0, s - 0.4)) % 1.0
        return LENGTH * (0.17 * (abs(s - 0.40) / 0.60) ** 2.2 * beat(late) - 0.034 * max(0.0, s - 0.45) / 0.55 * (1 - beat(late)))
    follow(flop, curve)
    flop.hold("root", "rotation", (0, 0, 90))

    def height(phase):
        front, joint = curve(0.0, phase), curve(JOINTS[0] / LENGTH, phase)
        return 0, -AXIS + 0.83 + front + (joint - front) * NECK / JOINTS[0], 0
    flop.track("root", "position", height)
    flop.rotate("jaw", lambda phase: (6 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (26 - 18 * beat(phase) * (s < 0)), 0))
        flop.hold(f"pelvic_{side}", "rotation", (18, 0, 0))
    clips["flop"] = flop

    # Striking and holding prey, played on top of the others: only the jaw moves.
    gape = animkit.Clip(1.0, 4)
    gape.hold("jaw", "rotation", (30, 0, 0))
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
    fish, fin = build()
    print(f"{len(fish.faces())} faces, {fish.far_faces()} from afar")
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            spots = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, spots.min(axis=0).round(1), spots.max(axis=0).round(1))
    else:
        check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 1.5, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin)))
