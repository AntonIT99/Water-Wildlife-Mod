"""European hake (Merluccius merluccius): model, texture and animations.

    python tools/species/european_hake.py            writes the three asset files
    python tools/species/european_hake.py --layout   writes a texture that shows the layout instead

An adult of 50 cm total length at real size: 16 units to the block, so 8 units from the tip of the
lower jaw to the tip of the tail. Lengths below are `d`, units behind that tip; heights are `h`, units
above the line from that tip to the middle of the tail, which runs at y = AXIS. Proportions are measured
from a photograph taken exactly from the side, straightened where that fish lay bent: head 24 % of the
total length, greatest depth 17 %, tail stalk 4.5 %. The spread fins come from photographs of living hake.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "european_hake"
WIDTH, HEIGHT = 512, 256
DENSITY = 60        # texels per unit: a texel is about 1 mm of fish
EYE_DENSITY = 84
LENGTH = 8.0
AXIS = 0.94         # brings the belly to y = 0.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (1.30, 0.420, -0.575, 0.400),
    (1.70, 0.480, -0.630, 0.440),
    (2.10, 0.545, -0.685, 0.466),
    (2.50, 0.590, -0.728, 0.478),
    (2.85, 0.605, -0.740, 0.472),
    (3.30, 0.590, -0.690, 0.448),
    (4.00, 0.530, -0.560, 0.382),
    (4.90, 0.430, -0.425, 0.292),
    (5.70, 0.325, -0.325, 0.205),
    (6.40, 0.215, -0.225, 0.130),
    (6.80, 0.172, -0.190, 0.096),
    (7.12, 0.172, -0.192, 0.080),
    (7.50, 0.180, -0.200, 0.075),
])
JOINTS = (2.78, 4.92, 7.12)     # body | rear | tail | caudal fin: between the dorsal fins, and at the notch of the long ones
TAIL_MIDDLE = -0.010
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. Almost round.
BODY_SHAPE = [(0.36, 0.030), (0.67, 0.120), (0.895, 0.275), (1.00, 0.48), (0.95, 0.68), (0.74, 0.855), (0.40, 0.965)]
TAIL_SHAPE = [(0.38, 0.040), (0.70, 0.150), (0.91, 0.300), (1.00, 0.485), (0.955, 0.67), (0.75, 0.848), (0.41, 0.963)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height h of every point. Its top is broad and flat. Rings 0 to 2
# are the upper jaw, which ends just behind the tip of the lower one. Between the points 3 and 4 of the rings
# 2 and 3 lies the flat that carries the eye: the long mouth ends below its hind edge.
HEAD = [
    # tip of the snout
    [(0.050, 0.000, 0.108), (0.054, 0.066, 0.106), (0.072, 0.118, 0.096), (0.100, 0.150, 0.072), (0.122, 0.162, 0.040), (0.122, 0.158, -0.026),
     (0.100, 0.108, -0.026), (0.075, 0.052, -0.026), (0.060, 0.000, -0.026)],
    [(0.250, 0.000, 0.212), (0.250, 0.090, 0.211), (0.255, 0.166, 0.196), (0.262, 0.212, 0.142), (0.268, 0.238, 0.030), (0.268, 0.238, -0.106),
     (0.268, 0.160, -0.092), (0.268, 0.080, -0.084), (0.268, 0.000, -0.084)],
    # front edge of the eye
    [(0.480, 0.000, 0.296), (0.480, 0.112, 0.296), (0.480, 0.204, 0.288), (0.480, 0.262, 0.262), (0.480, 0.308, -0.045), (0.500, 0.308, -0.214),
     (0.500, 0.206, -0.188), (0.500, 0.102, -0.172), (0.500, 0.000, -0.172)],
    # rear edge of the eye and corner of the mouth: the last points are the lower jaw
    [(0.900, 0.000, 0.352), (0.900, 0.134, 0.352), (0.900, 0.248, 0.345), (0.900, 0.324, 0.314), (0.900, 0.384, -0.050), (0.760, 0.364, -0.330),
     (0.760, 0.318, -0.405), (0.760, 0.196, -0.456), (0.760, 0.000, -0.474)],
    # edge of the preopercle, sweeping forward to the throat
    [(1.200, 0.000, 0.404), (1.200, 0.152, 0.403), (1.215, 0.288, 0.392), (1.250, 0.388, 0.338), (1.285, 0.448, -0.030), (1.250, 0.440, -0.310),
     (1.160, 0.352, -0.470), (1.070, 0.206, -0.536), (1.020, 0.000, -0.548)],
    # the gill cover: a dip behind the preopercle, then its plate, whose rear edge is a blunt point high on the side
    [(1.290, 0.000, 0.419), (1.290, 0.152, 0.417), (1.305, 0.288, 0.403), (1.340, 0.390, 0.344), (1.375, 0.442, -0.030), (1.340, 0.434, -0.318),
     (1.240, 0.346, -0.486), (1.140, 0.203, -0.552), (1.080, 0.000, -0.562)],
    [(1.660, 0.000, 0.474), (1.665, 0.160, 0.470), (1.710, 0.308, 0.440), (1.820, 0.426, 0.330), (1.910, 0.488, 0.010), (1.790, 0.484, -0.310),
     (1.600, 0.384, -0.540), (1.420, 0.212, -0.622), (1.330, 0.000, -0.626)],
]
STEP = (0.0, 0.005, 0.020, 0.040, 0.050, 0.050, 0.038, 0.012, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the long cleft of the mouth, slanting up to the tip."""
    return np.interp(d, [0.122, 0.268, 0.50, 0.76, 0.86], [-0.026, -0.106, -0.214, -0.330, -0.375])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), AXIS + top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, AXIS + h, z(d)) for d, x, h in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.006)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[2], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + TAIL_MIDDLE + (end[:, 1] - AXIS - TAIL_MIDDLE) * 0.92
    end[:, 2] += (0.05, 0.10, 0.16, 0.21, 0.23, 0.21, 0.16, 0.10, 0.05)
    return [
        *head,
        shoulder,
        section([2.20, 2.20, 2.22, 2.27, 2.32, 2.27, 2.15, 2.04, 1.98], BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(3.42, BODY_SHAPE),
        section(4.12, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(5.70, TAIL_SHAPE),
        section(6.42, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 4, 6, 9, 12, 15
EYE = dict(d=0.695, h=0.128, radius=0.168)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "dorsal_2": (2, 130), "dorsal_3": (150, 130), "anal": (262, 130), "anal_2": (376, 130), "caudal": (2, 176), "dorsal_1": (76, 176),
          "pectoral": (134, 176), "pelvic": (216, 176), "jaw": (280, 176), "floor": (340, 176), "palate": (400, 176), "eye": (460, 184), "gills": (500, 2)}
PATCH = 6  # side of the plain patch for the gill slit


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


class Sheet(Fin):
    """A fin whose sheet follows its outline closely. The front rays of a triangular fin lie almost along
    its edge; an edge pushed out along them, as `Fin` does it, would run into long empty spikes."""

    def __init__(self, rays, columns, pad=0.025, embed=0.05):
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


def midline_fin(first, last, edge, contour, columns, count):
    """A fin on the back or belly, from the last ray to the first: where the short front rays overlap
    the next ones, the longer ray counts."""
    rays = [((b, float(edge(b))), tuple(t)) for b, t in zip(np.linspace(first, last, count), along_contour(contour, count))]
    return Sheet(rays[::-1], columns, embed=0.09)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, h)."""
    # Tail fin: cut off straight, hardly hollowed.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    reach = np.interp(share, [0, 0.45, 0.80, 0.94, 1.0], [7.955, 7.965, 7.995, 8.0, 7.95])
    height = np.interp(share, [0, 0.45, 0.80, 0.94, 1.0], [0.0, 0.235, 0.420, 0.495, 0.510])
    caudal = [((7.14, TAIL_MIDDLE + 0.160 * s), (r, TAIL_MIDDLE + np.sign(s) * h)) for s, r, h in zip(spread, reach, height)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(0.86, 0.150), (1.08, 0.130), (1.13, 0.075), (1.10, 0.000), (1.00, -0.085), (0.84, -0.160), (0.64, -0.205), (0.44, -0.195)], 12)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.085, -0.085, 12), pectoral_tips)]
    pelvic_tips = along_contour([(0.62, 0.075), (0.80, 0.050), (0.74, -0.015), (0.58, -0.085), (0.38, -0.110)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.05, -0.05, 7), pelvic_tips)]
    return {
        # a short, high triangle, then the long fin whose hind part rises again behind a notch
        "dorsal_1": midline_fin(1.98, 2.62, top, [(2.14, 0.98), (2.24, 1.14), (2.34, 1.165), (2.46, 1.06), (2.60, 0.86), (2.74, 0.68)], [0, 4, 8, 10], 11),
        "dorsal_2": midline_fin(2.86, 4.93, top, [(3.00, 0.90), (3.12, 0.985), (3.34, 0.990), (3.70, 0.925), (4.10, 0.840), (4.50, 0.745), (4.76, 0.670), (4.93, 0.635)], [0, 11, 19, 22], 23),
        "dorsal_3": midline_fin(4.91, 6.46, top, [(4.91, 0.635), (5.06, 0.645), (5.30, 0.690), (5.62, 0.745), (5.94, 0.765), (6.22, 0.725), (6.48, 0.590), (6.62, 0.420), (6.64, 0.300)], [0, 4, 7, 11, 17], 18),
        "anal": midline_fin(3.26, 4.93, bot, [(3.42, -0.900), (3.56, -0.965), (3.80, -0.955), (4.20, -0.840), (4.60, -0.710), (4.93, -0.610)], [0, 13, 16, 18], 19),
        "anal_2": midline_fin(4.91, 6.42, bot, [(4.91, -0.610), (5.06, -0.620), (5.30, -0.665), (5.62, -0.725), (5.92, -0.745), (6.20, -0.710), (6.45, -0.580), (6.59, -0.420), (6.61, -0.310)], [0, 4, 7, 11, 17], 18),
        "caudal": Sheet(caudal, [0, 1, 6, 14, 19, 20], embed=0.12),
        "pectoral": Sheet(pectoral, [0, 2, 6, 11], embed=0.09),
        "pelvic": Sheet(pelvic, [0, 2, 3, 6], embed=0.07),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.435, AXIS - 0.115, z(1.99)])
PECTORAL_ALONG = unit([0.36, -0.24, 0.90])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.190, AXIS - 0.590, z(1.68)])
PELVIC_ALONG = unit([0.26, -0.30, 0.92])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.000, 0.100, -0.014, -0.104), (0.070, 0.170, -0.012, -0.156), (0.262, 0.236, -0.092, -0.262), (0.500, 0.308, -0.200, -0.378), (0.800, 0.374, -0.340, -0.492)]


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, AXIS + float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(2.1)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, AXIS - 0.33, z(0.80)))
    model.bone("dorsal_fin_1", "body", (0, AXIS + top(1.98), z(1.98)))
    model.bone("dorsal_fin_2", "rear", (0, AXIS + top(4.92), z(2.86)))  # as low as its hind end, where it meets the next one
    model.bone("dorsal_fin_3", "tail", (0, AXIS + top(4.92), z(4.92)))
    model.bone("anal_fin", "rear", (0, AXIS + bot(4.92), z(3.26)))
    model.bone("anal_fin_2", "tail", (0, AXIS + bot(4.92), z(4.92)))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    corner = np.array(LAYOUT["skin"]) - loft.bounds()[0]

    def gills(count=4):
        x, y = LAYOUT["gills"]
        return [(x + 1.5, y + 1.5), (x + PATCH - 1.5, y + 1.5), (x + PATCH - 1.5, y + PATCH - 1.5), (x + 1.5, y + PATCH - 1.5)][:count]

    def inside_mouth(mesh, name, points, side, outward):
        """Palate and floor of the mouth, painted as seen from below or above; both halves show the same texels."""
        x, y = LAYOUT[name]
        mesh.add(points, [(x + 1 + (p[2] - z(0)) * DENSITY, y + 1 + abs(p[0]) * DENSITY) for p in points], outward=outward, island=name,
                 attrs=[(abs(p[0]), p[1] - AXIS, p[2] - z(0)) for p in points], mirrored=side < 0)

    def skin(mesh, points, flat, attrs, side, inside, borrowed=False):
        mesh.add(points, [uv + corner for uv in flat], inside=inside, island="skin", attrs=attrs, mirrored=borrowed or side < 0)

    def axis(i, points):
        return 0.0, float(np.mean([(ring[:, 1].min() + ring[:, 1].max()) / 2 for ring in loft.rings[i:i + 2]])), float(np.mean([p[2] for p in points]))

    for i, k, side, points, flat, attrs in loft.quads():
        mesh = body if i < FIRST_REAR else rear if i < FIRST_TAIL else tail if i < FIRST_CAUDAL else caudal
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

    # A sleeve inside each joint, moving with the hind part: it fills the gap that opens when the
    # joint bends, so it reaches further forward the wider the body is.
    for index, mesh in ((FIRST_REAR, rear), (FIRST_TAIL, tail), (FIRST_CAUDAL, caudal)):
        ring = loft.rings[index]
        centre = np.array([0, ring[:, 1].mean(), ring[0, 2]])
        reach = 0.05 + 0.40 * ring[:, 0].max()
        ring = ring[::2]  # half the corners will do inside
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST // 2)
        sleeve.flat = [loft.flat[index][::2] - (reach * DENSITY, 0), loft.flat[index][::2]]  # the skin that lies over it
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan.
    # Its floor rises to a tongue, which closes the view through the slightly open mouth.
    def jaw_ring(d, w, lip, chin):
        depth, lip, chin = lip - chin, AXIS + lip, AXIS + chin
        sweep = 0.05 if d < 0.05 else 0.03 if d < 0.1 else 0.0
        return [(0, lip - 0.012, z(d)), (w, lip, z(d + sweep)), (0.97 * w, chin + 0.52 * depth, z(d + sweep)), (0.68 * w, chin + 0.14 * depth, z(d + 0.5 * sweep)), (0, chin, z(d))]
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
            jaw.add([chin.rings[0][j] * (side, 1, 1) for j in corners], [chin.flat[0][1] * (0, 1) + (chin.flat[0][0][0] + 4, max(0, chin.rings[0][1][1] - chin.rings[0][j][1]) * DENSITY + 0.5) + chin_corner for j in corners],
                    outward=(0, 0, -1), island="jaw", attrs=[(*chin.rings[0][j], j, 0, chin.girth[0][j]) for j in corners], mirrored=True)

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
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.040) for a in angles]
    for side in (1, -1):
        flip = np.array([side, 1, 1])
        faces = [[outer[j], outer[(j + 1) % 8], inner[(j + 1) % 8], inner[j]] for j in range(8)]
        faces += [[inner[j] for j in quad] for quad in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]
        for face in faces:
            body.add([p * flip for p, _, _ in face], [uv for _, uv, _ in face], outward=normal * flip, island="eye",
                     attrs=[a for _, _, a in face], mirrored=side < 0)

    # Fins.
    parts = fins()
    midline = dict(origin=(0, AXIS, z(0)), p_axis=(0, 0, 1), q_axis=(0, 1, 0), density=DENSITY, outward=(-1, 0, 0))
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("dorsal_3", "dorsal_fin_3"), ("anal", "anal_fin"), ("anal_2", "anal_fin_2"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.008)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The lateral line starts high over the gill cover and sinks evenly to the middle of the tail.
LATERAL_LINE = [(1.72, 0.335), (2.10, 0.370), (2.50, 0.375), (2.90, 0.350), (3.40, 0.292), (4.00, 0.215), (4.70, 0.130), (5.40, 0.060), (6.10, 0.015), (6.80, -0.005), (7.40, -0.010)]
FLANK = ([0.00, 0.10, 0.24, 0.42, 0.60, 0.78, 1.00],
         [(156, 159, 174), (190, 196, 209), (212, 220, 230), (228, 233, 240), (238, 241, 245), (246, 247, 249), (250, 250, 250)])
BACK = ([0.00, 0.40, 0.80, 1.00], [(70, 74, 86), (82, 87, 100), (102, 107, 122), (120, 123, 140)])


def back_edge(d):
    """Height down to which the dark of the back reaches: a little above the lateral line in front, further above it behind."""
    return np.interp(d, [1.6, 2.1, 2.5, 2.9, 3.4, 4.0, 4.7, 5.4, 6.1, 6.8, 7.4], [0.36, 0.400, 0.410, 0.395, 0.350, 0.290, 0.215, 0.150, 0.095, 0.060, 0.050])


def line(d, h, points, half, soft=0.010):
    """Strength 0..1 of a line drawn on the side."""
    return step(half + soft, half, paintkit.polyline_distance(d, h, points)[0])


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - AXIS
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    edge = back_edge(d) + 0.040 * (noise(d * 4.5, h * 3, 1) - 0.5) + 0.026 * (noise(d * 13, h * 9, 2) - 0.5)
    down = np.clip((edge - h) / (edge - bot(d)), 0, 1)
    flank = ramp(down, *FLANK)
    # The silver plays into lilac above and pale blue below it, in long soft clouds.
    flank = mix(flank, (198, 182, 208), 0.42 * step(0.02, 0.10, down) * step(0.34, 0.18, down) * step(0.30, 0.70, noise(d * 1.6, h * 5, 3)))
    flank = mix(flank, (186, 206, 230), 0.40 * step(0.18, 0.32, down) * step(0.66, 0.46, down) * step(0.42, 0.74, noise(d * 1.9 + 7, h * 6, 4)))
    flank = mix(flank, (248, 250, 252), 0.55 * step(0.12, 0.26, down) * step(0.62, 0.44, down) * step(0.56, 0.78, noise(d * 2.4 + 3, h * 9, 9)))
    # small scales: every other texel a little lighter, staggered
    flank *= (1 + 0.026 * (((xs + (ys // 2) * 2) % 4 < 2) * 2.0 - 1) * step(0.95, 0.6, down))[..., None]

    back = ramp(np.clip(t / np.maximum(t_at_edge(t, h, edge), 0.05), 0, 1), *BACK)
    back *= (1 + 0.15 * (noise(d * 5, t * 14, 5) - 0.5) + 0.07 * (paintkit.cell_random(xs // 2, ys // 2, 6) - 0.5))[..., None]
    colour = mix(flank, back, step(-0.040, 0.034, h - edge))
    # a fine peppering that thins out below the lateral line
    pepper = (paintkit.cell_random(xs // 2, ys // 2, 17) > 0.90) * step(0.30, 0.04, down) * (h < edge)
    colour = mix(colour, (118, 120, 138), 0.34 * pepper)

    # Form: low on the flank it brightens, because the game leaves every face that looks down in the dark.
    # It also eases the steps between the facets, which would run along the whole fish as straight lines.
    colour *= np.interp(k, [0.0, 1.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0, 8.0],
                        [0.90, 0.96, 0.97, 1.03, 0.98, 1.06, 1.02, 1.06, 1.05, 1.08, 1.05, 1.0, 1.0])[..., None]

    # The lateral line, dark over a pale rim.
    beside = paintkit.polyline_distance(d, h + 0.030, LATERAL_LINE)[0]
    colour = mix(colour, (240, 242, 250), 0.50 * step(0.026, 0.012, beside) * step(7.2, 6.8, d))
    colour = mix(colour, (92, 92, 108), 0.72 * line(d, h, LATERAL_LINE, 0.009, 0.011) * step(7.35, 6.9, d))

    # Where fins stand on the body.
    for first, last in ((1.96, 2.64), (2.84, 6.48)):
        colour *= (1 - 0.18 * (t < 0.03) * (d > first) * (d < last))[..., None]
    colour = mix(colour, (208, 206, 218), 0.40 * step(0.06, 0.01, 1 - t) * step(3.24, 3.5, d) * step(6.44, 6.2, d))
    # the dusky axil of the pectoral fin
    colour = mix(colour, (92, 90, 104), 0.70 * step(1.0, 0.60, np.hypot((d - 2.02) / 0.12, (h + 0.115) / 0.115)))
    # The scales end on the tail in a rounded edge.
    colour = mix(colour, TAIL_ROOT, 0.85 * step(7.00, 7.32, d + 0.10 * (noise(d * 9, h * 9, 8) - 0.5)))
    # shadow under the edge of the gill cover, then the pale shoulder girdle
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (240, 242, 246), 0.40 * step(0.34, 0.20, behind) * (h < edge - 0.03) * (k < 6.8))
    colour *= (1 - 0.46 * step(0.17, 0.02, behind) * step(1.4, 2.4, k) * step(7.6, 6.4, k))[..., None]

    head = paint_head(mask, x, h, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def t_at_edge(t, h, edge):
    """Roughly where round the girth the edge of the back lies; good enough to shade the back towards it."""
    return np.clip(t + 0.30 * np.maximum(h - edge, 0), 0.05, 1)


# edge of the preopercle, from the upper cheek round to the throat
PREOPERCLE_EDGE = [(1.265, 0.27), (1.330, 0.12), (1.335, -0.05), (1.300, -0.30), (1.205, -0.46), (1.110, -0.53)]


def paint_head(mask, x, h, d, k, ring, t, xs, ys):
    """Slate crown and snout, silver cheek with lilac and blue clouds, white throat, dusky lips."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bh = block(d), block(h)

    # height between the crown and the throat, from the outline of the head
    crown_h = np.interp(d, [0.05, 0.25, 0.48, 0.90, 1.20, 1.66], [0.108, 0.212, 0.296, 0.352, 0.404, 0.474])
    throat_h = np.interp(d, [0.05, 0.50, 0.76, 1.02, 1.33], [-0.16, -0.375, -0.474, -0.548, -0.626])
    down = (crown_h - h) / (crown_h - throat_h)
    down = down + 0.05 * (noise(bd * 7, bh * 7, 11) - 0.5)
    head = ramp(down, [0.00, 0.08, 0.18, 0.30, 0.46, 0.64, 0.82, 1.00],
                [(76, 80, 92), (90, 94, 108), (124, 128, 144), (176, 180, 196), (206, 210, 222), (224, 228, 236), (242, 243, 246), (249, 249, 249)])
    head *= (1 + 0.11 * (noise(bd * 9, bh * 11, 12) - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]
    # over the brain the skin is clear and shines paler: the V of ridges on the crown of a hake
    ridge = np.abs(x - np.interp(d, [0.62, 1.52], [0.150, 0.026]))
    head = mix(head, (136, 140, 154), 0.38 * step(0.030, 0.008, ridge) * (k < 2) * step(0.60, 0.70, d) * step(1.56, 1.46, d))

    # lilac and silver clouds on cheek and gill cover
    side = step(0.22, 0.32, down) * step(0.92, 0.74, down) * step(0.80, 0.95, d)
    cloud = 0.7 * noise(d * 5.2 + h * 3.4 + 2, h * 5.4 - d * 3.0, 15) + 0.3 * noise(bd * 14, bh * 14, 16)
    head = mix(head, (166, 160, 190), 0.42 * side * step(0.50, 0.70, cloud) * step(0.80, 0.60, down))
    head = mix(head, (246, 248, 252), 0.55 * side * step(0.46, 0.28, cloud))
    head = mix(head, (142, 156, 186), 0.38 * step(1.0, 0.5, np.hypot((d - 1.58) / 0.22, (h - 0.12) / 0.17)))  # bluish shimmer high on the gill cover

    # relief: the cheek falls to the preopercle, which has a pale rim and a dark crease behind it
    edge, _ = paintkit.polyline_distance(d, h, PREOPERCLE_EDGE)
    edge_d = np.interp(h, [-0.53, -0.46, -0.30, -0.05, 0.12, 0.27], [1.110, 1.205, 1.300, 1.335, 1.330, 1.265])
    cover, low = d > edge_d, (h < 0.27) * (k > 2.8) * step(7.8, 7.0, k)
    head = mix(head, (250, 250, 252), 0.40 * low * ~cover * step(0.050, 0.020, edge))
    head *= (1 - 0.25 * low * cover * step(0.060, 0.010, edge))[..., None]
    # rear edge of the gill cover: a dark crease, then the pale membrane
    head *= (1 - 0.27 * step(0.09, 0.03, np.abs(ring - (GILL_RING - 0.22))) * step(2.4, 3.0, k) * step(7.4, 6.6, k))[..., None]
    head = mix(head, (238, 240, 246), 0.60 * step(GILL_RING - 0.14, GILL_RING - 0.07, ring) * step(2.4, 3.0, k) * step(7.6, 6.8, k))

    # The upper jaw: a long bone, pale with a dusky rim, whose hind end widens behind the corner of the mouth.
    cleft = mouth(d)
    lip_top = cleft + np.interp(d, [0.05, 0.25, 0.60, 0.78, 0.86], [0.050, 0.062, 0.096, 0.110, 0.050])
    lip = (h < lip_top) & (h > cleft - 0.02) & (d < 0.86)
    head = mix(head, (188, 190, 204), 0.75 * lip)
    head *= (1 - 0.34 * (np.abs(h - lip_top - 0.010) < 0.012) * (d < 0.86) * (d > 0.16) * (k > 2.5))[..., None]
    head = mix(head, (58, 58, 72), 0.75 * (h < cleft + 0.022) * (h > cleft - 0.016) * (d < 0.79) * (k > 4))
    head = mix(head, (72, 75, 88), 0.65 * step(0.26, 0.06, d) * (h > lip_top))
    head = mix(head, (240, 241, 246), 0.75 * step(0.95, 0.76, d) * step(-0.02, -0.05, h - cleft) * (d > 0.7))

    # The eye sits in a dark ring under the edge of the skull. Nostrils.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    head = mix(head, (112, 114, 132), 0.60 * step(1.40, 1.16, socket) * (k > 2.4))
    for at_d, at_h in ((0.455, 0.170), (0.400, 0.150)):
        head = mix(head, (34, 34, 44), 0.90 * (np.maximum(np.abs(d - at_d), np.abs(h - at_h)) < 0.0125) * (k > 1.8))
    return head


def paint_jaw(attrs):
    """Dusky lip and tip, white below."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.35, 1.7, 2.1, 3.0, 4.0], [(138, 140, 156), (176, 178, 192), (212, 214, 224), (232, 234, 240), (245, 245, 248), (250, 250, 250)])
    colour = mix(colour, (98, 102, 114), 0.80 * step(0.26, 0.05, d) * step(4.8, 2.4, k))
    colour = mix(colour, (240, 241, 246), 0.70 * step(0.56, 0.80, d) * step(1.05, 1.5, k))  # as on the head behind it
    colour *= (1 + 0.07 * (noise(d * 14, k * 4, 7) - 0.5))[..., None]
    return mix(colour, (62, 62, 76), 0.60 * (k < 1.12))


def teeth(rim, d, phase):
    """Long, thin, well separated teeth along the rim of a jaw."""
    return (rim < 0.050) * (np.floor(d * DENSITY + phase) % 4 == 0) * (d < 0.62) * (d > 0.10)


def paint_palate(attrs):
    """The mouth of a hake is blackish inside, dark right behind the rows of sharp teeth."""
    x, h, d = (attrs[..., i] for i in range(3))
    colour = ramp(d, [0.10, 0.34, 0.56, 0.76], [(112, 92, 104), (74, 64, 80), (48, 42, 54), (28, 24, 32)])
    rim = np.interp(d, [0.10, 0.122, 0.268, 0.50, 0.76], [0.10, 0.158, 0.238, 0.308, 0.364]) - x
    return mix(colour, (240, 240, 236), 0.85 * teeth(rim, d, 0))


def paint_floor(attrs):
    """A dull red tongue on the blackish floor of the lower jaw, teeth along the rim."""
    x, h, d = (attrs[..., i] for i in range(3))
    colour = ramp(d, [0.00, 0.25, 0.55, 0.80], [(128, 92, 100), (98, 66, 78), (60, 44, 56), (30, 24, 32)])
    tongue = step(1.05, 0.80, np.hypot((d - 0.46) / 0.24, x / 0.12))
    colour = mix(colour, (176, 108, 108), 0.75 * tongue)
    colour = mix(colour, (112, 112, 128), step(0.15, 0.08, d))  # the lip of the protruding tip
    rim = np.interp(d, [0.00, 0.05, 0.10, 0.262, 0.50, 0.80], [0.0, 0.080, 0.166, 0.236, 0.308, 0.374]) - x
    colour = mix(colour, (240, 240, 236), 0.85 * teeth(rim - 0.022, d, 2))
    return mix(colour, (112, 112, 128), 0.85 * (rim < 0.024))  # the lip


def paint_eye(attrs):
    """Silver iris with a breath of yellow, a bright ring round the large pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(236, 236, 232), (218, 216, 206), (164, 162, 160)])
    colour = mix(colour, (120, 122, 136), 0.50 * step(0.76, 0.90, radius))
    colour = np.where((radius < 0.62)[..., None], (246, 240, 214), colour)
    colour = np.where((radius < 0.53)[..., None], (14, 14, 22), colour)
    colour = np.where((radius > 0.94)[..., None], (62, 64, 78), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.085)[..., None], (246, 248, 250), colour)
    return colour, radius <= 1.02


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.009):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.gap > 0.075)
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


def rounded(m, depth=0.02):
    """Alpha of a soft-rayed fin: the membrane is notched a little between the rays."""
    return m.inside & (m.along <= 1 - depth * np.sin(np.pi * m.across))


TAIL_ROOT = (150, 154, 170)


def paint_dorsal(m, seed):
    """Pale smoky grey, with a dusky edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.62, 0.82, 0.94, 1.0], [(112, 116, 132), (150, 154, 170), (172, 176, 190), (138, 142, 158), (82, 86, 102), (70, 74, 90)])
    colour *= (1 + 0.10 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (96, 100, 118), 0.42)
    return colour, rounded(m)


def paint_anal(m, seed):
    """Whitish, a little dusky along the edge."""
    colour = ramp(m.along, [0.0, 0.20, 0.60, 0.84, 1.0], [(236, 236, 242), (220, 222, 232), (204, 208, 220), (172, 176, 192), (132, 136, 154)])
    colour *= (1 + 0.08 * (noise(m.position * 20, m.along * 4, seed) - 0.5))[..., None]
    return rays_of(m, colour, (162, 166, 184), 0.42), rounded(m)


def paint_caudal(m):
    """The grey of the tail stalk darkens towards the straight edge, which has a fine white hem."""
    middle = 1 - np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.10, 0.36, 0.66, 0.88, 1.0], [TAIL_ROOT, (142, 147, 160), (122, 127, 141), (84, 88, 102), (62, 66, 78)])
    colour = mix(colour, (70, 74, 90), 0.45 * step(0.36, 0.06, middle) * step(0.0, 0.2, m.along))
    colour *= (1 + 0.10 * (noise(m.position * 24, m.along * 5, 31) - 0.5))[..., None]
    colour = rays_of(m, colour, (66, 70, 86), 0.40, branch=0.45)
    colour = mix(colour, (206, 210, 222), 0.75 * (m.along > 0.965))
    return colour, rounded(m, 0.012)


def paint_pectoral(m):
    """Smoky, dark towards the tip."""
    colour = ramp(m.along, [0.0, 0.12, 0.40, 0.75, 1.0], [(134, 136, 148), (166, 170, 182), (154, 158, 171), (116, 120, 134), (78, 82, 95)])
    colour *= (1 + 0.08 * (noise(m.position * 12, m.along * 4, 61) - 0.5))[..., None]
    colour = rays_of(m, colour, (76, 79, 96), 0.42, branch=2)
    return mix(colour, (64, 66, 82), 0.60 * step(0.09, 0.04, m.position)), rounded(m)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(246, 246, 248), (228, 226, 234), (188, 188, 202)])
    return rays_of(m, colour, (176, 172, 188), 0.40), rounded(m)


FIN_PAINTERS = {"dorsal_1": lambda m: paint_dorsal(m, 41), "dorsal_2": lambda m: paint_dorsal(m, 42), "dorsal_3": lambda m: paint_dorsal(m, 43),
                "anal": lambda m: paint_anal(m, 51), "anal_2": lambda m: paint_anal(m, 52), "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    for name, painter in (("jaw", paint_jaw), ("palate", paint_palate), ("floor", paint_floor)):
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        colour[mask] = painter(attrs)[mask]
        alpha |= mask
    px, py = LAYOUT["gills"]
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (74, 56, 62), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(attrs[..., 0], attrs[..., 1], parts[name]))[mask]
    # The dark parts are steel grey, not violet; pale silver keeps its cool gleam.
    dark = step(225, 150, colour.mean(axis=-1, keepdims=True))
    return colour * (1 - dark * (0.015, 0.010, 0.045)), alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail only trails.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", -0.5, 0), ("rear", 1.2, 50), ("tail", 2.2, 110), ("caudal_fin", 3.6, 170)])
    for bone, sign, lag in (("dorsal_fin_1", 1, 0), ("dorsal_fin_2", 1, 60), ("dorsal_fin_3", 1, 90), ("anal_fin", -1, 60), ("anal_fin_2", -1, 90)):
        idle.rotate(bone, lambda phase, s=sign, l=lag: (0, 0, s * 2.6 * animkit.sine(phase, 2, l)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (8 * animkit.sine(phase, 3, l + 80), s * (-12 + 14 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (2.4 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.035 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising: 1.8 beats a second. The head hardly turns, the wave grows down the long body.
    swim = animkit.Clip(0.5556, 20)
    animkit.yaw_wave(swim, [("body", -2.2, 0), ("rear", 6.0, 40), ("tail", 10.5, 105), ("caudal_fin", 12.0, 170)])
    for bone, sign, lag in (("dorsal_fin_2", 1, 170), ("dorsal_fin_3", 1, 190), ("anal_fin", -1, 170), ("anal_fin_2", -1, 190)):
        swim.rotate(bone, lambda phase, s=sign, l=lag: (0, 0, s * 3.0 * animkit.sine(phase, 1, l)))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (3, s * (12 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 3))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    clips["swim"] = swim

    # Fleeing: six beats a second, the whole tail whips, fins folded.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.5, 0), ("rear", 10.0, 40), ("tail", 16.0, 105), ("caudal_fin", 18.0, 170)])
    dart.hold("dorsal_fin_1", "scale", (1, 0.40, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.80, 1))
    dart.hold("anal_fin", "scale", (1, 0.80, 1))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 16, sign * 2))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 12, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts, then a pause with a twitch.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -AXIS + 0.50 + 0.05 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 9), ("rear", -15), ("tail", -19), ("caudal_fin", -15)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (12 + 10 * max(0.0, curl(phase))), 0))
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
