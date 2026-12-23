"""Pollack (Pollachius pollachius): model, texture and animations.

    python tools/species/pollack.py            writes the three asset files
    python tools/species/pollack.py --layout   writes a texture that shows the layout instead

An adult of 60 cm total length at real size: 16 units to the block, so 9.6 units from the tip of the
lower jaw to the tip of the tail. Lengths below are `d`, units behind that tip; heights are `h`, units
above the line from that tip to the middle of the tail, which runs at y = AXIS. Proportions are measured
from photographs taken exactly from the side, one of them of a living fish: head 24 % of the total length,
greatest depth 23 %, tail stalk 7 %; the width, 13 %, from one taken from above.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "pollack"
WIDTH, HEIGHT = 512, 256
DENSITY = 54        # texels per unit: a texel is about 1.2 mm of fish
EYE_DENSITY = 80
LENGTH = 9.6
AXIS = 1.34         # brings the belly to y = 0.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.10, 0.900, -0.880, 0.600),
    (2.50, 1.000, -0.980, 0.615),
    (3.00, 1.080, -1.065, 0.622),
    (3.60, 1.110, -1.135, 0.612),
    (4.40, 1.075, -1.110, 0.565),
    (5.20, 0.990, -0.970, 0.488),
    (6.00, 0.860, -0.800, 0.392),
    (6.85, 0.665, -0.620, 0.280),
    (7.60, 0.455, -0.470, 0.188),
    (8.10, 0.340, -0.360, 0.132),
    (8.35, 0.315, -0.345, 0.108),
    (8.70, 0.330, -0.360, 0.100),
])
JOINTS = (4.40, 6.85, 8.35)     # body | rear | tail | caudal fin: each lies in a gap between two dorsal fins
TAIL_MIDDLE = -0.015
# Cross-sections of the trunk: for the seven points between the middle of the back and the middle of
# the belly, the share of the half width and of the depth below the back. An oval, a little flat below.
BODY_SHAPE = [(0.34, 0.030), (0.64, 0.120), (0.875, 0.275), (1.00, 0.48), (0.955, 0.67), (0.75, 0.850), (0.41, 0.965)]
TAIL_SHAPE = [(0.38, 0.040), (0.70, 0.150), (0.91, 0.300), (1.00, 0.485), (0.955, 0.67), (0.75, 0.848), (0.41, 0.963)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height h of every point. Rings 0 to 2 are the upper jaw,
# which ends well behind the tip of the lower one. Between the points 3 and 4 of the rings 3 and 4 lies
# the flat that carries the eye.
HEAD = [
    # tip of the snout
    [(0.120, 0.000, 0.150), (0.124, 0.062, 0.148), (0.142, 0.112, 0.137), (0.170, 0.146, 0.114), (0.190, 0.160, 0.084), (0.190, 0.156, 0.046),
     (0.170, 0.105, 0.046), (0.145, 0.050, 0.046), (0.130, 0.000, 0.046)],
    [(0.320, 0.000, 0.262), (0.320, 0.092, 0.257), (0.325, 0.168, 0.234), (0.335, 0.220, 0.172), (0.340, 0.250, 0.075), (0.340, 0.252, -0.036),
     (0.340, 0.170, -0.024), (0.340, 0.085, -0.018), (0.340, 0.000, -0.018)],
    [(0.540, 0.000, 0.345), (0.540, 0.106, 0.340), (0.540, 0.196, 0.312), (0.540, 0.254, 0.240), (0.540, 0.306, 0.050), (0.540, 0.316, -0.158),
     (0.540, 0.215, -0.130), (0.540, 0.105, -0.115), (0.540, 0.000, -0.115)],
    # front edge of the eye and corner of the mouth: the last points are the lower jaw
    [(0.750, 0.000, 0.425), (0.750, 0.124, 0.420), (0.750, 0.232, 0.394), (0.750, 0.296, 0.345), (0.750, 0.368, -0.060), (0.750, 0.382, -0.275),
     (0.750, 0.350, -0.375), (0.750, 0.225, -0.450), (0.750, 0.000, -0.478)],
    # rear edge of the eye
    [(1.210, 0.000, 0.598), (1.210, 0.150, 0.592), (1.210, 0.284, 0.556), (1.210, 0.366, 0.470), (1.210, 0.462, -0.070), (1.210, 0.474, -0.310),
     (1.210, 0.408, -0.485), (1.210, 0.250, -0.605), (1.210, 0.000, -0.645)],
    # edge of the preopercle, sweeping forward to the throat
    [(1.600, 0.000, 0.735), (1.605, 0.170, 0.726), (1.640, 0.330, 0.670), (1.690, 0.450, 0.520), (1.710, 0.542, 0.020), (1.660, 0.542, -0.330),
     (1.550, 0.452, -0.560), (1.440, 0.265, -0.690), (1.390, 0.000, -0.725)],
    # the gill cover: a dip behind the preopercle, then its rounded plate, then its rear edge
    [(1.710, 0.000, 0.773), (1.715, 0.172, 0.763), (1.750, 0.334, 0.700), (1.800, 0.456, 0.540), (1.820, 0.540, 0.020), (1.770, 0.538, -0.345),
     (1.650, 0.448, -0.590), (1.530, 0.262, -0.722), (1.470, 0.000, -0.752)],
    [(2.080, 0.000, 0.894), (2.090, 0.188, 0.880), (2.130, 0.372, 0.802), (2.230, 0.530, 0.600), (2.370, 0.624, 0.040), (2.290, 0.618, -0.350),
     (2.080, 0.505, -0.680), (1.880, 0.285, -0.840), (1.790, 0.000, -0.850)],
]
STEP = (0.0, 0.006, 0.026, 0.050, 0.064, 0.064, 0.048, 0.016, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the cleft of the mouth, slanting up to the tip."""
    return np.interp(d, [0.19, 0.34, 0.54, 0.75, 0.86], [0.046, -0.036, -0.158, -0.275, -0.330])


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
    end[:, 2] += (0.08, 0.16, 0.25, 0.33, 0.36, 0.33, 0.25, 0.16, 0.08)
    return [
        *head,
        shoulder,
        section([2.86, 2.86, 2.88, 2.94, 3.00, 2.96, 2.84, 2.72, 2.66], BODY_SHAPE),
        section(3.60, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(5.20, BODY_SHAPE),
        section(6.00, BODY_SHAPE),
        section(JOINTS[1], TAIL_SHAPE),
        section(7.60, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, PREOPERCLE, GILL_RING, FIRST_REAR, FIRST_TAIL, FIRST_CAUDAL = 3, 5, 7, 11, 14, 16
EYE = dict(d=0.975, h=0.165, radius=0.195)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "caudal": (430, 134), "anal": (2, 156), "dorsal_2": (178, 156), "dorsal_1": (272, 156), "dorsal_3": (346, 156), "anal_2": (346, 196),
          "pectoral": (178, 202), "pelvic": (2, 224), "jaw": (250, 199), "floor": (298, 228), "palate": (298, 202), "eye": (130, 218), "gills": (500, 2)}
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
    # Tail fin: broad, its edge almost straight when it is spread.
    spread = np.linspace(-1, 1, 21)
    share = np.abs(spread)
    reach = np.interp(share, [0, 0.20, 0.45, 0.70, 0.86, 0.95, 1.0], [9.45, 9.455, 9.485, 9.55, 9.60, 9.595, 9.52])
    height = np.interp(share, [0, 0.20, 0.45, 0.70, 0.86, 0.95, 1.0], [0.0, 0.21, 0.48, 0.765, 0.945, 1.035, 1.055])
    caudal = [((8.38, TAIL_MIDDLE + 0.315 * s), (r, TAIL_MIDDLE + np.sign(s) * h)) for s, r, h in zip(spread, reach, height)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(0.62, 0.225), (0.84, 0.225), (0.98, 0.17), (1.04, 0.07), (1.02, -0.05), (0.92, -0.17), (0.76, -0.25), (0.56, -0.27), (0.40, -0.23)], 13)
    pectoral = [((0.0, q), (tip[0], 0.85 * tip[1])) for q, tip in zip(np.linspace(0.105, -0.105, 13), pectoral_tips)]
    pelvic_tips = along_contour([(0.36, 0.075), (0.56, 0.055), (0.48, -0.015), (0.36, -0.075), (0.22, -0.100)], 7)
    pelvic = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.05, -0.05, 7), pelvic_tips)]
    return {
        "dorsal_1": midline_fin(3.20, 4.14, top, [(3.34, 1.21), (3.58, 1.44), (3.82, 1.63), (3.98, 1.71), (4.10, 1.69), (4.17, 1.52), (4.20, 1.34), (4.24, 1.17)], [0, 4, 6, 12], 13),
        "dorsal_2": midline_fin(4.62, 6.02, top, [(4.82, 1.15), (5.04, 1.31), (5.26, 1.44), (5.44, 1.50), (5.57, 1.46), (5.70, 1.31), (5.88, 1.10), (6.14, 0.89)], [0, 9, 11, 18], 19),
        "dorsal_3": midline_fin(6.98, 8.02, top, [(7.14, 0.70), (7.36, 0.82), (7.58, 0.895), (7.74, 0.885), (7.86, 0.75), (8.00, 0.54), (8.15, 0.385)], [0, 8, 11, 15], 16),
        "anal": midline_fin(3.78, 6.66, bot, [(4.00, -1.25), (4.30, -1.44), (4.62, -1.61), (4.92, -1.71), (5.16, -1.72), (5.40, -1.63), (5.80, -1.37), (6.20, -1.10), (6.56, -0.87), (6.79, -0.71)], [0, 8, 14, 16, 21, 28], 29),
        "anal_2": midline_fin(6.95, 8.05, bot, [(7.10, -0.67), (7.30, -0.83), (7.50, -0.945), (7.66, -0.955), (7.82, -0.82), (8.00, -0.58), (8.17, -0.41)], [0, 8, 10, 15], 16),
        "caudal": Sheet(caudal, [0, 1, 6, 10, 14, 19, 20], embed=0.16),
        "pectoral": Sheet(pectoral, [0, 2, 5, 9, 12], embed=0.10),
        "pelvic": Sheet(pelvic, [0, 2, 3, 6], embed=0.07),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.555, AXIS - 0.170, z(2.45)])
PECTORAL_ALONG = unit([0.50, -0.20, 0.84])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.40, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.190, AXIS - 0.860, z(2.10)])
PELVIC_ALONG = unit([0.30, -0.42, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.60, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.000, 0.085, 0.060, -0.050), (0.075, 0.172, 0.062, -0.130), (0.300, 0.246, 0.000, -0.270), (0.540, 0.316, -0.142, -0.385), (0.790, 0.390, -0.284, -0.500)]


def halves(polygon, at):
    """A polygon of (p, q) points, cut along p = at: the part before it and the part behind it, as triangles and quads."""
    parts = []
    for sign in (1, -1):
        kept = []
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
            if sign * (a[0] - at) <= 0:
                kept.append(a)
            if (a[0] - at) * (b[0] - at) < 0:
                kept.append(a + (b - a) * (at - a[0]) / (b[0] - a[0]))
        parts.append([kept] if len(kept) in (3, 4) else [kept[:4], [kept[0], *kept[3:]]] if len(kept) > 4 else [])
    return parts


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, AXIS + float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(2.6)))
    rear = model.bone("rear", "body", middle(JOINTS[0]))
    tail = model.bone("tail", "rear", middle(JOINTS[1]))
    caudal = model.bone("caudal_fin", "tail", middle(JOINTS[2]))
    jaw = model.bone("jaw", "body", (0, AXIS - 0.27, z(0.80)))
    model.bone("dorsal_fin_1", "body", (0, AXIS + top(3.20), z(3.20)))
    # set as low as the hind end of its base, so that the fin sinks into the back when it is folded
    model.bone("dorsal_fin_2", "rear", (0, AXIS + top(5.90), z(4.62)))
    model.bone("dorsal_fin_3", "tail", (0, AXIS + top(6.98), z(6.98)))
    model.bone("anal_fin", "rear", (0, AXIS + bot(JOINTS[0]), z(JOINTS[0])))
    model.bone("anal_fin_2", "tail", (0, AXIS + bot(6.95), z(6.95)))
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
        sleeve = Loft([(ring - centre) * (0.80, 0.90, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        for _, _, side, points, flat, attrs in sleeve.quads():
            skin(mesh, points, flat, attrs, side, centre, borrowed=True)  # it shows the skin that lies over it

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
    centre, normal, _, _ = frame_of([loft.rings[a][b] for a, b in ((3, 3), (4, 3), (4, 4), (3, 4))])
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
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("dorsal_2", "dorsal_fin_2"), ("dorsal_3", "dorsal_fin_3"), ("anal_2", "anal_fin_2"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    # The long anal fin starts in front of the joint. It is cut there along the axis about which the joint
    # turns, so its two parts stay together however far the fish bends.
    fin = parts["anal"]
    for quad in fin.quads():
        for mesh, pieces in zip((body, model.mesh("anal_fin")), halves(np.asarray(quad), JOINTS[0])):
            for piece in pieces:
                mesh.add([(0, AXIS + q, z(p)) for p, q in piece], [fin.pixel(pq, DENSITY, LAYOUT["anal"]) for pq in piece], outward=(-1, 0, 0),
                         island="anal", attrs=[tuple(pq) for pq in piece])
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST_REAR), "rear": (FIRST_REAR, FIRST_TAIL), "tail": (FIRST_TAIL, FIRST_CAUDAL), "caudal_fin": (FIRST_CAUDAL, len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal", "anal"), without=("jaw",))
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The lateral line runs high over the pectoral fin, then drops in a curve to the middle of the side.
LATERAL_LINE = [(2.22, 0.36), (2.45, 0.455), (2.75, 0.515), (3.05, 0.525), (3.35, 0.50), (3.65, 0.425), (3.95, 0.315), (4.25, 0.205), (4.60, 0.115), (5.00, 0.060),
                (5.60, 0.025), (6.40, 0.000), (7.40, -0.015), (8.70, -0.015)]
FLANK = ([0.00, 0.10, 0.26, 0.42, 0.58, 0.76, 1.00],
         [(190, 158, 76), (214, 182, 94), (224, 200, 122), (226, 214, 160), (230, 230, 208), (242, 244, 236), (250, 250, 244)])
BACK = ([0.00, 0.45, 1.00], [(70, 61, 33), (84, 73, 38), (104, 89, 45)])
DARK = (44, 38, 24)


def back_edge(d):
    """Height down to which the dark of the back reaches: along the lateral line in front, above it behind the curve."""
    return np.interp(d, [2.0, 2.3, 2.75, 3.3, 4.0, 5.0, 6.0, 7.0, 8.0, 8.7], [0.42, 0.44, 0.52, 0.51, 0.445, 0.345, 0.245, 0.135, 0.070, 0.050])


def line(d, h, points, half, soft=0.010):
    """Strength 0..1 of a line drawn on the side."""
    return step(half + soft, half, paintkit.polyline_distance(d, h, points)[0])


def flecks(d, h):
    """The yellow-brown net of the flank and the pale blotches in its meshes, both 0..1. The blotches lie
    in staggered rows along the fish; the net between them is broken in many places."""
    squeeze = np.interp(d, [2.5, 5.0, 8.5], [1.0, 0.88, 0.50])  # the rows draw together towards the tail
    u, v = d / 0.25 + 0.9 * (noise(d * 3.1, h * 6, 25) - 0.5), (h + 0.12) / (0.150 * squeeze) + 1.1 * (noise(d * 2.7, h * 4, 26) - 0.5)
    near, second = np.full(d.shape, 9.0), np.full(d.shape, 9.0)
    for i in range(-2, 3):
        for j in range(-2, 3):
            row = np.floor(v) + j
            column = np.floor(u - 0.5 * (row % 2)) + i
            du = u - (column + 0.5 * (row % 2) + 0.5 + 0.62 * (paintkit.cell_random(column, row, 21) - 0.5))
            dv = v - (row + 0.5 + 0.50 * (paintkit.cell_random(column, row, 22) - 0.5))
            distance = np.hypot(du, 0.75 * dv)
            second = np.where(distance < near, near, np.minimum(second, distance))
            near = np.minimum(near, distance)
    wall = second - near
    broken = step(0.40, 0.66, noise(d * 5.5 + 5, h * 8, 23))
    return step(0.30, 0.06, wall) * broken, step(0.22, 0.45, wall)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - AXIS
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    edge = back_edge(d) + 0.045 * (noise(d * 4.5, h * 3, 1) - 0.5) + 0.030 * (noise(d * 13, h * 9, 2) - 0.5)
    down = np.clip((edge - h) / (edge - bot(d)), 0, 1)
    flank = ramp(down, *FLANK)
    # Golden clouds of the upper flank, then the wavy yellow-brown flecks on silver.
    flank = mix(flank, (184, 146, 62), 0.34 * step(0.50, 0.78, noise(d * 3.1 + h, h * 5, 3)) * step(0.50, 0.30, down))
    where = step(0.05, 0.16, down) * step(0.72, 0.54, down) * step(2.35, 2.9, d) * step(8.5, 7.9, d)
    net, blotch = flecks(d, h)
    flank = mix(flank, (238, 238, 220), 0.40 * where * blotch * step(0.10, 0.30, down))
    flank = mix(flank, (176, 136, 62), 0.52 * where * net)
    # fine scales: every other texel a little lighter, staggered
    flank *= (1 + 0.030 * (((xs + (ys // 2) * 2) % 4 < 2) * 2.0 - 1) * step(0.95, 0.6, down))[..., None]

    back = ramp(np.clip(t / np.maximum(t_at_edge(t, h, edge), 0.05), 0, 1), *BACK)
    back *= (1 + 0.16 * (noise(d * 5, t * 14, 5) - 0.5) + 0.07 * (paintkit.cell_random(xs // 2, ys // 2, 6) - 0.5))[..., None]
    colour = mix(flank, back, step(-0.020, 0.030, h - edge))

    # Form: low on the flank it brightens, because the game leaves every face that looks down in the dark.
    # It also eases the steps between the facets, which would run along the whole fish as straight lines.
    colour *= np.interp(k, [0.0, 1.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0, 8.0],
                        [0.88, 0.95, 0.97, 1.03, 0.98, 1.07, 1.03, 1.06, 1.05, 1.08, 1.05, 1.0, 1.0])[..., None]

    # The lateral line, dark over a pale rim.
    beside = paintkit.polyline_distance(d, h + 0.030, LATERAL_LINE)[0]
    colour = mix(colour, (250, 228, 146), 0.55 * step(0.026, 0.012, beside) * step(8.6, 8.2, d))
    colour = mix(colour, (66, 52, 26), 0.86 * line(d, h, LATERAL_LINE, 0.013, 0.012))

    # Where fins stand on the body.
    for first, last in ((3.18, 4.16), (4.60, 6.04), (6.96, 8.04)):
        colour *= (1 - 0.22 * (t < 0.03) * (d > first) * (d < last))[..., None]
    for first, last in ((3.80, 6.66), (6.95, 8.05)):
        colour = mix(colour, (206, 186, 126), 0.45 * step(0.06, 0.01, 1 - t) * step(first, first + 0.3, d) * step(last, last - 0.3, d))
    # the dark spot at the root of the pectoral fin
    colour = mix(colour, (70, 50, 28), 0.85 * step(1.0, 0.70, np.hypot((d - 2.50) / 0.13, (h + 0.185) / 0.145)))
    # The scales end on the tail in a golden brown, rounded edge.
    colour = mix(colour, TAIL_ROOT, 0.90 * step(8.18, 8.62, d + 0.12 * (noise(d * 9, h * 9, 8) - 0.5)))
    # shadow under the edge of the gill cover, then the pale shoulder girdle
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (232, 222, 178), 0.40 * step(0.34, 0.20, behind) * (h < edge - 0.03) * (k < 6.8))
    colour *= (1 - 0.50 * step(0.17, 0.02, behind) * step(1.4, 2.4, k) * step(7.6, 6.4, k))[..., None]

    head = paint_head(mask, x, h, d, k, ring, t, xs, ys)
    return np.where((ring <= GILL_RING)[..., None], head, colour)


def t_at_edge(t, h, edge):
    """Roughly where round the girth the edge of the back lies; good enough to shade the back towards it."""
    return np.clip(t + 0.30 * np.maximum(h - edge, 0), 0.05, 1)


# edge of the preopercle, from the upper cheek round to the throat, and that of the gill cover
PREOPERCLE_EDGE = [(1.66, 0.42), (1.75, 0.22), (1.765, 0.02), (1.72, -0.30), (1.60, -0.55), (1.47, -0.68)]


def paint_head(mask, x, h, d, k, ring, t, xs, ys):
    """Dark crown and snout, brassy cheek with silver clouds, silvery throat, dusky lips."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bh = block(d), block(h)

    # height between the crown and the throat, from the outline of the head
    crown_h = np.interp(d, [0.12, 0.32, 0.54, 0.75, 1.21, 1.60, 2.10], [0.15, 0.26, 0.345, 0.425, 0.598, 0.735, 0.90])
    throat_h = np.interp(d, [0.12, 0.54, 0.75, 1.21, 1.39, 1.79], [-0.12, -0.38, -0.478, -0.645, -0.725, -0.85])
    down = (crown_h - h) / (crown_h - throat_h)
    down = down + 0.05 * (noise(bd * 6, bh * 6, 11) - 0.5)
    head = ramp(down, [0.00, 0.14, 0.26, 0.38, 0.55, 0.70, 0.85, 1.00],
                [(78, 67, 36), (92, 79, 41), (134, 116, 60), (190, 168, 94), (222, 206, 140), (234, 228, 190), (242, 238, 218), (248, 246, 236)])
    head *= (1 + 0.13 * (noise(bd * 9, bh * 11, 12) - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]

    # brassy and silver clouds on cheek and gill cover
    side = step(0.30, 0.40, down) * step(0.92, 0.74, down) * step(1.10, 1.28, d)
    cloud = 0.7 * noise(d * 4.6 + h * 3.4 + 2, h * 5.0 - d * 3.0, 15) + 0.3 * noise(bd * 13, bh * 13, 16)
    head = mix(head, (150, 126, 58), 0.46 * side * step(0.52, 0.70, cloud) * step(0.80, 0.60, down))
    head = mix(head, (242, 238, 212), 0.55 * side * step(0.44, 0.28, cloud))

    # relief: the cheek falls to the preopercle, which has a pale rim and a dark crease behind it
    edge, _ = paintkit.polyline_distance(d, h, PREOPERCLE_EDGE)
    edge_d = np.interp(h, [-0.68, -0.55, -0.30, 0.02, 0.22, 0.42], [1.47, 1.60, 1.72, 1.765, 1.75, 1.66])
    cover, low = d > edge_d, (h < 0.42) * (k > 2.8) * step(7.8, 7.0, k)
    head = mix(head, (246, 238, 200), 0.32 * low * ~cover * step(0.050, 0.020, edge))
    head *= (1 - 0.27 * low * cover * step(0.070, 0.012, edge))[..., None]
    # rear edge of the gill cover: a dark crease, then the pale membrane
    head = mix(head, (104, 84, 46), 0.50 * step(1.0, 0.4, np.hypot((d - 2.16) / 0.17, (h - 0.40) / 0.14)))
    head *= (1 - 0.30 * step(0.09, 0.03, np.abs(ring - (GILL_RING - 0.24))) * step(2.4, 3.0, k) * step(7.4, 6.6, k))[..., None]
    head = mix(head, (240, 226, 176), 0.60 * step(GILL_RING - 0.15, GILL_RING - 0.08, ring) * step(2.4, 3.0, k) * step(7.6, 6.8, k))

    # The upper jaw: a dusky lip whose hind end widens and turns down behind the corner of the mouth.
    cleft = mouth(d)
    lip_top = cleft + np.interp(d, [0.12, 0.30, 0.60, 0.78, 0.86], [0.060, 0.070, 0.090, 0.105, 0.040])
    lip = (h < lip_top) & (h > cleft - 0.02) & (d < 0.86)
    head = mix(head, (146, 122, 74), 0.80 * lip)
    head *= (1 - 0.36 * (np.abs(h - lip_top - 0.012) < 0.014) * (d < 0.86) * (d > 0.2) * (k > 2.5))[..., None]
    head = mix(head, (60, 44, 30), 0.75 * (h < cleft + 0.016) * (h > cleft - 0.016) * (d < 0.85) * (k > 4))
    head = mix(head, (84, 70, 40), 0.55 * step(0.32, 0.16, d) * (h > lip_top))

    head = mix(head, (222, 210, 168), 0.75 * step(1.05, 0.80, d) * step(-0.02, -0.05, h - cleft) * step(-0.20, -0.10, h - cleft))

    # The eye sits in a dark ring under the edge of the skull. Nostrils.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    head = mix(head, (92, 78, 44), 0.60 * step(1.42, 1.18, socket) * (k > 2.4))
    for at_d, at_h in ((0.665, 0.235), (0.605, 0.225)):
        head = mix(head, (30, 26, 18), 0.90 * (np.maximum(np.abs(d - at_d), np.abs(h - at_h)) < 0.0125) * (k > 1.8))
    return head


def paint_jaw(attrs):
    """Dusky lip and tip, silvery white below."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.35, 1.7, 2.1, 3.0, 4.0], [(116, 94, 58), (150, 126, 80), (196, 178, 124), (226, 216, 178), (242, 238, 220), (248, 246, 236)])
    colour = mix(colour, (124, 102, 62), 0.45 * step(0.34, 0.04, d) * step(4.6, 2.0, k))
    colour = mix(colour, (222, 210, 168), 0.75 * step(0.50, 0.78, d) * step(1.05, 1.5, k))  # as on the head behind it
    colour *= (1 + 0.09 * (noise(d * 14, k * 4, 7) - 0.5))[..., None]
    return mix(colour, (70, 50, 36), 0.60 * (k < 1.10))


def paint_palate(attrs):
    """Pale flesh behind a row of small teeth, growing dark towards the gullet."""
    x, h, d = (attrs[..., i] for i in range(3))
    colour = ramp(d, [0.15, 0.40, 0.56, 0.68, 0.76], [(226, 186, 168), (214, 164, 148), (170, 108, 98), (98, 54, 50), (58, 30, 30)])
    rim = np.interp(d, [0.15, 0.19, 0.34, 0.54, 0.75], [0.09, 0.158, 0.252, 0.316, 0.382]) - x
    return mix(colour, (240, 234, 214), 0.50 * (rim < 0.036) * (np.floor(d * DENSITY) % 2 == 0) * (d < 0.60))


def paint_floor(attrs):
    """A pale tongue on the darker floor of the lower jaw, teeth along the rim."""
    x, h, d = (attrs[..., i] for i in range(3))
    colour = ramp(d, [0.00, 0.30, 0.60, 0.80], [(198, 146, 128), (186, 126, 112), (138, 80, 72), (76, 40, 38)])
    tongue = step(1.05, 0.85, np.hypot((d - 0.50) / 0.27, x / 0.13))
    colour = mix(colour, (232, 190, 172), 0.80 * tongue)
    colour = mix(colour, (164, 134, 92), step(0.20, 0.13, d))  # the lip of the protruding tip
    rim = np.interp(d, [0.00, 0.05, 0.105, 0.30, 0.54, 0.79], [0.0, 0.085, 0.172, 0.25, 0.32, 0.392]) - x
    colour = mix(colour, (240, 234, 214), 0.50 * (rim < 0.060) * (np.floor(d * DENSITY) % 2 == 1) * (d < 0.60) * (d > 0.17))
    return mix(colour, (150, 122, 82), 0.85 * (rim < 0.034))  # the lip


def paint_eye(attrs):
    """Silvery golden iris, a bright ring round the large pupil, one highlight."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(236, 222, 170), (214, 184, 112), (150, 118, 64)])
    colour = mix(colour, (112, 90, 54), 0.55 * step(0.74, 0.86, radius))
    colour = np.where((radius < 0.60)[..., None], (246, 222, 148), colour)
    colour = np.where((radius < 0.52)[..., None], (14, 14, 22), colour)
    colour = np.where((radius > 0.94)[..., None], (50, 42, 26), colour)
    colour = np.where((np.maximum(np.abs(a + 0.20), np.abs(b - 0.22)) < 0.085)[..., None], (246, 248, 244), colour)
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


TAIL_ROOT = (178, 146, 74)


def paint_dorsal(m, seed):
    """Olive bronze, clearer in the middle, with a dark edge."""
    colour = ramp(m.along, [0.0, 0.25, 0.65, 0.84, 0.94, 1.0], [(110, 93, 47), (158, 132, 64), (186, 156, 78), (150, 122, 60), (84, 67, 36), (74, 59, 34)])
    colour *= (1 + 0.10 * (noise(m.position * 14, m.along * 4, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (92, 74, 38), 0.42)
    colour = mix(colour, (70, 57, 32), 0.55 * step(0.955, 0.985, m.position))  # the leading edge
    return colour, rounded(m)


def paint_anal(m, seed):
    """Golden olive, pale at the root, with a narrow dark edge."""
    colour = ramp(m.along, [0.0, 0.18, 0.60, 0.84, 0.95, 1.0], [(216, 198, 138), (198, 172, 92), (184, 152, 72), (152, 122, 60), (92, 74, 40), (86, 69, 38)])
    colour *= (1 + 0.10 * (noise(m.position * 20, m.along * 4, seed) - 0.5))[..., None]
    return rays_of(m, colour, (138, 110, 52), 0.42), rounded(m)


def paint_caudal(m):
    """The gold of the tail stalk runs out into the fin; the lobes are dark, with a rusty edge."""
    middle = 1 - np.abs(m.position - 0.5) * 2
    colour = ramp(m.along, [0.18, 0.42, 0.66, 0.90, 1.0], [TAIL_ROOT, (174, 140, 68), (160, 125, 60), (134, 98, 49), (104, 74, 41)])
    colour = mix(colour, (88, 70, 37), 0.55 * step(0.42, 0.06, middle) * step(0.0, 0.2, m.along))
    colour = mix(colour, (190, 152, 74), 0.40 * step(0.5, 1.0, middle) * step(0.9, 0.3, m.along))
    colour *= (1 + 0.10 * (noise(m.position * 24, m.along * 5, 31) - 0.5))[..., None]
    colour = rays_of(m, colour, (88, 68, 36), 0.40, branch=0.45)
    colour = mix(colour, (158, 104, 48), 0.32 * step(0.84, 0.95, m.along))
    return colour, rounded(m, 0.014)


def paint_pectoral(m):
    """Golden brown with a dark root."""
    colour = ramp(m.along, [0.0, 0.10, 0.24, 0.40, 0.80, 1.0], [(66, 48, 27), (84, 62, 33), (164, 128, 60), (204, 162, 76), (206, 168, 84), (170, 136, 68)])
    colour *= (1 + 0.08 * (noise(m.position * 12, m.along * 4, 61) - 0.5))[..., None]
    colour = rays_of(m, colour, (140, 104, 48), 0.40, branch=2)
    return mix(colour, (112, 84, 42), 0.55 * step(0.07, 0.03, m.position)), rounded(m)


def paint_pelvic(m):
    colour = ramp(m.along, [0.0, 0.4, 1.0], [(240, 232, 208), (232, 214, 168), (236, 224, 190)])
    return rays_of(m, colour, (196, 168, 112), 0.40), rounded(m)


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
    colour[py:py + PATCH, px:px + PATCH], alpha[py:py + PATCH, px:px + PATCH] = (92, 60, 44), True
    colour, alpha = paintkit.bleed(colour, alpha, 2)
    mask, attrs = paintkit.bake(faces, "eye", WIDTH, HEIGHT)
    eye, round_ = paint_eye(attrs)
    colour[mask], alpha[mask] = eye[mask], round_[mask]
    for name, painter in FIN_PAINTERS.items():
        mask, attrs = paintkit.bake(faces, name, WIDTH, HEIGHT)
        fin_colour, fin_alpha = painter(paintkit.FinMap(attrs[..., 0], attrs[..., 1], parts[name].rays))
        colour[mask], alpha[mask] = fin_colour[mask], (fin_alpha & within(attrs[..., 0], attrs[..., 1], parts[name]))[mask]
    return colour, alpha


# ---------------------------------------------------------------------------------------------
# Animations.

def animations():
    clips = {}

    # Hovering: the pectoral fins scull in turn, the tail only trails.
    idle = animkit.Clip(3.0, 48)
    animkit.yaw_wave(idle, [("body", -0.4, 0), ("rear", 1.0, 50), ("tail", 1.8, 110), ("caudal_fin", 3.6, 170)])
    for bone, lag in (("dorsal_fin_1", 0), ("dorsal_fin_2", 60), ("dorsal_fin_3", 120)):
        idle.rotate(bone, lambda phase, l=lag: (0, 1.4 * animkit.sine(phase, 2, l), 2.6 * animkit.sine(phase, 2, l + 60)))
    idle.rotate("anal_fin", lambda phase: (0, 0.8 * animkit.sine(phase, 2, 60), 0))
    idle.rotate("anal_fin_2", lambda phase: (0, 1.4 * animkit.sine(phase, 2, 120), -2.6 * animkit.sine(phase, 2, 180)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (8 * animkit.sine(phase, 3, l + 80), s * (-14 + 15 * animkit.sine(phase, 3, l)), s * 9 * animkit.sine(phase, 3, l + 80)))
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (2.5 * animkit.sine(phase, 1, l), 0, s * 4 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (2.4 * max(0.0, animkit.sine(phase, 2, 0)) ** 1.5, 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.04 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Gliding: 1.4 beats a second. The front third stays stiff, the wave grows behind it.
    swim = animkit.Clip(0.7143, 20)
    animkit.yaw_wave(swim, [("body", -1.6, 0), ("rear", 5.0, 40), ("tail", 9.0, 100), ("caudal_fin", 11.0, 165)])
    for bone, lag in (("dorsal_fin_2", 110), ("dorsal_fin_3", 160)):
        swim.rotate(bone, lambda phase, l=lag: (0, 1.5 * animkit.sine(phase, 1, l), 3.0 * animkit.sine(phase, 1, l + 60)))
    swim.rotate("anal_fin", lambda phase: (0, 1.0 * animkit.sine(phase, 1, 110), 0))
    swim.rotate("anal_fin_2", lambda phase: (0, 1.5 * animkit.sine(phase, 1, 160), -3.0 * animkit.sine(phase, 1, 220)))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (3, s * (14 + 2.5 * animkit.sine(phase, 1, 90 * s)), s * 3))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (8, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    clips["swim"] = swim

    # Fleeing: six beats a second, the whole tail whips, fins folded.
    dart = animkit.Clip(0.1667, 10)
    animkit.yaw_wave(dart, [("body", -4.0, 0), ("rear", 10.0, 40), ("tail", 16.0, 100), ("caudal_fin", 18.0, 165)])
    dart.hold("dorsal_fin_1", "scale", (1, 0.45, 1))
    dart.hold("dorsal_fin_2", "scale", (1, 0.65, 1))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 27, sign * 2))
        dart.hold(f"pelvic_{side}", "rotation", (20, sign * 14, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts, then a pause with a twitch.
    flop = animkit.Clip(1.6, 36)

    def curl(phase):
        beat = np.sin(2 * np.pi * 3 * phase) * (phase < 2 / 3)
        return beat * (1.0 if beat > 0 else 0.4) + 0.10 * np.sin(2 * np.pi * 6 * phase) * (phase >= 2 / 3)
    flop.hold("root", "rotation", (0, 0, 90))
    flop.track("root", "position", lambda phase: (0, -AXIS + 0.64 + 0.05 * abs(curl(phase)), 0))
    for bone, degrees in (("body", 8), ("rear", -14), ("tail", -18), ("caudal_fin", -16)):
        flop.rotate(bone, lambda phase, a=degrees: (0, a * curl(phase), 0))
    flop.rotate("jaw", lambda phase: (3 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (14 + 10 * max(0.0, curl(phase))), 0))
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
