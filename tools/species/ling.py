"""Ling (Molva molva): model, texture and animations.

    python tools/species/ling.py            writes the three asset files
    python tools/species/ling.py --layout   writes a texture that shows the layout instead

An adult of 100 cm total length at real size: 16 units to the block, so 16 units from the snout to the end of the
tail fin. Lengths below are `d`, units behind the snout; heights are `h`, units above the line from the snout to the
middle of the tail, which runs at y = AXIS. Proportions are measured from photographs taken from the side, dead and
living, and a scientific drawing: head 20 % of the total length, greatest depth 12 %, tail stalk 5 %, eye a sixth of
the head; first dorsal fin from 30 to 40 %, second from 42 to 87 %, anal fin from 47 to 87 %, pelvic fins under the
edge of the gill cover and in front of the pectorals. From the front the head is as broad as it is deep.
"""
import argparse

import numpy as np

import animkit
import paintkit
from meshkit import ASSETS, Fin, Loft, Model, Profile, frame_of, write_json
from paintkit import mix, noise, ramp, step

NAME = "ling"
WIDTH, HEIGHT = 512, 256
DENSITY = 40        # texels per unit: a texel is about 1.5 mm of fish
EYE_DENSITY = 78
LENGTH = 16.0
AXIS = 1.2          # brings the belly to y = 0.2


def z(d):
    return d - LENGTH / 2


# ---------------------------------------------------------------------------------------------
# Shape.

# Outline of the trunk behind the gill cover: height of back and belly, half width. Round in front, compressed behind.
OUTLINE = Profile(("top", "bot", "w"), [
    (2.50, 0.690, -0.820, 0.785),
    (3.30, 0.795, -0.880, 0.815),
    (4.05, 0.870, -0.940, 0.845),
    (5.30, 0.935, -0.990, 0.845),
    (6.60, 0.940, -1.000, 0.810),
    (7.75, 0.905, -0.955, 0.730),
    (8.90, 0.850, -0.890, 0.625),
    (9.90, 0.790, -0.820, 0.525),
    (10.90, 0.720, -0.745, 0.425),
    (11.80, 0.640, -0.665, 0.340),
    (12.70, 0.550, -0.575, 0.262),
    (13.50, 0.470, -0.490, 0.200),
    (14.30, 0.415, -0.430, 0.150),
    (14.90, 0.420, -0.430, 0.130),
])
JOINTS = (6.60, 8.90, 10.90, 12.70, 14.30)     # body | trunk | rear | rear_2 | tail | caudal fin
CHAIN = ("body", "trunk", "rear", "rear_2", "tail", "caudal_fin")
NECK = 3.6                                     # where the body turns
# Cross-sections: for the seven points between the middle of the back and the middle of the belly, the share of the
# half width and of the depth below the back.
BODY_SHAPE = [(0.36, 0.035), (0.68, 0.135), (0.905, 0.290), (1.00, 0.49), (0.945, 0.69), (0.74, 0.865), (0.40, 0.970)]
TAIL_SHAPE = [(0.40, 0.040), (0.72, 0.150), (0.92, 0.300), (1.00, 0.485), (0.950, 0.68), (0.74, 0.855), (0.40, 0.965)]
POINTS = 9      # of a half ring
WIDEST = 4      # index of the widest point: the texture is anchored there
LIP = 5         # index of the lip on the rings of the upper jaw; the points after it are the palate

# The head, ring by ring: d, half width x and height h of every point. Rings 0 to 2 are the upper jaw, which reaches a
# little beyond the lower one. Between the points 3 and 4 of the rings 3 and 4 lies the flat that carries the eye.
HEAD = [
    # tip of the snout: broad and blunt from above
    [(0.000, 0.000, 0.092), (0.006, 0.105, 0.088), (0.034, 0.185, 0.070), (0.066, 0.228, 0.022), (0.090, 0.242, -0.020), (0.092, 0.236, -0.072),
     (0.070, 0.160, -0.072), (0.050, 0.080, -0.072), (0.040, 0.000, -0.072)],
    [(0.300, 0.000, 0.205), (0.300, 0.150, 0.200), (0.305, 0.270, 0.172), (0.315, 0.345, 0.112), (0.325, 0.388, 0.005), (0.325, 0.394, -0.140),
     (0.320, 0.270, -0.122), (0.320, 0.135, -0.114), (0.320, 0.000, -0.114)],
    [(0.600, 0.000, 0.305), (0.600, 0.178, 0.300), (0.600, 0.325, 0.268), (0.600, 0.415, 0.195), (0.600, 0.485, 0.010), (0.600, 0.502, -0.232),
     (0.600, 0.340, -0.205), (0.600, 0.170, -0.192), (0.600, 0.000, -0.192)],
    # front edge of the eye and corner of the mouth: the last points are the lower jaw
    [(0.900, 0.000, 0.392), (0.900, 0.200, 0.388), (0.900, 0.365, 0.362), (0.900, 0.455, 0.300), (0.900, 0.562, -0.025), (0.900, 0.590, -0.325),
     (0.900, 0.535, -0.450), (0.900, 0.335, -0.535), (0.900, 0.000, -0.565)],
    # rear edge of the eye
    [(1.420, 0.000, 0.512), (1.420, 0.235, 0.505), (1.420, 0.425, 0.472), (1.420, 0.530, 0.395), (1.420, 0.660, -0.035), (1.420, 0.684, -0.355),
     (1.420, 0.595, -0.540), (1.420, 0.360, -0.655), (1.420, 0.000, -0.690)],
    # edge of the preopercle, sweeping forward to the throat
    [(2.150, 0.000, 0.635), (2.155, 0.260, 0.625), (2.180, 0.490, 0.570), (2.230, 0.645, 0.430), (2.260, 0.775, -0.020), (2.190, 0.770, -0.375),
     (2.030, 0.640, -0.610), (1.880, 0.370, -0.735), (1.800, 0.000, -0.765)],
    # the gill cover: a dip behind the preopercle, then its rounded plate, then its rear edge
    [(2.300, 0.000, 0.657), (2.305, 0.262, 0.647), (2.330, 0.492, 0.590), (2.380, 0.645, 0.445), (2.410, 0.768, -0.020), (2.340, 0.762, -0.385),
     (2.160, 0.632, -0.625), (2.000, 0.365, -0.752), (1.920, 0.000, -0.782)],
    [(2.860, 0.000, 0.738), (2.880, 0.285, 0.726), (2.940, 0.548, 0.655), (3.060, 0.742, 0.480), (3.240, 0.862, 0.010), (3.170, 0.846, -0.380),
     (2.940, 0.690, -0.680), (2.660, 0.390, -0.818), (2.520, 0.000, -0.840)],
]
STEP = (0.0, 0.006, 0.028, 0.056, 0.074, 0.074, 0.056, 0.018, 0.0)  # how far the gill cover stands out from the shoulder


def top(d):
    return OUTLINE("top", d)


def bot(d):
    return OUTLINE("bot", d)


def mouth(d):
    """Height of the lower edge of the upper jaw: the cleft of the mouth, slanting up to the tip."""
    return np.interp(d, [0.09, 0.325, 0.60, 0.90, 1.12], [-0.072, -0.140, -0.232, -0.325, -0.385])


def section(ds, shape):
    """Half ring of the trunk. Each point may sit at its own length `d`, which lets a ring sweep."""
    ds = np.broadcast_to(np.asarray(ds, float), (POINTS,))
    return np.array([(fx * OUTLINE("w", d), AXIS + top(d) - fy * (top(d) - bot(d)), z(d)) for d, (fx, fy) in zip(ds, [(0.0, 0.0), *shape, (0.0, 1.0)])])


def rings():
    head = [np.array([(x, AXIS + h, z(d)) for d, x, h in ring]) for ring in HEAD]
    shoulder = head[-1] - np.stack([STEP, np.zeros(POINTS), np.full(POINTS, -0.008)], axis=1)
    # the flesh of the tail ends in a blunt, rounded edge on the middle of the fin
    end = section(JOINTS[4], TAIL_SHAPE) * (0, 1, 1)
    end[:, 1] = AXIS + (end[:, 1] - AXIS) * 0.94
    end[:, 2] += (0.10, 0.20, 0.36, 0.50, 0.55, 0.50, 0.36, 0.20, 0.10)
    return [
        *head,
        shoulder,
        section([4.02, 4.02, 4.05, 4.12, 4.20, 4.16, 4.02, 3.86, 3.80], BODY_SHAPE),
        section(5.30, BODY_SHAPE),
        section(JOINTS[0], BODY_SHAPE),
        section(7.75, BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),
        section(JOINTS[1], BODY_SHAPE),     # once more: here the second strip of the texture begins
        section(9.90, TAIL_SHAPE),
        section(JOINTS[2], TAIL_SHAPE),
        section(11.80, TAIL_SHAPE),
        section(JOINTS[3], TAIL_SHAPE),
        section(13.50, TAIL_SHAPE),
        section(JOINTS[4], TAIL_SHAPE),
        end,
    ]


MOUTH_RING, PREOPERCLE, GILL_RING = 3, 5, 7
FIRST = {"trunk": 11, "rear": 14, "rear_2": 16, "tail": 18, "caudal_fin": 20}   # first ring of each bone behind the body
SECOND_STRIP = 14
EYE = dict(d=1.155, h=0.165, radius=0.225)
EYE_RIM = 1.12  # the dome reaches this far beyond the eye itself
EYE_SIZE = int(np.ceil(EYE["radius"] * EYE_RIM * 2 * EYE_DENSITY)) + 2

# Where each part lies on the texture: its top left corner.
LAYOUT = {"skin": (2, 2), "skin_2": (2, 121), "caudal": (364, 2), "dorsal_1": (364, 78), "barbel": (480, 40), "gills": (500, 2),
          "dorsal_2": ((246, 122), (246, 157)), "anal": ((246, 192), (246, 224)), "eye": (440, 122), "jaw": (440, 166), "floor": (440, 224),
          "pectoral": (2, 220), "palate": (78, 224), "pelvic": (150, 214)}
PATCH = 6   # side of the plain patch for the gill slit
LONG_FIN_CUT = JOINTS[2]    # behind this joint the long fins go on in a second strip of the texture


def along_contour(contour, count):
    """Points at even distances along a contour: the tips of the rays of a rounded fin."""
    contour = np.asarray(contour, float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(contour, axis=0).T))])
    at = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(at, arc, contour[:, i]) for i in range(2)], axis=1)


class Sheet(Fin):
    """A fin whose sheet follows its outline closely. The front rays of a fin lie almost along its edge; an edge
    pushed out along them, as `Fin` does it, would run into long empty spikes."""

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


def midline_fin(first, last, edge, contour, columns, count):
    """A fin on the back or belly, from the last ray to the first: where rays overlap the next ones, the longer ray counts."""
    rays = [((b, float(edge(b))), tuple(t)) for b, t in zip(np.linspace(first, last, count), along_contour(contour, count))]
    return Sheet(rays[::-1], columns, embed=0.09)


def fins():
    """The fins in their own planes. For the fins on the midline that plane is (d, h)."""
    # Tail fin: a small rounded fan.
    spread = np.linspace(-1, 1, 25)
    share = np.abs(spread)
    marks = [0, 0.20, 0.45, 0.66, 0.80, 0.90, 0.96, 1.0]
    reach = np.interp(share, marks, [16.0, 15.99, 15.95, 15.87, 15.76, 15.62, 15.46, 15.26])
    height = np.interp(share, marks, [0.0, 0.20, 0.46, 0.67, 0.785, 0.835, 0.825, 0.755])
    caudal = [((14.36, 0.40 * s), (r, np.sign(s) * h)) for s, r, h in zip(spread, reach, height)]

    # Paired fins lie in planes of their own: p runs along the fin, q across it, the leading edge at +q.
    pectoral_tips = along_contour([(1.12, 0.235), (1.34, 0.225), (1.50, 0.15), (1.56, 0.02), (1.51, -0.13), (1.36, -0.26), (1.12, -0.33), (0.86, -0.33), (0.66, -0.29)], 14)
    pectoral = [((0.0, q), tuple(tip)) for q, tip in zip(np.linspace(0.15, -0.15, 14), pectoral_tips)]
    # The outer rays of the pelvic fin are the longest and stand free at their ends.
    pelvic = [((0.0, q), tip) for q, tip in zip(np.linspace(0.080, -0.080, 6), [(1.12, 0.150), (1.48, 0.120), (1.34, 0.030), (1.10, -0.060), (0.86, -0.130), (0.62, -0.170)])]
    return {
        "dorsal_1": midline_fin(4.80, 6.42, top, [(5.00, 1.08), (5.24, 1.27), (5.55, 1.44), (5.90, 1.555), (6.22, 1.590), (6.46, 1.54), (6.58, 1.40), (6.585, 1.22), (6.54, 1.04)], [0, 3, 6, 11, 17], 18),
        "dorsal_2": midline_fin(6.72, 13.95, top, [(7.00, 1.13), (7.35, 1.35), (7.80, 1.475), (8.60, 1.490), (9.80, 1.425), (11.00, 1.335), (12.20, 1.240), (13.10, 1.180), (13.70, 1.110), (14.02, 0.97), (14.12, 0.76), (14.06, 0.52)],
                                [0, 2, 5, 9, 24, 39, 46, 50, 53], 54),
        "anal": midline_fin(7.45, 13.98, bot, [(7.85, -1.10), (8.20, -1.225), (8.70, -1.325), (9.60, -1.310), (10.80, -1.245), (12.00, -1.155), (13.00, -1.080), (13.65, -1.020), (13.98, -0.92), (14.10, -0.73), (14.05, -0.53)],
                            [0, 2, 5, 9, 24, 40, 45, 49], 50),
        "caudal": Sheet(caudal, [0, 3, 6, 12, 18, 21, 24], embed=0.16),
        "pectoral": Sheet(pectoral, [0, 3, 7, 11, 13], embed=0.12),
        "pelvic": Sheet(pelvic, [0, 1, 3, 5], embed=0.10),
    }


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# Planes of the right paired fins: origin, direction of the fin, direction across it.
PECTORAL_ORIGIN = np.array([0.790, AXIS - 0.175, z(3.50)])
PECTORAL_ALONG = unit([0.42, -0.16, 0.88])
PECTORAL_ACROSS = unit(np.cross(np.cross(PECTORAL_ALONG, [0.42, 1, 0]), PECTORAL_ALONG))
PELVIC_ORIGIN = np.array([0.330, AXIS - 0.790, z(2.92)])
PELVIC_ALONG = unit([0.40, -0.26, 0.86])
PELVIC_ACROSS = unit(np.cross(np.cross(PELVIC_ALONG, [0.75, 1, 0]), PELVIC_ALONG))

# The lower jaw, ring by ring: d, half width, height of the lip, height of the chin.
JAW = [(0.075, 0.130, -0.076, -0.165), (0.165, 0.270, -0.088, -0.245), (0.420, 0.408, -0.164, -0.365), (0.690, 0.512, -0.254, -0.490), (0.960, 0.596, -0.338, -0.605)]
# The barbel under the chin: d, h and thickness from the root to the tip.
BARBEL = [(0.32, -0.27, 0.046), (0.13, -0.38, 0.038), (0.03, -0.56, 0.028), (0.03, -0.82, 0.0)]


def pieces(polygon, low, high):
    """The part of a polygon of (p, q) points with low <= p <= high, as triangles and quads."""
    kept = [np.asarray(point, float) for point in polygon]
    for sign, at in ((1, high), (-1, low)):
        result = []
        for a, b in zip(kept, kept[1:] + kept[:1]):
            if sign * (a[0] - at) <= 0:
                result.append(a)
            if (a[0] - at) * (b[0] - at) < 0:
                result.append(a + (b - a) * (at - a[0]) / (b[0] - a[0]))
        kept = result
    parts = []
    while len(kept) > 4:
        parts.append(kept[:4])
        kept = [kept[0], *kept[3:]]
    return parts + ([kept] if len(kept) > 2 else [])


def long_fin_pixel(name, edge, pq, hind):
    """Where a point of a long fin lies on the texture: in one of two strips, whose rows follow the back or belly."""
    p, q = pq
    x, y = LAYOUT[name][hind]
    base = np.interp(p, (6.6, 14.3), edge(np.array([6.6, 14.3])))
    return x + 1 + (p - (LONG_FIN_CUT if hind else 6.6 if name == "dorsal_2" else 7.3)) * DENSITY, y + 1 + (base + (0.72 if name == "dorsal_2" else 0.12) - q) * DENSITY


def build():
    model = Model(NAME, WIDTH, HEIGHT)
    middle = lambda d: (0.0, AXIS + float((top(d) + bot(d)) / 2), z(d))
    model.bone("root", None, (0, AXIS, 0))
    body = model.bone("body", "root", (0, AXIS, z(NECK)))
    for parent, name, joint in zip(CHAIN, CHAIN[1:], JOINTS):
        model.bone(name, parent, middle(joint))
    jaw = model.bone("jaw", "body", (0, AXIS - 0.33, z(0.98)))
    model.bone("dorsal_fin_1", "body", (0, AXIS + top(4.80), z(4.80)))
    # All pivots of the long fins lie at one height, so that their parts stay together when the fin is folded.
    ends = (0, *JOINTS, LENGTH)
    segments = {}
    for index, parent in enumerate(CHAIN[1:5]):
        low, high = ends[index + 1], ends[index + 2]
        for fin, name, height in (("dorsal_2", f"dorsal_fin_{index + 2}", top(13.0)), ("anal", "anal_fin" if index == 0 else f"anal_fin_{index + 1}", bot(13.0))):
            model.bone(name, parent, (0, AXIS + height, z(low)))
            segments.setdefault(fin, []).append((name, low, high))
    for name, origin in (("pectoral", PECTORAL_ORIGIN), ("pelvic", PELVIC_ORIGIN)):
        model.bone(f"{name}_left", "body", origin * (-1, 1, 1))
        model.bone(f"{name}_right", "body", origin)

    loft = Loft(rings(), DENSITY, anchor=WIDEST)
    # The skin lies on the texture in two strips, the hind one below the front one.
    front, hind = np.concatenate(loft.flat[:SECOND_STRIP]).min(axis=0), np.concatenate(loft.flat[SECOND_STRIP:]).min(axis=0)
    corner = np.array(LAYOUT["skin"]) - front
    shift = np.array(LAYOUT["skin_2"]) - hind - corner
    loft.flat = [flat + shift * (i >= SECOND_STRIP) for i, flat in enumerate(loft.flat)]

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
        sleeve = Loft([(ring - centre) * (0.86, 0.93, 1) + centre - (0, 0, reach), ring], DENSITY, anchor=WIDEST)
        joint = loft.flat[index][0][0]
        for _, k, side, points, flat, attrs in sleeve.quads():
            shown = [(joint + share * reach * DENSITY, loft.flat[index][j][1]) for share, j in ((1, k), (0, k), (0, k + 1), (1, k + 1))]
            skin(model.mesh(name), points, [np.array(uv) for uv in shown], attrs, side, centre, borrowed=True)

    # Lower jaw: a trough of its own, so that the mouth can open; its tip is rounded in plan.
    def jaw_ring(d, w, lip, chin):
        depth, lip, chin = lip - chin, AXIS + lip, AXIS + chin
        sweep = 0.06 if d < 0.1 else 0.035 if d < 0.2 else 0.0
        return [(0, lip - 0.015, z(d)), (w, lip, z(d + sweep)), (0.97 * w, chin + 0.52 * depth, z(d + sweep)), (0.68 * w, chin + 0.14 * depth, z(d + 0.5 * sweep)), (0, chin, z(d))]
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

    # The barbel: a thin three-sided thread, curved, so that it is seen from every side.
    bx, by = LAYOUT["barbel"]
    corners = [(np.sin(a), 0.0, -np.cos(a)) for a in np.radians((0, 120, 240))]
    thread = [[np.array([0, AXIS + h, z(d)]) + r * np.array(c) for c in corners] for d, h, r in BARBEL]
    for i in range(3):
        for j in range(3):
            m = (j + 1) % 3
            jaw.add([thread[i][j], thread[i][m], thread[i + 1][m], thread[i + 1][j]], [(bx + 1, by + 1 + 8 * i), (bx + 5, by + 1 + 8 * i), (bx + 5, by + 9 + 8 * i), (bx + 1, by + 9 + 8 * i)],
                    inside=np.mean(thread[i] + thread[i + 1], axis=0), island="barbel", attrs=[(i,), (i,), (i + 1,), (i + 1,)], mirrored=j > 0)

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
    inner = [eye_point(EYE["radius"] * 0.68, a, 0.055) for a in angles]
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
    for name, bone in (("dorsal_1", "dorsal_fin_1"), ("caudal", "caudal_fin")):
        parts[name].add_to(model.mesh(bone), corner=LAYOUT[name], island=name, **midline)
    # The long fins are cut along the axes about which the joints turn, so their parts stay together however far the fish bends.
    for name, bones in segments.items():
        fin = parts[name]
        for bone, low, high in bones:
            edge, hind = top if name == "dorsal_2" else bot, low >= LONG_FIN_CUT
            for quad in fin.quads():
                for piece in pieces(quad, low, high):
                    model.mesh(bone).add([(0, AXIS + q, z(p)) for p, q in piece], [long_fin_pixel(name, edge, pq, hind) for pq in piece], outward=(-1, 0, 0),
                                         island=name, attrs=[tuple(pq) for pq in piece])
    for name, origin, along, across in (("pectoral", PECTORAL_ORIGIN, PECTORAL_ALONG, PECTORAL_ACROSS), ("pelvic", PELVIC_ORIGIN, PELVIC_ALONG, PELVIC_ACROSS)):
        for side in ("right", "left"):
            parts[name].add_to(model.mesh(f"{name}_{side}"), origin, along, across, DENSITY, LAYOUT[name], name, outward=(1, 0.2, 0),
                               mirror=side == "left", mirrored=side == "left")

    model.add_far(loft, corner, {"body": (0, FIRST["trunk"]), "trunk": (FIRST["trunk"], SECOND_STRIP - 1), "rear": (FIRST["rear"], FIRST["rear_2"]), "rear_2": (FIRST["rear_2"], FIRST["tail"]),
                                 "tail": (FIRST["tail"], FIRST["caudal_fin"]), "caudal_fin": (FIRST["caudal_fin"], len(loft.rings) - 1)},
                  mouth=MOUTH_RING, lip=LIP, eye=[eye_point(EYE["radius"] * EYE_RIM, a, 0.02)[:2] for a in np.radians([45, 135, 225, 315])], keep=("caudal",), without=("jaw",), tolerance=0.0125)
    return model, parts


# ---------------------------------------------------------------------------------------------
# Texture. Every painter works on the place of a texel on the fish, as paintkit.bake reports it.

# The lateral line, a row of pale dashes: high behind the head, sinking to the middle of the side.
LATERAL_LINE = [(3.05, 0.40), (3.60, 0.470), (4.30, 0.485), (5.10, 0.440), (5.90, 0.350), (6.80, 0.225), (7.70, 0.120), (8.80, 0.050), (10.5, 0.015), (14.7, 0.0)]
FLANK = ([0.00, 0.12, 0.28, 0.44, 0.58, 0.72, 0.86, 1.00],
         [(138, 108, 64), (158, 128, 78), (178, 150, 98), (202, 180, 134), (224, 210, 178), (240, 234, 216), (248, 246, 238), (251, 250, 245)])
BACK = ([0.00, 0.45, 1.00], [(74, 56, 35), (88, 67, 41), (112, 86, 51)])


def back_edge(d):
    """Height down to which the dark of the back reaches: to the lateral line in front, above it further behind."""
    return np.interp(d, [2.8, 3.6, 4.3, 5.1, 6.0, 7.0, 8.5, 10.5, 12.7, 14.9], [0.40, 0.48, 0.51, 0.51, 0.50, 0.475, 0.415, 0.32, 0.24, 0.20])


def marbling(d, h):
    """Pale net over the bronze, the remains of the pattern of young fish, and the clouds in its meshes, both 0..1."""
    squeeze = np.interp(d, [3.0, 8.0, 14.5], [1.0, 0.85, 0.50])
    u, v = d / 0.62 + 1.1 * (noise(d * 1.3, h * 3, 25) - 0.5), h / (0.40 * squeeze) + 1.0 * (noise(d * 1.2, h * 2, 26) - 0.5)
    near, second = np.full(d.shape, 9.0), np.full(d.shape, 9.0)
    for i in range(-2, 3):
        for j in range(-2, 3):
            row = np.floor(v) + j
            column = np.floor(u - 0.5 * (row % 2)) + i
            du = u - (column + 0.5 * (row % 2) + 0.5 + 0.60 * (paintkit.cell_random(column, row, 21) - 0.5))
            dv = v - (row + 0.5 + 0.50 * (paintkit.cell_random(column, row, 22) - 0.5))
            distance = np.hypot(du, 0.80 * dv)
            second = np.where(distance < near, near, np.minimum(second, distance))
            near = np.minimum(near, distance)
    wall = second - near
    broken = step(0.30, 0.60, noise(d * 2.2 + 5, h * 4, 23))
    return step(0.30, 0.04, wall) * broken, step(0.16, 0.50, wall)


def paint_skin(mask, attrs):
    x, y, d, k, ring, t = (attrs[..., i] for i in range(6))
    d, h = d + LENGTH / 2, y - AXIS
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]

    edge = back_edge(d) + 0.10 * (noise(d * 2.2, h * 2, 1) - 0.5) + 0.07 * (noise(d * 7, h * 6, 2) - 0.5)
    down = np.clip((edge - h) / (edge - bot(d)), 0, 1)
    # the bronze ends in a ragged edge above the white of the belly; behind it reaches further down
    reach = np.interp(d, [3, 6, 9, 12, 14.5], [0.0, 0.02, 0.06, 0.14, 0.30])
    flank = ramp(down - reach * step(0.0, 0.3, down) + 0.11 * (noise(d * 3.4, h * 3.0, 4) - 0.5), *FLANK)
    net, cloud = marbling(d, h)
    where = step(0.02, 0.12, down) * step(0.70, 0.45, down) * step(3.3, 4.2, d)
    flank = mix(flank, (122, 90, 50), 0.34 * where * cloud * step(0.30, 0.62, noise(d * 1.6, h * 2.4, 3)))
    flank = mix(flank, (224, 208, 166), 0.30 * where * net)
    # fine scales, embedded deep in the skin: hardly more than a grain
    flank *= (1 + 0.020 * (((xs + (ys // 2) * 2) % 4 < 2) * 2.0 - 1) * step(0.8, 0.5, down))[..., None]

    back = ramp((top(d) - h) / np.maximum(top(d) - edge, 0.05), *BACK)
    back = mix(back, (134, 104, 62), 0.36 * step(0.56, 0.74, noise(d * 2.6 + 3, t * 9, 5)) * step(2.2, 3.0, d))
    back *= (1 + 0.16 * (noise(d * 4, t * 14, 9) - 0.5) + 0.05 * (paintkit.cell_random(xs // 2, ys // 2, 6) - 0.5))[..., None]
    colour = mix(flank, back, step(-0.045, 0.055, h - edge))

    # Form: low on the flank it brightens, because the game leaves every face that looks down in the dark. It also
    # eases the steps between the facets, which would run along the whole fish as straight lines.
    colour *= np.interp(k, [0.0, 1.0, 1.95, 2.05, 2.97, 3.03, 3.97, 4.03, 4.97, 5.03, 6.0, 7.0, 8.0],
                        [0.88, 0.95, 0.97, 1.03, 0.98, 1.06, 1.03, 1.06, 1.05, 1.08, 1.05, 1.0, 1.0])[..., None]

    # The lateral line: pale dashes, plain on the front half.
    away = paintkit.polyline_distance(d, h, LATERAL_LINE)[0]
    dash = (np.floor(d / 0.145) % 3 < 2) * 1.0
    colour = mix(colour, (84, 62, 38), 0.34 * step(0.060, 0.030, away) * step(14.0, 12.0, d))
    colour = mix(colour, (228, 222, 204), (0.25 + 0.35 * dash) * step(0.026, 0.012, away) * np.interp(d, [3, 6, 9, 14, 14.6], [1, 1, 0.75, 0.55, 0.1]))

    # Where fins stand on the body.
    for first, last in ((4.78, 6.46), (6.70, 13.97)):
        colour *= (1 - 0.22 * (t < 0.03) * (d > first) * (d < last))[..., None]
    colour = mix(colour, (222, 208, 176), 0.35 * step(0.06, 0.01, 1 - t) * step(7.45, 7.9, d) * step(14.0, 13.6, d))
    colour = mix(colour, (120, 88, 54), 0.50 * step(1.0, 0.65, np.hypot((d - 3.55) / 0.20, (h + 0.17) / 0.20)))  # root of the pectoral fin
    # The skin ends on the tail in a rounded edge.
    colour = mix(colour, TAIL_ROOT, 0.85 * step(14.0, 14.75, d + 0.2 * (noise(d * 6, h * 6, 8) - 0.5)))
    # shadow under the edge of the gill cover, then the pale shoulder girdle
    behind = ring - (GILL_RING + 1)
    colour = mix(colour, (234, 222, 188), 0.38 * step(0.36, 0.20, behind) * (h < edge - 0.06) * (k < 6.8))
    colour *= (1 - 0.50 * step(0.13, 0.02, behind) * step(1.4, 2.4, k) * step(7.6, 6.4, k))[..., None]

    head = paint_head(mask, h, d, k, ring, xs, ys)
    # the crown takes on the mottled brown of the back towards the nape
    head = mix(head, colour, step(4.6, 6.6, ring) * step(-0.02, 0.08, h - edge) * step(3.2, 2.2, k))
    return np.where((ring <= GILL_RING)[..., None], head, colour)


# edge of the preopercle, from the upper cheek round to the throat
PREOPERCLE_EDGE = [(2.18, 0.42), (2.29, 0.22), (2.32, -0.02), (2.24, -0.36), (2.08, -0.60), (1.92, -0.72)]


def paint_head(mask, h, d, k, ring, xs, ys):
    """Dark brown crown and snout, bronze cheek with clouds, white throat, pale lips."""
    block_x, block_y = np.clip(xs // 2 * 2 + 1, 0, WIDTH - 1), np.clip(ys // 2 * 2 + 1, 0, HEIGHT - 1)
    block = lambda values: np.where(mask[block_y, block_x], values[block_y, block_x], values)
    bd, bh = block(d), block(h)

    crown_h = np.interp(d, [0.0, 0.30, 0.60, 0.90, 1.42, 2.15, 2.86, 3.2], [0.07, 0.205, 0.305, 0.392, 0.512, 0.635, 0.738, 0.78])
    throat_h = np.interp(d, [0.05, 0.60, 0.90, 1.42, 1.80, 2.52, 3.2], [-0.16, -0.45, -0.565, -0.69, -0.765, -0.84, -0.88])
    down = (crown_h - h) / (crown_h - throat_h) + 0.07 * (noise(bd * 4, bh * 4, 11) - 0.5)
    head = ramp(down, [0.00, 0.14, 0.27, 0.42, 0.58, 0.72, 0.84, 1.00],
                [(74, 56, 35), (92, 70, 43), (128, 98, 58), (164, 132, 82), (190, 162, 110), (222, 206, 168), (244, 238, 222), (250, 248, 242)])
    head *= (1 + 0.14 * (noise(bd * 6, bh * 7, 12) - 0.5) + 0.04 * (paintkit.cell_random(xs // 2, ys // 2, 13) - 0.5))[..., None]

    side = step(0.24, 0.36, down) * step(0.90, 0.70, down) * step(1.30, 1.55, d)
    cloud = 0.7 * noise(d * 2.8 + h * 2.4 + 2, h * 3.4 - d * 2.0, 15) + 0.3 * noise(bd * 9, bh * 9, 16)
    head = mix(head, (138, 104, 58), 0.45 * side * step(0.50, 0.70, cloud))
    head = mix(head, (222, 200, 148), 0.45 * side * step(0.44, 0.28, cloud))
    # a golden sheen on the gill cover and a dusky patch in its upper corner
    head = mix(head, (222, 188, 104), 0.40 * step(1.0, 0.4, np.hypot((d - 2.78) / 0.30, (h - 0.02) / 0.22)))
    head = mix(head, (86, 66, 44), 0.60 * step(1.0, 0.45, np.hypot((d - 2.88) / 0.26, (h - 0.34) / 0.20)))

    # relief: the cheek falls to the preopercle, which has a pale rim and a dark crease behind it
    away, _ = paintkit.polyline_distance(d, h, PREOPERCLE_EDGE)
    edge_d = np.interp(h, [-0.72, -0.60, -0.36, -0.02, 0.22, 0.42], [1.92, 2.08, 2.24, 2.32, 2.29, 2.18])
    cover, low = d > edge_d, (h < 0.42) * (k > 2.8) * step(7.8, 7.0, k)
    head = mix(head, (240, 224, 180), 0.26 * low * ~cover * step(0.065, 0.025, away))
    head *= (1 - 0.20 * low * cover * step(0.085, 0.015, away))[..., None]
    # rear edge of the gill cover: a dark crease, then the pale membrane
    head *= (1 - 0.28 * step(0.09, 0.03, np.abs(ring - (GILL_RING - 0.20))) * step(2.4, 3.0, k) * step(7.4, 6.6, k))[..., None]
    head = mix(head, (236, 220, 178), 0.55 * step(GILL_RING - 0.13, GILL_RING - 0.07, ring) * step(2.6, 3.2, k) * step(7.6, 6.8, k))

    # The upper jaw: a pale lip that widens towards the corner of the mouth, set off by a dark fold.
    cleft = mouth(d)
    lip_top = cleft + np.interp(d, [0.09, 0.30, 0.70, 1.00, 1.14], [0.050, 0.065, 0.095, 0.115, 0.045])
    head = mix(head, (204, 178, 132), 0.75 * (h < lip_top) * (h > cleft - 0.02) * (d < 1.14))
    head *= (1 - 0.34 * (np.abs(h - lip_top - 0.012) < 0.016) * (d < 1.14) * (d > 0.15) * (k > 2.5))[..., None]
    head = mix(head, (74, 48, 36), 0.60 * (h < cleft + 0.010) * (h > cleft - 0.022) * (d < 1.12) * (d > 0.88) * (k > 4))

    # The eye sits in a dark ring under the edge of the skull, a paler fold behind it. Nostrils.
    socket = np.hypot(d - EYE["d"], h - EYE["h"]) / EYE["radius"]
    head = mix(head, (92, 70, 44), 0.60 * step(1.42, 1.20, socket) * (k > 2.2))
    for at_d, at_h in ((0.80, 0.215), (0.70, 0.195)):
        head = mix(head, (36, 26, 20), 0.85 * (np.maximum(np.abs(d - at_d), np.abs(h - at_h)) < 0.0165) * (k > 1.8))
    return head


def paint_jaw(attrs):
    """Pale lip, white below."""
    d, k = attrs[..., 2] + LENGTH / 2, attrs[..., 3]
    colour = ramp(k, [1.0, 1.35, 1.8, 2.3, 3.0, 4.0], [(206, 180, 138), (226, 208, 174), (238, 228, 206), (246, 241, 228), (249, 246, 238), (250, 248, 242)])
    colour = mix(colour, (178, 150, 108), 0.45 * step(0.45, 0.10, d) * step(3.6, 1.6, k))
    colour *= (1 + 0.07 * (noise(d * 9, k * 4, 7) - 0.5))[..., None]
    return mix(colour, (96, 64, 48), 0.55 * (k < 1.12))


def paint_palate(attrs):
    """Pale flesh behind a row of strong teeth, growing dark towards the gullet."""
    x, d = attrs[..., 0], attrs[..., 2]
    colour = ramp(d, [0.10, 0.45, 0.65, 0.80, 0.90], [(228, 190, 172), (216, 164, 148), (172, 108, 98), (100, 54, 50), (60, 30, 30)])
    rim = np.interp(d, [0.04, 0.09, 0.325, 0.60, 0.90], [0.12, 0.236, 0.394, 0.502, 0.590]) - x
    return mix(colour, (246, 240, 224), 0.65 * (rim < 0.050) * (np.floor(d * DENSITY) % 2 == 0) * (d < 0.78))


def paint_floor(attrs):
    """A pale tongue on the darker floor of the lower jaw, teeth along the rim."""
    x, d = attrs[..., 0], attrs[..., 2]
    colour = ramp(d, [0.08, 0.40, 0.75, 0.96], [(200, 148, 130), (186, 126, 112), (138, 80, 72), (76, 40, 38)])
    colour = mix(colour, (234, 194, 176), 0.80 * step(1.05, 0.85, np.hypot((d - 0.62) / 0.32, x / 0.19)))
    rim = np.interp(d, [0.075, 0.135, 0.20, 0.42, 0.69, 0.96], [0.0, 0.13, 0.27, 0.408, 0.512, 0.596]) - x
    colour = mix(colour, (246, 240, 224), 0.65 * (rim < 0.085) * (np.floor(d * DENSITY) % 2 == 1) * (d < 0.80) * (d > 0.2))
    return mix(colour, (212, 188, 148), 0.90 * (rim < 0.040))  # the lip


def paint_barbel(attrs):
    return ramp(attrs[..., 0], [0.0, 1.5, 3.0], [(196, 164, 116), (214, 188, 146), (236, 222, 192)])


def paint_eye(attrs):
    """A narrow iris, golden inside and silvery blue outside, round a large pupil that shines blue."""
    a, b = attrs[..., 0] / EYE["radius"], attrs[..., 1] / EYE["radius"]
    radius = np.hypot(a, b)
    colour = ramp(b, [-0.9, 0.0, 0.9], [(140, 150, 164), (112, 122, 140), (80, 84, 100)])
    colour = np.where((radius < 0.79)[..., None], (206, 172, 108), colour)
    pupil = ramp(np.hypot(a - 0.05, b + 0.10), [0.0, 0.30, 0.62], [(52, 74, 156), (32, 44, 104), (14, 17, 40)])
    colour = np.where((radius < 0.68)[..., None], pupil, colour)
    colour = np.where((radius > 0.95)[..., None], (58, 48, 38), colour)
    colour = np.where((np.maximum(np.abs(a + 0.22), np.abs(b - 0.26)) < 0.085)[..., None], (240, 246, 252), colour)
    return colour, radius <= 1.02


def rays_of(m, colour, ray_colour, strength=0.5, branch=0.5, thickness=0.012):
    """Draws the rays over a membrane. They split in two beyond `branch` of their length."""
    twig = (np.abs(m.across - 0.5) * m.gap < thickness) & (m.along > branch) & m.inside & (m.gap > 0.095)
    return mix(colour, ray_colour, strength * ((m.ray < thickness) | twig))


def within(p, q, fin):
    """Whether points lie inside the outline of a fin. The rays of a rounded fin cross when drawn out beyond it, so
    that a place in front of the first ray could be taken for one between two others."""
    outline = np.concatenate([fin.inner, fin.rays[::-1, 1]])
    result = np.zeros(p.shape, bool)
    for (ap, aq), (bp, bq) in zip(outline, np.roll(outline, -1, axis=0)):
        if aq != bq:
            result ^= ((aq > q) != (bq > q)) & (p < (bp - ap) * (q - aq) / (bq - aq) + ap)
    return result


TAIL_ROOT = (150, 118, 72)
RIM = (240, 236, 222)
BAND = (52, 41, 32)


def rim_distance(p, q, fin):
    """How far a place lies inside the free edge of a fin, in units: the rim keeps its breadth all round."""
    return paintkit.polyline_distance(p, q, [tuple(tip) for tip in fin.rays[:, 1]])[0]


def edged(p, q, fin, colour, band, reach, rim=1.0):
    """A dark band near the edge, `band` strong and `reach` wide, inside a white rim."""
    away = rim_distance(p, q, fin)
    colour = mix(colour, BAND, band * step(reach, 0.35 * reach, away))
    return mix(colour, RIM, 0.92 * rim * (away < 0.036))


def paint_dorsal(m, p, q, fin, seed, spot_at, spot_size, spot):
    """Brown with paler streaks between the rays, a dark band under a white rim, a dark spot at the rear end."""
    colour = ramp(m.along, [0.0, 0.25, 0.60, 1.0], [(120, 93, 57), (162, 131, 84), (172, 143, 96), (130, 104, 68)])
    colour *= (1 + 0.12 * (noise(p * 5, m.along * 4, seed) - 0.5))[..., None]
    colour = rays_of(m, colour, (92, 70, 44), 0.40, branch=2)
    colour = mix(colour, BAND, spot * step(1.0, 0.55, np.hypot((p - spot_at[0]) / spot_size[0], (q - spot_at[1]) / spot_size[1])))
    behind = np.interp(p, [7, 11, 13], [0.55, 0.75, 0.90])
    return edged(p, q, fin, colour, behind, 0.24)


def paint_anal(m, p, q, fin):
    """Whitish in front, where only the edge is dusky, darker behind."""
    colour = ramp(m.along, [0.0, 0.30, 0.65, 1.0], [(236, 226, 202), (206, 186, 148), (168, 142, 100), (124, 100, 68)])
    colour = mix(colour, (136, 106, 66), 0.65 * step(9.5, 13.6, p))
    colour *= (1 + 0.10 * (noise(p * 5, m.along * 4, 51) - 0.5))[..., None]
    colour = rays_of(m, colour, (134, 106, 70), 0.36, branch=2)
    return edged(p, q, fin, colour, np.interp(p, [7.4, 9.0, 11.5, 13.2], [0.10, 0.45, 0.80, 0.95]), 0.22)


def paint_caudal(m, p, q, fin):
    """Brown like the stalk, with a broad dark band and a white rim."""
    colour = ramp(m.along, [0.18, 0.42, 0.70, 1.0], [TAIL_ROOT, (138, 108, 68), (122, 94, 60), (98, 76, 50)])
    colour *= (1 + 0.10 * (noise(m.position * 20, m.along * 5, 31) - 0.5))[..., None]
    colour = rays_of(m, colour, (82, 62, 40), 0.40, branch=0.5)
    return edged(p, q, fin, colour, 0.92 * step(14.5, 15.3, p), 0.40)


def paint_pectoral(m, p, q, fin):
    """Golden brown, darker towards the end, with a narrow pale edge."""
    colour = ramp(m.along, [0.0, 0.15, 0.45, 0.80, 1.0], [(134, 100, 60), (172, 134, 80), (206, 168, 102), (180, 144, 88), (138, 108, 68)])
    colour *= (1 + 0.08 * (noise(m.position * 10, m.along * 4, 61) - 0.5))[..., None]
    colour = rays_of(m, colour, (112, 82, 46), 0.42, branch=0.55)
    return mix(colour, (226, 206, 160), 0.60 * (rim_distance(p, q, fin) < 0.030))


def paint_pelvic(m, p, q, fin):
    """White with an olive streak down the middle."""
    colour = ramp(m.along, [0.0, 0.5, 1.0], [(244, 238, 222), (238, 232, 214), (246, 246, 242)])
    colour = mix(colour, (186, 158, 104), 0.60 * step(0.30, 0.0, np.abs(m.position - 0.45)) * step(0.05, 0.25, m.along) * step(0.95, 0.65, m.along))
    return rays_of(m, colour, (196, 180, 146), 0.45, branch=2)


FIN_PAINTERS = {"dorsal_1": lambda m, p, q, fin: paint_dorsal(m, p, q, fin, 41, (6.42, 1.34), (0.42, 0.34), 0.95),
                "dorsal_2": lambda m, p, q, fin: paint_dorsal(m, p, q, fin, 42, (13.75, 0.88), (0.85, 0.42), 0.85),
                "anal": paint_anal, "caudal": paint_caudal, "pectoral": paint_pectoral, "pelvic": paint_pelvic}


def paint(model, parts):
    faces = model.faces()
    colour, alpha = np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH), bool)
    mask, attrs = paintkit.bake(faces, "skin", WIDTH, HEIGHT)
    colour[mask] = paint_skin(mask, attrs)[mask]
    alpha |= mask
    for name, painter in (("jaw", paint_jaw), ("palate", paint_palate), ("floor", paint_floor), ("barbel", paint_barbel)):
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
        p, q, fin = attrs[..., 0], attrs[..., 1], parts[name]
        m = paintkit.FinMap(p, q, fin.rays)
        notch = {"pelvic": 0.22, "caudal": 0.012}.get(name, 0.02)     # the membrane is notched a little between the rays
        inside = m.inside & (m.along <= 1 - notch * np.sin(np.pi * m.across)) & within(p, q, fin)
        colour[mask], alpha[mask] = painter(m, p, q, fin)[mask], inside[mask]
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

    # Hovering: the pectoral fins scull in turn, a faint wave runs down the long tail.
    idle = follow(animkit.Clip(3.0, 48), wave(0.002, 0.030, 0.95, 1.4))
    idle.rotate("dorsal_fin_1", lambda phase: (0, 1.0 * animkit.sine(phase, 2), 2.4 * animkit.sine(phase, 2, 60)))
    for side, sign, lag in (("right", 1, 0), ("left", -1, 180)):
        idle.rotate(f"pectoral_{side}", lambda phase, s=sign, l=lag: (7 * animkit.sine(phase, 3, l + 80), s * (-12 + 14 * animkit.sine(phase, 3, l)), s * 8 * animkit.sine(phase, 3, l + 80)))
        # the pelvic fins hang down and feel their way
        idle.rotate(f"pelvic_{side}", lambda phase, s=sign, l=lag: (-16 + 4 * animkit.sine(phase, 1, l), 0, s * 5 * animkit.sine(phase, 1, l + 60)))
    idle.rotate("jaw", lambda phase: (1.6 - 1.6 * np.cos(2 * np.pi * 2 * phase), 0, 0))
    idle.track("root", "position", lambda phase: (0, 0.05 * animkit.sine(phase, 1, 30), 0))
    clips["idle"] = idle

    # Cruising, 0.6 lengths a second: a slow snake-like wave through the rear two thirds, a little over one beat a second.
    swim = follow(animkit.Clip(0.9, 28), wave(0.006, 0.082, 0.85, 1.5))
    for side, sign in (("right", 1), ("left", -1)):
        swim.rotate(f"pectoral_{side}", lambda phase, s=sign: (3, s * (13 + 3 * animkit.sine(phase, 1, 90 * s)), s * 3))
        swim.rotate(f"pelvic_{side}", lambda phase, s=sign: (5, 0, s * (3 + 2 * animkit.sine(phase, 1, 60))))
    clips["swim"] = swim

    # Fleeing: five beats a second, fins folded.
    dart = follow(animkit.Clip(0.2, 14), wave(0.012, 0.105, 0.92, 1.4))
    dart.hold("dorsal_fin_1", "scale", (1, 0.40, 1))
    for index in range(1, 5):
        dart.hold(f"dorsal_fin_{index + 1}", "scale", (1, 0.75, 1))
        dart.hold("anal_fin" if index == 1 else f"anal_fin_{index}", "scale", (1, 0.75, 1))
    for side, sign in (("right", 1), ("left", -1)):
        dart.hold(f"pectoral_{side}", "rotation", (4, sign * 24, sign * 2))
        dart.hold(f"pelvic_{side}", "rotation", (14, sign * 18, 0))
    clips["dart"] = dart

    # Out of the water, on its left side: two heavy bursts, in which head and tail leave the ground, then a pause with a twitch.
    flop = animkit.Clip(1.8, 48)

    def beat(phase):
        burst = np.sin(np.pi * 4 * phase / 0.7) ** 2 * (phase < 0.7)
        return burst * (1.0 if phase < 0.35 else 0.75) + 0.10 * np.sin(np.pi * (phase - 0.7) / 0.3 * 2) ** 2 * (phase >= 0.7)

    def curve(s, phase):
        """Lying on the thickest part of the body; the tail lags behind the head."""
        late = (phase - 0.05 * max(0.0, s - 0.4)) % 1.0
        return LENGTH * 0.17 * (abs(s - 0.42) / 0.58) ** 2.3 * beat(late)
    follow(flop, curve)
    flop.hold("root", "rotation", (0, 0, 90))

    def height(phase):
        front, joint = curve(0.0, phase), curve(JOINTS[0] / LENGTH, phase)
        return 0, -AXIS + 0.87 + front + (joint - front) * NECK / JOINTS[0], 0
    flop.track("root", "position", height)
    flop.rotate("jaw", lambda phase: (6 + 9 * max(0.0, animkit.sine(phase, 2, 40)), 0, 0))
    for side, sign in (("right", -1), ("left", 1)):
        flop.rotate(f"pectoral_{side}", lambda phase, s=sign: (0, -s * (22 - 14 * beat(phase) * (s < 0)), 0))
        flop.hold(f"pelvic_{side}", "rotation", (12, -sign * 16, 0))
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
    if args.layout:
        for island in sorted({face.island for face in fish.faces()}):
            spots = np.concatenate([face.uvs for face in fish.faces() if face.island == island])
            print(island, spots.min(axis=0), spots.max(axis=0))
    check_layout(fish)
    write_json(ASSETS / f"geo/entity/{NAME}.geo.json", fish.json(bounds=(3, 1.5, 0.05)))
    animkit.write(ASSETS / f"animations/entity/{NAME}.animation.json", NAME, animations())
    paintkit.save(ASSETS / f"textures/entity/{NAME}.png", *(layout_picture(fish) if args.layout else paint(fish, fin_parts)))
